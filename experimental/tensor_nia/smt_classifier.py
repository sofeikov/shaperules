"""Syntactic fragment classifier and canonical SMT-LIB2 serializer for Z3 integer queries.

Classifies Z3 assertions emitted by `shaperules._smt` into mathematically
grounded fragments of quantifier-free integer arithmetic:

- `QF_LIA`: Pure linear integer arithmetic with constant `div`/`mod`.
- `QF_MDO`: Pure multiplicative-divisibility-order arithmetic over non-negative
  integers (`prod x_i op c * prod y_j`, constant bounds, constant divisibility
  of monomials, including exact `±1` integer encodings of strict inequalities).
- `Stratified_LIA_MDO`: Pure LIA atoms and pure MDO atoms with no `* -> + -> *`
  coupling (closing MDO variables under two-variable pure comparisons, placing
  every pure bound/comparison outside that closure into the additive LIA
  component graph, and requiring every LIA component to intersect the MDO
  closure in at most one variable).
- `Layout_Bilinear`: Nonlinear layout overlap / in-place queries that are
  linear in bounded index variables (`i:k`, `j:k`) with symbolic strides.
- `Mixed_Poly_Single_NL`: Exactly one nonlinear mixed polynomial/floor/mod
  atom (or one MDO atom coupled to an additive LIA component), skipping trivial
  non-negative inequalities such as `m*m >= 0` or `n*n + 1 >= 0`.
- `Cyclic_NIA`: Multiple coupled nonlinear atoms with additive mixing
  (Hilbert's 10th Problem territory).
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Fragment(StrEnum):
    """Primary syntactic fragment bucket assigned to a Z3 integer query."""

    QF_LIA = "QF_LIA"
    QF_MDO = "QF_MDO"
    STRATIFIED_LIA_MDO = "Stratified_LIA_MDO"
    LAYOUT_BILINEAR = "Layout_Bilinear"
    MIXED_POLY_SINGLE_NL = "Mixed_Poly_Single_NL"
    CYCLIC_NIA = "Cyclic_NIA"


ALL_FRAGMENTS: tuple[Fragment, ...] = tuple(Fragment)


class VarKind(StrEnum):
    """Role of a Z3 integer variable inferred from `shaperules._smt` naming conventions."""

    DIM = "dim"
    ANY = "any"
    LAYOUT_IDX = "layout_idx"
    SPLIT = "split"
    QUOTIENT = "quotient"
    OTHER = "other"


class RelOp(StrEnum):
    """Relational comparison operator normalized over signed polynomial differences."""

    EQ = "=="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="


class Subtag(StrEnum):
    """Orthogonal structural feature tag attached to a classified Z3 query."""

    UNKNOWN_BOOL_OP = "unknown_bool_op"
    POLY_OVERFLOW = "poly_overflow"
    HAS_FLOOR = "has_floor"
    HAS_MOD = "has_mod"
    NONLINEAR_IN_FLOOR = "nonlinear_in_floor"
    NONLINEAR_IN_MOD = "nonlinear_in_mod"
    NONCONST_DIVMOD = "nonconst_divmod"
    HAS_POWER_GT1 = "has_power_gt1"
    STRICT_OFFSET_PM1 = "strict_offset_pm1"
    HAS_PRODUCT_SPLIT = "has_product_split"
    HAS_ANY_DIM = "has_any_dim"
    HAS_DISJUNCTION = "has_disjunction"
    UNIVARIATE_NL = "univariate_nl"
    QUADRATIC_ONLY = "quadratic_only"
    FINITE_DOMAIN_NL = "finite_domain_nl"
    DISGUISED_FACTORED_PRODUCT = "disguised_factored_product"
    HAS_COMMON_MONOMIAL_FACTOR = "has_common_monomial_factor"
    LAYOUT_1D_OR_PAIR = "layout_1d_or_pair"
    LAYOUT_WITH_NL_DIMS = "layout_with_nl_dims"
    DECOUPLED_LIA_MDO = "decoupled_lia_mdo"
    SINGLE_VAR_INTERFACE = "single_var_interface"
    SINGLE_MDO_WITH_LIA_COUPLING = "single_mdo_with_lia_coupling"
    LIA_MDO_CYCLE = "lia_mdo_cycle"


class OpaqueKind(StrEnum):
    """Reason a Z3 arithmetic subtree was represented as an `OpaqueAtom`."""

    ADD_OVERFLOW = "add_overflow"
    SUB_OVERFLOW = "sub_overflow"
    MUL_OVERFLOW = "mul_overflow"
    POW_OVERFLOW = "pow_overflow"
    DIVMOD_OVERFLOW = "divmod_overflow"
    WORK_OVERFLOW = "work_overflow"
    DIFF_OVERFLOW = "diff_overflow"
    NONCONST_IDIV = "nonconst_idiv"
    NONCONST_MOD = "nonconst_mod"
    POWER = "power"
    UNKNOWN_OP = "unknown_op"


class CouplingKind(StrEnum):
    """Topology of the variable interface between additive LIA and nonlinear MDO atoms."""

    DECOUPLED = "decoupled"
    SINGLE_VAR_INTERFACE = "single_var_interface"
    CYCLIC = "cyclic"


class SmtLogic(StrEnum):
    """SMT-LIB2 logic declaration written into exported `.smt2` headers."""

    QF_LIA = "QF_LIA"
    QF_NIA = "QF_NIA"


class SmtStatus(StrEnum):
    """SMT-LIB2 `:status` metadata value written into exported `.smt2` headers."""

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"


_MAX_POLY_TERMS = 512
# Largest exponent that is expanded.
_MAX_EXPONENT = 16
# Limits of `_PolyBuilder`, which keeps a larger term opaque. The queries in `benchmarks/` need the degree 16,
# coefficients of 257 bits and 16 nested divisions.
# Highest degree. A monomial has one entry per degree, and a chain of squared names doubles it at every step.
_MAX_DEGREE = 4_096
# Longest coefficient, in bits.
_MAX_COEFF_BITS = 100_000
# Most divisions inside each other. The functions on polynomials recurse once per division.
_MAX_NESTED_DIVISIONS = 64
# Atoms that one builder may read while it adds, multiplies and divides. Most take a fraction of a microsecond.
_MAX_BUILD_ATOMS = 2_000_000

_FLIP_OP: Mapping[RelOp, RelOp] = {
    RelOp.EQ: RelOp.EQ,
    RelOp.NE: RelOp.NE,
    RelOp.LT: RelOp.GT,
    RelOp.LE: RelOp.GE,
    RelOp.GT: RelOp.LT,
    RelOp.GE: RelOp.LE,
}

_NEGATE_OP: Mapping[RelOp, RelOp] = {
    RelOp.EQ: RelOp.NE,
    RelOp.NE: RelOp.EQ,
    RelOp.LT: RelOp.GE,
    RelOp.LE: RelOp.GT,
    RelOp.GT: RelOp.LE,
    RelOp.GE: RelOp.LT,
}


@dataclass(frozen=True, order=True)
class VarAtom:
    """An uninterpreted integer variable in a Z3 AST.

    Attributes:
        name: Raw symbol name from Z3 (for example `"v:n"` or `"v: i:0"`).
        kind: Structural role inferred from `shaperules._smt` naming prefixes.
    """

    name: str
    kind: VarKind


@dataclass(frozen=True, order=True)
class FloorAtom:
    """Integer floor division `inner / div` by a positive integer constant.

    Attributes:
        inner: Frozen canonical polynomial representation of the dividend.
        div: Positive integer divisor.
    """

    inner: tuple[tuple[tuple[Atom, ...], int], ...]
    div: int


@dataclass(frozen=True, order=True)
class ModAtom:
    """Integer modulo `inner % mod` by a positive integer constant.

    Attributes:
        inner: Frozen canonical polynomial representation of the dividend.
        mod: Positive integer modulus.
    """

    inner: tuple[tuple[tuple[Atom, ...], int], ...]
    mod: int


@dataclass(frozen=True, order=True)
class OpaqueAtom:
    """Fallback atom for non-constant div/mod, high powers, or unexpanded subtrees.

    Attributes:
        kind: Categorized reason the subtree was kept opaque.
        repr_str: S-expression rendering of the underlying Z3 AST node. It gives a stable order, but it does not
            identify the node: the names `n m` and `|n m|` print alike.
        var_names: Sorted tuple of uninterpreted variable names inside the subtree.
        nonlinear: Whether the opaque subtree contains nonlinear arithmetic.
        node_id: Z3 id of the node. Two terms of one context are equal exactly when their ids are, as long as both
            exist, and `_PolyBuilder` keeps every term that it reads.
    """

    kind: OpaqueKind
    repr_str: str
    var_names: tuple[str, ...]
    nonlinear: bool
    node_id: int = 0


Atom = VarAtom | FloorAtom | ModAtom | OpaqueAtom
Monomial = tuple[Atom, ...]
Poly = dict[Monomial, int]


def classify_var_kind(name: str) -> VarKind:
    """Classify a Z3 integer variable name using `shaperules._smt` naming conventions.

    Args:
        name: Raw Z3 symbol name (such as `"v:n"`, `"p:0"`, `"a:0"`, or `"v: i:0"`).

    Returns:
        The matching `VarKind` enum member describing the variable's role.
    """
    if name.startswith("p:"):
        return VarKind.SPLIT
    if name.startswith("a:"):
        return VarKind.ANY
    if name.startswith(("v: i:", "v: j:", "i:", "j:", "wi:", "wj:")):
        return VarKind.LAYOUT_IDX
    if name.startswith("v:"):
        if " /" in name:
            return VarKind.QUOTIENT
        return VarKind.DIM
    return VarKind.OTHER


def _poly_freeze(poly: Poly) -> tuple[tuple[Monomial, int], ...]:
    """Convert a mutable polynomial mapping into a canonically sorted immutable tuple.

    Args:
        poly: Polynomial mapping monomials to integer coefficients.

    Returns:
        Sorted tuple of `(monomial, coeff)` pairs with zero coefficients omitted.
    """
    return tuple(
        sorted(
            ((m, c) for m, c in poly.items() if c != 0),
            key=lambda item: (tuple(_atom_sort_key(a) for a in item[0]), item[1]),
        )
    )


def _poly_thaw(frozen: tuple[tuple[Monomial, int], ...]) -> Poly:
    """Reconstruct a mutable polynomial mapping from a frozen tuple representation.

    Args:
        frozen: Immutable tuple of `(monomial, coeff)` pairs produced by `_poly_freeze`.

    Returns:
        Mutable `Poly` dictionary with the same terms and coefficients.
    """
    return dict(frozen)


def _poly_const(c: int) -> Poly:
    """Build a constant polynomial for an integer value.

    Args:
        c: Integer constant value.

    Returns:
        Empty mapping when `c == 0`, otherwise `{(): c}`.
    """
    return {(): c} if c != 0 else {}


def _poly_atom(atom: Atom) -> Poly:
    """Build a unit-coefficient polynomial containing a single atom.

    Args:
        atom: Variable, floor, mod, or opaque atom.

    Returns:
        Single-term polynomial `{(atom,): 1}`.
    """
    return {(atom,): 1}


def _poly_add(a: Poly, b: Poly, sign: int = 1) -> Poly | None:
    """Compute `a + sign * b`, aborting if term count exceeds `_MAX_POLY_TERMS`.

    Args:
        a: Left-hand polynomial operand.
        b: Right-hand polynomial operand.
        sign: Multiplier applied to `b` (`+1` for addition, `-1` for subtraction).

    Returns:
        Resulting `Poly`, or `None` if expansion exceeds `_MAX_POLY_TERMS`.
    """
    out = dict(a)
    for m, c in b.items():
        nc = out.get(m, 0) + sign * c
        if nc == 0:
            out.pop(m, None)
        else:
            out[m] = nc
            if len(out) > _MAX_POLY_TERMS:
                return None
    return out


def _poly_neg(a: Poly) -> Poly:
    """Return the additive inverse `-a` of a polynomial.

    Args:
        a: Input polynomial.

    Returns:
        New `Poly` with every coefficient negated.
    """
    return {m: -c for m, c in a.items()}


def _poly_mul(a: Poly, b: Poly) -> Poly | None:
    """Compute the expanded product `a * b`, aborting past `_MAX_POLY_TERMS`.

    Args:
        a: Left-hand polynomial factor.
        b: Right-hand polynomial factor.

    Returns:
        Expanded `Poly` product, or `None` if term count exceeds `_MAX_POLY_TERMS`.
    """
    if not a or not b:
        return {}
    out: Poly = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m = tuple(sorted((*m1, *m2), key=_atom_sort_key))
            nc = out.get(m, 0) + c1 * c2
            if nc == 0:
                out.pop(m, None)
            else:
                out[m] = nc
                if len(out) > _MAX_POLY_TERMS:
                    return None
    return out


def _atom_sort_key(atom: Atom) -> tuple[int, Any, Any]:
    """Produce a total-order sort key across heterogeneous `Atom` variants.

    Args:
        atom: Atom instance to key for deterministic monomial and polynomial ordering.

    Returns:
        Three-element comparison tuple `(tag, primary, secondary)` safe across all
        `Atom` union members, including nested `FloorAtom` and `ModAtom` dividends.
    """
    if isinstance(atom, VarAtom):
        return (0, atom.name, atom.kind)
    if isinstance(atom, FloorAtom):
        return (1, atom.div, tuple((tuple(_atom_sort_key(a) for a in m), c) for m, c in atom.inner))
    if isinstance(atom, ModAtom):
        return (2, atom.mod, tuple((tuple(_atom_sort_key(a) for a in m), c) for m, c in atom.inner))
    return (3, atom.kind, (atom.repr_str, atom.node_id))


def _poly_vars(poly: Poly, out: set[VarAtom]) -> None:
    """Collect every `VarAtom` occurring in `poly` (including inside floors/mods) into `out`.

    Args:
        poly: Polynomial to traverse.
        out: Mutable set populated in place with discovered `VarAtom`s.
    """
    for mono in poly:
        for atom in mono:
            _atom_vars(atom, out)


def _atom_vars(atom: Atom, out: set[VarAtom]) -> None:
    """Collect every `VarAtom` occurring in `atom` into `out`.

    Args:
        atom: Single atom (variable, floor, mod, or opaque) to inspect.
        out: Mutable set populated in place with discovered `VarAtom`s.
    """
    if isinstance(atom, VarAtom):
        out.add(atom)
    elif isinstance(atom, (FloorAtom, ModAtom)):
        _poly_vars(_poly_thaw(atom.inner), out)
    else:
        for name in atom.var_names:
            out.add(VarAtom(name, classify_var_kind(name)))


def _poly_max_const_bits(poly: Poly) -> int:
    """Compute the maximum bit length among all integer coefficients and divisors in `poly`.

    Args:
        poly: Polynomial to scan recursively across nested floor/mod atoms.

    Returns:
        Largest `abs(c).bit_length()` found (0 for the zero polynomial).
    """
    best = 0
    for mono, c in poly.items():
        best = max(best, abs(c).bit_length())
        for atom in mono:
            if isinstance(atom, FloorAtom):
                best = max(best, atom.div.bit_length(), _poly_max_const_bits(_poly_thaw(atom.inner)))
            elif isinstance(atom, ModAtom):
                best = max(best, atom.mod.bit_length(), _poly_max_const_bits(_poly_thaw(atom.inner)))
    return best


def _poly_degree(poly: Poly) -> int:
    """Compute the total degree of `poly`, counting each floor/mod atom by its dividend degree.

    Args:
        poly: Polynomial to measure.

    Returns:
        Maximum total degree across all monomials in `poly` (0 for constants).
    """
    best = 0
    for mono in poly:
        deg = 0
        for atom in mono:
            if isinstance(atom, VarAtom):
                deg += 1
            elif isinstance(atom, (FloorAtom, ModAtom)):
                deg += max(1, _poly_degree(_poly_thaw(atom.inner)))
            else:
                deg += 2 if atom.nonlinear else 1
        if deg > best:
            best = deg
    return best


def _scan_poly_divmod(poly: Poly) -> tuple[bool, bool, bool, bool]:
    """Scan surviving atoms of `poly` for floor/mod occurrences and nonlinear dividends.

    Args:
        poly: Polynomial to scan recursively.

    Returns:
        Four-tuple `(has_floor, has_mod, nonlinear_in_floor, nonlinear_in_mod)` over
        all surviving `FloorAtom` and `ModAtom` nodes in `poly`.
    """
    has_floor = False
    has_mod = False
    nl_floor = False
    nl_mod = False
    for mono in poly:
        for atom in mono:
            if isinstance(atom, FloorAtom):
                has_floor = True
                inner = _poly_thaw(atom.inner)
                if not _is_linear_poly(inner):
                    nl_floor = True
                hf, hm, nlf, nlm = _scan_poly_divmod(inner)
                has_floor = has_floor or hf
                has_mod = has_mod or hm
                nl_floor = nl_floor or nlf
                nl_mod = nl_mod or nlm
            elif isinstance(atom, ModAtom):
                has_mod = True
                inner = _poly_thaw(atom.inner)
                if not _is_linear_poly(inner):
                    nl_mod = True
                hf, hm, nlf, nlm = _scan_poly_divmod(inner)
                has_floor = has_floor or hf
                has_mod = has_mod or hm
                nl_floor = nl_floor or nlf
                nl_mod = nl_mod or nlm
    return has_floor, has_mod, nl_floor, nl_mod


@dataclass(frozen=True)
class _Extent:
    """Size of a polynomial, floors and mods included.

    Attributes:
        degree: Length of the longest monomial.
        coeff_bits: Length of the longest coefficient, in bits.
        atoms: Number of monomials and atoms. A dividend counts as often as its floor or mod occurs, since the
            functions on polynomials read it as often.
        nesting: Largest number of floors and mods inside each other.
    """

    degree: int
    coeff_bits: int
    atoms: int
    nesting: int


def _extent(poly: Poly) -> _Extent:
    """Measure a polynomial.

    Args:
        poly: The polynomial.

    Returns:
        Its size. The count of the atoms, and with it the nesting, stops above `_MAX_BUILD_ATOMS`.
    """
    atoms = nesting = 0
    stack: list[tuple[Iterable[Monomial], int]] = [(poly, 0)]
    while stack and atoms <= _MAX_BUILD_ATOMS:
        monomials, level = stack.pop()
        nesting = max(nesting, level)
        for mono in monomials:
            atoms += 1 + len(mono)
            for atom in mono:
                if isinstance(atom, (FloorAtom, ModAtom)):
                    stack.append(([inner for inner, _ in atom.inner], level + 1))
    return _Extent(
        degree=max(map(len, poly), default=0),
        coeff_bits=max(map(int.bit_length, poly.values()), default=0),
        atoms=atoms,
        nesting=nesting,
    )


def _poly_has_power_gt1(poly: Poly) -> bool:
    """Check whether any monomial in `poly` repeats an atom (exponent >= 2).

    Args:
        poly: Polynomial to inspect recursively (including floor/mod dividends).

    Returns:
        `True` if any atom appears with multiplicity at least 2 in a monomial,
        `False` if every monomial is strictly multilinear.
    """
    for mono in poly:
        seen: set[Atom] = set()
        for atom in mono:
            if atom in seen:
                return True
            seen.add(atom)
            if isinstance(atom, (FloorAtom, ModAtom)) and _poly_has_power_gt1(_poly_thaw(atom.inner)):
                return True
    return False


def _is_linear_poly(poly: Poly) -> bool:
    """Check whether `poly` is linear over variables and linear constant-divisor floor/mod atoms.

    Args:
        poly: Polynomial to inspect.

    Returns:
        `True` if every monomial has length <= 1, no `OpaqueAtom` occurs, and every
        `FloorAtom`/`ModAtom` dividend is recursively linear.
    """
    for mono in poly:
        if len(mono) > 1:
            return False
        for atom in mono:
            if isinstance(atom, (FloorAtom, ModAtom)):
                if not _is_linear_poly(_poly_thaw(atom.inner)):
                    return False
            elif isinstance(atom, OpaqueAtom):
                return False
    return True


def _is_pure_var_mono(mono: Monomial) -> bool:
    """Check whether every factor of `mono` is a plain `VarAtom`.

    Args:
        mono: Monomial tuple of atoms.

    Returns:
        `True` when `mono` contains no floor, mod, or opaque atoms.
    """
    return all(isinstance(a, VarAtom) for a in mono)


def _is_pure_var_poly(poly: Poly) -> bool:
    """Check whether every monomial in `poly` consists solely of `VarAtom`s.

    Args:
        poly: Polynomial to inspect.

    Returns:
        `True` when no floor, mod, or opaque atom occurs anywhere in `poly`.
    """
    return all(_is_pure_var_mono(m) for m in poly)


def _poly_has_common_atom_factor(poly: Poly) -> bool:
    """Check whether a multi-term polynomial shares at least one non-constant atom across all terms.

    Args:
        poly: Polynomial to inspect.

    Returns:
        `True` if `poly` has at least two terms and all monomials share a common atom.
    """
    if len(poly) < 2:
        return False
    it = iter(poly)
    common = set(next(it))
    if not common:
        return False
    for mono in it:
        common.intersection_update(mono)
        if not common:
            return False
    return bool(common)


def _is_bilinear_2var_product(poly: Poly) -> bool:
    """Check whether a 4-term polynomial `a*u*v + b*u + c*v + d` factors as `(p*u + q)*(r*v + s)`.

    Args:
        poly: Polynomial to test for 2-atom bilinear factorization.

    Returns:
        `True` when `poly` has exactly four terms over two distinct atoms `(u, v)`
        with nonzero `a`, `d` satisfying `a * d == b * c`.
    """
    if len(poly) != 4:
        return False
    vars_set: set[Atom] = set()
    for mono in poly:
        if len(mono) > 2:
            return False
        vars_set.update(mono)
    if len(vars_set) != 2:
        return False
    u, v = sorted(vars_set, key=_atom_sort_key)
    a = poly.get((u, v), 0)
    b = poly.get((u,), 0)
    c = poly.get((v,), 0)
    d = poly.get((), 0)
    return a != 0 and d != 0 and a * d == b * c


def _is_factored_side(poly: Poly) -> bool:
    """Check whether one side of a comparison is a monomial, monomial*linear, or 2-factor bilinear product.

    Args:
        poly: One side (all positive or all negative terms) of a comparison polynomial.

    Returns:
        `True` if `poly` is a single monomial, a 2-factor bilinear product, or reduces
        to a linear or 2-factor bilinear form after dividing out its common monomial GCD.
    """
    if not poly:
        return True
    non_const = {m: c for m, c in poly.items() if m}
    if len(non_const) <= 1 and poly.get((), 0) == 0:
        return True
    if _is_bilinear_2var_product(poly):
        return True
    monos = list(poly.keys())
    counts: dict[Atom, int] = {}
    for atom in set(monos[0]):
        cmin = min(m.count(atom) for m in monos)
        if cmin > 0:
            counts[atom] = cmin
    if counts:
        reduced: Poly = {}
        for mono, coeff in poly.items():
            rem = list(mono)
            for atom, cnt in counts.items():
                for _ in range(cnt):
                    rem.remove(atom)
            reduced[tuple(rem)] = coeff
        if _is_linear_poly(reduced) or _is_bilinear_2var_product(reduced):
            return True
    return False


def _has_disguised_factored_product(poly: Poly) -> bool:
    """Check whether a multi-term nonlinear polynomial is an expanded product of monomials and linear terms.

    Detects patterns emitted when `shaperules.forms.PolyForm` distributes products
    such as `B * C * (qH - 1) * (qW - 1) >= 1` or `2 * a * (a + b) * x * y == a * b * c^2`.

    Args:
        poly: Difference polynomial `lhs - rhs` of a mixed nonlinear atom.

    Returns:
        `True` if `poly` factors cleanly as a whole (optionally ignoring a `±1`
        strict-inequality constant offset) or across its positive vs. negative sides.
    """
    if len(poly) < 2:
        return False
    if _is_factored_side(poly):
        return True
    if poly.get((), 0) in (1, -1):
        no_const = {m: c for m, c in poly.items() if m}
        if len(no_const) >= 2 and _is_factored_side(no_const):
            return True
    pos_side: Poly = {m: c for m, c in poly.items() if c > 0}
    neg_side: Poly = {m: -c for m, c in poly.items() if c < 0}
    if pos_side and neg_side and (len(pos_side) >= 2 or len(neg_side) >= 2):
        if _is_factored_side(pos_side) and _is_factored_side(neg_side):
            return True
    return False


def _collect_ast_vars(expr: Any, z3: Any) -> tuple[str, ...]:
    """Collect all uninterpreted symbol names appearing anywhere in a Z3 AST subtree.

    Args:
        expr: Z3 expression node to traverse iteratively.
        z3: Loaded `z3` module.

    Returns:
        Sorted tuple of distinct uninterpreted constant symbol names.
    """
    found: set[str] = set()
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            found.add(node.decl().name())
        else:
            stack.extend(node.children())
    return tuple(sorted(found))


def _ast_has_nonlinear_mul(expr: Any, z3: Any) -> bool:
    """Fallback structural check for variable-variable multiplication or exponentiation in a Z3 AST.

    Args:
        expr: Z3 expression node to scan iteratively.
        z3: Loaded `z3` module.

    Returns:
        `True` if any `Z3_OP_MUL` node has at least two non-constant children or any
        `Z3_OP_POWER` node is present.
    """
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        # A quantifier, or a name that it binds, can occur in the condition of an `If`.
        kind = node.decl().kind() if z3.is_app(node) else None
        if kind == z3.Z3_OP_MUL:
            non_const = sum(1 for ch in node.children() if not z3.is_int_value(ch))
            if non_const >= 2:
                return True
        elif kind == z3.Z3_OP_POWER:
            return True
        stack.extend(node.children())
    return False


def _int_value(numeral: Any, z3: Any) -> int:
    """Read an integer numeral of any length.

    Args:
        numeral: Z3 integer numeral.
        z3: Loaded `z3` module.

    Returns:
        Its value.
    """
    try:
        return int(numeral.as_long())
    except ValueError:
        # Python refuses decimal numbers of more than 4,300 digits, but no binary ones. Z3 writes no negative ones.
        if numeral.as_string().startswith("-"):
            return -_int_value(z3.simplify(-numeral), z3)
        return int(numeral.as_binary_string(), 2)


def _reaches_var(expr: Any, target: str, split_defs: Mapping[str, Any], z3: Any) -> bool:
    """Check whether `expr` reaches variable `target` directly or through `split_defs`.

    Args:
        expr: Candidate defining Z3 AST expression on the right-hand side.
        target: Variable name whose reachability would introduce a definition cycle.
        split_defs: Existing acyclic mapping from `"p:k"` split names to Z3 ASTs.
        z3: Loaded `z3` module.

    Returns:
        `True` if `target` appears in `expr` or in any transitively referenced
        definition in `split_defs`, `False` otherwise.
    """
    stack = list(_collect_ast_vars(expr, z3))
    seen: set[str] = set()
    while stack:
        name = stack.pop()
        if name == target:
            return True
        if name in seen:
            continue
        seen.add(name)
        rhs = split_defs.get(name)
        if rhs is not None:
            stack.extend(_collect_ast_vars(rhs, z3))
    return False


def _extract_product_splits(assertions: Sequence[Any], z3: Any) -> tuple[dict[str, Any], list[Any]]:
    """Extract acyclic `p:k == expr` product-splitting definitions inserted by `_smt._Env.split`.

    Applies an occurs check across existing `split_defs` before accepting a definition:
    an equality is accepted only when its defining side does not reach the `p:k` name,
    ensuring acyclic, semantics-preserving substitution regardless of assertion order.
    Only an integer name has a definition here. A conjunction that occurs twice is
    flattened once, since the second copy adds nothing: shared conjunctions would
    otherwise double the work at every level.

    Args:
        assertions: Top-level Z3 boolean assertions submitted to the solver.
        z3: Loaded `z3` module.

    Returns:
        A pair `(split_defs, remaining)` where `split_defs` maps each `"p:k"`
        auxiliary variable name to its defining Z3 expression and `remaining` lists
        all non-definition assertions after flattening top-level `And`s.
    """
    flat: list[Any] = []
    stack = list(reversed(assertions))
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if not z3.is_app(node) or node.decl().kind() != z3.Z3_OP_AND:
            flat.append(node)
        elif node.get_id() not in seen:
            seen.add(node.get_id())
            stack.extend(reversed(node.children()))

    split_defs: dict[str, Any] = {}
    remaining: list[Any] = []
    # Names in the definitions so far. A path from a definition to another name ends with one that uses that name.
    used: set[str] = set()

    def define(name_node: Any, term: Any) -> bool:
        """Take `name_node == term` as a definition if it can be one.

        Args:
            name_node: Side of an equality that may be a `p:k` name.
            term: The other side.

        Returns:
            `True` if the definition was added to `split_defs`.
        """
        if not z3.is_int(name_node) or not z3.is_const(name_node):
            return False
        name = name_node.decl().name()
        if name_node.decl().kind() != z3.Z3_OP_UNINTERPRETED or not name.startswith("p:") or name in split_defs:
            return False
        names = _collect_ast_vars(term, z3)
        if name in names or (name in used and _reaches_var(term, name, split_defs, z3)):
            return False
        used.update(names)
        split_defs[name] = term
        return True

    for a in flat:
        if z3.is_eq(a):
            lhs, rhs = a.children()
            if define(lhs, rhs) or define(rhs, lhs):
                continue
        remaining.append(a)
    return split_defs, remaining


class _PolyBuilder:
    """Converts Z3 integer expressions into canonical polynomials while inlining `p:k` splits.

    Attributes:
        z3: Loaded `z3` module.
        split_defs: Mapping from `"p:k"` split-variable names to defining Z3 ASTs.
        has_floor: Whether any `Z3_OP_IDIV` node was encountered during conversion.
        has_mod: Whether any `Z3_OP_MOD`/`Z3_OP_REM` node was encountered.
        nonlinear_in_floor: Whether any constant-divisor `idiv` had a nonlinear dividend.
        nonlinear_in_mod: Whether any constant-divisor `mod` had a nonlinear dividend.
        nonconst_divmod: Whether any `idiv`, `mod`, or `rem` had a non-constant divisor.
        poly_overflow: Whether a term was kept opaque because of its size: more than `_MAX_POLY_TERMS` terms,
            a degree above `_MAX_DEGREE`, a coefficient of more than `_MAX_COEFF_BITS` bits, more than
            `_MAX_NESTED_DIVISIONS` divisions inside each other, or more than `_MAX_BUILD_ATOMS` atoms read.
    """

    def __init__(self, z3: Any, split_defs: Mapping[str, Any]) -> None:
        """Initialize the memoized Z3-to-`Poly` converter.

        Args:
            z3: Loaded `z3` module.
            split_defs: Mapping from `"p:k"` product-split variable names to Z3 ASTs.
        """
        self.z3 = z3
        self.split_defs = split_defs
        self._cache: dict[int, Poly] = {}
        # Z3 gives the id of a dead term to a new one, so the terms behind the ids of the cache are kept.
        self._alive: list[Any] = []
        self._inlining: set[str] = set()
        self._atoms_read = 0
        self.has_floor = False
        self.has_mod = False
        self.nonlinear_in_floor = False
        self.nonlinear_in_mod = False
        self.nonconst_divmod = False
        self.poly_overflow = False

    def build(self, expr: Any) -> Poly:
        """Convert a Z3 integer expression into a canonical `Poly` (memoized by node ID).

        Args:
            expr: Z3 integer AST expression.

        Returns:
            Canonical `Poly` representation of `expr`.
        """
        cached = self._cache.get(expr.get_id())
        if cached is not None:
            return cached
        self._alive.append(expr)
        # The parts of a term come first, from an explicit stack: `_build_uncached` finds them in the cache, and the
        # depth of a term does not matter.
        stack = [expr]
        opened: set[int] = set()
        while stack:
            node = stack[-1]
            nid = node.get_id()
            if self._atoms_read > _MAX_BUILD_ATOMS and (len(stack) > 1 or expr.num_args()):
                # Every further operation would fail, and describing each node costs the size of its term.
                self._cache[expr.get_id()] = self._overflow(OpaqueKind.WORK_OVERFLOW, expr)
                break
            if nid not in self._cache:
                if nid not in opened:
                    opened.add(nid)
                    missing = [part for part in self._parts(node) if part.get_id() not in self._cache]
                    if missing:
                        stack.extend(reversed(missing))
                        continue
                self._cache[nid] = self._build_uncached(node)
            stack.pop()
        return self._cache[expr.get_id()]

    def _parts(self, expr: Any) -> Sequence[Any]:
        """List the terms that `_build_uncached` asks for.

        Args:
            expr: Z3 integer AST node.

        Returns:
            Its operands, or the definition of a `p:k` name.
        """
        z3 = self.z3
        children: Sequence[Any] = expr.children()
        if not children:
            if not self.split_defs or expr.decl().kind() != z3.Z3_OP_UNINTERPRETED:
                return ()
            name = expr.decl().name()
            return (self.split_defs[name],) if name in self.split_defs and name not in self._inlining else ()
        kind = expr.decl().kind()
        if kind in (z3.Z3_OP_ADD, z3.Z3_OP_MUL, z3.Z3_OP_SUB, z3.Z3_OP_UMINUS):
            return children
        if kind in (z3.Z3_OP_IDIV, z3.Z3_OP_MOD, z3.Z3_OP_POWER) and self._constant(kind, children[1]) is not None:
            return children[:1]
        return ()

    def _read(self, atoms: int) -> bool:
        """Count the atoms that an operation reads.

        Args:
            atoms: Their number, or an upper bound.

        Returns:
            Whether the builder may still read them.
        """
        self._atoms_read += atoms
        return self._atoms_read <= _MAX_BUILD_ATOMS

    def _sum(self, a: Poly, b: Poly, sign: int) -> Poly | None:
        """Compute `a + sign * b`.

        Args:
            a: Left-hand polynomial operand.
            b: Right-hand polynomial operand.
            sign: `+1` or `-1`.

        Returns:
            The polynomial, or `None` when it has too many terms or the builder has read too many atoms.
        """
        return _poly_add(a, b, sign) if self._read(_extent(b).atoms) else None

    def _product(self, a: Poly, b: Poly) -> Poly | None:
        """Compute `a * b`, unless a monomial or a coefficient could get too long.

        The check comes before the product is written out. Degrees add up exactly, since the parts of the highest
        degree of two integer polynomials have a product that is not 0.

        Args:
            a: Left-hand polynomial factor.
            b: Right-hand polynomial factor.

        Returns:
            The polynomial, or `None` when it is too large or the builder has read too many atoms.
        """
        if not a or not b:
            return {}
        left, right = _extent(a), _extent(b)
        bits = left.coeff_bits + right.coeff_bits
        if left.degree + right.degree > _MAX_DEGREE or bits > _MAX_COEFF_BITS:
            return None
        # A product of long numbers takes the time of an atom for every 64 bits.
        atoms = len(b) * left.atoms + len(a) * right.atoms + len(a) * len(b) * (bits // 64)
        return _poly_mul(a, b) if self._read(atoms) else None

    def _overflow(self, kind: OpaqueKind, expr: Any) -> Poly:
        """Keep a term opaque because of its size.

        Args:
            kind: The operation that got too large.
            expr: Z3 integer AST node.

        Returns:
            Single-term polynomial of an `OpaqueAtom`.
        """
        self.poly_overflow = True
        return self._opaque(kind, expr, nonlinear=True)

    def _checked_sum(self, kind: OpaqueKind, expr: Any, total: Poly) -> Poly:
        """Keep a sum opaque when one of its coefficients is too long.

        Args:
            kind: Reason for an opaque sum.
            expr: Z3 integer AST node of the sum.
            total: Its polynomial.

        Returns:
            The polynomial, or that of an `OpaqueAtom`.
        """
        too_long = any(coeff.bit_length() > _MAX_COEFF_BITS for coeff in total.values())
        return self._overflow(kind, expr) if too_long else total

    def _can_divide(self, dividend: Poly) -> bool:
        """Check that a floor or mod of a polynomial does not get too large.

        Args:
            dividend: The polynomial.

        Returns:
            Whether an atom may be made of it.
        """
        extent = _extent(dividend)
        return self._read(extent.atoms) and extent.nesting < _MAX_NESTED_DIVISIONS

    def _constant(self, kind: int, operand: Any) -> int | None:
        """Read the second operand of a division or a power that is expanded.

        Args:
            kind: Kind of the operator.
            operand: Its second operand.

        Returns:
            The value, or `None` when the term stays opaque: a divisor that is no positive constant, an exponent
            that is no constant up to `_MAX_EXPONENT`, or a `rem`.
        """
        z3 = self.z3
        if kind == z3.Z3_OP_REM or not z3.is_int_value(operand):
            return None
        value = _int_value(operand, z3)
        if kind == z3.Z3_OP_POWER:
            return value if 0 <= value <= _MAX_EXPONENT else None
        return value if value > 0 else None

    def _opaque(self, kind: OpaqueKind, expr: Any, *, nonlinear: bool | None = None) -> Poly:
        """Wrap an unexpanded or non-polynomial Z3 expression as an `OpaqueAtom` polynomial.

        Args:
            kind: Categorized `OpaqueKind` reason for keeping the node opaque.
            expr: Underlying Z3 AST node.
            nonlinear: Explicit nonlinearity override, or `None` to infer structurally.

        Returns:
            Single-term polynomial containing the constructed `OpaqueAtom`.
        """
        nl = _ast_has_nonlinear_mul(expr, self.z3) if nonlinear is None else nonlinear
        return _poly_atom(OpaqueAtom(kind, expr.sexpr(), _collect_ast_vars(expr, self.z3), nl, expr.get_id()))

    def _build_uncached(self, expr: Any) -> Poly:
        """Lower one Z3 integer AST node without cache lookup. `build` lowers the terms of `_parts` before.

        Args:
            expr: Z3 integer AST node.

        Returns:
            Canonical `Poly` representation of `expr`.
        """
        z3 = self.z3
        kind = expr.decl().kind()
        if kind == z3.Z3_OP_ANUM:
            return _poly_const(_int_value(expr, z3))
        if kind == z3.Z3_OP_UNINTERPRETED and expr.num_args() == 0:
            name = expr.decl().name()
            if name in self.split_defs and name not in self._inlining:
                self._inlining.add(name)
                try:
                    return self.build(self.split_defs[name])
                finally:
                    self._inlining.remove(name)
            return _poly_atom(VarAtom(name, classify_var_kind(name)))
        if kind == z3.Z3_OP_UMINUS:
            return _poly_neg(self.build(expr.arg(0)))
        if kind == z3.Z3_OP_ADD:
            acc: Poly = {}
            for ch in expr.children():
                nxt = self._sum(acc, self.build(ch), 1)
                if nxt is None:
                    return self._overflow(OpaqueKind.ADD_OVERFLOW, expr)
                acc = nxt
            return self._checked_sum(OpaqueKind.ADD_OVERFLOW, expr, acc)
        if kind == z3.Z3_OP_SUB:
            children = expr.children()
            acc = self.build(children[0])
            for ch in children[1:]:
                nxt = self._sum(acc, self.build(ch), -1)
                if nxt is None:
                    return self._overflow(OpaqueKind.SUB_OVERFLOW, expr)
                acc = nxt
            return self._checked_sum(OpaqueKind.SUB_OVERFLOW, expr, acc)
        if kind == z3.Z3_OP_MUL:
            acc = _poly_const(1)
            for ch in expr.children():
                nxt = self._product(acc, self.build(ch))
                if nxt is None:
                    return self._overflow(OpaqueKind.MUL_OVERFLOW, expr)
                acc = nxt
            return acc
        if kind == z3.Z3_OP_IDIV:
            self.has_floor = True
            lhs, rhs = expr.children()
            divisor = self._constant(kind, rhs)
            if divisor is not None:
                inner = self.build(lhs)
                if not self._can_divide(inner):
                    return self._overflow(OpaqueKind.DIVMOD_OVERFLOW, expr)
                if not _is_linear_poly(inner):
                    self.nonlinear_in_floor = True
                return _poly_atom(FloorAtom(_poly_freeze(inner), divisor))
            self.nonconst_divmod = True
            return self._opaque(OpaqueKind.NONCONST_IDIV, expr, nonlinear=True)
        if kind in (z3.Z3_OP_MOD, z3.Z3_OP_REM):
            self.has_mod = True
            lhs, rhs = expr.children()
            divisor = self._constant(kind, rhs)
            if divisor is not None:
                inner = self.build(lhs)
                if not self._can_divide(inner):
                    return self._overflow(OpaqueKind.DIVMOD_OVERFLOW, expr)
                if not _is_linear_poly(inner):
                    self.nonlinear_in_mod = True
                return _poly_atom(ModAtom(_poly_freeze(inner), divisor))
            self.nonconst_divmod = True
            return self._opaque(OpaqueKind.NONCONST_MOD, expr, nonlinear=True)
        if kind == z3.Z3_OP_POWER:
            base, exp = expr.children()
            exponent = self._constant(kind, exp)
            if exponent is not None:
                acc = _poly_const(1)
                bp = self.build(base)
                for _ in range(exponent):
                    nxt = self._product(acc, bp)
                    if nxt is None:
                        return self._overflow(OpaqueKind.POW_OVERFLOW, expr)
                    acc = nxt
                return acc
            return self._opaque(OpaqueKind.POWER, expr, nonlinear=True)
        return self._opaque(OpaqueKind.UNKNOWN_OP, expr)


@dataclass(frozen=True)
class AtomicCheck:
    """Normalized atomic relational predicate `diff op 0`.

    Attributes:
        diff: Signed polynomial `lhs - rhs` compared against 0.
        op: Normalized relational operator (`RelOp`).
        is_top_level: Whether this atom holds unconditionally as a top-level conjunct.
        is_lia: Whether `diff` is linear over variables and linear constant floor/mod atoms.
        is_mdo: Whether the predicate belongs to pure `QF_MDO`.
        is_pure_bound_or_cmp: Whether this is a single-variable bound, two-variable
            comparison, or single-variable constant divisibility (creating no `+` coupling).
        is_nonlinear: Negation of `is_lia`.
        used_strict_offset_pm1: Whether `QF_MDO` membership relied on the exact `±1`
            integer strict-inequality encoding (e.g. `M1 - M2 + 1 <= 0` for `M1 < M2`).
        variables: All `VarAtom`s referenced anywhere inside `diff`.
        degree: Maximum total degree of `diff`.
    """

    diff: Poly
    op: RelOp
    is_top_level: bool
    is_lia: bool
    is_mdo: bool
    is_pure_bound_or_cmp: bool
    is_nonlinear: bool
    used_strict_offset_pm1: bool
    variables: frozenset[VarAtom]
    degree: int


def _classify_atom(diff: Poly, op: RelOp, *, is_top_level: bool) -> AtomicCheck:
    """Classify one normalized atomic predicate `diff op 0` into LIA, MDO, or mixed nonlinear.

    Args:
        diff: Signed difference polynomial `lhs - rhs`.
        op: Normalized relational comparison operator.
        is_top_level: Whether this predicate is an unconditional top-level conjunct.

    Returns:
        Populated `AtomicCheck` metadata record for the predicate.
    """
    variables: set[VarAtom] = set()
    _poly_vars(diff, variables)
    deg = _poly_degree(diff)
    is_lia = _is_linear_poly(diff)
    is_nonlinear = not is_lia

    # Check divisibility atom: `c * ModAtom(inner, d) == 0` or `!= 0`.
    non_const = [(m, c) for m, c in diff.items() if m]
    const = diff.get((), 0)

    if len(non_const) == 1 and len(non_const[0][0]) == 1 and isinstance(non_const[0][0][0], ModAtom):
        mod_atom = non_const[0][0][0]
        if const == 0 and op in (RelOp.EQ, RelOp.NE):
            inner = _poly_thaw(mod_atom.inner)
            inner_nc = [(m, c) for m, c in inner.items() if m]
            inner_const = inner.get((), 0)
            if inner_const == 0 and len(inner_nc) == 1 and _is_pure_var_mono(inner_nc[0][0]):
                mono = inner_nc[0][0]
                is_pure_bound = len(mono) == 1
                return AtomicCheck(
                    diff=diff,
                    op=op,
                    is_top_level=is_top_level,
                    is_lia=is_lia,
                    is_mdo=True,
                    is_pure_bound_or_cmp=is_pure_bound,
                    is_nonlinear=is_nonlinear,
                    used_strict_offset_pm1=False,
                    variables=frozenset(variables),
                    degree=deg,
                )

    # Check pure variable-monomial comparison for QF-MDO.
    is_mdo = False
    is_pure_bound_or_cmp = False
    used_strict_offset_pm1 = False

    if _is_pure_var_poly(diff):
        pos_terms = [(m, c) for m, c in non_const if c > 0]
        neg_terms = [(m, -c) for m, c in non_const if c < 0]
        eff_op = op
        eff_const = const
        if len(pos_terms) < len(neg_terms):
            pos_terms, neg_terms = neg_terms, pos_terms
            eff_const = -eff_const
            eff_op = _FLIP_OP[eff_op]

        if len(pos_terms) == 0 and len(neg_terms) == 0:
            is_mdo = True
            is_pure_bound_or_cmp = True
        elif len(pos_terms) == 1 and len(neg_terms) == 0:
            # `c * M + const op 0` -> `c * M op -const`
            is_mdo = True
            is_pure_bound_or_cmp = len(pos_terms[0][0]) == 1
        elif len(pos_terms) == 1 and len(neg_terms) == 1:
            # `c1 * M1 - c2 * M2 + eff_const op 0`
            if eff_const == 0:
                is_mdo = True
                is_pure_bound_or_cmp = len(pos_terms[0][0]) == 1 and len(neg_terms[0][0]) == 1
            elif (
                (eff_const == 1 and eff_op in (RelOp.LE, RelOp.GT))
                or (eff_const == -1 and eff_op in (RelOp.GE, RelOp.LT))
            ):
                # Exact integer strict-inequality encoding:
                # `c1*M1 - c2*M2 + 1 <= 0` <=> `c1*M1 < c2*M2`
                # `c1*M1 - c2*M2 - 1 >= 0` <=> `c1*M1 > c2*M2`
                # `c1*M1 - c2*M2 + 1 > 0`  <=> `c1*M1 >= c2*M2`
                # `c1*M1 - c2*M2 - 1 < 0`  <=> `c1*M1 <= c2*M2`
                is_mdo = True
                used_strict_offset_pm1 = True
                is_pure_bound_or_cmp = len(pos_terms[0][0]) == 1 and len(neg_terms[0][0]) == 1

    return AtomicCheck(
        diff=diff,
        op=op,
        is_top_level=is_top_level,
        is_lia=is_lia,
        is_mdo=is_mdo,
        is_pure_bound_or_cmp=is_pure_bound_or_cmp,
        is_nonlinear=is_nonlinear,
        used_strict_offset_pm1=used_strict_offset_pm1,
        variables=frozenset(variables),
        degree=deg,
    )


def _collect_nonneg_vars(atoms: Sequence[AtomicCheck]) -> set[VarAtom]:
    """Collect variables proven non-negative (`v >= 0`) by top-level linear bounds.

    Args:
        atoms: All normalized atomic predicates extracted from the query.

    Returns:
        Set of `VarAtom`s guaranteed to satisfy `v >= 0` on every satisfying assignment.
    """
    nonneg: set[VarAtom] = set()
    for atom in atoms:
        if not atom.is_top_level or not _is_pure_var_poly(atom.diff):
            continue
        non_const = [(m, c) for m, c in atom.diff.items() if m]
        const = atom.diff.get((), 0)
        if len(non_const) != 1 or len(non_const[0][0]) != 1:
            continue
        v = non_const[0][0][0]
        assert isinstance(v, VarAtom)
        c = non_const[0][1]
        op = atom.op
        if c < 0:
            c, const, op = -c, -const, _FLIP_OP[op]
        rhs = -const
        if op == RelOp.GE and (rhs + c - 1) // c >= 0:
            nonneg.add(v)
        elif op == RelOp.GT and rhs // c + 1 >= 0:
            nonneg.add(v)
        elif op == RelOp.EQ and rhs % c == 0 and rhs // c >= 0:
            nonneg.add(v)
    return nonneg


def _is_nonneg_atom(atom: Atom, nonneg_vars: set[VarAtom]) -> bool:
    """Check whether a single `Atom` is guaranteed non-negative under `nonneg_vars`.

    Args:
        atom: Variable, floor, mod, or opaque atom.
        nonneg_vars: Variables proven `>= 0` by top-level conjuncts.

    Returns:
        `True` if `atom >= 0` holds unconditionally (such as `ModAtom`) or under
        `nonneg_vars` (non-negative variables and floors of non-negative polynomials).
    """
    if isinstance(atom, VarAtom):
        return atom in nonneg_vars
    if isinstance(atom, ModAtom):
        return True
    if isinstance(atom, FloorAtom):
        return _is_nonneg_poly(_poly_thaw(atom.inner), nonneg_vars)
    return False


def _is_nonneg_mono(mono: Monomial, nonneg_vars: set[VarAtom]) -> bool:
    """Check whether a monomial is guaranteed non-negative over integers under `nonneg_vars`.

    Even-multiplicity factors (such as `m*m`) are non-negative over all integers;
    odd-multiplicity factors must satisfy `_is_nonneg_atom`.

    Args:
        mono: Monomial tuple of atoms.
        nonneg_vars: Variables proven `>= 0` by top-level conjuncts.

    Returns:
        `True` if every factor power in `mono` is guaranteed non-negative.
    """
    counts = Counter(mono)
    for atom, cnt in counts.items():
        if cnt % 2 == 0:
            continue
        if not _is_nonneg_atom(atom, nonneg_vars):
            return False
    return True


def _is_nonneg_poly(poly: Poly, nonneg_vars: set[VarAtom]) -> bool:
    """Check whether every term of `poly` is guaranteed non-negative under `nonneg_vars`.

    Args:
        poly: Polynomial to test term-by-term.
        nonneg_vars: Variables proven `>= 0` by top-level conjuncts.

    Returns:
        `True` if the constant term is `>= 0` and every non-constant term has a
        positive coefficient multiplying a non-negative monomial.
    """
    for mono, coeff in poly.items():
        if not mono:
            if coeff < 0:
                return False
        elif coeff < 0 or not _is_nonneg_mono(mono, nonneg_vars):
            return False
    return True


def _is_trivial_nonneg_ineq(diff: Poly, op: RelOp, nonneg_vars: set[VarAtom]) -> bool:
    """Check whether `diff op 0` is trivially satisfied because every term is non-negative.

    Recognizes tautological sign guards such as `m*m >= 0`, `n*n + 1 >= 0`,
    `-(m*m) <= 0`, and `a*b >= 0` when `a, b >= 0` hold at top level.

    Args:
        diff: Signed difference polynomial `lhs - rhs`.
        op: Normalized relational operator.
        nonneg_vars: Variables proven `>= 0` by top-level conjuncts.

    Returns:
        `True` if `diff op 0` is trivially implied by non-negativity of its terms.
    """
    if op == RelOp.GE:
        return _is_nonneg_poly(diff, nonneg_vars)
    if op == RelOp.LE:
        return _is_nonneg_poly(_poly_neg(diff), nonneg_vars)
    if op == RelOp.GT:
        return diff.get((), 0) > 0 and _is_nonneg_poly(diff, nonneg_vars)
    if op == RelOp.LT:
        neg = _poly_neg(diff)
        return neg.get((), 0) > 0 and _is_nonneg_poly(neg, nonneg_vars)
    return False


def drop_trivial_nonneg_atoms(atoms: Sequence[AtomicCheck]) -> tuple[AtomicCheck, ...]:
    """Drop nonlinear atoms trivially implied by non-negativity of their terms.

    Infers variables guaranteed `>= 0` from top-level linear bounds in `atoms`, then
    filters out any nonlinear inequality `diff op 0` whose terms are all provably
    non-negative (such as `m*m >= 0`, `n*n + 1 >= 0`, or `a*b + c >= 0` under
    `a, b, c >= 0`). Shared by `classify_assertions` and downstream IR lowerings so
    bucket classification and fragment lowering agree on trivial sign guards.

    Args:
        atoms: Sequence of normalized `AtomicCheck` predicates.

    Returns:
        Tuple of surviving `AtomicCheck` predicates in their original order.
    """
    nonneg_vars = _collect_nonneg_vars(atoms)
    return tuple(
        atom
        for atom in atoms
        if not (atom.is_nonlinear and _is_trivial_nonneg_ineq(atom.diff, atom.op, nonneg_vars))
    )


def _infer_upper_bounds(atoms: Sequence[AtomicCheck], all_vars: set[VarAtom]) -> tuple[bool, int | None]:
    """Propagate sound upper bounds on all variables from top-level conjuncts.

    Args:
        atoms: All normalized atomic predicates extracted from the query.
        all_vars: Set of every `VarAtom` occurring in the query.

    Returns:
        A pair `(all_bounded, max_upper_bound)` where `all_bounded` is `True` if every
        variable in `all_vars` has a proven finite upper bound, and `max_upper_bound`
        is the largest inferred bound across all variables (or `None` when unbounded).
    """
    nonneg: set[VarAtom] = set()
    pos: set[VarAtom] = set()
    upper: dict[VarAtom, int] = {}

    def tighten_upper(v: VarAtom, bound: int) -> bool:
        """Record a tighter non-negative upper bound for variable `v`.

        Args:
            v: Variable atom to bound.
            bound: Candidate integer upper bound (clamped at 0).

        Returns:
            `True` if `upper[v]` was newly set or strictly lowered.
        """
        if bound < 0:
            bound = 0
        prev = upper.get(v)
        if prev is None or bound < prev:
            upper[v] = bound
            return True
        return False

    top_atoms = [a for a in atoms if a.is_top_level]
    # Pass 1: single-variable bounds `c*v + const op 0`.
    for atom in top_atoms:
        if not _is_pure_var_poly(atom.diff):
            continue
        non_const = [(m, c) for m, c in atom.diff.items() if m]
        const = atom.diff.get((), 0)
        if len(non_const) != 1 or len(non_const[0][0]) != 1:
            continue
        v = non_const[0][0][0]
        assert isinstance(v, VarAtom)
        c = non_const[0][1]
        op = atom.op
        if c < 0:
            c, const, op = -c, -const, _FLIP_OP[op]
        # Now `c * v op -const` with c > 0.
        rhs = -const
        if op == RelOp.GE:
            lo = (rhs + c - 1) // c
            if lo >= 0:
                nonneg.add(v)
            if lo >= 1:
                pos.add(v)
        elif op == RelOp.GT:
            lo = rhs // c + 1
            if lo >= 0:
                nonneg.add(v)
            if lo >= 1:
                pos.add(v)
        elif op == RelOp.LE:
            tighten_upper(v, rhs // c)
        elif op == RelOp.LT:
            tighten_upper(v, (rhs - 1) // c)
        elif op == RelOp.EQ:
            if rhs % c == 0:
                val = rhs // c
                if val >= 0:
                    nonneg.add(v)
                if val >= 1:
                    pos.add(v)
                tighten_upper(v, val)

    # Pass 2: fixed-point propagation through positive sums, pairwise comparisons, and monomial bounds.
    changed = True
    rounds = 0
    while changed and rounds < 16:
        changed = False
        rounds += 1
        for atom in top_atoms:
            if not _is_pure_var_poly(atom.diff):
                continue
            non_const = [(m, c) for m, c in atom.diff.items() if m]
            const = atom.diff.get((), 0)
            op = atom.op
            # Propagate `c*M <= B` (or `== B`, `< B`) when all factors in M are `>= 1`.
            if len(non_const) == 1:
                mono, c = non_const[0]
                if c < 0:
                    c, const, op = -c, -const, _FLIP_OP[op]
                rhs = -const
                if op in (RelOp.GE, RelOp.GT) and (rhs > 0 or (op == RelOp.GT and rhs >= 0)):
                    for a in mono:
                        assert isinstance(a, VarAtom)
                        if a not in pos:
                            pos.add(a)
                            nonneg.add(a)
                            changed = True
                elif op in (RelOp.LE, RelOp.LT, RelOp.EQ):
                    ub = rhs // c if op in (RelOp.LE, RelOp.EQ) else (rhs - 1) // c
                    if op == RelOp.EQ and rhs > 0:
                        for a in mono:
                            assert isinstance(a, VarAtom)
                            if a not in pos:
                                pos.add(a)
                                nonneg.add(a)
                                changed = True
                    if all(isinstance(a, VarAtom) and a in pos for a in mono):
                        for a in mono:
                            assert isinstance(a, VarAtom)
                            if tighten_upper(a, ub):
                                changed = True
                continue

            # Propagate through general polynomial bounds: `sum(c_i * M_i) <= sum(d_j * N_j) + rhs`.
            directions: list[tuple[Poly, int]] = []
            if op in (RelOp.LE, RelOp.EQ):
                directions.append((atom.diff, 0))
            if op == RelOp.LT:
                directions.append((atom.diff, -1))
            if op in (RelOp.GE, RelOp.EQ):
                directions.append((_poly_neg(atom.diff), 0))
            if op == RelOp.GT:
                directions.append((_poly_neg(atom.diff), -1))
            for poly_d, slack in directions:
                c0 = poly_d.get((), 0)
                pos_t = [(m, c) for m, c in poly_d.items() if m and c > 0]
                neg_t = [(m, -c) for m, c in poly_d.items() if m and c < 0]
                # `sum(c_i * M_i) <= sum(d_j * N_j) - c0 + slack`
                if not pos_t:
                    continue
                if all(all(isinstance(a, VarAtom) and a in upper for a in n_mono) for n_mono, _ in neg_t) and all(
                    all(isinstance(a, VarAtom) and a in nonneg for a in p_mono) for p_mono, _ in pos_t
                ):
                    rhs_ub = -c0 + slack
                    for n_mono, d in neg_t:
                        term_ub = d
                        for a in n_mono:
                            assert isinstance(a, VarAtom)
                            term_ub *= upper[a]
                        rhs_ub += term_ub
                    for p_mono, c in pos_t:
                        mon_ub = rhs_ub // c
                        if len(p_mono) == 1:
                            a = p_mono[0]
                            assert isinstance(a, VarAtom)
                            if tighten_upper(a, mon_ub):
                                changed = True
                        elif all(isinstance(a, VarAtom) and a in pos for a in p_mono):
                            for a in p_mono:
                                assert isinstance(a, VarAtom)
                                if tighten_upper(a, mon_ub):
                                    changed = True

    if not all_vars:
        return True, 0
    if all(v in upper for v in all_vars):
        return True, max(upper[v] for v in all_vars)
    return False, None


@dataclass(frozen=True)
class Classification:
    """Complete syntactic classification and structural telemetry for one Z3 query.

    Attributes:
        bucket: Primary syntactic fragment (`Fragment`) of the query.
        subtags: Sorted tuple of orthogonal `Subtag` markers describing structural features.
        num_vars: Total number of distinct variables (excluding inlined `p:k` splits).
        num_dim_vars: Count of dimension, quotient, and non-index user variables.
        num_idx_vars: Count of layout index variables (`i:k`, `j:k`, `wi:k`, `wj:k`).
        num_any_vars: Count of fresh `AnyDim` variables (`a:k`).
        num_product_splits: Count of `_Env.split` product-splitting variables (`p:k`) inlined.
        num_atoms: Total number of atomic relational predicates after NNF flattening.
        num_nl_atoms: Number of nonlinear atomic predicates (MDO + mixed).
        num_mdo_nl_atoms: Number of nonlinear pure `QF_MDO` predicates.
        num_additive_lia_atoms: Number of additive/floor linear predicates (excluding pure bounds).
        num_mixed_nl_atoms: Number of nonlinear predicates outside pure `QF_MDO`.
        max_degree: Maximum polynomial degree across all atomic predicates.
        max_const_bits: Largest integer coefficient or divisor bit length in the query.
        has_floor: Whether any surviving atom contains a `FloorAtom`.
        has_mod: Whether any surviving atom contains a `ModAtom`.
        nonlinear_in_floor: Whether any surviving `FloorAtom` has a nonlinear dividend.
        nonlinear_in_mod: Whether any surviving `ModAtom` has a nonlinear dividend.
        nonconst_divmod: Whether any `idiv`, `mod`, or `rem` uses a non-constant divisor.
        has_power_gt1: Whether any monomial repeats an atom (exponent >= 2).
        has_disjunction: Whether the NNF formula contains any multi-branch disjunction.
        has_strict_offset_pm1: Whether any atom used `±1` strict-inequality encoding.
        univariate_nl: Whether all nonlinear atoms share at most one variable.
        quadratic_only: Whether the query is nonlinear with `max_degree <= 2`.
        all_vars_upper_bounded: Whether top-level conjuncts prove finite upper bounds on all vars.
        max_inferred_upper_bound: Largest inferred upper bound when bounded, else `None`.
        poly_overflow: Whether polynomial expansion hit `_MAX_POLY_TERMS` on any subexpression.
    """

    bucket: Fragment
    subtags: tuple[Subtag, ...] = field(default_factory=tuple)
    num_vars: int = 0
    num_dim_vars: int = 0
    num_idx_vars: int = 0
    num_any_vars: int = 0
    num_product_splits: int = 0
    num_atoms: int = 0
    num_nl_atoms: int = 0
    num_mdo_nl_atoms: int = 0
    num_additive_lia_atoms: int = 0
    num_mixed_nl_atoms: int = 0
    max_degree: int = 0
    max_const_bits: int = 0
    has_floor: bool = False
    has_mod: bool = False
    nonlinear_in_floor: bool = False
    nonlinear_in_mod: bool = False
    nonconst_divmod: bool = False
    has_power_gt1: bool = False
    has_disjunction: bool = False
    has_strict_offset_pm1: bool = False
    univariate_nl: bool = False
    quadratic_only: bool = False
    all_vars_upper_bounded: bool = False
    max_inferred_upper_bound: int | None = None
    poly_overflow: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this classification into a JSON-compatible dictionary.

        Returns:
            Dictionary mapping each attribute name to a plain JSON-serializable value.
        """
        return {
            "bucket": str(self.bucket),
            "subtags": [str(tag) for tag in self.subtags],
            "num_vars": self.num_vars,
            "num_dim_vars": self.num_dim_vars,
            "num_idx_vars": self.num_idx_vars,
            "num_any_vars": self.num_any_vars,
            "num_product_splits": self.num_product_splits,
            "num_atoms": self.num_atoms,
            "num_nl_atoms": self.num_nl_atoms,
            "num_mdo_nl_atoms": self.num_mdo_nl_atoms,
            "num_additive_lia_atoms": self.num_additive_lia_atoms,
            "num_mixed_nl_atoms": self.num_mixed_nl_atoms,
            "max_degree": self.max_degree,
            "max_const_bits": self.max_const_bits,
            "has_floor": self.has_floor,
            "has_mod": self.has_mod,
            "nonlinear_in_floor": self.nonlinear_in_floor,
            "nonlinear_in_mod": self.nonlinear_in_mod,
            "nonconst_divmod": self.nonconst_divmod,
            "has_power_gt1": self.has_power_gt1,
            "has_disjunction": self.has_disjunction,
            "has_strict_offset_pm1": self.has_strict_offset_pm1,
            "univariate_nl": self.univariate_nl,
            "quadratic_only": self.quadratic_only,
            "all_vars_upper_bounded": self.all_vars_upper_bounded,
            "max_inferred_upper_bound": self.max_inferred_upper_bound,
            "poly_overflow": self.poly_overflow,
        }


def _difference_overflow(comparison: Any, z3: Any) -> OpaqueAtom:
    """Stand for the difference of two sides that has too many terms.

    Args:
        comparison: Z3 comparison of the two sides.
        z3: Loaded `z3` module.

    Returns:
        Opaque atom of the comparison.
    """
    names = _collect_ast_vars(comparison, z3)
    return OpaqueAtom(OpaqueKind.DIFF_OVERFLOW, comparison.sexpr(), names, True, comparison.get_id())


def classify_assertions(assertions: Sequence[Any], z3: Any | None = None) -> Classification:
    """Classify a sequence of Z3 boolean assertions into a syntactic fragment.

    Inlines `_Env.split` product variables (`p:k`), pushes negations inward via an
    iterative NNF walk, normalizes every relational predicate into a signed polynomial
    difference, and determines the primary `Fragment` bucket and orthogonal `Subtag`s.

    Args:
        assertions: Sequence of Z3 boolean expressions asserted on a solver.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        A `Classification` summarizing the primary fragment, subtags, and structural
        statistics of the query.
    """
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    split_defs, remaining = _extract_product_splits(assertions, z3)
    builder = _PolyBuilder(z3, split_defs)

    atoms: list[AtomicCheck] = []
    has_disjunction = False
    unknown_bool_ops = False

    rel_ops: Mapping[int, RelOp] = {
        z3.Z3_OP_EQ: RelOp.EQ,
        z3.Z3_OP_LT: RelOp.LT,
        z3.Z3_OP_LE: RelOp.LE,
        z3.Z3_OP_GT: RelOp.GT,
        z3.Z3_OP_GE: RelOp.GE,
    }

    # Explicit iterative NNF traversal: `(node, negated, is_top_level)`.
    stack: list[tuple[Any, bool, bool]] = [(a, False, True) for a in reversed(remaining)]
    while stack:
        node, neg, top = stack.pop()
        if not z3.is_app(node):
            # A quantifier.
            unknown_bool_ops = True
            continue
        kind = node.decl().kind()

        if kind in (z3.Z3_OP_TRUE, z3.Z3_OP_FALSE):
            continue
        if kind == z3.Z3_OP_NOT:
            stack.append((node.arg(0), not neg, top))
            continue
        if kind == z3.Z3_OP_AND:
            children = node.children()
            if neg:
                if len(children) > 1:
                    has_disjunction = True
                for ch in reversed(children):
                    stack.append((ch, True, False if len(children) > 1 else top))
            else:
                for ch in reversed(children):
                    stack.append((ch, False, top))
            continue
        if kind == z3.Z3_OP_OR:
            children = node.children()
            if not neg:
                if len(children) > 1:
                    has_disjunction = True
                for ch in reversed(children):
                    stack.append((ch, False, False if len(children) > 1 else top))
            else:
                for ch in reversed(children):
                    stack.append((ch, True, top))
            continue
        if kind == z3.Z3_OP_IMPLIES:
            a, b = node.children()
            if not neg:
                has_disjunction = True
                stack.append((b, False, False))
                stack.append((a, True, False))
            else:
                stack.append((b, True, top))
                stack.append((a, False, top))
            continue
        if kind == z3.Z3_OP_DISTINCT:
            children = node.children()
            if len(children) == 2:
                op = RelOp.EQ if neg else RelOp.NE
                lp = builder.build(children[0])
                rp = builder.build(children[1])
                diff = _poly_add(lp, rp, -1)
                if diff is None:
                    builder.poly_overflow = True
                    diff = _poly_atom(_difference_overflow(node, z3))
                atoms.append(_classify_atom(diff, op, is_top_level=top))
            else:
                if neg:
                    has_disjunction = True
                pair_op = RelOp.EQ if neg else RelOp.NE
                for i in range(len(children)):
                    for j in range(i + 1, len(children)):
                        lp = builder.build(children[i])
                        rp = builder.build(children[j])
                        diff = _poly_add(lp, rp, -1)
                        if diff is None:
                            builder.poly_overflow = True
                            diff = _poly_atom(_difference_overflow(node, z3))
                        atoms.append(_classify_atom(diff, pair_op, is_top_level=(top and not neg)))
            continue
        if kind in rel_ops:
            lhs, rhs = node.children()
            # Handle boolean equality (`iff`) vs integer comparison.
            if kind == z3.Z3_OP_EQ and z3.is_bool(lhs):
                has_disjunction = True
                stack.append((lhs, False, False))
                stack.append((rhs, False, False))
                continue
            op = _NEGATE_OP[rel_ops[kind]] if neg else rel_ops[kind]
            lp = builder.build(lhs)
            rp = builder.build(rhs)
            diff = _poly_add(lp, rp, -1)
            if diff is None:
                builder.poly_overflow = True
                diff = _poly_atom(_difference_overflow(node, z3))
            atoms.append(_classify_atom(diff, op, is_top_level=top))
            continue

        unknown_bool_ops = True

    all_vars: set[VarAtom] = set()
    max_degree = 0
    max_const_bits = 0
    has_power_gt1 = False
    has_strict_offset_pm1 = False

    mdo_nl_atoms: list[AtomicCheck] = []
    additive_lia_atoms: list[AtomicCheck] = []
    mixed_nl_atoms: list[AtomicCheck] = []
    pure_bound_atoms: list[AtomicCheck] = []

    for atom in atoms:
        all_vars.update(atom.variables)

    effective_atoms = list(drop_trivial_nonneg_atoms(atoms))

    has_floor = False
    has_mod = False
    nonlinear_in_floor = False
    nonlinear_in_mod = False
    for atom in effective_atoms:
        max_degree = max(max_degree, atom.degree)
        max_const_bits = max(max_const_bits, _poly_max_const_bits(atom.diff))
        hf, hm, nlf, nlm = _scan_poly_divmod(atom.diff)
        has_floor = has_floor or hf
        has_mod = has_mod or hm
        nonlinear_in_floor = nonlinear_in_floor or nlf
        nonlinear_in_mod = nonlinear_in_mod or nlm
        if _poly_has_power_gt1(atom.diff):
            has_power_gt1 = True
        if atom.used_strict_offset_pm1:
            has_strict_offset_pm1 = True

        if atom.is_lia:
            if atom.is_pure_bound_or_cmp:
                pure_bound_atoms.append(atom)
            else:
                additive_lia_atoms.append(atom)
        elif atom.is_mdo:
            mdo_nl_atoms.append(atom)
        else:
            mixed_nl_atoms.append(atom)

    nl_atoms = [*mdo_nl_atoms, *mixed_nl_atoms]
    dim_vars = {v for v in all_vars if v.kind in (VarKind.DIM, VarKind.QUOTIENT, VarKind.OTHER)}
    idx_vars = {v for v in all_vars if v.kind == VarKind.LAYOUT_IDX}
    any_vars = {v for v in all_vars if v.kind == VarKind.ANY}

    nl_vars: set[VarAtom] = set()
    for a in nl_atoms:
        nl_vars.update(a.variables)
    univariate_nl = bool(nl_atoms) and len(nl_vars) == 1
    quadratic_only = bool(nl_atoms) and max_degree <= 2

    all_bounded, max_ub = _infer_upper_bounds(atoms, all_vars)

    subtags: list[Subtag] = []
    if unknown_bool_ops:
        subtags.append(Subtag.UNKNOWN_BOOL_OP)
    if builder.poly_overflow:
        subtags.append(Subtag.POLY_OVERFLOW)
    if has_floor:
        subtags.append(Subtag.HAS_FLOOR)
    if has_mod:
        subtags.append(Subtag.HAS_MOD)
    if nonlinear_in_floor:
        subtags.append(Subtag.NONLINEAR_IN_FLOOR)
    if nonlinear_in_mod:
        subtags.append(Subtag.NONLINEAR_IN_MOD)
    if builder.nonconst_divmod:
        subtags.append(Subtag.NONCONST_DIVMOD)
    if has_power_gt1:
        subtags.append(Subtag.HAS_POWER_GT1)
    if has_strict_offset_pm1:
        subtags.append(Subtag.STRICT_OFFSET_PM1)
    if split_defs:
        subtags.append(Subtag.HAS_PRODUCT_SPLIT)
    if any_vars:
        subtags.append(Subtag.HAS_ANY_DIM)
    if has_disjunction:
        subtags.append(Subtag.HAS_DISJUNCTION)
    if univariate_nl:
        subtags.append(Subtag.UNIVARIATE_NL)
    if quadratic_only:
        subtags.append(Subtag.QUADRATIC_ONLY)
    if all_bounded and nl_atoms:
        subtags.append(Subtag.FINITE_DOMAIN_NL)
    if any(_has_disguised_factored_product(a.diff) for a in mixed_nl_atoms):
        subtags.append(Subtag.DISGUISED_FACTORED_PRODUCT)
    elif any(_poly_has_common_atom_factor(a.diff) for a in mixed_nl_atoms):
        subtags.append(Subtag.HAS_COMMON_MONOMIAL_FACTOR)

    # Determine primary bucket.
    bucket: Fragment
    if not nl_atoms:
        bucket = Fragment.QF_LIA
    elif idx_vars and _is_layout_bilinear(nl_atoms, idx_vars):
        bucket = Fragment.LAYOUT_BILINEAR
        if len(idx_vars) <= 2:
            subtags.append(Subtag.LAYOUT_1D_OR_PAIR)
        dim_only_nl = [a for a in nl_atoms if not (a.variables & idx_vars)]
        if dim_only_nl:
            subtags.append(Subtag.LAYOUT_WITH_NL_DIMS)
    elif not mixed_nl_atoms and not additive_lia_atoms:
        bucket = Fragment.QF_MDO
    elif not mixed_nl_atoms:
        # Pure LIA atoms + pure MDO nonlinear atoms: analyze coupling graph.
        coupling = _analyze_lia_mdo_coupling(additive_lia_atoms, mdo_nl_atoms, pure_bound_atoms)
        if coupling == CouplingKind.DECOUPLED:
            bucket = Fragment.STRATIFIED_LIA_MDO
            subtags.append(Subtag.DECOUPLED_LIA_MDO)
        elif coupling == CouplingKind.SINGLE_VAR_INTERFACE:
            bucket = Fragment.STRATIFIED_LIA_MDO
            subtags.append(Subtag.SINGLE_VAR_INTERFACE)
        elif len(mdo_nl_atoms) == 1:
            bucket = Fragment.MIXED_POLY_SINGLE_NL
            subtags.append(Subtag.SINGLE_MDO_WITH_LIA_COUPLING)
        else:
            bucket = Fragment.CYCLIC_NIA
            subtags.append(Subtag.LIA_MDO_CYCLE)
    elif len(nl_atoms) == 1:
        bucket = Fragment.MIXED_POLY_SINGLE_NL
    else:
        bucket = Fragment.CYCLIC_NIA

    return Classification(
        bucket=bucket,
        subtags=tuple(sorted(set(subtags))),
        num_vars=len(all_vars),
        num_dim_vars=len(dim_vars),
        num_idx_vars=len(idx_vars),
        num_any_vars=len(any_vars),
        num_product_splits=len(split_defs),
        num_atoms=len(effective_atoms),
        num_nl_atoms=len(nl_atoms),
        num_mdo_nl_atoms=len(mdo_nl_atoms),
        num_additive_lia_atoms=len(additive_lia_atoms),
        num_mixed_nl_atoms=len(mixed_nl_atoms),
        max_degree=max_degree,
        max_const_bits=max_const_bits,
        has_floor=has_floor,
        has_mod=has_mod,
        nonlinear_in_floor=nonlinear_in_floor,
        nonlinear_in_mod=nonlinear_in_mod,
        nonconst_divmod=builder.nonconst_divmod,
        has_power_gt1=has_power_gt1,
        has_disjunction=has_disjunction,
        has_strict_offset_pm1=has_strict_offset_pm1,
        univariate_nl=univariate_nl,
        quadratic_only=quadratic_only,
        all_vars_upper_bounded=all_bounded,
        max_inferred_upper_bound=max_ub,
        poly_overflow=builder.poly_overflow,
    )


def _is_layout_bilinear(nl_atoms: Sequence[AtomicCheck], idx_vars: set[VarAtom]) -> bool:
    """Check whether nonlinear terms involving layout index variables stay linear in those indices.

    Args:
        nl_atoms: All nonlinear atomic predicates in the query.
        idx_vars: Set of layout index variables (`VarKind.LAYOUT_IDX`).

    Returns:
        `True` if at least one nonlinear monomial multiplies an index variable by a
        symbolic factor, no monomial has degree >= 2 in `idx_vars`, and no index
        variable appears inside a `FloorAtom` or `ModAtom`.
    """
    uses_idx_nl = False
    for atom in nl_atoms:
        for mono in atom.diff:
            idx_count = sum(1 for a in mono if isinstance(a, VarAtom) and a in idx_vars)
            if idx_count > 1:
                return False
            if idx_count == 1 and len(mono) >= 2:
                uses_idx_nl = True
            for a in mono:
                if isinstance(a, (FloorAtom, ModAtom)):
                    inner_vars: set[VarAtom] = set()
                    _poly_vars(_poly_thaw(a.inner), inner_vars)
                    if inner_vars & idx_vars:
                        return False
    return uses_idx_nl


def _analyze_lia_mdo_coupling(
    additive_lia: Sequence[AtomicCheck],
    mdo_nl: Sequence[AtomicCheck],
    pure_bounds: Sequence[AtomicCheck],
) -> CouplingKind:
    """Classify the variable-interface coupling between additive LIA and nonlinear MDO atoms.

    Closes the MDO variable set under two-variable pure comparisons (such as `q == p`),
    adds every pure bound/comparison outside that closure to the LIA-side component
    graph so private-variable comparisons (such as `z1 == z2` or `h < w`) properly merge
    components, and counts how many MDO-closure variables each LIA component touches.

    Args:
        additive_lia: Additive or floor-containing `QF_LIA` atomic predicates.
        mdo_nl: Nonlinear `QF_MDO` atomic predicates.
        pure_bounds: Pure bounds and two-variable comparisons shared by LIA and MDO.

    Returns:
        `CouplingKind.DECOUPLED` if no LIA component touches the MDO closure,
        `CouplingKind.SINGLE_VAR_INTERFACE` if every LIA component touches at most
        one MDO variable, or `CouplingKind.CYCLIC` if any component couples two or more.
    """
    # Close MDO variables under 2-variable pure comparison/equality constraints (e.g. `q == p`).
    mdo_vars: set[VarAtom] = set()
    for atom in mdo_nl:
        mdo_vars.update(atom.variables)

    pair_adj: dict[VarAtom, set[VarAtom]] = defaultdict(set)
    for atom in pure_bounds:
        if len(atom.variables) == 2:
            u, v = tuple(atom.variables)
            pair_adj[u].add(v)
            pair_adj[v].add(u)

    queue = list(mdo_vars)
    while queue:
        cur = queue.pop()
        for nxt in pair_adj.get(cur, ()):
            if nxt not in mdo_vars:
                mdo_vars.add(nxt)
                queue.append(nxt)

    # Every pure bound/comparison outside `mdo_vars` belongs to the LIA component graph,
    # so comparisons between private variables cannot silently link separate components.
    outside_bounds = [atom for atom in pure_bounds if not atom.variables.issubset(mdo_vars)]
    lia_atoms = [*additive_lia, *outside_bounds]

    # Connected components of LIA-side atoms by shared variables.
    var_to_atoms: dict[VarAtom, list[int]] = defaultdict(list)
    for idx, atom in enumerate(lia_atoms):
        for v in atom.variables:
            var_to_atoms[v].append(idx)

    visited: set[int] = set()
    any_interface = False
    for start in range(len(lia_atoms)):
        if start in visited:
            continue
        comp_vars: set[VarAtom] = set()
        stack = [start]
        visited.add(start)
        while stack:
            ci = stack.pop()
            for v in lia_atoms[ci].variables:
                comp_vars.add(v)
                for nb in var_to_atoms[v]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        iface = comp_vars & mdo_vars
        if len(iface) >= 2:
            return CouplingKind.CYCLIC
        if len(iface) == 1:
            any_interface = True

    return CouplingKind.SINGLE_VAR_INTERFACE if any_interface else CouplingKind.DECOUPLED


def _is_smt_int_literal(expr: Any, z3: Any) -> bool:
    """Return whether a Z3 integer expression is a numeral or negated numeral.

    Args:
        expr: Z3 AST expression to inspect.
        z3: Loaded `z3` module.

    Returns:
        `True` if `expr` is an integer literal `k` or unary negation `(- k)`.
    """
    if z3.is_int_value(expr):
        return True
    return bool(
        expr.decl().kind() == z3.Z3_OP_UMINUS
        and len(expr.children()) == 1
        and z3.is_int_value(expr.arg(0))
    )


def smt_logic_for_assertions(assertions: Sequence[Any], z3: Any | None = None) -> SmtLogic:
    """Choose the tightest valid SMT-LIB2 logic (`QF_LIA` or `QF_NIA`) from raw assertion syntax.

    Returns `SmtLogic.QF_LIA` only when no term anywhere in `assertions` (including
    trivial non-negative guards skipped by `classify_assertions`) multiplies two
    non-numeral terms, uses integer exponentiation, or divides/mods by a non-constant
    or zero divisor.

    Args:
        assertions: Sequence of Z3 boolean assertions to inspect.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        `SmtLogic.QF_LIA` if the raw syntax is purely linear, else `SmtLogic.QF_NIA`.
    """
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    seen: set[int] = set()
    stack: list[Any] = list(assertions)
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        kind = node.decl().kind()
        children = node.children()
        if kind == z3.Z3_OP_MUL:
            non_lit = sum(1 for ch in children if not _is_smt_int_literal(ch, z3))
            if non_lit >= 2:
                return SmtLogic.QF_NIA
        elif kind == z3.Z3_OP_POWER:
            return SmtLogic.QF_NIA
        elif kind in (z3.Z3_OP_IDIV, z3.Z3_OP_MOD, z3.Z3_OP_REM):
            if len(children) != 2 or not _is_smt_int_literal(children[1], z3):
                return SmtLogic.QF_NIA
            divisor = children[1]
            if z3.is_int_value(divisor) and divisor.as_long() == 0:
                return SmtLogic.QF_NIA
        stack.extend(children)
    return SmtLogic.QF_LIA


def smt_logic_for_smt2(smt2_text: str, z3: Any | None = None) -> SmtLogic:
    """Choose `SmtLogic.QF_LIA` or `SmtLogic.QF_NIA` directly from SMT-LIB2 script text.

    Strips header directives (`;`, `set-logic`, `set-info`, `check-sat`), parses the
    declarations and assertions in a fresh Z3 context, and checks the parsed AST via
    `smt_logic_for_assertions`.

    Args:
        smt2_text: Raw SMT-LIB2 script text (with or without headers).
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        `SmtLogic.QF_LIA` if the parsed assertions contain no nonlinear term, else
        `SmtLogic.QF_NIA`.
    """
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    clean = "\n".join(
        ln
        for ln in smt2_text.splitlines()
        if not ln.lstrip().startswith((";", "(set-logic", "(set-info", "(check-sat"))
    )
    parsed = list(z3.parse_smt2_string(clean, ctx=z3.Context()))
    return smt_logic_for_assertions(parsed, z3=z3)


def assertions_to_smt2(
    assertions: Sequence[Any],
    *,
    ctx: Any,
    logic: SmtLogic | str = SmtLogic.QF_NIA,
    status: SmtStatus | str = SmtStatus.UNKNOWN,
    comments: Iterable[str] = (),
    z3: Any | None = None,
) -> tuple[str, str]:
    """Serialize Z3 assertions to canonical SMT-LIB2 and compute a body deduplication digest.

    Args:
        assertions: Sequence of Z3 boolean assertions belonging to `ctx`.
        ctx: Z3 `Context` owning `assertions`.
        logic: SMT-LIB2 logic header (`SmtLogic.QF_LIA` or `SmtLogic.QF_NIA`).
        status: SMT-LIB2 `:status` annotation (`SmtStatus.SAT`, `UNSAT`, or `UNKNOWN`).
        comments: Optional metadata comment lines prepended without leading `; `.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        A pair `(smt2_text, sha256_body)` where `smt2_text` is the complete standalone
        SMT-LIB2 script and `sha256_body` is the hex SHA-256 digest of the declarations
        and assertions alone (independent of comments, logic, or status metadata).
    """
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    solver = z3.SimpleSolver(ctx=ctx)
    solver.add(*assertions)
    raw = solver.to_smt2()

    body_lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith(";"):
            continue
        if stripped.startswith("(set-info :status"):
            continue
        body_lines.append(line)
    body = "\n".join(body_lines).strip() + "\n"
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()

    header: list[str] = [f"; {c}" for c in comments]
    header.append(f"(set-logic {logic})")
    header.append(f"(set-info :status {status})")
    return "\n".join(header) + "\n" + body, digest

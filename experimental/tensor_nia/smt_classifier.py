"""Syntactic fragment classifier and canonical SMT-LIB2 serializer for Z3 integer queries.

Classifies Z3 assertions emitted by `shaperules._smt` into mathematically
grounded fragments of quantifier-free integer arithmetic:

- `QF_LIA`: Pure linear integer arithmetic with constant `div`/`mod`.
- `QF_MDO`: Pure multiplicative-divisibility-order arithmetic over non-negative
  integers (`prod x_i op c * prod y_j`, constant bounds, constant divisibility
  of monomials, including exact `±1` integer encodings of strict inequalities).
- `Stratified_LIA_MDO`: Pure LIA atoms and pure MDO atoms with no `* -> + -> *`
  coupling (every additive LIA component intersects the multiplicative variable
  closure in at most one variable).
- `Layout_Bilinear`: Nonlinear layout overlap / in-place queries that are
  linear in bounded index variables (`i:k`, `j:k`) with symbolic strides.
- `Mixed_Poly_Single_NL`: Exactly one nonlinear mixed polynomial/floor/mod
  atom (or one MDO atom coupled to an additive LIA component).
- `Cyclic_NIA`: Multiple coupled nonlinear atoms with additive mixing
  (Hilbert's 10th Problem territory).
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Fragment = Literal[
    "QF_LIA",
    "QF_MDO",
    "Stratified_LIA_MDO",
    "Layout_Bilinear",
    "Mixed_Poly_Single_NL",
    "Cyclic_NIA",
]

ALL_FRAGMENTS: tuple[Fragment, ...] = (
    "QF_LIA",
    "QF_MDO",
    "Stratified_LIA_MDO",
    "Layout_Bilinear",
    "Mixed_Poly_Single_NL",
    "Cyclic_NIA",
)

VarKind = Literal["dim", "any", "layout_idx", "split", "quotient", "other"]

_MAX_POLY_TERMS = 512

_FLIP_OP: Mapping[str, str] = {
    "==": "==",
    "!=": "!=",
    "<": ">",
    "<=": ">=",
    ">": "<",
    ">=": "<=",
}

_NEGATE_OP: Mapping[str, str] = {
    "==": "!=",
    "!=": "==",
    "<": ">=",
    "<=": ">",
    ">": "<=",
    ">=": "<",
}


@dataclass(frozen=True, order=True)
class VarAtom:
    """An uninterpreted integer variable in a Z3 AST."""

    name: str
    kind: VarKind


@dataclass(frozen=True, order=True)
class FloorAtom:
    """Integer floor division `inner / div` by a positive integer constant."""

    inner: tuple[tuple[tuple[Atom, ...], int], ...]
    div: int


@dataclass(frozen=True, order=True)
class ModAtom:
    """Integer modulo `inner % mod` by a positive integer constant."""

    inner: tuple[tuple[tuple[Atom, ...], int], ...]
    mod: int


@dataclass(frozen=True, order=True)
class OpaqueAtom:
    """Fallback atom for non-constant div/mod, powers, or unexpanded subtrees."""

    kind: str
    repr_str: str
    var_names: tuple[str, ...]
    nonlinear: bool


Atom = VarAtom | FloorAtom | ModAtom | OpaqueAtom
Monomial = tuple[Atom, ...]
Poly = dict[Monomial, int]


def classify_var_kind(name: str) -> VarKind:
    """Classify a Z3 Int variable name using `shaperules._smt` naming conventions."""
    if name.startswith("p:"):
        return "split"
    if name.startswith("a:"):
        return "any"
    if name.startswith(("v: i:", "v: j:", "i:", "j:", "wi:", "wj:")):
        return "layout_idx"
    if name.startswith("v:"):
        if " /" in name:
            return "quotient"
        return "dim"
    return "other"


def _poly_freeze(poly: Poly) -> tuple[tuple[Monomial, int], ...]:
    return tuple(
        sorted(
            ((m, c) for m, c in poly.items() if c != 0),
            key=lambda item: (tuple(_atom_sort_key(a) for a in item[0]), item[1]),
        )
    )


def _poly_thaw(frozen: tuple[tuple[Monomial, int], ...]) -> Poly:
    return dict(frozen)


def _poly_const(c: int) -> Poly:
    return {(): c} if c != 0 else {}


def _poly_atom(atom: Atom) -> Poly:
    return {(atom,): 1}


def _poly_add(a: Poly, b: Poly, sign: int = 1) -> Poly | None:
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
    return {m: -c for m, c in a.items()}


def _poly_mul(a: Poly, b: Poly) -> Poly | None:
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
    if isinstance(atom, VarAtom):
        return (0, atom.name, atom.kind)
    if isinstance(atom, FloorAtom):
        return (1, atom.div, tuple((tuple(_atom_sort_key(a) for a in m), c) for m, c in atom.inner))
    if isinstance(atom, ModAtom):
        return (2, atom.mod, tuple((tuple(_atom_sort_key(a) for a in m), c) for m, c in atom.inner))
    return (3, atom.kind, atom.repr_str)


def _poly_vars(poly: Poly, out: set[VarAtom]) -> None:
    for mono in poly:
        for atom in mono:
            _atom_vars(atom, out)


def _atom_vars(atom: Atom, out: set[VarAtom]) -> None:
    if isinstance(atom, VarAtom):
        out.add(atom)
    elif isinstance(atom, (FloorAtom, ModAtom)):
        _poly_vars(_poly_thaw(atom.inner), out)
    else:
        for name in atom.var_names:
            out.add(VarAtom(name, classify_var_kind(name)))


def _poly_max_const_bits(poly: Poly) -> int:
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
    """Return `(has_floor, has_mod, nonlinear_in_floor, nonlinear_in_mod)` over surviving atoms."""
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


def _poly_has_power_gt1(poly: Poly) -> bool:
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
    return all(isinstance(a, VarAtom) for a in mono)


def _is_pure_var_poly(poly: Poly) -> bool:
    return all(_is_pure_var_mono(m) for m in poly)


def _poly_has_common_atom_factor(poly: Poly) -> bool:
    """Whether a multi-term polynomial shares at least one non-constant atom across every term."""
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
    """Whether a 4-term polynomial `a*x*y + b*x + c*y + d` factors as `(p*x + q)*(r*y + s)`."""
    if len(poly) != 4:
        return False
    # Check `a*d == b*c` on the 2-atom bilinear form after dividing out any common factor.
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
    """Whether one side of a comparison is a monomial, a monomial*linear product, or a 2-factor bilinear product."""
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
    """Whether a multi-term nonlinear polynomial factors as a product of monomials and linear terms."""
    if len(poly) < 2:
        return False
    # Check whole polynomial (and ignoring a `±1` strict-offset constant, as in `B*C*(qH-1)*(qW-1) - 1 >= 0`).
    if _is_factored_side(poly):
        return True
    if poly.get((), 0) in (1, -1):
        no_const = {m: c for m, c in poly.items() if m}
        if len(no_const) >= 2 and _is_factored_side(no_const):
            return True
    # Check positive-terms side vs negative-terms side (e.g. `2*a^2*x*y + 2*a*x*y == a*c^2`).
    pos_side: Poly = {m: c for m, c in poly.items() if c > 0}
    neg_side: Poly = {m: -c for m, c in poly.items() if c < 0}
    if pos_side and neg_side and (len(pos_side) >= 2 or len(neg_side) >= 2):
        if _is_factored_side(pos_side) and _is_factored_side(neg_side):
            return True
    return False


def _collect_ast_vars(expr: Any, z3: Any) -> tuple[str, ...]:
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
    """Fallback structural check for variable-variable multiplication."""
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        kind = node.decl().kind()
        if kind == z3.Z3_OP_MUL:
            non_const = sum(1 for ch in node.children() if not z3.is_int_value(ch))
            if non_const >= 2:
                return True
        elif kind == z3.Z3_OP_POWER:
            return True
        stack.extend(node.children())
    return False


def _extract_product_splits(assertions: Sequence[Any], z3: Any) -> tuple[dict[str, Any], list[Any]]:
    """Extract `p:k == expr` product-splitting definitions inserted by `_smt._Env.split`."""
    flat: list[Any] = []
    stack = list(reversed(assertions))
    while stack:
        node = stack.pop()
        if node.decl().kind() == z3.Z3_OP_AND:
            stack.extend(reversed(node.children()))
        else:
            flat.append(node)

    split_defs: dict[str, Any] = {}
    remaining: list[Any] = []
    for a in flat:
        if a.decl().kind() == z3.Z3_OP_EQ:
            lhs, rhs = a.children()
            if z3.is_const(lhs) and lhs.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                lname = lhs.decl().name()
                if lname.startswith("p:") and lname not in split_defs:
                    split_defs[lname] = rhs
                    continue
            if z3.is_const(rhs) and rhs.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                rname = rhs.decl().name()
                if rname.startswith("p:") and rname not in split_defs:
                    split_defs[rname] = lhs
                    continue
        remaining.append(a)
    return split_defs, remaining


class _PolyBuilder:
    """Converts Z3 integer expressions into canonical polynomials, inlining `p:k` splits."""

    def __init__(self, z3: Any, split_defs: Mapping[str, Any]) -> None:
        self.z3 = z3
        self.split_defs = split_defs
        self._cache: dict[int, Poly] = {}
        self._inlining: set[str] = set()
        self.has_floor = False
        self.has_mod = False
        self.nonlinear_in_floor = False
        self.nonlinear_in_mod = False
        self.nonconst_divmod = False
        self.poly_overflow = False

    def build(self, expr: Any) -> Poly:
        nid = expr.get_id()
        cached = self._cache.get(nid)
        if cached is not None:
            return cached
        res = self._build_uncached(expr)
        self._cache[nid] = res
        return res

    def _opaque(self, kind: str, expr: Any, *, nonlinear: bool | None = None) -> Poly:
        nl = _ast_has_nonlinear_mul(expr, self.z3) if nonlinear is None else nonlinear
        return _poly_atom(OpaqueAtom(kind, expr.sexpr(), _collect_ast_vars(expr, self.z3), nl))

    def _build_uncached(self, expr: Any) -> Poly:
        z3 = self.z3
        kind = expr.decl().kind()
        if kind == z3.Z3_OP_ANUM:
            return _poly_const(expr.as_long())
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
                nxt = _poly_add(acc, self.build(ch), 1)
                if nxt is None:
                    self.poly_overflow = True
                    return self._opaque("add_overflow", expr, nonlinear=True)
                acc = nxt
            return acc
        if kind == z3.Z3_OP_SUB:
            children = expr.children()
            acc = self.build(children[0])
            for ch in children[1:]:
                nxt = _poly_add(acc, self.build(ch), -1)
                if nxt is None:
                    self.poly_overflow = True
                    return self._opaque("sub_overflow", expr, nonlinear=True)
                acc = nxt
            return acc
        if kind == z3.Z3_OP_MUL:
            acc = _poly_const(1)
            for ch in expr.children():
                nxt = _poly_mul(acc, self.build(ch))
                if nxt is None:
                    self.poly_overflow = True
                    return self._opaque("mul_overflow", expr, nonlinear=True)
                acc = nxt
            return acc
        if kind == z3.Z3_OP_IDIV:
            self.has_floor = True
            lhs, rhs = expr.children()
            if z3.is_int_value(rhs) and rhs.as_long() > 0:
                inner = self.build(lhs)
                if not _is_linear_poly(inner):
                    self.nonlinear_in_floor = True
                return _poly_atom(FloorAtom(_poly_freeze(inner), rhs.as_long()))
            self.nonconst_divmod = True
            return self._opaque("nonconst_idiv", expr, nonlinear=True)
        if kind in (z3.Z3_OP_MOD, z3.Z3_OP_REM):
            self.has_mod = True
            lhs, rhs = expr.children()
            if kind == z3.Z3_OP_MOD and z3.is_int_value(rhs) and rhs.as_long() > 0:
                inner = self.build(lhs)
                if not _is_linear_poly(inner):
                    self.nonlinear_in_mod = True
                return _poly_atom(ModAtom(_poly_freeze(inner), rhs.as_long()))
            self.nonconst_divmod = True
            return self._opaque("nonconst_mod", expr, nonlinear=True)
        if kind == z3.Z3_OP_POWER:
            base, exp = expr.children()
            if z3.is_int_value(exp) and 0 <= exp.as_long() <= 16:
                acc = _poly_const(1)
                bp = self.build(base)
                for _ in range(exp.as_long()):
                    nxt = _poly_mul(acc, bp)
                    if nxt is None:
                        self.poly_overflow = True
                        return self._opaque("pow_overflow", expr, nonlinear=True)
                    acc = nxt
                return acc
            return self._opaque("power", expr, nonlinear=True)
        return self._opaque(f"op_{kind}", expr)


@dataclass(frozen=True)
class AtomicCheck:
    """Normalized atomic relational predicate `diff op 0`."""

    diff: Poly
    op: str
    is_top_level: bool
    is_lia: bool
    is_mdo: bool
    is_pure_bound_or_cmp: bool
    is_nonlinear: bool
    used_strict_offset_pm1: bool
    variables: frozenset[VarAtom]
    degree: int


def _classify_atom(diff: Poly, op: str, *, is_top_level: bool) -> AtomicCheck:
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
        if const == 0 and op in ("==", "!="):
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
                (eff_const == 1 and eff_op in ("<=", ">"))
                or (eff_const == -1 and eff_op in (">=", "<"))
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


def _infer_upper_bounds(atoms: Sequence[AtomicCheck], all_vars: set[VarAtom]) -> tuple[bool, int | None]:
    """Propagate sound upper bounds from top-level conjuncts (assuming non-negative variables)."""
    nonneg: set[VarAtom] = set()
    pos: set[VarAtom] = set()
    upper: dict[VarAtom, int] = {}

    def tighten_upper(v: VarAtom, bound: int) -> bool:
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
        if op == ">=":
            lo = (rhs + c - 1) // c
            if lo >= 0:
                nonneg.add(v)
            if lo >= 1:
                pos.add(v)
        elif op == ">":
            lo = rhs // c + 1
            if lo >= 0:
                nonneg.add(v)
            if lo >= 1:
                pos.add(v)
        elif op == "<=":
            tighten_upper(v, rhs // c)
        elif op == "<":
            tighten_upper(v, (rhs - 1) // c)
        elif op == "==":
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
                if op in (">=", ">") and (rhs > 0 or (op == ">" and rhs >= 0)):
                    for a in mono:
                        assert isinstance(a, VarAtom)
                        if a not in pos:
                            pos.add(a)
                            nonneg.add(a)
                            changed = True
                elif op in ("<=", "<", "=="):
                    ub = rhs // c if op in ("<=", "==") else (rhs - 1) // c
                    if op == "==" and rhs > 0:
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
            if op in ("<=", "=="):
                directions.append((atom.diff, 0))
            if op == "<":
                directions.append((atom.diff, -1))
            if op in (">=", "=="):
                directions.append((_poly_neg(atom.diff), 0))
            if op == ">":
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
    """Complete syntactic classification and structural telemetry for one Z3 query."""

    bucket: Fragment
    subtags: tuple[str, ...] = field(default_factory=tuple)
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
        return {
            "bucket": self.bucket,
            "subtags": list(self.subtags),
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


def classify_assertions(assertions: Sequence[Any], z3: Any | None = None) -> Classification:
    """Classify a sequence of Z3 boolean assertions into a syntactic fragment."""
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    split_defs, remaining = _extract_product_splits(assertions, z3)
    builder = _PolyBuilder(z3, split_defs)

    atoms: list[AtomicCheck] = []
    has_disjunction = False
    unknown_bool_ops = False

    rel_ops = {
        z3.Z3_OP_EQ: "==",
        z3.Z3_OP_LT: "<",
        z3.Z3_OP_LE: "<=",
        z3.Z3_OP_GT: ">",
        z3.Z3_OP_GE: ">=",
    }

    # Explicit iterative NNF traversal: `(node, negated, is_top_level)`.
    stack: list[tuple[Any, bool, bool]] = [(a, False, True) for a in reversed(remaining)]
    while stack:
        node, neg, top = stack.pop()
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
                op = "==" if neg else "!="
                lp = builder.build(children[0])
                rp = builder.build(children[1])
                diff = _poly_add(lp, rp, -1)
                if diff is None:
                    builder.poly_overflow = True
                    diff = _poly_atom(
                        OpaqueAtom("diff_overflow", node.sexpr(), _collect_ast_vars(node, z3), True)
                    )
                atoms.append(_classify_atom(diff, op, is_top_level=top))
            else:
                if neg:
                    has_disjunction = True
                for i in range(len(children)):
                    for j in range(i + 1, len(children)):
                        lp = builder.build(children[i])
                        rp = builder.build(children[j])
                        diff = _poly_add(lp, rp, -1)
                        if diff is None:
                            builder.poly_overflow = True
                            diff = _poly_atom(
                                OpaqueAtom("diff_overflow", node.sexpr(), _collect_ast_vars(node, z3), True)
                            )
                        atoms.append(_classify_atom(diff, "==" if neg else "!=", is_top_level=(top and not neg)))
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
                diff = _poly_atom(
                    OpaqueAtom("diff_overflow", node.sexpr(), _collect_ast_vars(node, z3), True)
                )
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

    has_floor = False
    has_mod = False
    nonlinear_in_floor = False
    nonlinear_in_mod = False
    for atom in atoms:
        all_vars.update(atom.variables)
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
    dim_vars = {v for v in all_vars if v.kind in ("dim", "quotient", "other")}
    idx_vars = {v for v in all_vars if v.kind == "layout_idx"}
    any_vars = {v for v in all_vars if v.kind == "any"}

    nl_vars: set[VarAtom] = set()
    for a in nl_atoms:
        nl_vars.update(a.variables)
    univariate_nl = bool(nl_atoms) and len(nl_vars) == 1
    quadratic_only = bool(nl_atoms) and max_degree <= 2

    all_bounded, max_ub = _infer_upper_bounds(atoms, all_vars)

    subtags: list[str] = []
    if unknown_bool_ops:
        subtags.append("unknown_bool_op")
    if builder.poly_overflow:
        subtags.append("poly_overflow")
    if has_floor:
        subtags.append("has_floor")
    if has_mod:
        subtags.append("has_mod")
    if nonlinear_in_floor:
        subtags.append("nonlinear_in_floor")
    if nonlinear_in_mod:
        subtags.append("nonlinear_in_mod")
    if builder.nonconst_divmod:
        subtags.append("nonconst_divmod")
    if has_power_gt1:
        subtags.append("has_power_gt1")
    if has_strict_offset_pm1:
        subtags.append("strict_offset_pm1")
    if split_defs:
        subtags.append("has_product_split")
    if any_vars:
        subtags.append("has_any_dim")
    if has_disjunction:
        subtags.append("has_disjunction")
    if univariate_nl:
        subtags.append("univariate_nl")
    if quadratic_only:
        subtags.append("quadratic_only")
    if all_bounded and nl_atoms:
        subtags.append("finite_domain_nl")
    if any(_has_disguised_factored_product(a.diff) for a in mixed_nl_atoms):
        subtags.append("disguised_factored_product")
    elif any(_poly_has_common_atom_factor(a.diff) for a in mixed_nl_atoms):
        subtags.append("has_common_monomial_factor")

    # Determine primary bucket.
    bucket: Fragment
    if not nl_atoms:
        bucket = "QF_LIA"
    elif idx_vars and _is_layout_bilinear(nl_atoms, idx_vars):
        bucket = "Layout_Bilinear"
        if len(idx_vars) <= 2:
            subtags.append("layout_1d_or_pair")
        dim_only_nl = [a for a in nl_atoms if not (a.variables & idx_vars)]
        if dim_only_nl:
            subtags.append("layout_with_nl_dims")
    elif not mixed_nl_atoms and not additive_lia_atoms:
        bucket = "QF_MDO"
    elif not mixed_nl_atoms:
        # Pure LIA atoms + pure MDO nonlinear atoms: analyze coupling graph.
        coupling = _analyze_lia_mdo_coupling(additive_lia_atoms, mdo_nl_atoms, pure_bound_atoms)
        if coupling == "decoupled":
            bucket = "Stratified_LIA_MDO"
            subtags.append("decoupled_lia_mdo")
        elif coupling == "single_var_interface":
            bucket = "Stratified_LIA_MDO"
            subtags.append("single_var_interface")
        elif len(mdo_nl_atoms) == 1:
            bucket = "Mixed_Poly_Single_NL"
            subtags.append("single_mdo_with_lia_coupling")
        else:
            bucket = "Cyclic_NIA"
            subtags.append("lia_mdo_cycle")
    elif len(nl_atoms) == 1:
        bucket = "Mixed_Poly_Single_NL"
    else:
        bucket = "Cyclic_NIA"

    return Classification(
        bucket=bucket,
        subtags=tuple(sorted(set(subtags))),
        num_vars=len(all_vars),
        num_dim_vars=len(dim_vars),
        num_idx_vars=len(idx_vars),
        num_any_vars=len(any_vars),
        num_product_splits=len(split_defs),
        num_atoms=len(atoms),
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
    """Whether every nonlinear monomial involving layout index variables has degree <= 1 in them."""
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
) -> Literal["decoupled", "single_var_interface", "cyclic"]:
    """Determine whether additive LIA components couple >= 2 variables of the MDO closure."""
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

    # Connected components of additive LIA atoms by shared variables.
    var_to_atoms: dict[VarAtom, list[int]] = defaultdict(list)
    for idx, atom in enumerate(additive_lia):
        for v in atom.variables:
            var_to_atoms[v].append(idx)

    visited: set[int] = set()
    any_interface = False
    for start in range(len(additive_lia)):
        if start in visited:
            continue
        comp_vars: set[VarAtom] = set()
        stack = [start]
        visited.add(start)
        while stack:
            ci = stack.pop()
            for v in additive_lia[ci].variables:
                comp_vars.add(v)
                for nb in var_to_atoms[v]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        iface = comp_vars & mdo_vars
        if len(iface) >= 2:
            return "cyclic"
        if len(iface) == 1:
            any_interface = True

    return "single_var_interface" if any_interface else "decoupled"


def assertions_to_smt2(
    assertions: Sequence[Any],
    *,
    ctx: Any,
    logic: str = "QF_NIA",
    status: str = "unknown",
    comments: Iterable[str] = (),
    z3: Any | None = None,
) -> tuple[str, str]:
    """Serialize Z3 assertions to canonical SMT-LIB2 and return `(smt2_text, sha256_body)`.

    `sha256_body` hashes the normalized declaration + assertion body without
    comments or status metadata so structurally identical queries deduplicate.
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

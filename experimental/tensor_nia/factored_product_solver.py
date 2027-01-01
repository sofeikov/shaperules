"""Factored-product pre-pass: from polynomial atoms to a `QF_MDO` abstraction and an equivalent factored formula.

Implements section 4 of `experimental/tensor_nia/qf-mdo-spec.md`. `shaperules` expands products of sums, so a query
says `a*y + b*y < c` where it means `y * (a + b) < c`. `factor_query` recovers the products and returns:

- the *abstraction*, a `QF_MDO` formula that every solution of the query satisfies once each new name `f_L` has the
  value of its factor `L`. An unsatisfiable abstraction proves the query unsatisfiable (Theorem 4.1);
- the polynomial of each new name, and the equisatisfiable *factored formula* for a fallback solver;
- candidate models of the query from a model of the abstraction, each checked on the query with Python integers.

`solve_factored` runs the loop: abstraction, candidates, a few rounds in which the names inside factors get values,
the same for the query without replaced names, then the fallback. The solver of the abstraction is a parameter.

What keeps it sound:

- The query is read in negation normal form, so an atom is never under a negation. An atom that `QF_MDO` cannot say is
  replaced by *true*, which only adds solutions.
- Bounds of names and factors come from top-level conjuncts only. They hold in every branch of every disjunction.
- A factor gets a name only when it is proven not negative, and it is cancelled only when it is proven to be 1 or more.
- A name is replaced only by a term that a top-level equality gives it. This changes no solution.

For example, `2*a*a*x + 2*a*b*x == a*c` with `a >= 1, b >= 0` becomes `2*x*f == c` with `f >= a, f > b, f >= 1` and
`f = a + b`.
"""
from __future__ import annotations

import ctypes
import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from enum import StrEnum
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Protocol

from experimental.tensor_nia.qf_mdo_ir import (
    MdoComparison,
    MdoDivisibility,
    MonomialTerm,
    _factorize_int,
    _monomial_sort_key,
    _v_p,
    dominance_constraints_for_factor,
    factor_polynomial,
)
from experimental.tensor_nia.smt_classifier import (
    _NEGATE_OP,
    Atom,
    FloorAtom,
    ModAtom,
    Monomial,
    OpaqueAtom,
    OpaqueKind,
    Poly,
    RelOp,
    VarAtom,
    _collect_ast_vars,
    _extract_product_splits,
    _is_linear_poly,
    _poly_add,
    _poly_atom,
    _poly_const,
    _poly_freeze,
    _poly_mul,
    _poly_neg,
    _poly_thaw,
    _poly_vars,
    _PolyBuilder,
    classify_var_kind,
)

FrozenPoly = tuple[tuple[Monomial, int], ...]
"""Hashable form of a `Poly`, as `_poly_freeze` makes it."""

_PROPAGATION_ROUNDS = 16
"""Rounds of bound propagation. Bounds may grow for ever (`a > b, b > a`), so the number is fixed."""

_LARGEST_BOUND = 1 << 128
"""Largest bound propagation records. `a >= b*b, b >= a*a` would square the bounds in each round."""

_LINEAR_CHECKS = 48
"""`QF_LIA` checks spent on the lower bound of one factor."""

_LINEAR_RLIMIT = 400_000
"""Z3 resource units of one `QF_LIA` check. A check that needs more proves nothing."""

_LINEAR_FAILURES = 8
"""Number of `QF_LIA` checks that may prove nothing. After that many a query gets no more checks."""

_MAX_DEGREE = 512
"""Longest monomial. A chain of squared `p:k` names would otherwise double its length at each step."""

_MAX_ATOMS = 1 << 16
"""Most atoms that one multiplication of polynomials may write."""

_MAX_DIVIDED_ATOMS = 1 << 9
"""Most atoms in a floor or a remainder. A floor inside it counts as often as it occurs, since readers walk through
each occurrence: `t = (t*t + t) / 2` has three times the atoms at every step."""

_MAX_NESTING = 64
"""Most floors and remainders inside each other. Some functions recurse once per level."""

_MAX_MODULUS = 10**12
"""Largest modulus that is factored into primes."""

_MAX_UNKNOWN_SIGNS = 4
"""Largest number of factors of unknown sign in a product whose sign is split into cases."""

_MAX_CASES = 16
"""Largest number of cases into which one equality is split."""

_MAX_ALL_CASES = 256
"""Largest number of cases in all literals of a query, and of cases that are looked at for one literal."""

_REPLACEMENTS = 64
"""Largest number of names that are replaced by the terms that equalities give them."""

_CONSEQUENCE_ROUNDS = 4
"""Rounds in which equalities with few cases and products against constants give new literals."""

_MAX_FLOOR_NAMES = 32
"""Number of names from which on rows of floors use no new name. A floor inside a floor needs names at each level."""

_FIXED_BITS = 64
"""Largest value that `solve_factored` gives to a name inside a factor, in bits."""

_NUMERAL_BITS = 8192
"""Integers up to this size go to Z3 as decimal text, which Python limits to 4300 digits."""

_COEFFICIENT_BITS = 1 << 16
"""Longest coefficient that a product or a power may give. `p:k` names that square a constant double it each time."""

_VALUE_BITS = 4_000_000
"""Longest integer that the exact check writes out, as `MdoLimits.model_bits`."""

_EVALUATION_BITS = 4 * _VALUE_BITS
"""Bits of all integers together that one evaluation writes out."""


class FactoredVerdict(StrEnum):
    """Answer of `solve_factored`."""

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"


class FactoredStage(StrEnum):
    """What settled a query.

    `ABSTRACTION`: the abstraction has no solution. `MODEL`: a model of the abstraction gave a checked model of the
    query. `FIXED_FACTORS`: fixing the names inside factors gave the checked model or refuted every choice.
    `FALLBACK`: the fallback solver decided the factored formula. `OPEN`: nothing settled the query.
    """

    ABSTRACTION = "abstraction"
    MODEL = "model"
    FIXED_FACTORS = "fixed_factors"
    FALLBACK = "fallback"
    OPEN = "open"


class SolverAnswer(Protocol):
    """What a solver of the abstraction or of the factored formula returns."""

    @property
    def verdict(self) -> str:
        """Verdict, a string or a `StrEnum` member that reads `sat`, `unsat` or `unknown`.

        Returns:
            The verdict.
        """

    @property
    def model(self) -> Mapping[str, int] | None:
        """Model of a satisfiable query.

        Returns:
            Values by name, or `None` when there is no model.
        """


AssertionSolver = Callable[[Sequence[Any]], SolverAnswer]
"""A solver: takes Z3 assertions, read as a conjunction, and returns a verdict and a model."""


@dataclass(frozen=True)
class Answer:
    """Plain `SolverAnswer`.

    Attributes:
        verdict: The verdict.
        model: Values by name when the verdict is `SAT`, else `None`.
    """

    verdict: FactoredVerdict
    model: Mapping[str, int] | None = None


@dataclass(frozen=True)
class FactoredStats:
    """Size of one pre-pass.

    Attributes:
        atoms: Distinct atoms of the negation normal form.
        factored: Atoms whose `QF_MDO` form needed a factorization: a new name, a cancelled factor, or a sign rule.
        weakened: Atoms whose `QF_MDO` form says less than the atom.
        dropped: Atoms replaced by *true* because `QF_MDO` cannot say them.
        names: New names `f_L`.
    """

    atoms: int
    factored: int
    weakened: int
    dropped: int
    names: int


@dataclass(frozen=True)
class FactoredResult:
    """Answer of `solve_factored`.

    Attributes:
        verdict: `UNSAT` is a proof as far as the solvers are right, and `SAT` has a checked model.
        model: Value of every name of the query when the verdict is `SAT`, else `None`.
        stage: What settled the query.
        reason: One sentence on how the query was settled or why it stays open.
        rounds: Models of the abstraction that were looked at.
        stats: Size of the pre-pass of the query.
    """

    verdict: FactoredVerdict
    model: Mapping[str, int] | None
    stage: FactoredStage
    reason: str
    rounds: int
    stats: FactoredStats


# --------------------------------------------------------------------------------------------
# Exact evaluation of the original assertions. It shares no code with the pre-pass.
# --------------------------------------------------------------------------------------------


def _numeral_value(numeral: Any, z3: Any) -> int:
    """Read an integer numeral of any size.

    Python refuses to parse more than 4300 decimal digits, so large numerals are read in binary.

    Args:
        numeral: Z3 integer numeral.
        z3: Loaded `z3` module.

    Returns:
        Its value.
    """
    if z3.Z3_algebraic_sign(numeral.ctx_ref(), numeral.as_ast()) < 0:
        return -_numeral_value(z3.simplify(-numeral), z3)
    return int(numeral.as_binary_string(), 2)


def _numeral(value: int, z3: Any, ctx: Any) -> Any:
    """Make an integer numeral of any size.

    Args:
        value: The value.
        z3: Loaded `z3` module.
        ctx: Z3 context of the numeral.

    Returns:
        Z3 integer numeral.
    """
    if value.bit_length() <= _NUMERAL_BITS:
        return z3.IntVal(value, ctx)
    size = _NUMERAL_BITS // 8
    digits = abs(value).to_bytes(abs(value).bit_length() // 8 + 1, "little")
    base = z3.IntVal(1 << (_NUMERAL_BITS - 1), ctx) * 2
    magnitude = z3.IntVal(0, ctx)
    for start in reversed(range(0, len(digits), size)):
        digit = int.from_bytes(digits[start : start + size], "little")
        magnitude = z3.simplify(magnitude * base + z3.IntVal(digit, ctx))
    return z3.simplify(magnitude if value > 0 else -magnitude)


def _conjunction_value(values: Iterable[Any]) -> bool | None:
    """Conjunction of truth values, where `None` is a value nothing is known about.

    Args:
        values: Truth values or `None`.

    Returns:
        `False` if one value is false, else `None` if one is unknown, else `True`.
    """
    result: bool | None = True
    for value in values:
        if value is None:
            result = None
        elif not value:
            return False
    return result


def _negation_value(value: Any) -> bool | None:
    """Negation of a truth value, where `None` is a value nothing is known about.

    Args:
        value: Truth value or `None`.

    Returns:
        The opposite truth value, or `None`.
    """
    return None if value is None else not value


class _Lengths:
    """Limits the length of the integers that one evaluation writes out. Without it `3**x` could fill the memory."""

    def __init__(self) -> None:
        """Start an evaluation."""
        self._left = _EVALUATION_BITS

    def allow(self, bits: int) -> bool:
        """Charge a result before it is computed.

        Args:
            bits: Upper bound on the length of the result, in bits.

        Returns:
            Whether the result may be computed.
        """
        if bits > min(_VALUE_BITS, self._left):
            return False
        self._left -= bits
        return True


def _sum_value(terms: Sequence[int], lengths: _Lengths) -> int | None:
    """Add integers.

    Args:
        terms: The terms.
        lengths: Limit on the length of the results.

    Returns:
        The sum, or `None` when it may be too long.
    """
    longest = max((term.bit_length() for term in terms), default=0)
    return sum(terms) if lengths.allow(longest + len(terms).bit_length()) else None


def _product_value(factors: Sequence[int], lengths: _Lengths) -> int | None:
    """Multiply integers.

    Args:
        factors: The factors.
        lengths: Limit on the length of the results.

    Returns:
        The product, or `None` when it may be too long.
    """
    if 0 in factors:
        return 0
    product = 1
    for factor in factors:
        if not lengths.allow(product.bit_length() + factor.bit_length()):
            return None
        product *= factor
    return product


def _power_value(base: int, exponent: int, lengths: _Lengths) -> int | None:
    """Raise an integer to a power.

    Args:
        base: The base.
        exponent: The exponent.
        lengths: Limit on the length of the results.

    Returns:
        The power, or `None` when the exponent is negative or the power may be too long.
    """
    if exponent < 0:
        return None
    if abs(base) >= 2 and not lengths.allow(base.bit_length() * exponent):
        return None
    power: int = base**exponent
    return power


def _divmod_value(kind: int, dividend: int, divisor: int, z3: Any) -> int | None:
    """Value of `div`, `mod` or `rem` in Z3's meaning: the remainder of `mod` is never negative.

    Args:
        kind: `Z3_OP_IDIV`, `Z3_OP_MOD` or `Z3_OP_REM`.
        dividend: Left argument.
        divisor: Right argument.
        z3: Loaded `z3` module.

    Returns:
        The value, or `None` for a division by zero, which Z3 leaves open.
    """
    if divisor == 0:
        return None
    remainder = dividend % abs(divisor)
    if kind == z3.Z3_OP_IDIV:
        return (dividend - remainder) // divisor
    return remainder if kind == z3.Z3_OP_MOD or divisor > 0 else -remainder


def _node_value(kind: int, args: Sequence[Any], z3: Any, lengths: _Lengths) -> Any:
    """Apply one Z3 operator to Python values.

    Args:
        kind: Operator kind.
        args: Values of the arguments; `None` is a value nothing is known about.
        z3: Loaded `z3` module.
        lengths: Limit on the length of the results.

    Returns:
        The value, or `None` when it is open or too long, or when the operator is not supported.
    """
    if kind == z3.Z3_OP_AND:
        return _conjunction_value(args)
    if kind == z3.Z3_OP_OR:
        return _negation_value(_conjunction_value(_negation_value(arg) for arg in args))
    if kind == z3.Z3_OP_IMPLIES:
        return _negation_value(_conjunction_value((args[0], _negation_value(args[1]))))
    if kind == z3.Z3_OP_ITE:
        return None if args[0] is None else args[1] if args[0] else args[2]
    if any(arg is None for arg in args):
        return None
    if kind == z3.Z3_OP_NOT:
        return not args[0]
    if kind == z3.Z3_OP_XOR:
        return sum(args) % 2 == 1
    if kind == z3.Z3_OP_DISTINCT:
        return len(set(args)) == len(args)
    if kind == z3.Z3_OP_ADD:
        return _sum_value(args, lengths)
    if kind == z3.Z3_OP_MUL:
        return _product_value(args, lengths)
    if kind == z3.Z3_OP_SUB:
        return _sum_value([args[0], *(-arg for arg in args[1:])], lengths)
    if kind == z3.Z3_OP_UMINUS:
        return _sum_value([-args[0]], lengths)
    if kind == z3.Z3_OP_ABS:
        return _sum_value([abs(args[0])], lengths)
    if len(args) != 2:
        return None
    left, right = args
    if kind == z3.Z3_OP_POWER:
        return _power_value(left, right, lengths)
    if kind in (z3.Z3_OP_IDIV, z3.Z3_OP_MOD, z3.Z3_OP_REM):
        return _divmod_value(kind, left, right, z3) if lengths.allow(left.bit_length()) else None
    comparisons = {
        z3.Z3_OP_EQ: left == right,
        z3.Z3_OP_LT: left < right,
        z3.Z3_OP_LE: left <= right,
        z3.Z3_OP_GT: left > right,
        z3.Z3_OP_GE: left >= right,
    }
    return comparisons.get(kind)


def _leaf_value(node: Any, model: Mapping[str, int], z3: Any) -> Any:
    """Evaluate a constant or a name.

    Args:
        node: Z3 application without arguments.
        model: Values of names.
        z3: Loaded `z3` module.

    Returns:
        The value, or `None` for a name without a value and for every sort that is neither integer nor Boolean.
    """
    if z3.is_int_value(node):
        return _numeral_value(node, z3)
    kind = node.decl().kind()
    if kind == z3.Z3_OP_UNINTERPRETED:
        return model.get(node.decl().name()) if z3.is_int(node) or z3.is_bool(node) else None
    # `And()` is true and `Or()` is false. A real number, a bit vector and a string have no value here.
    return {z3.Z3_OP_TRUE: True, z3.Z3_OP_FALSE: False, z3.Z3_OP_AND: True, z3.Z3_OP_OR: False}.get(kind)


def _evaluate(roots: Sequence[Any], model: Mapping[str, int], z3: Any, lengths: _Lengths) -> list[Any]:
    """Evaluate Z3 integer terms and formulas at a point with Python integers.

    Args:
        roots: Z3 expressions, which the caller keeps alive.
        model: Values of names.
        z3: Loaded `z3` module.
        lengths: Limit on the length of the results.

    Returns:
        One value per root; `None` where the value is open, for example after a division by zero.
    """
    values: dict[int, Any] = {}
    declared: dict[str, int] = {}
    stack = [(root, False) for root in reversed(roots)]
    while stack:
        node, ready = stack.pop()
        key = node.get_id()
        if key in values:
            continue
        if not z3.is_app(node):
            values[key] = None
            continue
        if node.num_args() > 0 and not ready:
            stack.append((node, True))
            stack.extend((child, False) for child in node.children())
        elif node.num_args() > 0:
            args = [values[child.get_id()] for child in node.children()]
            values[key] = _node_value(node.decl().kind(), args, z3, lengths)
        elif node.decl().kind() == z3.Z3_OP_UNINTERPRETED and declared.setdefault(node.decl().name(), key) != key:
            # A second constant with the same name. The model does not say which of the two it means.
            values[key] = None
        else:
            values[key] = _leaf_value(node, model, z3)
    return [values[root.get_id()] for root in roots]


def satisfies(assertions: Sequence[Any], model: Mapping[str, int], z3: Any | None = None) -> bool:
    """Check a model on Z3 assertions with exact Python integers.

    This check is independent of the factorization: it walks the assertions as they were given.

    Args:
        assertions: Z3 Boolean expressions, read as a conjunction.
        model: Value of every name.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        Whether every assertion is true. A name without a value, a sort or an operator that is not supported, a
        division by zero and a number that is too long to write out all give `False` where they matter.
    """
    module = _load_z3(z3)
    return _conjunction_value(_evaluate(list(assertions), model, module, _Lengths())) is True


def _load_z3(z3: Any | None) -> Any:
    """Return the given `z3` module or import it.

    Args:
        z3: Loaded module or `None`.

    Returns:
        The `z3` module.
    """
    if z3 is None:
        import z3 as z3_mod

        return z3_mod
    return z3


# --------------------------------------------------------------------------------------------
# Atoms `poly >= 0`, `poly == 0`, `poly != 0` and the negation normal form
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Literal:
    """Atom `poly op 0`.

    Attributes:
        poly: Polynomial whose non-constant coefficients have no common divisor.
        op: `RelOp.GE`, `RelOp.EQ` or `RelOp.NE`.
    """

    poly: FrozenPoly
    op: RelOp


def _normalize(poly: Poly, op: RelOp) -> _Literal | bool:
    """Bring `poly op 0` into the form of `_Literal`, exactly over the integers.

    Args:
        poly: Left side.
        op: Any relational operator.

    Returns:
        The literal, or its truth value when the polynomial is constant or no integer point fits.
    """
    if op in (RelOp.LE, RelOp.LT):
        poly = _poly_neg(poly)
        op = RelOp.GE if op is RelOp.LE else RelOp.GT
    terms = {mono: coeff for mono, coeff in poly.items() if mono and coeff != 0}
    constant = poly.get((), 0) - (1 if op is RelOp.GT else 0)
    op = RelOp.GE if op is RelOp.GT else op
    if not terms:
        return constant >= 0 if op is RelOp.GE else (constant == 0) == (op is RelOp.EQ)
    content = math.gcd(*terms.values())
    if op is not RelOp.GE:
        if constant % content != 0:
            return op is RelOp.NE
        if terms[min(terms, key=_monomial_sort_key)] < 0:
            content = -content
    reduced = {mono: coeff // content for mono, coeff in terms.items()}
    # For `>=` the floor is exact: the terms sum to a multiple of the content.
    if constant // content != 0:
        reduced[()] = constant // content
    return _Literal(_poly_freeze(reduced), op)


class _Shape(StrEnum):
    """Kind of a node of the negation normal form."""

    TRUE = "true"
    FALSE = "false"
    LITERAL = "literal"
    UNREADABLE = "unreadable"
    AND = "and"
    OR = "or"


@dataclass(frozen=True, eq=False)
class _Formula:
    """Node of a negation normal form. Nodes are shared and compared by identity.

    Attributes:
        shape: Kind of the node. `UNREADABLE` is a formula the pre-pass has no literal for.
        literal: The atom of a `LITERAL` node.
        children: Arguments of an `AND` or `OR` node.
    """

    shape: _Shape
    literal: _Literal | None = None
    children: tuple[_Formula, ...] = ()


_TRUE = _Formula(_Shape.TRUE)
_FALSE = _Formula(_Shape.FALSE)


def _both(children: Iterable[_Formula]) -> _Formula:
    """Conjunction of formulas, with constants folded and nested conjunctions flattened.

    Args:
        children: The conjuncts.

    Returns:
        The conjunction.
    """
    kept: dict[_Formula, None] = {}
    for child in children:
        if child.shape is _Shape.FALSE:
            return _FALSE
        if child.shape is _Shape.AND:
            kept.update(dict.fromkeys(child.children))
        elif child.shape is not _Shape.TRUE:
            kept[child] = None
    if len(kept) <= 1:
        return next(iter(kept), _TRUE)
    return _Formula(_Shape.AND, children=tuple(kept))


def _either(children: Iterable[_Formula]) -> _Formula:
    """Disjunction of formulas, with constants folded and nested disjunctions flattened.

    Args:
        children: The disjuncts.

    Returns:
        The disjunction.
    """
    kept: dict[_Formula, None] = {}
    for child in children:
        if child.shape is _Shape.TRUE:
            return _TRUE
        if child.shape is _Shape.OR:
            kept.update(dict.fromkeys(child.children))
        elif child.shape is not _Shape.FALSE:
            kept[child] = None
    if len(kept) <= 1:
        return next(iter(kept), _FALSE)
    return _Formula(_Shape.OR, children=tuple(kept))


_Pair = tuple[_Formula, _Formula]
"""Negation normal forms of a formula and of its negation."""


def _exclusive(left: _Pair, right: _Pair) -> _Pair:
    """Exclusive disjunction of two formulas given with their negations.

    Args:
        left: First formula.
        right: Second formula.

    Returns:
        `left xor right` and its negation.
    """
    return (
        _either((_both((left[0], right[1])), _both((left[1], right[0])))),
        _either((_both((left[0], right[0])), _both((left[1], right[1])))),
    )


def _atom_count(poly: Poly, depth: int = 0) -> int:
    """Count the monomials and the atoms of a polynomial, also those inside floors and remainders.

    Args:
        poly: The polynomial.
        depth: Number of floors and remainders around it.

    Returns:
        The count, or any number above `_MAX_ATOMS` when there are more or when floors are nested too deeply.
    """
    count = 0
    stack: list[tuple[Iterable[Monomial], int]] = [(poly, depth)]
    while stack:
        monomials, level = stack.pop()
        for mono in monomials:
            count += 1 + len(mono)
            if count > _MAX_ATOMS or level > _MAX_NESTING:
                return _MAX_ATOMS + 1
            for atom in mono:
                if isinstance(atom, FloorAtom | ModAtom):
                    stack.append(([inner for inner, _ in atom.inner], level + 1))
    return count


def _product_poly(left: Poly, right: Poly) -> Poly | None:
    """Multiply two polynomials.

    Args:
        left: First factor.
        right: Second factor.

    Returns:
        The product, or `None` when it could be too large. This is decided before it is written out.
    """
    degree = max(map(len, left), default=0) + max(map(len, right), default=0)
    bits = sum(max((coeff.bit_length() for coeff in poly.values()), default=0) for poly in (left, right))
    atoms = len(right) * _atom_count(left) + len(left) * _atom_count(right)
    if degree > _MAX_DEGREE or bits > _COEFFICIENT_BITS or atoms > _MAX_ATOMS:
        return None
    return _poly_mul(left, right)


class _TermReader(_PolyBuilder):
    """`_PolyBuilder` for terms of any size.

    It reads numerals of any size, folds `div` and `mod` of a constant, and keeps a product, a power, a floor or a
    remainder opaque instead of expanding it when its polynomial would be too large.
    """

    def _opaque(self, kind: OpaqueKind, expr: Any, *, nonlinear: bool | None = None) -> Poly:
        """Keep a term opaque. Its identity is its node, since two different terms can have the same text.

        Args:
            kind: Reason why the term is opaque.
            expr: Z3 integer AST node.
            nonlinear: Not used. An opaque term is never linear for the pre-pass.

        Returns:
            Polynomial with one opaque atom.
        """
        return _poly_atom(OpaqueAtom(kind, f"#{expr.get_id()}", _collect_ast_vars(expr, self.z3), True))

    def _build_uncached(self, expr: Any) -> Poly:
        """Lower one Z3 integer node.

        Args:
            expr: Z3 integer AST node.

        Returns:
            Polynomial equal to `expr` at every point.
        """
        z3 = self.z3
        if z3.is_int_value(expr):
            return _poly_const(_numeral_value(expr, z3))
        kind = expr.decl().kind()
        if kind == z3.Z3_OP_MUL:
            product: Poly | None = _poly_const(1)
            for child in expr.children():
                product = None if product is None else _product_poly(product, self.build(child))
            return self._opaque(OpaqueKind.MUL_OVERFLOW, expr) if product is None else product
        if kind == z3.Z3_OP_POWER:
            return self._power(expr)
        if kind in (z3.Z3_OP_IDIV, z3.Z3_OP_MOD):
            return self._division(expr, kind == z3.Z3_OP_IDIV)
        return super()._build_uncached(expr)

    def _power(self, expr: Any) -> Poly:
        """Lower a power.

        Args:
            expr: Z3 node of the power.

        Returns:
            The polynomial. The power stays opaque when its exponent is no small constant or when it gets too large.
        """
        base, exponent = expr.children()
        times = _numeral_value(exponent, self.z3) if self.z3.is_int_value(exponent) else -1
        if not 0 <= times <= _MAX_DEGREE:
            return self._opaque(OpaqueKind.POWER, expr)
        factor = self.build(base)
        power: Poly | None = _poly_const(1)
        for _ in range(times):
            power = None if power is None else _product_poly(power, factor)
        return self._opaque(OpaqueKind.POWER, expr) if power is None else power

    def _division(self, expr: Any, is_floor: bool) -> Poly:
        """Lower a floor or a remainder.

        Args:
            expr: Z3 node of `div` or `mod`.
            is_floor: Whether it is a `div`.

        Returns:
            The polynomial. The term stays opaque when its divisor is no positive constant or its dividend is too large.
        """
        dividend, by = expr.children()
        divisor = _numeral_value(by, self.z3) if self.z3.is_int_value(by) else 0
        if divisor <= 0:
            return self._opaque(OpaqueKind.NONCONST_IDIV, expr)
        inner = self.build(dividend)
        if not any(inner):
            constant = inner.get((), 0)
            return _poly_const(constant // divisor if is_floor else constant % divisor)
        if _atom_count(inner, depth=1) > _MAX_DIVIDED_ATOMS:
            return self._opaque(OpaqueKind.NONCONST_IDIV, expr)
        frozen = _poly_freeze(inner)
        return _poly_atom(FloorAtom(frozen, divisor) if is_floor else ModAtom(frozen, divisor))


class _FormulaReader:
    """Turns Z3 formulas into negation normal forms, each with its negation."""

    def __init__(self, terms: _TermReader, z3: Any) -> None:
        """Prepare a reader.

        Args:
            terms: Reader of integer terms.
            z3: Loaded `z3` module.
        """
        self._terms = terms
        self._z3 = z3
        self._pairs: dict[int, _Pair] = {}
        self._relations: Mapping[int, RelOp] = {
            z3.Z3_OP_EQ: RelOp.EQ,
            z3.Z3_OP_LT: RelOp.LT,
            z3.Z3_OP_LE: RelOp.LE,
            z3.Z3_OP_GT: RelOp.GT,
            z3.Z3_OP_GE: RelOp.GE,
        }

    def read(self, root: Any) -> _Formula:
        """Read one formula. The caller keeps it alive, since nodes are cached by their id.

        Args:
            root: Z3 Boolean expression.

        Returns:
            Its negation normal form.
        """
        z3 = self._z3
        stack = [(root, False)]
        while stack:
            node, ready = stack.pop()
            if node.get_id() in self._pairs:
                continue
            children = node.children() if z3.is_app(node) else []
            if not ready and children and all(z3.is_bool(child) for child in children):
                stack.append((node, True))
                stack.extend((child, False) for child in children)
                continue
            self._pairs[node.get_id()] = self._pair(node, children)
        return self._pairs[root.get_id()][0]

    def _pair(self, node: Any, children: Sequence[Any]) -> _Pair:
        """Read one node whose Boolean arguments have been read.

        Args:
            node: Z3 Boolean node.
            children: Its arguments.

        Returns:
            The node and its negation in negation normal form.
        """
        z3 = self._z3
        unreadable = (_Formula(_Shape.UNREADABLE), _Formula(_Shape.UNREADABLE))
        if not z3.is_app(node):
            return unreadable
        kind = node.decl().kind()
        if kind == z3.Z3_OP_TRUE:
            return _TRUE, _FALSE
        if kind == z3.Z3_OP_FALSE:
            return _FALSE, _TRUE
        if not all(z3.is_bool(child) for child in children):
            return self._relation(kind, children) or unreadable
        pairs = [self._pairs[child.get_id()] for child in children]
        if kind == z3.Z3_OP_NOT:
            return pairs[0][1], pairs[0][0]
        if kind == z3.Z3_OP_AND:
            return _both(p[0] for p in pairs), _either(p[1] for p in pairs)
        if kind == z3.Z3_OP_OR:
            return _either(p[0] for p in pairs), _both(p[1] for p in pairs)
        if kind == z3.Z3_OP_IMPLIES:
            return _either((pairs[0][1], pairs[1][0])), _both((pairs[0][0], pairs[1][1]))
        if kind in (z3.Z3_OP_EQ, z3.Z3_OP_IFF) and len(pairs) == 2:
            differ, agree = _exclusive(pairs[0], pairs[1])
            return agree, differ
        if kind == z3.Z3_OP_XOR and pairs:
            result = pairs[0]
            for pair in pairs[1:]:
                result = _exclusive(result, pair)
            return result
        if kind == z3.Z3_OP_DISTINCT:
            if len(pairs) == 2:
                return _exclusive(pairs[0], pairs[1])
            return (_FALSE, _TRUE) if len(pairs) > 2 else (_TRUE, _FALSE)
        if kind == z3.Z3_OP_ITE:
            test, then, other = pairs
            return (
                _either((_both((test[0], then[0])), _both((test[1], other[0])))),
                _either((_both((test[0], then[1])), _both((test[1], other[1])))),
            )
        return unreadable

    def _relation(self, kind: int, children: Sequence[Any]) -> _Pair | None:
        """Read a relation between integer terms.

        Args:
            kind: Operator kind.
            children: Arguments of the node.

        Returns:
            The relation and its negation, or `None` when it is no relation between integer terms.
        """
        z3 = self._z3
        if not children or not all(z3.is_int(child) for child in children):
            return None
        relation = self._relations.get(kind)
        if relation is not None and len(children) == 2:
            return self._comparison(children[0], relation, children[1])
        if kind != z3.Z3_OP_DISTINCT:
            return None
        pairs = [self._comparison(a, RelOp.NE, b) for a, b in itertools.combinations(children, 2)]
        return _both(p[0] for p in pairs), _either(p[1] for p in pairs)

    def _comparison(self, left: Any, relation: RelOp, right: Any) -> _Pair:
        """Read `left relation right`.

        Args:
            left: Z3 integer term.
            relation: The relation.
            right: Z3 integer term.

        Returns:
            The atom and its negation.
        """
        try:
            difference = _poly_add(self._terms.build(left), self._terms.build(right), -1)
        except (RecursionError, ctypes.ArgumentError):
            # A term that is nested too deeply. Within a call of Z3, `ctypes` reports it as an `ArgumentError`.
            difference = None
        if difference is None:
            return _Formula(_Shape.UNREADABLE), _Formula(_Shape.UNREADABLE)
        return self._literal(difference, relation), self._literal(difference, _NEGATE_OP[relation])

    def _literal(self, poly: Poly, op: RelOp) -> _Formula:
        """Make the node of one atom.

        Args:
            poly: Left side.
            op: Relation to zero.

        Returns:
            A literal node, or a constant.
        """
        return _constant_or_literal(_normalize(poly, op))


def _top_level(formula: _Formula) -> list[_Literal]:
    """Collect the atoms that hold in every solution: the conjuncts of the formula, nothing inside a disjunction.

    Args:
        formula: Negation normal form of the whole query.

    Returns:
        The atoms.
    """
    conjuncts = formula.children if formula.shape is _Shape.AND else (formula,)
    return [node.literal for node in conjuncts if node.literal is not None]


def _rewritten(formula: _Formula, terms: Mapping[Atom, Poly], kept: _Literal | None) -> _Formula | None:
    """Replace atoms by polynomials in the literals of a formula.

    Args:
        formula: Negation normal form.
        terms: Polynomial of each atom to replace.
        kept: Literal that stays as it is, if any.

    Returns:
        The new formula, or `None` when a literal gets too large.
    """
    done: dict[_Formula, _Formula] = {}
    stack = [(formula, False)]
    while stack:
        node, ready = stack.pop()
        if node in done:
            continue
        if node.literal is not None and node.literal != kept:
            poly = _replaced(_poly_thaw(node.literal.poly), terms)
            if poly is None:
                return None
            done[node] = _constant_or_literal(_normalize(poly, node.literal.op))
        elif not node.children:
            done[node] = node
        elif ready:
            parts = [done[child] for child in node.children]
            done[node] = _both(parts) if node.shape is _Shape.AND else _either(parts)
        else:
            stack.append((node, True))
            stack.extend((child, False) for child in node.children)
    return done[formula]


def _constant_or_literal(literal: _Literal | bool) -> _Formula:
    """Make the node of a literal or of a truth value.

    Args:
        literal: The literal or the truth value.

    Returns:
        The node.
    """
    if isinstance(literal, bool):
        return _TRUE if literal else _FALSE
    return _Formula(_Shape.LITERAL, literal=literal)


def _leaves(formula: _Formula) -> list[_Formula]:
    """List the literals and unreadable parts of a formula, each node once.

    Args:
        formula: Negation normal form.

    Returns:
        The leaves in the order of a walk from left to right.
    """
    seen: set[_Formula] = set()
    leaves: list[_Formula] = []
    stack = [formula]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.shape in (_Shape.LITERAL, _Shape.UNREADABLE):
            leaves.append(node)
        stack.extend(reversed(node.children))
    return leaves


# --------------------------------------------------------------------------------------------
# Facts that hold in every solution
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Interval:
    """Closed interval of integers; `None` is an open end.

    Attributes:
        low: Least value, or `None`.
        high: Greatest value, or `None`.
    """

    low: int | None = None
    high: int | None = None

    def meet(self, other: _Interval) -> _Interval:
        """Intersect two intervals.

        Args:
            other: Second interval.

        Returns:
            The intersection, which may be empty (`low > high`).
        """
        lows = [end for end in (self.low, other.low) if end is not None]
        highs = [end for end in (self.high, other.high) if end is not None]
        return _Interval(max(lows, default=None), min(highs, default=None))

    def plus(self, other: _Interval) -> _Interval:
        """Add two intervals.

        Args:
            other: Second interval.

        Returns:
            All sums.
        """
        low = None if self.low is None or other.low is None else self.low + other.low
        high = None if self.high is None or other.high is None else self.high + other.high
        return _Interval(low, high)

    def times(self, factor: int) -> _Interval:
        """Multiply an interval by a non-zero constant.

        Args:
            factor: The constant.

        Returns:
            The scaled interval.
        """
        low = None if self.low is None else self.low * factor
        high = None if self.high is None else self.high * factor
        return _Interval(low, high) if factor > 0 else _Interval(high, low)

    def rounded_out(self) -> _Interval:
        """Weaken bounds that are larger than `_LARGEST_BOUND`.

        Returns:
            An interval with small ends that holds this one.
        """
        low, high = self.low, self.high
        if low is not None:
            low = None if low < -_LARGEST_BOUND else min(low, _LARGEST_BOUND)
        if high is not None:
            high = None if high > _LARGEST_BOUND else max(high, -_LARGEST_BOUND)
        return _Interval(low, high)

    def covers(self, other: _Interval) -> bool:
        """Return whether another interval lies in this one.

        Args:
            other: Second interval.

        Returns:
            `True` when each value of `other` is a value of this interval.
        """
        return self.meet(other) == other

    def holds(self, value: int) -> bool:
        """Return whether an integer lies in the interval.

        Args:
            value: The integer.

        Returns:
            `True` when it does.
        """
        return (self.low is None or self.low <= value) and (self.high is None or value <= self.high)

    def is_empty(self) -> bool:
        """Return whether no integer lies in the interval.

        Returns:
            `True` when `low > high`.
        """
        return self.low is not None and self.high is not None and self.low > self.high


def _as_inequalities(literal: _Literal) -> list[Poly]:
    """Write a literal as polynomials that are not negative.

    Args:
        literal: The literal.

    Returns:
        One polynomial for `>=`, two for `==`, none for `!=`.
    """
    poly = _poly_thaw(literal.poly)
    if literal.op is RelOp.GE:
        return [poly]
    return [poly, _poly_neg(poly)] if literal.op is RelOp.EQ else []


class _Bounds:
    """Intervals of atoms, propagated from top-level literals.

    Attributes:
        contradictory: Whether the literals have no common solution.
    """

    def __init__(self, literals: Sequence[_Literal]) -> None:
        """Propagate bounds through the literals for a fixed number of rounds.

        Args:
            literals: Literals that hold in every solution.
        """
        self._known: dict[Atom, _Interval] = {}
        self.contradictory = False
        inequalities = [poly for literal in literals for poly in _as_inequalities(literal)]
        disequalities = [_poly_thaw(literal.poly) for literal in literals if literal.op is RelOp.NE]
        for _ in range(_PROPAGATION_ROUNDS):
            before = dict(self._known)
            for poly in inequalities:
                self._use_inequality(poly)
            for poly in disequalities:
                self._use_disequality(poly)
            for atom in list(self._known):
                if isinstance(atom, ModAtom) and (self.atom(atom).low or 0) >= 1:
                    self._use_disequality(_poly_thaw(atom.inner))
            if self.contradictory or self._known == before:
                return

    def atom(self, atom: Atom) -> _Interval:
        """Bound one atom.

        Args:
            atom: The atom.

        Returns:
            An interval that holds its value in every solution.
        """
        known = self._known.get(atom, _Interval())
        if isinstance(atom, FloorAtom):
            inner = self.poly(_poly_thaw(atom.inner))
            low = None if inner.low is None else inner.low // atom.div
            high = None if inner.high is None else inner.high // atom.div
            return known.meet(_Interval(low, high))
        if isinstance(atom, ModAtom):
            inner = self.poly(_poly_thaw(atom.inner))
            residues = _Interval(0, atom.mod - 1)
            if inner.low is not None and inner.high is not None and 0 <= inner.low and inner.high < atom.mod:
                residues = residues.meet(inner)
            return known.meet(residues)
        return known

    def is_stated(self, atom: Atom) -> bool:
        """Return whether a literal bounds an atom directly, and not only through the names inside it.

        Args:
            atom: The atom.

        Returns:
            `True` when propagation reached the atom.
        """
        return atom in self._known

    def monomial(self, mono: Monomial) -> _Interval:
        """Bound a product of atoms.

        Args:
            mono: The product.

        Returns:
            An interval that holds its value in every solution.
        """
        low = 1
        high: int | None = 1
        for atom, power in Counter(mono).items():
            bound = self.atom(atom)
            if len(mono) == 1:
                return bound
            # A floor of a power can have a bound of any length, and a power of that floor again.
            bound = bound.rounded_out()
            if bound.low is None or bound.low < 0:
                if power % 2 == 1:
                    return _Interval()
                bound = _Interval(0, None)
            assert bound.low is not None
            low *= bound.low**power
            if bound.high == 0 or high == 0:
                high = 0
            else:
                high = None if high is None or bound.high is None else high * bound.high**power
        return _Interval(low, high)

    def poly(self, poly: Poly) -> _Interval:
        """Bound a polynomial term by term.

        Args:
            poly: The polynomial.

        Returns:
            An interval that holds its value in every solution.
        """
        total = _Interval(0, 0)
        for mono, coeff in poly.items():
            total = total.plus(self.monomial(mono).times(coeff))
        return total

    def _tighten(self, atom: Atom, bound: _Interval) -> None:
        """Record a bound of an atom.

        Args:
            atom: The atom.
            bound: Interval that holds its value in every solution.
        """
        tightened = self.atom(atom).meet(bound.rounded_out())
        self._known[atom] = tightened
        if tightened.is_empty():
            self.contradictory = True

    def _tighten_monomial(self, mono: Monomial, bound: _Interval) -> None:
        """Pass a bound of a product on to its factors.

        Args:
            mono: Non-constant product.
            bound: Interval that holds its value in every solution.
        """
        if len(mono) == 1:
            self._tighten(mono[0], bound)
            return
        lows = [self.atom(atom).rounded_out().low for atom in mono]
        if any(low is None or low < 0 for low in lows):
            return
        if bound.low is not None and bound.low >= 1:
            for atom in set(mono):
                self._tighten(atom, _Interval(1, None))
        if bound.high is not None:
            for index, atom in enumerate(mono):
                others = math.prod(low for k, low in enumerate(lows) if k != index and low is not None)
                if others >= 1:
                    self._tighten(atom, _Interval(None, bound.high // others))

    def _use_inequality(self, poly: Poly) -> None:
        """Bound every term of `poly >= 0` through the greatest value of the others.

        Args:
            poly: Polynomial that is not negative in any solution.
        """
        highs = {mono: self.monomial(mono).times(coeff).high for mono, coeff in poly.items()}
        open_ends = [mono for mono, high in highs.items() if high is None]
        total = sum(high for high in highs.values() if high is not None)
        if not open_ends and total < 0:
            self.contradictory = True
            return
        for mono, coeff in poly.items():
            if not mono or any(other != mono for other in open_ends):
                continue
            # coeff * mono >= least
            least = -(total - (highs[mono] or 0))
            if coeff > 0:
                self._tighten_monomial(mono, _Interval(-(-least // coeff), None))
            else:
                self._tighten_monomial(mono, _Interval(None, -least // -coeff))

    def _use_disequality(self, poly: Poly) -> None:
        """Use `poly != 0` when it says that a product is not 0 or that an atom is not at an end of its interval.

        Args:
            poly: Polynomial that is not zero in any solution.
        """
        terms = [mono for mono in poly if mono]
        if len(terms) != 1:
            return
        mono = terms[0]
        if () not in poly:
            bound = self.monomial(mono)
            if bound.low is not None and bound.low >= 0:
                self._tighten_monomial(mono, _Interval(1, None))
            return
        if len(mono) == 1 and poly[()] % poly[mono] == 0:
            excluded = -poly[()] // poly[mono]
            bound = self.atom(mono[0])
            if bound.low == excluded:
                self._tighten(mono[0], _Interval(excluded + 1, None))
            if bound.high == excluded:
                self._tighten(mono[0], _Interval(None, excluded - 1))


# --------------------------------------------------------------------------------------------
# Names that a top-level equality gives a value
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Replacement:
    """Term that may stand for a name.

    Attributes:
        name: The name.
        term: Polynomial that has the value of the name in every solution.
        complete: Whether `term` does not use the name, so that the name leaves the query.
    """

    name: VarAtom
    term: Poly
    complete: bool


def _replacement(literal: _Literal) -> _Replacement | None:
    """Read a term for a name from an equality.

    `v == c * w + k` gives the term for `v`, where `w` is a name, a floor or a remainder without `v`. A sum of several
    names is not taken, because it would turn plain products into products of sums. `v % d == r` with `0 <= r < d`
    gives `v == d * (v // d) + r`.

    Args:
        literal: The literal.

    Returns:
        The replacement, or `None` when the literal has another form.
    """
    if literal.op is not RelOp.EQ:
        return None
    poly = _poly_thaw(literal.poly)
    constant = poly.pop((), 0)
    if len(poly) > 2 or any(len(mono) != 1 or not _is_transparent(mono[0]) for mono in poly):
        return None
    for mono, coeff in poly.items():
        if abs(coeff) != 1:
            continue
        atom = mono[0]
        rest = {other: -coeff * value for other, value in poly.items() if other != mono}
        if isinstance(atom, VarAtom):
            used: set[VarAtom] = set()
            _poly_vars(rest, used)
            if atom not in used:
                return _Replacement(atom, {**rest, **_poly_const(-coeff * constant)}, complete=True)
        elif isinstance(atom, ModAtom) and not rest and _plain_name(atom.inner) is not None:
            residue = -coeff * constant
            name = atom.inner[0][0][0]
            if isinstance(name, VarAtom) and 0 <= residue < atom.mod:
                floor = FloorAtom(atom.inner, atom.mod)
                return _Replacement(name, {(floor,): atom.mod, **_poly_const(residue)}, complete=False)
    return None


def _divided_names(formula: _Formula) -> Counter[VarAtom]:
    """Count the literals in which a name occurs inside a floor or a remainder.

    Args:
        formula: Negation normal form.

    Returns:
        Number of these literals by name.
    """
    counts = Counter[VarAtom]()
    for literal in {leaf.literal for leaf in _leaves(formula) if leaf.literal is not None}:
        divided: set[VarAtom] = set()
        for mono, _ in literal.poly:
            for atom in mono:
                if isinstance(atom, FloorAtom | ModAtom):
                    _poly_vars(_poly_thaw(atom.inner), divided)
        counts.update(divided)
    return counts


def _with_replacements(formula: _Formula) -> tuple[_Formula, tuple[tuple[str, Poly], ...]]:
    """Replace names by the terms that top-level equalities give them.

    Let `v == t` hold in every solution, where `t` does not use `v`. Then `v == t and F(v)` and `v == t and F(t)` have
    the same solutions, and these are the solutions of `F(t)` with the value of `t` for `v`. So `v` leaves the query.
    For example, `a == b and a*x - b*x >= 1` is `0 >= 1`.

    Let `v % d == r` hold in every solution. Then `v == d * (v // d) + r`, so this sum may stand for `v` in every other
    literal, and the literal itself stays. For example, `v % 8 == 0` makes `v - 8 * (v // 8)` equal to 0. This is done
    only for a name inside another floor or remainder.

    Args:
        formula: Negation normal form of the whole query.

    Returns:
        The new formula, and the term of each name that left it, in the order of the steps. A term may use names that
        later steps remove. The solutions of the new formula with these values are exactly the solutions of the query.
    """
    gone: list[tuple[str, Poly]] = []
    used: set[_Literal] = set()
    for _ in range(_REPLACEMENTS):
        divided = _divided_names(formula)
        for literal in _top_level(formula):
            found = None if literal in used else _replacement(literal)
            # The literal `v % d == r` itself is one of those that divide `v`.
            if found is None or not (found.complete or divided[found.name] >= 2):
                continue
            used.add(literal)
            changed = _rewritten(formula, {found.name: found.term}, None if found.complete else literal)
            if changed is None:
                continue
            formula = changed
            if found.complete:
                gone.append((found.name.name, found.term))
            break
        else:
            break
    return formula, tuple(gone)


# --------------------------------------------------------------------------------------------
# Equalities with few cases, and products against a constant
# --------------------------------------------------------------------------------------------


def _replaced(poly: Poly, terms: Mapping[Atom, Poly]) -> Poly | None:
    """Replace atoms by polynomials, also inside floors and remainders.

    The result has the value of `poly` wherever each atom has the value of its polynomial. Inside a floor or a
    remainder, terms that the divisor divides are taken out: `(d*A + B) // d == A + B // d` and
    `(d*A + B) % d == B % d` hold for all integers `A` and `B` and `d >= 1`.

    Args:
        poly: The polynomial.
        terms: Polynomial of each atom to replace.

    Returns:
        The new polynomial, or `None` when it gets too large.
    """
    total: Poly | None = {}
    for mono, coeff in poly.items():
        product: Poly | None = {(): coeff}
        for atom in mono:
            term: Poly | None = terms.get(atom)
            if term is None and isinstance(atom, FloorAtom | ModAtom):
                term = _replaced_division(atom, terms)
            elif term is None:
                term = _poly_atom(atom)
            product = None if product is None or term is None else _product_poly(product, term)
        total = None if total is None or product is None else _poly_add(total, product)
    return total


def _replaced_division(atom: FloorAtom | ModAtom, terms: Mapping[Atom, Poly]) -> Poly | None:
    """Replace atoms inside a floor or a remainder.

    Args:
        atom: The floor or the remainder.
        terms: Polynomial of each atom to replace.

    Returns:
        The new polynomial, or `None` when it gets too large.
    """
    old = _poly_thaw(atom.inner)
    inner = _replaced(old, terms)
    if inner is None or _atom_count(inner, depth=1) > _MAX_DIVIDED_ATOMS:
        return None
    if inner == old:
        return _poly_atom(atom)
    divisor = atom.div if isinstance(atom, FloorAtom) else atom.mod
    whole = {mono: coeff // divisor for mono, coeff in inner.items() if coeff % divisor == 0}
    rest = {mono: coeff for mono, coeff in inner.items() if mono not in whole}
    if not any(rest):
        constant = rest.get((), 0)
        value = _poly_const(constant // divisor if isinstance(atom, FloorAtom) else constant % divisor)
    else:
        value = _poly_atom(replace(atom, inner=_poly_freeze(rest)))
    return _poly_add(whole, value) if isinstance(atom, FloorAtom) else value


def _divisor_roots(number: int, power: int) -> Iterator[int]:
    """List the integers `v >= 1` for which `v**power` divides a number.

    Args:
        number: The number, 1 or more.
        power: The exponent, 1 or more.

    Yields:
        The integers.
    """
    primes = _factorize_int(number)
    for exponents in itertools.product(*(range(count // power + 1) for count in primes.values())):
        yield math.prod(prime**exponent for prime, exponent in zip(primes, exponents, strict=True))


def _common_atoms(poly: Poly) -> Counter[Atom]:
    """Count the atoms that all terms of a polynomial share, without its constant term.

    Args:
        poly: The polynomial.

    Returns:
        Exponent of each common atom.
    """
    terms = [Counter(mono) for mono in poly if mono]
    common = terms[0] if terms else Counter[Atom]()
    for term in terms:
        common = common & term
    return common


_Cases = Iterator[dict[Atom, int]]
"""Values of some atoms, one mapping per case."""


def _common_factor_cases(poly: Poly) -> _Cases | None:
    """List the values that common factors can have where a polynomial is 0.

    Let the polynomial be `x**e * ... * P - c` with a constant `c != 0`. No factor is 0 where it vanishes. The rest of
    the product is an integer, so `x**e` divides `c`, and the next power divides what is left of `c`.

    Args:
        poly: The polynomial.

    Returns:
        The cases, or `None` when no atom is in every term.
    """
    common = _common_atoms(poly)
    constant = abs(poly.get((), 0))
    if constant == 0 or constant > _MAX_MODULUS or not common:
        return None

    def cases(atoms: Sequence[Atom], left: int) -> _Cases:
        """Split what is left of the constant.

        Args:
            atoms: Atoms without a value.
            left: Divisor of the constant.

        Yields:
            Values of these atoms.
        """
        if not atoms:
            yield {}
            return
        power = common[atoms[0]]
        for root in _divisor_roots(left, power):
            for values in cases(atoms[1:], left // root**power):
                yield {atoms[0]: root, **values}
                yield {atoms[0]: -root, **values}

    return cases(tuple(common), constant)


def _linear_coefficient_cases(poly: Poly) -> _Cases | None:
    """List the values that an atom can have where a polynomial is 0, when it has a linear cofactor.

    Let the polynomial be `Y * L(x) - R(x)` with `L(x) = a*x + b`, where `R` has only the atom `x` and `Y` is any
    integer. Division gives `a**n * R(x) = L(x) * Q(x) + r` with an integer polynomial `Q` and the integer
    `r = a**n * R(-b/a)`, where `n` is the degree of `R`. So `L(x) * (a**n * Y - Q(x)) == r`, and for `r != 0` the
    number `L(x)` divides `r`. For example, `m*n + n - 2*m == 0` is `n * (m + 1) == 2*m`, so `m + 1` divides 2.

    Args:
        poly: The polynomial.

    Returns:
        The cases, or `None` when no atom has this form with `r != 0`.
    """
    for atom in dict.fromkeys(atom for mono in poly for atom in mono):
        rows: dict[Monomial, dict[int, int]] = {}
        for mono, coeff in poly.items():
            others = tuple(other for other in mono if other != atom)
            rows.setdefault(others, {})[len(mono) - len(others)] = coeff
        own = rows.pop((), {})
        if not own or not rows or any(1 not in row or not row.keys() <= {0, 1} for row in rows.values()):
            continue
        ratios = {Fraction(row.get(0, 0), row[1]) for row in rows.values()}
        a, b = min(ratios).denominator, min(ratios).numerator
        if len(ratios) > 1 or max(a, abs(b)) > _MAX_MODULUS:
            continue
        degree = max(own)
        rest = abs(sum(coeff * (-b) ** power * a ** (degree - power) for power, coeff in own.items()))
        if 0 < rest <= _MAX_MODULUS:
            return (
                {atom: (value - b) // a}
                for root in _divisor_roots(rest, 1)
                for value in (root, -root)
                if (value - b) % a == 0
            )
    return None


def _square_difference_cases(poly: Poly) -> _Cases | None:
    """List the values that two atoms can have where a difference of two quadratic polynomials is 0.

    Let the polynomial be `a*u*u + b*u - a*v*v - c*v + d`. Times `4*a` it is `(2*a*u + b)**2 - (2*a*v + c)**2 - r` with
    `r = b*b - c*c - 4*a*d`. So `S * T == r` with `S = 2*a*(u - v) + b - c` and `T = 2*a*(u + v) + b + c`. For `r != 0`
    the number `S` divides `r`, and `S` and `T = r / S` give `4*a*u = S + T - 2*b` and `4*a*v = T - S - 2*c`. For
    example, `m*m + 2*m == n*n` has `r = 4` and only the solutions `n = 0` with `m = 0` or `m = -2`.

    Args:
        poly: The polynomial.

    Returns:
        The cases, or `None` when the polynomial has another form or `r` is 0.
    """
    squares = [mono for mono in poly if len(mono) == 2]
    if len(squares) != 2 or any(mono[0] != mono[1] for mono in squares):
        return None
    u, v = squares[0][0], squares[1][0]
    a = poly[squares[0]]
    if poly[squares[1]] != -a or not poly.keys() <= {*squares, (u,), (v,), ()}:
        return None
    b, c = poly.get((u,), 0), -poly.get((v,), 0)
    rest = b * b - c * c - 4 * a * poly.get((), 0)
    if not 0 < abs(rest) <= _MAX_MODULUS:
        return None
    pairs = ((value, rest // value) for root in _divisor_roots(abs(rest), 1) for value in (root, -root))
    return (
        {u: (s + t - 2 * b) // (4 * a), v: (t - s - 2 * c) // (4 * a)}
        for s, t in pairs
        if (s + t - 2 * b) % (4 * a) == 0 and (t - s - 2 * c) % (4 * a) == 0
    )


def _finite_cases(poly: Poly, bounds: _Bounds) -> list[tuple[dict[Atom, int], Poly]] | None:
    """List the ways in which a polynomial can be 0, when some of its atoms have only a few possible values.

    A case with a value outside the interval of its atom belongs to no solution.

    Args:
        poly: The polynomial.
        bounds: Intervals that hold in every solution.

    Returns:
        Values of some atoms and the polynomial at these values, or `None` when no rule applies or when there may be
        more than `_MAX_CASES` cases. Where the polynomial is 0, the atoms have the values of one of the cases.
    """
    if sum(map(bool, poly)) < 2:
        return None
    for rule in (_common_factor_cases, _linear_coefficient_cases, _square_difference_cases):
        found = rule(poly)
        if found is None:
            continue
        cases: list[tuple[dict[Atom, int], Poly]] = []
        for visited, values in enumerate(found):
            if visited >= _MAX_ALL_CASES or len(cases) > _MAX_CASES:
                break
            if all(bounds.atom(atom).holds(value) for atom, value in values.items()):
                rest = _replaced(poly, {atom: _poly_const(value) for atom, value in values.items()})
                if rest is None:
                    break
                if _normalize(rest, RelOp.EQ) is not False:
                    cases.append((values, rest))
        else:
            if len(cases) <= _MAX_CASES:
                return cases
    return None


def _consequences(literal: _Literal, bounds: _Bounds) -> list[_Literal | bool]:
    """List simpler literals that follow from an equality with few cases or from a product against a constant.

    In an equality each atom of `_finite_cases` is between the least and the greatest of its values, and a single case
    also gives the equality that is left.

    Let `g * P == c` with a constant `c != 0` and a product of atoms `g >= 0`. Then `g` is not 0, so each of its atoms
    is at least 1, and `P` is not 0 and has the sign of `c`, so `P >= 1` or `-P >= 1`. Let `g * P >= c` with `c >= 1`
    and `g >= 0`. Again no factor is 0, and both have the same sign, so each atom of `g` is at least 1 and `P >= 1`.
    Here `P` may have any degree and any sign. The literal `-g * P >= c` is `g * (-P) >= c`.

    Args:
        literal: Literal that holds in every solution.
        bounds: Intervals that hold in every solution.

    Returns:
        Literals that hold in every solution. `False` means that there is none.
    """
    if literal.op is RelOp.NE:
        return []
    poly = _poly_thaw(literal.poly)
    found: list[_Literal | bool] = []
    cases = _finite_cases(poly, bounds) if literal.op is RelOp.EQ else None
    if cases is not None:
        for atom in cases[0][0] if cases else ():
            values = [case[atom] for case, _ in cases]
            found.append(_normalize({(atom,): 1, (): -min(values)}, RelOp.GE))
            found.append(_normalize({(atom,): -1, (): max(values)}, RelOp.GE))
        return [*found, *(_normalize(rest, RelOp.EQ) for _, rest in cases)] if len(cases) == 1 else found or [False]
    constant = -poly.pop((), 0)
    common = _common_atoms(poly)
    known = len(poly) >= 2 and common and all(_Interval(0).covers(bounds.atom(atom)) for atom in common)
    if known and (constant > 0 or constant < 0 and literal.op is RelOp.EQ):
        found.extend(_normalize({(atom,): 1, (): -1}, RelOp.GE) for atom in common)
        sign = 1 if constant > 0 else -1
        found.append(_normalize({tuple(_without(mono, common)): sign * c for mono, c in poly.items()}, RelOp.GT))
    return found


def _with_consequences(literals: Sequence[_Literal]) -> list[_Literal]:
    """Add what `_consequences` finds, for a fixed number of rounds.

    A new literal can be a product against a constant again, and it can bound the atoms of another one.

    Args:
        literals: Literals that hold in every solution.

    Returns:
        The literals and their consequences, which hold in every solution too.
    """
    held = dict.fromkeys(literals)
    for _ in range(_CONSEQUENCE_ROUNDS):
        bounds = _Bounds(list(held))
        if bounds.contradictory:
            break
        found = [new for literal in held for new in _consequences(literal, bounds)]
        if False in found:
            return [*held, _Literal((((), -1),), RelOp.GE)]
        added = [new for new in dict.fromkeys(found) if not isinstance(new, bool) and new not in held]
        if not added:
            break
        held.update(dict.fromkeys(added))
    return list(held)


class _TermWriter:
    """Writes polynomials as Z3 terms of one context."""

    def __init__(self, z3: Any, ctx: Any) -> None:
        """Prepare a writer.

        Args:
            z3: Loaded `z3` module.
            ctx: Z3 context of the terms.
        """
        self._z3 = z3
        self._ctx = ctx

    def number(self, value: int) -> Any:
        """Write an integer.

        Args:
            value: The value.

        Returns:
            Z3 integer numeral.
        """
        return _numeral(value, self._z3, self._ctx)

    def name(self, name: str) -> Any:
        """Write an integer name.

        Args:
            name: The name.

        Returns:
            Z3 integer constant.
        """
        return self._z3.Int(name, self._ctx)

    def poly(self, poly: Poly) -> Any:
        """Write a polynomial without opaque atoms.

        Args:
            poly: The polynomial.

        Returns:
            Z3 integer term.
        """
        summands = [
            self.product(coeff, [self._atom(atom) for atom in mono])
            for mono, coeff in sorted(poly.items(), key=lambda item: _monomial_sort_key(item[0]))
        ]
        if len(summands) <= 1:
            return summands[0] if summands else self.number(0)
        return self._z3.Sum(summands)

    def product(self, coeff: int, factors: Sequence[Any]) -> Any:
        """Write a product as one flat node, so that readers do not recurse once per factor.

        Args:
            coeff: Integer coefficient.
            factors: Z3 integer terms.

        Returns:
            Z3 integer term.
        """
        terms = [self.number(coeff), *factors] if coeff != 1 or not factors else list(factors)
        return terms[0] if len(terms) == 1 else self._z3.Product(terms)

    def _atom(self, atom: Atom) -> Any:
        """Write an atom.

        Args:
            atom: Variable, floor or remainder.

        Returns:
            Z3 integer term.
        """
        if isinstance(atom, VarAtom):
            return self.name(atom.name)
        if isinstance(atom, FloorAtom):
            return self.poly(_poly_thaw(atom.inner)) / self.number(atom.div)
        assert isinstance(atom, ModAtom)
        return self.poly(_poly_thaw(atom.inner)) % self.number(atom.mod)


class _Facts:
    """Everything the pre-pass proves from top-level literals: bounds of atoms, bounds of factors, known divisors.

    Attributes:
        bounds: Intervals of atoms.
    """

    def __init__(self, literals: Sequence[_Literal], writer: _TermWriter, z3: Any, ctx: Any) -> None:
        """Propagate bounds and load the linear literals into a `QF_LIA` solver.

        Args:
            literals: Literals that hold in every solution.
            writer: Writer for the context of the solver.
            z3: Loaded `z3` module.
            ctx: Private Z3 context.
        """
        self.bounds = _Bounds(literals)
        self._z3 = z3
        self._writer = writer
        self._lows: dict[FrozenPoly, int | None] = {}
        self._failures = 0
        self._solver = z3.SolverFor("QF_LIA", ctx=ctx)
        self._solver.set("rlimit", _LINEAR_RLIMIT)
        atoms: dict[Atom, None] = {}
        for literal in literals:
            poly = _poly_thaw(literal.poly)
            if _is_linear_poly(poly):
                term = writer.poly(poly)
                self._solver.add({RelOp.GE: term >= 0, RelOp.EQ: term == 0, RelOp.NE: term != 0}[literal.op])
            atoms.update((atom, None) for mono in poly for atom in mono)
        for atom in atoms:
            # These bounds may come from nonlinear literals, which the solver does not see.
            bound = self.bounds.atom(atom)
            if _is_linear_poly(_poly_atom(atom)):
                term = writer.poly(_poly_atom(atom))
                if bound.low is not None:
                    self._solver.add(term >= writer.number(bound.low))
                if bound.high is not None:
                    self._solver.add(term <= writer.number(bound.high))
        status = self._solver.check()
        self._point = self._solver.model() if status == z3.sat else None
        self._linear_unsat = status == z3.unsat
        self._divisors = self._known_divisors(atoms)

    @property
    def contradictory(self) -> bool:
        """Return whether the literals have no common solution, so that the query has none.

        Returns:
            `True` when a contradiction is proven.
        """
        return self.bounds.contradictory or self._linear_unsat

    def low(self, poly: Poly) -> int | None:
        """Prove a lower bound of a polynomial.

        Args:
            poly: The polynomial.

        Returns:
            The greatest lower bound found that is 0 or more, else a negative bound or `None`.
        """
        key = _poly_freeze(poly)
        if key not in self._lows:
            self._lows[key] = self._prove_low(poly)
        return self._lows[key]

    def at_least(self, poly: Poly, limit: int) -> bool:
        """Return whether a polynomial is proven to be at least a constant.

        Args:
            poly: The polynomial.
            limit: The constant.

        Returns:
            `True` when the proof succeeds.
        """
        low = self.low(poly)
        return low is not None and low >= limit

    def is_nonnegative(self, atom: Atom) -> bool:
        """Return whether an atom is proven not negative.

        Args:
            atom: The atom.

        Returns:
            `True` when the proof succeeds.
        """
        return self.at_least(_poly_atom(atom), 0)

    def divisor(self, atom: Atom) -> int:
        """Return a proven divisor of an atom.

        Args:
            atom: The atom.

        Returns:
            Integer `d >= 1` that divides the atom in every solution.
        """
        return self._divisors.get(atom, 1)

    def _prove_low(self, poly: Poly) -> int | None:
        """Bound a polynomial by intervals, then sharpen the bound by a search over the linear literals.

        Args:
            poly: The polynomial.

        Returns:
            A proven lower bound, or `None`.
        """
        low = self.bounds.poly(poly).low
        if self._point is None or not _is_linear_poly(poly):
            return low
        term = self._writer.poly(poly)
        if low is None or low < 0:
            if self._least_at_most(term, -1) is not False:
                return low
            low = 0
        # The least value over the linear literals lies between `low` and the value at a point.
        high = _numeral_value(self._point.eval(term, model_completion=True), self._z3)
        for _ in range(_LINEAR_CHECKS):
            if low >= high:
                break
            middle = (low + high) // 2
            smaller = self._least_at_most(term, middle)
            if smaller is None:
                break
            if smaller is False:
                low = middle + 1
            else:
                high = smaller
        return low

    def _least_at_most(self, term: Any, limit: int) -> int | bool | None:
        """Look for a point of the linear literals at which a term is small.

        Args:
            term: Z3 linear term.
            limit: Greatest value looked for.

        Returns:
            The value of `term` at such a point, `False` when there is none, `None` when the solver gave up.
        """
        if self._failures >= _LINEAR_FAILURES:
            return None
        assumption = term <= self._writer.number(limit)
        status = self._solver.check(assumption)
        if status == self._z3.unsat:
            return False
        if status != self._z3.sat:
            self._failures += 1
            return None
        return _numeral_value(self._solver.model().eval(term, model_completion=True), self._z3)

    def _known_divisors(self, atoms: Iterable[Atom]) -> dict[Atom, int]:
        """Read `d | c * atom` from the remainders that are proven to be 0.

        `d | c * v` is `d / gcd(d, c) | v`, and two divisors of `v` have a least common multiple that divides `v` too.

        Args:
            atoms: Atoms of the literals.

        Returns:
            Divisor of each atom that has one.
        """
        divisors: dict[Atom, int] = {}
        for atom in atoms:
            if not isinstance(atom, ModAtom) or self.bounds.atom(atom).high != 0 or len(atom.inner) != 1:
                continue
            ((mono, coeff),) = atom.inner
            if len(mono) == 1:
                divisor = atom.mod // math.gcd(atom.mod, coeff)
                divisors[mono[0]] = math.lcm(divisors.get(mono[0], 1), divisor)
        return divisors


# --------------------------------------------------------------------------------------------
# Atoms of the abstraction
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Product:
    """Product `coeff * factors[0] * factors[1] * ...` of polynomials that are proven not negative.

    Attributes:
        coeff: Coefficient, 0 or more.
        factors: The factors; a repeated factor is a power. A factor is a plain name or gets a new one.
    """

    coeff: int
    factors: tuple[FrozenPoly, ...] = ()

    def lifted(self) -> frozenset[FrozenPoly]:
        """List the factors that need a new name.

        Returns:
            The factors that are not a single plain name.
        """
        return frozenset(factor for factor in self.factors if _plain_name(factor) is None)


@dataclass(frozen=True)
class _Comparison:
    """Atom `left op right`.

    Attributes:
        left: Left product.
        op: `RelOp.GE`, `RelOp.GT`, `RelOp.EQ` or `RelOp.NE`.
        right: Right product.
        loose: Factors that only this atom bounds from above, if at all. Unless another atom names them, the atom says
            nothing: with no upper bound on `f = b + c`, `a <= f` always holds.
    """

    left: _Product
    op: RelOp
    right: _Product
    loose: frozenset[FrozenPoly] = frozenset()


@dataclass(frozen=True)
class _Divisibility:
    """Atom `modulus | product` or its negation.

    Attributes:
        modulus: The modulus, 1 or more.
        product: The product.
        negated: Whether it says that `modulus` does not divide the product.
    """

    modulus: int
    product: _Product
    negated: bool


@dataclass(frozen=True)
class _Junction:
    """Conjunction or disjunction of targets.

    Attributes:
        conjunction: `True` for a conjunction, `False` for a disjunction.
        parts: The arguments.
    """

    conjunction: bool
    parts: tuple[_Target, ...]


_Target = _Comparison | _Divisibility | _Junction | bool


@dataclass(frozen=True)
class _Outcome:
    """What the abstraction says for one literal.

    Attributes:
        target: Formula that follows from the literal, or `None` when nothing can be said.
        exact: Whether the target also implies the literal, given the values of the new names.
        factored: Whether a factorization was used.
    """

    target: _Target | None
    exact: bool = True
    factored: bool = False


_NOTHING = _Outcome(None, exact=False)


def _plain_name(poly: FrozenPoly) -> str | None:
    """Return the name a polynomial consists of.

    Args:
        poly: The polynomial.

    Returns:
        The name, or `None` when the polynomial is not a single name.
    """
    if len(poly) == 1 and poly[0][1] == 1 and len(poly[0][0]) == 1 and isinstance(poly[0][0][0], VarAtom):
        return poly[0][0][0].name
    return None


def _factor_sort_key(factor: FrozenPoly) -> tuple[Any, ...]:
    """Order factors, so that they get their names in the same order in every run.

    Args:
        factor: The factor.

    Returns:
        Comparison key.
    """
    return tuple((_monomial_sort_key(mono), coeff) for mono, coeff in factor)


def _is_transparent(atom: Atom) -> bool:
    """Return whether an atom is made of names, floors and remainders only, at any depth.

    Args:
        atom: The atom.

    Returns:
        `False` when it holds a term the polynomial reader left opaque.
    """
    if isinstance(atom, FloorAtom | ModAtom):
        return all(_is_transparent(part) for mono, _ in atom.inner for part in mono)
    return isinstance(atom, VarAtom)


def _is_sum(poly: FrozenPoly) -> bool:
    """Return whether a factor is a sum and not a single atom.

    Args:
        poly: The factor.

    Returns:
        `True` when it has two terms or more.
    """
    return len(poly) >= 2


def _all_of(outcomes: Iterable[_Outcome]) -> _Outcome:
    """Combine what is said for the parts of a conjunction. A part without a target is left out.

    Args:
        outcomes: Outcomes of the conjuncts.

    Returns:
        Outcome of the conjunction.
    """
    held = list(outcomes)
    said = dict.fromkeys(outcome.target for outcome in held if outcome.target not in (None, True))
    exact = all(outcome.exact for outcome in held)
    factored = any(outcome.factored for outcome in held)
    if False in said:
        return _Outcome(False, factored=factored)
    if not said:
        return _Outcome(True, factored=factored) if exact else _NOTHING
    parts = tuple(target for target in said if target is not None)
    return _Outcome(parts[0] if len(parts) == 1 else _Junction(True, parts), exact, factored)


def _any_of(outcomes: Iterable[_Outcome]) -> _Outcome:
    """Combine what is said for the parts of a disjunction. A part without a target makes the whole say nothing.

    Args:
        outcomes: Outcomes of the disjuncts.

    Returns:
        Outcome of the disjunction.
    """
    held = list(outcomes)
    factored = any(outcome.factored for outcome in held)
    if any(outcome.target is True and outcome.exact for outcome in held):
        return _Outcome(True, factored=factored)
    if any(outcome.target is None or outcome.target is True for outcome in held):
        return _NOTHING
    parts = tuple(dict.fromkeys(outcome.target for outcome in held if outcome.target not in (None, False)))
    exact = all(outcome.exact for outcome in held)
    if not parts:
        return _Outcome(False, exact, factored)
    single = parts[0]
    if len(parts) == 1 and single is not None:
        return _Outcome(single, exact, factored)
    return _Outcome(_Junction(False, tuple(part for part in parts if part is not None)), exact, factored)


def _lifted(target: _Target | None) -> frozenset[FrozenPoly]:
    """List the factors of a target that need a new name.

    Args:
        target: The target.

    Returns:
        The factors.
    """
    if isinstance(target, _Comparison):
        return target.left.lifted() | target.right.lifted()
    if isinstance(target, _Divisibility):
        return target.product.lifted()
    if isinstance(target, _Junction):
        return frozenset().union(*(_lifted(part) for part in target.parts))
    return frozenset()


class _Translator:
    """Finds the `QF_MDO` form of literals. It only reads facts that hold in every solution."""

    def __init__(self, facts: _Facts) -> None:
        """Prepare a translator.

        Args:
            facts: Facts proven from top-level literals.
        """
        self._facts = facts
        self._memo: dict[_Literal, _Outcome] = {}
        self._cases_left = _MAX_ALL_CASES

    def translate(self, literal: _Literal | bool) -> _Outcome:
        """Find what `QF_MDO` can say for a literal.

        Args:
            literal: The literal, or its truth value.

        Returns:
            An outcome whose target holds wherever the literal and the facts hold.
        """
        if isinstance(literal, bool):
            return _Outcome(literal)
        if literal not in self._memo:
            self._memo[literal] = self._decided(literal) or self._remainder(literal) or self._products(literal)
        return self._memo[literal]

    def _decided(self, literal: _Literal) -> _Outcome | None:
        """Decide a literal from the bounds of its atoms.

        Args:
            literal: The literal.

        Returns:
            A constant outcome, or `None`. *True* is given only when the bounds of plain names imply the literal, since
            these bounds are part of the abstraction.
        """
        poly = _poly_thaw(literal.poly)
        value = self._facts.bounds.poly(poly)
        above = value.low is not None and value.low > 0
        below = value.high is not None and value.high < 0
        zero = value.low == 0 and value.high == 0
        if below if literal.op is RelOp.GE else (above or below) if literal.op is RelOp.EQ else zero:
            return _Outcome(False)
        plain = all(isinstance(atom, VarAtom) and self._facts.is_nonnegative(atom) for mono in poly for atom in mono)
        if not plain:
            return None
        if literal.op is RelOp.GE:
            holds = value.low is not None and value.low >= 0
        else:
            holds = zero if literal.op is RelOp.EQ else above or below
        return _Outcome(True) if holds else None

    def _remainder(self, literal: _Literal) -> _Outcome | None:
        """Translate a literal on a single remainder `t % d` into divisibility of `t`.

        Args:
            literal: The literal.

        Returns:
            The outcome, or `None` when the literal has another form or says nothing about divisibility.
        """
        poly = _poly_thaw(literal.poly)
        constant = poly.pop((), 0)
        if len(poly) != 1:
            return None
        ((mono, coeff),) = poly.items()
        if len(mono) != 1 or not isinstance(mono[0], ModAtom) or abs(coeff) != 1:
            return None
        inner, modulus = _poly_thaw(mono[0].inner), mono[0].mod
        # The value of the remainder at which `coeff * (t % d) + constant` is 0.
        residue = -constant * coeff
        if not 0 <= residue < modulus:
            # The bounds have not refuted the literal, so it holds for every remainder.
            return _Outcome(True)
        if literal.op is RelOp.GE and coeff > 0:
            # `t % d >= residue`
            return self._divides(modulus, inner, negated=True, exact=residue == 1) if residue >= 1 else _Outcome(True)
        if literal.op is RelOp.GE:
            # `t % d <= residue`
            return self._divides(modulus, inner, negated=False) if residue == 0 else None
        if residue == 0:
            return self._divides(modulus, inner, negated=literal.op is RelOp.NE)
        if literal.op is RelOp.EQ:
            product = self._modular_product(inner, modulus)
            return None if product is None else self.residue(modulus, residue, product)
        return None

    def _divides(self, modulus: int, poly: Poly, *, negated: bool, exact: bool = True) -> _Outcome | None:
        """Translate `modulus | poly` or its negation.

        Args:
            modulus: The modulus.
            poly: The dividend.
            negated: Whether to translate the negation.
            exact: Whether the divisibility is equivalent to the literal it stands for.

        Returns:
            The outcome, or `None` when the dividend is no product of names.
        """
        product = self._modular_product(poly, modulus)
        if product is None:
            return None
        factored = len(poly) >= 2 or bool(product.lifted())
        if product.coeff % modulus == 0:
            return _Outcome(not negated, exact, factored)
        return _Outcome(_Divisibility(modulus, product, negated), exact, factored)

    def _modular_product(self, poly: Poly, modulus: int) -> _Product | None:
        """Find a product that a modulus divides exactly when it divides a polynomial, with the same valuations.

        Args:
            poly: The polynomial.
            modulus: The modulus.

        Returns:
            Product congruent to `poly` or to `-poly`, or `None`.
        """
        signed = self._signed_product(poly)
        if signed is not None:
            return signed[1]
        # Coefficients count modulo `modulus` only, and residues are not negative: `x - y` is `x + y` modulo 2.
        reduced = {mono: coeff % modulus for mono, coeff in poly.items() if coeff % modulus != 0}
        signed = self._signed_product(reduced)
        return None if signed is None else signed[1]

    def residue(self, modulus: int, residue: int, product: _Product) -> _Outcome:
        """Say what `product % modulus == residue` means for the prime powers that divide the product.

        Let `p**e` be the power of a prime `p` in the modulus, and `p**v` its power in the residue. `p**e` divides the
        difference of the product and the residue. So for `v >= e` it divides the product too. For `v < e` the product
        has the same power of `p` as the residue: `p**v` divides it and `p**(v + 1)` does not. For example,
        `t % 12 == 6` gives `2 | t`, `4 !| t` and `3 | t`. The statement also holds for the negative of the product,
        which has the same divisors.

        Args:
            modulus: The modulus.
            residue: Residue with `0 <= residue < modulus`.
            product: The product.

        Returns:
            Conjunction of divisibility atoms that follows from the congruence.
        """
        if product.coeff % modulus == 0:
            return _Outcome(residue == 0, factored=True)
        if residue == 0:
            return _Outcome(_Divisibility(modulus, product, False), factored=True)
        if modulus > _MAX_MODULUS:
            return _Outcome(_Divisibility(modulus, product, True), exact=False, factored=True)
        parts: list[_Outcome] = []
        for prime, power in _factorize_int(modulus).items():
            valuation = _v_p(residue, prime)
            if valuation >= power:
                parts.append(_Outcome(_Divisibility(prime**power, product, False)))
                continue
            if valuation > 0:
                parts.append(_Outcome(_Divisibility(prime**valuation, product, False)))
            parts.append(_Outcome(_Divisibility(prime ** (valuation + 1), product, True)))
        return replace(_all_of(parts), exact=modulus == 2, factored=True)

    def _products(self, literal: _Literal) -> _Outcome:
        """Translate a literal between polynomials.

        Args:
            literal: The literal.

        Returns:
            The outcome. An exact form without new names is taken alone. Otherwise all forms are taken together.
        """
        poly = _poly_thaw(literal.poly)
        if sum(map(len, poly)) == 1:
            # A bound of one atom. Its sign rule and its cancellation would use the literal to prove itself.
            return self._sides(poly, literal.op, linear=False)
        forms = [(poly, literal.op)]
        if literal.op is RelOp.GE:
            # Over the integers `P >= 0` is `P + 1 > 0`, which removes the 1 from `a*b - c - 1 >= 0`.
            shifted = _poly_add(poly, _poly_const(1))
            if shifted is not None:
                forms.append((shifted, RelOp.GT))
        for form, relation in forms:
            cancelled = self._positive_factors(form)
            if cancelled:
                rest = {tuple(_without(mono, cancelled)): coeff for mono, coeff in form.items()}
                # The literal itself may be the proof that a floor is positive. Bounds of plain names are rows anyway.
                stated = [
                    self.translate(_normalize({(atom,): 1, (): -1}, RelOp.GE))
                    for atom in cancelled
                    if not isinstance(atom, VarAtom) and self._facts.bounds.is_stated(atom)
                ]
                return replace(_all_of([self.translate(_normalize(rest, relation)), *stated]), factored=True)
        sides = [self._sides(form, relation, linear=_is_linear_poly(poly)) for form, relation in forms]
        if all(outcome.target is None for outcome in sides):
            sides = [self._against_term(form, relation) for form, relation in forms]
        found = [min(sides, key=lambda outcome: (outcome.target is None, len(_lifted(outcome.target))))]
        found.extend(self._signs(form, relation) for form, relation in forms)
        found.append(self._against_constant(poly, literal.op))
        found.append(self._constant_split(literal))
        found = [outcome for outcome in found if outcome.target is not None]
        for outcome in found:
            if outcome.exact and not _lifted(outcome.target):
                return outcome
        if not found:
            return _NOTHING
        # Each form follows from the literal, so one exact form makes the conjunction exact.
        return replace(_all_of(found), exact=any(outcome.exact for outcome in found))

    def _positive_factors(self, poly: Poly) -> dict[Atom, int]:
        """Find the atoms common to all terms that are proven to be 1 or more. Only these cancel.

        Args:
            poly: Polynomial that is compared with 0.

        Returns:
            Power of each such atom.
        """
        common = Counter(next(iter(poly)))
        for mono in poly:
            common &= Counter(mono)
        return {atom: power for atom, power in common.items() if self._facts.at_least(_poly_atom(atom), 1)}

    def _sides(self, poly: Poly, relation: RelOp, *, linear: bool) -> _Outcome:
        """Compare the positive terms with the negative terms, when each side is a product.

        Args:
            poly: Polynomial that is compared with 0.
            relation: The relation.
            linear: Whether the literal is linear. Only then the loose factors are marked, since the names of a
                nonlinear literal are the point of the abstraction.

        Returns:
            The outcome.
        """
        left = self._signed_product({mono: coeff for mono, coeff in poly.items() if coeff > 0})
        right = self._signed_product({mono: -coeff for mono, coeff in poly.items() if coeff < 0})
        if left is None or right is None or left[0] < 0 or right[0] < 0:
            return _NOTHING
        comparison = _Comparison(left[1], relation, right[1])
        lifted = _lifted(comparison)
        if linear and relation is RelOp.NE:
            comparison = replace(comparison, loose=frozenset(filter(_is_sum, lifted)))
        elif linear and relation is not RelOp.EQ:
            loose = frozenset(factor for factor in left[1].lifted() if _is_sum(factor) and not self._is_capped(factor))
            comparison = replace(comparison, loose=loose)
        return _Outcome(comparison, factored=bool(lifted))

    def _is_capped(self, factor: FrozenPoly) -> bool:
        """Return whether a row of a sum bounds it from above: a constant, a single positive term, or `_ratio`.

        Args:
            factor: The sum.

        Returns:
            `True` when there is such a row.
        """
        if self._facts.bounds.poly(_poly_thaw(factor)).high is not None:
            return True
        plus = [mono for mono, coeff in factor if coeff > 0]
        if len(plus) < len(factor):
            return len(plus) == 1 and plus[0] != ()
        return all(self._facts.at_least(_poly_atom(atom), 1) for mono in plus for atom in mono)

    def _signed_product(self, poly: Poly) -> tuple[int, _Product] | None:
        """Write a polynomial as a product of factors that are proven not negative.

        Args:
            poly: The polynomial.

        Returns:
            Sign and product with `sign * product == poly`, or `None` when a factor has no proven sign.
        """
        if not poly:
            return 1, _Product(0)
        if not all(_is_transparent(atom) for mono in poly for atom in mono):
            return None
        parts = factor_polynomial(poly)
        if not parts.is_completely_factored():
            return None
        sign = 1 if parts.coeff > 0 else -1
        factors: list[FrozenPoly] = []
        for atom in parts.monomial_gcd:
            if not self._facts.is_nonnegative(atom):
                return None
            factors.append(_poly_freeze(_poly_atom(atom)))
        for linear in parts.linear_factors:
            if not self._facts.at_least(linear, 0):
                linear = _poly_neg(linear)
                sign = -sign
                if not self._facts.at_least(linear, 0):
                    return None
            factors.append(_poly_freeze(linear))
        return sign, _Product(abs(parts.coeff), tuple(factors))

    def _signs(self, poly: Poly, relation: RelOp) -> _Outcome:
        """Compare a product with 0 through the signs of its factors. This is exact.

        `P*Q == 0` is `P == 0 or Q == 0`, `P*Q != 0` is `P != 0 and Q != 0`, and an inequality lists the signs of `P`
        and `Q` that give the product the wanted sign.

        Args:
            poly: Polynomial that is compared with 0.
            relation: `RelOp.GE`, `RelOp.GT`, `RelOp.EQ` or `RelOp.NE`.

        Returns:
            The outcome; it says nothing when the polynomial has a single factor.
        """
        parts = factor_polynomial(poly)
        powers = Counter({_poly_freeze(_poly_atom(atom)): power for atom, power in Counter(parts.monomial_gcd).items()})
        powers.update(_poly_freeze(linear) for linear in parts.linear_factors)
        if not parts.is_completely_factored():
            powers[_poly_freeze(parts.remainder)] += 1
        if powers.total() < 2:
            return _NOTHING
        if relation is RelOp.EQ:
            return replace(_any_of(self._zero(factor, RelOp.EQ) for factor in powers), factored=True)
        if relation is RelOp.NE:
            return replace(_all_of(self._zero(factor, RelOp.NE) for factor in powers), factored=True)
        # An even power and a factor that is not negative have a known sign unless they are 0.
        settled = [
            factor for factor, power in powers.items() if power % 2 == 0 or self._facts.at_least(_poly_thaw(factor), 0)
        ]
        open_factors = [factor for factor in powers if factor not in settled]
        cases = self._sign_cases(open_factors, relation, 1 if parts.coeff > 0 else -1)
        if relation is RelOp.GE:
            outcome = _any_of([*(self._zero(factor, RelOp.EQ) for factor in settled), cases])
        else:
            outcome = _all_of([*(self._zero(factor, RelOp.NE) for factor in settled), cases])
        # The sign of a factor with an even power is not used, and it may be unknown.
        signed = [factor for factor in settled if powers[factor] % 2 == 1]
        return replace(_all_of([outcome, *self._stated_signs(signed)]), factored=True)

    def _stated_signs(self, factors: Iterable[FrozenPoly]) -> list[_Outcome]:
        """Translate `factor >= 0` for factors whose sign may be known only from the literal that is translated.

        The bounds of plain names are rows of the abstraction, but the bounds of floors and remainders are not. For
        example, `(n % 3 - 1) * (m % 2 + 2) >= 0` proves `n % 3 >= 1`. With this sign the literal says nothing more, so
        the sign itself has to be stated.

        Args:
            factors: Factors that are proven not negative.

        Returns:
            Outcomes that hold in every solution.
        """
        found: list[_Outcome] = []
        for factor in dict.fromkeys(factors):
            divided = [atom for mono, _ in factor for atom in mono if not isinstance(atom, VarAtom)]
            if any(self._facts.bounds.is_stated(atom) for atom in divided) and not self._is_plainly_positive(factor):
                found.append(self.translate(_normalize(_poly_thaw(factor), RelOp.GE)))
        return found

    def _is_plainly_positive(self, factor: FrozenPoly) -> bool:
        """Return whether a factor is a remainder, or a floor of a sum of plain names that is proven not negative.

        Args:
            factor: The factor.

        Returns:
            `True` when the factor is not negative by the bounds of plain names alone.
        """
        ((mono, coeff), *others) = factor
        if others or coeff < 0 or len(mono) != 1:
            return False
        atom = mono[0]
        if isinstance(atom, ModAtom):
            return True
        if not isinstance(atom, FloorAtom):
            return False
        if any(not isinstance(part, VarAtom) for inner, _ in atom.inner for part in inner):
            return False
        low = self._facts.bounds.poly(_poly_thaw(atom.inner)).low
        return low is not None and low >= 0

    def _zero(self, factor: FrozenPoly, relation: RelOp) -> _Outcome:
        """Translate `factor == 0` or `factor != 0`.

        Args:
            factor: The factor.
            relation: `RelOp.EQ` or `RelOp.NE`.

        Returns:
            The outcome.
        """
        return self.translate(_normalize(_poly_thaw(factor), relation))

    def _sign_cases(self, factors: Sequence[FrozenPoly], relation: RelOp, sign: int) -> _Outcome:
        """List the signs of factors that make `sign * product(factors) relation 0` true.

        Args:
            factors: Factors of unknown sign, each to an odd power.
            relation: `RelOp.GE` or `RelOp.GT`.
            sign: Sign of the coefficient.

        Returns:
            The outcome. The product of no factors is 1.
        """
        if len(factors) > _MAX_UNKNOWN_SIGNS:
            return _NOTHING
        cases: list[_Outcome] = []
        for signs in itertools.product((1, -1), repeat=len(factors)):
            if math.prod(signs) == sign:
                literals = [
                    _normalize(_poly_thaw(factor) if side > 0 else _poly_neg(_poly_thaw(factor)), relation)
                    for factor, side in zip(factors, signs, strict=True)
                ]
                cases.append(_all_of(self.translate(literal) for literal in literals))
        return _any_of(cases)

    def _against_constant(self, poly: Poly, relation: RelOp) -> _Outcome:
        """Compare a product with a constant: `T + k relation 0` where `T + s` factors for a constant `s`.

        Let `T + s == sign * P` as polynomials, where `sign` is 1 or -1 and `P` is a product of factors that are proven
        not negative. Then `T + k relation 0` is `sign * P relation bound` with `bound = s - k`, whatever `s` is.
        `P >= bound` always holds for `bound <= 0`. `-P >= bound` is `P <= -bound`, which is false for `bound > 0`.
        `P == sign * bound` is false for `sign * bound < 0`, and then `P != sign * bound` is true. Where the literal
        always holds, the signs of the factors are the whole statement, and `_stated_signs` adds them.

        Args:
            poly: Nonlinear polynomial that is compared with 0.
            relation: `RelOp.GE`, `RelOp.EQ` or `RelOp.NE`.

        Returns:
            The outcome.
        """
        terms = {mono: coeff for mono, coeff in poly.items() if mono}
        if len(terms) < 2 or _is_linear_poly(poly):
            return _NOTHING
        for shift in _completing_constants(terms):
            signed = self._signed_product({**terms, (): shift} if shift else terms)
            if signed is None:
                continue
            sign, product = signed
            # sign * product relation bound
            bound = shift - poly.get((), 0)
            if relation is RelOp.GE and sign > 0:
                target: _Target = bound <= 0 or _Comparison(product, RelOp.GE, _Product(bound))
            elif relation is RelOp.GE:
                target = bound <= 0 and _Comparison(_Product(-bound), RelOp.GE, product)
            elif sign * bound < 0:
                target = relation is RelOp.NE
            else:
                target = _Comparison(product, relation, _Product(sign * bound))
            if target is True:
                return replace(_all_of([_Outcome(True), *self._stated_signs(product.factors)]), factored=True)
            return _Outcome(target, factored=True)
        return _NOTHING

    def _constant_split(self, literal: _Literal) -> _Outcome:
        """Split an equality into the cases of `_finite_cases`, and draw the consequences of an inequality.

        `P == 0` holds exactly where, for one of the cases, the atoms have the values of the case and the polynomial
        is 0 at these values. For example, `n*q - n*n == 1` is `n == 1 and q - 1 == 1`. The negation is the
        conjunction of the negated cases. The cases need no proof about signs, so they are right inside a disjunction
        too. The consequences of an inequality only use facts that hold in every solution.

        Args:
            literal: The literal.

        Returns:
            The outcome.
        """
        if literal.op is RelOp.GE:
            simpler = _consequences(literal, self._facts.bounds)
            return replace(_all_of(self.translate(part) for part in simpler), exact=False, factored=True)
        cases = _finite_cases(_poly_thaw(literal.poly), self._facts.bounds)
        if cases is None or len(cases) > self._cases_left:
            return _NOTHING
        self._cases_left -= len(cases)
        outcomes = []
        for values, rest in cases:
            literals = [_normalize({(atom,): 1, (): -value}, literal.op) for atom, value in values.items()]
            parts = [self.translate(part) for part in (*literals, _normalize(rest, literal.op))]
            outcomes.append(_all_of(parts) if literal.op is RelOp.EQ else _any_of(parts))
        return replace(_any_of(outcomes) if literal.op is RelOp.EQ else _all_of(outcomes), factored=True)

    def _against_term(self, poly: Poly, relation: RelOp) -> _Outcome:
        """Compare a product with a single term of the opposite sign: `x*(a - b) - c >= 0`.

        `_sides` does not see this product, because its terms have both signs.

        Args:
            poly: Polynomial that is compared with 0.
            relation: `RelOp.GE`, `RelOp.GT`, `RelOp.EQ` or `RelOp.NE`.

        Returns:
            The outcome for the first term that leaves a product.
        """
        signs = {coeff > 0 for coeff in poly.values()}
        if len(poly) < 3 or len(signs) < 2 or _is_linear_poly(poly):
            return _NOTHING
        for mono, coeff in poly.items():
            rest = self._signed_product({other: value for other, value in poly.items() if other != mono})
            term = self._signed_product({mono: abs(coeff)})
            if rest is None or term is None or (rest[0] > 0) == (coeff > 0):
                continue
            left, right = (rest[1], term[1]) if coeff < 0 else (term[1], rest[1])
            return _Outcome(_Comparison(left, relation, right), factored=True)
        return _NOTHING


def _without(mono: Monomial, removed: Mapping[Atom, int]) -> Iterator[Atom]:
    """Remove atoms from a monomial.

    Args:
        mono: The monomial.
        removed: How often each atom is removed.

    Yields:
        The atoms that stay, in their order.
    """
    left = dict(removed)
    for atom in mono:
        if left.get(atom, 0) > 0:
            left[atom] -= 1
        else:
            yield atom


def _completing_constants(terms: Poly) -> Iterator[int]:
    """List constants that may turn a polynomial into a product: 0, and `b*c/a` for `a*u*v + b*u + c*v`.

    `a * (a*u*v + b*u + c*v + b*c/a) == (a*u + c) * (a*v + b)`, so with this constant the polynomial has two linear
    factors. The constants are suggestions: `factor_polynomial` checks the factors that it finds. For example,
    `a*b - a - b + 1` is `(a - 1) * (b - 1)`.

    Args:
        terms: Polynomial without a constant term.

    Yields:
        The constants.
    """
    yield 0
    quadratic = [mono for mono in terms if len(mono) == 2 and mono[0] != mono[1]]
    if len(terms) == 3 and len(quadratic) == 1:
        first, second = quadratic[0]
        numerator = terms.get((first,), 0) * terms.get((second,), 0)
        if numerator != 0 and numerator % terms[quadratic[0]] == 0:
            yield numerator // terms[quadratic[0]]


# --------------------------------------------------------------------------------------------
# The abstraction and its rows
# --------------------------------------------------------------------------------------------


class _NameTable:
    """Gives each lifted factor its name and collects the rows that hold for it."""

    def __init__(self, facts: _Facts, translator: _Translator, taken: AbstractSet[str]) -> None:
        """Prepare an empty table.

        Args:
            facts: Facts that hold in every solution.
            translator: Translator over the same facts.
            taken: Names of the query.
        """
        self._facts = facts
        self._translator = translator
        self._prefix = "f:"
        while any(name.startswith(self._prefix) for name in taken):
            self._prefix = "f" + self._prefix
        self.names: dict[FrozenPoly, str] = {}

    def name(self, factor: FrozenPoly) -> str:
        """Return the name of a factor, a new one when the factor is not a plain name.

        Args:
            factor: Factor that is proven not negative.

        Returns:
            The name.
        """
        plain = _plain_name(factor)
        if plain is not None:
            return plain
        return self.names.setdefault(factor, f"{self._prefix}{len(self.names)}")

    def term(self, product: _Product) -> MonomialTerm:
        """Write a product over names.

        Args:
            product: The product.

        Returns:
            The monomial.
        """
        if product.coeff == 0:
            return MonomialTerm.const(0)
        return MonomialTerm(product.coeff, tuple(sorted(Counter(map(self.name, product.factors)).items())))

    def rows(self) -> Iterator[MdoComparison | _Target]:
        """List the rows of every name, including names that the rows themselves introduce.

        Yields:
            Statements that hold for the values of the factors in every solution.
        """
        done = 0
        while done < len(self.names):
            factor = list(self.names)[done]
            done += 1
            yield from self._bound_rows(factor)
            yield from self._sum_rows(factor)
            yield from self._residue_rows(factor)
            yield from self._floor_rows(factor)

    def _bound_rows(self, factor: FrozenPoly) -> Iterator[MdoComparison]:
        """Bound a factor by the proven constants.

        Args:
            factor: The factor.

        Yields:
            `f >= low`, and `f <= high` when an upper bound is known.
        """
        poly = _poly_thaw(factor)
        name = MonomialTerm.var(self.name(factor))
        yield MdoComparison(name, RelOp.GE, MonomialTerm.const(max(self._facts.low(poly) or 0, 0)))
        high = self._facts.bounds.poly(poly).high
        if high is not None and high >= 0:
            yield MdoComparison(name, RelOp.LE, MonomialTerm.const(high))

    def _sum_rows(self, factor: FrozenPoly) -> Iterator[MdoComparison]:
        """Bound a sum of terms that are not negative by its terms.

        Let `f = c0 + c1*v1 + ... + cn*vn` be the factor, where each `vi` is a name, a floor or a remainder that is
        proven not negative. If no coefficient is negative, `f` itself is such a sum. If one term `c*u` is positive and
        all others are negative, `c*u == f + |c0| + |c1|*v1 + ...` is such a sum, because `f >= 0` is proven too. So
        `f = a - b` gives rows for `a = f + b`.

        Args:
            factor: The factor. Its terms have degree 1 or 0.

        Yields:
            The rows of `_dominance` and `_ratio` for the sum.
        """
        if len(factor) == 1:
            return
        own = self.name(factor)
        lows = {own: self._facts.low(_poly_thaw(factor)) or 0}
        plus: Poly = {}
        minus: Poly = {}
        for mono, coeff in factor:
            if mono:
                if len(mono) > 1 or not self._facts.is_nonnegative(mono[0]):
                    return
                name = self.name(_poly_freeze(_poly_atom(mono[0])))
                lows[name] = self._facts.low(_poly_atom(mono[0])) or 0
                mono = _name_monomial(name)
            (plus if coeff > 0 else minus)[mono] = abs(coeff)
        if not minus:
            total, parts = MonomialTerm.var(own), plus
        elif len(plus) == 1 and () not in plus:
            ((mono, coeff),) = plus.items()
            total, parts = MonomialTerm.from_poly_term(coeff, mono), {_name_monomial(own): 1, **minus}
        else:
            return
        for row in (*_dominance(total, parts, lows), *_ratio(total, parts, lows)):
            # The bound rows say this already.
            if not (row.rhs.is_constant() and total.coeff * lows[total.powers[0][0]] >= row.rhs.coeff):
                yield row

    def _residue_rows(self, factor: FrozenPoly) -> Iterator[_Target]:
        """Say what the known divisors of the terms mean for their sum.

        Let the factor be `c0 + c1*v1 + ... + cn*vn`, where `di` divides `vi` in every solution. Then `g`, the greatest
        common divisor of all `ci*di`, divides each term but `c0`, so the factor is `c0` modulo `g`. `residue` says this
        with prime powers. The signs of the names and of the coefficients do not matter. For example, `a + 2` with
        `4 | a` is even and no multiple of 4.

        Args:
            factor: The factor.

        Yields:
            Divisibility atoms.
        """
        constant = 0
        modulus = 0
        for mono, coeff in factor:
            if mono:
                modulus = math.gcd(modulus, coeff * self._facts.divisor(mono[0]))
            else:
                constant = coeff
        if modulus > 1:
            target = self._translator.residue(modulus, constant % modulus, _Product(1, (factor,))).target
            assert target is not None
            yield target

    def _floor_rows(self, factor: FrozenPoly) -> Iterator[_Target]:
        """Say how far `d * f` is from `t` for the factor `f = t // d`.

        The divisor `d` is 1 or more, so `t == d*f + t % d` for every integer `t`, also for a negative one. Let the
        remainder lie between `l` and `h` in every solution, where `0 <= l` and `h <= d - 1`. Then `d*f + l <= t` and
        `t <= d*f + h`. For `l == h` both together are `t == d*f + l`. For example, `f = n // 2` has `2*f <= n` and
        `n <= 2*f + 1`, and `n == 2*f` when `n` is proven even.

        The factors of the rows get their names here, so that `rows` lists the rows of these names too.

        Args:
            factor: The factor.

        Yields:
            The rows that compare products of names. When there are many names, rows that need new ones are left out.
        """
        atom = factor[0][0][0] if len(factor) == 1 and factor[0][0] else None
        if not isinstance(atom, FloorAtom):
            return
        remainder = self._facts.bounds.atom(ModAtom(atom.inner, atom.div))
        assert remainder.low is not None and remainder.high is not None
        ends = {remainder.low: RelOp.GE, remainder.high: RelOp.LE}
        if len(ends) == 1:
            ends = {remainder.low: RelOp.EQ}
        for end, relation in ends.items():
            gap = _poly_add(_poly_thaw(atom.inner), {(atom,): atom.div, **_poly_const(end)}, -1)
            target = None if gap is None else self._translator.translate(_normalize(gap, relation)).target
            lifted = _lifted(target)
            if target is None or (len(self.names) >= _MAX_FLOOR_NAMES and not lifted <= self.names.keys()):
                continue
            for part in sorted(lifted, key=_factor_sort_key):
                self.name(part)
            yield target


def _dominance(total: MonomialTerm, parts: Poly, lows: Mapping[str, int]) -> Iterator[MdoComparison]:
    """Apply the Dominance Lemma: a sum of terms that are not negative is at least each of them.

    Let `m*X == c0 + c1*v1 + ... + cn*vn` with `c0 >= 0`, all `ci >= 1` and all `vi >= 0`. The sum without one term is
    not negative, so `m*X` is at least this term. It is greater where the rest is 1 or more, which holds when `c0 >= 1`
    or when another `vi` is proven to be 1 or more.

    Args:
        total: Value of the sum, a multiple of one name.
        parts: Linear sum of names with positive coefficients.
        lows: Proven lower bound of each name, 0 or more.

    Yields:
        The rows. A row is strict where another term of the sum is proven to be 1 or more.
    """
    positive = {name for name, low in lows.items() if low >= 1}
    for row in dominance_constraints_for_factor(total.powers[0][0], parts, positive):
        yield replace(row, lhs=total)


def _ratio(total: MonomialTerm, parts: Poly, lows: Mapping[str, int]) -> Iterator[MdoComparison]:
    """Bound a sum from above by the product of its names.

    Let `m*X == c0 + c1*v1 + ... + cn*vn` with `c0 >= 0`, all `ci >= 1` and `vi >= li >= 1`. Divide the sum by
    `V = v1*...*vn`. The quotient is `c0/V + c1/(V/v1) + ... + cn/(V/vn)`. No term of it grows when a name grows, so it
    is greatest at the lower bounds: `m*X / V <= (c0 + c1*l1 + ... + cn*ln) / (l1*...*ln)`. The row is this inequality
    without fractions. For example, `b >= 2` gives `1 + b <= 3/2 * b`, which is `2*f <= 3*b`.

    Args:
        total: Value of the sum, a multiple of one name.
        parts: Linear sum of names with positive coefficients.
        lows: Proven lower bound of each name, 0 or more.

    Yields:
        The row, when every name in the sum is proven to be 1 or more.
    """
    names = sorted(mono[0].name for mono in parts if mono and isinstance(mono[0], VarAtom))
    corner = {_name_monomial(name): lows[name] for name in names}
    if names and min(corner.values()) >= 1:
        lower = total.coeff * math.prod(corner.values())
        upper = sum(coeff * corner.get(mono, 1) for mono, coeff in parts.items())
        common = math.gcd(lower, upper)
        product = MonomialTerm(upper // common, tuple((name, 1) for name in names))
        yield MdoComparison(replace(total, coeff=lower // common), RelOp.LE, product)


def _name_monomial(name: str) -> Monomial:
    """Return the monomial of a single name.

    Args:
        name: The name.

    Returns:
        Monomial with one `VarAtom`.
    """
    return (VarAtom(name, classify_var_kind(name)),)


def _prune(target: _Target, lifted: AbstractSet[FrozenPoly]) -> _Target | None:
    """Leave out comparisons that say nothing, so that they do not cost a name.

    Args:
        target: The target.
        lifted: Factors that get a name in any case.

    Returns:
        A target that follows from the given one, or `None`.
    """
    if isinstance(target, _Junction):
        parts = [_prune(part, lifted) for part in target.parts]
        kept = tuple(part for part in parts if part is not None)
        if len(kept) < len(parts) and not target.conjunction:
            return None
        return _Junction(target.conjunction, kept) if len(kept) > 1 else kept[0] if kept else None
    if isinstance(target, _Comparison) and not target.loose <= lifted:
        return None
    return target


def _multiplied_factors(target: _Target | None) -> frozenset[FrozenPoly]:
    """List the factors of a target that need a new name and stand in a product with another factor.

    Args:
        target: The target.

    Returns:
        The factors.
    """
    if isinstance(target, _Junction):
        return frozenset().union(*(_multiplied_factors(part) for part in target.parts))
    products: tuple[_Product, ...] = ()
    if isinstance(target, _Comparison):
        products = (target.left, target.right)
    elif isinstance(target, _Divisibility):
        products = (target.product,)
    return frozenset().union(*(product.lifted() for product in products if len(product.factors) >= 2))


def _firm_factors(target: _Target | None) -> frozenset[FrozenPoly]:
    """List the factors that get a name whatever `_prune` leaves out.

    Args:
        target: The target.

    Returns:
        The factors.
    """
    if isinstance(target, _Junction):
        return frozenset().union(*(_firm_factors(part) for part in target.parts))
    if isinstance(target, _Comparison) and target.loose:
        return frozenset()
    return _lifted(target)


class _AbstractionWriter:
    """Writes targets as Z3 formulas of the fragment `QF_MDO`."""

    def __init__(self, table: _NameTable, writer: _TermWriter, z3: Any, ctx: Any) -> None:
        """Prepare a writer.

        Args:
            table: Names of the factors.
            writer: Writer of terms.
            z3: Loaded `z3` module.
            ctx: Z3 context of the formulas.
        """
        self._table = table
        self._writer = writer
        self._z3 = z3
        self._ctx = ctx

    def constant(self, value: bool) -> Any:
        """Write a truth value.

        Args:
            value: The value.

        Returns:
            Z3 Boolean constant.
        """
        return self._z3.BoolVal(value, self._ctx)

    def junction(self, conjunction: bool, parts: Sequence[Any]) -> Any:
        """Write a conjunction or a disjunction.

        Args:
            conjunction: `True` for a conjunction.
            parts: Z3 formulas.

        Returns:
            Z3 formula.
        """
        if len(parts) <= 1:
            return parts[0] if parts else self.constant(conjunction)
        return self._z3.And(*parts) if conjunction else self._z3.Or(*parts)

    def write(self, target: MdoComparison | MdoDivisibility | _Target) -> Any:
        """Write a target or a row.

        Args:
            target: The target.

        Returns:
            Z3 formula.
        """
        if isinstance(target, bool):
            return self.constant(target)
        if isinstance(target, _Junction):
            return self.junction(target.conjunction, [self.write(part) for part in target.parts])
        if isinstance(target, _Comparison):
            target = MdoComparison(self._table.term(target.left), target.op, self._table.term(target.right))
        elif isinstance(target, _Divisibility):
            target = MdoDivisibility(target.modulus, self._table.term(target.product), target.negated)
        if isinstance(target, MdoDivisibility):
            remainder = self._term(target.term) % self._writer.number(target.modulus)
            return remainder != 0 if target.negated else remainder == 0
        left, right = self._term(target.lhs), self._term(target.rhs)
        relations = {
            RelOp.EQ: lambda: left == right,
            RelOp.NE: lambda: left != right,
            RelOp.LE: lambda: left <= right,
            RelOp.LT: lambda: left < right,
            RelOp.GE: lambda: left >= right,
            RelOp.GT: lambda: left > right,
        }
        return relations[target.op]()

    def _term(self, term: MonomialTerm) -> Any:
        """Write a monomial.

        Args:
            term: The monomial.

        Returns:
            Z3 integer term.
        """
        names = [self._writer.name(name) for name, power in term.powers for _ in range(power)]
        return self._writer.product(term.coeff, names)


# --------------------------------------------------------------------------------------------
# The result of the pre-pass
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FactoredQuery:
    """Result of `factor_query`. All Z3 formulas belong to one private context.

    Attributes:
        assertions: The query, copied into the private context.
        abstraction: `QF_MDO` assertions that every solution of the query satisfies once `definitions` give the new
            names their values.
        definitions: Polynomial of each new name. Names `p:k` that the query defines are replaced by their products, and
            names that a top-level equality gives a term by this term, unless `replace_names` was off.
        factored_formula: Equisatisfiable formula: the query, `f_L == L` for each new name, and the abstraction. Its
            solutions are exactly the solutions of the query with the values of the new names.
        stats: Size of the pre-pass.
        context: The private Z3 context.
    """

    assertions: tuple[Any, ...]
    abstraction: tuple[Any, ...]
    definitions: Mapping[str, Poly]
    factored_formula: tuple[Any, ...]
    stats: FactoredStats
    context: Any
    _defaults: Mapping[str, int]
    _gone: tuple[tuple[str, Poly], ...]
    _changed: bool
    _splits: tuple[tuple[str, Any], ...]
    _multiplied: tuple[str, ...]
    _z3: Any

    def factor_values(self, model: Mapping[str, int]) -> dict[str, int]:
        """Evaluate the new names at a point of the query.

        Args:
            model: Value of every name of the query that occurs in a factor.

        Returns:
            Value of each new name. A name is left out when its value is too long to write out.
        """
        lengths = _Lengths()
        values = {name: _poly_value(poly, model, lengths) for name, poly in self.definitions.items()}
        return {name: value for name, value in values.items() if value is not None}

    def is_solution(self, model: Mapping[str, int]) -> bool:
        """Check a point on the query with exact Python integers.

        Args:
            model: Value of every name of the query.

        Returns:
            Whether every assertion of the query is true.
        """
        return satisfies(self.assertions, model, self._z3)

    def candidate_models(self, model: Mapping[str, int]) -> Iterator[dict[str, int]]:
        """List points of the query that a model of the abstraction suggests. None of them is checked.

        The first point takes the values of the model. The others repair names so that each factor gets the value of
        its new name: for `f = a + b` they set `a = f - b` or `b = f - a`, and for `f = n // 2` they set `n = 2 * f` or
        `n = 2 * f + 1`.

        Args:
            model: Model of the abstraction. A name without a value gets its bound that is nearest to 0.

        Yields:
            Values of all names of the query, without repetition.
        """
        plain = {name: model.get(name, default) for name, default in self._defaults.items()}
        seen: list[dict[str, int]] = []
        for repair in (plain, self._repaired(plain, model, last=False), self._repaired(plain, model, last=True)):
            point = self._completed(repair)
            if point not in seen:
                seen.append(point)
                yield point

    def checked_model(self, model: Mapping[str, int]) -> dict[str, int] | None:
        """Return the first candidate that satisfies the query.

        Args:
            model: Model of the abstraction.

        Returns:
            Model of the query, checked with exact Python integers, or `None`.
        """
        return next(filter(self.is_solution, self.candidate_models(model)), None)

    def factor_names(self) -> tuple[str, ...]:
        """List the names of the query that occur inside factors.

        Returns:
            Sorted names. When they have fixed values, every new name has a fixed value too.
        """
        return self._names_inside(self.definitions)

    def names_to_fix(self) -> tuple[tuple[str, ...], ...]:
        """List the sets of names whose values `solve_factored` fixes, the best first.

        Returns:
            The names inside those factors that stand in a product with another factor, then `factor_names`. The first
            set already makes each of these products a product of names and numbers, and since it fixes fewer names, a
            refutation excludes more. Equal sets are listed once and an empty set never.
        """
        chosen = (self._names_inside(self._multiplied), self.factor_names())
        return tuple(names for names in dict.fromkeys(chosen) if names)

    def _names_inside(self, factors: Iterable[str]) -> tuple[str, ...]:
        """List the names of the query that occur inside some factors.

        Args:
            factors: New names of the factors.

        Returns:
            Sorted names.
        """
        atoms: set[VarAtom] = set()
        for name in factors:
            _poly_vars(self.definitions[name], atoms)
        return tuple(sorted(atom.name for atom in atoms))

    def with_values(self, values: Mapping[str, int]) -> tuple[Any, ...]:
        """Fix names of the query.

        Args:
            values: Values by name.

        Returns:
            Assertions equivalent to the query and `name == value` for each value.
        """
        writer = _TermWriter(self._z3, self.context)
        pairs = [(writer.name(name), writer.number(value)) for name, value in values.items()]
        replaced = [self._z3.substitute(assertion, *pairs) for assertion in self.assertions]
        return (*replaced, *(name == value for name, value in pairs))

    def _repaired(self, plain: Mapping[str, int], model: Mapping[str, int], *, last: bool) -> dict[str, int]:
        """Change one name per factor so that the factor gets the value of its new name.

        Args:
            plain: Values of the names of the query.
            model: Model of the abstraction.
            last: Whether to change the last fitting name of a factor and not the first.

        Returns:
            New values. A factor without a fitting name stays as it is.
        """
        point = dict(plain)
        lengths = _Lengths()
        # The factors that the rows introduce come last. The factors of the query have the last word on a name.
        for name, poly in reversed(list(self.definitions.items())):
            wanted = model.get(name, 0)
            moves = [move for move in _moves(poly, wanted, wanted, point, lengths) if move[1] >= 0]
            if moves and _poly_value(poly, point, lengths) != wanted:
                changed, value = moves[-1 if last else 0]
                point[changed] = value
        return point

    def _completed(self, plain: Mapping[str, int]) -> dict[str, int]:
        """Add the values of the names that an equality gives a term, and of the names `p:k` that the query defines.

        Args:
            plain: Values of all other names.

        Returns:
            Values of all names. A name is left out when its value is too long to write out.
        """
        point = dict(plain)
        lengths = _Lengths()
        for name, term in reversed(self._gone):
            value = _poly_value(term, point, lengths)
            if value is None:
                del point[name]
            else:
                point[name] = value
        for name, expr in self._splits:
            (value,) = _evaluate([expr], point, self._z3, lengths)
            if value is not None:
                point[name] = value
        return point


def _moves(poly: Poly, low: int, high: int, point: Mapping[str, int], lengths: _Lengths) -> Iterator[tuple[str, int]]:
    """List changes of one name that bring a polynomial into an interval.

    A term `c * v` of degree 1 changes `v`. A term `c * (t // d)` changes a name in `t`, since `t // d` lies in `[l, h]`
    exactly where `t` lies in `[d*l, d*h + d - 1]`. The new value of a name leaves the same remainder as its present
    value when it is divided by the number of values that fit, so that `v % d` stays the same for `v // d`.

    Args:
        poly: The polynomial.
        low: Least wanted value.
        high: Greatest wanted value, `low` or more.
        point: Value of every name in the polynomial.
        lengths: Limit on the length of the numbers.

    Yields:
        Names with their new values. They are suggestions, which the caller checks.
    """
    now = _poly_value(poly, point, lengths)
    for mono, coeff in poly.items():
        if now is None or len(mono) != 1 or not isinstance(mono[0], VarAtom | FloorAtom):
            continue
        atom = mono[0]
        value = _atom_value(atom, point, lengths)
        if value is None:
            continue
        others = now - coeff * value
        # `least <= atom <= greatest` says that the polynomial lies in the interval.
        ends = (low - others, high - others) if coeff > 0 else (others - high, others - low)
        least, greatest = -(-ends[0] // abs(coeff)), ends[1] // abs(coeff)
        if least > greatest:
            continue
        if isinstance(atom, FloorAtom):
            inner = _poly_thaw(atom.inner)
            yield from _moves(inner, atom.div * least, atom.div * greatest + atom.div - 1, point, lengths)
        else:
            yield atom.name, least + (value - least) % (greatest - least + 1)


def _poly_value(poly: Poly, model: Mapping[str, int], lengths: _Lengths) -> int | None:
    """Evaluate a polynomial without opaque atoms.

    Args:
        poly: The polynomial.
        model: Values of names.
        lengths: Limit on the length of the numbers.

    Returns:
        Its value, or `None` when a name has no value or a number may be too long.
    """
    terms = []
    for mono, coeff in poly.items():
        factors = [coeff]
        for atom in mono:
            value = _atom_value(atom, model, lengths)
            if value is None:
                return None
            factors.append(value)
        term = _product_value(factors, lengths)
        if term is None:
            return None
        terms.append(term)
    return _sum_value(terms, lengths)


def _atom_value(atom: Atom, model: Mapping[str, int], lengths: _Lengths) -> int | None:
    """Evaluate an atom.

    Args:
        atom: Name, floor or remainder.
        model: Values of names.
        lengths: Limit on the length of the numbers.

    Returns:
        Its value, or `None` when a name has no value or a number may be too long.
    """
    if isinstance(atom, VarAtom):
        return model.get(atom.name)
    assert not isinstance(atom, OpaqueAtom)
    inner = _poly_value(_poly_thaw(atom.inner), model, lengths)
    if inner is None or not lengths.allow(inner.bit_length()):
        return None
    return inner // atom.div if isinstance(atom, FloorAtom) else inner % atom.mod


def _ordered_splits(splits: Mapping[str, Any], z3: Any) -> tuple[tuple[str, Any], ...]:
    """Order the definitions `p:k == expr` so that each uses only names defined before it.

    Args:
        splits: Acyclic definitions.
        z3: Loaded `z3` module.

    Returns:
        The definitions in order.
    """
    ordered: dict[str, Any] = {}
    for root in splits:
        stack = [(root, False)]
        while stack:
            name, ready = stack.pop()
            if ready:
                ordered[name] = splits[name]
            elif name in splits and name not in ordered:
                stack.append((name, True))
                stack.extend((used, False) for used in _collect_ast_vars(splits[name], z3))
    return tuple(ordered.items())


def _constants(assertions: Sequence[Any], z3: Any) -> Iterator[Any]:
    """List the uninterpreted constants of assertions, of any sort, in order of first appearance.

    Args:
        assertions: Z3 Boolean expressions.
        z3: Loaded `z3` module.

    Yields:
        Each constant once. Two constants can have the same name.
    """
    seen: set[int] = set()
    stack = list(reversed(assertions))
    while stack:
        node = stack.pop()
        if node.get_id() in seen or not z3.is_app(node):
            continue
        seen.add(node.get_id())
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            yield node
        stack.extend(reversed(node.children()))


def _integer_names(assertions: Sequence[Any], z3: Any) -> dict[str, bool]:
    """List the integer and Boolean names of assertions.

    Args:
        assertions: Z3 Boolean expressions.
        z3: Loaded `z3` module.

    Returns:
        Whether each name is an integer name, in order of first appearance.
    """
    return {
        node.decl().name(): z3.is_int(node)
        for node in _constants(assertions, z3)
        if z3.is_int(node) or z3.is_bool(node)
    }


def _has_shared_name(assertions: Sequence[Any], z3: Any) -> bool:
    """Return whether two constants have the same name.

    Z3 keeps `Int(0)` and `Int("k!0")` apart, and `Int("x")` and `Bool("x")`, but their names are equal.

    Args:
        assertions: Z3 Boolean expressions.
        z3: Loaded `z3` module.

    Returns:
        `True` when a name does not say which constant it means.
    """
    names = [node.decl().name() for node in _constants(assertions, z3)]
    return len(set(names)) < len(names)


def factor_query(assertions: Sequence[Any], z3: Any | None = None, *, replace_names: bool = True) -> FactoredQuery:
    """Factor the atoms of a query and abstract it into `QF_MDO`.

    Args:
        assertions: Z3 Boolean expressions over integers, read as a conjunction. Any Boolean structure is allowed.
            What the pre-pass cannot read is dropped from the abstraction and stays in the factored formula. When two
            constants have the same name, that is the whole query.
        z3: Optional loaded `z3` module (imported lazily if omitted).
        replace_names: Whether to put the terms that top-level equalities give to names in their place. Either form can
            say atoms that the other one cannot: with `k == 2*n + 1` in place of `k`, the product `m == k*k` becomes a
            sum of four terms.

    Returns:
        The abstraction, the definitions of the new names and the factored formula.
    """
    module = _load_z3(z3)
    ctx = module.Context()
    held = tuple(assertion.translate(ctx) for assertion in assertions)
    names = _integer_names(held, module)
    splits: dict[str, Any] = {}
    gone: tuple[tuple[str, Poly], ...] = ()
    changed = False
    formula = _Formula(_Shape.UNREADABLE)
    if not _has_shared_name(held, module):
        splits, remaining = _extract_product_splits(held, module)
        for name in [name for name in splits if not names.get(name, False)]:
            # A definition of a Boolean or a real number is no product.
            value = splits.pop(name)
            remaining.append(module.Const(name, value.sort()) == value)
        reader = _FormulaReader(_TermReader(module, splits), module)
        read = _both([reader.read(assertion) for assertion in remaining])
        formula, gone = _with_replacements(read) if replace_names else (read, ())
        changed = formula is not read

    writer = _TermWriter(module, ctx)
    facts = _Facts(_with_consequences(_top_level(formula)), writer, module, ctx)
    translator = _Translator(facts)
    leaves = _leaves(formula)
    outcomes = {leaf: translator.translate(leaf.literal) if leaf.literal else _NOTHING for leaf in leaves}
    firm = frozenset[FrozenPoly]().union(*(_firm_factors(outcome.target) for outcome in outcomes.values()))
    targets = {
        leaf: None if outcome.target is None else _prune(outcome.target, firm) for leaf, outcome in outcomes.items()
    }

    table = _NameTable(facts, translator, names.keys())
    output = _AbstractionWriter(table, writer, module, ctx)
    plain = [name for name, is_integer in names.items() if is_integer and name not in splits]
    intervals = {name: facts.bounds.atom(_name_monomial(name)[0]) for name in plain}
    body = _write_formula(formula, targets, output)
    rows: dict[Any, None] = {}
    for row in table.rows():
        if row is not True:
            rows[row] = None
    abstraction = [output.write(row) for name in plain for row in _name_rows(name, intervals[name], facts)]
    abstraction.extend(output.write(row) for row in rows)
    abstraction.extend(body)
    if facts.contradictory or any(module.is_false(part) for part in abstraction):
        abstraction = [output.constant(False)]
        table.names.clear()
    definitions = {name: _poly_thaw(factor) for factor, name in table.names.items()}
    multiplied = frozenset[FrozenPoly]().union(*(_multiplied_factors(target) for target in targets.values()))
    dropped = sum(target is None for target in targets.values())
    stats = FactoredStats(
        atoms=len(leaves),
        factored=sum(outcomes[leaf].factored and targets[leaf] is not None for leaf in leaves),
        weakened=sum(
            targets[leaf] is not None and not (outcomes[leaf].exact and targets[leaf] == outcomes[leaf].target)
            for leaf in leaves
        ),
        dropped=dropped,
        names=len(definitions),
    )
    return FactoredQuery(
        assertions=held,
        abstraction=tuple(abstraction),
        definitions=MappingProxyType(definitions),
        factored_formula=(
            *held,
            *(writer.name(name) == writer.poly(poly) for name, poly in gone),
            *(writer.name(name) == writer.poly(poly) for name, poly in definitions.items()),
            *abstraction,
        ),
        stats=stats,
        context=ctx,
        _defaults=MappingProxyType(
            {
                name: _nearest_to_zero(intervals[name]) if name in intervals else False
                for name in names
                if name not in splits
            }
        ),
        _gone=gone,
        _changed=changed,
        _splits=_ordered_splits(splits, module),
        _multiplied=tuple(name for factor, name in table.names.items() if factor in multiplied),
        _z3=module,
    )


def _nearest_to_zero(bound: _Interval) -> int:
    """Return the value of an interval that is nearest to 0.

    Args:
        bound: The interval.

    Returns:
        The value.
    """
    if bound.low is not None and bound.low > 0:
        return bound.low
    return min(0, bound.high) if bound.high is not None else 0


def _name_rows(name: str, bound: _Interval, facts: _Facts) -> Iterator[MdoComparison]:
    """State the proven bounds of a name of the query.

    Args:
        name: The name.
        bound: Its interval.
        facts: Facts that hold in every solution.

    Yields:
        `name >= low` and `name <= high` when the name is proven not negative, else nothing.
    """
    if not facts.is_nonnegative(_name_monomial(name)[0]):
        return
    term = MonomialTerm.var(name)
    yield MdoComparison(term, RelOp.GE, MonomialTerm.const(max(bound.low or 0, 0)))
    if bound.high is not None and bound.high >= 0:
        yield MdoComparison(term, RelOp.LE, MonomialTerm.const(bound.high))


def _write_formula(
    formula: _Formula, targets: Mapping[_Formula, _Target | None], output: _AbstractionWriter
) -> list[Any]:
    """Write the abstraction of a formula: the target of each leaf, and *true* where a leaf has none.

    A leaf occurs only under conjunctions and disjunctions, so replacing it by a weaker formula weakens the whole.

    Args:
        formula: Negation normal form.
        targets: Target of each leaf.
        output: Writer of the abstraction.

    Returns:
        Z3 formulas, read as a conjunction.
    """
    # `None` stands for *true*, which leaves a conjunction and swallows a disjunction.
    written: dict[_Formula, Any] = {
        leaf: None if target is None or target is True else output.write(target) for leaf, target in targets.items()
    }
    written[_TRUE] = None
    written[_FALSE] = output.constant(False)
    stack = [(formula, False)]
    while stack:
        node, ready = stack.pop()
        if node in written:
            continue
        if not ready:
            stack.append((node, True))
            stack.extend((child, False) for child in node.children)
            continue
        parts = [written[child] for child in node.children]
        if node.shape is _Shape.AND:
            kept = [part for part in parts if part is not None]
            written[node] = output.junction(True, kept) if kept else None
        else:
            written[node] = None if any(part is None for part in parts) else output.junction(False, parts)
    conjuncts = formula.children if formula.shape is _Shape.AND else (formula,)
    return [written[conjunct] for conjunct in conjuncts if written[conjunct] is not None]


# --------------------------------------------------------------------------------------------
# The solver
# --------------------------------------------------------------------------------------------


def stock_z3(timeout_ms: int | None = None, rlimit: int | None = None, z3: Any | None = None) -> AssertionSolver:
    """Make a solver from stock Z3, for the fallback or as a stand-in for the `QF_MDO` solver.

    Args:
        timeout_ms: Time limit per query in milliseconds. Z3 does not look at it while it multiplies huge integers.
        rlimit: Limit in Z3 resource units per query, which is deterministic.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        A solver that works in a new context for each query.
    """
    module = _load_z3(z3)

    def solve(assertions: Sequence[Any]) -> Answer:
        """Decide assertions with Z3's default solver.

        Args:
            assertions: Z3 Boolean expressions, read as a conjunction.

        Returns:
            Verdict and model of Z3; the model is not checked.
        """
        ctx = module.Context()
        solver = module.Solver(ctx=ctx)
        if timeout_ms is not None:
            solver.set("timeout", timeout_ms)
        if rlimit is not None:
            solver.set("rlimit", rlimit)
        copies = [assertion.translate(ctx) for assertion in assertions]
        solver.add(copies)
        status = solver.check()
        if status != module.sat:
            return Answer(FactoredVerdict.UNSAT if status == module.unsat else FactoredVerdict.UNKNOWN)
        model = solver.model()
        values: dict[str, int] = {}
        for name, is_integer in _integer_names(copies, module).items():
            if is_integer:
                value = model.eval(module.Int(name, ctx), model_completion=True)
                values[name] = _numeral_value(value, module)
            else:
                values[name] = module.is_true(model.eval(module.Bool(name, ctx), model_completion=True))
        return Answer(FactoredVerdict.SAT, values)

    return solve


def _default_solver(z3: Any, limits: Any | None) -> AssertionSolver:
    """Load the exact `QF_MDO` solver.

    Args:
        z3: Loaded `z3` module.
        limits: `MdoLimits`, or `None` for the defaults of the solver. All calls together may take `steps` steps.

    Returns:
        The solver.
    """
    # Imported here so that the pre-pass and its tests do not need the solver.
    from experimental.tensor_nia.qf_mdo_solver import MdoLimits, solve_qf_mdo

    whole = MdoLimits() if limits is None else limits
    left = whole.steps

    def solve(assertions: Sequence[Any]) -> SolverAnswer:
        """Decide `QF_MDO` assertions.

        Args:
            assertions: Z3 Boolean expressions, read as a conjunction.

        Returns:
            Verdict and model.
        """
        nonlocal left
        answer = solve_qf_mdo(assertions, z3, replace(whole, steps=left))
        left = max(0, left - answer.stats.steps)
        return answer

    return solve


def _verdict(answer: SolverAnswer) -> FactoredVerdict:
    """Read the verdict of a solver.

    Args:
        answer: Answer of the solver.

    Returns:
        The verdict.
    """
    return FactoredVerdict(str(answer.verdict).lower())


def _solve_rounds(
    query: FactoredQuery, decide: AssertionSolver, rounds: int, *, replace_names: bool
) -> FactoredResult:
    """Run steps 1 to 3 of `solve_factored` on one form of a query.

    Args:
        query: The form.
        decide: Solver of the abstraction.
        rounds: Largest number of models of the abstraction to look at.
        replace_names: The form, as for `factor_query`. The queries with fixed names take it too.

    Returns:
        The answer, `UNKNOWN` when the fallback should decide.
    """
    module = query._z3
    choices = query.names_to_fix()
    tried: list[dict[str, int]] = []
    excluded: list[Any] = []
    used = 0
    proof = True
    reason = f"no answer after {rounds} models of the abstraction"

    def result(
        verdict: FactoredVerdict, stage: FactoredStage, text: str, model: Mapping[str, int] | None = None
    ) -> FactoredResult:
        """Build the answer.

        Args:
            verdict: The verdict.
            stage: What settled the query.
            text: One sentence on how.
            model: Checked model of the query for `SAT`.

        Returns:
            The answer.
        """
        return FactoredResult(verdict, model, stage, text, used, query.stats)

    while used < rounds:
        answer = decide([*query.abstraction, *excluded])
        verdict = _verdict(answer)
        if verdict is FactoredVerdict.UNSAT and proof:
            if not excluded:
                return result(verdict, FactoredStage.ABSTRACTION, "the abstraction has no solution")
            return result(verdict, FactoredStage.FIXED_FACTORS, "no values of the names inside factors fit")
        if verdict is not FactoredVerdict.SAT or answer.model is None:
            reason = "the solver of the abstraction gave no model"
            break
        used += 1
        model = query.checked_model(answer.model)
        if model is not None:
            return result(FactoredVerdict.SAT, FactoredStage.MODEL, "a model of the abstraction fits the query", model)
        if not choices:
            reason = "a model of the abstraction does not fit the query, and there is no factor to fix"
            break
        points = list(query.candidate_models(answer.model))
        # In a repaired point the factors have the values of the model, so it comes before the plain point.
        point = next((new for new in (*points[1:], points[0]) if new not in tried), points[0])
        tried.append(point)
        fixed = None
        for names in choices:
            values = {name: point[name] for name in names}
            if max(abs(value).bit_length() for value in values.values()) > _FIXED_BITS:
                continue
            fixed = values
            rest = factor_query(query.with_values(values), module, replace_names=replace_names)
            answer = decide(rest.abstraction)
            verdict = _verdict(answer)
            if verdict is FactoredVerdict.UNSAT:
                break
            if verdict is FactoredVerdict.SAT and answer.model is not None:
                model = rest.checked_model(answer.model)
                if model is not None and query.is_solution(model):
                    text = "a model of the abstraction fits the query once the names inside factors are fixed"
                    return result(FactoredVerdict.SAT, FactoredStage.FIXED_FACTORS, text, model)
        if fixed is None:
            reason = "a model of the abstraction does not fit the query, and its values are too large to fix"
            break
        # Values that are not refuted are left out too, but then the search proves nothing any more.
        proof = proof and verdict is FactoredVerdict.UNSAT
        writer = _TermWriter(module, query.context)
        excluded.append(module.Or(*(writer.name(name) != writer.number(value) for name, value in fixed.items())))

    return result(FactoredVerdict.UNKNOWN, FactoredStage.OPEN, reason)


def solve_factored(
    assertions: Sequence[Any],
    z3: Any | None = None,
    limits: Any | None = None,
    fallback: AssertionSolver | None = None,
    *,
    solver: AssertionSolver | None = None,
    rounds: int = 8,
) -> FactoredResult:
    """Decide a query through its factored form.

    1. Solve the abstraction. No solution means that the query has none.
    2. Check the candidate models on the query with exact Python integers.
    3. Give the names inside factors the values of a candidate, first only those of `FactoredQuery.names_to_fix` that
       stand in products, then all. Every factor is then a number, and the abstraction of what is left is exact as far
       as `QF_MDO` can say its atoms. A solution is a model of the query, after the same check. No solution excludes
       these values, and step 1 runs again with that fact.
    4. When these steps end without an answer and `_with_replacements` may have changed one of the queries, do them
       again without it. Each form finds answers that the other one misses, and an answer of either is right.
    5. Give the factored formula to the fallback.

    Args:
        assertions: Z3 Boolean expressions over integers, read as a conjunction.
        z3: Optional loaded `z3` module (imported lazily if omitted).
        limits: `MdoLimits` for the default solver; not used when `solver` is given. Its steps are for all rounds
            together.
        fallback: Solver of the factored formula, for example `stock_z3(timeout_ms=1000)`. `None` leaves the query open.
        solver: Solver of the abstraction; `solve_qf_mdo` when omitted.
        rounds: Largest number of models of the abstraction to look at, for each form of the query.

    Returns:
        The answer. `SAT` always has a model that was checked on `assertions`.
    """
    module = _load_z3(z3)
    decide = solver if solver is not None else _default_solver(module, limits)
    query = factor_query(assertions, module)
    found = _solve_rounds(query, decide, rounds, replace_names=True)
    # Without a replacement in the query or for a name with a fixed value, the search would be the same.
    replaced = query._changed or (found.rounds and query.names_to_fix())
    if found.verdict is FactoredVerdict.UNKNOWN and replaced:
        plain = factor_query(assertions, module, replace_names=False)
        again = _solve_rounds(plain, decide, rounds, replace_names=False)
        known = again.verdict is not FactoredVerdict.UNKNOWN
        found = replace(again if known else found, rounds=found.rounds + again.rounds)
    if found.verdict is not FactoredVerdict.UNKNOWN or fallback is None:
        return found
    answer = fallback(query.factored_formula)
    verdict = _verdict(answer)
    stage = FactoredStage.FALLBACK
    if verdict is FactoredVerdict.UNSAT:
        return replace(found, verdict=verdict, stage=stage, reason="the fallback refuted the factored formula")
    if verdict is FactoredVerdict.SAT and answer.model is not None:
        model = query.checked_model(answer.model)
        if model is not None:
            text = "the fallback found a model that fits the query"
            return replace(found, verdict=verdict, model=model, stage=stage, reason=text)
        return replace(found, reason="the model of the fallback could not be checked on the query")
    return found

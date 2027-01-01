"""Exact solver for `QF_MDO`: products compared with products, and divisibility of products by constants.

Implements the decision procedure of `experimental/tensor_nia/qf-mdo-spec.md` for any Boolean combination of
literals:

- `solve_qf_mdo` takes Z3 assertions. It lowers their atoms, solves the top-level facts, and then lets a
  propositional solver propose sets of literals until one has a model or none is left.
- `solve_conjunction` takes one `MdoConjunction`. It splits the names into zero and positive ones (Phase 0) and
  hands the rest to `qf_mdo_positive.PositiveSolver` (Tiers 1 to 3).

For example, `a*b == c*d`, `4 | a`, `4 | b`, `4 !| c`, `8 !| d` with `c, d >= 1` is `UNSAT` in Tier 2: the
exponents of 2 on the left add up to 4 or more, and those on the right to 3 or less.

`UNSAT` is a proof. `SAT` comes with a model that `holds` has checked on the original assertions with exact
integers. `UNKNOWN` means that a query is outside the part of the fragment that `solve_qf_mdo` reads, that a model
could not be checked, or that a limit of `MdoLimits` was reached. The limits count steps and bits, never time, so an
answer does not depend on the machine.
"""
from __future__ import annotations

import functools
import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import z3 as z3_module

from experimental.tensor_nia.log_lp import BudgetExceeded, StepBudget
from experimental.tensor_nia.qf_mdo_ir import (
    MdoComparison,
    MdoConjunction,
    MdoDivisibility,
    MonomialTerm,
    SignClass,
    SignPropagationResult,
    _lower_mdo_atom,
    _v_p,
)
from experimental.tensor_nia.qf_mdo_positive import (
    MAX_RLIMIT,
    RLIMIT_PER_STEP,
    PositiveSolver,
    Tier,
    resources_used,
)
from experimental.tensor_nia.qf_mdo_system import Arithmetic, OrderRow, PositiveSystem, PrimeRow, RatioRow
from experimental.tensor_nia.smt_classifier import (
    _MAX_COEFF_BITS,
    _MAX_DEGREE,
    _MAX_NESTED_DIVISIONS,
    _MAX_POLY_TERMS,
    _NEGATE_OP,
    OpaqueAtom,
    OpaqueKind,
    Poly,
    RelOp,
    VarAtom,
    _classify_atom,
    _collect_ast_vars,
    _collect_nonneg_vars,
    _extract_product_splits,
    _is_trivial_nonneg_ineq,
    _poly_atom,
    _poly_vars,
    _PolyBuilder,
)

# Steps charged for one round of Phase 0.
_SIGN_STEPS = 10
# Literals that one step looks at in a pass of the sign propagation.
_SIGNED_LITERALS = 16
# Steps spent on dropping one literal from a conflict before it is kept.
_SHRINK_STEPS = 2_000
# Steps that the literals over positive names alone may take, before the cases of the other names begin.
_POSITIVE_PART_STEPS = 10_000
# Rounds of Pollard's rho spent on each of several equivalent constants, before one of them gets the full limit.
_FACTOR_EFFORTS: tuple[int, ...] = (32, 1_000)
# Python refuses to read longer decimal numbers by default.
_MAX_NUMERAL_DIGITS = 4_000

_Literal = MdoComparison | MdoDivisibility


class MdoVerdict(StrEnum):
    """Answer to a satisfiability question."""

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"


class MdoStage(StrEnum):
    """Part of the procedure that settled a query, or why none did.

    `PHASE0` stands for everything before the tiers: the signs, and the simplification of `qf_mdo_reduce`. `BOOLEAN`
    means that no set of literals was left, whatever tiers refuted them. `OUTSIDE` means that the solver does not
    read a part of the query, or that a part has no value at the model that was found, as `x / y` at `y == 0`.
    """

    PHASE0 = "phase0"
    TIER1 = "tier1"
    TIER2 = "tier2"
    TIER3 = "tier3"
    BOOLEAN = "boolean"
    LIMIT = "limit"
    OUTSIDE = "outside"


_STAGES: Mapping[Tier, MdoStage] = {
    Tier.PRESOLVE: MdoStage.PHASE0,
    Tier.TIER1: MdoStage.TIER1,
    Tier.TIER2: MdoStage.TIER2,
    Tier.TIER3: MdoStage.TIER3,
}


@dataclass(frozen=True)
class MdoLimits:
    """Deterministic limits of one solve. Reaching one gives `UNKNOWN`, never `UNSAT`.

    Attributes:
        steps: Pivots, completion steps, tried values and other pieces of work. Work on long integers and on systems
            with many rows counts by its size, so that one step stands for up to about 40 microseconds. The limit is
            deterministic, and it does not bound the time exactly.
        model_bits: Longest integer, in bits, that may be written out, also when a model is checked.
        implicants: Sets of literals that the propositional solver may propose.
        factor_steps: Rounds of 128 iterations of Pollard's rho for one constant, all its factors together. Of 256
            bits or more a round counts more, by the square of the length, and primality tests count too. The default
            finds nearly every prime factor below 2**36 that stands next to a larger one in a short constant, and about
            half of those near 2**38. So a constant with several factors of that size may be a limit. One with a prime
            above about 3 * 10**23 is never factored.
    """

    steps: int = 1_000_000
    model_bits: int = 4_000_000
    implicants: int = 10_000
    factor_steps: int = 10_000


@dataclass(frozen=True)
class MdoStats:
    """Work counters of one solve.

    Attributes:
        steps: Steps charged to the budget.
        implicants: Sets of literals that were solved.
        systems: Systems over positive names that were solved, sub-systems included.
        cells: Cells of Tier 3 that were searched.
        splits: Disequalities and non-divisibilities that were split into cases.
        generators: Size of the largest Hilbert basis.
    """

    steps: int = 0
    implicants: int = 0
    systems: int = 0
    cells: int = 0
    splits: int = 0
    generators: int = 0


@dataclass(frozen=True)
class MdoResult:
    """Answer of the solver.

    Attributes:
        verdict: The answer.
        model: Checked value of every name for `SAT`, else `None`. The values may have more than 100,000 bits, so
            do not print them.
        stage: Deepest part of the procedure that the answer needed.
        reason: Short explanation.
        stats: Work counters.
    """

    verdict: MdoVerdict
    model: Mapping[str, int] | None
    stage: MdoStage
    reason: str
    stats: MdoStats


class _OutsideFragment(Exception):
    """A query has a part that is not `QF_MDO`."""


# ------------------------------------------------------------------------------------------------------------
# Conjunctions
# ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Conflict:
    """Literals that contradict each other.

    Attributes:
        members: Positions of the literals in the conjunction.
    """

    members: tuple[int, ...]


def _simplified(literal: _Literal) -> _Literal | bool:
    """Evaluate a literal whose truth does not depend on the names.

    Args:
        literal: Literal over non-negative names.

    Returns:
        Its truth value, or the literal itself.
    """
    if isinstance(literal, MdoDivisibility):
        return literal if literal.variables() else literal.eval({})
    if not literal.variables():
        return literal.eval({})
    if (literal.op is RelOp.LE and literal.lhs.coeff == 0) or (literal.op is RelOp.GE and literal.rhs.coeff == 0):
        return True
    return literal


def _without(term: MonomialTerm, zeros: Mapping[str, int]) -> MonomialTerm:
    """Set names of a term to zero.

    Args:
        term: Monomial term.
        zeros: Names that are 0.

    Returns:
        The term, or 0 when it contains one of the names.
    """
    return MonomialTerm.const(0) if any(name in zeros for name, _ in term.powers) else term


class _Conjunctions:
    """Solves conjunctions of literals over non-negative names and keeps the counters."""

    def __init__(self, budget: StepBudget, limits: MdoLimits) -> None:
        """Start a solve.

        Args:
            budget: Step counter to charge.
            limits: The other limits.
        """
        self.budget = budget
        self.positive = PositiveSolver(budget, limits.model_bits, limits.factor_steps)
        # Sets of literals over positive names that have a solution, or that take too long.
        self._open_parts: set[frozenset[_Literal]] = set()

    def solve(self, literals: Sequence[_Literal]) -> dict[str, int] | _Conflict:
        """Decide a conjunction.

        Args:
            literals: The literals.

        Returns:
            Values of the names that the literals constrain, or literals that contradict each other.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        kept: list[tuple[int, _Literal]] = []
        for position, literal in enumerate(literals):
            value = _simplified(literal)
            if value is False:
                return _Conflict((position,))
            if not isinstance(value, bool):
                kept.append((position, value))
        model: dict[str, int] = {}
        for group in _connected(kept):
            found = self._solve_connected([literal for _, literal in group])
            if found is None:
                return _Conflict(tuple(position for position, _ in group))
            model.update(found)
        return model

    def _solve_connected(self, literals: list[_Literal]) -> dict[str, int] | None:
        """Phase 0: find out which names are zero, and solve for the positive ones.

        Args:
            literals: Literals that depend on their names.

        Returns:
            Values of their names, or `None` when there are none.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        names = tuple(sorted({name for literal in literals for name in literal.variables()}))
        signs = self._signs(literals, names)
        if not signs.consistent:
            return None
        zeros = {name: 0 for name in names if signs.signs[name] is SignClass.ZERO}
        if zeros:
            return self._with_zeros(literals, names, zeros)
        # Positive values for all names come first: shapes seldom have zeros.
        positive = {
            name: MdoComparison(MonomialTerm.var(name), RelOp.GE, MonomialTerm.const(1))
            for name in signs.ambiguous_vars
        }
        if not positive or self._signs([*literals, *positive.values()], names).consistent:
            found = self._solve_positive(literals, names)
            if found is not None or not positive:
                return found
        if self._positive_part_is_refuted(literals, signs):
            return None
        # Otherwise some name is 0. The cases go by the first one, and the names in the most literals come first,
        # since they decide the most.
        counts = Counter(name for literal in literals for name in literal.variables())
        cases = list(literals)
        for name in sorted(positive, key=lambda candidate: (-counts[candidate], candidate)):
            found = self._with_zeros(cases, names, {name: 0})
            if found is not None:
                return found
            cases.append(positive[name])
        return None

    def _positive_part_is_refuted(self, literals: Sequence[_Literal], signs: SignPropagationResult) -> bool:
        """Try to refute a conjunction by its literals over names that are positive in every solution.

        A solution of all literals gives these names positive values and satisfies these literals. So when no positive
        values do that, there is no solution. The cases of the other names keep these literals, and each case would
        refute them again.

        Args:
            literals: The literals.
            signs: Their signs.

        Returns:
            Whether the conjunction is refuted. `False` says nothing.

        Raises:
            BudgetExceeded: If the budget of the solve runs out.
        """
        part = [
            literal
            for literal in literals
            if all(signs.signs[name] is SignClass.POSITIVE for name in literal.variables())
        ]
        key = frozenset(part)
        if not part or key in self._open_parts:
            return False
        names = sorted({name for literal in part for name in literal.variables()})
        limit = self.budget.limit
        self.budget.limit = min(limit, self.budget.spent + _POSITIVE_PART_STEPS)
        try:
            if self._solve_positive(part, names) is None:
                return True
        except BudgetExceeded:
            # No answer about this part. The cases may still have one.
            pass
        finally:
            self.budget.limit = limit
        self.budget.spend(0)
        self._open_parts.add(key)
        return False

    def _signs(self, literals: Sequence[_Literal], names: tuple[str, ...]) -> SignPropagationResult:
        """Find names that are zero, or positive, in every solution.

        Args:
            literals: The literals.
            names: Their names.

        Returns:
            Result of the sign propagation.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        self.budget.spend(_SIGN_STEPS + len(literals))
        found = MdoConjunction(
            variables=names,
            comparisons=tuple(literal for literal in literals if isinstance(literal, MdoComparison)),
            divisibilities=tuple(literal for literal in literals if isinstance(literal, MdoDivisibility)),
        ).propagate_signs()
        self.budget.spend(found.passes * len(literals) // _SIGNED_LITERALS)
        return found

    def _solve_positive(self, literals: Sequence[_Literal], names: Sequence[str]) -> dict[str, int] | None:
        """Solve for positive values of all names.

        Args:
            literals: The literals.
            names: Their names.

        Returns:
            Values of the names, or `None` when no positive ones exist.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        system = self._positive_system(literals, names)
        if system is None:
            return None
        values = self.positive.solve(system)
        return None if values is None else dict(zip(names, values, strict=True))

    def _with_zeros(
        self, literals: Iterable[_Literal], names: Sequence[str], zeros: Mapping[str, int]
    ) -> dict[str, int] | None:
        """Solve with some names set to zero.

        Args:
            literals: The literals.
            names: Their names.
            zeros: Names that are 0, with this value.

        Returns:
            Values of the names, or `None` when there are none.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        rest: list[_Literal] = []
        for literal in literals:
            if isinstance(literal, MdoDivisibility):
                rest.append(MdoDivisibility(literal.modulus, _without(literal.term, zeros), literal.negated))
            else:
                rest.append(MdoComparison(_without(literal.lhs, zeros), literal.op, _without(literal.rhs, zeros)))
        with self.positive.nested(3):
            found = self.solve(rest)
        if isinstance(found, _Conflict):
            return None
        return {**dict.fromkeys(names, 1), **found, **zeros}

    def _positive_system(self, literals: Iterable[_Literal], names: Sequence[str]) -> PositiveSystem | None:
        """Write literals over positive names as rows of exponents.

        Args:
            literals: The literals.
            names: Their names, all positive.

        Returns:
            The rows, or `None` when a literal is false for all positive names.

        Raises:
            BudgetExceeded: If a constant cannot be factored.
        """
        index = {name: i for i, name in enumerate(names)}

        def exponents(term: MonomialTerm) -> list[int]:
            """Write the powers of a term as a row.

            Args:
                term: Monomial term.

            Returns:
                One exponent per name.
            """
            self.positive.spend_entries(len(names))
            row = [0] * len(names)
            for name, exponent in term.powers:
                row[index[name]] = exponent
            return row

        equalities: list[RatioRow] = []
        inequalities: list[OrderRow] = []
        disequalities: list[RatioRow] = []
        lower: list[PrimeRow] = []
        upper: list[PrimeRow] = []
        choices: list[tuple[PrimeRow, ...]] = []
        for literal in literals:
            if isinstance(literal, MdoDivisibility):
                if literal.term.coeff == 0:
                    if literal.negated:
                        return None
                    continue
                row = tuple(exponents(literal.term))
                needs = [
                    (p, e.numerator - _v_p(literal.term.coeff, p))
                    for p, e in self.positive.log(literal.modulus).exponents
                ]
                if not literal.negated:
                    lower += [PrimeRow(p, row, need) for p, need in needs if need > 0]
                    continue
                options = tuple(PrimeRow(p, row, need - 1) for p, need in needs if need > 0)
                if not options:
                    return None
                if len(options) == 1:
                    upper += options
                else:
                    choices.append(options)
                continue
            lhs, op, rhs = literal.lhs, literal.op, literal.rhs
            if lhs.coeff == 0 or rhs.coeff == 0:
                # One side is 0 and the other one, if it is not the constant 0 too, is positive.
                if not literal.eval(dict.fromkeys(names, 1)):
                    return None
                continue
            row = tuple(a - b for a, b in zip(exponents(lhs), exponents(rhs), strict=True))
            if op not in (RelOp.EQ, RelOp.NE):
                inequalities.append(self._order_row(row, literal))
                continue
            divisor = math.gcd(lhs.coeff, rhs.coeff)
            value = self.positive.log(rhs.coeff // divisor) - self.positive.log(lhs.coeff // divisor)
            (equalities if op is RelOp.EQ else disequalities).append(RatioRow(row, value))
        return PositiveSystem(
            size=len(names),
            equalities=tuple(equalities),
            inequalities=tuple(inequalities),
            lower=tuple(lower),
            upper=tuple(upper),
            disequalities=tuple(disequalities),
            choices=tuple(choices),
        )


    def _order_row(self, row: tuple[int, ...], literal: MdoComparison) -> OrderRow:
        """Write an ordering of two terms with positive coefficients as a row.

        A bound on a single product is an integer bound, and `t < 2**200 + 1` says the same as `t <= 2**200`. Of
        such constants the one that factors first is taken.

        Args:
            row: Exponents of the left side minus those of the right side.
            literal: The ordering.

        Returns:
            The row.

        Raises:
            BudgetExceeded: If no constant can be factored.
        """
        lhs, op, rhs = literal.lhs, literal.op, literal.rhs
        if op in (RelOp.GE, RelOp.GT):
            row = tuple(-a for a in row)
            lhs, rhs = rhs, lhs
        strict = op in (RelOp.LT, RelOp.GT)
        candidates: list[tuple[int, bool]] = []
        if rhs.is_constant():
            bound = (rhs.coeff - strict) // lhs.coeff
            candidates = [(bound, False), (bound + 1, True)] if bound else []
        elif lhs.is_constant():
            bound = lhs.coeff // rhs.coeff + 1 if strict else -(-lhs.coeff // rhs.coeff)
            candidates = [(bound, False), (bound - 1, True)] if bound > 1 else [(bound, False)]
        for effort in _FACTOR_EFFORTS:
            for constant, is_strict in candidates:
                value = self.positive.quick_log(constant, effort)
                if value is not None:
                    return OrderRow(row, value.scale(1 if rhs.is_constant() else -1), is_strict)
        divisor = math.gcd(lhs.coeff, rhs.coeff)
        value = self.positive.log(rhs.coeff // divisor) - self.positive.log(lhs.coeff // divisor)
        return OrderRow(row, value, strict)


def _connected(literals: Sequence[tuple[int, _Literal]]) -> Iterator[list[tuple[int, _Literal]]]:
    """Group literals so that different groups share no name.

    Args:
        literals: Literals with their positions, each with at least one name.

    Yields:
        The groups, small ones first.
    """
    parent: dict[str, str] = {}

    def find(name: str) -> str:
        """Find the representative of the group of a name.

        Args:
            name: The name.

        Returns:
            The representative.
        """
        while parent.setdefault(name, name) != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for _, literal in literals:
        first, *others = sorted(literal.variables())
        for other in others:
            parent[find(other)] = find(first)
    groups: dict[str, list[tuple[int, _Literal]]] = {}
    for position, literal in literals:
        groups.setdefault(find(min(literal.variables())), []).append((position, literal))
    yield from sorted(groups.values(), key=len)


def solve_conjunction(system: MdoConjunction, limits: MdoLimits | None = None) -> MdoResult:
    """Decide a conjunction of `QF_MDO` literals over non-negative integers.

    Args:
        system: The conjunction.
        limits: Limits of the solve, or `None` for the default ones.

    Returns:
        The answer, with a checked model for `SAT`.

    Raises:
        AssertionError: If an answer fails its exact check, which would be a bug.
    """
    limits = limits or MdoLimits()
    solver = _Conjunctions(StepBudget(limits.steps), limits)
    try:
        found = solver.solve((*system.comparisons, *system.divisibilities))
    except BudgetExceeded as limit:
        return MdoResult(MdoVerdict.UNKNOWN, None, MdoStage.LIMIT, limit.what, _stats(solver, 1))
    stage = _STAGES[solver.positive.tier]
    if isinstance(found, _Conflict):
        reason = f"no positive or zero values satisfy {len(found.members)} of the literals"
        return MdoResult(MdoVerdict.UNSAT, None, stage, reason, _stats(solver, 1))
    model = {**dict.fromkeys(system.variables, 1), **found}
    if not system.eval(model):
        raise AssertionError("the model fails the conjunction")
    return MdoResult(MdoVerdict.SAT, model, stage, "checked model", _stats(solver, 1))


def _stats(solver: _Conjunctions, implicants: int) -> MdoStats:
    """Collect the counters of a solve.

    Args:
        solver: Solver of the conjunctions.
        implicants: Number of conjunctions.

    Returns:
        The counters.
    """
    positive = solver.positive
    return MdoStats(
        steps=solver.budget.spent,
        implicants=implicants,
        systems=positive.systems,
        cells=positive.cells,
        splits=positive.splits,
        generators=positive.generators,
    )


# ------------------------------------------------------------------------------------------------------------
# Evaluation of Z3 terms
# ------------------------------------------------------------------------------------------------------------


def _floor_div(a: int, b: int) -> int:
    """Divide as SMT-LIB does, with a remainder in `0, ..., |b| - 1`.

    Args:
        a: Dividend.
        b: Divisor, not 0.

    Returns:
        The quotient.
    """
    return a // b if b > 0 else -(a // -b)


def _factor_bits(value: int) -> int:
    """Measure what a factor adds to the length of a product.

    Args:
        value: The factor, not 0.

    Returns:
        The least `k >= 0` with `|value| <= 2**k`.
    """
    return (abs(value) - 1).bit_length()


def _evaluate(terms: Sequence[Any], model: Mapping[str, int], arithmetic: Arithmetic | None = None) -> list[int]:
    """Evaluate Z3 terms with exact Python integers. Truth values count as 0 and 1.

    Args:
        terms: Integer or Boolean terms.
        model: Value of every name in them.
        arithmetic: Limits to charge for long integers, or `None` for no limits.

    Returns:
        One value per term.

    Raises:
        KeyError: If a name has no value.
        ValueError: If a term has an operator outside the fragment, or a division by zero.
        BudgetExceeded: If a product or power is longer than a model may be, or the budget runs out.
    """
    values: dict[int, int] = {}
    stack = list(terms)
    while stack:
        node = stack[-1]
        key = node.get_id()
        if key in values:
            stack.pop()
            continue
        children = node.children()
        missing = [child for child in children if child.get_id() not in values]
        if missing:
            stack += missing
            continue
        stack.pop()
        args = [values[child.get_id()] for child in children]
        if arithmetic is not None:
            arithmetic.budget.spend(sum(map(int.bit_length, args)) >> 14)
        values[key] = _apply(node, args, model, arithmetic)
    return [values[term.get_id()] for term in terms]


def _apply(node: Any, args: Sequence[int], model: Mapping[str, int], arithmetic: Arithmetic | None) -> int:
    """Evaluate one Z3 node from the values of its children.

    The length of a product or a power is bounded before it is computed: `|a * b| <= 2**(j + k)` for `|a| <= 2**j` and
    `|b| <= 2**k`.

    Args:
        node: The node.
        args: Values of its children.
        model: Value of every name.
        arithmetic: Limits on the length of a product, or `None` for none.

    Returns:
        The value.

    Raises:
        KeyError: If the node is a name without a value.
        ValueError: If the operator is outside the fragment, or divides by zero.
        BudgetExceeded: If a product or power is too long.
    """
    z3 = z3_module
    kind = node.decl().kind()
    if kind == z3.Z3_OP_ANUM and z3.is_int_value(node):
        return int(node.as_long())
    if kind == z3.Z3_OP_UNINTERPRETED and not args:
        return model[node.decl().name()]
    if kind in (z3.Z3_OP_IDIV, z3.Z3_OP_MOD) and args[1] != 0:
        quotient = _floor_div(*args)
        return quotient if kind == z3.Z3_OP_IDIV else args[0] - quotient * args[1]
    if kind == z3.Z3_OP_POWER and args[1] >= 0:
        if arithmetic is not None and args[0]:
            arithmetic.check_bits(args[1] * _factor_bits(args[0]), "a power in the check of a model")
        return int(args[0] ** args[1])
    if kind == z3.Z3_OP_MUL:
        if not all(args):
            return 0
        if arithmetic is not None:
            arithmetic.check_bits(sum(map(_factor_bits, args)), "a product in the check of a model")
        return math.prod(args)
    first = args[0] if args else 0
    simple: Mapping[int, Callable[[], int]] = {
        z3.Z3_OP_ADD: lambda: sum(args),
        z3.Z3_OP_SUB: lambda: first - sum(args[1:]),
        z3.Z3_OP_UMINUS: lambda: -first,
        z3.Z3_OP_ITE: lambda: args[1] if first else args[2],
        z3.Z3_OP_EQ: lambda: all(a == first for a in args),
        z3.Z3_OP_DISTINCT: lambda: len(set(args)) == len(args),
        z3.Z3_OP_LE: lambda: first <= args[1],
        z3.Z3_OP_LT: lambda: first < args[1],
        z3.Z3_OP_GE: lambda: first >= args[1],
        z3.Z3_OP_GT: lambda: first > args[1],
        z3.Z3_OP_TRUE: lambda: True,
        z3.Z3_OP_FALSE: lambda: False,
        z3.Z3_OP_NOT: lambda: not first,
        z3.Z3_OP_AND: lambda: all(args),
        z3.Z3_OP_OR: lambda: any(args),
        z3.Z3_OP_XOR: lambda: sum(args) % 2,
        z3.Z3_OP_IMPLIES: lambda: not first or args[1],
    }
    if kind not in simple:
        raise ValueError(f"cannot evaluate the operator {node.decl().name()} at these values")
    return int(simple[kind]())


def holds(assertions: Sequence[Any], model: Mapping[str, int], arithmetic: Arithmetic | None = None) -> bool:
    """Check a model on Z3 assertions with exact Python integers.

    Does not use the lowering, so that a fault there cannot confirm itself.

    Args:
        assertions: Z3 Boolean terms.
        model: Value of every name in them.
        arithmetic: Limits to charge for long integers, or `None` for no limits.

    Returns:
        `True` iff every assertion is true.

    Raises:
        KeyError: If a name has no value.
        ValueError: If a term has an operator outside the fragment, or a division by zero.
        BudgetExceeded: If a product or power is longer than a model may be, or the budget runs out.
    """
    return all(_evaluate(assertions, model, arithmetic))


# ------------------------------------------------------------------------------------------------------------
# Boolean structure
# ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Gate:
    """A node of the lowered formula. Nodes refer to others by number, and `-n` is the negation of `n`.

    Attributes:
        conjunction: Whether the node is the conjunction or the disjunction of its children.
        children: References to nodes.
        weight: Number of literals below it, counted with repetition.
    """

    conjunction: bool
    children: tuple[int, ...]
    weight: int


class _TermReader(_PolyBuilder):
    """`_PolyBuilder` that stops at a term that is too large, and does not describe the terms that it does not read."""

    def difference(self, left: Any, right: Any) -> Poly:
        """Compute the difference of two integer terms.

        Args:
            left: Z3 integer term.
            right: Z3 integer term.

        Returns:
            The polynomial `left - right`.

        Raises:
            _OutsideFragment: If it is too large.
        """
        total = self._sum(self.build(left), self.build(right), -1)
        return self._overflow(OpaqueKind.DIFF_OVERFLOW, left) if total is None else total

    def _overflow(self, kind: OpaqueKind, expr: Any) -> Poly:
        """Refuse a term because of its size.

        Args:
            kind: The operation that got too large.
            expr: Z3 integer term.

        Raises:
            _OutsideFragment: Always.
        """
        raise _OutsideFragment(
            f"a polynomial is too large: over {_MAX_POLY_TERMS} terms, a degree over {_MAX_DEGREE}, a coefficient "
            f"over {_MAX_COEFF_BITS} bits, over {_MAX_NESTED_DIVISIONS} nested divisions, or too much work"
        )

    def _opaque(self, kind: OpaqueKind, expr: Any, *, nonlinear: bool | None = None) -> Poly:
        """Stand for a term that is not read. Its id is enough: if it does not cancel, the query is refused.

        Args:
            kind: Reason why it is not read.
            expr: Z3 integer term.
            nonlinear: Not used.

        Returns:
            Polynomial of an `OpaqueAtom` without a text and without names.
        """
        return _poly_atom(OpaqueAtom(kind, "", (), True, expr.get_id()))


class _Formula:
    """Lowered assertions: literals over non-negative names, joined by gates.

    Attributes:
        nodes: Literal or gate of each number, from 1 on. Number 1 is the empty conjunction, which is true.
        facts: References to the literals that hold in every model.
        roots: References to the gates that hold in every model.
        definitions: Defining term of each `p:k` name that was substituted.
        names: Integer names of the assertions, with the Z3 id of their declarations.
        assumes_signs: Whether the lowering used that some name is non-negative although no fact says so.
        unbounded: References (positive) to the literals with such a name.
        stated: References to the top-level comparisons whose names all have non-negative lower bounds. Unlike the
            facts, they hold in every model over the integers: `Or(x <= -1, y == 5)` gives the fact `y == 5` when
            `x` is assumed to be non-negative.
    """

    def __init__(self, assertions: Sequence[Any]) -> None:
        """Lower assertions.

        Args:
            assertions: Z3 Boolean terms.

        Raises:
            _OutsideFragment: If a part of them is not `QF_MDO`.
        """
        self.nodes: list[_Literal | _Gate | None] = [None, _Gate(True, (), 0)]
        self.facts: list[int] = []
        self.roots: list[int] = []
        self.names: dict[str, int] = {}
        self.assumes_signs = False
        self.unbounded: set[int] = set()
        self.stated: list[int] = []
        self._numbers: dict[_Literal | _Gate, int] = {_Gate(True, (), 0): 1}
        # Nodes go by their Z3 ids. The caller keeps the assertions, and with them every node, as long as this exists.
        self._seen: dict[int, int] = {}
        self._differences: dict[int, Poly] = {}
        self._asserted: set[int] = set()
        self._divisors: list[Any] = []
        self._scan(assertions)
        definitions, remaining = _extract_product_splits(assertions, z3_module)
        self.definitions: Mapping[str, Any] = definitions
        self._terms = _TermReader(z3_module, definitions)
        units = list(self._units(remaining))
        self._nonnegative = _collect_nonneg_vars(
            [
                _classify_atom(self._difference(node), _NEGATE_OP[op] if negated else op, is_top_level=True)
                for node, negated in units
                if (op := _relation(node)) is not None
            ]
        )
        for node, negated in units:
            reference = -self._lower(node) if negated else self._lower(node)
            self._assert(reference)
            if _relation(node) is not None and not self._unbounded_names(self._difference(node)):
                self.stated.append(reference)

    def _unbounded_names(self, difference: Poly) -> set[VarAtom]:
        """Find names of a polynomial that no assertion bounds from below by a non-negative constant.

        Args:
            difference: The polynomial.

        Returns:
            The names.
        """
        names: set[VarAtom] = set()
        _poly_vars(difference, names)
        return names - self._nonnegative

    def _scan(self, assertions: Sequence[Any]) -> None:
        """Collect the names and refuse what no part of the solver can read.

        Args:
            assertions: Z3 Boolean terms.

        Raises:
            _OutsideFragment: If there is a quantifier, a term that is neither an integer nor Boolean, a very long
                numeral, or a name that is not an integer or has two declarations.
        """
        z3 = z3_module
        if any(assertion.ctx is not assertions[0].ctx for assertion in assertions):
            # The ids of the nodes are only different within one context.
            raise _OutsideFragment("assertions of several contexts")
        stack = list(assertions)
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if node.get_id() in seen:
                continue
            seen.add(node.get_id())
            if not z3.is_app(node):
                raise _OutsideFragment("a quantifier")
            if z3.is_int_value(node) and len(node.as_string()) > _MAX_NUMERAL_DIGITS:
                raise _OutsideFragment("a numeral with thousands of digits")
            declaration, sort = node.decl(), node.sort_kind()
            if declaration.kind() == z3.Z3_OP_UNINTERPRETED:
                name = declaration.name()
                if node.num_args() or sort != z3.Z3_INT_SORT:
                    raise _OutsideFragment(f"the name {name} is not an integer")
                # `Int(0)` and `Int("k!0")` are two names with one text, and a model goes by the text.
                if self.names.setdefault(name, declaration.get_id()) != declaration.get_id():
                    raise _OutsideFragment(f"two different names are both written {name}")
            elif sort not in (z3.Z3_INT_SORT, z3.Z3_BOOL_SORT):
                raise _OutsideFragment(f"a term of the sort {node.sort().name()}")
            if declaration.kind() in (z3.Z3_OP_IDIV, z3.Z3_OP_MOD) and not z3.is_int_value(node.arg(1)):
                self._divisors.append(node.arg(1))
            stack += node.children()

    @functools.cached_property
    def divisors(self) -> tuple[str, ...]:
        """Names in the divisors of the assertions. A defined name `p:k` counts as the names of its term.

        Returns:
            The sorted names.
        """
        names: set[str] = set()
        seen: set[int] = set()
        stack = list(self._divisors)
        while stack:
            node = stack.pop()
            if node.get_id() in seen:
                continue
            seen.add(node.get_id())
            if z3_module.is_const(node) and node.decl().kind() == z3_module.Z3_OP_UNINTERPRETED:
                name = node.decl().name()
                if name in self.definitions:
                    stack.append(self.definitions[name])
                else:
                    names.add(name)
            stack += node.children()
        return tuple(sorted(names))

    def _units(self, assertions: Sequence[Any]) -> Iterator[tuple[Any, bool]]:
        """List the parts of the assertions that hold on their own.

        Args:
            assertions: Z3 Boolean terms.

        Yields:
            Pairs of a term and whether its negation holds instead, each pair once.
        """
        z3 = z3_module
        stack = [(node, False) for node in reversed(assertions)]
        seen: set[tuple[int, bool]] = set()
        while stack:
            node, negated = stack.pop()
            if (node.get_id(), negated) in seen:
                continue
            seen.add((node.get_id(), negated))
            kind = node.decl().kind()
            if kind == z3.Z3_OP_NOT:
                stack.append((node.arg(0), not negated))
            elif kind == (z3.Z3_OP_OR if negated else z3.Z3_OP_AND):
                stack += [(child, negated) for child in reversed(node.children())]
            elif kind == z3.Z3_OP_IMPLIES and negated:
                stack += [(node.arg(1), True), (node.arg(0), False)]
            else:
                yield node, negated

    def _assert(self, reference: int) -> None:
        """Record a node that holds in every model.

        Args:
            reference: The node.
        """
        stack = [reference]
        while stack:
            current = stack.pop()
            if current in self._asserted:
                continue
            self._asserted.add(current)
            node = self.nodes[abs(current)]
            if not isinstance(node, _Gate):
                self.facts.append(current)
            elif node.conjunction == (current > 0):
                stack += [child if current > 0 else -child for child in reversed(node.children)]
            else:
                self.roots.append(current)

    def _difference(self, node: Any) -> Poly:
        """Compute the difference of the two sides of a comparison.

        Args:
            node: Z3 comparison of integers.

        Returns:
            The polynomial `left - right`.

        Raises:
            _OutsideFragment: If it is too large.
        """
        key = node.get_id()
        if key not in self._differences:
            left, right = node.children()
            self._differences[key] = self._terms.difference(left, right)
        return self._differences[key]

    def _number(self, node: _Literal | _Gate) -> int:
        """Return the number of a node, and add the node if it is new.

        Args:
            node: Literal or gate.

        Returns:
            Its number.
        """
        number = self._numbers.setdefault(node, len(self.nodes))
        if number == len(self.nodes):
            self.nodes.append(node)
        return number

    def _gate(self, conjunction: bool, children: Iterable[int]) -> int:
        """Join nodes.

        Args:
            conjunction: Whether to join them by `and` or by `or`.
            children: References to the nodes.

        Returns:
            Reference to the result. True and false children are evaluated.
        """
        neutral = 1 if conjunction else -1
        kept: dict[int, None] = dict.fromkeys(child for child in children if child != neutral)
        if -neutral in kept or any(-child in kept for child in kept):
            return -neutral
        if not kept:
            return neutral
        if len(kept) == 1:
            return next(iter(kept))
        weight = 0
        for child in kept:
            node = self.nodes[abs(child)]
            weight += node.weight if isinstance(node, _Gate) else 1
        return self._number(_Gate(conjunction, tuple(kept), weight))

    def _lower(self, root: Any) -> int:
        """Lower a Z3 Boolean term.

        Args:
            root: The term.

        Returns:
            Reference to its node.

        Raises:
            _OutsideFragment: If a part of it is not `QF_MDO`.
        """
        z3 = z3_module
        stack = [root]
        while stack:
            node = stack[-1]
            if node.get_id() in self._seen:
                stack.pop()
                continue
            children = [child for child in node.children() if z3.is_bool(child)]
            missing = [child for child in children if child.get_id() not in self._seen]
            if missing:
                stack += missing
                continue
            stack.pop()
            self._seen[node.get_id()] = self._lower_node(node, [self._seen[child.get_id()] for child in children])
        return self._seen[root.get_id()]

    def _lower_node(self, node: Any, args: Sequence[int]) -> int:
        """Lower one Z3 Boolean node whose Boolean children are lowered.

        Args:
            node: The node.
            args: References to its Boolean children.

        Returns:
            Reference to its node.

        Raises:
            _OutsideFragment: If its operator or its comparison is not `QF_MDO`.
        """
        z3 = z3_module
        kind = node.decl().kind()

        def differ(a: int, b: int) -> int:
            """Join two nodes by an exclusive or.

            Args:
                a: Reference to a node.
                b: Reference to a node.

            Returns:
                Reference to the result.
            """
            return self._gate(True, (self._gate(False, (a, b)), self._gate(False, (-a, -b))))

        relation = _relation(node)
        if relation is not None:
            return self._lower_atom(self._difference(node), relation)
        if kind in (z3.Z3_OP_TRUE, z3.Z3_OP_FALSE):
            return 1 if kind == z3.Z3_OP_TRUE else -1
        if kind == z3.Z3_OP_NOT:
            return -args[0]
        if kind in (z3.Z3_OP_AND, z3.Z3_OP_OR):
            return self._gate(kind == z3.Z3_OP_AND, args)
        if kind == z3.Z3_OP_IMPLIES:
            return self._gate(False, (-args[0], args[1]))
        if kind == z3.Z3_OP_EQ:
            return -differ(args[0], args[1])
        if kind == z3.Z3_OP_XOR:
            result = args[0]
            for arg in args[1:]:
                result = differ(result, arg)
            return result
        if kind == z3.Z3_OP_ITE:
            condition, yes, no = args
            return self._gate(True, (self._gate(False, (-condition, yes)), self._gate(False, (condition, no))))
        if kind == z3.Z3_OP_DISTINCT:
            if args:
                return self._gate(True, [differ(a, b) for a, b in itertools.combinations(args, 2)])
            pairs = itertools.combinations(node.children(), 2)
            return self._gate(True, [-self._lower_atom(self._terms.difference(a, b), RelOp.EQ) for a, b in pairs])
        raise _OutsideFragment(f"the operator {node.decl().name()}")

    def _lower_atom(self, difference: Poly, op: RelOp) -> int:
        """Lower a comparison of a polynomial with 0, for non-negative names.

        Args:
            difference: The polynomial.
            op: The relation to 0.

        Returns:
            Reference to a literal, or to true or false.

        Raises:
            _OutsideFragment: If it is not `QF_MDO`.
        """
        names: set[VarAtom] = set()
        _poly_vars(difference, names)
        signed = bool(self._unbounded_names(difference))
        for truth, relation in ((1, op), (-1, _NEGATE_OP[op])):
            if _is_trivial_nonneg_ineq(difference, relation, names):
                self.assumes_signs |= signed
                return truth
        literal, _, _, inside = _lower_mdo_atom(difference, op)
        if not inside:
            unread = sorted({atom.kind for mono in difference for atom in mono if isinstance(atom, OpaqueAtom)})
            detail = f", with parts that are not read: {', '.join(unread)}" if unread else ""
            raise _OutsideFragment(f"a comparison of {len(difference)} terms is not between two products{detail}")
        if literal is None:
            self.assumes_signs |= signed
            return 1
        reference = self._canonical(literal)
        if signed:
            self.assumes_signs |= abs(reference) == 1
            self.unbounded.add(abs(reference))
        return reference

    def _canonical(self, literal: _Literal) -> int:
        """Number a literal so that it shares its number with its negation.

        Args:
            literal: Literal over non-negative names.

        Returns:
            Reference to the literal, or to true or false.
        """
        value = _simplified(literal)
        if isinstance(value, bool):
            return 1 if value else -1
        if isinstance(literal, MdoDivisibility):
            number = self._number(MdoDivisibility(literal.modulus, literal.term))
            return -number if literal.negated else number
        lhs, op, rhs = literal.lhs, literal.op, literal.rhs
        divisor = math.gcd(lhs.coeff, rhs.coeff)
        lhs = MonomialTerm(lhs.coeff // divisor, lhs.powers)
        rhs = MonomialTerm(rhs.coeff // divisor, rhs.powers)
        if op in (RelOp.EQ, RelOp.NE):
            first, second = sorted((lhs, rhs), key=lambda term: (term.powers, term.coeff))
            number = self._number(MdoComparison(first, RelOp.EQ, second))
            return number if op is RelOp.EQ else -number
        if op in (RelOp.GE, RelOp.LT):
            # `lhs >= rhs` is `rhs <= lhs`, and `lhs < rhs` is its negation.
            lhs, rhs = rhs, lhs
        ordered = MdoComparison(lhs, RelOp.LE, rhs)
        value = _simplified(ordered)
        if isinstance(value, bool):
            number = 1 if value else -1
        else:
            number = self._number(ordered)
        return number if op in (RelOp.LE, RelOp.GE) else -number

    def literal(self, reference: int) -> _Literal:
        """Return the literal of a reference.

        Args:
            reference: Reference to a literal.

        Returns:
            The literal, negated for a negative reference.
        """
        literal = self.nodes[abs(reference)]
        if isinstance(literal, MdoComparison):
            return literal if reference > 0 else MdoComparison(literal.lhs, _NEGATE_OP[literal.op], literal.rhs)
        if not isinstance(literal, MdoDivisibility):
            raise AssertionError(f"node {reference} is not a literal")
        return literal if reference > 0 else MdoDivisibility(literal.modulus, literal.term, True)

    def complete(self, values: Mapping[str, int], arithmetic: Arithmetic) -> dict[str, int]:
        """Extend values of the constrained names to all names of the assertions.

        Args:
            values: Values of the constrained names.
            arithmetic: Limits to charge for long integers.

        Returns:
            Values of all names.

        Raises:
            ValueError: If a definition has no value.
            BudgetExceeded: If a value is too long.
        """
        model = {name: values.get(name, 1) for name in sorted(self.names) if name not in self.definitions}
        uses = {
            name: [used for used in _collect_ast_vars(term, z3_module) if used in self.definitions]
            for name, term in self.definitions.items()
        }
        # Each definition waits for the names it uses. This ends, since the definitions have no cycle.
        stack = list(uses)
        while stack:
            name = stack[-1]
            missing = [used for used in uses[name] if used not in model]
            if missing:
                stack += missing
                continue
            stack.pop()
            if name not in model:
                (model[name],) = _evaluate([self.definitions[name]], model, arithmetic)
        return model


def _relation(node: Any) -> RelOp | None:
    """Read the relation of a comparison of integers.

    Args:
        node: Z3 Boolean term.

    Returns:
        The relation, or `None` for any other term.
    """
    z3 = z3_module
    relations = {
        z3.Z3_OP_EQ: RelOp.EQ,
        z3.Z3_OP_LE: RelOp.LE,
        z3.Z3_OP_LT: RelOp.LT,
        z3.Z3_OP_GE: RelOp.GE,
        z3.Z3_OP_GT: RelOp.GT,
    }
    relation = relations.get(node.decl().kind())
    return relation if relation is not None and z3.is_int(node.arg(0)) else None


class _Skeleton:
    """The propositional part of a formula: proposes sets of literals and learns from their conflicts."""

    def __init__(self, formula: _Formula) -> None:
        """State the formula over one Boolean name per literal.

        Args:
            formula: Lowered formula.
        """
        self._formula = formula
        # A private context, so that the answers do not depend on what else the process did with Z3.
        self._context = z3_module.Context()
        self._solver = z3_module.SolverFor("QF_FD", ctx=self._context)
        self._used = 0
        self._terms: list[Any] = [None]
        for number, node in enumerate(formula.nodes[1:], start=1):
            if isinstance(node, _Gate):
                join = z3_module.And if node.conjunction else z3_module.Or
                parts = [self._term(child) for child in node.children]
                self._terms.append(join(*parts) if parts else z3_module.BoolVal(True, self._context))
            else:
                self._terms.append(z3_module.Bool(f"l{number}", self._context))
        for reference in (*formula.facts, *formula.roots):
            self._solver.add(self._term(reference))

    def _term(self, reference: int) -> Any:
        """Return the Z3 term of a reference.

        Args:
            reference: Reference to a node.

        Returns:
            Boolean term in the private context.
        """
        term = self._terms[abs(reference)]
        return term if reference > 0 else z3_module.Not(term)

    def forbid(self, references: Iterable[int]) -> None:
        """Exclude a set of literals.

        Args:
            references: Literals that contradict the facts.
        """
        clause = [self._term(-reference) for reference in references]
        self._solver.add(z3_module.Or(clause) if clause else z3_module.BoolVal(False, self._context))

    def propose(self, budget: StepBudget) -> list[int] | None:
        """Find literals that together make the formula true.

        Args:
            budget: Step counter to charge.

        Returns:
            References to the literals, without the facts, or `None` when every set is excluded.

        Raises:
            BudgetExceeded: If Z3 gives up.
        """
        allowance = budget.limit - budget.spent
        if allowance <= 0:
            raise BudgetExceeded(f"step budget of {budget.limit} exceeded")
        self._solver.set("rlimit", min(allowance * RLIMIT_PER_STEP, MAX_RLIMIT))
        verdict = self._solver.check()
        used = resources_used(self._solver)
        budget.spend(min(allowance, 1 + (used - self._used) // RLIMIT_PER_STEP))
        self._used = used
        if verdict == z3_module.unknown:
            raise BudgetExceeded(f"the propositional solver gave up: {self._solver.reason_unknown()}")
        if verdict == z3_module.unsat:
            return None
        model = self._solver.model()
        truth: list[bool] = [False]
        for number, node in enumerate(self._formula.nodes[1:], start=1):
            if isinstance(node, _Gate):
                values = (truth[abs(child)] == (child > 0) for child in node.children)
                truth.append(all(values) if node.conjunction else any(values))
            else:
                truth.append(z3_module.is_true(model.eval(self._terms[number])))
        return self._implicant(truth)

    def _implicant(self, truth: Sequence[bool]) -> list[int]:
        """Pick few literals that already make the formula true.

        Args:
            truth: Truth value of every node.

        Returns:
            References to the literals, without the facts.
        """
        nodes = self._formula.nodes
        facts = set(self._formula.facts)
        chosen: dict[int, None] = {}
        done: set[int] = set()
        stack = list(self._formula.roots)
        while stack:
            reference = stack.pop()
            if reference in done:
                continue
            done.add(reference)
            node = nodes[abs(reference)]
            if not isinstance(node, _Gate):
                if reference not in facts:
                    chosen[reference] = None
                continue
            children = [child if reference > 0 else -child for child in node.children]
            if node.conjunction == (reference > 0):
                stack += children
                continue

            def cost(child: int) -> int:
                """Estimate how many literals a child adds.

                Args:
                    child: Reference to a true child.

                Returns:
                    0 when it is used already, else the number of literals below it.
                """
                if child in facts or child in done:
                    return 0
                below = nodes[abs(child)]
                return below.weight if isinstance(below, _Gate) else 1

            stack.append(min((c for c in children if truth[abs(c)] == (c > 0)), key=cost))
        return list(chosen)


def solve_qf_mdo(assertions: Sequence[Any], z3: Any | None = None, limits: MdoLimits | None = None) -> MdoResult:
    """Decide Z3 assertions that are a Boolean combination of `QF_MDO` atoms.

    Every name needs a non-negative lower bound, stated by an assertion that compares the name with a constant, as in
    the queries of `shaperules._smt`. The assertion may be part of a top-level conjunction. A bound that only follows
    from others does not count: in `x >= 2, y == x` the name `y` has none. The solver looks for models with
    non-negative names. When there is none, and the refutation uses a name without a bound, it tries the top-level
    literals whose names all have bounds alone, and answers `UNKNOWN` if they have a solution.

    Some queries inside the fragment are `UNKNOWN` because of fixed limits:

    - A power is expanded up to the exponent 16. `x**17` is not read, but the same product written out is.
    - Numerals have up to 4,000 digits. The products of a comparison are expanded up to the degree 4,096, and up to
      the length of a coefficient, the number of terms and the depth of divisions that `_PolyBuilder` allows. So
      sixteen squarings in one product, `x**(2**16)`, are not read, but sixteen equalities `y == x*x` are.
    - Case distinctions are nested up to a fixed depth. For example, 170 pairs `u*v == 0` with `v <= w` are too many.

    Args:
        assertions: Z3 Boolean terms, in any context.
        z3: The `z3` module, accepted for symmetry with the other entry points of this package.
        limits: Limits of the solve, or `None` for the default ones.

    Returns:
        The answer, with a model for `SAT` that was checked on the assertions.

    Raises:
        AssertionError: If an answer fails its exact check, which would be a bug.
    """
    del z3
    limits = limits or MdoLimits()
    assertions = list(assertions)
    try:
        formula = _Formula(assertions)
    except _OutsideFragment as outside:
        return MdoResult(MdoVerdict.UNKNOWN, None, MdoStage.OUTSIDE, str(outside), MdoStats())
    return _Search(assertions, formula, limits).run()


class _Search:
    """One solve of a lowered formula."""

    def __init__(self, assertions: Sequence[Any], formula: _Formula, limits: MdoLimits) -> None:
        """Prepare the solve.

        Args:
            assertions: Original assertions.
            formula: Lowered assertions.
            limits: Limits of the solve.
        """
        self._assertions = assertions
        self._formula = formula
        self._limits = limits
        self._budget = StepBudget(limits.steps)
        self._solver = _Conjunctions(self._budget, limits)
        self._implicants = 0
        self._facts = [formula.literal(reference) for reference in formula.facts]

    def run(self) -> MdoResult:
        """Solve.

        Returns:
            The answer.

        Raises:
            AssertionError: If an answer fails its exact check.
        """
        try:
            return self._run()
        except BudgetExceeded as limit:
            return self._result(MdoVerdict.UNKNOWN, None, MdoStage.LIMIT, limit.what)
        except _OutsideFragment as outside:
            return self._result(MdoVerdict.UNKNOWN, None, MdoStage.OUTSIDE, str(outside))

    def _run(self) -> MdoResult:
        """Solve the facts first and then one set of literals after the other.

        Returns:
            The answer.

        Raises:
            BudgetExceeded: If a limit is reached.
            _OutsideFragment: If a model cannot be checked.
            AssertionError: If a model fails its check.
        """
        formula = self._formula
        found = self._solve([])
        if isinstance(found, _Conflict):
            return self._refuted(self._members([], found), _STAGES[self._solver.positive.tier])
        try:
            model = self._checked([], found)
        except _OutsideFragment:
            if not formula.roots:
                raise
            # A set of literals below may still be refuted, or have a model that can be checked.
            model = None
        if model is not None:
            return self._model(model)
        if not formula.roots:
            raise AssertionError("the model of the facts fails the assertions")
        facts = set(formula.facts)
        used: list[int] = []
        skeleton = _Skeleton(formula)
        while (chosen := skeleton.propose(self._budget)) is not None:
            if self._implicants >= self._limits.implicants:
                raise BudgetExceeded(f"more than {self._limits.implicants} sets of literals")
            found = self._solve(chosen)
            if not isinstance(found, _Conflict):
                model = self._checked(chosen, found)
                if model is None:
                    raise AssertionError("the model of an implicant fails the assertions")
                return self._model(model)
            conflict = self._shrink(self._members(chosen, found))
            used += conflict
            skeleton.forbid(reference for reference in conflict if reference not in facts)
        return self._refuted(used, MdoStage.BOOLEAN)

    def _checked(self, chosen: Sequence[int], values: Mapping[str, int]) -> dict[str, int] | None:
        """Extend values to all names, and check them on the original assertions.

        The lowering drops terms that cancel and definitions that nothing uses, so it does not see a division by 0 in
        them. Then the literals are solved once more with positive values for the names of the divisors. Any model that
        passes the check is one, and a conflict says nothing, since a divisor may be 0 elsewhere.

        Args:
            chosen: References to the literals that were solved with the facts.
            values: Values of the constrained names.

        Returns:
            Values of all names, or `None` when an assertion is false.

        Raises:
            BudgetExceeded: If a limit is reached.
            _OutsideFragment: If an assertion or a definition has no value, with positive divisors either.
        """
        try:
            return self._evaluated(values)
        except ValueError as error:
            reason = str(error)
        one = MonomialTerm.const(1)
        positive = [MdoComparison(MonomialTerm.var(name), RelOp.GE, one) for name in self._formula.divisors]
        found = self._solve(chosen, positive)
        if isinstance(found, _Conflict):
            raise _OutsideFragment(reason)
        try:
            return self._evaluated(found)
        except ValueError as error:
            raise _OutsideFragment(str(error)) from error

    def _evaluated(self, values: Mapping[str, int]) -> dict[str, int] | None:
        """Extend values to all names, and evaluate the original assertions.

        Args:
            values: Values of the constrained names.

        Returns:
            Values of all names, or `None` when an assertion is false.

        Raises:
            BudgetExceeded: If a limit is reached.
            ValueError: If an assertion or a definition has no value.
        """
        arithmetic = self._solver.positive
        model = self._formula.complete(values, arithmetic)
        return model if holds(self._assertions, model, arithmetic) else None

    def _solve(self, chosen: Sequence[int], added: Iterable[_Literal] = ()) -> dict[str, int] | _Conflict:
        """Solve the facts together with some literals.

        Args:
            chosen: References to the literals.
            added: Literals that are not part of the formula.

        Returns:
            Values of the constrained names, or a conflict.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        self._implicants += 1
        return self._solver.solve([*self._facts, *map(self._formula.literal, chosen), *added])

    def _members(self, chosen: Sequence[int], conflict: _Conflict) -> list[int]:
        """List the literals of a conflict.

        Args:
            chosen: References that were solved with the facts.
            conflict: Conflict of that solve.

        Returns:
            References to the literals, facts included.
        """
        references = [*self._formula.facts, *chosen]
        return [references[i] for i in conflict.members]

    def _shrink(self, conflict: list[int]) -> list[int]:
        """Drop literals that a conflict does not need, as long as that is cheap.

        Args:
            conflict: Literals that contradict each other, facts included.

        Returns:
            Literals among them and the facts that still contradict each other.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        facts = set(self._formula.facts)
        chosen = [reference for reference in conflict if reference not in facts]
        for reference in list(chosen):
            if len(chosen) < 2 or reference not in chosen:
                continue
            rest = [other for other in chosen if other != reference]
            trial = StepBudget(min(_SHRINK_STEPS, self._budget.limit - self._budget.spent))
            solver = _Conjunctions(trial, self._limits)
            try:
                found = solver.solve([*self._facts, *map(self._formula.literal, rest)])
            except BudgetExceeded:
                self._budget.spend(trial.limit)
                continue
            self._budget.spend(trial.spent)
            if isinstance(found, _Conflict):
                self._solver.positive.tier = max(self._solver.positive.tier, solver.positive.tier)
                conflict = self._members(rest, found)
                chosen = [other for other in conflict if other not in facts]
        return conflict

    def _model(self, model: Mapping[str, int]) -> MdoResult:
        """Report a checked model.

        Args:
            model: Values of all names.

        Returns:
            The answer `SAT`.
        """
        return self._result(MdoVerdict.SAT, model, _STAGES[self._solver.positive.tier], "checked model")

    def _refuted(self, used: Iterable[int], stage: MdoStage) -> MdoResult:
        """Report a refutation, unless it rests on a bound that the assertions do not state.

        If it does, the top-level comparisons whose names all have bounds are solved alone. Every model over the
        integers satisfies them and the bounds, and under the bounds each literal is equivalent to its comparison. No
        other name occurs, so nothing is assumed, and a contradiction among them is a proof.

        Args:
            used: References to the literals of all conflicts.
            stage: Part of the procedure that refuted the formula.

        Returns:
            The answer `UNSAT` or `UNKNOWN`.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        formula = self._formula
        if formula.assumes_signs or any(abs(reference) in formula.unbounded for reference in used):
            stage = MdoStage.PHASE0
            # The references 1 and -1 stand for true and false.
            if -1 not in formula.stated:
                stated = [formula.literal(reference) for reference in formula.stated if reference != 1]
                if not isinstance(self._solver.solve(stated), _Conflict):
                    reason = "there is no model with non-negative names, and some name has no non-negative lower bound"
                    return self._result(MdoVerdict.UNKNOWN, None, MdoStage.OUTSIDE, reason)
                stage = _STAGES[self._solver.positive.tier]
        return self._result(MdoVerdict.UNSAT, None, stage, "every case is refuted")

    def _result(
        self, verdict: MdoVerdict, model: Mapping[str, int] | None, stage: MdoStage, reason: str
    ) -> MdoResult:
        """Build an answer with the counters.

        Args:
            verdict: The verdict.
            model: The model, or `None`.
            stage: The stage.
            reason: The explanation.

        Returns:
            The answer.
        """
        return MdoResult(verdict, model, stage, reason, _stats(self._solver, self._implicants))

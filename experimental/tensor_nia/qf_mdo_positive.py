"""Decision of a `QF_MDO` conjunction whose names are all positive: Tiers 1 to 3 of `qf-mdo-spec.md`.

`PositiveSolver.solve` takes a `PositiveSystem` and returns a model or `None`, and `None` is a proof. The steps, in
order:

1. `Reducer` simplifies the system. Then it falls apart into pieces without a common name.
2. A piece without order rows is a *pure Skolem* system (Tier 2): one exponent system per prime, and one
   joint query for the disequalities that only the primes of the constants can witness.
3. Otherwise Tier 1 bounds each name by going through the order rows (`integer_bounds`), and refutes the system when
   no integers are left. Then it asks one linear program over logarithms for a point strictly inside every order row,
   and inside a few rows that follow for integers only (`implied_rows`). If there is none, its Farkas certificate
   refutes the system or names rows that hold with equality in every solution. These become equalities and the solve
   starts again.
4. Tier 3 (`CellSearch`) searches the integer points.

Disequalities and non-divisibilities by composite moduli are *side conditions*: the search looks for a model
that satisfies them by luck or by its choice of cofactors, and only a condition that it can neither satisfy nor
refute is split into cases.

For example, `x*y == 6` with `x != 1` and `x != 6` has no order row. At the prime 2 the exponents of `x` and `y` are
0 and 1 or the reverse, and so they are at 3. The joint query picks different ones, which gives `x = 2` or `x = 3`.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import replace
from enum import IntEnum
from typing import Any

import z3

from experimental.tensor_nia.log_lp import (
    BudgetExceeded,
    FarkasCertificate,
    LogPoint,
    LogRay,
    LogRow,
    LogSystem,
    RowRelation,
    StepBudget,
    maximize_many,
)
from experimental.tensor_nia.minimal_solutions import (
    PrimeLocalSystem,
    hilbert_basis,
    is_feasible,
    minimal_solutions,
)
from experimental.tensor_nia.qf_mdo_cells import CellSearch
from experimental.tensor_nia.qf_mdo_ir import _is_prime
from experimental.tensor_nia.qf_mdo_reduce import Reducer, cases, implied_rows, pieces
from experimental.tensor_nia.qf_mdo_system import (
    LOG_ONE,
    Arithmetic,
    OpenCondition,
    Outcome,
    PositiveSystem,
    PrimeRow,
    RatioRow,
    answer_steps,
    constant_primes,
    dot,
    exponent_of,
    exponent_system,
    integer_bounds,
    strict_point,
)

# Steps charged for one system.
_SYSTEM_STEPS = 20
# Z3 counts roughly 1.5 million resource units a second, so a step of its work is about 7 microseconds. Most
# other steps stand for 10 to 40 microseconds: the limit is deterministic, and it does not bound the time exactly.
RLIMIT_PER_STEP = 10
MAX_RLIMIT = 2**32 - 1


class Tier(IntEnum):
    """Deepest part of the procedure that a solve needed."""

    PRESOLVE = 0
    TIER1 = 1
    TIER2 = 2
    TIER3 = 3


def resources_used(solver: Any) -> int:
    """Read how much deterministic work the context of a Z3 solver has done.

    Args:
        solver: Z3 solver after a check.

    Returns:
        Resource units since the context was made.
    """
    statistics = solver.statistics()
    return next((int(value) for name, value in statistics if name == "rlimit count"), 0)


class PositiveSolver(Arithmetic):
    """Decides positive systems and keeps the counters of one solve.

    Attributes:
        tier: Deepest tier used so far.
        systems: Number of systems solved, sub-systems included.
        cells: Number of cells of Tier 3 visited.
        splits: Number of side conditions split into cases.
        generators: Size of the largest Hilbert basis.
    """

    def __init__(self, budget: StepBudget, model_bits: int, factor_steps: int) -> None:
        """Start a solve.

        Args:
            budget: Step counter to charge.
            model_bits: Longest product, in bits, that may be written out.
            factor_steps: Batches of Pollard's rho that may be spent on one constant.
        """
        super().__init__(budget, model_bits, factor_steps)
        self.tier = Tier.PRESOLVE
        self.systems = 0
        self.cells = 0
        self.splits = 0
        self.generators = 0

    def solve(self, system: PositiveSystem) -> tuple[int, ...] | None:
        """Decide a system.

        Args:
            system: System over positive names.

        Returns:
            One positive integer per name, or `None` when the system has no solution.

        Raises:
            BudgetExceeded: If a limit is reached. This says nothing about the system.
        """
        self.budget.spend(_SYSTEM_STEPS)
        self.systems += 1
        with self.nested(8):
            reducer = Reducer(self, system)
            if not reducer.run():
                return None
            values = [1] * system.size
            for names, part in pieces(reducer.reduced(), reducer.kept()):
                found = self._solve_piece(part)
                if found is None:
                    return None
                for name, value in zip(names, found, strict=True):
                    values[name] = value
            return reducer.restore(values)

    def _solve_piece(self, system: PositiveSystem) -> tuple[int, ...] | None:
        """Decide a reduced system that does not fall apart.

        Args:
            system: Reduced system.

        Returns:
            A model, or `None` when there is none.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        if not system.inequalities:
            return self._skolem(system)
        if system.size > 1:
            # A single name needs no linear program: Tier 3 reads its interval off the rows.
            promoted = self._promote_tight_rows(system)
            if promoted is None:
                return None
            if promoted is not system:
                return self.solve(promoted)
        outcome = self._coupled(system)
        if not isinstance(outcome, OpenCondition):
            return outcome
        self.splits += 1
        for case in cases(system, outcome):
            found = self.solve(case)
            if found is not None:
                return found
        return None

    def _promote_tight_rows(self, system: PositiveSystem) -> PositiveSystem | None:
        """Tier 1: refute the system over the reals, or turn rows that are always tight into equalities.

        Asks for a point that satisfies every order row and every `log x_i >= 0` strictly. If there is none, the
        certificate `y` has `y.A >= 0` and `y.b <= 0`, so `0 <= y.A.u <= y.b <= 0` for every solution `u`. A
        strict row with a positive multiplier then refutes the system, and every other row with one is tight.

        Before that, `integer_bounds` may leave no value for some name, which is a refutation too. The rows of
        `implied_rows` take part in the program, but not strictly. They hold in every solution, so a refutation with
        them is one, and only rows of the system become equalities.

        Args:
            system: Reduced system with order rows.

        Returns:
            `None` for a refutation, the same object when no row is tight, or the system with equalities instead
            of the tight rows.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        self.tier = max(self.tier, Tier.TIER1)
        bounds = integer_bounds(self, system.inequalities, [1] * system.size)
        if bounds is None:
            return None
        fixed = [LogRow(eq.row, eq.value, RowRelation.EQ) for eq in system.equalities]
        fixed += implied_rows(self, system, bounds[1])
        found = strict_point(system.size, fixed, system.inequalities, self.budget)
        if isinstance(found, LogPoint):
            return system
        if found is None:
            return None
        units = tuple(RatioRow(tuple(int(i == j) for i in range(system.size)), LOG_ONE) for j in sorted(found.names))
        folded = tuple(RatioRow(system.inequalities[k].row, system.inequalities[k].value) for k in sorted(found.rows))
        return replace(
            system,
            equalities=(*system.equalities, *units, *folded),
            inequalities=tuple(row for k, row in enumerate(system.inequalities) if k not in found.rows),
        )

    def _skolem(self, system: PositiveSystem) -> tuple[int, ...] | None:
        """Tier 2 for a system without order rows: the exponents of every prime are independent.

        A disequality that some vector `w >= 0` of the kernel of the equalities breaks away from its constant can
        be satisfied by a fresh prime with the exponents `w`. All others depend on the primes of the constants
        only, and there one joint query over all these primes decides them.

        Args:
            system: Reduced system without order rows.

        Returns:
            A model, or `None` when there is none.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        self.tier = max(self.tier, Tier.TIER2)
        exponents: dict[int, tuple[int, ...]] = {}
        locals_: dict[int, PrimeLocalSystem] = {}
        for prime in constant_primes(system):
            local = exponent_system(system, prime) or PrimeLocalSystem(
                system.size, tuple((eq.row, 0) for eq in system.equalities)
            )
            locals_[prime] = local
            point = is_feasible(local, self.budget)
            if point is None:
                return None
            exponents[prime] = point

        def broken_disequalities() -> list[int]:
            """List the disequalities that the current exponents violate.

            Returns:
                Their positions.
            """
            return [
                s
                for s, row in enumerate(system.disequalities)
                if all(dot(row.row, v) == exponent_of(row.value, p) for p, v in exponents.items())
            ]

        broken = broken_disequalities()
        choice_broken = any(
            all(dot(option.row, exponents[option.prime]) > option.bound for option in choice)
            for choice in system.choices
        )
        if not broken and not choice_broken:
            return self._from_exponents(system.size, exponents)
        directions = self._kernel_directions(system)
        if choice_broken or any(directions[s] is None for s in broken):
            constant = [row for s, row in enumerate(system.disequalities) if directions[s] is None]
            joint = self._joint_exponents(locals_, constant, system.choices)
            if joint is None:
                return None
            exponents = joint
            broken = broken_disequalities()
        fresh = (p for p in itertools.count(2) if p not in locals_ and _is_prime(p))
        added: list[tuple[int, ...]] = []
        for s in broken:
            direction = directions[s]
            if direction is None:
                raise AssertionError("the joint query left a disequality broken")
            row = system.disequalities[s].row
            if all(dot(row, w) == 0 for w in added):
                added.append(direction)
                exponents[next(fresh)] = direction
        return self._from_exponents(system.size, exponents)

    def _from_exponents(self, size: int, exponents: Mapping[int, Sequence[int]]) -> tuple[int, ...]:
        """Write out the integers with given prime exponents.

        Args:
            size: Number of integers.
            exponents: For each prime, its exponent in each integer.

        Returns:
            The integers.

        Raises:
            BudgetExceeded: If one is too long.
        """
        return tuple(self.product([(p, v[i]) for p, v in exponents.items()]) for i in range(size))

    def _kernel_directions(self, system: PositiveSystem) -> list[tuple[int, ...] | None]:
        """Find for every disequality a vector of the kernel of the equalities that it is not orthogonal to.

        The kernel is a cone, so a rational vector scales to an integer one, and a linear program finds it: the
        row of the disequality is unbounded above or below on the cone, or it is 0 on all of it.

        Args:
            system: Reduced system.

        Returns:
            For each disequality a vector `w >= 0` with `A w == 0` and `row . w != 0`, or `None` when none exists.

        Raises:
            BudgetExceeded: If the budget runs out.
            AssertionError: If the cone is reported empty, which would be a bug.
        """
        cone = LogSystem(system.size, tuple(LogRow(eq.row, LOG_ONE, RowRelation.EQ) for eq in system.equalities))
        objectives = [o for row in system.disequalities for o in (row.row, tuple(-a for a in row.row))]
        self.budget.spend(answer_steps(cone, len(objectives)))
        results = maximize_many(cone, objectives, self.budget)
        if isinstance(results, FarkasCertificate):
            raise AssertionError("a cone contains 0")
        rays = [result.direction if isinstance(result, LogRay) else None for result in results]
        return [up or down for up, down in zip(rays[::2], rays[1::2], strict=True)]

    def _joint_exponents(
        self,
        locals_: Mapping[int, PrimeLocalSystem],
        disequalities: Sequence[RatioRow],
        choices: Sequence[Sequence[PrimeRow]],
    ) -> dict[int, tuple[int, ...]] | None:
        """Find exponents of all primes of the constants that satisfy the side conditions together.

        One query per prime would not do: with `x*y == 6`, `x != 1`, `x != 6` each prime can satisfy either
        disequality, but only different choices at 2 and at 3 satisfy both.

        Args:
            locals_: Exponent system of each prime.
            disequalities: Disequalities that no other prime can witness.
            choices: Non-divisibilities by moduli with several primes.

        Returns:
            Exponent vector of each prime, or `None` when Z3 proves that there are none.

        Raises:
            BudgetExceeded: If Z3 answers `unknown` or the budget runs out.
            AssertionError: If the values fail the exact check.
        """
        allowance = self.budget.limit - self.budget.spent
        if allowance <= 0:
            raise BudgetExceeded(f"step budget of {self.budget.limit} exceeded")
        context = z3.Context()
        solver = z3.SolverFor("QF_LIA", ctx=context)
        solver.set("rlimit", min(allowance * RLIMIT_PER_STEP, MAX_RLIMIT))
        names = {p: [z3.Int(f"v{p}_{i}", context) for i in range(s.num_vars)] for p, s in locals_.items()}

        def form(row: Sequence[int], prime: int) -> Any:
            """Write a linear form of the exponents of one prime.

            Args:
                row: Coefficients.
                prime: The prime.

            Returns:
                Z3 term of the form.
            """
            terms = [a * name for a, name in zip(row, names[prime], strict=True) if a]
            return z3.Sum(terms) if terms else z3.IntVal(0, context)

        for p, local in locals_.items():
            solver.add([name >= 0 for name in names[p]])
            solver.add([form(row, p) == rhs for row, rhs in local.equalities])
            solver.add([form(row, p) >= bound for row, bound in local.lower])
            solver.add([form(row, p) <= bound for row, bound in local.upper])
        for ratio in disequalities:
            differences = [form(ratio.row, p) != exponent_of(ratio.value, p) for p in names]
            solver.add(z3.Or(differences) if differences else z3.BoolVal(False, context))
        for choice in choices:
            solver.add(z3.Or([form(option.row, option.prime) <= option.bound for option in choice]))
        verdict = solver.check()
        used = resources_used(solver)
        if verdict == z3.unknown:
            raise BudgetExceeded(f"Z3 QF_LIA answered unknown: {solver.reason_unknown()}")
        self.budget.spend(min(allowance, 1 + used // RLIMIT_PER_STEP))
        if verdict == z3.unsat:
            return None
        model = solver.model()
        exponents = {
            p: tuple(model.eval(name, model_completion=True).as_long() for name in own) for p, own in names.items()
        }
        if not (
            all(local.contains(exponents[p]) for p, local in locals_.items())
            and all(any(dot(r.row, v) != exponent_of(r.value, p) for p, v in exponents.items()) for r in disequalities)
            and all(any(dot(o.row, exponents[o.prime]) <= o.bound for o in choice) for choice in choices)
        ):
            raise AssertionError("the joint exponents fail their check")
        return exponents

    def _coupled(self, system: PositiveSystem) -> Outcome:
        """Tiers 2 and 3 for a system with order rows.

        Args:
            system: Reduced system with order rows, none of them tight over the reals.

        Returns:
            A model, `None` for a refutation, or a side condition to split.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        self.tier = max(self.tier, Tier.TIER2)
        locals_ = {p: s for p in constant_primes(system) if (s := exponent_system(system, p)) is not None}
        for local in locals_.values():
            if is_feasible(local, self.budget) is None:
                return None
        self.tier = max(self.tier, Tier.TIER3)
        generators = hilbert_basis([eq.row for eq in system.equalities], system.size, self.budget)
        self.generators = max(self.generators, len(generators))
        bases = {p: minimal_solutions(local, self.budget) for p, local in locals_.items()}
        search = CellSearch(self, self.solve, system, generators, locals_, bases)
        try:
            return search.run()
        finally:
            self.cells += search.visited

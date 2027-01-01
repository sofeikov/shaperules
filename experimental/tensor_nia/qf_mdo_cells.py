"""Tier 3 of `qf-mdo-spec.md`: search of the solutions `x = base * prod_j m_j**g_j` of one system.

The `g_j` are the Hilbert basis of the kernel of the equalities. The base takes one minimal solution of the exponent
system of every prime of the constants (Lemma 3.1), and the cofactors `m_j >= 1` are free up to common factors with
the primes whose exponents are bounded. Bounded cofactors are searched by cases and unbounded ones are rounded
(Lemma 3.2).

For example, `a*b == c*d`, `4 !| a`, `3 !| a`, `8 <= a <= 10` has the bases `v_2(a) = 0` and `v_2(a) = 1`. The
cofactors of `a` have no factor 2 or 3, so `a` is 1, 5, 7, ... or 2, 10, 14, ..., and only 10 fits.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

from experimental.tensor_nia.log_lp import (
    BudgetExceeded,
    FarkasCertificate,
    LogOptimum,
    LogPoint,
    LogRow,
    LogSystem,
    RowRelation,
    find_point,
    log_sign,
    maximize_many,
)
from experimental.tensor_nia.minimal_solutions import PrimeLocalSystem
from experimental.tensor_nia.qf_mdo_ir import LogRational, _is_prime, compute_rounding_witness
from experimental.tensor_nia.qf_mdo_system import (
    LOG_ONE,
    LOG_TWO,
    Arithmetic,
    OpenCondition,
    OrderRow,
    Outcome,
    PositiveSystem,
    PrimeRow,
    RatioRow,
    SideKind,
    answer_steps,
    constant_primes,
    divide_out,
    dot,
    exponent_of,
    integer_bounds,
    next_coprime,
    shifted,
    strict_point,
)

# Steps charged for one cell, besides those of its linear programs.
_CELL_STEPS = 10
# Shifts K that are tried along the recession ray before the one that Lemma 3.2 proves enough. The shift that a cone
# needs grows with the inverse of its width, and the one of the lemma can have millions of bits when 2**20 does.
_SMALL_SHIFTS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 16, 64, 1024, 2**14, 2**20, 2**28, 2**40, 2**60, 2**100)
# Values of a single cofactor tried against the side conditions before the search gives up on them, besides one for
# each disequality.
_LINE_VALUES = 256
# Side conditions that one step checks at one value.
_CONDITIONS_PER_STEP = 16
# Cells whose models all break a side condition, before that condition is split.
_MAX_OPEN_CELLS = 8
# Bases still to choose from which a linear program is worth its time.
_PRUNED_BASES = 8
# Longest candidate for a cofactor that is made a prime instead of only coprime to the forbidden moduli.
_PRIME_BITS = 40


@dataclass(frozen=True)
class Cell:
    """Solutions `x = base * prod_j m_j**g_j` with the base and some `m_j` fixed.

    Attributes:
        free: Generators whose `m_j >= 1` is still open.
        order: What is left of the constant of each order row.
        apart: What is left of the constant of each disequality.
        slack: What is left of the bound of each option of each choice.
        bases: Pairs `(prime, exponents)` of the base.
        fixed: Pairs `(generator, value)` of the fixed `m_j` other than 1.
    """

    free: tuple[int, ...]
    order: tuple[LogRational, ...]
    apart: tuple[LogRational, ...]
    slack: tuple[tuple[int, ...], ...]
    bases: tuple[tuple[int, tuple[int, ...]], ...] = ()
    fixed: tuple[tuple[int, int], ...] = ()


class CellSearch:
    """Tier 3: the search over the bases and the cofactors `m_j` of one system.

    Attributes:
        visited: Number of cells searched so far, without those of the restarts.
    """

    def __init__(
        self,
        arithmetic: Arithmetic,
        solve: Callable[[PositiveSystem], tuple[int, ...] | None],
        system: PositiveSystem,
        generators: Sequence[tuple[int, ...]],
        locals_: Mapping[int, PrimeLocalSystem],
        bases: Mapping[int, Sequence[tuple[int, ...]]],
    ) -> None:
        """Prepare the rows over the cofactors.

        Args:
            arithmetic: Arithmetic of the solve.
            solve: Decides the systems of the restarts.
            system: Reduced system with order rows.
            generators: Hilbert basis of the kernel of the equalities.
            locals_: Exponent system of each prime that has one.
            bases: Minimal solutions of each of these systems, in the recession order.
        """
        self.visited = 0
        self._arithmetic = arithmetic
        self._solve = solve
        self._system = system
        self._generators = generators
        # Few options first, small exponents first.
        self._bases = sorted(
            ((p, sorted(options, key=lambda v: (sum(v), v))) for p, options in bases.items()),
            key=lambda item: (len(item[1]), item[0]),
        )
        self._sizes = [math.prod(len(options) for _, options in self._bases[k:]) for k in range(len(self._bases) + 1)]
        # A generator that touches a name whose exponent of p is bounded must not carry the prime p. Otherwise the
        # base would not be the minimal solution below the exponents of the solution.
        restricted = {p: local.bounded_coordinates() for p, local in locals_.items()}
        self._moduli = [
            math.prod(p for p, names in restricted.items() if any(g[i] for i in names)) for g in generators
        ]
        self._order = [tuple(dot(row.row, g) for g in generators) for row in system.inequalities]
        self._apart = [tuple(dot(row.row, g) for g in generators) for row in system.disequalities]
        self._options = [
            [(option.prime, tuple(dot(option.row, g) for g in generators)) for option in choice]
            for choice in system.choices
        ]
        self._forbidden = math.prod(
            {p for p in locals_} | {option.prime for choice in system.choices for option in choice}
        )
        self._refuted: list[frozenset[int]] = []
        self._open: OpenCondition | None = None
        self._open_cells = 0

    def run(self) -> Outcome:
        """Search all cells.

        Returns:
            A model, `None` when every cell is refuted, or a side condition that some cell left open.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        root = Cell(
            free=tuple(range(len(self._generators))),
            order=tuple(row.value for row in self._system.inequalities),
            apart=tuple(row.value for row in self._system.disequalities),
            slack=tuple(tuple(option.bound for option in choice) for choice in self._system.choices),
        )
        return self._choose_base(0, root) or self._open

    def _left_open(self, condition: OpenCondition) -> None:
        """Record that a cell has models of all rows but none that satisfies the side conditions was found.

        Args:
            condition: A side condition that these models break.
        """
        self._open = self._open or condition
        self._open_cells += 1

    def _stopped(self) -> bool:
        """Tell whether enough cells are open to split a side condition instead of searching on.

        Returns:
            `True` when the search should end.
        """
        return self._open_cells >= _MAX_OPEN_CELLS

    def _choose_base(self, level: int, cell: Cell) -> tuple[int, ...] | None:
        """Choose the exponents of the primes one after the other.

        Args:
            level: Number of primes chosen so far.
            cell: Cell of the choices so far.

        Returns:
            A model, or `None`.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        if level == len(self._bases):
            return self._search(cell)
        prime, options = self._bases[level]
        log = LogRational(((prime, Fraction(1)),))
        if level > 0 and self._sizes[level] >= _PRUNED_BASES and self._is_hopeless(level, cell):
            return None
        for exponents in options:
            if self._stopped():
                return None
            chosen = Cell(
                free=cell.free,
                order=tuple(
                    shifted(value, dot(row.row, exponents), log)
                    for value, row in zip(cell.order, self._system.inequalities, strict=True)
                ),
                apart=tuple(
                    shifted(value, dot(row.row, exponents), log)
                    for value, row in zip(cell.apart, self._system.disequalities, strict=True)
                ),
                slack=tuple(
                    tuple(
                        left - dot(option.row, exponents) if option.prime == prime else left
                        for left, option in zip(slack, choice, strict=True)
                    )
                    for slack, choice in zip(cell.slack, self._system.choices, strict=True)
                ),
                bases=(*cell.bases, (prime, exponents)),
            )
            with self._arithmetic.nested(1):
                found = self._choose_base(level + 1, chosen)
            if found is not None:
                return found
        return None

    def _is_hopeless(self, level: int, cell: Cell) -> bool:
        """Test with a linear program whether the primes chosen so far leave no solution.

        Args:
            level: Number of primes chosen so far.
            cell: Cell of these choices.

        Returns:
            `True` when no choice of the other primes gives a solution.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        chosen = {p for p, _ in cell.bases}
        rows = [
            LogRow(
                eq.row, LogRational(tuple((p, e) for p, e in eq.value.exponents if p not in chosen)), RowRelation.EQ
            )
            for eq in self._system.equalities
        ]
        rows += [
            LogRow(row.row, value, RowRelation.LT if row.strict else RowRelation.LE)
            for row, value in zip(self._system.inequalities, cell.order, strict=True)
        ]
        system = LogSystem(self._system.size, tuple(rows))
        self._arithmetic.budget.spend(answer_steps(system))
        return isinstance(find_point(system, self._arithmetic.budget), FarkasCertificate)

    # -- candidates -------------------------------------------------------------------------------------------

    def _base_values(self, cell: Cell) -> list[int]:
        """Write out the values of the names when every free `m_j` is 1.

        Args:
            cell: The cell.

        Returns:
            One positive integer per name.

        Raises:
            BudgetExceeded: If one is too long.
        """
        return [
            self._arithmetic.product(
                [(p, h[i]) for p, h in cell.bases] + [(value, self._generators[j][i]) for j, value in cell.fixed]
            )
            for i in range(self._system.size)
        ]

    def _broken_condition(self, x: Sequence[int]) -> OpenCondition | None:
        """Find a side condition that a model of the other rows breaks.

        Args:
            x: Values of the names.

        Returns:
            The first broken condition, or `None`.

        Raises:
            BudgetExceeded: If the products are too long.
        """
        for s, row in enumerate(self._system.disequalities):
            if self._arithmetic.compare(row.row, row.value, x) == 0:
                return OpenCondition(SideKind.DISEQUALITY, s)
        for s, choice in enumerate(self._system.choices):
            if not any(divides_at_most(option, x) for option in choice):
                return OpenCondition(SideKind.CHOICE, s)
        return None

    def _accept(self, base: Sequence[int], values: Mapping[int, int]) -> tuple[int, ...] | OpenCondition | None:
        """Check cofactors of a cell against the order rows and the side conditions.

        Args:
            base: Values of the names when every free `m_j` is 1.
            values: Cofactors by generator, 1 for the others.

        Returns:
            The model, a side condition that it breaks, or `None` when an order row fails.

        Raises:
            BudgetExceeded: If the products are too long.
        """
        x = tuple(
            self._arithmetic.product([(value, 1), *((m, self._generators[j][i]) for j, m in values.items())])
            for i, value in enumerate(base)
        )
        for row in self._system.inequalities:
            if self._arithmetic.compare(row.row, row.value, x) >= (0 if row.strict else 1):
                return None
        return self._broken_condition(x) or x

    def _candidates(self, cell: Cell, values: Sequence[int], avoided: Sequence[int]) -> Iterator[dict[int, int]]:
        """Adjust wished cofactors to the forbidden moduli.

        Args:
            cell: The cell.
            values: Wished value of each free cofactor, `>= 1`.
            avoided: Primes of the constants.

        Yields:
            The next allowed values, and then distinct primes that no constant has. The latter satisfy every side
            condition that is not constant on the cell. Primes of more than `_PRIME_BITS` bits are not looked for. The
            second candidate then has the next values without a common factor with the forbidden moduli. Two of them
            may be equal and break a disequality such as `x != y`.
        """
        yield {j: next_coprime(v, self._moduli[j]) for j, v in zip(cell.free, values, strict=True)}
        if not self._system.disequalities and not self._system.choices:
            return
        if max(values).bit_length() > _PRIME_BITS:
            yield {j: next_coprime(v, self._forbidden) for j, v in zip(cell.free, values, strict=True)}
            return
        used = set(avoided)
        primes: dict[int, int] = {}
        for j, v in zip(cell.free, values, strict=True):
            prime = next(n for n in itertools.count(max(v, 2)) if n not in used and _is_prime(n))
            used.add(prime)
            primes[j] = prime
        yield primes

    def _first_accepted(
        self, cell: Cell, base: Sequence[int], wishes: Iterable[Sequence[int]]
    ) -> tuple[int, ...] | OpenCondition | None:
        """Check wished cofactors until one of them gives a model.

        Every candidate is checked exactly, so the wishes may be any numbers.

        Args:
            cell: The cell.
            base: Values of the names when every free `m_j` is 1.
            wishes: Wished values of the free cofactors, each `>= 1`, the shortest numbers first.

        Returns:
            A model, or a side condition that breaks a candidate which satisfies the order rows, or `None` when no
            candidate satisfies these. Candidates after the first one that is too long are not looked at.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        budget = self._arithmetic.budget
        avoided = constant_primes(self._system)
        condition: OpenCondition | None = None
        try:
            for values in wishes:
                for candidate in self._candidates(cell, values, avoided):
                    found = self._accept(base, candidate)
                    if isinstance(found, tuple):
                        return found
                    condition = condition or found
        except BudgetExceeded:
            if budget.spent > budget.limit:
                raise
        return condition

    # -- the search -------------------------------------------------------------------------------------------

    def _is_constantly_broken(self, cell: Cell) -> bool:
        """Test whether a side condition fails at every point of a cell.

        Args:
            cell: The cell.

        Returns:
            `True` when a disequality is an equality on the whole cell, or every option of a choice is used up.
        """
        return any(
            not left.exponents and not any(row[j] for j in cell.free)
            for left, row in zip(cell.apart, self._apart, strict=True)
        ) or any(all(left < 0 for left in slack) for slack in cell.slack)

    def _search(self, cell: Cell) -> tuple[int, ...] | None:
        """Search one cell (steps 3 to 7 of Tier 3).

        Args:
            cell: The cell.

        Returns:
            A model, or `None` when the cell is refuted or was recorded as open.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        arithmetic = self._arithmetic
        while True:
            arithmetic.budget.spend(_CELL_STEPS)
            self.visited += 1
            if self._is_constantly_broken(cell):
                return None
            rows = []
            for k, (row, left) in enumerate(zip(self._order, cell.order, strict=True)):
                strict = self._system.inequalities[k].strict
                coeffs = tuple(row[j] for j in cell.free)
                if any(coeffs):
                    rows.append((k, OrderRow(coeffs, left, strict)))
                elif log_sign(left) < (1 if strict else 0):
                    return None
            if not cell.free:
                return self._base_model(cell)
            if len(cell.free) == 1:
                return self._line(cell, self._base_values(cell))
            order = [row for _, row in rows]
            point = strict_point(len(cell.free), (), order, arithmetic.budget)
            if point is None:
                return None
            if isinstance(point, LogPoint):
                break
            if point.names:
                # m_j = 1 in every solution.
                cell = replace(cell, free=tuple(j for i, j in enumerate(cell.free) if i not in point.names))
                continue
            return self._fold(frozenset(rows[i][0] for i in point.rows))

        base = self._base_values(cell)
        ray = self._recession_ray(order, len(cell.free))
        if ray is not None:
            return self._shift_along(cell, base, order, point, ray)
        return self._branch(cell, base, order, point)

    def _base_model(self, cell: Cell) -> tuple[int, ...] | None:
        """Check the only point of a cell without free cofactors. Its order rows hold already.

        Args:
            cell: The cell.

        Returns:
            The point, or `None` when it breaks a side condition.

        Raises:
            BudgetExceeded: If a value is too long.
        """
        x = self._base_values(cell)
        return None if self._broken_condition(x) else tuple(x)

    def _fold(self, rows: frozenset[int]) -> tuple[int, ...] | None:
        """Solve the whole system with some order rows as equalities.

        Every solution of the cell is one of that system. The solve starts from all other rows, so the exponent
        bounds, and with them the forbidden moduli, are all kept. The answer does not depend on the cell, so it is
        remembered.

        Args:
            rows: Positions of order rows that are tight on the whole cell.

        Returns:
            A model, or `None` when there is none.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        if any(known <= rows for known in self._refuted):
            return None
        system = self._system
        equalities = tuple(RatioRow(system.inequalities[k].row, system.inequalities[k].value) for k in sorted(rows))
        found = self._solve(
            replace(
                system,
                equalities=(*system.equalities, *equalities),
                inequalities=tuple(row for k, row in enumerate(system.inequalities) if k not in rows),
            )
        )
        if found is None:
            self._refuted.append(rows)
        return found

    def _recession_ray(self, order: Sequence[OrderRow], size: int) -> tuple[int, ...] | None:
        """Find a direction in which every cofactor grows and no order row does.

        Args:
            order: Order rows over the free cofactors.
            size: Number of free cofactors.

        Returns:
            Positive integers, or `None` when some cofactor is bounded.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        rows = [LogRow(row.row, LOG_ONE, RowRelation.LE) for row in order]
        rows += [LogRow(tuple(-int(i == j) for i in range(size)), -LOG_TWO, RowRelation.LE) for j in range(size)]
        system = LogSystem(size, tuple(rows))
        self._arithmetic.budget.spend(answer_steps(system))
        found = find_point(system, self._arithmetic.budget)
        if isinstance(found, FarkasCertificate):
            return None
        # Only log 2 occurs on the right, so every coordinate is a rational multiple of it.
        ratios = [value.exponents[0][1] for value in found.values]
        scale = math.lcm(*(r.denominator for r in ratios))
        whole = [r.numerator * (scale // r.denominator) for r in ratios]
        divisor = math.gcd(*whole)
        return tuple(r // divisor for r in whole)

    def _shift_along(
        self, cell: Cell, base: Sequence[int], order: Sequence[OrderRow], point: LogPoint, ray: Sequence[int]
    ) -> tuple[int, ...] | None:
        """Round an inner point to integers, far enough along a recession ray (step 7 and Lemma 3.2).

        Args:
            cell: Cell with unbounded cofactors only.
            base: Values of the names when every free `m_j` is 1.
            order: Order rows over the free cofactors.
            point: Point strictly inside every order row.
            ray: Recession direction with positive entries.

        Returns:
            A model, or `None` when every model found breaks a side condition. That is recorded.

        Raises:
            BudgetExceeded: If a value is too long.
        """
        arithmetic = self._arithmetic
        wishes = itertools.chain(
            [[1] * len(ray)],
            (
                [arithmetic.ceil_exp(v + arithmetic.log(k).scale(r)) for v, r in zip(point.values, ray, strict=True)]
                for k in _SMALL_SHIFTS
            ),
        )
        found = self._first_accepted(cell, base, wishes) or self._lemma_witness(cell, base, order, point, ray)
        if isinstance(found, tuple):
            return found
        self._left_open(found)
        return None

    def _lemma_witness(
        self, cell: Cell, base: Sequence[int], order: Sequence[OrderRow], point: LogPoint, ray: Sequence[int]
    ) -> tuple[int, ...] | OpenCondition:
        """Take the witness that Lemma 3.2 proves to satisfy the order rows.

        Args:
            cell: Cell with unbounded cofactors only.
            base: Values of the names when every free `m_j` is 1.
            order: Order rows over the free cofactors.
            point: Point strictly inside every order row.
            ray: Recession direction with positive entries.

        Returns:
            A model, or a side condition that the witness breaks.

        Raises:
            BudgetExceeded: If the numbers of the lemma are too long.
            AssertionError: If the witness fails an order row, which would be a bug.
        """
        moduli = [self._moduli[j] for j in cell.free]
        weight = max((sum(a * m for a, m in zip(row.row, moduli, strict=True) if a > 0) for row in order), default=0)
        # The lemma's numbers are written out below without a limit, so bound them here first.
        shift_bits = 1
        for row in order:
            slack = row.value
            for a, value in zip(row.row, point.values, strict=True):
                slack = shifted(slack, a, value)
            _, den, degree = self._arithmetic.root_ratio(slack)
            shift_bits = max(shift_bits, (weight * degree * (den + 1)).bit_length())
        # Each cofactor is a root of `K**(r * degree) * num / den`, rounded to one of the next `modulus` integers.
        lengths = []
        longest = 0
        for r, value, modulus in zip(ray, point.values, moduli, strict=True):
            num, _, degree = self._arithmetic.root_ratio(value)
            power = shift_bits * r * degree + num.bit_length()
            longest = max(longest, power)
            lengths.append(power // degree + modulus.bit_length() + 2)
        for row in order:
            longest = max(longest, sum(abs(a) * bits for a, bits in zip(row.row, lengths, strict=True)))
        for _ in ray:
            # One root for each cofactor.
            self._arithmetic.check_bits(longest, "the shift of Lemma 3.2")
        witness = compute_rounding_witness(
            [row.row for row in order], [row.value for row in order], point.values, ray, moduli
        )
        found = self._accept(base, dict(zip(cell.free, witness.m_values, strict=True)))
        if found is None:
            raise AssertionError("the witness of Lemma 3.2 fails an order row")
        return found

    def _branch(
        self, cell: Cell, base: Sequence[int], order: Sequence[OrderRow], point: LogPoint
    ) -> tuple[int, ...] | None:
        """Split on the values of the bounded cofactor that has the fewest (steps 5 and 6).

        Args:
            cell: Cell with at least one bounded cofactor.
            base: Values of the names when every free `m_j` is 1.
            order: Order rows over the free cofactors.
            point: Point strictly inside every order row.

        Returns:
            A model, or `None` when the cell is refuted or was recorded as open.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        arithmetic = self._arithmetic
        bounds = integer_bounds(arithmetic, order, [self._moduli[j] for j in cell.free])
        if bounds is None:
            return None
        # The point has positive coordinates, so both roundings give at least 1. The smallest values satisfy every
        # chain of strict rows that has a solution.
        roundings = ([rounded(v) for v in point.values] for rounded in (arithmetic.ceil_exp, arithmetic.floor_exp))
        found = self._first_accepted(cell, base, itertools.chain(roundings, [bounds[0]]))
        if isinstance(found, tuple):
            return found
        chosen, low, high = self._narrowest(order, *bounds)
        generator = cell.free[chosen]
        rest = tuple(j for j in cell.free if j != generator)
        value = next_coprime(low, self._moduli[generator])
        while value <= high and not self._stopped():
            if len(rest) == 1:
                # The last cofactor needs no logarithm, so the value need not be factored.
                arithmetic.budget.spend(_CELL_STEPS)
                self.visited += 1
                exact = replace(cell, free=rest, fixed=(*cell.fixed, (generator, value)))
                found_model = self._line(exact, self._base_values(exact))
            else:
                with arithmetic.nested(2):
                    found_model = self._search(self._fix(cell, generator, rest, value))
            if found_model is not None:
                return found_model
            value = next_coprime(value + 1, self._moduli[generator])
        return None

    def _narrowest(
        self, order: Sequence[OrderRow], lows: Sequence[int], highs: Sequence[int | None]
    ) -> tuple[int, int, int]:
        """Find the bounded cofactor with the fewest values.

        Args:
            order: Order rows over the free cofactors.
            lows: Lower bound of each free cofactor.
            highs: Upper bounds, or `None` where none is known.

        Returns:
            Position of the cofactor, and bounds on its values. The bounds may be a little too wide.

        Raises:
            BudgetExceeded: If a limit is reached.
            AssertionError: If no cofactor is bounded, which would be a bug.
        """
        size = len(lows)
        system = LogSystem(
            size,
            tuple(LogRow(row.row, row.value, RowRelation.LT if row.strict else RowRelation.LE) for row in order),
        )
        units = [tuple(int(i == j) for i in range(size)) for j in range(size)]
        # One program for the top and one for the bottom of each cofactor.
        self._arithmetic.budget.spend(answer_steps(system, 2 * size))
        tops = maximize_many(system, units, self._arithmetic.budget)
        if isinstance(tops, FarkasCertificate):
            raise AssertionError("the cell has an inner point")
        bounded = [j for j, top in enumerate(tops) if isinstance(top, LogOptimum)]
        bottoms = maximize_many(system, [tuple(-a for a in units[j]) for j in bounded], self._arithmetic.budget)
        if isinstance(bottoms, FarkasCertificate) or not bounded:
            raise AssertionError("a cell without a recession ray has a bounded cofactor")
        ranges = []
        for j, bottom in zip(bounded, bottoms, strict=True):
            top = tops[j]
            if not isinstance(top, LogOptimum) or not isinstance(bottom, LogOptimum):
                raise AssertionError("cofactors are at least 1")
            low = max(self._arithmetic.ceil_exp(-bottom.value), lows[j])
            high = self._arithmetic.floor_exp(top.value)
            known = highs[j]
            high = high if known is None else min(high, known)
            ranges.append((high - low, j, low, high))
        _, chosen, low, high = min(ranges)
        return chosen, low, high

    def _fix(self, cell: Cell, generator: int, rest: tuple[int, ...], value: int) -> Cell:
        """Absorb the value of one cofactor into the base.

        Args:
            cell: The cell.
            generator: Generator of the cofactor.
            rest: The other free generators.
            value: Its value, without a common factor with its modulus.

        Returns:
            The smaller cell.

        Raises:
            BudgetExceeded: If the value cannot be factored within the budget.
        """
        log = self._arithmetic.log(value)
        return Cell(
            free=rest,
            order=tuple(
                shifted(left, row[generator], log) for left, row in zip(cell.order, self._order, strict=True)
            ),
            apart=tuple(
                shifted(left, row[generator], log) for left, row in zip(cell.apart, self._apart, strict=True)
            ),
            slack=tuple(
                tuple(
                    left - row[generator] * exponent_of(log, prime)
                    for left, (prime, row) in zip(slack, options, strict=True)
                )
                for slack, options in zip(cell.slack, self._options, strict=True)
            ),
            bases=cell.bases,
            fixed=(*cell.fixed, (generator, value)) if value > 1 else cell.fixed,
        )

    def _line(self, cell: Cell, base: Sequence[int]) -> tuple[int, ...] | None:
        """Solve a cell with a single free cofactor, whose order rows are bounds on it.

        Args:
            cell: Cell with one free cofactor.
            base: Values of the names when it is 1.

        Returns:
            A model, or `None` when the cell is refuted or was recorded as open.

        Raises:
            BudgetExceeded: If a value is too long.
        """
        arithmetic = self._arithmetic
        (generator,) = cell.free
        low = 1
        high: int | None = None
        for row, coeffs in zip(self._system.inequalities, self._order, strict=True):
            num, den, root = arithmetic.root_ratio(row.value)
            if root != 1:
                raise AssertionError("the constants of a system are rational numbers")
            left = den * arithmetic.product([(x, a) for x, a in zip(base, row.row, strict=True) if a > 0])
            right = num * arithmetic.product([(x, -a) for x, a in zip(base, row.row, strict=True) if a < 0])
            # The row says `left * m**degree <= right`, or `<`.
            degree = coeffs[generator]
            if degree >= 0:
                room = (right - row.strict) // left
                if room < 1:
                    return None
                if degree:
                    top = arithmetic.floor_root(room, degree)
                    high = top if high is None else min(high, top)
            else:
                need = left // right + 1 if row.strict else -(-left // right)
                low = max(low, arithmetic.ceil_root(need, -degree))
        if high is not None and high < low:
            return None
        # At m = 1 every exponent is as small as it gets, so a choice that fails there fails everywhere.
        for choice in self._system.choices:
            if not any(divides_at_most(option, base) for option in choice):
                return None
        for ratio, coeffs in zip(self._system.disequalities, self._apart, strict=True):
            if not coeffs[generator] and arithmetic.compare(ratio.row, ratio.value, base) == 0:
                return None
        exponents = self._generators[generator]
        steps = 1 + (len(self._system.disequalities) + len(self._system.choices)) // _CONDITIONS_PER_STEP
        condition: OpenCondition | None = None
        value = next_coprime(low, self._moduli[generator])
        # The two sides of a disequality differ by a constant factor times a power of m. When the exponent is 0, it
        # holds on the whole line, as checked above. Otherwise the power is a different number for every m, so the
        # disequality excludes one value at most. So among these values some value breaks no disequality, and only
        # the choices can leave a cell open.
        for _ in range(_LINE_VALUES + len(self._system.disequalities)):
            if high is not None and value > high:
                return None
            arithmetic.budget.spend(steps)
            # `b * m**g` has at least this many bits, and less than twice as many. So no value that fits is refused.
            power = value.bit_length() - 1
            longest = max(b.bit_length() + g * power for b, g in zip(base, exponents, strict=True))
            arithmetic.check_bits(longest, "a value")
            x = [b * value**g if g else b for b, g in zip(base, exponents, strict=True)]
            broken = self._broken_condition(x)
            if broken is None:
                return tuple(x)
            if broken.kind is SideKind.CHOICE:
                condition = condition or broken
            value = next_coprime(value + 1, self._moduli[generator])
        if condition is None:
            raise AssertionError("more values fail than the disequalities exclude")
        self._left_open(condition)
        return None


def divides_at_most(option: PrimeRow, x: Sequence[int]) -> bool:
    """Check an upper bound on an exponent sum at integer values.

    Args:
        option: The bound.
        x: Positive integers.

    Returns:
        `True` iff the prime divides `prod x_i**row_i` at most `bound` times.
    """
    left = option.bound
    for value, factor in zip(x, option.row, strict=True):
        if factor:
            left -= factor * divide_out(value, option.prime)[1]
            if left < 0:
                return False
    return left >= 0

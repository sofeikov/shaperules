"""Simplification of a system over positive integers before its tiers.

`Reducer` normalizes the rows, substitutes the names that an equality defines, and rounds the bounds of integer
monomials. For example, `x*x <= 5` and `x*x >= 5` become `x <= 2` and `x >= 3`, which contradict each other
without any search. `pieces` splits a system into parts without a common name, and `cases` splits a side condition.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from fractions import Fraction

from experimental.tensor_nia.log_lp import LogRow, RowRelation, log_sign
from experimental.tensor_nia.qf_mdo_ir import LogRational, ceil_root, floor_root
from experimental.tensor_nia.qf_mdo_system import (
    LOG_ONE,
    LOG_TWO,
    Arithmetic,
    OpenCondition,
    OrderRow,
    PositiveSystem,
    PrimeRow,
    RatioRow,
    SideKind,
    exponent_of,
    shifted,
)

# Bounds with longer constants are not rounded: the rounded constant would seldom factor.
_ROUNDED_BITS = 256
# Bounds from which a strict row is not tightened. Smaller ones factor by trial division.
_LARGEST_TIGHTENED = 1_000_000
# Integer entries of a row that take as long as one fraction.
_FRACTION_ENTRIES = 30
# Entries that take as long as one look at a row, or as one change of an entry.
_ROW_READS = 5


def pieces(
    system: PositiveSystem, names: Sequence[int]
) -> Iterator[tuple[tuple[int, ...], PositiveSystem]]:
    """Split a system into parts that share no name.

    Args:
        system: The system.
        names: Names that may still occur in its rows.

    Yields:
        The names of a part and the part over these names only. Names without a row are left out.
    """
    groups: dict[int, set[int]] = {}
    ratios: Iterable[RatioRow | OrderRow] = (*system.equalities, *system.inequalities, *system.disequalities)
    supports = [
        *({i for i, a in enumerate(ratio.row) if a} for ratio in ratios),
        *({i for i, a in enumerate(bound.row) if a} for bound in (*system.lower, *system.upper)),
        *({i for option in choice for i, a in enumerate(option.row) if a} for choice in system.choices),
    ]
    for support in supports:
        merged = set(support)
        for i in support:
            merged |= groups.get(i, set())
        for i in merged:
            groups[i] = merged
    seen: set[int] = set()
    for name in names:
        if name in seen or name not in groups:
            continue
        seen |= groups[name]
        part = tuple(sorted(groups[name]))
        inside = groups[name]

        def cut(row: tuple[int, ...], part: tuple[int, ...] = part) -> tuple[int, ...]:
            """Keep the entries of a row for the names of the part.

            Args:
                row: Row over all names.
                part: Names of the part.

            Returns:
                Row over the part.
            """
            return tuple(row[i] for i in part)

        def ours(row: tuple[int, ...], inside: set[int] = inside) -> bool:
            """Tell whether a row belongs to the part.

            Args:
                row: Row over all names, not 0.
                inside: Names of the part.

            Returns:
                `True` iff its names are in the part.
            """
            return next(i for i, a in enumerate(row) if a) in inside

        yield part, PositiveSystem(
            size=len(part),
            equalities=tuple(replace(r, row=cut(r.row)) for r in system.equalities if ours(r.row)),
            inequalities=tuple(replace(r, row=cut(r.row)) for r in system.inequalities if ours(r.row)),
            lower=tuple(replace(r, row=cut(r.row)) for r in system.lower if ours(r.row)),
            upper=tuple(replace(r, row=cut(r.row)) for r in system.upper if ours(r.row)),
            disequalities=tuple(replace(r, row=cut(r.row)) for r in system.disequalities if ours(r.row)),
            choices=tuple(
                tuple(replace(option, row=cut(option.row)) for option in choice)
                for choice in system.choices
                if ours(choice[0].row)
            ),
        )


def cases(system: PositiveSystem, condition: OpenCondition) -> Iterator[PositiveSystem]:
    """Split a side condition into cases that together have the same solutions.

    Args:
        system: System with the condition.
        condition: Condition to split.

    Yields:
        The system with `<` and with `>` instead of the disequality, or with one of the primes of the
        non-divisibility.
    """
    if condition.kind is SideKind.DISEQUALITY:
        chosen = system.disequalities[condition.index]
        rest = tuple(row for s, row in enumerate(system.disequalities) if s != condition.index)
        below = OrderRow(chosen.row, chosen.value, strict=True)
        above = OrderRow(tuple(-a for a in chosen.row), -chosen.value, strict=True)
        for order in (below, above):
            yield replace(system, disequalities=rest, inequalities=(*system.inequalities, order))
        return
    others = tuple(choice for s, choice in enumerate(system.choices) if s != condition.index)
    for option in system.choices[condition.index]:
        yield replace(system, choices=others, upper=(*system.upper, option))


def implied_rows(
    arithmetic: Arithmetic, system: PositiveSystem, high: Sequence[int | None] = ()
) -> list[LogRow]:
    """Find order rows that follow for integers but not for real numbers, so that a linear program can use them.

    All names are integers of at least 1, as in every `PositiveSystem`. There are two kinds of rows.

    1. *Divisibility.* Let `lower` have the rows `L.v_p(x) >= b_p` with the same `L >= 0` for some primes `p`, and let
       `t = prod x_i**L_i`. Then `p**b_p` divides the positive integer `t` for each of these primes, so their product
       does, and `t >= prod_p p**b_p`. With `g = gcd(L)` the integer `(L/g).v_p(x)` is at least `ceil(b_p / g)`, so the
       same holds for `L / g` with these bounds. For example, `12 | x*y` gives `x*y >= 12`.
    2. *Strict order.* Let `prod x_i**row_i < num / den`, with positive integers `num` and `den`. They exist because
       the constant of an `OrderRow` has integer exponents. With `row = P - N`, `P >= 0` and `N >= 0`, this says
       `l < r` for the positive integers `l = den * prod x_i**P_i` and `r = num * prod x_i**N_i`. So `l <= r - 1`. If
       also `r <= U`, then `l / r <= 1 - 1/r <= (U - 1) / U`, which is the row `U*l <= (U - 1)*r`. The bound `U` comes
       from a single other row `prod x_i**(N_i / g) <= c` or `< c`, with `g = gcd(N)`, as `U = floor(num * c**g)`, or
       else from upper bounds of the names. For example, `a < b` and `b <= 50` give `50*a <= 49*b`.

    Rows of the second kind are left out when `U` is a million or more. They would hardly be stronger than the strict
    row, and `U` might be hard to factor. They are left out for `U < 2` too, where `1 <= l < r <= U` is
    contradictory already over the real numbers.

    Args:
        arithmetic: Arithmetic of the solve.
        system: The system.
        high: For each name, an upper bound that holds in every solution, or `None`. Empty for no bounds.

    Returns:
        Rows that hold with `<=` for every solution of the system.

    Raises:
        BudgetExceeded: If a limit is reached.
    """
    products: dict[tuple[int, ...], dict[int, int]] = {}
    for bound in system.lower:
        divisor = math.gcd(*bound.row)
        if divisor and bound.bound > 0:
            exponents = products.setdefault(tuple(a // divisor for a in bound.row), {})
            exponents[bound.prime] = max(exponents.get(bound.prime, 0), -(-bound.bound // divisor))
    rows = [
        LogRow(tuple(-a for a in row), LogRational.from_prime_powers({p: -e for p, e in needs.items()}), RowRelation.LE)
        for row, needs in products.items()
    ]
    tops = {order.row: order.value for order in system.inequalities if min(order.row) >= 0}
    for order in system.inequalities:
        negative = tuple(max(0, -a) for a in order.row)
        divisor = math.gcd(*negative)
        if not order.strict or not divisor or max(order.row) <= 0:
            continue
        top = tops.get(tuple(a // divisor for a in negative))
        if top is None:
            known = [
                (value, a // divisor)
                for value, a in zip(high, negative, strict=False)
                if a and value is not None and value < _LARGEST_TIGHTENED
            ]
            if len(known) < sum(map(bool, negative)):
                continue
            top = sum((arithmetic.log(value).scale(a) for value, a in known), LOG_ONE)
        numerator = LogRational(tuple((p, e) for p, e in order.value.exponents if e > 0))
        largest = top.scale(divisor) + numerator
        if sum(abs(e.numerator) * p.bit_length() for p, e in largest.exponents) > _ROUNDED_BITS:
            continue
        num, den, _ = largest.as_root_ratio()
        limit = num // den
        if 2 <= limit < _LARGEST_TIGHTENED:
            tightened = order.value + arithmetic.log(limit - 1) - arithmetic.log(limit)
            rows.append(LogRow(order.row, tightened, RowRelation.LE))
    return rows


class Reducer:
    """Simplifies a system without changing its solutions, up to names that the others determine."""

    def __init__(self, arithmetic: Arithmetic, system: PositiveSystem) -> None:
        """Copy a system.

        Args:
            arithmetic: Arithmetic of the solve.
            system: System to simplify.
        """
        self._arithmetic = arithmetic
        self._size = system.size
        self._equalities = list(system.equalities)
        self._inequalities = list(system.inequalities)
        self._lower = list(system.lower)
        self._upper = list(system.upper)
        self._disequalities = list(system.disequalities)
        self._choices = list(system.choices)
        # `(name, constant, exponents)`: the name is the constant times the power product of the others.
        self._definitions: list[tuple[int, LogRational, tuple[int, ...]]] = []
        # `(pivot, exponents, value)` of each independent equality, with 1 at the pivot and without zeros.
        self._echelon: list[tuple[int, dict[int, Fraction], LogRational]] = []

    def reduced(self) -> PositiveSystem:
        """Return the simplified system over the same numbering of the names.

        Returns:
            The system. The names with a definition no longer occur in it.
        """
        return PositiveSystem(
            size=self._size,
            equalities=tuple(self._equalities),
            inequalities=tuple(self._inequalities),
            lower=tuple(self._lower),
            upper=tuple(self._upper),
            disequalities=tuple(self._disequalities),
            choices=tuple(self._choices),
        )

    def kept(self) -> tuple[int, ...]:
        """List the names that have no definition.

        Returns:
            Their positions, increasing.
        """
        defined = {name for name, _, _ in self._definitions}
        return tuple(i for i in range(self._size) if i not in defined)

    def restore(self, values: Sequence[int]) -> tuple[int, ...]:
        """Compute the names with a definition.

        Args:
            values: One positive integer per name; those of the defined names are ignored.

        Returns:
            Values of all names.

        Raises:
            BudgetExceeded: If a value is too long.
        """
        x = list(values)
        # A definition may use only names that were still there, so the last one comes first.
        for name, constant, exponents in reversed(self._definitions):
            factors = [(p, e.numerator) for p, e in constant.exponents]
            factors += [(x[i], e) for i, e in enumerate(exponents) if e]
            x[name] = self._arithmetic.product(factors)
        return tuple(x)

    def run(self) -> bool:
        """Simplify until nothing changes.

        Returns:
            `False` when the system has no solution.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        while True:
            if not self._reduce_equalities():
                return False
            if self._substitute_definitions():
                continue
            equalities = len(self._equalities)
            if not self._reduce_inequalities():
                return False
            if len(self._equalities) == equalities:
                break
        return self._reduce_bounds() and self._reduce_side_conditions()

    def _reduce_equalities(self) -> bool:
        """Drop trivial equalities and take roots.

        Returns:
            `False` when an equality has no solution on its own.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        self._arithmetic.spend_entries(len(self._equalities) * self._size)
        reduced: dict[tuple[int, ...], LogRational] = {}
        for eq in self._equalities:
            row, value = eq.row, eq.value
            if not any(row):
                if value.exponents:
                    return False
                continue
            divisor = math.gcd(*row)
            if any(e.numerator % divisor for _, e in value.exponents):
                # The value would have to be a perfect power of a rational number.
                return False
            if next(a for a in row if a) < 0:
                divisor = -divisor
            if divisor != 1:
                row = tuple(a // divisor for a in row)
                value = value.scale(Fraction(1, divisor))
            if min(row) >= 0:
                if any(e < 0 for _, e in value.exponents):
                    return False
                if not value.exponents:
                    # A product of positive integers is 1 only when each of them is.
                    for i in (i for i, a in enumerate(row) if a):
                        self._arithmetic.spend_entries(self._size)
                        unit = tuple(int(k == i) for k in range(self._size))
                        if reduced.setdefault(unit, LOG_ONE).exponents:
                            return False
                    continue
            if reduced.setdefault(row, value) != value:
                return False
        self._equalities = [RatioRow(row, value) for row, value in reduced.items()]
        return True

    def _substitute_definitions(self) -> bool:
        """Eliminate every name that an equality defines as a product of others with an integer constant.

        Such a name is a positive integer whenever the others are, so nothing is lost. The exponent of the name is 1 or
        -1, so there is no root to take, and the changed rows need not be normalized between two names.

        Returns:
            `True` when a name was eliminated.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        known = len(self._definitions)
        position = 0
        while position < len(self._equalities):
            self._arithmetic.spend_entries(self._size)
            definition = self._definition(self._equalities[position])
            if definition is None:
                position += 1
                continue
            del self._equalities[position]
            self._definitions.append(definition)
            self._substitute(*definition)
        return len(self._definitions) > known

    def _definition(self, eq: RatioRow) -> tuple[int, LogRational, tuple[int, ...]] | None:
        """Read an equality as the definition of a name.

        Args:
            eq: The equality.

        Returns:
            The name, its constant factor and the exponents of the others, or `None` when the equality is none.
        """
        for sign in (1, -1):
            owners = [i for i, a in enumerate(eq.row) if sign * a > 0]
            if len(owners) != 1 or sign * eq.row[owners[0]] != 1:
                continue
            constant = eq.value.scale(sign)
            if all(e > 0 for _, e in constant.exponents):
                return owners[0], constant, tuple(0 if i == owners[0] else -sign * a for i, a in enumerate(eq.row))
        return None

    def _substitute(self, name: int, constant: LogRational, exponents: tuple[int, ...]) -> None:
        """Replace a name in every row.

        Args:
            name: Name to replace.
            constant: Logarithm of its constant factor.
            exponents: Exponents of the other names in it.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        # The name does not occur in its own definition.
        others = [(i, a) for i, a in enumerate(exponents) if a]
        rows = len(self._equalities) + len(self._disequalities) + len(self._inequalities)
        self._arithmetic.spend_entries(_ROW_READS * (rows + len(self._lower) + len(self._upper) + len(self._choices)))

        def new_row(row: tuple[int, ...]) -> tuple[int, ...]:
            """Substitute in the exponents of a row.

            Args:
                row: Row with a non-zero entry for the name.

            Returns:
                Row without the name.
            """
            self._arithmetic.spend_entries(_ROW_READS * (1 + len(others)) + self._size // 8)
            changed = list(row)
            factor, changed[name] = row[name], 0
            for i, a in others:
                changed[i] += factor * a
            return tuple(changed)

        def ratio(row: RatioRow) -> RatioRow:
            """Substitute in a ratio row.

            Args:
                row: The row.

            Returns:
                The new row.
            """
            return RatioRow(new_row(row.row), shifted(row.value, row.row[name], constant)) if row.row[name] else row

        def bound(row: PrimeRow) -> PrimeRow:
            """Substitute in an exponent bound.

            Args:
                row: The row.

            Returns:
                The new row.
            """
            factor = row.row[name]
            if not factor:
                return row
            return PrimeRow(row.prime, new_row(row.row), row.bound - factor * exponent_of(constant, row.prime))

        self._equalities = [ratio(row) for row in self._equalities]
        self._disequalities = [ratio(row) for row in self._disequalities]
        self._inequalities = [
            OrderRow(new_row(row.row), shifted(row.value, row.row[name], constant), row.strict)
            if row.row[name]
            else row
            for row in self._inequalities
        ]
        self._lower = [bound(row) for row in self._lower]
        self._upper = [bound(row) for row in self._upper]
        self._choices = [tuple(bound(option) for option in choice) for choice in self._choices]

    def _rounded(self, row: tuple[int, ...], value: LogRational, strict: bool) -> tuple[LogRational, bool] | None:
        """Round the bound of an integer monomial to the next integer it can reach.

        `x*x < 7` becomes `x <= 2`, and `x*y > 3` becomes `x*y >= 4`. This is what makes a linear program over
        the reals see that no integer lies strictly between 3 and 4.

        Args:
            row: Exponents of one sign, with greatest common divisor `g`.
            value: Logarithm of the bound.
            strict: Whether the bound is strict.

        Returns:
            Bound for the row divided by `g` and `False`, for a bound that is not strict. `None` when the new
            constant is too long or does not factor quickly.
        """
        if sum(abs(e.numerator) * p.bit_length() for p, e in value.exponents) > _ROUNDED_BITS:
            return None
        degree = math.gcd(*row)
        sign = 1 if max(row) > 0 else -1
        num, den, _ = value.scale(sign).as_root_ratio()
        if sign > 0:
            bound = floor_root((num - strict) // den, degree)
        else:
            bound = ceil_root(num // den + 1 if strict else -(-num // den), degree)
        if bound == 0:
            # The monomial would have to be less than 1. Any negative logarithm says so.
            return -LOG_TWO, False
        rounded = self._arithmetic.quick_log(bound)
        return None if rounded is None else (rounded.scale(sign), False)

    def _reduce_inequalities(self) -> bool:
        """Round, merge and drop order rows, and turn equal opposite bounds into equalities.

        Returns:
            `False` when two bounds contradict each other, or one has no solution on its own.

        Raises:
            BudgetExceeded: If a limit is reached.
        """
        self._arithmetic.spend_entries(len(self._inequalities) * self._size)
        best: dict[tuple[int, ...], tuple[LogRational, bool]] = {}
        for order in self._inequalities:
            row, value, strict = order.row, order.value, order.strict
            divisor = math.gcd(*row)
            if divisor and (min(row) >= 0 or max(row) <= 0):
                rounded = self._rounded(row, value, strict)
                if rounded is not None:
                    row = tuple(a // divisor for a in row)
                    value, strict = rounded
                    divisor = 1
            if divisor > 1 and all(e.numerator % divisor == 0 for _, e in value.exponents):
                row = tuple(a // divisor for a in row)
                value = value.scale(Fraction(1, divisor))
            if max(row) <= 0:
                # The left side is at most 1, and exactly 1 at the smallest names.
                sign = log_sign(value)
                if sign > 0 or (sign == 0 and not strict):
                    continue
                if not any(row):
                    return False
            old = best.get(row)
            if old is not None:
                sign = log_sign(value - old[0])
                if sign > 0 or (sign == 0 and (old[1] or not strict)):
                    continue
            best[row] = (value, strict)
        self._inequalities = []
        for row, (value, strict) in best.items():
            opposite = tuple(-a for a in row)
            if opposite in best:
                other, other_strict = best[opposite]
                sign = log_sign(value + other)
                if sign < 0 or (sign == 0 and (strict or other_strict)):
                    return False
                if sign == 0:
                    if row > opposite:
                        self._equalities.append(RatioRow(row, value))
                    continue
            if min(row) >= 0:
                sign = log_sign(value)
                if sign < 0 or (sign == 0 and strict):
                    return False
                if sign == 0:
                    self._equalities.append(RatioRow(row, value))
                    continue
            self._inequalities.append(OrderRow(row, value, strict))
        return True

    def _reduce_bounds(self) -> bool:
        """Drop exponent bounds that always hold.

        Returns:
            `False` when one never holds.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        self._arithmetic.spend_entries((len(self._lower) + len(self._upper) + len(self._choices)) * self._size)
        lower: dict[tuple[int, tuple[int, ...]], int] = {}
        for bound in self._lower:
            if bound.bound <= 0:
                continue
            if not any(bound.row):
                return False
            key = (bound.prime, bound.row)
            lower[key] = max(lower.get(key, 0), bound.bound)
        choices = []
        for choice in self._choices:
            options = [option for option in choice if option.bound >= 0]
            if any(not any(option.row) for option in options):
                continue
            if not options:
                return False
            if len(options) == 1:
                self._upper.append(options[0])
            else:
                choices.append(tuple(options))
        upper: dict[tuple[int, tuple[int, ...]], int] = {}
        for bound in self._upper:
            if bound.bound < 0:
                return False
            if any(bound.row):
                key = (bound.prime, bound.row)
                upper[key] = min(upper.get(key, bound.bound), bound.bound)
        self._lower = [PrimeRow(p, row, b) for (p, row), b in lower.items()]
        self._upper = [PrimeRow(p, row, b) for (p, row), b in upper.items()]
        self._choices = choices
        return True

    def _eliminated(self, ratio: RatioRow) -> tuple[dict[int, Fraction], LogRational]:
        """Subtract multiples of the rows of the echelon form from a row, until no pivot is left in it.

        Args:
            ratio: Power product and constant.

        Returns:
            The exponents that are left, without zeros, and what is left of the constant.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        row = {i: Fraction(a) for i, a in enumerate(ratio.row) if a}
        left = ratio.value
        for pivot, unit, value in self._echelon:
            factor = row.get(pivot)
            if factor:
                self._arithmetic.spend_entries(_FRACTION_ENTRIES * len(unit))
                for i, b in unit.items():
                    row[i] = row.get(i, Fraction(0)) - factor * b
                left = left - value.scale(factor)
        return {i: a for i, a in row.items() if a}, left

    def _eliminate(self) -> None:
        """Bring the equalities into the echelon form that `_eliminated` uses.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        self._echelon = []
        for eq in self._equalities:
            row, left = self._eliminated(eq)
            if row:
                pivot = min(row)
                scale = 1 / row[pivot]
                self._echelon.append((pivot, {i: a * scale for i, a in row.items()}, left.scale(scale)))

    def _reduce_side_conditions(self) -> bool:
        """Drop disequalities that always hold.

        Returns:
            `False` when one never holds.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        self._arithmetic.spend_entries(len(self._disequalities) * self._size)
        kept: dict[RatioRow, None] = {}
        if self._disequalities:
            self._eliminate()
        for ratio in self._disequalities:
            open_names, left = self._eliminated(ratio)
            if not open_names:
                # The equalities fix the power product.
                if not left.exponents:
                    return False
                continue
            row, value = ratio.row, ratio.value
            divisor = math.gcd(*row)
            if any(e.numerator % divisor for _, e in value.exponents):
                continue
            if next(a for a in row if a) < 0:
                divisor = -divisor
            row = tuple(a // divisor for a in row)
            value = value.scale(Fraction(1, divisor))
            if min(row) >= 0 and any(e < 0 for _, e in value.exponents):
                continue
            kept[RatioRow(row, value)] = None
        self._disequalities = list(kept)
        return True

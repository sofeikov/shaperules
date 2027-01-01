"""Exact linear programs over the ordered vector space `Lambda_Q`, and the shared step budget.

The unknowns are `u_j = log x_j >= 0`, the coefficients are rational and every right-hand side is a
`LogRational`, a rational combination of logarithms of primes. A row may be `<=`, `<` or `==`. This
is the linear programming that Tiers 1 and 3 of `experimental/tensor_nia/qf-mdo-spec.md` need:

- `find_point`: a point that satisfies every row (strict rows strictly), or a Farkas certificate.
- `maximize`, `maximize_many`: the supremum of an objective over the closure, a recession ray along
  which the objective grows without bound, or a Farkas certificate.
- `log_sign`: the exact sign of a `LogRational`, fast even where an exponent has many digits.

For example, `x_0 * x_1 <= 6`, `x_0 >= 2` and `x_1 > 3` contradict each other. As rows they are
`u_0 + u_1 <= log 6`, `-u_0 <= -log 2` and `-u_1 < -log 3`. The certificate is `(1, 1, 1)`: the rows
times these multipliers add up to `0 < log 6 - log 2 - log 3 = 0`.

The method is the simplex algorithm on a dictionary of integers. Every row holds one column per
prime of the right-hand sides, so a pivot is integer arithmetic only, and a logarithm is read only
where a sign is asked. A strict row `a.u < b` becomes `a.u <= b - eps` for an infinitesimal
`eps > 0`, which is one more column that is compared last. Bland's rule picks every pivot, so both
phases terminate. No floating point is used anywhere.

The answers do not rest on the simplex code: `check_point`, `check_farkas`, `check_ray` and
`check_optimum` verify each one from the definition before it is returned.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from functools import lru_cache

from experimental.tensor_nia.qf_mdo_ir import LogRational


class BudgetExceeded(Exception):
    """A deterministic step limit was reached, so the computation has no answer.

    Attributes:
        what: Name of the counter that ran out.
    """

    def __init__(self, what: str) -> None:
        """Record which counter ran out.

        Args:
            what: Name of the counter that ran out.
        """
        super().__init__(what)
        self.what = what


class StepBudget:
    """One mutable counter of deterministic steps, shared by every stage of a solve.

    Attributes:
        limit: Largest number of steps that may be spent.
        spent: Number of steps spent so far.
    """

    def __init__(self, limit: int) -> None:
        """Start a budget with no step spent.

        Args:
            limit: Largest number of steps that may be spent (`limit >= 0`).

        Raises:
            ValueError: If `limit` is negative.
        """
        if limit < 0:
            raise ValueError(f"StepBudget limit must be >= 0, got {limit}")
        self.limit = limit
        self.spent = 0

    def spend(self, n: int = 1) -> None:
        """Count `n` steps.

        Args:
            n: Number of steps to count (`n >= 0`).

        Raises:
            ValueError: If `n` is negative.
            BudgetExceeded: If more than `limit` steps have been spent in total.
        """
        if n < 0:
            raise ValueError(f"StepBudget.spend requires n >= 0, got {n}")
        self.spent += n
        if self.spent > self.limit:
            raise BudgetExceeded(f"step budget of {self.limit} exceeded")


# Extra fixed-point bits carried while a logarithm is summed. The bounds are valid without them. They
# absorb the rounding of the terms, so that the two bounds end up a few units apart.
_GUARD_BITS = 16
# Precision of the first try of a sign test. It settles nearly every sign of a real query.
_FIRST_PRECISION = 64
# Short entries of a dictionary that a pivot changes for one step. The work of a pivot grows with the dictionary and
# with the length of its entries, which are about as long as its denominator.
_PIVOT_ENTRIES = 250


class RowRelation(StrEnum):
    """Relation between the two sides of a `LogRow`."""

    LE = "<="
    LT = "<"
    EQ = "=="


@dataclass(frozen=True)
class LogRow:
    """One linear constraint `sum_j coeffs[j] * u_j (<= | < | ==) rhs` over `Lambda_Q`.

    Attributes:
        coeffs: One exact rational coefficient per variable.
        rhs: Right-hand side, a rational combination of logarithms of primes.
        relation: Relation between the two sides.
    """

    coeffs: tuple[Fraction | int, ...]
    rhs: LogRational
    relation: RowRelation

    def __post_init__(self) -> None:
        """Refuse coefficients that are not exact.

        Raises:
            TypeError: If a coefficient is neither an `int` nor a `Fraction`.
        """
        _require_exact(self.coeffs)


@dataclass(frozen=True)
class LogSystem:
    """A conjunction of `LogRow`s over the variables `u_0, ..., u_{num_vars - 1}`, each `>= 0`.

    Attributes:
        num_vars: Number of variables. Their lower bounds `u_j >= 0` are implicit.
        rows: The constraints.
    """

    num_vars: int
    rows: tuple[LogRow, ...]

    def __post_init__(self) -> None:
        """Validate that every row has one coefficient per variable.

        Raises:
            ValueError: If `num_vars` is negative or a row has another length.
        """
        if self.num_vars < 0:
            raise ValueError(f"LogSystem num_vars must be >= 0, got {self.num_vars}")
        for k, row in enumerate(self.rows):
            if len(row.coeffs) != self.num_vars:
                raise ValueError(f"Row {k} has {len(row.coeffs)} coefficients, expected {self.num_vars}")


@dataclass(frozen=True)
class LogPoint:
    """A point of `Lambda_Q^n`.

    Attributes:
        values: One exact value per variable.
    """

    values: tuple[LogRational, ...]


@dataclass(frozen=True)
class FarkasCertificate:
    """Multipliers that prove a `LogSystem` has no solution.

    With `y` the multipliers, `y.A >= 0` in every coordinate, so `y.A.u >= 0` for every `u >= 0`.
    The rows give `y.A.u <= y.b`. The system is contradictory because `y.b < 0`, or because
    `y.b = 0` and a strict row has a positive multiplier.

    Attributes:
        row_multipliers: One multiplier per row, `>= 0` on `LE` and `LT` rows and free on `EQ` rows.
    """

    row_multipliers: tuple[Fraction, ...]


@dataclass(frozen=True)
class LogOptimum:
    """The finite supremum of an objective over the closure of a non-empty `LogSystem`.

    The closure turns every strict row into a non-strict one, so `point` may touch a strict row and
    the supremum need not be attained by a solution of the system.

    Attributes:
        value: The supremum.
        point: A point of the closure at which the objective has this value.
        row_multipliers: Dual solution `y` that proves no point does better: `y >= 0` on `LE` and
            `LT` rows, `y.A >= objective` in every coordinate, and `y.b == value`.
    """

    value: LogRational
    point: LogPoint
    row_multipliers: tuple[Fraction, ...]


@dataclass(frozen=True)
class LogRay:
    """Proof that an objective is unbounded above on a non-empty `LogSystem`.

    Attributes:
        direction: Primitive integer vector `r >= 0` with `objective.r > 0`, `a.r <= 0` for every
            `LE` and `LT` row and `a.r == 0` for every `EQ` row.
        point: A solution of the system. Every `point + t * direction` with `t >= 0` is one too.
    """

    direction: tuple[int, ...]
    point: LogPoint


def _require_exact(coeffs: Iterable[object]) -> None:
    """Refuse numbers that are not exact, such as a `float`.

    Args:
        coeffs: Numbers to check.

    Raises:
        TypeError: If a number is neither an `int` nor a `Fraction`.
    """
    for c in coeffs:
        if not isinstance(c, (int, Fraction)):
            raise TypeError(f"Expected an int or a Fraction, got {type(c).__name__}")


def _atanh_bounds(num: int, den: int, bits: int) -> tuple[int, int]:
    """Bound `2**bits * atanh(num / den)` from both sides by integers.

    Sums `atanh(z) = z + z**3/3 + z**5/5 + ...`. All terms are non-negative, so rounding each step
    down bounds the sum from below, and rounding each step up bounds it from above.

    Args:
        num: Numerator, `0 <= num`.
        den: Denominator, `3 * num <= den`.
        bits: Number of fractional bits.

    Returns:
        Integers `(lo, hi)` with `lo <= 2**bits * atanh(num / den) <= hi`.
    """
    if num == 0:
        return (0, 0)
    z = (num << bits) // den
    square = (z * z) >> bits
    lo = 0
    odd = 1
    while z:
        lo += z // odd
        z = (z * square) >> bits
        odd += 2

    z = -((-num << bits) // den)
    square = -((-z * z) >> bits)
    hi = 0
    odd = 1
    # Rounding up never reaches 0. Once a power is at most one unit, all later terms together are at
    # most 1 / (1 - z**2) < 2 units.
    while z > 1:
        hi += -(-z // odd)
        z = -((-z * square) >> bits)
        odd += 2
    return (lo, hi + 2)


@lru_cache(maxsize=4096)
def _log_bounds(n: int, bits: int) -> tuple[int, int]:
    """Bound `2**bits * log(n)` from both sides by integers.

    Writes `n = 2**k * m` with `1 <= m < 2`, so `log n = k * log 2 + 2 * atanh((m - 1) / (m + 1))`,
    where the argument is in `[0, 1/3)`.

    Args:
        n: Integer `>= 2`.
        bits: Number of fractional bits.

    Returns:
        Integers `(lo, hi)` with `lo <= 2**bits * log(n) <= hi`.
    """
    work = bits + _GUARD_BITS
    k = n.bit_length() - 1
    power = 1 << k
    lo2, hi2 = _atanh_bounds(1, 3, work)
    lo, hi = _atanh_bounds(n - power, n + power, work)
    return ((2 * (k * lo2 + lo)) >> _GUARD_BITS, -((-2 * (k * hi2 + hi)) >> _GUARD_BITS))


def _combination_sign(primes: Sequence[int], exponents: Sequence[int]) -> int:
    """Compute the exact sign of `sum_i exponents[i] * log(primes[i])`.

    Logarithms of distinct primes are linearly independent over the rationals, so the sum is zero
    only when every exponent is. Otherwise it is a non-zero real number, and enclosing it in ever
    smaller intervals finds its sign after finitely many rounds. The cost depends on the number of
    digits of the exponents, not on their size: the powers `p**e` are never built.

    Args:
        primes: Distinct primes.
        exponents: One integer per prime.

    Returns:
        `-1`, `0` or `+1`.
    """
    terms = [(p, e) for p, e in zip(primes, exponents, strict=True) if e]
    if not terms:
        return 0
    if all(e > 0 for _, e in terms):
        return 1
    if all(e < 0 for _, e in terms):
        return -1
    bits = _FIRST_PRECISION
    while True:
        lo = 0
        hi = 0
        for p, e in terms:
            below, above = _log_bounds(p, bits)
            if e > 0:
                lo += e * below
                hi += e * above
            else:
                lo += e * above
                hi += e * below
        if lo > 0:
            return 1
        if hi < 0:
            return -1
        bits *= 2


def _exponents_sign(exponents: Mapping[int, Fraction]) -> int:
    """Compute the exact sign of `sum_p exponents[p] * log(p)`.

    Args:
        exponents: Rational coefficient of each prime. Zeros are allowed.

    Returns:
        `-1`, `0` or `+1`.
    """
    denom = math.lcm(*(e.denominator for e in exponents.values()))
    return _combination_sign(
        list(exponents), [e.numerator * (denom // e.denominator) for e in exponents.values()]
    )


def log_sign(value: LogRational) -> int:
    """Compute the exact sign of a `LogRational` without building any power of a prime.

    Agrees with `LogRational.sign`, whose cost grows with the exponents themselves: for
    `10**15 * log 2 - 6 * 10**14 * log 3` that method compares numbers of `10**15` bits.

    Args:
        value: Element of `Lambda_Q`.

    Returns:
        `-1`, `0` or `+1`.
    """
    return _exponents_sign(value.as_dict())


def _dot(coeffs: Sequence[Fraction | int], values: Sequence[LogRational]) -> dict[int, Fraction]:
    """Compute `sum_i coeffs[i] * values[i]` as a map from primes to coefficients.

    Works on the map because each `LogRational` operation would test its primes again.

    Args:
        coeffs: Exact rational coefficients.
        values: One element of `Lambda_Q` per coefficient.

    Returns:
        Coefficient of each prime, zeros included.
    """
    total: dict[int, Fraction] = {}
    for c, value in zip(coeffs, values, strict=True):
        if c:
            for p, e in value.exponents:
                total[p] = total.get(p, Fraction(0)) + c * e
    return total


def _minus(left: Mapping[int, Fraction], right: LogRational) -> dict[int, Fraction]:
    """Subtract a `LogRational` from a map of prime coefficients.

    Args:
        left: Rational coefficient of each prime.
        right: Element of `Lambda_Q` to subtract.

    Returns:
        Coefficient of each prime in the difference, zeros included.
    """
    total = dict(left)
    for p, e in right.exponents:
        total[p] = total.get(p, Fraction(0)) - e
    return total


def _satisfies(system: LogSystem, point: LogPoint, closed: bool) -> bool:
    """Test whether a point is `>= 0` and satisfies every row.

    Args:
        system: Constraints.
        point: Candidate point.
        closed: Whether a strict row may hold with equality.

    Returns:
        `True` iff the point has the right length and satisfies the lower bounds and every row.
    """
    if len(point.values) != system.num_vars:
        return False
    if any(log_sign(v) < 0 for v in point.values):
        return False
    for row in system.rows:
        sign = _exponents_sign(_minus(_dot(row.coeffs, point.values), row.rhs))
        if row.relation is RowRelation.EQ:
            holds = sign == 0
        elif row.relation is RowRelation.LT and not closed:
            holds = sign < 0
        else:
            holds = sign <= 0
        if not holds:
            return False
    return True


def check_point(system: LogSystem, point: LogPoint) -> bool:
    """Test exactly whether a point is a solution, strict rows and `u_j >= 0` included.

    Args:
        system: Constraints.
        point: Candidate solution.

    Returns:
        `True` iff the point satisfies the system.
    """
    return _satisfies(system, point, closed=False)


def _combine_rows(
    system: LogSystem, multipliers: Sequence[Fraction]
) -> tuple[list[Fraction], dict[int, Fraction]] | None:
    """Add up the rows of a system with the given multipliers.

    Args:
        system: Constraints.
        multipliers: One multiplier per row.

    Returns:
        The coefficients `y.A` and the right-hand side `y.b` as a map of primes, or `None` when the
        multipliers do not give a valid consequence: another length than the rows, or a negative
        multiplier on an `LE` or `LT` row.
    """
    if len(multipliers) != len(system.rows):
        return None
    if any(y < 0 and row.relation is not RowRelation.EQ for y, row in zip(multipliers, system.rows, strict=True)):
        return None
    coeffs = [Fraction(0)] * system.num_vars
    for y, row in zip(multipliers, system.rows, strict=True):
        if y:
            for j, a in enumerate(row.coeffs):
                if a:
                    coeffs[j] += y * a
    return (coeffs, _dot(multipliers, [row.rhs for row in system.rows]))


def check_farkas(system: LogSystem, certificate: FarkasCertificate) -> bool:
    """Test exactly whether a certificate proves that a system has no solution.

    Uses only the definition in `FarkasCertificate`, and none of the simplex code.

    Args:
        system: Constraints said to be contradictory.
        certificate: Multipliers of the rows.

    Returns:
        `True` iff the multipliers prove the contradiction.
    """
    combined = _combine_rows(system, certificate.row_multipliers)
    if combined is None:
        return False
    coeffs, rhs = combined
    if any(c < 0 for c in coeffs):
        return False
    sign = _exponents_sign(rhs)
    if sign:
        return sign < 0
    return any(
        y > 0 and row.relation is RowRelation.LT
        for y, row in zip(certificate.row_multipliers, system.rows, strict=True)
    )


def check_ray(system: LogSystem, objective: Sequence[Fraction | int], ray: LogRay) -> bool:
    """Test exactly whether a ray proves that an objective is unbounded above on a system.

    Args:
        system: Constraints.
        objective: One rational coefficient per variable.
        ray: Direction and starting point.

    Returns:
        `True` iff the starting point is a solution, the direction keeps every row satisfied, and
        the objective grows along it.
    """
    direction = ray.direction
    if len(direction) != system.num_vars or len(objective) != system.num_vars:
        return False
    if any(r < 0 for r in direction) or not check_point(system, ray.point):
        return False
    for row in system.rows:
        slope = sum(a * r for a, r in zip(row.coeffs, direction, strict=True))
        if slope > 0 or (slope < 0 and row.relation is RowRelation.EQ):
            return False
    return sum(c * r for c, r in zip(objective, direction, strict=True)) > 0


def check_optimum(system: LogSystem, objective: Sequence[Fraction | int], optimum: LogOptimum) -> bool:
    """Test exactly whether a value is the maximum of an objective over the closure of a system.

    The point shows that the value is reached and the multipliers show that it is not exceeded. That
    the system itself has a solution is not part of the test.

    Args:
        system: Constraints.
        objective: One rational coefficient per variable.
        optimum: Value, point and dual multipliers.

    Returns:
        `True` iff the point and the multipliers prove the value.
    """
    if len(objective) != system.num_vars or not _satisfies(system, optimum.point, closed=True):
        return False
    if any(_minus(_dot(objective, optimum.point.values), optimum.value).values()):
        return False
    combined = _combine_rows(system, optimum.row_multipliers)
    if combined is None:
        return False
    coeffs, rhs = combined
    if any(a < c for a, c in zip(coeffs, objective, strict=True)):
        return False
    return not any(_minus(rhs, optimum.value).values())


def _primitive(values: Sequence[int]) -> list[int]:
    """Divide integers by their greatest common divisor.

    Args:
        values: Integers.

    Returns:
        The integers divided by their positive greatest common divisor, unchanged if all are zero.
    """
    divisor = math.gcd(*values) or 1
    return [v // divisor for v in values]


class _Dictionary:
    """Integer simplex dictionary of a `LogSystem`.

    Variables are numbered: `u_j` is `j` and the slack of row `k` is `num_vars + k`. Each line `i`
    states, with one common denominator `denom > 0` for the whole dictionary,

        denom * x[basic[i]] + sum_j lines[i][j] * x[nonbasic[j]] == rhs of line i

    where the right-hand side is the rest of the line: one integer per prime of `primes`, then the
    coefficient of the infinitesimal `eps`. All entries are minors of the starting matrix, so every
    division by `denom` in a pivot is exact and the numbers stay as small as the determinants.

    The slack of an `EQ` row is 0. It may leave the basis but never enters it.

    Attributes:
        lines: Lines of the dictionary.
        basic: Variable of each line.
        nonbasic: Variable of each column.
        denom: Common denominator.
        primes: Primes of the right-hand sides, 2 always among them.
    """

    def __init__(self, system: LogSystem, budget: StepBudget | None) -> None:
        """Write every row with a slack variable.

        Args:
            system: Constraints.
            budget: Counter that every pivot is charged to, or `None` for no limit.
        """
        self._system = system
        self._budget = budget
        self._width = system.num_vars
        # `point` gives eps the value log 2 where it can, whatever primes the rows have.
        self.primes = sorted({2} | {p for row in system.rows for p, _ in row.rhs.exponents})
        self.basic = [system.num_vars + k for k in range(len(system.rows))]
        self.nonbasic = list(range(system.num_vars))
        self.denom = 1
        self.lines: list[list[int]] = []
        # Factor that makes each row integral. A strict row keeps the coefficient -1 of eps: any
        # positive infinitesimal states the same strict inequality.
        self._scales: list[int] = []
        column = {p: self._width + i for i, p in enumerate(self.primes)}
        for row in system.rows:
            scale = math.lcm(*(c.denominator for c in row.coeffs), *(e.denominator for _, e in row.rhs.exponents))
            line = [c.numerator * (scale // c.denominator) for c in row.coeffs]
            line += [0] * len(self.primes)
            for p, e in row.rhs.exponents:
                line[column[p]] = e.numerator * (scale // e.denominator)
            line.append(-1 if row.relation is RowRelation.LT else 0)
            self.lines.append(line)
            self._scales.append(scale)

    def _is_fixed(self, variable: int) -> bool:
        """Tell whether a variable is the slack of an `EQ` row, which is always 0.

        Args:
            variable: Variable number.

        Returns:
            `True` iff the variable must stay 0.
        """
        k = variable - self._system.num_vars
        return k >= 0 and self._system.rows[k].relation is RowRelation.EQ

    def _sign(self, rhs: Sequence[int]) -> int:
        """Compute the sign of a right-hand side, real part first and then `eps`.

        Args:
            rhs: One integer per prime and the coefficient of `eps`.

        Returns:
            `-1`, `0` or `+1`.
        """
        return _combination_sign(self.primes, rhs[:-1]) or (rhs[-1] > 0) - (rhs[-1] < 0)

    def _pivot(self, r: int, c: int) -> None:
        """Exchange the basic variable of line `r` with the variable of column `c`.

        Args:
            r: Line of the variable that leaves the basis.
            c: Column of the variable that enters it, with a non-zero entry in line `r`.

        Raises:
            BudgetExceeded: If the budget has no step left.
        """
        old = self.denom
        sign = 1 if self.lines[r][c] > 0 else -1
        pivot_line = [sign * v for v in self.lines[r]]
        new = pivot_line[c]
        if self._budget is not None:
            changed = len(self.lines) if new != old else sum(1 for line in self.lines if line[c])
            words = max(new, old).bit_length() // 64
            self._budget.spend(1 + changed * len(pivot_line) * (1 + words + words * words // 4) // _PIVOT_ENTRIES)
        for i, line in enumerate(self.lines):
            f = line[c]
            if i == r or (f == 0 and new == old):
                continue
            if f:
                line = [(v * new - f * w) // old for v, w in zip(line, pivot_line, strict=True)]
                line[c] = -sign * f
                self.lines[i] = line
            else:
                self.lines[i] = [v * new // old for v in line]
        pivot_line[c] = sign * old
        self.lines[r] = pivot_line
        self.denom = new
        self.basic[r], self.nonbasic[c] = self.nonbasic[c], self.basic[r]

    def _first_column(self, line: Sequence[int], negative_only: bool) -> int | None:
        """Find the column that Bland's rule lets enter the basis.

        Args:
            line: Line whose entries decide which columns are allowed.
            negative_only: Whether only negative entries are allowed, or every non-zero one.

        Returns:
            The allowed column with the smallest variable, or `None`. The slack of an `EQ` row is
            never allowed.
        """
        allowed = [
            (variable, c)
            for c, variable in enumerate(self.nonbasic)
            if (line[c] < 0 or (line[c] > 0 and not negative_only)) and not self._is_fixed(variable)
        ]
        return min(allowed)[1] if allowed else None

    def _slack_multipliers(self, line: Sequence[int], basic: int | None) -> list[int]:
        """Read off the combination of the rows of the system that a line is.

        A line is a sum of rows, and only row `k` has the slack of row `k`, so the coefficient of
        that slack is the multiplier of the row.

        Args:
            line: Line of the dictionary.
            basic: Basic variable of the line, or `None` for a line without one.

        Returns:
            One multiplier per row of the system, for the line as it is, `denom` included.
        """
        num_vars = self._system.num_vars
        multipliers = [0] * len(self._scales)
        for c, variable in enumerate(self.nonbasic):
            if variable >= num_vars:
                multipliers[variable - num_vars] = line[c] * self._scales[variable - num_vars]
        if basic is not None and basic >= num_vars:
            multipliers[basic - num_vars] = self.denom * self._scales[basic - num_vars]
        return multipliers

    def _certificate(self, r: int, sign: int) -> FarkasCertificate:
        """Turn a contradictory line into multipliers of the rows.

        Args:
            r: Line that no values `>= 0` of its variables satisfy.
            sign: Sign of its right-hand side. A positive one needs the opposite multipliers.

        Returns:
            Multipliers without a common divisor.
        """
        multipliers = _primitive(self._slack_multipliers(self.lines[r], self.basic[r]))
        return FarkasCertificate(tuple(Fraction(-sign * y) for y in multipliers))

    def make_feasible(self) -> FarkasCertificate | None:
        """Pivot until every variable is `>= 0` and every slack of an `EQ` row is 0.

        First every slack of an `EQ` row leaves the basis. Then, while a basic variable is negative,
        the one with the smallest number leaves and the allowed variable with the smallest number
        enters. That is Bland's rule for the dual simplex algorithm with objective 0.

        Returns:
            `None` when the dictionary is feasible, or a certificate that the system has no solution.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        for r in range(len(self.lines)):
            if not self._is_fixed(self.basic[r]):
                continue
            c = self._first_column(self.lines[r], negative_only=False)
            if c is not None:
                self._pivot(r, c)
                continue
            # Only variables that are 0 are left in the line, so it states 0 == rhs. When that holds
            # the row is redundant, and no later pivot changes the line but for its denominator.
            sign = self._sign(self.lines[r][self._width :])
            if sign:
                return self._certificate(r, sign)
        while True:
            order = sorted(range(len(self.lines)), key=self.basic.__getitem__)
            r_neg = next((r for r in order if self._sign(self.lines[r][self._width :]) < 0), None)
            if r_neg is None:
                return None
            c = self._first_column(self.lines[r_neg], negative_only=True)
            if c is None:
                return self._certificate(r_neg, -1)
            self._pivot(r_neg, c)

    def _epsilon(self) -> tuple[list[int], int]:
        """Choose a positive real value of `eps` that keeps every variable `>= 0`.

        Any value up to the smallest quotient `real part / -(coefficient of eps)` does. The choice is
        `log 2` when it is small enough and that quotient otherwise, never a tiny power of 1/2, so
        that the denominators of the point stay small.

        Returns:
            One integer per prime and a common positive denominator.
        """
        best = [int(p == 2) for p in self.primes]
        denom = 1
        for line in self.lines:
            slope = -line[-1]
            real = line[self._width : -1]
            if slope > 0 and _combination_sign(
                self.primes, [v * denom - slope * b for v, b in zip(real, best, strict=True)]
            ) < 0:
                best, denom = real, slope
        return best, denom

    def point(self) -> LogPoint:
        """Read off the values of `u` at the current basis.

        Returns:
            The point, with a positive real number in place of `eps`.
        """
        eps, eps_denom = self._epsilon()
        values = [LogRational.zero()] * self._system.num_vars
        for variable, line in zip(self.basic, self.lines, strict=True):
            if variable < self._system.num_vars:
                real = line[self._width : -1]
                values[variable] = LogRational.from_prime_powers(
                    {
                        p: Fraction(v * eps_denom + line[-1] * e, self.denom * eps_denom)
                        for p, v, e in zip(self.primes, real, eps, strict=True)
                    }
                )
        return LogPoint(tuple(values))

    def drop_epsilon(self) -> None:
        """Replace every strict row by its non-strict one.

        A feasible dictionary stays feasible, because a variable that is `>= 0` has a real part that is.
        """
        for line in self.lines:
            line[-1] = 0

    def _leaving_line(self, c: int, num_lines: int) -> int | None:
        """Find the first line whose basic variable reaches 0 when the variable of a column grows.

        Args:
            c: Column of the growing variable.
            num_lines: Number of lines that hold a variable of the system.

        Returns:
            The line, on ties the one with the smallest variable, or `None` when no variable shrinks.
        """
        best: int | None = None
        for i in range(num_lines):
            line = self.lines[i]
            if line[c] <= 0:
                continue
            if best is None:
                best = i
                continue
            top = self.lines[best]
            sign = self._sign(
                [v * top[c] - w * line[c] for v, w in zip(line[self._width :], top[self._width :], strict=True)]
            )
            if sign < 0 or (sign == 0 and self.basic[i] < self.basic[best]):
                best = i
        return best

    def maximize(self, objective: Sequence[Fraction | int]) -> LogOptimum | tuple[int, ...]:
        """Maximize an objective from a feasible dictionary without `eps`, with Bland's rule.

        The dictionary stays feasible, so the next objective starts from the last optimum.

        Args:
            objective: One rational coefficient per variable.

        Returns:
            The optimum, or the direction of a ray along which the objective grows without bound.

        Raises:
            BudgetExceeded: If the budget runs out. The dictionary is of no more use then.
        """
        num_vars = self._system.num_vars
        num_lines = len(self.lines)
        scale = math.lcm(*(c.denominator for c in objective))
        weights = [c.numerator * (scale // c.denominator) for c in objective]
        # The line `denom * z - denom * weights.u == 0`, with every basic u_j put in terms of the
        # nonbasic variables. Its entries are minors like all others, so pivots treat it alike.
        goal = [0] * (self._width + len(self.primes) + 1)
        for variable, line in zip(self.basic, self.lines, strict=True):
            if variable < num_vars and weights[variable]:
                goal = [g + weights[variable] * v for g, v in zip(goal, line, strict=True)]
        for c, variable in enumerate(self.nonbasic):
            if variable < num_vars:
                goal[c] -= self.denom * weights[variable]
        self.lines.append(goal)

        ray: tuple[int, ...] | None = None
        while (c_in := self._first_column(self.lines[num_lines], negative_only=True)) is not None:
            r = self._leaving_line(c_in, num_lines)
            if r is None:
                direction = [0] * num_vars
                if self.nonbasic[c_in] < num_vars:
                    direction[self.nonbasic[c_in]] = self.denom
                for variable, line in zip(self.basic, self.lines[:num_lines], strict=True):
                    if variable < num_vars:
                        direction[variable] = -line[c_in]
                ray = tuple(_primitive(direction))
                break
            self._pivot(r, c_in)
        goal = self.lines.pop()
        if ray is not None:
            return ray
        denom = self.denom * scale
        return LogOptimum(
            value=LogRational.from_prime_powers(
                {p: Fraction(v, denom) for p, v in zip(self.primes, goal[self._width : -1], strict=True)}
            ),
            point=self.point(),
            row_multipliers=tuple(Fraction(y, denom) for y in self._slack_multipliers(goal, None)),
        )


def _solve_feasibility(
    system: LogSystem, budget: StepBudget | None
) -> tuple[_Dictionary, LogPoint] | FarkasCertificate:
    """Find a feasible dictionary and its point, or prove that there is none.

    Args:
        system: Constraints.
        budget: Counter that every pivot is charged to, or `None` for no limit.

    Returns:
        The dictionary and a checked solution, or a checked certificate.

    Raises:
        AssertionError: If the solution or the certificate fails its check.
        BudgetExceeded: If the budget runs out.
    """
    dictionary = _Dictionary(system, budget)
    certificate = dictionary.make_feasible()
    if certificate is not None:
        if not check_farkas(system, certificate):
            raise AssertionError(f"Farkas certificate {certificate} fails its check")
        return certificate
    point = dictionary.point()
    if not check_point(system, point):
        raise AssertionError(f"Point {point} does not satisfy the system")
    return (dictionary, point)


def find_point(system: LogSystem, budget: StepBudget | None = None) -> LogPoint | FarkasCertificate:
    """Find a solution of a system, strict rows included, or prove that there is none.

    Args:
        system: Constraints.
        budget: Counter that every pivot is charged to, or `None` for no limit.

    Returns:
        A point that satisfies every row, strict ones strictly, or a certificate that no point does.

    Raises:
        AssertionError: If the answer fails its exact check.
        BudgetExceeded: If the budget runs out.
    """
    solved = _solve_feasibility(system, budget)
    return solved if isinstance(solved, FarkasCertificate) else solved[1]


def maximize_many(
    system: LogSystem, objectives: Sequence[Sequence[Fraction | int]], budget: StepBudget | None = None
) -> tuple[LogOptimum | LogRay, ...] | FarkasCertificate:
    """Maximize several objectives over the closure of one system.

    Looks for a solution once and starts each objective from the last optimum, so it is cheaper than
    one `maximize` per objective.

    Args:
        system: Constraints.
        objectives: Objectives with one rational coefficient per variable each.
        budget: Counter that every pivot is charged to, or `None` for no limit.

    Returns:
        One `LogOptimum` or `LogRay` per objective, or a certificate when the system has no solution.
        A system whose strict rows leave only a non-empty closure has no solution.

    Raises:
        ValueError: If an objective has another number of coefficients than the system has variables.
        TypeError: If a coefficient of an objective is neither an `int` nor a `Fraction`.
        AssertionError: If an answer fails its exact check.
        BudgetExceeded: If the budget runs out.
    """
    for objective in objectives:
        if len(objective) != system.num_vars:
            raise ValueError(f"Objective has {len(objective)} coefficients, expected {system.num_vars}")
        _require_exact(objective)
    solved = _solve_feasibility(system, budget)
    if isinstance(solved, FarkasCertificate):
        return solved
    dictionary, solution = solved
    dictionary.drop_epsilon()
    results: list[LogOptimum | LogRay] = []
    for objective in objectives:
        found = dictionary.maximize(objective)
        if isinstance(found, LogOptimum):
            if not check_optimum(system, objective, found):
                raise AssertionError(f"Optimum {found} fails its check")
            results.append(found)
        else:
            ray = LogRay(direction=found, point=solution)
            if not check_ray(system, objective, ray):
                raise AssertionError(f"Ray {ray} fails its check")
            results.append(ray)
    return tuple(results)


def maximize(
    system: LogSystem, objective: Sequence[Fraction | int], budget: StepBudget | None = None
) -> LogOptimum | LogRay | FarkasCertificate:
    """Compute the supremum of an objective over a system, which is its maximum over the closure.

    Args:
        system: Constraints.
        objective: One rational coefficient per variable.
        budget: Counter that every pivot is charged to, or `None` for no limit.

    Returns:
        The finite supremum with a point of the closure that reaches it, a ray along which the
        objective grows without bound, or a certificate when the system has no solution.

    Raises:
        ValueError: If the objective has another number of coefficients than the system has variables.
        TypeError: If a coefficient of the objective is neither an `int` nor a `Fraction`.
        AssertionError: If the answer fails its exact check.
        BudgetExceeded: If the budget runs out.
    """
    results = maximize_many(system, [objective], budget)
    return results if isinstance(results, FarkasCertificate) else results[0]

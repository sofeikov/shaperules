"""Tests of the exact linear programs over `Lambda_Q` in `experimental/tensor_nia/log_lp.py`.

Three other ways to solve the same systems check the simplex code: Z3's real arithmetic where every
right-hand side is a multiple of `log 2`, the enumeration of all vertices where the logarithms are
independent, and the evaluation of each answer with `LogRational.sign`, which compares big integers.
"""
from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterable, Sequence
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest
import z3
from experimental.tensor_nia import log_lp
from experimental.tensor_nia.log_lp import (
    BudgetExceeded,
    FarkasCertificate,
    LogOptimum,
    LogPoint,
    LogRay,
    LogRow,
    LogSystem,
    RowRelation,
    StepBudget,
    check_farkas,
    check_optimum,
    check_point,
    check_ray,
    find_point,
    log_sign,
    maximize,
    maximize_many,
)
from experimental.tensor_nia.qf_mdo_ir import LogRational
from hypothesis import event, given, settings
from hypothesis import strategies as st

_LE, _LT, _EQ = RowRelation.LE, RowRelation.LT, RowRelation.EQ
_LOG2 = LogRational.from_int(2)
_ZERO = LogRational.zero()
# Far more pivots than any system here needs. A cycle would use them up and fail the test.
_AMPLE = 5000


def _log(value: Fraction | int) -> LogRational:
    """Write the logarithm of a positive rational number.

    Args:
        value: Positive number.

    Returns:
        `log(value)`.
    """
    return LogRational.from_fraction(Fraction(value))


def _row(coeffs: Sequence[Fraction | int], relation: RowRelation, rhs: LogRational) -> LogRow:
    """Build a row in reading order.

    Args:
        coeffs: Coefficients.
        relation: Relation between the sides.
        rhs: Right-hand side.

    Returns:
        The row.
    """
    return LogRow(tuple(coeffs), rhs, relation)


def _system(num_vars: int, *rows: LogRow) -> LogSystem:
    """Build a system.

    Args:
        num_vars: Number of variables.
        *rows: Constraints.

    Returns:
        The system.
    """
    return LogSystem(num_vars, rows)


def _dot(coeffs: Iterable[Fraction | int], values: Iterable[LogRational]) -> LogRational:
    """Compute a linear combination with the operators of `LogRational`.

    Args:
        coeffs: Rational coefficients.
        values: Elements of `Lambda_Q`.

    Returns:
        The combination.
    """
    total = _ZERO
    for c, v in zip(coeffs, values, strict=True):
        total = total + v.scale(c)
    return total


def _holds(row: LogRow, values: Sequence[LogRational], closed: bool = False) -> bool:
    """Evaluate a row with the big-integer order of `LogRational`, not with `log_sign`.

    Args:
        row: Constraint.
        values: Point.
        closed: Whether a strict row may hold with equality.

    Returns:
        Whether the row holds.
    """
    left = _dot(row.coeffs, values)
    if row.relation is _EQ:
        return left == row.rhs
    if row.relation is _LT and not closed:
        return left < row.rhs
    return left <= row.rhs


def _refutes(system: LogSystem, multipliers: Sequence[Fraction]) -> bool:
    """Evaluate a Farkas certificate with the big-integer order of `LogRational`.

    Args:
        system: Constraints.
        multipliers: One multiplier per row.

    Returns:
        Whether the multipliers prove that the system has no solution.
    """
    rows = system.rows
    assert len(multipliers) == len(rows)
    allowed = all(y >= 0 or row.relation is _EQ for y, row in zip(multipliers, rows, strict=True))
    left = [sum(y * row.coeffs[j] for y, row in zip(multipliers, rows, strict=True)) for j in range(system.num_vars)]
    right = _dot(multipliers, [row.rhs for row in rows])
    strict = any(y > 0 and row.relation is _LT for y, row in zip(multipliers, rows, strict=True))
    return allowed and min(left, default=0) >= 0 and (right < _ZERO or (right == _ZERO and strict))


def _solve(rows: Sequence[Sequence[Fraction]]) -> list[Fraction] | None:
    """Solve a square linear system whose right-hand side is a vector.

    Args:
        rows: `n` rows of `n` coefficients, each followed by its right-hand side.

    Returns:
        The solution, one row of right-hand side entries after another, or `None` if it is not unique.
    """
    n = len(rows)
    work = [list(r) for r in rows]
    for c in range(n):
        pivot = next((r for r in range(c, n) if work[r][c]), None)
        if pivot is None:
            return None
        work[c], work[pivot] = work[pivot], work[c]
        inverse = 1 / work[c][c]
        work[c] = [v * inverse for v in work[c]]
        for r in range(n):
            if r != c and work[r][c]:
                f = work[r][c]
                work[r] = [v - f * w for v, w in zip(work[r], work[c], strict=True)]
    return [v for r in work for v in r[n:]]


def _vertices(system: LogSystem) -> list[tuple[LogRational, ...]]:
    """List every vertex of the closure of a system by trying each choice of tight constraints.

    The polyhedron lies in `u >= 0`, so it has a vertex if it is not empty.

    Args:
        system: Constraints.

    Returns:
        Distinct vertices of the closure.
    """
    n = system.num_vars
    primes = sorted({p for row in system.rows for p, _ in row.rhs.exponents})
    planes = [
        [Fraction(c) for c in row.coeffs] + [row.rhs.as_dict().get(p, Fraction(0)) for p in primes]
        for row in system.rows
    ]
    planes += [[Fraction(i == j) for i in range(n)] + [Fraction(0)] * len(primes) for j in range(n)]
    found: list[tuple[LogRational, ...]] = []
    for chosen in itertools.combinations(planes, n):
        flat = _solve(chosen)
        if flat is None:
            continue
        width = len(primes)
        values = tuple(
            LogRational.from_prime_powers(dict(zip(primes, flat[i * width : (i + 1) * width], strict=True)))
            for i in range(n)
        )
        if values in found or any(v < _ZERO for v in values):
            continue
        if all(_holds(row, values, closed=True) for row in system.rows):
            found.append(values)
    return found


def _has_strict_solution(system: LogSystem) -> bool:
    """Decide a system with the slack variable of the specification and the list of vertices.

    Args:
        system: Constraints.

    Returns:
        Whether the largest `delta <= log 2` with `a.u + delta <= b` on every strict row is positive.
    """
    rows = [_row((*row.coeffs, int(row.relation is _LT)), row.relation, row.rhs) for row in system.rows]
    rows.append(_row((*(0,) * system.num_vars, 1), _LE, _LOG2))
    return any(values[-1] > _ZERO for values in _vertices(LogSystem(system.num_vars + 1, tuple(rows))))


def _grows_without_bound(system: LogSystem, objective: Sequence[Fraction | int]) -> bool:
    """Decide with the list of vertices whether a recession direction improves an objective.

    Args:
        system: Constraints with a solution.
        objective: Coefficients.

    Returns:
        Whether some `r >= 0` with sum at most 1 has `objective.r > 0` and keeps every row.
    """
    cone = [_row(row.coeffs, _EQ if row.relation is _EQ else _LE, _ZERO) for row in system.rows]
    cone.append(_row((1,) * system.num_vars, _LE, _LOG2))
    return any(_dot(objective, r) > _ZERO for r in _vertices(LogSystem(system.num_vars, tuple(cone))))


_COEFFS = st.sampled_from([Fraction(c) for c in (0, 0, 0, 1, 1, -1, -1, 2, -2, 3)] + [Fraction(1, 2), Fraction(-2, 3)])
_RELATIONS = st.sampled_from([_LE, _LE, _LT, _LT, _EQ])


@st.composite
def _systems(draw: st.DrawFn, max_vars: int, max_rows: int, rhs: st.SearchStrategy[LogRational]) -> LogSystem:
    """Draw a small system, sometimes with equal rows.

    Args:
        draw: Hypothesis draw function.
        max_vars: Largest number of variables.
        max_rows: Largest number of rows before some are repeated.
        rhs: Strategy of the right-hand sides.

    Returns:
        A system.
    """
    n = draw(st.integers(0, max_vars))
    row = st.builds(_row, st.lists(_COEFFS, min_size=n, max_size=n), _RELATIONS, rhs)
    rows: list[LogRow] = draw(st.lists(row, max_size=max_rows))
    repeat: bool = draw(st.booleans())
    if rows and repeat:
        rows.append(draw(st.sampled_from(rows)))
    return LogSystem(n, tuple(rows))


# --- Budget ---------------------------------------------------------------------------------------


def test_step_budget_counts_and_stops() -> None:
    """`limit` steps are allowed, the next one raises, and the budget stays exhausted."""
    budget = StepBudget(3)
    budget.spend()
    budget.spend(2)
    assert budget.spent == 3
    with pytest.raises(BudgetExceeded) as caught:
        budget.spend()
    assert "3" in caught.value.what and str(caught.value) == caught.value.what
    with pytest.raises(BudgetExceeded):
        budget.spend(0)
    with pytest.raises(BudgetExceeded):
        StepBudget(0).spend()
    with pytest.raises(ValueError):
        StepBudget(-1)
    with pytest.raises(ValueError):
        StepBudget(5).spend(-1)


def test_every_limit_below_the_need_raises() -> None:
    """A solve that runs out of pivots never answers, and one with enough pivots is not disturbed."""
    n = 6
    rows = [_row([int(i == j) + int(i == j + 1) for i in range(n)], _EQ, _log(6 + j)) for j in range(n - 1)]
    rows.append(_row([-1] * n, _LT, -_log(3)))
    system = LogSystem(n, tuple(rows))
    ample = StepBudget(_AMPLE)
    answer = maximize(system, [1] * n, ample)
    assert isinstance(answer, LogOptimum) and ample.spent >= n - 1
    assert maximize(system, [1] * n, StepBudget(ample.spent)) == answer
    for limit in range(ample.spent):
        with pytest.raises(BudgetExceeded):
            maximize(system, [1] * n, StepBudget(limit))


# --- Signs ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 12, 64, 200])
def test_logarithm_bounds_enclose_the_logarithm(bits: int) -> None:
    """The integer bounds enclose `log n` and are only a few units apart, at every precision."""
    numbers = [*range(2, 70), 127, 128, 129, 997, 2**61 - 1, 2**64 + 13, 318_665_857_834_031_151_167_441, 10**40]
    with localcontext() as context:
        context.prec = 120
        for n in numbers:
            lo, hi = log_lp._log_bounds(n, bits)
            assert lo <= Decimal(n).ln() * 2**bits <= hi
            assert hi - lo <= 3


@pytest.mark.parametrize("bits", [1, 2, 3, 5, 8, 40, 150])
def test_atanh_bounds_enclose_the_function(bits: int) -> None:
    """Without the guard bits, each rounding and the cut-off tail must still be on the right side."""
    with localcontext() as context:
        context.prec = 100
        for den in range(3, 60):
            for num in range(1, den // 3 + 1):
                lo, hi = log_lp._atanh_bounds(num, den, bits)
                exact = (Decimal(den + num) / Decimal(den - num)).ln() / 2 * 2**bits
                assert lo <= exact <= hi
    assert log_lp._atanh_bounds(0, 7, bits) == (0, 0)


@given(
    powers=st.dictionaries(
        st.sampled_from([2, 3, 5, 7, 11, 101, 1009]),
        st.fractions(min_value=-9, max_value=9, max_denominator=6),
        max_size=5,
    )
)
@settings(max_examples=300, deadline=None)
def test_log_sign_agrees_with_big_integer_powers(powers: dict[int, Fraction]) -> None:
    """`log_sign` gives the sign that `LogRational.sign` reads off two big integers."""
    value = LogRational.from_prime_powers(powers)
    assert log_sign(value) == value.sign()
    assert log_sign(-value) == -value.sign()


def test_log_sign_of_the_closest_quotients_of_powers() -> None:
    """The continued fraction of `log 3 / log 2` gives the hardest signs of `p * log 2 - q * log 3`.

    Its convergents lie on alternating sides of the limit, and the last ones here have 60 digits, so
    the powers themselves could not be stored.
    """
    with localcontext() as context:
        context.prec = 200
        rest = Decimal(3).ln() / Decimal(2).ln()
        p0, p, q0, q = 1, int(rest), 0, 1
        expected = -1
        for _ in range(110):
            assert log_sign(LogRational.from_prime_powers({2: p, 3: -q})) == expected
            assert log_sign(LogRational.from_prime_powers({2: -p, 3: q})) == -expected
            rest = 1 / (rest - int(rest))
            p0, p, q0, q = p, int(rest) * p + p0, q, int(rest) * q + q0
            expected = -expected
    assert q > 10**50


def test_log_sign_separates_large_neighbouring_primes() -> None:
    """Two primes of 24 digits that differ by 40 need more than the first precision."""
    low, high = 100_000_000_000_000_000_000_117, 100_000_000_000_000_000_000_157
    value = LogRational.from_prime_powers({low: 1, high: -1})
    assert log_sign(value) == value.sign() == -1
    assert log_sign(-value) == 1
    assert log_sign(_ZERO) == 0


# --- Named systems --------------------------------------------------------------------------------


def test_contradictory_product_bounds_have_the_expected_certificate() -> None:
    """The example of the module: `x*y <= 6, x >= 2, y > 3` is refuted by adding up its rows."""
    system = _system(2, _row([1, 1], _LE, _log(6)), _row([-1, 0], _LE, -_LOG2), _row([0, -1], _LT, -_log(3)))
    assert find_point(system) == FarkasCertificate((Fraction(1),) * 3)
    closed = LogSystem(2, tuple(LogRow(row.coeffs, row.rhs, _LE) for row in system.rows))
    assert find_point(closed) == LogPoint((_LOG2, _log(3)))


def test_no_variables() -> None:
    """Without variables each row is a statement about its right-hand side."""
    truths = _system(0, _row([], _LE, _ZERO), _row([], _LT, _log(Fraction(9, 8))), _row([], _EQ, _ZERO))
    assert find_point(truths) == LogPoint(())
    assert maximize(truths, []) == LogOptimum(_ZERO, LogPoint(()), (Fraction(0),) * 3)
    for false_row in (
        _row([], _LT, _ZERO),
        _row([], _LE, _log(Fraction(8, 9))),
        _row([], _EQ, _LOG2),
        _row([], _EQ, -_LOG2),
    ):
        answer = find_point(_system(0, *truths.rows, false_row))
        assert isinstance(answer, FarkasCertificate)
        assert [y != 0 for y in answer.row_multipliers] == [False, False, False, True]


def test_no_rows() -> None:
    """Without rows the origin is a solution and only a positive coefficient is unbounded."""
    system = _system(3)
    assert find_point(system) == LogPoint((_ZERO,) * 3)
    assert maximize(system, [0, -1, -2]) == LogOptimum(_ZERO, LogPoint((_ZERO,) * 3), ())
    assert maximize(system, [-1, Fraction(1, 3), 0]) == LogRay((0, 1, 0), LogPoint((_ZERO,) * 3))
    assert find_point(_system(0)) == LogPoint(())


def test_strict_rows_that_touch() -> None:
    """`x >= 3, x <= 3` has the solution 3, and one strict side takes it away."""
    upper, lower = _log(3), -_log(3)
    assert find_point(_system(1, _row([1], _LE, upper), _row([-1], _LE, lower))) == LogPoint((upper,))
    for first, second in ((_LT, _LE), (_LE, _LT), (_LT, _LT)):
        system = _system(1, _row([1], first, upper), _row([-1], second, lower))
        assert find_point(system) == FarkasCertificate((Fraction(1), Fraction(1)))
        # The closure is not empty, but the supremum of an empty set is not a number.
        assert maximize(system, [1]) == FarkasCertificate((Fraction(1), Fraction(1)))
    # The implicit bound u >= 0 touches too: 1 <= x < 1.
    assert isinstance(find_point(_system(1, _row([1], _LT, _ZERO))), FarkasCertificate)


def test_square_that_is_no_integer_is_still_a_real_point() -> None:
    """`x*x <= 5, x*x >= 5` holds at `sqrt 5` here. Only the integers rule it out."""
    system = _system(1, _row([2], _LE, _log(5)), _row([-2], _LE, -_log(5)))
    half = _log(5).scale(Fraction(1, 2))
    assert find_point(system) == LogPoint((half,))
    answer = maximize(system, [-3])
    assert isinstance(answer, LogOptimum) and answer.value == half.scale(-3)


def test_narrow_open_interval_keeps_a_small_denominator() -> None:
    """A point between two close bounds is not found by halving `log 2`, which would need `2**30`-th roots."""
    low, high = 10**9 + 7, 10**9 + 9
    system = _system(1, _row([1], _LT, _log(high)), _row([-1], _LT, -_log(low)))
    point = find_point(system)
    assert isinstance(point, LogPoint)
    (value,) = point.values
    assert _log(low) < value < _log(high)
    assert value.as_root_ratio()[2] <= 4


def test_supremum_that_no_solution_reaches() -> None:
    """The supremum of `x` under `x < 5` is 5, and its point lies on the closure only."""
    system = _system(1, _row([1], _LT, _log(5)))
    answer = maximize(system, [2])
    assert answer == LogOptimum(_log(25), LogPoint((_log(5),)), (Fraction(2),))
    assert not check_point(system, answer.point)


def test_redundant_and_contradictory_equalities() -> None:
    """A repeated equality changes nothing, and one with another right-hand side is refuted."""
    rows = (_row([1, 1, 0], _EQ, _log(6)), _row([0, 1, -1], _EQ, _log(Fraction(1, 5))))
    total = _row([2, 4, -2], _EQ, _log(Fraction(36, 25)))
    point = find_point(_system(3, *rows, total, rows[0]))
    assert isinstance(point, LogPoint) and point == find_point(_system(3, *rows))
    for factor in (2, Fraction(1, 2)):
        wrong = _row(total.coeffs, _EQ, total.rhs + _log(factor))
        answer = find_point(_system(3, *rows, wrong))
        assert isinstance(answer, FarkasCertificate)
        y = answer.row_multipliers
        assert y[0] == y[1] == -2 * y[2]
    # The redundant equality must not disturb a later refutation by inequalities.
    system = _system(3, *rows, total, _row([1, 0, 1], _LT, _log(5)))
    assert find_point(system) != FarkasCertificate((Fraction(0),) * 4)
    assert _has_strict_solution(system) is isinstance(find_point(system), LogPoint)


def test_many_equal_rows() -> None:
    """Hundreds of copies of the same rows need no more than a few pivots each way."""
    rows = [_row([1, 1], _LE, _log(12)), _row([-1, 0], _LE, -_log(3)), _row([0, -2], _LT, -_log(9))] * 100
    budget = StepBudget(400)
    answer = maximize(LogSystem(2, tuple(rows)), [1, 0], budget)
    assert isinstance(answer, LogOptimum) and answer.value == _log(4)
    refuted = find_point(LogSystem(2, (*rows, _row([1, 1], _LE, _log(9)))), budget)
    assert isinstance(refuted, FarkasCertificate) and sum(map(bool, refuted.row_multipliers)) == 3


def test_beale_example_does_not_cycle() -> None:
    """Beale's program returns to its first basis when ties are not broken by Bland's rule."""
    system = _system(
        4,
        _row([Fraction(1, 4), -60, Fraction(-1, 25), 9], _LE, _ZERO),
        _row([Fraction(1, 2), -90, Fraction(-1, 50), 3], _LE, _ZERO),
        _row([0, 0, 1, 0], _LE, _LOG2),
    )
    answer = maximize(system, [Fraction(3, 4), -150, Fraction(1, 50), -6], StepBudget(30))
    assert isinstance(answer, LogOptimum) and answer.value == _LOG2.scale(Fraction(1, 20))


def test_ties_go_to_the_smallest_variable() -> None:
    """Two programs, found by search, that cycle if a tie is broken otherwise than Bland's rule does.

    All rows meet at the origin, so every step is a tie. The first program cycles when the leaving
    variable with the largest number is chosen, the second when the first line of the dictionary is.
    """
    largest = (
        ((2, 2, -1, 0, 1, -1), (0, 2, 1, -2, 2, 2), (1, -2, -2, 2, 1, -2), (0, -2, 0, 2, 0, 0), (-1, 1, 0, -2, -1, -2)),
        (2, 2, 4, 5, 1, 0),
        LogOptimum,
    )
    first = (
        (
            (-6, 2, -5, -1, 3, 1),
            (5, 5, 5, -4, -4, 3),
            (4, 2, 6, -6, 0, -4),
            (6, 3, 1, 2, -6, 2),
            (-6, 0, -3, 5, -1, -1),
        ),
        (3, -3, 4, 2, -4, 3),
        LogRay,
    )
    for matrix, objective, kind in (largest, first):
        system = LogSystem(6, tuple(_row(coeffs, _LE, _ZERO) for coeffs in matrix))
        assert isinstance(maximize(system, objective, StepBudget(10)), kind)


def test_klee_minty_cube() -> None:
    """The cube on which the simplex algorithm may visit all vertices still ends at the right one."""
    n = 7
    rows = [
        _row([2 ** (i - j + 1) if j < i else int(j == i) for j in range(n)], _LE, _LOG2.scale(5 ** (i + 1)))
        for i in range(n)
    ]
    answer = maximize(LogSystem(n, tuple(rows)), [2 ** (n - 1 - j) for j in range(n)], StepBudget(2**n))
    assert isinstance(answer, LogOptimum) and answer.value == _LOG2.scale(5**n)


def test_fibonacci_chain_of_the_specification() -> None:
    """26 equations `x_k = x_{k+1} * x_{k+2}` over 28 variables: `x_1 > 1` is possible, `x_0 < x_1` is not."""
    n = 28
    rows = [_row([(i == k) - (i in (k + 1, k + 2)) for i in range(n)], _EQ, _ZERO) for k in range(n - 2)]
    unit = [[int(i == j) for i in range(n)] for j in range(n)]
    budget = StepBudget(200)
    system = LogSystem(n, (*rows, _row([-c for c in unit[1]], _LT, _ZERO), _row(unit[0], _LE, _log(1000))))
    answers = maximize_many(system, [unit[0], unit[1], unit[27]], budget)
    assert not isinstance(answers, FarkasCertificate)
    # x_0 = x_26 ** 196418 * x_27 ** 121393 and x_1 = x_26 ** 121393 * x_27 ** 75025.
    values = [answer.value for answer in answers if isinstance(answer, LogOptimum)]
    assert values == [_log(1000).scale(f) for f in (1, Fraction(75025, 121393), Fraction(1, 121393))]
    below = _row([1, -1] + [0] * (n - 2), _LT, _ZERO)
    assert isinstance(find_point(LogSystem(n, (*rows, below)), budget), FarkasCertificate)


def test_huge_exponents_are_solved_without_building_the_powers() -> None:
    """Right-hand sides whose powers have `10**18` digits decide a system by their real size."""
    with localcontext() as context:
        context.prec = 80
        p = 10**18
        q = int(p * Decimal(2).ln() / Decimal(3).ln())
    # q * log 3 < p * log 2 < (q + 1) * log 3
    two, three, more = _LOG2.scale(p), _log(3).scale(q), _log(3).scale(q + 1)
    between = _system(2, _row([1, 1], _LE, two), _row([-1, -1], _LT, -three), _row([1, -1], _EQ, _log(7)))
    point = find_point(between)
    assert isinstance(point, LogPoint)
    answer = maximize(between, [1, 1])
    assert isinstance(answer, LogOptimum) and answer.value == two
    beyond = _system(2, _row([1, 1], _LE, two), _row([-1, -1], _LE, -more))
    assert find_point(beyond) == FarkasCertificate((Fraction(1), Fraction(1)))


def test_maximize_many_gives_what_single_calls_give() -> None:
    """Starting from the last optimum, after a ray too, changes no value."""
    system = _system(
        3,
        _row([1, -1, 0], _LE, _log(5)),
        _row([1, 2, 0], _LT, _log(77)),
        _row([-1, 0, -1], _LE, -_log(Fraction(7, 2))),
    )
    third = Fraction(1, 3)
    objectives: list[Sequence[Fraction | int]] = [
        (1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 0), (1, 1, -1), (-1, 0, 2), (third, -2, 0)
    ]
    together = maximize_many(system, objectives)
    assert not isinstance(together, FarkasCertificate) and len(together) == len(objectives)
    for objective, answer in zip(objectives, together, strict=True):
        alone = maximize(system, objective)
        assert type(alone) is type(answer)
        if isinstance(answer, LogOptimum):
            assert isinstance(alone, LogOptimum) and alone.value == answer.value
    assert [type(answer) for answer in together].count(LogRay) == 2
    assert maximize_many(system, []) == ()


def test_malformed_input_is_refused() -> None:
    """Wrong lengths and inexact numbers raise before anything is solved."""
    with pytest.raises(ValueError):
        LogSystem(2, (_row([1], _LE, _ZERO),))
    with pytest.raises(ValueError):
        LogSystem(-1, ())
    with pytest.raises(TypeError):
        _row([0.5], _LE, _ZERO)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        maximize(_system(2), [1])
    with pytest.raises(TypeError):
        maximize(_system(1), [0.5])  # type: ignore[list-item]


# --- Comparison with other solvers ----------------------------------------------------------------


@given(
    system=_systems(5, 8, st.fractions(min_value=-3, max_value=3, max_denominator=3).map(_LOG2.scale)),
    data=st.data(),
)
@settings(max_examples=600, deadline=None)
def test_agrees_with_z3_real_arithmetic(system: LogSystem, data: st.DataObject) -> None:
    """With multiples of `log 2` on the right, `log 2` cancels and Z3 solves the same rational program."""
    objective = data.draw(st.lists(_COEFFS, min_size=system.num_vars, max_size=system.num_vars))
    context = z3.Context()
    u = [z3.Real(f"u{j}", context) for j in range(system.num_vars)]

    def number(value: Fraction | int) -> z3.ArithRef:
        return z3.Q(value.numerator, value.denominator, context)

    def combination(coeffs: Sequence[Fraction | int]) -> z3.ArithRef:
        return z3.Sum([number(0), *(number(c) * v for c, v in zip(coeffs, u, strict=True))])

    def multiple_of_log2(value: LogRational) -> Fraction:
        assert set(value.as_dict()) <= {2}
        return value.as_dict().get(2, Fraction(0))

    strict, closed = z3.Solver(ctx=context), z3.Solver(ctx=context)
    for solver in (strict, closed):
        solver.add([v >= 0 for v in u])
    for row in system.rows:
        left, right = combination(row.coeffs), number(multiple_of_log2(row.rhs))
        closed.add(left == right if row.relation is _EQ else left <= right)
        strict.add(left == right if row.relation is _EQ else left < right if row.relation is _LT else left <= right)

    point = find_point(system, StepBudget(_AMPLE))
    best = maximize(system, objective, StepBudget(_AMPLE))
    event(type(best).__name__)
    if strict.check() == z3.unsat:
        assert isinstance(point, FarkasCertificate) and isinstance(best, FarkasCertificate)
        assert _refutes(system, point.row_multipliers)
        return
    assert strict.check() == z3.sat and isinstance(point, LogPoint)
    assert strict.check([v == number(multiple_of_log2(x)) for v, x in zip(u, point.values, strict=True)]) == z3.sat
    goal = combination(objective)
    if isinstance(best, LogOptimum):
        value = number(multiple_of_log2(best.value))
        assert closed.check(goal >= value) == z3.sat
        assert closed.check(goal > value) == z3.unsat
    else:
        assert isinstance(best, LogRay)
        assert strict.check(goal >= 10**9) == z3.sat


@given(
    system=_systems(
        3,
        4,
        st.builds(
            lambda n, d, root: _log(Fraction(n, d)).scale(Fraction(1, root)),
            st.integers(1, 15),
            st.integers(1, 15),
            st.integers(1, 2),
        ),
    ),
    data=st.data(),
)
@settings(max_examples=800, deadline=None)
def test_agrees_with_the_list_of_vertices(system: LogSystem, data: st.DataObject) -> None:
    """With independent logarithms, trying every set of tight constraints finds the same answers."""
    objective = data.draw(st.lists(_COEFFS, min_size=system.num_vars, max_size=system.num_vars))
    point = find_point(system, StepBudget(_AMPLE))
    best = maximize(system, objective, StepBudget(_AMPLE))
    event(type(best).__name__)
    if not _has_strict_solution(system):
        assert isinstance(point, FarkasCertificate) and isinstance(best, FarkasCertificate)
        assert _refutes(system, point.row_multipliers)
        return
    assert isinstance(point, LogPoint)
    assert all(v >= _ZERO for v in point.values) and all(_holds(row, point.values) for row in system.rows)
    if _grows_without_bound(system, objective):
        assert isinstance(best, LogRay)
    else:
        assert isinstance(best, LogOptimum)
        assert best.value == max(_dot(objective, vertex) for vertex in _vertices(system))


def test_larger_random_systems_end_and_are_proved() -> None:
    """Twelve variables and twenty rows, with ties by design, stay within the pivots allowed."""
    rng = random.Random(538)
    kinds = {LogPoint: 0, FarkasCertificate: 0}
    for _ in range(40):
        n, budget = 12, StepBudget(_AMPLE)
        # Most rows touch the point x = hidden or miss it by a small factor.
        hidden = [rng.choice([1, 1, 2, 3, 6, 10]) for _ in range(n)]
        rows = []
        for _ in range(20):
            coeffs = [rng.choice([0, 0, 0, 1, -1, 2]) for _ in range(n)]
            relation = rng.choice([_LE, _LE, _LE, _LT, _EQ])
            slack = Fraction(1) if relation is _EQ else Fraction(rng.choice([8, 8, 8, 9, 9, 40]), 8)
            rows.append(_row(coeffs, relation, _dot(coeffs, map(_log, hidden)) + _log(slack)))
        system = LogSystem(n, tuple(rows))
        answer = find_point(system, budget)
        kinds[type(answer)] += 1
        if isinstance(answer, FarkasCertificate):
            assert _refutes(system, answer.row_multipliers)
        else:
            assert all(_holds(row, answer.values) for row in rows)
            maximize_many(system, [[rng.randint(-1, 1) for _ in range(n)] for _ in range(3)], budget)
    assert min(kinds.values()) >= 5


# --- The checks themselves ------------------------------------------------------------------------


def test_check_point_refuses_each_kind_of_violation() -> None:
    """Every condition of a solution is looked at."""
    ratio = _row([1, -1], _EQ, _log(Fraction(3, 2)))
    system = _system(2, _row([1, 1], _LE, _log(6)), _row([1, 0], _LT, _log(4)), ratio)
    assert check_point(system, LogPoint((_log(3), _LOG2)))
    assert not check_point(system, LogPoint((_log(Fraction(15, 4)), _log(Fraction(5, 2)))))  # x * y <= 6
    assert not check_point(system, LogPoint((_log(3), _log(1))))  # x == 3/2 * y, too large
    assert not check_point(system, LogPoint((_LOG2, _LOG2)))  # x == 3/2 * y, too small
    assert not check_point(system, LogPoint((_log(3),)))
    assert not check_point(system, LogPoint((_log(3), _LOG2, _ZERO)))
    strict = _system(2, _row([1, 0], _LT, _log(3)))
    assert not check_point(strict, LogPoint((_log(3), _LOG2)))
    assert check_point(_system(1), LogPoint((_ZERO,))) and not check_point(_system(1), LogPoint((-_LOG2,)))


def test_check_farkas_refuses_each_kind_of_flaw() -> None:
    """Every condition of a certificate is looked at."""

    def proves(system: LogSystem, *multipliers: int) -> bool:
        return check_farkas(system, FarkasCertificate(tuple(map(Fraction, multipliers))))

    # x * y <= 6, x >= 2, y >= 4, and z free of all three.
    base = _system(
        3, _row([1, 1, 0], _LE, _log(6)), _row([-1, 0, 0], _LE, -_LOG2), _row([0, -1, 0], _LE, -_log(4))
    )
    assert proves(base, 1, 1, 1) and proves(base, 5, 5, 5)
    assert not proves(base, 1, 1, 0)  # y stays, and 6/2 >= 1
    assert not proves(base, 1, 0, 2)  # the coefficient of y is negative
    assert not proves(base, 0, 0, 0)
    assert not proves(base, 1, 1) and not proves(base, 1, 1, 1, 0)
    assert not proves(base, -1, -1, -1)
    # Rows that only touch prove nothing unless a strict one takes part.
    touch = _system(1, _row([1], _LE, _log(3)), _row([-1], _LE, -_log(3)), _row([0], _LT, _LOG2))
    assert not proves(touch, 1, 1, 0) and not proves(touch, 1, 1, 1)
    strict = _system(1, _row([1], _LT, _log(3)), _row([-1], _LE, -_log(3)))
    assert proves(strict, 1, 1)
    # A negative multiplier is for equalities only.
    for relation, valid in ((_EQ, True), (_LE, False), (_LT, False)):
        assert proves(_system(1, _row([-1], relation, _LOG2)), -1) is valid
        assert proves(_system(1, _row([-1], relation, _LOG2)), 1) is False
        assert proves(_system(1, _row([0], relation, _LOG2)), -1) is valid


def test_check_ray_and_optimum_refuse_each_kind_of_flaw() -> None:
    """Every condition of a ray and of an optimum is looked at."""
    system = _system(3, _row([1, -1, 0], _LE, _log(5)), _row([0, 1, 0], _LT, _log(7)), _row([1, 0, -1], _EQ, _ZERO))
    start = LogPoint((_ZERO, _ZERO, _ZERO))
    free = _system(3, *(row for i, row in enumerate(system.rows) if i != 1))
    assert check_ray(free, (1, 0, 0), LogRay((1, 1, 1), start))
    assert not check_ray(system, (1, 0, 0), LogRay((1, 1, 1), start))  # leaves y < 7
    assert not check_ray(free, (1, 0, 0), LogRay((1, 1, 0), start))  # leaves x == z
    assert not check_ray(free, (0, 0, 1), LogRay((0, 1, 1), start))  # leaves x == z downwards
    assert not check_ray(free, (-1, 0, 0), LogRay((1, 1, 1), start))
    assert not check_ray(free, (1, -1, 0), LogRay((1, 1, 1), start))
    assert not check_ray(free, (-1, 0, 0), LogRay((-1, 0, -1), start))
    assert not check_ray(free, (1, 0, 0), LogRay((1, 1, 1), LogPoint((_LOG2, _ZERO, _ZERO))))
    assert not check_ray(free, (1, 0, 0), LogRay((1, 1), start)) and not check_ray(free, (1,), LogRay((1, 1, 1), start))

    best = maximize(system, (1, 0, 0))
    y = (Fraction(1), Fraction(1), Fraction(0))
    top = LogPoint((_log(35), _log(7), _log(35)))
    assert best == LogOptimum(_log(35), top, y) and check_optimum(system, (1, 0, 0), best)
    low = LogPoint((_log(5), _ZERO, _log(5)))
    assert not check_optimum(system, (1, 0, 0), LogOptimum(_log(5), low, y))
    assert not check_optimum(system, (1, 0, 0), LogOptimum(_log(35), low, y))
    assert not check_optimum(system, (1, 0, 0), LogOptimum(_log(5), low, (Fraction(1), Fraction(0), Fraction(0))))
    assert not check_optimum(system, (1, 0, 0), LogOptimum(_log(35), top, (Fraction(1), Fraction(1), Fraction(-1))))
    assert not check_optimum(system, (1, 0, 0), LogOptimum(_log(35), top, (Fraction(1), Fraction(1))))
    assert not check_optimum(system, (-1, 0, 0), LogOptimum(-_log(5), low, (Fraction(-1), Fraction(0), Fraction(0))))
    assert not check_optimum(system, (1, 0), best) and not check_optimum(free, (1, 0, 0), best)
    outside = LogPoint((_log(35), _log(14), _log(35)))  # the right value, but y <= 7 fails
    assert not check_optimum(system, (1, 0, 0), LogOptimum(_log(35), outside, y))


def test_wrong_simplex_answers_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the dictionary ever computed something wrong, the caller gets an error and no answer."""
    system = _system(1, _row([1], _LE, _log(3)), _row([-1], _LT, _ZERO))
    empty = _system(1, _row([1], _LT, _ZERO))
    with monkeypatch.context() as patch:
        patch.setattr(log_lp._Dictionary, "point", lambda self: LogPoint((_log(4),)))
        with pytest.raises(AssertionError):
            find_point(system)
    with monkeypatch.context() as patch:
        patch.setattr(log_lp._Dictionary, "make_feasible", lambda self: FarkasCertificate((Fraction(1), Fraction(1))))
        with pytest.raises(AssertionError):
            find_point(system)
    with monkeypatch.context() as patch:
        patch.setattr(log_lp._Dictionary, "make_feasible", lambda self: None)
        with pytest.raises(AssertionError):
            find_point(empty)
    wrong = LogOptimum(_LOG2, LogPoint((_LOG2,)), (Fraction(1), Fraction(0)))
    for answer in (wrong, (1,)):
        with monkeypatch.context() as patch:
            patch.setattr(log_lp._Dictionary, "maximize", lambda self, objective, answer=answer: answer)
            with pytest.raises(AssertionError):
                maximize(system, [1])


def test_denominators_stay_minors_of_the_matrix() -> None:
    """The integers of the dictionary are determinants, so they do not grow with the number of pivots."""
    rng = random.Random(7)
    n = 8
    rows = [_row([rng.choice([-1, 0, 1]) for _ in range(n)], _LE, _log(rng.randint(2, 40))) for _ in range(12)]
    dictionary = log_lp._Dictionary(LogSystem(n, tuple(rows)), StepBudget(_AMPLE))
    assert dictionary.make_feasible() is None
    dictionary.drop_epsilon()
    # Hadamard's bound for an 8 x 8 determinant with entries of size at most 1.
    bound = math.isqrt(n**n) + 1
    for _ in range(20):
        dictionary.maximize([rng.randint(-2, 2) for _ in range(n)])
        assert 1 <= dictionary.denom <= bound
        assert all(abs(v) <= bound for line in dictionary.lines for v in line[:n])

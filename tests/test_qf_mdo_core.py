"""Tests of the numbers inside the exact `QF_MDO` solver: roots, lengths, bounds, and the search on one line.

They cover `qf_mdo_system`, `qf_mdo_cells`, `qf_mdo_reduce`, `qf_mdo_positive` and the roots of `qf_mdo_ir`. Queries
that need long numbers check the answer and the number of steps, never the time. A `sat` answer is evaluated again
with exact integers, and an expected `unsat` can be checked by hand or by a loop.
"""

from __future__ import annotations

import itertools
import math
import operator
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction

import pytest
from experimental.tensor_nia import log_lp, qf_mdo_cells, qf_mdo_solver, qf_mdo_system
from experimental.tensor_nia.log_lp import BudgetExceeded, LogRow, LogSystem, RowRelation, StepBudget
from experimental.tensor_nia.qf_mdo_ir import (
    LogRational,
    MdoComparison,
    MdoConjunction,
    MdoDivisibility,
    MonomialTerm,
    SignClass,
    ceil_root,
    floor_root,
)
from experimental.tensor_nia.qf_mdo_positive import PositiveSolver
from experimental.tensor_nia.qf_mdo_reduce import Reducer, implied_rows
from experimental.tensor_nia.qf_mdo_solver import MdoLimits, MdoResult, MdoStage, MdoVerdict, solve_conjunction
from experimental.tensor_nia.qf_mdo_system import (
    LOG_ONE,
    OrderRow,
    PositiveSystem,
    PrimeRow,
    RatioRow,
    TightRows,
    divide_out,
    integer_bounds,
    strict_point,
)
from experimental.tensor_nia.smt_classifier import RelOp

_SAT, _UNSAT, _UNKNOWN = MdoVerdict.SAT, MdoVerdict.UNSAT, MdoVerdict.UNKNOWN
_LT, _LE, _EQ, _NE, _GE, _GT = RelOp.LT, RelOp.LE, RelOp.EQ, RelOp.NE, RelOp.GE, RelOp.GT
_COMPARE: Mapping[RelOp, Callable[[int, int], bool]] = {
    _LT: operator.lt, _LE: operator.le, _EQ: operator.eq, _NE: operator.ne, _GE: operator.ge, _GT: operator.gt,
}

# `(c, row, d)` states `c * prod x_i**row_i < d`, with the names of negative exponents on the right side.
_Row = tuple[int, tuple[int, ...], int]
_Literal = MdoComparison | MdoDivisibility


def _term(coeff: int = 1, **powers: int) -> MonomialTerm:
    """Write a product.

    Args:
        coeff: Coefficient.
        **powers: Exponent of each name.

    Returns:
        The product.
    """
    return MonomialTerm(coeff, tuple(sorted((name, e) for name, e in powers.items() if e)))


def _cmp(left: MonomialTerm | int, relation: RelOp, right: MonomialTerm | int) -> MdoComparison:
    """Write a comparison.

    Args:
        left: Product or constant.
        relation: Relation.
        right: Product or constant.

    Returns:
        The comparison.
    """
    sides = [MonomialTerm.const(side) if isinstance(side, int) else side for side in (left, right)]
    return MdoComparison(sides[0], relation, sides[1])


def _conjunction(literals: Sequence[_Literal], low: int = 1) -> MdoConjunction:
    """Join literals and a lower bound for every name.

    Args:
        literals: The literals.
        low: The bound.

    Returns:
        The conjunction.
    """
    names = tuple(sorted({name for literal in literals for name in literal.variables()}))
    bounds = [_cmp(_term(**{name: 1}), _GE, low) for name in names]
    return MdoConjunction(
        names,
        (*bounds, *(literal for literal in literals if isinstance(literal, MdoComparison))),
        tuple(literal for literal in literals if isinstance(literal, MdoDivisibility)),
    )


def _solve(
    literals: Sequence[_Literal], expected: MdoVerdict, low: int = 1, limits: MdoLimits | None = None
) -> MdoResult:
    """Solve a conjunction and check the answer.

    Args:
        literals: The literals.
        expected: The answer.
        low: Lower bound of every name.
        limits: Limits, or `None` for the default ones.

    Returns:
        The result.
    """
    system = _conjunction(literals, low)
    result = solve_conjunction(system, limits)
    assert result.verdict is expected, result.reason
    assert (result.model is not None) == (expected is _SAT)
    if result.model is not None:
        assert system.eval(result.model)
    return result


def _cone(rows: Sequence[_Row], relation: RelOp) -> list[_Literal]:
    """Write rows of exponents as comparisons over the names `x0`, `x1`, ...

    Args:
        rows: The rows.
        relation: Relation of all rows.

    Returns:
        The comparisons.
    """
    return [
        _cmp(
            _term(c, **{f"x{i}": max(e, 0) for i, e in enumerate(row)}),
            relation,
            _term(d, **{f"x{i}": max(-e, 0) for i, e in enumerate(row)}),
        )
        for c, row, d in rows
    ]


def _squares(name: str, count: int) -> tuple[list[_Literal], str]:
    """Define a chain of squares.

    Args:
        name: First name.
        count: Number of squarings.

    Returns:
        The equalities, and the name of the last square, which is the first name to the power `2**count`.
    """
    chain = [name, *(f"{name}{i:02d}" for i in range(count))]
    return [_cmp(_term(**{q: 1}), _EQ, _term(**{p: 2})) for p, q in itertools.pairwise(chain)], chain[-1]


def _arithmetic(steps: int = 10**6) -> PositiveSolver:
    """Start a solve with the default limits.

    Args:
        steps: Number of steps.

    Returns:
        The solver.
    """
    return PositiveSolver(StepBudget(steps), 4_000_000, 10_000)


class _Counted(int):
    """An integer that counts the divisions of itself and the reductions modulo itself."""

    divisions = 0

    def __floordiv__(self, other: int) -> int:
        """Divide and count.

        Args:
            other: Divisor.

        Returns:
            The quotient.
        """
        _Counted.divisions += 1
        return int(self) // other

    def __rshift__(self, other: int) -> _Counted:
        """Shift without losing the counter.

        Args:
            other: Number of bits.

        Returns:
            The shifted number.
        """
        return _Counted(int(self) >> other)

    def __rmod__(self, other: int) -> int:
        """Reduce a number and count.

        Args:
            other: The number.

        Returns:
            The remainder.
        """
        _Counted.divisions += 1
        return other % int(self)


# ------------------------------------------------------------------------------------------------------------
# Roots
# ------------------------------------------------------------------------------------------------------------


def _root_cases() -> Iterator[tuple[int, int]]:
    """List numbers and degrees where a root could be off by one.

    Yields:
        Pairs `(value, degree)`.
    """
    yield from itertools.product(range(3000), range(1, 13))
    for k in range(1, 200):
        for value in (2**k - 1, 2**k, 2**k + 1):
            near = {max(1, value.bit_length() + step) for step in (-2, -1, 0, 1, 2)}
            yield from ((value, degree) for degree in (3, 5, 7, 40, *near, 2**48))
    rng = random.Random(0)
    for _ in range(3000):
        root, degree = rng.getrandbits(rng.randint(1, 300)) + 2, rng.randint(2, 30)
        yield root**degree + rng.randint(-1, 1), degree
        yield rng.getrandbits(rng.randint(1, 2000)), rng.randint(1, 400)


def test_roots_are_exact() -> None:
    """`r**d <= v < (r + 1)**d` for the root rounded down, and `(s - 1)**d < v <= s**d` for the one rounded up."""
    for value, degree in _root_cases():
        root, above = floor_root(value, degree), ceil_root(value, degree)
        assert above in (root, root + 1), (value, degree)
        if degree > value.bit_length():
            # 1 <= v < 2**d without writing out 2**d.
            assert root == above - (value > 1) == min(value, 1), (value, degree)
            continue
        power = root**degree
        assert power <= value < (root + 1) ** degree, (value, degree)
        assert (above == root) == (power == value), (value, degree)


@pytest.mark.parametrize(
    ("bits", "degree"), [(40_100, 1_000), (100_300, 4_000), (60_000, 3), (60_100, 59_999), (30_000, 700), (50, 40)]
)
def test_a_root_needs_few_divisions(bits: int, degree: int) -> None:
    """From the next power of 2 a degree of 1,000 can need 600 rounds, and each one divides by a long power.

    Args:
        bits: Length of the number.
        degree: Degree of the root.
    """
    value = _Counted(3 ** int(bits / math.log2(3)))
    _Counted.divisions = 0
    root = floor_root(value, degree)
    # Each doubling of the digits takes up to three rounds.
    assert _Counted.divisions <= 3 * (bits // degree).bit_length()
    assert root**degree <= int(value) < (root + 1) ** degree


# ------------------------------------------------------------------------------------------------------------
# Bounds from logarithms
# ------------------------------------------------------------------------------------------------------------


def _logarithms() -> Iterator[LogRational]:
    """List logarithms of integers, of roots and of fractions.

    Yields:
        The logarithms.
    """
    rng = random.Random(1)
    for n in (*range(1, 60), 10**6, 2**70, 10**20 + 39):
        yield LogRational.from_fraction(Fraction(n))
        yield LogRational.from_int(n).scale(Fraction(rng.randint(1, 9), rng.randint(1, 5)))
    primes = (2, 3, 5, 7, 11, 13, 997, 1_000_003)
    for _ in range(1500):
        degree = rng.choice((1, 1, 2, 3, 7, 30))
        yield LogRational.from_prime_powers(
            {p: Fraction(rng.randint(-9, 9), degree) for p in rng.sample(primes, rng.randint(1, 3))}
        )


def test_an_enclosure_never_loses_an_integer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bounds from logarithms agree with the exact roots, or are wider.

    Args:
        monkeypatch: Pytest fixture.
    """
    exact, enclosed = _arithmetic(), _arithmetic()
    wider = 0
    for value in _logarithms():
        monkeypatch.setattr(qf_mdo_system, "_EXACT_BITS", 1 << 14)
        least, most = max(1, exact.ceil_exp(value)), exact.floor_exp(value)
        monkeypatch.setattr(qf_mdo_system, "_EXACT_BITS", -1)
        assert enclosed.ceil_exp(value) <= least, value
        assert enclosed.floor_exp(value) >= most, value
        wider += (enclosed.ceil_exp(value), enclosed.floor_exp(value)) != (least, most)
    # With 64 bits after the point the two differ only next to an integer.
    assert wider == 0


@pytest.mark.parametrize("bits", [126, 130, 132, 180])
def test_an_enclosure_next_to_an_integer_is_rounded_outward(bits: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """`(2**q / (2**q - 1))**(200/201)` is above 1 by less than the error of the logarithms.

    Args:
        bits: The exponent `q`.
        monkeypatch: Pytest fixture.
    """
    exact, enclosed = _arithmetic(steps=10**6), _arithmetic()
    below = exact.log(2**bits - 1)
    value = LogRational.from_prime_powers(
        {2: Fraction(200 * bits, 201), **{p: -e * Fraction(200, 201) for p, e in below.exponents}}
    )
    monkeypatch.setattr(qf_mdo_system, "_EXACT_BITS", 1 << 30)
    assert (exact.floor_exp(value), exact.ceil_exp(value)) == (1, 2)
    monkeypatch.setattr(qf_mdo_system, "_EXACT_BITS", -1)
    assert enclosed.floor_exp(value) >= 1
    assert enclosed.ceil_exp(value) <= 2


def test_a_root_of_a_long_power_is_bounded_without_the_power() -> None:
    """The root of degree 99,991 of a number of 6 million bits has 10 bits."""
    degree = 99_991
    value = LogRational.from_prime_powers(
        {2: Fraction(30 * degree + 1, degree), 3: Fraction(5 - 10 * degree, degree), 7: Fraction(-degree - 2, degree)}
    )
    arithmetic = _arithmetic(steps=100)
    # 2**30 / (3**10 * 7) is 2597.7, and the small terms change it by less than 0.1.
    assert (arithmetic.floor_exp(value), arithmetic.ceil_exp(value)) == (2597, 2598)
    with pytest.raises(BudgetExceeded, match="a bound may need"):
        arithmetic.root_ratio(value)


def test_a_bound_of_a_long_number_is_wide_but_not_wrong() -> None:
    """Of an integer part with 20,000 bits only the leading digits are computed when the power is too long."""
    arithmetic = PositiveSolver(StepBudget(10**6), 30_000, 10_000)
    value = LogRational.from_int(2).scale(Fraction(20_000 * 97 + 1, 97)) + LogRational.from_int(3)
    least, most = arithmetic.ceil_exp(value), arithmetic.floor_exp(value)
    assert least**97 <= 3**97 * 2 ** (20_000 * 97 + 1) <= (most + 1) ** 97
    assert most - least < most >> 2_000


# ------------------------------------------------------------------------------------------------------------
# Factors of constants
# ------------------------------------------------------------------------------------------------------------


def test_all_powers_of_a_divisor_are_removed() -> None:
    """`divide_out` agrees with dividing one factor at a time."""
    for divisor, exponent, rest in itertools.product((2, 3, 6, 1009), (*range(20), 31, 32, 33, 1000), (1, 5, 35)):
        assert divide_out(rest * divisor**exponent, divisor) == (rest, exponent)
    for value in range(1, 2000):
        rest, exponent = divide_out(value, 12)
        assert value == rest * 12**exponent
        assert rest % 12


def test_the_exponent_of_a_prime_in_a_product() -> None:
    """`divides_at_most` counts every factor, also those of a name with an exponent."""
    for prime, row, bound in itertools.product((2, 3), ((1, 0), (1, 2), (0, 3)), range(6)):
        option = PrimeRow(prime, row, bound)
        for x in itertools.product((1, 2, 3, 4, 6, 8, 9, 27, 48), repeat=2):
            divides_more = math.prod(v**a for v, a in zip(x, row, strict=True)) % prime ** (bound + 1) == 0
            assert qf_mdo_cells.divides_at_most(option, x) is not divides_more, (option, x)


@pytest.mark.parametrize(
    "powers",
    [
        {2: 2**18}, {2: 40_000, 3: 20_000, 5: 1}, {1009: 512}, {1_000_003: 60, 1_000_033: 50},
        {1009: 100, 1013: 90, 2**40 + 15: 1}, {1009: 1, 1013: 1}, {997: 768}, {2: 1, 2**31 - 1: 3},
        # The walk of Pollard's rho finds both primes at once, so the first factor is a composite number to a power.
        {1663: 2, 1723: 2}, {1031: 4, 2437: 4}, {1553: 2, 2179: 2, 2861: 2},
    ],
)
def test_high_powers_of_primes_are_factored(powers: Mapping[int, int]) -> None:
    """A prime factor is found once and not once for each time that it occurs.

    Args:
        powers: Exponent of each prime.
    """
    arithmetic = _arithmetic(steps=50_000)
    found = arithmetic.log(math.prod(p**e for p, e in powers.items()))
    assert dict(found.exponents) == dict(sorted(powers.items()))


def test_a_divisor_of_a_power_of_a_composite_number() -> None:
    """`x == 1723**2` and `y == 1663**2` need the exponent of every prime of the constant."""
    product = _cmp(_term(x=1, y=1), _EQ, (1663 * 1723) ** 2)
    _solve([product, MdoDivisibility(1723**2, _term(x=1))], _SAT)
    _solve([product, MdoDivisibility(1723**3, _term(x=1))], _UNSAT)


def _steps_per_reduction(n: int) -> float:
    """Factor a number in vain and compare the steps with the work.

    Args:
        n: Number without a small factor.

    Returns:
        Charged steps for each reduction modulo the number.
    """
    arithmetic = _arithmetic()
    _Counted.divisions = 0
    with pytest.raises(BudgetExceeded, match="was not factored in 2000 rounds"):
        arithmetic._factor_with_rho(_Counted(n), StepBudget(2_000))
    return arithmetic.budget.spent / _Counted.divisions


def test_factoring_is_charged_by_the_length_of_the_number() -> None:
    """Twenty times the length is 400 times the work, for the budget and for the rounds of the constant."""
    short = (2**61 - 1) * (2**89 - 1)
    long = (2**1279 - 1) * (2**2203 - 1)
    assert _steps_per_reduction(long) >= 100 * _steps_per_reduction(short)


@pytest.mark.parametrize(("digits", "steps"), [(300, 60_000), (1_000, 60_000), (4_000, 1_000)])
def test_a_long_constant_ends_at_a_limit(digits: int, steps: int) -> None:
    """The work of Pollard's rho and of the primality test on a long number uses up the rounds of its constant.

    Args:
        digits: Length of a constant without known factors.
        steps: Steps that are enough to give up.
    """
    constant = 7 * 10 ** (digits - 1) + 1
    result = _solve([_cmp(_term(x=1, y=1), _EQ, constant)], _UNKNOWN)
    assert result.stage is MdoStage.LIMIT
    assert "was not factored" in result.reason
    assert result.stats.steps <= steps


def test_a_power_of_a_medium_prime_is_a_constant_like_others() -> None:
    """`1009**512 * x == y*y` has the solution `x == 1`, and 1009 is just beyond the trial division."""
    result = _solve([_cmp(_term(1009**512, x=1), _EQ, _term(y=2))], _SAT)
    assert result.stats.steps <= 100_000


# ------------------------------------------------------------------------------------------------------------
# Long numbers and narrow cones
# ------------------------------------------------------------------------------------------------------------

_CONES: Mapping[str, tuple[Sequence[_Row], RelOp, int]] = {
    # The rows leave a cone of width 10**-7, which 10**8, 10**8 + 1, 1000 hits.
    "three names, exponents up to 9": (
        (
            (878, (-8, 9, -3), 803), (575, (-7, 5, -7), 797), (891, (-3, 4, -8), 493), (1, (1, -1, 0), 1),
            (1_048_575, (-8, 8, 0), 1_048_576),
        ),
        _LT, 1,
    ),
    # 6100, 10, 9999 is a solution, and the shift that Lemma 3.2 proves enough has 6 million bits.
    "three names, constants up to 4096": (
        (
            (290, (0, -3, -4), 93), (859, (-4, 3, 3), 633), (433, (1, 4, -5), 494), (1, (0, -4, 1), 1),
            (4095, (0, 4, -1), 4096),
        ),
        _LT, 1,
    ),
    "four names, constants of six digits": (
        (
            (588_240, (2, 1, -3, 0), 151_289), (489_853, (2, -3, -2, 3), 812_940), (206_927, (3, -2, 0, -1), 1_834_058),
            (527_977, (-2, -3, 2, 3), 1_787_541), (232_853, (-2, 1, 1, 0), 122_176),
        ),
        _LT, 1,
    ),
    # 3, 4, 2, 7, 5, 5, 3, 2 is a solution.
    "eight names, exponents up to 4": (
        (
            (1, (1, 2, 4, -1, -2, -1, 3, 0), 24), (1, (3, 1, -2, -1, -3, 2, -1, 3), 3),
            (1, (-1, 3, 0, -2, 0, 2, -2, 1), 3), (1, (-4, 1, -4, 3, -2, 1, 1, 0), 1),
            (1, (-1, 3, 2, 3, -4, -1, 2, 3), 675), (1, (0, -1, 4, -1, -1, 2, 0, -2), 1),
            (1, (-3, 2, -1, -2, 1, 0, 3, 1), 2), (1, (3, 3, 2, 2, -1, -4, -1, -2), 10),
            (1, (-4, 0, -3, 2, 2, -1, 4, -4), 2), (1, (2, -3, -3, -3, 1, 4, 2, 2), 6),
        ),
        _LE, 2,
    ),
    # 2, 2, 2, 4, 3, 7, 7, 4 is a solution. The bounds of a cofactor are roots of numbers of 6 million bits.
    "eight names, exponents up to 3": (
        (
            (1, (-1, 1, -2, 1, -3, 1, 2, -2), 1), (1, (1, -1, 1, 2, 1, -2, 0, 3), 126),
            (1, (1, 3, 3, -1, 2, 0, 0, -1), 73), (1, (1, 2, 1, 2, 0, 0, 2, -2), 785),
            (1, (1, 1, 2, 1, 1, 0, -1, 2), 439), (1, (-2, 0, 1, -1, 2, 1, -3, 3), 2),
            (1, (-3, 3, 1, -2, 3, -1, -2, 3), 1), (1, (-1, 0, 1, 3, 1, 2, -3, -1), 7),
            (1, (3, 0, 3, 1, 2, -2, 0, -2), 3), (1, (-3, -1, -3, 1, -2, 1, 3, 3), 534),
        ),
        _LE, 2,
    ),
}


@pytest.mark.parametrize("name", _CONES)
def test_narrow_cones_have_short_models(name: str) -> None:
    """A satisfiable cone is settled with small shifts, not with the powers that Lemma 3.2 or a vertex would need.

    Args:
        name: The cone.
    """
    rows, relation, low = _CONES[name]
    result = _solve(_cone(rows, relation), _SAT, low, MdoLimits(steps=400_000))
    assert result.model is not None
    assert max(value.bit_length() for value in result.model.values()) <= 1_000


@pytest.mark.parametrize("degree", [256, 4096])
def test_a_window_of_a_high_power(degree: int) -> None:
    """`x == 3` and any odd `y` between `x**d / 2` and `2 * x**d / 3` is a solution.

    Args:
        degree: The degree `d`.
    """
    query: list[_Literal] = [
        _cmp(_term(x=degree), _LT, _term(2, y=1)), _cmp(_term(3, y=1), _LT, _term(2, x=degree)),
        MdoDivisibility(3, _term(x=1)), MdoDivisibility(2, _term(y=1), negated=True),
    ]
    assert _solve(query, _SAT).stats.steps <= 20_000


@pytest.mark.parametrize("count", [4, 32, 48])
def test_a_degree_above_the_length_of_the_bound(count: int) -> None:
    """`x >= 2` and `x**(2**k) <= 1000` is refuted without the number `2**(2**k)`.

    Args:
        count: The number `k` of squarings.
    """
    squares, last = _squares("x", count)
    result = _solve([*squares, _cmp(_term(x=1), _GE, 2), _cmp(_term(**{last: 1}), _LE, 1000)], _UNSAT)
    assert result.stats.steps <= 1_000


def test_a_root_of_a_high_degree_of_a_long_number() -> None:
    """`x**(2**14)` against `3**(2**18 - 1)` needs one root of degree 16,384 of a number of 415,000 bits."""
    squares, last = _squares("x", 14)
    result = _solve([*squares, _cmp(_term(x=1), _GE, 2), _cmp(_term(**{last: 1}), _LE, 3 ** (2**18 - 1))], _SAT)
    assert result.stats.steps <= 200_000


def test_a_long_value_on_a_line_is_a_limit() -> None:
    """`x**1024 == y**3` with `x >= 2` has the smallest solution `y == 2**1024`, which is too long here."""
    squares, last = _squares("x", 10)
    query = [*squares, _cmp(_term(**{last: 1}), _EQ, _term(y=3)), _cmp(_term(x=1), _GE, 2)]
    result = _solve(query, _UNKNOWN, limits=MdoLimits(model_bits=1_000))
    assert result.stage is MdoStage.LIMIT
    # The line refuses y before it is written out, and before `x**1024 == 2**3072` is looked at.
    assert "a value may need 1025 bits" in result.reason
    _solve(query, _SAT, limits=MdoLimits(model_bits=10_000))


def test_a_start_value_that_is_too_long_ends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shift of 100 bits does not fit into the limit, but the smaller one of the lemma does.

    Args:
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(qf_mdo_cells, "_SMALL_SHIFTS", (2**100,))
    query = [_cmp(_term(x=1), _GT, _term(2, y=1)), _cmp(_term(x=1), _LT, _term(5, y=1)), _cmp(_term(y=1), _GE, 2)]
    _solve(query, _SAT, limits=MdoLimits(model_bits=90))


@pytest.mark.parametrize(
    ("literals", "bits", "reason"),
    [
        (
            [
                MdoDivisibility(2**1100, _term(x=1)), _cmp(_term(x=4000), _NE, _term(w=1, y=1)),
                _cmp(_term(w=1), _LE, 3),
            ],
            4_000_000,
            "a value may need 4404000 bits",
        ),
        (
            [
                _cmp(_term(a=1, b=1), _EQ, _term(c=1, d=1)), MdoDivisibility(4, _term(a=1), negated=True),
                MdoDivisibility(3, _term(a=1), negated=True), _cmp(_term(a=1), _GE, 8), _cmp(_term(a=1), _LE, 10),
            ],
            5,
            "a bound may need 6 bits",
        ),
    ],
)
def test_cofactors_without_an_order_row_may_be_too_long(
    literals: Sequence[_Literal], bits: int, reason: str
) -> None:
    """Every candidate is too long, and no order row limits the cofactors. That is a limit and no error.

    Args:
        literals: The query.
        bits: Longest integer.
        reason: Start of the reason.
    """
    result = _solve(literals, _UNKNOWN, limits=MdoLimits(model_bits=bits))
    assert result.stage is MdoStage.LIMIT
    assert result.reason.startswith(reason)


# ------------------------------------------------------------------------------------------------------------
# One free cofactor
# ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("top", "excluded", "expected"),
    [(256, 256, _UNSAT), (317, 317, _UNSAT), (400, 400, _UNSAT), (400, 399, _SAT), (601, 600, _SAT), (300, 205, _SAT)],
)
def test_a_line_sees_past_every_disequality(top: int, excluded: int, expected: MdoVerdict) -> None:
    """`1 <= x <= n` without the first `k` values is decided on one line, without a split.

    Args:
        top: The bound `n`.
        excluded: The number `k` of values.
        expected: The answer.
    """
    query = [_cmp(_term(x=1), _LE, top), *(_cmp(_term(x=1), _NE, n) for n in range(1, excluded + 1))]
    result = _solve(query, expected)
    assert (result.stats.cells, result.stats.splits) == (1, 0)
    # One comparison for each value and each disequality before the one that breaks, 16 of them for a step.
    assert excluded * excluded // 16 <= result.stats.steps <= 1000 + 2 * excluded * excluded // 16


def test_a_line_leaves_only_choices_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """5 and 7 are excluded and 6 fails because of `6 !| x`, and only the last of these conditions is split.

    Args:
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(qf_mdo_cells, "_LINE_VALUES", 1)
    query: list[_Literal] = [_not_divides(6, _term(x=1)), _cmp(_term(x=1), _GE, 5)]
    query += [_cmp(_term(x=1), _NE, n) for n in (5, 7)]
    assert _solve(query, _SAT).stats.splits == 1
    assert _solve([*query, _cmp(_term(x=1), _LE, 6)], _UNSAT).stats.splits == 0


def test_every_comparison_of_a_power_with_a_constant() -> None:
    """`c * x**k (op) d` and `d (op) c * x**k` hold at `x == n` exactly when Python says so.

    The two bounds `x <= n` and `x >= n` make every rounded bound matter at the value next to it.
    """
    for coeff, power, constant in itertools.product(range(1, 6), range(1, 4), range(31)):
        for relation, value in itertools.product(RelOp, range(1, 5)):
            left = coeff * value**power
            point = [_cmp(_term(x=1), _LE, value), _cmp(_term(x=1), _GE, value)]
            for sides, holds in (
                ((_term(coeff, x=power), constant), _COMPARE[relation](left, constant)),
                ((constant, _term(coeff, x=power)), _COMPARE[relation](constant, left)),
            ):
                system = MdoConjunction(("x",), (*point, _cmp(sides[0], relation, sides[1])), ())
                assert solve_conjunction(system).verdict is (_SAT if holds else _UNSAT), (system, value)


# ------------------------------------------------------------------------------------------------------------
# Rows that hold for integers only
# ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("modulus", "names"), [(512, 4), (720_720, 5), (720_720, 9)])
def test_a_positive_multiple_is_at_least_the_modulus(modulus: int, names: int) -> None:
    """`d | t` and `t < d` contradict each other for a product `t`, without spreading the primes over its factors.

    Args:
        modulus: The number `d`.
        names: Number of factors of `t`.
    """
    product = _term(**{f"x{i}": 1 for i in range(names)})
    multiple = MdoDivisibility(modulus, product)
    assert _solve([multiple, _cmp(product, _LT, modulus)], _UNSAT).stats.steps <= 200
    model = _solve([multiple, _cmp(product, _LE, modulus)], _SAT).model
    assert model is not None
    assert math.prod(model.values()) == modulus


def test_the_square_of_a_product_and_its_divisor() -> None:
    """`8 | (x*y)**2` says `4 | x*y`, so `x*y >= 4`."""
    multiple = MdoDivisibility(8, _term(x=2, y=2))
    small = _cmp(_term(z=1), _LE, 1)
    assert _solve([multiple, small, _cmp(_term(x=1, y=1), _LE, _term(3, z=1))], _UNSAT).stats.cells == 0
    _solve([multiple, small, _cmp(_term(x=1, y=1), _LE, _term(4, z=1))], _SAT)


@pytest.mark.parametrize("pairs", [1, 2, 5])
@pytest.mark.parametrize("top", [8, 50])
def test_bounded_strict_rows_give_a_ratio(pairs: int, top: int) -> None:
    """`a < b <= n` gives `a/b <= (n - 1)/n`, so products of such ratios with one of 101/100 stay below 1.

    Args:
        pairs: Number of pairs `a < b`.
        top: The bound `n`.
    """
    lower, upper = [f"a{i}" for i in range(pairs + 1)], [f"b{i}" for i in range(pairs + 1)]
    query = [
        _cmp(_term(**dict.fromkeys(lower, 1)), _EQ, _term(**dict.fromkeys(upper, 1))),
        _cmp(_term(100, **{lower[-1]: 1}), _LE, _term(101, **{upper[-1]: 1})),
    ]
    for a, b in zip(lower[:-1], upper[:-1], strict=True):
        query += [_cmp(_term(**{a: 1}), _LT, _term(**{b: 1})), _cmp(_term(**{b: 1}), _LE, top)]
    assert _solve(query, _UNSAT).stats.steps <= 200


@pytest.mark.parametrize(("top", "expected"), [(99, _UNSAT), (100, _UNSAT), (101, _SAT), (150, _SAT)])
def test_the_ratio_of_bounded_names_is_not_too_strong(top: int, expected: MdoVerdict) -> None:
    """`100*b <= 101*a` with `a < b` has the first solution 100 and 101.

    Args:
        top: Upper bound of `b`.
        expected: The answer.
    """
    query = [_cmp(_term(100, b=1), _LE, _term(101, a=1)), _cmp(_term(a=1), _LT, _term(b=1)), _cmp(_term(b=1), _LE, top)]
    # The third name keeps the three rows together with one that a linear program has to look at.
    _solve([*query, _cmp(_term(c=1), _LT, _term(a=1))], expected)


def test_ratios_from_bounds_of_the_smaller_names() -> None:
    """`a < b <= 2*a` and `a <= 49` give `b <= 98` and `a/b <= 49/50`, so no `a2/b2 <= 101/100` makes up for two."""
    query = [
        _cmp(_term(a0=1, a1=1, a2=1), _EQ, _term(b0=1, b1=1, b2=1)), _cmp(_term(100, a2=1), _LE, _term(101, b2=1))
    ]
    for a, b in (("a0", "b0"), ("a1", "b1")):
        query += [
            _cmp(_term(**{a: 1}), _LT, _term(**{b: 1})), _cmp(_term(**{b: 1}), _LE, _term(2, **{a: 1})),
            _cmp(_term(**{a: 1}), _LE, 49),
        ]
    assert _solve(query, _UNSAT).stats.steps <= 500


def _chain(names: int, top: int) -> list[_Literal]:
    """State that names increase strictly up to a bound.

    Args:
        names: Number of names.
        top: Largest value of the last one.

    Returns:
        The comparisons.
    """
    chain = [_term(**{f"x{i:03d}": 1}) for i in range(names)]
    return [*(_cmp(p, _LT, q) for p, q in itertools.pairwise(chain)), _cmp(chain[-1], _LE, top)]


@pytest.mark.parametrize(
    ("names", "top", "expected", "steps"),
    [(40, 39, _UNSAT, 1_000), (40, 40, _SAT, 20_000), (300, 299, _UNSAT, 50_000), (100, 10**9, _SAT, 20_000)],
)
def test_a_chain_of_strict_orders(names: int, top: int, expected: MdoVerdict, steps: int) -> None:
    """Names with `1 <= x000 < x001 < ... <= top` need as many values. Real numbers of any size fit into the chain.

    Args:
        names: Number of names.
        top: Largest value of the last one.
        expected: The answer.
        steps: Largest number of steps.
    """
    assert _solve(_chain(names, top), expected).stats.steps <= steps


def test_integer_bounds_keep_every_solution() -> None:
    """Compare the bounds with all small solutions of random order rows and moduli."""
    rng = random.Random(3)
    empty = tight = 0
    for _ in range(1500):
        size = rng.randint(1, 3)
        cap = (200, 14, 8)[size - 1]
        moduli = [rng.choice((1, 1, 2, 6)) for _ in range(size)]
        order = [
            OrderRow(
                tuple(rng.choice((-2, -1, -1, 0, 1, 1, 2)) for _ in range(size)),
                LogRational.from_fraction(Fraction(rng.randint(1, 20), rng.randint(1, 20))),
                rng.random() < 0.6,
            )
            for _ in range(rng.randint(1, 4))
        ]
        arithmetic = _arithmetic()
        points = [
            x
            for x in itertools.product(range(1, cap + 1), repeat=size)
            if all(math.gcd(v, m) == 1 for v, m in zip(x, moduli, strict=True))
            and all(arithmetic.compare(row.row, row.value, x) < (0 if row.strict else 1) for row in order)
        ]
        bounds = integer_bounds(arithmetic, order, moduli)
        if bounds is None:
            assert not points, (order, moduli)
            empty += 1
            continue
        for i, (least, most) in enumerate(zip(*bounds, strict=True)):
            values = {x[i] for x in points}
            assert not values or least <= min(values), (order, moduli, i)
            assert not values or most is None or max(values) <= most, (order, moduli, i)
            tight += least > 1 and least in values
            tight += most is not None and most in values
    assert min(empty, tight) > 200


def test_integer_bounds_stop() -> None:
    """Each pass over `x < y` and `y < x` raises the bounds by 1, and a pass for each name is enough."""
    log = LogRational.from_int
    arithmetic = _arithmetic()
    assert integer_bounds(arithmetic, [OrderRow((1, -1), LOG_ONE, True), OrderRow((-1, 1), LOG_ONE, True)], [1, 1]) == (
        [5, 4], [None, None]
    )
    chain = [
        OrderRow((1, -1, 0), LOG_ONE, True), OrderRow((0, 1, -1), LOG_ONE, True), OrderRow((0, 0, 1), log(4), False)
    ]
    assert integer_bounds(arithmetic, chain, [1, 1, 1]) == ([1, 2, 3], [2, 3, 4])
    assert integer_bounds(arithmetic, chain, [1, 2, 6]) is None
    # A row with a very long number is left out.
    assert integer_bounds(arithmetic, [OrderRow((-1,), -LogRational.from_prime_powers({2: 5000}), False)], [1]) == (
        [1], [None]
    )


def test_integer_bounds_leave_out_long_products() -> None:
    """`x_i <= 2**500` bounds `y < x_0 * x_1 * ...` for two names only. The product of 50 bounds has 25,000 bits."""
    for names, top in ((2, 2**1000 - 1), (50, None)):
        units = [tuple(int(i == j) for i in range(names + 1)) for j in range(names)]
        order = [OrderRow(unit, LogRational.from_prime_powers({2: 500}), False) for unit in units]
        order.append(OrderRow((*[-1] * names, 1), LOG_ONE, True))
        bounds = integer_bounds(_arithmetic(), order, [1] * (names + 1))
        assert bounds == ([1] * (names + 1), [*[2**500] * names, top])


@pytest.mark.parametrize(("names", "top", "rows"), [(100, 2**500, 3), (150, 2**64, 20), (100, 2, 20)])
def test_products_of_many_bounded_names(names: int, top: int, rows: int) -> None:
    """Only `a < b < c < a` is contradictory, and the products of a hundred names beside it take no long time.

    Args:
        names: Number of names.
        top: Upper bound of each.
        rows: Number of products. Each leaves out one name.
    """
    wide = [f"x{i:03d}" for i in range(names)]
    query = [_cmp(_product(name), _LE, top) for name in wide]
    query += [_cmp(_product(p), _LT, _product(q)) for p, q in ("ab", "bc", "ca")]
    for j in range(rows):
        query.append(_cmp(_product("abc"[j % 3], f"z{j}"), _LT, _product(*wide[:j], *wide[j + 1 :])))
    assert _solve(query, _UNSAT).stats.steps <= 100_000


def test_implied_rows_hold_at_every_solution() -> None:
    """Compare the rows that follow for integers with all small solutions of random systems."""
    rng = random.Random(2)
    ratios = divisors = tight = named = 0
    for _ in range(400):
        size = rng.randint(2, 3)
        cap = 12 if size == 2 else 7
        orders = [
            OrderRow(
                tuple(rng.choice((-2, -1, -1, 0, 1, 1, 2)) for _ in range(size)),
                LogRational.from_fraction(Fraction(rng.randint(1, 9), rng.randint(1, 9))),
                rng.random() < 0.8,
            )
            for _ in range(rng.randint(1, 2))
        ]
        bare = PositiveSystem(size, inequalities=tuple(order for order in orders if any(order.row)))
        # Bounds of the products that occur on the right side of a strict row.
        for order in list(orders):
            right = tuple(max(0, -a) for a in order.row)
            divisor = math.gcd(*right) or 1
            top = LogRational.from_int(rng.randint(1, 20))
            orders.append(OrderRow(tuple(a // divisor for a in right), top, rng.random() < 0.3))
        lower = [
            PrimeRow(rng.choice((2, 2, 3, 5)), tuple(rng.randint(0, 2) for _ in range(size)), rng.randint(0, 4))
            for _ in range(rng.randint(0, 3))
        ]
        system = PositiveSystem(
            size, inequalities=tuple(order for order in orders if any(order.row)), lower=tuple(lower)
        )
        arithmetic = _arithmetic()
        rows = implied_rows(arithmetic, system)
        # The values below are at most `cap`, which takes the place of these bounds.
        bounded = implied_rows(arithmetic, bare, [cap] * size)
        named += len(bounded)
        rows += bounded
        for x in itertools.product(range(1, cap + 1), repeat=size):
            if not all(
                arithmetic.compare(order.row, order.value, x) < (0 if order.strict else 1)
                for order in system.inequalities
            ):
                continue
            if any(math.prod(v**a for v, a in zip(x, low.row, strict=True)) % low.prime**low.bound for low in lower):
                continue
            for row in rows:
                sign = arithmetic.compare([int(a) for a in row.coeffs], row.rhs, x)
                assert sign <= 0, (system, row, x)
                tight += sign == 0
        divisors += sum(max(row.coeffs) <= 0 for row in rows)
        ratios += sum(max(row.coeffs) > 0 for row in rows)
    assert min(ratios, divisors, tight, named) > 100


def test_the_rows_that_are_implied() -> None:
    """The strongest constant is taken for each rule, and very large bounds are left alone."""
    log = LogRational.from_int
    lower = (PrimeRow(2, (1, 1), 2), PrimeRow(3, (2, 2), 3), PrimeRow(5, (1, 0), 0))
    assert implied_rows(_arithmetic(), PositiveSystem(2, lower=lower)) == [LogRow((-1, -1), -log(36), RowRelation.LE)]

    def tightened(value: LogRational, top: LogRational, strict: bool = True) -> list[LogRow]:
        """Find what follows from `x < value * y**2` and `y <= top`.

        Args:
            value: Logarithm of the ratio.
            top: Logarithm of the bound.
            strict: Whether the first row is strict.

        Returns:
            The rows.
        """
        orders = (OrderRow((1, -2), value, strict), OrderRow((0, 1), top, False))
        return implied_rows(_arithmetic(), PositiveSystem(2, inequalities=orders))

    ratio = LogRational.from_fraction(Fraction(3, 5))
    # 5*x < 3*y**2 <= 3 * 7**2 == 147.
    assert tightened(ratio, log(7)) == [LogRow((1, -2), ratio + log(146) - log(147), RowRelation.LE)]
    assert tightened(ratio, log(7), strict=False) == []
    # The same bound of the name `y` without an order row for it.
    alone = PositiveSystem(2, inequalities=(OrderRow((1, -2), ratio, True),))
    assert implied_rows(_arithmetic(), alone, [None, 7]) == tightened(ratio, log(7))
    assert implied_rows(_arithmetic(), alone, [7, None]) == implied_rows(_arithmetic(), alone) == []
    # z < x * y**2 <= 3 * 5**2.
    product = PositiveSystem(3, inequalities=(OrderRow((-1, -2, 1), LOG_ONE, True),))
    expected = LogRow((-1, -2, 1), log(74) - log(75), RowRelation.LE)
    assert implied_rows(_arithmetic(), product, [3, 5, None]) == [expected]
    assert implied_rows(_arithmetic(), product, [3, None, None]) == []
    assert tightened(LOG_ONE, log(1)) == []
    assert tightened(LOG_ONE, log(1000)) == []
    assert len(tightened(LOG_ONE, log(999))) == 1
    # A strict bound, and one that is not the logarithm of an integer, count as well.
    orders = (OrderRow((1, -1), LOG_ONE, True), OrderRow((0, 1), LogRational.from_fraction(Fraction(15, 2)), True))
    assert implied_rows(_arithmetic(), PositiveSystem(2, inequalities=orders)) == [
        LogRow((1, -1), log(6) - log(7), RowRelation.LE)
    ]


def test_tight_rows_of_a_system_without_a_solution() -> None:
    """`u <= 0` and `u < 0` have no solution, but the certificate uses the first row only and calls it tight."""
    closed, strict = OrderRow((1,), LOG_ONE, False), OrderRow((1,), LOG_ONE, True)
    assert strict_point(1, (), [closed, strict], StepBudget(100)) == TightRows(frozenset({0}), frozenset({0}))
    assert strict_point(1, (), [strict], StepBudget(100)) is None


def test_equalities_are_subtracted_with_their_constants() -> None:
    """At a solution of the equalities, the ratio of a power product and its constant does not change."""
    rng = random.Random(5)
    fixed = 0
    for _ in range(300):
        size = rng.randint(2, 4)
        point = [LogRational.from_int(rng.randint(1, 12)) for _ in range(size)]

        def value(row: Mapping[int, Fraction | int], point: Sequence[LogRational] = point) -> LogRational:
            """Compute the logarithm of a power product at the solution.

            Args:
                row: Exponent of each name.
                point: Logarithms of the names.

            Returns:
                The logarithm.
            """
            return sum((point[i].scale(a) for i, a in row.items()), LOG_ONE)

        rows = [tuple(rng.randint(-3, 3) for _ in range(size)) for _ in range(rng.randint(1, 3))]
        reducer = Reducer(
            _arithmetic(), PositiveSystem(size, tuple(RatioRow(row, value(dict(enumerate(row)))) for row in rows))
        )
        reducer._eliminate()
        row, constant = tuple(rng.randint(-3, 3) for _ in range(size)), LogRational.from_int(rng.randint(1, 9))
        names, left = reducer._eliminated(RatioRow(row, constant))
        assert left - value(names) == constant - value(dict(enumerate(row))), (point, rows, row)
        assert not any(name == pivot for name in names for pivot, _, _ in reducer._echelon)
        fixed += not names
    assert fixed > 50


# ------------------------------------------------------------------------------------------------------------
# Steps
# ------------------------------------------------------------------------------------------------------------


def test_a_linear_program_is_charged_by_its_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """The steps grow with the entries that the pivots change, and with the numbers that the check of an answer reads.

    Args:
        monkeypatch: Pytest fixture.
    """
    pivot = log_lp._Dictionary._pivot
    changed = 0

    def counted(self: log_lp._Dictionary, r: int, c: int) -> None:
        """Count the entries of the lines that a pivot replaces.

        Args:
            self: The dictionary.
            r: Line of the variable that leaves the basis.
            c: Column of the variable that enters it.
        """
        nonlocal changed
        before = list(self.lines)
        pivot(self, r, c)
        changed += sum(len(new) for old, new in zip(before, self.lines, strict=True) if new is not old)

    monkeypatch.setattr(log_lp._Dictionary, "_pivot", counted)
    rng = random.Random(4)
    size = 30
    order = [
        OrderRow(tuple(rng.randint(-3, 2) for _ in range(size)), LogRational.from_int(rng.randint(1, 50)), True)
        for _ in range(60)
    ]
    positive = [LogRow(tuple(-int(i == j) for i in range(size)), LOG_ONE, RowRelation.LT) for j in range(size)]
    program = LogSystem(size, (*(LogRow(row.row, row.value, RowRelation.LT) for row in order), *positive))
    pivots = StepBudget(10**6)
    log_lp.find_point(program, pivots)
    assert changed > 10**4
    assert pivots.spent >= changed // 1_000
    whole = StepBudget(10**6)
    assert strict_point(size, [], order, whole) is not None
    assert whole.spent >= pivots.spent + sum(sum(map(bool, row.row)) for row in order) // 10


def test_a_pivot_is_charged_by_the_length_of_the_numbers() -> None:
    """Products of numbers with 1,000 bits take about 80 times as long as those of short ones."""
    spent = []
    for bits in (2, 1_000):
        rng = random.Random(6)
        rows = [LogRow(tuple(-int(i == j) for i in range(10)), LOG_ONE, RowRelation.LT) for j in range(10)]
        rows += [
            LogRow(tuple(rng.randint(-3 << bits, 2 << bits) for _ in range(10)), LOG_ONE, RowRelation.LT)
            for _ in range(20)
        ]
        budget = StepBudget(10**6)
        log_lp.find_point(LogSystem(10, tuple(rows)), budget)
        spent.append(budget.spent)
    assert spent[1] >= 20 * spent[0]


@pytest.mark.parametrize(("forward", "steps"), [(True, 3_000), (False, 8_000)])
def test_definitions_are_replaced_in_one_sweep(forward: bool, steps: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows are not read again after each of 300 definitions, whatever their order.

    Args:
        forward: Whether a name is defined before its square.
        steps: Least number of steps.
        monkeypatch: Pytest fixture.
    """
    reduce = Reducer._reduce_equalities
    sweeps = 0

    def counted(self: Reducer) -> bool:
        """Count the sweeps.

        Args:
            self: The reducer.

        Returns:
            The answer of the method.
        """
        nonlocal sweeps
        sweeps += 1
        return reduce(self)

    monkeypatch.setattr(Reducer, "_reduce_equalities", counted)
    chain, last = _squares("x", 300)
    result = _solve([*(chain if forward else reversed(chain)), _cmp(_term(**{last: 1}), _LE, 9)], _SAT)
    assert result.model is not None and set(result.model.values()) == {1}
    assert sweeps <= 5
    # Rows with one entry for each name change with each definition.
    assert result.stats.steps >= steps


def test_every_pass_of_the_sign_propagation_is_charged() -> None:
    """`x >= 1` reaches one more square in each pass when the squares are defined in the wrong order."""
    chain, last = _squares("x", 300)
    literals = [*reversed(chain), _cmp(_term(x=1), _GE, 1)]
    names = tuple(sorted({name for literal in literals for name in literal.variables()}))
    budget = StepBudget(10**6)
    found = qf_mdo_solver._Conjunctions(budget, MdoLimits())._signs(literals, names)
    assert found.signs[last] is SignClass.POSITIVE
    assert found.passes >= 300
    assert budget.spent >= 300 * 300 // 20


# ------------------------------------------------------------------------------------------------------------
# Bookkeeping of the search
# ------------------------------------------------------------------------------------------------------------


def _product(*names: str, coeff: int = 1) -> MonomialTerm:
    """Multiply names, which may repeat.

    Args:
        *names: The names.
        coeff: Coefficient.

    Returns:
        The product.
    """
    return _term(coeff, **{name: names.count(name) for name in names})


def _not_divides(modulus: int, term: MonomialTerm) -> MdoDivisibility:
    """Write a non-divisibility.

    Args:
        modulus: The modulus.
        term: The product that it does not divide.

    Returns:
        The literal.
    """
    return MdoDivisibility(modulus, term, negated=True)


_PINS: Mapping[str, tuple[Sequence[_Literal], MdoVerdict]] = {
    # a, b, c = 4, 1, 4: a fixed cofactor of 2 uses up the exponent of 2 once and not twice.
    "exponents of a fixed cofactor": (
        [
            _cmp(_product("b", "c", "c"), _GE, 15), _cmp(_product("b", "c", "c"), _LT, 19),
            _cmp(_product("b", "c"), _LE, _product("a", "c")), _cmp(_product("a"), _LE, _product("c")),
            _not_divides(12, _product("c", "c", coeff=2)),
        ],
        _SAT,
    ),
    # a, b, d, e = 1, 1, 1, 2: the value 2 of a cofactor belongs to the base.
    "a cofactor of two": (
        [
            _cmp(_product("a"), _LT, _product("b", "b", coeff=2)), _cmp(_product("a", "b", "e", "e"), _LT, 8),
            _cmp(_product("a", "d", "e"), _GT, _product("a", "a", "d")), _not_divides(6, _product("d", "e")),
        ],
        _SAT,
    ),
    "the largest value of a bounded cofactor": (
        [
            _cmp(_product("b", "b", "c"), _GT, 1_000_003), _cmp(_product("b", "b", "c"), _LT, 1_000_006),
            _cmp(_product("b"), _LE, _product("a", coeff=2)),
            _cmp(_product("c"), _LT, _product("b", "b", coeff=3)),
            MdoDivisibility(6, _product("a", "a", "b", "c")),
        ],
        _SAT,
    ),
    # a, b, c = 2, 1, 1: a disequality is compared with what the fixed cofactor leaves of its constant.
    "a disequality after a fixed cofactor": (
        [
            _cmp(_product("a", "a", "c"), _LE, 36), _cmp(_product("c"), _NE, 2), _cmp(_product("a"), _NE, 1),
            _cmp(_product("b"), _NE, _product("a", coeff=23)),
        ],
        _SAT,
    ),
    # u, w, x, y = 5, 6, 1, 1: u != y needs a prime other than 2 and 3, which the joint query does not know.
    "a disequality for a fresh prime": (
        [
            MdoDivisibility(6, _product("w", "x")), _not_divides(6, _product("x", "y")),
            _not_divides(2, _product("u", "y")), _not_divides(3, _product("u", "y")),
            _cmp(_product("u"), _NE, _product("y")),
        ],
        _SAT,
    ),
    # x == 2*y leaves only 3 of the two primes of 6, so y == 4.
    "a choice with one option left": (
        [
            _cmp(_product("x"), _EQ, _product("y", coeff=2)), _not_divides(6, _product("x")),
            _cmp(_product("y"), _GE, 3), _cmp(_product("y"), _LE, 4),
        ],
        _SAT,
    ),
    "the root of a disequality": (
        [_cmp(_product("x"), _GE, 2), _cmp(_product("x"), _LE, 3), _cmp(_product("x", "x"), _NE, 4)], _SAT,
    ),
    "the roots of two disequalities": (
        [
            _cmp(_product("x"), _GE, 2), _cmp(_product("x"), _LE, 3), _cmp(_product("x", "x"), _NE, 4),
            _cmp(_product("x", "x"), _NE, 9),
        ],
        _UNSAT,
    ),
    # 1022117 == 1009 * 1013 is just above 1,000,000.
    "a product of two primes above a thousand": (
        [_cmp(_product("x", "y"), _EQ, 1_022_117), _cmp(_product("x"), _GE, 2), _cmp(_product("y"), _GE, 2)], _SAT,
    ),
    "the exponent of a name in a choice": (
        [
            _cmp(_product("x", "y"), _GE, 6), _cmp(_product("x", "y"), _LE, 7),
            _not_divides(36, _product("w", "y", "y")), _cmp(_product("y"), _GE, 2), _cmp(_product("y"), _LE, 6),
        ],
        _SAT,
    ),
    "a cube between two bounds": (
        [_cmp(_product("x", "x", "x"), _GE, 77), _cmp(_product("x", "x", "x"), _LT, 154)], _SAT,
    ),
    # x == y == 1: the rounded bound of x*x is attained.
    "a rounded bound is not strict": (
        [_cmp(_product("x", "x", coeff=2), _LT, _product("y", coeff=3)), _cmp(_product("y"), _LE, 1)], _SAT,
    ),
    "names above the primes that are looked for": (
        [
            _cmp(_product("x"), _GE, 2**50), _cmp(_product("y"), _GE, 2**50), _cmp(_product("x"), _NE, _product("y")),
            _cmp(_product("x"), _LE, _product("y", coeff=2)),
        ],
        _SAT,
    ),
    # a, b, c, d = 3, 2, 2, 6: 3 is forbidden for the cofactor of c only.
    "the modulus of each cofactor": (
        [
            _cmp(_product("a", "c", "c"), _EQ, _product("b", "d")), _cmp(_product("a"), _LE, 6),
            _cmp(_product("d"), _LT, _product("c", "c", coeff=2)),
            _cmp(_product("a", "a", coeff=2), _LE, _product("d", "d", coeff=3)), _cmp(_product("b"), _LT, 4),
            _cmp(_product("d"), _LE, 6), _cmp(_product("c"), _LT, _product("a")), _not_divides(3, _product("c")),
        ],
        _SAT,
    ),
    # a, b, c, d = 2, 1, 8, 4: the cofactor of c has no upper bound.
    "lower bounds next to a cofactor without an upper one": (
        [
            _cmp(_product("a", "a"), _EQ, _product("b", "d")), _cmp(_product("b"), _LT, 3),
            _cmp(_product("a"), _GE, 2), _cmp(_product("a", coeff=2), _LT, _product("c")),
        ],
        _SAT,
    ),
    # a, b, c, d = 4, 1, 8, 2
    "upper bounds next to a cofactor without one": (
        [
            _cmp(_product("a", "a", "a"), _EQ, _product("b", "c", "c")), _cmp(_product("c"), _GE, 4),
            _cmp(_product("a"), _LE, 4), _cmp(_product("b", coeff=3), _LT, _product("a", coeff=2)),
            _cmp(_product("b", "b", coeff=2), _LT, _product("c", coeff=3)),
            _cmp(_product("d", coeff=4), _NE, _product("a")),
        ],
        _SAT,
    ),
    # l, p, q = 3, 1, 4: the bound of p does not bound p*q.
    "a product with one bounded name": (
        [
            _cmp(_product("p"), _LE, 2), _cmp(_product("l"), _LT, _product("p", "q")),
            _cmp(_product("p", "q", coeff=2), _LE, _product("l", coeff=3)),
        ],
        _SAT,
    ),
    # w, x, y, z = 10**150, 10**350, 10**150, 10**350
    "bounds that are too long to use": (
        [
            _cmp(_product("y"), _LE, 10**200), _cmp(_product("x"), _LE, _product("y", coeff=10**200)),
            _cmp(_product("z"), _LE, _product("x")), _cmp(_product("z"), _GE, _product("w", coeff=10**200)),
            _cmp(_product("w"), _GE, 10**150),
        ],
        _SAT,
    ),
}


@pytest.mark.parametrize("name", _PINS)
def test_small_queries_that_one_wrong_line_would_change(name: str) -> None:
    """Each query has an answer that can be checked by hand, and depends on one step of the bookkeeping.

    Args:
        name: The query.
    """
    literals, expected = _PINS[name]
    _solve(literals, expected)


def _planted(seed: int) -> list[_Literal]:
    """Build a query around a solution: a narrow window on a product, two order rows, and a composite modulus.

    Args:
        seed: Seed.

    Returns:
        The query, which its solution satisfies.
    """
    rng = random.Random(seed)
    names = "abcde"[: rng.randint(3, 5)]
    values = {name: rng.choice((1, 1, 2, 2, 3, 4, 5, 6, 7, 9)) for name in names}

    def monomial(least: int, most: int) -> MonomialTerm:
        """Draw a product with a value.

        Args:
            least: Smallest exponent.
            most: Largest exponent.

        Returns:
            The product, which is not constant.
        """
        while True:
            term = _term(**{name: rng.randint(least, most) for name in names})
            if term.powers:
                return term

    whole = monomial(1, 2)
    size = whole.eval(values)
    query: list[_Literal] = [
        _cmp(whole, _GE, max(1, size - rng.randint(0, 2))), _cmp(whole, _LE, size + rng.randint(0, 2))
    ]
    for _ in range(2):
        left, right = monomial(0, 2), monomial(0, 2)
        a, b = left.eval(values), right.eval(values)
        query.append(_cmp(left, _LT if a < b else _GT if a > b else _LE, right))
    while len(query) < 5:
        term, modulus = monomial(0, 2), rng.choice((6, 10, 12, 15, 18, 30))
        if term.eval(values) % modulus:
            query.append(_not_divides(modulus, term))
    for _ in range(rng.randint(0, 3)):
        left, constant = monomial(0, 1), rng.randint(1, 12)
        if left.eval(values) != constant:
            query.append(_cmp(left, _NE, constant))
    assert all(literal.eval(values) for literal in query)
    return query


def test_queries_with_a_planted_solution_are_satisfiable() -> None:
    """The window leaves few solutions, so a wrong step of the search finds none and answers `unsat`."""
    for seed in range(350):
        _solve(_planted(seed), _SAT)

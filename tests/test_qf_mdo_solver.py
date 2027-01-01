"""Tests of the exact `QF_MDO` solver in `experimental/tensor_nia/qf_mdo_solver.py` and its tiers.

Each rule that decides correctness has small queries whose answer can be checked by hand, chosen so that breaking
the rule changes the answer. Random queries are compared with an exhaustive search and with stock Z3 by
`tests/mdo_oracle.py`, which shares no code with the solver. A `sat` answer is always checked by evaluating the
model with the oracle, so a wrong answer can only be a wrong `unsat`.
"""
from __future__ import annotations

import itertools
import math
import random
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import z3
from experimental.tensor_nia import qf_mdo_cells, qf_mdo_solver, qf_mdo_system, smt_classifier
from experimental.tensor_nia.factored_product_solver import FactoredVerdict, solve_factored
from experimental.tensor_nia.log_lp import BudgetExceeded, StepBudget
from experimental.tensor_nia.qf_mdo_ir import (
    LogRational,
    MdoComparison,
    MdoConjunction,
    MdoDivisibility,
    MonomialTerm,
)
from experimental.tensor_nia.qf_mdo_positive import PositiveSolver, Tier
from experimental.tensor_nia.qf_mdo_solver import (
    MdoLimits,
    MdoResult,
    MdoStage,
    MdoVerdict,
    holds,
    solve_conjunction,
    solve_qf_mdo,
)
from experimental.tensor_nia.qf_mdo_system import OrderRow, PositiveSystem, PrimeRow, RatioRow
from experimental.tensor_nia.smt_classifier import (
    OpaqueAtom,
    OpaqueKind,
    RelOp,
    _extract_product_splits,
    _PolyBuilder,
    classify_assertions,
)
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.mdo_oracle import Family, MdoQuery, brute_force, evaluate, generate, known_verdict, queries

_SAT, _UNSAT, _UNKNOWN = MdoVerdict.SAT, MdoVerdict.UNSAT, MdoVerdict.UNKNOWN
_QUERIES = Path(__file__).parents[1] / "experimental" / "tensor_nia" / "benchmarks" / "queries"
_ZERO = LogRational.zero()

a, b, c, d, x, y, w = z3.Ints("a b c d x y w")


def _natural(*constraints: Any) -> list[Any]:
    """State constraints over names that are at least 0.

    Args:
        *constraints: Z3 Boolean terms.

    Returns:
        A bound for every name in them, followed by the constraints.
    """
    names = sorted({str(name) for term in constraints for name in z3.z3util.get_vars(term)})
    return [*(z3.Int(name) >= 0 for name in names), *constraints]


def _checked(assertions: Sequence[Any], limits: MdoLimits | None = None) -> MdoResult:
    """Solve and check that the parts of the result agree with each other and with the assertions.

    Args:
        assertions: Z3 Boolean terms.
        limits: Limits, or `None` for the default ones.

    Returns:
        The result.
    """
    result = solve_qf_mdo(assertions, limits=limits)
    assert (result.model is not None) == (result.verdict is _SAT)
    assert (result.verdict is _UNKNOWN) == (result.stage in (MdoStage.LIMIT, MdoStage.OUTSIDE))
    if result.model is not None:
        assert evaluate(assertions, result.model)
        assert all(value >= 0 for value in result.model.values())
    return result


def _agree(constraints: Sequence[Any], expected: MdoVerdict) -> MdoResult:
    """Check the answer to constraints over names that are at least 0.

    Args:
        constraints: Z3 Boolean terms.
        expected: The answer.

    Returns:
        The result.
    """
    result = _checked(_natural(*constraints))
    assert result.verdict is expected, result.reason
    return result


# ------------------------------------------------------------------------------------------------------------
# Rules that decide correctness
# ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high", "expected"), [(8, 9, _UNSAT), (8, 10, _SAT), (10, 10, _SAT), (9, 9, _UNSAT), (2, 2, _SAT)]
)
def test_bases_are_minimal_in_every_slice_of_the_bounded_exponents(low: int, high: int, expected: MdoVerdict) -> None:
    """`4 !| a` allows the exponents 0 and 1 of 2 in `a`, and both are needed as a base.

    `a == 10` needs the base with the exponent 1. The smallest solution of the exponent system is 0, so a solver
    that keeps only componentwise minimal bases finds no even `a` and misses it.

    Args:
        low: Lower bound of `a`.
        high: Upper bound of `a`.
        expected: The answer.
    """
    result = _agree([a * b == c * d, a % 4 != 0, a % 3 != 0, a >= low, a <= high], expected)
    if result.model is not None and low == 8:
        assert result.model["a"] == 10


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        ([x >= 3, x <= 3], _SAT),
        ([x > 3, x < 4], _UNSAT),
        ([x >= 3, x < 3], _UNSAT),
        ([x * x <= 5, x * x >= 5], _UNSAT),
        ([x * x <= 9, x * x >= 9], _SAT),
        ([x * y >= 7, x * y <= 7, x >= 2, y >= 2], _UNSAT),
        ([x * y >= 6, x * y <= 6, x >= 2, y >= 2], _SAT),
        ([x * x >= 2 * y * y, x * x <= 2 * y * y, y >= 1], _UNSAT),
        ([x * x >= 4 * y * y, x * x <= 4 * y * y, y >= 1], _SAT),
        ([x * x > 4 * y * y, x * x <= 4 * y * y, y >= 1], _UNSAT),
        # At y == 3 the bounds of x meet, and one of them is strict.
        ([x < 2 * y, x >= 6, y >= 3, y <= 4, y % 2 != 0], _UNSAT),
        ([x <= 2 * y, x >= 6, y >= 3, y <= 4, y % 2 != 0], _SAT),
        ([x > 2 * y, x <= 6, y >= 3, y <= 4, y % 2 != 0], _UNSAT),
        ([2 * x * y >= 5, x * y <= 2, x >= 1, y >= 1], _UNSAT),
        ([2 * x * y >= 5, x * y <= 3, x >= 1, y >= 1], _SAT),
        ([2 * x * y > 5, 3 * x * y < 9, x >= 1, y >= 1], _UNSAT),
    ],
)
def test_opposite_bounds_that_meet_are_an_equality(constraints: list[Any], expected: MdoVerdict) -> None:
    """Bounds that meet leave one value, which must be a rational power product and an integer.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        # x*y >= z*z*... : the rows add up to an equality although none of them has an opposite.
        ([x * y >= 6 * a * b, a * b >= w, w * w >= 1, 6 * w >= x * y, x % 2 != 0, y % 2 != 0], _UNSAT),
        ([x * y >= 6 * a * b, a * b >= w, w * w >= 1, 6 * w >= x * y, x % 2 != 0, y % 3 != 0], _SAT),
        # The three rows give a**2 == 2*b**2.
        ([a * a >= b * c, c >= 2 * b, 2 * b * b >= a * a, b >= 1], _UNSAT),
        ([a * a >= b * c, c >= 4 * b, 4 * b * b >= a * a, b >= 1], _SAT),
        ([a * a > b * c, c >= 4 * b, 4 * b * b >= a * a, b >= 1], _UNSAT),
    ],
)
def test_rows_that_are_tight_together_become_equalities(constraints: list[Any], expected: MdoVerdict) -> None:
    """Order rows that hold with equality in every real solution restrict the prime exponents.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        # `2 | x` leaves only x == 2, and then the bounds of y and w meet: y == w.
        ([x * y <= 2 * w, w <= y, x % 2 == 0, x >= 1, y >= 3], _SAT),
        ([x * y <= 2 * w, w <= y, x % 2 == 0, x >= 1, y >= 3, y % 3 == 0, w % 3 != 0], _UNSAT),
        ([x * y <= 2 * w, w <= y, x % 4 == 0, x >= 1, y >= 3], _UNSAT),
        # Here 7*w == 5*y, so the primes 5 and 7 decide.
        ([5 * x * y <= 14 * w, 7 * w <= 5 * y, x % 2 == 0, x >= 1, y >= 1], _SAT),
        ([5 * x * y <= 14 * w, 7 * w <= 5 * y, x % 2 == 0, x >= 1, y >= 1, y % 7 != 0], _UNSAT),
        ([5 * x * y <= 14 * w, 7 * w <= 5 * y, x % 2 == 0, x >= 1, y >= 1, y % 2 != 0, w % 3 != 0], _SAT),
        # 2*b*d*a <= 18*c with `6 | a` and 3*c <= 2*b*d.
        ([a * b * d <= 9 * c, 3 * c <= 2 * b * d, a % 6 == 0, a >= 2, b >= 1, c >= 3, d >= 3], _SAT),
        # c == 1 in every solution, and only then do the bounds of b and d meet.
        ([a * c * c <= 4, 5 * b <= 3 * c * d, 3 * d <= 5 * b * c, a % 4 == 0, a >= 1, b >= 3, c >= 1], _SAT),
    ],
)
def test_the_search_restarts_with_the_rows_that_became_tight(constraints: list[Any], expected: MdoVerdict) -> None:
    """The base of a divisibility can make order rows tight that are not tight over the reals.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


def test_a_refuted_restart_refutes_only_larger_ones() -> None:
    """Rows 0 and 1 cannot both be tight, which says nothing about row 0 alone."""
    two, three = LogRational.from_int(2), LogRational.from_int(3)
    system = PositiveSystem(2, inequalities=(OrderRow((1, 0), two, False), OrderRow((1, 0), three, False)))
    solver = _solver()
    cells = qf_mdo_cells.CellSearch(solver, solver.solve, system, (), {}, {})
    assert cells._fold(frozenset({0, 1})) is None
    assert cells._fold(frozenset({0})) == (2, 1)
    assert cells._fold(frozenset({0, 1})) is None


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        # At a == 2 the order rows meet, and the equality brings in the prime 5 of the constants.
        ([a >= 2, a <= 3, a * b <= 10, a * b >= 10, b % 5 != 0], _UNSAT),
        ([5 * a * b >= 7 * c * d, 5 * a * b <= 7 * c * d, a >= 1, b >= 1, a % 7 != 0, b % 7 != 0], _UNSAT),
        ([5 * a * b >= 7 * c * d, 5 * a * b <= 7 * c * d, a >= 1, b >= 1, a % 7 != 0, c % 5 != 0], _SAT),
        ([a * b == 4, a % 2 == 0, b % 2 == 0, a != 5 * b], _SAT),
        ([a * b == 4, a % 2 == 0, b % 2 == 0, a != b], _UNSAT),
        ([a * b == c * d, a % 35 != 0, a % 5 == 0, a % 7 == 0, c >= 1], _UNSAT),
        ([a * b == c * d, a % 35 == 0, c % 5 != 0, d % 5 != 0, c >= 1, d >= 1], _UNSAT),
        ([a * b == c * d, a % 35 == 0, c % 5 != 0, d % 7 != 0, c >= 1, d >= 1], _SAT),
    ],
)
def test_the_primes_of_every_constant_are_kept(constraints: list[Any], expected: MdoVerdict) -> None:
    """Primes come from equalities, order rows, disequalities and divisibilities, also after a promotion.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        ([x * y == 6, x != 1, x != 6], _SAT),
        ([x * y == 6, x != 1, x != 6, x != 2, x != 3], _UNSAT),
        ([x * y == 6, x != 2, x != 3], _SAT),
        ([x * y == 2, x != 1, x != 2], _UNSAT),
        ([x * y == 30, x != 1, x != 30, x != 2, x != 15, x != 3, x != 10, x != 5], _SAT),
        ([x * y == 30, x != 1, x != 30, x != 2, x != 15, x != 3, x != 10, x != 5, x != 6], _UNSAT),
        ([x * y == 6, x % 6 != 0, y % 6 != 0], _SAT),
        ([x * y == 6, x % 6 != 0, y % 6 != 0, x != 2, y != 2], _UNSAT),
        ([x * y == 6 * a * b, a >= 1, b >= 1, x != 2 * a, x != y, x != a], _SAT),
        ([x * x == y * y, y >= 1, x != y], _UNSAT),
        # No prime of a constant is there, and a / c**2 can only get smaller than 1.
        ([a * a * b == c * c, a != c * c, a >= 1, b >= 1], _SAT),
        ([a * a * b == c * c, c * c != a, a != c, a >= 1, b >= 1], _SAT),
    ],
)
def test_constant_disequalities_need_one_query_over_all_primes(constraints: list[Any], expected: MdoVerdict) -> None:
    """Which prime breaks which disequality has to be decided for all of them together.

    Args:
        constraints: Equalities, disequalities and divisibilities, without an order between names.
        expected: The answer.
    """
    assert _agree(constraints, expected).stage in (MdoStage.PHASE0, MdoStage.TIER2)


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        # With the base `a` odd the cofactor of `a` must not be even.
        ([a * b == c * d, a % 2 != 0, a >= 4, a <= 4, c >= 1], _UNSAT),
        ([a * b == c * d, a % 2 != 0, a >= 4, a <= 5, c >= 1], _SAT),
        ([a % 4 != 0, a % 2 == 0, a % 3 != 0, a * b >= 4 * c, a * b < 5 * c, a >= 12, a <= 21, c >= 1], _SAT),
        ([a % 4 != 0, a % 2 == 0, a % 3 != 0, a * b >= 4 * c, a * b < 5 * c, a >= 15, a <= 21, c >= 1], _UNSAT),
        ([a % 6 == 0, a % 4 != 0, a % 9 != 0, a % 5 != 0, a % 7 != 0, a > 6, a < 66, b * a > c, c >= 2], _UNSAT),
        ([a % 6 == 0, a % 4 != 0, a % 9 != 0, a % 5 != 0, a % 7 != 0, a > 6, a < 67, b * a > c, c >= 2], _SAT),
        # The value after a forbidden one must be coprime too.
        ([x % 2 != 0, x >= 5, x != 5], _SAT),
        ([x % 2 != 0, x >= 5, x != 5, x <= 6], _UNSAT),
        # `a` is odd, but the common factor of `b` and `c` may be even.
        ([a * b == c * d, a % 2 != 0, b >= 4, b <= 5, b % 5 != 0, a >= 1], _SAT),
    ],
)
def test_cofactors_stay_coprime_to_the_bounded_primes(constraints: list[Any], expected: MdoVerdict) -> None:
    """A cofactor must not bring back a prime whose exponent the base has fixed.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        ([x * x == 2 * y * y], _SAT),
        ([x * x == 2 * y * y, y >= 1], _UNSAT),
        ([x * y == 0, x >= 1, x * w == 7 * y + 0 * w], _SAT),
        ([x * y == 0, x >= 1, y >= 1], _UNSAT),
        ([x * y == x * w, y != w], _SAT),
        ([x * y == x * w, y != w, x >= 1], _UNSAT),
        ([a * b == c * d, a > c, b >= d], _SAT),
        ([a * b == c * d, a > c, b >= d, a * b != 0], _UNSAT),
        ([x % 3 == 0, x < 3], _SAT),
        ([x % 3 == 0, x < 3, x != 0], _UNSAT),
        # x == 0 is the first case and fails, since w == 0 follows. Then only y == 0 is left.
        ([x >= w, x != w, x * y * a * a == 2 * x * y * b * b, a >= 1, b >= 1], _SAT),
        ([x >= w, x != w, x * y * a * a == 2 * x * y * b * b, a >= 1, b >= 1, y != 0], _UNSAT),
    ],
)
def test_names_may_be_zero(constraints: list[Any], expected: MdoVerdict) -> None:
    """Every combination of zero and positive names is a case of its own.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        ([x % 8 == 0, x % 2 == 0, x <= 8, x >= 1], _SAT),
        ([x % 2 == 0, x % 8 == 0, x <= 7, x >= 1], _UNSAT),
        ([x % 2 != 0, x % 4 != 0, x >= 2, x <= 2], _UNSAT),
        ([x % 4 != 0, x % 2 != 0, x >= 2, x <= 3], _SAT),
        ([x % 4 != 0, x % 2 != 0, x % 3 != 0, x >= 2, x <= 4], _UNSAT),
        ([x % 12 == 0, x % 18 == 0, x < 36, x >= 1], _UNSAT),
        ([x % 12 == 0, x % 18 == 0, x <= 36, x >= 1], _SAT),
        ([(6 * x) % 4 != 0, x >= 2, x <= 2], _UNSAT),
        ([(6 * x) % 4 == 0, x >= 1, x <= 2], _SAT),
        ([(6 * x) % 2 != 0], _UNSAT),
        ([(x * y) % 8 == 0, x % 4 != 0, y % 4 != 0], _UNSAT),
        ([(x * y) % 8 == 0, x % 4 != 0, y % 8 != 0], _SAT),
        ([(x * x) % 8 == 0, x % 4 != 0], _UNSAT),
    ],
)
def test_divisibilities_of_one_product_combine(constraints: list[Any], expected: MdoVerdict) -> None:
    """The strongest condition on each prime counts, and the coefficient of the product takes part.

    Args:
        constraints: The constraints, over names that may be zero where that makes no difference.
        expected: The answer.
    """
    _agree(constraints, expected)


def test_a_coefficient_that_the_modulus_divides_decides_alone() -> None:
    """`2 !| 6*a` is false for every `a`, also when nobody simplified it before."""
    term = MonomialTerm(6, (("a", 1),))
    positive = MdoComparison(MonomialTerm.var("a"), RelOp.GE, MonomialTerm.const(1))
    assert solve_conjunction(MdoConjunction(("a",), (positive,), (MdoDivisibility(2, term, True),))).verdict is _UNSAT
    assert solve_conjunction(MdoConjunction(("a",), (positive,), (MdoDivisibility(2, term),))).verdict is _SAT


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        # One name is free, so each disequality removes one value of a finite or infinite set.
        ([x * y == w * w, x != y, x >= 5, x <= 6, y >= 5, y <= 6], _UNSAT),
        ([x * y == w * w, x != y, x >= 4, x <= 9, y >= 4, y <= 9], _SAT),
        ([a * b == c * d, a > c, a % 6 != 0, a % 10 != 0, a % 15 != 0, a >= 29, a <= 30, d >= 1], _SAT),
        ([a * b == c * d, a > c, a % 6 != 0, a % 10 != 0, a % 29 != 0, a >= 29, a <= 30, d >= 1], _UNSAT),
        ([a * b > 5 * c, *(a != n for n in range(2, 9)), a >= 2, a <= 8, c >= 1], _UNSAT),
        ([a * b > 5 * c, *(a != n for n in range(2, 8)), a >= 2, a <= 8, c >= 1], _SAT),
    ],
)
def test_side_conditions_on_ordered_names(constraints: list[Any], expected: MdoVerdict) -> None:
    """Disequalities and non-divisibilities by composite moduli leave no value, or a particular one.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


@pytest.fixture
def impatient(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the search give up on lucky values at once, so that it splits side conditions and prunes bases.

    Args:
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(qf_mdo_cells, "_LINE_VALUES", 1)
    monkeypatch.setattr(qf_mdo_cells, "_SMALL_SHIFTS", ())
    monkeypatch.setattr(qf_mdo_cells, "_PRIME_BITS", 0)
    monkeypatch.setattr(qf_mdo_cells, "_MAX_OPEN_CELLS", 1)
    monkeypatch.setattr(qf_mdo_cells, "_PRUNED_BASES", 1)


@pytest.mark.usefixtures("impatient")
@pytest.mark.parametrize(
    ("constraints", "expected", "splits"),
    [
        ([x >= 2, x != 2], _SAT, 0),
        ([x <= 2, y <= x, x != 2, y >= 1, y != 1], _UNSAT, 0),
        ([x >= y, x != y, y >= 1], _SAT, 1),
        ([x <= y, x != y, x >= 1], _SAT, 1),
        ([x >= 1, y >= 3, x * y % 6 != 0], _SAT, 1),
        ([x > 4, x % 4 == 0, x * x % 48 != 0], _SAT, 0),
        ([x > 4, x * x % 6 != 0, x * x % 4 == 0], _SAT, 1),
        ([7 * a * b * b == 5 * a * a * b, a >= 2, b >= 2, b <= 6], _SAT, 0),
        ([7 * a * b * b == 5 * a * a * b, a >= 2, b >= 2, b <= 4], _UNSAT, 0),
    ],
)
def test_side_conditions_are_split_into_cases(constraints: list[Any], expected: MdoVerdict, splits: int) -> None:
    """A side condition that no tried value satisfies is split, and every case counts.

    Args:
        constraints: The constraints.
        expected: The answer.
        splits: Least number of splits.
    """
    assert _agree(constraints, expected).stats.splits >= splits


# ------------------------------------------------------------------------------------------------------------
# Boolean structure
# ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("constraints", "expected"),
    [
        ([z3.Or(x * y == 7, x * y == 11), x > 1, y > 1], _UNSAT),
        ([z3.Or(x * y == 7, x * y == 12), x > 1, y > 1, x != y], _SAT),
        ([z3.Not(z3.And(x < 5, y < 5)), x * y == 6, x <= 5, y <= 4], _UNSAT),
        ([z3.Xor(x >= 3, x <= 5)], _SAT),
        ([z3.Xor(x >= 3, x <= 5), x >= 3, x <= 5], _UNSAT),
        ([(x >= 3) == (x <= 5), x >= 6], _UNSAT),
        ([z3.If(x >= 3, x * x == 4, x * x == 9)], _UNSAT),
        ([z3.If(x >= 3, x * x == 9, x * x == 7)], _SAT),
        ([z3.Implies(x >= 3, x >= 7), x >= 3, x <= 6], _UNSAT),
        ([z3.Not(z3.Implies(x * y == 5, x == 5)), x <= 5], _SAT),
        # The second part of a negated implication is false.
        ([z3.Not(z3.Implies(x >= 3, x >= 5)), x >= 5], _UNSAT),
        ([z3.Not(z3.Implies(x * y == 7, x >= 5)), y <= 3], _UNSAT),
        ([z3.Distinct(x, y, w), x <= 2, y <= 2, w <= 2, x * y == 2], _SAT),
        ([z3.Distinct(x, y, w), x <= 1, y <= 1, w <= 1], _UNSAT),
        ([z3.Not(z3.Distinct(x, y, w)), x < y, y < w], _UNSAT),
        ([z3.Distinct(x >= 1, x >= 2), x * y == 3, y != 3], _UNSAT),
        ([z3.Distinct(x == 1, y == 1, w == 1)], _UNSAT),
        ([x * y == 6, z3.Not(x * y == 6)], _UNSAT),
        ([z3.Or(*(x * y == p for p in (2, 3, 5, 7, 11, 13))), x >= 2, y >= 2], _UNSAT),
        ([z3.BoolVal(False)], _UNSAT),
        ([z3.BoolVal(True), x >= 0], _SAT),
    ],
)
def test_boolean_structure(constraints: list[Any], expected: MdoVerdict) -> None:
    """Every connective is supported, at any depth.

    Args:
        constraints: The constraints.
        expected: The answer.
    """
    _agree(constraints, expected)


def test_every_formula_over_three_atoms() -> None:
    """Compare all truth tables over three dependent atoms with an exhaustive search.

    The atoms are `x*y == 6`, `x <= y` and `2 | x`. Each formula is the disjunction of some of their eight cases,
    and it is satisfiable exactly when one of these cases occurs for `x, y <= 7`.
    """
    atoms = (x * y == 6, x <= y, x % 2 == 0)
    cases = list(itertools.product((False, True), repeat=3))
    occurring = {
        (p * q == 6, p <= q, p % 2 == 0) for p, q in itertools.product(range(8), repeat=2)
    }
    for chosen in range(1 << 8):
        kept = [case for bit, case in enumerate(cases) if chosen >> bit & 1]
        formula = z3.Or([z3.And([t if v else z3.Not(t) for t, v in zip(atoms, case, strict=True)]) for case in kept])
        expected = _SAT if occurring & set(kept) else _UNSAT
        assert _checked(_natural(x <= 7, y <= 7, formula)).verdict is expected, kept


def test_definitions_of_products_get_their_values() -> None:
    """A `p:k` name stands for a product, and the model gives it the value of that product."""
    p, q = z3.Ints("p:0 p:1")
    result = _checked([x >= 1, y >= 1, w >= 1, p == x * y, q == p * w, p >= 0, q == 30, p != 30, p > 9])
    assert result.model is not None
    assert result.model["p:0"] == result.model["x"] * result.model["y"]
    assert result.model["p:1"] == 30
    assert _checked([x >= 1, y >= 1, p == x * y, p >= 0, p == 7, x >= 2, y >= 2]).verdict is _UNSAT


def test_definitions_that_form_a_cycle_stay_equations() -> None:
    """`p:0 == p:1 * x` defines `p:0`, but then `p:1 == p:0 * y` cannot define `p:1`, whatever the order and length."""
    names = z3.Ints("p:0 p:1 p:2 p:3")
    for length in (1, 2, 3, 4):
        ring = names[:length]
        cycle = [p == q * factor for p, q, factor in zip(ring, [*ring[1:], ring[0]], (x, y, w, x), strict=False)]
        bounds = [name >= 1 for name in (x, y, w, *ring)]
        for order in itertools.permutations(cycle):
            definitions, remaining = _extract_product_splits(order, z3)
            assert (len(definitions), len(remaining)) == (length - 1, 1)
            assert _checked([*bounds, *order]).verdict is _SAT
            assert _checked([*bounds, *order, x >= 2]).verdict is _UNSAT


@pytest.mark.parametrize(
    "assertions",
    [
        [x * y == 6, x <= 0],
        [x * y < 0, x >= 0],
        [z3.Not(x >= 0), y >= 0],
        [z3.Or(x >= 0, y >= 0), x + 1 <= 0],
        # The comparison is false for non-negative names.
        [x == -3],
        [x + 1 == 0],
        # The name without a bound is in one conflict of several: a fact in the first two, a branch in the third.
        [y >= 0, x < y, z3.Or(y == 0, y * y == 2)],
        [y == 0, z3.Or(x < y, y * y == 2)],
        [z3.Or(x * y == 6, x * y == 10), z3.Or(x <= 0, y <= 0)],
        # For a non-negative `x` the first part of the disjunction is false, and the second one contradicts `y <= 4`.
        [y >= 0, y <= 4, z3.Or(x <= -1, y == 5)],
        [y >= 0, y <= 4, z3.Or(x * w <= -1, y == 5)],
        [y >= 0, y <= 4, z3.Not(z3.And(x >= 0, y != 5))],
        [y >= 0, y <= 4, z3.If(x >= 0, y == 5, y == 4)],
        [y >= 0, y <= 4, (x >= 0) == (y == 5)],
        [y >= 0, y <= 4, z3.Xor(x >= 0, y != 5)],
    ],
    ids=str,
)
def test_names_without_a_lower_bound_are_never_refuted(assertions: list[Any]) -> None:
    """Each query has a solution with a negative name, which the solver does not look for.

    Args:
        assertions: The query.
    """
    assert brute_force(assertions, dict.fromkeys(map(str, (x, y, w)), range(-6, 7))) is not None
    result = _checked(assertions)
    assert (result.verdict, result.stage) == (_UNKNOWN, MdoStage.OUTSIDE)


def test_bounded_names_are_refuted_without_the_other_names() -> None:
    """A contradiction among top-level comparisons of names with bounds is a proof, whatever else is in the query."""
    assert _checked([x * y == 6, x != 1]).verdict is _SAT
    contradiction = [y >= 2, y <= 1]
    for other in (x != 5, x * x == 2, x == -3, z3.Or(x >= 0, y == 5), z3.Or(x * w == 6, x * w == 10, x < y)):
        assert _checked([*contradiction, other]).verdict is _UNSAT, other
        assert _checked([other, *contradiction]).verdict is _UNSAT, other
    # The comparison `y < 0` is false without a search.
    assert _checked([x == -3, y >= 0, y < 0]).verdict is _UNSAT
    # Two of three truth values are equal, whatever `x` is.
    assert _checked([z3.Distinct(x == 1, z3.BoolVal(False), z3.BoolVal(True))]).verdict is _UNSAT


def _half_bounded_query(seed: int) -> list[Any]:
    """Draw a small Boolean combination of comparisons over names of which one or two have no lower bound.

    Args:
        seed: Seed of the query.

    Returns:
        The assertions.
    """
    draw = random.Random(seed)
    names = draw.sample([x, y, w], 3)
    bounded = draw.randint(1, 2)
    query = [name >= draw.choice((0, 0, 1)) for name in names[:bounded]]
    query += [name <= draw.randint(0, 4) for name in names[:bounded] if draw.random() < 0.6]
    query += [name <= draw.randint(-2, 2) for name in names[bounded:] if draw.random() < 0.6]

    def atom() -> Any:
        """Draw a comparison of a product with a small constant or with another product.

        Returns:
            Z3 Boolean term.
        """
        left = math.prod(draw.choices(names, k=draw.randint(1, 2)), start=z3.IntVal(1))
        if draw.random() < 0.15:
            return left % draw.choice((2, 3)) == 0
        right = draw.choice(names) if draw.random() < 0.4 else z3.IntVal(draw.randint(-2, 5))
        return draw.choice((left == right, left != right, left <= right, left > right))

    def formula(depth: int) -> Any:
        """Draw a combination of comparisons.

        Args:
            depth: Largest depth.

        Returns:
            Z3 Boolean term.
        """
        if not depth:
            return atom()
        parts = [formula(draw.randint(0, depth - 1)) for _ in range(3)]
        return draw.choice(
            (z3.Or(*parts), z3.Or(*parts[:2]), z3.And(*parts[:2]), z3.Not(parts[0]), z3.Xor(*parts[:2]), z3.If(*parts))
        )

    query += [formula(draw.randint(0, 2)) for _ in range(draw.randint(1, 3))]
    draw.shuffle(query)
    return query


def test_queries_with_unbounded_names_agree_with_a_box_of_negative_values() -> None:
    """No query with a solution is refuted, also when all of its solutions have a negative name."""
    seen: Counter[tuple[MdoVerdict, bool]] = Counter()
    for seed in range(500):
        query = _half_bounded_query(seed)
        verdict = _checked(query).verdict
        found = brute_force(query, dict.fromkeys(map(str, (x, y, w)), range(-7, 8)))
        assert verdict is not _UNSAT or found is None, (seed, query, found)
        seen[verdict, found is not None] += 1
    # The queries reach the refutations, and the places where a solution with a negative name forbids one.
    assert seen[_UNSAT, False] >= 60
    assert seen[_UNKNOWN, True] >= 60


@pytest.mark.parametrize(
    ("assertions", "reason"),
    [
        ([x >= 0, y >= 0, w >= 0, x + y == w], "not between two products"),
        ([x >= 1, y >= 1, x % y == 0], "not between two products"),
        ([x >= 1, x % 4 == 3], "not between two products"),
        ([x >= 0, z3.If(x > 1, x, 2) == 1], "not between two products"),
        ([x >= 1, z3.Bool("flag")], "not an integer"),
        ([z3.ForAll([x], x >= 0)], "a quantifier"),
        ([z3.parse_smt2_string(f"(declare-const x Int)(assert (>= x 1{'0' * 5000}))")[0]], "thousands of digits"),
        ([x >= 0, x <= 1, x**17 >= 2], "not between two products, with parts that are not read: power"),
        ([x >= 1, y >= 1, x / y == 2], "parts that are not read: nonconst_idiv"),
        # Two names with one text.
        ([z3.Int(0) == 1, z3.Int("k!0") == 2], "two different names"),
        ([z3.Int("") == 1, z3.Int("<null>") == 2], "two different names"),
        # Terms that are neither integers nor Boolean, also when no name is one.
        ([z3.ToReal(x) == z3.RealVal("3/2")], "a term of the sort Real"),
        ([z3.Or(x == 1, z3.ToReal(x) == z3.RealVal("3/2"))], "a term of the sort Real"),
        ([z3.Distinct(z3.RealVal(1), z3.RealVal(2))], "a term of the sort Real"),
        ([z3.BitVecVal(1, 8) == z3.BitVecVal(1, 8)], "a term of the sort bv"),
        ([z3.Int("x", z3.Context()) >= 0], "several contexts"),
    ],
)
def test_other_fragments_are_left_alone(assertions: list[Any], reason: str) -> None:
    """A query with a part outside the fragment gets no answer, even when the rest is contradictory.

    Args:
        assertions: The query.
        reason: Part of the expected explanation.
    """
    result = _checked([*assertions, y >= 2, y <= 1])
    assert result.stage is MdoStage.OUTSIDE
    assert reason in result.reason


def test_assertions_of_another_context_are_solved() -> None:
    """The solver does not need the main context of Z3."""
    context = z3.Context()
    assertions = [term.translate(context) for term in _natural(z3.Or(x * y == 7, x * y == 12), x > 1, y > 1)]
    assert solve_qf_mdo(assertions, z3).verdict is _SAT


def test_terms_with_one_text_are_different() -> None:
    """Z3 prints different terms alike, so terms that are not read are told apart by their node."""
    # Z3 writes no second pair of bars around the name `|n m|`.
    p, q = z3.Int("n m"), z3.Int("|n m|")
    assert (p / q).sexpr() == (q / p).sexpr()
    assert _checked([p >= 1, q >= 1, p / q != q / p]).stage is MdoStage.OUTSIDE
    # Z3 abbreviates a repeated term by the name `a!1`, which can be a name of the query too.
    alias, shared = z3.Int("a!1"), x * x * x + y * y * y + w * w * w + x * y + 1
    left, right = (shared * shared + alias) / shared, (shared * shared + shared) / alias
    assert left.sexpr() == right.sexpr()
    assert _checked([x == 1, y == 1, w == 1, alias >= 1, left > right]).stage is MdoStage.OUTSIDE
    # A term that is not read cancels against itself, and only against itself.
    assert _checked([x >= 1, y >= 1, x / y + x <= x / y + 3, x >= 3]).verdict is _SAT
    assert _checked([x >= 1, y >= 1, x / y + x <= x / y + 3, x >= 4]).verdict is _UNSAT


@pytest.mark.parametrize("term", [x / z3.IntVal(-2), x % z3.IntVal(-3), x / z3.IntVal(0), x ** z3.IntVal(-1)], ids=str)
def test_a_builder_reads_no_negative_divisor_and_no_negative_power(term: Any) -> None:
    """Floors, remainders and powers need a positive divisor and an exponent of at least 0. Other terms stay opaque.

    Args:
        term: The term.
    """
    (monomial, coefficient), = _PolyBuilder(z3, {}).build(term).items()
    assert coefficient == 1
    assert [type(atom) for atom in monomial] == [OpaqueAtom]


def test_a_query_with_a_negative_divisor_or_power_is_left_open() -> None:
    """`-1 <= u / -2` and `x**-1 * x != x` hold for some small integers, which a wrong reading would exclude."""
    assert _checked([x >= 0, y >= 0, x * (y / z3.IntVal(-2)) <= -2]).stage is MdoStage.OUTSIDE
    assert _checked([x >= 2, x <= 3, x ** z3.IntVal(-1) * x != x]).stage is MdoStage.OUTSIDE


def test_a_builder_keeps_the_terms_that_it_has_read() -> None:
    """Z3 gives the id of a deleted term to a new one, so the polynomial of an id is right only while its term lives."""
    builder = _PolyBuilder(z3, {})
    single = builder.build(x)
    for number in range(1, 200):
        assert builder.build(x + number) == {**single, (): number}


@pytest.mark.parametrize(
    "assertions",
    [
        # The product `p:0` is used nowhere, and it has no value at `y == 0`.
        [z3.Int("p:0") == x / y, x * y == 0, x == 5, y >= 0],
        [x >= 0, y >= 0, x / y == x / y, y == 0],
        [x >= 0, 0 * (x / z3.IntVal(0)) == 0],
        # Operators that the evaluator does not know, or knows only for some operands.
        [*z3.parse_smt2_string("(declare-const |p:0| Int)(declare-const x Int)(assert (= |p:0| (abs x)))"), x >= 0],
        [*z3.parse_smt2_string("(declare-const |p:0| Int)(declare-const x Int)(assert (= |p:0| (rem x 3)))"), x >= 0],
        [x >= 1, z3.Int("p:0") == x**-1],
        # The divisor is 0 in every solution, and its term cancels.
        [x >= 1, y >= 0, x * y == 0, x / y + x < 7 + x / y],
    ],
    ids=str,
)
def test_a_model_that_has_no_value_gives_no_answer(assertions: list[Any]) -> None:
    """The lowering drops a term that cancels or that nothing uses. The check of the model finds it and does not raise.

    Args:
        assertions: The query.
    """
    result = _checked(assertions)
    assert (result.verdict, result.stage) == (_UNKNOWN, MdoStage.OUTSIDE)
    assert "cannot evaluate" in result.reason


@pytest.mark.parametrize(
    "constraints",
    [
        [x >= y, y <= 1, x / y + x * w < 1 + x / y],
        [a >= c, c <= 1, a % c + a * b < 1 + a % c],
        # In a disjunction, and with a product `p:0` as the divisor.
        [a >= 2 * c * c, z3.Not(z3.And(4 * c <= 15, 1 + a / c <= a * b + a / c)), b <= 8, c <= 1],
        [a >= c, c <= 1, z3.Or(a / c + a * b < 1 + a / c, a * b == 7), z3.Or(a * b == 0, a * b == 7)],
        [a >= c, z3.Int("p:0") == c * d, c * d <= 1, a / z3.Int("p:0") + a * b < 1 + a / z3.Int("p:0")],
    ],
    ids=str,
)
def test_a_divisor_that_cancels_is_positive_in_the_model(constraints: list[Any]) -> None:
    """The smallest model of what is left after the cancellation has a divisor 0. Another one has a positive divisor.

    Args:
        constraints: The constraints.
    """
    _agree(constraints, _SAT)


def test_the_search_goes_on_after_a_model_that_has_no_value() -> None:
    """The first model has `y == 0`, where `x / y` has no value. A later set of literals is refuted or has a model."""
    facts = _natural(x / y == x / y, x * y == 0, y * w <= 9)
    assert _checked([*facts, x >= 1, z3.Or(w == 2, w == 3)]).stage is MdoStage.OUTSIDE
    assert _checked([*facts, x >= 1, z3.Or(x * x == 2, x * x == 3)]).verdict is _UNSAT
    assert _checked([*facts, z3.Or(x * w >= 1, y >= 1), z3.Or(y == 2, y == 3)]).verdict is _SAT


# ------------------------------------------------------------------------------------------------------------
# Deep, shared and large terms
# ------------------------------------------------------------------------------------------------------------


def _nested(depth: int, step: Callable[[Any, int], Any], term: Any = x) -> Any:
    """Apply an operation again and again.

    Args:
        depth: Number of times.
        step: The operation, which also gets the number of times so far.
        term: The first operand.

    Returns:
        The result.
    """
    for level in range(depth):
        term = step(term, level)
    return term


_DEEP: Mapping[str, tuple[Any, MdoVerdict]] = {
    "product": (_nested(600, lambda t, _: t * y) >= 3, _SAT),
    "product on the right": (_nested(600, lambda t, _: y * t) >= 3, _SAT),
    "sum": (_nested(600, lambda t, _: t + x) >= 3, _SAT),
    "difference": (_nested(601, lambda t, _: x - t) >= 3, _UNSAT),
    "minus": (_nested(600, lambda t, _: -t) >= 3, _SAT),
    "power": (_nested(600, lambda t, _: t**1) >= 3, _SAT),
    "mod": (_nested(50, lambda t, _: t * y % 3) >= 0, _SAT),
    "floor": (_nested(600, lambda t, _: (t + 1) / 2) >= 3, _UNKNOWN),
    "conditional": (_nested(600, lambda t, _: z3.If(t > y, t, w)) >= 3, _UNKNOWN),
    "unread division": (_nested(600, lambda t, _: t / y) >= 3, _UNKNOWN),
    "negation": (_nested(601, lambda t, _: z3.Not(t), x * y >= 3), _SAT),
    "alternation": (_nested(600, lambda t, i: z3.Not(z3.And(t, x * y >= i % 7)), x >= 3), _SAT),
}


@pytest.mark.parametrize("name", _DEEP)
def test_the_depth_of_a_term_does_not_matter(name: str) -> None:
    """A deep term gets an answer. Python's stack, and the callbacks of Z3 on it, allow a few hundred calls only.

    Args:
        name: The term.
    """
    atom, expected = _DEEP[name]
    assertions = [x >= 1, y >= 1, w >= 1, atom]
    assert _checked(assertions).verdict is expected
    if expected is not _UNSAT:
        assert solve_factored(assertions).verdict is not FactoredVerdict.UNSAT
    classify_assertions(assertions)


@pytest.mark.parametrize("backwards", [False, True])
def test_the_length_of_a_chain_of_definitions_does_not_matter(backwards: bool) -> None:
    """Each `p:k` name is defined by the one before it, and only the last one is used.

    Args:
        backwards: Whether the definitions come in the opposite order.
    """
    names = [z3.Int(f"p:{i}") for i in range(600)]
    chain = [q == p * y for p, q in itertools.pairwise(names)]
    query = [x >= 2, y >= 1, names[0] == x, *chain, names[-1] <= 9]
    if backwards:
        query.reverse()
    result = _checked(query)
    assert result.model is not None
    assert result.model["p:599"] == result.model["x"] * result.model["y"] ** 599
    assert _checked([*query, y >= 2]).verdict is _UNSAT
    assert solve_factored(query).verdict is not FactoredVerdict.UNSAT


@pytest.mark.parametrize(
    "step",
    [
        lambda t, _: z3.And(t, t),
        lambda t, _: z3.Not(z3.Or(z3.Not(t), z3.Not(t))),
        lambda t, i: z3.And(t, y >= i, z3.And(t, x >= 2)),
        lambda t, i: z3.Not(z3.Implies(z3.And(t, y >= i), z3.Not(t))),
    ],
    ids=["and", "or", "two levels", "implies"],
)
@pytest.mark.parametrize("inside", [False, True], ids=["top", "inside"])
def test_shared_conjunctions_are_read_once(step: Callable[[Any, int], Any], inside: bool) -> None:
    """A formula with 60 levels that names every level twice has 60 different parts, but 2**60 paths.

    Args:
        step: One level.
        inside: Whether the formula is under an exclusive or, where only the lowering finds the conjunctions.
    """
    formula = _nested(60, step, x * y >= 3)
    if inside:
        formula = z3.Xor(formula, z3.BoolVal(False))
    satisfiable = _checked([x >= 0, y >= 0, formula])
    assert satisfiable.verdict is _SAT
    refuted = _checked([x >= 0, y >= 0, formula, x * y <= 2])
    assert refuted.verdict is _UNSAT
    assert satisfiable.stats.steps + refuted.stats.steps < 5_000


def _squared(times: int, term: Any = x) -> Any:
    """Square a term again and again. The result has a few nodes and the degree `2**times`.

    Args:
        times: Number of squares.
        term: The term.

    Returns:
        Z3 integer term.
    """
    return _nested(times, lambda t, _: t * t, term)


_SIZED: Mapping[str, tuple[Any, OpaqueKind | None]] = {
    "462 terms": ((a + b + c + d + x + y) ** 6, None),
    "792 terms": ((a + b + c + d + x + y) ** 7, OpaqueKind.POW_OVERFLOW),
    "degree 2**12": (_squared(12), None),
    "degree 2**13": (_squared(13), OpaqueKind.MUL_OVERFLOW),
    "coefficient of 2**15 bits": (_squared(15, z3.IntVal(2)), None),
    "coefficient of 2**17 bits": (_squared(17, z3.IntVal(2)), OpaqueKind.MUL_OVERFLOW),
    "coefficient of 2**20 bits": (_nested(5, lambda t, _: t**16, z3.IntVal(2)), OpaqueKind.POW_OVERFLOW),
    "64 floors": (_nested(64, lambda t, _: (t + 1) / 2), None),
    "65 floors": (_nested(65, lambda t, _: (t + 1) / 2), OpaqueKind.DIVMOD_OVERFLOW),
    "65 mods": (_nested(65, lambda t, _: (t + 1) % 2), OpaqueKind.DIVMOD_OVERFLOW),
    # Every level doubles the size of the polynomial, although it has two terms.
    "10 doubled floors": (_nested(10, lambda t, _: (t + t * y) / 2), None),
    "60 doubled floors": (_nested(60, lambda t, _: (t + t * y) / 2), OpaqueKind.WORK_OVERFLOW),
}


@pytest.mark.parametrize("name", _SIZED)
def test_a_term_that_is_too_large_stays_opaque(name: str) -> None:
    """The number of terms, the degree, the coefficients, the nesting and the work of a builder have limits.

    Args:
        name: The term.
    """
    term, kind = _SIZED[name]
    builder = _PolyBuilder(z3, {})
    polynomial = builder.build(term)
    opaque = [atom.kind for monomial in polynomial for atom in monomial if isinstance(atom, OpaqueAtom)]
    assert opaque == ([] if kind is None else [kind])
    assert builder.poly_overflow == (kind is not None)
    result = _checked([*(positive >= 1 for positive in (a, b, c, d, x, y)), term >= 1])
    assert ("a polynomial is too large" in result.reason) == (kind is not None)


def test_sums_of_long_coefficients_stay_opaque(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sum can have a longer coefficient than its parts.

    Args:
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(smt_classifier, "_MAX_COEFF_BITS", 8)
    for total, kind in ((x * 100 + x * 100 + x * 100, "add_overflow"), (x * 100 - x * -100 - x * -100, "sub_overflow")):
        (monomial,) = _PolyBuilder(z3, {}).build(total)
        assert [atom.kind for atom in monomial if isinstance(atom, OpaqueAtom)] == [kind]
    assert list(_PolyBuilder(z3, {}).build(x * 100 + x * 100).values()) == [200]


def test_a_product_of_a_high_degree_gives_no_answer() -> None:
    """Forty names, each the square of the one before, are a product of degree 2**40 if they are written out."""
    names = [z3.Int(f"p:{i}") for i in range(41)]
    chain = [names[0] == x, *(q == p * p for p, q in itertools.pairwise(names))]
    used = _checked([x >= 2, *chain, names[-1] >= 1])
    assert used.stage is MdoStage.OUTSIDE
    assert "a polynomial is too large" in used.reason
    # Nothing uses the names, but the model needs a value for each of them.
    unused = _checked([x >= 2, *chain])
    assert unused.stage is MdoStage.LIMIT
    assert unused.stats.steps < 100_000
    # The value 1 has no long powers.
    assert _checked([x >= 1, x <= 1, *chain]).verdict is _SAT


@pytest.mark.parametrize(
    "assertions",
    [
        [z3.Int("p:0") == z3.IntVal(2) ** z3.IntVal(2**40)],
        [x >= 10**12, 3**x == 3**x],
        [x >= 10**12, 0 * (3**x - x) == 0],
    ],
    ids=str,
)
def test_the_check_of_a_model_does_not_compute_long_powers(assertions: list[Any]) -> None:
    """A power is measured before it is computed.

    Args:
        assertions: A query whose only long number is in the check of the model.
    """
    result = _checked(assertions)
    assert result.stage is MdoStage.LIMIT
    assert "in the check of a model" in result.reason
    assert result.stats.steps < 5_000


def test_quantifiers_and_real_names_are_no_errors() -> None:
    """The parts that read a query before the solver do so too, and what they cannot read stays in the query."""
    quantified, real = z3.ForAll([y], y * y >= 0), z3.Real("p:0")
    choice = z3.If(quantified, x, 1) == 2
    for other in (quantified, choice, real == z3.ToReal(x) / 2):
        assertions = [x >= 0, x <= 5, other]
        definitions, remaining = _extract_product_splits(assertions, z3)
        assert not definitions
        assert len(remaining) == 3
        classify_assertions(assertions)
        assert solve_factored(assertions).verdict is not FactoredVerdict.UNSAT
        assert _checked(assertions).stage is MdoStage.OUTSIDE


def test_numerals_have_any_length() -> None:
    """Python refuses to read more than 4,300 decimal digits, and Z3 gives numerals as decimal text."""
    digits = "7" * 5_000
    value = 7 * (10**5_000 - 1) // 9
    text = f"(declare-const x Int)(assert (= x {digits}))(assert (= (div x {digits}) (- {digits})))"
    plain, divided = z3.parse_smt2_string(text)
    builder = _PolyBuilder(z3, {})
    assert builder.build(plain.arg(1)) == {(): value}
    assert builder.build(z3.simplify(-plain.arg(1))) == {(): -value}
    ((floor,),) = builder.build(divided.arg(0))
    assert getattr(floor, "div", None) == value


# ------------------------------------------------------------------------------------------------------------
# Real queries
# ------------------------------------------------------------------------------------------------------------

# Stock Z3 settles the representative ones and times out on the others. There, each `sat` has a model that the test
# evaluates, and each `unsat` is a contradiction in the exponent of 2: 4 <= 3 in file 24, and an even number equal to
# an odd one, or 3*i == 1 + 3*j, in files 52, 53 and 62.
_COMMITTED: Mapping[str, MdoVerdict] = {
    "representative/03_qf_mdo_737b96d238.smt2": _UNSAT,
    "representative/04_qf_mdo_dd28f10388.smt2": _UNSAT,
    "representative/05_qf_mdo_e32b5fc4fd.smt2": _UNSAT,
    "representative/06_qf_mdo_44f80f1b14.smt2": _SAT,
    "representative/07_qf_mdo_c76685001c.smt2": _SAT,
    "representative/08_qf_mdo_76d381e73f.smt2": _SAT,
    "z3_timeouts/01_qf_mdo_b44d688757.smt2": _SAT,
    "z3_timeouts/03_qf_mdo_9963f247a0.smt2": _SAT,
    "z3_timeouts/04_qf_mdo_b7d03be6ed.smt2": _SAT,
    "z3_timeouts/05_qf_mdo_25aac060b9.smt2": _SAT,
    "z3_timeouts/24_qf_mdo_12ae8366b9.smt2": _UNSAT,
    "z3_timeouts/52_qf_mdo_a1f7229d35.smt2": _UNSAT,
    "z3_timeouts/53_qf_mdo_4abb354522.smt2": _UNSAT,
    "z3_timeouts/62_qf_mdo_7225db64c2.smt2": _UNSAT,
}


def test_the_committed_queries_are_all_listed() -> None:
    """Every committed `QF_MDO` query has an expected answer above."""
    found = {
        f"{path.parent.name}/{path.name}"
        for path in _QUERIES.glob("*/*.smt2")
        if classify_assertions(list(z3.parse_smt2_file(str(path)))).bucket == "QF_MDO"
    }
    assert found == set(_COMMITTED)


@pytest.mark.parametrize("name", _COMMITTED)
def test_committed_queries_are_settled(name: str) -> None:
    """The recorded queries of `shaperules` in this fragment are answered in few steps.

    Args:
        name: File below the directory of the queries.
    """
    result = _checked(list(z3.parse_smt2_file(str(_QUERIES / name))), MdoLimits(steps=5_000))
    assert result.verdict is _COMMITTED[name]


def test_models_may_be_longer_than_python_prints() -> None:
    """A Fibonacci chain needs a value with more than 100,000 bits, which has no decimal text by default."""
    result = _checked(list(z3.parse_smt2_file(str(_QUERIES / "z3_timeouts/01_qf_mdo_b44d688757.smt2"))))
    assert result.model is not None
    longest = max(result.model.values())
    assert longest.bit_length() > 100_000
    assert sys.get_int_max_str_digits() < longest.bit_length() // 4


# ------------------------------------------------------------------------------------------------------------
# Random queries
# ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family", Family)
@pytest.mark.parametrize("seeds", [range(12)], ids=["seeds"])
def test_seeded_queries_agree_with_the_oracle(family: Family, seeds: range) -> None:
    """The same few queries of every family run each time.

    Args:
        family: Family of the queries.
        seeds: Seeds.
    """
    for seed in seeds:
        _compare(generate(family, seed))


@pytest.mark.usefixtures("impatient")
@pytest.mark.parametrize("family", Family)
def test_the_fallbacks_agree_with_the_oracle(family: Family) -> None:
    """The splits, the bounds of Lemma 3.2 and the pruning give the same answers as the usual path.

    Args:
        family: Family of the queries.
    """
    for seed in range(100, 130):
        _compare(generate(family, seed))


@given(query=queries())
@settings(max_examples=250, deadline=None)
def test_random_queries_agree_with_the_oracle(query: MdoQuery) -> None:
    """The answer is the one of the construction, of an exhaustive search or of stock Z3.

    Args:
        query: A query of any family.
    """
    _compare(query)


def _compare(query: MdoQuery) -> None:
    """Compare the solver with the oracle on one query.

    Args:
        query: The query.
    """
    result = _checked(query.assertions, MdoLimits(steps=100_000))
    if result.model is not None:
        assert query.holds(result.model)
        return
    truth = known_verdict(query, timeout_ms=100)
    if result.verdict is _UNSAT:
        assert str(truth) != "sat", repr(query)
    else:
        assert result.stage is MdoStage.LIMIT
        assert query.family in (Family.LARGE_CONSTANTS, Family.KNOWN_UNSAT), repr(query)


@st.composite
def _conjunctions(draw: st.DrawFn) -> tuple[MdoConjunction, Mapping[str, int], int]:
    """Draw a conjunction over two or three names in a small box.

    Args:
        draw: Draw function Hypothesis passes in.

    Returns:
        The conjunction, the lower bounds and the upper bound of the names, which are part of it.
    """
    names = ("a", "b", "c")[: draw(st.integers(2, 3))]
    cap = 12 if len(names) == 2 else 7

    def term() -> MonomialTerm:
        """Draw a monomial.

        Returns:
            The monomial.
        """
        powers = {name: draw(st.sampled_from((0, 0, 1, 1, 2))) for name in names}
        return MonomialTerm(draw(st.sampled_from((1, 1, 2, 3, 6))), tuple((n, e) for n, e in powers.items() if e))

    comparisons = [
        MdoComparison(term(), draw(st.sampled_from(RelOp)), term()) for _ in range(draw(st.integers(1, 3)))
    ]
    divisibilities = [
        MdoDivisibility(draw(st.sampled_from((2, 3, 4, 6, 12))), term(), draw(st.booleans()))
        for _ in range(draw(st.integers(0, 2)))
    ]
    lows = {name: draw(st.integers(0, 2)) for name in names}
    for name, low in lows.items():
        comparisons.append(MdoComparison(MonomialTerm.var(name), RelOp.GE, MonomialTerm.const(low)))
        comparisons.append(MdoComparison(MonomialTerm.var(name), RelOp.LE, MonomialTerm.const(cap)))
    return MdoConjunction(names, tuple(comparisons), tuple(divisibilities)), lows, cap


@given(drawn=_conjunctions())
@settings(max_examples=300, deadline=None)
def test_random_conjunctions_agree_with_an_exhaustive_search(
    drawn: tuple[MdoConjunction, Mapping[str, int], int],
) -> None:
    """`solve_conjunction` always settles a small bounded conjunction, and it is right.

    Args:
        drawn: Conjunction with its box.
    """
    system, lows, cap = drawn
    result = solve_conjunction(system)
    if result.model is not None:
        assert system.eval(result.model)
        return
    assert result.verdict is _UNSAT
    boxes = [range(lows[name], cap + 1) for name in system.variables]
    for point in itertools.product(*boxes):
        assert not system.eval(dict(zip(system.variables, point, strict=True)))


# ------------------------------------------------------------------------------------------------------------
# Limits
# ------------------------------------------------------------------------------------------------------------

_LIMITED: Mapping[str, tuple[list[Any], MdoVerdict]] = {
    "slice": ([a * b == c * d, a % 4 != 0, a % 3 != 0, a >= 8, a <= 9], _UNSAT),
    "slice sat": ([a * b == c * d, a % 4 != 0, a % 3 != 0, a >= 8, a <= 10], _SAT),
    "joint": ([x * y == 6, x != 1, x != 2, x != 3, x != 6], _UNSAT),
    "joint sat": ([x * y == 30, x != 1, x != 2, x != 3, x != 5, x != 30, x != 15, x != 10], _SAT),
    "zero": ([x * y == x * w, y != w], _SAT),
    "boolean": ([z3.Or(x * y == 7, x * y == 11, x * y == 13), x > 1, y > 1], _UNSAT),
    "boolean sat": ([z3.Or(x * y == 7, x * y == 11, x * y == 12), x > 1, y > 1, x != y], _SAT),
    "tight": ([a * a >= b * c, c >= 2 * b, 2 * b * b >= a * a, b >= 1], _UNSAT),
}


@pytest.mark.parametrize("name", _LIMITED)
def test_a_step_limit_never_changes_an_answer(name: str) -> None:
    """With any number of steps the answer is the right one or `UNKNOWN`, and enough steps give the right one.

    Args:
        name: The query.
    """
    constraints, expected = _LIMITED[name]
    assertions = _natural(*constraints)
    needed = _checked(assertions).stats.steps
    assert _checked(assertions, MdoLimits(steps=needed)).verdict is expected
    for steps in range(0, needed, max(1, needed // 40)):
        result = _checked(assertions, MdoLimits(steps=steps))
        assert result.verdict in (expected, _UNKNOWN)
        if result.verdict is _UNKNOWN:
            assert result.stage is MdoStage.LIMIT
    assert _checked(assertions, MdoLimits(steps=0)).verdict is _UNKNOWN


@pytest.mark.parametrize("steps", [0, 15, 40, 80])
def test_a_limit_while_a_conflict_shrinks_is_no_conflict(steps: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A literal is dropped from a conflict only when the rest is refuted, not when the steps for it run out.

    Args:
        steps: Steps for each literal.
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(qf_mdo_solver, "_SHRINK_STEPS", steps)
    _agree([z3.Or(x * y == 7, z3.And(x * y == 12, x != y)), x > 1, y > 1], _SAT)
    _agree([z3.Or(z3.And(x * y == 6, x > 6), z3.And(x * y == 6, y > 2)), x > 1, y > 1], _SAT)
    for seed in range(40):
        _compare(generate(Family.BOOLEAN, seed))


def test_the_other_limits_give_unknown() -> None:
    """The length of a model, the number of implicants and hard constants are limits too."""
    chain = z3.Ints("n0 n1 n2 n3 n4 n5 n6 n7 n8")
    squares = [q == p * p for p, q in itertools.pairwise(chain)]
    long = _checked(_natural(chain[0] >= 2, *squares), MdoLimits(model_bits=100))
    assert (long.verdict, long.stage) == (_UNKNOWN, MdoStage.LIMIT)
    assert _checked(_natural(chain[0] >= 2, *squares), MdoLimits(model_bits=300)).verdict is _SAT

    primes = _natural(z3.Or(*(x * y == p for p in (2, 3, 5, 7, 11, 13))), x >= 2, y >= 2)
    assert _checked(primes, MdoLimits(implicants=2)).stage is MdoStage.LIMIT

    # Two primes of 61 and 89 bits: Pollard's rho finds neither in the few steps it gets.
    hard = _natural(x * y == (2**61 - 1) * (2**89 - 1), x >= 2, y >= 2)
    assert _checked(hard, MdoLimits(factor_steps=10)).stage is MdoStage.LIMIT
    # A Mersenne prime above the range where the primality test is a proof.
    assert _checked(_natural(x * y == 2**127 - 1, x >= 2, y >= 2)).stage is MdoStage.LIMIT


def test_a_bound_that_does_not_factor_is_replaced_by_its_neighbour() -> None:
    """`x < 2**127` is `x <= 2**127 - 1`, whose constant is a prime too long to prove prime."""
    assert _checked(_natural(x <= 2**127 - 1, x >= 2**127, y >= 1)).verdict is _UNSAT
    assert _checked(_natural(x * y <= 2**127 - 1, x * y > 2**126, x >= 2, y >= 2)).verdict is _SAT
    assert _checked(_natural(x * y >= 2**127 + 1, x * y <= 2**127, x >= 2)).verdict is _UNSAT


def test_deep_case_distinctions_are_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nesting is counted, so that it ends in `UNKNOWN` instead of an overflow of Python's stack.

    Args:
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(qf_mdo_system, "_MAX_FRAMES", 7)
    assert _checked(_natural(x * y == 6, x >= 2)).stage is MdoStage.LIMIT


def test_two_hundred_names_that_may_be_zero_are_no_problem() -> None:
    """Signs are guessed for all names at once and not one after the other."""
    names = [z3.Int(f"n{i}") for i in range(200)]
    assert _checked(_natural(*(p * q != 6 for p, q in itertools.pairwise(names)))).verdict is _SAT


@pytest.mark.parametrize(
    "contradiction", [[2 <= x, x <= 4, y <= 3, 3 * x == 5 * y], [x >= 1, x * x == 2 * y * y]], ids=["bounds", "powers"]
)
def test_names_that_may_be_zero_do_not_multiply_a_refutation(contradiction: list[Any]) -> None:
    """The contradiction does not mention the 28 other names, so it is found before their cases are.

    Args:
        contradiction: Literals over `x` and `y`, which are positive.
    """
    pairs = [z3.Ints(f"a{i} b{i}") for i in range(14)]
    result = _agree([*contradiction, *(p * x <= q * y for p, q in pairs)], _UNSAT)
    assert result.stats.steps < 1_000


@pytest.mark.parametrize("steps", [0, 20, 100, qf_mdo_solver._POSITIVE_PART_STEPS])
def test_the_positive_part_never_changes_an_answer(steps: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The literals over positive names may have a solution, or take too long: then the cases decide.

    Args:
        steps: Steps for these literals.
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(qf_mdo_solver, "_POSITIVE_PART_STEPS", steps)
    _agree([x >= 1, y * w == 0, y * x == w * x, x * x <= 9], _SAT)
    _agree([x >= 1, x * y == x * w, y != w], _UNSAT)
    _agree([x >= 2, x * x == 9, x * y == 2 * w, y * w == 0], _SAT)
    _agree([x >= 2, x * x == 9, x * y == 2 * w, y * w == 0, y >= 1], _UNSAT)
    for seed in range(40):
        _compare(generate(Family.ZERO_VALUES, seed))


def test_answers_do_not_depend_on_earlier_ones() -> None:
    """The same query gives the same model and the same counters again."""
    for family in (Family.SPLIT_PRODUCTS, Family.BOOLEAN, Family.CONSTANT_DISEQUALITIES):
        assertions = generate(family, 3).assertions
        first = solve_qf_mdo(assertions)
        z3.Solver().check(assertions[0])
        assert solve_qf_mdo(assertions) == first


# ------------------------------------------------------------------------------------------------------------
# Checks of the solver on itself
# ------------------------------------------------------------------------------------------------------------


def test_a_wrong_model_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model that fails the original assertions raises, whatever produced it.

    Args:
        monkeypatch: Pytest fixture.
    """

    def ones(self: PositiveSolver, system: PositiveSystem) -> tuple[int, ...]:
        """Answer every system with ones.

        Args:
            self: The solver.
            system: The system.

        Returns:
            Ones.
        """
        del self
        return (1,) * system.size

    monkeypatch.setattr(PositiveSolver, "solve", ones)
    with pytest.raises(AssertionError, match="fails"):
        solve_qf_mdo(_natural(x * y == 6, x >= 1))
    with pytest.raises(AssertionError, match="fails"):
        solve_qf_mdo(_natural(z3.Or(x * y == 6, x * y == 7), x >= 1))
    comparison = MdoComparison(MonomialTerm.var("x"), RelOp.EQ, MonomialTerm.const(6))
    with pytest.raises(AssertionError, match="fails"):
        solve_conjunction(MdoConjunction(("x",), (comparison,), ()))


def test_holds_evaluates_like_the_oracle() -> None:
    """The evaluator of the solver and the one of the oracle agree on every operator and on negative values."""
    terms = [
        x + y - w == 3, -x * y <= w, x - y - w < 2, x / 3 == -2, x / -3 == 2, x % 3 == 1, x % -3 == 1, x**3 == y,
        z3.If(x > y, x, y) == w, z3.Distinct(x, y, w), z3.Xor(x > y, y > w), z3.Implies(x >= y, y >= w),
        z3.And(x > 0, y > 0), z3.Or(x > 0, y > 0), z3.Not(x == y), (x > y) == (y > w), z3.BoolVal(True),
        z3.BoolVal(False),
    ]
    for point in itertools.product((-5, -1, 0, 2, 7), repeat=3):
        model = dict(zip(("x", "y", "w"), point, strict=True))
        for term in terms:
            assert holds([term], model) == evaluate([term], model), (term, model)
    assert not holds([x == 1, y == 2], {"x": 1, "y": 1})


def test_holds_refuses_what_it_cannot_evaluate() -> None:
    """Missing names and operators without a value are errors and not falsehoods."""
    with pytest.raises(KeyError):
        holds([x == y], {"x": 1})
    with pytest.raises(ValueError, match="cannot evaluate"):
        holds([x / y == 1], {"x": 1, "y": 0})
    with pytest.raises(ValueError, match="cannot evaluate"):
        holds([z3.ToReal(x) >= 1], {"x": 1})


# ------------------------------------------------------------------------------------------------------------
# Tiers
# ------------------------------------------------------------------------------------------------------------


def _solver(steps: int = 100_000) -> PositiveSolver:
    """Make a solver for positive names.

    Args:
        steps: Number of steps.

    Returns:
        The solver.
    """
    return PositiveSolver(StepBudget(steps), 1_000_000, 10_000)


@pytest.mark.parametrize(
    ("constraints", "stage"),
    [
        ([x * y == 0], MdoStage.PHASE0),
        ([a * a * b >= 5 * c * c, c >= a, c >= b, c * d <= 5, a >= 1, d >= 1, b * d >= 3], MdoStage.TIER1),
        ([a * b == c * d, a % 4 == 0, b % 4 == 0, c % 4 != 0, d % 8 != 0, c >= 1, d >= 1], MdoStage.TIER2),
        ([a * b == c * d, a % 4 != 0, a % 3 != 0, a >= 8, a <= 9], MdoStage.TIER3),
        ([z3.Or(x * y == 7, x * y == 11), x > 1, y > 1], MdoStage.BOOLEAN),
    ],
)
def test_the_stage_names_the_deepest_part(constraints: list[Any], stage: MdoStage) -> None:
    """Each part of the procedure settles its own kind of query.

    Args:
        constraints: The constraints.
        stage: The part that settles them.
    """
    assert _checked(_natural(*constraints)).stage is stage


def _open_cones() -> Iterator[list[Any]]:
    """List queries with solutions far out only, or with unbounded names.

    Yields:
        Constraints with a solution.
    """
    yield [1000 * x * x > 1999 * y * y, x * x < 2 * y * y]
    yield [10**6 * x * x > (2 * 10**6 - 1) * y * y, x * x < 2 * y * y, x % 2 != 0, y % 3 != 0]
    yield [a * b == c * d, a > c, 100 * a < 101 * c, d >= 1, a % 2 != 0, c % 3 != 0]
    yield [x * y > w * w, x < w, y >= 2 * w, w >= 5]
    yield [x**3 < 2 * y**3, 1000 * x**3 > 1999 * y**3, y >= 1, x % 6 != 0, x * y % 35 != 0]


@pytest.mark.parametrize("shifts", [qf_mdo_cells._SMALL_SHIFTS, ()], ids=["small", "lemma"])
def test_unbounded_cells_are_rounded(shifts: tuple[int, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    """The witness of Lemma 3.2 is found also when no smaller one is tried first.

    Args:
        shifts: Shifts along the recession ray that are tried before the one of the lemma.
        monkeypatch: Pytest fixture.
    """
    monkeypatch.setattr(qf_mdo_cells, "_SMALL_SHIFTS", shifts)
    for constraints in _open_cones():
        _agree(constraints, _SAT)


def test_a_positive_system_is_solved_directly() -> None:
    """`x*y == 12`, `x < y`, `4 !| x`, `3 | x*y`, `x != 1` has the solutions 2*6 and 3*4."""
    system = PositiveSystem(
        size=2,
        equalities=(RatioRow((1, 1), LogRational.from_int(12)),),
        inequalities=(OrderRow((1, -1), _ZERO, True),),
        lower=(PrimeRow(3, (1, 1), 1),),
        upper=(PrimeRow(2, (1, 0), 1),),
        disequalities=(RatioRow((1, 0), _ZERO),),
    )
    solver = _solver()
    assert solver.solve(system) in ((2, 6), (3, 4))
    assert solver.tier is Tier.TIER3
    with pytest.raises(BudgetExceeded):
        _solver(5).solve(system)


def test_logarithms_of_constants_are_exact() -> None:
    """Factoring is right for all small numbers and for products of primes of up to 34 bits."""
    solver = _solver()
    for n in (*range(1, 500), 1_000_003 * 1_000_033, (2**34 - 41) * (2**33 - 9), 3**40 * 5**30):
        powers = [(p, e.numerator) for p, e in solver.log(n).exponents]
        assert math.prod(p**e for p, e in powers) == n
        assert all(all(p % q for q in range(2, min(p, 1000))) for p, _ in powers)
        assert solver.quick_log(n) == solver.log(n)
    assert solver.quick_log(2**127 - 1) is None

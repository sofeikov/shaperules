"""Unit and property tests for the Hilbert bases and minimal solutions of `QF_MDO` prime-exponent systems.

The module under test completes one homogenized monoid row by row. Two independent references check it, and neither
shares code or idea with it:

- *Brute force* over all vectors with a small sum. Pottier (1991) bounds the sum of a minimal solution of `B x = 0` by
  `(1 + max_i sum_j |B_ij|)^rows`, so the enumeration provably contains all of them.
- *Contejean-Devie* completion by unit steps, run in every slice of the spec's definition of `H_p`.
"""
from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterator, Sequence

import pytest
from experimental.tensor_nia import minimal_solutions as module
from experimental.tensor_nia.log_lp import BudgetExceeded, StepBudget
from experimental.tensor_nia.minimal_solutions import (
    PrimeLocalSystem,
    hilbert_basis,
    is_feasible,
    minimal_solutions,
)
from hypothesis import assume, example, given, reject, settings
from hypothesis import strategies as st

Vector = tuple[int, ...]
Bounded = tuple[tuple[Vector, int], ...]

_AMPLE = 200_000
_REFERENCE_STEPS = 60_000
_FIBONACCI_NAMES = 28


class _ReferenceTooSlow(Exception):
    """The unit-step reference needs too many steps for a test."""


def _budget(limit: int = _AMPLE) -> StepBudget:
    """Create a fresh budget.

    Args:
        limit: Largest number of steps.

    Returns:
        A budget with no step spent.
    """
    return StepBudget(limit)


def _row(size: int, plus: Sequence[int], minus: Sequence[int] = ()) -> Vector:
    """Build the coefficient row of `sum(plus) - sum(minus)`, where a repeated index counts again.

    Args:
        size: Number of variables.
        plus: Indices to add.
        minus: Indices to subtract.

    Returns:
        The coefficient row.
    """
    return tuple(plus.count(i) - minus.count(i) for i in range(size))


def _dot(row: Sequence[int], point: Sequence[int]) -> int:
    """Return an inner product, independently of the module under test.

    Args:
        row: First vector.
        point: Second vector.

    Returns:
        `sum_i row[i] * point[i]`.
    """
    return sum(a * v for a, v in zip(row, point, strict=True))


def _below(low: Vector, high: Vector) -> bool:
    """Compare two vectors componentwise.

    Args:
        low: Candidate lower vector.
        high: Candidate upper vector.

    Returns:
        `True` iff `low <= high` in every coordinate.
    """
    return all(a <= b for a, b in zip(low, high, strict=True))


def _simplex(size: int, total: int) -> Iterator[Vector]:
    """List every vector of `N^size` whose entries add up to at most `total`.

    Args:
        size: Number of coordinates.
        total: Largest sum.

    Yields:
        The vectors.
    """
    if size == 0:
        yield ()
        return
    for first in range(total + 1):
        for rest in _simplex(size - 1, total - first):
            yield (first, *rest)


def _is_solution(system: PrimeLocalSystem, point: Vector) -> bool:
    """Check a point against the rows as the spec writes them.

    Args:
        system: System to check.
        point: Point with non-negative entries.

    Returns:
        `True` iff every row holds.
    """
    return (
        all(_dot(row, point) == rhs for row, rhs in system.equalities)
        and all(_dot(row, point) >= bound for row, bound in system.lower)
        and all(_dot(row, point) <= bound for row, bound in system.upper)
    )


def _solutions(system: PrimeLocalSystem, total: int) -> list[Vector]:
    """List every solution whose entries add up to at most `total`.

    Args:
        system: System to solve.
        total: Largest sum.

    Returns:
        The solutions.
    """
    solved = next(((row, rhs) for row, rhs in system.equalities if row and row[-1]), None)
    if solved is None:
        return [point for point in _simplex(system.num_vars, total) if _is_solution(system, point)]
    # The equality determines the last entry, which saves one dimension of the enumeration.
    row, rhs = solved
    found = []
    for head in _simplex(system.num_vars - 1, total):
        last, rest = divmod(rhs - _dot(row[:-1], head), row[-1])
        if rest == 0 and 0 <= last <= total - sum(head) and _is_solution(system, (*head, last)):
            found.append((*head, last))
    return found


def _slice_minimal(solutions: Sequence[Vector], fixed: frozenset[int]) -> list[Vector]:
    """Keep the componentwise minimal vectors of every slice with fixed values on `fixed`.

    Args:
        solutions: Solutions to filter; with every solution, all smaller ones of its slice must be there.
        fixed: Coordinates that are constant on a slice (`F_p`).

    Returns:
        The minimal vectors, sorted.
    """
    minimal: list[Vector] = []
    for point in sorted(solutions, key=sum):
        if not any(all(low[i] == point[i] for i in fixed) and _below(low, point) for low in minimal):
            minimal.append(point)
    return sorted(minimal)


def _pottier_bound(rows: Sequence[Sequence[int]]) -> int:
    """Bound the sum of the entries of a minimal non-zero solution of `rows . x == 0` (Pottier 1991, Theorem 1).

    Args:
        rows: Integer rows.

    Returns:
        `(1 + max_i sum_j |rows[i][j]|)^len(rows)`, which is at least the bound with the rank as exponent.
    """
    widest = max((sum(map(abs, row)) for row in rows), default=0)
    return math.prod(1 + widest for _ in rows)


def _brute_base_set(system: PrimeLocalSystem) -> list[Vector]:
    """Compute `H_p` by enumeration.

    With one slack per bound row and `t = 1`, every element of `H_p` becomes a minimal solution of a homogeneous system,
    so Pottier's bound applies to it.

    Args:
        system: Small system.

    Returns:
        The minimal solutions, sorted.
    """
    rows = [(*row, rhs) for row, rhs in system.equalities]
    rows += [(*row, bound, 1) for row, bound in (*system.lower, *system.upper)]
    return _slice_minimal(_solutions(system, _pottier_bound(rows) - 1), _upper_support(system))


def _upper_support(system: PrimeLocalSystem) -> frozenset[int]:
    """Return `F_p` as the spec defines it.

    Args:
        system: System to read.

    Returns:
        Coordinates with a positive entry in some upper row.
    """
    return frozenset(i for i in range(system.num_vars) if any(row[i] > 0 for row, _ in system.upper))


def _contejean_devie(rows: Sequence[Sequence[int]], size: int, unit: int | None = None) -> list[Vector]:
    """Compute the minimal non-zero solutions of `rows . x == 0` by the unit steps of Contejean and Devie (1994).

    Args:
        rows: Integer rows of length `size`.
        size: Number of variables.
        unit: Coordinate that must stay at most 1, if any.

    Returns:
        The minimal solutions (with `x[unit] <= 1`).

    Raises:
        _ReferenceTooSlow: After `_REFERENCE_STEPS` steps.
    """
    columns = [tuple(row[j] for row in rows) for j in range(size)]
    frontier = {tuple(int(i == j) for i in range(size)): columns[j] for j in range(size)}
    found: list[Vector] = []
    steps = 0
    while frontier:
        found += [point for point, defect in frontier.items() if not any(defect)]
        following: dict[Vector, Vector] = {}
        for point, defect in frontier.items():
            for j in range(size):
                steps += 1
                if steps > _REFERENCE_STEPS:
                    raise _ReferenceTooSlow
                if (j == unit and point[j] == 1) or _dot(defect, columns[j]) >= 0:
                    continue
                grown = tuple(v + (i == j) for i, v in enumerate(point))
                if grown not in following and not any(_below(low, grown) for low in found):
                    following[grown] = tuple(a + b for a, b in zip(defect, columns[j], strict=True))
        frontier = following
    return found


def _slice_base_set(system: PrimeLocalSystem) -> list[Vector]:
    """Compute `H_p` from its definition: the componentwise minimal solutions of every slice, by Contejean-Devie.

    Args:
        system: System whose upper bounds are small.

    Returns:
        The minimal solutions, sorted.

    Raises:
        _ReferenceTooSlow: If one slice needs too many steps.
    """
    if any(bound < 0 for _, bound in system.upper):
        return []
    fixed = sorted(_upper_support(system))
    others = [i for i in range(system.num_vars) if i not in fixed]
    slacks = len(system.lower)
    size = len(others) + slacks + 1
    most = [min(bound // row[i] for row, bound in system.upper if row[i]) for i in fixed]
    found: list[Vector] = []
    for values in itertools.product(*(range(top + 1) for top in most)):
        known = dict(zip(fixed, values, strict=True))
        if any(sum(row[i] * v for i, v in known.items()) > bound for row, bound in system.upper):
            continue
        rows = []
        for k, (row, rhs) in enumerate((*system.lower, *system.equalities)):
            slack = [-int(k == q) for q in range(slacks)]
            rows.append([row[i] for i in others] + slack + [sum(row[i] * v for i, v in known.items()) - rhs])
        for point in _contejean_devie(rows, size, unit=size - 1):
            if point[-1] == 1:
                whole = known | dict(zip(others, point, strict=False))
                found.append(tuple(whole[i] for i in range(system.num_vars)))
    return sorted(found)


def _equality_rows(size: int, top: int) -> st.SearchStrategy[Vector]:
    """Draw coefficient rows, most of them with at least two variables on each side.

    Rows with one variable alone on a side are often substituted away before the completion starts.

    Args:
        size: Number of variables.
        top: Largest absolute value of a coefficient.

    Returns:
        Strategy for rows of length `size`.
    """
    anything = st.tuples(*[st.integers(-top, top)] * size)
    if size < 4:
        return anything
    weight = st.integers(1, top)
    sides = st.tuples(weight, weight, weight.map(int.__neg__), weight.map(int.__neg__))
    wide = st.tuples(sides, st.tuples(*[st.integers(-top, top)] * (size - 4))).map(lambda parts: parts[0] + parts[1])
    return st.one_of(wide.flatmap(st.permutations).map(tuple), anything)


def _place_bounds(draw: st.DrawFn, system: PrimeLocalSystem, highest: int) -> PrimeLocalSystem:
    """Move the right-hand sides of a system so that a drawn point solves it.

    Args:
        draw: Hypothesis draw function.
        system: System whose right-hand sides are replaced.
        highest: Largest entry of the point.

    Returns:
        A system with the same rows and at least one solution.
    """
    point = draw(st.tuples(*[st.integers(0, highest)] * system.num_vars))
    slack = st.integers(0, 2)
    return PrimeLocalSystem(
        system.num_vars,
        tuple((row, _dot(row, point)) for row, _ in system.equalities),
        tuple((row, _dot(row, point) - draw(slack)) for row, _ in system.lower),
        tuple((row, _dot(row, point) + draw(slack)) for row, _ in system.upper),
    )


@st.composite
def _systems(draw: st.DrawFn) -> PrimeLocalSystem:
    """Draw a system of up to five variables with small coefficients, in three of four cases with a solution.

    Args:
        draw: Hypothesis draw function.

    Returns:
        The system.
    """
    size = draw(st.integers(1, 5))
    weights = st.tuples(*[st.sampled_from([0, 0, 1, 2])] * size)
    equalities = st.lists(st.tuples(_equality_rows(size, 3), st.integers(-3, 3)), max_size=3)
    lower = st.lists(st.tuples(weights, st.integers(-1, 4)), max_size=2)
    upper = st.lists(st.tuples(weights, st.integers(-1, 3)), max_size=2)
    system = PrimeLocalSystem(size, *(tuple(draw(rows)) for rows in (equalities, lower, upper)))
    return _place_bounds(draw, system, 2) if draw(st.integers(0, 3)) else system


@st.composite
def _tiny_systems(draw: st.DrawFn) -> PrimeLocalSystem:
    """Draw a system for which Pottier's bound leaves at most about 25,000 vectors to try.

    Args:
        draw: Hypothesis draw function.

    Returns:
        A system with one, two or three rows.
    """
    # Number of variables, number of rows, largest coefficient, and whether an equality determines the last variable.
    shapes = [(5, 1, 3, True), (4, 2, 1, True), (3, 2, 2, True), (3, 3, 1, True), (3, 1, 3, False), (2, 2, 2, False)]
    size, count, top, determined = draw(st.sampled_from(shapes))
    rows: dict[str, list[tuple[Vector, int]]] = {"equalities": [], "lower": [], "upper": []}
    for position in range(count):
        solving = determined and position == 0
        kind = "equalities" if solving else draw(st.sampled_from(sorted(rows)))
        if kind == "equalities":
            row = draw(_equality_rows(size, top))
            assume(row[-1] or not solving)
        else:
            row = draw(st.tuples(*[st.integers(0, top)] * size))
        rows[kind].append((row, draw(st.integers(-1, top))))
    return PrimeLocalSystem(size, tuple(rows["equalities"]), tuple(rows["lower"]), tuple(rows["upper"]))


def _fibonacci() -> tuple[Vector, ...]:
    """Build the chain `w_k = w_{k+1} + w_{k+2}` of `01_qf_mdo_b44d688757.smt2`.

    Returns:
        The 26 coefficient rows over 28 names.
    """
    return tuple(_row(_FIBONACCI_NAMES, [k], [k + 1, k + 2]) for k in range(_FIBONACCI_NAMES - 2))


def _base_set(system: PrimeLocalSystem) -> tuple[Vector, ...]:
    """Call `minimal_solutions`, and reject the drawn system if it is too large for a test.

    Args:
        system: Drawn system.

    Returns:
        The minimal solutions.
    """
    try:
        return minimal_solutions(system, _budget())
    except BudgetExceeded:
        reject()


def _basis(matrix: Sequence[Vector], size: int) -> tuple[Vector, ...]:
    """Call `hilbert_basis`, and reject the drawn matrix if it is too large for a test.

    Args:
        matrix: Drawn rows.
        size: Number of variables.

    Returns:
        The Hilbert basis.
    """
    try:
        return hilbert_basis(matrix, size, _budget())
    except BudgetExceeded:
        reject()


def _point(system: PrimeLocalSystem) -> Vector | None:
    """Call `is_feasible`, and reject the drawn system if it is too large for a test.

    Args:
        system: Drawn system.

    Returns:
        A solution, or `None` if there is none.
    """
    try:
        return is_feasible(system, _budget())
    except BudgetExceeded:
        reject()


# --- Named cases ------------------------------------------------------------------------------------------------------


def test_recession_order_keeps_the_solutions_that_are_not_componentwise_minimal() -> None:
    """The spec's `a*b == c*d, 4 !| a` needs the bases with `v_2(a) = 1`: `H_2` is not only the zero vector."""
    system = PrimeLocalSystem(4, (((1, 1, -1, -1), 0),), (), (((1, 0, 0, 0), 1),))
    assert minimal_solutions(system, _budget()) == ((0, 0, 0, 0), (1, 0, 0, 1), (1, 0, 1, 0))


def test_every_admissible_slice_has_its_own_minimal_solutions() -> None:
    """With `v_1 <= 2`, `v_1 + v_2 <= 3` and one free variable, every admissible pair is a slice of its own."""
    system = PrimeLocalSystem(3, (), (((0, 0, 1), 4),), (((1, 0, 0), 2), ((1, 1, 0), 3)))
    expected = tuple((a, b, 4) for a in range(3) for b in range(4 - a))
    assert minimal_solutions(system, _budget()) == expected


def test_a_redundant_upper_row_still_separates_slices() -> None:
    """In `a + b == c + d` with `a + b <= 1`, all four names are bounded, through `c + d` too."""
    system = PrimeLocalSystem(4, (((1, 1, -1, -1), 0),), (), (((1, 1, 0, 0), 1),))
    expected = ((0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0))
    assert minimal_solutions(system, _budget()) == expected


@pytest.mark.parametrize(("p", "q"), [(1, 1), (1, 4), (2, 2), (3, 5), (8, 8), (20, 20)])
def test_bipartite_reshape_has_the_elementary_matrix_basis(p: int, q: int) -> None:
    """`x_1 * ... * x_p == y_1 * ... * y_q` has the `p * q` generators `x_i + y_j`, and two free names add two."""
    size = p + q + 2
    matrix = [_row(size, range(1, p + 1), range(p + 1, p + q + 1))]
    expected = [_row(size, [i, j]) for i in range(1, p + 1) for j in range(p + 1, p + q + 1)]
    expected += [_row(size, [0]), _row(size, [size - 1])]
    assert hilbert_basis(matrix, size, _budget()) == tuple(sorted(expected))


@pytest.mark.parametrize("order", ["forward", "backward", "shuffled"])
def test_fibonacci_chain(order: str) -> None:
    """The chain has two generators with entries up to 196,418, and no part of the work walks them one by one."""
    rows = list(_fibonacci())
    if order == "backward":
        rows.reverse()
    elif order == "shuffled":
        random.Random(5).shuffle(rows)
    numbers = [0, 1]
    while len(numbers) <= _FIBONACCI_NAMES:
        numbers.append(numbers[-1] + numbers[-2])
    last_zero = tuple(numbers[27 - k] for k in range(28))
    last_one = (*(numbers[26 - k] for k in range(27)), 1)
    assert last_zero[0] == 196_418
    assert last_one[0] == 121_393
    assert hilbert_basis(rows, _FIBONACCI_NAMES, _budget(1_000)) == (last_one, last_zero)


def test_fibonacci_chain_feasibility() -> None:
    """The query of the pure-Skolem path has the smaller witness, and values of `w_0` are decided exactly."""
    chain = tuple((row, 0) for row in _fibonacci())
    second, first = _row(28, [1]), _row(28, [0])
    witness = is_feasible(PrimeLocalSystem(28, chain, ((second, 1),)), _budget(1_000))
    assert witness is not None
    assert witness[:3] == (121_393, 75_025, 46_368)
    # w_0 = 196418 * w_26 + 121393 * w_27.
    for value, solvable in ((317_811, True), (317_810, False), (242_786, True), (100_000, False)):
        point = is_feasible(PrimeLocalSystem(28, (*chain, (first, value))), _budget(1_000))
        assert (point is not None) == solvable
        assert point is None or point[0] == value


def test_magic_squares_have_the_permutation_matrices() -> None:
    """By Birkhoff's theorem the square matrices with equal row and column sums are sums of permutation matrices."""
    k = 4
    rows = [[int(cell // k == i) for cell in range(k * k)] + [-1] for i in range(k)]
    rows += [[int(cell % k == j) for cell in range(k * k)] + [-1] for j in range(k)]
    expected = [
        (*(int(images[cell // k] == cell % k) for cell in range(k * k)), 1)
        for images in itertools.permutations(range(k))
    ]
    assert hilbert_basis(rows, k * k + 1, _budget()) == tuple(sorted(expected))


def test_unit_free_equality() -> None:
    """`x^4 == y^6` has the generator `x = m^3, y = m^2`, and coprime large exponents have one generator."""
    assert hilbert_basis([(4, -6)], 2, _budget()) == ((3, 2),)
    assert hilbert_basis([(100, -99)], 2, _budget()) == ((99, 100),)


def test_reducible_sums_are_dropped_early() -> None:
    """One equality with two-digit exponents stays far below the cost of keeping every partial sum."""
    row = (13, 12, -17, -11)
    assert list(hilbert_basis([row], 4, _budget(2_000))) == sorted(_contejean_devie([row], 4))
    system = PrimeLocalSystem(4, (((2, 3, -4, -3), 17),))
    assert list(minimal_solutions(system, _budget(2_000))) == _slice_base_set(system)


def test_systems_without_rows() -> None:
    """No row: the units generate `N^n`, the zero vector is the only minimal solution, and `N^0` is a point."""
    assert hilbert_basis([], 3, _budget()) == ((0, 0, 1), (0, 1, 0), (1, 0, 0))
    assert minimal_solutions(PrimeLocalSystem(3), _budget()) == ((0, 0, 0),)
    assert is_feasible(PrimeLocalSystem(3), _budget()) == (0, 0, 0)
    assert hilbert_basis([], 0, _budget()) == ()
    assert minimal_solutions(PrimeLocalSystem(0), _budget()) == ((),)
    assert is_feasible(PrimeLocalSystem(0), _budget()) == ()
    assert minimal_solutions(PrimeLocalSystem(0, (((), 1),)), _budget()) == ()


def test_kernel_that_is_only_zero() -> None:
    """A kernel without non-zero vectors has the empty basis."""
    assert hilbert_basis([(1, 1)], 2, _budget()) == ()
    assert hilbert_basis([(1, -1), (1, -2)], 2, _budget()) == ()


@pytest.mark.parametrize(
    "system",
    [
        # x*x == 2*y*y at the prime 2 (`52_qf_mdo_a1f7229d35`): parity.
        PrimeLocalSystem(2, (((2, -2), 1),)),
        # a*b == c*d, 4 | a, 4 | b, 4 !| c, 8 !| d (`24_qf_mdo_12ae8366b9`): 4 <= 3.
        PrimeLocalSystem(
            4, (((1, 1, -1, -1), 0),), (((1, 0, 0, 0), 2), ((0, 1, 0, 0), 2)), (((0, 0, 1, 0), 1), ((0, 0, 0, 1), 2))
        ),
        PrimeLocalSystem(2, (((1, 1), -1),)),
        PrimeLocalSystem(2, (((1, -1), 0), ((1, -1), 1))),
        PrimeLocalSystem(2, (((0, 0), 1),)),
        PrimeLocalSystem(2, (), (((0, 0), 1),)),
        PrimeLocalSystem(2, (), (), (((0, 0), -1),)),
        PrimeLocalSystem(2, (), (), (((1, 0), -1),)),
        PrimeLocalSystem(1, (), (((1,), 3),), (((1,), 2),)),
        # Each row alone has solutions and the pair has rational ones, but their sum has the wrong parity.
        PrimeLocalSystem(4, (((1, 1, -1, -1), 0), ((1, -1, -1, 1), 1))),
        # The same with x + y == 3z and 3z == 1 as a consequence.
        PrimeLocalSystem(3, (((2, 2, -3), 1), ((1, 1, -3), 0)), (), (((1, 1, 0), 2),)),
        # No rational solution: 3 * (x + y + z) <= 3x + 3y + 5z.
        PrimeLocalSystem(3, (((3, 3, 5), 7), ((1, 1, 1), 3))),
    ],
)
def test_empty_systems(system: PrimeLocalSystem) -> None:
    """An empty system gives no minimal solution and no point, by completion and by Z3."""
    assert minimal_solutions(system, _budget()) == ()
    assert is_feasible(system, _budget()) is None
    presolved = module._presolve(system)
    assert presolved is None or module._z3_point(presolved, _budget()) is None


def test_large_right_hand_sides() -> None:
    """Constants such as `2^62` cost about as many steps as there are minimal solutions."""
    exact = PrimeLocalSystem(2, (((1, 1), 1_000),))
    assert minimal_solutions(exact, _budget(5_000)) == tuple((a, 1_000 - a) for a in range(1_001))
    at_least = PrimeLocalSystem(3, (), (((1, 1, 1), 62),))
    expected = tuple((a, b, 62 - a - b) for a in range(63) for b in range(63 - a))
    assert minimal_solutions(at_least, _budget(10_000)) == expected
    assert minimal_solutions(PrimeLocalSystem(1, (), (((1,), 10**9),)), _budget(100)) == ((10**9,),)
    assert minimal_solutions(PrimeLocalSystem(1, (((1,), 10**9),)), _budget(100)) == ((10**9,),)


def test_lower_rows_round_up() -> None:
    """`2v >= 3` means `v >= 2`, and `2v <= 3` means `v <= 1`."""
    assert minimal_solutions(PrimeLocalSystem(1, (), (((2,), 3),)), _budget()) == ((2,),)
    assert minimal_solutions(PrimeLocalSystem(1, (), (), (((2,), 3),)), _budget()) == ((0,), (1,))


# --- Against brute force and against a second algorithm ---------------------------------------------------------------


@settings(max_examples=400, deadline=None)
@given(system=_tiny_systems())
def test_minimal_solutions_against_brute_force(system: PrimeLocalSystem) -> None:
    """`H_p` matches the enumeration of a simplex that provably contains it, and emptiness matches too."""
    expected = _brute_base_set(system)
    assert list(_base_set(system)) == expected
    point = _point(system)
    assert (point is not None) == bool(expected)
    assert point is None or _is_solution(system, point)


@settings(max_examples=250, deadline=None)
@given(
    matrix=st.one_of(
        st.lists(_equality_rows(5, 4), min_size=1, max_size=1),
        st.lists(_equality_rows(4, 1), min_size=2, max_size=2),
        st.lists(_equality_rows(3, 2), min_size=2, max_size=2),
    )
)
def test_hilbert_basis_against_brute_force(matrix: list[Vector]) -> None:
    """The Hilbert basis matches the enumeration of a simplex that provably contains it."""
    size = len(matrix[0])
    kernel = PrimeLocalSystem(size, tuple((row, 0) for row in matrix))
    points = [point for point in _solutions(kernel, _pottier_bound(matrix)) if any(point)]
    assert list(_basis(matrix, size)) == _slice_minimal(points, frozenset())


@settings(max_examples=600, deadline=None)
@given(system=_systems())
@example(PrimeLocalSystem(3, (((2, -3, -1), 0),), (((1, 1, 0), 2),), (((0, 1, 1), 3),)))
def test_against_contejean_devie_slice_by_slice(system: PrimeLocalSystem) -> None:
    """Both functions agree with completion by unit steps, slice by slice as the spec defines `H_p`."""
    matrix = [row for row, _ in system.equalities]
    try:
        base_set = _slice_base_set(system)
        basis = sorted(_contejean_devie(matrix, system.num_vars))
    except _ReferenceTooSlow:
        reject()
    assert list(_base_set(system)) == base_set
    assert list(_basis(matrix, system.num_vars)) == basis


@settings(max_examples=250, deadline=None)
@given(system=_systems())
def test_every_solution_is_a_base_plus_generators(system: PrimeLocalSystem) -> None:
    """Lemma 3.1: the solutions with a small sum are exactly the sums of one base and generators off `F_p`."""
    total = {1: 30, 2: 20, 3: 12, 4: 8, 5: 6}[system.num_vars]
    fixed = _upper_support(system)
    generators = _basis([row for row, _ in system.equalities], system.num_vars)
    recession = [g for g in generators if not any(g[i] for i in fixed)]
    reached = {h for h in _base_set(system) if sum(h) <= total}
    frontier = list(reached)
    while frontier:
        point = frontier.pop()
        for generator in recession:
            grown = tuple(a + b for a, b in zip(point, generator, strict=True))
            if sum(grown) <= total and grown not in reached:
                reached.add(grown)
                frontier.append(grown)
    assert reached == set(_solutions(system, total))


@settings(max_examples=250, deadline=None)
@given(system=_systems(), seed=st.integers(0, 2**16))
def test_result_does_not_depend_on_how_the_system_is_written(system: PrimeLocalSystem, seed: int) -> None:
    """Reordered rows and names, scaled rows and a redundant sum of equalities change nothing but the order of names."""
    rng = random.Random(seed)
    order = list(range(system.num_vars))
    rng.shuffle(order)

    def rewrite(rows: Bounded, signs: tuple[int, ...]) -> Bounded:
        """Reorder and scale rows.

        Args:
            rows: Rows to rewrite.
            signs: Signs a scale factor may have.

        Returns:
            Equivalent rows over the reordered names.
        """
        changed = []
        for row, bound in rows:
            factor = rng.choice((1, 2, 3)) * rng.choice(signs)
            changed.append((tuple(factor * row[i] for i in order), factor * bound))
        rng.shuffle(changed)
        return tuple(changed)

    equalities = system.equalities
    if len(equalities) >= 2:
        (first, a), (second, b) = equalities[:2]
        equalities = (*equalities, (tuple(x + y for x, y in zip(first, second, strict=True)), a + b))
    other = PrimeLocalSystem(
        system.num_vars, rewrite(equalities, (1, -1)), rewrite(system.lower, (1,)), rewrite(system.upper, (1,))
    )
    expected = sorted(tuple(v[i] for i in order) for v in _base_set(system))
    assert list(_base_set(other)) == expected


# --- Feasibility through Z3, and limits -------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(system=_systems())
def test_z3_and_completion_agree_on_feasibility(system: PrimeLocalSystem) -> None:
    """The Z3 path gives a checked point exactly when a minimal solution exists."""
    solutions = _base_set(system)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_FEASIBILITY_STEPS", 0)
        point = _point(system)
    assert (point is not None) == bool(solutions)
    assert point is None or _is_solution(system, point)


def test_feasibility_when_the_basis_is_out_of_reach() -> None:
    """`is_feasible` settles a system whose minimal solutions do not fit the same budget."""
    size = 12
    rows = (_row(size, [0, 1, 2, 3], [4, 5, 6, 7]), _row(size, [0, 4, 8, 9], [1, 5, 10, 11]))
    lower = tuple((_row(size, [i, i + 4]), 40) for i in range(4))
    system = PrimeLocalSystem(size, tuple((row, 0) for row in rows), lower)
    with pytest.raises(BudgetExceeded):
        minimal_solutions(system, _budget(20_000))
    budget = _budget(20_000)
    point = is_feasible(system, budget)
    assert point is not None
    assert _is_solution(system, point)
    again = _budget(20_000)
    assert is_feasible(system, again) == point
    assert again.spent == budget.spent > module._FEASIBILITY_STEPS


@settings(max_examples=250, deadline=None)
@given(system=_systems(), limit=st.integers(0, 60))
def test_a_limit_never_changes_an_answer(system: PrimeLocalSystem, limit: int) -> None:
    """Under any limit each function raises or gives the full answer: a limit is never read as "empty"."""
    matrix = [row for row, _ in system.equalities]
    solutions = _base_set(system)
    basis = _basis(matrix, system.num_vars)
    try:
        assert minimal_solutions(system, _budget(limit)) == solutions
    except BudgetExceeded:
        pass
    try:
        assert hilbert_basis(matrix, system.num_vars, _budget(limit)) == basis
    except BudgetExceeded:
        pass
    try:
        assert (is_feasible(system, _budget(limit)) is not None) == bool(solutions)
    except BudgetExceeded:
        pass


def test_exhausted_budgets_raise() -> None:
    """Every function stops with `BudgetExceeded`, also when Z3 answers `unknown` or has no step left."""
    system = PrimeLocalSystem(4, (((3, 5, -7, -4), 1),), (((1, 1, 1, 1), 9),))
    with pytest.raises(BudgetExceeded):
        hilbert_basis([(3, 5, -7, -4)], 4, _budget(5))
    with pytest.raises(BudgetExceeded):
        minimal_solutions(system, _budget(5))
    for limit in (0, 1, 5):
        with pytest.raises(BudgetExceeded):
            is_feasible(system, _budget(limit))
    presolved = module._presolve(system)
    assert presolved is not None
    with pytest.raises(BudgetExceeded, match="unknown"):
        module._z3_point(presolved, _budget(1))
    with pytest.raises(BudgetExceeded, match="exceeded"):
        module._z3_point(presolved, _budget(0))


def test_steps_bound_the_work_and_the_memory() -> None:
    """A `p x q` equality costs exactly `p * q` steps, each minimal solution at least one, and long scans count too."""
    row = _row(16, range(8), range(8, 16))
    assert len(hilbert_basis([row], 16, _budget(64))) == 64
    with pytest.raises(BudgetExceeded):
        hilbert_basis([row], 16, _budget(63))
    constant = PrimeLocalSystem(2, (((1, 1), 1_000),))
    with pytest.raises(BudgetExceeded):
        minimal_solutions(constant, _budget(1_000))
    # 1,998 sums, each compared with up to 999 generators.
    with pytest.raises(BudgetExceeded):
        hilbert_basis([(1_000, -999)], 2, _budget(4_000))


def test_the_budget_is_shared_across_calls() -> None:
    """Steps add up in the caller's budget, for the completion and for Z3."""
    budget = _budget()
    hilbert_basis([(3, 5, -7, -4)], 4, budget)
    after_basis = budget.spent
    assert after_basis > 0
    system = PrimeLocalSystem(4, (((3, 5, -7, -4), 1),), (((1, 1, 1, 1), 9),))
    minimal_solutions(system, budget)
    after_minimal = budget.spent
    assert after_minimal > after_basis
    presolved = module._presolve(system)
    assert presolved is not None
    module._z3_point(presolved, budget)
    after_z3 = budget.spent
    assert after_z3 > after_minimal
    # Settled without Z3, by the few steps of the completion.
    assert is_feasible(PrimeLocalSystem(4, (((1, 1, -1, -1), 0),), (((1, 1, 0, 0), 2),)), budget) is not None
    assert after_z3 < budget.spent < after_z3 + 50


# --- Inputs and exact checks ------------------------------------------------------------------------------------------


def test_invalid_systems_are_rejected() -> None:
    """Negative sizes, wrong lengths and negative entries of bound rows raise `ValueError`."""
    with pytest.raises(ValueError, match="num_vars"):
        PrimeLocalSystem(-1)
    with pytest.raises(ValueError, match="length"):
        PrimeLocalSystem(2, (((1,), 0),))
    with pytest.raises(ValueError, match="length"):
        hilbert_basis([(1, -1, 0)], 2, _budget())
    for name in ("lower", "upper"):
        with pytest.raises(ValueError, match="non-negative"):
            PrimeLocalSystem(2, **{name: (((1, -1), 0),)})


def test_system_helpers() -> None:
    """`bounded_coordinates` is `F_p`, and `contains` checks signs, length and every kind of row."""
    system = PrimeLocalSystem(3, (((1, -1, 0), 0),), (((0, 0, 1), 1),), (((1, 0, 0), 2), ((0, 0, 0), 5)))
    assert system.bounded_coordinates() == {0}
    assert system.contains((2, 2, 1))
    for point in ((3, 3, 1), (1, 2, 1), (1, 1, 0), (-1, -1, 1), (1, 1)):
        assert not system.contains(point)


def test_wrong_vectors_do_not_leave_the_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """A computed vector that fails the original rows raises `AssertionError` instead of being returned."""
    system = PrimeLocalSystem(3, (((2, -3, 1), 0),), (((1, 0, 0), 1),))
    monkeypatch.setattr(module, "_irreducibles", lambda *_: ([(1, 1, 0)], [(1, 1, 0)]))
    with pytest.raises(AssertionError):
        hilbert_basis([(2, -3, 1)], 3, _budget())
    with pytest.raises(AssertionError):
        minimal_solutions(system, _budget())
    with pytest.raises(AssertionError):
        is_feasible(system, _budget())

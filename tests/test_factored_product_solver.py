"""Unit and property tests for the factored-product pre-pass.

The reference is `tests/mdo_oracle.py`, which shares no code with the pre-pass: it enumerates every solution of a query
in a box, evaluates formulas exactly and asks stock Z3. Its `solutions` computes a name `f` from an equality `f == L`,
so one enumeration of the factored formula checks at once that every solution of the query, extended by the values of
the factors, satisfies the abstraction, and that the factored formula has no other solutions.
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import z3
from experimental.tensor_nia import factored_product_solver as module
from experimental.tensor_nia.factored_product_solver import (
    Answer,
    AssertionSolver,
    FactoredQuery,
    FactoredStage,
    FactoredVerdict,
    factor_query,
    satisfies,
    solve_factored,
    stock_z3,
)
from experimental.tensor_nia.qf_mdo_ir import LoweringStatus, lower_to_mdo_ir
from experimental.tensor_nia.qf_mdo_solver import MdoLimits, MdoResult, MdoStage, MdoStats, MdoVerdict
from experimental.tensor_nia.smt_classifier import (
    FloorAtom,
    ModAtom,
    Poly,
    RelOp,
    VarAtom,
    VarKind,
    _collect_ast_vars,
    _poly_freeze,
)
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.mdo_oracle import Verdict, evaluate, solutions, z3_verdict

_QUERIES = Path(__file__).resolve().parent.parent / "experimental" / "tensor_nia" / "benchmarks" / "queries"
_BOX = range(-3, 7)
_EXAMPLES = 120
_SOLVED_EXAMPLES = 40
_CONTEXT = z3.Context()
a, b, c, d, m, n, x, y = z3.Ints("a b c d m n x y", _CONTEXT)


def _z3(assertions: Sequence[Any]) -> Answer:
    """Decide assertions with stock Z3 under a small deterministic limit.

    Args:
        assertions: Z3 Boolean expressions.

    Returns:
        Verdict and model.
    """
    answer = stock_z3(timeout_ms=1000, rlimit=400_000)(assertions)
    assert isinstance(answer, Answer)
    return answer


def _parse(path: str) -> list[Any]:
    """Read a committed query.

    Args:
        path: File below the query directory.

    Returns:
        Its assertions in a new context.
    """
    return list(z3.parse_smt2_string((_QUERIES / path).read_text(encoding="utf-8"), ctx=z3.Context()))


def _names(assertions: Sequence[Any]) -> tuple[str, ...]:
    """List the names of assertions.

    Args:
        assertions: Z3 Boolean expressions.

    Returns:
        The sorted names.
    """
    return tuple(sorted({name for assertion in assertions for name in _collect_ast_vars(assertion, z3)}))


def _points(assertions: Sequence[Any], names: Sequence[str], box: range = _BOX) -> set[tuple[int, ...]]:
    """Enumerate the solutions of assertions in a box and keep the values of some names.

    Args:
        assertions: Z3 Boolean expressions of one context.
        names: Names to keep. A name that is not in the assertions takes every value of the box.
        box: Range of every name without a prefix `p:` or `f`; the others are computed from their equalities.

    Returns:
        The distinct values of `names`.
    """
    context = assertions[0].ctx if len(assertions) else _CONTEXT
    held = [*assertions, *(z3.Int(name, context) == z3.Int(name, context) for name in names)]
    ranges = {name: box for name in _names(held) if not name.startswith(("p:", "f:"))}
    return {tuple(point[name] for name in names) for point in solutions(held, ranges)}


def _definitions(query: FactoredQuery) -> list[dict[str, int]]:
    """Write the polynomials of the new names without the atom types.

    Args:
        query: Result of the pre-pass.

    Returns:
        For each new name a mapping from a product, as text, to its coefficient. The constant term has the key `1`.
    """
    return [_readable(poly) for poly in query.definitions.values()]


def _readable(poly: Poly) -> dict[str, int]:
    """Write a polynomial without the atom types.

    Args:
        poly: The polynomial.

    Returns:
        A mapping from a product, as text, to its coefficient.
    """
    return {
        "*".join(atom.name if isinstance(atom, VarAtom) else type(atom).__name__ for atom in mono) or "1": coeff
        for mono, coeff in poly.items()
    }


def _entails(query: FactoredQuery, claim: Callable[..., Any], *names: str) -> bool:
    """Check with stock Z3 that the abstraction implies a claim.

    Args:
        query: Result of the pre-pass.
        claim: Builds the claim from integer names.
        names: The names.

    Returns:
        Whether the abstraction without the claim is refuted.
    """
    terms = [z3.Int(name, query.context) for name in names]
    return _z3([*query.abstraction, z3.Not(claim(*terms))]).verdict is FactoredVerdict.UNSAT


def _atoms(formulas: Sequence[Any]) -> list[Any]:
    """List the atoms of formulas.

    Args:
        formulas: Z3 Boolean expressions.

    Returns:
        The maximal subformulas that are neither conjunctions, disjunctions nor negations.
    """
    found: list[Any] = []
    stack = list(formulas)
    while stack:
        node = stack.pop()
        if z3.is_and(node) or z3.is_or(node) or z3.is_not(node):
            stack.extend(node.children())
        elif not (z3.is_true(node) or z3.is_false(node)):
            found.append(node)
    return found


def _check(assertions: Sequence[Any]) -> FactoredQuery:
    """Check every promise of the pre-pass on one query.

    Args:
        assertions: The query.

    Returns:
        Result of the pre-pass.
    """
    query = factor_query(assertions)
    names = _names(assertions)
    truth = _points(assertions, names)

    # Every solution, extended by the factors, satisfies the abstraction, and the factored formula has no others.
    assert _points(query.factored_formula, names) == truth

    # The values of the new names are the values of their polynomials, and they are not negative.
    for point in sorted(truth)[:5]:
        model = dict(zip(names, point, strict=True))
        values = query.factor_values(model)
        assert all(value >= 0 for value in values.values())
        assert evaluate(query.factored_formula, model | values)
        assert query.is_solution(model)

    # The abstraction holds atoms of the fragment only, and a row of its own bounds every name it uses.
    used = _names(query.abstraction)
    bounds = [row for row in query.abstraction if z3.is_le(row) and z3.is_int_value(row.arg(0))]
    assert {str(row.arg(1)) for row in bounds if row.arg(0).as_long() >= 0} >= set(used)
    for atom in _atoms(query.abstraction):
        assert lower_to_mdo_ir([*bounds, atom]).status is LoweringStatus.LOWERED, atom
    assert not any(name.startswith("p:") for name in used)

    # Where no atom was weakened, the abstraction and the definitions say what the query says.
    if query.stats.dropped == query.stats.weakened == 0:
        plain = [name for name in names if not name.startswith("p:")]
        rest = query.factored_formula[len(query.assertions) :]
        assert _points(rest, plain) == _points(assertions, plain)
    return query


# --------------------------------------------------------------------------------------------
# Random queries
# --------------------------------------------------------------------------------------------

_RELATIONS: tuple[Callable[[Any, Any], Any], ...] = (
    lambda left, right: left == right,
    lambda left, right: left != right,
    lambda left, right: left <= right,
    lambda left, right: left < right,
    lambda left, right: left >= right,
    lambda left, right: left > right,
)


class _QueryMaker:
    """Draws queries full of products of sums, floors, remainders and split products."""

    def __init__(self, choices: random.Random) -> None:
        """Choose the names.

        Args:
            choices: Source of the choices.
        """
        self._choices = choices
        self._names = [a, b, c, d][: choices.randint(2, 4)]
        self._usable = list(self._names)

    def query(self) -> list[Any]:
        """Draw a query. Most names have a lower bound, some may be negative.

        Returns:
            Z3 assertions.
        """
        choices = self._choices
        drawn = []
        for name in self._names:
            low = choices.choice((0, 0, 0, 0, 1, 1, 1, 2, 2, 3, -2, None))
            if low is not None:
                drawn.append(name >= low)
        if choices.randint(0, 3) == 0:
            split = z3.Int("p:0", _CONTEXT)
            drawn.append(split == self._product())
            self._usable.append(split)
        drawn.extend(self._formula(choices.choice((0, 0, 0, 1, 2))) for _ in range(choices.randint(1, 3)))
        if choices.randint(0, 5) == 0:
            drawn.append(z3.Distinct(*self._names))
        if choices.randint(0, 2) == 0:
            drawn.append(self._definition())
        choices.shuffle(drawn)
        return drawn

    def _definition(self) -> Any:
        """Draw an equality that gives a name a term, a remainder or a few values.

        Returns:
            Z3 formula.
        """
        choices = self._choices
        name, other = choices.choice(self._names), choices.choice(self._names)
        kind = choices.randint(0, 4)
        if kind == 0:
            return name == choices.choice((1, 2, 3, -1)) * other + choices.randint(-1, 2)
        if kind == 1:
            return name == choices.randint(-1, 4)
        if kind == 2:
            return name % choices.randint(2, 4) == choices.choice((0, 0, 1, 2))
        if kind == 3:
            return name == other / choices.randint(2, 3)
        return name * self._sum() == choices.choice((1, 2, 3, 4, 6, -1, -2, -6))

    def _sum(self) -> Any:
        """Draw a linear sum.

        Returns:
            Z3 term.
        """
        choices = self._choices
        total = z3.IntVal(choices.choice((0, 0, 1, 1, 2, -1, -1, -2)), _CONTEXT)
        for _ in range(choices.choice((1, 2, 2, 3))):
            total = total + choices.choice((1, 1, 1, 2, 3, -1, -1, -2)) * choices.choice(self._usable)
        return total

    def _atom(self) -> Any:
        """Draw a name, a floor or a remainder.

        Returns:
            Z3 term.
        """
        kind = self._choices.randint(0, 9)
        if kind == 8:
            return self._sum() / self._choices.randint(2, 3)
        if kind == 9:
            return self._sum() % self._choices.randint(2, 4)
        return self._choices.choice(self._usable)

    def _product(self) -> Any:
        """Draw a product of a constant, atoms and sums.

        Returns:
            Z3 term.
        """
        choices = self._choices
        product = z3.IntVal(choices.choice((1, 1, 1, 2, 3)), _CONTEXT)
        for _ in range(choices.randint(1, 2)):
            product = product * self._atom()
        for _ in range(choices.choice((0, 1, 1, 2))):
            product = product * self._sum()
        return product

    def _literal(self) -> Any:
        """Draw an atom.

        Returns:
            Z3 formula.
        """
        choices = self._choices
        kind = choices.randint(0, 11)
        relation = choices.choice(_RELATIONS)
        if kind == 0:
            return self._product() % choices.choice((2, 3, 4, 6)) == choices.choice((0, 0, 1, 2))
        if kind == 1:
            return relation(self._product() % choices.choice((2, 3, 4)), choices.randint(-1, 4))
        if kind == 2:
            return relation(self._sum(), choices.randint(0, 3))
        if kind == 3:
            return relation(self._sum(), self._sum())
        if kind == 4:
            return relation(self._product(), 0)
        if kind == 5:
            return relation(self._product(), choices.randint(-1, 12))
        if kind == 6:
            return relation(self._product(), self._product() + choices.choice((-1, 1)))
        if kind == 7:
            left, right, shift = self._atom(), self._atom(), choices.randint(-1, 2)
            return relation(left * left + shift * left, right * right + shift * right)
        if kind == 8:
            left, right = self._atom(), self._atom()
            other = right * right + choices.randint(-1, 3) * right + choices.randint(-2, 4)
            return relation(left * left + 2 * left, other)
        if kind == 9:
            left, right = self._atom(), self._atom()
            return relation(left * (right + choices.choice((-1, 1, 2))), choices.randint(-2, 3) * right + 2)
        return relation(self._product(), self._product())

    def _formula(self, depth: int) -> Any:
        """Draw a formula.

        Args:
            depth: Largest number of nested connectives.

        Returns:
            Z3 formula.
        """
        kind = self._choices.randint(0, 11) if depth > 0 else 0
        if kind <= 3:
            return self._literal()
        left, right = self._formula(depth - 1), self._formula(depth - 1)
        if kind <= 5:
            return z3.Or(left, right)
        if kind == 6:
            return z3.And(left, right)
        if kind == 7:
            return z3.Not(left)
        if kind == 8:
            return z3.Implies(left, right)
        if kind == 9:
            return left == right
        if kind == 10:
            return z3.Xor(left, right)
        return z3.If(left, right, self._formula(depth - 1))


@settings(max_examples=_EXAMPLES, deadline=None)
@given(st.randoms(use_true_random=False))
def test_every_solution_satisfies_the_abstraction(choices: random.Random) -> None:
    """On random queries the factored formula has exactly the solutions of the query, and nothing exact is lost."""
    _check(_QueryMaker(choices).query())


@pytest.mark.parametrize("seed", range(0, 300, 10))
def test_every_solution_satisfies_the_abstraction_on_fixed_seeds(seed: int) -> None:
    """The same check on seeded queries, which are drawn more evenly than Hypothesis draws them."""
    for step in range(10):
        _check(_QueryMaker(random.Random(seed + step)).query())


@settings(max_examples=_SOLVED_EXAMPLES, deadline=None)
@given(st.randoms(use_true_random=False))
def test_solve_factored_agrees_with_enumeration_and_stock_z3(choices: random.Random) -> None:
    """`UNSAT` contradicts neither a solution in the box nor stock Z3, and every `SAT` model is right."""
    assertions = _QueryMaker(choices).query()
    result = solve_factored(assertions, solver=_z3, rounds=2)
    if result.verdict is FactoredVerdict.UNSAT:
        assert not _points(assertions, _names(assertions))
        assert z3_verdict(assertions, 200) is not Verdict.SAT
    elif result.verdict is FactoredVerdict.SAT:
        assert result.model is not None
        assert evaluate(assertions, result.model)
    else:
        assert result.model is None


# --------------------------------------------------------------------------------------------
# One rule at a time
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "representative/09_cyclic_nia_2b1832cc90.smt2",
        "representative/10_cyclic_nia_e799504868.smt2",
        "representative/01_mixed_poly_single_nl_c0a016f57a.smt2",
        "representative/22_mixed_poly_single_nl_6aab37de24.smt2",
    ],
)
def test_worked_traces_of_the_spec(path: str) -> None:
    """The abstraction alone refutes the four queries that section 5 of the spec works out."""
    result = solve_factored(_parse(path), solver=stock_z3(timeout_ms=5000))
    assert (result.verdict, result.stage) == (FactoredVerdict.UNSAT, FactoredStage.ABSTRACTION)


def test_expanded_products_share_one_name() -> None:
    """Expanded products of `a + b` in several atoms get one name, and a positive common factor cancels."""
    query = _check([a >= 1, b >= 0, x >= 0, c >= 0, 2 * a * a * x + 2 * a * b * x == a * c, a * x + b * x <= 6])
    assert _definitions(query) == [{"a": 1, "b": 1}]
    assert query.stats.dropped == query.stats.weakened == 0
    assert _entails(query, lambda f, x, c: 2 * x * f == c, "f:0", "x", "c")
    assert _entails(query, lambda f, x: x * f <= 6, "f:0", "x")


def test_dominance_is_strict_only_where_another_term_is_positive() -> None:
    """With `a >= 1, b >= 0` the sum `f = a + b` exceeds `b` but only reaches `a`."""
    query = _check([a >= 1, b >= 0, x >= 1, x * a + x * b == y, y >= 0])
    assert _definitions(query)[0] == {"a": 1, "b": 1}
    assert _entails(query, lambda f, b: f > b, "f:0", "b")
    assert _entails(query, lambda f, a: f >= a, "f:0", "a")
    assert not _entails(query, lambda f, a: f > a, "f:0", "a")


def test_dominance_of_a_sum_where_every_term_may_be_zero() -> None:
    """`x * (a + b) >= y` with `a = 0` or `b = 0` keeps both solutions, since no row may be strict."""
    query = _check([a >= 0, b >= 0, x >= 1, a * x + b * x >= 1, a * b == 0])
    assert _points(query.factored_formula, ("a", "b", "x")) >= {(0, 2, 1), (2, 0, 1)}


def test_dominance_of_a_difference() -> None:
    """In `f = a - b` with `a > b` proven, `a` is the sum of `f` and `b`."""
    query = _check([b >= 2, a >= b + 1, x >= 1, c >= 0, a * x - b * x == c])
    assert {"a": 1, "b": -1} in _definitions(query)
    assert _entails(query, lambda f, a: a > f, "f:0", "a")
    assert _entails(query, lambda f, a: f >= 1, "f:0", "a")


def test_ratio_row_closes_the_gap_between_a_sum_and_its_terms() -> None:
    """`b >= 2` gives `1 + b <= 3/2 * b`. Dominance alone leaves this unsatisfiable query open."""
    assertions = [b >= 2, y >= 0, c >= 3, b * c * c == 2 * y + 2 * b * y, c > y]
    query = _check(assertions)
    assert _entails(query, lambda f, b: 2 * f <= 3 * b, "f:0", "b")
    assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT


def test_lower_bound_of_a_factor_needs_the_linear_facts() -> None:
    """Only the solver of linear facts sees `m - n >= 3`. The interval of `m - n` is unbounded."""
    query = _check([n >= 0, m - n >= 3, x >= 1, m * x - n * x <= 4])
    assert {"m": 1, "n": -1} in _definitions(query)
    assert _entails(query, lambda x: x == 1, "x")


def test_product_against_a_term_of_either_sign() -> None:
    """`x*(a - b)` meets a single term whether the term is on the other side or on the same side."""
    facts = [b >= 0, a >= b + 1, x >= 0, c >= 0]
    for relation in _RELATIONS:
        query = _check([*facts, relation(a * x - b * x, c)])
        assert query.stats.dropped == query.stats.weakened == 0
        _check([*facts, relation(a * x + c, b * x + 4)])
        _check([*facts, relation(a * x + c, b * x)])


def test_disequality_moves_a_bound_by_one() -> None:
    """`a >= 2, a != 2` leaves `a >= 3`, and `a <= 5, a != 5` leaves `a <= 4`. No more is cut off."""
    query = _check([a >= 2, a != 2, a <= 5, a != 5])
    assert _points(query.abstraction, ("a",)) == {(3,), (4,)}
    # A product that is not 0 has no factor 0, and a remainder that is not 0 has a dividend that is not 0.
    query = _check([a >= 0, b >= 0, x >= 0, a * b != 0, (x * b) % 3 != 0])
    assert _entails(query, lambda a, b, x: z3.And(a >= 1, b >= 1, x >= 1), "a", "b", "x")


def test_connectives_keep_their_meaning() -> None:
    """Each Boolean connective of readable atoms is translated exactly, with either sign."""
    first, second, third = a >= 2, b * a + b == 4, a % 2 == 0
    for formula in (
        z3.Implies(first, second),
        first == second,
        z3.Xor(first, second),
        z3.Distinct(first, second),
        z3.Distinct(first, second, third),
        z3.If(first, second, third),
        z3.Distinct(a, b, a * b),
    ):
        for signed in (formula, z3.Not(formula)):
            query = _check([a >= 0, b >= 0, signed])
            assert query.stats.dropped == query.stats.weakened == 0


def test_comparison_that_says_nothing_costs_no_name() -> None:
    """`c <= a + b` needs a name for `a + b` only if some row bounds that name from above."""
    query = _check([a >= 0, b >= 0, c >= 0, x >= 0, z3.Or(c <= a + b, x == 1)])
    assert (query.stats.names, query.stats.dropped) == (0, 1)
    assert _points(query.factored_formula, ("a", "b", "c", "x")) >= {(3, 3, 0, 0)}
    query = _check([a >= 0, b >= 0, c >= 0, x >= 0, z3.Or(c <= a + b, x == 1), x * (a + b) == 4])
    assert (query.stats.names, query.stats.dropped) == (1, 0)
    # `a + b <= 2*a*b` is such a row.
    query = _check([a >= 1, b >= 1, c <= a + b, c >= 3 * a * b])
    assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT


def test_pruned_part_takes_its_disjunction_along() -> None:
    """Leaving a comparison out weakens: a conjunction keeps its other parts, a disjunction goes as a whole."""
    factor = _poly_freeze({(VarAtom("a", VarKind.DIM),): 1, (VarAtom("b", VarKind.DIM),): 1})
    name = module._Product(1, (_poly_freeze({(VarAtom("c", VarKind.DIM),): 1}),))
    loose = module._Comparison(module._Product(1, (factor,)), RelOp.GE, name, frozenset({factor}))
    firm = module._Comparison(name, RelOp.GE, module._Product(3))
    assert module._prune(module._Junction(False, (loose, firm)), frozenset()) is None
    assert module._prune(module._Junction(True, (loose, firm)), frozenset()) == firm
    assert module._prune(module._Junction(False, (loose, firm)), frozenset({factor})) is not None


def test_linear_solver_that_gives_up_proves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no resources the solver of linear facts answers `unknown`, and only the intervals are left."""
    monkeypatch.setattr(module, "_LINEAR_RLIMIT", 1)
    query = _check([n >= 0, m - n >= 3, x >= 1, m * x - n * x <= 4, a + b == 3 * x, a >= 0, b >= 1])
    assert {"m": 1, "n": -1} not in _definitions(query)


def test_factor_that_may_be_negative_gets_no_name() -> None:
    """`a - b` has no proven sign, so the atom is dropped or split by signs, and no solution is lost."""
    query = _check([a >= 0, b >= 0, c >= 1, d >= 0, a * c - b * c + a * d - b * d >= -4])
    assert all(poly.get("a", 0) * poly.get("b", 0) >= 0 for poly in _definitions(query))
    query = _check([a >= 0, b >= 0, x >= 1, (a - b) * (a - b + 1) * x >= 2])
    assert all(poly.get("a", 0) * poly.get("b", 0) >= 0 for poly in _definitions(query))


def test_bounds_come_from_no_branch() -> None:
    """`a > b` holds in one branch only. A name for `a - b` would lose the solutions of the other branch."""
    branches = z3.Or(z3.And(a >= b + 1, (a - b) * x == 4), z3.And(b >= a + 1, (a - b) * x == -4))
    query = _check([a >= 0, b >= 0, x >= 0, branches])
    assert all(poly.get("a", 0) * poly.get("b", 0) >= 0 for poly in _definitions(query))
    # The same for the bound of a plain name, and for a cancelled factor.
    _check([a >= 0, b >= 0, z3.Or(a >= 3, z3.And(a * x == a * y, b >= 2, x >= 0, y >= 0)), a * b + a <= 9])
    query = _check([a >= 0, z3.Or(b >= 0, a == 2), a * b == -2])
    assert "b" not in _names(query.abstraction)


def test_factor_that_may_be_zero_does_not_cancel() -> None:
    """`a*x == a*y` gives `x == y` for `a >= 1` only."""
    query = _check([a >= 0, x >= 0, y >= 0, a * x == a * y])
    assert (0, 1, 2) in _points(query.factored_formula, ("a", "x", "y"))
    assert not _entails(query, lambda x, y: x == y, "x", "y")
    query = _check([a >= 1, x >= 0, y >= 0, a * x == a * y])
    assert _entails(query, lambda x, y: x == y, "x", "y")
    # The factor is a sum: `(a + b)*x == 0` with `a = b = 0`.
    query = _check([a >= 0, b >= 0, x >= 0, a * x + b * x == 0])
    assert (0, 0, 5) in _points(query.factored_formula, ("a", "b", "x"))


def test_cancelled_floor_keeps_its_own_bound() -> None:
    """The literal `q*x >= 1` proves that the floor `q` is positive, so the abstraction has to repeat it."""
    query = _check([a >= 0, x >= 0, (a / 3) * x >= 1])
    assert query.stats.dropped == query.stats.weakened == 0
    assert not _points(query.factored_formula, ("a", "x")) & {(0, 1), (2, 5)}


@pytest.mark.parametrize("relation", _RELATIONS)
def test_product_against_zero_is_exact(relation: Callable[[Any, Any], Any]) -> None:
    """A product compared with 0 becomes a Boolean combination of linear atoms with the same solutions."""
    for product in (
        (m - n) * (m + n + 1) * b,
        (a - 1) * (b - 1),
        a * a * b * (a - 2),
        a * b - a,
        b * m * m + b * m - b * n * n - b * n,
        -a * (m - n),
    ):
        query = _check([a >= 0, b >= 0, m >= 0, n >= 0, relation(product, 0)])
        assert query.stats.dropped == query.stats.weakened == 0


def test_zero_product_is_refuted_without_a_name() -> None:
    """`b*(m - n)*(m + n + 1) == 0` contradicts `b >= 1` and `m != n`, and needs no new name."""
    query = _check([b >= 1, m >= 0, n >= 0, m != n, b * m * m + b * m == b * n * n + b * n])
    assert not query.definitions
    assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT


def test_product_with_a_hidden_constant() -> None:
    """`a*b - a - b >= 4` is `(a - 1)*(b - 1) >= 5`."""
    query = _check([a >= 1, b >= 1, a * b - a - b >= 4])
    assert {"a": 1, "1": -1} in _definitions(query) and {"b": 1, "1": -1} in _definitions(query)
    assert query.stats.dropped == query.stats.weakened == 0


@pytest.mark.parametrize("residue", range(-1, 13))
def test_remainder_of_a_product(residue: int) -> None:
    """A remainder of a factored product turns into divisibility by prime powers."""
    for relation in _RELATIONS:
        _check([a >= 0, b >= 0, x >= 0, relation((a * x + b * x) % 12, residue)])


def test_divisibility_of_a_product_keeps_its_modulus() -> None:
    """`4 | a*x + b*x` becomes `4 | x*f`, and `t % 12 == 6` says `2 | t`, `4 !| t` and `3 | t`."""
    query = _check([a >= 0, b >= 1, x >= 1, (a * x + b * x) % 4 == 0])
    assert _entails(query, lambda f, x: (f * x) % 4 == 0, "f:0", "x")
    query = _check([a >= 0, b >= 0, (a * b) % 12 == 6])
    assert _entails(query, lambda a, b: z3.And((a * b) % 6 == 0, (a * b) % 4 != 0), "a", "b")
    # Modulo 2 a difference is a sum, which is not negative.
    query = _check([a >= 0, b >= 0, x >= 0, (a * x - b * x) % 2 == 1])
    assert _definitions(query) == [{"a": 1, "b": 1}]


def test_known_divisors_pass_to_a_sum() -> None:
    """`4 | a` makes `a + 2` even and no multiple of 4, so `4 | (a + 2)*x` needs an even `x`."""
    query = _check([a >= 0, a % 4 == 0, x >= 1, (a * x + 2 * x) % 4 == 0])
    assert _entails(query, lambda x: x % 2 == 0, "x")
    query = _check([a >= 0, a % 4 == 0, x >= 1, a * x + 2 * x >= 9])
    assert _entails(query, lambda f: z3.And(f % 2 == 0, f % 4 != 0), "f:0")
    _check([a >= 0, b >= 0, a % 4 == 0, (3 * b) % 6 == 0, x >= 1, a * x + b * x + 6 * x >= 9])
    # `8 | 2*a` is `4 | a` and no more: `a = 4` gives `a + 4 = 8`.
    query = _check([a >= 0, (2 * a) % 8 == 0, x >= 1, a * x + 4 * x >= 9])
    assert _entails(query, lambda f: f % 4 == 0, "f:0")
    # `4 | b` says `2 | (2*a + b)`, and no more: `a = 1, b = 4` gives 6. The coefficient of `a` counts once.
    query = _check([a >= 1, b >= 1, b % 4 == 0, x >= 1, c >= 1, 2 * a * x + b * x == 3 * c])
    assert _entails(query, lambda f: f % 2 == 0, "f:0")
    assert not _entails(query, lambda f: f % 4 == 0, "f:0")


def test_floor_factor_has_a_name_and_an_upper_row() -> None:
    """A floor is a factor like a name, and `3 * (a // 3) <= a`."""
    query = _check([a >= 4, x >= 1, (a / 3) * x == 2])
    assert {"FloorAtom": 1} in _definitions(query)
    assert _entails(query, lambda f, a: 3 * f <= a, "f:0", "a")


def test_floor_rows_bound_the_dividend_on_both_sides() -> None:
    """For `f = t // d` the dividend lies between `d*f` and `d*f + d - 1`, and its factors get rows of their own."""
    query = _check([a >= 1, b >= 1, x >= 1, (a * x + b * x) / 2 > a * b * x])
    assert {"a": 1, "b": 1} in _definitions(query)
    assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT
    query = _check([n >= 0, x >= 1, n * x > 2 * (n / 2) * x + x])
    assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT
    # The remainder is known to be 1 or 2 here, so `3*(a // 3) + 1 <= a`.
    query = _check([a >= 0, a % 3 != 0, x >= 1, (a / 3) * x == 4])
    floor = next(name for name, poly in query.definitions.items() if _readable(poly) == {"FloorAtom": 1})
    assert _entails(query, lambda f, a: 3 * f + 1 <= a, floor, "a")


@pytest.mark.parametrize(
    "assertions",
    [
        [a >= 0, b >= 0, ((a + 1) % 3) * ((1 + a + 2 * b) % 2 + 2) <= (1 + a + 2 * b) % 2 + 2],
        [a >= 0, b >= 0, ((a + b) / 2 - 1) * (a % 2 + 3) <= 0],
        [a >= -1, b >= 1, (b % 2 - 1) * ((b + 1) / 2 + 2) >= 0],
        [a >= 0, b >= 0, (1 - (a + 1) / 3) * ((a + 1) % 2 + 2) >= 0],
    ],
)
def test_literal_that_proves_its_own_sign_stays(assertions: list[Any]) -> None:
    """The bound of a floor or a remainder may come from the literal itself, which then has to state it."""
    query = _check(assertions)
    assert query.stats.weakened == query.stats.dropped == 0


@pytest.mark.parametrize("relation", _RELATIONS[4:])
def test_even_power_does_not_state_a_sign(relation: Callable[[Any, Any], Any]) -> None:
    """The square of a negative floor is positive, so `(a // 2)**2 * (b - 3) >= 0` does not say `a // 2 >= 0`."""
    assertions = [a >= -4, a / 2 <= -1, b >= 0, relation((a / 2) * (a / 2) * (b - 3), 0)]
    query = _check(assertions)
    solution = {"a": -2, "b": 4}
    assert evaluate(assertions, solution)
    assert evaluate(query.abstraction, {**solution, **query.factor_values(solution)})
    assert solve_factored(assertions, solver=_z3).verdict is FactoredVerdict.SAT


def test_split_names_are_replaced_by_their_products() -> None:
    """`p:k` names never reach the abstraction, and a model gives them their values."""
    first, second = z3.Ints("p:0 p:1", _CONTEXT)
    assertions = [a >= 1, b >= 1, x >= 1, second == first + b * x, first == a * x, second == 6, first >= 3]
    query = _check(assertions)
    assert _definitions(query) == [{"a": 1, "b": 1}]
    result = solve_factored(assertions, solver=_z3)
    assert result.model is not None
    assert result.model["p:0"] == result.model["a"] * result.model["x"]
    assert evaluate(assertions, result.model)


def test_split_name_of_a_boolean_is_no_product() -> None:
    """A Boolean name `p:0` with a definition stays in the query."""
    split = z3.Bool("p:0", _CONTEXT)
    result = solve_factored([a >= 0, split == (a > 3), split, a < 5], solver=_z3)
    assert result.verdict is FactoredVerdict.UNKNOWN
    assert result.stats.dropped >= 1
    result = solve_factored([a >= 0, split == (a > 3), split, a < 5], solver=_z3, fallback=_z3)
    assert (result.verdict, result.stage) == (FactoredVerdict.SAT, FactoredStage.FALLBACK)
    assert result.model == {"a": 4, "p:0": True}


def test_atoms_outside_the_fragment_only_weaken() -> None:
    """An atom that has no `QF_MDO` form becomes *true* under any connective, never *false*."""
    odd = a * a + b * c == 7
    lit = a >= 3
    for formula in (
        odd,
        z3.Not(odd),
        z3.Or(odd, lit),
        z3.Not(z3.Or(odd, lit)),
        z3.Not(z3.And(odd, lit)),
        odd == lit,
        z3.Not(odd == lit),
        z3.Xor(odd, lit),
        z3.Implies(odd, lit),
        z3.Implies(lit, odd),
        z3.If(odd, lit, b >= 2),
        z3.Not(z3.If(lit, odd, b >= 2)),
    ):
        query = _check([a >= 0, b >= 0, c >= 0, formula])
        assert query.stats.dropped >= 1
    # The other conjunct of a negated disjunction stays.
    query = _check([a >= 0, b >= 0, c >= 0, z3.Not(z3.Or(odd, lit))])
    assert _entails(query, lambda a: a <= 2, "a")


def test_contradictory_facts_give_false() -> None:
    """A contradiction of the bounds or of the linear facts refutes the query without any name."""
    for assertions in (
        [a >= 3, a <= 2, a * b + a * c == 5],
        [a >= 0, b >= 0, c >= 0, 2 * a + 2 * b + 2 * c == 7],
        [a > b, b > c, c > a],
    ):
        query = _check(assertions)
        assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT


def test_new_names_avoid_the_names_of_the_query() -> None:
    """A query that uses `f:0` itself gets another prefix."""
    taken = z3.Int("f:0", _CONTEXT)
    query = factor_query([taken >= 1, a >= 0, b >= 0, taken * (a + b) == 5])
    assert list(query.definitions) == ["ff:0"]
    assert evaluate(query.factored_formula, {"f:0": 5, "a": 1, "b": 0, "ff:0": 1})


def test_bounds_that_feed_each_other_stay_small() -> None:
    """`a >= b*b, b >= a*a` would square the bounds in each round of propagation."""
    start = time.perf_counter()
    query = factor_query([a >= 2, b >= 2, c >= 0, a >= b * b + 1, b >= a * a + 1, c * (a + b) >= 1])
    assert time.perf_counter() - start < 5
    assert query.stats.dropped == 0


def test_chain_of_squared_splits_stays_small() -> None:
    """Forty squarings would give a monomial of degree `2**40`. The reader keeps the long ones opaque."""
    chain = [z3.Int(f"p:{index}", _CONTEXT) for index in range(41)]
    assertions = [a >= 1, chain[0] == a, *(new == old * old for old, new in zip(chain, chain[1:], strict=False))]
    query = factor_query([*assertions, chain[-1] >= 1, chain[2] <= 16])
    assert query.stats.dropped == 1
    assert _entails(query, lambda a: a <= 2, "a")
    assert query.checked_model({"a": 1}) is not None


def test_nonlinear_floor_of_large_values() -> None:
    """Numerals beyond the 4300 decimal digits Python prints pass through the reader, the writer and the check."""
    huge = 3**12000
    assert module._numeral_value(module._numeral(huge, z3, _CONTEXT), z3) == huge
    assert module._numeral_value(module._numeral(-huge, z3, _CONTEXT), z3) == -huge
    query = factor_query([a >= module._numeral(huge, z3, _CONTEXT), b >= 0, x >= 1, a * x == b * x])
    assert query.checked_model({"a": huge, "b": huge, "x": 1}) is not None
    assert query.checked_model({"a": huge, "b": huge + 1, "x": 1}) is None


# --------------------------------------------------------------------------------------------
# Equalities that give a name a term, equalities with few cases, products against a constant
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fact",
    [
        b == a,
        b == 3,
        b + 1 == 2 * a,
        2 - b == a,
        b == a / 2,
        b == a % 3,
        b % 2 == 1,
        3 * b == a + 1,
        z3.And(b == a, a == c),
        z3.And(b == c + 1, c == a / 2),
        z3.And(b % 2 == 0, b % 3 == 1),
    ],
)
def test_name_that_an_equality_gives_a_term(fact: Any) -> None:
    """The term stands for the name everywhere, in products and in floors, and a model still gives the name a value."""
    for rest in (b * x - a * x == 2, (b * x + x) % 4 != 1, b / 2 + x * (b / 3) >= a, z3.Or(a * b == 6, b * b + x == 5)):
        assertions = [a >= 0, x >= 0, fact, rest]
        _check(assertions)
        result = solve_factored(assertions, solver=_z3, rounds=2)
        assert result.verdict is not FactoredVerdict.UNSAT or not _points(assertions, _names(assertions))
        assert result.model is None or evaluate(assertions, result.model)


def test_replaced_names_get_their_values_back() -> None:
    """The term of `b` uses `c`, which has a term too, so the value of `c` has to come first."""
    assertions = [a >= 4, b == c + 1, c == a / 2, x >= 1, b * x <= 9, d == a * x, z3.Int("p:0", _CONTEXT) == b * d]
    result = solve_factored(assertions, solver=_z3)
    assert result.model is not None and evaluate(assertions, result.model)
    # `a == 2 * (a // 2)` gives no term for `a`, because the term would use `a`.
    query = _check([a >= 1, a <= 3, a == 2 * (a / 2)])
    assert _entails(query, lambda a: a == 2, "a")


def test_equal_names_leave_no_difference() -> None:
    """With `a == b` the product `(a - b) * x` is 0, although no bound of `a - b` is stated."""
    query = _check([a >= 0, x >= 0, a == b, a * x + c == b * x + c + 1])
    assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT
    # The equality holds in one branch only, so nothing is replaced.
    query = _check([a >= 0, b >= 0, x >= 0, z3.Or(a == b, x == 2), a * x == b * x + 2])
    assert (2, 1, 2) in _points(query.factored_formula, ("a", "b", "x"))


def test_floor_of_a_known_remainder_is_exact() -> None:
    """`8 | a` makes `a` equal to `8 * (a // 8)`, and `a % 8 == 3` leaves 3 over."""
    for residue in (0, 3):
        query = _check([a >= 0, b >= 1, a % 8 == residue, a * b != 8 * b * (a / 8) + residue * b])
        assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT
    # Without the literal both remain possible.
    query = _check([a >= 0, b >= 1, a * b != 2 * b * (a / 2)])
    assert _z3(query.abstraction).verdict is FactoredVerdict.SAT


@pytest.mark.parametrize("relation", _RELATIONS)
@pytest.mark.parametrize("constant", [-12, -4, -1, 1, 2, 6])
def test_product_against_a_constant(relation: Callable[[Any, Any], Any], constant: int) -> None:
    """The cofactor of a common factor may have any sign and any degree. No proof of a sign is needed."""
    for product in (a * b - a * c, a * a * b + a * a * c, a * (b * b - c), 2 * a * b * x - 6 * a * b):
        for facts in ([], [a >= 0], [a >= 0, b >= 0, c >= 0]):
            _check([*facts, relation(product, constant)])
    _check([a >= 0, z3.Or(relation(a * b - a * c, constant), b >= c + 2), z3.Or(b >= 1, x == a)])


def test_product_against_a_constant_names_its_cofactor() -> None:
    """`a * (b - c) >= 3` with `a >= 0` proves `b - c >= 1`, and `a * (b - c) <= -3` proves `c - b >= 1`."""
    for left, right in ((b, c), (c, b)):
        query = _check([a >= 0, b >= 0, c >= 0, a * left - a * right >= 3])
        assert {str(left): 1, str(right): -1} in _definitions(query)
        assert _entails(query, lambda f, a: z3.And(a >= 1, f >= 1, a * f >= 3), "f:0", "a")
        # 720 has too many divisors to list them, and the sign of the cofactor follows from its product all the same.
        query = factor_query([a >= 0, b >= 0, c >= 0, a * left - a * right == 720])
        assert _definitions(query)[0] == {str(left): 1, str(right): -1}
        solution = {"a": 144, str(left): 7, str(right): 2}
        assert evaluate(query.factored_formula, {**solution, **query.factor_values(solution)})
    # In a branch the atom says nothing about the other branch.
    query = _check([a >= 0, b >= 0, c >= 0, z3.Or(a * b - a * c >= 3, c == b + 1)])
    assert (0, 0, 1) in _points(query.factored_formula, ("a", "b", "c"))


def test_constant_splits_among_the_common_factors() -> None:
    """`n*n == n*(m // 2) - 1` leaves `n == 1` only, although the sign of `m // 2 - n` is not known."""
    query = _check([n >= 1, m >= 0, n * n == n * (m / 2) - 1])
    assert query.stats.dropped == query.stats.weakened == 0
    assert _entails(query, lambda n, m: z3.And(n == 1, m >= 4, m <= 5), "n", "m")
    # Composite constant, square factor: `a*a*(b - c) == 12` has `a` in 1 and 2.
    query = _check([a >= 0, b >= 0, c >= 0, a * a * b - a * a * c == 12])
    assert _entails(query, lambda a: z3.And(a >= 1, a <= 2), "a")
    # 60 has more divisors than cases are allowed, and then no case may be left out.
    query = _check([a * b + a * c == 60, b >= -20, b <= 20, c == b])
    assert _z3(query.factored_formula).verdict is FactoredVerdict.SAT


def test_equality_with_a_linear_cofactor_has_few_cases() -> None:
    """`m*n + n == 2*m` is `n * (m + 1) == 2*m`, so `m + 1` divides 2."""
    query = _check([m * n + n == 2 * m])
    assert _points(query.factored_formula, ("m", "n")) == {(0, 0), (1, 1), (-2, 4), (-3, 3)}
    query = _check([m >= 0, n >= 0, m * n + n == 2 * m])
    assert query.stats.dropped == query.stats.weakened == 0
    assert _points(query.abstraction, ("m", "n")) == {(0, 0), (1, 1)}
    # `n * (2*m + 1) == m*m + 5`, so `2*m + 1` divides `4 * (m*m + 5)`, which leaves 21 when it is divided.
    query = _check([m >= 0, n >= 0, 2 * m * n + n == m * m + 5])
    assert _points(query.abstraction, ("m", "n"), range(0, 12)) == {(0, 5), (1, 2), (3, 2), (10, 5)}


def test_difference_of_quadratics_has_few_cases() -> None:
    """Two squares that are close to each other are equal or small: `m*m + 2*m == n*n` has only `n == 0`."""
    query = _check([m >= 1, n >= 1, m * m + 2 * m == n * n])
    assert _z3(query.abstraction).verdict is FactoredVerdict.UNSAT
    query = _check([m * m + 2 * m == n * n])
    assert _points(query.factored_formula, ("m", "n")) == {(0, 0), (-2, 0)}
    query = _check([m >= 0, n >= 0, 3 * m * m + 3 * m == 3 * n * n + 12])
    assert _entails(query, lambda m, n: z3.And(m == 4, n == 4), "m", "n")
    for relation in _RELATIONS[:2]:
        for shift in range(-3, 4):
            _check([relation(a * a + shift * a, b * b + 2 * b + 3)])
            _check([a >= 0, relation(2 * a * a + a, 2 * b * b + shift * b - 1)])


def test_cases_have_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A literal whose cases do not fit into the budget of the query stays whole."""
    literals = [a * b + a * c == 6, a * b + a * x == 6, a * c + a * x == 6]
    full = factor_query([a >= 0, *literals])
    monkeypatch.setattr(module, "_MAX_ALL_CASES", 9)
    query = _check([a >= 0, *literals])
    assert len(_atoms(query.abstraction)) < len(_atoms(full.abstraction))


# --------------------------------------------------------------------------------------------
# Limits. None of them may turn into a statement about the query.
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("assertions", "solution"),
    [
        ([a >= 2**129, a <= 2**130], {"a": 2**129}),
        ([a >= 0, a >= 2**130, a <= 2**131], {"a": 2**130}),
        ([a >= -(2**130), b >= a, b <= -(2**129), x >= 0, x * b <= -1], {"a": -(2**130), "b": -(2**129), "x": 1}),
        ([a * b * c * d * x >= 1], {"a": 1, "b": -1, "c": -1, "d": 1, "x": 1}),
        (
            [a >= 0, b >= 0, x >= 1, a <= 9, b <= 9, x <= 9, (a * x + b * x) % 10**13 == 5],
            {"a": 5, "b": 0, "x": 1},
        ),
        ([x >= 1, x <= 3, x % 3 == 0], {"x": 3}),
        ([x >= 1, x <= 4, x % 4 == 0], {"x": 4}),
        ([x >= 0, x <= 8, x / 4 == 2], {"x": 8}),
        ([a >= 2**100, b >= 1, a**9 / 7 >= b, (a**9 / 7) ** 9 >= b], {"a": 2**100, "b": 1}),
    ],
)
def test_solution_at_a_limit_is_kept(assertions: Sequence[Any], solution: Mapping[str, int]) -> None:
    """A solution at the edge of a bound, or beyond the largest bound on record, satisfies the abstraction."""
    query = factor_query(assertions)
    assert evaluate(assertions, solution)
    assert evaluate(query.factored_formula, {**solution, **query.factor_values(solution)})


def test_bounds_of_floors_and_remainders_are_those_of_a_loop() -> None:
    """The interval of `v // d` is exact, and the interval of `v % d` holds every value."""
    value: Poly = {(VarAtom("v", VarKind.DIM),): 1}
    negative: Poly = {mono: -1 for mono in value}
    for low in range(-9, 10):
        for high in range(low, 12):
            facts = module._Bounds(
                [
                    module._Literal(_poly_freeze({**value, (): -low}), RelOp.GE),
                    module._Literal(_poly_freeze({**negative, (): high}), RelOp.GE),
                ]
            )
            for divisor in range(1, 6):
                points = range(low, high + 1)
                floor = facts.atom(FloorAtom(_poly_freeze(value), divisor))
                quotients = {point // divisor for point in points}
                assert (floor.low, floor.high) == (min(quotients), max(quotients))
                remainder = facts.atom(ModAtom(_poly_freeze(value), divisor))
                assert all(remainder.holds(point % divisor) for point in points)
                if 0 <= low and high < divisor:
                    assert (remainder.low, remainder.high) == (low, high)


def test_linear_check_that_gives_up_proves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """`unknown` of a later check says nothing about the least value of `a - b`, which is negative here."""
    checks: list[int] = []

    class GivesUp:
        """`QF_LIA` solver that finds a point and then answers `unknown`."""

        def __init__(self, solver: Any) -> None:
            """Wrap a solver."""
            self._solver = solver

        def __getattr__(self, name: str) -> Any:
            """Pass everything but `check` on."""
            return getattr(self._solver, name)

        def check(self, *assumptions: Any) -> Any:
            """Answer only the check without assumptions."""
            checks.append(len(assumptions))
            return z3.unknown if assumptions else self._solver.check()

    original = z3.SolverFor
    monkeypatch.setattr(z3, "SolverFor", lambda logic, ctx=None: GivesUp(original(logic, ctx=ctx)))
    assertions = [a >= 0, b >= 0, x >= 1, a * x - b * x <= 4]
    query = factor_query(assertions)
    solution = {"a": 0, "b": 4, "x": 1}
    assert evaluate(assertions, solution)
    assert evaluate(query.factored_formula, {**solution, **query.factor_values(solution)})
    # After a few checks that prove nothing there are no more.
    many = [a >= 0, b >= 0, x >= 1, *(a * x - k * b * x <= 4 for k in range(1, 40))]
    checks.clear()
    query = factor_query(many)
    assert sum(checks) == module._LINEAR_FAILURES
    assert evaluate(many, solution)
    assert evaluate(query.factored_formula, {**solution, **query.factor_values(solution)})


def test_floor_inside_floors_costs_few_names() -> None:
    """Each floor row could name the floor below it. A deep nest ends with a fixed number of names."""
    nested = x
    for _ in range(40):
        nested = (nested + 1) / 2
    query = factor_query([x >= 1, a >= 1, nested * a + nested * b >= c, b >= 1, c >= 1])
    assert query.stats.names <= module._MAX_FLOOR_NAMES + 8
    model = {"x": 2**41, "a": 1, "b": 2, "c": 3}
    assert evaluate(query.factored_formula, {**model, **query.factor_values(model)})


def test_nested_powers_and_floors_stay_small() -> None:
    """`t = (t*t + t) / 2` has three times the atoms at each step, whether it is written out or uses names."""
    nested = x
    for _ in range(60):
        nested = (nested * nested + nested) / 2
    query = factor_query([x >= 1, nested >= 1, nested * a + nested * b >= 1])
    assert query.stats.dropped >= 1
    chain = [z3.Int(f"v{index}", _CONTEXT) for index in range(60)]
    links = [old == (new * new + new) / 2 for old, new in zip(chain, chain[1:], strict=False)]
    query = factor_query([*links, chain[-1] == 1, chain[0] * a + chain[0] * b == 1, a >= 0, b >= 0])
    assert query.is_solution({"a": 1, "b": 0, **{f"v{index}": 1 for index in range(60)}})
    # The square of `(a + 1) ** 32` would have 65 terms with up to 64 names each, and the next one twice as many.
    squares = [z3.Int(f"p:{index}", _CONTEXT) for index in range(30)]
    steps = [new == old * old for old, new in zip(squares, squares[1:], strict=False)]
    query = factor_query([a >= 0, squares[0] == a + 1, *steps, squares[-1] >= 1])
    assert query.stats.dropped == 1


# --------------------------------------------------------------------------------------------
# Models and the loop
# --------------------------------------------------------------------------------------------


def _script(*answers: Answer) -> Callable[[Sequence[Any]], Answer]:
    """Make a solver that gives prepared answers.

    Args:
        answers: The answers in order; the last one repeats.

    Returns:
        The solver.
    """
    left = list(answers)
    return lambda assertions: left.pop(0) if len(left) > 1 else left[0]


_UNSAT = Answer(FactoredVerdict.UNSAT)
_UNKNOWN = Answer(FactoredVerdict.UNKNOWN)


@pytest.mark.parametrize("divisor", (-3, -2, 2, 3))
def test_exact_check_follows_z3_on_division(divisor: int) -> None:
    """`div`, `mod` and `rem` of negative numbers have the values Z3 gives them."""
    for value in range(-7, 8):
        numeral = z3.IntVal(value, _CONTEXT)
        for term in (numeral / divisor, numeral % divisor, z3.If(numeral < 0, -numeral, numeral) - 1):
            expected = z3.simplify(term).as_long()
            assert satisfies([term == expected], {})
            assert not satisfies([term == expected + 1], {})


def test_exact_check_refuses_what_it_cannot_decide() -> None:
    """A missing name, a division by zero and an unknown function are no proof that a model fits."""
    function = z3.Function("g", z3.IntSort(_CONTEXT), z3.IntSort(_CONTEXT))
    assert not satisfies([a == b], {"a": 1})
    assert not satisfies([a / b == a / b], {"a": 1, "b": 0})
    assert not satisfies([function(a) == function(a)], {"a": 1})
    assert satisfies([z3.Or(a == 1, function(a) == 2)], {"a": 1})
    assert satisfies([z3.Xor(a == 1, a == 2), z3.Distinct(a, b, c), a**3 == 1], {"a": 1, "b": 2, "c": 3})


def _sorts() -> list[tuple[Any, Any]]:
    """Make two different constants of each sort that the exact check does not evaluate.

    Returns:
        The pairs.
    """
    return [
        (z3.RealVal(1, _CONTEXT), z3.RealVal(2, _CONTEXT)),
        (z3.BitVecVal(1, 8, _CONTEXT), z3.BitVecVal(2, 8, _CONTEXT)),
        (z3.StringVal("a", _CONTEXT), z3.StringVal("b", _CONTEXT)),
    ]


@pytest.mark.parametrize("pair", _sorts(), ids=["real", "bit vector", "string"])
def test_exact_check_reads_integers_and_truth_values_only(pair: tuple[Any, Any]) -> None:
    """A constant of another sort has no value. Two such constants are not equal, and nobody claims it."""
    first, second = pair
    for claim in (first == second, first != second, z3.Not(first == second), z3.Distinct(first, second)):
        assert not satisfies([claim], {})
    assert satisfies([z3.Or(first == second, a == 1)], {"a": 1})
    result = solve_factored([a >= 1, first == second], solver=_z3)
    assert (result.verdict, result.model) == (FactoredVerdict.UNKNOWN, None)
    result = solve_factored([a >= 1, first == second], solver=_z3, fallback=stock_z3())
    assert result.verdict is FactoredVerdict.UNSAT


@pytest.mark.parametrize(
    "pair",
    [
        (z3.Int(0, _CONTEXT) == 1, z3.Int("k!0", _CONTEXT) == 2),
        (z3.Int("q", _CONTEXT) == 1, z3.Bool("q", _CONTEXT)),
        (z3.Int("q", _CONTEXT) == 1, z3.Real("q", _CONTEXT) == 2),
    ],
    ids=["number and text", "integer and Boolean", "integer and real"],
)
def test_two_constants_with_one_name_leave_the_query_open(pair: tuple[Any, Any]) -> None:
    """A model by name cannot tell the constants apart, so the query is neither refuted nor solved."""
    for assertions in (list(pair), [a >= 0, *pair]):
        stock = z3.Solver(ctx=_CONTEXT)
        assert stock.check(*assertions) == z3.sat
        for fallback in (None, stock_z3()):
            result = solve_factored(assertions, solver=_z3, fallback=fallback)
            assert (result.verdict, result.model) == (FactoredVerdict.UNKNOWN, None)
    assert not satisfies([pair[0], pair[1]], {"k!0": 1, "q": 1})


def test_terms_with_equal_text_are_different() -> None:
    """The names `n m` and `|n m|` print alike, so `x / (p - q)` and `x / (q - p)` have the same text."""
    first, second = z3.Int("n m", _CONTEXT), z3.Int("|n m|", _CONTEXT)
    assertions = [first == 3, second == 1, x >= 4, x / (first - second) != x / (second - first)]
    result = solve_factored(assertions, solver=_z3)
    assert result.verdict is not FactoredVerdict.UNSAT
    assert satisfies(assertions, {"n m": 3, "|n m|": 1, "x": 4})


def test_exact_check_writes_no_endless_number() -> None:
    """A product, a power or a sum that is too long has no value. `3 ** (10**9)` would fill the memory."""
    result = solve_factored([x >= 10**9, z3.IntVal(3, _CONTEXT) ** x >= 1])
    assert (result.verdict, result.model) == (FactoredVerdict.UNKNOWN, None)
    chain = [z3.Int(f"p:{index}", _CONTEXT) for index in range(41)]
    squares = [new == old * old for old, new in zip(chain, chain[1:], strict=False)]
    for start in (a, z3.IntVal(2, _CONTEXT), a + 1):
        result = solve_factored([a >= 2, chain[0] == start, *squares, chain[-1] >= 1])
        assert (result.verdict, result.model) == (FactoredVerdict.UNKNOWN, None)
    # The last squares have no value, but the query does not depend on them.
    result = solve_factored([a >= 2, chain[0] == a, *squares, chain[2] <= 16])
    assert result.verdict is not FactoredVerdict.UNSAT
    # What all numbers together may take is limited too.
    lengths = module._Lengths()
    assert module._power_value(2, module._VALUE_BITS, lengths) is None
    assert module._product_value([1 << (module._VALUE_BITS // 2)] * 3, lengths) is None
    many = [module._sum_value([1 << (module._VALUE_BITS // 2)], lengths) for _ in range(12)]
    assert many[0] is not None and many[-1] is None
    assert module._product_value([7, 0, 1 << module._VALUE_BITS], lengths) == 0


def test_candidates_have_values_of_limited_length() -> None:
    """The value of a name that an equality gives a power, and of a floor of a power, may be too long to write out."""
    power = a**100
    query = factor_query([a >= 0, b == (power * power + 1) / 3, x >= 1, (power / 5) * x + c * x == 7 * d, c >= 0])
    points = list(query.candidate_models({"a": 1 << 100_000, "x": 1, "c": 0, "d": 1}))
    assert points and all("b" not in point for point in points)
    assert not any(map(query.is_solution, points))
    assert next(query.candidate_models({"a": 2}))["b"] == (4**100 + 1) // 3


def test_numerals_of_any_length_are_read() -> None:
    """A divisor, a modulus and an exponent beyond the decimal digits that Python prints raise nothing."""
    huge = z3.IntVal("7" * 5001, _CONTEXT)
    facts = [a >= 1, b >= 1, x >= 1]
    for fact in ((a * x + b * x) / huge == 0, (a * x + b * x) % huge == 2, a * x + b * x <= huge):
        query = factor_query([*facts, fact])
        assert query.checked_model({"a": 1, "b": 1, "x": 1, "f:0": 2}) == {"a": 1, "b": 1, "x": 1}
    query = factor_query([*facts, a**huge + b * x + a * x >= 1, huge / 3 >= x, huge % huge == 0])
    assert query.is_solution({"a": 1, "b": 1, "x": 1})


def test_numeral_of_millions_of_digits() -> None:
    """The writer builds a numeral from its digits in a loop, not by recursion."""
    huge = (1 << 9_000_000) + 3
    text = module._numeral(huge, z3, _CONTEXT)
    assert z3.simplify(text % (10**9)).as_long() == huge % 10**9


@pytest.mark.parametrize("depth", [300, 460, 1000, 3000])
def test_deep_terms_raise_nothing(depth: int) -> None:
    """A term that is nested deeper than Python can recurse leaves the abstraction, and the exact check reads it."""
    product, total = x, x
    for index in range(depth):
        product = product * (y if index % 2 else a)
        total = 1 - total
    query = factor_query([a >= 1, x >= 1, y >= 1, product >= 1, total >= 0])
    assert query.is_solution({"a": 1, "x": 1, "y": 1})
    result = solve_factored([a >= 1, x >= 1, y >= 1, product >= 1], solver=_script(_UNKNOWN))
    assert result.verdict is FactoredVerdict.UNKNOWN


def test_split_name_of_a_real_number_is_no_product() -> None:
    """A real name `p:0` with a definition stays in the query and raises nothing."""
    split = z3.Real("p:0", _CONTEXT)
    result = solve_factored([a >= 1, split == z3.RealVal("1.5", _CONTEXT)], solver=_z3)
    assert result.verdict is FactoredVerdict.UNKNOWN
    result = solve_factored([a >= 1, a <= 0, split == z3.RealVal("1.5", _CONTEXT)], solver=_z3)
    assert result.verdict is FactoredVerdict.UNSAT


def test_candidates_repair_a_floor() -> None:
    """A model with `f = a // 6` suggests a point with that floor and with the old remainder."""
    query = factor_query([a >= 0, b >= 1, x >= 1, (a / 6) * x == b * x + 2 * b])
    names = {name: _readable(poly) for name, poly in query.definitions.items()}
    floor = next(name for name, poly in names.items() if poly == {"FloorAtom": 1})
    points = list(query.candidate_models({"a": 4, "b": 1, "x": 1, floor: 3}))
    assert {"a": 22, "b": 1, "x": 1} in points
    assert query.checked_model({"a": 4, "b": 1, "x": 1, floor: 3}) == {"a": 22, "b": 1, "x": 1}


def test_candidates_repair_the_factor() -> None:
    """A model with `f != a + b` suggests points with `a = f - b` and `b = f - a`."""
    query = factor_query([a >= 0, b >= 0, x >= 1, a * x + b * x == 6])
    points = list(query.candidate_models({"a": 1, "b": 1, "x": 2, "f:0": 3}))
    assert points[0] == {"a": 1, "b": 1, "x": 2}
    assert {"a": 2, "b": 1, "x": 2} in points and {"a": 1, "b": 2, "x": 2} in points
    model = query.checked_model({"a": 1, "b": 1, "x": 2, "f:0": 3})
    assert model is not None and query.is_solution(model)
    assert query.checked_model({"a": 1, "b": 1, "x": 2, "f:0": 4}) is None


_WRONG = Answer(FactoredVerdict.SAT, {"a": 1, "b": 1, "x": 1, "c": 2, "f:0": 2})
_ALSO_WRONG = Answer(FactoredVerdict.SAT, {"a": 2, "b": 1, "x": 1, "c": 2, "f:0": 3})
_LOOP = [a >= 0, b >= 0, x >= 1, c >= 2, a * x + b * x == 7 * c * c * c]


def test_loop_never_accepts_an_unchecked_model() -> None:
    """A model that does not fit the query is no answer, whoever gives it."""
    result = solve_factored(_LOOP, solver=_script(_WRONG), fallback=_script(_WRONG))
    assert (result.verdict, result.model, result.stage) == (FactoredVerdict.UNKNOWN, None, FactoredStage.OPEN)


def test_loop_proves_nothing_after_an_unproven_exclusion() -> None:
    """Values that were left out without a refutation make a later `UNSAT` worthless."""
    # The last `UNKNOWN` is for the search without replacements.
    result = solve_factored(_LOOP, solver=_script(_WRONG, _UNKNOWN, _UNSAT, _UNKNOWN))
    assert result.verdict is FactoredVerdict.UNKNOWN
    result = solve_factored(_LOOP, solver=_script(_WRONG, _UNSAT, _UNSAT))
    assert (result.verdict, result.stage) == (FactoredVerdict.UNSAT, FactoredStage.FIXED_FACTORS)
    # A refuted round after an open one does not make up for it.
    result = solve_factored(_LOOP, solver=_script(_WRONG, _UNKNOWN, _ALSO_WRONG, _UNSAT, _UNSAT, _UNKNOWN))
    assert result.verdict is FactoredVerdict.UNKNOWN
    # The query with fixed names has a model of its abstraction, but the model does not fit.
    result = solve_factored(_LOOP, solver=_script(_WRONG, _WRONG, _UNSAT, _UNKNOWN))
    assert result.verdict is FactoredVerdict.UNKNOWN
    # The search without replacements has an open round of its own.
    result = solve_factored(_LOOP, solver=_script(_WRONG, _UNKNOWN, _UNKNOWN, _WRONG, _UNKNOWN, _UNSAT))
    assert result.verdict is FactoredVerdict.UNKNOWN


def test_loop_proves_nothing_when_the_solver_gives_up() -> None:
    """`UNKNOWN` of the abstraction is no `UNSAT`, also when the values of a first model are refuted."""
    result = solve_factored(_LOOP, solver=_script(_WRONG, _UNSAT, _UNKNOWN))
    assert result.verdict is FactoredVerdict.UNKNOWN


def test_satisfiable_queries_are_never_refuted() -> None:
    """The loop leaves values out that it did not refute, or it runs out of steps after a refuted choice."""
    y = z3.Int("y", _CONTEXT)
    query = [y >= 2, y <= 4, a >= 0, a <= 3, x >= 2, x <= 5, b >= 2, b <= 5, x == b + 1]
    query.append(2 * a * x + 5 >= a * y + 2 * x * x - 2 * x)
    assert evaluate(query, {"a": 2, "b": 2, "x": 3, "y": 2})
    assert solve_factored(query).verdict is not FactoredVerdict.UNSAT

    query = [a >= 2, a <= 3, b >= 1, b <= 6, x >= 1, x <= 3, y >= 1, y <= 4, a + 2 * b == x * x * x, a != b]
    assert evaluate(query, {"a": 2, "b": 3, "x": 2, "y": 1})
    for steps in range(0, 500, 20):
        assert solve_factored(query, limits=MdoLimits(steps=steps)).verdict is not FactoredVerdict.UNSAT


def test_two_solvers_that_give_up_leave_the_query_open() -> None:
    """`UNKNOWN` of the fallback is no refutation."""
    result = solve_factored(_LOOP, solver=_script(_UNKNOWN), fallback=_script(_UNKNOWN))
    assert (result.verdict, result.model, result.stage) == (FactoredVerdict.UNKNOWN, None, FactoredStage.OPEN)


def test_loop_fixes_the_names_of_multiplied_factors_first() -> None:
    """`f = a + b` stands in a product and `g = c + d` alone, so `a` and `b` get values before `c` and `d`."""
    query = factor_query([*(name >= 1 for name in (a, b, c, d)), x >= 1, a * x + b * x == c + d, c + d <= 9])
    assert query.names_to_fix() == (("a", "b"), ("a", "b", "c", "d"))
    assert factor_query([a >= 0]).names_to_fix() == ()


def test_loop_refutes_a_finite_choice_of_factors() -> None:
    """`x*x == 2*(a + b)` with `a + b` in 3..5 has no solution. Each pair `(a, b)` is refuted on its own."""
    assertions = [a >= 1, a <= 2, b >= 2, b <= 3, x >= 0, x * x == 2 * a + 2 * b, a + b != 8]
    result = solve_factored(assertions, solver=_z3)
    assert result.verdict is FactoredVerdict.UNSAT
    assert not _points(assertions, ("a", "b", "x"))


def test_loop_fixes_factors_to_find_a_model() -> None:
    """The first model of the abstraction does not fit, but its values of `a` and `b` extend to a solution."""
    assertions = [a >= 2, b >= 2, x >= 1, y >= 1, c >= 1, x * y * (a + b) == c * c]
    answers = [Answer(FactoredVerdict.SAT, {"a": 2, "b": 3, "x": 1, "y": 1, "c": 2, "f:0": 1})]

    def solver(given: Sequence[Any]) -> Answer:
        """Give a wrong model first, then the answers of stock Z3."""
        return answers.pop() if answers else _z3(given)

    result = solve_factored(assertions, solver=solver)
    assert (result.verdict, result.stage) == (FactoredVerdict.SAT, FactoredStage.FIXED_FACTORS)
    assert result.model is not None and (result.model["a"], result.model["b"]) == (2, 3)
    assert evaluate(assertions, result.model)


def test_fallback_decides_and_is_named() -> None:
    """When the abstraction stays open, the fallback gets the factored formula and the result says so."""
    assertions = [a >= 0, b >= 0, c >= 0, a * a + b * c == 7, a * a * c + b == 11]
    result = solve_factored(assertions, solver=_z3)
    assert (result.verdict, result.stage) == (FactoredVerdict.UNKNOWN, FactoredStage.OPEN)
    result = solve_factored(assertions, solver=_script(_UNKNOWN), fallback=stock_z3(timeout_ms=2000))
    truth = _points(assertions, ("a", "b", "c"), range(0, 12))
    assert result.stage is FactoredStage.FALLBACK
    assert (result.verdict is FactoredVerdict.SAT) == bool(truth)


def test_default_solver_shares_its_steps_between_all_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a `solver` the abstraction goes to `solve_qf_mdo`. Each call gets the steps that the others left."""
    calls: list[MdoLimits] = []

    def solve_qf_mdo(assertions: Sequence[Any], z3: Any = None, limits: MdoLimits | None = None) -> MdoResult:
        """Record the limits and give a wrong model after 40 steps."""
        assert limits is not None
        calls.append(limits)
        return MdoResult(MdoVerdict.SAT, dict(_WRONG.model or {}), MdoStage.TIER1, "", MdoStats(steps=40))

    monkeypatch.setattr("experimental.tensor_nia.qf_mdo_solver.solve_qf_mdo", solve_qf_mdo)
    assert solve_factored([a >= 0, a <= 1]).verdict is FactoredVerdict.SAT
    assert calls == [MdoLimits()]
    calls.clear()
    limits = MdoLimits(steps=100, model_bits=5_000)
    assert solve_factored(_LOOP, limits=limits).stage is FactoredStage.OPEN
    assert [call.steps for call in calls[:5]] == [100, 60, 20, 0, 0]
    assert {call.model_bits for call in calls} == {5_000}


@pytest.mark.parametrize(
    ("assertions", "expected"),
    [
        # With `1 + 2*n` in place of `d`, the product `m` is a sum of four terms.
        ([d >= 0, m >= 0, n >= 0, d == 1 + 2 * n, m % 2 == 0, m == d * d], FactoredVerdict.UNSAT),
        ([d >= 0, m >= 0, n >= 0, d == 1 + 2 * n, m % 3 == 0, m == d * d, m >= 1], FactoredVerdict.SAT),
        # Only the queries with fixed names have replacements.
        ([a >= 0, b >= 0, c >= 0, c % 5 == 0, b + 2 * a * b == 1 + c, a != 1, b % 2 == 0], FactoredVerdict.SAT),
    ],
    ids=str,
)
def test_a_query_is_also_solved_without_replacements(assertions: list[Any], expected: FactoredVerdict) -> None:
    """An equality that gives a name a sum may hide a product, so the second search keeps the name.

    Args:
        assertions: The query.
        expected: The answer.
    """
    result = solve_factored(assertions)
    assert result.verdict is expected, result.reason
    if result.model is not None:
        assert evaluate(assertions, result.model)


@pytest.mark.parametrize("solver", [None, stock_z3()], ids=["default", "stock"])
def test_loop_excludes_values_of_the_names_that_it_fixed(solver: AssertionSolver | None) -> None:
    """Values that are refuted for all names of the factors are not refuted for a part of these names.

    Args:
        solver: Solver of the abstraction.
    """
    y, w, u = z3.Ints("y w u", _CONTEXT)
    query = [
        x >= 1, x <= 2, y >= 0, w >= 0, u >= 1, y <= 2, w <= 2, u <= 2, u * (u + y) == ((w * y) % 4) * u,
        ((y * x) % 4) * u <= 3,
    ]
    result = solve_factored(query, solver=solver)
    assert result.verdict is FactoredVerdict.SAT
    assert result.model is not None and evaluate(query, result.model)

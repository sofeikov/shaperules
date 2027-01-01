"""Tests of the independent `QF_MDO` oracle: its evaluator, its searches, its use of Z3 and its generators.

The oracle judges the solver, so nothing here trusts it: the evaluator is compared with Z3's own
evaluation, the search with a plain loop, and every generated query with the literals it was made of.
"""
from __future__ import annotations

import ast
import itertools
import math
import random
import time
from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import z3
from experimental.tensor_nia.smt_classifier import Fragment, Subtag, classify_assertions
from hypothesis import example, given, settings
from hypothesis import strategies as st

from . import mdo_oracle
from .mdo_oracle import (
    Family,
    MdoQuery,
    SearchTooLarge,
    UndefinedValue,
    UnsupportedNode,
    Verdict,
    brute_force,
    evaluate,
    generate,
    known_verdict,
    numeral_value,
    queries,
    solutions,
    z3_answer,
    z3_verdict,
)

X, Y, Z = z3.Ints("x y z")
B, C = z3.Bools("b c")
EVERY_FAMILY = pytest.mark.parametrize("family", list(Family))
SEEDS = range(24)


def _rem(left: Any, right: Any) -> Any:
    """Z3's `rem`, which its Python operators do not offer.

    Args:
        left: Dividend.
        right: Divisor.

    Returns:
        The term `(rem left right)`.
    """
    return z3.ArithRef(z3.Z3_mk_rem(left.ctx_ref(), left.as_ast(), right.as_ast()), left.ctx)


def _z3_truths(formulas: Iterable[Any], model: Mapping[str, int]) -> list[bool | None]:
    """Evaluate formulas with Z3's own model evaluation.

    Args:
        formulas: Z3 formulas of the main context.
        model: Value of every free name.

    Returns:
        One truth value per formula, `None` where Z3 leaves it open.
    """
    point = z3.Model()
    for name, value in model.items():
        symbol = z3.Bool(name) if isinstance(value, bool) else z3.Int(name)
        point.update_value(symbol, z3.BoolVal(value) if isinstance(value, bool) else z3.IntVal(value))
    results = [point.eval(formula, model_completion=False) for formula in formulas]
    return [True if z3.is_true(result) else False if z3.is_false(result) else None for result in results]


def _loop(query: MdoQuery, box: Mapping[str, range]) -> set[tuple[int, ...]]:
    """Search a box with a plain loop over the query's literals, which does not touch Z3 or NumPy.

    Args:
        query: The query.
        box: Range of every name that is not a `p:k`.

    Returns:
        The solutions, as values in the order of `query.names`.
    """
    products = {
        name: fact.right
        for name in query.names
        for fact in query.facts
        if isinstance(fact, mdo_oracle._Comparison) and fact.defines and fact.left.powers == ((name, 1),)
    }
    found = set()
    for values in itertools.product(*box.values()):
        point = dict(zip(box, values, strict=True))
        for name, term in products.items():
            point[name] = term.value(point)
        if query.holds(point):
            found.add(tuple(point[name] for name in query.names))
    return found


# ---------------------------------------------------------------- the evaluator


@pytest.mark.parametrize("divisor", [-5, -3, -1, 1, 2, 3, 7])
def test_division_follows_z3(divisor: int) -> None:
    for dividend in range(-15, 16):
        point = {"x": dividend, "y": divisor}
        for term in (X / Y, X % Y, _rem(X, Y)):
            value = numeral_value(z3.simplify(z3.substitute(term, (X, z3.IntVal(dividend)), (Y, z3.IntVal(divisor)))))
            assert evaluate([term == value], point)
            assert not evaluate([term == value + 1], point)


def test_every_operator_has_its_meaning() -> None:
    point: dict[str, int] = {"x": -7, "y": 3, "z": 0, "b": True, "c": False}
    true = [
        X + Y + 1 == -3, X - Y - 1 == -11, -X == 7, 2 * X * Y == -42, z3.Abs(X) == 7, X**2 == 49, X**0 == 1, Z**0 == 1,
        X < Y, X <= -7, Y > X, Y >= 3, X != Y, z3.Distinct(X, Y, Z), z3.Not(z3.Distinct(X, Y, Y + Z)),
        z3.If(B, X, Y) == -7, z3.If(C, X, Y) == 3, z3.If(C, C, B), z3.And(B, X < 0), z3.Or(C, B), z3.Not(z3.Or(C, C)),
        z3.Implies(C, C), z3.Implies(B, B), z3.Not(z3.Implies(B, C)), z3.Xor(B, C), z3.Not(z3.Xor(B, B)),
        z3.Xor(z3.Xor(B, B), B), B != C, B == z3.Not(C), z3.And(), z3.Not(z3.Or()), z3.BoolVal(True), z3.Distinct(B, C),
    ]  # fmt: skip
    assert evaluate(true, point)
    for formula in true:
        assert evaluate([formula], point), formula
        assert not evaluate([z3.Not(formula)], point), formula
    assert _z3_truths(true, point) == [True] * len(true)
    assert not evaluate([*true, C], point)
    assert evaluate([], {})


@st.composite
def _formulas(draw: st.DrawFn) -> Any:
    """Draw formulas over all supported operators, with names that may be negative.

    Args:
        draw: Draw function Hypothesis passes in.

    Returns:
        A Z3 formula over `x, y, z` and `b, c`.
    """

    def term(depth: int) -> Any:
        kind = draw(st.integers(0, 11 if depth else 1))
        if kind == 0:
            return draw(st.sampled_from([X, Y, Z]))
        if kind == 1:
            return z3.IntVal(draw(st.sampled_from([0, 1, 2, 3, -1, -2, -3, 7, 2**64, -(10**30)])))
        left, right = term(depth - 1), term(depth - 1)
        return [
            lambda: left + right, lambda: left - right, lambda: -left, lambda: left * right, lambda: left / right,
            lambda: left % right, lambda: _rem(left, right), lambda: z3.Abs(left), lambda: left**3,
            lambda: z3.If(formula(depth - 1), left, right),
        ][kind - 2]()  # fmt: skip

    def formula(depth: int) -> Any:
        kind = draw(st.integers(0, 14 if depth else 6))
        if kind == 0:
            return draw(st.sampled_from([B, C]))
        if kind <= 6:
            left, right = term(min(depth, 2)), term(min(depth, 2))
            return [left == right, left != right, left < right, left <= right, left > right, left >= right][kind - 1]
        first, second = formula(depth - 1), formula(depth - 1)
        return [
            lambda: z3.Not(first), lambda: z3.And(first, second), lambda: z3.Or(first, second),
            lambda: z3.Implies(first, second), lambda: z3.Xor(first, second), lambda: first == second,
            lambda: z3.If(first, second, formula(depth - 1)), lambda: z3.Distinct(term(1), term(1), term(1)),
        ][kind - 7]()  # fmt: skip

    return formula(3)


_POINTS = st.fixed_dictionaries(
    {
        **dict.fromkeys("xy", st.integers(-9, 9)),
        "z": st.integers(-(2**70), 2**70),
        **dict.fromkeys("bc", st.booleans()),
    }
)


@settings(max_examples=300, deadline=None)
@given(_formulas(), _POINTS)
@example(z3.Or(X == 0, Y / X == 1), {"x": 0, "y": 1, "z": 0, "b": False, "c": False})
@example(X % Y == 1, {"x": -5, "y": -3, "z": 0, "b": False, "c": False})
def test_evaluate_agrees_with_z3(formula: Any, point: dict[str, int]) -> None:
    (theirs,) = _z3_truths([formula], point)
    try:
        ours = evaluate([formula], point)
    except UndefinedValue:
        # Z3 may still know more, for example that `x div 0 == x div 0`.
        return
    assert theirs is None or theirs == ours
    if theirs is None:
        # The formula holds a division by zero, yet no value of it changes the answer.
        solver = z3.Solver()
        solver.set("timeout", 2000)
        symbols = {str(symbol): symbol for symbol in (X, Y, Z, B, C)}
        solver.add([symbols[name] == value for name, value in point.items()])
        solver.add(formula != z3.BoolVal(ours))
        assert solver.check() != z3.sat


def test_evaluate_agrees_with_z3_on_the_recorded_queries() -> None:
    folder = Path(__file__).resolve().parent.parent / "experimental" / "tensor_nia" / "benchmarks" / "queries"
    files = sorted(folder.rglob("*.smt2"))
    assert len(files) > 50
    choose = random.Random(0)
    truths = set()
    for file in files:
        text = file.read_text(encoding="utf-8")
        assertions = z3.parse_smt2_string(text.replace("(check-sat)", ""))
        names = mdo_oracle._compile(assertions).names
        for high in (1, 3, 40):
            point = {name: choose.randint(0, high) for name in names}
            theirs = _z3_truths(assertions, point)
            assert [evaluate([assertion], point) for assertion in assertions] == theirs, file.name
            truths.update(theirs)
    assert truths == {True, False}


def test_division_by_zero_is_refused_only_when_it_matters() -> None:
    for term in (X / Y, X % Y, _rem(X, Y), Y ** (-X)):
        with pytest.raises(UndefinedValue):
            evaluate([term == 1], {"x": 1, "y": 0})
        assert evaluate([z3.Or(term == 1, X == 1), z3.If(Y == 0, X, term) == 1, term * Y == 0], {"x": 1, "y": 0})
        assert not evaluate([term == 1, X == 2], {"x": 1, "y": 0})
    with pytest.raises(UndefinedValue):
        evaluate([z3.Implies(X / Y == 0, X == 2)], {"x": 1, "y": 0})


def test_large_integers_never_become_text() -> None:
    # Python refuses to write integers above 4300 digits, so any conversion raises here.
    huge = 3**200_000
    assert evaluate([X * Y == Z, X < Z, z3.Not(Z <= Y), Z % 9 == 0], {"x": huge, "y": 3, "z": 3 * huge})
    assert not evaluate([X * Y == Z], {"x": huge, "y": 3, "z": 3 * huge + 1})
    text = "(declare-const x Int)(assert (= x {}))"
    digits = "1" + "0" * 9_999 + "7"
    value = 10**10_000 + 7
    positive, negative = z3.parse_smt2_string(text.format(digits)), z3.parse_smt2_string(text.format(f"(- {digits})"))
    assert evaluate(positive, {"x": value})
    assert not evaluate(positive, {"x": value + 1})
    assert evaluate(negative, {"x": -value})
    assert numeral_value(z3.simplify(negative[0].arg(1))) == -value


@pytest.mark.parametrize("value", [0, 1, -1, 2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 10**40, -(10**40)])
def test_numerals_of_any_size_are_read_exactly(value: int) -> None:
    assert numeral_value(z3.IntVal(value)) == value


def test_formulas_read_from_text_may_have_operators_of_many_arguments() -> None:
    text = '''(declare-const x Int)(declare-const y Int)(declare-const z Int)(declare-const b Bool)
    (assert (= (- x y z 1) (+ x (- y) (- z) (- 1))))(assert (= (- 20 x y z) 10))(assert (= (* x y z) 30))
    (assert (< x y z))(assert (distinct x y z))(assert (xor b (= x 2) (= y 3)))(assert (or b false (= x 7)))
    (assert (let ((q (* x y))) (= q (abs (- q)))))'''
    assertions = z3.parse_smt2_string(text)
    assert evaluate(assertions, {"x": 2, "y": 3, "z": 5, "b": True})
    ones = [evaluate([assertion], {"x": 1, "y": 1, "z": 1, "b": False}) for assertion in assertions]
    assert ones == [True, False, False, False, False, False, False, True]
    assert list(solutions(assertions, 9)) == [{"x": 2, "y": 3, "z": 5, "b": True}]


def test_deep_and_shared_formulas_need_no_recursion() -> None:
    deep: Any = X > 0
    for _ in range(4_000):
        deep = z3.Not(z3.And(deep, B))
    assert evaluate([deep], {"x": 1, "b": True})
    shared: Any = X
    for _ in range(200):
        shared = shared + shared
    assert evaluate([shared == Y], {"x": 1, "y": 2**200})


def test_wrong_models_and_foreign_nodes_are_refused() -> None:
    with pytest.raises(KeyError):
        evaluate([X == Y], {"x": 1})
    for value in (1.0, Fraction(1), True, "1"):
        with pytest.raises(TypeError):
            evaluate([X == 1], {"x": value})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        evaluate([B], {"b": 1})
    function = z3.Function("f", z3.IntSort(), z3.IntSort())
    other = z3.Context()
    foreign: list[list[Any]] = [
        [z3.Real("r") > 0], [z3.ToReal(X) == 1], [function(X) == 1], [z3.ForAll([X], X == X)], [X], [True],
        [X == 1, z3.Int("x", other) == 1], [z3.And(z3.Int("t") == 1, z3.Bool("t"))],
    ]  # fmt: skip
    for assertions in foreign:
        with pytest.raises(UnsupportedNode):
            evaluate(assertions, {"x": 1, "t": 1})


# ---------------------------------------------------------------- the search


@EVERY_FAMILY
def test_the_search_finds_exactly_the_solutions_of_a_plain_loop(family: Family) -> None:
    for seed in range(20):
        query = generate(family, seed)
        free = [name for name in query.names if not name.startswith("p:")]
        if len(free) > 5:
            continue
        # Both a box at zero and one around the known solution, where large constants are met.
        width = {1: 40, 2: 13, 3: 6, 4: 4, 5: 3}[len(free)]
        boxes = [{name: range(width) for name in free}]
        planted = query.planted
        if planted is not None and all(planted[name] < 2**61 for name in free):
            boxes.append({name: range(max(0, planted[name] - 1), planted[name] + 2) for name in free})
        for box in boxes:
            found = [tuple(point[name] for name in query.names) for point in solutions(query.assertions, box)]
            assert len(found) == len(set(found)), query
            assert set(found) == _loop(query, box), query


@settings(max_examples=100, deadline=None)
@given(_formulas(), st.integers(-4, 0), st.integers(1, 3))
def test_the_search_evaluates_every_operator(formula: Any, low: int, step: int) -> None:
    box = {"x": range(low, low + 5), "y": range(low, low + 6, step), "z": range(-(2**61), 2**61 + 1, 2**61)}
    try:
        found = [tuple(point.items()) for point in solutions([formula], box)]
    except UnsupportedNode:
        # A divisor or an exponent that is no usable constant.
        return
    names = sorted(mdo_oracle._compile([formula]).names)
    ranges = [box.get(name, range(2)) for name in names]
    expected = set()
    for values in itertools.product(*ranges):
        point = {name: bool(value) if name in "bc" else value for name, value in zip(names, values, strict=True)}
        if evaluate([formula], point):
            expected.add(tuple(sorted(point.items())))
    assert {tuple(sorted(items)) for items in found} == expected
    assert len(found) == len(expected)


def test_the_search_is_exact_beyond_64_bits() -> None:
    near = range(2**31 - 2, 2**31 + 3)
    box = {"x": near, "y": near, "z": near}
    wanted = (2**31) ** 3
    points = [p for p in itertools.product(near, repeat=3) if math.prod(p) == wanted]
    assert sorted(tuple(p.values()) for p in solutions([X * Y * Z == wanted], box)) == sorted(points)
    # 2**64 is 0 in 64-bit arithmetic, also when it only appears between a factor of zero.
    assert brute_force([X * X == 0, X > 0], {"x": range(2**32, 2**32 + 1)}) is None
    assert brute_force([Z * X * X * X == Y, Y == 0, Z == 0], {"x": range(2**40, 2**40 + 2), "y": 1, "z": 1}) is not None
    assert brute_force([X * 10**30 <= 3 * 10**30, X >= 3], 9) == {"x": 3}
    top = range(2**62 - 2, 2**62)
    assert len(list(solutions([X + Y + Z > 0], {"x": top, "y": top, "z": top}))) == 8
    # `p:0` is computed far outside the range an integer box would give it.
    p = z3.Int("p:0")
    assert brute_force([X == 2**20, Y == 2**20, p == X * Y, p * p == 2**80], 2**20) is not None


@pytest.mark.parametrize("divisor", [-4, -3, -1, 1, 2, 5])
def test_the_search_divides_as_the_evaluator_does(divisor: int) -> None:
    box = {"x": range(-9, 10), "y": range(-9, 10)}
    for term in (X / divisor, X % divisor, _rem(X, z3.IntVal(divisor))):
        found = {(point["x"], point["y"]) for point in solutions([term == Y], box)}
        assert found == {(x, y) for x in box["x"] for y in box["y"] if evaluate([term == Y], {"x": x, "y": y})}
        assert len({x for x, _ in found}) >= 9


def test_the_search_covers_four_names_up_to_thirty() -> None:
    a, b, c, d = z3.Ints("a b c d")
    nothing = [a * b == c * d, a < c, b <= d, d >= 1]
    assert brute_force(nothing, 30) is None
    # The only solution is the last point of the box.
    assert brute_force([a * b * c * d >= 30**4], 30) == dict.fromkeys("abcd", 30)


def test_boxes_and_split_names() -> None:
    p, q = z3.Ints("p:0 p:1")
    split = [p == X * Y, q == p * Z, q >= 900, X <= 10, Y <= 10, Z <= 10]
    found = brute_force(split, 10)
    assert found is not None and found["p:0"] == found["x"] * found["y"] and found["p:1"] >= 900
    # A mapping limits a `p:k` it names; an integer box does not.
    assert brute_force(split, {"x": 10, "y": 10, "z": 10, "p:0": 80}) is None
    # An ordinary name stays in its range although an equality computes it.
    assert brute_force([X == Y * Z, Y >= 5, Z >= 5], 24) is None
    assert brute_force([X == Y * Z, Y >= 5, Z >= 5], 25) == {"x": 25, "y": 5, "z": 5}
    assert {point["x"] for point in solutions([X == Y * Z], {"x": range(1, 60, 6), "y": 5, "z": 8})} == {1, 7, 25}
    # Two names that define each other, and one that nothing defines.
    assert brute_force([p == q * X, q == p * X, p > 0], 3) == {"p:0": 1, "p:1": 1, "x": 1}
    assert brute_force([p > 2, X * p == 6], 9) is not None
    assert brute_force([], 5) == {}
    assert brute_force([z3.BoolVal(False)], 5) is None
    assert brute_force([X >= 0], {"x": range(0)}) is None
    assert brute_force([B, X == 2], 2) == {"b": True, "x": 2}
    with pytest.raises(KeyError):
        brute_force([X + Y == 3], {"x": 3})
    with pytest.raises(SearchTooLarge):
        brute_force([X * Y == Z * Z + 1, X + Y + Z == 1], 400, max_points=10_000)
    with pytest.raises(ValueError, match="64-bit"):
        brute_force([X == 1], {"x": range(2**62, 2**62 + 1)})
    for unsupported in (X / Y == 1, X % 0 == 1, X**Y == 1):
        with pytest.raises(UnsupportedNode):
            brute_force([unsupported], 3)


# ---------------------------------------------------------------- stock Z3


def test_z3_gives_checked_answers_in_its_own_context() -> None:
    context = z3.Context()
    a, b = z3.Ints("a b", context)
    answer = z3_answer([a * b == 91, a > 1, b > a], 5000)
    assert (answer.verdict, answer.model) == (Verdict.SAT, {"a": 7, "b": 13})
    assert z3_verdict([a >= 0, a < 0], 5000) is Verdict.UNSAT
    assert z3_answer([z3.Bool("t", context), a == 2**80], 5000).model == {"t": True, "a": 2**80}
    # An irrational square root needs an argument about prime exponents, which Z3 does not make.
    assert z3_verdict([a * a == 2 * b * b, b >= 1, a >= 0], 50) in (Verdict.UNKNOWN, Verdict.UNSAT)


def test_a_z3_that_overruns_its_time_limit_or_crashes_gives_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    waits, ends = "import time; time.sleep(60)", "sys.stdin.readline()"
    for behaviour in (waits, ends, f"{ends}; print('[', end='')"):
        monkeypatch.setattr(mdo_oracle, "_CHILD_PROGRAM", f"import sys\nprint('ready', flush=True)\n{behaviour}")
        monkeypatch.setattr(mdo_oracle, "_Z3_PROCESS", mdo_oracle._Z3Process())
        start = time.monotonic()
        assert z3_verdict([X == 1], 50) is Verdict.UNKNOWN
        assert time.monotonic() - start < 20
        monkeypatch.undo()
    monkeypatch.setattr(mdo_oracle, "_CHILD_PROGRAM", "raise SystemExit")
    with pytest.raises(RuntimeError, match="did not start"):
        mdo_oracle._Z3Process().ask("", {}, 50)
    monkeypatch.undo()
    # The process in use is replaced after it was killed.
    mdo_oracle._Z3_PROCESS.stop()
    assert z3_verdict([X == 1], 5000) is Verdict.SAT


def test_a_wrong_model_of_z3_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mdo_oracle, "evaluate", lambda assertions, model: False)
    with pytest.raises(AssertionError, match="Z3 answered sat"):
        z3_verdict([X == 1], 5000)
    with pytest.raises(AssertionError, match="not a solution"):
        brute_force([X == 1], 5)


# ---------------------------------------------------------------- the generators


@EVERY_FAMILY
def test_every_query_is_in_the_fragment(family: Family) -> None:
    for seed in SEEDS:
        query = generate(family, seed)
        found = classify_assertions(query.assertions, z3)
        assert found.bucket is Fragment.QF_MDO, query
        assert not {Subtag.POLY_OVERFLOW, Subtag.NONCONST_DIVMOD} & set(found.subtags), query
        assert (Subtag.UNKNOWN_BOOL_OP in found.subtags) == (family is Family.RARE_CONNECTIVES), query


def test_a_query_of_trivial_products_gets_a_real_one() -> None:
    relation, product = mdo_oracle._Relation, mdo_oracle._Monomial.of(["a", "b"])
    for left, kind, right in [
        (product, relation.GE, mdo_oracle._Monomial(0)),
        (mdo_oracle._Monomial(0), relation.LE, product),
        (product, relation.EQ, product),
        (mdo_oracle._Monomial(0, product.powers), relation.EQ, mdo_oracle._Monomial.of(["a"])),
    ]:
        draft = mdo_oracle._Draft(mdo_oracle._SeededChoices("trivial"))
        draft.names(2, floors=(0,))
        draft.add(mdo_oracle._Comparison(left, kind, right))
        query = draft.finish(Family.MIXED, None, None)
        assert classify_assertions(query.assertions, z3).bucket is Fragment.QF_MDO, query


@settings(max_examples=100, deadline=None)
@given(queries(), st.integers(0, 2**32))
def test_drawn_queries_are_in_the_fragment_and_mean_what_their_literals_say(query: MdoQuery, seed: int) -> None:
    assert classify_assertions(query.assertions, z3).bucket is Fragment.QF_MDO
    _check_spelling(query, random.Random(seed))


@EVERY_FAMILY
def test_every_query_means_what_its_literals_say(family: Family) -> None:
    for seed in SEEDS:
        _check_spelling(generate(family, seed), random.Random(seed))


def _check_spelling(query: MdoQuery, choose: random.Random) -> None:
    """Compare each assertion with the formula it spells, by `evaluate` and by Z3, at random points.

    Args:
        query: The query.
        choose: Source of the points.
    """
    assert set(query.names) == set(mdo_oracle._compile(query.assertions).names)
    points = [{name: choose.randint(0, 3 + 9 * scale) for name in query.names} for scale in range(2)]
    if query.planted is not None:
        assert query.holds(query.planted), query
        points.append(dict(query.planted))
        points.append({name: value + choose.randint(-1, 1) for name, value in query.planted.items()})
    for point in points:
        truths = [fact.holds(point) for fact in query.facts]
        assert [evaluate([assertion], point) for assertion in query.assertions] == truths, (query, point)
        if all(abs(value) < 2**200 for value in point.values()):
            assert _z3_truths(query.assertions, point) == truths, (query, point)


@EVERY_FAMILY
def test_the_known_facts_of_a_query_are_true(family: Family) -> None:
    for seed in SEEDS:
        query = generate(family, seed)
        free = [name for name in query.names if not name.startswith("p:")]
        # Every name is non-negative by a literal of its own, as the fragment asks.
        for name in free:
            own = [a for a in query.assertions if set(mdo_oracle._compile([a]).names) == {name}]
            assert any(not evaluate([assertion], {name: -1}) for assertion in own), (query, name)
        if query.expected is Verdict.SAT:
            assert query.planted is not None and evaluate(query.assertions, query.planted)
        if query.expected is Verdict.UNSAT:
            assert brute_force(query.assertions, {2: 40, 4: 10}[len(free)]) is None, query
        if query.box is not None:
            assert set(query.box) == set(free)
            wider = {name: 2 * bound + 3 for name, bound in query.box.items()}
            for count, point in enumerate(solutions(query.assertions, wider)):
                assert all(point[name] <= bound for name, bound in query.box.items()), query
                if count > 200:
                    break


@EVERY_FAMILY
def test_the_sources_of_a_verdict_agree(family: Family) -> None:
    counts = dict.fromkeys(Verdict, 0)
    for seed in SEEDS:
        query = generate(family, seed)
        verdict = known_verdict(query, 200)
        counts[verdict] += 1
        size = max(query.planted.values()).bit_length() if query.planted else 0
        # Z3 spends all of its time on models of thousands of bits and finds none.
        theirs = z3_verdict(query.assertions, 50) if seed % 2 and size < 500 else Verdict.UNKNOWN
        assert Verdict.UNKNOWN in (verdict, theirs) or verdict is theirs, query
    assert counts[Verdict.UNKNOWN] <= len(SEEDS) // 10
    if family is Family.PLANTED_LARGE:
        assert counts[Verdict.SAT] == len(SEEDS)
    elif family is Family.KNOWN_UNSAT:
        assert counts[Verdict.UNSAT] == len(SEEDS)
    else:
        # A family with one answer only would not notice a solver that always gives it.
        assert min(counts[Verdict.SAT], counts[Verdict.UNSAT]) >= 2, counts


def _comparisons(query: MdoQuery) -> list[Any]:
    """List the comparisons of a query, bounds of a single name left out.

    Args:
        query: The query.

    Returns:
        The comparison literals.
    """
    literals = [literal for fact in query.facts for literal in fact.literals()]
    return [
        literal
        for literal in literals
        if isinstance(literal, mdo_oracle._Comparison)
        and not (sum(power for _, power in literal.left.powers) == 1 and not literal.right.powers)
    ]


def _divisibilities(query: MdoQuery) -> list[Any]:
    """List the divisibility literals of a query.

    Args:
        query: The query.

    Returns:
        The literals.
    """
    literals = [literal for fact in query.facts for literal in fact.literals()]
    return [literal for literal in literals if isinstance(literal, mdo_oracle._Divisibility)]


def _shares_a_name(query: MdoQuery) -> bool:
    """Say whether two product equalities mention the same name.

    Args:
        query: The query.

    Returns:
        Whether there are two such equalities.
    """
    sides = [
        {name for side in (literal.left, literal.right) for name, _ in side.powers}
        for literal in _comparisons(query)
        if literal.relation == "=="
    ]
    return any(one & two for one, two in itertools.combinations(sides, 2))


def _is_tight(query: MdoQuery) -> bool:
    """Say whether some non-strict ordering is an equality at every solution, and not at every point.

    Args:
        query: The query.

    Returns:
        Whether the search finds such an ordering in a small box.
    """
    found = list(itertools.islice(solutions(query.assertions, {name: 9 for name in query.names}), 2000))
    orderings = [literal for literal in _comparisons(query) if literal.relation in ("<=", ">=")]
    return bool(found) and any(all(o.left.value(p) == o.right.value(p) for p in found) for o in orderings)


def _needs_a_bounded_prime(query: MdoQuery) -> bool:
    """Say whether all solutions agree on a name, in a value with a prime some non-divisibility bounds.

    Args:
        query: The query.

    Returns:
        Whether a search of the range of the first name, with the other names up to 60, says so.
    """
    name = query.names[0]
    moduli = [d.modulus for d in _divisibilities(query) if not d.positive and d.term.powers == ((name, 1),)]
    if query.expected is not Verdict.SAT or len(query.names) > 4:
        return False
    values = {point[name] for point in itertools.islice(solutions(query.assertions, 62), 5000)}
    return len(values) == 1 and math.gcd(math.lcm(*moduli), *values) > 1


def _needs_a_zero(query: MdoQuery) -> bool:
    """Say whether a query has solutions, and all of them in a box have a name that is zero.

    Args:
        query: The query.

    Returns:
        Whether both searches of a small box say so.
    """
    positive = {name: range(1, 13) for name in query.names}
    return brute_force(query.assertions, 12) is not None and brute_force(query.assertions, positive) is None


def _has_neighbours(query: MdoQuery) -> bool:
    """Say whether two constants above 2**47 differ by one, which their floating logarithms do not show.

    Args:
        query: The query.

    Returns:
        Whether there are two.
    """
    constants = {fact.right.coeff for fact in query.facts if isinstance(fact, mdo_oracle._Comparison)}
    return any(value > 2**47 and value + 1 in constants for value in constants)


_CLAIMS: list[tuple[Family, int, Callable[[MdoQuery], bool]]] = [
    (Family.EQUALITIES, 60, _shares_a_name),
    (Family.TIGHT_PAIRS, 40, _is_tight),
    (Family.PRIME_UPPER_BOUNDS, 90, lambda q: any(not d.positive for d in _divisibilities(q))),
    (Family.PRIME_UPPER_BOUNDS, 20, _needs_a_bounded_prime),
    (Family.RATIO_WINDOWS, 100, lambda q: q.box is None and any(not d.positive for d in _divisibilities(q))),
    (Family.SEVERAL_PRIMES, 100, lambda q: math.lcm(*(d.modulus for d in _divisibilities(q))) in range(6, 10**6)),
    (Family.ZERO_VALUES, 20, _needs_a_zero),
    (Family.CONSTANT_DISEQUALITIES, 100, lambda q: all(c.relation in ("==", "!=") for c in _comparisons(q))),
    (Family.STRICT_OFFSETS, 100, lambda q: any(getattr(fact, "offset", False) for fact in q.facts)),
    (Family.SPLIT_PRODUCTS, 100, lambda q: "p:0" in q.names),
    (Family.BOOLEAN, 95, lambda q: any(isinstance(fact, mdo_oracle._Compound) for fact in q.facts)),
    (Family.RARE_CONNECTIVES, 100, lambda q: any(isinstance(fact, mdo_oracle._Compound) for fact in q.facts)),
    (Family.LARGE_CONSTANTS, 80, lambda q: max(c.right.coeff for c in _comparisons(q) + [_top(q)]) > 2**29),
    (Family.LARGE_CONSTANTS, 3, _has_neighbours),
    (Family.PLANTED_LARGE, 95, lambda q: brute_force(q.assertions, 7) is None),
    (Family.PLANTED_LARGE, 10, lambda q: q.planted is not None and max(q.planted.values()).bit_length() > 2_000),
    (Family.KNOWN_UNSAT, 100, lambda q: q.expected is Verdict.UNSAT and q.planted is None),
    (Family.MIXED, 80, lambda q: len(_divisibilities(q)) + len(_comparisons(q)) >= 2),
]


def _top(query: MdoQuery) -> Any:
    """Find the comparison with the largest constant, bounds of a single name included.

    Args:
        query: The query.

    Returns:
        The comparison literal.
    """
    literals = [literal for fact in query.facts for literal in fact.literals()]
    return max((c for c in literals if isinstance(c, mdo_oracle._Comparison)), key=lambda c: c.right.coeff)


@pytest.mark.parametrize(("family", "percent", "claim"), _CLAIMS)
def test_a_family_reaches_the_step_it_is_about(family: Family, percent: int, claim: Callable[[MdoQuery], bool]) -> None:
    count = sum(1 for seed in range(100) if claim(generate(family, seed)))
    assert count >= percent


def test_the_example_of_the_specification_is_a_last_survivor() -> None:
    # Only `a == 10` is left, where the exponent of 2 in `a` is one although no literal asks for it.
    a, b, c, d = z3.Ints("a b c d")
    query = [a * b == c * d, a % 4 != 0, a % 3 != 0, a >= 8, a <= 10, b >= 1, c >= 1, d >= 1]
    assert {point["a"] for point in solutions(query, 12)} == {10}


@EVERY_FAMILY
def test_a_seed_fixes_the_query_in_every_context(family: Family) -> None:
    context = z3.Context()
    for seed in range(5):
        query, again = generate(family, seed), generate(family, seed, context)
        assert repr(query) == repr(again)
        assert (query.names, query.box, query.planted) == (again.names, again.box, again.planted)
        assert all(assertion.ctx is context for assertion in again.assertions)
        assert all(assertion.ctx is context for assertion in query.in_context(context))
    assert len({repr(generate(family, seed)) for seed in range(20)}) >= 18


@settings(max_examples=20, deadline=None)
@given(queries(Family.PLANTED_LARGE), queries(Family.BOOLEAN, z3.Context()))
def test_a_strategy_keeps_its_family_and_context(large: MdoQuery, boolean: MdoQuery) -> None:
    assert large.family is Family.PLANTED_LARGE and large.seed is None
    assert boolean.family is Family.BOOLEAN and boolean.assertions[0].ctx is not z3.main_ctx()
    # The text of a failing example must not contain an integer that Python refuses to write.
    assert repr(large).startswith("MdoQuery(family=planted_large")


def test_the_oracle_does_not_import_the_code_it_judges() -> None:
    tree = ast.parse(Path(mdo_oracle.__file__).read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module or "." for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not {name for name in imported if name.startswith(("experimental", "shaperules", "."))}
    assert "__import__" not in {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

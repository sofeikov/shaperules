"""`_rows`, held against the rules: the rows of an operand, the points they are read at, and the columns of a call."""
from __future__ import annotations

import contextlib
import itertools
import random
import sys
from collections.abc import Iterator, Sequence
from typing import Any, cast

import pytest

import shaperules as sr
from shaperules import ANY, ANY_RUN, Facts, Known, _points, _rows, _witness
from shaperules._context import LIBRARY
from shaperules.dims import as_shape
from shaperules.rules import Rule

RULES = (Rule.BROADCAST, Rule.MATMUL, Rule.STACK, Rule.CONCATENATE)
SHAPES = [s for rank in range(4) for s in itertools.product((0, 1, 2, 3) if rank < 3 else (1, 2), repeat=rank)]


@contextlib.contextmanager
def answering_for(library: str) -> Iterator[None]:
    token = LIBRARY.set(cast(Any, sr.library(library))._profile)
    try:
        yield
    finally:
        LIBRARY.reset(token)


def answer(library: str, rule: Rule, shapes: Sequence[Any], axis: int, facts: Facts | None = None) -> Any:
    function = getattr(sr.library(library), rule.value)
    return function(shapes, axis, facts=facts) if rule in (Rule.STACK, Rule.CONCATENATE) else function(
        *shapes, facts=facts)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax", "mlx", "array-api-strict"])
@pytest.mark.parametrize(("rule", "axes"), [
    (Rule.BROADCAST, (0,)), (Rule.MATMUL, (0,)), (Rule.STACK, (0, 1, -1, -2, 2, 3)), (Rule.CONCATENATE, (0, 1, -1, 2)),
])
def test_a_call_runs_just_where_its_rows_agree(library: str, rule: Rule, axes: tuple[int, ...]) -> None:
    pick = random.Random(0)
    calls = [pick.choices(SHAPES, k=2 if rule is Rule.MATMUL else pick.choice([1, 2, 3])) for _ in range(500)]
    if rule is not Rule.MATMUL:
        # Operands of one shape, and some of shape `(0,)`, which torch leaves out.
        calls += [[(0,) if pick.random() < 0.3 else s for _ in range(3)] for s in SHAPES]
    for shapes, axis in itertools.product(calls, axes):
        with answering_for(library):
            rows = [_rows.row(rule, s, axis, right=i == 1) for i, s in enumerate(shapes)]
            columns = list(_rows.columns(rule, shapes, axis))
        asked: dict[Any, int] = {}
        agree = all(
            row is not None and all(asked.setdefault(slot, size) == size for slot, size in row.items()) for row in rows
        )
        known = isinstance(answer(library, rule, shapes, axis), Known)
        assert agree == known, (shapes, axis, rows)
        assert not known or all(len({d for d in c if not stretches or d != 1}) < 2 for stretches, c in columns)


FACTS = [
    None, Facts().at_most("a", 8).at_most("b", 8), Facts().equal("a", "2*b"), Facts().equal("a", "b*c").at_most("c", 3),
    Facts().multiple_of("a", 6).at_most("a", 6), Facts().at_most("a", 1), Facts().at_most("a", "b").not_equal("a", "c"),
    Facts().at_least("a", 2).at_most("b", "a").rank_at_least("B", 1), Facts().equal("a", "b").equal("b", "c"),
    Facts().at_least("a", 5000).multiple_of("a", 6).not_equal("a", "b").not_equal("c", 1).multiple_of("d", 4),
    Facts().equal("a", "b*c").equal("a", 50176).at_most("d", 3),
    Facts().at_most("a", 4).equal("b", "2*c").equal("b", 9994),
]


@pytest.mark.parametrize("facts", FACTS)
@pytest.mark.parametrize("shape", [
    ("a", "b", "c", "d"), ("d - 1", "a + d"), ("5 - d", "d"), ("a - b", "b - a", "c"), ("1 - d", "2 - d*d", "a"),
    ("a - d", "d - a//2"), ("3 - c", "2*c", "c//2"), tuple(f"a - {i}" for i in range(1, 9)),
])
def test_points_keep_to_the_facts_and_no_size_is_negative(shape: tuple[str, ...], facts: Facts | None) -> None:
    names = [sr.sym(name) for name in "abcd"]
    sizes = [d for d in as_shape(shape) if not isinstance(d, (sr.Run, type(ANY)))]
    named, _ = _rows._named([*names, *sizes], facts)
    for point in named:
        at = {name: size for name, form in zip("abcd", names, strict=True) if (size := point[form]) is not None}
        for who, relation, bound in facts._stated if facts is not None else ():
            if relation != "rank" and {who, *sr.dims.names((bound,))} <= set(at):
                assert _witness.keeps((who, relation, bound), at), (at, who, relation, bound)
        for d in sizes:
            # Where no sizes were found for a name, a point says nothing of the sizes that need it.
            if set(sr.dims.names((d,))) <= set(at):
                assert point[d] == _witness.value(d, at) >= 0, (at, d)
            else:
                assert point[d] is None


def test_a_size_that_is_negative_at_most_sizes_has_points_too() -> None:
    # Were `n` large here, every point would hold a shape that is none.
    for shape in (("5 - n", "n"), ("a - b", "b - a", "a"), ("n - 5", "n", "m")):
        named, _ = _rows._named(list(as_shape(shape)), None)  # type: ignore[arg-type]
        assert all(size is not None and size >= 0 for point in named for size in point.values())


def test_facts_without_sizes_leave_only_their_own_names_unknown() -> None:
    # None of the sizes tried or drawn keep to `p == 1042`, a sum of three cubes, nor to `n == 50176`, a product.
    cubes = Facts().equal("p", "u*u*u + v*v*v + w*w*w").equal("p", 1042)
    facts = cubes.equal("n", "h*w").equal("n", 50176).at_least("a", 1).at_most("b", 8)

    def values(*shape: str) -> list[list[int | None]]:
        named, _ = _rows._named(list(as_shape(shape)), facts)  # type: ignore[arg-type]
        return [list(point.values()) for point in named]

    for point in values("a", "b", "u", "p", "n", "h"):
        a, b, u, p, n, h = point
        assert a is not None and a > 1000 and b is not None and b <= 8
        # A name that the facts make an integer has that size, whether or not the others do.
        assert (u, p, n, h) == (None, 1042, 50176, None)
    # No size may be negative: `a` and `b` may be less than `u`, and nothing is less than a name of its own size.
    assert all(point[:3] == [None] * 3 and point[3] is not None for point in values("a", "b", "a + b - u", "c"))
    # A large size is not one that the facts exclude.
    large = _rows._LARGE[0]
    for excluded in (Facts().not_equal("a", large), Facts().not_equal("a", "b").equal("b", large)):
        named, _ = _rows._named(list(as_shape(("a",))), excluded)  # type: ignore[arg-type]
        assert all(size != large for point in named for size in point.values())
    # The names of two groups that have sizes, but hardly ever in one draw, have them at one point.
    for point in values("b", "c - b", "d"):
        assert None not in point


def test_points_are_drawn_for_some_names_alone() -> None:
    cubes = Facts().equal("p", "u*u*u + v*v*v + w*w*w").equal("p", 1042).equal("n", "h*w").at_most("s", "t")
    facts = cubes.equal("a", "2*b").at_most("c", "a").not_equal("c", "n")
    assert _points.drawn(facts, ("a", "b", "c")) is None
    drawn = _points.drawn(facts, ("a", "b", "c"), alone=True)
    assert drawn is not None and drawn.names == {"a", "b", "c"}
    assert all(at["a"] == 2 * at["b"] and at["c"] <= at["a"] for at in drawn.rows(drawn.all, 512))


def test_a_fact_about_other_names_changes_no_repair_and_no_question(monkeypatch: pytest.MonkeyPatch) -> None:
    bounds = Facts()
    for name in "bstd":
        bounds = bounds.at_least(name, 1)
    others = [
        bounds.equal("o", "(i-1)//2+1").equal("o", 112),
        bounds.equal("n", "h*w").equal("n", 50176),
        bounds.equal("p", "u*u*u + v*v*v + w*w*w").equal("p", 1042).not_equal("d", "p"),
    ]
    x, turned = tuple("bstd"), tuple("btsd")
    counted: dict[str, int] = {}
    module = sys.modules["shaperules.repairs"]
    for rule in ("broadcast", "stack"):
        def ask(*args: Any, rule: str = rule, **kwargs: Any) -> Any:
            counted[rule] = counted.get(rule, 0) + 1
            return getattr(sr, rule)(*args, **kwargs)

        monkeypatch.setattr(module, rule, ask)
    calls: list[tuple[str, list[tuple[str, ...]], int]] = [
        ("stack", [x] * 30 + [turned] * 2, 1), ("broadcast", [x] * 30 + [turned] * 2, 1),
        ("broadcast", [x] * 31 + [turned], 63), ("broadcast", [x, x, turned], 6),
    ]
    for rule, operands, count in calls:
        counted.clear()
        found = sr.repairs(rule, operands, facts=bounds)
        asked = dict(counted)
        assert len(found) == count
        for facts in others:
            counted.clear()
            assert sr.repairs(rule, operands, facts=facts) == found
            assert counted == asked, (rule, facts)


def test_a_column_is_asked_once_for_the_same_sizes() -> None:
    asked = []

    def known(stretches: bool, column: tuple[Any, ...]) -> bool:
        asked.append(column)
        each = [(d,) for d in column]
        return isinstance(sr.broadcast(*each) if stretches else sr.stack(each), Known)

    proven = _rows.proven_columns(known)
    a, b = sr.sym("a"), sr.sym("b")
    assert not proven(True, (a, b)) and not proven(True, (b, 1, a, a))
    assert proven(True, (a, 1, a)) and not proven(False, (a, 1, a))
    assert asked == [(a, b), (a, 1, a)]
    # Two `ANY` need not be one size, and one is itself: neither answer is the other's.
    assert not proven(True, (ANY, ANY)) and proven(True, (ANY,)) and proven(True, (1, ANY))
    assert not proven(False, (ANY, a, ANY)) and not proven(False, (ANY, a)) and proven(False, (ANY,))


def test_columns_of_a_scalar_and_of_runs() -> None:
    def columns(rule: str, *shapes: Any, axis: int = 0) -> list[str]:
        found = _rows.columns(Rule(rule), [as_shape(s) for s in shapes], axis)
        return [("~" if stretches else "=").join(map(sr.dims.fmt, column)) for stretches, column in found]

    assert columns("matmul", (), ("a",)) == columns("matmul", ("a", "b"), ()) == []
    assert columns("matmul", ("a",), ("b",)) == ["a=b"]
    assert columns("matmul", ("x", "a", "b"), ("y", "c", "d")) == ["b=c", "x~y"]
    assert columns("broadcast", ("a", "*B", "b"), ("c", "*B", "d")) == ["a~c", "b~d"]
    assert columns("matmul", ("a", "*B", "b", "c"), ("d", "*B", "e", "f")) == ["c=e", "a~d"]
    # The axes before runs that may differ in length need not meet, nor those before one and any axis without one.
    assert columns("broadcast", ("a", ANY_RUN, "b"), ("c", ANY_RUN, "d")) == ["b~d"]
    assert columns("broadcast", ("a", "*B", "b"), ("c", "*C", "d")) == ["b~d"]
    assert columns("broadcast", ("a", "*B", "b"), ("c", "x", "d")) == ["b~d"]
    assert columns("broadcast", ("a", "*B", "b"), ("c", "*B", "x", "d")) == ["b~d"]
    assert columns("concatenate", ("a", "b", "c"), ("d", "e", "f"), axis=1) == ["c=f", "a=d"]
    assert columns("concatenate", ("a", "b", "c"), ("d", "e", "f"), axis=-1) == ["b=e", "a=d"]
    assert columns("concatenate", ("a", "*B", "b"), ("c", "*B", "d"), axis=0) == ["b=d"]
    assert columns("concatenate", ("a", "*B", "b"), ("c", "*B", "d"), axis=-1) == ["a=c"]


@pytest.mark.parametrize("library", ["numpy", "torch"])
def test_each_column_of_a_proven_call_is_proven(library: str) -> None:
    pick = random.Random(1)
    sizes = ["a", "b", "c", "a", "b", "2*b", "b*c", "a//2", "a - b", 1, 0]
    proven = 0
    for _ in range(3000):
        rule, facts = pick.choice(RULES), pick.choice(FACTS)
        base = pick.choices(sizes, k=pick.choice([1, 2, 3]))
        shapes = []
        for right in range(2 if rule is Rule.MATMUL else pick.choice([2, 3])):
            s = list(base)
            if pick.random() < 0.5:
                s[pick.randrange(len(s))] = pick.choice(sizes)
            if rule is Rule.MATMUL and right and len(s) > 1:
                s[-1], s[-2] = s[-2], s[-1]
            if pick.random() < 0.4:
                s.insert(min(1, len(s)), "*B")
            shapes.append(as_shape(s))
        axis = pick.choice([0, 1, -1])
        if not isinstance(answer(library, rule, shapes, axis, facts), Known):
            continue
        proven += 1
        with answering_for(library):
            columns = list(_rows.columns(rule, shapes, axis))
        for stretches, column in columns:
            alone = answer(library, Rule.BROADCAST if stretches else Rule.STACK, [(d,) for d in column], 0, facts)
            assert isinstance(alone, Known), (rule, shapes, axis, facts, column)
    assert proven > 300


def bounded(names: Sequence[str], most: int) -> Facts:
    facts = Facts()
    for name in names:
        facts = facts.at_most(name, most)
    return facts


ROW = tuple("abcdefgh")
TURNED = tuple("abcdefhg")
ALIKE = Facts()
for one in ROW[1:]:
    ALIKE = ALIKE.equal(one, "a")


@pytest.mark.parametrize(("operands", "facts", "count", "most"), [
    ([tuple("bhtd"), tuple("bhtd"), tuple("bthd")], bounded("bhtd", 4096), 6, 20),
    ([ROW, TURNED], bounded(ROW, 8), 22, 40),
    ([ROW, TURNED], bounded(ROW, 1), 22, 100),
    ([ROW, TURNED], ALIKE, 27, 200),
    ([(*ROW[:6], "*B"), (*ROW[:4], "f", "e", "*B")], bounded(ROW, 1), 20, 100),
    ([("b", "2*h", "t", "d", "a+1", "a*b"), ("b", "t", "2*h", "d", "a+1", "a*b")], bounded("bhtda", 64), 24, 60),
    ([("b", "2*h", "t", "d"), ("b", "2*h", "t", "d"), ("b", "t", "2*h", "d")], None, 6, 20),
    ([(ANY_RUN, *"abcdefghij"), (ANY_RUN, *"abcdefghji")], None, 0, 0),
    ([("*B", *"abcdefghij"), ("*B", *"abcdefghji")], None, 26, 60),
    ([ROW] * 31 + [TURNED], bounded(ROW, 8), 63, 100),
])
def test_calls_of_issue_517_ask_the_rule_little(
    operands: list[Any], facts: Facts | None, count: int, most: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = 0
    module = sys.modules["shaperules.repairs"]

    def counted(*shapes: Any, **kwargs: Any) -> Any:
        nonlocal asked
        asked += 1
        return sr.broadcast(*shapes, **kwargs)

    monkeypatch.setattr(module, "broadcast", counted)
    assert len(sr.repairs("broadcast", operands, facts=facts)) == count
    assert asked <= most


def test_operands_that_torch_leaves_out_ask_the_rule_little(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each two names at most 1 fit at some sizes, and torch leaves out an operand of shape `(0,)`.
    asked = 0
    module = sys.modules["shaperules.repairs"]

    def counted(shapes: Any, axis: Any, **kwargs: Any) -> Any:
        nonlocal asked
        asked += 1
        return sr.concatenate(shapes, axis, **kwargs)

    monkeypatch.setattr(module, "concatenate", counted)
    torch: Any = sr.library("torch")
    row, turned = tuple("abcdef"), tuple("abcdfe")
    found = torch.repairs("concatenate", [row, turned, (0,)], axis=0, facts=bounded("abcdef", 1))
    assert found and asked <= 100

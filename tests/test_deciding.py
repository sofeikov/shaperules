"""The trial of deciding sets: `broadcast`, `index` with slices, and `reduce`.

Beside each rule is the assumption its deciding set rests on: what the NumPy
call compares (`Compares`). Each assumption is tested on its own, at sizes up
to 1000. Then the rule's `Known` and `Refused` answers are held against NumPy
at every assignment of their deciding set, which decides them.
"""
from __future__ import annotations

import itertools
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Refused

from .deciding import (
    Compares,
    Decided,
    NotDecided,
    axis_sizes,
    check_decided,
    deciding_set,
    hold,
    hold_cases,
    piece,
    pieces_at,
    view,
)
from .oracle import assignments, call, check, seen, shapes

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_DECIDED_EXAMPLES", "150")), deadline=None)


# What each NumPy call compares. These lines are the assumption.


def broadcast_compares(ranks: Sequence[int]) -> Compares:
    """`np.broadcast_shapes` asks of each size whether it is 1, and whether the sizes that meet on an axis are equal."""
    below = {(i, j): (1, 2) for i, rank in enumerate(ranks) for j in range(rank)}
    equal: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for back in range(1, max(ranks, default=0) + 1):
        meet = [(i, rank - back) for i, rank in enumerate(ranks) if rank >= back]
        equal.extend(itertools.combinations(meet, 2))
    return Compares(below, {}, tuple(equal))


def reduce_compares(rank: int, needs_elements: bool) -> Compares:
    """`np.sum` compares no size. `np.max` asks of each size whether it is 0."""
    return Compares({(0, j): (1,) for j in range(rank)} if needs_elements else {})


def index_compares(rank: int, key: object) -> Compares:
    """`a[key]` compares the size of each axis with the integer or the bounds of the slice that takes it.

    An integer `i` asks `s > i` (or `s >= -i` when negative). A slice asks
    whether each bound is inside the axis and whether the axis is longer
    than the two bounds together, `|start| + |stop|`. Its length on a piece
    is a formula that divides by the step. A key that holds more indices
    than the array has axes, or two `...`, is refused whatever the sizes.
    """
    items = key if isinstance(key, tuple) else (key,)
    taking = [item for item in items if item is not None and item is not Ellipsis]
    ellipses = sum(item is Ellipsis for item in items)
    if ellipses > 1 or len(taking) > rank:
        return Compares()
    cut = next((k for k, item in enumerate(items) if item is Ellipsis), len(items))
    front = [item for item in items[:cut] if item is not None]
    back = [item for item in items[cut + 1:] if item is not None]
    placed = [*enumerate(front), *((rank - len(back) + k, item) for k, item in enumerate(back))]
    below: dict[tuple[int, int], tuple[int, ...]] = {}
    divisor: dict[tuple[int, int], int] = {}
    for axis, item in placed:
        if isinstance(item, slice):
            bounds = [b for b in (item.start, item.stop) if b is not None]
            reach = sum(abs(b) for b in bounds) + 1
            below[(0, axis)] = tuple(sorted({*(b + 1 if b >= 0 else -b for b in bounds), reach}))
            divisor[(0, axis)] = abs(item.step or 1)
        else:
            below[(0, axis)] = (item + 1 if item >= 0 else -item,)  # type: ignore[operator]
    return Compares(below, divisor)


# The assumption, tested on its own at large sizes.


def obeys(compares: Compares, samples: list[tuple[tuple[int, ...], ...]], numpy_call: Callable[..., Any]) -> None:
    """Assert that on each piece NumPy raises one class throughout or returns one formula per axis.

    A formula is `(a*s + b) // q` of one operand size `s`, with `a` in -1, 0
    and 1, and `q` that size's divisor; `a = 0` is a constant.
    """
    groups: dict[object, list[tuple[dict[tuple[int, int], int], object]]] = defaultdict(list)
    for shapes_ in samples:
        sizes = axis_sizes(list(shapes_))
        groups[piece(sizes, compares)].append((sizes, call(lambda s=shapes_: numpy_call(list(s)))))
    for where, members in groups.items():
        outcomes = [real for _, real in members]
        if isinstance(outcomes[0], BaseException):
            kinds = {type(real) for real in outcomes}
            assert len(kinds) == 1, f"piece {where}: {kinds}"
            continue
        assert all(isinstance(real, tuple) and len(real) == len(outcomes[0]) for real in outcomes), (  # type: ignore[arg-type]
            f"piece {where}: {outcomes[:5]}"
        )
        for k in range(len(outcomes[0])):  # type: ignore[arg-type]
            first, real = members[0]
            out = real[k]  # type: ignore[index]
            formulas: set[tuple[object, int, int]] = {(None, 0, out)}
            for axis, s in first.items():
                q = compares.divisor.get(axis, 1)
                for a in (-1, 0, 1):
                    formulas.update((axis, a, q * out - a * s + r) for r in range(q))
            for sizes, real in members:
                formulas = {f for f in formulas if _value(f, sizes, compares) == real[k]}  # type: ignore[index]
            assert formulas, f"piece {where}, axis {k}: no one formula fits {members[:6]}"


def _value(formula: tuple[object, int, int], sizes: dict[tuple[int, int], int], compares: Compares) -> int:
    axis, a, b = formula
    if axis is None:
        return b
    return (a * sizes[axis] + b) // compares.divisor.get(axis, 1)  # type: ignore[index]


LARGE_SIZES = (0, 1, 2, 3, 4, 5, 8, 9, 57, 58, 1000)


@pytest.mark.parametrize("ranks", [(1, 1), (2, 1), (1, 1, 1), (2, 2), (3, 1), (2, 1, 1), (0, 2), (1, 1, 1, 1)])
def test_what_broadcast_compares(ranks: tuple[int, ...]) -> None:
    samples = []
    for values in itertools.product(LARGE_SIZES, repeat=sum(ranks)):
        it = iter(values)
        samples.append(tuple(tuple(next(it) for _ in range(rank)) for rank in ranks))
    obeys(broadcast_compares(ranks), samples, lambda real: np.broadcast_shapes(*real))


axis_arguments = st.one_of(st.none(), st.integers(-4, 4), st.lists(st.integers(-4, 4), max_size=3).map(tuple))


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 3), axis_arguments, st.booleans(), st.booleans())
def test_what_reduce_compares(rank: int, axis: object, keepdims: bool, needs_elements: bool) -> None:
    function = np.max if needs_elements else np.sum
    samples = [(values,) for values in itertools.product((0, 1, 2, 3, 7, 60), repeat=rank)]
    obeys(
        reduce_compares(rank, needs_elements),
        samples,
        lambda real: function(view(real[0]), axis=axis, keepdims=keepdims),  # type: ignore[operator]
    )


bounds = st.one_of(st.none(), st.integers(-6, 6))
steps = st.one_of(st.none(), st.integers(-3, 3).filter(lambda s: s != 0))
items = st.one_of(st.integers(-5, 5), st.builds(slice, bounds, bounds, steps), st.none(), st.just(Ellipsis))
keys = st.one_of(items, st.lists(items, max_size=5).map(tuple))

EVERY_ITEM = [
    *range(-5, 6),
    *(
        slice(start, stop, step)
        for start in (None, *range(-6, 7))
        for stop in (None, *range(-6, 7))
        for step in (None, -3, -2, -1, 1, 2, 3)
    ),
]


def test_what_one_index_compares() -> None:
    """Every integer and slice the tests draw, at every size of the axis to 80, and at 1000 and 1001."""
    sizes = [*range(81), 1000, 1001]
    for item in EVERY_ITEM:
        samples = [((s,),) for s in sizes]
        obeys(index_compares(1, item), samples, lambda real, item=item: view(real[0])[item])


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 3), keys)
def test_what_index_compares(rank: int, key: object) -> None:
    samples = [(values,) for values in itertools.product((0, 1, 2, 3, 5, 6, 7, 12, 13, 40), repeat=rank)]
    obeys(index_compares(rank, key), samples, lambda real: view(real[0])[key])  # type: ignore[index]


# The rules, decided.


@dataclass(frozen=True)
class Question:
    """A question of the trial, with the NumPy call that answers it and what that call compares."""

    rule: str
    call: str
    inputs: list[tuple[str, ...]]
    answer: sr.Outcome[sr.Shape]
    numpy_call: Callable[[list[tuple[int, ...]]], Any]
    compares: Compares


def broadcast_question(operands: list[tuple[str, ...]]) -> Question:
    return Question(
        "broadcast",
        f"broadcast{tuple(operands)}",
        operands,
        sr.broadcast(*[seen(s) for s in operands]),
        lambda real: np.broadcast_shapes(*real),
        broadcast_compares([len(s) for s in operands]),
    )


def reduce_question(shape: tuple[str, ...], axis: object, keepdims: bool, needs_elements: bool) -> Question:
    function = np.max if needs_elements else np.sum
    return Question(
        "reduce",
        f"np.{function.__name__}(a{shape}, axis={axis}, keepdims={keepdims})",
        [shape],
        sr.reduce(seen(shape), axis, keepdims, needs_elements=needs_elements),  # type: ignore[arg-type]
        lambda real: function(view(real[0]), axis=axis, keepdims=keepdims),  # type: ignore[operator]
        reduce_compares(len(shape), needs_elements),
    )


def index_question(shape: tuple[str, ...], key: object) -> Question:
    return Question(
        "index",
        f"a{shape}[{key}]",
        [shape],
        sr.index(seen(shape), key),  # type: ignore[arg-type]
        lambda real: view(real[0])[key],  # type: ignore[index]
        index_compares(len(shape), key),
    )


def decide(question: Question) -> None:
    """Hold a `Known` or `Refused` answer to NumPy on its deciding set, and count whether it was decided.

    An `Unknown` with cases has them held at a point in every piece: tested
    past the sizes 0 to 3, not decided.
    """
    answer = question.answer
    if isinstance(answer, (Known, Refused)):
        _record(check_decided(answer, question.inputs, question.numpy_call, question.compares))
    elif answer.cases is not None:
        found = deciding_set(question.inputs, None, question.compares)
        if isinstance(found, Decided):
            hold_cases(answer.cases, question.inputs, question.numpy_call, found.points)
            event("cases held at every piece")


def _record(found: Decided | NotDecided) -> None:
    event("decided" if isinstance(found, Decided) else f"not decided: {found.kind}")


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3))
def test_broadcast_is_decided(operands: list[tuple[str, ...]]) -> None:
    decide(broadcast_question(operands))


@RUNS
@given(shapes(), axis_arguments, st.booleans(), st.booleans())
def test_reduce_is_decided(shape: tuple[str, ...], axis: object, keepdims: bool, needs_elements: bool) -> None:
    decide(reduce_question(shape, axis, keepdims, needs_elements))


@RUNS
@given(shapes(), keys)
def test_index_is_decided(shape: tuple[str, ...], key: object) -> None:
    decide(index_question(shape, key))


@st.composite
def trial(draw: st.DrawFn) -> Question:
    """A question to one of the three rules of the trial, drawn as the tests above draw it."""
    rule = draw(st.sampled_from(["broadcast", "reduce", "index"]))
    if rule == "broadcast":
        return broadcast_question(draw(st.lists(shapes(max_rank=3), min_size=0, max_size=3)))
    if rule == "reduce":
        return reduce_question(draw(shapes()), draw(axis_arguments), draw(st.booleans()), draw(st.booleans()))
    return index_question(draw(shapes()), draw(keys))


# The set is not cut short: a claim wrong only past the small sizes is caught.


@RUNS
@given(trial(), st.data())
def test_a_claim_wrong_only_past_the_small_sizes_is_caught(question: Question, data: st.DataObject) -> None:
    """A `Known` answer is made wrong from some size of a name on. The sizes 0 to 3 miss it; the set must not.

    The wrong part is `x//q` with `q` from 4 to 9, or `x*(x-1)*(x-2)*(x-3)`.
    Its divisor and its degree are in the claim, so the set computed for the
    claim reaches far enough. A set cut short of that fails this test.
    """
    answer = question.answer
    names = sorted({n for shape in question.inputs for d in shape for n in sr.dims.names(sr.dim(d))})
    if not isinstance(answer, Known) or not names:
        return
    places = [k for k, d in enumerate(answer.value) if d is not sr.ANY]
    if not places:
        return
    k = data.draw(st.sampled_from(places))
    x = data.draw(st.sampled_from(names))
    extra = data.draw(st.sampled_from([*(f"{x}//{q}" for q in range(4, 10)), f"{x}*({x}-1)*({x}-2)*({x}-3)"]))
    wrong = Known((*answer.value[:k], sr.dims.add(answer.value[k], sr.dim(extra)), *answer.value[k + 1:]))
    check(wrong, question.inputs, question.numpy_call, likely=False)
    found = deciding_set(question.inputs, wrong, question.compares)
    _record(found)
    if isinstance(found, Decided):
        with pytest.raises(AssertionError):
            hold(wrong, question.inputs, question.numpy_call, found.points)


def test_the_example_of_the_issue() -> None:
    """A claim that fits the sizes 0 to 3 and is wrong from 4 on, as a polynomial fitted to `rfft` was."""
    inputs = [("n", "2*m+1")]
    right = sr.reduce(sr.as_shape(inputs[0]), 0)
    assert right == Known((sr.dim("2*m+1"),))
    wrong = Known((sr.dim("2*m+1+m//4"),))
    numpy_call = lambda real: np.sum(view(real[0]), axis=0)  # noqa: E731
    check(wrong, inputs, numpy_call)
    assert isinstance(check_decided(right, inputs, numpy_call, reduce_compares(2, False)), Decided)
    with pytest.raises(AssertionError, match="'m': 4"):
        check_decided(wrong, inputs, numpy_call, reduce_compares(2, False))


# What the report of pieces found (`tools/unreached_pieces.py`), each with a test.

FOUND = [
    # A size less a constant is 0 at every size to 3: `k-3` is never 1, nor 2 or more.
    broadcast_question([("k-3", "(k+2)//2")]),
    broadcast_question([("n+1", "k-3"), ("n+1", "k-3")]),
    reduce_question(("m-3", "k*n+1"), -4, True, True),
    # A division grows slowly: `m//4+1` reaches 4, the length index 3 needs, at m = 12.
    index_question(("m//4+1", "k-2"), 3),
    # A slice's bound past 3 on an axis that is a name less 1.
    index_question(("k-1", "n"), slice(-2, None, -2)),
]


@pytest.mark.parametrize("question", FOUND, ids=[q.call for q in FOUND])
def test_what_the_report_found(question: Question) -> None:
    every = deciding_set(question.inputs, None, question.compares)
    assert isinstance(every, Decided)
    small = pieces_at(question.inputs, list(assignments(*question.inputs)), question.compares, limit=12)
    assert pieces_at(question.inputs, every.points, question.compares) - small
    answer = question.answer
    if isinstance(answer, (Known, Refused)):
        assert isinstance(check_decided(answer, question.inputs, question.numpy_call, question.compares), Decided)
    else:
        assert answer.cases is not None
        hold_cases(answer.cases, question.inputs, question.numpy_call, every.points)

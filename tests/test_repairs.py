"""Repairs, held against NumPy: every edit returned is applied to real arrays and the call made.

For each repair, the edits are made with NumPy's own functions to arrays of
the operands' shapes, at every assignment of small sizes to the names (and
of small tuples to the runs). The edited arrays must have the shapes the
repair states, and the call must succeed with its result.
"""
from __future__ import annotations

import contextlib
import itertools
import os
import sys
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, ANY_RUN, Edit, Known, Repair

from .oracle import (
    assignments,
    at_runs,
    call,
    empty,
    length_three,
    matches_runs,
    run_assignments,
    satisfiable,
)

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "400")) // 4, deadline=None)
RUN_RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_RUN_EXAMPLES", "150")) // 3, deadline=None)

NUMPY: dict[str, Callable[[list[np.ndarray[Any, Any]], int | None], Any]] = {
    "broadcast": lambda arrays, axis: np.broadcast_shapes(*[a.shape for a in arrays]),
    "matmul": lambda arrays, axis: np.matmul(arrays[0], arrays[1]),
    "concatenate": lambda arrays, axis: np.concatenate(arrays, axis=axis),
    "stack": lambda arrays, axis: np.stack(arrays, axis=axis),  # type: ignore[arg-type]
}


def edited(repair: Repair, arrays: list[np.ndarray[Any, Any]]) -> list[np.ndarray[Any, Any]]:
    """The arrays after the repair's edits, made with NumPy."""
    out = list(arrays)
    for edit in repair.edits:
        if edit.kind == "exchange":
            out = [out[1], out[0]]
            continue
        assert edit.operand is not None
        x = out[edit.operand]
        if edit.kind == "add-axis":
            out[edit.operand] = np.expand_dims(x, edit.axes[0])
        elif edit.kind == "swap-axes":
            out[edit.operand] = np.swapaxes(x, *edit.axes)
        elif edit.kind == "move-axis":
            out[edit.operand] = np.moveaxis(x, *edit.axes)
        else:
            assert edit.kind == "drop-axis", edit
            out[edit.operand] = np.squeeze(x, edit.axes[0])
    return out


def every_assignment(
    inputs: list[tuple[str, ...]], long: dict[str, tuple[int, ...]] | None
) -> Iterator[tuple[dict[str, int], dict[str, tuple[int, ...]]]]:
    if long is None:
        for sizes in assignments(*inputs):
            yield sizes, {}
    else:
        yield from run_assignments(inputs, long)


def hold(
    rule: str,
    inputs: list[tuple[str, ...]],
    axis: int | None,
    found: tuple[Repair, ...],
    long: dict[str, tuple[int, ...]] | None = None,
    facts: sr.Facts | None = None,
) -> None:
    """Hold every repair against NumPy, at every assignment the facts allow."""
    for repair in found:
        assert len(repair.edits) <= 2, repair
        touched = [e.operand for e in repair.edits if e.operand is not None]
        assert len(touched) == len(set(touched)), repair
        for sizes, runs in every_assignment(inputs, long):
            if facts is not None and not (facts.holds(sizes, runs) and satisfiable(facts, sizes)):
                continue
            actual = [at_runs(s, sizes, runs) for s in inputs]
            if any(s is None for s in actual):
                continue
            arrays = edited(repair, [empty(s) for s in actual if s is not None])
            where = f"{rule} {inputs} at {sizes} {runs}: {repair}"
            for claimed, array in zip(repair.operands, arrays, strict=True):
                assert matches_runs(claimed, sizes, runs, array.shape), f"{where}: operand {array.shape}"
            real = call(lambda arrays=arrays: NUMPY[rule](arrays, axis))  # type: ignore[misc]
            assert not isinstance(real, BaseException), f"{where}: numpy raised {real!r}"
            assert matches_runs(repair.result, sizes, runs, real), f"{where}: numpy gave {real}"


def seen(shape: tuple[str, ...]) -> sr.Shape:
    """The shape as the rules are given it: `h1` is `ANY`, `*H` is `ANY_RUN`."""
    return tuple(ANY if d == "h1" else ANY_RUN if d == "*H" else sr.as_shape([d])[0] for d in shape)


# Sizes that often meet: the repairs worth finding are where sizes coincide.
SIZE = st.sampled_from(["m", "n", "m", "n", "1", "1", "2", "m+1", "h1"])
RUN_SIZE = st.sampled_from(["m", "n", "m", "n", "1", "2", "m+1"])


def sized(least: int = 0, most: int = 3) -> st.SearchStrategy[tuple[str, ...]]:
    return st.lists(SIZE, min_size=least, max_size=most).map(tuple)


@st.composite
def with_run(draw: st.DrawFn) -> tuple[str, ...]:
    head = draw(st.lists(RUN_SIZE, max_size=1))
    tail = draw(st.lists(RUN_SIZE, max_size=2))
    return (*head, f"*{draw(st.sampled_from(['B', 'B', 'B', 'H']))}", *tail)


@st.composite
def calls(draw: st.DrawFn, runs: bool = False) -> tuple[str, list[tuple[str, ...]], int | None]:
    """A rule, its operands, and the axis of a join."""
    rule = draw(st.sampled_from(sorted(NUMPY)))
    shape = st.one_of(with_run(), with_run(), st.lists(RUN_SIZE, max_size=3).map(tuple)) if runs else sized(1, 3)
    if rule == "matmul":
        operands = [draw(shape), draw(shape)]
    else:
        operands = draw(st.lists(shape, min_size=2 if rule == "broadcast" else 1, max_size=3))
    if rule in ("concatenate", "stack") and not runs and draw(st.booleans()):
        # Shapes that differ by one edit, which the joins need to be near agreeing.
        first = operands[0]
        operands = [first, *(draw(st.permutations(first)).copy() for _ in operands[1:])]
        operands = [tuple(s) for s in operands]
    axis = draw(st.integers(-3, 3)) if rule in ("concatenate", "stack") else 0
    return rule, operands, axis


@RUNS
@given(calls())
def test_every_repair_holds_in_numpy(drawn: tuple[str, list[tuple[str, ...]], int | None]) -> None:
    rule, operands, axis = drawn
    found = sr.repairs(rule, [seen(s) for s in operands], axis=axis)
    hold(rule, operands, axis, found)


@RUN_RUNS
@given(calls(runs=True), length_three())
def test_every_repair_of_a_run_holds_in_numpy(
    drawn: tuple[str, list[tuple[str, ...]], int | None], long: dict[str, tuple[int, ...]]
) -> None:
    rule, operands, axis = drawn
    assume(any(d.startswith("*") for s in operands for d in s))
    found = sr.repairs(rule, [seen(s) for s in operands], axis=axis)
    hold(rule, operands, axis, found, long)


def rule_answer(rule: str, shapes: list[sr.Shape], axis: int | None) -> sr.Outcome[sr.Shape]:
    if rule == "broadcast":
        return sr.broadcast(*shapes)
    if rule == "matmul":
        return sr.matmul(shapes[0], shapes[1])
    if rule == "concatenate":
        return sr.concatenate(shapes, axis)
    assert axis is not None
    return sr.stack(shapes, axis)


def one_edit(operands: list[sr.Shape], rule: str) -> Iterator[list[sr.Shape]]:
    """The operands after each edit that is proven, made by the rules."""
    if rule == "matmul":
        yield [operands[1], operands[0]]
    for i, shape in enumerate(operands):
        axes = range(-len(shape) - 1, len(shape) + 1)
        answers = [
            *(edit(shape, axis) for edit in (sr.expand_dims, sr.squeeze) for axis in axes),
            *(edit(shape, one, two) for edit in (sr.swapaxes, sr.moveaxis) for one in axes for two in axes),
        ]
        for answer in answers:
            if isinstance(answer, Known):
                yield [*operands[:i], answer.value, *operands[i + 1:]]


def proven_edits(rule: str, operands: list[sr.Shape], axis: int | None) -> dict[tuple[sr.Shape, ...], sr.Shape]:
    """The operands after each edit that makes the call proven, with its result."""
    return {
        tuple(edited): answer.value
        for edited in one_edit(operands, rule)
        if isinstance(answer := rule_answer(rule, edited, axis), Known)
    }


@st.composite
def nearly_proven(draw: st.DrawFn, runs: bool) -> tuple[str, list[sr.Shape], int | None, list[sr.Shape], sr.Shape]:
    """A call one edit away from a proven one: the rule, operands and axis, and the operands and result of that one."""
    rule, drawn, axis = draw(calls(runs))
    operands = [seen(s) for s in drawn]
    proven = proven_edits(rule, operands, axis)
    if not proven:
        # Operands of one shape, which fit in all but `matmul`, with one of them edited.
        operands = draw(st.sampled_from(list(one_edit(operands[:1] * len(operands), rule))))
        proven = proven_edits(rule, operands, axis)
    assume(proven)
    valid = draw(st.sampled_from(list(proven)))
    return rule, operands, axis, list(valid), proven[valid]


@RUNS
@given(st.booleans().flatmap(nearly_proven))
def test_the_edit_that_was_removed_is_found(
    near: tuple[str, list[sr.Shape], int | None, list[sr.Shape], sr.Shape]
) -> None:
    # With the proven result as `expect`, that edit is among the repairs (or the call is proven as written).
    rule, operands, axis, valid, result = near
    found = sr.repairs(rule, operands, expect=result, axis=axis)
    assert any(r.operands == tuple(valid) for r in found) or (found and found[0].edits == ()), (valid, found)


@contextlib.contextmanager
def unfiltered() -> Iterator[None]:
    """`repairs` asks the rule about every edited call: no operand asks for anything at the one point that is left."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("shaperules._rows.row", lambda *args, **kwargs: {})
        patch.setattr("shaperules._rows._named", lambda sizes, facts: ([dict.fromkeys(sizes)], True))
        yield


FACTS = st.sampled_from(
    [
        None,
        sr.Facts().at_least("n", 2),
        sr.Facts().at_most("m", 1),
        sr.Facts().equal("m", "n"),
        sr.Facts().at_least("n", 1).at_most("n", 1),
    ]
)


@RUNS
@given(st.one_of(calls(), calls(runs=True)), FACTS)
def test_the_quick_check_drops_no_repair(
    drawn: tuple[str, list[tuple[str, ...]], int | None], facts: sr.Facts | None
) -> None:
    # The points that `repairs` tries before asking the rule turn away only calls
    # the rule would not prove: with them and without them, the repairs are the same.
    rule, operands, axis = drawn
    shapes = [seen(s) for s in operands]
    quick = sr.repairs(rule, shapes, axis=axis, facts=facts)
    with unfiltered():
        slow = sr.repairs(rule, shapes, axis=axis, facts=facts)
    assert quick == slow


# The examples of the issue.


def listing(found: tuple[Repair, ...]) -> list[tuple[str, str]]:
    return [(sr.fmt_shape(r.result), str(r)) for r in found]


def test_an_axis_forgotten_on_a_vector() -> None:
    assert isinstance(sr.broadcast(("n",), ("n", "k")), sr.Unknown)
    found = sr.repairs(sr.broadcast, [("n",), ("n", "k")])
    assert listing(found)[:3] == [
        ("(n, k)", "operand 0: add an axis of size 1 at -1"),
        ("(n, k, n)", "operand 1: add an axis of size 1 at -1"),
        ("(k, n)", "operand 1: swap axes -2 and -1"),
    ]
    assert all(len(r.edits) == 2 for r in found[3:])
    assert listing(sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", "k"))) == [
        ("(n, k)", "operand 0: add an axis of size 1 at -1"),
    ]
    assert found[0].edits == (Edit("add-axis", 0, (-1,)),)
    assert found[0].operands == (sr.shape("n", 1), sr.shape("n", "k"))


def test_a_matrix_the_wrong_way_round() -> None:
    found = sr.repairs(sr.matmul, [("n", "k"), ("n", "k")])
    assert listing(found)[:3] == [
        ("(k, k)", "operand 0: swap axes -2 and -1"),
        ("(n, n)", "operand 1: swap axes -2 and -1"),
        ("(n, n, 1)", "operand 1: add an axis of size 1 at -1"),
    ]
    assert listing(sr.repairs(sr.matmul, [("n", "k"), ("n", "k")], expect=("n", "n"))) == [
        ("(n, n)", "operand 1: swap axes -2 and -1"),
    ]


def test_an_axis_forgotten_on_a_batch() -> None:
    found = sr.repairs(sr.broadcast, [("b", "n"), ("b", "n", "k")], expect=("b", "n", "k"))
    assert listing(found) == [("(b, n, k)", "operand 0: add an axis of size 1 at -1")]


def test_the_operands_exchanged() -> None:
    found = sr.repairs("matmul", [("n", "k"), ("m", "n")], expect=("m", "k"))
    assert found == (Repair((Edit("exchange", None),), (sr.shape("m", "n"), sr.shape("n", "k")), sr.shape("m", "k")),)
    assert str(found[0]) == "exchange the two operands"


def test_the_silent_returns_of_numty_411() -> None:
    # `n * p` for `n: (*Ts,)`, `p: (*Ts, K)`, declared `(*Ts, K)`: an axis added to n.
    mean = sr.repairs(sr.broadcast, [("*Ts",), ("*Ts", "K")], expect=("*Ts", "K"))
    assert listing(mean) == [("(*Ts, K)", "operand 0: add an axis of size 1 at -1")]
    # `n[..., None] + s` for `s: (*Ts,)`, declared `(*Ts,)`: the extra axis dropped.
    logpmf = sr.repairs(sr.broadcast, [("*Ts", 1), ("*Ts",)], expect=("*Ts",))
    assert listing(logpmf) == [("(*Ts,)", "operand 0: drop axis -1, of size 1")]
    # `a / s` for `a: (*Ts, K)`, `s: (*Ts,)`, declared `(*Ts, K)`: an axis added to s.
    ratio = sr.repairs(sr.broadcast, [("*Ts", "K"), ("*Ts",)], expect=("*Ts", "K"))
    assert listing(ratio) == [("(*Ts, K)", "operand 1: add an axis of size 1 at -1")]


def test_a_call_that_is_proven_needs_no_edit() -> None:
    found = sr.repairs(sr.broadcast, [("n", "k"), ("k",)])
    assert found[0] == Repair((), (sr.shape("n", "k"), sr.shape("k")), sr.shape("n", "k"))
    assert str(found[0]) == "no edit"
    # No repair with edits gives the shape the call already has.
    assert all(r.result != sr.shape("n", "k") for r in found[1:])
    assert sr.repairs(sr.broadcast, [("n", "k"), ("k",)], expect=("n", "k")) == found[:1]


def test_a_repair_holds_no_edit_it_does_not_need() -> None:
    for found in (
        sr.repairs(sr.broadcast, [("n",), ("n", "k")]),
        sr.repairs(sr.matmul, [("a", "b", "c"), ("a", "b", "c")]),
        sr.repairs(sr.stack, [("n", "k"), ("k", "n"), ("n", "k")]),
    ):
        by_edits = {frozenset(r.edits): r.result for r in found}
        for repair in found:
            for edit in repair.edits:
                assert by_edits.get(frozenset(repair.edits) - {edit}) != repair.result


def test_the_order_of_the_repairs() -> None:
    # One edit each: the result that keeps every name first, then one that
    # loses k, then one that loses k and has a new axis of size 1.
    found = sr.repairs(sr.matmul, [("n", "k"), ("n", "n", "k")])
    assert listing(found)[:3] == [
        ("(n, k, k)", "operand 0: swap axes -2 and -1"),
        ("(n, n, n)", "operand 1: swap axes -2 and -1"),
        ("(n, n, n, 1)", "operand 1: add an axis of size 1 at -1"),
    ]
    counts = [len(r.edits) for r in found]
    assert counts == sorted(counts)
    # Two edits each: a new axis of size 1 last.
    two = [sr.fmt_shape(r.result) for r in sr.repairs(sr.broadcast, [("n",), ("n", "k")]) if len(r.edits) == 2]
    assert two == ["(n, n, k)", "(1, n, k)"]


def test_no_repair() -> None:
    assert sr.repairs(sr.broadcast, [(2, 3), (4, 5)]) == ()
    assert sr.repairs(sr.matmul, [(2, 3), (4, 5)]) == ()


def test_known_sizes() -> None:
    found = sr.repairs(sr.matmul, [(2, 3), (2, 3)], expect=(2, 2))
    assert listing(found) == [("(2, 2)", "operand 1: swap axes -2 and -1")]
    assert listing(sr.repairs(sr.concatenate, [(2, 3), (3, 5)], axis=0)) == [
        ("(7, 3)", "operand 1: swap axes -2 and -1"),
    ]
    assert listing(sr.repairs(sr.stack, [(2, 3), (3, 2)], axis=1)) == [
        ("(3, 2, 2)", "operand 0: swap axes -2 and -1"),
        ("(2, 2, 3)", "operand 1: swap axes -2 and -1"),
    ]


def test_expect_with_any() -> None:
    found = sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", ANY))
    assert listing(found) == [("(n, k)", "operand 0: add an axis of size 1 at -1")]
    # Two runs nothing is known about are not one run, so no edit lines them up.
    assert sr.repairs(sr.broadcast, [("*?",), ("*?", "k")], expect=("*?", "k")) == ()
    # ANY_RUN expected is any run.
    assert sr.repairs(sr.broadcast, [("*?", 1), ("k",)], expect=("*?", "k"))[0].edits == ()
    assert sr.repairs(sr.broadcast, [("*B", 1), ("k",)], expect=("*?", "k"))[0].edits == ()
    assert sr.repairs(sr.broadcast, [("*B", 1), ("k",)], expect=("*C", "k")) == ()


def test_axes_on_either_side_of_a_run() -> None:
    found = sr.repairs(sr.broadcast, [("m", "*B", "n"), ("n", "*B", "m")], expect=("m", "*B", "n"))
    assert listing(found) == [("(m, *B, n)", "operand 1: swap axes 0 and -1")]
    hold("broadcast", [("m", "*B", "n"), ("n", "*B", "m")], 0, found, {"B": (1, 2, 3), "C": (), "H": ()})


def test_facts_reach_the_rule() -> None:
    lone = [("*B",), (1,)]
    assert str(sr.repairs(sr.broadcast, lone, expect=("*B",))[0]) == "operand 1: drop axis -1, of size 1"
    facts = sr.Facts().rank_at_least("B", 1)
    assert sr.repairs(sr.broadcast, lone, expect=("*B",), facts=facts)[0].edits == ()
    # A size the facts pin to 1 can be dropped.
    pinned = sr.Facts().at_least("u", 1).at_most("u", 1)
    found = sr.repairs(sr.broadcast, [("n", "u"), ("n",)], expect=("n",), facts=pinned)
    assert str(found[0]) == "operand 0: drop axis -1, of size 1"
    hold("broadcast", [("n", "u"), ("n",)], 0, found, facts=pinned)


N_IS_M = sr.Facts().equal("n", "m")


@pytest.mark.parametrize(("facts", "rule", "operands", "expects", "found"), [
    (N_IS_M, "broadcast", [("n",)], [("n",), ("m",)], ["no edit"]),
    (sr.Facts().equal("n", 4), "broadcast", [("n",)], [("n",), (4,)], ["no edit"]),
    (N_IS_M, "matmul", [("m", "k"), ("n", "k")], [("m", "n"), ("n", "n"), ("m", "m")], [
        "operand 1: swap axes -2 and -1",
    ]),
    (sr.Facts().equal("n", "2*m"), "matmul", [("n", "k"), ("n", "k")], [("n", "n"), ("2*m", "n")], [
        "operand 1: swap axes -2 and -1",
    ]),
])
def test_expect_is_compared_under_the_facts(
    facts: sr.Facts, rule: str, operands: list[Any], expects: list[Any], found: list[str]
) -> None:
    for expect in expects:
        assert [str(repair) for repair in sr.repairs(rule, operands, expect=expect, facts=facts)] == found


def test_matches_passes_facts_to_equal() -> None:
    from shaperules.repairs import _matches

    facts = sr.Facts().equal("n", "2*k").equal("m", "k")
    assert _matches(sr.shape("n"), sr.shape("2*m"), facts)
    assert not _matches(sr.shape("n"), sr.shape("2*m"))
    assert [str(repair) for repair in sr.repairs("broadcast", [("n",)], expect=("2*m",), facts=facts)] == ["no edit"]


def test_results_and_operands_are_compared_under_the_facts() -> None:
    swaps = [r for r in sr.repairs("broadcast", [("n", "m")], facts=N_IS_M) if "swap" in str(r)]
    assert swaps == []
    # `b @ a.T` gives the shapes of `a @ b.T`.
    products = [str(repair) for repair in sr.repairs("matmul", [("m", "k"), ("n", "k")], facts=N_IS_M)]
    assert "operand 1: swap axes -2 and -1" in products
    assert "operand 0: swap axes -2 and -1; exchange the two operands" not in products


def alike(one: sr.Shape, other: sr.Shape, facts: sr.Facts) -> bool:
    return len(one) == len(other) and all(
        a == b or sr.dims.equal(a, b, facts) for a, b in zip(one, other, strict=True)  # type: ignore[arg-type]
    )


@RUNS
@given(calls(), st.sampled_from([
    N_IS_M, sr.Facts().equal("n", 2), sr.Facts().equal("n", "m+1"), sr.Facts().equal("m", 1).at_least("n", 1),
]))
def test_no_two_repairs_are_one_under_the_facts(
    drawn: tuple[str, list[tuple[str, ...]], int | None], facts: sr.Facts
) -> None:
    rule, operands, axis = drawn
    shapes = [seen(s) for s in operands]
    found = sr.repairs(rule, shapes, axis=axis, facts=facts)
    hold(rule, operands, axis, found, facts=facts)
    for one, other in itertools.combinations(found, 2):
        assert not all(alike(a, b, facts) for a, b in zip(one.operands, other.operands, strict=True)), (one, other)
        assert not (set(one.edits) < set(other.edits) and alike(one.result, other.result, facts)), (one, other)
    for expect in {repair.result for repair in found if ANY not in repair.result}:
        # The same shape in other words: each size as the facts simplify it.
        plain = tuple(facts.simplify(size) for size in expect)  # type: ignore[arg-type]
        wanted = [repair for repair in found if alike(repair.result, expect, facts)]
        for spelled in (expect, plain):
            assert list(sr.repairs(rule, shapes, expect=spelled, axis=axis, facts=facts)) == wanted


def test_the_rule_by_function_or_by_name() -> None:
    for rule in (sr.broadcast, "broadcast"):
        assert sr.repairs(rule, [("n",), ("n", "k")]) == sr.repairs(sr.broadcast, [("n",), ("n", "k")])


@pytest.mark.parametrize("library", [sr.library("torch"), sr.library("jax"), sr.library("numpy", max_axes=64)])
def test_a_librarys_own_rule_is_its_name(library: Any) -> None:
    """`t.repairs(t.matmul, ...)` is `t.repairs("matmul", ...)`: a library's rule wraps the module's."""
    calls = {
        "broadcast": [("n",), ("n", "k")],
        "matmul": [(2, 3), (2, 3)],
        "concatenate": [(2, 3), (3, 2)],
        "stack": [(2, 3), (3, 2)],
    }
    for name, operands in calls.items():
        assert library.repairs(getattr(library, name), operands) == library.repairs(name, operands), name
    assert str(library.repairs(library.matmul, [(2, 3), (2, 3)])[0]) == "operand 0: swap axes -2 and -1"
    with pytest.raises(ValueError, match="broadcast, matmul, concatenate and stack"):
        library.repairs(library.reshape, [(2,)])


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: sr.repairs(sr.reshape, [(2,)]), "broadcast, matmul, concatenate and stack"),
        (lambda: sr.repairs("dot", [(2,), (2,)]), "broadcast, matmul, concatenate and stack"),
        (lambda: sr.repairs(sr.matmul, [(2,), (2,), (2,)]), "two operands"),
        (lambda: sr.repairs(sr.broadcast, [(2,)], axis=1), "takes no axis"),
        (lambda: sr.repairs(sr.stack, [(2,)], axis=None), "integer axis"),
    ],
)
def test_what_repairs_refuses(call: Callable[[], object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_edits_in_words() -> None:
    assert str(Edit("add-axis", 0, (-1,))) == "operand 0: add an axis of size 1 at -1"
    assert str(Edit("swap-axes", 1, (-2, -1))) == "operand 1: swap axes -2 and -1"
    assert str(Edit("move-axis", 0, (0, -1))) == "operand 0: move axis 0 to -1"
    assert str(Edit("drop-axis", 2, (-1,))) == "operand 2: drop axis -1, of size 1"
    assert str(Edit("exchange", None)) == "exchange the two operands"


def test_many_operands_and_lower_bound_facts_pruning_issue_466() -> None:
    """Issue #466 part 1: lower bounds change no repair, and wide joins prune early."""
    x = ("b", "h", "t", "d")
    facts = sr.Facts()
    for name in x:
        facts = facts.at_least(name, 1)

    plain = sr.repairs("broadcast", [x] * 3)
    with_facts = sr.repairs("broadcast", [x] * 3, facts=facts)
    assert with_facts == plain

    for n in (16, 32):
        operands = [("b", "n", "d")] * (n - 1) + [("b", "d", "n")]
        for rule in ("stack", "concatenate"):
            found = sr.repairs(rule, operands, facts=facts)
            assert [str(r) for r in found] == [f"operand {n - 1}: swap axes -2 and -1"]
        found_axis2 = sr.repairs("concatenate", operands, axis=2, facts=facts)
        assert [str(r) for r in found_axis2] == [f"operand {n - 1}: swap axes -2 and -1"]
        found_flat = sr.repairs("concatenate", operands, axis=None, facts=facts)
        assert [str(r) for r in found_flat] == ["no edit"]

    two_broken = [("b", "n", "d")] * 30 + [("b", "d", "n"), ("n", "b", "d")]
    for rule in ("stack", "concatenate"):
        found = sr.repairs(rule, two_broken)
        assert [str(r) for r in found] == [
            "operand 30: swap axes -2 and -1; operand 31: swap axes -3 and -2"
        ]

    three_broken = [("b", "n", "d")] * 29 + [("b", "d", "n")] * 3
    for rule in ("stack", "concatenate", "broadcast"):
        assert sr.repairs(rule, three_broken) == ()


def test_points_match_an_unfiltered_search_across_facts_and_torch() -> None:
    """The points give exact parity with an unfiltered search, including torch `(0,)` drops."""
    fact_cases = [
        None,
        sr.Facts().at_least("b", 1).at_least("n", 1).at_least("d", 1),
        sr.Facts().not_equal("n", "d").multiple_of("d", 4),
        sr.Facts().equal("n", "d"),
        sr.Facts().at_most("n", 1),
        sr.Facts().equal("z", 0),
    ]
    call_cases: list[tuple[str, list[tuple[Any, ...]], int | None]] = [
        ("broadcast", [("b", "n", "d")] * 3 + [("b", "d", "n")], 0),
        ("broadcast", [("b", "n", "d")] * 3 + [("b", "n")], 0),
        ("stack", [("b", "n", "d")] * 3 + [("b", "d", "n")], 0),
        ("stack", [("b", "n", "d")] * 2 + [("b", "n")], -1),
        ("concatenate", [("b", "n", "d")] * 3 + [("b", "d", "n")], 0),
        ("concatenate", [("b", "n", "d")] * 3 + [("b", "d", "n")], 1),
        ("concatenate", [("b", "n", "d")] * 3 + [("b", "d", "n")], None),
        ("concatenate", [(1, 0), (2, 3), (2, 3), (2, 3)], 0),
        ("concatenate", [(0,), (2, 3), (2, 3), (2, 3)], 0),
        ("concatenate", [("z",), (2, 3), (2, 3), (2, 3)], 0),
        ("concatenate", [("n",), (2, 3), (2, 3), (2, 3)], 0),
        ("concatenate", [(0,), (0,), (0,)], 99),
    ]
    for rule, operands, axis in call_cases:
        for facts in fact_cases:
            for lib in (None, "torch"):
                if lib == "torch" and rule == "concatenate" and axis is None:
                    continue
                api: Any = sr if lib is None else sr.library(lib)
                quick = api.repairs(rule, operands, facts=facts, axis=axis)
                with unfiltered():
                    slow = api.repairs(rule, operands, facts=facts, axis=axis)
                assert quick == slow, (rule, operands, axis, facts, lib)


def test_repairs_candidate_budget_bounds_high_rank_search(monkeypatch: pytest.MonkeyPatch) -> None:
    module = sys.modules["shaperules.repairs"]
    examined = 0
    orig_candidates = module._candidates

    def counting_candidates(*args: Any, **kwargs: Any) -> Any:
        nonlocal examined
        for item in orig_candidates(*args, **kwargs):
            examined += 1
            yield item

    monkeypatch.setattr(module, "_candidates", counting_candidates)
    monkeypatch.setattr(module, "_MAX_CANDIDATES_EXAMINED", 500)
    # Two rank-12 shapes produce thousands of 2-edit pairs; the lazy generator stops at the budget.
    a = tuple(f"a{i}" for i in range(12))
    b = tuple(f"b{i}" for i in range(12))
    with unfiltered():
        assert sr.repairs(sr.broadcast, [a, b]) == ()
    assert examined == 500
    # A point breaks each of them: none is given to the rule.
    examined = 0
    assert sr.repairs(sr.broadcast, [a, b]) == ()
    assert examined == 0


def test_calls_that_a_point_breaks_count_towards_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    # 16 names and 16 ones each make about a million pairs of edits, and most of the first ones fail: a budget of only
    # those that do not would let 50,000 of them through to be proven.
    names = [tuple(f"{letter}{i}" for i in range(16)) for letter in "ab"]
    ones = (1,) * 16
    assert 723 <= len(sr.repairs(sr.broadcast, [(*names[0], *ones), (*ones, *names[1])])) < 1000
    # The budget keeps no repair back that the first calls of an unfiltered search give.
    monkeypatch.setattr(sys.modules["shaperules.repairs"], "_MAX_CANDIDATES_EXAMINED", 400)
    calls: list[tuple[str, list[tuple[Any, ...]]]] = [
        ("broadcast", [("a", "b", "c", 1, 1, 1), (1, 1, 1, "x", "y", "z")]),
        ("broadcast", [("a", "b", 1, 1), (1, 1, "x", "y"), (1, 1, 1, 1)]),
        ("matmul", [("a", 1, "n", "k"), (1, "b", "k", "m")]),
        ("stack", [("a", "b", 1, 1), ("a", 1, "b", 1)]),
    ]
    for rule, operands in calls:
        quick = sr.repairs(rule, operands)
        with unfiltered():
            slow = sr.repairs(rule, operands)
        assert slow and set(slow) <= set(quick), (rule, operands)
    # The pairs of edits of a `matmul` come before the edits with the operands exchanged, and use the budget up.
    exchanged = []
    for budget in (400, 60):
        monkeypatch.setattr(sys.modules["shaperules.repairs"], "_MAX_CANDIDATES_EXAMINED", budget)
        found = sr.repairs("matmul", [("x", "n", "k"), ("x", "m", "n")])
        exchanged.append(sum(len(repair.edits) == 2 and repair.edits[1].kind == "exchange" for repair in found))
    assert exchanged == [4, 0]


def test_three_operands_that_are_mostly_ones_are_bounded_too() -> None:
    # Nearly every pair of edits leaves a clash with the third operand: were they not counted, 14,982 repairs would be
    # proven. Before the points it was 1,151.
    names = [tuple(f"{letter}{i}" for i in range(8)) for letter in "abc"]
    operands = [(1,) * (12 * i) + names[i] + (1,) * (24 - 12 * i) for i in range(3)]
    assert 1151 <= len(sr.repairs(sr.broadcast, operands)) < 2000

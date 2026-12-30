"""Layouts held against NumPy: a chain of views of one buffer, for every assignment.

The base is `np.arange(size).reshape(shape)`, a C-order view of one buffer
that owns its memory. A chain of view-making calls is asked of the layout
rules and made on the real array. Where a rule says `Known(layout)`, the
real array is a view of that buffer whose first element and strides are
the ones claimed, wherever they mean something: the first element of an
array with an element, the stride of an axis longer than 1.
"""
from __future__ import annotations

import copy
import pickle
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, Known, Refused, Unknown, _smt
from shaperules import layout as L
from shaperules.facts import _given

from .oracle import EXCEPTIONS, LARGE, assignments, at, satisfiable, seen, shapes
from .test_facts import facts
from .test_shape_rules import RUNS, keys
from .test_smt import _condition_limits, _forget

ITEM = np.dtype(np.int64).itemsize

operations = st.one_of(
    st.tuples(st.just("index"), keys),
    st.tuples(st.just("transpose"), st.one_of(st.none(), st.lists(st.integers(-3, 3), max_size=4).map(tuple))),
    st.tuples(st.just("swapaxes"), st.integers(-3, 3), st.integers(-3, 3)),
    st.tuples(st.just("moveaxis"), st.integers(-3, 3), st.integers(-3, 3)),
    st.tuples(st.just("expand_dims"), st.integers(-3, 3)),
    st.tuples(st.just("squeeze"), st.one_of(st.none(), st.integers(-3, 3))),
)
reshapes = st.sampled_from(["flat", "merge", "split", "last"])


def rule_step(layout: L.Layout, op: tuple[Any, ...], facts: sr.Facts | None) -> sr.Outcome[L.Layout]:
    name, *args = op
    return getattr(L, name)(layout, *args, facts=facts)  # type: ignore[no-any-return]


def real_step(array: np.ndarray[Any, Any], op: tuple[Any, ...]) -> np.ndarray[Any, Any]:
    name, *args = op
    if name == "index":
        return array[args[0]]
    return getattr(np, name)(array, *args)  # type: ignore[no-any-return]


def rule_target(shape: sr.Shape, kind: str) -> tuple[Any, ...] | None:
    if kind == "flat":
        return (-1,)
    if kind == "merge" and len(shape) >= 2:
        return (sr.dims.mul(shape[0], shape[1]), *shape[2:])
    if kind == "split":
        return (shape[0], 1, *shape[1:]) if shape else (1,)
    if kind == "last" and len(shape) >= 2:
        return (*shape[:-2], -1)
    return None


def real_target(shape: tuple[int, ...], kind: str) -> tuple[int, ...]:
    if kind == "flat":
        return (-1,)
    if kind == "merge":
        return (shape[0] * shape[1], *shape[2:])
    if kind == "split":
        return (shape[0], 1, *shape[1:]) if shape else (1,)
    return (*shape[:-2], -1)


def value(d: Any, sizes: dict[str, int]) -> int | None:
    """A size or stride under an assignment; None for `ANY`, which claims nothing."""
    if d is ANY:
        return None
    if isinstance(d, int):
        return d
    return sr.forms.evaluate(d, sizes)


def lies_as(real: np.ndarray[Any, Any], claimed: L.Layout, buffer: np.ndarray[Any, Any], sizes: dict[str, int]) -> str:
    """Why a real array does not lie as claimed in a buffer, or "" when it does."""
    want = [value(d, sizes) for d in claimed.shape]
    if len(want) != real.ndim or any(w is not None and w != r for w, r in zip(want, real.shape, strict=True)):
        return f"shape {real.shape}, claimed {want}"
    if real.size == 0:
        return ""
    offset = (real.ctypes.data - buffer.ctypes.data) // ITEM
    claimed_offset = value(claimed.offset, sizes)
    if claimed_offset is not None and claimed_offset != offset:
        return f"offset {offset}, claimed {claimed_offset}"
    for axis, (length, stride) in enumerate(zip(real.shape, real.strides, strict=True)):
        claimed_stride = value(claimed.strides[axis], sizes)
        if length > 1 and claimed_stride is not None and claimed_stride != stride // ITEM:
            return f"stride {stride // ITEM} on axis {axis}, claimed {claimed_stride}"
    return ""


def owner_of(array: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return array if array.base is None else array.base  # type: ignore[return-value]


def follow(
    base: tuple[Any, ...], ops: list[tuple[Any, ...]], kind: str | None, facts: sr.Facts | None
) -> list[sr.Outcome[Any]]:
    """The rule's answers along the chain, stopping at the first that is not `Known`."""
    layout = L.c_order(seen(base))
    out: list[sr.Outcome[Any]] = []
    for op in ops:
        answer = rule_step(layout, op, facts)
        out.append(answer)
        if not isinstance(answer, Known):
            return out
        layout = answer.value
    if kind is not None:
        target = rule_target(layout.shape, kind)
        if target is not None:
            out.append(L.reshape(layout, target, facts=facts))
    return out


def held(
    base: tuple[Any, ...],
    ops: list[tuple[Any, ...]],
    kind: str | None,
    sizes: dict[str, int],
    likely: bool,
    facts: sr.Facts | None = None,
) -> None:
    answers = follow(base, ops, kind, facts)
    real_base = at(base, sizes)
    if real_base is None:
        return
    owner = np.arange(int(np.prod(real_base)), dtype=np.int64)
    array: Any = owner.reshape(real_base)
    for step, answer in enumerate(answers):
        reshaping = step == len(ops)
        try:
            if reshaping:
                assert kind is not None
                array = array.reshape(real_target(array.shape, kind))
            else:
                array = real_step(array, ops[step])
        except Exception as error:  # noqa: BLE001 - the exception is the answer
            array = error
        claim = answer.likely if likely and isinstance(answer, Unknown) else answer
        where = f"at {sizes}, base {real_base}, ops {ops[:step + 1]}, reshape {kind if reshaping else None}: {answer}"
        if isinstance(claim, Refused):
            assert isinstance(array, EXCEPTIONS[claim.refusal.raises]), where + f", numpy gave {array!r}"
            return
        if not isinstance(claim, Known):
            return
        if isinstance(array, BaseException):
            assert likely, where + f", numpy raised {array!r}"
            return
        if isinstance(array, np.generic):
            # Every axis indexed by an integer: NumPy gives the element
            # itself, whose value in an arange base is where it lies.
            layout = claim.value
            assert layout.shape == () and value(layout.offset, sizes) in (None, int(array)), where
            return
        if reshaping:
            result: L.Reshaped = claim.value
            buffer = owner if result.view else owner_of(array)
            if array.size:
                assert (owner_of(array) is owner) == result.view, where + ", view or copy"
            problem = lies_as(array, result.layout, buffer, sizes)
        else:
            if array.size:
                assert owner_of(array) is owner, where + ", not a view"
            problem = lies_as(array, claim.value, owner, sizes)
            for test, flag in ((L.c_contiguous, "C_CONTIGUOUS"), (L.f_contiguous, "F_CONTIGUOUS")):
                contiguous = test(claim.value)
                if isinstance(contiguous, Known) and not likely:
                    assert contiguous.value == array.flags[flag], where + f", {flag} is {array.flags[flag]}"
        assert not problem, where + ", " + problem
        if not isinstance(answer, Known):
            return


@RUNS
@given(shapes(max_rank=3), st.lists(operations, max_size=3), st.one_of(st.none(), reshapes))
def test_layouts_of_views(base: tuple[str, ...], ops: list[tuple[Any, ...]], kind: str | None) -> None:
    for sizes in assignments(base):
        held(base, ops, kind, sizes, likely=False)
    # A slice's likely length assumes a long axis, as in the shape tests.
    if not any(d in ("h1", "h2") for d in base) and not any(op[0] == "index" for op in ops):
        held(base, ops, kind, dict(LARGE), likely=True)


@RUNS
@given(shapes(max_rank=3), st.lists(operations, max_size=3), st.one_of(st.none(), reshapes), facts())
def test_layouts_of_views_with_facts(
    base: tuple[str, ...], ops: list[tuple[Any, ...]], kind: str | None, f: sr.Facts
) -> None:
    # The shape rules a layout rule calls read the same facts, and can
    # answer with the one case the facts leave.
    for sizes in assignments(base):
        # `holds` passes a fact over a name the base leaves out; `satisfiable` asks for some size of it (#222).
        if f.holds(sizes) and satisfiable(f, sizes):
            held(base, ops, kind, sizes, likely=False, facts=f)


def test_a_squeeze_reads_the_facts_of_the_rule_that_calls_it() -> None:
    two = sr.Facts().at_least("n", 2)
    assert isinstance(L.squeeze(L.c_order(("n", 3)), facts=two), Known)
    one = sr.Facts().at_least("n", 1).at_most("n", 1)
    assert L.text(L.squeeze(L.c_order(("n", 3)), facts=one).unwrap()) == "shape (3,), strides (1,), offset 0"


# Views that are not in C order, reshaped: the case where NumPy may copy.
shuffles = st.one_of(
    st.tuples(st.just("transpose"), st.none()),
    st.tuples(st.just("swapaxes"), st.integers(0, 2), st.integers(0, 2)),
    st.tuples(
        st.just("index"), st.tuples(st.just(Ellipsis), st.builds(slice, st.none(), st.none(), st.sampled_from([2, -1])))
    ),
    st.tuples(st.just("index"), st.tuples(st.builds(slice, st.just(1), st.none()))),
    st.tuples(st.just("index"), st.just(Ellipsis)),
)
TWO_OR_MORE = sr.Facts().at_least("k", 2).at_least("m", 2).at_least("n", 2)


@RUNS
@given(
    st.lists(st.integers(1, 4), min_size=1, max_size=3).map(tuple),
    st.lists(shuffles, min_size=1, max_size=3),
    reshapes,
)
def test_reshape_of_known_sizes(base: tuple[int, ...], ops: list[tuple[Any, ...]], kind: str) -> None:
    answers = follow(base, ops, kind, None)
    assert not any(isinstance(a, Unknown) for a in answers), answers
    held(base, ops, kind, {}, likely=False)


@RUNS
@given(shapes(min_rank=1, max_rank=3), st.lists(shuffles, min_size=1, max_size=3), reshapes)
def test_reshape_of_names_at_least_two(base: tuple[str, ...], ops: list[tuple[Any, ...]], kind: str) -> None:
    for sizes in assignments(base):
        if TWO_OR_MORE.holds(sizes):
            held(base, ops, kind, sizes, likely=False, facts=TWO_OR_MORE)


def test_a_slice_and_its_layout() -> None:
    a = L.c_order((4, "n"))
    v = L.index(a, (slice(1, None), slice(None, None, 2))).unwrap()
    assert L.text(v) == "shape (3, (n+1)//2), strides (n, 2), offset n"
    assert L.c_contiguous(v) == Unknown(
        "the stride 2 must be 1 or the size (n+1)//2 must be 1", Known(False)
    ) or isinstance(L.c_contiguous(v), Unknown)


def test_contiguity() -> None:
    assert L.c_contiguous(L.c_order(("n", "m"))) == Known(True)
    assert L.f_contiguous(L.f_order(("n", "m"))) == Known(True)
    t = L.transpose(L.c_order((3, 4))).unwrap()
    assert L.c_contiguous(t) == Known(False) and L.f_contiguous(t) == Known(True)
    assert L.c_contiguous(L.Layout((3, 0), (7, 9))) == Known(True)
    assert L.c_contiguous(L.Layout((3, 1), (1, 99))) == Known(True)


def test_reshape_keeps_the_buffer_or_copies() -> None:
    b = L.index(L.c_order((2, 3, 4)), (slice(None), slice(None, None, 2))).unwrap()
    assert L.reshape(b, (2, 8)).unwrap().view is False
    assert L.reshape(b, (4, 4)).unwrap().view is False
    assert L.reshape(b, (2, 2, 2, 2)).unwrap() == L.Reshaped(True, L.Layout((2, 2, 2, 2), (12, 8, 2, 1), 0))
    t = L.transpose(L.c_order(("n", "m"))).unwrap()
    assert isinstance(L.reshape(t, (-1,)), Unknown)
    f = sr.Facts().at_least("n", 2).at_least("m", 2)
    assert L.reshape(t, (-1,), facts=f).unwrap().view is False
    assert L.ravel(L.c_order(("n", "m"))).unwrap().view is True


def test_a_layout_needs_a_stride_per_axis() -> None:
    import pytest

    with pytest.raises(ValueError, match="strides"):
        L.Layout((2, 3), (1,))
    with pytest.raises(TypeError, match="basic indexing"):
        L.index(L.c_order((3,)), [0, 1])
    assert L.Layout(("n",), ("-1",), "n - 1") == L.Layout(("n",), (-1,), "n - 1")
    assert L.Layout(("n",), ("-1",), "n - 1").offset == sr.dims.sub(sr.sym("n"), 1)


def test_a_stride_written_as_text_may_be_negative() -> None:
    # As an integer stride may: `"-m-1"` and `"-2"` are strides of reversed axes, not sizes (#164).
    import pytest

    rev = L.index(L.c_order(("n", "m+1")), slice(None, None, -1)).unwrap()
    assert L.text(rev) == "shape (n, m+1), strides (-m-1, 1), offset m*n-m+n-1"
    assert L.Layout(("n", "m+1"), ("-m-1", 1), "n*m+n-m-1") == rev
    assert L.Layout((3,), ("-2",)) == L.Layout((3,), (-2,))
    assert L.Layout((3,), ("-2",)).strides == (-2,)
    for n, m in ((1, 0), (3, 2), (4, 4)):
        base = np.arange(n * (m + 1), dtype=np.int64).reshape(n, m + 1)
        real, at = layout_of(base[::-1], base), {"n": n, "m": m}
        assert real.strides[1] == 1 and (n == 1 or real.strides[0] == sr.forms.evaluate(rev.strides[0], at))
        assert real.offset == sr.substitute(rev.offset, at)
    for bad in ("x y", "*B", "k#1"):
        with pytest.raises(ValueError):
            L.Layout((3,), (bad,))


def test_the_text_of_a_layout_reads_back() -> None:
    # What `text` prints for shape, strides and offset, given back to `Layout`, is the layout (#164).
    import re

    a = L.c_order(("n", "m+1", 3))
    views = [
        a,
        L.index(a, slice(None, None, -1)).unwrap(),
        L.index(a, (slice(None, None, -2), slice(None), slice(None, None, -1))).unwrap(),
        L.transpose(L.index(a, (Ellipsis, slice(None, None, -1))).unwrap()).unwrap(),
        L.f_order(("n", "k"), "-3"),
        L.Layout((4, "n"), ("-2*n", "-1"), "8*n - 1"),
    ]
    for view in views:
        found = re.fullmatch(r"shape (\(.*\)), strides \((.*)\), offset (.*)", L.text(view))
        assert found is not None, L.text(view)
        strides = [s for s in found[2].split(", ") if s.strip(",")]
        assert L.Layout(found[1], [s.rstrip(",") for s in strides], found[3]) == view, L.text(view)


def test_a_view_by_a_slice_whose_bounds_are_sizes() -> None:
    """Issue #93: a start that is a size places the first element; a step that is a size must be positive."""
    a = L.c_order(("n", 4))
    k = sr.dim("k")
    view = L.index(a, slice(k, None))
    assert isinstance(view, Unknown) and isinstance(view.likely, Known)
    assert view.likely.value.offset == sr.dim("4*k") and view.likely.value.strides == (4, 1)
    assert L.index(a, slice(None, k), facts=sr.Facts().at_most("k", "n")) == Known(L.Layout((k, 4), (4, 1), 0))
    assert isinstance(L.index(a, (slice(None), slice(None, None, k))), Unknown)
    stepped = L.index(a, (slice(None), slice(None, None, k)), facts=sr.Facts().at_least("k", 1))
    assert isinstance(stepped, Unknown) and isinstance(stepped.likely, Known)
    assert stepped.likely.value.strides == (4, k)


def layout_of(real: np.ndarray[Any, Any], base: np.ndarray[Any, Any]) -> L.Layout:
    """The layout of a real view of a base, read from its strides and where its first element lies."""
    offset = (real.ctypes.data - base.ctypes.data) // ITEM
    return L.Layout(real.shape, [s // ITEM for s in real.strides], offset)


def test_ravel_copies_where_numpy_copies() -> None:
    """Issue #127: `ravel` views only a C-contiguous array, unlike `reshape(a, -1)`."""
    v = L.index(L.c_order((10,)), slice(None, None, 2)).unwrap()
    assert L.reshape(v, (-1,)).unwrap().view is True
    assert L.ravel(v) == Known(L.Reshaped(False, L.c_order((5,))))
    vector, block = np.arange(10, dtype=np.int64), np.arange(24, dtype=np.int64).reshape(2, 3, 4)
    cases = [
        (vector, vector[::2]),
        (vector, vector[::-1]),
        (vector, vector[None, ::2]),
        (vector, vector[None, :]),
        (vector, np.broadcast_to(vector[:3], (4, 3))),
        (block, block),
        (block, block[:, :1, :]),
        (block, block[:1]),
        (block, block[:, 1:2, ::-1][:, :, :1]),
        (block, block.T),
        (block, block[1]),
        (block, block[..., 1:]),
    ]
    for base, real in cases:
        answer = L.ravel(layout_of(real, base))
        assert isinstance(answer, Known), (real.shape, real.strides, answer)
        assert answer.value.view == np.shares_memory(np.ravel(real), real), (real.shape, real.strides)
        assert answer.value.view == real.flags.c_contiguous
    assert L.ravel(L.Layout((), ())).unwrap() == L.Reshaped(True, L.Layout((1,), (1,)))
    assert L.ravel(L.Layout((3, 0), (7, 9))).unwrap().view is True
    every_other = L.Layout(("n",), (2,))
    answer = L.ravel(every_other)
    assert isinstance(answer, Unknown) and answer.best() == L.Reshaped(False, L.c_order(("n",)))
    assert L.ravel(every_other, facts=sr.Facts().at_least("n", 2)).unwrap().view is False
    # A stride of 0 copies unless the array is empty, when NumPy views it.
    answer = L.ravel(L.Layout(("2*n",), (0,)))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Known) and answer.likely.value.view is False


def test_a_layout_refuses_a_bool_and_an_array_of_no_axes() -> None:
    """Issue #127: NumPy copies for `x[np.array(1)]` and `x[True]`; a bool no longer crashes the layout."""
    import pytest

    real = np.zeros((3, 4))
    for key in (True, False, (0, True), (True, 0)):
        assert not np.shares_memory(real[key], real), key
        with pytest.raises(TypeError, match="basic indexing"):
            L.index(L.c_order((3, 4)), key)
    for key in (np.array(1), np.True_, np.array(True), (np.array(1), slice(None))):
        with pytest.raises(sr.UnsupportedArgument):
            L.index(L.c_order((3, 4)), key)
    # The shape rule reads a bool as a mask of no axes, which adds an axis: NumPy's copy.
    assert sr.index((3, 4), True) == Known((1, 3, 4)) and real[True].shape == (1, 3, 4)
    for key in (1, np.int64(1), np.uint8(1), np.intp(-2)):
        assert L.index(L.c_order((3, 4)), key) == Known(L.Layout((4,), (1,), 4)), key
        assert np.shares_memory(real[key], real)


def test_overlap_with_facts_gives_up_past_max_terms() -> None:
    """Issue #127: a stride that is a product of many names no longer expands into 2**d terms."""
    for rank in (16, 24):
        names = tuple(f"x{i}" for i in range(rank))
        f = sr.Facts()
        for n in names:
            f = f.at_least(n, 2)
        a = L.c_order(names)
        second, first = L.index(a, 1, facts=f).unwrap(), L.index(a, 0, facts=f).unwrap()
        assert L.overlap(second, first, facts=f) == Known(False)
        assert L.in_place(second, first, facts=f) == Known(True)
        tail = L.index(a, slice(1, None), facts=f).unwrap()
        head = L.index(a, slice(None, -1), facts=f).unwrap()
        assert isinstance(L.overlap(tail, head, facts=f), (Known, Unknown))
        assert isinstance(L.in_place(tail, head, facts=f), (Known, Unknown))
    # Under the cap the expansion still proves: the first and the last row are apart once n >= 2.
    rows = L.c_order(("n", "m"))
    f = sr.Facts().at_least("n", 2).at_least("m", 1)
    assert L.overlap(L.index(rows, 0, facts=f).unwrap(), L.index(rows, -1, facts=f).unwrap(), facts=f) == Known(False)


def test_reshape_guesses_strides_apart_by_terms_of_both_signs() -> None:
    """Issue #127: `n` and `m*m*n` differ by a formula with terms of both signs, and NumPy copies."""
    a = L.f_order(("n", "m", "m"))
    two = sr.Facts().at_least("n", 2).at_least("m", 2)
    copy = L.Reshaped(False, L.c_order(("n", "m*m")))
    assert L.reshape(a, ("n", "m*m"), facts=two) == Known(copy)
    answer = L.reshape(a, ("n", "m*m"))
    assert isinstance(answer, Unknown) and answer.best() == copy
    for n in (2, 3):
        for m in (2, 3):
            real = np.asfortranarray(np.zeros((n, m, m)))
            assert not np.shares_memory(real.reshape(n, m * m), real)


def test_reshape_of_a_reversed_run_is_a_view_at_every_size() -> None:
    """Issue #148: `2*n` is 2 times `n`, so larger or equal; where equal, the new axis taken in is 1."""
    rev = L.index(L.c_order(("2*n",)), slice(None, None, -1)).unwrap()
    for target in ((2, "n"), ("n", 2), (2, "n", 1), (1, 2, 1, "n")):
        answer = L.reshape(rev, target)
        assert isinstance(answer, Known) and answer.value.view, (target, answer)
        for n in range(6):
            base = np.arange(2 * n, dtype=np.int64)
            real = base[::-1].reshape([n if d == "n" else d for d in target])
            assert np.shares_memory(real, base) or real.size == 0, (target, n)
            assert not lies_as(real, answer.value.layout, base, {"n": n}), (target, n)
    # Where the old side grows too, the group depends on the size: a view at n = 1 and a copy above.
    rows = L.index(L.c_order(("2*n", 3)), slice(None, None, -1)).unwrap()
    answer = L.reshape(rows, (2, "3*n"))
    assert isinstance(answer, Unknown) and answer.reason == "reshape depends on which of 2 and 2*n is larger"
    base = np.arange(6, dtype=np.int64)
    assert np.shares_memory(base.reshape(2, 3)[::-1].reshape(2, 3), base)
    base = np.arange(12, dtype=np.int64)
    assert not np.shares_memory(base.reshape(4, 3)[::-1].reshape(2, 6), base)


def test_reshape_merging_a_reversed_array_is_a_view_at_every_size() -> None:
    """Issue #166: `4*m` is 2 times `2*m`, never 1 time, so the old axes are merged; at `m = 0` the array is empty."""
    rev = L.index(L.c_order((2, "2*m")), (slice(None, None, -1), slice(None, None, -1))).unwrap()
    for target in (("4*m",), ("4*m", 1), (1, "4*m"), (4, "m"), (2, "2*m")):
        answer = L.reshape(rev, target)
        assert isinstance(answer, Known) and answer.value.view, (target, answer)
        for m in range(6):
            base = np.arange(4 * m, dtype=np.int64)
            real = base.reshape(2, 2 * m)[::-1, ::-1].reshape([value(sr.dim(d), {"m": m}) for d in target])
            assert np.shares_memory(real, base) or real.size == 0, (target, m)
            assert not lies_as(real, answer.value.layout, base, {"m": m}), (target, m)
    assert L.reshape(rev, ("4*m",), facts=sr.Facts().at_least("m", 1)) == L.reshape(rev, ("4*m",))
    # An F-ordered array merged is a copy, unless it is empty.
    answer = L.reshape(L.f_order((3, "2*n")), (-1,))
    assert isinstance(answer, Unknown)
    assert answer.reason == "reshape copies unless the array has no elements: 2*n must not be 0"


def test_the_likely_start_of_a_slice_is_clamped_to_the_axis() -> None:
    """Issue #166: `x[-n::-1]` starts at 0, not at `-n`."""
    for step in (-1, 1, -2):
        answer = L.index(L.c_order(("n",)), slice(sr.dim("-n"), None, step))
        layout = answer.best()
        assert layout is not None and layout.offset == 0, (step, answer)
        for n in range(1, 8):
            x = np.arange(n, dtype=np.int64)
            assert (x[-n::step].ctypes.data - x.ctypes.data) // ITEM == 0
    answer = L.index(L.c_order(("n",)), slice(sr.dim("k - n"), None, -1))
    assert isinstance(answer, Unknown) and answer.best() is not None and answer.best().offset == sr.dim("k")
    for n in range(2, 8):
        x = np.arange(n, dtype=np.int64)
        assert (x[1 - n::-1].ctypes.data - x.ctypes.data) // ITEM == 1
    # Issue #190 / #461: a backward named start past a short axis for every non-0/1 name clamps to the last element.
    for start in (sr.dim("m"), sr.dim("2*m - 2")):
        answer = L.index(L.c_order((3,)), slice(start, None, -1))
        layout = answer.best()
        assert isinstance(answer, Unknown) and layout is not None, answer
        assert layout.offset == 2 and layout.shape == (3,), answer
    for m in range(5, 12):
        x = np.arange(3, dtype=np.int64)
        for start in (m, 2 * m - 2):
            assert (x[start::-1].ctypes.data - x.ctypes.data) // ITEM == 2 and x[start::-1].shape == (3,)


def test_contiguity_that_holds_at_one_small_size_is_likely_false() -> None:
    """Issue #148: a stride that is the running product only where a name is 0 or 1 is likely not contiguous."""
    v = L.index(L.c_order((3, "k+3")), (slice(None), slice(None, 3))).unwrap()
    assert L.c_contiguous(v) == Unknown("the stride k+3 must be 3 or the size 3 must be 1", Known(False))
    assert L.c_contiguous(v, facts=sr.Facts().at_least("k", 1)) == Known(False)
    assert not np.arange(3 * 5).reshape(3, 5)[:, :3].flags.c_contiguous
    assert np.arange(3 * 3).reshape(3, 3)[:, :3].flags.c_contiguous
    assert L.ravel(v).likely == Known(L.Reshaped(False, L.c_order((9,))))
    k = L.Layout((2,), ("k",))
    assert L.f_contiguous(k) == Unknown("the stride k must be 1 or the size 2 must be 1", Known(False))
    assert L.c_contiguous(L.Layout((2,), ("-k",))) == Known(False)
    assert not np.arange(6)[::3].flags.f_contiguous and np.arange(6)[:2].flags.f_contiguous


# Cases for copy / contiguity / index / squeeze (#184).


def test_layout_cases_for_copy_and_contiguity() -> None:
    t = L.transpose(L.c_order(("n", "m"))).unwrap()

    cc = L.c_contiguous(t)
    assert isinstance(cc, Unknown) and cc.cases is not None
    rv = L.ravel(t)
    assert isinstance(rv, Unknown) and rv.cases is not None
    rs = L.reshape(t, (-1,))
    assert isinstance(rs, Unknown) and rs.cases is not None

    for n in range(5):
        for m in range(5):
            sizes = {"n": n, "m": m}
            base = np.arange(n * m, dtype=np.int64)
            arr = base.reshape(n, m).T
            assert cc.cases.at(sizes) == Known(bool(arr.flags.c_contiguous)), sizes
            raveled = arr.ravel()
            r_view = raveled.size == 0 or np.shares_memory(raveled, base)
            assert rv.cases.valid.holds(sizes) == r_view, sizes
            if r_view:
                got = rv.cases.at(sizes)
                assert isinstance(got, Known) and got.value.view is True
                assert not lies_as(raveled, got.value.layout, base, sizes)
            else:
                got = rv.cases.at(sizes)
                assert isinstance(got, Refused) and got.refusal.kind == "reshape-copies"

            reshaped = arr.reshape(-1)
            s_view = reshaped.size == 0 or np.shares_memory(reshaped, base)
            assert rs.cases.valid.holds(sizes) == s_view, sizes
            if s_view:
                got = rs.cases.at(sizes)
                assert isinstance(got, Known) and got.value.view is True
                assert not lies_as(reshaped, got.value.layout, base, sizes)
            else:
                got = rs.cases.at(sizes)
                assert isinstance(got, Refused) and got.refusal.kind == "reshape-copies"

    # Product-order split (`_compare` in `_split`): non-contiguous (2, 3) reshaped to (n, m) with n*m == 6.
    strided = L.Layout((2, 3), (6, 1), 0)
    ans = L.reshape(strided, ("n", "m"))
    assert isinstance(ans, Unknown) and ans.cases is not None
    for n in range(7):
        for m in range(7):
            sizes = {"n": n, "m": m}
            got = ans.cases.at(sizes)
            if n * m != 6:
                assert isinstance(got, Refused) and got.refusal.kind != "reshape-copies"
            elif n == 2 and m == 3:
                assert isinstance(got, Known) and got.value.view is True and got.value.layout.strides == (6, 1)
            else:
                assert isinstance(got, Refused) and got.refusal.kind == "reshape-copies"

    # Stride-equality split: (n, 3) with stride (k, 1) flattened to (-1,) is a view iff n <= 1 or k == 3.
    k_strided = L.Layout(("n", 3), ("k", 1), 0)
    k_ans = L.reshape(k_strided, (-1,))
    assert isinstance(k_ans, Unknown) and k_ans.cases is not None
    for n in range(4):
        for k in range(5):
            assert k_ans.cases.valid.holds({"n": n, "k": k}) == (n <= 1 or k == 3)

    # Slice offset cases in layout.index.
    idx = L.index(L.c_order(("n", 4)), slice(-2, None))
    assert isinstance(idx, Unknown) and idx.cases is not None
    for n in range(6):
        base = np.arange(n * 4, dtype=np.int64)
        real = base.reshape(n, 4)[-2:]
        got = idx.cases.at({"n": n})
        assert isinstance(got, Known)
        assert not lies_as(real, got.value, base, {"n": n})


def z3_checks(monkeypatch: pytest.MonkeyPatch, call: Callable[[], Any]) -> tuple[int, Any]:
    """How many checks a call makes of Z3 when nothing was asked before, and what it returns."""
    _forget()
    made: list[str] = []
    check = _smt._check
    with monkeypatch.context() as patched:
        patched.setattr(_smt, "_check", lambda *args: made.append(check(*args)) or made[-1])
        out = call()
    return len(made), out


def test_facts_do_not_make_a_reshape_write_its_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #322: a fact about another name made this call take 30 s."""
    before = L.f_order(("w",) * 4)
    plain, _ = z3_checks(monkeypatch, lambda: L.reshape(before, ("n",) * 4))
    checks, answer = z3_checks(
        monkeypatch, lambda: L.reshape(before, ("n",) * 4, facts=sr.Facts().at_least("other", 1))
    )
    assert isinstance(answer, Unknown) and callable(answer._cases) and checks <= plain + 5
    checks, cases = z3_checks(monkeypatch, lambda: answer.cases)
    # An open question makes six checks, one for each pass of the solver.
    assert checks < 1000 and len(cases.expanded()) <= 5
    # The work of one check is held too: the full limit made this read take 30 s.
    limits, again = _condition_limits(
        monkeypatch, lambda: L.reshape(before, ("n",) * 4, facts=sr.Facts().at_least("other", 1)).cases
    )
    assert again == cases and limits and max(limits) <= 2_000
    for w in range(4):
        for n in range(4):
            arr = np.zeros((w,) * 4, order="F")
            view = w == n and (w <= 1 or np.shares_memory(arr, arr.reshape((n,) * 4)))
            assert cases.valid.holds({"w": w, "n": n, "other": 1}) == view


def test_layout_cases_are_narrowed_by_the_facts_of_the_call() -> None:
    """Issue #322: the cases are written when they are read, under the facts the call was given and no others."""
    t = L.transpose(L.c_order(("n", "m"))).unwrap()
    two, one = sr.Facts().at_least("n", 2), sr.Facts().at_least("n", 1).at_most("n", 1)

    def ask() -> Unknown[Any]:
        answer = L.reshape(t, (-1,), facts=two)
        assert isinstance(answer, Unknown) and callable(answer._cases)
        return answer

    want = ask().cases
    assert want is not None and str(want.valid) == "m <= 1"
    assert _given(one, lambda: ask().cases) == want
    answer = ask()
    assert answer.cases is answer.cases
    for made in (pickle.loads(pickle.dumps(ask())), copy.deepcopy(ask()), copy.copy(ask())):
        assert made == answer and made.cases == want
    read: list[Any] = []
    shared = ask()
    threads = [threading.Thread(target=lambda: read.append(shared.cases)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert read == [want] * 4
    # Facts that leave one case do not change the answer, only its cases.
    settled = L.reshape(L.f_order((4, "a+1", "a")), ("4*a+4", "a"), facts=sr.Facts().at_least("a", 1))
    assert isinstance(settled, Unknown) and settled.cases is not None
    assert [(str(c.when), type(c.then)) for c in settled.cases.expanded()] == [("True", Refused)]


@pytest.mark.parametrize("facts", [None, sr.Facts().at_least("n", 1)])
def test_layout_cases_that_ran_out(monkeypatch: pytest.MonkeyPatch, facts: sr.Facts | None) -> None:
    """Issue #323: an answer without cases keeps why, also when it is pickled or asked for again."""
    names = tuple("abcdef")
    checks, answer = z3_checks(
        monkeypatch, lambda: L.reshape(L.f_order(names), (-1, 2), facts=facts)
    )
    assert isinstance(answer, Unknown) and "must divide by 2" in answer.reason
    checks, cases = z3_checks(monkeypatch, lambda: answer.cases)
    assert cases is None and answer._cases == "too many layout cases" and checks < 700
    again = pickle.loads(pickle.dumps(answer))
    assert again == answer and again.cases is None and again._cases == answer._cases
    squeezed = L.squeeze(L.c_order(tuple("abcdefghi")), facts=facts)
    assert isinstance(squeezed, Unknown) and squeezed.cases is None and squeezed._cases == "too many layout cases"
    indexed = L.index(L.c_order(tuple("abcdefghi")), (slice(1, None),) * 9, facts=facts)
    assert isinstance(indexed, Unknown) and indexed.cases is None and indexed._cases == "too many layout cases"


@RUNS
@given(shapes(min_rank=1, max_rank=3), st.lists(shuffles, max_size=2), reshapes)
def test_layout_reshape_ravel_and_contiguity_cases_match_numpy(
    base: tuple[str, ...], ops: list[tuple[Any, ...]], kind: str
) -> None:
    lay: L.Layout | None = L.c_order(seen(base))
    applied: list[tuple[Any, ...]] = []
    for op in ops:
        assert lay is not None
        step_ans = rule_step(lay, op, None)
        if not isinstance(step_ans, Known):
            break
        lay = step_ans.value
        applied.append(op)
    assert lay is not None
    cc = L.c_contiguous(lay)
    fc = L.f_contiguous(lay)
    rv = L.ravel(lay)
    target = rule_target(lay.shape, kind)
    rs = None if target is None else L.reshape(lay, target)

    for sizes in assignments(base):
        real_base = at(base, sizes)
        if real_base is None:
            continue
        owner = np.arange(int(np.prod(real_base)), dtype=np.int64)
        arr: Any = owner.reshape(real_base)
        for op in applied:
            arr = real_step(arr, op)

        for ans, flag in ((cc, "C_CONTIGUOUS"), (fc, "F_CONTIGUOUS")):
            if isinstance(ans, Unknown) and ans.cases is not None:
                assert ans.cases.at(sizes) == Known(bool(arr.flags[flag])), (base, applied, sizes, ans)

        if isinstance(rv, Unknown) and rv.cases is not None:
            raveled = arr.ravel()
            r_view = raveled.size == 0 or np.shares_memory(raveled, owner)
            assert rv.cases.valid.holds(sizes) == r_view, (base, applied, sizes, rv.cases.valid)
            got = rv.cases.at(sizes)
            if r_view:
                assert isinstance(got, Known) and got.value.view is True
                assert not lies_as(raveled, got.value.layout, owner, sizes)
            else:
                assert isinstance(got, Refused) and got.refusal.kind == "reshape-copies"

        if isinstance(rs, Unknown) and rs.cases is not None:
            try:
                reshaped = arr.reshape(real_target(arr.shape, kind))
            except Exception as err:  # noqa: BLE001
                got = rs.cases.at(sizes)
                assert isinstance(got, Refused) and isinstance(err, EXCEPTIONS[got.refusal.raises])
            else:
                s_view = reshaped.size == 0 or np.shares_memory(reshaped, owner)
                assert rs.cases.valid.holds(sizes) == s_view, (base, applied, kind, sizes, rs.cases.valid)
                got = rs.cases.at(sizes)
                if s_view:
                    assert isinstance(got, Known) and got.value.view is True
                    assert not lies_as(reshaped, got.value.layout, owner, sizes)
                else:
                    assert isinstance(got, Refused) and got.refusal.kind == "reshape-copies"


@RUNS
@given(shapes(min_rank=1, max_rank=3), keys)
def test_layout_index_cases_match_numpy(base: tuple[str, ...], key: Any) -> None:
    lay = L.c_order(seen(base))
    ans = L.index(lay, key)
    if not isinstance(ans, Unknown) or ans.cases is None:
        return
    for sizes in assignments(base):
        real_base = at(base, sizes)
        if real_base is None:
            continue
        owner = np.arange(int(np.prod(real_base)), dtype=np.int64)
        arr = owner.reshape(real_base)
        try:
            real = arr[key]
        except Exception as err:  # noqa: BLE001
            got = ans.cases.at(sizes)
            assert isinstance(got, Refused) and isinstance(err, EXCEPTIONS[got.refusal.raises])
            continue
        got = ans.cases.at(sizes)
        assert isinstance(got, Known), (base, key, sizes, got)
        if isinstance(real, np.generic):
            assert got.value.shape == () and value(got.value.offset, sizes) in (None, int(real))
        else:
            assert not lies_as(real, got.value, owner, sizes)


def test_contiguous_and_ravel_likely_match_single_case_331() -> None:
    # Conflicting strides that no value fits (issue #331, item 7).
    for strides in (("m", "m", 1), ("m", "m - 1", 1), ("m", "m + 1", 1)):
        strided = L.Layout((2, 2, 2), strides)
        contig = L.c_contiguous(strided)
        assert isinstance(contig, Unknown)
        assert [c.then for c in contig.cases.expanded()] == [Known(False)]  # type: ignore[union-attr]
        assert contig.likely == Known(False)
        raveled = L.ravel(strided)
        assert isinstance(raveled, Unknown)
        assert isinstance(raveled.likely, Known) and raveled.likely.value.view is False


def test_layout_index_cases_bounded_324() -> None:
    # Issue #324: 20 distinct sliced axes exceed the 256-case limit immediately instead of expanding 3**20 cases.
    shape_20 = tuple(f"x{i}" for i in range(20))
    key_20 = (slice(-5, -1),) * 20
    for known in (None, sr.Facts().at_least("x0", 1)):
        ans = L.index(L.c_order(shape_20), key_20, facts=known)
        assert isinstance(ans, Unknown)
        assert ans.cases is None

    # Six equal axes have 3**6 choices but only 3 cases, which layout.index still returns.
    ans_6 = L.index(L.c_order(("n",) * 6), (slice(-5, -1),) * 6)
    assert isinstance(ans_6, Unknown) and ans_6.cases is not None
    expanded = ans_6.cases.expanded()
    assert len(expanded) == 3
    assert [str(c.when) for c in expanded] == ["n >= 5", "n >= 1 and n <= 4", "n == 0"]
    assert [L.text(c.then.value) for c in expanded] == [
        "shape (4, 4, 4, 4, 4, 4), strides (n*n*n*n*n, n*n*n*n, n*n*n, n*n, n, 1), "
        "offset n*n*n*n*n*n-4*n*n*n*n*n-4*n*n*n*n-4*n*n*n-4*n*n-4*n-5",
        "shape (n-1, n-1, n-1, n-1, n-1, n-1), strides (n*n*n*n*n, n*n*n*n, n*n*n, n*n, n, 1), offset 0",
        "shape (0, 0, 0, 0, 0, 0), strides (0, 0, 0, 0, 0, 1), offset 0",
    ]


def test_large_computed_shapes_in_layout_and_public_gate() -> None:
    """Internally computed shapes >= 2**63 work through layout rules, while public constructors stay gated."""
    big = 2**63
    reshaped = L.reshape(L.c_order((2**62, 2)), (-1,)).unwrap()
    assert reshaped.view is True and reshaped.layout.shape == (big,) and reshaped.layout.strides == (1,)

    raveled = L.ravel(L.c_order((2**62, 2))).unwrap()
    assert raveled.view is True and raveled.layout.shape == (big,) and raveled.layout.strides == (1,)

    transposed = L.transpose(L.c_order((2, 2**62))).unwrap()
    copied = L.reshape(transposed, (-1,)).unwrap()
    assert copied.view is False and copied.layout.shape == (big,) and copied.layout.strides == (1,)
    assert L.ravel(transposed).unwrap() == copied

    # Follow-up layout calls on an internally computed layout with axis >= 2**63 work without gate failures.
    lay = reshaped.layout
    assert L.reshape(lay, (-1,)).unwrap().layout.shape == (big,)
    assert L.ravel(lay).unwrap().layout.shape == (big,)
    assert L.transpose(lay).unwrap().shape == (big,)
    assert L.squeeze(lay).unwrap().shape == (big,)
    assert L.index(lay, slice(None)).unwrap().shape == (big,)
    assert L.reshape(lay, (2**62, 2)).unwrap().layout.shape == (2**62, 2)
    in_place = L.in_place(lay, lay)
    assert isinstance(in_place, Refused) and in_place.refusal.kind == "argument-overflow"

    # Lazy .cases on wide layouts (reshape, ravel, squeeze, index) and _substitute pinning to 2**63 also work.
    n = sr.dim("n")
    wide_sym = L.Layout._from_parts((big, n), (n, 1), 0)
    wide_t = L.transpose(wide_sym).unwrap()
    assert (rs_cases := L.reshape(wide_t, (-1,)).cases) is not None and rs_cases.valid.holds({"n": 0})
    assert (rv_cases := L.ravel(wide_t).cases) is not None and rv_cases.valid.holds({"n": 1})
    assert L.squeeze(wide_sym).cases is not None
    assert L.index(wide_sym, (slice(None), slice(-1, None))).cases is not None
    assert L.c_order(("n",))._substitute({"n": big}) == L.Layout._from_parts((big,), (1,), 0)

    # Caller-supplied public constructors and literal target shapes >= 2**63 remain strictly gated.
    for call in (
        lambda: L.Layout((big,), (1,)),
        lambda: L.c_order((big,)),
        lambda: L.f_order((big,)),
        lambda: L.reshape(L.c_order((2**62, 2)), (big,)),
    ):
        with pytest.raises(sr.UnsupportedArgument):
            call()


def test_invalid_offset_names_offset_not_stride() -> None:
    """`Layout`, `c_order`, and `f_order` blame `offset` rather than `stride` for an invalid offset."""
    for bad in (object(), 1.5, True):
        with pytest.raises(sr.UnsupportedArgument, match=r"Layout: offset must be") as info:
            L.Layout((2, 3), (3, 1), offset=bad)  # type: ignore[arg-type]
        assert info.value.argument == "offset"
        assert info.value.rule == "Layout"
    for name, fn in (("layout.c_order", L.c_order), ("layout.f_order", L.f_order)):
        with pytest.raises(sr.UnsupportedArgument, match=rf"{name}: offset must be") as info:
            fn((2, 3), offset=1.5)  # type: ignore[arg-type]
        assert info.value.argument == "offset"
        assert info.value.rule == name
    with pytest.raises(sr.UnsupportedArgument, match=r"Layout: stride must be") as info:
        L.Layout((2, 3), (1.5, 1))  # type: ignore[arg-type]
    assert info.value.argument == "stride"


def test_layout_squeeze_cases_report_failing_axis() -> None:
    """`_layout_squeeze_cases` keeps a refusal per axis so each case reports the matching axis and message."""
    lay = L.c_order(("m", "n"))
    for axis in ((0, 1), (-2, -1)):
        ans = L.squeeze(lay, axis=axis)
        assert isinstance(ans, Unknown) and ans.cases is not None
        for sizes in ({"m": 1, "n": 3}, {"m": 3, "n": 1}, {"m": 3, "n": 3}):
            got = ans.cases.at(sizes)
            expected = sr.squeeze(("m", "n"), axis=axis).cases.at(sizes)  # type: ignore[union-attr]
            assert got == expected, (axis, sizes, got, expected)
        both_one = ans.cases.at({"m": 1, "n": 1})
        assert isinstance(both_one, Known) and both_one.value == L.Layout((), (), 0)
    assert ans.cases.at({"m": 1, "n": 3}) == sr.Refused(
        sr.Refusal("squeeze-size", "squeeze: axis 1 of (m, n) has size n, not 1", axis=1)
    )



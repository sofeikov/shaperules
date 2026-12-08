"""Layouts held against NumPy: a chain of views of one buffer, for every assignment.

The base is `np.arange(size).reshape(shape)`, a C-order view of one buffer
that owns its memory. A chain of view-making calls is asked of the layout
rules and made on the real array. Where a rule says `Known(layout)`, the
real array is a view of that buffer whose first element and strides are
the ones claimed, wherever they mean something: the first element of an
array with an element, the stride of an axis longer than 1.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, Known, Refused, Unknown
from shaperules import layout as L

from .oracle import EXCEPTIONS, LARGE, assignments, at, seen, shapes
from .test_facts import facts
from .test_shape_rules import RUNS, keys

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
        if f.holds(sizes):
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
    assert L.Layout(("n",), ("-1",) if False else (-1,), "n - 1").offset == sr.dims.sub(sr.sym("n"), 1)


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

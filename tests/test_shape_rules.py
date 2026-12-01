"""Every shape rule, held against NumPy for every assignment of small sizes."""
from __future__ import annotations

import os

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr

from .oracle import check, concrete_shapes, empty, seen, shapes

# SHAPERULES_EXAMPLES=20000 makes a long run; the default keeps the suite to seconds.
RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "400")), deadline=None)
axes = st.integers(-5, 5)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3))
def test_broadcast(operands: list[tuple[str, ...]]) -> None:
    answer = sr.broadcast(*[seen(s) for s in operands])
    check(answer, operands, lambda real: np.broadcast_shapes(*real))


@RUNS
@given(st.lists(concrete_shapes(max_rank=3), min_size=0, max_size=4))
def test_broadcast_of_known_sizes(operands: list[tuple[int, ...]]) -> None:
    check(sr.broadcast(*operands), operands, lambda real: np.broadcast_shapes(*real))


@RUNS
@given(shapes(max_rank=4), shapes(max_rank=4))
def test_matmul(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    answer = sr.matmul(seen(a), seen(b))
    check(answer, [a, b], lambda real: np.matmul(empty(real[0]), empty(real[1])))


@RUNS
@given(concrete_shapes(max_rank=4), concrete_shapes(max_rank=4))
def test_matmul_of_known_sizes(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    check(sr.matmul(a, b), [a, b], lambda real: np.matmul(empty(real[0]), empty(real[1])))


axis_arguments = st.one_of(st.none(), axes, st.lists(axes, max_size=3).map(tuple))


@RUNS
@given(shapes(), axis_arguments, st.booleans())
def test_reduce(shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    answer = sr.reduce(seen(shape), axis, keepdims)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: np.sum(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


@RUNS
@given(shapes(), axis_arguments, st.booleans())
def test_reduce_that_needs_elements(shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    answer = sr.reduce(seen(shape), axis, keepdims, needs_elements=True)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: np.max(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


@RUNS
@given(shapes(), axis_arguments, st.booleans())
def test_reduce_that_refuses_an_axis_for_a_scalar(shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    answer = sr.reduce(seen(shape), axis, keepdims, scalar_axis=False)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: np.mean(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


def _check_named_reduction(name: str, shape: tuple[str | int, ...], axis: object, keepdims: bool) -> None:
    """Hold `reduce_shape` against the NumPy function of that name.

    The answer is for any element type, so it is held against a float
    array and an integer one: the nan* reductions take another path for
    an array that cannot hold a NaN.
    """
    answer = sr.reduce_shape(name, seen(shape), axis, keepdims)  # type: ignore[arg-type]
    function = getattr(np, name)
    if name in ("nanmean", "nanstd", "nanvar") and shape == () and axis in (0, -1):
        # The one case with no answer for known sizes: the element type
        # decides. NumPy takes the axis for floats and refuses it for integers.
        assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known(())
        assert np.shape(function(np.zeros((), np.float64), axis=axis, keepdims=keepdims)) == ()
        with pytest.raises(np.exceptions.AxisError):
            function(np.zeros((), np.int8), axis=axis, keepdims=keepdims)
        return
    if name == "median" and isinstance(axis, tuple) and len(axis) != 1 and isinstance(answer, sr.Unknown):
        # NumPy 2.1 to 2.4 raise for a median over several axes or none
        # when an axis that stays is empty, and 2.5 returns the empty
        # result: no answer holds for every version. The likely reading
        # is the newer one, which is what `mean` gives on any version.
        check(answer.likely, [shape], lambda real: np.mean(np.zeros(real[0]), axis=axis, keepdims=keepdims))
        return
    for dtype in (np.float64, np.int8):
        check(
            answer, [shape],
            lambda real, dtype=dtype: function(np.zeros(real[0], dtype), axis=axis, keepdims=keepdims),  # type: ignore[misc]
        )


@RUNS
@given(st.sampled_from(sr.reduce_shape_names()), shapes(), axis_arguments, st.booleans())
def test_reduce_shape_by_name(name: str, shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    # Each reduction by its own NumPy function: which of them refuse an
    # empty axis, `axis=0` for a scalar, several axes, an empty result.
    _check_named_reduction(name, shape, axis, keepdims)


@RUNS
@given(st.sampled_from(sr.reduce_shape_names()), concrete_shapes(), axis_arguments, st.booleans())
def test_reduce_shape_by_name_of_known_sizes(
    name: str, shape: tuple[int, ...], axis: object, keepdims: bool
) -> None:
    _check_named_reduction(name, shape, axis, keepdims)


def test_reduce_shape_of_a_name_not_covered() -> None:
    assert isinstance(sr.reduce_shape("nanargmax", (3,)), sr.Unknown)
    assert "sum" in sr.reduce_shape_names() and "nanargmax" not in sr.reduce_shape_names()


def test_refusal_names_the_axis_at_fault() -> None:
    out_of_range = sr.reduce((2, 3), axis=(0, -5))
    assert out_of_range.refusal.kind == "axis-out-of-range" and out_of_range.refusal.axis == -5
    repeated = sr.reduce((2, 3), axis=(1, -1))
    assert repeated.refusal.kind == "axis-repeated" and repeated.refusal.axis == -1
    not_one = sr.squeeze((2, 3), axis=-1)
    assert not_one.refusal.kind == "squeeze-size" and not_one.refusal.axis == 1
    assert sr.broadcast((2,), (3,)).refusal.axis is None


@RUNS
@given(shapes(), st.one_of(st.none(), axes), st.booleans())
def test_arg_reduce(shape: tuple[str, ...], axis: int | None, keepdims: bool) -> None:
    answer = sr.arg_reduce(seen(shape), axis, keepdims)
    check(answer, [shape], lambda real: np.argmax(empty(real[0]), axis=axis, keepdims=keepdims))


@RUNS
@given(shapes(), st.one_of(st.none(), axes))
def test_cumulative(shape: tuple[str, ...], axis: int | None) -> None:
    answer = sr.cumulative(seen(shape), axis)
    check(answer, [shape], lambda real: np.cumsum(empty(real[0]), axis=axis))


@RUNS
@given(shapes(), st.one_of(st.none(), st.lists(axes, max_size=5).map(tuple), st.permutations(range(4)).map(tuple)))
def test_transpose(shape: tuple[str, ...], order: tuple[int, ...] | None) -> None:
    answer = sr.transpose(seen(shape), order)
    check(answer, [shape], lambda real: np.transpose(empty(real[0]), order))


@RUNS
@given(shapes(), axes, axes)
def test_swapaxes(shape: tuple[str, ...], first: int, second: int) -> None:
    answer = sr.swapaxes(seen(shape), first, second)
    check(answer, [shape], lambda real: np.swapaxes(empty(real[0]), first, second))


axis_lists = st.one_of(axes, st.lists(axes, max_size=3).map(tuple))


@RUNS
@given(shapes(), axis_lists, axis_lists)
def test_moveaxis(shape: tuple[str, ...], source: object, destination: object) -> None:
    answer = sr.moveaxis(seen(shape), source, destination)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: np.moveaxis(empty(real[0]), source, destination))  # type: ignore[arg-type]


@RUNS
@given(shapes(), axis_arguments)
def test_squeeze(shape: tuple[str, ...], axis: object) -> None:
    answer = sr.squeeze(seen(shape), axis)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: np.squeeze(empty(real[0]), axis=axis))  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), axis_lists)
def test_expand_dims(shape: tuple[str, ...], axis: object) -> None:
    answer = sr.expand_dims(seen(shape), axis)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: np.expand_dims(empty(real[0]), axis))  # type: ignore[arg-type]


@st.composite
def reshape_targets(draw: st.DrawFn) -> tuple[str | int, ...]:
    target = list(draw(shapes(max_rank=3)))
    holes = draw(st.sampled_from([0, 0, 1, 1, 1, 2]))
    for _ in range(holes):
        target.insert(draw(st.integers(0, len(target))), -1)
    return tuple(target)


@RUNS
@given(shapes(max_rank=3), reshape_targets())
def test_reshape(shape: tuple[str, ...], target: tuple[str | int, ...]) -> None:
    asked = [-1 if d == -1 else seen([d])[0] for d in target]
    answer = sr.reshape(seen(shape), asked)
    named = [d for d in target if d != -1]

    def numpy_call(real: list[tuple[int, ...]]) -> object:
        rest = iter(real[1])
        return np.reshape(empty(real[0]), tuple(-1 if d == -1 else next(rest) for d in target))

    check(answer, [shape, tuple(named)], numpy_call)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3), st.one_of(st.none(), st.integers(-4, 4)))
def test_concatenate(operands: list[tuple[str, ...]], axis: int | None) -> None:
    answer = sr.concatenate([seen(s) for s in operands], axis)
    check(answer, operands, lambda real: np.concatenate([empty(s) for s in real], axis=axis))


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3), st.integers(-4, 4))
def test_stack(operands: list[tuple[str, ...]], axis: int) -> None:
    answer = sr.stack([seen(s) for s in operands], axis)
    check(answer, operands, lambda real: np.stack([empty(s) for s in real], axis=axis))


bounds = st.one_of(st.none(), st.integers(-6, 6))
steps = st.one_of(st.none(), st.integers(-3, 3).filter(lambda s: s != 0))
items = st.one_of(
    st.integers(-5, 5),
    st.builds(slice, bounds, bounds, steps),
    st.none(),
    st.just(Ellipsis),
)
keys = st.one_of(items, st.lists(items, max_size=5).map(tuple))


@RUNS
@given(shapes(), keys)
def test_index(shape: tuple[str, ...], key: object) -> None:
    answer = sr.index(seen(shape), key)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: empty(real[0])[key], likely=False)  # type: ignore[index]


@RUNS
@given(concrete_shapes(), keys)
def test_index_of_known_sizes(shape: tuple[int, ...], key: object) -> None:
    check(sr.index(shape, key), [shape], lambda real: empty(real[0])[key])  # type: ignore[arg-type, index]

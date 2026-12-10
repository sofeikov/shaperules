"""Arguments NumPy refuses or reads another way: the rules answer each as NumPy does (#125).

Each case calls a rule and the NumPy function it models on the same arguments, and holds the rule's answer to
NumPy's: the shape NumPy gives, or a refusal of the class NumPy raises. An argument of a kind no rule reads raises
`TypeError` from the rule, as from NumPy. NumPy only: these are cheap calls on tiny arrays.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import dims

NEWEST = tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 5)


def z(*shape: int) -> np.ndarray[Any, Any]:
    return np.zeros(shape)


# (rule, NumPy, whether NumPy before 2.5 answers otherwise)
CASES: dict[str, tuple[Callable[[], object], Callable[[], object], bool]] = {
    # Several axes as a list or an array.
    "sum, a list of axes": (lambda: sr.reduce_shape("sum", (2, 3), [0]), lambda: np.sum(z(2, 3), axis=[0]), False),
    "max, an array of axes": (
        lambda: sr.reduce_shape("max", (2, 3), np.array([0])), lambda: np.max(z(2, 3), axis=np.array([0])), False,
    ),
    "mean, a list of axes": (lambda: sr.reduce_shape("mean", (2, 3), [0]), lambda: np.mean(z(2, 3), axis=[0]), False),
    "median, a list of axes": (
        lambda: sr.reduce_shape("median", (2, 3), [0]), lambda: np.median(z(2, 3), axis=[0]), False,
    ),
    "quantile, an array of axes": (
        lambda: sr.reduce_shape("quantile", (2, 3), np.array([0, 1])),
        lambda: np.quantile(z(2, 3), 0.5, axis=np.array([0, 1])), False,
    ),
    "reduce, a list of axes": (lambda: sr.reduce((2, 3), [0]), lambda: np.sum(z(2, 3), axis=[0]), False),
    "reduce, a 0-d array": (lambda: sr.reduce((2, 3), np.array(0)), lambda: np.sum(z(2, 3), axis=np.array(0)), False),
    "squeeze, a list of axes": (lambda: sr.squeeze((1, 3), [0]), lambda: np.squeeze(z(1, 3), [0]), False),
    "expand_dims, a list of axes": (
        lambda: sr.expand_dims((2, 3), [0, 1]), lambda: np.expand_dims(z(2, 3), [0, 1]), False,
    ),
    "expand_dims, an array of axes": (
        lambda: sr.expand_dims((2, 3), np.array([0, 1])), lambda: np.expand_dims(z(2, 3), np.array([0, 1])), False,
    ),
    "moveaxis, a list of axes": (
        lambda: sr.moveaxis((2, 3), [0], [1]), lambda: np.moveaxis(z(2, 3), [0], [1]), False,
    ),
    "moveaxis, an array of axes": (
        lambda: sr.moveaxis((2, 3), np.array([0]), [1]), lambda: np.moveaxis(z(2, 3), np.array([0]), [1]), False,
    ),
    "transpose, an array of axes": (
        lambda: sr.transpose((2, 3), np.array([1, 0])), lambda: np.transpose(z(2, 3), np.array([1, 0])), False,
    ),
    "transpose, one axis": (lambda: sr.transpose((3,), 0), lambda: np.transpose(z(3), 0), False),
    # Lists and tuples written in an index key.
    "index, a list out of bounds": (lambda: sr.index((2,), [5]), lambda: z(2)[[5]], False),
    "index, a list in a tuple": (lambda: sr.index((2,), ([5],)), lambda: z(2)[([5],)], False),
    "index, a tuple in a tuple": (lambda: sr.index((3,), ((0, 1),)), lambda: z(3)[((0, 1),)], False),
    "index, a list past the end": (lambda: sr.index((1,), [0, 1]), lambda: z(1)[[0, 1]], False),
    "index, a list on an empty result": (lambda: sr.index((1, 0), [0, 1]), lambda: z(1, 0)[[0, 1]], True),
    "index, a list on an axis of size 0": (lambda: sr.index((0, 0), [0, 1]), lambda: z(0, 0)[[0, 1]], True),
    # NumPy integers, 0-d and 1-d arrays and a bare int as shapes and counts.
    "broadcast_to, a NumPy int": (
        lambda: sr.broadcast_to((1,), np.int64(4)), lambda: np.broadcast_to(z(1), np.int64(4)), False,
    ),
    "broadcast_to, a 1-d array": (
        lambda: sr.broadcast_to((1,), np.array([2, 3])), lambda: np.broadcast_to(z(1), np.array([2, 3])), False,
    ),
    "broadcast, a bare int": (lambda: sr.broadcast(3, (3,)), lambda: np.empty(np.broadcast_shapes(3, (3,))), False),
    "reshape, a NumPy -1": (lambda: sr.reshape((6,), (np.int64(-1), 3)), lambda: z(6).reshape(np.int64(-1), 3), False),
    "reshape, an array": (lambda: sr.reshape((6,), np.array([-1, 3])), lambda: z(6).reshape(np.array([-1, 3])), False),
    "tile, a 0-d array": (lambda: sr.tile((3,), np.array(2)), lambda: np.tile(z(3), np.array(2)), False),
    "repeat, a 0-d array": (lambda: sr.repeat((3,), np.array(2)), lambda: np.repeat(z(3), np.array(2)), False),
    "pad, a 0-d array": (lambda: sr.pad((3,), np.array(1)), lambda: np.pad(z(3), np.array(1)), False),
    "like, a 0-d array": (
        lambda: sr.like((3,), new_shape=np.array(2)), lambda: np.zeros_like(z(3), shape=np.array(2)), False,
    ),
    "tensordot, an array of axes": (
        lambda: sr.tensordot((2, 3), (3, 4), np.array([[1], [0]])),
        lambda: np.tensordot(z(2, 3), z(3, 4), np.array([[1], [0]])), False,
    ),
    # NumPy bools.
    "index, np.True_": (lambda: sr.index((3,), np.True_), lambda: z(3)[np.True_], False),
    "index, True in a slice": (lambda: sr.index((3,), slice(True, None)), lambda: z(3)[True:], False),
    "tile, np.True_": (lambda: sr.tile((3,), np.True_), lambda: np.tile(z(3), np.True_), False),
    "sum, np.True_ as the axis": (
        lambda: sr.reduce_shape("sum", (2, 3), np.True_), lambda: np.sum(z(2, 3), axis=np.True_), False,
    ),
    "diff, np.True_ as n": (lambda: sr.diff((0,), np.True_), lambda: np.diff(z(0), np.True_), True),
    "tensordot, np.True_ as the count": (
        lambda: sr.tensordot((2, 3), (3, 4), np.True_), lambda: np.tensordot(z(2, 3), z(3, 4), np.True_), False,
    ),
    # Integers past a C int or intp.
    "repeat, a count past intp": (lambda: sr.repeat((3,), 2**63), lambda: np.repeat(z(3), 2**63), False),
    "repeat, an axis past a C int": (lambda: sr.repeat((3,), 2, 2**31), lambda: np.repeat(z(3), 2, 2**31), False),
    "partition, kth past intp": (lambda: sr.partition((3,), [2**63, 1]), lambda: np.partition(z(3), [2**63, 1]), False),
    "index, an int past intp": (lambda: sr.index((3,), 2**63), lambda: z(3)[2**63], False),
    "index, an int past uint64": (lambda: sr.index((3,), 2**64), lambda: z(3)[2**64], False),
    "sum, an axis past a C int": (
        lambda: sr.reduce_shape("sum", (2, 3), 2**31), lambda: np.sum(z(2, 3), axis=2**31), False,
    ),
    "mean, an axis past a C int": (
        lambda: sr.reduce_shape("mean", (2, 3), 2**31), lambda: np.mean(z(2, 3), axis=2**31), False,
    ),
    "argmax, an axis past a C int": (
        lambda: sr.reduce_shape("argmax", (2, 3), 2**31), lambda: np.argmax(z(2, 3), axis=2**31), False,
    ),
    "sum, an axis past intp": (
        lambda: sr.reduce_shape("sum", (2, 3), 2**63), lambda: np.sum(z(2, 3), axis=2**63), False,
    ),
    "squeeze, an axis past a C int": (lambda: sr.squeeze((1, 3), 2**31), lambda: np.squeeze(z(1, 3), 2**31), False),
    "expand_dims, an axis past a C int": (
        lambda: sr.expand_dims((2, 3), 2**31), lambda: np.expand_dims(z(2, 3), 2**31), False,
    ),
    "swapaxes, an axis past a C int": (
        lambda: sr.swapaxes((2, 3), 2**31, 0), lambda: np.swapaxes(z(2, 3), 2**31, 0), False,
    ),
    "transpose, an axis past a C int": (
        lambda: sr.transpose((2, 3), (2**32, 1)), lambda: np.transpose(z(2, 3), (2**32, 1)), False,
    ),
    "concatenate, an axis past a C int": (
        lambda: sr.concatenate([(2,), (2,)], 2**31), lambda: np.concatenate([z(2), z(2)], 2**31), False,
    ),
    "stack, an axis past a C int": (
        lambda: sr.stack([(2,), (2,)], 2**31), lambda: np.stack([z(2), z(2)], 2**31), False,
    ),
    "cumsum, an axis past a C int": (lambda: sr.cumulative((2,), 2**31), lambda: np.cumsum(z(2), 2**31), False),
    "diff, an axis past intp": (lambda: sr.diff((3,), 1, 2**63), lambda: np.diff(z(3), 1, 2**63), False),
    "tile, a count past intp": (lambda: sr.tile((3,), 2**63), lambda: np.tile(z(3), 2**63), False),
    "tile, a count past intp on an empty array": (lambda: sr.tile((0,), 2**63), lambda: np.tile(z(0), 2**63), False),
    "like, a size past intp": (lambda: sr.like((3,), new_shape=2**63), lambda: np.zeros_like(z(3), shape=2**63), False),
    "reshape, a size past intp": (lambda: sr.reshape((3,), (2**63,)), lambda: z(3).reshape((2**63,)), False),
    # pad widths and modes, and nested counts.
    "pad, a bool": (lambda: sr.pad((3,), True), lambda: np.pad(z(3), True), False),
    "pad, an unsigned int": (lambda: sr.pad((3,), np.uint8(1)), lambda: np.pad(z(3), np.uint8(1)), False),
    "pad, a width past intp": (lambda: sr.pad((3,), 2**63), lambda: np.pad(z(3), 2**63), False),
    "pad, no widths": (lambda: sr.pad((3,), []), lambda: np.pad(z(3), []), False),
    "pad, widths three deep": (
        lambda: sr.pad((3, 4), [[[1, 2]], [[3, 4]]]), lambda: np.pad(z(3, 4), [[[1, 2]], [[3, 4]]]), False,
    ),
    "pad, an unknown mode": (lambda: sr.pad((3,), 1, "foo"), lambda: np.pad(z(3), 1, "foo"), False),
    "repeat, nested counts": (lambda: sr.repeat((3,), [[2]], 0), lambda: np.repeat(z(3), [[2]], 0), False),
    # reshape with a negative size other than -1.
    "reshape, -2": (lambda: sr.reshape((6,), (-2, 3)), lambda: z(6).reshape(-2, 3), False),
    "reshape, two negatives": (lambda: sr.reshape((6,), (-2, -1)), lambda: z(6).reshape(-2, -1), False),
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_rule_answers_as_numpy(name: str) -> None:
    rule, numpy, older_differ = CASES[name]
    if older_differ and not NEWEST:
        pytest.skip("NumPy before 2.5 answers this one otherwise; the rule answers as the newest")
    try:
        made = numpy()
    except (TypeError, ValueError, IndexError, OverflowError, MemoryError) as error:
        raised: BaseException | None = error
    else:
        raised = None
    if raised is not None and isinstance(raised, TypeError) and not isinstance(raised, ValueError):
        # NumPy refuses the kind of the argument: the rule refuses it, or raises the same class.
        try:
            answer = rule()
        except TypeError:
            return
    else:
        answer = rule()
    if raised is None:
        assert answer == sr.Known(np.shape(made)), (answer, np.shape(made))
        return
    if isinstance(answer, sr.Unknown) and older_differ:
        answer = answer.likely
    assert isinstance(answer, sr.Refused), (answer, raised)
    names = {cls.__name__ for cls in type(raised).__mro__}
    assert answer.refusal.raises in names, (answer.refusal, repr(raised))


def test_a_list_on_an_empty_result_depends_on_the_version() -> None:
    # NumPy 2.1 and 2.2 pass out-of-bounds positions when the result has no elements; 2.3 raises IndexError.
    answer = sr.index((1, 0), [0, 1])
    assert isinstance(answer, sr.Unknown)
    assert isinstance(answer.likely, sr.Refused) and answer.likely.refusal.raises == "IndexError"


def test_the_first_position_out_of_bounds_is_named() -> None:
    answer = sr.index((2,), [5, 0, 7])
    assert isinstance(answer, sr.Refused) and "index 5 " in answer.refusal.message


def test_the_size_helpers_read_numpy_integers_as_ints() -> None:
    assert repr(sr.Facts().at_least("n", np.int64(2))) == "Facts(n >= 2)"
    form = dims.floordiv("n", np.int64(2))
    assert form == dims.floordiv("n", 2)
    assert "int64" not in repr(form)
    with pytest.raises(TypeError):
        dims.floordiv("n", np.True_)

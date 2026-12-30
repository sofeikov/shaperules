"""Arguments NumPy refuses or reads another way: the rules answer each as NumPy does (#125, #146).

Each case calls a rule and the NumPy function it models on the same arguments, and holds the rule's answer to
NumPy's: the shape NumPy gives, or a refusal of the class NumPy raises. An argument of a kind no rule reads raises
`TypeError` from the rule, as from NumPy. NumPy only: these are cheap calls on tiny arrays.
"""
from __future__ import annotations

import fractions
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.lib.array_utils import normalize_axis_index, normalize_axis_tuple

import shaperules as sr
from shaperules import dims

NEWEST = tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 5)
RAVEL = -(2**31)
"""NumPy's `NPY_RAVEL_AXIS`, which some functions read as `axis=None`."""


def z(*shape: int) -> np.ndarray[Any, Any]:
    return np.zeros(shape)


class OnlyIndex:
    """An integer only through `__index__`: NumPy's C code reads it, and its Python code cannot compute with it."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


class MyInt(int):
    """A subclass of `int`, which NumPy reads by its value."""


class OnlyInt:
    """A number only through `__int__`, which Python's `int` converts and `operator.index` does not."""

    def __int__(self) -> int:
        return 2


class TupleOf(tuple[int, ...]):
    """A subclass of `tuple`: NumPy 2.5's `expand_dims` takes it as the axes, and 2.1's reads it as one axis."""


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
    # #146: several axes as another iterable, and bytes.
    "sum, axes as a range": (
        lambda: sr.reduce_shape("sum", (2, 3), range(1)), lambda: np.sum(z(2, 3), axis=range(1)), False,
    ),
    "median, axes as a range": (
        lambda: sr.reduce_shape("median", (2, 3), range(1)), lambda: np.median(z(2, 3), axis=range(1)), False,
    ),
    "squeeze, axes as the keys of a dict": (
        lambda: sr.squeeze((1, 3), {0: None}.keys()), lambda: np.squeeze(z(1, 3), {0: None}.keys()), False,
    ),
    "expand_dims, axes as bytes": (lambda: sr.expand_dims((2,), b"\x00"), lambda: np.expand_dims(z(2), b"\x00"), False),
    "repeat, bytes": (lambda: sr.repeat((3,), b"2"), lambda: np.repeat(z(3), b"2"), False),
    "repeat, bytes that are no integer": (lambda: sr.repeat((3,), b"x"), lambda: np.repeat(z(3), b"x"), False),
    "pad, bytes": (lambda: sr.pad((3,), b"2"), lambda: np.pad(z(3), b"2"), False),
    # keepdims, which NumPy's reductions written in C convert to an integer.
    "sum, keepdims None": (
        lambda: sr.reduce_shape("sum", (2, 3), 0, None), lambda: np.sum(z(2, 3), 0, keepdims=None), False,
    ),
    "mean, keepdims a 0-d bool array": (
        lambda: sr.reduce_shape("mean", (2, 3), 0, np.array(True)),
        lambda: np.mean(z(2, 3), 0, keepdims=np.array(True)), False,
    ),
    "average, keepdims None": (
        lambda: sr.reduce_shape("average", (2, 3), 0, None), lambda: np.average(z(2, 3), 0, keepdims=None), False,
    ),
    "sum, keepdims np.True_": (
        lambda: sr.reduce_shape("sum", (2, 3), 0, np.True_), lambda: np.sum(z(2, 3), 0, keepdims=np.True_), True,
    ),
    "sum, keepdims a 0-d integer array": (
        lambda: sr.reduce_shape("sum", (2, 3), 0, np.array(1)), lambda: np.sum(z(2, 3), 0, keepdims=np.array(1)), False,
    ),
    "median, keepdims None": (
        lambda: sr.reduce_shape("median", (2, 3), 0, None), lambda: np.median(z(2, 3), 0, keepdims=None), False,
    ),
    "argmax, keepdims None": (
        lambda: sr.reduce_shape("argmax", (2, 3), 0, None), lambda: np.argmax(z(2, 3), 0, keepdims=None), False,
    ),
    # Integers NumPy computes with in Python.
    "tile, only __index__": (lambda: sr.tile((3,), OnlyIndex(2)), lambda: np.tile(z(3), OnlyIndex(2)), False),
    "diff, n with only __index__": (lambda: sr.diff((3,), OnlyIndex(1)), lambda: np.diff(z(3), OnlyIndex(1)), False),
    "diff, an axis with only __index__": (
        lambda: sr.diff((3, 3), 1, OnlyIndex(0)), lambda: np.diff(z(3, 3), 1, OnlyIndex(0)), False,
    ),
    "broadcast_to, only __index__": (
        lambda: sr.broadcast_to((1,), (OnlyIndex(2),)), lambda: np.broadcast_to(z(1), (OnlyIndex(2),)), False,
    ),
    "pad, only __index__": (lambda: sr.pad((3,), OnlyIndex(2)), lambda: np.pad(z(3), OnlyIndex(2)), False),
    "partition, only __index__": (
        lambda: sr.partition((3,), OnlyIndex(1)), lambda: np.partition(z(3), OnlyIndex(1)), False,
    ),
    "tensordot, a count with only __index__": (
        lambda: sr.tensordot((2, 2), (2, 2), OnlyIndex(1)),
        lambda: np.tensordot(z(2, 2), z(2, 2), OnlyIndex(1)), False,
    ),
    "repeat, only __index__": (lambda: sr.repeat((3,), OnlyIndex(2)), lambda: np.repeat(z(3), OnlyIndex(2)), False),
    "index, a list with only __index__": (lambda: sr.index((3,), [OnlyIndex(1)]), lambda: z(3)[[OnlyIndex(1)]], False),
    "pad, an int subclass past int64": (lambda: sr.pad((3,), MyInt(2**63)), lambda: np.pad(z(3), MyInt(2**63)), False),
    "index, an int beside a uint64": (
        lambda: sr.index((3,), [1, np.uint64(1)]), lambda: z(3)[[1, np.uint64(1)]], False,
    ),
    "index, uint64s": (
        lambda: sr.index((3,), [np.uint64(1), np.uint64(2)]), lambda: z(3)[[np.uint64(1), np.uint64(2)]], False,
    ),
    "repeat, a uint64 array": (
        lambda: sr.repeat((3,), np.array([2], np.uint64)), lambda: np.repeat(z(3), np.array([2], np.uint64)), False,
    ),
    "repeat, a uint32 array": (
        lambda: sr.repeat((3,), np.array([2], np.uint32)), lambda: np.repeat(z(3), np.array([2], np.uint32)), False,
    ),
    "repeat, an empty float array": (
        lambda: sr.repeat((0,), np.array([])), lambda: np.repeat(z(0), np.array([])), False,
    ),
    "repeat, a 0-d float array": (
        lambda: sr.repeat((3,), np.array(2.0)), lambda: np.repeat(z(3), np.array(2.0)), False,
    ),
    "tensordot, 0-d arrays among the axes": (
        lambda: sr.tensordot((2, 2), (2, 2), (np.array(1), np.array(0))),
        lambda: np.tensordot(z(2, 2), z(2, 2), (np.array(1), np.array(0))), True,
    ),
    "tensordot, NumPy bools among the axes": (
        lambda: sr.tensordot((2, 2), (2, 2), (np.True_, np.False_)),
        lambda: np.tensordot(z(2, 2), z(2, 2), (np.True_, np.False_)), False,
    ),
    "tensordot, NumPy bools in lists": (
        lambda: sr.tensordot((2, 2), (2, 2), ([np.True_], [np.False_])),
        lambda: np.tensordot(z(2, 2), z(2, 2), ([np.True_], [np.False_])), False,
    ),
    # Arguments NumPy takes.
    "repeat, a float": (lambda: sr.repeat((3,), 2.7), lambda: np.repeat(z(3), 2.7), False),
    "repeat, a negative float above -1": (lambda: sr.repeat((3,), -0.5), lambda: np.repeat(z(3), -0.5), False),
    "repeat, floats in a list": (
        lambda: sr.repeat((3,), [2.0, 1.5, 0.0]), lambda: np.repeat(z(3), [2.0, 1.5, 0.0]), False,
    ),
    "repeat, nan": (lambda: sr.repeat((3,), float("nan")), lambda: np.repeat(z(3), float("nan")), False),
    "repeat, inf": (lambda: sr.repeat((3,), float("inf")), lambda: np.repeat(z(3), float("inf")), False),
    "tile, a 0-d float array of 1": (lambda: sr.tile((3,), np.array(1.0)), lambda: np.tile(z(3), np.array(1.0)), False),
    "tile, a float 1": (lambda: sr.tile((2, 3), 1.0), lambda: np.tile(z(2, 3), 1.0), False),
    "tile, floats of 1 and an int": (lambda: sr.tile((3,), (1.0, 1)), lambda: np.tile(z(3), (1.0, 1)), False),
    "tile, a float 2": (lambda: sr.tile((3,), 2.0), lambda: np.tile(z(3), 2.0), False),
    "tile, bytes": (lambda: sr.tile((3,), b"\x02"), lambda: np.tile(z(3), b"\x02"), False),
    "reshape, None": (lambda: sr.reshape((2, 3), None), lambda: np.reshape(z(2, 3), None), True),
    "index, integers and bools": (lambda: sr.index((3, 4, 5), [2, True]), lambda: z(3, 4, 5)[[2, True]], False),
    "index, a range": (lambda: sr.index((3, 4, 5), range(2)), lambda: z(3, 4, 5)[range(2)], False),
    "index, a range in a tuple": (lambda: sr.index((3, 4), (range(2),)), lambda: z(3, 4)[(range(2),)], False),
    "index, a range in a list": (lambda: sr.index((3, 4), [range(2)]), lambda: z(3, 4)[[range(2)]], False),
    "index, a range out of bounds": (lambda: sr.index((3,), range(5)), lambda: z(3)[range(5)], False),
    "reshape, -2 written as text": (lambda: sr.reshape((4,), "-2,2"), lambda: z(4).reshape(-2, 2), False),
    "index, np.True_ in a slice": (
        lambda: sr.index((3,), slice(np.True_, None)), lambda: z(3)[slice(np.True_, None)], True,
    ),
    # The axis -2**31, NumPy's NPY_RAVEL_AXIS.
    "cumsum, the ravel axis": (lambda: sr.cumulative((2, 3, 4), RAVEL), lambda: np.cumsum(z(2, 3, 4), RAVEL), False),
    "argmax, the ravel axis": (
        lambda: sr.reduce_shape("argmax", (2, 3), RAVEL, True), lambda: np.argmax(z(2, 3), RAVEL, keepdims=True), False,
    ),
    "arg_reduce, the ravel axis": (lambda: sr.arg_reduce((2, 3), RAVEL), lambda: np.argmin(z(2, 3), RAVEL), False),
    "repeat, the ravel axis": (lambda: sr.repeat((2, 3), 2, RAVEL), lambda: np.repeat(z(2, 3), 2, RAVEL), False),
    "concatenate, the ravel axis": (
        lambda: sr.concatenate([(2, 3), (4,)], RAVEL), lambda: np.concatenate([z(2, 3), z(4)], RAVEL), False,
    ),
    "argpartition, the ravel axis": (
        lambda: sr.argpartition((2, 3), 0, RAVEL), lambda: np.argpartition(z(2, 3), 0, RAVEL), False,
    ),
    "sum, the ravel axis": (lambda: sr.reduce_shape("sum", (2, 3), RAVEL), lambda: np.sum(z(2, 3), RAVEL), False),
    "partition, the ravel axis": (
        lambda: sr.partition((2, 3), 0, RAVEL), lambda: np.partition(z(2, 3), 0, RAVEL), False,
    ),
    "stack, the ravel axis": (lambda: sr.stack([(2,), (2,)], RAVEL), lambda: np.stack([z(2), z(2)], RAVEL), False),
    # A NumPy uint64 count, cast to intp.
    "repeat, a uint64 of 2**63 on an empty array": (
        lambda: sr.repeat((0,), np.uint64(2**63)), lambda: np.repeat(z(0), np.uint64(2**63)), False,
    ),
    "repeat, a uint64 of 2**64 - 1": (
        lambda: sr.repeat((3,), np.uint64(2**64 - 1)), lambda: np.repeat(z(3), np.uint64(2**64 - 1)), False,
    ),
    "repeat, a uint64 that fits": (lambda: sr.repeat((3,), np.uint64(2)), lambda: np.repeat(z(3), np.uint64(2)), False),
    # The exception classes.
    "cumsum, a list of one axis past a C int": (
        lambda: sr.cumulative((3,), [2**31]), lambda: np.cumsum(z(3), axis=[2**31]), False,
    ),
    "cumsum, a list of one axis": (lambda: sr.cumulative((3,), [0]), lambda: np.cumsum(z(3), axis=[0]), False),
    "repeat, a tuple as the axis": (lambda: sr.repeat((3,), 2, (0,)), lambda: np.repeat(z(3), 2, (0,)), False),
    "concatenate, a list as the axis": (
        lambda: sr.concatenate([(3,), (3,)], [0]), lambda: np.concatenate([z(3), z(3)], [0]), False,
    ),
    # NumPy converts the axis before it looks at the arrays (#163).
    "concatenate, a float axis beside arrays with no axes": (
        lambda: sr.concatenate([(), ()], 1.5), lambda: np.concatenate([z(), z()], 1.5), False,
    ),
    "concatenate, a float axis and no arrays": (
        lambda: sr.concatenate([], 1.5), lambda: np.concatenate([], 1.5), False,
    ),
    "concatenate, a NumPy float axis beside different ranks": (
        lambda: sr.concatenate([(3,), (3, 1)], np.float64(1)), lambda: np.concatenate([z(3), z(3, 1)], np.float64(1)),
        False,
    ),
    "concatenate, a bool axis beside arrays with no axes": (
        lambda: sr.concatenate([(), ()], True), lambda: np.concatenate([z(), z()], True), False,
    ),
    "concatenate, a text axis and no arrays": (lambda: sr.concatenate([], "a"), lambda: np.concatenate([], "a"), False),
    "concatenate, an axis of no axes beside arrays with no axes": (
        lambda: sr.concatenate([(), ()], np.array(0)), lambda: np.concatenate([z(), z()], np.array(0)), False,
    ),
    "argpartition, an axis past a C int": (
        lambda: sr.argpartition((3,), 0, 2**31), lambda: np.argpartition(z(3), 0, 2**31), False,
    ),
    "partition, an axis past a C int": (
        lambda: sr.partition((3,), 0, 2**31), lambda: np.partition(z(3), 0, 2**31), False,
    ),
    "normalize_axis, an axis past a C int": (
        lambda: sr.normalize_axis(2**31, 3), lambda: normalize_axis_index(2**31, 3), False,
    ),
    "normalize_axis, an axis past intp": (
        lambda: sr.normalize_axis(2**63, 3), lambda: normalize_axis_index(2**63, 3), False,
    ),
    "pad, an empty integer array": (
        lambda: sr.pad((3,), np.array([], np.int64)), lambda: np.pad(z(3), np.array([], np.int64)), False,
    ),
    "pad, ragged widths": (lambda: sr.pad((3,), ([1], 1)), lambda: np.pad(z(3), ([1], 1)), False),
    "pad, ragged pairs": (lambda: sr.pad((3,), [(1, 2), (3,)]), lambda: np.pad(z(3), [(1, 2), (3,)]), False),
    "pad, an empty list in a list": (lambda: sr.pad((3,), [[]]), lambda: np.pad(z(3), [[]]), False),
    # tensordot with a large count.
    "tensordot, a count of 10**6": (
        lambda: sr.tensordot((2, 2), (2, 2), 10**6), lambda: np.tensordot(z(2, 2), z(2, 2), 10**6), False,
    ),
    # keepdims past a C int, unread by count_nonzero, and the nan reductions of an empty array (#161).
    "sum, keepdims past a C int": (
        lambda: sr.reduce_shape("sum", (2, 3), 0, 2**31), lambda: np.sum(z(2, 3), 0, keepdims=2**31), False,
    ),
    "reduce, keepdims past intp": (
        lambda: sr.reduce((2, 3), 0, 2**63), lambda: np.sum(z(2, 3), 0, keepdims=2**63), False,
    ),
    "mean, a uint64 keepdims": (
        lambda: sr.reduce_shape("mean", (2, 3), 0, np.uint64(2**63)),
        lambda: np.mean(z(2, 3), 0, keepdims=np.uint64(2**63)), False,
    ),
    "max, an int subclass keepdims": (
        lambda: sr.reduce_shape("max", (2, 3), 0, MyInt(2**31)),
        lambda: np.max(z(2, 3), 0, keepdims=MyInt(2**31)), False,
    ),
    "median, keepdims past a C int": (
        lambda: sr.reduce_shape("median", (2, 3), 0, 2**31), lambda: np.median(z(2, 3), 0, keepdims=2**31), False,
    ),
    "count_nonzero, keepdims None and no axis": (
        lambda: sr.reduce_shape("count_nonzero", (2, 3), None, None),
        lambda: np.count_nonzero(z(2, 3), axis=None, keepdims=None), False,
    ),
    "count_nonzero, keepdims None over an axis": (
        lambda: sr.reduce_shape("count_nonzero", (2, 3), 0, None),
        lambda: np.count_nonzero(z(2, 3), axis=0, keepdims=None), False,
    ),
    "nanmedian, a list of axes on an empty array": (
        lambda: sr.reduce_shape("nanmedian", (0, 3), [0], True),
        lambda: np.nanmedian(z(0, 3), [0], keepdims=True), False,
    ),
    "nanmedian, a list of axes on a full array": (
        lambda: sr.reduce_shape("nanmedian", (2, 3), [0], True),
        lambda: np.nanmedian(z(2, 3), [0], keepdims=True), False,
    ),
    "nanquantile, keepdims None on an empty array": (
        lambda: sr.reduce_shape("nanquantile", (0, 3), 0, None),
        lambda: np.nanquantile(z(0, 3), 0.5, 0, keepdims=None), False,
    ),
    "nanpercentile, a range of axes on an empty array": (
        lambda: sr.reduce_shape("nanpercentile", (2, 0), range(1), False),
        lambda: np.nanpercentile(z(2, 0), 50, range(1), keepdims=False), False,
    ),
    "nanquantile, keepdims past a C int on an empty array": (
        lambda: sr.reduce_shape("nanquantile", (0, 3), 0, 2**31),
        lambda: np.nanquantile(z(0, 3), 0.5, 0, keepdims=2**31), False,
    ),
    # A set, a frozenset or the keys of a dict where NumPy asks for a sequence (#161).
    "reshape, a frozenset": (lambda: sr.reshape((0,), frozenset({0})), lambda: np.reshape(z(0), frozenset({0})), False),
    "like, a set": (lambda: sr.like((3,), {3}), lambda: np.zeros_like(z(3), shape={3}), False),
    "transpose, the keys of a dict": (
        lambda: sr.transpose((2, 3), {1: 0, 0: 0}.keys()), lambda: np.transpose(z(2, 3), {1: 0, 0: 0}.keys()), False,
    ),
    "pad, a set": (lambda: sr.pad((3,), {1}), lambda: np.pad(z(3), {1}), False),
    "pad, a set in a tuple": (lambda: sr.pad((3,), ({1}, 1)), lambda: np.pad(z(3), ({1}, 1)), False),
    "repeat, a set": (lambda: sr.repeat((1,), {1}), lambda: np.repeat(z(1), {1}), False),
    "repeat, an iterator": (lambda: sr.repeat((1,), iter([2])), lambda: np.repeat(z(1), iter([2])), False),
    "partition, a set": (lambda: sr.partition((3,), {1}), lambda: np.partition(z(3), {1}), False),
    "argpartition, the keys of a dict": (
        lambda: sr.argpartition((3,), {1: 0}.keys()), lambda: np.argpartition(z(3), {1: 0}.keys()), False,
    ),
    "partition, an object array": (
        lambda: sr.partition((3,), np.array([1], dtype=object)),
        lambda: np.partition(z(3), np.array([1], dtype=object)), False,
    ),
    "partition, a 0-d bool array": (
        lambda: sr.partition((3,), np.array(True)), lambda: np.partition(z(3), np.array(True)), True,
    ),
    "tensordot, sets of axes": (
        lambda: sr.tensordot((2, 2), (2, 2), ({1}, {0})), lambda: np.tensordot(z(2, 2), z(2, 2), ({1}, {0})), False,
    ),
    "broadcast_to, a set": (lambda: sr.broadcast_to((1,), {3}), lambda: np.broadcast_to(z(1), {3}), False),
    "tile, a set": (lambda: sr.tile((3,), {2}), lambda: np.tile(z(3), {2}), False),
    # repeat converts the counts of a list as Python ints, and one count with int() (#161).
    "repeat, a uint64 past int64 in a list": (
        lambda: sr.repeat((0,), [np.uint64(2**63)]), lambda: np.repeat(z(0), [np.uint64(2**63)]), False,
    ),
    "repeat, bytes in a list": (lambda: sr.repeat((1,), [b"2"]), lambda: np.repeat(z(1), [b"2"]), False),
    "repeat, bytes in a list that are no integer": (
        lambda: sr.repeat((1,), [b"x"]), lambda: np.repeat(z(1), [b"x"]), False,
    ),
    "repeat, a bytearray": (lambda: sr.repeat((3,), bytearray(b"1")), lambda: np.repeat(z(3), bytearray(b"1")), False),
    "repeat, a bytearray of two": (
        lambda: sr.repeat((3,), bytearray(b"12")), lambda: np.repeat(z(3), bytearray(b"12")), False,
    ),
    "repeat, a Fraction": (
        lambda: sr.repeat((3,), fractions.Fraction(5, 2)), lambda: np.repeat(z(3), fractions.Fraction(5, 2)), False,
    ),
    "repeat, a negative Fraction": (
        lambda: sr.repeat((3,), fractions.Fraction(-1)), lambda: np.repeat(z(3), fractions.Fraction(-1)), False,
    ),
    "repeat, a complex": (lambda: sr.repeat((3,), complex(2)), lambda: np.repeat(z(3), complex(2)), False),
    "repeat, an object with __int__": (lambda: sr.repeat((3,), OnlyInt()), lambda: np.repeat(z(3), OnlyInt()), False),
    "repeat, a Fraction in a list": (
        lambda: sr.repeat((1,), [fractions.Fraction(2)]), lambda: np.repeat(z(1), [fractions.Fraction(2)]), False,
    ),
    # tile reads the repetitions in order, and returns the array where every one compares equal to 1 (#161).
    "tile, a negative repetition and one past intp on an empty array": (
        lambda: sr.tile((0,), (-1, 2**70)), lambda: np.tile(z(0), (-1, 2**70)), False,
    ),
    "tile, the same on an empty array of two axes": (
        lambda: sr.tile((3, 0), (-1, 2**70)), lambda: np.tile(z(3, 0), (-1, 2**70)), False,
    ),
    "tile, a float then a negative repetition": (
        lambda: sr.tile((3,), (1.5, -1)), lambda: np.tile(z(3), (1.5, -1)), False,
    ),
    "tile, a negative float": (lambda: sr.tile((3,), -1.0), lambda: np.tile(z(3), -1.0), False),
    "tile, a negative repetition before one past intp": (
        lambda: sr.tile((3,), (-1, 2**70)), lambda: np.tile(z(3), (-1, 2**70)), False,
    ),
    "tile, a size past intp on an empty array": (
        lambda: sr.tile((0, 3), (1, 2**62)), lambda: np.tile(z(0, 3), (1, 2**62)), False,
    ),
    "tile, an array of 1 with axes": (
        lambda: sr.tile((3,), np.array([[1]])), lambda: np.tile(z(3), np.array([[1]])), False,
    ),
    "tile, a 0-d object array of 1": (
        lambda: sr.tile((3,), np.array(1, dtype=object)), lambda: np.tile(z(3), np.array(1, dtype=object)), False,
    ),
    "tile, a Fraction of 1": (
        lambda: sr.tile((3,), fractions.Fraction(1)), lambda: np.tile(z(3), fractions.Fraction(1)), False,
    ),
    "tile, a Fraction of 2": (
        lambda: sr.tile((3,), fractions.Fraction(2)), lambda: np.tile(z(3), fractions.Fraction(2)), False,
    ),
    "tile, a uint64 of 2**63": (
        lambda: sr.tile((3,), np.uint64(2**63)), lambda: np.tile(z(3), np.uint64(2**63)), False,
    ),
    "tile, a uint64 of 2**63 on an empty array": (
        lambda: sr.tile((0,), np.uint64(2**63)), lambda: np.tile(z(0), np.uint64(2**63)), False,
    ),
    # tensordot compares each axis listed with 0, and reads a bool array of axes whatever the NumPy (#161).
    "tensordot, axes with only __index__": (
        lambda: sr.tensordot((2, 2), (2, 2), (OnlyIndex(1), OnlyIndex(0))),
        lambda: np.tensordot(z(2, 2), z(2, 2), (OnlyIndex(1), OnlyIndex(0))), False,
    ),
    "tensordot, a bool array of axes": (
        lambda: sr.tensordot((2, 2), (2, 2), np.array([True, False])),
        lambda: np.tensordot(z(2, 2), z(2, 2), np.array([True, False])), False,
    ),
    "tensordot, an array of two lists of axes": (
        lambda: sr.tensordot((2, 2), (2, 2), np.array([[1], [0]])),
        lambda: np.tensordot(z(2, 2), z(2, 2), np.array([[1], [0]])), False,
    ),
    # index: a list of uint64 positions wraps around, and an __index__ object past int64 is no integer (#161).
    "index, a list of 2**64 - 1": (lambda: sr.index((3,), [2**64 - 1]), lambda: z(3)[[2**64 - 1]], False),
    "index, a list of 2**63": (lambda: sr.index((3,), [2**63]), lambda: z(3)[[2**63]], False),
    "index, a list of uint64 in a tuple": (
        lambda: sr.index((3,), ([np.uint64(2**64 - 1)],)), lambda: z(3)[([np.uint64(2**64 - 1)],)], False,
    ),
    "index, an __index__ object past int64": (
        lambda: sr.index((3,), OnlyIndex(2**63)), lambda: z(3)[OnlyIndex(2**63)], False,
    ),
    "index, an int subclass past int64": (lambda: sr.index((3,), MyInt(2**63)), lambda: z(3)[MyInt(2**63)], False),
    # reshape: text past intp, and a negative size written as a product (#161).
    "reshape, text below -2**63": (
        lambda: sr.reshape((4,), "-9223372036854775809"), lambda: np.reshape(z(4), (-(2**63) - 1,)), False,
    ),
    "reshape, a negative product as text": (
        lambda: sr.reshape((4,), "-2*1, 2"), lambda: np.reshape(z(4), (-2, 2)), False,
    ),
    # diff returns the array at n == 0 before it reads the axis, and compares n with 0 in Python (#161).
    "diff, n 0 and an axis past a C int": (
        lambda: sr.diff((2,), 0, 2**40), lambda: np.diff(z(2), 0, axis=2**40), False,
    ),
    "diff, n 0 and a tuple as the axis": (
        lambda: sr.diff((2, 3), 0, (0,)), lambda: np.diff(z(2, 3), 0, axis=(0,)), False,
    ),
    "diff, n 0.0 on no axes": (lambda: sr.diff((), 0.0), lambda: np.diff(z(), 0.0), False),
    "diff, n a 1-d array of -1": (lambda: sr.diff((5,), np.array([-1])), lambda: np.diff(z(5), np.array([-1])), False),
    "diff, n a 1-d array of 0": (lambda: sr.diff((5,), np.array([0])), lambda: np.diff(z(5), np.array([0])), False),
    "diff, n a 1-d array of 1 and an axis out of range": (
        lambda: sr.diff((5,), np.array([1]), 3), lambda: np.diff(z(5), np.array([1]), axis=3), False,
    ),
    "diff, n of two elements": (
        lambda: sr.diff((5,), np.array([1, 2])), lambda: np.diff(z(5), np.array([1, 2])), False,
    ),
    "diff, a negative n on no axes": (lambda: sr.diff((), -1), lambda: np.diff(z(), -1), False),
    # An axis past a C int is refused where NumPy converts it, after the axes before it are read (#163).
    "sum, an axis out of range before one past a C int": (
        lambda: sr.reduce_shape("sum", (2,), (5, 2**70)), lambda: np.sum(z(2), axis=(5, 2**70)), False,
    ),
    "sum, an axis past a C int before one out of range": (
        lambda: sr.reduce_shape("sum", (2,), (2**70, 5)), lambda: np.sum(z(2), axis=(2**70, 5)), False,
    ),
    "sum, an axis out of range before one from 2**31": (
        lambda: sr.reduce_shape("sum", (2,), (5, 2**40)), lambda: np.sum(z(2), axis=(5, 2**40)), False,
    ),
    "sum, an axis named twice before one past a C int": (
        lambda: sr.reduce_shape("sum", (2,), (0, 0, 2**70)), lambda: np.sum(z(2), axis=(0, 0, 2**70)), False,
    ),
    "sum, keepdims=None before an axis past a C int": (
        lambda: sr.reduce_shape("sum", (2,), 2**70, None), lambda: np.sum(z(2), axis=2**70, keepdims=None), False,
    ),
    "sum, an axis out of range on no axes before one past a C int": (
        lambda: sr.reduce_shape("sum", (), (0, 2**70)), lambda: np.sum(z(), axis=(0, 2**70)), False,
    ),
    "reduce, an axis out of range before one past a C int": (
        lambda: sr.reduce((2,), (5, 2**70)), lambda: np.sum(z(2), axis=(5, 2**70)), False,
    ),
    "reduce, keepdims=None before an axis past a C int": (
        lambda: sr.reduce((2,), 2**70, None), lambda: np.sum(z(2), axis=2**70, keepdims=None), False,
    ),
    "mean, an axis out of range before one past a C int": (
        lambda: sr.reduce_shape("mean", (2,), (5, 2**70)), lambda: np.mean(z(2), axis=(5, 2**70)), False,
    ),
    "var, an axis past a C int before one out of range": (
        lambda: sr.reduce_shape("var", (2,), (2**70, 5)), lambda: np.var(z(2), axis=(2**70, 5)), False,
    ),
    "max, an axis out of range before one past a C int": (
        lambda: sr.reduce_shape("max", (2,), (5, 2**70)), lambda: np.max(z(2), axis=(5, 2**70)), False,
    ),
    "squeeze, an axis out of range before one past a C int": (
        lambda: sr.squeeze((1,), (5, 2**70)), lambda: np.squeeze(z(1), axis=(5, 2**70)), False,
    ),
    "squeeze, an axis named twice before one past a C int": (
        lambda: sr.squeeze((1,), (0, 0, 2**70)), lambda: np.squeeze(z(1), axis=(0, 0, 2**70)), False,
    ),
    "squeeze, an axis past a C int before one out of range": (
        lambda: sr.squeeze((1,), (2**70, 5)), lambda: np.squeeze(z(1), axis=(2**70, 5)), False,
    ),
    "expand_dims, an axis out of range before one past a C int": (
        lambda: sr.expand_dims((1,), (5, 2**70)), lambda: np.expand_dims(z(1), (5, 2**70)), False,
    ),
    "expand_dims, an axis out of range before one from 2**31": (
        lambda: sr.expand_dims((1,), [5, 2**40]), lambda: np.expand_dims(z(1), [5, 2**40]), False,
    ),
    "expand_dims, an axis named twice and one past a C int": (
        lambda: sr.expand_dims((1,), (0, 0, 2**70)), lambda: np.expand_dims(z(1), (0, 0, 2**70)), False,
    ),
    "moveaxis, a source out of range before a destination past a C int": (
        lambda: sr.moveaxis((1, 2), (0, 5), (2**70, 1)), lambda: np.moveaxis(z(1, 2), (0, 5), (2**70, 1)), False,
    ),
    "moveaxis, a source named twice before a destination past a C int": (
        lambda: sr.moveaxis((1, 2), (0, 0), (2**70, 1)), lambda: np.moveaxis(z(1, 2), (0, 0), (2**70, 1)), False,
    ),
    "moveaxis, a source past a C int before a destination out of range": (
        lambda: sr.moveaxis((1, 2), (0, 2**70), (5, 1)), lambda: np.moveaxis(z(1, 2), (0, 2**70), (5, 1)), False,
    ),
    "moveaxis, a destination out of range before one from 2**31": (
        lambda: sr.moveaxis((1, 2), (0, 1), (5, 2**40)), lambda: np.moveaxis(z(1, 2), (0, 1), (5, 2**40)), False,
    ),
    "stack, shapes that differ before an axis past a C int": (
        lambda: sr.stack([(1,), (2,)], 2**40), lambda: np.stack([z(1), z(2)], 2**40), False,
    ),
    "stack, shapes that differ before a tuple as the axis": (
        lambda: sr.stack([(1,), (2,)], (0,)), lambda: np.stack([z(1), z(2)], (0,)), False,
    ),
    "stack, ranks that differ before an axis past a C int": (
        lambda: sr.stack([(1,), (1, 2)], 2**70), lambda: np.stack([z(1), z(1, 2)], 2**70), False,
    ),
    "stack, no arrays before an axis past a C int": (lambda: sr.stack([], 2**40), lambda: np.stack([], 2**40), False),
    "stack, one shape and an axis past a C int": (
        lambda: sr.stack([(1,), (1,)], 2**40), lambda: np.stack([z(1), z(1)], 2**40), False,
    ),
    "normalize_axes, an axis past a C int": (
        lambda: sr.normalize_axes((2**70,), 1), lambda: normalize_axis_tuple((2**70,), 1), False,
    ),
    "normalize_axes, an axis from 2**31": (
        lambda: sr.normalize_axes((2**40,), 1), lambda: normalize_axis_tuple((2**40,), 1), False,
    ),
    "normalize_axes, an axis out of range before one past a C int": (
        lambda: sr.normalize_axes((5, 2**70), 1), lambda: normalize_axis_tuple((5, 2**70), 1), False,
    ),
    "diff, a tuple as the axis on no axes": (
        lambda: sr.diff((), 1, (0,)), lambda: np.diff(z(), 1, axis=(0,)), False,
    ),
    "diff, a negative n before an axis past a C int": (
        lambda: sr.diff((3,), -1, 2**70), lambda: np.diff(z(3), -1, axis=2**70), False,
    ),
    "vecdot, a tuple as the axis on no axes": (
        lambda: sr.vecdot((), (), (0,)), lambda: np.vecdot(z(), z(), axis=(0,)), False,
    ),
    "vecdot, a tuple as the axis with a second operand of no axes": (
        lambda: sr.vecdot((3,), (), (0,)), lambda: np.vecdot(z(3), z(), axis=(0,)), False,
    ),
    "vecdot, an axis past a C int on no axes": (
        lambda: sr.vecdot((), (), 2**70), lambda: np.vecdot(z(), z(), axis=2**70), False,
    ),
    # swapaxes converts both axes before it brings either into range; repeat converts its counts first (#163).
    "swapaxes, an axis out of range before a float": (
        lambda: sr.swapaxes((3,), 2, 1.5), lambda: np.swapaxes(z(3), 2, 1.5), False,
    ),
    "swapaxes, an axis out of range before None": (
        lambda: sr.swapaxes((3,), 2, None), lambda: np.swapaxes(z(3), 2, None), False,
    ),
    "swapaxes, a float before an axis past a C int": (
        lambda: sr.swapaxes((3,), 1.5, 2**70), lambda: np.swapaxes(z(3), 1.5, 2**70), False,
    ),
    "swapaxes, an axis past a C int before a float": (
        lambda: sr.swapaxes((3,), 2**70, 1.5), lambda: np.swapaxes(z(3), 2**70, 1.5), False,
    ),
    "swapaxes, a float on no axes": (lambda: sr.swapaxes((), 0, 1.5), lambda: np.swapaxes(z(), 0, 1.5), False),
    "repeat, the count None beside an axis out of range": (
        lambda: sr.repeat((3,), None, 5), lambda: np.repeat(z(3), None, 5), False,
    ),
    "repeat, a float count beside an axis out of range": (
        lambda: sr.repeat((3,), 1.5, 5), lambda: np.repeat(z(3), 1.5, 5), False,
    ),
    # pad reads the widths, and refuses a negative one, before the mode and the array (#163).
    "pad, a negative width and a mode it does not have": (
        lambda: sr.pad((3,), -1, "foo"), lambda: np.pad(z(3), -1, "foo"), False,
    ),
    "pad, a negative width among pairs and a mode it does not have": (
        lambda: sr.pad((3,), ((1, 2), (3, -1)), "foo"), lambda: np.pad(z(3), ((1, 2), (3, -1)), "foo"), False,
    ),
    "pad, widths that do not fit and a mode it does not have": (
        lambda: sr.pad((3,), ((1, 2), (3, 4)), "foo"), lambda: np.pad(z(3), ((1, 2), (3, 4)), "foo"), False,
    ),
    "pad, a negative width beside an empty axis": (
        lambda: sr.pad((0, 1), (3, -1), "edge"), lambda: np.pad(z(0, 1), (3, -1), "edge"), False,
    ),
    # mean, std, var, average, nanstd and nanvar bring the axes into range before keepdims is converted (#163).
    **{
        f"{name}, an axis out of range beside keepdims={keepdims!r}": (
            lambda name=name, keepdims=keepdims: sr.reduce_shape(name, (2, 3), 2, keepdims),
            lambda name=name, keepdims=keepdims: getattr(np, name)(z(2, 3), axis=2, keepdims=keepdims), False,
        )
        for name in ("mean", "std", "var", "average", "nanstd", "nanvar")
        for keepdims in (np.True_, None, 1.5)
    },
    **{
        f"{name}, an axis past a C int beside keepdims=None": (
            lambda name=name: sr.reduce_shape(name, (2, 3), 2**70, None),
            lambda name=name: getattr(np, name)(z(2, 3), axis=2**70, keepdims=None), False,
        )
        for name in ("mean", "var", "average", "nanvar")
    },
    **{
        f"{name}, an axis named twice beside keepdims={keepdims!r}": (
            lambda name=name, keepdims=keepdims: sr.reduce_shape(name, (2, 3), (0, 0), keepdims),
            lambda name=name, keepdims=keepdims: getattr(np, name)(z(2, 3), axis=(0, 0), keepdims=keepdims), False,
        )
        for name in ("std", "var", "average", "nanstd", "nanvar", "mean")
        for keepdims in ((np.True_, None) if name != "mean" else (None,))
    },
    "var, an axis on no axes beside keepdims=None": (
        lambda: sr.reduce_shape("var", (), 0, None), lambda: np.var(z(), axis=0, keepdims=None), False,
    ),
    # NumPy 2.1 and 2.5 differ (#161).
    "expand_dims, a tuple subclass": (
        lambda: sr.expand_dims((2, 3), TupleOf((1,))), lambda: np.expand_dims(z(2, 3), TupleOf((1,))), True,
    ),
}


UNSUPPORTED = frozenset({
    'argmax, keepdims None',
    'argpartition, the keys of a dict',
    'average, an axis named twice beside keepdims=None',
    'average, an axis out of range beside keepdims=1.5',
    'average, an axis out of range beside keepdims=None',
    'average, an axis past a C int beside keepdims=None',
    'average, keepdims None',
    'broadcast_to, a set',
    'broadcast_to, only __index__',
    'concatenate, a NumPy float axis beside different ranks',
    'concatenate, a bool axis beside arrays with no axes',
    'concatenate, a float axis and no arrays',
    'concatenate, a float axis beside arrays with no axes',
    'concatenate, a text axis and no arrays',
    'count_nonzero, keepdims None and no axis',
    'count_nonzero, keepdims None over an axis',
    'diff, an axis with only __index__',
    'diff, n 0.0 on no axes',
    'diff, n a 1-d array of -1',
    'diff, n a 1-d array of 0',
    'diff, n a 1-d array of 1 and an axis out of range',
    'diff, n of two elements',
    'diff, n with only __index__',
    'diff, np.True_ as n',
    'expand_dims, a tuple subclass',
    'expand_dims, axes as bytes',
    'index, True in a slice',
    'index, a list with only __index__',
    'index, a range',
    'index, a range in a list',
    'index, a range in a tuple',
    'index, a range out of bounds',
    'index, an __index__ object past int64',
    'index, an int subclass past int64',
    'index, np.True_ in a slice',
    'like, a set',
    'max, an int subclass keepdims',
    'mean, a uint64 keepdims',
    'mean, an axis named twice beside keepdims=None',
    'mean, an axis out of range beside keepdims=1.5',
    'mean, an axis out of range beside keepdims=None',
    'mean, an axis past a C int beside keepdims=None',
    'mean, keepdims a 0-d bool array',
    'median, axes as a range',
    'median, keepdims None',
    'median, keepdims past a C int',
    'nanpercentile, a range of axes on an empty array',
    'nanquantile, keepdims None on an empty array',
    'nanquantile, keepdims past a C int on an empty array',
    'nanstd, an axis named twice beside keepdims=None',
    'nanstd, an axis out of range beside keepdims=1.5',
    'nanstd, an axis out of range beside keepdims=None',
    'nanvar, an axis named twice beside keepdims=None',
    'nanvar, an axis out of range beside keepdims=1.5',
    'nanvar, an axis out of range beside keepdims=None',
    'nanvar, an axis past a C int beside keepdims=None',
    'pad, a bool',
    'pad, a set',
    'pad, a set in a tuple',
    'pad, an int subclass past int64',
    'pad, bytes',
    'pad, only __index__',
    'pad, widths three deep',
    'partition, a 0-d bool array',
    'partition, a set',
    'partition, an object array',
    'partition, only __index__',
    'reduce, keepdims past intp',
    'reduce, keepdims=None before an axis past a C int',
    'repeat, a 0-d float array',
    'repeat, a Fraction',
    'repeat, a Fraction in a list',
    'repeat, a bytearray',
    'repeat, a bytearray of two',
    'repeat, a complex',
    'repeat, a float',
    'repeat, a float count beside an axis out of range',
    'repeat, a negative Fraction',
    'repeat, a negative float above -1',
    'repeat, a set',
    'repeat, an empty float array',
    'repeat, an iterator',
    'repeat, an object with __int__',
    'repeat, bytes',
    'repeat, bytes in a list',
    'repeat, bytes in a list that are no integer',
    'repeat, bytes that are no integer',
    'repeat, floats in a list',
    'repeat, inf',
    'repeat, nan',
    'repeat, nested counts',
    'repeat, only __index__',
    'repeat, the count None beside an axis out of range',
    'reshape, None',
    'reshape, a frozenset',
    'squeeze, axes as the keys of a dict',
    'std, an axis named twice beside keepdims=None',
    'std, an axis out of range beside keepdims=1.5',
    'std, an axis out of range beside keepdims=None',
    'sum, axes as a range',
    'sum, keepdims None',
    'sum, keepdims a 0-d integer array',
    'sum, keepdims past a C int',
    'sum, keepdims=None before an axis past a C int',
    'sum, np.True_ as the axis',
    'swapaxes, a float before an axis past a C int',
    'swapaxes, a float on no axes',
    'swapaxes, an axis out of range before a float',
    'swapaxes, an axis past a C int before a float',
    'tensordot, NumPy bools among the axes',
    'tensordot, NumPy bools in lists',
    'tensordot, a bool array of axes',
    'tensordot, a count with only __index__',
    'tensordot, axes with only __index__',
    'tensordot, np.True_ as the count',
    'tensordot, sets of axes',
    'tile, a 0-d float array of 1',
    'tile, a 0-d object array of 1',
    'tile, a Fraction of 1',
    'tile, a Fraction of 2',
    'tile, a float 1',
    'tile, a float 2',
    'tile, a float then a negative repetition',
    'tile, a negative float',
    'tile, a set',
    'tile, an array of 1 with axes',
    'tile, bytes',
    'tile, floats of 1 and an int',
    'tile, np.True_',
    'tile, only __index__',
    'transpose, the keys of a dict',
    'var, an axis named twice beside keepdims=None',
    'var, an axis on no axes beside keepdims=None',
    'var, an axis out of range beside keepdims=1.5',
    'var, an axis out of range beside keepdims=None',
    'var, an axis past a C int beside keepdims=None',
    # Tightened gate: arrays, uint64, np.bool_, overflowing control ints, lists in NumPy reductions,
    # ragged/empty pad widths, and nested/mixed/uint64/overflowing index lists.
    'argmax, an axis past a C int',
    'argpartition, an axis past a C int',
    'average, an axis named twice beside keepdims=np.True_',
    'average, an axis out of range beside keepdims=np.True_',
    'broadcast_to, a 1-d array',
    'concatenate, an axis of no axes beside arrays with no axes',
    'concatenate, an axis past a C int',
    'cumsum, a list of one axis past a C int',
    'cumsum, an axis past a C int',
    'diff, a negative n before an axis past a C int',
    'diff, an axis past intp',
    'diff, n 0 and an axis past a C int',
    'expand_dims, an array of axes',
    'expand_dims, an axis named twice and one past a C int',
    'expand_dims, an axis out of range before one from 2**31',
    'expand_dims, an axis out of range before one past a C int',
    'expand_dims, an axis past a C int',
    'index, a list of 2**63',
    'index, a list of 2**64 - 1',
    'index, a list of uint64 in a tuple',
    'index, a tuple in a tuple',
    'index, an int beside a uint64',
    'index, an int past intp',
    'index, an int past uint64',
    'index, integers and bools',
    'index, np.True_',
    'index, uint64s',
    'like, a 0-d array',
    'like, a size past intp',
    'max, an array of axes',
    'max, an axis out of range before one past a C int',
    'mean, a list of axes',
    'mean, an axis out of range before one past a C int',
    'mean, an axis out of range beside keepdims=np.True_',
    'mean, an axis past a C int',
    'median, a list of axes',
    'moveaxis, a destination out of range before one from 2**31',
    'moveaxis, a source named twice before a destination past a C int',
    'moveaxis, a source out of range before a destination past a C int',
    'moveaxis, a source past a C int before a destination out of range',
    'moveaxis, an array of axes',
    'nanmedian, a list of axes on a full array',
    'nanmedian, a list of axes on an empty array',
    'nanstd, an axis named twice beside keepdims=np.True_',
    'nanstd, an axis out of range beside keepdims=np.True_',
    'nanvar, an axis named twice beside keepdims=np.True_',
    'nanvar, an axis out of range beside keepdims=np.True_',
    'normalize_axes, an axis from 2**31',
    'normalize_axes, an axis out of range before one past a C int',
    'normalize_axes, an axis past a C int',
    'normalize_axis, an axis past a C int',
    'normalize_axis, an axis past intp',
    'pad, a 0-d array',
    'pad, a width past intp',
    'pad, an empty integer array',
    'pad, an empty list in a list',
    'pad, no widths',
    'pad, ragged pairs',
    'pad, ragged widths',
    'partition, an axis past a C int',
    'partition, kth past intp',
    'quantile, an array of axes',
    'reduce, a 0-d array',
    'reduce, a list of axes',
    'reduce, an axis out of range before one past a C int',
    'repeat, a 0-d array',
    'repeat, a count past intp',
    'repeat, a uint32 array',
    'repeat, a uint64 array',
    'repeat, a uint64 of 2**63 on an empty array',
    'repeat, a uint64 of 2**64 - 1',
    'repeat, a uint64 past int64 in a list',
    'repeat, a uint64 that fits',
    'repeat, an axis past a C int',
    'reshape, a size past intp',
    'reshape, an array',
    'squeeze, an axis named twice before one past a C int',
    'squeeze, an axis out of range before one past a C int',
    'squeeze, an axis past a C int',
    'squeeze, an axis past a C int before one out of range',
    'stack, an axis past a C int',
    'stack, no arrays before an axis past a C int',
    'stack, one shape and an axis past a C int',
    'stack, ranks that differ before an axis past a C int',
    'stack, shapes that differ before an axis past a C int',
    'std, an axis named twice beside keepdims=np.True_',
    'std, an axis out of range beside keepdims=np.True_',
    'sum, a list of axes',
    'sum, an axis named twice before one past a C int',
    'sum, an axis out of range before one from 2**31',
    'sum, an axis out of range before one past a C int',
    'sum, an axis out of range on no axes before one past a C int',
    'sum, an axis past a C int',
    'sum, an axis past a C int before one out of range',
    'sum, an axis past intp',
    'sum, keepdims np.True_',
    'swapaxes, an axis past a C int',
    'tensordot, 0-d arrays among the axes',
    'tensordot, an array of axes',
    'tensordot, an array of two lists of axes',
    'tile, a 0-d array',
    'tile, a count past intp',
    'tile, a count past intp on an empty array',
    'tile, a negative repetition and one past intp on an empty array',
    'tile, a negative repetition before one past intp',
    'tile, a uint64 of 2**63',
    'tile, a uint64 of 2**63 on an empty array',
    'tile, the same on an empty array of two axes',
    'transpose, an array of axes',
    'transpose, an axis past a C int',
    'var, an axis named twice beside keepdims=np.True_',
    'var, an axis out of range beside keepdims=np.True_',
    'var, an axis past a C int before one out of range',
    'vecdot, an axis past a C int on no axes',
})
"""The cases whose argument is of a form the rules do not support (docs/reference/arguments.md): each raises
`sr.UnsupportedArgument`, whatever NumPy does with it (#186)."""


@pytest.mark.parametrize("name", list(CASES))
def test_the_rule_answers_as_numpy(name: str) -> None:
    rule, numpy, older_differ = CASES[name]
    if name in UNSUPPORTED:
        with pytest.raises(sr.UnsupportedArgument):
            rule()
        return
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
        if isinstance(answer, sr.Unknown) and older_differ:
            answer = answer.likely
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


def test_nanargmax_nanargmin_ravel_axis_matches_numpy() -> None:
    """`axis=-2**31` ravels bool/int/uint arrays, raises AxisError for float/complex, and ValueError when empty."""
    for name in ("nanargmax", "nanargmin"):
        fn = getattr(np, name)
        for empty in ((0,), (2, 0)):
            for kd in (False, True):
                ans = sr.reduce_shape(name, empty, RAVEL, keepdims=kd)
                assert isinstance(ans, sr.Refused) and ans.refusal.kind == "reduce-empty"
                assert ans.refusal.raises == "ValueError"
                for dt in (np.bool_, np.int64, np.float64, np.complex128):
                    with pytest.raises(ValueError):
                        fn(np.zeros(empty, dtype=dt), axis=RAVEL, keepdims=kd)
        for shape, expected in (((), ()), ((2, 3), ())):
            for kd in (False, True):
                want = (1,) * len(shape) if kd else expected
                ans = sr.reduce_shape(name, shape, RAVEL, keepdims=kd)
                assert isinstance(ans, sr.Unknown) and ans.likely == sr.Known(want)
                for dt in (np.bool_, np.int64, np.uint64):
                    assert fn(np.zeros(shape, dtype=dt), axis=RAVEL, keepdims=kd).shape == want
                for dt in (np.float64, np.complex128):
                    with pytest.raises(np.exceptions.AxisError):
                        fn(np.zeros(shape, dtype=dt), axis=RAVEL, keepdims=kd)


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


def test_a_large_count_of_tensordot_builds_no_lists() -> None:
    # A rule is asked before any array exists: a count past either rank is refused at once (#146).
    answer = sr.tensordot((2, 2), (2, 2), 2**30)
    assert isinstance(answer, sr.Refused) and answer.refusal.kind == "axis-out-of-range"
    assert answer.refusal.axis == -(2**30) and "first operand" in answer.refusal.message
    with pytest.raises(sr.UnsupportedArgument):
        sr.tensordot((2, 2), (2, 2), 2**62)


def test_function_shape_matches_an_integer_setting_only_with_an_integer() -> None:
    # NumPy raises TypeError for `axis=0.0` and `axis=False`: neither is the rule found with `axis=0` (#146).
    taken = sr.function_shape("numpy.take", (3, 4), (2,), settings={"axis": 0})
    assert taken.likely == sr.Known((2, 4))
    assert sr.function_shape("numpy.take", (3, 4), (2,), settings={"axis": np.int64(0)}) == taken
    for axis in (0.0, False, np.False_):
        answer = sr.function_shape("numpy.take", (3, 4), (2,), settings={"axis": axis})
        assert isinstance(answer, sr.Unknown) and answer.likely is None, axis


def test_a_numpy_bool_keepdims_is_unsupported() -> None:
    for name in ("sum", "median", "var", "std", "mean"):
        with pytest.raises(sr.UnsupportedArgument, match="keepdims must be a Python bool"):
            sr.reduce_shape(name, (2, 3), 0, np.True_)


def test_normalize_axes_refuses_an_axis_past_a_c_int_at_the_gate() -> None:
    for axis in (2**31, -(2**31) - 1, 2**40, 2**70):
        with pytest.raises(sr.UnsupportedArgument):
            sr.normalize_axes((axis,), 1)
        with pytest.raises(sr.UnsupportedArgument):
            sr.normalize_axis(axis, 1)


def test_a_negative_width_is_refused_before_the_mode_and_the_empty_axis() -> None:
    # NumPy's ValueError for each is "index can't contain negative values" (#163).
    for answer in (sr.pad((3,), -1, "foo"), sr.pad((0, 1), (3, -1), "edge"), sr.pad((3,), ((1, 2), (3, -1)), "foo")):
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "pad-width", answer
        assert "negative" in answer.refusal.message


def test_a_width_that_may_be_negative_leaves_the_mode_and_the_empty_axis_in_doubt() -> None:
    # NumPy refuses a negative width before it looks up the mode or reads an empty axis (#163): at n = 0 here.
    for answer, kind in (
        (sr.pad((0, 1), (3, "n-1"), "edge"), "pad-empty-axis"),
        (sr.pad((3,), "n-1", "foo"), "pad-mode"),
    ):
        assert isinstance(answer, sr.Unknown) and "may be negative" in answer.reason
        assert isinstance(answer.likely, sr.Refused) and answer.likely.refusal.kind == kind
    assert sr.pad((0, 1), (3, "n"), "edge").refusal.kind == "pad-empty-axis"  # type: ignore[union-attr]
    assert sr.pad((3,), "n", "foo").refusal.kind == "pad-mode"  # type: ignore[union-attr]


def test_like_and_broadcast_to_take_one_form_as_whole_shape() -> None:
    # A single PolyForm or ANY passes NEW_SHAPE and works as a 1-axis shape, matching reshape (#189).
    n = sr.dim("n")
    assert sr.like((2,), n) == sr.Known((n,))
    assert sr.like((2,), sr.ANY) == sr.Known((sr.ANY,))
    assert sr.broadcast_to((1,), n) == sr.Known((n,))
    assert sr.broadcast_to((1,), sr.ANY) == sr.Known((sr.ANY,))
    refused = sr.library("torch").broadcast_to((1,), n)
    assert isinstance(refused, sr.Refused) and refused.refusal.kind == "shape-not-a-tuple"


def test_facts_must_be_facts_at_integer_sizes() -> None:
    # Issue #334 item 1: every rule that takes `facts=` checks it at integer sizes too, including fast paths.
    mask = sr.Mask((2,), 1)
    calls: list[tuple[str, Any]] = [
        ("arg_reduce", lambda: sr.arg_reduce((3,), 0, facts=1)),  # type: ignore[arg-type]
        ("argpartition", lambda: sr.argpartition((3,), 0, facts=1)),  # type: ignore[arg-type]
        ("argwhere", lambda: sr.argwhere(mask, facts=1)),  # type: ignore[arg-type]
        ("broadcast (2)", lambda: sr.broadcast((3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("broadcast (3)", lambda: sr.broadcast((3,), (3,), (1,), facts=1)),  # type: ignore[arg-type]
        ("broadcast_arrays", lambda: sr.broadcast_arrays((3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("broadcast_pair", lambda: sr.broadcast_pair(3, 3, facts=1)),  # type: ignore[arg-type]
        ("broadcast_to", lambda: sr.broadcast_to((1,), (3,), facts=1)),  # type: ignore[arg-type]
        ("clip", lambda: sr.clip((3,), (3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("column_stack", lambda: sr.column_stack([(3,), (3,)], facts=1)),  # type: ignore[arg-type]
        ("concatenate", lambda: sr.concatenate([(3,), (3,)], facts=1)),  # type: ignore[arg-type]
        ("cumulative", lambda: sr.cumulative((3,), 0, facts=1)),  # type: ignore[arg-type]
        ("diff", lambda: sr.diff((3,), facts=1)),  # type: ignore[arg-type]
        ("dot", lambda: sr.dot((3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("dstack", lambda: sr.dstack([(3,), (3,)], facts=1)),  # type: ignore[arg-type]
        ("expand_dims", lambda: sr.expand_dims((3,), 0, facts=1)),  # type: ignore[arg-type]
        ("flatnonzero", lambda: sr.flatnonzero(mask, facts=1)),  # type: ignore[arg-type]
        ("function_shape", lambda: sr.function_shape("numpy.kron", (2, 2), (2, 2), facts=1)),  # type: ignore[arg-type]
        ("hstack", lambda: sr.hstack([(3,), (3,)], facts=1)),  # type: ignore[arg-type]
        ("index (int)", lambda: sr.index((3,), 0, facts=1)),  # type: ignore[arg-type]
        ("index (slice)", lambda: sr.index((3, 4), (slice(0, 2), 0), facts=1)),  # type: ignore[arg-type]
        ("inner", lambda: sr.inner((3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("like", lambda: sr.like((3,), facts=1)),  # type: ignore[arg-type]
        ("match_pair", lambda: sr.match_pair(3, 3, facts=1)),  # type: ignore[arg-type]
        ("match_shapes", lambda: sr.match_shapes({"x": (3,)}, {"x": (3,)}, facts=1)),  # type: ignore[arg-type]
        ("matmul", lambda: sr.matmul((3, 3), (3, 3), facts=1)),  # type: ignore[arg-type]
        ("moveaxis", lambda: sr.moveaxis((2, 3), 0, 1, facts=1)),  # type: ignore[arg-type]
        ("nonzero", lambda: sr.nonzero(mask, facts=1)),  # type: ignore[arg-type]
        ("outer", lambda: sr.outer((3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("pad", lambda: sr.pad((3,), 1, facts=1)),  # type: ignore[arg-type]
        ("partition", lambda: sr.partition((3,), 0, facts=1)),  # type: ignore[arg-type]
        ("reduce", lambda: sr.reduce((3,), 0, facts=1)),  # type: ignore[arg-type]
        ("reduce_shape", lambda: sr.reduce_shape("sum", (3,), 0, facts=1)),  # type: ignore[arg-type]
        ("repeat", lambda: sr.repeat((3,), 2, facts=1)),  # type: ignore[arg-type]
        ("reshape", lambda: sr.reshape((6,), (2, 3), facts=1)),  # type: ignore[arg-type]
        ("searchsorted", lambda: sr.searchsorted((3,), (2,), facts=1)),  # type: ignore[arg-type]
        ("slice_length", lambda: sr.slice_length(5, slice(0, 3), facts=1)),  # type: ignore[arg-type]
        ("squeeze", lambda: sr.squeeze((1, 3), facts=1)),  # type: ignore[arg-type]
        ("stack", lambda: sr.stack([(3,), (3,)], facts=1)),  # type: ignore[arg-type]
        ("swapaxes", lambda: sr.swapaxes((2, 3), 0, 1, facts=1)),  # type: ignore[arg-type]
        ("tensordot", lambda: sr.tensordot((2, 3), (3, 4), 1, facts=1)),  # type: ignore[arg-type]
        ("tile", lambda: sr.tile((3,), 2, facts=1)),  # type: ignore[arg-type]
        ("transpose", lambda: sr.transpose((2, 3), facts=1)),  # type: ignore[arg-type]
        ("vecdot", lambda: sr.vecdot((3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("vstack", lambda: sr.vstack([(3,), (3,)], facts=1)),  # type: ignore[arg-type]
        ("where", lambda: sr.where((3,), (3,), (3,), facts=1)),  # type: ignore[arg-type]
        ("diverge", lambda: sr.diverge("numpy", "torch", "broadcast", (3,), facts=1)),  # type: ignore[arg-type]
        (
            "diverge_chain",
            lambda: sr.diverge_chain(
                "numpy", "torch", sr.chains.Chain({"x": (3,)}, [sr.chains.Step("transpose", sr.chains.Ref("x"))]),
                facts=1,  # type: ignore[arg-type]
            ),
        ),
    ]
    import inspect

    covered = {label.split()[0] for label, _ in calls}
    public_with_facts = {
        name for name in sr.__all__
        if inspect.isfunction(getattr(sr, name)) and "facts" in inspect.signature(getattr(sr, name)).parameters
    } - {"repairs", "repair_graph", "requires", "synthesize_adapter"}
    assert public_with_facts <= covered, sorted(public_with_facts - covered)
    for _label, call in calls:
        with pytest.raises(TypeError, match="Facts"):
            call()


def test_axis_none_on_the_six_rules() -> None:
    # Issue #334 item 2 (with Option (c) for unmeasured non-NumPy raises entries).
    expected_refusals: dict[str, dict[str, tuple[str, str]]] = {
        "numpy": {
            "stack": ("axis-not-integer", "TypeError"),
            "expand_dims": ("axis-not-integer", "TypeError"),
            "moveaxis": ("axis-not-integer", "TypeError"),
            "swapaxes": ("axis-not-integer", "TypeError"),
            "diff": ("axis-not-integer", "TypeError"),
            "vecdot": ("axis-not-integer", "TypeError"),
        },
        "torch": {
            "stack": ("axis-not-integer", "Exception"),
            "expand_dims": ("axis-not-integer", "TypeError"),
            "moveaxis": ("moveaxis-alike", "Exception"),
            "swapaxes": ("axis-not-integer", "Exception"),
            "diff": ("axis-not-integer", "Exception"),
            "vecdot": ("axis-not-integer", "Exception"),
        },
        "jax": {
            "stack": ("axis-not-integer", "Exception"),
            "expand_dims": ("axis-not-integer", "Exception"),
            "moveaxis": ("axis-not-integer", "Exception"),
            "swapaxes": ("axis-not-integer", "Exception"),
            "diff": ("axis-not-integer", "Exception"),
            "vecdot": ("axis-not-integer", "Exception"),
        },
        "mlx": {
            "expand_dims": ("axis-not-integer", "Exception"),
            "moveaxis": ("moveaxis-one-axis", "TypeError"),
            "swapaxes": ("axis-not-integer", "Exception"),
            "diff": ("axis-not-integer", "Exception"),
            "vecdot": ("axis-not-integer", "Exception"),
        },
        "array-api-strict": {
            "stack": ("axis-not-integer", "Exception"),
            "expand_dims": ("axis-not-integer", "Exception"),
            "moveaxis": ("axis-not-integer", "Exception"),
            "diff": ("axis-not-integer", "Exception"),
            "vecdot": ("axis-not-integer", "Exception"),
        },
    }
    for name in ("numpy", "torch", "jax", "mlx", "array-api-strict"):
        dialect = sr.library(name)
        calls = {
            "stack": dialect.stack([(2, 3), (2, 3)], None),  # type: ignore[arg-type]
            "expand_dims": dialect.expand_dims((2, 3), None),  # type: ignore[arg-type]
            "moveaxis": dialect.moveaxis((2, 3), None, 0),  # type: ignore[arg-type]
            "swapaxes": dialect.swapaxes((2, 3), None, 0),  # type: ignore[arg-type]
            "diff": dialect.diff((2, 3), axis=None),  # type: ignore[arg-type]
            "vecdot": dialect.vecdot((2, 3), (2, 3), axis=None),  # type: ignore[arg-type]
        }
        if name == "mlx":
            assert calls["stack"] == dialect.stack([(2, 3), (2, 3)], 0) == sr.Known((2, 2, 3))
        if name == "array-api-strict":
            assert isinstance(calls["swapaxes"], sr.Unknown)
        for rule, (kind, raises) in expected_refusals[name].items():
            answer = calls[rule]
            assert isinstance(answer, sr.Refused), (name, rule, answer)
            assert (answer.refusal.kind, answer.refusal.raises) == (kind, raises), (name, rule, answer.refusal)
    # JAX x64 agrees with default JAX.
    jax64 = sr.library("jax", x64=True)
    for answer in (
        jax64.stack([(2, 3)], None),  # type: ignore[arg-type]
        jax64.expand_dims((2, 3), None),  # type: ignore[arg-type]
        jax64.moveaxis((2, 3), None, 0),  # type: ignore[arg-type]
        jax64.swapaxes((2, 3), None, 0),  # type: ignore[arg-type]
        jax64.diff((2, 3), axis=None),  # type: ignore[arg-type]
        jax64.vecdot((2, 3), (2, 3), axis=None),  # type: ignore[arg-type]
    ):
        assert isinstance(answer, sr.Refused)
        assert (answer.refusal.kind, answer.refusal.raises) == ("axis-not-integer", "Exception")
    # torch moveaxis with both None also refuses instead of raising TypeError.
    both_none = sr.library("torch").moveaxis((2, 3), None, None)  # type: ignore[arg-type]
    assert isinstance(both_none, sr.Refused) and both_none.refusal.kind == "axis-not-integer"
    # NumPy ordering preserved.
    assert sr.stack([(2,), (3,)], None).refusal.kind == "stack-mismatch"  # type: ignore[arg-type,union-attr]
    assert sr.moveaxis((2, 3), 5, None).refusal.kind == "axis-out-of-range"  # type: ignore[arg-type,union-attr]
    assert sr.moveaxis((2, 3), None, 5).refusal.kind == "axis-not-integer"  # type: ignore[arg-type,union-attr]
    assert sr.diff((), n=0, axis=None) == sr.Known(())  # type: ignore[arg-type]
    assert sr.diff((), n=1, axis=None).refusal.kind == "diff-scalar"  # type: ignore[arg-type,union-attr]
    assert sr.vecdot((), (), axis=None).refusal.kind == "vecdot-scalar"  # type: ignore[arg-type,union-attr]


def test_numpy_int_control_arguments() -> None:
    from shaperules import cases, dims, layout
    from tests import typing_client

    typing_client.main()
    i0, i1, i2, i3 = np.int64(0), np.int64(1), np.int64(2), np.int64(3)
    assert sr.normalize_axis(i1, i3) == 1 and type(sr.normalize_axis(i1, i3)) is int
    assert sr.normalize_axes((i0, i2), i3) == (0, 2) and all(
        type(a) is int for a in sr.normalize_axes((i0, i2), i3)  # type: ignore[union-attr]
    )
    assert sr.normalize_axes(None, i3) == (0, 1, 2)
    assert sr.partition((5,), [i1, i2], axis=i0) == sr.Known((5,))
    assert sr.argpartition((5,), [i1, i2], axis=i0) == sr.Known((5,))
    assert layout.transpose(layout.c_order((3,)), i0).unwrap().shape == (3,)
    assert dims.at_least(5, i2) is True
    assert dims.at_most(2, i2) is True
    assert str(cases.divides("n", i2)) == "n % 2 == 0"

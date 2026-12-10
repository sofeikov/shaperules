"""Arguments NumPy refuses or reads another way: the rules answer each as NumPy does (#125, #146).

Each case calls a rule and the NumPy function it models on the same arguments, and holds the rule's answer to
NumPy's: the shape NumPy gives, or a refusal of the class NumPy raises. An argument of a kind no rule reads raises
`TypeError` from the rule, as from NumPy. NumPy only: these are cheap calls on tiny arrays.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.lib.array_utils import normalize_axis_index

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
    "reshape, None": (lambda: sr.reshape((2, 3), None), lambda: z(2, 3).reshape(None), False),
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
    "nanargmax, the ravel axis": (
        lambda: sr.reduce_shape("nanargmax", (2, 3), RAVEL), lambda: np.nanargmax(z(2, 3), RAVEL), False,
    ),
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


def test_a_large_count_of_tensordot_builds_no_lists() -> None:
    # A rule is asked before any array exists: a count past either rank is refused at once (#146).
    answer = sr.tensordot((2, 2), (2, 2), 2**62)
    assert isinstance(answer, sr.Refused) and answer.refusal.kind == "axis-out-of-range"
    assert answer.refusal.axis == -(2**62) and "first operand" in answer.refusal.message


def test_function_shape_matches_an_integer_setting_only_with_an_integer() -> None:
    # NumPy raises TypeError for `axis=0.0` and `axis=False`: neither is the rule found with `axis=0` (#146).
    taken = sr.function_shape("numpy.take", (3, 4), (2,), settings={"axis": 0})
    assert taken.likely == sr.Known((2, 4))
    assert sr.function_shape("numpy.take", (3, 4), (2,), settings={"axis": np.int64(0)}) == taken
    for axis in (0.0, False, np.False_):
        answer = sr.function_shape("numpy.take", (3, 4), (2,), settings={"axis": axis})
        assert isinstance(answer, sr.Unknown) and answer.likely is None, axis


def test_a_numpy_bool_keepdims_depends_on_the_version() -> None:
    # NumPy 2.1 and 2.2 read np.True_ as an integer where they convert keepdims to one; 2.3 refuses it.
    answer = sr.reduce_shape("sum", (2, 3), 0, np.True_)
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused)
    assert answer.likely.refusal.raises == "TypeError"
    assert sr.reduce_shape("median", (2, 3), 0, np.True_) == sr.Known((1, 3))

"""Every spelling of every argument slot of the NumPy rules, held against NumPy's own call.

Each slot that takes an integer, a sequence of integers, an axis or axes, a shape, a count, a width, `kth` or
`keepdims` is given every spelling of `tests/matrices.py`: a Python int, each NumPy integer type, 0-d and 1-d arrays
of integers, uint64, bools and floats, empty arrays, bools, floats, `None`, text, bytes, a `range`, a set, dict keys,
an int subclass, an `IntEnum`, objects with only `__index__` or `__int__`, and the limits of a C int, an intp and a
uint64 on both sides. The rule's answer must be NumPy's: the shape it gives, the class it raises, never an exception
from inside the rule but the `TypeError` NumPy raises too (`matrices.compare`).

The families that fail today are in `KNOWN`, each with its issue, and the documented differences in `DESIGN`.
NumPy only; the calls are on tiny arrays, about 56,000 of them in under a second. A spelling of a size NumPy would
allocate for, or loop over, is given only where the result is empty or a view (`Slot.big`).
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from numpy.lib.array_utils import normalize_axis_index, normalize_axis_tuple

import shaperules as sr

from .matrices import Known_, as_shape, compare, held, numpy_answer, rule_answer, shaped, spellings


def z(*shape: int) -> np.ndarray[Any, Any]:
    return np.zeros(shape)


@dataclass(frozen=True)
class Slot:
    """One argument slot of one rule in one setting: `ask(v)` asks the rule, `numpy(v)` makes NumPy's call."""

    rule: str
    name: str
    values: tuple[int, ...]
    """The small values each spelling writes; the limits and the spellings of no integer come on top."""
    ask: Callable[[Any], Any]
    numpy: Callable[[Any], Any]
    big: bool = True
    """Whether a size NumPy may allocate for or loop over is given: not where the result would have elements."""
    text: bool = True
    """Whether text is given: not where the rule reads text as a formula of sizes, which NumPy never does."""
    answers: bool = True
    """Whether NumPy answers some spelling: not where the call has a second fault, an empty axis reduced."""


QUANTILES = {"quantile": 0.5, "percentile": 50, "nanquantile": 0.5, "nanpercentile": 50}


def reduction(name: str) -> Callable[..., Any]:
    function = getattr(np, name)
    if name in QUANTILES:
        q = QUANTILES[name]
        return lambda a, **keywords: function(a, q, **keywords)
    return function  # type: ignore[no-any-return]


def reduction_slots(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any]) -> list[Slot]:
    """The axis and `keepdims` of a reduction, on an array with elements and on one without."""
    out = []
    for s in ((2, 3), (0, 3)):
        out.append(Slot(
            rule, f"axis on {s}", (0, 1, -1), lambda v, s=s: ask(s, v), lambda v, s=s: numpy(z(*s), axis=v),
            answers=0 not in s,
        ))
    for s, axis in (((2, 3), 0), ((2, 3), None), ((0, 3), 0)):
        out.append(Slot(
            rule, f"keepdims, axis {axis} on {s}", (0, 1),
            lambda v, s=s, a=axis: ask(s, a, v), lambda v, s=s, a=axis: numpy(z(*s), axis=a, keepdims=v),
            answers=0 not in s,
        ))
    return out


def partition_slots(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any]) -> list[Slot]:
    return [
        Slot(rule, "kth on (3,)", (0, 2, -1), lambda v: ask((3,), v), lambda v: numpy(z(3), v)),
        Slot(rule, "kth on (0,)", (0, 1), lambda v: ask((0,), v), lambda v: numpy(z(0), v)),
        Slot(rule, "first kth of [v, 1] on (3,)", (0, 2), lambda v: ask((3,), [v, 1]), lambda v: numpy(z(3), [v, 1])),
        Slot(rule, "axis on (2, 3)", (0, 1, -1), lambda v: ask((2, 3), 0, v), lambda v: numpy(z(2, 3), 0, v)),
    ]


def slots() -> list[Slot]:
    out: list[Slot] = []
    for name in sr.reduce_shape_names():
        out += reduction_slots(
            f"reduce_shape:{name}", lambda *a, name=name: sr.reduce_shape(name, *a), reduction(name)
        )
    out += reduction_slots("reduce", sr.reduce, np.sum)
    out += reduction_slots("arg_reduce", sr.arg_reduce, np.argmin)
    out += partition_slots("partition", sr.partition, np.partition)
    out += partition_slots("argpartition", sr.argpartition, np.argpartition)
    a23, a234 = z(2, 3), z(2, 3, 4)
    return out + [
        Slot("squeeze", "axis on (1, 3)", (0, -2, 1),
             lambda v: sr.squeeze((1, 3), v), lambda v: np.squeeze(z(1, 3), v)),
        Slot("squeeze", "axis on (1, 1)", (0, 1), lambda v: sr.squeeze((1, 1), v), lambda v: np.squeeze(z(1, 1), v)),
        Slot("expand_dims", "axis on (2, 3)", (0, 2, -1, 3),
             lambda v: sr.expand_dims((2, 3), v), lambda v: np.expand_dims(a23, v)),
        Slot("moveaxis", "source on (2, 3, 4)", (0, 2, -1),
             lambda v: sr.moveaxis((2, 3, 4), v, 0), lambda v: np.moveaxis(a234, v, 0)),
        Slot("moveaxis", "destination on (2, 3, 4)", (0, 2, -1),
             lambda v: sr.moveaxis((2, 3, 4), 0, v), lambda v: np.moveaxis(a234, 0, v)),
        Slot("swapaxes", "axis1 on (2, 3)", (0, 1, -1),
             lambda v: sr.swapaxes((2, 3), v, 0), lambda v: np.swapaxes(a23, v, 0)),
        Slot("swapaxes", "axis2 on (2, 3)", (0, 1, -1),
             lambda v: sr.swapaxes((2, 3), 0, v), lambda v: np.swapaxes(a23, 0, v)),
        Slot("transpose", "axes on (3,)", (0, -1), lambda v: sr.transpose((3,), v), lambda v: np.transpose(z(3), v)),
        Slot("transpose", "first of (v, 0) on (2, 3)", (1, -1),
             lambda v: sr.transpose((2, 3), (v, 0)), lambda v: np.transpose(a23, (v, 0))),
        Slot("concatenate", "axis of two (2, 3)", (0, 1, -1),
             lambda v: sr.concatenate([(2, 3), (2, 3)], v), lambda v: np.concatenate([a23, a23], v)),
        Slot("stack", "axis of two (2,)", (0, 1, -1),
             lambda v: sr.stack([(2,), (2,)], v), lambda v: np.stack([z(2), z(2)], v)),
        Slot("cumulative", "axis on (2, 3)", (0, 1, -1),
             lambda v: sr.cumulative((2, 3), v), lambda v: np.cumsum(a23, v)),
        # np.diff loops n times.
        Slot("diff", "n on (3,)", (0, 1, 2), lambda v: sr.diff((3,), v), lambda v: np.diff(z(3), v), big=False),
        Slot("diff", "axis on (2, 3)", (0, 1, -1), lambda v: sr.diff((2, 3), 1, v), lambda v: np.diff(a23, 1, v)),
        Slot("repeat", "count on (3,)", (0, 2), lambda v: sr.repeat((3,), v), lambda v: np.repeat(z(3), v),
             big=False, text=False),
        Slot("repeat", "count on (0,)", (0, 2), lambda v: sr.repeat((0,), v), lambda v: np.repeat(z(0), v), text=False),
        Slot("repeat", "first count of [v, 1, 1] on (3,)", (0, 2),
             lambda v: sr.repeat((3,), [v, 1, 1]), lambda v: np.repeat(z(3), [v, 1, 1]), big=False, text=False),
        Slot("repeat", "axis on (2, 3)", (0, 1, -1), lambda v: sr.repeat((2, 3), 2, v), lambda v: np.repeat(a23, 2, v)),
        Slot("tile", "reps on (3,)", (0, 1, 2), lambda v: sr.tile((3,), v), lambda v: np.tile(z(3), v),
             big=False, text=False),
        Slot("tile", "reps on (0,)", (0, 1, 2), lambda v: sr.tile((0,), v), lambda v: np.tile(z(0), v), text=False),
        Slot("tile", "first of (v, 1) on (3,)", (1, 2),
             lambda v: sr.tile((3,), (v, 1)), lambda v: np.tile(z(3), (v, 1)),
             big=False, text=False),
        Slot("tile", "first of (v, 1) on (0,)", (1, 2),
             lambda v: sr.tile((0,), (v, 1)), lambda v: np.tile(z(0), (v, 1)),
             text=False),
        Slot("pad", "width on (3,)", (0, 1, 2), lambda v: sr.pad((3,), v), lambda v: np.pad(z(3), v),
             big=False, text=False),
        Slot("pad", "first of (v, 1) on (3,)", (0, 1), lambda v: sr.pad((3,), (v, 1)), lambda v: np.pad(z(3), (v, 1)),
             big=False, text=False),
        Slot("pad", "(v, v) on the last axis of (0, 3)", (0, 1),
             lambda v: sr.pad((0, 3), ((0, 0), (v, v))), lambda v: np.pad(z(0, 3), ((0, 0), (v, v))), text=False),
        Slot("reshape", "newshape on (6,)", (6, -1), lambda v: sr.reshape((6,), v), lambda v: np.reshape(z(6), v),
             text=False),
        Slot("reshape", "first of (v, 3) on (6,)", (2, -1),
             lambda v: sr.reshape((6,), (v, 3)), lambda v: np.reshape(z(6), (v, 3)), text=False),
        Slot("reshape", "last of (0, v) on (0,)", (0, 2, -1),
             lambda v: sr.reshape((0,), (0, v)), lambda v: np.reshape(z(0), (0, v)), text=False),
        Slot("broadcast_to", "target of (1,)", (3, 0),
             lambda v: sr.broadcast_to((1,), v), lambda v: np.broadcast_to(z(1), v), text=False),
        Slot("broadcast_to", "first of (v, 2) of (1,)", (2, 0),
             lambda v: sr.broadcast_to((1,), (v, 2)), lambda v: np.broadcast_to(z(1), (v, 2)), text=False),
        # `empty_like` converts the shape as `zeros_like` does, and allocates no more than it must.
        Slot("like", "new_shape of (3,)", (2, 0), lambda v: sr.like((3,), v), lambda v: np.empty_like(z(3), shape=v),
             big=False, text=False),
        Slot("like", "last of (0, v) of (3,)", (0, 2),
             lambda v: sr.like((3,), (0, v)), lambda v: np.empty_like(z(3), shape=(0, v)), text=False),
        # np.tensordot makes a list of `count` axes, and the rule does for some spellings.
        Slot("tensordot", "count of (2, 2) and (2, 2)", (0, 1, 2),
             lambda v: sr.tensordot((2, 2), (2, 2), v), lambda v: np.tensordot(z(2, 2), z(2, 2), v), big=False),
        Slot("tensordot", "first of (v, 0) of (2, 3) and (3, 4)", (1, -1),
             lambda v: sr.tensordot((2, 3), (3, 4), (v, 0)), lambda v: np.tensordot(a23, z(3, 4), (v, 0))),
        Slot("tensordot", "([v], [0]) of (2, 3) and (3, 4)", (1, -1),
             lambda v: sr.tensordot((2, 3), (3, 4), ([v], [0])), lambda v: np.tensordot(a23, z(3, 4), ([v], [0]))),
        Slot("vecdot", "axis of (2, 3) and (2, 3)", (-1, 1, 0),
             lambda v: sr.vecdot((2, 3), (2, 3), v), lambda v: np.vecdot(a23, a23, axis=v)),
        Slot("normalize_axis", "axis of rank 2", (0, 1, -1),
             lambda v: as_shape(sr.normalize_axis(v, 2)), lambda v: shaped((normalize_axis_index(v, 2) + 1,))),
        Slot("normalize_axes", "axes of rank 2", (0, 1, -1),
             lambda v: as_shape(sr.normalize_axes(v, 2)),
             lambda v: shaped(tuple(axis + 1 for axis in normalize_axis_tuple(v, 2)))),
        Slot("index", "key on (3,)", (0, -1, 2), lambda v: sr.index((3,), v), lambda v: z(3)[v]),
        Slot("index", "first of (v, 0) on (3, 4)", (0, -1),
             lambda v: sr.index((3, 4), (v, 0)), lambda v: z(3, 4)[v, 0]),
        Slot("index", "[v] on (3,)", (0, -1), lambda v: sr.index((3,), [v]), lambda v: z(3)[[v]]),
        Slot("index", "slice start on (3,)", (0, 1, -1),
             lambda v: sr.index((3,), slice(v, None)), lambda v: z(3)[slice(v, None)]),
        Slot("index", "slice step on (3,)", (1, -1, 2),
             lambda v: sr.index((3,), slice(None, None, v)), lambda v: z(3)[slice(None, None, v)]),
        Slot("broadcast", "an operand beside (3,)", (3, 1),
             lambda v: sr.broadcast(v, (3,)), lambda v: shaped(np.broadcast_shapes(v, (3,))), text=False),
        Slot("broadcast", "the size of (v,) beside (3,)", (3, 1),
             lambda v: sr.broadcast((v,), (3,)), lambda v: shaped(np.broadcast_shapes((v,), (3,))), text=False),
    ]


SLOTS = slots()
RULES = sorted({slot.rule for slot in SLOTS})


def has_text(value: object) -> bool:
    return isinstance(value, str) or isinstance(value, tuple | list) and any(isinstance(v, str) for v in value)


def failures(rule: str) -> dict[str, str]:
    """Each case of `rule` whose answer is not NumPy's, named `slot | spelling`, and why."""
    out: dict[str, str] = {}
    for slot in SLOTS:
        if slot.rule != rule:
            continue
        # A slot whose every spelling NumPy refuses holds nothing: the harness calls NumPy wrongly.
        answered = False
        for spelling in spellings(slot.values):
            if spelling.big and not slot.big:
                continue
            if not slot.text and has_text(spelling.make()):
                continue
            # Each call is given a value of its own.
            real = numpy_answer(lambda s=slot, v=spelling: s.numpy(v.make()))
            answered = answered or not isinstance(real, BaseException)
            why = compare(rule_answer(lambda s=slot, v=spelling: s.ask(v.make())), real)
            if why is not None:
                out[f"{slot.name} | {spelling.name}"] = why
        if slot.answers and not answered:
            out[f"{slot.name} | every spelling"] = "NumPy refuses every spelling"
    return out


REDUCTIONS = ("reduce", "arg_reduce", *(f"reduce_shape:{name}" for name in sr.reduce_shape_names()))


def every(
    rules: Iterable[str], pattern: str, issue: str, numpy: str = "all", strict: bool = True, why: str = "*"
) -> list[Known_]:
    return [Known_(rule, pattern, issue, numpy, strict, why) for rule in rules]


DESIGN: list[Known_] = [
    # docs/internals/limitations.md: an axis is an integer, and a bool, Python's or NumPy's, is refused with TypeError
    # by every rule, also where NumPy reads it as 0 or 1 (and NumPy 2.1 reads NumPy's bools so in more functions);
    # `diff` takes a bool as its `n` too.
    *(
        Known_(rule, f"{slot} | *{value}*", "limitations: a bool axis", strict=False, why="the rule raises TypeError(*")
        for rule in RULES for slot in ("*ax*", "source *", "destination *", "n on *") for value in ("True", "False")
    ),
    # normalize_axes takes None for every axis, as the reductions do; NumPy's normalize_axis_tuple does not.
    Known_("normalize_axes", "* | None", "normalize_axes: None is every axis", strict=False),
    # tests/test_shape_rules.py: several axes of nanargmax and nanargmin are TypeError for an integer array and
    # AxisError or ValueError for a float one; the likely reading is the integer one.
    *every(("reduce_shape:nanargmax", "reduce_shape:nanargmin"), "axis on (2, 3) | (*", "element type", strict=False,
           why="Unknown(likely=Refused(axis-not-integer, TypeError))*"),
    Known_("index", "*", "shape-rules: not an index", strict=False, why="the rule raises TypeError('not an index*"),
]
"""Differences the documentation gives: not failures, but held as the known families are."""

C_INT_KEEPDIMS = (
    "reduce", *(f"reduce_shape:{name}" for name in (
        "all", "amax", "amin", "any", "average", "count_nonzero", "max", "mean", "min", "nanmax", "nanmean",
        "nanmedian", "nanmin", "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum", "nanvar", "prod", "ptp",
        "std", "sum", "var",
    )),
)
"""The reductions that convert `keepdims` to a C int."""
NAN_QUANTILES = ("reduce_shape:nanmedian", "reduce_shape:nanquantile", "reduce_shape:nanpercentile")

KNOWN: list[Known_] = [
    # keepdims past a C int is read by its truth.
    *every(C_INT_KEEPDIMS, "keepdims* | *", "#161", why="Known(*; NumPy raises OverflowError(*"),
    # count_nonzero returns before it reads keepdims when axis is None.
    Known_("reduce_shape:count_nonzero", "keepdims, axis None * | *", "#161"),
    # nanmedian and the nan quantiles pass axis and keepdims to the C reduction when the array is empty.
    *every(NAN_QUANTILES, "* on (0, 3) | *", "#161"),
    # A keepdims past a C int beside an empty axis: NumPy converts keepdims first.
    *every(
        [f"reduce_shape:{name}" for name in ("amax", "amin", "max", "min", "nanmax", "nanmin", "ptp")],
        "keepdims, axis 0 on (0, 3) | *", "#163", why="Refused(reduce-empty*OverflowError(*",
    ),
    # The ravel axis -2**31 on an empty array is refused out of range; NumPy reads it as axis=None (new).
    *every(("reduce_shape:nanargmax", "reduce_shape:nanargmin"), "axis on (0, 3) | *-2147483648*", "new"),
    # A set, a frozenset or dict keys read as a sequence of sizes, axes or positions.
    *(Known_(rule, f"* | {spelling}", "#161") for rule in (
        "like", "reshape", "transpose", "pad", "repeat", "partition", "argpartition", "tensordot",
    ) for spelling in ("{*}", "frozenset(*", "{*.keys()")),
    *every(("like", "reshape", "transpose", "pad", "repeat"), "* | set()", "#161"),
    *(
        Known_("broadcast", f"* | {spelling}", "new: a sibling of #161")
        for spelling in ("{*}", "frozenset(*", "{*.keys()", "set()")
    ),
    *every(("partition", "argpartition"), "kth on * | np.array(*, object)", "#161"),
    # kth: a range or a bytearray inside a list is a nested kth to NumPy, ValueError.
    *every(("partition", "argpartition"), "first kth of * | *", "new", why="Refused(kth-not-integer*ValueError(*"),
    # tensordot: an object with only __index__ among the axes, which NumPy compares with an int in Python.
    *every(["tensordot"], "* | *OnlyIndex(*", "#161"),
    # diff: n as an array, which NumPy compares with 0 in Python.
    Known_("diff", "n on (3,) | np.array(*", "#161", why="Refused(argument-type*"),
    # broadcast_to compares each size with 0 in Python before it converts it: a negative array is ValueError.
    *every(["broadcast_to"], "first of (v, 2) of (1,) | np.array(*", "new", why="Refused(argument-type*ValueError(*"),
    # index: a list holding an integer from 2**63 to 2**64 - 1 is a uint64 array to NumPy, and an object with only
    # __index__ past int64 is no index.
    *every(["index"], "* | *18446744073709551615*", "#161", why="Refused(index-out-of-bounds*"),
    *every(["index"], "* | OnlyIndex(*", "#161", why="Refused(argument-overflow*IndexError(*"),
    # repeat: counts NumPy converts with int(), bytes inside a list, a bytearray as a buffer of uint8.
    *(Known_("repeat", f"* | {spelling}", "#161") for spelling in (
        "OnlyInt(*", "Fraction(*", "Decimal(*", "bytearray *", "[[]b'1'[]]", "bytes b'*",
    )),
    # repeat: a 0-d array of floats or objects among the counts of a list raises from inside the rule.
    Known_("repeat", "first count of * | np.array(*", "new", why="the rule raises TypeError(*"),
    # tile: repetitions NumPy reads through `all(reps == 1)` or converts with int().
    *(Known_("tile", f"* | {spelling}", "#161") for spelling in (
        "complex *", "Fraction(*", "Decimal(*", "np.array([[]*", "np.array(*, object)",
    )),
    # np.array of an integer past int64 is an object array.
    *every(["tile"], "* on (0,) | np.array(*)", "#161", why="Refused(argument-type*"),
    # tile: past intp beside an empty array, Known with a size NumPy refuses.
    Known_("tile", "first of (v, 1) on (0,) | *", "#161", why="Known(*ValueError(*"),
    # tile: a 0-d uint64 array, which NumPy's repeat refuses to cast to intp.
    Known_("tile", "* | np.array(*, uint64)", "new", why="Known(*TypeError(*"),
    # tile: a repetition of nan or -inf is argument-type; NumPy raises ValueError and OverflowError.
    *(Known_("tile", f"* | {spelling}", "new") for spelling in ("nan", "-inf")),
    # pad: a bytearray is a buffer of uint8 to NumPy.
    Known_("pad", "* | bytearray *", "#161"),
    # pad: widths whose sum is past intp are Known; NumPy raises ValueError.
    Known_("pad", "(v, v) on the last axis of (0, 3) | *9223372036854775807*", "new", why="Known(*ValueError(*"),
    # index: a NumPy array with axes inside a list raises from inside the rule; NumPy indexes with it.
    Known_("index", "[[]v[]] on (3,) | np.array(*", "new", why="the rule raises TypeError(*; NumPy (*"),
    # Older NumPys: reshape(a, None) raises TypeError up to NumPy 2.3, a bool array of tensordot axes raises
    # TypeError up to 2.2, and kth=np.array(False) raises from inside the rule up to 2.2.
    Known_("reshape", "newshape on (6,) | None", "#161", "-2.3"),
    Known_("tensordot", "* | np.array([[]True*", "#161", "-2.2"),
    *every(("partition", "argpartition"), "kth on * | np.array(*)", "#161", "-2.2", why="the rule raises TypeError(*"),
    # broadcast_shapes reads None as a shape of no axes up to NumPy 2.2; the rule raises TypeError (new).
    Known_("broadcast", "an operand beside (3,) | None", "new", "-2.2"),
    # normalize_axes: an axis past a C int is AxisError; normalize_axis_tuple raises OverflowError.
    Known_("normalize_axes", "* | *", "#163", why="Refused(axis-out-of-range*OverflowError(*"),
]
"""The families that fail today: rule, pattern over `slot | spelling`, issue."""


@pytest.mark.parametrize("rule", RULES)
def test_every_spelling_is_answered_as_numpy(rule: str) -> None:
    held(rule, failures(rule), [*DESIGN, *KNOWN])


def test_every_rule_with_an_integer_argument_has_slots() -> None:
    # A rule added later that takes an integer, an axis or a shape gets its slots here.
    without = {
        "argwhere", "as_shape", "broadcast_arrays", "broadcast_pair", "can_cast", "clip", "column_stack", "dim",
        "dot", "dstack", "flatnonzero", "fmt", "fmt_shape", "fresh", "function_shape", "hstack", "inner",
        "is_known", "library", "match_pair", "matmul", "nonzero", "outer", "parse", "product_dtype", "reduce_dtype",
        "reduce_shape", "reduce_shape_names", "repairs", "result_type", "searchsorted", "shape", "slice_length",
        "substitute", "substitute_shape", "sym", "ufunc_dtype", "ufunc_dtypes", "vstack", "where",
    }
    rules = {name for name in sr.__all__ if inspect.isfunction(getattr(sr, name))}
    assert rules - without - {rule.split(":")[0] for rule in RULES} == set()

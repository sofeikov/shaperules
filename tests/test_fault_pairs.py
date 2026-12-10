"""Calls with two faults: the refusal names the error NumPy raises first.

Each rule has a valid call, and for each of its arguments the faults that make NumPy refuse it, each alone a refusal
kind of the rule (`SPECS`). The matrix makes every call with one fault, every call with two faults in two arguments,
and, for an argument that is a sequence (axes, operands, an index key), every two faulty items in both orders. Each
answer must be NumPy's (`matrices.compare`). Where NumPy's error for the two faults is the error of one of them alone,
same class and message, the rule's refusal must be the refusal it gives for that fault alone: its kind, so that a
call with two faults names the one NumPy raises (docs/guide/shape-rules.md).

The families that fail today are in `KNOWN`, each with its issue. NumPy only, on tiny arrays: no fault is a size
NumPy would allocate for.
"""
from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.lib.array_utils import normalize_axis_index, normalize_axis_tuple

import shaperules as sr

from . import supported
from .matrices import (
    NEWEST,
    Known_,
    OnlyIndex,
    as_shape,
    compare,
    held,
    numpy_answer,
    rule_answer,
    shaped,
    shown,
    unsupported,
)


def z(*shape: int) -> np.ndarray[Any, Any]:
    return np.zeros(shape)


@dataclass(frozen=True)
class M:
    """A mask of this shape in an index key: `sr.Mask` for the rule, a bool array for NumPy."""

    shape: tuple[int, ...]


@dataclass(frozen=True)
class A:
    """An array of positions of this shape in an index key: `sr.IntArray` for the rule, zeros for NumPy."""

    shape: tuple[int, ...]


def for_rule(value: Any) -> Any:
    if isinstance(value, M):
        return sr.Mask(value.shape)
    if isinstance(value, A):
        return sr.IntArray(value.shape)
    if isinstance(value, tuple):
        # A plain tuple: `Ones` and `Trues`, named by their length, are tuples of a subclass the rules do not support.
        return tuple(for_rule(item) for item in value)
    if isinstance(value, list):
        return [for_rule(item) for item in value]
    return value


def for_numpy(value: Any) -> Any:
    if isinstance(value, M):
        return np.ones(value.shape, bool)
    if isinstance(value, A):
        return np.zeros(value.shape, np.intp)
    if isinstance(value, tuple):
        return tuple(for_numpy(item) for item in value)
    return value


@dataclass(frozen=True)
class Param:
    """An argument: its valid value, the faulty values, and the faulty items of a sequence, paired in both orders.

    A call with one faulty item has the sequence `prefix + (item,)`; with two, `prefix + (a, b)` and `prefix + (b, a)`.
    """

    name: str
    base: Any
    faults: tuple[Any, ...] = ()
    items: tuple[Any, ...] = ()
    prefix: tuple[Any, ...] = ()
    kind: Callable[[tuple[Any, ...]], Any] = tuple
    form: Callable[[Any], bool] | None = None
    """Whether the rules support a value of the argument, as the rule is given it; None for the form of its name."""

    def supports(self, value: Any) -> bool:
        return (self.form or FORMS[self.name])(value)

    def singles(self) -> Iterator[tuple[str, Any]]:
        for fault in self.faults:
            yield f"{self.name}={fault!r}", fault
        for item in self.items:
            yield f"{self.name}=[{item!r}]", self.kind((*self.prefix, item))

    def pairs(self) -> Iterator[tuple[str, str, str, Any]]:
        """Two faulty items: the case, the single case of the first and of the second, and the value."""
        for a, b in itertools.permutations(self.items, 2):
            yield (
                f"{self.name}=[{a!r}, {b!r}]", f"{self.name}=[{a!r}]", f"{self.name}=[{b!r}]",
                self.kind((*self.prefix, a, b)),
            )


@dataclass(frozen=True)
class Spec:
    """A rule, its arguments in order, and how to ask it and NumPy with values for them."""

    rule: str
    params: tuple[Param, ...]
    ask: Callable[..., Any]
    numpy: Callable[..., Any]


def _shapes(value: Any) -> bool:
    return supported.sequence(value) and all(supported.shape(shape) for shape in value)


FORMS: dict[str, Callable[[Any], bool]] = {
    **dict.fromkeys(("shape", "a", "b", "condition", "x", "y", "a_min", "a_max"), supported.shape),
    **dict.fromkeys(("axis", "axes", "source", "destination", "axis1", "axis2"), supported.axes),
    "keepdims": supported.boolean, "kth": supported.kth, "n": supported.integer, "repeats": supported.counts,
    "reps": supported.counts, "pad_width": supported.pad_width, "mode": lambda value: type(value) is str,
    "newshape": supported.new_shape, "target": supported.new_shape, "key": supported.key, "shapes": _shapes,
    "prepend": lambda value: value is None or supported.shape(value),
    "new_shape": lambda value: value is None or supported.new_shape(value),
}
"""The forms the rules support for each argument, by its name (docs/reference/arguments.md); `Param.form` overrides."""


def supports(spec: Spec, values: dict[str, Any]) -> bool:
    """Whether every value of a call is of a form the rules support."""
    return all(p.supports(for_rule(values[p.name])) for p in spec.params)


def answers(spec: Spec, values: dict[str, Any]) -> tuple[Any, tuple[int, ...] | BaseException]:
    rule_values = {name: for_rule(value) for name, value in values.items()}
    numpy_values = {name: for_numpy(value) for name, value in values.items()}
    return (
        rule_answer(lambda: spec.ask(**rule_values)),
        numpy_answer(lambda: spec.numpy(**numpy_values)),
    )


def cases(spec: Spec) -> Iterator[tuple[str, dict[str, Any], tuple[str, str] | None]]:
    """Each call: its name, its values, and for two faults the names of the two calls with one of them."""
    base = {p.name: p.base for p in spec.params}
    singles = {p.name: list(p.singles()) for p in spec.params}
    for p in spec.params:
        for name, value in singles[p.name]:
            yield name, {**base, p.name: value}, None
    for p, q in itertools.combinations(spec.params, 2):
        for (one, a), (two, b) in itertools.product(singles[p.name], singles[q.name]):
            yield f"{one} + {two}", {**base, p.name: a, q.name: b}, (one, two)
    for p in spec.params:
        for name, one, two, value in p.pairs():
            yield name, {**base, p.name: value}, (one, two)


def same_error(a: object, b: object) -> bool:
    return isinstance(a, BaseException) and type(a) is type(b) and str(a) == str(b)


def refusal_of(answer: Any, likely: bool = NEWEST) -> sr.Refusal | None:
    """The refusal, or the likely one, which is held only against the newest NumPy."""
    if isinstance(answer, sr.Refused):
        return answer.refusal
    if isinstance(answer, sr.Unknown) and likely and isinstance(answer.likely, sr.Refused):
        return answer.likely.refusal
    return None


def failures(spec: Spec) -> dict[str, str]:
    out: dict[str, str] = {}
    # The valid call must be valid, or every case would raise for the harness's own fault and pass.
    answer, real = answers(spec, {p.name: p.base for p in spec.params})
    if isinstance(real, BaseException) or answer != sr.Known(real):
        out["the valid call"] = f"{shown(answer)}; NumPy {shown(real)}"
    alone: dict[str, tuple[Any, tuple[int, ...] | BaseException]] = {}
    for name, values, pair in cases(spec):
        if not supports(spec, values):
            # A fault of a form the rules do not support: refused at the gate, whatever the other fault (#186).
            why = unsupported(rule_answer(lambda values=values: spec.ask(**{
                key: for_rule(value) for key, value in values.items()
            })))
            if why is not None:
                out[name] = why
            continue
        answer, real = answers(spec, values)
        if pair is None:
            alone[name] = (answer, real)
        why = compare(answer, real)
        if why is None and pair is not None and isinstance(real, BaseException):
            # Which fault NumPy raised for: the one whose error alone is this error.
            first = [alone[one] for one in pair if same_error(real, alone[one][1])]
            if len(first) == 1:
                expected, got = refusal_of(first[0][0]), refusal_of(answer)
                if expected is not None and got is not None and got.kind != expected.kind:
                    why = f"{shown(answer)} names {got.kind}; NumPy raises the fault refused alone as {expected.kind}"
        if why is not None:
            out[name] = why
    return out


QUANTILES = {"quantile": 0.5, "percentile": 50, "nanquantile": 0.5, "nanpercentile": 50}
BAD_AXES = (5, -3, 2**31, 2**70, 1.5)


ONE_AXIS = ("arg_reduce", "reduce_shape:argmax", "reduce_shape:argmin", "reduce_shape:nanargmax",
            "reduce_shape:nanargmin")
"""The reductions that take one axis: a tuple of axes is a fault there."""


def reduction(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any]) -> Spec:
    if rule in ONE_AXIS:
        axis = Param("axis", 0, (*BAD_AXES, (0,), [0]))
    else:
        axis = Param("axis", (0,), ((0, 0), [0], 2**31, 1.5), BAD_AXES)
    return Spec(
        rule,
        (
            # (2, 0): a result with no element, which np.average divides by.
            Param("shape", (2, 3), ((0, 3), (), (2, 0))),
            axis,
            # NumPy 2.3 and later refuse a NumPy bool where they convert keepdims to an integer, and 2.1 reads it.
            Param("keepdims", False, (None, 2**31, 1.5, np.True_)),
        ),
        lambda shape, axis, keepdims: ask(shape, axis, keepdims),
        lambda shape, axis, keepdims: numpy(z(*shape), axis=axis, keepdims=keepdims),
    )


def named(name: str) -> Callable[..., Any]:
    function = getattr(np, name)
    if name in QUANTILES:
        return lambda a, **keywords: function(a, QUANTILES[name], **keywords)
    return function  # type: ignore[no-any-return]


class Trues(tuple[bool, ...]):
    """A key of `True`s, named by its length."""

    def __repr__(self) -> str:
        return f"(True,) * {len(self)}"


class Ones(tuple[int, ...]):
    """A shape of ones, named by its length."""

    def __repr__(self) -> str:
        return f"(1,) * {len(self)}"


SHAPE_FAULTS_2D = ((4, 3), (2, 4), Ones((1,) * 33))
"""Operands beside (2, 3) that do not broadcast with it, and one of more axes than NumPy's iterator takes."""


def two_operands(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any], a: Param, b: Param) -> Spec:
    return Spec(rule, (a, b), lambda a, b: ask(a, b), lambda a, b: numpy(z(*a), z(*b)))


def stacks(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any]) -> Spec:
    return Spec(
        rule,
        (Param("shapes", [(2, 3), (2, 3)], ([],), ((), (3,), (4, 4), (2, 3, 1)), ((2, 3),), list),),
        lambda shapes: ask(shapes),
        lambda shapes: numpy([z(*s) for s in shapes]),
    )


def partitions(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any]) -> Spec:
    return Spec(
        rule,
        (
            Param("shape", (3,), ((0,), ())),
            Param("kth", 1, (5, 1.5, True, [[1]], 2**64, -4), (5, -4, 1.5, True), (), list),
            Param("axis", -1, (5, 2**31, (0,), 1.5)),
        ),
        lambda shape, kth, axis: ask(shape, kth, axis),
        lambda shape, kth, axis: numpy(z(*shape), kth, axis),
    )


def OPERANDS(value: Any) -> bool:  # noqa: N802 - a form, as the `supported` ones
    """The operands of `broadcast`, given one by one."""
    return all(supported.operand(operand) for operand in value)


def specs() -> list[Spec]:
    out = [reduction(f"reduce_shape:{name}", lambda *a, name=name: sr.reduce_shape(name, *a), named(name))
           for name in sr.reduce_shape_names()]
    out += [reduction("reduce", sr.reduce, np.sum), reduction("arg_reduce", sr.arg_reduce, np.argmin)]
    out += [stacks(n, getattr(sr, n), getattr(np, n)) for n in ("hstack", "vstack", "dstack", "column_stack")]
    out += [partitions(name, getattr(sr, name), getattr(np, name)) for name in ("partition", "argpartition")]
    out += [
        Spec("squeeze", (Param("shape", (1, 3), ((),)), Param("axis", (0,), ((0, 0), [0]), (1, 5, -3, 2**31, 1.5))),
             sr.squeeze, lambda shape, axis: np.squeeze(z(*shape), axis)),
        Spec("expand_dims", (Param("shape", (2, 3)), Param("axis", (0,), ((0, 0), np.array([0])), (5, -5, 2**31))),
             sr.expand_dims, lambda shape, axis: np.expand_dims(z(*shape), axis)),
        Spec("moveaxis", (
            Param("shape", (2, 3, 4), ((),)),
            Param("source", (0,), ((0, 0), (0, 1)), (5, 2**31, 1.5)),
            Param("destination", (1,), ((1, 1),), (5, 2**31, 1.5)),
        ), sr.moveaxis, lambda shape, source, destination: np.moveaxis(z(*shape), source, destination)),
        Spec("swapaxes", (
            Param("shape", (2, 3), ((),)),
            Param("axis1", 0, (5, 2**31, 1.5, None, (0,))),
            Param("axis2", 1, (5, 2**31, 1.5, None)),
        ), sr.swapaxes, lambda shape, axis1, axis2: np.swapaxes(z(*shape), axis1, axis2)),
        Spec("transpose", (
            Param("shape", (2, 3), ((), (2, 3, 4))),
            Param("axes", (1, 0), ((0,), (0, 0), {0, 1}), (5, -3, 2**32, 2**63, 1.5)),
        ), sr.transpose, lambda shape, axes: np.transpose(z(*shape), axes)),
        Spec("concatenate", (
            Param("shapes", [(2, 3), (2, 3)], ([], [(), ()]), ((), (3,), (4, 4), (2, 3, 1)), ((2, 3),), list),
            Param("axis", 0, (5, 2**31, 1.5, [0])),
        ), sr.concatenate, lambda shapes, axis: np.concatenate([z(*s) for s in shapes], axis)),
        Spec("stack", (
            Param("shapes", [(2,), (2,)], ([],), ((3,), (2, 2), ()), ((2,),), list),
            Param("axis", 0, (5, 2**31, 1.5, [0])),
        ), sr.stack, lambda shapes, axis: np.stack([z(*s) for s in shapes], axis)),
        Spec("cumulative", (Param("shape", (2, 3), ((),)), Param("axis", 0, (5, 2**31, (0,), 1.5))),
             sr.cumulative, lambda shape, axis: np.cumsum(z(*shape), axis)),
        Spec("diff", (
            Param("shape", (2, 3), ((),)),
            Param("n", 1, (-1, 1.5, OnlyIndex(1))),
            Param("axis", -1, (5, 2**31, (0,), 1.5)),
            Param("prepend", None, ((3, 3), (3,), (1, 2, 3), ())),
        ), lambda shape, n, axis, prepend: sr.diff(shape, n, axis, prepend),
            lambda shape, n, axis, prepend: np.diff(
                z(*shape), n, axis, **({} if prepend is None else {"prepend": z(*prepend)}))),
        Spec("repeat", (
            Param("shape", (3,), ((),)),
            Param("repeats", 2, (-1, [1, 2], [[2]], b"x", 2**63, 1.5, np.array([2], np.uint64))),
            Param("axis", None, (5, 2**31, (0,), 1.5)),
        ), sr.repeat, lambda shape, repeats, axis: np.repeat(z(*shape), repeats, axis)),
        Spec("tile", (
            Param("shape", (3,)),
            Param("reps", (2,), (), (-1, 1.5, 2**63, OnlyIndex(2))),
        ), sr.tile, lambda shape, reps: np.tile(z(*shape), reps)),
        Spec("pad", (
            Param("shape", (3,), ((0,),)),
            Param("pad_width", 1, (-1, ((1, 2), (3, 4)), [[[1]]], 1.5, ([1], 1))),
            Param("mode", "edge", ("foo",)),
        ), sr.pad, lambda shape, pad_width, mode: np.pad(z(*shape), pad_width, mode)),
        Spec("reshape", (
            Param("shape", (6,)),
            Param("newshape", (2, 3), ({6},), (4, -1, 2**63, -2, 1.5)),
        ), sr.reshape, lambda shape, newshape: np.reshape(z(*shape), newshape)),
        Spec("broadcast_to", (
            Param("shape", (3,), ((4,), (1, 1, 3))),
            Param("target", (2, 3), (), (-1, 2**63, 2, OnlyIndex(3), 1.5), (2,)),
        ), sr.broadcast_to, lambda shape, target: np.broadcast_to(z(*shape), target)),
        Spec("like", (
            Param("shape", (3,)),
            Param("new_shape", (2,), ({2},), (-1, 2**63, 1.5)),
        ), sr.like, lambda shape, new_shape: np.empty_like(z(*shape), shape=new_shape)),
        Spec("tensordot", (
            Param("a", (2, 3), ((2, 5), ())),
            Param("b", (3, 4), ((5, 4),)),
            # No large count: np.tensordot makes a list of `count` axes.
            # A pair of 0-d arrays: NumPy 2.5 cannot hash one, and 2.1 reads it.
            Param("axes", 1, (3, -1, ([0], [0, 1]), ([5], [0]), ([0, 0], [0, 0]), ([2**63], [0]),
                              (np.array(1), np.array(0))), form=supported.tensordot_axes),
        ), sr.tensordot, lambda a, b, axes: np.tensordot(z(*a), z(*b), axes)),
        Spec("vecdot", (
            Param("a", (2, 3), ((), (2, 4))),
            Param("b", (2, 3), ((), (5, 3))),
            Param("axis", -1, (5, 2**31, (0,))),
        ), sr.vecdot, lambda a, b, axis: np.vecdot(z(*a), z(*b), axis=axis)),
        two_operands("matmul", sr.matmul, np.matmul,
                     Param("a", (5, 2, 3), ((), (5, 2, 4), (6, 2, 3))),
                     Param("b", (5, 3, 4), ((), (5, 6, 4), (7, 3, 4)))),
        two_operands("dot", sr.dot, np.dot,
                     Param("a", (2, 3), ((2, 4), Ones((1,) * 33))), Param("b", (3, 4), ((5, 4), Ones((1,) * 33)))),
        two_operands("inner", sr.inner, np.inner,
                     Param("a", (2, 3), ((2, 4), Ones((1,) * 33))), Param("b", (4, 3), ((4, 5), Ones((1,) * 33)))),
        two_operands("searchsorted", sr.searchsorted, np.searchsorted,
                     Param("a", (3,), ((), (2, 3))), Param("b", (2,))),
        Spec("broadcast", (Param("shapes", [(2, 3)], (), SHAPE_FAULTS_2D, ((2, 3),), list, form=OPERANDS),),
             lambda shapes: sr.broadcast(*shapes), lambda shapes: shaped(np.broadcast_shapes(*shapes))),
        Spec("broadcast_arrays", (Param("shapes", [(2, 3)], (), SHAPE_FAULTS_2D, ((2, 3),), list, form=OPERANDS),),
             lambda shapes: sr.broadcast_arrays(*shapes),
             lambda shapes: np.broadcast_arrays(*[z(*s) for s in shapes])[0]),
        Spec("where", (Param("condition", (2, 3), SHAPE_FAULTS_2D), Param("x", (2, 3), SHAPE_FAULTS_2D),
                       Param("y", (2, 3), SHAPE_FAULTS_2D)),
             sr.where, lambda condition, x, y: np.where(z(*condition), z(*x), z(*y))),
        Spec("clip", (Param("a", (2, 3), SHAPE_FAULTS_2D), Param("a_min", (2, 3), SHAPE_FAULTS_2D),
                      Param("a_max", (2, 3), SHAPE_FAULTS_2D)),
             sr.clip, lambda a, a_min, a_max: np.clip(z(*a), z(*a_min), z(*a_max))),
        Spec("index", (
            Param("shape", (2, 2, 3), ((),)),
            Param("key", (0,), ((..., ...), (0, 0, 0, 0), Trues((True,) * 65)),
                  (5, slice(None, None, 0), slice(np.True_, None), M((5,)), A((2,)), A((3,)), 2**63, [5],
                   [1, np.uint64(1)], ...)),
        ), sr.index, lambda shape, key: z(*shape)[key]),
        Spec("reduce:needs_elements", (
            Param("shape", (2, 3), ((0, 3), ())),
            Param("axis", 0, (5, 2**31, 1.5)),
            Param("keepdims", False, (None, 2**31, 1.5)),
        ), lambda shape, axis, keepdims: sr.reduce(shape, axis, keepdims, needs_elements=True),
            lambda shape, axis, keepdims: np.max(z(*shape), axis=axis, keepdims=keepdims)),
        Spec("normalize_axis", (Param("axis", 0, (5, -3, 2**31, 2**63, 1.5)),),
             lambda axis: as_shape(sr.normalize_axis(axis, 2)),
             lambda axis: shaped((normalize_axis_index(axis, 2) + 1,))),
        # The axes as the shape `axis + 1` for each, as in tests/test_argument_matrix.py.
        Spec("normalize_axes", (Param("axes", (0,), ((0, 0),), (5, -3, 2**31, 2**70, 1.5)),),
             lambda axes: as_shape(sr.normalize_axes(axes, 2)),
             lambda axes: shaped(tuple(axis + 1 for axis in normalize_axis_tuple(axes, 2)))),
    ]
    return out


SPECS = {spec.rule: spec for spec in specs()}


def every(
    rules: Iterable[str], issue: str, why: str, pattern: str = "*", strict: bool = True, numpy: str = "all",
) -> list[Known_]:
    return [Known_(rule, pattern, issue, numpy, strict, why) for rule in rules]


def reductions(*names: str) -> tuple[str, ...]:
    return tuple(name if name in ("reduce", "arg_reduce") else f"reduce_shape:{name}" for name in names)


C_REDUCTIONS = (*reductions(
    "reduce", "all", "amax", "amin", "any", "count_nonzero", "max", "min", "nanmax", "nanmean", "nanmin", "nanprod",
    "nanstd", "nansum", "nanvar", "prod", "ptp", "sum",
), "reduce:needs_elements")
"""The reductions that convert `keepdims` in C, before they read the axis, and an axis from 2**31 to ValueError."""
KEEPDIMS_FIRST = tuple(r for r in C_REDUCTIONS if r not in reductions("nanstd", "nanvar"))
"""Of those, the ones that read keepdims before the axis: np.nanstd and np.nanvar read the axis in Python first."""

KNOWN: list[Known_] = [
    # tests/test_shape_rules.py: several axes of nanargmax and nanargmin are TypeError for an integer array and
    # AxisError or ValueError for a float one; the likely reading is the integer one, held from NumPy 2.5. Not a
    # failure.
    *every(reductions("nanargmax", "nanargmin"), "element type",
           "Unknown(likely=Refused(axis-not-integer, TypeError))*", numpy="2.5-"),
    # The C reductions convert keepdims before they read the axis: a NumPy bool keepdims, refused from NumPy 2.3, is
    # raised before a list of axes (new, a sibling of #163). The other keepdims faults are no bools (#186).
    *every([r for r in KEEPDIMS_FIRST if r != "reduce:needs_elements"], "new: a sibling of #163",
           "Refused(axis-not-integer, TypeError) names axis-not-integer; *", numpy="2.5-"),
    # docs/internals/limitations.md: NumPy's 32-operand iterator limit, RuntimeError from dot, inner,
    # broadcast_shapes and broadcast_arrays, is held under `max_axes`. Not a failure.
    *every(("dot", "inner", "broadcast", "broadcast_arrays"), "limitations: NumPy's limits",
           "*NumPy raises RuntimeError(*"),
    # broadcast_to reads the sizes in order; the rule names the size past intp, or the negative size, first.
    *every(["broadcast_to"], "new: a sibling of #163", "Refused(argument-*"),
    # index: a list NumPy makes no integer array of is named before an integer past intp that NumPy reads first.
    Known_("index", "*", "new: a sibling of #163", why="Refused(index-not-integer*OverflowError(*"),
]
"""The families that fail today: rule, pattern over the case's name, pattern over why, issue."""


@pytest.mark.parametrize("rule", sorted(SPECS))
def test_two_faults_are_refused_as_numpy_refuses_them(rule: str) -> None:
    held(rule, failures(SPECS[rule]), KNOWN)


UNBUILT = {
    ("diff", "join-empty"): "np.diff always joins the array itself",
    ("tensordot", "argument-overflow"): "a count past intp: np.tensordot makes a list of `count` axes",
}
"""Refusal kinds the documentation gives a rule that no fault here makes, and why."""


def documented() -> dict[str, set[str]]:
    """The refusal kinds docs/reference/refusals.md gives each rule under NumPy, keyed as `SPECS` is."""
    text = (Path(__file__).resolve().parent.parent / "docs" / "reference" / "refusals.md").read_text()
    out: dict[str, set[str]] = {}
    for kind, cell in re.findall(r"^\| `([a-z-]+)` \| [^|]* \| ([^|]*) \|", text, re.MULTILINE):
        if "NumPy never does" in cell or "under `max_" in cell:
            continue
        # The rules named after "under torch and JAX" refuse so only under those libraries.
        cell = re.split(r";? under (?:torch|JAX)", cell)[0]
        for rule in re.findall(r"`([a-z_]+)`", cell):
            if rule in sr.reduce_shape_names():
                rule = "reduce_shape"
            out.setdefault(rule, set()).add(kind)
    return out


def test_every_documented_refusal_has_a_fault() -> None:
    made: dict[str, set[str]] = {}
    for rule, spec in SPECS.items():
        for _, values, _ in cases(spec):
            refusal = refusal_of(answers(spec, values)[0], likely=True)
            if refusal is not None:
                made.setdefault(rule.split(":")[0], set()).add(refusal.kind)
    missing = {
        (rule, kind) for rule, kinds in documented().items() if rule in made
        for kind in kinds - made[rule] if (rule, kind) not in UNBUILT
    }
    assert not missing, sorted(missing)
    assert UNBUILT.keys() <= {(rule, kind) for rule, kinds in documented().items() for kind in kinds}

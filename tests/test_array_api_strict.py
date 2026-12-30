"""array-api-strict's profile: its decisions, against what array-api-strict answered when it was measured.

The profile is checked against array-api-strict itself, call by call on
the comparison's grid, by `tools/check_profile.py --library
array-api-strict`. This file needs no array-api-strict: it holds the
profile to the named calls of `tools/comparison.json`, the witnesses of
each decision, to calls measured of array-api-strict 2.6.1, standard
2025.12, apart from the grid, and to NumPy's profile everywhere it was not
measured to differ.
"""
from __future__ import annotations

import ast
import builtins
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _dialect
from shaperules._libraries import NUMPY, generated, raises
from shaperules._libraries.array_api_strict import ARRAY_API_STRICT
from shaperules._libraries.records import Promotion
from shaperules.chains import Chain, Ref, Step

ROOT = Path(__file__).resolve().parent.parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location("compare_libraries", ROOT / "tools" / "compare_libraries.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_libraries"] = module
    spec.loader.exec_module(module)
    return module


compare = load()
DATA = json.loads(compare.JSON.read_text())
NAME = "array-api-strict"


def fields(record: object) -> dict[str, object]:
    return {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}  # type: ignore[arg-type]


def differing(a: object, b: object) -> set[str]:
    return {name for name, value in fields(a).items() if fields(b)[name] != value}


def _strict() -> _dialect.Dialect:
    """The rules answering for array-api-strict, every rule held."""
    return _dialect.Dialect(ARRAY_API_STRICT, _dialect.RULES, _dialect.ARRAY_API_STRICT_BUGS)


def _held() -> _dialect.Dialect:
    """The rules answering for array-api-strict, its held set, and why the others are not."""
    return _dialect.Dialect(
        ARRAY_API_STRICT, _dialect.ARRAY_API_STRICT_HELD, _dialect.ARRAY_API_STRICT_BUGS,
        why_not=_dialect.ARRAY_API_STRICT_NOT_HELD,
    )


def _derives(raised: str, named: str) -> bool:
    """Whether a class array-api-strict raised, by its name, is the class named or derives from it."""
    found = getattr(builtins, raised, None)
    if isinstance(found, type):
        return named in {c.__name__ for c in found.__mro__}
    # NumPy's `AxisError`, which array-api-strict raises through, derives from `ValueError` and `IndexError`.
    if raised == "AxisError":
        return named in ("AxisError", "ValueError", "IndexError", "Exception")
    return named == "Exception" or named == raised


def _kind(answer: object) -> str:
    assert isinstance(answer, sr.Refused), answer
    return answer.refusal.kind


# --- the values ----------------------------------------------------------------------


def test_the_types_and_exceptions_are_its_own() -> None:
    assert ARRAY_API_STRICT.types is generated.load(NAME)
    assert ARRAY_API_STRICT.raises == raises.ARRAY_API_STRICT
    assert ARRAY_API_STRICT.promotion is Promotion.KIND_ORDERED
    # The standard's version is part of what was measured.
    assert ARRAY_API_STRICT.types.version == "2.6.1 (standard 2025.12)"
    assert ARRAY_API_STRICT.versions.newest == (2, 6)
    # No float16, and no type NumPy does not have.
    assert set(NUMPY.types.names) - set(ARRAY_API_STRICT.types.names) == {"float16"}
    assert set(ARRAY_API_STRICT.types.names) <= set(NUMPY.types.names)
    assert ARRAY_API_STRICT.types.castings == ("safe",)
    assert ARRAY_API_STRICT.numbers_alone_promoted is False and NUMPY.numbers_alone_promoted is True


def test_it_differs_from_numpy_where_it_was_measured_to() -> None:
    assert differing(NUMPY.indexing, ARRAY_API_STRICT.indexing) == {
        "arrays_beside_integers", "bool_items", "every_axis", "mask_alone", "sequence_items", "slice_bounds",
    }
    assert all(
        getattr(ARRAY_API_STRICT.indexing, name).raises == "IndexError"
        for name in differing(NUMPY.indexing, ARRAY_API_STRICT.indexing)
    )
    assert differing(NUMPY.axes, ARRAY_API_STRICT.axes) == {"cumulative_scalar_axis", "squeeze_needs_an_axis"}
    assert differing(NUMPY.joins, ARRAY_API_STRICT.joins) == set()
    assert differing(NUMPY.products, ARRAY_API_STRICT.products) == {"outer_vectors_only", "vecdot_pads"}
    assert differing(NUMPY.functions, ARRAY_API_STRICT.functions) == {
        "int_as_shape", "like_shape", "repeat_python_count", "reshape_takes_list",
    }
    assert NUMPY.functions.int_as_shape - ARRAY_API_STRICT.functions.int_as_shape == {"reshape"}
    assert ARRAY_API_STRICT.arguments == NUMPY.arguments


NO_COUNTERPART = {
    "amax", "amin", "median", "average", "ptp", "percentile", "quantile", "nanargmax", "nanargmin", "nanmax",
    "nanmean", "nanmedian", "nanmin", "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum", "nanvar",
}
"""NumPy's reductions the standard has none of: the adapter's table lists no call for them."""


def test_it_has_every_reduction_numpy_has_but_nineteen() -> None:
    assert set(NUMPY.reductions) - set(ARRAY_API_STRICT.reductions) == NO_COUNTERPART
    for name in NO_COUNTERPART:
        assert DATA["libraries"][NAME]["calls"][name] == [], name
        assert isinstance(_strict().reduce_shape(name, (2,)), sr.Unknown), name
    for name, record in ARRAY_API_STRICT.reductions.items():
        assert record == NUMPY.reductions[name], name


# --- the named calls -------------------------------------------------------------------


def _rule(numpy: str) -> Any:
    """The rule of the comparison's grid that calls NumPy's `numpy`."""
    return next(rule for rule in compare.RULES if rule.numpy == numpy)


def _row_id(at: int) -> str:
    return str(compare.ROWS[at].case.text(compare.ROWS[at].numpy))


@pytest.mark.parametrize("at", range(len(compare.ROWS)), ids=_row_id)
def test_each_named_call_answers_as_it_did(at: int) -> None:
    """Each witness of a decision: the rules, answering for array-api-strict, never claim what it did not do."""
    row = compare.ROWS[at]
    measured = DATA["libraries"][NAME]["rows"][at]
    with compare.answering(_strict()):
        try:
            asked = _rule(row.numpy).ask(row.case)
        except sr.UnsupportedArgument:
            return
    call = row.case.text(row.numpy)
    if measured in ("no counterpart", "unmeasured") or measured.startswith("no counterpart"):
        return
    if isinstance(asked, sr.Known) and row.decision == "an out-of-range index array":
        # The rules take an index array by its shape, its positions within the axis: NumPy refuses this one too.
        assert not measured.startswith("(")
    elif isinstance(asked, sr.Known):
        assert compare._shape_text(tuple(asked.value)) == measured, f"{call}: {asked}, it gave {measured}"
    elif isinstance(asked, sr.Refused):
        assert not measured.startswith("("), f"{call}: {asked}, it gave {measured}"
        named = asked.refusal.raises
        assert _derives(measured, named), f"{call}: named {named}, it raised {measured}"


# Calls measured of array-api-strict 2.6.1, standard 2025.12, apart from the grid, with what it gives: a shape, or
# the class it raises.
MEASURED: list[tuple[str, tuple[Any, ...], dict[str, Any], str]] = [
    # Every axis named, or a `...`; `None` names none.
    ("index", ((2, 3), (0,)), {}, "IndexError"),
    ("index", ((2, 3), (0, ...)), {}, "(3,)"),
    ("index", ((2,), (None,)), {}, "IndexError"),
    ("index", ((), (None,)), {}, "(1,)"),
    ("index", ((2, 3), (...,)), {}, "(2, 3)"),
    # No bool as an index, while a bool array with no axes is a mask; a mask only as the whole key.
    ("index", ((), True), {}, "IndexError"),
    ("index", ((2,), (None, False)), {}, "IndexError"),
    ("index", ((), sr.Mask((), 0)), {}, "(0,)"),
    ("index", ((2, 3), sr.Mask((2, 3), 0)), {}, "(0,)"),
    ("index", ((2, 3), (sr.Mask((2,), 0), ...)), {}, "IndexError"),
    # A mask past the last axis is not checked, and NumPy answers.
    ("index", ((2, 3), (0, 0, sr.Mask((), 0))), {}, "(0,)"),
    # No list in a key.
    ("index", ((2, 3), [0, 1]), {}, "IndexError"),
    ("index", ((2, 3), (0, [0, 1])), {}, "IndexError"),
    # Index arrays beside integers and None only.
    ("index", ((2, 3), (sr.IntArray((2,)), 0)), {}, "(2,)"),
    ("index", ((2, 3), (sr.IntArray((2,)), sr.IntArray((2,)))), {}, "(2,)"),
    ("index", ((2, 3), (sr.IntArray((2,)), None, sr.IntArray((2,)))), {}, "(2, 1)"),
    ("index", ((2, 3), (sr.IntArray((2,)), slice(None))), {}, "IndexError"),
    ("index", ((2, 3), (sr.IntArray(()), slice(None))), {}, "IndexError"),
    ("index", ((2, 3), (sr.IntArray((2,)), ...)), {}, "IndexError"),
    # A slice's start and stop within its axis.
    ("index", ((3,), slice(None, 5)), {}, "IndexError"),
    ("index", ((3,), slice(-4, None)), {}, "IndexError"),
    ("index", ((3,), slice(-3, 3)), {}, "(3,)"),
    ("index", ((3,), slice(3, None)), {}, "(0,)"),
    ("index", ((2, 3), (..., slice(None, 5))), {}, "IndexError"),
    # Its checks come before NumPy's, a step of 0 among them.
    ("index", ((2, 3), (..., ...)), {}, "IndexError"),
    ("index", ((2, 3), (0, slice(None, None, 0))), {}, "ValueError"),
    ("index", ((2, 3), (slice(None, None, 0),)), {}, "IndexError"),
    # vecdot over a negative axis of the operands padded to one rank.
    ("vecdot", ((), (1,)), {}, "()"),
    ("vecdot", ((), (3,)), {}, "ValueError"),
    ("vecdot", ((1,), (1, 3)), {"axis": -2}, "(3,)"),
    ("vecdot", ((3,), (3,)), {"axis": 0}, "ValueError"),
    ("vecdot", ((), ()), {}, "IndexError"),
    ("vecdot", ((), ()), {"axis": -2}, "ValueError"),
    ("vecdot", ((3,), (3,)), {"axis": -2}, "ValueError"),
    ("vecdot", ((2, 3), (3,)), {}, "(2,)"),
    ("vecdot", ((2, 1), (3,)), {}, "ValueError"),
    ("vecdot", ((2, 3), (4, 3)), {}, "ValueError"),
    # outer of two vectors only.
    ("outer", ((2,), (3,)), {}, "(2, 3)"),
    ("outer", ((2, 2), (3,)), {}, "ValueError"),
    # squeeze with its axes named.
    ("squeeze", ((1, 2),), {}, "ValueError"),
    ("squeeze", ((1, 2), 0), {}, "(2,)"),
    # cumulative on 0-d with out-of-range axis and on non-0-d or flattened arrays (#473).
    ("cumulative", ((), None), {}, "(1,)"),
    ("cumulative", ((), 1), {}, "ValueError"),
    ("cumulative", ((), -2), {}, "ValueError"),
    ("cumulative", ((2, 3), None), {}, "(6,)"),
    ("cumulative", ((2, 3), 0), {}, "(2, 3)"),
    ("cumulative", ((2, 3), -1), {}, "(2, 3)"),
    ("cumulative", ((2, 3), 2), {}, "ValueError"),
    # reshape by a tuple only, NumPy integers in it too, where broadcast_to takes one size and a list (#353).
    ("reshape", ((2, 3), -1), {}, "TypeError"),
    ("reshape", ((2, 3), 6), {}, "TypeError"),
    ("reshape", ((2, 3), np.int64(6)), {}, "TypeError"),
    ("reshape", ((), []), {}, "TypeError"),
    ("reshape", ((2, 3), [6]), {}, "TypeError"),
    ("reshape", ((2, 3), [2, -1]), {}, "TypeError"),
    ("reshape", ((2, 3), (-1,)), {}, "(6,)"),
    ("reshape", ((2, 3), (np.int64(2), -1)), {}, "(2, 3)"),
    ("broadcast_to", ((3,), 3), {}, "(3,)"),
    ("broadcast_to", ((3,), [2, 3]), {}, "(2, 3)"),
    # repeat by one Python int, whatever the axis.
    ("repeat", ((2, 3), 2, 0), {}, "(4, 3)"),
    ("repeat", ((2, 3), np.int64(2), 0), {}, "TypeError"),
    ("repeat", ((2, 3), np.uint8(2)), {}, "TypeError"),
    ("repeat", ((2, 3), 2, np.int64(0)), {}, "(4, 3)"),
    ("tile", ((2, 3), (np.int64(2),)), {}, "(2, 6)"),
    # result_type needs an array or a type beside Python numbers, and promotes no integer with a float.
    ("result_type", (1, 2.0), {}, "ValueError"),
    ("result_type", ("int8", 1), {}, "int8"),
    ("result_type", ("int8", 1.0), {}, "TypeError"),
    ("result_type", ("int8", "float32"), {}, "TypeError"),
]


@pytest.mark.parametrize(("rule", "args", "kwargs", "measured"), MEASURED, ids=str)
def test_calls_answer_as_it_did(rule: str, args: tuple[Any, ...], kwargs: dict[str, Any], measured: str) -> None:
    asked = getattr(_strict(), rule)(*args, **kwargs)
    if measured.startswith("("):
        assert asked == sr.Known(ast.literal_eval(measured)), asked
    elif measured[0].islower():
        assert asked == sr.Known(measured), asked
    else:
        assert isinstance(asked, sr.Refused), asked
        assert _derives(measured, asked.refusal.raises), asked


# --- what the rules leave Unknown for array-api-strict ---------------------------------


def test_a_key_whose_sizes_decide_its_refusal_is_unknown() -> None:
    strict = _strict()
    # A slice bound beside an axis whose size is a name.
    answer = strict.index(("n",), slice(None, 5))
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((5,)) and "-n to n" in answer.reason
    assert strict.index(("n+5",), slice(None, 5)) == sr.Known((5,))
    assert _kind(strict.index(("n",), slice(None, 5), facts=sr.Facts().at_most("n", 4))) == "index-slice-bounds"
    # A run leaves the number of axes open, and so whether the key names them all.
    assert isinstance(strict.index(("*B", 3), (0,)), sr.Unknown)
    assert _kind(strict.index(("*B", 3, 4), (0,))) == "index-every-axis"
    assert strict.index(("*B", 3), (..., 0)) == sr.Known((sr.Run("B"),))


def test_a_shape_argument_of_zeros_like_has_no_counterpart() -> None:
    answer = _strict().like((2, 3), (4,))
    assert isinstance(answer, sr.Unknown) and "takes no shape=" in answer.reason
    assert _strict().like((2, 3)) == sr.Known((2, 3))


def test_cumulative_on_0d_with_axis_0_or_minus_1_is_unknown() -> None:
    """Issue #473: `cumulative_sum` gives `(1,)` on 0-d with axis 0/-1 while `cumulative_prod` raises `ValueError`."""
    strict = sr.library(NAME)
    for axis in (0, -1, np.int64(0), np.int32(-1)):
        answer = strict.cumulative((), axis=axis)
        assert isinstance(answer, sr.Unknown), (axis, answer)
        assert answer.likely is None and answer.cases is None
        assert "cumulative_sum" in answer.reason and "cumulative_prod" in answer.reason
    assert strict.cumulative((), axis=None) == sr.Known((1,))
    out_of_range = strict.cumulative((), axis=1)
    assert isinstance(out_of_range, sr.Refused)
    assert (out_of_range.refusal.kind, out_of_range.refusal.raises) == ("axis-out-of-range", "ValueError")
    # `requires` does not prove a chain whose step runs `cumulative((), axis=0)` under array-api-strict.
    pre = strict.requires(Chain({"x": ()}, [Step("cumulative", Ref("x"), axis=0)]))
    assert not pre.complete and str(pre.guard) != "True"
    assert str(strict.requires(Chain({"x": ("n",)}, [Step("cumulative", Ref("x"), axis=0)])).guard) == "True"


def test_a_step_with_a_shape_or_count_it_does_not_take_never_runs() -> None:
    """`requires` never gives the guard `True` to a chain with such a step, which NumPy runs (#353)."""
    strict = _strict()
    for step in (Step("reshape", Ref("x"), -1), Step("reshape", Ref("x"), [-1]), Step("repeat", Ref("x"), np.int64(2))):
        assert str(strict.requires(Chain({"x": ("n", "m")}, [step])).guard) == "False", step
        assert str(sr.requires(Chain({"x": ("n", "m")}, [step])).guard) == "True", step
    for step in (Step("reshape", Ref("x"), (-1,)), Step("repeat", Ref("x"), 2)):
        assert str(strict.requires(Chain({"x": ("n", "m")}, [step])).guard) == "True", step
    # Sizes that are names are refused by how they are written, not left open.
    assert _kind(strict.reshape(("n",), "n")) == _kind(strict.reshape(("n",), ["n"])) == "shape-not-a-tuple"
    assert strict.reshape((2, 3), -1).refusal.raises == "TypeError"  # type: ignore[union-attr]
    assert strict.reshape((2, 3), [6]).refusal.raises == "TypeError"  # type: ignore[union-attr]
    assert strict.repeat((2, 3), np.int64(2)).refusal.raises == "TypeError"  # type: ignore[union-attr]
    assert strict.reshape(("n",), ("n",)) == strict.reshape(("n",), "n,") == sr.Known((sr.dim("n"),))
    # Several counts stand for an array of them, and a count that is a name for a Python int.
    assert strict.repeat((2, 3), [1, 2], 0) == sr.Known((3, 3))
    assert strict.repeat(("n",), "k") == sr.repeat(("n",), "k")


def test_vecdot_with_a_run_is_answered_where_the_axis_is_each_operands_own() -> None:
    strict = _strict()
    assert strict.vecdot(("*B", 3), (3,)) == sr.Known((sr.Run("B"),))
    assert isinstance(strict.vecdot(("*B", 3), (3,), axis=-2), sr.Unknown)
    assert _kind(strict.vecdot(("*B", 3), (3,), axis=0)) == "vecdot-axis"


def test_index_with_a_run_refuses_keys_refused_at_every_length() -> None:
    """Issue #332: `index-every-axis` reads `min_rank`, and `index-mask-alone` holds whenever every run has an axis."""
    strict = _strict()
    some = sr.Facts().rank_at_least("B", 1)
    two = sr.Facts().rank_at_least("B", 2)
    mask = sr.Mask((), 1)
    # Keys naming fewer axes than `min_rank` are refused at every length allowed by the facts.
    refused_cases: list[tuple[tuple[object, ...], object, sr.Facts | None, str, range]] = [
        (("*B",), (), some, "index-every-axis", range(1, 4)),
        ((2, "*B"), 0, some, "index-every-axis", range(1, 4)),
        (("*B",), (0,), two, "index-every-axis", range(2, 4)),
        (("k", "*C"), (..., mask), None, "index-mask-alone", range(0, 4)),
        (("k", "*C"), (mask, ...), None, "index-mask-alone", range(0, 4)),
        (("k", "*C"), (mask, 0), None, "index-mask-alone", range(0, 4)),
        (("*B",), (..., mask), some, "index-mask-alone", range(1, 4)),
    ]
    for shape, key, facts, expected_kind, lengths in refused_cases:
        answer = strict.index(shape, key, facts=facts)  # type: ignore[arg-type]
        assert _kind(answer) == expected_kind, (shape, key, facts, answer)
        for length in lengths:
            concrete = tuple(
                d
                for entry in shape
                for d in ((3,) * length if entry in ("*B", "*C") else (5 if entry == "k" else entry,))
            )
            assert _kind(strict.index(concrete, key)) == expected_kind, (shape, length, key)  # type: ignore[arg-type]
    # Without facts (or when a short run leaves no axis for the mask), the answer stays `Unknown`.
    for shape, key, facts, short in [
        (("*B",), (), None, 0),
        (("*B",), (..., mask), None, 0),
        (("k", "*C"), (0, mask), None, 0),
        (("*B",), (0, mask), some, 1),
    ]:
        answer = strict.index(shape, key, facts=facts)  # type: ignore[arg-type]
        assert isinstance(answer, sr.Unknown), (shape, key, facts, answer)
        # At the shortest allowed length, the key is accepted; at length 3, it is refused.
        for length, expect_refused in ((short, False), (3, True)):
            concrete = tuple(
                d
                for entry in shape
                for d in ((3,) * length if entry in ("*B", "*C") else (5 if entry == "k" else entry,))
            )
            got = strict.index(concrete, key)  # type: ignore[arg-type]
            assert isinstance(got, sr.Refused) is expect_refused, (shape, key, length, got)


# --- the rules held -------------------------------------------------------------------


def test_the_rules_not_held_say_why() -> None:
    held = _held()
    for name, why in _dialect.ARRAY_API_STRICT_NOT_HELD.items():
        assert name not in _dialect.ARRAY_API_STRICT_HELD and why.startswith("the Array API"), name
    pad = held.pad((3,), 1)
    assert isinstance(pad, sr.Unknown) and "the Array API has no pad" in pad.reason
    assert isinstance(held.dot((3,), (3,)), sr.Unknown)
    assert held.index((3, 4), (0, ...)) == sr.Known((4,))
    assert held.result_type("int8", "int16") == sr.Known("int16")


def test_it_is_public_as_measured() -> None:
    """`sr.library("array-api-strict")` is the profile measured, with its rules held, and takes only the limits."""
    assert _dialect.MEASURED[NAME] == (ARRAY_API_STRICT, _dialect.ARRAY_API_STRICT_BUGS, _dialect.ARRAY_API_STRICT_HELD)
    strict = sr.library(NAME)
    assert strict is sr.library(NAME) and strict.name == NAME
    assert repr(strict) == "shaperules.library('array-api-strict')"
    assert strict.held == _dialect.ARRAY_API_STRICT_HELD and dict(strict.bugs) == {} and len(strict.held) == 44
    assert _kind(strict.index((2,), True)) == "index-bool"
    assert strict.pad((3,), 1) == _held().pad((3,), 1)
    with pytest.raises(TypeError, match=r"library\('array-api-strict'\) does not take the settings given: device"):
        sr.library(NAME, device="cpu")
    small = sr.library(NAME, max_axes=8)
    assert small is sr.library(NAME, max_axes=8) and small is not strict
    assert _kind(small.expand_dims((1,) * 8, 0)) == "too-many-axes"


def test_it_takes_32_axes_an_operand_where_it_calls_broadcast_arrays() -> None:
    """`broadcast_shapes`, `broadcast_arrays`, `vecdot` and `clip` delegate to `np.broadcast_arrays` (32-axis cap)."""
    assert dict(ARRAY_API_STRICT.operand_axes) == {
        "broadcast": 32, "broadcast_arrays": 32, "vecdot": 32, "clip": 32
    }
    w32, w33 = (1,) * 32, (1,) * 33
    lib = sr.library(NAME, max_axes=64)
    plain = sr.library(NAME)
    # 33-axis calls refuse as `too-many-axes` with `RuntimeError`.
    for answer in (
        lib.broadcast(w33, w33),
        lib.broadcast(w33, ()),
        lib.broadcast((1,) * 32 + (2,), (3,)),
        lib.broadcast_arrays(w33, w33),
        lib.broadcast_arrays(w33, ()),
        lib.broadcast_arrays((1,) * 32 + (2,), (3,)),
        lib.vecdot(w33, w33),
        lib.vecdot(w33, ()),
        lib.vecdot((), w33),
        lib.vecdot(w33, w33, -1),
        lib.vecdot(a=w33, b=w33, axis=-2),
        lib.vecdot(w33, b=w33, axis=-33),
        lib.vecdot((2,) + w32, (3,) + w32),
        lib.clip(w33, (), ()),
        lib.clip(w33, (), None),
        lib.clip(w33, None, ()),
        lib.clip((), w33, None),
        lib.clip((1,) * 32 + (2,), (3,), None),
    ):
        assert isinstance(answer, sr.Refused), answer
        assert (answer.refusal.kind, answer.refusal.raises) == ("too-many-axes", "RuntimeError"), answer
    # 32-axis calls and unbounded `clip` succeed.
    assert lib.broadcast(w32, w32) == sr.Known(w32)
    assert lib.broadcast_arrays(w32, w32) == sr.Known(w32)
    assert lib.vecdot(w32, w32) == sr.Known((1,) * 31)
    assert lib.vecdot(w32, w32, axis=-32) == sr.Known((1,) * 31)
    assert lib.clip(w33, None, None) == sr.Known(w33)
    assert lib.clip(w32, (), ()) == sr.Known(w32)
    assert plain.clip(w33, (), ()) == sr.Known(w33)
    # `vecdot` checks `axis` and contracted sizes before `np.broadcast_arrays`.
    core = lib.vecdot(w32 + (2,), w32 + (3,))
    assert isinstance(core, sr.Refused) and (core.refusal.kind, core.refusal.raises) == ("vecdot-core", "ValueError")
    core_scalar = lib.vecdot(w32 + (2,), ())
    assert isinstance(core_scalar, sr.Refused)
    assert (core_scalar.refusal.kind, core_scalar.refusal.raises) == ("vecdot-core", "ValueError")
    bad_axis = lib.vecdot(w33, w33, axis=0)
    assert isinstance(bad_axis, sr.Refused)
    assert (bad_axis.refusal.kind, bad_axis.refusal.raises) == ("vecdot-axis", "ValueError")
    oor_axis = lib.vecdot(w33, w33, axis=-34)
    assert isinstance(oor_axis, sr.Refused) and oor_axis.refusal.kind == "axis-out-of-range"
    # Symbolic contracted sizes and runs that leave `axis` open stay `Unknown` (not unsound `RuntimeError`).
    assert isinstance(lib.vecdot(w32 + ("n",), w32 + (3,)), sr.Unknown)
    assert isinstance(lib.vecdot(("*B",) + w33, w33, axis=-34), sr.Unknown)
    # Operands past `max_axes` are left to the rule, and `max_axes=None` stays unchanged.
    assert lib.vecdot((1,) * 65, (1,) * 65) == sr.Known((1,) * 64)
    assert plain.broadcast(w33, w33) == sr.Known(w33)
    assert plain.broadcast_arrays(w33, w33) == sr.Known(w33)
    assert plain.vecdot(w33, w33) == sr.Known(w32)
    # `max_axes` result refusals not from `operand_axes` still name `Exception`.
    res = lib.expand_dims((1,) * 64, 0)
    assert isinstance(res, sr.Refused) and (res.refusal.kind, res.refusal.raises) == ("too-many-axes", "Exception")


def test_repeat_negative_count_intp_overflow() -> None:
    """`array-api-strict` shares NumPy's signed 64-bit `size * count` wraparound in `repeat`."""
    strict = sr.library(NAME)
    intp = 2**63
    for shape, repeats, axis in (
        ((2,), -intp, None),
        ((2,), -intp, 0),
        ((2,), [-intp], 0),
        ((4,), -(intp // 2), 0),
        ((2,), -(intp // 2) - 1, 0),
    ):
        answer = strict.repeat(shape, repeats, axis)
        assert isinstance(answer, sr.Unknown) and "overflows signed 64-bit intp" in answer.reason, (
            shape, repeats, axis, answer
        )
    for shape, repeats, axis in (
        ((2,), -(intp // 2), 0),
        ((3,), -intp, 0),
        ((1,), -intp, 0),
    ):
        assert _kind(strict.repeat(shape, repeats, axis)) == "negative-size"
    empty_rep = strict.repeat((0,), -intp, 0)
    assert isinstance(empty_rep, sr.Unknown) and isinstance(empty_rep.likely, sr.Refused)
    assert empty_rep.likely.refusal.kind == "negative-size"


def test_index_0d_mask_beside_run_checks_min_paired_length() -> None:
    """A 0-d mask beside a run refuses only when paired at every valid rank (#438)."""
    strict = sr.library(NAME)
    mask = sr.Mask((), 0)
    assert _kind(strict.index(("*B", 2), (..., mask, slice(None, 2)))) == "index-mask-alone"
    assert isinstance(strict.index(("*B", 2), (..., slice(None, 2), mask)), sr.Unknown)
    assert (
        _kind(strict.index(("*B", 2), (..., slice(None, 2), mask), facts=sr.Facts().rank_at_least("B", 1)))
        == "index-mask-alone"
    )
    assert isinstance(strict.index((2, "*B", 2), (..., slice(None, 2), mask, slice(None, 2))), sr.Unknown)

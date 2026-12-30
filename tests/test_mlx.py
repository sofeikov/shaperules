"""MLX's profile: its decisions, against what MLX answered when it was measured.

The profile is checked against MLX itself, call by call on the
comparison's grid, by `tools/check_profile.py --library mlx`. This file
needs no MLX: it holds the profile to the named calls of
`tools/comparison.json`, the witnesses of each decision, to calls measured
of MLX 0.32.5 apart from the grid, and to NumPy's profile everywhere MLX
was not measured to differ.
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
from shaperules._libraries.mlx import MLX
from shaperules._libraries.records import (
    AxesSpelling,
    Empty,
    IntRole,
    Promotion,
    RepeatedAxisOrder,
    ScalarRepeat,
    ZeroDAxis,
)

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


def fields(record: object) -> dict[str, object]:
    return {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}  # type: ignore[arg-type]


def differing(a: object, b: object) -> set[str]:
    return {name for name, value in fields(a).items() if fields(b)[name] != value}


def _mlx() -> _dialect.Dialect:
    """The rules answering for MLX, every rule held."""
    return _dialect.Dialect(MLX, _dialect.RULES, _dialect.MLX_BUGS)


def _held() -> _dialect.Dialect:
    """The rules answering for MLX, its held set, and why the others are not."""
    return _dialect.Dialect(MLX, _dialect.MLX_HELD, _dialect.MLX_BUGS, why_not=_dialect.MLX_NOT_HELD)


def _derives(raised: str, named: str) -> bool:
    """Whether a class MLX raised, by its name, is the class named or derives from it."""
    found = getattr(builtins, raised, None)
    if isinstance(found, type):
        return named in {c.__name__ for c in found.__mro__}
    return named == "Exception" or named == raised


def _kind(answer: object) -> str:
    assert isinstance(answer, sr.Refused), answer
    return answer.refusal.kind


# --- the values ----------------------------------------------------------------------


def test_the_types_and_exceptions_are_mlxs_own() -> None:
    assert MLX.types is generated.load("mlx")
    assert MLX.raises == raises.MLX
    assert MLX.promotion is Promotion.LEFT_FOLD
    assert MLX.versions.newest == tuple(int(part) for part in MLX.types.version.split(".")[:2])
    # No complex128, and `mx.result_type` takes no Python number.
    assert "complex128" not in MLX.types.names and "bfloat16" in MLX.types.names
    assert MLX.dtypes.numbers_promoted is False and NUMPY.dtypes.numbers_promoted is True


def test_mlx_differs_from_numpy_where_it_was_measured_to() -> None:
    assert differing(NUMPY.indexing, MLX.indexing) == {
        "booleans", "empty_ellipsis_separates", "int_beside_arrays", "lone_key_taken", "max_index_arrays", "max_key",
        "negative_doubled", "written_positions", "zero_step_unknown",
    }
    assert MLX.indexing.int_beside_arrays is IntRole.GATHERED
    assert MLX.indexing.booleans is not None and MLX.indexing.booleans.raises == "ValueError"
    assert differing(NUMPY.axes, MLX.axes) == {"moveaxis_one_axis", "squeeze_repeated_axis", "zero_d"}
    assert MLX.axes.zero_d is ZeroDAxis.REFUSE
    assert differing(NUMPY.joins, MLX.joins) == {"stack_none_is_zero"}
    assert MLX.joins.stack_none_is_zero is True
    assert differing(NUMPY.products, MLX.products) == {
        "axes_spelling", "negative_count_refused", "repeated_axis_out_of_range",
    }
    assert MLX.products.axes_spelling is AxesSpelling.ANY_INTEGERS_TWO_SEQUENCES
    assert MLX.products.repeated_axis_out_of_range is RepeatedAxisOrder.RANGE_FIRST
    assert differing(NUMPY.functions, MLX.functions) == {
        "broadcast_needs_shapes", "clip_needs_a_bound", "diff_axis_first", "diff_needs_an_axis", "int_as_shape",
        "pad_modes", "pad_negative", "pad_single_widths", "repeat_negative_refused", "repeat_one_count",
        "repeat_scalar_axis", "reshape_negative_unknown", "tile_negative_refused",
    }
    assert MLX.functions.repeat_scalar_axis is ScalarRepeat.REFUSED
    assert MLX.functions.int_as_shape == frozenset({"tile"})
    assert MLX.functions.pad_modes == frozenset({"constant", "edge"})


NO_COUNTERPART = {
    "average", "ptp", "percentile", "quantile", "nanargmax", "nanargmin", "nanmax", "nanmean", "nanmedian", "nanmin",
    "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum", "nanvar",
}
"""NumPy's reductions MLX has none of: the adapter's table lists no call for them."""


def test_mlx_has_every_reduction_numpy_has_but_sixteen() -> None:
    assert set(NUMPY.reductions) - set(MLX.reductions) == NO_COUNTERPART
    assert set(MLX.reductions) <= set(NUMPY.reductions)
    for name in NO_COUNTERPART:
        assert DATA["libraries"]["mlx"]["calls"][name] == [], name
        assert isinstance(_mlx().reduce_shape(name, (2,)), sr.Unknown), name


@pytest.mark.parametrize("name", sorted(set(NUMPY.reductions) - NO_COUNTERPART))
def test_each_reduction_is_as_measured(name: str) -> None:
    mlx, numpy = MLX.reductions[name], NUMPY.reductions[name]
    expected = {"median": Empty.REFUSE, "argmax": Empty.REFUSE_ANY_EMPTY, "argmin": Empty.REFUSE_ANY_EMPTY}
    assert mlx.empty is expected.get(name, numpy.empty)
    assert differing(numpy, mlx) <= {"empty", "several_axes_empty_kept"}


# --- the named calls -------------------------------------------------------------------


def _rule(numpy: str) -> Any:
    """The rule of the comparison's grid that calls NumPy's `numpy`."""
    return next(rule for rule in compare.RULES if rule.numpy == numpy)


def _row_id(at: int) -> str:
    return str(compare.ROWS[at].case.text(compare.ROWS[at].numpy))


@pytest.mark.parametrize("at", range(len(compare.ROWS)), ids=_row_id)
def test_each_named_call_answers_as_mlx_did(at: int) -> None:
    """Each witness of a decision: the rules, answering for MLX, never claim what MLX did not do."""
    row = compare.ROWS[at]
    measured = DATA["libraries"]["mlx"]["rows"][at]
    with compare.answering(_mlx()):
        try:
            asked = _rule(row.numpy).ask(row.case)
        except sr.UnsupportedArgument:
            return
    call = row.case.text(row.numpy)
    if measured in ("no counterpart", "unmeasured") or measured.startswith("no counterpart"):
        return
    # MLX takes an index array alone unchecked, so the row NumPy refuses for its positions is answered too.
    if isinstance(asked, sr.Known):
        assert compare._shape_text(tuple(asked.value)) == measured, f"{call}: {asked}, mlx gave {measured}"
    elif isinstance(asked, sr.Refused):
        assert not measured.startswith("("), f"{call}: {asked}, mlx gave {measured}"
        named = asked.refusal.raises
        assert _derives(measured, named), f"{call}: named {named}, mlx raised {measured}"


# Calls measured of MLX 0.32.5 apart from the grid, with what it gives: a shape, or the class it raises.
MEASURED: list[tuple[str, tuple[Any, ...], dict[str, Any], str]] = [
    # One integer or index array alone is taken: unchecked, and refused on an empty axis. In a tuple, checked.
    ("index", ((1,), 2), {}, "()"),
    ("index", ((1,), (2,)), {}, "ValueError"),
    ("index", ((0,), 0), {}, "ValueError"),
    ("index", ((0, 0), [0, 1]), {}, "ValueError"),
    # Beside an index array, one of no axes too, the integers are gathered, unchecked.
    ("index", ((3, 4), (sr.IntArray(()), 9)), {}, "()"),
    ("index", ((3,), (sr.IntArray(()),)), {}, "()"),
    ("index", ((0, 3), (sr.IntArray(()),)), {}, "ValueError"),
    # A negative integer of a tuple with no index array is brought into range twice: -2n <= i <= -n - 2 is taken.
    ("index", ((2, 3), (-4,)), {}, "(3,)"),
    ("index", ((2, 0), (-4,)), {}, "(0,)"),
    ("index", ((0, 2, 0, 0), (slice(None), -4)), {}, "(0, 0, 0)"),
    ("index", ((3, 2), (-5,)), {}, "(2,)"),
    ("index", ((3, 2), (-6, 0)), {}, "()"),
    ("index", ((2, 3, 4), (..., -6)), {}, "(2, 3)"),
    ("index", ((1, 2), (None, -2)), {}, "ValueError"),
    ("index", ((2, 3), (-3,)), {}, "ValueError"),
    ("index", ((2, 3), (-5,)), {}, "ValueError"),
    ("index", ((4, 2), (-5,)), {}, "ValueError"),
    ("index", ((4, 2), (-6,)), {}, "(2,)"),
    ("index", ((2, 3), (-4, sr.IntArray((2,)))), {}, "(2,)"),
    # A `...` that stands for no axis is nothing between index arrays, or one and an integer (#352); one for an axis is.
    ("index", ((5, 3, 4), (slice(None), sr.IntArray((2,)), ..., 0)), {}, "(5, 2)"),
    ("index", ((5, 3, 4), (slice(None), 0, ..., sr.IntArray((2,)))), {}, "(5, 2)"),
    ("index", ((5, 3, 4), (slice(None), sr.IntArray((2,)), ..., sr.IntArray((2,)))), {}, "(5, 2)"),
    ("index", ((5, 3), (None, sr.IntArray((2,)), ..., 0)), {}, "(1, 2)"),
    ("index", ((5, 3, 4, 6), (slice(None), sr.IntArray((2,)), ..., sr.IntArray((2,)))), {}, "(2, 5, 4)"),
    ("index", ((5, 3, 4), (slice(None), sr.IntArray((2,)), None, ..., 0)), {}, "(2, 5, 1)"),
    # No boolean index, a mask or a bool, read before the rest of the key.
    ("index", ((2,), sr.Mask((2,))), {}, "ValueError"),
    ("index", ((2,), (True,)), {}, "ValueError"),
    ("index", ((2, 3), (0, 9, sr.Mask((3,)))), {}, "ValueError"),
    # argmax refuses an empty array whatever the axis; median an empty axis.
    ("arg_reduce", ((2, 0), 0), {}, "ValueError"),
    ("reduce_shape", ("argmax", (2, 0), 0), {}, "ValueError"),
    ("reduce_shape", ("median", (0, 2), 0), {}, "ValueError"),
    ("reduce_shape", ("median", (2, 0), 0), {}, "(0,)"),
    ("reduce_shape", ("max", (0, 3), 1), {}, "(0,)"),
    ("reduce_shape", ("sum", (2, 3), ()), {}, "(2, 3)"),
    ("reduce_shape", ("sum", (), 0), {}, "IndexError"),
    # moveaxis and repeat take one axis and one count.
    ("moveaxis", ((2, 3, 4), 0, 1), {}, "(3, 2, 4)"),
    ("moveaxis", ((2, 3, 4), (0,), (1,)), {}, "TypeError"),
    ("repeat", ((3,), [1, 1, 1]), {}, "TypeError"),
    ("repeat", ((3,), 2), {}, "(6,)"),
    ("repeat", ((), 2), {"axis": 0}, "IndexError"),
    # tile takes one count, and refuses a negative one of an empty array; reshape and broadcast_to no integer.
    ("tile", ((2,), 3), {}, "(6,)"),
    ("tile", ((0,), (-1,)), {}, "ValueError"),
    ("reshape", ((6,), 6), {}, "TypeError"),
    ("broadcast_to", ((1,), 4), {}, "TypeError"),
    # broadcast_shapes needs a shape, and takes no integer as one.
    ("broadcast", (), {}, "ValueError"),
    ("broadcast", (3, (2, 1)), {}, "RuntimeError"),
    # diff reads its axis at n 0 too, and refuses an array with no axes whatever n is.
    ("diff", ((3,),), {"n": 0, "axis": 5}, "IndexError"),
    ("diff", ((),), {"n": 0}, "IndexError"),
    ("clip", ((2,), None, None), {}, "ValueError"),
    # tensordot: any integer as a count, not a negative one, and a pair only of two sequences.
    ("tensordot", ((2, 3), (3, 2), (1, 0)), {}, "TypeError"),
    ("tensordot", ((2, 3), (3, 2), ((1,), (0,))), {}, "(2, 2)"),
    ("tensordot", ((2, 3), (3, 2), -1), {}, "ValueError"),
    ("tensordot", ((2, 3), (3, 2), np.uint8(1)), {}, "(2, 2)"),
    # pad in mode edge, and a negative width of an array with no axes.
    ("pad", ((2,), 1), {"mode": "edge"}, "(4,)"),
    ("pad", ((), -1), {}, "()"),
    ("concatenate", ([(2,), (3,)],), {"axis": None}, "(5,)"),
    # stack compares the shapes before the axis.
    ("stack", ([(2,), (3,)],), {"axis": 5}, "ValueError"),
    ("stack", ([(2,), (2,)],), {"axis": 5}, "IndexError"),
    ("squeeze", ((2, 1), (0, 1)), {}, "ValueError"),
    ("transpose", ((3, 1, 2), (0, 0, 5)), {}, "ValueError"),
    # result_type takes no Python number.
    ("result_type", ("int8", 1), {}, "ValueError"),
]


@pytest.mark.parametrize(("rule", "args", "kwargs", "measured"), MEASURED, ids=str)
def test_calls_answer_as_mlx_did(rule: str, args: tuple[Any, ...], kwargs: dict[str, Any], measured: str) -> None:
    asked = getattr(_mlx(), rule)(*args, **kwargs)
    if measured.startswith("("):
        assert asked == sr.Known(ast.literal_eval(measured)), asked
    else:
        assert isinstance(asked, sr.Refused), asked
        assert _derives(measured, asked.refusal.raises), asked


# --- what the rules leave Unknown for MLX ------------------------------------------------


def test_a_take_from_an_empty_axis_that_picks_nothing_is_unknown() -> None:
    """MLX's gather refuses unless the slice it gathers is empty, which it reads before some slices and not others.

    Measured: `a(0, 0)[array(0),]` is `(0,)`, `a(2, 0)[:0, array([0, 0])]`
    is `(0, 2)`, and `a(2, 0, 3)[:, array([0, 0]), :0]` raises `ValueError`.
    """
    mlx = _mlx()
    for shape, key in (
        ((0, 0), (sr.IntArray(()),)), ((2, 0), (slice(None, 0), sr.IntArray((2,)))),
        ((2, 0, 3), (slice(None), sr.IntArray((2,)), slice(None, 0))),
    ):
        answer = mlx.index(shape, key)
        assert isinstance(answer, sr.Unknown) and "index: mlx takes positions" in answer.reason, answer
    assert _kind(mlx.index((0, 3), (sr.IntArray((2,)),))) == "index-out-of-bounds"


def test_an_ellipsis_that_may_stand_for_no_axis_is_read_by_the_axes() -> None:
    """MLX reads by the axes whether index arrays stand together, so a run that may be empty leaves it open (#352)."""
    mlx, i = _mlx(), sr.IntArray(("k",))
    named = mlx.index(("b", "t", "h"), (slice(None), i, ..., 0))
    assert isinstance(named, sr.Unknown) and named.likely == sr.Known((sr.dim("b"), sr.dim("k")))
    facts = sr.Facts().at_least("b", 1).at_least("n", 1)
    open_ = mlx.index(("b", "*B", 3), (None, i, ..., 0), facts=facts)
    assert isinstance(open_, sr.Unknown) and "whether the run of axes is empty" in open_.reason
    # With no axis kept before the first of them, their axes go first either way, and two sizes that are the same
    # have no order.
    assert mlx.index(("b", "*B", 3), (i, ..., 0), facts=facts) == sr.Known((sr.dim("k"), sr.Run("B")))
    assert mlx.index((2, 4, "*B", 3), (slice(None), sr.IntArray((2,)), ..., 0)) == sr.Known((2, 2, sr.Run("B")))
    assert mlx.index((3, 4, "*B", 3), (slice(1, None), sr.IntArray((2,)), ..., 0)) == sr.Known((2, 2, sr.Run("B")))
    assert isinstance(mlx.index((5, 4, "*B", 3), (slice(None), sr.IntArray((2,)), ..., 0)), sr.Unknown)
    # An axis beside the run is always between them, and so they are apart; NumPy's are apart whatever the run.
    apart = sr.Known((sr.dim("k"), 1, sr.Run("B"), sr.dim("n")))
    assert mlx.index(("b", "*B", "n", 3), (None, i, ..., 0), facts=facts) == apart
    in_front = sr.Known((sr.dim("k"), 1, sr.Run("B")))
    assert sr.index(("b", "*B", 3), (None, i, ..., 0), facts=facts) == in_front
    # So does a fact that the run has an axis settle it.
    assert mlx.index(("b", "*B", 3), (None, i, ..., 0), facts=facts.rank_at_least("B", 1)) == in_front
    assert isinstance(mlx.index(("b", "*B", 3), (None, i, ..., 0), facts=facts.rank_at_least("C", 1)), sr.Unknown)
    # A doubt that both orders share keeps its likely reading: the arrays likely do not broadcast.
    doubted = mlx.index(("b", "*B", 3), (None, i, ..., sr.IntArray(("2*k",))), facts=facts)
    assert isinstance(doubted, sr.Unknown) and "whether the run of axes is empty" in doubted.reason
    assert doubted.doubts and isinstance(doubted.likely, sr.Refused)
    assert doubted.likely.refusal.kind == "index-broadcast"


def test_a_step_of_0_is_unknown() -> None:
    """MLX divides by the step: `(0,)` on Apple silicon, and on x86-64 the process ends with SIGFPE (#249)."""
    mlx = _mlx()
    for shape, key in (
        ((3,), slice(None, None, 0)), ((3, 4), (0, slice(None, None, 0))), (("n",), slice(None, None, sr.dim("k"))),
        ((3,), (slice(None, 5, 0),)),
    ):
        answer = mlx.index(shape, key)
        assert isinstance(answer, sr.Unknown) and "x86-64" in answer.reason and answer.likely is None, (shape, key)
    assert mlx.index((3,), slice(None, None, 2)) == sr.Known((2,))


def test_a_negative_integer_that_may_be_brought_into_range_twice_is_unknown() -> None:
    """`-4` of an axis of size `k` is taken at `k == 2`, refused at 0, 1 and 3, and in range from 4 (#249)."""
    mlx = _mlx()
    answer = mlx.index(("k", 3), (-4,))
    assert isinstance(answer, sr.Unknown) and "into range twice" in answer.reason and "k is 2" in answer.reason
    answer = mlx.index(("0", "k", "0", "0"), (slice(None), -4))
    assert isinstance(answer, sr.Unknown) and "into range twice" in answer.reason
    # From -1 to -3 the stretch is empty, and an axis known long enough, or too short for it, is read as NumPy's.
    assert mlx.index(("k", 3), (-3,)) == sr.index(("k", 3), (-3,))
    assert mlx.index(("k+4", 3), (-4,)) == sr.Known((3,))
    assert isinstance(mlx.index(("*b", 3), (-5,)), sr.Unknown)
    assert mlx.index(("*b", 3), (..., -5)) == sr.Known((sr.Run("b"),))
    # A lone integer is a take, not a tuple's: unchecked.
    assert mlx.index((2, 3), -3) == sr.Known((3,))
    # Part 3c (#463): `_doubled` preserves the likely answer from `_indexed`.
    doubled_likely = mlx.index(("b", "t", "h"), (slice(None), -4))
    assert isinstance(doubled_likely, sr.Unknown) and "into range twice" in doubled_likely.reason
    assert doubled_likely.likely == sr.Known((sr.dim("b"), sr.dim("h")))
    k_likely = mlx.index(("k", 3), (-4,))
    assert isinstance(k_likely, sr.Unknown) and k_likely.likely == sr.Known((3,))
    refused_likely = mlx.index(("k", 0), (-4, 0))
    assert isinstance(refused_likely, sr.Unknown) and isinstance(refused_likely.likely, sr.Refused)


def test_a_pad_mode_mlx_has_not_is_unknown() -> None:
    mlx = _mlx()
    for mode in ("reflect", "wrap", "mean", "empty"):
        answer = mlx.pad((2, 3), 1, mode=mode)
        assert isinstance(answer, sr.Unknown) and answer.reason.startswith("pad: mlx's pad has no mode"), mode
    assert mlx.pad((2, 3), 1, mode="edge") == sr.Known((4, 5))


def test_the_bug_guards_answer_unknown() -> None:
    mlx = _mlx()
    # vecdot of operands of different ranks aligns them from the front.
    assert isinstance(mlx.vecdot((3,), (2, 3)), sr.Unknown)
    assert mlx.vecdot((2, 3), (2, 3)) == sr.Known((2,))
    # concatenate of one operand returns it, the axis unchecked.
    assert isinstance(mlx.concatenate([(2,)], axis=5), sr.Unknown)
    assert mlx.concatenate([(2,), (3,)], axis=0) == sr.Known((5,))
    # pad in mode edge of an axis that may hold no element, padded on one side only.
    assert isinstance(mlx.pad((0,), (1, 0), mode="edge"), sr.Unknown)
    # median over no axes flattens none.
    assert isinstance(mlx.reduce_shape("median", (2, 3), axis=()), sr.Unknown)
    assert mlx.reduce_shape("median", (), axis=()) == sr.Known(())


# --- the rules held -------------------------------------------------------------------


def test_the_rules_not_held_say_why() -> None:
    held = _held()
    for name, why in _dialect.MLX_NOT_HELD.items():
        assert name not in _dialect.MLX_HELD and why.startswith("MLX"), name
    partition = held.partition((3,), 1)
    assert isinstance(partition, sr.Unknown) and "kth" in partition.reason and "mlx" in partition.reason
    assert isinstance(held.dot((3,), (3,)), sr.Unknown)
    assert held.index((3, 4), 0) == sr.Known((4,))
    assert held.result_type("int8", "float16") == sr.Known("float16")


def test_mlx_is_public_as_measured() -> None:
    """`sr.library("mlx")` is the profile measured, with its bugs and its rules held, and takes only the limits."""
    assert _dialect.MEASURED["mlx"] == (MLX, _dialect.MLX_BUGS, _dialect.MLX_HELD)
    mlx = sr.library("mlx")
    assert mlx is sr.library("mlx") and mlx.name == "mlx" and repr(mlx) == "shaperules.library('mlx')"
    assert mlx.held == _dialect.MLX_HELD and dict(mlx.bugs) == _dialect.MLX_BUGS and len(mlx.held) == 47
    assert _kind(mlx.index((2,), sr.Mask((2,)))) == "index-boolean"
    assert mlx.partition((3,), 1) == _held().partition((3,), 1)
    with pytest.raises(TypeError, match=r"library\('mlx'\) does not take the settings given: device"):
        sr.library("mlx", device="cpu")
    small = sr.library("mlx", max_axes=8)
    assert small is sr.library("mlx", max_axes=8) and small is not mlx
    assert _kind(small.expand_dims((1,) * 8, 0)) == "too-many-axes"


def test_mlx_reshape_negative_size_below_minus_one_364() -> None:
    """Issue #364, case 5: MLX compares only element counts for negative reshape sizes below -1."""
    mlx = sr.library("mlx")
    for shape, target in (((0,), (0, -2)), ((0, 3), (-2, 0)), ((6,), (-2, -3))):
        answer = mlx.reshape(shape, target)
        assert isinstance(answer, sr.Unknown), (shape, target, answer)
        assert "mlx" in answer.reason and "negative size" in answer.reason
    refused = mlx.reshape((6,), (-2, 3))
    assert isinstance(refused, sr.Refused) and refused.refusal.kind == "reshape-size"
    signed = mlx.reshape(("n",), ("n-2", 0))
    assert isinstance(signed, sr.Unknown)
    assert signed.cases is None
    assert not isinstance(mlx.reshape((6,), (-2, "n-1")), sr.Refused)
    assert not isinstance(mlx.reshape((6,), (-2, -1)), sr.Refused)


def test_mlx_int32_argument_limits() -> None:
    """MLX 0.32.5 enforces signed 32-bit int limits on index/slice, pad, tile, repeat, like, reshape, broadcast_to."""
    mlx = sr.library("mlx")
    low, high = -(2**31), 2**31 - 1
    out_of_range = (-(2**63), low - 1, high + 1, 2**63 - 1)
    assert dict(MLX.arguments.int32_arguments) == {
        "index": "ValueError",
        "pad": "TypeError",
        "tile": "TypeError",
        "repeat": "TypeError",
        "like": "OverflowError",
        "reshape": "OverflowError",
        "broadcast_to": "OverflowError",
    }

    # --- index: lone int, tuple int, slice start/stop/step, gathered int ---
    for v in out_of_range:
        for key in (
            v,
            (v,),
            (v, sr.IntArray((1,))),
            (sr.IntArray((1,)), v),
            slice(v, None),
            slice(None, v),
            slice(None, None, v),
            (slice(v, None),),
            (slice(None, v),),
            (slice(None, None, v),),
            (slice(None), ..., slice(v, None)),
            (slice(None), ..., slice(None, v)),
            (slice(None), ..., slice(None, None, v)),
        ):
            answer = mlx.index((1, 1), key)
            assert isinstance(answer, sr.Refused) and answer.refusal.kind == "argument-overflow", (key, answer)
            assert answer.refusal.raises == "Exception"
    # Direct profile call preserves MLX's exact exception class before facade relabelling.
    with _set_mlx():
        raw = sr.index((1,), (high + 1,))
        assert isinstance(raw, sr.Refused) and raw.refusal.kind == "argument-overflow"
        assert raw.refusal.raises == "ValueError"
    # np.int64 outside int32 is rejected too.
    assert _kind(mlx.index((1,), (np.int64(high + 1),))) == "argument-overflow"
    assert _kind(mlx.index((1,), slice(np.int64(low - 1), None))) == "argument-overflow"
    # Boundaries inside int32 still answer normally.
    assert mlx.index((1,), high) == sr.Known(())
    assert mlx.index((1,), low) == sr.Known(())
    assert mlx.index((1,), slice(high, None)) == sr.Known((0,))
    assert mlx.index((1,), slice(low, None)) == sr.Known((1,))
    assert mlx.index((1,), slice(None, high)) == sr.Known((1,))
    assert mlx.index((1,), slice(None, low)) == sr.Known((0,))
    assert mlx.index((1,), slice(None, None, high)) == sr.Known((1,))
    assert mlx.index((1,), slice(None, None, low + 1)) == sr.Known((1,))
    assert isinstance(mlx.index((1,), slice(None, None, low)), sr.Unknown)
    # Precedence: bool refusal and zero-step Unknown stay ahead of int32 overflow.
    assert _kind(mlx.index((1,), (high + 1, True))) == "index-boolean"
    assert isinstance(mlx.index((1,), (slice(None, None, 0), high + 1)), sr.Unknown)
    assert isinstance(mlx.index((1,), slice(high + 1, 0, 0)), sr.Unknown)

    # --- pad, tile, repeat, like, reshape, broadcast_to ---
    for v in out_of_range:
        assert _kind(mlx.pad((1,), v)) == "argument-overflow"
        assert _kind(mlx.pad((), v)) == "argument-overflow"
        assert _kind(mlx.pad((1,), (0, v))) == "argument-overflow"
        assert _kind(mlx.pad((1,), ((0, v),))) == "argument-overflow"
        assert _kind(mlx.pad((1,), (-1, v))) == "argument-overflow"
        assert _kind(mlx.pad((0,), v, mode="edge")) == "argument-overflow"
        assert _kind(mlx.pad((1,), v, mode="reflect")) == "argument-overflow"
        assert _kind(mlx.tile((1,), v)) == "argument-overflow"
        assert _kind(mlx.tile((0,), (v,))) == "argument-overflow"
        assert _kind(mlx.tile((1,), (-1, v))) == "argument-overflow"
        assert _kind(mlx.repeat((1,), v)) == "argument-overflow"
        assert _kind(mlx.repeat((0,), v, axis=0)) == "argument-overflow"
        assert _kind(mlx.repeat((), v, axis=0)) == "argument-overflow"
        assert _kind(mlx.repeat((1,), v, axis=5)) == "argument-overflow"
        assert _kind(mlx.like((), (v,))) == "argument-overflow"
        assert _kind(mlx.like((), (0, v))) == "argument-overflow"
        assert _kind(mlx.like((), (-1, v))) == "argument-overflow"
        assert _kind(mlx.reshape((), (v,))) == "argument-overflow"
        assert _kind(mlx.reshape((0,), (0, v))) == "argument-overflow"
        assert _kind(mlx.reshape((6,), (-1, -1, v))) == "argument-overflow"
        assert _kind(mlx.reshape((6,), (-2, v))) == "argument-overflow"
        assert _kind(mlx.broadcast_to((1,), (v,))) == "argument-overflow"
        assert _kind(mlx.broadcast_to((0,), (v,))) == "argument-overflow"
        assert _kind(mlx.broadcast_to((2, 3), (v,))) == "argument-overflow"
        assert _kind(mlx.broadcast_to((1,), (-1, v))) == "argument-overflow"
    # Direct profile calls preserve exact MLX classes for each rule.
    with _set_mlx():
        for rule, call, expected in (
            ("pad", lambda: sr.pad((1,), np.int64(high + 1)), "TypeError"),
            ("tile", lambda: sr.tile((1,), (np.int64(high + 1),)), "TypeError"),
            ("repeat", lambda: sr.repeat((1,), np.int64(high + 1)), "TypeError"),
            ("like", lambda: sr.like((), (np.int64(high + 1),)), "OverflowError"),
            ("reshape", lambda: sr.reshape((), (np.int64(high + 1),)), "OverflowError"),
            ("broadcast_to", lambda: sr.broadcast_to((1,), (np.int64(high + 1),)), "OverflowError"),
        ):
            answer = call()
            assert isinstance(answer, sr.Refused) and answer.refusal.kind == "argument-overflow", (rule, answer)
            assert answer.refusal.raises == expected, (rule, answer)
    # Valid int32 boundaries still pass.
    assert mlx.pad((), high) == sr.Known(())
    assert mlx.pad((), low) == sr.Known(())
    assert mlx.tile((1,), high) == sr.Known((high,))
    assert mlx.tile((0,), (high,)) == sr.Known((0,))
    assert _kind(mlx.tile((1,), low)) == "negative-size"
    assert mlx.repeat((1,), high) == sr.Known((high,))
    assert mlx.repeat((0,), high, axis=0) == sr.Known((0,))
    assert _kind(mlx.repeat((1,), low)) == "negative-size"
    assert mlx.like((), (0, high)) == sr.Known((0, high))
    assert _kind(mlx.like((), (0, low))) == "negative-size"
    assert mlx.reshape((0,), (0, high)) == sr.Known((0, high))
    assert _kind(mlx.reshape((), (high,))) == "reshape-size"
    assert mlx.broadcast_to((1,), (high,)) == sr.Known((high,))
    assert _kind(mlx.broadcast_to((0,), (high,))) == "broadcast-to"
    assert _kind(mlx.broadcast_to((1,), (low,))) == "broadcast-to-negative"

    # String-encoded sizes outside int32 in like, reshape, broadcast_to, plus empty "()" string shapes.
    assert mlx.like((), "()") == sr.Known(())
    assert _kind(mlx.broadcast_to((1,), "()")) == "broadcast-to-rank"
    assert _kind(mlx.like((), f"{low - 1}")) == "argument-overflow"
    assert _kind(mlx.like((), f"({high + 1})")) == "argument-overflow"
    assert _kind(mlx.reshape((), (f"{high + 1}",))) == "argument-overflow"
    assert _kind(mlx.broadcast_to((1,), f"({low - 1})")) == "argument-overflow"
    assert _kind(mlx.broadcast_to((1,), (f"{low - 1}",))) == "argument-overflow"

    # Facts-pinned symbolic sizes outside int32.
    over = sr.Facts().at_least("n", high + 1)
    under = sr.Facts().equal("k", 0)
    assert _kind(mlx.index((1,), slice(sr.sym("n"), None), facts=over)) == "argument-overflow"
    assert _kind(mlx.index((1,), slice(sr.dims.sub(sr.sym("k"), 2**31 + 1), None), facts=under)) == "argument-overflow"
    assert _kind(mlx.pad((1,), "n", facts=over)) == "argument-overflow"
    assert _kind(mlx.tile((1,), ("n",), facts=over)) == "argument-overflow"
    assert _kind(mlx.repeat((1,), "n", facts=over)) == "argument-overflow"
    assert _kind(mlx.like((), ("n",), facts=over)) == "argument-overflow"
    assert _kind(mlx.reshape((0,), (0, "n"), facts=over)) == "argument-overflow"
    assert _kind(mlx.broadcast_to((1,), ("n",), facts=over)) == "argument-overflow"
    # Unbounded symbolic size or bound allowing 2**31 - 1 does not overflow.
    edge = sr.Facts().at_least("n", high)
    assert not isinstance(mlx.broadcast_to((1,), ("n",), facts=edge), sr.Refused)
    assert isinstance(mlx.pad((1,), "n"), sr.Unknown) or isinstance(mlx.pad((1,), "n"), sr.Known)

    # --- broadcast bug guard (mx.broadcast_shapes SIGABRTs on two operands past int32) ---
    for args in (
        ((0,), (high + 1,)),
        ((1,), (high + 1,)),
        ((high + 1,),),
        ((0,), (2**63 - 1,)),
        ((0,), ("n",)),
    ):
        facts = over if args == ((0,), ("n",)) else None
        answer = mlx.broadcast(*args, facts=facts)
        if args == ((0,), ("n",)) and facts is None:
            continue
        assert isinstance(answer, sr.Unknown) and "32-bit" in answer.reason, (args, answer)
    assert mlx.broadcast((high,),) == sr.Known((high,))
    assert _kind(mlx.broadcast((0,), (high,))) == "broadcast"


def test_mlx_like_numpy_scalar() -> None:
    """MLX 0.32.5 raises `RuntimeError (std::bad_cast)` when `mx.zeros` receives a bare NumPy integer scalar."""
    mlx = sr.library("mlx")
    assert "like" in mlx.bugs
    for scalar in (np.int64(2), np.int32(2), np.int8(2), np.uint8(2), np.int64(0), np.int64(-1), np.int64(2**31)):
        answer = mlx.like((), scalar)
        assert isinstance(answer, sr.Unknown) and "std::bad_cast" in answer.reason, (scalar, answer)
    assert mlx.like((), 2) == sr.Known((2,))
    assert mlx.like((), (np.int64(2),)) == sr.Known((2,))
    assert mlx.like((), (np.int32(2), np.int8(3))) == sr.Known((2, 3))


def test_mlx_index_slice_step_int32_overflow() -> None:
    """MLX computes slice lengths in signed 32-bit int, overflowing near `+-2**31` (#438)."""
    mlx = sr.library("mlx")
    assert "index" in mlx.bugs
    for step in (2**31 - 1, 2**31 - 6, -(2**31 - 1), -(2**31 - 6)):
        ans = mlx.index((7,), slice(None, None, step))
        assert isinstance(ans, sr.Unknown) and "32-bit" in ans.reason, (step, ans)
    assert mlx.index((7,), slice(None, None, 2**31 - 7)) == sr.Known((1,))
    assert mlx.index((7,), slice(None, None, -(2**31 - 7))) == sr.Known((1,))
    assert isinstance(mlx.index((1,), slice(None, None, -(2**31))), sr.Unknown)
    assert isinstance(mlx.index(("n",), slice(None, None, 2**31 - 6)), sr.Unknown)
    bounded = mlx.index(("n",), slice(None, None, 2**31 - 6), facts=sr.Facts().at_most("n", 6))
    assert isinstance(bounded, sr.Known)


def test_mlx_positions_on_empty_axis_likely_answer() -> None:
    """MLX empty-axis gather keeps `likely=None` when the gathered slice is provably empty (#438)."""
    mlx = sr.library("mlx")
    for shape, key in (
        ((0, 4, 0), (sr.IntArray((3,)),)),
        ((0, 0), (sr.IntArray((2,)),)),
        ((2, 0, 3), (slice(None), sr.IntArray((2,)), slice(None, 0))),
    ):
        ans = mlx.index(shape, key)
        assert isinstance(ans, sr.Unknown) and ans.likely is None, (shape, key, ans)
    assert _kind(mlx.index((0, 4), (sr.IntArray((3,)),))) == "index-out-of-bounds"
    sym = mlx.index((0, "n"), (sr.IntArray((3,)),))
    assert isinstance(sym, sr.Unknown) and isinstance(sym.likely, sr.Refused)


def test_mlx_edge_pad_allows_unpadded_empty_axes() -> None:
    """MLX 0.32.5 pads mode='edge' cleanly when every possibly-empty axis has width (0, 0)."""
    mlx = _mlx()
    assert mlx.pad(("b", 3, 32, 32), ((0, 0), (0, 0), (1, 1), (1, 1)), "edge") == sr.Known(
        (sr.dim("b"), 3, 34, 34)
    )
    assert mlx.pad((0, 3), ((0, 0), (1, 1)), "edge") == sr.Known((0, 5))
    assert mlx.pad((0, 3), ((0, 0), (0, 1)), "edge") == sr.Known((0, 4))
    assert mlx.pad((0, 0), ((0, 0), (0, 0)), "edge") == sr.Known((0, 0))
    assert mlx.pad((0, 3), 0, "edge") == sr.Known((0, 3))
    assert mlx.pad((0, 3), (0, 0), "edge") == sr.Known((0, 3))
    assert mlx.pad((0, 3), ((0, 0),), "edge") == sr.Known((0, 3))
    # Padding an empty or possibly-empty axis still triggers the MLX bug guard.
    for shape, width in (
        ((0, 3), ((1, 1), (0, 0))),
        ((0, 3), ((0, 1), (0, 0))),
        ((0, 3), (1, 0)),
        ((0, 3), 1),
        ((0,), (1, 0)),
        (("b", 3), ((1, 0), (0, 0))),
        (("b", 3), (("k", 0), (1, 1))),
        ((0, 3), (("k - 1", 0), (1, 1))),
    ):
        ans = mlx.pad(shape, width, "edge")
        assert isinstance(ans, sr.Unknown) and "edge it does not have" in ans.reason, (shape, width, ans)
    # Facts proving the axis is non-empty or its widths are zero clear the guard.
    assert mlx.pad(("b", 3), ((1, 0), (0, 0)), "edge", facts=sr.Facts().at_least("b", 1)) == sr.Known(
        (sr.dim("b+1"), 3)
    )
    assert mlx.pad(("b", 3), (("k", 0), (1, 1)), "edge", facts=sr.Facts().equal("k", 0)) == sr.Known(
        (sr.dim("b+k"), 5)
    )
    # Negative widths are refused in constant mode too, before reading the array.
    assert _kind(mlx.pad((0, 3), ((-1, 0), (0, 0)), "edge")) == "pad-width"
    # Direct Run-shape check on the guard helper: scalar/pair zero clears, non-zero keeps the guard.
    assert _dialect._edge_of_nothing(
        {"shape": ("*B", 0), "pad_width": 0, "mode": "edge", "facts": None}, sr.Unknown("placeholder")
    ) is None
    assert _dialect._edge_of_nothing(
        {"shape": ("*B", 0), "pad_width": (0, 0), "mode": "edge", "facts": None}, sr.Unknown("placeholder")
    ) is None
    assert _dialect._edge_of_nothing(
        {"shape": ("*B", 0), "pad_width": (1, 0), "mode": "edge", "facts": None}, sr.Unknown("placeholder")
    ) is not None
    # JAX's statistic guard stays untouched even when every width is (0, 0).
    jax_ans = sr.library("jax").pad((0, 3), ((0, 0), (0, 0)), "maximum")
    assert isinstance(jax_ans, sr.Unknown) and "statistic of nothing" in jax_ans.reason


def test_mlx_arg_reduce_attaches_nonempty_cases() -> None:
    """MLX's arg_reduce attaches nonempty_split cases matching reduce_shape('argmax', ...)."""
    from shaperules.chains import Chain, Ref, Step

    mlx = sr.library("mlx")
    # 1-d symbolic arg_reduce
    one_d = mlx.arg_reduce(("n",))
    one_d_argmax = mlx.reduce_shape("argmax", ("n",))
    assert isinstance(one_d, sr.Unknown) and one_d.cases is not None
    assert isinstance(one_d_argmax, sr.Unknown) and one_d_argmax.cases is not None
    req_1d = mlx.requires(Chain({"x": ("n",)}, [Step("arg_reduce", Ref("x"))]))
    req_1d_argmax = mlx.requires(Chain({"x": ("n",)}, [Step("reduce_shape", "argmax", Ref("x"))]))
    assert req_1d.complete is True
    assert str(req_1d.guard) == "n >= 1"
    assert req_1d.guard == req_1d_argmax.guard
    # 2-d symbolic arg_reduce with axis=0 requires both axes to be non-empty under MLX
    two_d = mlx.arg_reduce(("m", "n"), axis=0)
    two_d_argmax = mlx.reduce_shape("argmax", ("m", "n"), axis=0)
    assert isinstance(two_d, sr.Unknown) and two_d.cases is not None
    assert isinstance(two_d_argmax, sr.Unknown) and two_d_argmax.cases is not None
    req_2d = mlx.requires(Chain({"x": ("m", "n")}, [Step("arg_reduce", Ref("x"), axis=0)]))
    req_2d_argmax = mlx.requires(Chain({"x": ("m", "n")}, [Step("reduce_shape", "argmax", Ref("x"), axis=0)]))
    assert req_2d.complete is True
    assert req_2d.guard == req_2d_argmax.guard
    assert str(req_2d.guard) == "m >= 1 and n >= 1"
    req_2d_kd = mlx.requires(
        Chain({"x": ("m", "n")}, [Step("arg_reduce", Ref("x"), axis=0, keepdims=True)])
    )
    req_2d_kd_argmax = mlx.requires(
        Chain({"x": ("m", "n")}, [Step("reduce_shape", "argmax", Ref("x"), axis=0, keepdims=True)])
    )
    assert req_2d_kd.complete is True
    assert req_2d_kd.guard == req_2d_kd_argmax.guard
    # Concrete and fact-constrained calls still resolve cleanly.
    assert _kind(mlx.arg_reduce((2, 0), axis=0)) == "reduce-empty-array"
    assert mlx.arg_reduce((2, 3), axis=0) == sr.Known((3,))
    assert mlx.arg_reduce(("m", "n"), axis=0, facts=sr.Facts().at_least("m", 1).at_least("n", 1)) == sr.Known(
        (sr.dim("n"),)
    )
    # NumPy only requires the searched axis to be non-empty.
    req_np = sr.requires(Chain({"x": ("m", "n")}, [Step("arg_reduce", Ref("x"), axis=0)]))
    assert req_np.complete is True
    assert str(req_np.guard) == "m >= 1"


def _set_mlx() -> Any:
    """Context manager activating `MLX` directly (without facade relabelling)."""
    import contextlib

    @contextlib.contextmanager
    def active() -> Any:
        token = sr._context.LIBRARY.set(MLX)
        try:
            yield
        finally:
            sr._context.LIBRARY.reset(token)

    return active()

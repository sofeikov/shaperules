"""torch's profile: its decisions, against what torch answered when it was measured.

The profile is checked against torch itself, call by call on the
comparison's grid, by `tools/check_profile.py` in the `torch (profile)` job
of CI. This file needs no torch: it holds the profile to the named calls of
`tools/comparison.json`, the witnesses of each decision, to calls measured
of torch 2.15.0 apart from the grid, and to NumPy's profile everywhere torch
was not measured to differ.
"""
from __future__ import annotations

import ast
import builtins
import dataclasses
import enum
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _dialect
from shaperules._libraries import NUMPY, codes, generated, raises
from shaperules._libraries.records import (
    AxesSpelling,
    AxesTaken,
    CheckOrder,
    Decision,
    Empty,
    EmptyOperand,
    EmptyTuple,
    IntRole,
    MaskAxis,
    PadNegative,
    Promotion,
    RepeatedAxisOrder,
    ScalarRepeat,
    SqueezeOther,
    ZeroDAxis,
)
from shaperules._libraries.torch import TORCH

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


def _torch() -> _dialect.Dialect:
    """The rules answering for torch, every rule held."""
    return _dialect.Dialect(TORCH, _dialect.RULES, _dialect.TORCH_BUGS)


def _derives(raised: str, named: str) -> bool:
    """Whether a class torch raised, by its name, is the class named or derives from it."""
    found = getattr(builtins, raised, None)
    if isinstance(found, type):
        return named in {c.__name__ for c in found.__mro__}
    return named == "Exception" or named == raised


# --- the values ----------------------------------------------------------------------


def test_the_types_and_exceptions_are_torchs_own() -> None:
    assert TORCH.types is generated.load("torch")
    assert TORCH.raises == raises.TORCH
    assert TORCH.promotion is Promotion.LEFT_FOLD
    assert TORCH.versions.newest == tuple(int(part) for part in TORCH.types.version.split(".")[:2])


def test_torch_differs_from_numpy_where_it_was_measured_to() -> None:
    # The decisions of the page's table, "torch", where they are not NumPy's.
    assert differing(NUMPY.indexing, TORCH.indexing) == {
        "negative_step", "int_beside_arrays", "mask_axis", "several_ellipses", "empty_axis_positions",
        "empty_ellipsis_separates", "masks_before_broadcast", "list_as_tuple", "numpy_bool", "written_positions",
        "max_key", "max_index_arrays",
    }
    # torch takes a key of any length and any number of index arrays (#147).
    assert TORCH.indexing.max_key is None and TORCH.indexing.max_index_arrays is None
    assert TORCH.indexing.int_needs is NUMPY.indexing.int_needs
    assert TORCH.indexing.negative_step is not None and TORCH.indexing.negative_step.raises == "ValueError"
    assert TORCH.indexing.int_beside_arrays is IntRole.APPLIED_FIRST
    assert TORCH.indexing.mask_axis is MaskAxis.MUST_MATCH
    assert TORCH.indexing.several_ellipses is None
    assert TORCH.indexing.empty_axis_positions is Decision.REFUSE
    assert TORCH.indexing.list_as_tuple is True
    assert differing(NUMPY.axes, TORCH.axes) == {
        "zero_d", "squeeze_other", "check_order", "moveaxis_alike", "reduce_repeated_axis"
    }
    assert TORCH.axes.reduce_repeated_axis is RepeatedAxisOrder.REPEATED_FIRST
    assert TORCH.axes.zero_d is ZeroDAxis.RANK_ONE
    assert TORCH.axes.squeeze_other is SqueezeOther.IGNORE
    assert TORCH.axes.check_order is CheckOrder.AXIS_FIRST
    assert TORCH.joins.empty_1d_operand is EmptyOperand.DROPPED
    assert differing(NUMPY.products, TORCH.products) == {
        "contracted_one_broadcasts", "repeated_axis_out_of_range", "vecdot_broadcasts_first", "dot_vectors_only",
        "outer_vectors_only", "negative_count_refused", "axes_spelling",
    }
    assert TORCH.products.axes_spelling is AxesSpelling.INT_OR_TWO_SEQUENCES
    assert TORCH.products.repeated_axis_out_of_range is RepeatedAxisOrder.RANGE_FIRST
    assert differing(NUMPY.functions, TORCH.functions) == {
        "clip_needs_a_bound", "expand_dims_one_axis", "repeat_scalar_axis", "repeat_negative_refused",
        "diff_needs_an_axis", "searchsorted_batched", "pad_last_axes", "pad_negative", "diff_ends_strict",
        "broadcast_to_keeps_size",
        "int_as_shape",
    }
    assert TORCH.functions.repeat_scalar_axis is ScalarRepeat.REFUSED
    assert TORCH.functions.pad_negative is PadNegative.CROPS
    assert TORCH.functions.pad_last_axes == {"edge", "reflect", "wrap"}


NO_COUNTERPART = {"average", "nanargmax", "nanargmin", "nanmax", "nanmin", "nanprod", "nanstd", "nanvar", "ptp"}
"""NumPy's reductions torch has none of: the adapter's table lists no call for them."""


def test_torch_has_every_reduction_numpy_has_but_nine() -> None:
    assert set(NUMPY.reductions) - set(TORCH.reductions) == NO_COUNTERPART
    assert set(TORCH.reductions) <= set(NUMPY.reductions)
    for name in NO_COUNTERPART:
        assert DATA["libraries"]["torch"]["calls"][name] == [], name
        assert isinstance(_torch().reduce_shape(name, (2,)), sr.Unknown), name


ONE_DIM = {"max", "min", "prod", "median", "nanmedian", "quantile", "nanquantile", "percentile", "nanpercentile",
           "argmax", "argmin"}
EVERY_AXIS_FOR_NONE = {"sum", "nansum", "mean", "nanmean", "std", "var", "amax", "amin", "count_nonzero"}


@pytest.mark.parametrize("name", sorted(set(NUMPY.reductions) - NO_COUNTERPART))
def test_each_reduction_is_as_measured(name: str) -> None:
    torch = TORCH.reductions[name]
    assert torch.axes is (AxesTaken.ONE if name in ONE_DIM else AxesTaken.ANY)
    assert torch.empty_tuple is (EmptyTuple.ALL if name in EVERY_AXIS_FOR_NONE else EmptyTuple.NONE)
    assert torch.keepdims_needs_an_axis is (name in {"max", "min", "median", "nanmedian", "prod"})
    assert torch.keepdims_scalar_one is False
    assert torch.several_axes_empty_kept is Decision.ACCEPT
    expected = {
        "max": Empty.REFUSE, "min": Empty.REFUSE, "amax": Empty.REFUSE, "amin": Empty.REFUSE,
        "argmax": Empty.REFUSE, "argmin": Empty.REFUSE, "median": Empty.REFUSE_ON_AN_AXIS,
        "nanmedian": Empty.REFUSE_ON_AN_AXIS, "quantile": Empty.REFUSE_ANY_EMPTY,
        "nanquantile": Empty.REFUSE_ANY_EMPTY, "percentile": Empty.REFUSE_ANY_EMPTY,
        "nanpercentile": Empty.REFUSE_ANY_EMPTY,
    }
    assert torch.empty is expected.get(name, Empty.FINE)
    # torch.sum of (2, 3) over (0, 0, 5) raises IndexError for axis 5, torch.std RuntimeError for axis 0 twice.
    range_first = {"sum", "any", "all", "mean", "nanmean", "amax", "amin", "count_nonzero"}
    assert torch.repeated_axis is (RepeatedAxisOrder.RANGE_FIRST if name in range_first else None)
    if name in range_first:
        assert _torch().reduce_shape(name, (2, 3), (0, 0, 5)).refusal.kind == "axis-out-of-range"
    elif torch.axes is AxesTaken.ANY:
        assert _torch().reduce_shape(name, (2, 3), (0, 0, 5)).refusal.kind == "axis-repeated"


# --- the named calls -------------------------------------------------------------------


def _rule(numpy: str) -> Any:
    """The rule of the comparison's grid that calls NumPy's `numpy`."""
    return next(rule for rule in compare.RULES if rule.numpy == numpy)


def _row_id(at: int) -> str:
    return str(compare.ROWS[at].case.text(compare.ROWS[at].numpy))


@pytest.mark.parametrize("at", range(len(compare.ROWS)), ids=_row_id)
def test_each_named_call_answers_as_torch_did(at: int) -> None:
    """Each witness of a decision: the rules, answering for torch, never claim what torch did not do."""
    row = compare.ROWS[at]
    measured = DATA["libraries"]["torch"]["rows"][at]
    with compare.answering(_torch()):
        asked = _rule(row.numpy).ask(row.case)
    call = row.case.text(row.numpy)
    if isinstance(asked, sr.Known) and row.decision == "an out-of-range index array":
        # The rules take an index array by its shape, its positions within the axis: NumPy refuses this one too.
        assert _rule(row.numpy).ask(row.case) == asked
        assert not measured.startswith("(")
    elif isinstance(asked, sr.Known):
        assert compare._shape_text(tuple(asked.value)) == measured, f"{call}: {asked}, torch gave {measured}"
    elif isinstance(asked, sr.Refused):
        assert not measured.startswith("("), f"{call}: {asked}, torch gave {measured}"
        named = asked.refusal.raises
        assert _derives(measured, named), f"{call}: named {named}, torch raised {measured}"


# Calls measured of torch 2.15.0 apart from the grid, with what it gives: a shape, or the class it raises.
MEASURED: list[tuple[str, tuple[Any, ...], dict[str, Any], str]] = [
    # torch reads a key's items in order: an integer out of range before a negative step is its IndexError.
    ("index", ((0, 3), (0, slice(None, None, -1))), {}, "IndexError"),
    ("index", ((2, 3), (slice(None, None, -1), 5)), {}, "ValueError"),
    ("index", ((2, 3), (slice(None, None, -1),)), {}, "ValueError"),
    # keepdim only beside a dim, for the functions of one dim.
    ("reduce_shape", ("max", (2, 3)), {"keepdims": True}, "TypeError"),
    ("reduce_shape", ("prod", (2, 3)), {"keepdims": True}, "TypeError"),
    ("reduce_shape", ("amax", (2, 3)), {"keepdims": True}, "(1, 1)"),
    ("reduce_shape", ("sum", (2, 3)), {"axis": ()}, "()"),
    ("reduce_shape", ("any", (2, 3)), {"axis": ()}, "(2, 3)"),
    # median gives NaN over every axis of an empty array, and refuses an empty axis given.
    ("reduce_shape", ("median", (0, 3)), {}, "()"),
    ("reduce_shape", ("median", (0, 3), 0), {}, "IndexError"),
    ("reduce_shape", ("median", (0, 3), 1), {}, "(0,)"),
    # quantile refuses an empty array, whatever its axis.
    ("reduce_shape", ("quantile", (0, 2), 1), {}, "RuntimeError"),
    ("reduce_shape", ("quantile", (2, 0)), {}, "RuntimeError"),
    ("reduce_shape", ("quantile", (2, 3), 1), {}, "(2,)"),
    # repeat on a 0-d tensor checks the count before the axis.
    ("repeat", ((), -1), {"axis": 0}, "RuntimeError"),
    ("repeat", ((), 2), {"axis": 0}, "IndexError"),
    # moveaxis takes two ints or two sequences.
    ("moveaxis", ((2, 3, 4), 0, (1,)), {}, "TypeError"),
    ("moveaxis", ((2, 3, 4), (0,), [1]), {}, "(3, 2, 4)"),
    # A negative count in a sequence is read only where an element is.
    ("repeat", ((0,), [-1]), {"axis": 0}, "(0,)"),
    ("repeat", ((0,), -1), {"axis": 0}, "RuntimeError"),
    # tensordot's axes: an int or a bool, or two sequences.
    ("tensordot", ((2, 3), (3, 2), (1, 0)), {}, "TypeError"),
    ("tensordot", ((2, 3), (3, 2), ([1], [0])), {}, "(2, 2)"),
    # tile takes a negative repetition of an empty tensor.
    ("tile", ((0,), (-1,)), {}, "(0,)"),
    ("tile", ((2,), (-1,)), {}, "RuntimeError"),
    # A shape is a sequence: one integer is refused.
    ("tile", ((2,), 3), {}, "TypeError"),
    ("reshape", ((6,), 6), {}, "TypeError"),
    ("broadcast_to", ((1,), 4), {}, "TypeError"),
    # -1 at an axis of the tensor keeps its size, as expand's does; elsewhere it is refused.
    ("broadcast_to", ((1,), (2, -1)), {}, "(2, 1)"),
    ("broadcast_to", ((2, 1), (-1, 3)), {}, "(2, 3)"),
    ("broadcast_to", ((3,), (-1, 3)), {}, "RuntimeError"),
    ("broadcast_to", ((1,), (-2,)), {}, "RuntimeError"),
    ("broadcast_to", ((2, 3), (-1,)), {}, "RuntimeError"),
    # A size that never stretches is refused before torch makes a tensor of a negative size, checked from the back.
    ("broadcast_to", ((1, 3), (0, 1, -2)), {}, "RuntimeError"),
    ("broadcast_to", ((1, 3), (-2, 0, 4)), {}, "RuntimeError"),
    ("broadcast_to", ((3,), (0, -1, -2)), {}, "RuntimeError"),
    ("broadcast_to", ((2, 3), (-1, 0, 3)), {}, "RuntimeError"),
    ("broadcast_to", ((3,), (-2, 0)), {}, "RuntimeError"),
    # diff takes prepend and append only with the tensor's axes, read even at n 0, after the axis.
    ("diff", ((3,),), {"prepend": ()}, "RuntimeError"),
    ("diff", ((0,),), {"n": 0, "append": ()}, "RuntimeError"),
    ("diff", ((3, 3),), {"n": 0, "axis": 0, "prepend": (2, 4)}, "RuntimeError"),
    ("diff", ((3,),), {"n": 0, "axis": 5, "prepend": ()}, "IndexError"),
    ("diff", ((3, 3),), {"axis": 0, "prepend": (2, 3)}, "(4, 3)"),
    # The reductions differ in which of an axis named twice and one out of range they refuse first.
    ("reduce_shape", ("all", (), (0, 0, 1)), {}, "IndexError"),
    ("reduce_shape", ("std", (2, 3), (0, 0, 5)), {}, "RuntimeError"),
    # A tuple key counts its items first; a slice alone is read before the tensor.
    ("index", ((), (slice(None, None, -1), Ellipsis, Ellipsis)), {}, "IndexError"),
    ("index", ((3,), (slice(None, None, -1), Ellipsis, Ellipsis)), {}, "ValueError"),
    ("index", ((), slice(None, None, -1)), {}, "ValueError"),
    ("index", ((), (slice(None, None, -1),)), {}, "IndexError"),
    # Beside an index array, a bool or a mask, the items are read in order still.
    ("index", ((2, 3, 4), (5, sr.IntArray((2,)), slice(None, None, -1))), {}, "IndexError"),
    ("index", ((2, 3, 4), (sr.IntArray((2,)), 5, slice(None, None, -1))), {}, "IndexError"),
    ("index", ((2, 3, 4), (5, slice(None, None, -1), sr.IntArray((2,)))), {}, "IndexError"),
    ("index", ((2, 3), (5, True, slice(None, None, -1))), {}, "IndexError"),
    ("index", ((2, 3), (True, -4, slice(None, None, -2))), {}, "IndexError"),
    ("index", ((3, 4, 2), (sr.Mask((3,)), 5, slice(None, None, -1))), {}, "IndexError"),
    ("index", ((2, 3, 4), (0, slice(None, None, -1), sr.IntArray((2,)))), {}, "ValueError"),
    ("index", ((3, 2, 1), (slice(None, None, 0), sr.Mask((0,)))), {}, "ValueError"),
    # A `...` that stands for no axis does not keep the advanced indices apart.
    ("index", ((2, 3, 4), (slice(None), sr.IntArray((5,)), Ellipsis, sr.IntArray((5,)))), {}, "(2, 5)"),
    ("index", ((2, 3, 4, 2), (slice(None), sr.IntArray((5,)), ..., sr.IntArray((5,)), slice(None))), {}, "(2, 5, 2)"),
    ("index", ((1,), (slice(None), False, Ellipsis, True)), {}, "(1, 0)"),
    ("index", ((2, 3, 4, 5), (slice(None), sr.IntArray((5,)), Ellipsis, sr.IntArray((5,)))), {}, "(5, 2, 4)"),
    # Nested or empty lists, or lists holding slices/`None`/`...`/`IntArray`, are turned away at the gate.
    ("index", ((5, 4), [[0], [1]]), {}, "UnsupportedArgument"),
    ("index", ((5,), [[], []]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [[], []]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [[0, 1], [1, 2]]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [[0, 1]]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [0, slice(None)]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [0, None]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [0, Ellipsis]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [[0], 1]), {}, "UnsupportedArgument"),
    ("index", ((2, 3, 4), [[0, 1], [[0], [1]]]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [sr.IntArray(()), 1]), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [[[]]]), {}, "UnsupportedArgument"),
    ("index", ((5,), [[0]] * 31), {}, "UnsupportedArgument"),
    ("index", ((5,), [[0]] * 32), {}, "UnsupportedArgument"),
    ("index", ((5, 4), [0, 1]), {}, "(2, 4)"),
    ("index", ((5,), [True, False, True, False, True]), {}, "(3,)"),
    ("index", ((5, 4), ([[], []],)), {}, "UnsupportedArgument"),
    ("index", ((5, 4), ([[0], [1]],)), {}, "UnsupportedArgument"),
    # argmax takes keepdim with no dim, where max refuses it.
    ("arg_reduce", ((2, 3), None, True), {}, "(1, 1)"),
    ("reduce_shape", ("argmax", (2, 3), None, True), {}, "(1, 1)"),
    # A bool count of axes, and a bool among the axes listed, are no axes the rules support (#186).
    ("tensordot", ((2, 3), (3, 2), True), {}, "UnsupportedArgument"),
    ("tensordot", ((2, 3), (3, 2), False), {}, "UnsupportedArgument"),
    ("tensordot", ((2, 3), (3, 2), ([True], [False])), {}, "UnsupportedArgument"),
    ("tensordot", ((2, 3), (3, 2), ([1], [False])), {}, "UnsupportedArgument"),
]


@pytest.mark.parametrize(("rule", "args", "kwargs", "measured"), MEASURED, ids=str)
def test_calls_answer_as_torch_did(rule: str, args: tuple[Any, ...], kwargs: dict[str, Any], measured: str) -> None:
    if measured == "UnsupportedArgument":
        # torch answered; the form is not one the rules support, and the gate refuses it under every library.
        with pytest.raises(sr.UnsupportedArgument):
            getattr(_torch(), rule)(*args, **kwargs)
        return
    asked = getattr(_torch(), rule)(*args, **kwargs)
    if measured.startswith("("):
        assert asked == sr.Known(ast.literal_eval(measured)), asked
    else:
        assert isinstance(asked, sr.Refused), asked
        assert _derives(measured, asked.refusal.raises), asked


def _kind(answer: sr.Outcome[Any]) -> str | None:
    return answer.refusal.kind if isinstance(answer, sr.Refused) else None


def test_quantile_of_an_array_that_may_be_empty_is_unknown() -> None:
    answer = _torch().reduce_shape("quantile", ("n", 2), 1)
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((sr.dim("n"),))
    assert _torch().reduce_shape("quantile", ("n", 2), 1, facts=sr.Facts().at_least("n", 1)) == sr.Known((sr.dim("n"),))


def test_a_negative_step_after_an_integer_that_may_be_out_of_range_is_unknown() -> None:
    answer = _torch().index(("n", 3), (0, slice(None, None, -1)))
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused)
    assert answer.likely.refusal.kind == "index-negative-step"
    assert isinstance(_torch().index((2, 3), (0, slice(None, None, -1))), sr.Refused)


def test_a_negative_size_beside_a_zero_is_unknown() -> None:
    # torch makes a tensor of shape (0, -1) here rather than refusing it.
    assert isinstance(_torch().broadcast_to((), (0, -1)), sr.Unknown)
    assert isinstance(_torch().broadcast_to((3,), (0, -2, 3)), sr.Unknown)
    # A 0 that -1 keeps counts: torch gives (-2, 0), (-2, 1, 0) and (1, -2, 0).
    for target in [(-2, -1), (-2, 1, -1), (1, -2, -1)]:
        assert isinstance(_torch().broadcast_to((0,), target), sr.Unknown), target
    assert isinstance(_torch().broadcast_to((2,), (-2, -1)), sr.Refused)


def test_several_ellipses_refuse_a_negative_step_after_only_slices() -> None:
    # Each `...` moves torch on, so an item between them may meet an axis out of range before the step.
    assert isinstance(_torch().index((2, 3, 4), (Ellipsis, Ellipsis, None, slice(None, None, -1))), sr.Unknown)
    assert isinstance(_torch().index((2, 3, 4), (Ellipsis, 0, Ellipsis, slice(None, None, -1))), sr.Unknown)
    for key in [(..., ..., True), (..., ..., False), (..., ..., ..., True), (..., ..., True, ...)]:
        assert isinstance(_torch().index((2, 3, 4), (*key, slice(None, None, -1))), sr.Unknown), key
    # A slice, an array or a bool is read before its axis: torch raises ValueError for these.
    backward = slice(None, None, -1)
    for key in [
        (Ellipsis, Ellipsis, backward),
        (Ellipsis, Ellipsis, slice(None, None, 2), backward),
        (Ellipsis, sr.IntArray((2,)), Ellipsis, backward),
    ]:
        assert _kind(_torch().index((2, "*B", 3), key)) == "index-negative-step", key
        assert _kind(_torch().index((2, 3, 4), key)) == "index-negative-step", key


def test_an_empty_ellipsis_over_a_run_is_unknown() -> None:
    # Whether `...` stands for an axis depends on the run's length.
    answer = _torch().index((2, 3, "*B", 4), (slice(None), sr.IntArray((5,)), Ellipsis, sr.IntArray((5,))))
    assert isinstance(answer, sr.Unknown)
    # Not where no axis is kept before the arrays: their result is in front either way.
    front = _torch().index((3, "*B", 4), (sr.IntArray((5,)), Ellipsis, sr.IntArray((5,))))
    assert front == sr.Known((5, sr.Run("B")))
    # Nor where a fact states that the run has an axis.
    some = sr.Facts().rank_at_least("B", 1)
    apart = _torch().index((2, 3, "*B", 4), (slice(None), sr.IntArray((5,)), Ellipsis, sr.IntArray((5,))), facts=some)
    assert apart == sr.Known((5, 2, sr.Run("B")))
    # A mask that does not fit its axis is refused in either order.
    misfit = _torch().index((2, 3, "*B", 4), (slice(None), sr.Mask((5,), 2), Ellipsis, 0))
    assert isinstance(misfit, sr.Refused) and misfit.refusal.kind == "index-mask-shape"


def test_a_python_bool_in_a_product_is_refused_as_a_python_int_is() -> None:
    """torch's products refuse every Python number, and a Python bool with the same class (#188)."""
    torch = _torch()
    for name in torch.product_names():
        for operands in (("float32", True), (False, "int8"), (sr.dtypes.ZeroD("float32"), True)):
            answer = torch.product_dtype(name, *operands)
            assert _kind(answer) == "no-loop", (name, operands, answer)
            assert answer.refusal.raises == torch.product_dtype(name, *(1 if o is True or o is False else o
                                                                      for o in operands)).refusal.raises
    assert _kind(torch.ufunc_dtype("arctan2", "float32", True)) == "no-loop"


def test_a_python_int_that_does_not_fit_refuses_a_ufunc_whatever_the_other() -> None:
    """torch makes a tensor of each Python int first: `add(2**64, 2**63)` raises `OverflowError` (#188)."""
    torch = _torch()
    for operands in ((2**64, 2**63), (2**63, 2**64), (2**64, int), (int, -(2**63) - 1)):
        answer = torch.ufunc_dtype("add", *operands)
        assert _kind(answer) == "int-overflow" and answer.refusal.raises == "OverflowError", (operands, answer)
    assert _kind(torch.ufunc_dtype("add", 2**63, 2)) == "int-value"
    assert _kind(torch.result_type(2**64, 2**63)) == "int-overflow"


def test_a_python_bool_takes_the_type_an_array_of_bool_does_not_promote_with() -> None:
    """torch reads `True` as a number of the lowest kind: `result_type(uint16 tensor, True)` is `uint16`."""
    torch = _torch()
    for name in ("uint16", "uint32", "uint64", "float8_e5m2", "float8_e8m0fnu"):
        assert _kind(torch.result_type(name, "bool")) == "no-promotion", name
        for operands in ((name, True), (False, name), (name, name, True)):
            assert torch.result_type(*operands) == sr.Known(name), operands
    # Elsewhere it is an array of bool, beside Python numbers too.
    assert torch.result_type("int8", True) == sr.Known("int8")
    assert torch.result_type(True, 2) == sr.Known("int64")
    assert torch.result_type(True, True) == sr.Known("bool")
    # The types that refuse each other still do.
    assert _kind(torch.result_type("int8", "uint16", True)) == "no-promotion"


def test_reduce_with_keepdims_is_unknown() -> None:
    """torch's `count_nonzero` takes no `keepdims`, so `reduce` does not stand for it with `keepdims=True` (#188)."""
    torch = _torch()
    answer = torch.reduce((2, 3), 0, True)
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((1, 3)), answer
    assert isinstance(torch.reduce_shape("count_nonzero", (2, 3), 0, True), sr.Unknown)
    assert torch.reduce_shape("sum", (2, 3), 0, True) == sr.Known((1, 3))
    assert torch.reduce((2, 3), 0) == sr.Known((3,))
    assert torch.arg_reduce((2, 3), 0, True) == sr.Known((1, 3))


def test_a_reduction_that_answers_over_an_axis_is_unknown() -> None:
    """torch's `count_nonzero` of `uint16` is refused with no axis and is `int64` over one: the cell is `~`."""
    torch = _torch()
    for name in ("uint16", "uint32", "uint64", "float8_e4m3fn", "float8_e8m0fnu"):
        assert TORCH.types.reductions["count_nonzero"][TORCH.types.index[name]] == codes.VARIES, name
        answer = torch.reduce_dtype("count_nonzero", name)
        assert isinstance(answer, sr.Unknown) and "some shapes or axes" in answer.reason, name
    assert torch.reduce_dtype("count_nonzero", "int8") == sr.Known("int64")
    # Refused both ways: NotImplementedError with no axis, as `reduce_dtype` asks, and TypeError over one. The cell
    # names the first of `codes.ERRORS` the class derives from.
    for name in ("max", "min"):
        answer = torch.reduce_dtype(name, "complex64")
        assert isinstance(answer, sr.Refused) and answer.refusal.raises == "RuntimeError", name
    assert codes.VARIES not in "".join(NUMPY.types.reductions.values())


def test_a_size_that_may_be_negative_under_torch() -> None:
    """torch reads -1 as the size to work out in `reshape` and refuses any other negative size (#147).

    Measured on torch 2.15: `zeros(6).reshape(-2, 3)` raises `RuntimeError`
    "invalid shape dimension -2", and `zeros(()).broadcast_to((-1,))` raises
    too, where -1 at an axis the tensor has keeps its size.
    """
    torch = _torch()
    literal = torch.reshape((6,), (-2, 3))
    assert isinstance(literal, sr.Refused) and literal.refusal.kind == "reshape-size"
    assert literal.refusal.raises == "RuntimeError"
    answer = torch.reshape(("a",), ("a-2",))
    assert isinstance(answer, sr.Unknown) and answer.cases is not None
    assert answer.cases.at({"a": 1}) == sr.Known((1,))
    for a in (0, 2, 3):
        at = answer.cases.at({"a": a})
        assert isinstance(at, sr.Refused) and at.refusal.kind == "reshape-size", a
    widened = torch.broadcast_to((), ("a-1",))
    assert isinstance(widened, sr.Unknown) and "may be negative" in widened.reason
    # torch takes a key of any length and any number of index arrays.
    assert torch.index((), (True,) * 64) == sr.Known((1,))


def test_a_float8_product_refused_for_vectors_alone_is_unknown() -> None:
    """torch's `matmul` and `inner` of two `float8_e4m3fn` vectors raise, and of two matrices answer: `~`."""
    torch = _torch()
    width = len(TORCH.types.inputs)
    for name in ("matmul", "inner"):
        for kind in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
            at = TORCH.types.input_index[kind] * (width + 1)
            assert TORCH.types.products[name][at] == codes.VARIES, (name, kind)
            answer = torch.product_dtype(name, kind, kind)
            assert isinstance(answer, sr.Unknown) and "some shapes or axes" in answer.reason, (name, kind)
        # Refused at every rank: `float8_e8m0fnu`, and two float8 types of which neither promotes to the other.
        assert _kind(torch.product_dtype(name, "float8_e8m0fnu", "float8_e8m0fnu")) == "no-loop"
        assert _kind(torch.product_dtype(name, "float8_e4m3fn", "float8_e5m2")) == "no-loop"
    for name in ("dot", "vecdot"):
        assert _kind(torch.product_dtype(name, "float8_e4m3fn", "float8_e4m3fn")) == "no-loop"


def test_a_0d_tensor_beside_a_python_bool_is_its_own_type() -> None:
    """`torch.result_type(torch.ones((), dtype=torch.int8), True)` is `int8`, for each of torch's 21 types."""
    torch = _torch()
    for name in TORCH.types.names:
        zero = sr.dtypes.ZeroD(name)
        assert torch.result_type(zero, True) == torch.result_type(False, zero) == sr.Known(name), name
    assert isinstance(torch.result_type(sr.dtypes.ZeroD("int8"), "int16", True), sr.Unknown)


def test_power_of_a_float8_tensor_by_a_float_between_probes_is_likely_refused() -> None:
    """torch short-cuts the exponent 1.0 of a `float8` tensor, and raises for every other but 0."""
    torch = _torch()
    for value in (2.0, 0.5, 1.5):
        answer = torch.ufunc_dtype("power", "float8_e5m2", value)
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), value
    assert torch.ufunc_dtype("power", "float8_e5m2", 1.0) == sr.Known("float8_e5m2")
    assert torch.ufunc_dtype("power", "float16", 2.0) == sr.Known("float16")


def test_concatenate_out_of_range_beside_an_operand_that_may_be_empty_is_unknown() -> None:
    """torch leaves out `(0,)` and brings the axis into range for the first tensor it keeps."""
    torch = _torch()
    answer = torch.concatenate([("b",), (2, 2), (2,)], axis=1)
    assert isinstance(answer, sr.Unknown) and _kind(answer.likely) == "axis-out-of-range"  # type: ignore[arg-type]
    assert _kind(torch.concatenate([(0,), (2, 2), (2,)], axis=1)) == "join-rank"
    assert _kind(torch.concatenate([(3,), (2, 2), (2,)], axis=1)) == "axis-out-of-range"
    # Refused for one reason either way.
    assert _kind(torch.concatenate([("b",), (2, 2), (3,)], axis=0)) == "join-rank"


# --- arguments torch's parser refuses (#162) -------------------------------------------


class _OnlyIndex:
    """An integer only through `__index__`: torch's `int` argument takes no such object."""

    def __index__(self) -> int:
        return 0


class _Count(enum.IntEnum):
    ONE = 1


@pytest.mark.parametrize("axis", [0.0, 0j, "", range(0), frozenset(), range(1)])
def test_an_axis_of_no_supported_form_is_unsupported_under_torch(axis: object) -> None:
    """A float, text, a range or a set is no axis the rules support, under torch as under every library (#186)."""
    torch = _torch()
    for call in (
        lambda: torch.reduce_shape("sum", (3, 2), axis), lambda: torch.reduce((3, 2), axis),
        lambda: torch.squeeze((1, 3, 1), axis),
    ):
        with pytest.raises(sr.UnsupportedArgument):
            call()


@pytest.mark.parametrize("axis", [np.array([0]), np.array([0, 1]), np.array(0), (np.array(0),), [0, np.array(1)]])
def test_a_numpy_array_is_no_axis_under_torch(axis: object) -> None:
    """No NumPy array is an axis under any library."""
    torch = _torch()
    calls = [lambda name=name: torch.reduce_shape(name, (3, 2), axis) for name in ("sum", "amax", "count_nonzero",
                                                                                  "mean", "max")]
    calls += [lambda: torch.reduce((3, 2), axis), lambda: torch.squeeze((1, 3, 1), axis),
              lambda: torch.expand_dims((3, 2), axis), lambda: torch.transpose((3, 2), axis)]
    for call in calls:
        with pytest.raises(sr.UnsupportedArgument):
            call()
    with pytest.raises(sr.UnsupportedArgument):
        sr.reduce_shape("sum", (3, 2), axis)


def test_torch_takes_an_axis_as_an_int_a_numpy_integer_or_a_tuple_or_list() -> None:
    torch = _torch()
    assert torch.reduce_shape("sum", (3, 2), np.int64(0)) == torch.reduce_shape("sum", (3, 2), 0) == sr.Known((2,))
    assert torch.reduce_shape("sum", (3, 2), [0, 1]) == torch.reduce_shape("sum", (3, 2), (0, 1)) == sr.Known(())
    assert torch.reduce_shape("sum", (3, 2), (np.int64(0),)) == sr.Known((2,))
    with pytest.raises(sr.UnsupportedArgument):
        torch.reduce_shape("sum", (3, 2), (_OnlyIndex(),))
    assert torch.squeeze((1, 3, 1), [0, 2]) == sr.Known((3,))
    assert torch.expand_dims((3, 2), np.int64(0)) == sr.Known((1, 3, 2))


def test_a_numpy_array_is_no_argument_under_torch() -> None:
    """No NumPy array is an integer argument under any library, and broadcast under torch takes no NumPy int."""
    torch = _torch()
    value, row = np.array(0), np.array([1, 2])
    calls = [
        lambda: torch.concatenate([(3, 2), (3, 2)], value), lambda: torch.cumulative((3, 2), value),
        lambda: torch.swapaxes((3, 2), value, 1), lambda: torch.moveaxis((3, 2), value, 1),
        lambda: torch.stack([(3, 2), (3, 2)], value), lambda: torch.diff((3, 2), 1, value),
        lambda: torch.diff((3, 2), value), lambda: torch.vecdot((3, 2), (3, 2), value),
        lambda: torch.repeat((3, 2), 2, value), lambda: torch.repeat((3,), value), lambda: torch.repeat((2,), row),
        lambda: torch.arg_reduce((3, 2), value), lambda: torch.tile((3,), row), lambda: torch.tile((3,), (value, 2)),
        lambda: torch.reshape((6,), np.array([2, 3])), lambda: torch.broadcast_to((3,), np.array([2, 3])),
        lambda: torch.like((3,), row), lambda: torch.pad((3,), row), lambda: torch.pad((3,), ((value, 1),)),
        lambda: torch.tensordot((2, 3), (3, 4), value), lambda: torch.tensordot((2, 3), (3, 4), np.array([1, 0])),
        lambda: torch.broadcast((2,), row), lambda: torch.broadcast((2,), np.int64(2)),
    ]
    for call in calls:
        with pytest.raises(sr.UnsupportedArgument):
            call()
    with pytest.raises(sr.UnsupportedArgument, match="under torch"):
        torch.broadcast((2,), np.int64(2))
    for call in (lambda: torch.diff((3,), _OnlyIndex()), lambda: torch.expand_dims((3, 2), _OnlyIndex())):
        with pytest.raises(sr.UnsupportedArgument):
            call()
    assert torch.diff((3,), np.int64(1)) == sr.Known((2,))
    assert torch.tile((3,), (np.int64(2),)) == sr.Known((6,))
    assert torch.broadcast((2,), 2) == sr.Known((2,))


@pytest.mark.parametrize("keepdims", [1, 0, None])
def test_keepdims_that_is_not_a_bool_is_unsupported(keepdims: object) -> None:
    # An int or None is no bool the rules support, under torch as under every library (#186).
    torch = _torch()
    for call in (
        lambda: torch.reduce_shape("sum", (3, 2), 0, keepdims), lambda: torch.reduce((3, 2), 0, keepdims),
        lambda: torch.arg_reduce((3, 2), 0, keepdims),
    ):
        with pytest.raises(sr.UnsupportedArgument, match="keepdims must be a Python bool"):
            call()


def test_keepdims_that_is_a_numpy_bool_is_unsupported() -> None:
    """`keepdims` and rule flags are Python `bool`s under every library."""
    torch = _torch()
    keepdims = np.True_
    for call in (
        lambda: torch.reduce_shape("sum", (3, 2), 0, keepdims),
        lambda: torch.reduce_shape("median", (3, 2), 0, keepdims),
        lambda: torch.reduce((3, 2), 0, keepdims),
        lambda: torch.arg_reduce((3, 2), 0, keepdims),
        lambda: torch.reduce((3, 2), 0, needs_elements=np.True_),
    ):
        with pytest.raises(sr.UnsupportedArgument, match="must be a Python bool, not np.True_"):
            call()
    assert torch.arg_reduce((3, 2), 0, True) == sr.Known((1, 2))


def test_a_bool_count_is_unsupported() -> None:
    # A bool is no count the rules support, alone or in a list, under torch as under every library (#186).
    torch = _torch()
    for counts in ((True, 2), True, np.True_, [True, 2, 1]):
        with pytest.raises(sr.UnsupportedArgument):
            torch.repeat((3,), counts)
    with pytest.raises(sr.UnsupportedArgument):
        torch.tile((3,), (True, 2))
    assert torch.tile((3,), (1, 2)) == sr.Known((1, 6))


def test_calls_torch_has_no_counterpart_for_are_unknown() -> None:
    """`torch.cat` has no `dim=None` and `torch.count_nonzero` no `keepdim`."""
    torch = _torch()
    flat = torch.concatenate([(2, 3), (2, 3)], axis=None)
    assert isinstance(flat, sr.Unknown) and flat.likely is None and flat.reason.startswith("torch")
    kept = torch.reduce_shape("count_nonzero", (2, 3), 0, keepdims=True)
    assert isinstance(kept, sr.Unknown) and kept.likely is None and kept.reason.startswith("torch")
    assert torch.reduce_shape("count_nonzero", (2, 3), 0) == sr.Known((3,))
    assert TORCH.joins.flat_axis is False and TORCH.reductions["count_nonzero"].keepdims_taken is False


def test_tensordot_by_an_int_subclass_is_unsupported() -> None:
    class MyInt(int):
        pass

    torch = _torch()
    # A subclass of int, an `IntEnum` among them, is no integer the rules support (#186).
    for count in (MyInt(1), _Count.ONE):
        with pytest.raises(sr.UnsupportedArgument):
            torch.tensordot((2, 2), (2, 2), count)
    assert torch.tensordot((2, 2), (2, 2), 1) == sr.Known((2, 2))
    refused = torch.tensordot((2, 3), (3, 4), np.int64(1))
    assert isinstance(refused, sr.Refused) and refused.refusal.raises == "Exception"


def test_a_signed_reshape_case_below_minus_one_is_a_negative_size() -> None:
    """At `n = 0` the sizes are -1 and -2: refused for the -2, as the rule asked with them written out."""
    torch = _torch()
    cases = torch.reshape((0, 0), ("n-1", "n-2")).cases  # type: ignore[union-attr]
    assert cases is not None
    written = torch.reshape((0, 0), (-1, -2))
    assert cases.at({"n": 0}).refusal.kind == written.refusal.kind == "reshape-size"  # type: ignore[union-attr]


def test_concatenate_of_ranks_apart_at_every_length_of_a_run() -> None:
    """torch brings `dim` into range for the first tensor before it compares the ranks (#163).

    Measured on torch 2.15: `cat([zeros(3), zeros(3, 1)], dim=1)` raises
    `IndexError` for the dimension, and `cat([zeros(2, 3), zeros(2, 3, 1)],
    dim=1)` `RuntimeError` for the ranks.
    """
    torch = _torch()
    answer = torch.concatenate([("*B", 3), ("*B", 3, 1)], axis=1)
    assert isinstance(answer, sr.Unknown) and _kind(answer.likely) == "join-rank"  # type: ignore[arg-type]
    assert answer.likely.refusal.raises == "RuntimeError"  # type: ignore[union-attr]
    short, long = torch.concatenate([(3,), (3, 1)], axis=1), torch.concatenate([(2, 3), (2, 3, 1)], axis=1)
    assert _kind(short) == "axis-out-of-range" and short.refusal.raises == "IndexError"  # type: ignore[union-attr]
    assert _kind(long) == "join-rank" and long.refusal.raises == "RuntimeError"  # type: ignore[union-attr]
    # In range for the first tensor at every length, the ranks are refused at every length.
    assert _kind(torch.concatenate([("*B", 3), ("*B", 3, 1)], axis=0)) == "join-rank"
    # torch looks at every tensor for no axes first: a run alone has none where it is empty.
    assert isinstance(torch.concatenate([("*B", 3), ("*B",)], axis=0), sr.Unknown)


def test_a_0d_tensor_beside_the_type_bool_is_its_own_type() -> None:
    """Issue #165: the type `bool` is a Python bool in `result_type`, as `True` is, beside a 0-d tensor too."""
    torch = _torch()
    for name in TORCH.types.names:
        zero = sr.dtypes.ZeroD(name)
        assert torch.result_type(zero, bool) == torch.result_type(bool, zero) == sr.Known(name), name
    # A 0-d `bool` tensor is a tensor, which torch does not promote with a 0-d `uint16` one.
    assert _kind(torch.result_type(sr.dtypes.ZeroD("uint16"), sr.dtypes.ZeroD("bool"))) == "no-promotion"


def test_power_by_a_finite_float_past_the_outermost_probe() -> None:
    """Issue #165: torch refuses `1e300` and every larger float for a `float16` tensor."""
    torch = _torch()
    for kind in ("float16", "bfloat16", "float8_e5m2", "complex32"):
        for value in (1e301, -1e301, 1.7976931348623157e308):
            assert _kind(torch.ufunc_dtype("power", kind, value)) == "int-value", (kind, value)
    for value in (1e301, -1.7976931348623157e308):
        assert torch.ufunc_dtype("power", "float32", value) == sr.Known("float32")
    # An infinity is looked up at itself alone.
    assert torch.ufunc_dtype("power", "float16", float("inf")) == sr.Known("float16")


def test_a_python_bool_where_torch_takes_no_python_number() -> None:
    """Issue #165: where torch refuses 1, 1.0 and 1j in a place, it refuses `True` there too."""
    torch = _torch()
    answer = torch.ufunc_dtype("arctan2", "float32", True)
    assert _kind(answer) == "no-loop" and answer.refusal.raises == "TypeError"  # type: ignore[union-attr]
    assert _kind(torch.ufunc_dtype("arctan2", "float32", 1)) == "no-loop"
    # The class measured for 1, of which torch's `NotImplementedError` for `True` is a subclass.
    answer = torch.ufunc_dtype("add", "float8_e4m3fn", True)
    assert _kind(answer) == "no-loop" and answer.refusal.raises == "RuntimeError"  # type: ignore[union-attr]
    # Where torch takes some Python number there, a bool is still not tabulated.
    assert isinstance(torch.ufunc_dtype("add", "float32", True), sr.Unknown)
    assert isinstance(torch.ufunc_dtype("add", "uint16", True), sr.Unknown)


def test_two_python_ints_from_2_63_under_torch() -> None:
    """Issue #165: torch reads each as a `uint64` tensor, and refuses an int it cannot hold first."""
    torch = _torch()
    big = 2**63
    assert torch.result_type(big, big) == torch.result_type(big, 2**64 - 1) == sr.Known("uint64")
    for pair in ((big, 2**64), (2**64, big), (big, -(2**63) - 1)):
        answer = torch.result_type(*pair)
        assert _kind(answer) == "int-overflow" and answer.refusal.raises == "OverflowError", pair  # type: ignore[union-attr]
    for pair in ((big, 1), (-1, big)):
        assert _kind(torch.result_type(*pair)) == "int-value", pair
    assert torch.result_type(1, 2) == sr.Known("int64")


def test_a_cell_torch_answers_at_some_sizes_says_so() -> None:
    """Issue #165: torch multiplies two `float8` tensors of shape `(3,)` and refuses two of shape `(1,)`."""
    torch = _torch()
    answer = torch.ufunc_dtype("multiply", "float8_e4m3fn", "float8_e4m3fn")
    assert isinstance(answer, sr.Unknown) and "some shapes or axes" in answer.reason
    assert sr.ufunc_dtype("multiply", "float32", "float32") == sr.Known("float32")


def _last(count: int, rank: int, pair: tuple[Any, Any] = (1, 1)) -> tuple[tuple[Any, Any], ...]:
    """The widths of a call that pads the last `count` axes of `rank` alone."""
    return ((0, 0),) * (rank - count) + (pair,) * count


def test_pad_of_the_last_axes_under_torch() -> None:
    """Issue #354: `reflect`, `edge` and `wrap` of a batch of signals, images and volumes were refused."""
    torch = _torch()
    # Every form of `F.pad` in these modes, by the number of axes: 2 pad the last, 3 the last one or two, and so on.
    taken = {(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1), (5, 2), (5, 3)}
    for mode in ("reflect", "edge", "wrap"):
        for rank in range(7):
            for count in range(rank + 1):
                answer = torch.pad((8,) * rank, _last(count, rank) if rank else 1, mode)
                if (rank, count) in taken or (count == 0 and 2 <= rank <= 5):
                    assert answer == sr.Known((8,) * (rank - count) + (10,) * count), (mode, rank, count)
                else:
                    assert _kind(answer) == "pad-mode", (mode, rank, count)
                    assert answer.refusal.raises == "NotImplementedError"  # type: ignore[union-attr]
    # torch has no other mode, however few axes are padded.
    for mode in ("symmetric", "maximum", "mean", "empty"):
        assert _kind(torch.pad((2, 3, 8), _last(1, 3), mode)) == "pad-mode", mode


def test_the_widths_torch_takes_by_mode() -> None:
    torch = _torch()

    def pad(size: Any, pair: tuple[Any, Any], mode: str) -> sr.Outcome[Any]:
        return torch.pad((2, 3, size), _last(1, 3, pair), mode)

    # `reflect` needs more elements than each width, `wrap` as many, and `edge` one.
    for mode, longest in (("reflect", 3), ("wrap", 4), ("edge", 50)):
        assert pad(4, (longest, longest), mode) == sr.Known((2, 3, 4 + 2 * longest)), mode
    for mode, too_long in (("reflect", 4), ("wrap", 5)):
        for pair in ((too_long, 0), (0, too_long)):
            answer = pad(4, pair, mode)
            assert _kind(answer) == "pad-width" and answer.refusal.raises == "RuntimeError", (mode, pair)  # type: ignore[union-attr]
    # A negative width crops: to one element at least, and to none in `wrap`.
    for mode in ("reflect", "edge"):
        assert pad(4, (-4, 1), mode) == sr.Known((2, 3, 1)) and _kind(pad(4, (-2, -2), mode)) == "pad-width", mode
    assert pad(4, (-2, -2), "wrap") == sr.Known((2, 3, 0)) and _kind(pad(4, (-3, -2), "wrap")) == "pad-width"
    # `wrap` that crops one side and pads the other: taken where the rest is as long as the width, else by where the
    # copies overlap in memory, so open. torch takes `(-2, 3)` for (2, 3, 4) and refuses it for (1, 1, 4).
    for pair in ((-2, 2), (2, -2), (-1, 3), (1, -3)):
        assert pad(4, pair, "wrap") == sr.Known((2, 3, 4 + sum(pair))), pair
    for pair in ((-2, 3), (3, -2)):
        assert isinstance(pad(4, pair, "wrap"), sr.Unknown), pair
    assert isinstance(pad("n", (3, -1), "wrap"), sr.Unknown)
    assert torch.pad((2, 3, "n"), _last(1, 3, (3, -1)), "wrap", facts=sr.Facts().at_least("n", 4)) == sr.Known(
        sr.shape(2, 3, "n+2")
    )


def test_an_empty_axis_in_the_modes_that_pad_the_last_axes_under_torch() -> None:
    torch = _torch()
    for mode in ("reflect", "edge"):
        # The batch may be empty, where there is one: not where axis 1 is padded, nor in an array of two axes.
        assert torch.pad((0, 3, 4), _last(1, 3), mode) == sr.Known((0, 3, 6)), mode
        assert torch.pad((0, 3, 4), _last(0, 3), mode) == sr.Known((0, 3, 4)), mode
        for shape, count in (((0, 3, 4), 2), ((0, 4), 1), ((0, 4), 0), ((2, 0, 4), 1), ((2, 3, 0), 1), ((2, 3, 0), 0)):
            answer = torch.pad(shape, _last(count, len(shape)), mode)
            assert _kind(answer) == "pad-empty-axis" and answer.refusal.raises == "RuntimeError", (mode, shape)  # type: ignore[union-attr]
            assert answer.refusal.axis == shape.index(0)  # type: ignore[union-attr]
    # `wrap` needs elements only to copy.
    assert torch.pad((2, 0, 0, 4), _last(1, 4), "wrap") == sr.Known((2, 0, 0, 6))
    assert _kind(torch.pad((2, 3, 0), _last(1, 3), "wrap")) == "pad-width"


def test_named_sizes_padded_at_the_last_axes_under_torch() -> None:
    torch = _torch()
    image = ("b", 3, "h", "w")
    answer = torch.pad(image, _last(2, 4), "reflect")
    assert isinstance(answer, sr.Unknown) and "at least 2 long" in answer.reason
    padded = sr.Known(sr.shape("b", 3, "h+2", "w+2"))
    assert answer.likely == padded and answer.cases is not None and str(answer.cases.valid) == "h >= 2 and w >= 2"
    long = sr.Facts().at_least("h", 2).at_least("w", 2)
    assert torch.pad(image, _last(2, 4), "reflect", facts=long) == padded
    assert _kind(torch.pad(image, _last(2, 4), "reflect", facts=sr.Facts().at_most("h", 1))) == "pad-width"
    assert torch.pad(("b", 3, 8), _last(1, 3, ("k", 0)), "edge") == sr.Known(sr.shape("b", 3, "k+8"))
    # A width of the first axis that is a size fits only at 0: likely refused.
    first = torch.pad((2, 3, 8), (("k", 0), (0, 0), (1, 1)), "edge")
    assert isinstance(first, sr.Unknown) and _kind(first.likely) == "pad-mode"  # type: ignore[arg-type]
    assert first.cases is not None and str(first.cases.valid) == "k == 0"
    # The batch may be empty only where axis 1 is not padded.
    second = torch.pad(("b", 3, 8), ((0, 0), ("k", 0), (1, 1)), "edge")
    assert isinstance(second, sr.Unknown) and second.cases is not None
    assert second.cases.at({"b": 0, "k": 0}) == sr.Known((0, 3, 10))
    assert isinstance(second.cases.at({"b": 0, "k": 1}), sr.Refused)
    assert second.cases.at({"b": 1, "k": 1}) == sr.Known((1, 4, 10))
    # `ANY` proves nothing, and leaves no cases.
    unsized = torch.pad((2, 3, sr.ANY), _last(1, 3), "reflect")
    assert isinstance(unsized, sr.Unknown) and unsized.cases is None


def test_power_of_bfloat16_and_zero_complex_is_unknown_under_torch() -> None:
    """Issue #365: torch answers `bfloat16 ** 0j` on one element only and raises for 0 or 3 elements."""
    torch = sr.library("torch")
    for op in ("power", "pow"):
        for operator in (False, True):
            for base in ("bfloat16", sr.dtypes.ZeroD("bfloat16")):
                one = torch.ufunc_dtype(op, base, 0j, operator=operator)
                many = torch.ufunc_dtypes(op, base, 0j, operator=operator)
                assert isinstance(one, sr.Unknown) and "bfloat16" in one.reason, (op, operator, base, one)
                assert isinstance(many, sr.Unknown) and "bfloat16" in many.reason, (op, operator, base, many)
                reversed_one = torch.ufunc_dtype(op, 0j, base, operator=operator)
                assert isinstance(reversed_one, sr.Refused) and reversed_one.refusal.kind == "no-loop"
    assert torch.ufunc_dtype("power", "bfloat16", 1j).refusal.kind == "no-loop"  # type: ignore[union-attr]
    assert set(torch.bugs) == {"index", "repeat", "tile", "ufunc_dtype", "ufunc_dtypes"}


def test_vecdot_partial_drops_the_summed_axis_with_a_run() -> None:
    """Issue #311: `partial` drops the summed axis even when the broadcast has no likely shape or is likely refused."""
    torch = _torch()
    cases = [
        # (a, b, axis, expected_len, last_is_doubt, expected_concrete_rank)
        (("*B", "n", "k"), ("m", "k"), -1, 2, True, 2),
        (("*B", "n", "k"), ("n-1", "k"), -1, 2, True, 2),
        (("*B", "n", "k"), (3, "k"), -1, 2, True, 2),
        (("n", "k"), ("m", "k"), -1, 1, True, 1),
        (("k", "*B", "n"), ("k", "*B", "m"), 0, 2, True, 2),
        (("*B", "n", "k"), ("m", "k"), -2, 2, False, 2),
    ]
    for a, b, axis, expected_len, last_is_doubt, expected_rank in cases:
        answer = torch.vecdot(a, b, axis)
        assert isinstance(answer, sr.Unknown) and answer.partial is not None, (a, b, axis, answer)
        assert len(answer.partial) == expected_len, (a, b, axis, answer.partial)
        last = answer.partial[-1]
        assert isinstance(last, sr.Doubt) is last_is_doubt, (a, b, axis, last)
        concrete_a = tuple(5 if d == "*B" else 3 for d in a)
        concrete_b = tuple(5 if d == "*B" else 3 for d in b)
        concrete = torch.vecdot(concrete_a, concrete_b, axis)
        assert isinstance(concrete, sr.Known) and len(concrete.value) == expected_rank
        assert len(answer.partial) == len(concrete.value)
    # When the summed axis falls in the run or is out of range, `partial` is cleared rather than keeping a wrong rank.
    in_run = torch.vecdot(("*B", "n", "k"), ("m", "k"), 0)
    assert isinstance(in_run, sr.Unknown) and in_run.partial is None
    out_of_range = torch.vecdot(("*B", "n", "k"), ("n-1", "k"), 5)
    assert isinstance(out_of_range, sr.Unknown) and out_of_range.partial is None


def test_torch_broadcast_to_symbolic_minus_one_and_partial_364() -> None:
    """Issue #364, cases 1 and 2: symbolic -1 beside literal -1 is Unknown, and partial drops unverified target size."""
    from shaperules.chains import Chain, Ref, Step

    torch = _torch()
    assert isinstance(torch.broadcast_to((4, 3), ("2*n-1", -1)), sr.Unknown)
    assert isinstance(torch.broadcast_to((4, 3), ("2*n-1", 3)), sr.Unknown)
    steps = [Step("index", Ref("x"), slice(1, None)), Step("broadcast_to", Ref(0), ("n-1", -1))]
    proof = torch.requires(Chain(inputs={"x": ("n", 3)}, steps=steps))
    assert not (proof.complete and proof.necessary != sr.cases.TRUE)
    answer = torch.broadcast_to((1, "m"), ("k-1", "n"))
    assert isinstance(answer, sr.Unknown)
    assert answer.partial is None


def test_torch_vecdot_caps_operands_at_64_axes() -> None:
    """torch 2.15.0 `linalg.vecdot` accepts 64-axis operands and raises `RuntimeError` past 64 axes."""
    assert dict(TORCH.operand_axes) == {"vecdot": 64}
    w64, w65 = (1,) * 64, (1,) * 65
    lib = sr.library("torch", max_axes=64)
    plain = sr.library("torch")

    assert lib.vecdot(w64, w64) == sr.Known((1,) * 63)
    assert lib.vecdot(w64, w64, axis=0) == sr.Known((1,) * 63)
    for answer in (
        lib.vecdot(w65, w65),
        lib.vecdot(w65, w64),
        lib.vecdot(w64, w65),
        lib.vecdot(w65, (1,)),
        lib.vecdot(w65, w65, axis=0),
        lib.vecdot((2,) + w64, (2,) + w64, axis=0),
        lib.vecdot(a=w65, b=w65, axis=-1),
    ):
        assert isinstance(answer, sr.Refused), answer
        assert (answer.refusal.kind, answer.refusal.raises) == ("too-many-axes", "RuntimeError"), answer

    # torch checks axis bounds and broadcasts before hitting the 64-axis limit.
    oor = lib.vecdot(w65, w65, axis=65)
    assert isinstance(oor, sr.Refused) and oor.refusal.kind == "axis-out-of-range"
    mismatch = lib.vecdot((2,) + w64, (3,) + w64)
    assert isinstance(mismatch, sr.Refused)
    assert (mismatch.refusal.kind, mismatch.refusal.raises) == ("vecdot-batch", "RuntimeError")
    core = lib.vecdot(w64 + (2,), w64 + (3,))
    assert isinstance(core, sr.Refused)
    assert (core.refusal.kind, core.refusal.raises) == ("vecdot-batch", "RuntimeError")
    assert isinstance(lib.vecdot(("n",) + w64, ("m",) + w64), sr.Unknown)
    assert plain.vecdot(w65, w65) == sr.Known(w64)


def test_torch_broadcast_to_facts_negative_and_when_large() -> None:
    """`broadcast_to` resolves `Facts`-pinned negative and `-1` targets and avoids negative `likely` shapes."""
    t = _torch()
    f = sr.Facts().equal("n", 2)

    # Pinned -1 keeps the source axis size or refuses when leading / too high rank.
    assert t.broadcast_to((2,), ("n-3",), facts=f) == sr.Known((2,))
    assert t.broadcast_to((2, 3), ("n-3", "n-3"), facts=f) == sr.Known((2, 3))
    assert _kind(t.broadcast_to((3,), ("n-3", 3), facts=f)) == "broadcast-to-negative"
    assert _kind(t.broadcast_to((2, 3), ("n-3",), facts=f)) == "broadcast-to-rank"
    assert _kind(t.broadcast_to((), ("n-3",), facts=f)) == "broadcast-to-negative"
    assert isinstance(t.broadcast_to((), (0, "n-3"), facts=f), sr.Unknown)
    assert _kind(t.broadcast_to((), (2, "n-3"), facts=f)) == "broadcast-to-negative"

    # Pinned <= -2 routes through `_sizes_kept`: Unknown beside 0, Refused beside proven non-zero axes.
    neg_zero = t.broadcast_to((0,), ("n-4", 0), facts=f)
    assert isinstance(neg_zero, sr.Unknown) and neg_zero.likely is None
    assert _kind(t.broadcast_to((2,), ("n-4", 2), facts=f)) == "broadcast-to-negative"
    assert _kind(t.broadcast_to((0,), ("n-3", "n-4"), facts=f)) == "broadcast-to"
    neg_kept_zero = t.broadcast_to((0,), ("n-4", "n-3"), facts=f)
    assert isinstance(neg_kept_zero, sr.Unknown) and neg_kept_zero.likely is None
    assert _kind(t.broadcast_to((2,), ("n-4", "n-3"), facts=f)) == "broadcast-to-negative"
    neg_lit_kept_zero = t.broadcast_to((0,), ("n-4", -1), facts=f)
    assert isinstance(neg_lit_kept_zero, sr.Unknown) and neg_lit_kept_zero.likely is None
    assert _kind(t.broadcast_to((2,), ("n-4", -1), facts=f)) == "broadcast-to-negative"
    assert _kind(t.broadcast_to((1,), (-1, "n-4"), facts=f)) == "broadcast-to-negative"
    assert _kind(t.broadcast_to((0,), (-1, "n-4"), facts=f)) == "broadcast-to"

    # Bounded ranges proven <= -2.
    bounded = sr.Facts().at_most("n", 1)
    bounded_zero = t.broadcast_to((0,), ("n-4", 0), facts=bounded)
    assert isinstance(bounded_zero, sr.Unknown) and bounded_zero.likely is None
    assert _kind(t.broadcast_to((2,), ("n-4", 2), facts=bounded)) == "broadcast-to-negative"
    bounded_two = sr.Facts().at_most("n", 2)
    bounded_two_zero = t.broadcast_to((0,), ("n-4", 0), facts=bounded_two)
    assert isinstance(bounded_two_zero, sr.Unknown) and bounded_two_zero.likely is None
    assert _kind(t.broadcast_to((2,), ("n-4", 2), facts=bounded_two)) == "broadcast-to-negative"

    # Ambiguous always-negative range under facts (spans -1 and <= -2): never falsely refused as broadcast-to.
    ambig_facts = sr.Facts().at_most("n", 3)
    ambig_bounded = t.broadcast_to((2,), ("n-4",), facts=ambig_facts)
    assert isinstance(ambig_bounded, sr.Unknown) and ambig_bounded.likely is None
    ambig_zero = t.broadcast_to((0,), ("n-4", 0), facts=ambig_facts)
    assert isinstance(ambig_zero, sr.Unknown) and ambig_zero.likely is None
    ambig_pos = t.broadcast_to((2,), ("n-4", 2), facts=ambig_facts)
    assert isinstance(ambig_pos, sr.Unknown) and ambig_pos.likely is None

    # Truly doubtful sizes that are negative when large never leak a negative Known in likely.
    one_minus_n = t.broadcast_to((2,), ("1-n",))
    assert isinstance(one_minus_n, sr.Unknown) and _kind(one_minus_n.likely) == "broadcast-to"  # type: ignore[arg-type]
    one_minus_n_from_one = t.broadcast_to((1,), ("1-n",))
    assert isinstance(one_minus_n_from_one, sr.Unknown) and one_minus_n_from_one.likely is None
    one_minus_n_zero = t.broadcast_to((0,), ("1-n", 0))
    assert isinstance(one_minus_n_zero, sr.Unknown) and one_minus_n_zero.likely is None
    one_minus_n_sym = t.broadcast_to((1, "k"), ("1-n", "k"))
    assert isinstance(one_minus_n_sym, sr.Unknown) and one_minus_n_sym.likely is None
    neg_n_zero = t.broadcast_to((0,), ("-n", 0))
    assert isinstance(neg_n_zero, sr.Unknown) and neg_n_zero.likely is None
    neg_n_pos = t.broadcast_to((2,), ("-n", 2))
    assert isinstance(neg_n_pos, sr.Unknown) and _kind(neg_n_pos.likely) == "broadcast-to-negative"  # type: ignore[arg-type]
    neg_n_pos_sym = t.broadcast_to((1, "k"), ("-n", "k"), facts=sr.Facts().at_least("k", 1))
    assert isinstance(neg_n_pos_sym, sr.Unknown) and _kind(neg_n_pos_sym.likely) == "broadcast-to-negative"  # type: ignore[arg-type]
    neg_n_maybe_zero = t.broadcast_to((1, "k"), ("-n", "k"))
    assert isinstance(neg_n_maybe_zero, sr.Unknown) and neg_n_maybe_zero.likely is None


def test_torch_slice_step_overflow() -> None:
    """Signed int64 slice-step overflow is Unknown under torch; negative step stays Refused."""
    intp = 2**63
    torch = _torch()
    for shape, key in (
        ((5,), slice(None, None, intp - 1)),
        ((2,), slice(None, None, intp - 1)),
        ((5,), slice(3, 5, intp - 1)),
        ((5,), slice(2, 5, intp - 2)),
        ((5,), slice(1, 5, intp - 3)),
        ((5,), (None, slice(None, None, intp - 1))),
        ((2, 3, 5), (sr.Mask((2, 3)), slice(None, None, intp - 1))),
        ((5, "*B", 3), (slice(None, None, intp - 1), ..., slice(None))),
        (("*B", 5), (slice(None, None, intp - 1),)),
        (("n",), slice(None, None, intp - 1)),
        (("n",), slice(None, None, intp - 2)),
        (("n",), slice(None, None, intp - 3)),
    ):
        assert isinstance(torch.index(shape, key), sr.Unknown), (shape, key)
    # Facts-pinned step and size.
    assert isinstance(
        torch.index((5,), slice(None, None, sr.sym("s")), facts=sr.Facts().equal("s", intp - 1)), sr.Unknown
    )
    assert isinstance(torch.index(("n",), slice(None, None, intp - 1), facts=sr.Facts().equal("n", 2)), sr.Unknown)
    # Safe boundaries and normal symbolic steps stay Known.
    assert torch.index((0,), slice(None, None, intp - 1)) == sr.Known((0,))
    assert torch.index((1,), slice(None, None, intp - 1)) == sr.Known((1,))
    assert torch.index((5,), slice(4, 5, intp - 1)) == sr.Known((1,))
    assert torch.index((5,), slice(3, 5, intp - 2)) == sr.Known((1,))
    assert torch.index((5,), slice(2, 5, intp - 3)) == sr.Known((1,))
    assert torch.index((1, "*B"), (slice(None, None, intp - 1),)) == sr.Known((1, sr.Run("B")))
    assert torch.index(("n",), slice(None, None, 2)) == sr.Known((sr.dim("(n + 1)//2"),))
    for fact_n, step, should_guard in ((1, intp - 1, False), (2, intp - 2, False), (3, intp - 2, True)):
        ans = torch.index(("n",), slice(None, None, step), facts=sr.Facts().at_most("n", fact_n))
        if should_guard:
            assert isinstance(ans, sr.Unknown) and "overflow" in ans.reason, (fact_n, step, ans)
        else:
            assert isinstance(ans, sr.Known), (fact_n, step, ans)
    # Negative step -2**63 is refused as index-negative-step by torch.
    neg = torch.index((5,), slice(None, None, -intp))
    assert isinstance(neg, sr.Refused) and neg.refusal.kind == "index-negative-step"


def test_torch_repeat_stride_overflow() -> None:
    """Large repeat counts on empty tensors overflow torch's internal stride/numel calculation."""
    torch = _torch()
    intp = 2**63
    for shape, count, axis in (
        ((0, 2), intp // 2, 0),
        ((0, 2), intp // 2, 1),
        ((0, 2, 3), intp // 6 + 1, 0),
        ((2, 0, 3), intp // 2, 1),
        ((2, 3, 0), intp // 2 - 1, 2),
        ((2, 0), intp // 2, 0),
        ((0, 2), [intp // 2], 1),
        (("n", 2), intp // 2, 0),
        ((0, "m"), intp // 2, 0),
    ):
        answer = torch.repeat(shape, count, axis=axis)
        assert isinstance(answer, sr.Unknown) and "stride" in answer.reason, (shape, count, axis, answer)
    # Run of axes is already Unknown.
    assert isinstance(torch.repeat(("*B", 0, 2), intp // 2, axis=-2), sr.Unknown)
    # Safe boundaries stay Known.
    assert torch.repeat((0, 2), intp // 2 - 1, axis=0) == sr.Known((0, 2))
    assert torch.repeat((0, 1), intp - 1, axis=0) == sr.Known((0, 1))
    assert torch.repeat((0, 2, 3), intp // 6, axis=0) == sr.Known((0, 2, 3))
    assert torch.repeat((0, 2), intp // 2, axis=None) == sr.Known((0,))
    assert torch.repeat((0, "m"), 2, axis=0) == sr.Known((0, sr.dim("m")))
    assert torch.repeat(("n", "m"), 2, axis=0) == sr.Known((sr.dim("2*n"), sr.dim("m")))
    # Facts-pinned and bounded cases.
    assert isinstance(torch.repeat((0, "m"), intp // 2, axis=0, facts=sr.Facts().equal("m", 2)), sr.Unknown)
    assert torch.repeat((0, "m"), intp // 2, axis=0, facts=sr.Facts().at_most("m", 1)) == sr.Known((0, sr.dim("m")))
    assert isinstance(torch.repeat((0, 2), "k", axis=0, facts=sr.Facts().equal("k", intp // 2)), sr.Unknown)
    assert isinstance(torch.repeat((0, 2), "k", axis=0, facts=sr.Facts().at_least("k", intp // 2)), sr.Unknown)
    assert torch.repeat((0, 2), "k", axis=0, facts=sr.Facts().at_most("k", intp // 2 - 1)) == sr.Known((0, 2))
    assert torch.repeat(("n", 2), intp // 2, axis=0, facts=sr.Facts().at_least("n", 1)) == sr.Known(
        (sr.dim(f"{intp // 2}*n"), 2)
    )


def test_torch_tile_symint_overflow() -> None:
    """Negative tile repetitions below `-2**62` fail torch's `SymIntArrayRef` even on empty tensors."""
    torch = _torch()
    symint_min = -(2**62)
    for shape, reps in (
        ((0,), (symint_min - 1,)),
        ((0,), (-(2**63),)),
        ((0, 2), (symint_min - 1, 1)),
        ((0, 0), (1, symint_min - 1)),
        ((0,), (np.int64(symint_min - 1),)),
        ((0,), ("k - 4611686018427387905",)),
    ):
        answer = torch.tile(shape, reps)
        assert isinstance(answer, sr.Unknown) and "SymIntArrayRef" in answer.reason, (shape, reps, answer)
    # Exact boundary `-2**62` and safe formulas stay Known.
    assert torch.tile((0,), (symint_min,)) == sr.Known((0,))
    assert torch.tile((0, 2), (symint_min, 1)) == sr.Known((0, 2))
    assert torch.tile((0,), ("k - 4611686018427387904",)) == sr.Known((0,))
    assert torch.tile((0,), ("k - 1",)) == sr.Known((0,))
    # Facts-pinned and bounded formulas.
    assert isinstance(torch.tile((0,), (f"k - {2**62 + 1}",), facts=sr.Facts().equal("k", 0)), sr.Unknown)
    assert isinstance(torch.tile((0,), ("1 - n",), facts=sr.Facts().at_least("n", 2**62 + 2)), sr.Unknown)
    assert torch.tile((0,), (f"k - {2**62}",), facts=sr.Facts().equal("k", 0)) == sr.Known((0,))
    assert torch.tile((0,), ("1 - n",), facts=sr.Facts().at_most("n", 2**62 + 1)) == sr.Known((0,))
    # Non-empty repeated axis stays Refused('negative-size', raises='RuntimeError').
    assert _kind(torch.tile((0, 2), (1, symint_min - 1))) == "negative-size"
    assert _kind(torch.tile((2,), (symint_min - 1,))) == "negative-size"

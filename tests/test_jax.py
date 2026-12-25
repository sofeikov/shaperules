"""JAX's profile: its decisions, against what JAX answered when it was measured.

The profile is checked against JAX itself, call by call on the comparison's
grid, by `tools/check_profile.py` in the `JAX (profile)` job of CI. This file
needs no JAX: it holds the profile to the named calls of
`tools/comparison.json`, the witnesses of each decision, and to NumPy's
profile everywhere JAX was not measured to differ.
"""
from __future__ import annotations

import ast
import builtins
import dataclasses
import importlib.util
import itertools
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _dialect
from shaperules._libraries import NUMPY, generated, raises
from shaperules._libraries.jax import JAX32, JAX64, QUANTILE_FAMILY
from shaperules._libraries.records import (
    AxesTaken,
    CheckOrder,
    Decision,
    Empty,
    IntRole,
    PadNegative,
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
PROFILES = {"jax32": JAX32, "jax64": JAX64}


def fields(record: object) -> dict[str, object]:
    return {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}  # type: ignore[arg-type]


def differing(a: object, b: object) -> set[str]:
    return {name for name, value in fields(a).items() if fields(b)[name] != value}


# --- the values ----------------------------------------------------------------------


def test_the_two_modes_differ_only_in_their_element_types_and_exceptions() -> None:
    # The two maps happen to be equal: the modes raise the same classes on the grid.
    assert {"types", "dtypes"} <= differing(JAX32, JAX64) <= {"types", "raises", "dtypes"}
    assert JAX32.types is generated.load("jax32") and JAX64.types is generated.load("jax64")
    assert JAX32.raises == raises.JAX32 and JAX64.raises == raises.JAX64
    assert JAX32.versions.newest == tuple(int(part) for part in JAX32.types.version.split(".")[:2])


def test_jax_differs_from_numpy_where_it_was_measured_to() -> None:
    # The decisions of the page's table, "JAX, both modes", where they are not NumPy's.
    assert differing(NUMPY.indexing, JAX32.indexing) == {
        "int_needs", "int_beside_arrays", "empty_axis_positions", "list_key", "scalar_bool_adjacency",
        "empty_nested_list", "numpy_bool", "written_positions", "max_key",
        "max_index_arrays", "default_int_key",
    }
    # JAX takes a key of any length and any number of index arrays (#147).
    assert JAX32.indexing.max_key is None and JAX32.indexing.max_index_arrays is None
    assert [JAX32.indexing.int_needs(p) for p in (-4, -1, 0, 5)] == [1, 1, 1, 1]
    assert JAX32.indexing.int_beside_arrays is IntRole.POSITION
    assert JAX32.indexing.list_key is not None and JAX32.indexing.list_key.raises == "TypeError"
    assert JAX32.axes.zero_d is ZeroDAxis.REFUSE and JAX32.axes.check_order is CheckOrder.AXIS_FIRST
    assert differing(NUMPY.axes, JAX32.axes) == {"zero_d", "check_order", "transpose_repeated_axis"}
    # NumPy's reductions bring every axis into range first too (#150).
    assert JAX32.axes.reduce_repeated_axis is NUMPY.axes.reduce_repeated_axis is RepeatedAxisOrder.RANGE_FIRST
    assert JAX32.indexing.empty_nested_list is not None and JAX32.indexing.empty_nested_list.raises == "TypeError"
    assert NUMPY.joins == JAX32.joins
    assert differing(NUMPY.products, JAX32.products) == {"repeated_axis_out_of_range", "axes_spelling"}
    assert differing(NUMPY.functions, JAX32.functions) == {
        "repeat_scalar_axis", "repeat_negative_refused", "tile_negative_refused", "pad_negative", "pad_single_widths",
    }
    assert JAX32.functions.repeat_scalar_axis is ScalarRepeat.IGNORED
    assert JAX32.functions.pad_negative is PadNegative.ON_AXES
    # `jnp.result_type` makes no array of a lone Python int.
    assert NUMPY.lone_int_by_value and not JAX32.lone_int_by_value and not JAX64.lone_int_by_value


def test_jax_has_every_reduction_numpy_has() -> None:
    assert set(JAX32.reductions) == set(NUMPY.reductions)


@pytest.mark.parametrize("name", sorted(NUMPY.reductions))
def test_each_reduction_differs_where_it_was_measured_to(name: str) -> None:
    jax, numpy = JAX32.reductions[name], NUMPY.reductions[name]
    expected: set[str] = set()
    if numpy.several_axes_empty_kept is not Decision.ACCEPT:
        expected.add("several_axes_empty_kept")
    if name in QUANTILE_FAMILY:
        expected.add("keepdims_scalar_one")
    if name in ("median", "average"):
        expected.add("empty")
    if name in ("nanargmax", "nanargmin"):
        expected.add("axes")
        assert jax.axes is AxesTaken.ONE
    assert differing(numpy, jax) == expected
    assert jax.several_axes_empty_kept is Decision.ACCEPT
    assert jax.keepdims_scalar_one is (name in QUANTILE_FAMILY)
    if name == "median":
        assert jax.empty is Empty.REFUSE
    if name == "average":
        assert jax.empty is Empty.FINE


# --- the named calls -------------------------------------------------------------------


def _rule(numpy: str) -> Any:
    """The rule of the comparison's grid that calls NumPy's `numpy`."""
    return next(rule for rule in compare.RULES if rule.numpy == numpy)


def _rows() -> list[tuple[str, int]]:
    return [(name, i) for name in PROFILES for i in range(len(compare.ROWS))]


def _derives(raised: str, named: str) -> bool:
    """Whether a class JAX raised, by its name, is the class named or derives from it."""
    found = getattr(builtins, raised, None)
    if isinstance(found, type):
        return named in {c.__name__ for c in found.__mro__}
    return named == "Exception" or named == raised


@pytest.mark.parametrize(("name", "at"), _rows(), ids=lambda value: str(value))
def test_each_named_call_answers_as_jax_did(name: str, at: int) -> None:
    """Each witness of a decision: the rules, answering for JAX, never claim what JAX did not do."""
    row = compare.ROWS[at]
    measured = DATA["libraries"][name]["rows"][at]
    rules = _dialect.Dialect(PROFILES[name], _dialect.RULES, _dialect.JAX_BUGS)
    with compare.answering(rules):
        asked = _rule(row.numpy).ask(row.case)
    call = row.case.text(row.numpy)
    if isinstance(asked, sr.Known):
        assert compare._shape_text(tuple(asked.value)) == measured, f"{call}: {asked}, JAX gave {measured}"
    elif isinstance(asked, sr.Refused):
        assert not measured.startswith("("), f"{call}: {asked}, JAX gave {measured}"
        assert _derives(measured, asked.refusal.raises), f"{call}: named {asked.refusal.raises}, JAX raised {measured}"
    else:
        assert row.decision == "a boolean scalar beside `None`", f"{call}: {asked}, JAX gave {measured}"


# Keys of integers and index arrays measured of JAX 0.12.1, in either mode,
# with what it gives: a shape, or the class it raises.
MEASURED_KEYS: list[tuple[tuple[int, ...], tuple[Any, ...], str]] = [
    # Alone, an index array of no axes is an integer, refused on an empty axis.
    ((0, 0), (sr.IntArray(()),), "IndexError"),
    ((0, 0), (sr.IntArray(()), sr.IntArray(())), "IndexError"),
    ((0, 0), (sr.IntArray(()), slice(None)), "IndexError"),
    ((0, 0), (slice(None), sr.IntArray(())), "IndexError"),
    # Clamped, as an integer is.
    ((3,), (sr.IntArray(()),), "()"),
    ((3, 0), (sr.IntArray(()),), "(0,)"),
    # Beside an array of some axes, integers and arrays of no axes are positions like its own.
    ((0, 0), (sr.IntArray(()), sr.IntArray((0,))), "(0,)"),
    ((0, 0, 0), (0, slice(None), sr.IntArray((2,))), "(2, 0)"),
    ((0, 0), (0, sr.IntArray((1,))), "TypeError"),
    ((3, 0), (7, sr.IntArray((1,))), "TypeError"),
    # A mask that does not fit is refused before arrays that do not broadcast.
    ((2, 3), (sr.IntArray((3,)), sr.Mask((2,), 2)), "IndexError"),
    ((2, 3), (sr.IntArray((3,)), sr.Mask((3,), 2)), "ValueError"),
    # Whether the advanced indices stand together is decided without the boolean scalars.
    ((4, 5, 6), (slice(None), sr.IntArray((2,)), slice(None), True), "(4, 2, 6)"),
    ((4, 4, 4), (slice(None), sr.IntArray((1,)), Ellipsis, False), "(4, 0, 4)"),
    ((3, 0, 2), (slice(None), False, Ellipsis, sr.IntArray((3, 0))), "(3, 3, 0, 0)"),
    ((4, 5, 6), (slice(None), 0, True, sr.IntArray((2,))), "(2, 4)"),
    ((4, 5, 6), (slice(None), True, slice(None), True), "(4, 1, 5, 6)"),
    ((4, 5, 6), (Ellipsis, True, slice(None), True), "(4, 5, 1, 6)"),
    ((4, 5, 6), (slice(None), sr.IntArray((2,)), True, slice(None)), "(4, 2, 6)"),
]


@pytest.mark.parametrize(("shape", "key", "measured"), MEASURED_KEYS, ids=str)
@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_integers_and_index_arrays_answer_as_jax_did(
    name: str, shape: tuple[int, ...], key: tuple[Any, ...], measured: str
) -> None:
    """Keys measured apart from the grid: integers beside index arrays, masks that do not fit, lists of empty lists."""
    asked = _dialect.Dialect(PROFILES[name], _dialect.RULES, _dialect.JAX_BUGS).index(shape, key)
    if measured.startswith("("):
        assert asked == sr.Known(ast.literal_eval(measured)), asked
    else:
        assert isinstance(asked, sr.Refused), asked
        assert _derives(measured, asked.refusal.raises), asked


def _jax(name: str = "jax32") -> Any:
    return _dialect.Dialect(PROFILES[name], _dialect.RULES, _dialect.JAX_BUGS)


# Reductions over several axes, one named twice before one out of range, with
# the class JAX 0.12.1 raises in either mode: every axis is brought into range first.
REPEATED_THEN_OUT: list[tuple[str, tuple[int, ...], tuple[int, ...], str]] = [
    ("mean", (2,), (-1, 0, 1), "IndexError"),
    ("std", (2,), (0, 0, 5), "IndexError"),
    ("var", (2,), (5, 0, 0), "IndexError"),
    ("mean", (2, 3), (0, 0, 2), "IndexError"),
    ("sum", (2, 3), (0, 0, 2), "ValueError"),
    ("median", (2,), (0, 0, 5), "ValueError"),
]


@pytest.mark.parametrize(("reduction", "shape", "axis", "measured"), REPEATED_THEN_OUT, ids=str)
@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_a_reduction_brings_every_axis_into_range_first(
    name: str, reduction: str, shape: tuple[int, ...], axis: tuple[int, ...], measured: str
) -> None:
    asked = _jax(name).reduce_shape(reduction, shape, axis)
    assert isinstance(asked, sr.Refused) and asked.refusal.kind == "axis-out-of-range", asked
    assert _derives(measured, asked.refusal.raises), asked
    assert _jax(name).reduce_shape(reduction, ("*B", 2), (-1, -1, 5)).__class__ is sr.Unknown


def test_a_list_as_the_whole_key_and_tensordot_by_a_numpy_integer_are_refused() -> None:
    """Both raise TypeError in JAX 0.12.1: `x[[0, 1]]`, and `tensordot` with `axes=np.int64(1)`."""
    for name in PROFILES:
        listed = _jax(name).index((3,), [0, 1])
        assert isinstance(listed, sr.Refused) and _derives("TypeError", listed.refusal.raises), listed
        product = _jax(name).tensordot((2, 3), (3, 4), np.int64(1))
        assert isinstance(product, sr.Refused) and _derives("TypeError", product.refusal.raises), product
        assert _jax(name).tensordot((2, 3), (3, 4), 1) == sr.Known((2, 4))


def test_jax_moveaxis_with_a_destination_named_twice_is_unknown() -> None:
    """JAX does not look for it: `(1, 2)` from `(0, 1)` to `(0, 0)` is `(2, 1)`, and NumPy refuses."""
    jax = _jax()
    assert isinstance(jax.moveaxis((1, 2), (0, 1), (0, 0)), sr.Unknown)
    assert isinstance(jax.moveaxis((2, 3, 4), (0, 1), (1, 1)), sr.Unknown)
    assert isinstance(jax.moveaxis((2, 3, 4), (0, 1), (1, -2)), sr.Unknown)
    assert isinstance(jax.moveaxis(("*B", 2), (0, 1), (0, -1)), sr.Unknown)
    assert jax.moveaxis((2, 3), (0, 1), (1, 0)) == sr.Known((3, 2))
    assert jax.moveaxis((2, 3, 4), 0, 2) == sr.Known((3, 4, 2))
    assert isinstance(jax.moveaxis((2, 3), (0, 0), (0, 1)), sr.Refused)


def test_the_moveaxis_guard_leaves_every_other_refusal() -> None:
    """A source out of range or named twice, or a destination out of range, is refused as NumPy refuses it."""
    jax = _jax()
    for call in [((2,), (-4, -4), (-1, -1)), ((2,), (-1, -1), (-1, -1)), ((2, 3, 4), (-2, -3, 2), (0, 0, -4)),
                 ((2, 3), (0, 1), (0, 0, 1)), ((2, 3), (0, 5), (0, 0))]:
        assert isinstance(jax.moveaxis(*call), sr.Refused), call


def test_the_moveaxis_guard_reads_the_rules_answer() -> None:
    """The rule is asked first (#188): what it raises for raises; where it moves the axes at every rank JAX does."""
    jax = _jax()
    with pytest.raises(TypeError):
        jax.moveaxis((2, 3), (0, 1), (1, 1), facts="x")
    with pytest.raises(TypeError):
        jax.moveaxis((2, 3), (0, 1), (True, 1))
    # With two axes past the run, 0 and -1 are two axes at every length of it.
    assert jax.moveaxis(("a", "b", "*B"), (0, 1), (0, -1)) == sr.moveaxis(("a", "b", "*B"), (0, 1), (0, -1))
    assert isinstance(jax.moveaxis(("a", "b", "*B"), (0, 1), (0, -1)), sr.Known)
    assert isinstance(jax.moveaxis(("a", "*B"), (0, 1), (0, -1)), sr.Unknown)


@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_reduce_of_an_array_with_no_axes_kept_is_unknown(name: str) -> None:
    """JAX's quantile family gives `(1,)` for `keepdims=True` on an array with no axes, and `sum` gives `()` (#188)."""
    jax = _jax(name)
    assert jax.reduce_shape("median", (), None, True) == sr.Known((1,))
    assert jax.reduce_shape("sum", (), None, True) == sr.Known(())
    answer = jax.reduce((), None, True)
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known(()), answer
    assert jax.reduce((2,), None, True) == sr.Known((1,))
    assert jax.reduce((), None, False) == sr.Known(())


@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_a_reduction_of_a_run_holds_at_every_length_of_it(name: str) -> None:
    """A run may be empty, where the quantile family gives `(1,)` for `axis=()` and `keepdims=True` (#307)."""
    jax = _jax(name)
    run = sr.Known((sr.Run("B"),))
    one_axis = sr.Facts().rank_at_least("B", 1)
    for reduction in ["reduce", *sorted(NUMPY.reductions)]:
        ask = jax.reduce if reduction == "reduce" else partial(jax.reduce_shape, reduction)
        for before, after, axis, keepdims, facts in itertools.product(
            [(), (3,)], [(), (3,)], [None, (), 0, -1, (0, -1)], [False, True], [None, one_axis],
        ):
            answer = ask((*before, "*B", *after), axis=axis, keepdims=keepdims, facts=facts)
            if not isinstance(answer, sr.Known):
                continue
            for sizes in [(), (2,), (2, 4)][facts is not None:]:
                expected = tuple(d for e in answer.value for d in (sizes if e == sr.Run("B") else (e,)))
                got = ask((*before, *sizes, *after), axis=axis, keepdims=keepdims)
                assert got == sr.Known(expected), (reduction, before, sizes, after, axis, keepdims)
        if reduction == "reduce" or reduction in QUANTILE_FAMILY:
            answer = ask(("*B",), axis=(), keepdims=True)
            assert isinstance(answer, sr.Unknown) and answer.likely == run, (reduction, answer)
            assert ask(("*B",), axis=(), keepdims=True, facts=one_axis) == run
            assert ask(("*B", "n"), axis=(), keepdims=True) == sr.Known((sr.Run("B"), sr.sym("n")))
            assert ask(("*B",), axis=()) == run


def test_the_gate_refuses_an_iterator_before_the_guards_read_it() -> None:
    """No guard reads an iterator: the gate refuses it first, under JAX as under every library (#186)."""
    jax = _jax()
    for call in (
        lambda: jax.moveaxis((2, 3, 4), (0, 1), iter([1, 2])),
        lambda: jax.moveaxis((2, 3, 4), iter([0, 1]), (1, 2)),
        lambda: jax.repeat((2,), iter([3, 1]), axis=0),
    ):
        with pytest.raises(sr.UnsupportedArgument):
            call()


def test_jax_repeat_with_a_negative_count_among_several_is_unknown() -> None:
    """JAX checks only their total: `repeat` of `(2,)` by `[3, -1]` is `(2,)`, and NumPy refuses."""
    jax = _jax()
    for counts in ([3, -1], (3, -1), [3, np.int64(-1)]):
        assert isinstance(jax.repeat((2,), counts, axis=0), sr.Unknown), counts
        assert isinstance(jax.repeat((2,), counts), sr.Unknown), counts
    with pytest.raises(sr.UnsupportedArgument):
        jax.repeat((2,), np.array([3, -1]), axis=0)
    assert isinstance(jax.repeat((2,), -1), sr.Refused)
    # Counts that are sizes: one negative whatever its names are, or one that may be.
    k = sr.sym("k")
    for counts in ([k, sr.dims.add(sr.dims.neg(k), -1)], [sr.dims.sub(k, 1), 1]):
        assert isinstance(jax.repeat((2,), counts, axis=0), sr.Unknown), counts
    assert jax.repeat((2,), [k, "k+1"], axis=0) == sr.Known((sr.dim("2*k+1"),))
    assert jax.repeat(("n",), k, axis=0) == sr.Known((sr.dim("k*n"),))


def test_the_repeat_guard_leaves_every_other_refusal() -> None:
    """`jnp.repeat` raises ValueError for as many counts as the axis has not elements, a negative one among them."""
    jax = _jax()
    for shape, counts, axis in [((3,), [-1, 2], 0), ((3,), [-1, 2], None), ((2, 2), [3, -1], None)]:
        answer = jax.repeat(shape, counts, axis)
        assert isinstance(answer, sr.Refused) and _derives("ValueError", answer.refusal.raises), (shape, counts)
    out_of_range = jax.repeat((2,), [-1, 2], 5)
    assert isinstance(out_of_range, sr.Refused) and out_of_range.refusal.kind == "axis-out-of-range"
    # Where the counts may fit the axis, the guard keeps the call.
    assert isinstance(jax.repeat(("n",), [-1, 2], 0), sr.Unknown)
    assert isinstance(jax.repeat((2,), [-1, 2], 0), sr.Unknown)


def test_a_lone_python_int_is_the_default_integer_whatever_its_value() -> None:
    """`jnp.result_type(2**63)` is the default integer: no array is made, so no value overflows."""
    for name, default in (("jax32", "int32"), ("jax64", "int64")):
        jax = _jax(name)
        for value in (5, 2**31, 2**63, 2**64, -(2**63) - 1, 2**1030, int):
            assert jax.result_type(value) == sr.Known(default), (name, value)
        # Beside an array it is the array's type, whatever the value, as before.
        assert jax.result_type("int8", 2**100) == sr.Known("int8")
    assert sr.library("jax", x64=True).result_type(2**63) == sr.Known("int64")


@pytest.mark.parametrize("name", ["nanargmax", "nanargmin"])
def test_nanargmax_of_a_tuple_of_axes_is_refused_whatever_the_axes(name: str) -> None:
    """JAX raises TypeError for a tuple of axes whatever the element type; NumPy looks for NaN first."""
    for axis in [(0,), (0, 1), (0, 5), (1, 1)]:
        answer = _jax().reduce_shape(name, (2, 3), axis)
        assert isinstance(answer, sr.Refused) and answer.refusal.raises == "TypeError", axis
    assert isinstance(sr.reduce_shape(name, (2, 3), (0, 5)), sr.Unknown)


def test_methods_that_do_not_agree_say_so() -> None:
    """The tables write `#` where reduce, accumulate and reduceat differ, as in a third of JAX's cells."""
    for name in PROFILES:
        jax = _jax(name)
        answer = jax.ufunc_method_dtype("logical_or", "int8")
        assert isinstance(answer, sr.Unknown) and answer.likely is None
        assert answer.reason.startswith("logical_or.reduce, .accumulate and .reduceat of int8 do not agree"), answer
        assert "not covered" not in answer.reason
        assert jax.ufunc_method_dtype("add", "int8").reason.startswith("add.reduce")


def test_jax_pad_by_a_statistic_of_nothing_is_unknown() -> None:
    """JAX computes the statistic at width 0: `pad` of `(0, 2)` in mode maximum raises, and NumPy gives `(0, 4)`."""
    jax = _jax()
    widths = ((0, 0), (1, 1))
    for mode in ("maximum", "minimum", "mean", "median", "linear_ramp"):
        assert isinstance(jax.pad((0, 2), widths, mode), sr.Unknown), mode
        assert isinstance(jax.pad(("n", 2), widths, mode=mode), sr.Unknown), mode
        assert jax.pad((2, 2), widths, mode) == sr.Known((2, 4)), mode
    assert jax.pad((0, 2), widths, "constant") == sr.Known((0, 4))
    assert jax.pad((0, 2), widths, "edge") == sr.Known((0, 4))


def test_the_pad_guard_leaves_widths_refused_in_every_mode() -> None:
    """Issue #149: a negative width is refused before JAX reads any statistic."""
    jax = _jax()
    for mode in ("maximum", "minimum", "mean", "median", "linear_ramp"):
        assert jax.pad((0,), -1, mode).refusal.kind == "pad-width", mode  # type: ignore[union-attr]
    assert jax.pad((0,), -1, "constant").refusal.kind == "pad-width"  # type: ignore[union-attr]


def test_the_index_guard_leaves_keys_refused_for_themselves() -> None:
    """Issue #149: two ellipses, a step of 0 or too many indices are refused, a boolean scalar beside None or not."""
    jax = _jax()
    assert jax.index((3,), (None, False, ..., ...)).refusal.kind == "index-ellipsis"  # type: ignore[union-attr]
    assert jax.index((3,), (None, True, 0, 0)).refusal.kind == "index-too-many"  # type: ignore[union-attr]
    assert jax.index((3,), (None, True, slice(None, None, 0))).refusal.kind == "slice-step-zero"  # type: ignore[union-attr]
    # JAX gives `(1, 0)` for this one, where NumPy refuses the 5.
    assert isinstance(jax.index((3,), (None, False, 5)), sr.Unknown)
    assert isinstance(jax.index((), (None, True)), sr.Unknown)


def test_jax_index_with_a_boolean_scalar_and_none_is_unknown() -> None:
    jax = _jax()
    assert isinstance(jax.index((2,), (None, False)), sr.Unknown)
    assert isinstance(jax.index((2,), (None, sr.Mask((), 1))), sr.Unknown)
    assert jax.index((2,), (None, 0)) == sr.Known((1,))
    assert jax.index((0,), (0, False)) == sr.Known((0,))


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("shape", [(2,), ()])
def test_jax_index_with_a_mask_subclass_scalar_and_none_is_unknown(x64: bool, shape: tuple[int, ...]) -> None:
    """A `Mask` subclass of shape `()` triggers the JAX boolean-scalar-beside-`None` guard."""
    class MyMask(sr.Mask):
        pass

    expected = sr.Unknown("jax places a boolean scalar in a key with None wrongly")
    jax = sr.library("jax", x64=x64)
    assert jax.index(shape, (None, MyMask(()))) == expected
    assert jax.index(shape, (None, MyMask((), 1))) == expected


def test_the_gate_refuses_a_numpy_array_in_a_key_before_the_index_guard() -> None:
    """A NumPy array with axes is no index item the rules support: refused before the guard reads the key."""
    for key in ((np.array([0, 1]),), (None, np.array([0, 1])), (None, np.array([0, 1]), False)):
        with pytest.raises(sr.UnsupportedArgument, match="index: key must be"):
            _jax().index((2,), key)


# nanmean over an int8 or bool array takes another path in JAX 0.12.1, in
# either mode: an axis out of range raises IndexError there, ValueError for
# a float array. The grid asks the reductions that skip NaNs of an int8
# array too, so the class named is one both derive from.
NAN_OUT_OF_RANGE: list[tuple[str, tuple[int, ...], object]] = [
    ("nanmean", (2,), 3),
    ("nanmean", (), 1),
    ("nanmean", (2,), (0, 5)),
]


@pytest.mark.parametrize(("reduction", "shape", "axis"), NAN_OUT_OF_RANGE, ids=str)
@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_nanmean_out_of_range_names_a_class_of_every_element_type(
    name: str, reduction: str, shape: tuple[int, ...], axis: object
) -> None:
    asked = _jax(name).reduce_shape(reduction, shape, axis)
    assert isinstance(asked, sr.Refused) and asked.refusal.kind == "axis-out-of-range", asked
    assert _derives("IndexError", asked.refusal.raises) and _derives("ValueError", asked.refusal.raises), asked


@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_transpose_brings_every_axis_into_range_first(name: str) -> None:
    """JAX 0.12.1 raises ValueError for `transpose` of `(3, 1, 2)` by `(0, 0, 5)` and by `(-2, -2, -4)`."""
    for order in ((0, 0, 5), (-2, -2, -4)):
        asked = _jax(name).transpose((3, 1, 2), order)
        assert isinstance(asked, sr.Refused) and asked.refusal.kind == "axis-out-of-range", asked
        assert asked.refusal.raises == "ValueError", asked
        # NumPy looks for the axis named twice first, and raises ValueError for it.
        assert sr.transpose((3, 1, 2), order).refusal.kind == "axis-repeated"  # type: ignore[union-attr]
    repeated = _jax(name).transpose((3, 1, 2), (0, 0, 1))
    assert isinstance(repeated, sr.Refused) and repeated.refusal.kind == "axis-repeated", repeated
    assert repeated.refusal.raises == "TypeError", repeated


@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_matmul_and_vecdot_refuse_a_python_bool(name: str) -> None:
    """`jnp.matmul(ones(2, int8), True)` raises ValueError in JAX 0.12.1, `jnp.vecdot` IndexError; NumPy ValueError."""
    for product, measured in (("matmul", "ValueError"), ("vecdot", "IndexError")):
        for operands in (("int8", True), (False, "float32")):
            asked = _jax(name).product_dtype(product, *operands)
            assert isinstance(asked, sr.Refused) and asked.refusal.kind == f"{product}-scalar", asked
            assert _derives(measured, asked.refusal.raises), asked
            # Through the facade, the class is the product's own: its entry for a value with no axes.
            public = sr.library("jax", x64=name == "jax64").product_dtype(product, *operands)
            assert isinstance(public, sr.Refused) and public.refusal.raises == measured, public
            numpy = sr.product_dtype(product, *operands)
            assert isinstance(numpy, sr.Refused) and numpy.refusal.raises == "ValueError", numpy
        # The type bool is an array's element type.
        assert _jax(name).product_dtype(product, "int8", bool) == sr.Known("int8")


def test_can_cast_of_a_type_jax32_makes_as_another_is_unknown() -> None:
    """JAX 0.12.1's `can_cast` reads `int64` as given in its 32-bit mode, where its arrays make it `int32`."""
    for source, target, casting in (
        ("int64", "int32", "safe"), ("float64", "float32", "safe"), ("int32", "int64", "equiv"),
        ("uint32", "uint64", "no"), (np.int64, "int32", "safe"), (np.dtype("float64"), "float32", "safe"),
    ):
        assert isinstance(_jax("jax32").can_cast(source, target, casting), sr.Unknown), (source, target)
        assert _jax("jax64").can_cast(source, target, casting) == sr.Known(False), (source, target)
    assert _jax("jax32").can_cast("int32", "int16", "safe") == sr.Known(False)
    assert _jax("jax32").can_cast("int16", "int32", "safe") == sr.Known(True)


@pytest.mark.parametrize("x64", [False, True])
def test_the_public_dialect_answers_as_the_measured_profile(x64: bool) -> None:
    """`sr.library("jax")` is JAX's 32-bit mode, its default, and `x64=True` its 64-bit mode, as measured."""
    name = "jax64" if x64 else "jax32"
    profile, bugs, held = _dialect.MEASURED[name]
    public = sr.library("jax", x64=x64)
    private = _dialect.Dialect(profile, held, bugs)
    assert public is sr.library("jax", x64=x64) and isinstance(public, sr.Dialect)
    assert public.name == "jax" and public.held == held == _dialect.JAX_HELD
    assert dict(public.bugs) == dict(bugs) == _dialect.JAX_BUGS
    assert public.dtypes.DTYPE_INFO == private.dtypes.DTYPE_INFO
    assert repr(public) == ("shaperules.library('jax', x64=True)" if x64 else "shaperules.library('jax')")
    calls: list[tuple[str, tuple[Any, ...]]] = [
        ("broadcast", ((2, "n"), ("m", 1))),
        ("matmul", ((32, "n", 64), (64, 10))),
        ("index", ((2, 3), (None, False))),
        ("index", ((5,), 7)),
        ("moveaxis", ((1, 2), (0, 1), (0, 0))),
        ("transpose", ((3, 1, 2), (0, 0, 5))),
        ("reduce_shape", ("median", (0,), 0, False)),
        ("stack", ([(2,), (2,)], 3)),
        ("result_type", ("int64", "float64")),
        ("ufunc_dtype", ("true_divide", "int32", "int32")),
        ("can_cast", ("int64", "int32")),
        ("slice_length", (5, slice(1, None))),
    ]
    for rule, args in calls:
        assert getattr(public, rule)(*args) == getattr(private, rule)(*args), (rule, args)
    assert sr.library("jax").result_type("int64", "float64") == sr.Known("float32")
    assert sr.library("jax", x64=True).result_type("int64", "float64") == sr.Known("float64")


def test_jax_takes_x64_as_a_bool() -> None:
    assert sr.library("jax", x64=False) is sr.library("jax")
    with pytest.raises(TypeError, match="takes x64=True or x64=False, not 1"):
        sr.library("jax", x64=1)
    with pytest.raises(TypeError, match=r"library\('jax'\) does not take the settings given: bits"):
        sr.library("jax", bits=64)


def test_a_rule_jax_does_not_hold_says_why() -> None:
    jax = sr.library("jax")
    for rule in ("partition", "argpartition"):
        answer = getattr(jax, rule)((5,), 2)
        assert isinstance(answer, sr.Unknown) and answer.likely is None
        assert answer.reason.startswith(f"{rule} does not answer for jax: JAX's kth must be one integer"), answer
    assert jax.slice_length(5, slice(1, None)) == sr.Unknown("slice_length is not checked against jax yet")
    assert set(_dialect.RULES - jax.held) == {
        "partition", "argpartition", "broadcast_pair", "match_pair", "slice_length", "function_shape",
    }


def test_a_bug_answers_unknown_naming_jax() -> None:
    answer = sr.library("jax").moveaxis((1, 2), (0, 1), (0, 0))
    assert answer == sr.Unknown("jax does not look for an axis named twice in the destination")
    assert isinstance(sr.moveaxis((1, 2), (0, 1), (0, 0)), sr.Refused)


# --- arguments JAX refuses, and its index, pad and repeat (#162) -----------------------


HASHED = ["median", "nanmedian", "quantile", "nanquantile", "percentile", "nanpercentile", "nansum", "nanmean",
          "nanmax", "nanmin", "nanprod", "count_nonzero"]
"""The reductions JAX compiles with the axis as a static argument, which it hashes."""


@pytest.mark.parametrize("name", [*HASHED, "sum", "var", "argmax"])
def test_the_axes_of_a_reduction_are_what_hashes(name: str) -> None:
    """Some reductions hash their axis, and a list or an array has no hash: under JAX none takes one (#186)."""
    jax = _jax()
    for axis in ([0], np.array([0]), np.array(0), (np.array(0),), range(1)):
        with pytest.raises(sr.UnsupportedArgument, match=r"axis must be None, .* or a tuple of them under jax"):
            jax.reduce_shape(name, (2, 3), axis)
        with pytest.raises(sr.UnsupportedArgument, match="under jax"):
            jax.reduce((2, 3), axis)
    if name != "argmax":
        assert jax.reduce_shape(name, (2, 3), (0,)) == jax.reduce_shape(name, (2, 3), (np.int64(0),)) == sr.Known((3,))
    assert jax.reduce_shape(name, (2, 3), np.int64(0)) == jax.reduce_shape(name, (2, 3), 0) == sr.Known((3,))
    # Under NumPy too, a list of axes for a reduction is turned away at the gate.
    with pytest.raises(sr.UnsupportedArgument):
        sr.reduce_shape(name, (2, 3), [0])
    assert jax.reduce((2, 3), (0,)) == sr.Known((3,))


def test_an_index_past_the_default_integer_is_refused() -> None:
    """JAX32 makes the key's Python ints int32 arrays first: one past int32 is an OverflowError; past intp is gated."""
    jax32 = _jax("jax32")
    bound = 2**31
    for key in (bound, -bound - 1, (bound, sr.IntArray((2,))), ([bound],), (slice(None), [0, -bound - 1])):
        answer = jax32.index((5, 3), key)
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "argument-overflow", key
    assert (
        jax32.index((5,), bound - 1) == jax32.index((5,), -bound) == jax32.index((5,), np.int64(bound - 1))
        == sr.Known(())
    )
    assert jax32.index((5,), slice(bound, None)) == sr.Known((0,))
    jax64 = _jax("jax64")
    for key in (2**63, -(2**63) - 1, ([2**63],)):
        with pytest.raises(sr.UnsupportedArgument):
            jax64.index((5, 3), key)
    assert jax64.index((5,), 2**63 - 1) == jax64.index((5,), -(2**63)) == sr.Known(())


def test_jax32_takes_a_numpy_integer_past_int32() -> None:
    assert _jax().index((5,), np.int64(2**31)) == sr.Known(())
    assert sr.library("jax").index((5,), 2**31).refusal.kind == "argument-overflow"  # type: ignore[union-attr]


def test_jax32_axis_limit_for_index_arrays_and_searchsorted() -> None:
    """Issue #366: in 32-bit mode, gathering from an axis of 2**31 or more overflows."""
    bound = 2**31
    jax32 = sr.library("jax")
    jax64 = sr.library("jax", x64=True)
    idx = sr.IntArray((2,))

    # Exact boundary for index arrays: 2**31 - 1 passes, 2**31 refuses as argument-overflow (Exception under JAX).
    assert jax32.index((bound - 1,), idx) == sr.Known((2,))
    refused_idx = jax32.index((bound,), idx)
    assert isinstance(refused_idx, sr.Refused)
    assert refused_idx.refusal.kind == "argument-overflow"
    assert refused_idx.refusal.raises == "Exception"
    assert refused_idx.refusal.axis == 0
    # Named axis proven >= 2**31 via facts also refuses; unbounded named axis stays Unknown.
    refused_sym = jax32.index(("n",), idx, facts=sr.Facts().at_least("n", bound))
    assert isinstance(refused_sym, sr.Refused) and refused_sym.refusal.kind == "argument-overflow"
    assert isinstance(jax32.index(("n",), idx), sr.Unknown)
    # 0-d index array and written list also hit the limit on the indexed axis.
    refused_scalar = jax32.index((bound,), sr.IntArray(()))
    assert isinstance(refused_scalar, sr.Refused) and refused_scalar.refusal.kind == "argument-overflow"
    refused_list = jax32.index((bound,), ([0, 1],))
    assert isinstance(refused_list, sr.Refused) and refused_list.refusal.kind == "argument-overflow"
    # Only the indexed axis counts: a long unindexed axis stays Known.
    assert jax32.index((bound, 4), (slice(None), idx)) == sr.Known((bound, 2))
    assert jax32.index((4, bound), (idx, slice(None))) == sr.Known((2, bound))
    # Mask mismatch before the array still refuses as index-mask-shape.
    mask_first = jax32.index((bound, 3), (idx, sr.Mask((2,), 1)))
    assert isinstance(mask_first, sr.Refused) and mask_first.refusal.kind == "index-mask-shape"

    # Exact boundary for searchsorted: 2**31 - 1 passes, 2**31 refuses; named size stays Known.
    assert jax32.searchsorted((bound - 1,), (3,)) == sr.Known((3,))
    refused_ss = jax32.searchsorted((bound,), (3,))
    assert isinstance(refused_ss, sr.Refused)
    assert refused_ss.refusal.kind == "argument-overflow"
    assert refused_ss.refusal.raises == "Exception"
    assert refused_ss.refusal.axis == 0
    refused_ss_sym = jax32.searchsorted(("n",), (3,), facts=sr.Facts().at_least("n", bound))
    assert isinstance(refused_ss_sym, sr.Refused) and refused_ss_sym.refusal.kind == "argument-overflow"
    assert jax32.searchsorted(("n",), (3,)) == sr.Known((3,))

    # 64-bit mode accepts all of these at 2**31.
    assert jax64.index((bound,), idx) == sr.Known((2,))
    assert jax64.index((bound,), sr.IntArray(())) == sr.Known(())
    assert jax64.searchsorted((bound,), (3,)) == sr.Known((3,))
    assert jax64.index((2**32,), bound) == sr.Known(())


def test_a_range_in_a_tuple_key_is_unsupported_and_numpy_bools_are_unsupported() -> None:
    jax = _jax()
    for key in ((range(2),), (0, range(2)), np.array(True), np.True_, (np.False_, 0), ([np.True_, np.False_],)):
        with pytest.raises(sr.UnsupportedArgument):
            jax.index((5, 3), key)
    assert jax.index((3,), ([True, False, True],)) == sr.Known((2,))


def test_pad_widths_with_a_bool_are_unsupported() -> None:
    # A bool is no width the rules support, alone or beside integers (#186).
    jax = _jax()
    for width in (
        True, np.True_, [True], np.array(True), [[True, False]], np.array([True, False]), [True, 2],
        ((True, 1), (0, 2)),
    ):
        with pytest.raises(sr.UnsupportedArgument, match="pad: pad_width must be"):
            jax.pad((2, 3), width)


def test_repeat_counts_of_several_axes_are_unsupported() -> None:
    # Counts are one count or a flat sequence of them: an array of two axes and a nested list are refused (#186).
    jax = _jax()
    for counts in (np.array([[1, 2, 3]]), np.array([[1], [2], [3]]), np.array([[3, -1]]), [[1, 2, 3]]):
        with pytest.raises(sr.UnsupportedArgument, match="repeat: repeats must be"):
            jax.repeat((3,), counts)


def test_the_repeat_guard_reads_the_facts() -> None:
    """With `k >= 1` stated, every count of `[k - 1, 2]` is not negative, and JAX's bug is not met."""
    jax = _jax()
    facts = sr.Facts().at_least("k", 1)
    assert jax.repeat((2,), ["k-1", 2], facts=facts) == sr.repeat((2,), ["k-1", 2], facts=facts)
    assert jax.repeat((2,), ["k-1", 2], facts=facts) == sr.Known((sr.dim("k+1"),))
    assert isinstance(jax.repeat((2,), ["k-1", 2]), sr.Unknown)


def test_the_index_guard_leaves_keys_refused_wherever_the_boolean_goes() -> None:
    """A mask that does not fit, arrays that do not broadcast: refused before the boolean's place matters."""
    jax = _jax()
    assert jax.index((3,), (None, False, sr.Mask((2,), 1))).refusal.kind == "index-mask-shape"  # type: ignore[union-attr]
    unfit = jax.index((3, 4), (None, True, sr.IntArray((2,)), sr.IntArray((3,))))
    assert unfit.refusal.kind == "index-broadcast"  # type: ignore[union-attr]
    assert isinstance(jax.index((2,), (None, False)), sr.Unknown)


def test_positions_on_an_empty_axis_pass_where_the_result_never_holds_an_element() -> None:
    """The last axis is 0 at every `n`, so JAX takes the positions whatever the slice selects."""
    jax = _jax()
    answer = jax.index(("n", 0, 0), (slice(1, None), [0]))
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((sr.dim("n-1"), 1, 0))
    assert jax.index((5, 0, 0), (slice(1, None), [0])) == sr.Known((4, 1, 0))
    # Where the result may hold an element, the positions are likely refused, as before.
    maybe = jax.index(("n", 0, 2), (slice(1, None), [0]))
    assert isinstance(maybe, sr.Unknown) and isinstance(maybe.likely, sr.Refused)


def test_a_signed_reshape_case_below_minus_one_is_a_negative_size() -> None:
    jax = _jax()
    cases = jax.reshape((3, 0), ("n-1", 0, "n-2")).cases  # type: ignore[union-attr]
    assert cases is not None
    written = jax.reshape((3, 0), (-1, 0, -2))
    assert cases.at({"n": 0}).refusal.kind == written.refusal.kind == "reshape-size"  # type: ignore[union-attr]


def test_repeat_of_an_array_with_no_axes_ignores_the_axis() -> None:
    """The one function where JAX takes an axis of an array with no axes."""
    assert _jax().repeat((), 2, 0) == sr.Known((2,))


def test_jax_refuses_the_methods_of_negative() -> None:
    """Issue #165: `jnp.negative.reduce` raises `ValueError`; JAX's other functions of one input are not ufuncs."""
    for name in ("jax32", "jax64"):
        jax = _jax(name)
        answer = jax.ufunc_method_dtype("negative", "float32")
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "ufunc-method", name
        assert isinstance(jax.ufunc_method_dtype("sqrt", "float32"), sr.Unknown)
        assert jax.ufunc_method_dtype("add", "float32") == sr.Known("float32")


def test_jax_can_cast_reads_its_arguments_as_numpy() -> None:
    """Issue #165: JAX refuses a bad rule and a Python number as NumPy does; non-str casting is gated."""
    jax = _jax()
    for bad in (b"safe", 5):
        with pytest.raises(sr.UnsupportedArgument):
            jax.can_cast("int8", "int16", bad)  # type: ignore[arg-type]
    for args, kind in (
        (("int8", "int16", "nope"), "casting-rule"),
        ((1, "int8", "safe"), "cast-python-number"),
        (("int8", 1, "nope"), "cast-python-number"),
        ((True, "int8", "safe"), "cast-python-number"),
    ):
        assert _kind(jax.can_cast(*args)) == kind, args
    # The target is read before the rule, and one that is not covered may not be understood.
    assert isinstance(jax.can_cast("int8", "foo", "nope"), sr.Unknown)
    with pytest.raises(sr.UnsupportedArgument):
        sr.library("torch").can_cast("int8", "int16", b"safe")  # type: ignore[arg-type]


def test_jax_matmul_and_vecdot_refuse_an_operand_with_no_axes_beside_anything() -> None:
    """Issue #165: beside a Python number, a Python bool, or a pair with no loop, but first an int it cannot make."""
    zero = sr.dtypes.ZeroD("int8")
    for name in ("jax32", "jax64"):
        jax = _jax(name)
        for other in (0, 1.5, 1j, True, "int8", sr.dtypes.ZeroD("complex64")):
            for pair in ((zero, other), (other, zero)):
                assert _kind(jax.product_dtype("matmul", *pair)) == "matmul-scalar", (name, pair)
                assert _kind(jax.product_dtype("vecdot", *pair)) == "vecdot-scalar", (name, pair)
        assert _kind(jax.product_dtype("matmul", zero, 2**70)) == "int-overflow"
        assert isinstance(jax.product_dtype("matmul", zero, int), sr.Unknown)
    assert _kind(_jax("jax32").product_dtype("matmul", sr.dtypes.ZeroD("float32"), 2**40)) == "int-overflow"
    assert _kind(_jax("jax64").product_dtype("matmul", sr.dtypes.ZeroD("float32"), 2**40)) == "matmul-scalar"


def _kind(answer: sr.Outcome[Any]) -> str | None:
    return answer.refusal.kind if isinstance(answer, sr.Refused) else None


def test_jax_broadcast_to_and_reshape_negative_target_classes_364() -> None:
    """Issue #364, cases 3 and 4: refusals covering both negative and non-negative readings use Exception."""
    for name in ("jax32", "jax64"):
        jax = _jax(name)
        bcast = jax.broadcast_to(("n+1",), ("n-1",))
        assert isinstance(bcast, sr.Refused) and bcast.refusal.raises == "Exception", (name, bcast)
        bcast_pos = jax.broadcast_to(("n+1",), ("n-1",), facts=sr.Facts().at_least("n", 1))
        assert isinstance(bcast_pos, sr.Refused)
        assert bcast_pos.refusal.kind == "broadcast-to" and bcast_pos.refusal.raises == "ValueError"
        reshaped = jax.reshape((3,), ("1-n", -1, 0), facts=sr.Facts().at_least("n", 2))
        assert isinstance(reshaped, sr.Refused) and reshaped.refusal.raises == "Exception", (name, reshaped)
        assert jax.reshape((3,), (-2, -1, 0)).refusal.raises == "Exception"  # type: ignore[union-attr]


@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_jax_slice_step_overflow(name: str) -> None:
    """Signed int64 slice-step overflow and step -2**63 are Unknown under JAX in both modes."""
    intp = 2**63
    jax = _jax(name)
    # Step -2**63 fails eagerly with TypeError even on (0,) and (1,) while eval_shape succeeds.
    for shape in ((0,), (1,), (2,), (5,), ("n",)):
        assert isinstance(jax.index(shape, slice(None, None, -intp)), sr.Unknown), (name, shape)
        assert isinstance(jax.index(shape, (slice(None, None, -intp),)), sr.Unknown), (name, shape)
    # np.int64(-2**63) also triggers the guard.
    assert isinstance(jax.index((1,), slice(None, None, np.int64(-intp))), sr.Unknown)
    # Positive step exact boundary: (stop - start) + step - 1 >= 2**63.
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
        assert isinstance(jax.index(shape, key), sr.Unknown), (name, shape, key)
    # Safe boundaries and normal symbolic steps stay Known.
    assert jax.index((0,), slice(None, None, intp - 1)) == sr.Known((0,))
    assert jax.index((1,), slice(None, None, intp - 1)) == sr.Known((1,))
    assert jax.index((5,), slice(4, 5, intp - 1)) == sr.Known((1,))
    assert jax.index((5,), slice(3, 5, intp - 2)) == sr.Known((1,))
    assert jax.index((5,), slice(2, 5, intp - 3)) == sr.Known((1,))
    assert jax.index((1, "*B"), (slice(None, None, intp - 1),)) == sr.Known((1, sr.Run("B")))
    assert jax.index(("n",), slice(None, None, 2)) == sr.Known((sr.dim("(n + 1)//2"),))
    for fact_n, step, should_guard in ((1, intp - 1, False), (2, intp - 2, False), (3, intp - 2, True)):
        ans = jax.index(("n",), slice(None, None, step), facts=sr.Facts().at_most("n", fact_n))
        if should_guard:
            assert isinstance(ans, sr.Unknown) and "overflow" in ans.reason, (name, fact_n, step, ans)
        else:
            assert isinstance(ans, sr.Known), (name, fact_n, step, ans)
    # Boolean scalar beside None guard still fires.
    assert isinstance(jax.index((2,), (None, False)), sr.Unknown)


def test_jax32_negative_int_beside_advanced_index_is_unknown() -> None:
    """JAX adds axis size to a negative Python int beside an index array or mask before int conversion."""
    jax32 = sr.library("jax")
    jax64 = sr.library("jax", x64=True)
    bound = 2**31
    idx = sr.IntArray((1,))

    class MyMask(sr.Mask):
        pass

    # Values in [-bound - axis_size, -bound - 1] succeed in JAX when beside an index array, mask, bool, or list.
    for shape, key in (
        ((1, 2), (idx, -bound - 1)),
        ((1, 2), (idx, -bound - 2)),
        ((2, 1), (-bound - 1, idx)),
        ((2, 2), (sr.Mask((2,)), -bound - 1)),
        ((2, 2), (MyMask((2,)), -bound - 1)),
        ((2,), (sr.Mask(()), -bound - 1)),
        ((2,), (MyMask(()), -bound - 1)),
        ((2,), (True, -bound - 1)),
        ((2,), (False, -bound - 1)),
        ((2,), (None, False, -bound - 1)),
        ((0,), (None, False, -bound - 1)),
        ((0, 0), (None, False, -bound - 1)),
        ((2, 2), ([0], -bound - 1)),
        ((2, 2), ([True, False], -bound - 1)),
        ((2, 2, 2), (idx, None, -bound - 1)),
        ((2, 2, 2), (..., -bound - 1, idx)),
        ((2, 2, 2), (idx, -bound - 1, -bound - 2)),
        ((1, "n"), (idx, -bound - 1)),
        ((1, "n"), (idx, -bound - 3)),
        (("*B", 2), (idx, -bound - 1)),
        ((0, "*B", 2), (idx, ..., -bound - 1)),
    ):
        ans = jax32.index(shape, key)
        assert isinstance(ans, sr.Unknown) and "negative int" in ans.reason, (shape, key, ans)

    # Facts proving the axis is long enough stay Unknown; proving it too short stays Refused.
    assert isinstance(jax32.index((1, "n"), (idx, -bound - 1), facts=sr.Facts().at_least("n", 1)), sr.Unknown)
    assert isinstance(jax32.index((1, "n"), (idx, -bound - 3), facts=sr.Facts().at_least("n", 3)), sr.Unknown)
    for shape, key, facts in (
        ((1, 2), (idx, -bound - 3), None),
        ((1, 0), (idx, -bound - 1), None),
        ((2, 1), (idx, -bound - 2), None),
        ((0,), (sr.Mask(()), -bound - 1), None),
        ((0,), (None, False, -bound - 2), None),
        ((1, 2), (sr.IntArray(()), -bound - 1), None),
        ((1, 2), (slice(None), -bound - 1), None),
        ((1, 2), (idx, bound), None),
        ((1, 2), (idx, [-bound - 1]), None),
        ((1, 2, 2), (idx, -bound - 1, -bound - 3), None),
        ((1, 2, 2), (idx, -bound - 1, bound), None),
        ((1, 2, 2), (idx, -bound - 1, [-bound - 1]), None),
        ((1, "n"), (idx, -bound - 1), sr.Facts().at_most("n", 0)),
        ((1, "n"), (idx, -bound - 3), sr.Facts().at_most("n", 2)),
        ((2, "*B", 0), (idx, ..., -bound - 1), None),
        ((2, 2), (idx, -bound - 1, ..., ...), None),
        ((2, 2), (idx, -bound - 1, 0), None),
    ):
        ans = jax32.index(shape, key, facts=facts)
        assert isinstance(ans, sr.Refused) and ans.refusal.kind == "argument-overflow", (shape, key, facts, ans)

    # In 64-bit mode, -2**31 - 1 fits int64 and stays Known.
    assert jax64.index((1, 2), (idx, -bound - 1)) == sr.Known((1,))
    assert jax64.index((1, 2), (idx, -bound - 3)) == sr.Known((1,))


def test_jax_repeat_sequence_counts_outside_default_int() -> None:
    """JAX converts a sequence of repeat counts via `jnp.asarray(repeats, dtype=int)`."""
    jax32 = sr.library("jax")
    jax64 = sr.library("jax", x64=True)
    bound32 = 2**31
    bound64 = 2**63

    # Sequence counts outside [-2**31, 2**31 - 1] overflow in jax32 before shape/axis checks.
    for shape, counts, axis in (
        ((0,), [bound32], None),
        ((0,), (bound32,), None),
        ((0,), [2**63 - 1], None),
        ((0,), [-bound32 - 1], None),
        ((0,), [np.int64(bound32)], None),
        ((2,), [1, bound32], 0),
        ((2,), [bound32], None),
        ((2,), [bound32], 5),
    ):
        ans = jax32.repeat(shape, counts, axis=axis)
        assert isinstance(ans, sr.Refused), (shape, counts, axis, ans)
        assert ans.refusal.kind == "argument-overflow" and ans.refusal.raises == "Exception", (shape, counts, ans)

    # Direct rule call (before Dialect relabelling) names OverflowError.
    token = sr._context.LIBRARY.set(JAX32)
    try:
        raw = sr.repeat((0,), [bound32])
        assert isinstance(raw, sr.Refused)
        assert raw.refusal.kind == "argument-overflow" and raw.refusal.raises == "OverflowError"
    finally:
        sr._context.LIBRARY.reset(token)

    # Exact boundaries, scalar repeat, and jax64 accept values in range.
    assert jax32.repeat((0,), [bound32 - 1]) == sr.Known((0,))
    assert jax32.repeat((0,), [-bound32]) == sr.Known((0,))
    assert jax32.repeat((0,), bound32) == sr.Known((0,))
    assert jax32.repeat((0,), 2**63 - 1) == sr.Known((0,))
    assert jax64.repeat((0,), [bound32]) == sr.Known((0,))
    assert jax64.repeat((0,), [bound64 - 1]) == sr.Known((0,))

    # Facts-pinned formulas outside the default integer range are also refused.
    k = sr.sym("k")
    for facts, counts in (
        (sr.Facts().equal("k", bound32), [k]),
        (sr.Facts().at_least("k", bound32), [k]),
        (sr.Facts().equal("k", bound32 - 1), [sr.dim("k + 1")]),
        (sr.Facts().at_most("k", 0), [sr.dims.sub(k, bound32 + 1)]),
    ):
        ans = jax32.repeat((0,), counts, facts=facts)
        assert isinstance(ans, sr.Refused) and ans.refusal.kind == "argument-overflow", (facts, counts, ans)
    assert jax32.repeat((0,), [k]) == sr.Known((0,))
    assert jax32.repeat((0,), [k], facts=sr.Facts().equal("k", bound32 - 1)) == sr.Known((0,))
    ref64 = jax64.repeat((0,), [k], facts=sr.Facts().at_least("k", bound64))
    assert isinstance(ref64, sr.Refused) and ref64.refusal.kind == "argument-overflow"


@pytest.mark.parametrize("x64", [False, True])
def test_jax_tile_intp_neg_is_unknown(x64: bool) -> None:
    """Repetition `-2**63` triggers an internal AssertionError in JAX's tile instead of MLIRError."""
    jax = sr.library("jax", x64=x64)
    assert "tile" in jax.bugs
    neg_intp = -(2**63)
    reason = f"jax hits an internal AssertionError in tile for repetition {neg_intp} instead of MLIRError"
    for shape, reps in (
        ((), neg_intp),
        ((2,), (neg_intp,)),
        ((0,), neg_intp),
        ((), np.int64(neg_intp)),
        ((2,), (0, neg_intp)),
        ((2,), (neg_intp, -1)),
    ):
        assert jax.tile(shape, reps) == sr.Unknown(reason), (x64, shape, reps)

    for shape, reps in (
        ((), neg_intp + 1),
        ((2,), (neg_intp + 1,)),
        ((), -1),
        ((2,), (-1,)),
    ):
        ans = jax.tile(shape, reps)
        assert isinstance(ans, sr.Refused), (x64, shape, reps, ans)
        assert (ans.refusal.kind, ans.refusal.raises) == ("negative-size", "MLIRError"), (x64, shape, reps, ans)

    sym_rep = sr.dims.sub(sr.sym("n"), 2**63)
    assert jax.tile((), sym_rep, facts=sr.Facts().equal("n", 0)) == sr.Unknown(reason)
    plus_one = jax.tile((), sym_rep, facts=sr.Facts().equal("n", 1))
    assert isinstance(plus_one, sr.Refused) and (plus_one.refusal.kind, plus_one.refusal.raises) == (
        "negative-size",
        "MLIRError",
    )
    unbounded = jax.tile((), sym_rep)
    assert isinstance(unbounded, sr.Unknown) and unbounded != sr.Unknown(reason)

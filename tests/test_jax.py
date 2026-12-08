"""JAX's profile: its decisions, against what JAX answered when it was measured.

The profile is checked against JAX itself, call by call on the comparison's
grid, by `tools/check_profile.py` in the `libraries` job of CI. This file
needs no JAX: it holds the profile to the named calls of
`tools/comparison.json`, the witnesses of each decision, and to NumPy's
profile everywhere JAX was not measured to differ.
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

import pytest

import shaperules as sr
from shaperules import _dialect
from shaperules._libraries import NUMPY, generated, raises
from shaperules._libraries.jax import JAX32, JAX64, QUANTILE_FAMILY
from shaperules._libraries.records import (
    CheckOrder,
    Decision,
    Empty,
    IntRole,
    PadNegative,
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
        "int_needs", "int_beside_arrays", "empty_axis_positions", "list_key",
    }
    assert [JAX32.indexing.int_needs(p) for p in (-4, -1, 0, 5)] == [1, 1, 1, 1]
    assert JAX32.indexing.int_beside_arrays is IntRole.POSITION
    assert JAX32.indexing.list_key is not None and JAX32.indexing.list_key.raises == "TypeError"
    assert JAX32.axes.zero_d is ZeroDAxis.REFUSE and JAX32.axes.check_order is CheckOrder.AXIS_FIRST
    assert differing(NUMPY.axes, JAX32.axes) == {"zero_d", "check_order"}
    assert NUMPY.joins == JAX32.joins
    assert differing(NUMPY.products, JAX32.products) == {"repeated_axis_out_of_range", "axes_python_ints"}
    assert differing(NUMPY.functions, JAX32.functions) == {
        "repeat_scalar_axis", "repeat_negative_refused", "tile_negative_refused", "pad_negative", "pad_single_widths",
    }
    assert JAX32.functions.repeat_scalar_axis is ScalarRepeat.IGNORED
    assert JAX32.functions.pad_negative is PadNegative.ON_AXES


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
]


@pytest.mark.parametrize(("shape", "key", "measured"), MEASURED_KEYS, ids=str)
@pytest.mark.parametrize("name", ["jax32", "jax64"])
def test_integers_and_index_arrays_answer_as_jax_did(
    name: str, shape: tuple[int, ...], key: tuple[Any, ...], measured: str
) -> None:
    """Under JAX an integer beside index arrays is a position, and alone an array of no axes is an integer."""
    asked = _dialect.Dialect(PROFILES[name], _dialect.RULES, _dialect.JAX_BUGS).index(shape, key)
    if measured.startswith("("):
        assert asked == sr.Known(ast.literal_eval(measured)), asked
    else:
        assert isinstance(asked, sr.Refused), asked
        assert _derives(measured, asked.refusal.raises), asked

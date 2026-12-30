"""Ufuncs outside NumPy: tables built from a live ufunc, registered by name."""
from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
import pytest

import shaperules as sr
from shaperules import Known, Refused, Unknown, _tables, dtypes


@pytest.fixture(autouse=True)
def clean_registry() -> Iterator[None]:
    yield
    for name in list(dtypes._REGISTERED):
        dtypes.unregister_ufunc(name)


def test_a_built_table_is_the_shipped_one() -> None:
    for name in ("add", "sqrt", "frexp", "divmod", "ldexp", "logical_and"):
        ufunc = getattr(np, name)
        table = dtypes.ufunc_table(ufunc)
        shipped = _tables.UNARY.get(name) or _tables.BINARY[name]
        assert (table.nin, table.nout) == (ufunc.nin, ufunc.nout)
        assert (table.nout, table.cells) == shipped, name
        assert table.methods == _tables.UFUNC_METHODS.get(name, ""), name


@pytest.mark.parametrize("name", ["hypot", "ldexp", "logaddexp", "bitwise_and", "heaviside"])
def test_a_registered_table_is_resolve_dtypes(name: str) -> None:
    ufunc = getattr(np, name)
    dtypes.register_ufunc(f"test.{name}", dtypes.ufunc_table(ufunc))
    for a, b in itertools.product(sr.DTYPES, repeat=2):
        answer = sr.ufunc_dtype(f"test.{name}", a, b)
        try:
            resolved = ufunc.resolve_dtypes((np.dtype(a), np.dtype(b), None))
        except TypeError:
            assert isinstance(answer, Refused) and answer.refusal.raises == "TypeError", (a, b)
            continue
        assert answer == Known(resolved[-1].name), (a, b)
        assert sr.ufunc_dtype(f"test.{name}", a, b) == answer
    assert dtypes.ufunc_arity(f"test.{name}") == (2, 1)
    assert f"test.{name}" in dtypes.ufunc_names()
    registered, own = dtypes.ufunc_method_dtype(f"test.{name}", "int8"), dtypes.ufunc_method_dtype(name, "int8")
    if isinstance(own, Unknown):
        # The reason names the ufunc as asked.
        assert isinstance(registered, Unknown) and registered.reason == own.reason.replace(name, f"test.{name}", 1)
    else:
        assert registered == own


def test_a_ufunc_of_three_inputs() -> None:
    clip = getattr(getattr(np, "_core", None), "umath", None)
    clip = getattr(clip, "clip", None)
    if clip is None or getattr(clip, "nin", 0) != 3:
        pytest.skip("this NumPy has no three-input ufunc to try")
    dtypes.register_ufunc("test.clip", dtypes.ufunc_table(clip))
    assert dtypes.ufunc_arity("test.clip") == (3, 1)
    assert sr.ufunc_dtype("test.clip", "int8", "int16", "float32") == Known(
        clip(np.ones(1, "int8"), np.ones(1, "int16"), np.ones(1, "float32")).dtype.name
    )
    # NumPy refuses `reduce` of a ufunc that is not of two inputs, whatever the array (#165).
    method = dtypes.ufunc_method_dtype("test.clip", "int8")
    assert isinstance(method, Refused) and method.refusal.kind == "ufunc-method"
    with pytest.raises(ValueError, match=method.refusal.message.split(": ", 1)[1]):
        clip.reduce(np.ones(2, "int8"))


def test_what_register_refuses() -> None:
    table = dtypes.ufunc_table(np.add)
    with pytest.raises(ValueError, match="dotted"):
        dtypes.register_ufunc("add", table)
    dtypes.register_ufunc("test.add", table)
    with pytest.raises(ValueError, match="already"):
        dtypes.register_ufunc("test.add", table)
    with pytest.raises(ValueError, match="does not fit"):
        dtypes.register_ufunc("test.broken", dtypes.UfuncTable(2, 1, "q"))
    with pytest.raises(ValueError, match="other inputs"):
        dtypes.register_ufunc("test.old", dtypes.UfuncTable(1, 1, "q", inputs=("int64",)))
    with pytest.raises(ValueError, match="generalized"):
        dtypes.ufunc_table(np.matmul)
    with pytest.raises(TypeError):
        dtypes.ufunc_table(np.sum)
    with pytest.raises(KeyError):
        dtypes.unregister_ufunc("test.nothing")


def test_replacing_a_table_changes_the_answer() -> None:
    dtypes.register_ufunc("test.f", dtypes.ufunc_table(np.add))
    assert sr.ufunc_dtype("test.f", "int8", "int8") == Known("int8")
    dtypes.register_ufunc("test.f", dtypes.ufunc_table(np.true_divide), replace=True)
    assert sr.ufunc_dtype("test.f", "int8", "int8") == Known("float64")
    dtypes.unregister_ufunc("test.f")
    assert isinstance(sr.ufunc_dtype("test.f", "int8", "int8"), Unknown)


def test_a_table_survives_its_repr() -> None:
    table = dtypes.ufunc_table(np.sqrt)
    assert eval(repr(table), {"UfuncTable": dtypes.UfuncTable}) == table


def test_scipy_special() -> None:
    special = pytest.importorskip("scipy.special")
    for name in ("erf", "xlogy", "expit", "gammaln"):
        ufunc = getattr(special, name)
        dtypes.register_ufunc(f"scipy.special.{name}", dtypes.ufunc_table(ufunc))
        for args in itertools.product(sr.DTYPES, repeat=ufunc.nin):
            answer = sr.ufunc_dtype(f"scipy.special.{name}", *args)
            try:
                expected = np.asarray(ufunc(*(np.ones(1, dtype=a) for a in args))).dtype.name
            except TypeError:
                assert isinstance(answer, Refused), (name, args)
                continue
            if expected in sr.DTYPES:
                assert answer == Known(expected), (name, args)


def test_an_object_only_ufunc_is_refused() -> None:
    """`np.frompyfunc` has object loops alone, whose result type depends on the values."""
    import math

    floor = np.frompyfunc(math.floor, 1, 1)
    with pytest.raises(ValueError, match="object loops"):
        dtypes.ufunc_table(floor)
    # A ufunc of NumPy's own still answers for Python numbers alone.
    dtypes.register_ufunc("test.sqrt", dtypes.ufunc_table(np.sqrt))
    assert dtypes.ufunc_dtype("test.sqrt", 2.0) == Known("float64")


def test_the_methods_of_a_registered_ufunc_not_of_two_inputs_and_one_output_are_refused() -> None:
    """Issue #165: `sqrt.reduce` raises `ValueError`; `divmod.reduce` raises `ValueError` (<2.6) or `TypeError`."""
    dtypes.register_ufunc("test.sqrt", dtypes.ufunc_table(np.sqrt))
    dtypes.register_ufunc("test.divmod", dtypes.ufunc_table(np.divmod))
    sqrt_answer = dtypes.ufunc_method_dtype("test.sqrt", "float64")
    assert isinstance(sqrt_answer, Refused) and sqrt_answer.refusal.kind == "ufunc-method"
    assert sqrt_answer.refusal.raises == "ValueError"
    with pytest.raises(ValueError, match=sqrt_answer.refusal.message.split(": ", 1)[1]):
        np.sqrt.reduce(np.ones(2))
    divmod_answer = dtypes.ufunc_method_dtype("test.divmod", "float64")
    assert isinstance(divmod_answer, Refused) and divmod_answer.refusal.kind == "ufunc-method"
    assert divmod_answer.refusal.raises == "Exception"
    if np.lib.NumpyVersion(np.__version__) >= "2.6.0":
        with pytest.raises(TypeError):
            np.divmod.reduce(np.ones(2))
    else:
        with pytest.raises(ValueError, match=divmod_answer.refusal.message.split(": ", 1)[1]):
            np.divmod.reduce(np.ones(2))
    # A table of two inputs and one output built without its methods says nothing of them.
    bare = dtypes.UfuncTable(2, 1, dtypes.ufunc_table(np.add).cells)
    dtypes.register_ufunc("test.bare", bare)
    assert isinstance(dtypes.ufunc_method_dtype("test.bare", "int8"), Unknown)


def test_register_ufunc_refuses_arguments_of_the_wrong_kind() -> None:
    table = dtypes.ufunc_table(np.hypot)
    with pytest.raises(TypeError, match="name is text"):
        dtypes.register_ufunc(3, table)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="UfuncTable"):
        dtypes.register_ufunc("a.c", "table")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1 to 4 inputs"):
        dtypes.register_ufunc("test.wide", dtypes.UfuncTable(5, 1, ""))
    with pytest.raises(ValueError, match="1 to 4 inputs"):
        dtypes.register_ufunc("test.huge", dtypes.UfuncTable(1000, 1, ""))
    fake = type("FakeUfunc", (), {"nin": 5, "nout": 1, "signature": None, "reduce": None, "__name__": "wide"})()
    with pytest.raises(ValueError, match="1 to 4"):
        dtypes.ufunc_table(fake)
    assert dtypes._REGISTERED == {}

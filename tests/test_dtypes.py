"""Element types, held against NumPy for every combination covered."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

import shaperules as sr
from shaperules import Known, Refused, Unknown, dtypes

WEAK = {int: 1, float: 1.0, complex: 1j, bool: True}
OPERANDS = list(sr.DTYPES) + list(WEAK)


def as_numpy(operand: object) -> object:
    return WEAK[operand] if operand in WEAK else np.dtype(operand)  # type: ignore[index, call-overload]


@pytest.mark.parametrize("count", [1, 2, 3])
def test_result_type_is_numpys(count: int) -> None:
    for operands in itertools.product(OPERANDS, repeat=count):
        if count == 3 and len({str(o) for o in operands}) < 3:
            continue
        expected = np.result_type(*[as_numpy(o) for o in operands]).name
        assert sr.result_type(*operands) == Known(expected), operands


def test_result_type_of_four_arrays_is_numpys() -> None:
    for operands in itertools.product(sr.DTYPES, repeat=4):
        expected = np.result_type(*[np.dtype(o) for o in operands]).name
        assert dtypes.promote_all(operands) == expected, operands


def test_promotion_is_not_a_pairwise_fold() -> None:
    assert sr.result_type("int8", "uint8", "float16") == Known("float16")
    assert dtypes.promote(dtypes.promote("int8", "uint8"), "float16") == "float32"  # type: ignore[arg-type]
    for a, b in itertools.product(sr.DTYPES, repeat=2):
        assert dtypes.promote_all([a, b]) == dtypes.promote(a, b)
    assert dtypes.promote_all([]) is None
    assert dtypes.promote_all(["int8", "str"]) is None


def test_promote_is_symmetric_and_closed() -> None:
    for a, b in itertools.product(sr.DTYPES, repeat=2):
        assert dtypes.promote(a, b) == dtypes.promote(b, a)
        assert dtypes.promote(a, b) in sr.DTYPES
    assert dtypes.promote("int64", "uint64") == "float64"
    assert dtypes.promote("float32", "longdouble") is None


def test_can_cast_is_numpys_safe_casting() -> None:
    for a, b in itertools.product(sr.DTYPES, repeat=2):
        assert sr.can_cast(a, b) == Known(bool(np.can_cast(np.dtype(a), np.dtype(b), "safe"))), (a, b)


def test_what_counts_as_an_element_type() -> None:
    assert sr.result_type(np.float32, np.dtype("int8")) == Known("float32")
    assert sr.result_type("numpy.float32") == Known("float32")
    assert sr.result_type(np.bool_) == Known("bool")
    assert sr.result_type(np.intp) == Known(np.dtype(np.intp).name)
    assert isinstance(sr.result_type("float32", "datetime64"), Unknown)
    assert isinstance(sr.result_type(np.longdouble), Unknown)
    assert isinstance(sr.result_type(object), Unknown)
    assert isinstance(sr.can_cast(int, "int8"), Unknown)
    with pytest.raises(ValueError):
        sr.result_type()


def test_ufunc_dtypes_reads_the_table_numpy_gives() -> None:
    assert sr.ufunc_dtype("add", "int8", "uint8") == Known("int16")
    assert sr.ufunc_dtype("true_divide", "int32", "int32") == Known("float64")
    assert sr.ufunc_dtype("sqrt", "int8") == Known("float16")
    assert sr.ufunc_dtype("less", "float32", int) == Known("bool")
    assert sr.ufunc_dtype("multiply", "float32", float) == Known("float32")
    assert sr.ufunc_dtype("absolute", "complex64") == Known("float32")
    assert sr.ufunc_dtypes("divmod", "int8", "int16") == Known(("int16", "int16"))
    assert sr.ufunc_dtypes("frexp", "float32") == Known(("float32", "int32"))
    refused = sr.ufunc_dtype("subtract", "bool", "bool")
    assert isinstance(refused, Refused) and refused.refusal.raises == "TypeError"
    assert isinstance(sr.ufunc_dtype("floor", "complex64"), Refused)
    assert isinstance(sr.ufunc_dtype("no_such_ufunc", "int8"), Unknown)
    assert isinstance(sr.ufunc_dtype("add", "int8", "datetime64"), Unknown)
    with pytest.raises(ValueError):
        sr.ufunc_dtype("add", "int8")


def test_every_ufunc_answer_is_numpys() -> None:
    """Through the public function, not the table: one call per cell."""
    weak = {int: 1, float: 1.0, complex: 1j}
    operands = list(sr.DTYPES) + list(weak)

    def real(name: str, args: tuple[object, ...]) -> object:
        values = [weak[a] if a in weak else np.ones(1, dtype=a) for a in args]  # type: ignore[index, call-overload]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = getattr(np, name)(*values)
        except TypeError:
            return TypeError
        outputs = result if isinstance(result, tuple) else (result,)
        return tuple(np.asarray(out).dtype.name for out in outputs)

    checked = 0
    for name in dtypes.ufunc_names():
        function = getattr(np, name, None)
        if function is None:
            continue
        for args in itertools.product(operands, repeat=function.nin):
            answer = sr.ufunc_dtypes(name, *args)
            expected = real(name, args)
            if expected is TypeError:
                assert isinstance(answer, Refused), (name, args)
            else:
                assert answer == Known(expected), (name, args)
            checked += 1
    assert checked > 10_000


def test_every_ufunc_method_answer_is_numpys() -> None:
    checked = 0
    for name in dtypes.ufunc_names():
        arity = dtypes.ufunc_arity(name)
        if arity != (2, 1):
            assert isinstance(dtypes.ufunc_method_dtype(name, "int8"), Unknown), name
            continue
        ufunc = getattr(np, name)
        for dtype in sr.DTYPES:
            answer = dtypes.ufunc_method_dtype(name, dtype)
            array = np.ones((2, 3), dtype=dtype)
            results = set()
            for method, arguments in (("reduce", ()), ("accumulate", ()), ("reduceat", ([0, 1],))):
                try:
                    results.add(getattr(ufunc, method)(array, *arguments, axis=1).dtype.name)
                except TypeError:
                    results.add("TypeError")
            if isinstance(answer, Unknown):
                # The three methods do not agree (`ldexp` of a bool array),
                # or the result is a type that is not covered.
                assert len(results) > 1 or not results <= set(sr.DTYPES), (name, dtype, results)
                continue
            expected = Known(results.pop()) if results != {"TypeError"} else None
            assert len(results) <= 1, (name, dtype, results)
            assert (isinstance(answer, Refused) and expected is None) or answer == expected, (name, dtype)
            checked += 1
    assert checked > 400
    assert isinstance(dtypes.ufunc_method_dtype("add", int), Unknown)


def test_every_reduction_answer_is_numpys() -> None:
    for name in dtypes.reduction_names():
        for dtype in sr.DTYPES:
            answer = sr.reduce_dtype(name, dtype)
            try:
                expected = np.asarray(getattr(np, name)(np.ones(2, dtype=dtype))).dtype.name
            except TypeError:
                assert isinstance(answer, Refused), (name, dtype)
                continue
            assert answer == Known(expected), (name, dtype)
    assert isinstance(sr.reduce_dtype("no_such", "int8"), Unknown)
    assert isinstance(sr.reduce_dtype("sum", int), Unknown)


def test_every_product_answer_is_numpys() -> None:
    weak = {int: 1, float: 1.0, complex: 1j}
    operands = list(sr.DTYPES) + list(weak)
    shapes = {"vecdot": (2,)}
    checked = 0
    for name in dtypes.product_names():
        function = getattr(np, name)
        for a, b in itertools.product(operands, repeat=2):
            values = [
                weak[x] if x in weak else np.ones(shapes.get(name, (2, 2)), dtype=x)  # type: ignore[index, call-overload]
                for x in (a, b)
            ]
            answer = sr.product_dtype(name, a, b)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = function(*values, 0) if name == "tensordot" else function(*values)
            except (TypeError, ValueError) as error:
                assert isinstance(answer, Refused), (name, a, b)
                assert answer.refusal.raises == type(error).__name__, (name, a, b)
                continue
            assert answer == Known(np.asarray(result).dtype.name), (name, a, b)
            checked += 1
    assert checked > 1500
    assert isinstance(sr.product_dtype("einsum", "int8", "int8"), Unknown)
    assert isinstance(sr.product_dtype("dot", "int8", "datetime64"), Unknown)
    assert isinstance(sr.ufunc_dtype("matmul", "int8", "int8"), Unknown)


def test_clip_and_where_promote_as_result_type() -> None:
    """The element types the guide gives for `clip` and `where`, against NumPy."""
    weak = {int: 1, float: 1.0, complex: 1j}
    bounds: list[object] = [None, *sr.DTYPES, *weak]

    def value(x: object) -> object:
        return weak[x] if x in weak else np.ones(2, dtype=x)  # type: ignore[index, call-overload]

    for a, low, high in itertools.product(sr.DTYPES, bounds, bounds):
        given = [x for x in (low, high) if x is not None]
        expected = sr.result_type(a, *given)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                real = np.clip(value(a), *(None if x is None else value(x) for x in (low, high))).dtype.name
            except (TypeError, ValueError):
                continue
        assert expected == Known(real), (a, low, high)
    for x, y in itertools.product(OPERANDS, repeat=2):
        real = np.where(np.ones(2, bool), value(x) if x is not bool else True, value(y) if y is not bool else True)
        assert sr.result_type(x, y) == Known(np.asarray(real).dtype.name), (x, y)
    assert np.searchsorted(np.ones(3), np.ones(2)).dtype.name == "int64"

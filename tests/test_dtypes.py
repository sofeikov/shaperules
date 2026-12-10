"""Element types, held against NumPy for every combination covered."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

import shaperules as sr
from shaperules import Known, Refused, Unknown, _tables, dtypes

WEAK = {int: 1, float: 1.0, complex: 1j, bool: True}
OPERANDS = list(sr.DTYPES) + list(WEAK)


def as_numpy(operand: object) -> object:
    if type(operand) in (int, float, complex, bool):
        return operand
    return WEAK[operand] if operand in WEAK else np.dtype(operand)  # type: ignore[index, call-overload]


def proof(answer: sr.Outcome[object]) -> sr.Outcome[object] | None:
    """What an answer claims: itself, or for the type `int`, what it is likely to be."""
    return answer.likely if isinstance(answer, Unknown) else answer


@pytest.mark.parametrize("count", [1, 2, 3])
def test_result_type_is_numpys(count: int) -> None:
    for operands in itertools.product(OPERANDS, repeat=count):
        if count == 3 and len({str(o) for o in operands}) < 3:
            continue
        expected = np.result_type(*[as_numpy(o) for o in operands]).name
        answer = sr.result_type(*operands)
        # A Python int alone is int64 only while it fits.
        assert isinstance(answer, Unknown) == (operands == (int,)), operands
        assert proof(answer) == Known(expected), operands


def test_result_type_of_four_arrays_is_numpys() -> None:
    for operands in itertools.product(sr.DTYPES, repeat=4):
        expected = np.result_type(*[np.dtype(o) for o in operands]).name
        assert dtypes.promote_all(operands) == expected, operands


def test_promotion_is_numpys_on_every_set_of_types() -> None:
    # The kind-ordered fold `promote_all` equals `np.result_type` on each of the 16,383 sets of the fourteen types.
    count = 0
    for size in range(1, len(sr.DTYPES) + 1):
        for operands in itertools.combinations(sr.DTYPES, size):
            expected = np.result_type(*[np.dtype(o) for o in operands]).name
            assert dtypes.promote_all(operands) == expected, operands
            assert dtypes.promote_all(reversed(operands)) == expected, operands
            count += 1
    assert count == 2 ** len(sr.DTYPES) - 1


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


@pytest.mark.parametrize("casting", dtypes.CASTINGS)
def test_can_cast_is_numpys_under_every_casting_rule(casting: dtypes.Casting) -> None:
    for a, b in itertools.product(sr.DTYPES, repeat=2):
        expected = bool(np.can_cast(np.dtype(a), np.dtype(b), casting))
        assert sr.can_cast(a, b, casting) == Known(expected), (a, b, casting)


def test_can_cast_under_same_kind() -> None:
    # The calls of issue #96: the rule of a ufunc's `out=` and of the in-place operators.
    assert sr.can_cast("int64", "int8", "same_kind") == Known(True)
    assert sr.can_cast("float64", "int64", "same_kind") == Known(False)
    assert sr.can_cast("float64", "int64", "unsafe") == Known(True)
    assert sr.can_cast("int8", "int8", "no") == Known(True)
    assert sr.can_cast("int8", "int16", "equiv") == Known(False)
    assert isinstance(sr.can_cast(int, "int8", "same_kind"), Unknown)


@pytest.mark.parametrize(("source", "target", "casting"), [
    ("int8", "int16", "nope"),
    ("int8", "int16", None),
    (1, "int16", "nope"),
    (1, "int16", "safe"),
    (1.5, "float64", "safe"),
    (1j, "complex128", "unsafe"),
    (True, "bool", "safe"),
    (2**70, "int64", "safe"),
    ("int16", 1, "safe"),
    ("int16", True, "safe"),
])
def test_can_cast_refuses_what_numpy_refuses(source: object, target: object, casting: object) -> None:
    # Issue #128: NumPy 2 takes no Python number in `can_cast`, and only its five casting rules.
    with pytest.raises(Exception) as raised:
        np.can_cast(source, target, casting)  # type: ignore[arg-type, call-overload]
    answer = sr.can_cast(source, target, casting)  # type: ignore[arg-type]
    assert isinstance(answer, Refused), answer
    assert answer.refusal.raises == type(raised.value).__name__
    assert answer.refusal.kind == ("casting-rule" if casting not in dtypes.CASTINGS else "cast-python-number")


def test_can_cast_of_another_byte_order_is_unknown() -> None:
    # Issue #128: byte order is not covered, and `np.can_cast(<i4, >i4, "no")` is False.
    swapped = np.dtype("int32").newbyteorder()
    assert dtypes.canonical(swapped) is None
    assert isinstance(sr.can_cast(np.dtype("int32"), swapped, "no"), Unknown)
    assert isinstance(sr.result_type(swapped), Unknown)
    assert dtypes.canonical(np.dtype("=i4")) == "int32"
    assert dtypes.canonical(np.dtype("|b1")) == "bool"


def test_a_numpy_scalar_type_reads_as_its_dtype() -> None:
    # Issue #128: `np.longlong` is not `np.int64` on every platform, but its dtype is `int64`.
    for scalar in (np.longlong, np.ulonglong, np.intc, np.uintc, np.short, np.byte, np.single, np.double):
        name = np.dtype(scalar).name
        assert dtypes.canonical(scalar) == name, scalar
        assert sr.result_type(scalar) == Known(name), scalar
        assert sr.library("jax").dtypes.canonical(scalar) == sr.library("jax").dtypes.canonical(name)


def test_what_counts_as_an_element_type() -> None:
    assert sr.result_type(np.float32, np.dtype("int8")) == Known("float32")
    assert sr.result_type("numpy.float32") == Known("float32")
    assert sr.result_type(np.bool_) == Known("bool")
    assert sr.result_type(np.intp) == Known(np.dtype(np.intp).name)
    assert isinstance(sr.result_type("float32", "datetime64"), Unknown)
    # `longdouble` is `float64` on some platforms and `float128`, not covered, on others.
    longdouble = np.dtype(np.longdouble).name
    if longdouble in sr.DTYPES:
        assert sr.result_type(np.longdouble) == Known(longdouble)
    else:
        assert isinstance(sr.result_type(np.longdouble), Unknown)
    assert isinstance(sr.result_type(object), Unknown)
    assert isinstance(sr.can_cast(int, "int8"), Unknown)
    with pytest.raises(ValueError):
        sr.result_type()


def test_ufunc_dtypes_reads_the_table_numpy_gives() -> None:
    assert sr.ufunc_dtype("add", "int8", "uint8") == Known("int16")
    assert sr.ufunc_dtype("true_divide", "int32", "int32") == Known("float64")
    assert sr.ufunc_dtype("sqrt", "int8") == Known("float16")
    assert sr.ufunc_dtype("less", "float32", 300) == Known("bool")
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
            answer = proof(sr.ufunc_dtypes(name, *args))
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
            # Issue #149: NumPy refuses the methods of any other ufunc, whatever the array.
            ufunc = getattr(np, name)
            for method in ("reduce", "accumulate"):
                with pytest.raises(ValueError, match="only supported for"):
                    getattr(ufunc, method)(np.zeros(3, np.int8))
            for dtype in sr.DTYPES:
                answer = dtypes.ufunc_method_dtype(name, dtype)
                assert isinstance(answer, Refused) and answer.refusal.kind == "ufunc-method", (name, dtype)
                assert answer.refusal.raises == "ValueError"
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
            answer = proof(sr.product_dtype(name, a, b))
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


# Python ints at and around every edge of `INT_PROBES`, and between them.
INT_VALUES = sorted(
    set(_tables.INT_PROBES)
    | {p + d for p in _tables.INT_PROBES for d in (-1, 1)}
    | {
        sign * 2**k + d
        for k in (3, 7, 10, 20, 40, 62, 65, 100, 500, 1023, 1024, 1025, 2000)
        for sign in (1, -1)
        for d in (-1, 0, 1)
    }
    | {3, -3, 100, -100, 200, 1000, -1000, 40_000, 3_000_000_000}
)
FLOAT_VALUES = [0.0, -0.0, 1e300, -1e300, float("inf"), float("-inf"), float("nan"), 3.5e38, 7e4, 1e-320]
COMPLEX_VALUES = [1e300j, complex(1e300, -1e300), complex(float("inf"), float("nan")), 7e4 + 0j]
EXCEPTIONS = {"TypeError": TypeError, "OverflowError": OverflowError, "ValueError": ValueError}


def numpy_call(function: object, values: list[object]) -> object:
    """What NumPy gives: the exception's type, or the names of the outputs' types."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function(*values)  # type: ignore[operator]
    except (TypeError, OverflowError, ValueError) as error:
        return type(error)
    outputs = result if isinstance(result, tuple) else (result,)
    return tuple(out.dtype.name if isinstance(out, (np.generic, np.ndarray)) else "object" for out in outputs)


def agrees(answer: sr.Outcome[tuple[str, ...]], real: object) -> bool:
    """Whether NumPy did what the answer says; an `Unknown` claims nothing."""
    if isinstance(answer, Refused):
        return isinstance(real, type) and issubclass(real, EXCEPTIONS[answer.refusal.raises])
    if isinstance(answer, Known):
        return real == answer.value
    return True


def same(a: sr.Outcome[object], b: sr.Outcome[object]) -> bool:
    """Whether two answers say the same, whatever the words of a refusal."""
    if isinstance(a, Refused) and isinstance(b, Refused):
        return (a.refusal.kind, a.refusal.raises) == (b.refusal.kind, b.refusal.raises)
    if isinstance(a, Unknown) and isinstance(b, Unknown):
        return a.likely is None or b.likely is None or same(a.likely, b.likely)
    return a == b


def stand_in(operand: object) -> object:
    """An operand as the tables stand for it."""
    return WEAK[operand] if operand in WEAK else np.ones(1, dtype=operand)  # type: ignore[index, call-overload]


def numpy_ufuncs() -> list[str]:
    """NumPy's ufuncs that have tables by value, each once under one of its names."""
    seen: dict[int, str] = {}
    for name in sorted(_tables.INT_CELLS):
        function = getattr(np, name, None)
        if function is not None:
            seen.setdefault(id(function), name)
    return sorted(seen.values())


@pytest.mark.parametrize("name", numpy_ufuncs())
def test_every_python_int_value_is_numpys(name: str) -> None:
    """Each Python int value beside each other operand, and the type `int` against every value."""
    function = getattr(np, name)
    others: list[object] = [*sr.DTYPES, int, float, complex] if function.nin == 2 else [None]
    for other, position in itertools.product(others, range(function.nin)):
        args: list[object] = [other] * function.nin
        args[position] = int
        typed = sr.ufunc_dtypes(name, *args)
        outcomes = set()
        for value in INT_VALUES:
            args[position] = value
            answer = sr.ufunc_dtypes(name, *args)
            real = numpy_call(function, [value if i == position else stand_in(a) for i, a in enumerate(args)])
            assert agrees(answer, real), (name, args, answer, real)
            if other is int:
                # Beside the type `int`, likely is for a small int, which `stand_in` is.
                claim = proof(answer)
                assert claim is None or agrees(claim, real), (name, args, answer, real)  # type: ignore[arg-type]
            elif isinstance(answer, Unknown):
                # Only where NumPy gives what is not covered.
                assert isinstance(real, tuple) and not set(real) <= set(sr.DTYPES), (name, args, real)
            outcomes.add(real)
        args[position] = int
        if not isinstance(typed, Unknown):
            # The type alone is a proof: every value gives it.
            assert all(agrees(typed, real) for real in outcomes), (name, args, typed, outcomes)
        elif typed.likely is not None:
            assert len(outcomes) > 1, (name, args, typed)


PAIR_VALUES = [-(2**1030), -(2**64), -(2**63) - 1, -(2**63), -129, -1, 0, 1, 2, 255, 2**31, 2**63, 2**64, 2**1030]


@pytest.mark.parametrize("name", [n for n in numpy_ufuncs() if getattr(np, n).nin == 2])
def test_two_python_int_values_are_numpys(name: str) -> None:
    function = getattr(np, name)
    for a, b in itertools.product(PAIR_VALUES, repeat=2):
        answer = sr.ufunc_dtypes(name, a, b)
        real = numpy_call(function, [a, b])
        assert agrees(answer, real), (name, a, b, answer, real)
        for typed in ((int, b), (a, int)):
            claim = sr.ufunc_dtypes(name, *typed)
            if not isinstance(claim, Unknown):
                assert agrees(claim, real), (name, typed, claim, real)


@pytest.mark.parametrize("name", numpy_ufuncs())
def test_python_float_and_complex_values_are_their_types(name: str) -> None:
    function = getattr(np, name)
    others: list[object] = [*sr.DTYPES, float, complex] if function.nin == 2 else [None]
    for other, position in itertools.product(others, range(function.nin)):
        for kind, values in ((float, FLOAT_VALUES), (complex, COMPLEX_VALUES)):
            args: list[object] = [other] * function.nin
            args[position] = kind
            typed = sr.ufunc_dtypes(name, *args)
            for value in values:
                args[position] = value
                assert same(sr.ufunc_dtypes(name, *args), typed), (name, args)
                real = numpy_call(function, [value if i == position else stand_in(a) for i, a in enumerate(args)])
                assert agrees(typed, real), (name, args, typed, real)


def test_python_int_values_by_example() -> None:
    assert sr.ufunc_dtype("add", "uint8", 255) == Known("uint8")
    overflow = sr.ufunc_dtype("add", "uint8", 300)
    assert isinstance(overflow, Refused) and overflow.refusal.raises == "OverflowError"
    assert overflow.refusal.kind == "int-overflow" and "300" in overflow.refusal.message
    power = sr.ufunc_dtype("power", "int64", -1)
    assert isinstance(power, Refused) and power.refusal.kind == "negative-power"
    assert power.refusal.raises == "ValueError"
    assert sr.ufunc_dtype("power", "float64", -1) == Known("float64")
    typed = sr.ufunc_dtype("add", "uint8", int)
    assert isinstance(typed, Unknown) and typed.likely == Known("uint8") and "OverflowError" in typed.reason
    # Comparisons take any int, and a float array any int that a float holds.
    assert sr.ufunc_dtype("less", "uint8", int) == Known("bool")
    assert sr.ufunc_dtype("add", "float32", 2**1000) == Known("float32")
    huge = sr.ufunc_dtype("add", "float32", 2**1030)
    assert isinstance(huge, Refused) and "1031 bits" in huge.refusal.message
    assert sr.ufunc_dtype("equal", int, int) == Known("bool")
    assert isinstance(sr.ufunc_dtype("sin", 2**70), Refused)
    assert sr.ufunc_dtype("add", "uint8", True) == Known("uint8")


def test_a_value_between_probes() -> None:
    """Read from a made-up profile: NumPy's are the same at both ends, and agree between probes."""
    probes = _tables.INT_PROBES
    assert probes[2] - probes[1] > 1 and probes[6] - probes[5] > 1
    profile = "aa" + "b" * (len(probes) - 3) + "c"
    assert dtypes._cell_at(probes, profile, 1, probes[0] - 5) == "a"
    assert dtypes._cell_at(probes, profile, 1, probes[-1] + 5) == "c"
    assert dtypes._cell_at(probes, profile, 1, probes[1]) == "a"
    assert dtypes._cell_at(probes, profile, 1, probes[2] - 1) is None  # between an "a" and a "b"
    assert dtypes._cell_at(probes, profile, 1, probes[5] + 1) == "b"
    two = "".join(x + y for x, y in zip(profile, reversed(profile), strict=True))
    assert dtypes._cell_at(probes, two, 2, probes[1]) == "ab"


def test_python_int_values_of_registered_ufuncs_are_not_tabulated() -> None:
    dtypes.register_ufunc("test.hypot", dtypes.ufunc_table(np.hypot))
    try:
        answer = sr.ufunc_dtype("test.hypot", "float32", 3)
        assert isinstance(answer, Unknown) and answer.likely == Known("float32")
        assert sr.ufunc_dtype("test.hypot", "float32", 3.0) == Known("float32")
    finally:
        dtypes.unregister_ufunc("test.hypot")


def test_result_type_of_python_values_is_numpys() -> None:
    others: list[tuple[object, ...]] = [(), ("uint8",), ("float32",), ("int8", 2.5), (1,), (1.5,), (int,), (True,)]
    for value, rest in itertools.product(INT_VALUES, others):
        operands = (value, *rest)
        expected = np.result_type(*[as_numpy(o) for o in operands]).name
        answer = sr.result_type(*operands)
        if expected == "object":
            assert isinstance(answer, Unknown) and answer.likely is None, operands
        else:
            assert answer == Known(expected), operands
    for value in [*FLOAT_VALUES, *COMPLEX_VALUES, True, False]:
        assert sr.result_type(value) == Known(np.result_type(value).name), value
        assert sr.result_type("float16", value) == Known(np.result_type(np.float16, value).name), value


def test_product_of_python_values_is_numpys() -> None:
    shapes = {"vecdot": (2,)}
    for name in dtypes.product_names():
        function = getattr(np, name)
        call = (lambda a, b: np.tensordot(a, b, 0)) if name == "tensordot" else function
        values = INT_VALUES if name in ("matmul", "vecdot") else INT_VALUES[::4]
        # True and False are values with no axes, as the numbers are: matmul and vecdot refuse them.
        for other, value in itertools.product([*sr.DTYPES, 1.0, 1], [*values, 1.5, 1e300, True, False]):
            array = np.ones(shapes.get(name, (2, 2)), dtype=other) if isinstance(other, str) else other
            for args, values in (((other, value), [array, value]), ((value, other), [value, array])):
                answer = sr.product_dtype(name, *args)
                real = numpy_call(call, values)
                if isinstance(answer, Known):
                    answer = Known((answer.value,))
                assert agrees(answer, real), (name, args, answer, real)  # type: ignore[arg-type]
                if isinstance(answer, Unknown):
                    # Only for an int NumPy holds as an object, with which
                    # it gives an object array, or raises.
                    assert type(value) is int and not -(2**63) <= value < 2**64, (name, args, real)
    typed = sr.product_dtype("dot", "int8", int)
    assert isinstance(typed, Unknown) and typed.likely == Known("int64")
    assert sr.product_dtype("dot", "int8", 2**63) == Known("float64")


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


def test_an_int_that_does_not_fit_raises_first_in_numpy() -> None:
    # Issue #128: NumPy converts the Python ints before the loop, so `np.power(2**63, e)` raises
    # `OverflowError` for every `e`, a negative one included.
    for exponent in (-1, 2, 2**63, int):
        answer = sr.ufunc_dtype("power", 2**63, exponent)
        assert isinstance(answer, Refused) and answer.refusal.kind == "int-overflow", (exponent, answer)
        assert answer.refusal.raises == "OverflowError"
    for value in (-1, 2):
        with pytest.raises(OverflowError):
            np.power(2**63, value)


def test_a_python_bool_is_named_in_a_message() -> None:
    # Issue #128: `canonical(True)` is None, and the message printed it.
    answer = sr.ufunc_dtype("left_shift", "float32", True)
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "left_shift has no loop for float32, True"


@pytest.mark.parametrize(("source", "target", "casting"), [
    ("int8", "int16", b"nope"),
    ("int8", "int16", b"\xff"),
    ("int8", "int16", bytearray(b"safe")),
    ("int8", 1, "nope"),
    ("int8", 1.0, b"safe"),
    ("int8", True, 3),
    (1, "int8", b"same_kind"),
])
def test_can_cast_reads_the_target_then_the_rule_then_the_source(
    source: object, target: object, casting: object
) -> None:
    # Issue #149: NumPy reads a rule given as bytes, and a target that is no type before the rule.
    with pytest.raises(Exception) as raised:
        np.can_cast(source, target, casting)  # type: ignore[arg-type, call-overload]
    answer = sr.can_cast(source, target, casting)  # type: ignore[arg-type]
    assert isinstance(answer, Refused), answer
    assert answer.refusal.raises == type(raised.value).__name__


def test_can_cast_takes_a_rule_given_as_bytes() -> None:
    for casting in dtypes.CASTINGS:
        expected = bool(np.can_cast("int64", "int8", casting.encode()))  # type: ignore[call-overload]
        assert sr.can_cast("int64", "int8", casting.encode()) == Known(expected), casting  # type: ignore[arg-type]
    # A target NumPy may not understand is read before the rule: `np.can_cast("int8", "foo", "nope")` is a TypeError.
    assert isinstance(sr.can_cast("int8", "complex256", "nope"), Unknown)  # type: ignore[arg-type]


def test_an_int_too_long_to_print_is_named_by_its_size() -> None:
    # Issue #149: Python refuses to print an int past 4300 digits; NumPy holds it in an object array.
    big = 10**5000
    assert type(np.sum(big)) is int
    for answer in (
        sr.reduce_dtype("sum", big),  # type: ignore[arg-type]
        dtypes.ufunc_method_dtype("add", big),  # type: ignore[arg-type]
        sr.result_type(dtypes.ZeroD(big)),  # type: ignore[arg-type]
        sr.ufunc_dtype("add", dtypes.ZeroD(big), "int8"),  # type: ignore[arg-type]
        sr.product_dtype("dot", dtypes.ZeroD(big), "int8"),  # type: ignore[arg-type]
    ):
        assert isinstance(answer, Unknown) and "int of 16610 bits" in answer.reason, answer
    assert repr(dtypes.ZeroD("int8")) == "ZeroD(dtype='int8')"

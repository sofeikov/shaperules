"""Python numbers by value, held against the library the rules answer for.

A library's tables hold what it does with a Python int, float or complex at
the probes (`tools/generate_tables.py --check` asks them again). These
tests hold the answers between the probes: at every probe, one either side
of it and values between, each call is made on the library itself. A
`Known` answer must be the library's, a `Refused` one must name a class
the library raises, and an answer for the type `int`, `float` or `complex`
that is not `Unknown` must hold at every value.

By default the library is NumPy. `SHAPERULES_ORACLE=torch`, `jax32` or
`jax64` asks the rules answering for that library, as `sr.library` gives
them, and calls it, JAX eagerly, where it is installed
(`docs/contributing.md`, "Compare with torch and JAX"); CI runs them with
the swapped property tests.
"""
from __future__ import annotations

import importlib.util
import itertools
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

import shaperules as sr
from shaperules import Known, Refused, Unknown, _dialect
from shaperules._libraries import NUMPY

from . import oracle

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = oracle.LIBRARY
MEASURED = _dialect.MEASURED.get(LIBRARY)
if LIBRARY != "numpy" and MEASURED is None:
    pytest.skip(f"the rules have no profile of {LIBRARY}", allow_module_level=True)

PROFILE = NUMPY if MEASURED is None else MEASURED[0]
TYPES = PROFILE.types
rules: Any = sr if MEASURED is None else oracle._dialect_of(LIBRARY)
"""The rules answering for the library: the module for NumPy, and for another its `Dialect`."""


def load_generator() -> Any:
    module = sys.modules.get("generate_tables")
    if module is None:
        spec = importlib.util.spec_from_file_location("generate_tables", ROOT / "tools" / "generate_tables.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["generate_tables"] = module
        spec.loader.exec_module(module)
    return module


generator = load_generator()
_made: dict[str, Any] = {}


def library() -> Any:
    """The library's adapter, seen through its own types; made on first use, in the worker that asks."""
    if "own" not in _made:
        _made["own"] = generator.Own(oracle._library())
    return _made["own"]


INTS, FLOATS, COMPLEXES = TYPES.int_values, TYPES.float_values, TYPES.complex_values
assert INTS is not None and FLOATS is not None and COMPLEXES is not None

# Python ints at and around every probe, and between them.
INT_VALUES = sorted(
    set(INTS.probes)
    | {p + d for p in INTS.probes for d in (-1, 1)}
    | {
        sign * 2**k + d
        for k in (3, 7, 10, 20, 40, 62, 65, 100, 500, 1023, 1024, 1025, 2000)
        for sign in (1, -1)
        for d in (-1, 0, 1)
    }
    | {3, -3, 100, -100, 200, 1000, -1000, 40_000, 3_000_000_000, 2**70, -(2**70)}
)
PAIR_VALUES = [-(2**1030), -(2**64), -(2**63) - 1, -(2**63), -129, -1, 0, 1, 2, 255, 2**31, 2**63, 2**64, 2**1030]
# Python floats at every probe, between each two and beyond the outermost.
_FINITE = [p for p in FLOATS.probes if p == p and abs(p) != float("inf")]
FLOAT_VALUES = [
    *FLOATS.probes,
    *((a + b) / 2 for a, b in itertools.pairwise(_FINITE)),
    2.0, -2.0, 0.5, -0.5, 3.0, 100.0, 65519.0, 65521.0, 3.3e38, 1e39, 1e305, -1e305, 1e-320,
]
COMPLEX_VALUES = [
    *COMPLEXES.probes, 3j, 0.5j, 2 + 0j, -1 + 0j, 1 - 1j, 1e300j, complex(1e300, -1e300),
    complex(float("inf"), float("nan")), complex(0.0, float("inf")),
]
VALUES: dict[type, list[Any]] = {int: INT_VALUES, float: FLOAT_VALUES, complex: COMPLEX_VALUES}
SMALL = {int: 1, float: 1.0, complex: 1j}
OTHER = "not covered"


def real(function: Any, *args: Any) -> Any:
    """What the library gives: the exception it raises, or the names of the outputs' types."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function(*args)
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error
    outputs = result if isinstance(result, tuple) else (result,)
    return tuple(library().dtype_name(out) or OTHER for out in outputs)


def agrees(answer: Any, got: Any) -> bool:
    """Whether the library did what the answer says; an `Unknown` claims nothing."""
    if isinstance(answer, Refused):
        return isinstance(got, Exception) and answer.refusal.raises in {c.__name__ for c in type(got).__mro__}
    if isinstance(answer, Known):
        value = answer.value if isinstance(answer.value, tuple) else (answer.value,)
        return bool(got == value)
    return True


def stand_in(operand: Any, shape: tuple[int, ...] = (1,)) -> Any:
    """An operand as the tables stand for it: an array of ones, or the small Python number of a type."""
    if isinstance(operand, str):
        return library().ones(shape, operand)
    return SMALL.get(operand, operand)


def functions() -> dict[str, Any]:
    """The library's ufuncs that have tables by value, each call once under one of NumPy's names."""
    seen: dict[int, str] = {}
    for name in sorted(INTS.cells):
        if not library().calls(name):
            continue
        seen.setdefault(id(library().calls(name)[0].function), name)
    return {name: library().call(name) for name in sorted(seen.values())}


UFUNCS = sorted({**TYPES.unary, **TYPES.binary})


def arity(name: str) -> int:
    return 1 if name in TYPES.unary else 2


def asked_here(name: str) -> Any:
    """The library's call for a ufunc, or a skip for a name that is another name's function."""
    found = functions()
    if name not in found:
        pytest.skip(f"{name} is the function of another name")
    return found[name]


def costly(name: str, position: int, value: Any) -> bool:
    """A call JAX takes seconds to make: an int exponent of hundreds of bits, compiled to a multiplication a bit.

    Up to 66 bits, past each window's edge, an exponent is asked beside
    every operand. A longer one is asked beside a `float32` array, and
    `PAST_THE_PROBES` beside three integer bases too (`skipped`).
    """
    return (LIBRARY.startswith("jax") and name in ("pow", "power") and position == 1
            and type(value) is int and value.bit_length() > 66)


PAST_THE_PROBES = frozenset(
    {2**70, -(2**70), 2**100, INTS.probes[-1], INTS.probes[-1] + 1, 2**1025, INTS.probes[0] - 1}
)
"""The long exponents asked of JAX beside an integer base: the last probe and values past it, and between."""
INTEGER_BASES = ("bool", "int8", "uint32")


def skipped(name: str, position: int, value: Any, other: Any) -> bool:
    """Whether a costly call is left out: all but those beside `float32`, and a few beside an integer base."""
    if not costly(name, position, value) or other == "float32":
        return False
    return not (other in INTEGER_BASES and value in PAST_THE_PROBES)


@pytest.mark.parametrize("name", UFUNCS)
@pytest.mark.parametrize("scalar", [int, float, complex])
def test_every_python_value_is_the_librarys(name: str, scalar: type) -> None:
    """Each value of a Python number beside each other operand, and its type against every value."""
    function = asked_here(name)
    count = arity(name)
    others: list[Any] = [*TYPES.names, int, float, complex] if count == 2 else [None]
    for other, position in itertools.product(others, range(count)):
        args: list[Any] = [other] * count
        args[position] = scalar
        typed = rules.ufunc_dtypes(name, *args)
        outcomes = []
        for value in VALUES[scalar]:
            if skipped(name, position, value, other):
                continue
            args[position] = value
            answer = rules.ufunc_dtypes(name, *args)
            got = real(function, *(value if i == position else stand_in(a) for i, a in enumerate(args)))
            assert agrees(answer, got), (name, args, answer, got)
            if isinstance(answer, Unknown) and answer.likely is not None and other in (int, float, complex):
                # Beside the type of another number, likely is for a small one, which `stand_in` is.
                assert agrees(answer.likely, got), (name, args, answer, got)
            outcomes.append(got)
        args[position] = scalar
        if not isinstance(typed, Unknown):
            # The type alone is a proof: every value gives it.
            assert all(agrees(typed, got) for got in outcomes), (name, args, typed)


@pytest.mark.parametrize("name", [n for n in UFUNCS if arity(n) == 2])
def test_two_python_int_values_are_the_librarys(name: str) -> None:
    function = asked_here(name)
    for a, b in itertools.product(PAIR_VALUES, repeat=2):
        answer = rules.ufunc_dtypes(name, a, b)
        got = real(function, a, b)
        assert agrees(answer, got), (name, a, b, answer, got)
        for typed in ((int, b), (a, int)):
            claim = rules.ufunc_dtypes(name, *typed)
            if not isinstance(claim, Unknown):
                assert agrees(claim, got), (name, typed, claim, got)


@pytest.mark.parametrize("name", [n for n in UFUNCS if arity(n) == 2])
def test_a_python_int_beside_a_python_float_or_complex_is_the_librarys(name: str) -> None:
    function = asked_here(name)
    mixed = [1.0, -0.0, 65520.0, 1e300, float("inf"), float("nan"), 1j, 1 + 0j, 2j]
    for value, other in itertools.product(PAIR_VALUES, mixed):
        for args in ((value, other), (other, value)):
            answer = rules.ufunc_dtypes(name, *args)
            got = real(function, *args)
            assert agrees(answer, got), (name, args, answer, got)


BOOLS_BESIDE: list[Any] = [2, -1, 2**31, 2**63, 2**64, 1.5, 1j, True, False, int, float, complex]


@pytest.mark.parametrize("name", UFUNCS)
def test_a_python_bool_value_is_the_librarys(name: str) -> None:
    """`True` and `False` given as themselves: alone, beside an array of each type, and beside Python numbers.

    Under NumPy a Python bool is an array of `bool`. Under another library
    the rules answer `Unknown`, which claims nothing, and this holds any
    answer they come to give.
    """
    function = asked_here(name)
    count = arity(name)
    others: list[Any] = [*TYPES.names, *BOOLS_BESIDE] if count == 2 else [None]
    for other, position, value in itertools.product(others, range(count), (True, False)):
        args: list[Any] = [other] * count
        args[position] = value
        answer = rules.ufunc_dtypes(name, *args)
        got = real(function, *(a if i == position else stand_in(a) for i, a in enumerate(args)))
        assert agrees(answer, got), (name, args, answer, got)


def promoted(*operands: Any) -> Any:
    """The library's own `result_type`, a type's name standing for an array of it; None where it has no such call."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (library().result_type(*operands),)
    except oracle._state["module"].NoCounterpart:
        return None
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error


def alone(value: Any) -> Any:
    """The type of the array the library makes of a Python number alone."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            name = library().scalar_type(value)
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error
    return (name if name in TYPES.names else OTHER,)


def test_result_type_of_python_int_values_is_the_librarys() -> None:
    # Beside each type, a small Python number, and ints that change the answer under some library.
    others: list[Any] = [*TYPES.names, 2, 1.5, 1j, True, 2**63, 2**64, -(2**63) - 1, 2**1030]
    library()
    for other in others:
        typed = rules.result_type(other, int)
        for value in INT_VALUES:
            for operands in ((other, value), (value, other)):
                got = promoted(*operands)
                if got is None:
                    continue
                answer = rules.result_type(*operands)
                assert agrees(answer, got), (operands, answer, got)
                if not isinstance(typed, Unknown):
                    assert agrees(typed, got), (other, value, typed, got)
    # Three operands, where the library has a call that promotes them together.
    for value in PAIR_VALUES:
        for operands in (("int8", value, 1.5), (value, 1.5, 1j), ("float32", "int8", value), (value, 2, "uint8")):
            got = promoted(*operands)
            if got is not None:
                answer = rules.result_type(*operands)
                assert agrees(answer, got), (operands, answer, got)
    typed = rules.result_type(int)
    assert isinstance(typed, Unknown) and typed.likely == Known(PROFILE.dtypes.WEAK_DEFAULT[int])
    for value in INT_VALUES:
        answer = rules.result_type(value)
        got = alone(value)
        assert agrees(answer, got), (value, answer, got)
        if isinstance(answer, Unknown):
            # Only where the library makes what is not an array of a type covered.
            assert got == (OTHER,), (value, answer, got)
    for value in [*FLOAT_VALUES, *COMPLEX_VALUES, True, False]:
        assert agrees(rules.result_type(value), alone(value)), value


@pytest.mark.parametrize("name", sorted(TYPES.products))
def test_product_of_python_int_values_is_the_librarys(name: str) -> None:
    function = library().call(name)
    call = (lambda a, b: function(a, b, 0)) if name == "tensordot" else function
    values = INT_VALUES if name in ("matmul", "vecdot") else INT_VALUES[::4]
    for other, value in itertools.product([*TYPES.names, 1.0, 2], values):
        typed_other = type(other) if not isinstance(other, str) else other
        for args in ((other, value), (value, other)):
            answer = rules.product_dtype(name, *args)
            got = real(call, *(stand_in(x, (2,)) for x in args))
            assert agrees(answer, got), (name, args, answer, got)
            typed = rules.product_dtype(name, *(int if x is value else typed_other for x in args))
            if not isinstance(typed, Unknown) and other != 2:
                assert agrees(typed, got), (name, args, typed, got)
    for a, b in itertools.product(PAIR_VALUES, repeat=2):
        answer = rules.product_dtype(name, a, b)
        got = real(call, a, b)
        assert agrees(answer, got), (name, a, b, answer, got)
        # A value beside the type `int`: an answer is a proof for every value of the other.
        for claim in (rules.product_dtype(name, a, int), rules.product_dtype(name, int, b)):
            if not isinstance(claim, Unknown):
                assert agrees(claim, got), (name, a, b, claim, got)
    for other, value in itertools.product([*TYPES.names, *BOOLS_BESIDE], (True, False)):
        for args in ((other, value), (value, other)):
            answer = rules.product_dtype(name, *args)
            got = real(call, *(stand_in(x, (2,)) for x in args))
            assert agrees(answer, got), (name, args, answer, got)


def test_a_refusal_by_value_names_its_kind_and_class() -> None:
    """The kinds by value, by one example each of what the library was measured to do."""
    if LIBRARY == "numpy":
        overflow = rules.ufunc_dtype("add", "uint8", 300)
        assert overflow.refusal.kind == "int-overflow" and overflow.refusal.raises == "OverflowError"
        assert "NumPy" in overflow.refusal.message
        power = rules.ufunc_dtype("power", "int8", -1)
        assert (power.refusal.kind, power.refusal.raises) == ("negative-power", "ValueError")
        assert rules.ufunc_dtype("power", "float16", 1e300) == Known("float16")
        assert rules.result_type("int8", 2**100) == Known("int8")
    elif LIBRARY == "torch":
        assert rules.ufunc_dtype("add", "int8", 1000) == Known("int8")  # wrapped
        assert rules.ufunc_dtype("add", "float32", 2**63) == Known("float32")
        overflow = rules.ufunc_dtype("add", "int8", 2**64)
        assert (overflow.refusal.kind, overflow.refusal.raises) == ("int-overflow", "OverflowError")
        assert "torch" in overflow.refusal.message
        power = rules.ufunc_dtype("power", "int8", -1)
        assert (power.refusal.kind, power.refusal.raises) == ("negative-power", "RuntimeError")
        for refused in (
            rules.ufunc_dtype("power", "int8", 128),  # a checked conversion
            rules.ufunc_dtype("add", "bool", 2**63),  # read as a uint64
            rules.ufunc_dtype("power", "float16", 1e300),  # a Python float, checked too
            rules.result_type("bool", 2**63),
        ):
            assert (refused.refusal.kind, refused.refusal.raises) == ("int-value", "RuntimeError"), refused
        assert rules.ufunc_dtype("power", "float16", 65504.0) == Known("float16")
        # A complex by its value: torch has no complex32 power but for a complex that is a real number.
        assert rules.ufunc_dtype("power", "float16", 2j).refusal.kind == "no-loop"
        assert rules.ufunc_dtype("power", "float16", 1 + 0j) == Known("complex32")
        assert isinstance(rules.ufunc_dtype("power", "float16", complex), Unknown)
        assert isinstance(rules.ufunc_dtype("power", "float16", float), Unknown)
        assert isinstance(rules.ufunc_dtype("floor_divide", "int8", 384), Unknown)  # between two probes
        assert rules.result_type("int8", 2**64).refusal.kind == "int-overflow"
        lone = rules.result_type(2**63)
        assert (lone.refusal.kind, lone.refusal.raises) == ("int-value", "ValueError")
        assert isinstance(rules.product_dtype("dot", "int8", 5), Refused)
    else:
        default = PROFILE.dtypes.WEAK_DEFAULT[int]
        edge = 2**31 if default == "int32" else 2**63
        assert rules.ufunc_dtype("add", "int8", 1000) == Known("int8")  # wrapped
        assert rules.ufunc_dtype("add", "float32", edge - 1) == Known("float32")
        overflow = rules.ufunc_dtype("add", "float32", edge)
        assert (overflow.refusal.kind, overflow.refusal.raises) == ("int-overflow", "OverflowError")
        assert "JAX" in overflow.refusal.message
        power = rules.ufunc_dtype("power", "int8", -1)
        assert (power.refusal.kind, power.refusal.raises) == ("negative-power", "TypeError")
        assert rules.ufunc_dtype("power", "int8", 2**70) == Known("int8")
        assert rules.ufunc_dtype("power", "float16", 1e300) == Known("float16")
        typed = rules.ufunc_dtype("add", "float32", int)
        assert isinstance(typed, Unknown) and typed.likely == Known("float32")
        assert rules.result_type("int8", 2**100) == Known("int8")
        assert rules.result_type(edge - 1) == Known(default)
        assert rules.result_type(edge).refusal.kind == "int-overflow"
        assert rules.product_dtype("inner", "int8", 5) == Known("int8")
        assert rules.product_dtype("inner", "int8", edge).refusal.kind == "int-overflow"


@pytest.mark.skipif(not LIBRARY.startswith("jax"), reason="JAX's bug")
@pytest.mark.parametrize("name", ["isfinite", "isinf"])
def test_jax_answers_an_int_past_its_default_integer_by_what_ran_before(name: str) -> None:
    """The bug `_dialect.JAX_BUGS` keeps from `ufunc_dtype`: when this fails, JAX has fixed it, and the guard goes."""
    default = PROFILE.dtypes.WEAK_DEFAULT[int]
    edge = 2**31 if default == "int32" else 2**63
    for value in (edge, -edge - 1, 2**70):
        for rule in (rules.ufunc_dtype, rules.ufunc_dtypes):
            answer = rule(name, value)
            assert isinstance(answer, Unknown) and "what ran before" in answer.reason, answer
    assert rules.ufunc_dtype(name, edge - 1) == Known("bool")
    # The tables hold the traced answer, a refusal; called after a call with an int that fits, JAX answers.
    token = sr._context.LIBRARY.set(PROFILE)
    try:
        traced = sr.ufunc_dtype(name, edge)
    finally:
        sr._context.LIBRARY.reset(token)
    assert isinstance(traced, Refused) and traced.refusal.kind == "int-overflow"
    # In a process of its own, since the answer is by what ran before: the int past the window raises
    # where it is the function's first call, and answers after a call with an int that fits.
    other = "isinf" if name == "isfinite" else "isfinite"
    script = (
        "import jax, jax.numpy as jnp\n"
        f"jax.config.update('jax_enable_x64', {default == 'int64'})\n"
        "def ask(function, value):\n"
        "    try:\n"
        "        return str(function(value).dtype)\n"
        "    except OverflowError:\n"
        "        return 'OverflowError'\n"
        f"print(ask(jnp.{other}, {edge}), ask(jnp.{name}, 5), ask(jnp.{name}, {edge}))\n"
    )
    environment = {**os.environ, "JAX_PLATFORMS": "cpu"}
    done = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, env=environment)
    assert done.stdout.split() == ["OverflowError", "bool", "bool"], done.stdout

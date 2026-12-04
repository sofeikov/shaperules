"""Element types: what NumPy promotes two of them to, and what each function returns.

An element type is written by its NumPy name, `"float32"`, `"int64"`,
`"bool"`. Fourteen are covered: `bool`, the four signed and four unsigned
integers, `float16` to `float64`, `complex64` and `complex128`. A Python
number among the operands is written as itself, `300`, or as its type,
`int`, `float` or `complex`: under NumPy's promotion rules (NEP 50) it
takes the element type of the array it meets, within its kind.

Promotion (`result_type`) is worked out by rule. What a ufunc or a
reduction returns is read from tables that were asked of NumPy itself
(`shaperules._tables`); the tests ask again on the NumPy they run with.
The tables describe NumPy 2.1 and later. NumPy 2.0 differs in one place:
`floor`, `ceil` and `trunc` of an integer array return floats there.
Anything outside those fourteen types is answered `Unknown`, never guessed.

The answers are those of a 64-bit platform, where NumPy's default integer
and its index type are `int64`: the type of a Python `int` with no array
beside it, and of `sum` over small integers or `argmax`.

A Python integer can make NumPy raise by its value: `np.uint8(1) + 300` is
an `OverflowError`, and an integer array to the power `-1` a `ValueError`.
Given the value, the answer says so. Given the type `int` alone, an answer
that some value would change is `Unknown`, with the answer for a small value
as `likely`. The values are read from a table of what NumPy does at each
edge of each type (`INT_PROBES`); a Python float or complex never raises by
its value.
"""
from __future__ import annotations

import itertools
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from typing import Any, TypeAlias

from . import _tables
from .outcome import Known, Outcome, Refused, Unknown, refused

DTypeLike: TypeAlias = object
"""What the functions of this module accept for an element type.

A NumPy name (`"float32"`, with or without a leading `numpy.`), a NumPy
dtype or scalar type (`np.dtype("f4")`, `np.float32`), one of the Python
types `bool`, `int`, `float`, `complex` for a Python number, or the
number itself (`300`, `1.5`, `True`) where the function looks at values:
`result_type`, `ufunc_dtype`, `ufunc_dtypes` and `product_dtype`.
"""

DTYPE_INFO: dict[str, tuple[str, int]] = {
    "bool": ("b", 1),
    "int8": ("i", 1),
    "int16": ("i", 2),
    "int32": ("i", 4),
    "int64": ("i", 8),
    "uint8": ("u", 1),
    "uint16": ("u", 2),
    "uint32": ("u", 4),
    "uint64": ("u", 8),
    "float16": ("f", 2),
    "float32": ("f", 4),
    "float64": ("f", 8),
    "complex64": ("c", 8),
    "complex128": ("c", 16),
}
"""Each element type covered, with its kind (`b`, `i`, `u`, `f`, `c`) and its size in bytes."""

DTYPES: tuple[str, ...] = tuple(DTYPE_INFO)
"""The element types covered, from `bool` to `complex128`."""

NAME_OF_KIND_SIZE: dict[tuple[str, int], str] = {v: k for k, v in DTYPE_INFO.items()}
"""The element type of a kind and a size in bytes."""

WEAK_DEFAULT: dict[type, str] = {
    bool: "bool",
    int: "int64",
    float: "float64",
    complex: "complex128",
}
"""The element type a Python number has when no array is there to decide."""

_WEAK_NAMES = {int: "py:int", float: "py:float", complex: "py:complex"}
_CODE_NAMES = {code: name for name, code in _tables.CODES.items()}
_INPUT_INDEX = {name: i for i, name in enumerate(_tables.INPUTS)}

# A Python number given as itself: its input in the tables. Only these exact
# types: a subclass, as `np.float64` is of `float`, is not a Python number.
_VALUE_KEYS: dict[type, str] = {bool: "bool", int: "py:int", float: "py:float", complex: "py:complex"}
_PY_INT = "py:int"
_OVERFLOW = "O"
_NEGATIVE_POWER = "V"
_INT64 = (-(2**63), 2**63)
_UINT64 = (0, 2**64)


def canonical(dtype: DTypeLike) -> str | type | None:
    """Read an element type from what a caller wrote.

    Args:
        dtype: A name, a NumPy dtype or scalar type, or a Python number type.

    Returns:
        The NumPy name for one of the fourteen types covered; the Python
        type itself for `int`, `float` and `complex`; None for anything
        else. Python's `bool` reads as `"bool"`: NumPy treats `True` as
        its own boolean.
    """
    if dtype is bool:
        return "bool"
    if dtype is int or dtype is float or dtype is complex:
        assert isinstance(dtype, type)
        return dtype
    if isinstance(dtype, str):
        name = dtype.removeprefix("numpy.")
    elif isinstance(dtype, type):
        name = dtype.__name__
    else:
        found = getattr(dtype, "name", None)
        if not isinstance(found, str):
            return None
        name = found
    if name == "bool_":
        name = "bool"
    return name if name in DTYPE_INFO else None


def kind_bits_name(kind: str, bits: int) -> str | None:
    """The element type of a kind and a width in bits.

    Args:
        kind: `b`, `i`, `u`, `f` or `c`.
        bits: The width of the whole item: `("c", 64)` is `complex64`.

    Returns:
        The name, or None when there is no such type.
    """
    if bits % 8:
        return None
    return NAME_OF_KIND_SIZE.get((kind, bits // 8))


def promote(a: str, b: str) -> str | None:
    """The element type two arrays promote to: `numpy.result_type` of two dtypes.

    Args:
        a: The name of one element type.
        b: The name of the other.

    Returns:
        The promoted name, or None when either is not covered. A signed
        and an unsigned integer of 64 bits promote to `float64`, as in NumPy.
    """
    if a == b:
        return a if a in DTYPE_INFO else None
    info_a = DTYPE_INFO.get(a)
    info_b = DTYPE_INFO.get(b)
    if info_a is None or info_b is None:
        return None
    (ka, sa), (kb, sb) = info_a, info_b
    if ka == "b":
        return b
    if kb == "b":
        return a
    if ka == kb:
        return NAME_OF_KIND_SIZE[(ka, max(sa, sb))]
    if {ka, kb} == {"i", "u"}:
        si, su = (sa, sb) if ka == "i" else (sb, sa)
        if si > su:
            return NAME_OF_KIND_SIZE[("i", si)]
        big = 2 * su
        return NAME_OF_KIND_SIZE[("i", big)] if big <= 8 else "float64"
    if "c" in (ka, kb):
        c = sb if ka != "c" else sa
        if "f" in (ka, kb):
            f = sa if ka == "f" else sb
            result = c if f <= c // 2 else min(2 * c, 16)
        else:
            s = sa if ka != "c" else sb
            result = c if c // 2 > s else min(2 * c, 16)
        return NAME_OF_KIND_SIZE[("c", result)]
    f = sa if ka == "f" else sb
    s = sb if ka == "f" else sa
    full = max(f, min(2 * s, 8))
    return NAME_OF_KIND_SIZE[("f", full)]


_FLOAT_FOR_INTEGER = {1: 2, 2: 4, 4: 8, 8: 8}


def promote_all(names: Iterable[str]) -> str | None:
    """The element type several arrays promote to: `numpy.result_type` of their dtypes.

    This is the smallest type every operand casts to safely, worked out
    over all of them at once. Folding `promote` pair by pair gives a
    different, wider answer for some mixes: `int8`, `uint8` and `float16`
    promote to `float16`, while `int8` with `uint8` is already `int16`,
    which with `float16` would be `float32`.

    Args:
        names: The names of the element types, at least one.

    Returns:
        The promoted name, or None when one is not covered or none is given.
    """
    infos = []
    for name in names:
        info = DTYPE_INFO.get(name)
        if info is None:
            return None
        infos.append(info)
    if not infos:
        return None
    numbers = [(kind, size) for kind, size in infos if kind != "b"]
    if not numbers:
        return "bool"
    if any(kind in "fc" for kind, _ in numbers):
        # The width of the real part each operand needs to be held exactly.
        width = max(
            size if kind == "f" else size // 2 if kind == "c" else _FLOAT_FOR_INTEGER[size]
            for kind, size in numbers
        )
        if any(kind == "c" for kind, _ in numbers):
            return NAME_OF_KIND_SIZE[("c", 2 * width)]
        return NAME_OF_KIND_SIZE[("f", width)]
    signed = max((size for kind, size in numbers if kind == "i"), default=0)
    unsigned = max((size for kind, size in numbers if kind == "u"), default=0)
    if not signed:
        return NAME_OF_KIND_SIZE[("u", unsigned)]
    if not unsigned:
        return NAME_OF_KIND_SIZE[("i", signed)]
    # A signed type holds an unsigned one of half its width.
    width = max(signed, 2 * unsigned)
    return NAME_OF_KIND_SIZE[("i", width)] if width <= 8 else "float64"


def promote_weak(scalar: type, strong: str) -> str | None:
    """The element type of an array combined with a Python number.

    Args:
        scalar: The Python type of the number: `bool`, `int`, `float` or `complex`.
        strong: The name of the array's element type.

    Returns:
        The promoted name, or None when either is not covered. The number
        keeps the array's type within its kind (`float32` with a Python
        float stays `float32`) and lifts it across kinds (`int8` with a
        Python float is `float64`).
    """
    info = DTYPE_INFO.get(strong)
    if info is None:
        return None
    kind, size = info
    if scalar is bool:
        return strong
    if scalar is int:
        return "int64" if kind == "b" else strong
    if scalar is float:
        return strong if kind in ("f", "c") else "float64"
    if scalar is complex:
        if kind == "c":
            return strong
        if kind == "f" and size <= 4:
            return "complex64"
        return "complex128"
    return None


def result_type(*operands: DTypeLike) -> Outcome[str]:
    """The element type the operands promote to: `numpy.result_type`.

    NumPy does not look at the value of a Python number beside an array:
    `np.result_type(np.uint8, 300)` is `uint8`, though `np.uint8(1) + 300`
    raises (`ufunc_dtype` says so). Nor beside another Python number: two
    of them give their default type. One Python int alone is the type
    `np.asarray` gives it.

    Args:
        *operands: Element types of arrays, and Python numbers, as
            themselves or as their types.

    Returns:
        The promoted name. `Unknown` when an operand is not one of the
        types covered. With Python numbers alone the answer is their
        default type (`int64`, `float64`, `complex128`), except for a
        Python int alone: `int64`, `uint64` from `2**63`, and an object
        array, which is not covered, from `2**64`. Given as the type
        `int`, that one is `Unknown`, likely `int64`.

    Raises:
        ValueError: When no operand is given, as NumPy does.

    Example:
        >>> from shaperules import result_type
        >>> result_type("int8", "uint8").value
        'int16'
        >>> result_type("float32", float).value
        'float32'
    """
    if not operands:
        raise ValueError("at least one element type is needed")
    if len(operands) == 1 and _input_key(operands[0]) == _PY_INT:
        return _lone_int(operands[0])
    strong: list[str] = []
    weak: list[type] = []
    for operand in operands:
        name = canonical(type(operand) if type(operand) in _VALUE_KEYS else operand)
        if name is None:
            return Unknown(f"element type {operand!r} is not covered")
        if isinstance(name, type):
            weak.append(name)
        else:
            strong.append(name)
    if not strong:
        top = max(weak, key=(int, float, complex).index)
        return Known(WEAK_DEFAULT[top])
    result = promote_all(strong)
    assert result is not None
    for scalar in weak:
        lifted = promote_weak(scalar, result)
        assert lifted is not None
        result = lifted
    return Known(result)


def _lone_int(operand: object) -> Outcome[str]:
    """The element type of one Python int: `np.asarray(value).dtype`."""
    if type(operand) is not int:
        return Unknown("a Python int alone is int64, or uint64 or an object from 2**63; pass the value", Known("int64"))
    if _INT64[0] <= operand < _INT64[1]:
        return Known("int64")
    if _UINT64[0] <= operand < _UINT64[1]:
        return Known("uint64")
    return Unknown(f"NumPy holds {_the(operand)} in an object array, which is not covered")


def can_cast(source: DTypeLike, target: DTypeLike) -> Outcome[bool]:
    """Whether one element type casts to another without loss: `numpy.can_cast(..., "safe")`.

    Args:
        source: The element type cast from.
        target: The element type cast to.

    Returns:
        True when NumPy casts `source` to `target` under its "safe" rule:
        the same kind or a higher one, and no narrower. That is not exact
        representability: `int64` casts safely to `float64`. `Unknown`
        when either is not one of the types covered, or is a Python
        number type.
    """
    a, b = canonical(source), canonical(target)
    if not isinstance(a, str) or not isinstance(b, str):
        return Unknown("element type is not covered")
    return Known(promote(a, b) == b)


@dataclass(frozen=True)
class UfuncTable:
    """What a ufunc returns for every mix of the element types covered.

    Built by `ufunc_table` from a ufunc, and given to `register_ufunc`. It
    holds only strings and integers, so a client can store its `repr`
    and build it again without NumPy.

    Attributes:
        nin: The number of inputs.
        nout: The number of outputs.
        cells: One character per output for every mix of the inputs, in
            the order of `inputs`, the first input varying slowest. `!` is
            a call NumPy refuses with `TypeError`, `#` a result not covered.
        methods: For a ufunc of two inputs and one output, the result of
            `reduce`, `accumulate` and `reduceat` by the array's element
            type, in the order of `DTYPES`; empty for the others.
        inputs: The inputs the cells are laid out by: the fourteen types,
            then `py:int`, `py:float` and `py:complex`.
    """

    nin: int
    nout: int
    cells: str
    methods: str = ""
    inputs: tuple[str, ...] = _tables.INPUTS


def ufunc_table(ufunc: Any) -> UfuncTable:
    """Ask a ufunc what it returns, for every mix of the element types covered.

    This is the one function of the package that needs NumPy: it calls the
    ufunc on a one-element array of each type, and on each Python number.
    That is `17 ** nin` calls, so a few milliseconds for a ufunc of two
    inputs and about a second for one of four.

    Args:
        ufunc: A `numpy.ufunc`, NumPy's or another library's, such as
            `scipy.special.erf`.

    Returns:
        The table, for `register_ufunc`.

    Raises:
        TypeError: When `ufunc` is not a ufunc.
        ValueError: When it is a generalized ufunc, with core axes in its
            signature, whose result is not element by element.
    """
    from . import _ask_numpy

    if not all(hasattr(ufunc, attribute) for attribute in ("nin", "nout", "signature", "reduce")):
        raise TypeError(f"not a ufunc: {ufunc!r}")
    if ufunc.signature is not None:
        raise ValueError(f"{ufunc.__name__} is a generalized ufunc ({ufunc.signature}); its table is not by element")
    methods = _ask_numpy.method_cells(ufunc) if (ufunc.nin, ufunc.nout) == (2, 1) else ""
    return UfuncTable(ufunc.nin, ufunc.nout, _ask_numpy.call_cells(ufunc), methods)


def register_ufunc(name: str, table: UfuncTable, replace: bool = False) -> None:
    """Make `ufunc_dtype`, `ufunc_dtypes`, `ufunc_arity` and `ufunc_method_dtype` answer for a ufunc.

    The registry is one for the process. A registered name is dotted, as
    `"scipy.special.erf"`, so that it never meets one of NumPy's names,
    which are bare.

    Args:
        name: The name to answer under, with at least one dot.
        table: What the ufunc returns, from `ufunc_table`.
        replace: Whether to replace a table already registered under the name.

    Raises:
        ValueError: When the name has no dot, is registered already and
            `replace` is false, or the table does not fit its number of
            inputs or the inputs of this version.

    Example:
        >>> import numpy as np
        >>> from shaperules import dtypes
        >>> dtypes.register_ufunc("mylib.hypot", dtypes.ufunc_table(np.hypot))
        >>> dtypes.ufunc_dtype("mylib.hypot", "float32", "int8").value
        'float32'
        >>> dtypes.unregister_ufunc("mylib.hypot")
    """
    if "." not in name.strip("."):
        raise ValueError(f"a registered ufunc has a dotted name, such as 'scipy.special.erf': {name!r}")
    if name in _REGISTERED and not replace:
        raise ValueError(f"a ufunc is registered as {name!r} already; pass replace=True to replace it")
    if table.inputs != _tables.INPUTS:
        raise ValueError("the table was built for other inputs; build it again with ufunc_table")
    if table.nin < 1 or table.nout < 1 or len(table.cells) != table.nout * len(table.inputs) ** table.nin:
        raise ValueError(f"the table does not fit a ufunc of {table.nin} inputs and {table.nout} outputs")
    if table.methods and ((table.nin, table.nout) != (2, 1) or len(table.methods) != len(DTYPES)):
        raise ValueError("the table's methods are for a ufunc of two inputs and one output, one per element type")
    _REGISTERED[name] = table
    _UFUNC_ANSWERS.clear()


def unregister_ufunc(name: str) -> None:
    """Forget a ufunc registered with `register_ufunc`.

    Args:
        name: The name it was registered under.

    Raises:
        KeyError: When no ufunc is registered under the name.
    """
    del _REGISTERED[name]
    _UFUNC_ANSWERS.clear()


_REGISTERED: dict[str, UfuncTable] = {}


def ufunc_names() -> tuple[str, ...]:
    """The ufuncs `ufunc_dtypes` knows: NumPy's, under every public name, and those registered.

    Returns:
        The names, sorted.
    """
    return tuple(sorted({**_tables.UNARY, **_tables.BINARY, **_REGISTERED}))


def ufunc_arity(name: str) -> tuple[int, int] | None:
    """How many inputs and outputs a ufunc has.

    Args:
        name: The ufunc's NumPy name.

    Returns:
        `(inputs, outputs)`: `(2, 1)` for `"add"`, `(1, 2)` for
        `"modf"`. None when the ufunc is not covered.

    Example:
        >>> from shaperules.dtypes import ufunc_arity
        >>> ufunc_arity("add"), ufunc_arity("sqrt"), ufunc_arity("divmod")
        ((2, 1), (1, 1), (2, 2))
        >>> ufunc_arity("matmul") is None
        True
    """
    if name in _tables.UNARY:
        return 1, _tables.UNARY[name][0]
    if name in _tables.BINARY:
        return 2, _tables.BINARY[name][0]
    registered = _REGISTERED.get(name)
    if registered is not None:
        return registered.nin, registered.nout
    return None


def ufunc_dtypes(name: str, *operands: DTypeLike) -> Outcome[tuple[str, ...]]:
    """The element types a ufunc returns for its operands, one per output.

    Args:
        name: The ufunc's NumPy name: `"add"`, `"sqrt"`, `"arctan2"`, `"divmod"`.
        *operands: The element type of each input: one or two, as the
            ufunc takes. A Python number is written as itself (`300`) or
            as its type (`int`).

    Returns:
        The result types, a tuple even for one output. `Refused`, raising
        `TypeError`, when NumPy has no loop for these types (`np.floor` of
        a complex array, `np.subtract` of two boolean arrays). `Refused`
        for a Python int NumPy raises for: `OverflowError` when it does
        not fit (`np.uint8(1) + 300`), `ValueError` for an integer to a
        negative integer power. `Unknown` when the ufunc or a type is not
        covered, and for the type `int` where some value would change the
        answer, likely the answer for a small one.

    Raises:
        ValueError: When the number of operands is not what the ufunc takes.
    """
    if name in _tables.UNARY:
        arity, (nout, cells) = 1, _tables.UNARY[name]
    elif name in _tables.BINARY:
        arity, (nout, cells) = 2, _tables.BINARY[name]
    elif name in _REGISTERED:
        registered = _REGISTERED[name]
        arity, nout, cells = registered.nin, registered.nout, registered.cells
    else:
        return Unknown(f"ufunc {name!r} is not covered")
    if len(operands) != arity:
        raise ValueError(f"{name} takes {arity} operand{'s' if arity > 1 else ''}, {len(operands)} given")
    position = 0
    ints = False
    for operand in operands:
        key = _input_key(operand)
        if key is None:
            return Unknown(f"element type {operand!r} is not covered")
        ints = ints or key == _PY_INT
        position = position * len(_tables.INPUTS) + _INPUT_INDEX[key]
    cell = cells[position * nout:(position + 1) * nout]
    answer = _decode(cell, f"{name} has no loop for {_listing(operands)}")
    if not ints or isinstance(answer, Unknown):
        return answer
    return _by_value(name, nout, position, operands, answer)


def _by_value(
    name: str, nout: int, position: int, operands: tuple[DTypeLike, ...], answer: Known[tuple[str, ...]] | Refused
) -> Outcome[tuple[str, ...]]:
    """The answer of a ufunc with a Python int among its operands, by the int's value.

    Each Python int operand has a profile: the cells NumPy gives at each of
    `INT_PROBES`, with the other operands as in the tables and another
    Python int as 2. A value gives its cell. The type `int` gives the one
    cell of a profile that has one, and leaves the answer in doubt otherwise.
    With several, an error one of them meets is the answer.
    """
    chars = _tables.INT_CELLS.get(name)
    if chars is None:
        return Unknown(f"{name} is registered; what a Python int gives by its value is not tabulated", answer)
    slot = _int_slots(len(operands))[position]
    found: list[str] = []
    doubts: list[str] = []
    overflowing: list[int] = []
    for operand in operands:
        if _input_key(operand) != _PY_INT:
            continue
        profile = _tables.INT_PROFILES[_tables.PROFILE_CHARS.index(chars[slot])]
        slot += 1
        if type(operand) is int:
            cell = _cell_at(profile, nout, operand)
            if cell is None:
                return Unknown(f"what {name} does with the Python int {_spell(operand)} is not tabulated", answer)
            if cell[0] == _OVERFLOW:
                overflowing.append(operand)
            found.append(cell)
        elif profile == profile[:nout] * len(_tables.INT_PROBES):
            found.append(profile[:nout])
        else:
            doubts.append(profile)
    if not doubts:
        cell = _combine(found)
        if cell is None:
            return Unknown(f"what {name} does with the Python ints {_listing(operands)} is not tabulated", answer)
        return _value_answer(name, cell, operands, overflowing)
    errors = {cell for cell in found if _is_error(cell)}
    if len(errors) == 1:
        # A value meets an error that no value of the type `int` can change.
        (error,) = errors
        if all({cell for cell in _chunks(profile, nout) if _is_error(cell)} <= errors for profile in doubts):
            return _value_answer(name, error, operands, overflowing)
    small = [_cell_at(profile, nout, 1) for profile in doubts]
    likely: Known[tuple[str, ...]] | Refused | None = answer
    if found:
        cell = _combine([*found, *(cell for cell in small if cell is not None)])
        guess = None if cell is None else _value_answer(name, cell, operands, overflowing)
        likely = None if isinstance(guess, Unknown) else guess
    others = sorted(
        {_describe(cell) for profile, usual in zip(doubts, small, strict=True) for cell in _chunks(profile, nout)}
        - {_describe(cell) for cell in small if cell is not None}
    )
    reason = f"{name} with a Python int depends on its value: some give {', '.join(others)}; pass the value"
    return Unknown(reason, likely)


def _value_answer(
    name: str, cell: str, operands: tuple[DTypeLike, ...], overflowing: list[int]
) -> Outcome[tuple[str, ...]]:
    if cell[0] == _OVERFLOW:
        if overflowing:
            which = " and ".join(_the(value) for value in overflowing)
            verb = "do" if len(overflowing) > 1 else "does"
        else:
            which, verb = "a Python int", "does"
        return refused("int-overflow", f"{name}: {which} {verb} not fit the type NumPy casts it to", "OverflowError")
    if cell[0] == _NEGATIVE_POWER:
        return refused("negative-power", f"{name}: integers to negative integer powers are not allowed", "ValueError")
    return _decode(cell, f"{name} has no loop for {_listing(operands)}")


def _is_error(cell: str) -> bool:
    return cell[0] in (_OVERFLOW, _NEGATIVE_POWER, "!")


def _combine(cells: list[str]) -> str | None:
    """The cell of several Python ints from each one's: an error any meets, or the one they agree on."""
    errors = {cell for cell in cells if _is_error(cell)}
    if len(errors) > 1:
        return None
    if errors:
        return errors.pop()
    return cells[0] if len(set(cells)) == 1 else None


def _chunks(profile: str, nout: int) -> set[str]:
    return {profile[i:i + nout] for i in range(0, len(profile), nout)}


def _cell_at(profile: str, nout: int, value: int) -> str | None:
    """The cell of a profile for a value: at a probe, or between two that agree."""
    probes = _tables.INT_PROBES
    i = bisect_left(probes, value)
    if i < len(probes) and probes[i] == value:
        return profile[i * nout:(i + 1) * nout]
    # Below the first probe or above the last, a value is as far out of
    # every type's range as that probe.
    if i == 0:
        return profile[:nout]
    if i == len(probes):
        return profile[-nout:]
    below, above = profile[(i - 1) * nout:i * nout], profile[i * nout:(i + 1) * nout]
    return below if below == above else None


@cache
def _int_slots(nin: int) -> tuple[int, ...]:
    """For each combination of inputs, how many Python ints the combinations before it hold."""
    out = []
    total = 0
    for combination in itertools.product(range(len(_tables.INPUTS)), repeat=nin):
        out.append(total)
        total += combination.count(_INPUT_INDEX[_PY_INT])
    return tuple(out)


def _describe(cell: str) -> str:
    if cell[0] == _OVERFLOW:
        return "OverflowError"
    if cell[0] == _NEGATIVE_POWER:
        return "ValueError"
    if cell[0] == "!":
        return "TypeError"
    names = [_CODE_NAMES.get(code) for code in cell]
    if any(name is None for name in names):
        return "a type not covered"
    return ", ".join(names)  # type: ignore[arg-type]


def ufunc_dtype(name: str, *operands: DTypeLike) -> Outcome[str]:
    """The element type of a ufunc's first output.

    The convenient form of `ufunc_dtypes` for the ufuncs with one output,
    which is nearly all of them.

    Args:
        name: The ufunc's NumPy name.
        *operands: The element type of each input.

    Returns:
        The result type, with the same three answers as `ufunc_dtypes`.

    Example:
        >>> from shaperules import ufunc_dtype
        >>> ufunc_dtype("true_divide", "int32", "int32").value
        'float64'
        >>> ufunc_dtype("sqrt", "int8").value
        'float16'
    """
    names = all(type(operand) is str for operand in operands)
    if names:
        cached = _UFUNC_ANSWERS.get((name, operands))
        if cached is not None:
            return cached
    answer = _one(ufunc_dtypes(name, *operands))
    if names and len(_UFUNC_ANSWERS) < _UFUNC_ANSWERS_MAX:
        _UFUNC_ANSWERS[(name, operands)] = answer
    return answer


# `ufunc_dtype`'s answers for operands written as names, the fast path: one
# lookup after the first call. Only names are kept, so no two keys that
# compare equal stand for different operands (as `1` and `True` would).
_UFUNC_ANSWERS: dict[tuple[str, tuple[object, ...]], Outcome[str]] = {}
_UFUNC_ANSWERS_MAX = 1 << 16


def reduction_names() -> tuple[str, ...]:
    """The reductions `reduce_dtype` knows.

    Returns:
        The names, sorted.
    """
    return tuple(sorted(_tables.REDUCTIONS))


def reduce_dtype(name: str, dtype: DTypeLike) -> Outcome[str]:
    """The element type a reduction or a running total returns.

    Args:
        name: The NumPy function: `"sum"`, `"mean"`, `"std"`, `"max"`,
            `"argmax"`, `"cumsum"`, `"any"`, and the others of
            `reduction_names()`.
        dtype: The element type of the operand.

    Returns:
        The result type, for the function's default arguments (no
        `dtype=`). `Refused`, raising `TypeError`, where NumPy refuses
        the type (`np.ptp` of booleans).

    Example:
        >>> from shaperules import reduce_dtype
        >>> reduce_dtype("sum", "int8").value
        'int64'
        >>> reduce_dtype("mean", "float32").value
        'float32'
    """
    cells = _tables.REDUCTIONS.get(name)
    if cells is None:
        return Unknown(f"reduction {name!r} is not covered")
    key = canonical(dtype)
    if not isinstance(key, str):
        return Unknown(f"element type {dtype!r} is not covered")
    return _one(_decode(cells[DTYPES.index(key)], f"{name} is not defined for {key}"))


def ufunc_method_dtype(name: str, dtype: DTypeLike) -> Outcome[str]:
    """The element type of `ufunc.reduce`, `ufunc.accumulate` and `ufunc.reduceat`.

    The three agree for every ufunc and element type covered. They are
    not the result of one call of the ufunc: `np.add.reduce` of an int8
    array is int64, as `np.sum` is, where `np.add` of two int8 arrays is
    int8. And a ufunc whose result is another type than its operands
    cannot be reduced: `np.less.reduce` of an int array raises.

    Args:
        name: The NumPy name of a ufunc of two inputs and one output.
        dtype: The element type of the array.

    Returns:
        The result type, for the method's default arguments (no
        `dtype=`). `Refused`, raising `TypeError`, where NumPy has no
        such reduction.

    Example:
        >>> from shaperules.dtypes import ufunc_method_dtype
        >>> ufunc_method_dtype("add", "int8").value
        'int64'
        >>> ufunc_method_dtype("maximum", "int8").value
        'int8'
        >>> ufunc_method_dtype("less", "int8").refusal.raises
        'TypeError'
    """
    cells = _tables.UFUNC_METHODS.get(name)
    if cells is None and name in _REGISTERED:
        cells = _REGISTERED[name].methods or None
    if cells is None:
        return Unknown(f"ufunc {name!r} has no reduction that is covered")
    key = canonical(dtype)
    if not isinstance(key, str):
        return Unknown(f"element type {dtype!r} is not covered")
    return _one(_decode(cells[DTYPES.index(key)], f"{name}.reduce has no loop for {key}"))


def product_names() -> tuple[str, ...]:
    """The products `product_dtype` knows.

    Returns:
        The names, sorted: `dot`, `inner`, `matmul`, `outer`, `tensordot`, `vecdot`.
    """
    return tuple(sorted(_tables.PRODUCTS))


def product_dtype(name: str, a: DTypeLike, b: DTypeLike) -> Outcome[str]:
    """The element type of a product: `matmul`, `dot`, `vecdot`, `inner`, `outer`, `tensordot`.

    These are not element-wise, so `ufunc_dtype` does not answer for
    them, `matmul` and `vecdot` included. The answer does not depend on
    the shapes, and it is read from a table generated from NumPy.

    A Python number is not weak here as it is for a ufunc: it is the array
    `np.asarray` makes of it. `np.dot` of an int8 array and a Python int is
    int64, where `np.multiply` is int8; for an int from `2**63` it is
    float64, with the int as uint64.

    Args:
        name: The NumPy function: one of `product_names()`.
        a: The element type of the first operand.
        b: The element type of the second.

    Returns:
        The result type. `Refused`, raising `ValueError`, for a Python
        number given to `matmul` or `vecdot`, which take no operand
        without axes, and `OverflowError` before that for a Python int
        that does not fit the other's type, as for `ufunc_dtype("add")`.
        `Unknown` when the function or a type is not covered, and for the
        type `int`, likely the answer for an int that fits int64.

    Example:
        >>> from shaperules import product_dtype
        >>> product_dtype("matmul", "int8", "uint8").value
        'int16'
        >>> product_dtype("dot", "int8", int).value
        'int64'
    """
    cells = _tables.PRODUCTS.get(name)
    if cells is None:
        return Unknown(f"product {name!r} is not covered")
    keys = [_input_key(a), _input_key(b)]
    for operand, key in zip((a, b), keys, strict=True):
        if key is None:
            return Unknown(f"element type {operand!r} is not covered")
    if name in ("matmul", "vecdot") and any(key in _WEAK_NAMES.values() for key in keys):
        which = 0 if keys[0] in _WEAK_NAMES.values() else 1
        scalar = refused(f"{name}-scalar", f"{name}: operand {which} is a Python number, which has no axes")
        if _PY_INT not in keys:
            return scalar
        # Both are ufuncs: before the axes, NumPy casts a Python int as `add`
        # does, and raises if it does not fit.
        cast = ufunc_dtypes("add", a, b)
        if isinstance(cast, Refused) and cast.refusal.raises == "OverflowError":
            return refused("int-overflow", name + cast.refusal.message.removeprefix("add"), "OverflowError")
        if isinstance(cast, Unknown):
            return Unknown(cast.reason.replace("add", name, 1), scalar)
        return scalar
    assert keys[0] is not None and keys[1] is not None
    message = f"{name} has no loop for {_listing((a, b))}"
    doubt = None
    for i, operand in enumerate((a, b)):
        if keys[i] != _PY_INT:
            continue
        lone = _lone_int(operand)
        if isinstance(lone, Known):
            keys[i] = lone.value
        elif type(operand) is int:
            return lone
        else:
            doubt = "a Python int is int64, or uint64 or an object from 2**63; pass the value"
    cell = cells[_INPUT_INDEX[keys[0]] * len(_tables.INPUTS) + _INPUT_INDEX[keys[1]]]
    answer = _one(_decode(cell, message))
    if doubt is not None and not isinstance(answer, Unknown):
        return Unknown(doubt, answer)
    return answer


def _one(answer: Outcome[tuple[str, ...]]) -> Outcome[str]:
    if isinstance(answer, Known):
        return Known(answer.value[0])
    if isinstance(answer, Unknown) and isinstance(answer.likely, Known):
        return Unknown(answer.reason, Known(answer.likely.value[0]))
    return answer  # type: ignore[return-value]


def _input_key(operand: DTypeLike) -> str | None:
    value = _VALUE_KEYS.get(type(operand))
    if value is not None:
        return value
    name = canonical(operand)
    if isinstance(name, type):
        return _WEAK_NAMES[name]
    return name


def _decode(cell: str, message: str) -> Outcome[tuple[str, ...]]:
    if "!" in cell:
        return refused("no-loop", message, "TypeError")
    names = tuple(_CODE_NAMES.get(code) for code in cell)
    if any(name is None for name in names):
        return Unknown("the result is not one of the element types covered")
    return Known(names)  # type: ignore[arg-type]


def _spell(value: int) -> str:
    """A Python int in a list of operands: itself, or its size when it is long."""
    if value.bit_length() <= 64:
        return str(value)
    return f"{'negative ' if value < 0 else ''}int of {value.bit_length()} bits"


def _the(value: int) -> str:
    """A Python int in a sentence."""
    if value.bit_length() <= 64:
        return f"the Python int {value}"
    return f"a {'negative ' if value < 0 else ''}Python int of {value.bit_length()} bits"


def _listing(operands: Iterable[DTypeLike]) -> str:
    out = []
    for operand in operands:
        if type(operand) is int:
            out.append(_spell(operand))
            continue
        if type(operand) in (float, complex):
            out.append(repr(operand))
            continue
        name = canonical(operand)
        out.append(name.__name__ if isinstance(name, type) else str(name))
    return ", ".join(out)

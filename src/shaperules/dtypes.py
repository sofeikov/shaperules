"""Element types: what NumPy promotes two of them to, and what each function returns.

An element type is written by its NumPy name, `"float32"`, `"int64"`,
`"bool"`. Fourteen are covered: `bool`, the four signed and four unsigned
integers, `float16` to `float64`, `complex64` and `complex128`. A Python
number among the operands is written as itself, `300`, or as its type,
`int`, `float` or `complex`: under NumPy's promotion rules (NEP 50) it
takes the element type of the array it meets, within its kind.

Every answer is read from tables that were asked of NumPy itself: what a
ufunc or a reduction returns (`shaperules._tables`), and the promotion of
two types, `can_cast` and a Python number beside an array
(`shaperules._libraries.numpy_types`). The promotion of several types is
the promotion of two folded, by kind from the highest. The tests ask
again on the NumPy they run with.

The rules (`result_type`, `can_cast`, `ufunc_dtype` and the others) read
the tables of the library they answer for, NumPy unless a caller sets
another; `DTYPE_INFO`, `WEAK_DEFAULT`, `canonical` and the `promote`
functions stay NumPy's, and `Library.dtypes` has the same names for a
library.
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
its value in NumPy.

Each library judges a Python number by its value in its own way, and each
has its own tables of it, generated from the library: torch wraps any int
from `-2**63` to `2**64 - 1` and checks the exponent of `pow` against the
base's type, a Python float included; JAX takes an int of its default
integer's range, whatever the array beside it. A refusal by value that is
neither an overflow nor a negative power has the kind `int-value`.
"""
from __future__ import annotations

import itertools
import math
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal, TypeAlias

from . import _tables
from ._context import LIBRARY
from ._libraries import NUMPY, Library, codes
from ._libraries.elements import Dtypes
from ._libraries.records import ComplexValues, ElementTypes, FloatValues, IntValues
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused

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
_NUMPY: Dtypes = NUMPY.dtypes

# A Python number given as itself: its input in the tables. Only these exact
# types: a subclass, as `np.float64` is of `float`, is not a Python number.
_VALUE_KEYS: dict[type, str] = {bool: "bool", int: "py:int", float: "py:float", complex: "py:complex"}
_PY_INT = "py:int"
_CLASS_OF = {code: name for name, code in codes.ERRORS.items()}
_OVERFLOW = "O"
# The Python numbers judged by value: the table of each in a library's `ElementTypes`, its word in a
# message, and the value the tables stand for it by.
_NUMBERS = {"py:int": "int_values", "py:float": "float_values", "py:complex": "complex_values"}
_WORDS = {"py:int": "int", "py:float": "float", "py:complex": "complex"}
_SMALL: dict[str, Any] = {"py:int": 1, "py:float": 1.0, "py:complex": 1j}
_POWERS = frozenset({"power", "pow", "float_power"})
_TITLES = {"numpy": "NumPy", "jax": "JAX"}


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
        It is read from a table generated from NumPy's own `result_type`.
    """
    return _PAIRS.get((a, b))


def promote_all(names: Iterable[str]) -> str | None:
    """The element type several arrays promote to: `numpy.result_type` of their dtypes.

    `promote` folded pair by pair over the types sorted by kind, complex
    first, then float, the integers and bool. This is the smallest type
    every operand casts to safely, and it equals NumPy's answer on every
    set of the fourteen types. Folding in the order given gives a wider
    answer for some mixes: `int8`, `uint8` and `float16` promote to
    `float16`, while `int8` with `uint8` is already `int16`, which with
    `float16` would be `float32`.

    It is NumPy's whatever the library; `result_type` folds as the
    library's `promotion` says.

    Args:
        names: The names of the element types, at least one.

    Returns:
        The promoted name, or None when one is not covered or none is given.
    """
    listed = list(names)
    if not listed or any(name not in _RANK for name in listed):
        return None
    listed.sort(key=_RANK.__getitem__)
    result = listed[0]
    for name in listed[1:]:
        result = _PAIRS[result, name]
    return result


_PAIRS: dict[tuple[str, str], str] = dict(_NUMPY.pairs)
"""NumPy's promotion of every two types, from its generated table: read by `promote` and the fold."""
_RANK: dict[str, int] = dict(_NUMPY.rank)
_WEAK_OF: dict[tuple[type, str], str] = dict(_NUMPY.weak_of)


def promote_weak(scalar: type, strong: str) -> str | None:
    """The element type of an array combined with a Python number.

    Args:
        scalar: The Python type of the number: `bool`, `int`, `float` or `complex`.
        strong: The name of the array's element type.

    Returns:
        The promoted name, or None when either is not covered. The number
        keeps the array's type within its kind (`float32` with a Python
        float stays `float32`) and lifts it across kinds (`int8` with a
        Python float is `float64`). It is read from a table generated from
        NumPy's own `result_type`.
    """
    return _WEAK_OF.get((scalar, strong))


def result_type(*operands: DTypeLike) -> Outcome[str]:
    """The element type the operands promote to: `numpy.result_type`.

    NumPy does not look at the value of a Python number beside an array:
    `np.result_type(np.uint8, 300)` is `uint8`, though `np.uint8(1) + 300`
    raises (`ufunc_dtype` says so). Nor beside another Python number: two
    of them give their default type. One Python int alone is the type
    `np.asarray` gives it.

    Another library's answer for a Python int is read from its own table by
    value. JAX's `result_type` never looks at the value either. torch's
    refuses an int outside `-2**63` to `2**64 - 1` (`int-overflow`), and one
    from `2**63` beside `bool` or another Python number, which it reads as
    a `uint64` (`int-value`). One Python int alone is the type of the array
    the library makes of it: under torch `int-value` outside `int64`, from
    `torch.tensor`, and under JAX `int-overflow` outside its default
    integer, from `jnp.asarray`.

    Args:
        *operands: Element types of arrays, and Python numbers, as
            themselves or as their types.

    Returns:
        The promoted name. `Unknown` when an operand is not one of the
        types covered. With Python numbers alone the answer is their
        default type (`int64`, `float64`, `complex128`), except for a
        Python int alone: `int64`, `uint64` from `2**63`, and an object
        array, which is not covered, from `2**64`. Given as the type
        `int`, that one is `Unknown`, likely `int64`. Under another
        library, `Refused` for a Python int it refuses by its value, and
        `Unknown` for the type `int` where some value is refused, likely
        the answer for a small one.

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
    library = LIBRARY.get()
    dtypes = library.dtypes
    ints = library.types.int_values
    if len(operands) == 1 and (type(operands[0]) is int or operands[0] is int):
        # A Python int alone, as itself or as its type.
        return _lone_int(operands[0], library, ints) if ints is not None else _lone_int_in_doubt(library)
    strong: list[str] = []
    weak: list[type] = []
    for operand in operands:
        name = dtypes.canonical(type(operand) if type(operand) in _VALUE_KEYS else operand)
        if name is None:
            return Unknown(f"element type {operand!r} is not covered")
        if isinstance(name, type):
            weak.append(name)
        else:
            strong.append(name)
    answer: Known[str] | Refused
    folded: str | None = None
    if not strong:
        top = max(weak, key=(int, float, complex).index)
        answer = Known(dtypes.WEAK_DEFAULT[top])
    else:
        result = folded = dtypes.fold(strong)
        for scalar in weak:
            if result is None:
                break
            result = dtypes.promote_weak(scalar, result)
        if result is None:
            answer = refused(
                "no-promotion", f"{library.name} promotes no type from {_listing(operands, dtypes)}", "TypeError"
            )
        else:
            answer = Known(result)
    if int not in weak:
        return answer
    if ints is None:
        return Unknown(f"what {library.name} does with a Python int by its value is not tabulated", answer)
    if strong and folded is None:
        return answer
    return _result_type_by_value(operands, folded, weak, answer, library, ints)


def _result_type_by_value(
    operands: tuple[DTypeLike, ...],
    folded: str | None,
    weak: list[type],
    answer: Known[str] | Refused,
    library: Library,
    ints: IntValues,
) -> Outcome[str]:
    """`result_type` with a Python int among several operands, by the int's value.

    Each Python int has a profile: what the library's `result_type` gives
    at each probe for the int beside one other operand, another Python int
    being 2. The other operand is the type the arrays promote to, or with
    no array the highest of the other Python numbers. NumPy's and JAX's
    never change by the value; torch's refuses some.
    """
    types = library.types
    if folded is not None:
        other = folded
    else:
        rest = list(weak)
        rest.remove(int)
        other = _WEAK_NAMES[max(rest, key=(int, float, complex).index)]
    profile = ints.profile(ints.result_type[types.input_index[other]])
    small = _cell_at(ints.probes, profile, 1, 1)
    assert small is not None
    if profile == small * len(ints.probes):
        # No value changes the answer, as under NumPy and JAX.
        return answer
    if len(operands) > 2:
        # The profile is of the int beside one operand: what a value does among several was never asked.
        reason = f"what result_type does with a Python int by its value among {len(operands)} operands is not tabulated"
        return Unknown(reason, answer)
    changed: list[tuple[int, str]] = []
    doubt = False
    for operand in operands:
        if operand is int:
            doubt = True
        elif type(operand) is int:
            cell = _cell_at(ints.probes, profile, 1, operand)
            if cell is None or (cell != small and cell not in codes.REFUSALS):
                # Another type by the value: none of the libraries measured gives one here.
                return Unknown(f"what result_type gives for {_the(operand)} is not tabulated", answer)
            if cell != small:
                changed.append((operand, cell))
    errors = {cell for _, cell in changed}
    found: Known[str] | Refused = answer
    if errors:
        # As `_combine` has it for a ufunc: an error of one int was found with the other small, and is
        # the answer beside another that changes the cell, or may, only where it is an `OverflowError`.
        theirs = {cell for cell in profile if cell in codes.REFUSALS} if doubt else set()
        alone = len(changed) == 1 and not doubt
        if len(errors) > 1 or not (alone or (errors == {_OVERFLOW} and theirs <= errors)):
            reason = f"what result_type does with the Python ints {_listing(operands, library.dtypes)} is not tabulated"
            return Unknown(reason)
        (error,) = errors
        culprits = [value for value, cell in changed if cell == error]
        return Refused(_value_refusal("result_type", error, operands, culprits, library))
    if doubt:
        some = ", ".join(sorted({_describe(cell) for cell in profile} - {_describe(small)}))
        return Unknown(f"result_type with a Python int depends on its value: some give {some}; pass the value", found)
    return found


def _lone_int_in_doubt(library: Library) -> Outcome[str]:
    """One Python int, for a library whose ints are not tabulated by value: likely its default integer."""
    default = library.dtypes.WEAK_DEFAULT[int]
    reason = f"a small Python int alone is {default} in {library.name}; by its value it is not tabulated"
    return Unknown(reason, Known(default))


def _lone_int(operand: object, library: Library, ints: IntValues) -> Outcome[str]:
    """The element type of one Python int: that of the array the library makes of it, `np.asarray(value).dtype`.

    Read from the last profile of the library's `result_type` row. The
    words for NumPy's own are those it has always had.
    """
    profile = ints.profile(ints.result_type[-1])
    numpys = library.types is NUMPY.types
    title = _title(library)
    if type(operand) is not int:
        small = _cell_at(ints.probes, profile, 1, 1)
        assert small is not None
        likely = _one(_decode(small, "", library))
        if profile == profile[0] * len(ints.probes) or isinstance(likely, Unknown):
            return likely
        if numpys:
            reason = "a Python int alone is int64, or uint64 or an object from 2**63; pass the value"
        else:
            some = ", ".join(sorted({_describe(cell) for cell in profile} - {_describe(small)}))
            reason = f"a Python int alone depends on its value in {title}: some give {some}; pass the value"
        return Unknown(reason, likely)
    cell = _cell_at(ints.probes, profile, 1, operand)
    if cell is None:
        return Unknown(f"what {title} makes of {_the(operand)} alone is not tabulated")
    if cell in codes.REFUSALS:
        return Refused(_value_refusal("result_type", cell, (operand,), [operand], library))
    if cell == codes.OTHER:
        return _not_covered(operand, library)
    return _one(_decode(cell, "", library))


Casting: TypeAlias = Literal["no", "equiv", "safe", "same_kind", "unsafe"]
"""The `casting=` argument of `can_cast`: one of NumPy's casting rules."""

CASTINGS: tuple[Casting, ...] = ("no", "equiv", "safe", "same_kind", "unsafe")
"""NumPy's casting rules, from the strictest. Each allows every cast the stricter ones do."""


def can_cast(source: DTypeLike, target: DTypeLike, casting: Casting = "safe") -> Outcome[bool]:
    """Whether one element type casts to another under a casting rule: `numpy.can_cast(source, target, casting)`.

    Args:
        source: The element type cast from.
        target: The element type cast to.
        casting: The rule, as NumPy names it. `"no"` casts a type only to
            itself, and so does `"equiv"`, which differs from it only in
            byte order, which is not covered. `"safe"` casts to the same
            kind or a higher one, and no narrower. `"same_kind"` also
            casts within a kind, or to a higher one, at any width: the rule
            of a ufunc's `out=` and of the in-place operators, so `a += b`
            with `a` of ints and `b` of floats raises. `"unsafe"` casts
            anything.

    Returns:
        True when NumPy casts `source` to `target` under the rule. "safe"
        is not exact representability: `int64` casts safely to `float64`.
        `Unknown` when either is not one of the types covered, or is a
        Python number type, and for a rule that is not one of NumPy's. It
        is read from a table generated from NumPy's own `can_cast`;
        another library's is its own, not a consequence of its promotion.
        torch's `can_cast` takes no rule, so under torch the default is
        torch's own rule and the others answer `Unknown`. A type the
        library makes as another, such as `int64` in JAX's 32-bit mode, is
        `Unknown` too: its `can_cast` reads the name as given.

    Example:
        >>> from shaperules import can_cast
        >>> can_cast("int64", "int8", "same_kind").value, can_cast("float64", "int64", "same_kind").value
        (True, False)
    """
    library = LIBRARY.get()
    dtypes = library.dtypes
    if casting not in CASTINGS:
        return Unknown(f"can_cast: casting {casting!r} is not one of {', '.join(map(repr, CASTINGS))}")
    if casting not in dtypes.castings:
        return Unknown(f"can_cast: {library.name}'s can_cast takes no casting rule {casting!r}")
    a, b = dtypes.canonical(source), dtypes.canonical(target)
    if not isinstance(a, str) or not isinstance(b, str):
        return Unknown("element type is not covered")
    for given in (source, target):
        if dtypes.made_as_another(given):
            # JAX's 32-bit mode makes int64 as int32, but its can_cast reads the name as given.
            return Unknown(f"can_cast: {library.name} makes {given} as {dtypes.canonical(given)}, "
                           "and its can_cast of that name is not tabulated")
    rule = dtypes.cast_rule.get((a, b))
    return Known(rule is not None and rule <= CASTINGS.index(casting))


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

    This needs NumPy, as `functions.find_rule` does: it calls the ufunc on
    a one-element array of each type, and on each Python number.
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
        The names, sorted. For another library, its own: those registered
        answer only over NumPy's types.
    """
    types = LIBRARY.get().types
    return tuple(sorted({**types.unary, **types.binary, **_registered(types)}))


def _registered(types: ElementTypes) -> dict[str, UfuncTable]:
    """The ufuncs registered, for a library laid out over NumPy's inputs, which each was asked over."""
    return _REGISTERED if types.inputs == _tables.INPUTS else {}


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
    types = LIBRARY.get().types
    if name in types.unary:
        return 1, types.unary[name][0]
    if name in types.binary:
        return 2, types.binary[name][0]
    registered = _registered(types).get(name)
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
        answer, likely the answer for a small one. Under another library,
        `Refused` for a Python number it refuses by its value, with the
        class it raised: `int-overflow` for an int outside what it takes,
        `negative-power` for an integer to a negative integer power, and
        `int-value` for any other, such as torch's `pow` of an `int8`
        array to 128, or of a `float16` array to the Python float 1e300.
        The type `float` or `complex` is `Unknown` there too where some
        value would change the answer.

    Raises:
        ValueError: When the number of operands is not what the ufunc takes.
    """
    library = LIBRARY.get()
    types = library.types
    if name in types.unary:
        arity, (nout, cells) = 1, types.unary[name]
    elif name in types.binary:
        arity, (nout, cells) = 2, types.binary[name]
    elif name in _registered(types):
        registered = _REGISTERED[name]
        arity, nout, cells = registered.nin, registered.nout, registered.cells
    else:
        return Unknown(f"ufunc {name!r} is not covered")
    if len(operands) != arity:
        raise ValueError(f"{name} takes {arity} operand{'s' if arity > 1 else ''}, {len(operands)} given")
    if types is not NUMPY.types and any(type(operand) is bool for operand in operands):
        return _bool_value(library)
    position = 0
    numbers = False
    width = len(types.inputs)
    index = types.input_index
    for operand in operands:
        key = _input_key(operand, library.dtypes)
        if key is None:
            return Unknown(f"element type {operand!r} is not covered")
        numbers = numbers or key in _NUMBERS
        position = position * width + index[key]
    cell = cells[position * nout:(position + 1) * nout]
    answer = _decode(cell, f"{name} has no loop for {_listing(operands, library.dtypes)}", library)
    if not numbers or isinstance(answer, Unknown):
        return answer
    return _by_value(name, nout, position, cell, operands, answer, library)


def _by_value(
    name: str,
    nout: int,
    position: int,
    table: str,
    operands: tuple[DTypeLike, ...],
    answer: Known[tuple[str, ...]] | Refused,
    library: Library,
) -> Outcome[tuple[str, ...]]:
    """The answer of a ufunc with a Python number among its operands, by the number's value.

    Each Python int operand has a profile: the cells the library gives at
    each of `INT_PROBES`, with the other operands as in the tables and
    another Python int as 2. A value gives its cell. The type `int` gives
    the one cell of a profile that has one, and leaves the answer in doubt
    otherwise. With several, an error one of them meets is the answer.

    A Python float and a Python complex have a profile each too, at their
    own probes. One whose cell is the table's own, `table`, changes
    nothing, as every one of NumPy's and JAX's is.
    """
    types = library.types
    found: list[str] = []
    doubts: list[tuple[str, str, str]] = []
    given: list[tuple[Any, str]] = []
    taken: dict[str, int] = {}
    for operand in operands:
        key = _input_key(operand, library.dtypes)
        if key not in _NUMBERS:
            continue
        values: IntValues | FloatValues | ComplexValues | None = getattr(types, _NUMBERS[key])
        chars = None if values is None else values.cells.get(name)
        if values is None or chars is None:
            if key != _PY_INT:
                # Not tabulated by value: a float or a complex answers as its type.
                continue
            if values is None:
                return Unknown(f"what {library.name} does with a Python int by its value is not tabulated", answer)
            return Unknown(f"{name} is registered; what a Python int gives by its value is not tabulated", answer)
        slot = _slots(types.inputs, len(operands), key)[position] + taken.get(key, 0)
        taken[key] = taken.get(key, 0) + 1
        profile = values.profile(chars[slot])
        constant = profile == profile[:nout] * len(values.probes)
        if isinstance(operand, int | float | complex):
            # A value: its type is exactly one of the three, since its key is a Python number's.
            cell = profile[:nout] if constant else _CELL_AT[key](values.probes, profile, nout, operand)
            if cell is None:
                reason = f"what {name} does with the Python {_WORDS[key]} {_spell(operand)} is not tabulated"
                return Unknown(reason, answer)
            given.append((operand, cell))
        elif constant:
            cell = profile[:nout]
        else:
            small = _CELL_AT[key](values.probes, profile, nout, _SMALL[key])
            assert small is not None
            doubts.append((profile, small, _WORDS[key]))
            continue
        if key == _PY_INT or cell != table:
            found.append(cell)
    if not doubts:
        if not found:
            return answer
        cell = _combine(found, table)
        if cell is None:
            return Unknown(f"what {name} does with the Python {_plural(operands, library)} "
                           f"{_listing(operands, library.dtypes)} is not tabulated", answer)
        return _value_answer(name, cell, table, answer, operands, given, library)
    errors = {cell for cell in found if _is_error(cell)}
    if len(errors) == 1:
        # A value meets an error that no value of the type `int` can change.
        (error,) = errors
        theirs = {cell for profile, _, _ in doubts for cell in _chunks(profile, nout) if _is_error(cell)}
        if theirs <= errors and (not theirs or error[0] == _OVERFLOW):
            return _value_answer(name, error, table, answer, operands, given, library)
    likely: Known[tuple[str, ...]] | Refused | None = answer
    if found:
        cell = _combine([*found, *(small for _, small, _ in doubts)], table)
        guess = None if cell is None else _value_answer(name, cell, table, answer, operands, given, library)
        likely = None if isinstance(guess, Unknown) else guess
    others = sorted(
        {_describe(cell) for profile, _, _ in doubts for cell in _chunks(profile, nout)}
        - {_describe(small) for _, small, _ in doubts}
    )
    words = {word for _, _, word in doubts}
    word = words.pop() if len(words) == 1 else "number"
    reason = f"{name} with a Python {word} depends on its value: some give {', '.join(others)}; pass the value"
    return Unknown(reason, likely)


def _value_answer(
    name: str,
    cell: str,
    table: str,
    answer: Known[tuple[str, ...]] | Refused,
    operands: tuple[DTypeLike, ...],
    given: list[tuple[Any, str]],
    library: Library,
) -> Outcome[tuple[str, ...]]:
    """What a cell found by value says, by one rule for every library.

    The table's own cell is the table's answer. A cell of types is those
    types, and `#` is not covered. A refusal is `int-overflow` for an
    `OverflowError`, `negative-power` for an integer to a negative integer
    power, `no-loop` for a `TypeError`, and `int-value` for any other.
    """
    if cell == table:
        return answer
    if not _is_error(cell):
        return _decode(cell, "", library)
    return Refused(_value_refusal(name, cell, operands, [value for value, theirs in given if theirs == cell], library))


def _value_refusal(
    name: str, cell: str, operands: tuple[DTypeLike, ...], culprits: list[Any], library: Library
) -> Refusal:
    """The refusal of a call for a Python number's value, from the cell that holds what the library raised.

    `culprits` are the values whose cell it is, which the message names.

    Under NumPy the class is NumPy's, as the rules have always named it.
    Under a library with its own exceptions it is the class the library
    raised, as the cell records it, and the refusal says so
    (`Refusal.measured`).
    """
    measured = library.raises is not None
    raised = _measured_class(cell)
    dtypes = library.dtypes
    if cell[0] == _OVERFLOW:
        if culprits:
            which = " and ".join(_the(value) for value in culprits)
            verb = "do" if len(culprits) > 1 else "does"
        else:
            which, verb = "a Python int", "does"
        message = f"{name}: {which} {verb} not fit the type {_title(library)} casts it to"
        return Refusal("int-overflow", message, "OverflowError", measured=measured)
    if name in _POWERS and len(operands) == 2 and type(operands[1]) is int and operands[1] < 0:
        base = _input_key(operands[0], dtypes)
        if base == _PY_INT or (base is not None and base in dtypes.DTYPE_INFO and dtypes.DTYPE_INFO[base][0] in "biu"):
            message = f"{name}: integers to negative integer powers are not allowed"
            return Refusal("negative-power", message, raised if measured else "ValueError", measured=measured)
    if raised == "TypeError":
        message = f"{name} has no loop for {_listing(operands, dtypes)}"
        return Refusal("no-loop", message, "TypeError", measured=measured)
    which = " and ".join(_the(value) for value in culprits) if culprits else "a Python number of some value"
    message = f"{name}: {_title(library)} refuses {which} among {_listing(operands, dtypes)}"
    return Refusal("int-value", message, raised, measured=measured)


def _title(library: Library) -> str:
    """The library as a sentence names it."""
    return _TITLES.get(library.name, library.name)


def _plural(operands: tuple[DTypeLike, ...], library: Library) -> str:
    """The Python numbers among the operands, in a word: `ints` where each is one."""
    keys = {_input_key(operand, library.dtypes) for operand in operands} & set(_NUMBERS)
    return "ints" if keys == {_PY_INT} else "numbers"


def _is_error(cell: str) -> bool:
    return cell[0] in codes.REFUSALS


def _combine(cells: list[str], table: str) -> str | None:
    """The cell of several Python numbers from each one's, or None where the tables do not hold it.

    Each cell was found with the others small. One alone that is not the
    table's own, `table`, is the answer, and so is an `OverflowError`
    beside any type: a number that does not fit does not, whatever is
    beside it. Two that change the cell otherwise are the answer only
    where they agree on types: an error of one is for the other small, as
    torch's for 2**63 beside an int64, which two of 2**63 do not meet.
    """
    errors = {cell for cell in cells if _is_error(cell)}
    if len(errors) > 1:
        return None
    changed = [cell for cell in cells if cell != table]
    if errors and len(changed) > 1 and errors != {_OVERFLOW * len(table)}:
        return None
    if errors:
        return errors.pop()
    return cells[0] if len(set(cells)) == 1 else None


def _chunks(profile: str, nout: int) -> set[str]:
    return {profile[i:i + nout] for i in range(0, len(profile), nout)}


def _cell_at(probes: tuple[int, ...], profile: str, nout: int, value: int) -> str | None:
    """The cell of a profile for a value: at a probe, or between two that agree."""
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


def _same_float(a: float, b: float) -> bool:
    """Whether two floats are the same value: nan is nan, and -0.0 is not 0.0."""
    return (a == b and math.copysign(1.0, a) == math.copysign(1.0, b)) or (a != a and b != b)


def _float_cell_at(probes: tuple[float, ...], profile: str, nout: int, value: float) -> str | None:
    """The cell of a profile for a Python float: at a probe, or between two finite probes that agree.

    The probes are in order. An infinity and nan are looked up only at
    themselves, and a finite value beyond the outermost finite probe is
    between a probe and an infinity, so it has no cell.
    """
    below = above = None
    for i, probe in enumerate(probes):
        if _same_float(probe, value):
            return profile[i * nout:(i + 1) * nout]
        if not math.isfinite(probe) or not math.isfinite(value):
            continue
        if probe < value:
            below = i
        elif probe > value and above is None:
            above = i
    if below is None or above is None:
        return None
    low, high = profile[below * nout:(below + 1) * nout], profile[above * nout:(above + 1) * nout]
    return low if low == high else None


def _complex_cell_at(probes: tuple[complex, ...], profile: str, nout: int, value: complex) -> str | None:
    """The cell of a profile for a Python complex: only at a probe, since complex numbers have no order."""
    for i, probe in enumerate(probes):
        if _same_float(probe.real, value.real) and _same_float(probe.imag, value.imag):
            return profile[i * nout:(i + 1) * nout]
    return None


_CELL_AT: dict[str, Any] = {"py:int": _cell_at, "py:float": _float_cell_at, "py:complex": _complex_cell_at}
"""What looks a value up in a profile, by the Python number's input."""


@cache
def _slots(inputs: tuple[str, ...], nin: int, key: str = _PY_INT) -> tuple[int, ...]:
    """For each combination of inputs, how many operands of the input `key` the combinations before it hold."""
    out = []
    total = 0
    place = inputs.index(key)
    for combination in itertools.product(range(len(inputs)), repeat=nin):
        out.append(total)
        total += combination.count(place)
    return tuple(out)


def _describe(cell: str) -> str:
    if cell[0] in codes.REFUSALS:
        return _CLASS_OF.get(cell[0], "Exception")
    names = [codes.NAMES.get(code) for code in cell]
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
    for operand in operands:
        if type(operand) is not str:
            return _one(ufunc_dtypes(name, *operands))
    key = (name, operands, LIBRARY.get())
    cached = _UFUNC_ANSWERS.get(key)
    if cached is not None:
        return cached
    answer = _one(ufunc_dtypes(name, *operands))
    if len(_UFUNC_ANSWERS) < _UFUNC_ANSWERS_MAX:
        _UFUNC_ANSWERS[key] = answer
    return answer


# `ufunc_dtype`'s answers for operands written as names, the fast path: one
# lookup after the first call, for the library answered for. Only names are
# kept, so no two keys that compare equal stand for different operands (as
# `1` and `True` would).
_UFUNC_ANSWERS: dict[tuple[str, tuple[object, ...], Library], Outcome[str]] = {}
_UFUNC_ANSWERS_MAX = 1 << 16


def reduction_names() -> tuple[str, ...]:
    """The reductions `reduce_dtype` knows.

    Returns:
        The names, sorted.
    """
    return tuple(sorted(LIBRARY.get().types.reductions))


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
    library = LIBRARY.get()
    types = library.types
    cells = types.reductions.get(name)
    if cells is None:
        return Unknown(f"reduction {name!r} is not covered")
    key = library.dtypes.canonical(dtype)
    if not isinstance(key, str):
        return Unknown(f"element type {dtype!r} is not covered")
    return _one(_decode(cells[types.index[key]], f"{name} is not defined for {key}", library))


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
    library = LIBRARY.get()
    types = library.types
    cells = types.methods.get(name)
    if cells is None and name in _registered(types):
        cells = _REGISTERED[name].methods or None
    if cells is None:
        return Unknown(f"ufunc {name!r} has no reduction that is covered")
    key = library.dtypes.canonical(dtype)
    if not isinstance(key, str):
        return Unknown(f"element type {dtype!r} is not covered")
    return _one(_decode(cells[types.index[key]], f"{name}.reduce has no loop for {key}", library))


def product_names() -> tuple[str, ...]:
    """The products `product_dtype` knows.

    Returns:
        The names, sorted: `dot`, `inner`, `matmul`, `outer`, `tensordot`, `vecdot`.
    """
    return tuple(sorted(LIBRARY.get().types.products))


def product_dtype(name: str, a: DTypeLike, b: DTypeLike) -> Outcome[str]:
    """The element type of a product: `matmul`, `dot`, `vecdot`, `inner`, `outer`, `tensordot`.

    These are not element-wise, so `ufunc_dtype` does not answer for
    them, `matmul` and `vecdot` included. The answer does not depend on
    the shapes, and it is read from a table generated from NumPy.

    A Python number is not weak here as it is for a ufunc: it is the array
    `np.asarray` makes of it. `np.dot` of an int8 array and a Python int is
    int64, where `np.multiply` is int8; for an int from `2**63` it is
    float64, with the int as uint64.

    Another library's answer for a Python int is read from its own table by
    value: JAX keeps the int weak, and refuses one outside its default
    integer (`int-overflow`); torch's products take no Python number.

    Args:
        name: The NumPy function: one of `product_names()`.
        a: The element type of the first operand.
        b: The element type of the second.

    Returns:
        The result type. `Refused`, raising `ValueError`, for a Python
        number given to `matmul` or `vecdot`, `True` and `False` among
        them, which take no operand without axes, and `OverflowError` before that for a Python int
        that does not fit the other's type, as for `ufunc_dtype("add")`.
        `Unknown` when the function or a type is not covered, and for the
        type `int`, likely the answer for an int that fits int64.

    Example:
        >>> from shaperules import product_dtype
        >>> product_dtype("matmul", "int8", "uint8").value
        'int16'
        >>> product_dtype("dot", "int8", 5).value
        'int64'
    """
    library = LIBRARY.get()
    types = library.types
    cells = types.products.get(name)
    if cells is None:
        return Unknown(f"product {name!r} is not covered")
    keys = [_input_key(a, library.dtypes), _input_key(b, library.dtypes)]
    for operand, key in zip((a, b), keys, strict=True):
        if key is None:
            return Unknown(f"element type {operand!r} is not covered")
    index, width = types.input_index, len(types.inputs)
    # A Python bool given as itself is a value with no axes, as a Python int
    # is: its key is the bool array's, which the tables answer for.
    values = [type(operand) is bool for operand in (a, b)]
    if name in ("matmul", "vecdot") and any(values) and not any(key in _WEAK_NAMES.values() for key in keys):
        which = values.index(True)
        number = [_PY_INT if value else key for value, key in zip(values, keys, strict=True)]
        if types is not NUMPY.types and cells[index[number[0]] * width + index[number[1]]] == codes.REFUSED:  # type: ignore[index]
            # The library takes no Python number here at all, as torch, whose `TypeError` is not for the axes.
            return _bool_value(library)
        return refused(f"{name}-scalar", f"{name}: operand {which} is a Python bool, which has no axes")
    if types is not NUMPY.types and any(values):
        # But for that refusal, which each library was asked for, a Python bool is NumPy's reading alone.
        return _bool_value(library)
    cell = cells[index[keys[0]] * width + index[keys[1]]]  # type: ignore[index]
    if name in ("matmul", "vecdot") and cell == codes.OTHER and any(key in _WEAK_NAMES.values() for key in keys):
        # NumPy's table does not hold the `ValueError` its matmul and vecdot raise for a Python number.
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
    # The table holds what the library does with a Python number, its refusals included.
    found = _one(_decode(cell, f"{name} has no loop for {_listing((a, b), library.dtypes)}", library))
    if _PY_INT not in keys or isinstance(found, Unknown):
        return found
    ints = types.int_values
    chars = None if ints is None else ints.products.get(name)
    if ints is None or chars is None:
        return Unknown(f"what {library.name} does with a Python int by its value is not tabulated", found)
    return _product_by_value(name, (a, b), keys, cell, found, chars, library, ints)  # type: ignore[arg-type]


def _product_by_value(
    name: str,
    operands: tuple[DTypeLike, DTypeLike],
    keys: list[str],
    table: str,
    answer: Known[str] | Refused,
    chars: str,
    library: Library,
    ints: IntValues,
) -> Outcome[str]:
    """The answer of a product with a Python int among its operands, by the int's value.

    Each Python int operand has a profile, as for a ufunc: the product's
    cell at each probe, another Python int being 2. A cell that is the
    table's own, `table`, changes nothing.

    Two Python ints that each change the cell have no cell of their own.
    Where the library makes an array of each first, as NumPy does, the
    answer is the table's for the two arrays' types: that is read from the
    library's profile of an int alone, and taken only where it gives each
    int's own cell too.
    """
    types = library.types
    index, width = types.input_index, len(types.inputs)
    numpys = types is NUMPY.types
    slot = _slots(types.inputs, 2)[index[keys[0]] * width + index[keys[1]]]
    cells: list[tuple[int, str]] = []
    doubts: list[tuple[str, str]] = []
    for i, operand in enumerate(operands):
        if keys[i] != _PY_INT:
            continue
        profile = ints.profile(chars[slot])
        slot += 1
        if type(operand) is int:
            cell = _cell_at(ints.probes, profile, 1, operand)
            if cell is None:
                return Unknown(f"what {name} does with {_the(operand)} is not tabulated", answer)
            if cell == codes.OTHER != table:
                return _not_covered(operand, library)
            cells.append((i, cell))
        elif profile != profile[0] * len(ints.probes):
            small = _cell_at(ints.probes, profile, 1, 1)
            assert small is not None
            doubts.append((profile, small))
    changed = [(i, cell) for i, cell in cells if cell != table]
    errors = {cell for _, cell in changed if cell in codes.REFUSALS}
    found: Outcome[str]
    if len(errors) > 1:
        reason = f"what {name} does with the Python ints {_listing(operands, library.dtypes)} is not tabulated"
        return Unknown(reason, answer)
    if errors and (len(changed) > 1 or doubts) and errors != {_OVERFLOW}:
        # An error of one int was found with the other small: beside another that changes the cell,
        # or may, it is the answer only where it is an `OverflowError`, as `_combine` has it.
        reason = f"what {name} does with the Python ints {_listing(operands, library.dtypes)} is not tabulated"
        return Unknown(reason)
    if errors:
        (error,) = errors
        values = [operands[i] for i, cell in changed if cell == error]
        found = Refused(_value_refusal(name, error, operands, values, library))
    elif not changed:
        found = answer
    elif len(changed) == 1:
        found = _one(_decode(changed[0][1], "", library))
    else:
        found = _as_arrays(name, operands, keys, changed, library, ints)
    if isinstance(found, Unknown):
        return found
    if not doubts:
        return found
    if numpys:
        return Unknown("a Python int is int64, or uint64 or an object from 2**63; pass the value", found)
    others = sorted({_describe(cell) for profile, _ in doubts for cell in profile} - {_describe(s) for _, s in doubts})
    return Unknown(f"{name} with a Python int depends on its value: some give {', '.join(others)}; pass the value",
                   found)


def _as_arrays(
    name: str,
    operands: tuple[DTypeLike, DTypeLike],
    keys: list[str],
    changed: list[tuple[int, str]],
    library: Library,
    ints: IntValues,
) -> Outcome[str]:
    """A product of two Python ints that each change its cell: the table's cell for the arrays made of them.

    Only where the library's own cells say it makes an array of each: the
    cell of each int, beside the small one, is the table's for the type
    the library makes of that int alone.
    """
    types = library.types
    index, width = types.input_index, len(types.inputs)
    cells = types.products[name]
    alone = ints.profile(ints.result_type[-1])
    small = codes.NAMES.get(_cell_at(ints.probes, alone, 1, 2) or "")
    made: list[str] = []
    for i, cell in changed:
        value = operands[i]
        assert isinstance(value, int)
        name_of = codes.NAMES.get(_cell_at(ints.probes, alone, 1, value) or "")
        if name_of is None or small is None or name_of not in index:
            break
        pair = (name_of, small) if i == 0 else (small, name_of)
        if cells[index[pair[0]] * width + index[pair[1]]] != cell:
            break
        made.append(name_of)
    if len(made) < 2:
        return Unknown(f"what {name} does with the Python ints {_listing(operands, library.dtypes)} is not tabulated")
    return _one(_decode(cells[index[made[0]] * width + index[made[1]]],
                        f"{name} has no loop for {_listing(operands, library.dtypes)}", library))


def _bool_value(library: Library) -> Unknown[Any]:
    """The answer for a Python bool given as itself under a library other than NumPy.

    NumPy takes `True` as it takes an array of `bool`, and the tables
    answer for that. No other library was asked what it does with the
    value: torch's functions refuse a Python bool where they take a
    tensor of `bool`, and where they take one beside a tensor it is not
    by the tensor's cell.
    """
    return Unknown(f"what {_title(library)} does with a Python bool given as itself is not tabulated; "
                   "the type bool is an array of it")


def _not_covered(value: int, library: Library) -> Unknown[str]:
    """The answer for a Python int the library makes what is not an array of a type covered."""
    if library.types is NUMPY.types:
        return Unknown(f"NumPy holds {_the(value)} in an object array, which is not covered")
    return Unknown(f"what {_title(library)} makes of {_the(value)} is not one of the element types covered")


def _one(answer: Outcome[tuple[str, ...]]) -> Outcome[str]:
    if isinstance(answer, Known):
        return Known(answer.value[0])
    if isinstance(answer, Unknown) and isinstance(answer.likely, Known):
        return Unknown(answer.reason, Known(answer.likely.value[0]))
    return answer  # type: ignore[return-value]


def _input_key(operand: DTypeLike, dtypes: Dtypes) -> str | None:
    value = _VALUE_KEYS.get(type(operand))
    if value is not None:
        return value
    name = dtypes.canonical(operand)
    if isinstance(name, type):
        return _WEAK_NAMES[name]
    return name


def _decode(cell: str, message: str, library: Library) -> Outcome[tuple[str, ...]]:
    """A cell's answer.

    A call that raises is refused with `TypeError`, NumPy's class. Under a
    library with its own exceptions (`Library.raises`) the refusal names
    the class the library raised for these element types, as the cell
    records it, and says so (`Refusal.measured`).
    """
    if len(cell) == 1:
        name = codes.NAMES.get(cell)
        if name is not None:
            return Known((name,))
    names = tuple(codes.NAMES.get(code) for code in cell)
    if None not in names:
        return Known(names)  # type: ignore[arg-type]
    if any(code in codes.REFUSALS for code in cell):
        if library.raises is None:
            return refused("no-loop", message, "TypeError")
        return Refused(Refusal("no-loop", message, _measured_class(cell), measured=True))
    if codes.NONE in cell:
        return Unknown(f"{library.name} has no counterpart for this call")
    return Unknown("the result is not one of the element types covered")


def _measured_class(cell: str) -> str:
    """The class a library raised, as a cell records it: `Exception` for one `codes.ERRORS` does not name."""
    raised = {code for code in cell if code in codes.REFUSALS}
    code = raised.pop() if len(raised) == 1 else codes.OTHER_ERROR
    return _CLASS_OF.get(code, "Exception")


def _spell(value: int | float | complex) -> str:
    """A Python number in a list of operands: itself, or for a long int its size."""
    if not isinstance(value, int):
        return repr(value)
    if value.bit_length() <= 64:
        return str(value)
    return f"{'negative ' if value < 0 else ''}int of {value.bit_length()} bits"


def _the(value: int | float | complex) -> str:
    """A Python number in a sentence."""
    if not isinstance(value, int):
        return f"the Python {type(value).__name__} {value!r}"
    if value.bit_length() <= 64:
        return f"the Python int {value}"
    return f"a {'negative ' if value < 0 else ''}Python int of {value.bit_length()} bits"


def _listing(operands: Iterable[DTypeLike], dtypes: Dtypes = _NUMPY) -> str:
    out = []
    for operand in operands:
        if type(operand) is int:
            out.append(_spell(operand))
            continue
        if type(operand) in (float, complex):
            out.append(repr(operand))
            continue
        name = dtypes.canonical(operand)
        out.append(name.__name__ if isinstance(name, type) else str(name))
    return ", ".join(out)

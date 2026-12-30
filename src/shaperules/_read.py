"""The integer and target-shape arguments of the rules, read as NumPy reads them: axes, counts, sizes and positions.

One reader for every rule, so that one argument is read the same way wherever it is written (#125):

- A supported scalar integer is an exact `int`, or a NumPy integer scalar other than `np.uint64` and `np.timedelta64`
  (`is_scalar_int`).
- A bool is an exact Python `bool` (`is_bool`).
- A `NEW_SHAPE` target (`reshape`, `broadcast_to`, `like`) is read through one shared front-end (`read_target_shape`)
  checking `Functions.int_as_shape`, `Arguments.int32_arguments` (`past_int32`), negative text literals
  (`text_integer`), and negative integer literals.

Nothing here imports NumPy: NumPy types are cached once NumPy is already in `sys.modules`.
"""
from __future__ import annotations

import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from ._context import LIBRARY
from ._libraries.records import SeveralAxes
from .forms import PolyForm
from .outcome import Refused, refused
from .rules import Rule

if TYPE_CHECKING:
    import numpy as np

    _AxisInt: TypeAlias = int | np.integer[Any]
else:
    _AxisInt = int

C_INT = 2**31
"""Signed 32-bit integer bound: `[-2**31, 2**31 - 1]`."""

INTP = 2**63
"""Signed 64-bit integer bound: `[-2**63, 2**63 - 1]`."""


class _Numpy:
    """NumPy's types checked once NumPy is loaded."""

    loaded = False
    integer: type = type(None)
    unsignedinteger: type = type(None)
    timedelta64: type = type(None)
    dtype: type = type(None)
    generic: type = type(None)


def _numpy() -> type[_Numpy] | None:
    """NumPy's types, or None where NumPy is not loaded: then no value is a NumPy object."""
    if _Numpy.loaded:
        return _Numpy
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return None
    _Numpy.integer = numpy.integer
    _Numpy.unsignedinteger = numpy.unsignedinteger
    # `timedelta64` derives from `numpy.signedinteger`, and is no integer.
    _Numpy.timedelta64 = numpy.timedelta64
    _Numpy.dtype = numpy.dtype
    _Numpy.generic = numpy.generic
    _Numpy.loaded = True
    return _Numpy


def is_scalar_int(value: object) -> bool:
    """One supported integer: an exact `int`, or a NumPy integer scalar other than 64-bit unsigned and `timedelta64`."""
    if type(value) is int:
        return True
    numpy = _numpy()
    if numpy is None or not isinstance(value, numpy.integer) or isinstance(value, numpy.timedelta64):
        return False
    return not (isinstance(value, numpy.unsignedinteger) and value.itemsize >= 8)  # type: ignore[attr-defined]


def is_bool(value: object) -> bool:
    """Whether a value is an exact Python `bool`."""
    return type(value) is bool


def is_numpy_scalar(value: object) -> bool:
    """Whether a value is a NumPy scalar, such as `np.int64(2)`, rather than an array."""
    numpy = _numpy()
    return numpy is not None and isinstance(value, numpy.generic)


def casts() -> bool:
    """Whether the library reads counts and `diff` order through NumPy's conversions (`Arguments.numpy_casts`)."""
    return LIBRARY.get().arguments.numpy_casts


def is_one(value: object) -> bool:
    """Whether an argument is one supported scalar integer (or a bool, left for `integer` to refuse)."""
    return is_scalar_int(value) or type(value) is bool


def integer(value: object, what: str = "an axis") -> int:
    """One supported scalar integer argument: a bool or any other type is refused.

    Args:
        value: The argument.
        what: What the argument is, for the message.

    Raises:
        TypeError: When the value is a bool or not a supported scalar integer.
    """
    if type(value) is int:
        return value
    if type(value) is bool:
        raise TypeError(f"{what} is an integer, not bool")
    if is_scalar_int(value):
        return int(cast(Any, value))
    raise TypeError(f"{what} is an integer, not {type(value).__name__}")


def as_integer(value: object) -> object:
    """A supported scalar integer as an exact `int`, and any other value as it is: a bool is not one."""
    if type(value) is int:
        return value
    if is_scalar_int(value):
        return int(cast(Any, value))
    return value


def one_axis(rule: str, axis: object, *, allow_none: bool = True) -> Refused | None:
    """The refusal of several axes (or `None` when `allow_none` is False) where the library takes one, or None.

    NumPy, torch and JAX each raise `TypeError`: a tuple, a list or an
    array of axes is not an integer.
    """
    if (allow_none and axis is None) or is_one(axis):
        return None
    return refused("axis-not-integer", f"{rule} takes one axis, not {type(axis).__name__}", "TypeError")


def several_axes(rule: str, axis: object) -> Refused | None:
    """The refusal of a sequence of axes the library's `rule` does not take in that spelling, or None.

    NumPy's reductions written in C and `squeeze` take several axes only
    as a tuple, and `expand_dims` and `moveaxis` a tuple or a list: each
    raises `TypeError` for the spelling it does not take. Several axes are
    a tuple, a list or an array (the gate takes no other), and where a
    library hashes them (`SeveralAxes.STATIC`), a tuple alone
    (`_gate.narrowing`).
    """
    if axis is None or isinstance(axis, tuple) or is_one(axis):
        return None
    spelling = LIBRARY.get().arguments.several_axes.get(rule, SeveralAxes.ANY)
    if spelling is SeveralAxes.ANY:
        return None
    if isinstance(axis, list):
        if spelling is SeveralAxes.LIST:
            return None
        written = "a list"
    else:
        written = "an array"
    name = rule.removeprefix("reduce_shape:")
    taken = "a tuple" if spelling is SeveralAxes.TUPLE else "a tuple or a list"
    return refused("axis-not-integer", f"{name} takes several axes as {taken}, not {written}", "TypeError")


def element_kind(values: Iterable[object]) -> str:
    """The kind of the array NumPy makes of these values: `"i"`, `"u"`, `"b"`, `"f"`, `"c"`, `"S"` or `"O"`.

    NumPy 2 gives a Python int `int64`, or `uint64` from 2**63 to 2**64,
    or `object` past either; a Python bool `bool`; and promotes the rest:
    a bool with an integer is the integer, an unsigned integer with a
    signed one the signed one, unless the unsigned one is 64 bits, which
    makes a float. No value at all is a float. A size written as a name,
    such as `"k"`, counts as a signed integer.
    """
    kinds: set[str] = set()
    wide_unsigned = False
    for value in values:
        if is_bool(value):
            kinds.add("b")
        elif isinstance(value, int):
            # A subclass of `int` too: NumPy reads it by its value.
            if -INTP <= value < INTP:
                kinds.add("i")
            elif INTP <= value < 2 * INTP:
                kinds.add("u")
                wide_unsigned = True
            else:
                kinds.add("O")
        elif hasattr(value, "dtype"):
            dtype: Any = value.dtype
            kind = getattr(dtype, "kind", "O")
            kinds.add(kind)
            if kind == "u" and getattr(dtype, "itemsize", 0) == 8:
                wide_unsigned = True
        else:
            # A size such as `"k"` or a form is a count the rules read.
            kinds.add("i")
    for kind in ("O", "S", "c", "f"):
        if kind in kinds:
            return kind
    if "i" in kinds:
        return "f" if wide_unsigned else "i"
    if "u" in kinds:
        return "u"
    return "b" if "b" in kinds else "f"


@dataclass(frozen=True, slots=True)
class TargetShape:
    """A signed `NEW_SHAPE` target after front-end checks, with negative literals separated."""

    items: tuple[object, ...]
    """Normalized items (`text_integer` and `as_integer` applied; sizes and runs not yet parsed)."""
    negative: frozenset[int]
    """Positions in `items` holding a negative integer literal."""


def _is_one_size(value: object, *, text_as_one: bool = False) -> bool:
    """Whether a target shape argument is written as one size rather than a sequence of them.

    With `text_as_one`, so is a text of one size and no comma, `"n"` or `"(n)"`, as Python reads `n` and `(n)`. A run
    of axes, `"*B"`, stands for several sizes, and a text that is no size is left for `as_shape` to refuse.
    """
    from .dims import AnyDim, _formula, listed

    if isinstance(value, str):
        if not text_as_one or "," in value:
            return False
        parts = listed(value)
        if not parts or parts[0].startswith("*"):
            return False
        try:
            return parts[0] == "?" or _formula(parts[0]) is not None
        except ValueError:
            return False
    return isinstance(value, (AnyDim, PolyForm)) or is_one(value)


def target_items(value: object) -> tuple[object, ...]:
    """Unpack a `NEW_SHAPE` target into normalized items, resolving `text_integer` and `as_integer`."""
    if isinstance(value, str):
        from .dims import listed

        raw: Iterable[object] = listed(value)
    elif _is_one_size(value):
        raw = (value,)
    else:
        raw = cast("Iterable[object]", value)
    return tuple(text_integer(item) if isinstance(item, str) else as_integer(item) for item in raw)


def read_target_shape(
    rule: Rule,
    raw: object,
    *,
    check_int_as_shape: bool = True,
    text_as_one: bool = False,
    noun: str = "shape",
) -> TargetShape | Refused:
    """Shared front-end for `NEW_SHAPE` targets (`reshape`, `broadcast_to`, `like`).

    Checks `Functions.int_as_shape` when `check_int_as_shape` is True,
    unpacks a scalar, sequence or text into normalized items (applying
    `text_integer` and `as_integer`), enforces `Arguments.int32_arguments`,
    and records which positions hold negative integer literals.
    """
    library = LIBRARY.get()
    if check_int_as_shape and _is_one_size(raw, text_as_one=text_as_one) and rule not in library.functions.int_as_shape:
        return refused("shape-not-a-tuple", f"{rule}: the {noun} {raw!r} is one size, not a sequence", "TypeError")
    items = target_items(raw)
    if rule in library.arguments.int32_arguments:
        wide = past_int32(rule, items, "size")
        if wide is not None:
            return wide
    negative = frozenset(i for i, item in enumerate(items) if type(item) is int and item < 0)
    return TargetShape(items, negative)


def text_integer(item: str) -> object:
    """A size written as text: the integer it spells, such as `"-2"` or `"-2*1"`, or the text, to be read as a size."""
    try:
        return int(item.strip())
    except ValueError:
        pass
    from .dims import _formula

    try:
        value = _formula(item)
    except ValueError:
        return item
    return value if type(value) is int else item


def outside_int32(values: Iterable[object]) -> object | None:
    """The first value provably outside signed 32-bit int `[-2**31, 2**31 - 1]`, or None.

    Checks exact supported scalar integers, size strings, and `Facts`-pinned
    `PolyForm` formulas under `ACTIVE` facts. Skips `None`, booleans, `ANY`,
    and `Run`.
    """
    for raw in values:
        if raw is None or is_bool(raw):
            continue
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped or stripped.startswith("*"):
                continue
            from .dims import _formula

            value: object = _formula(stripped)
        else:
            value = as_integer(raw)
        if type(value) is int:
            if not -C_INT <= value < C_INT:
                return value
        elif isinstance(value, PolyForm):
            from .dims import at_least, at_most

            if at_least(value, C_INT) or at_most(value, -C_INT - 1):
                return value
    return None


def default_int_bound() -> int:
    """The exclusive upper bound of the library's default signed integer: `2**31` for `int32`, `2**63` for `int64`."""
    dtypes = LIBRARY.get().dtypes
    return 1 << (8 * dtypes.DTYPE_INFO[dtypes.WEAK_DEFAULT[int]][1] - 1)


def past_int32(rule: str, values: Iterable[object], what: str = "value") -> Refused | None:
    """The refusal of a value outside signed 32-bit int `[-2**31, 2**31 - 1]` when `rule` checks int32 arguments.

    Returns `None` immediately when the active library does not list `rule`
    in `arguments.int32_arguments`.
    """
    raises = LIBRARY.get().arguments.int32_arguments.get(rule)
    if raises is None:
        return None
    bad = outside_int32(values)
    if bad is None:
        return None
    if isinstance(bad, PolyForm):
        from .dims import fmt

        shown = fmt(bad)
    else:
        shown = str(bad)
    return refused("argument-overflow", f"{rule}: {what} {shown} does not fit a 32-bit signed integer", raises)

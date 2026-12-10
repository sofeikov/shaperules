"""The integer arguments of the rules, read as NumPy reads them: axes, counts, sizes and positions.

One reader for every rule, so that one argument is read the same way wherever it is written (#125):

- An integer is anything `operator.index` takes: an `int`, a NumPy integer, an integer array with no axes.
- A bool is a Python bool or a NumPy one, a scalar `np.bool_` or a bool array with no axes, whatever the NumPy
  installed: NumPy 2.1 gives `np.bool_` an `__index__` and 2.5 does not, so reading it with `operator.index` made the
  answer depend on the NumPy installed rather than on the library modelled.
- A shape, where NumPy takes one, is one integer or a sequence of sizes: `np.broadcast_to(a, 4)`, `np.int64(4)` and
  `np.array([4])` are all `(4,)`.
- NumPy converts an axis to a C `int` and a count, a size or a position to `intp`, and raises for one that does not
  fit (`Library.arguments.c_integers`).

Nothing here imports NumPy: an array is known by its `ndim` and its `dtype`.
"""
from __future__ import annotations

import operator
from collections.abc import Iterable
from typing import Any, cast

from ._context import LIBRARY
from ._libraries.records import SeveralAxes
from .forms import PolyForm
from .outcome import Refused, refused

C_INT = 2**31
"""An axis fits a C `int`: from -2**31 to 2**31 - 1."""

INTP = 2**63
"""A count, a size or a position fits `intp`: from -2**63 to 2**63 - 1."""


def is_bool(value: object) -> bool:
    """Whether a value is a bool: a Python bool, a NumPy bool scalar, or a bool array with no axes."""
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return False
    dtype = getattr(value, "dtype", None)
    return getattr(dtype, "kind", None) == "b" and getattr(value, "ndim", None) == 0


def is_array(value: object) -> bool:
    """Whether a value is an array with axes, of NumPy or of another library: not a list, a tuple or a text."""
    if isinstance(value, (list, tuple, str, bytes)):
        return False
    ndim = getattr(value, "ndim", None)
    return isinstance(ndim, int) and ndim > 0


def is_one(value: object) -> bool:
    """Whether an argument is one integer rather than several: anything `operator.index` takes, or a bool.

    A bool counts as one, so that `integer` refuses it where it refuses it
    elsewhere.
    """
    if isinstance(value, int):
        return True
    if isinstance(value, (tuple, list, str)):
        return False
    if is_bool(value):
        return True
    try:
        operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        return False
    return True


def integer(value: object, what: str = "an axis") -> int:
    """One integer argument, read with `operator.index`: a bool, Python's or NumPy's, is refused.

    Args:
        value: The argument.
        what: What the argument is, for the message.

    Raises:
        TypeError: When the value is a bool or not an integer.
    """
    if type(value) is int:
        return value
    if is_bool(value):
        # Python's and NumPy's are both named `bool`.
        raise TypeError(f"{what} is an integer, not bool")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{what} is an integer, not {type(value).__name__}") from None


def as_integer(value: object) -> object:
    """A value that is an integer of any kind as an `int`, and any other value as it is: a bool is not one."""
    if type(value) is int or isinstance(value, (str, tuple, list)) or is_bool(value):
        return value
    index = getattr(type(value), "__index__", None)
    if index is None:
        return value
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        return value


def axes_listed(axis: object) -> list[object]:
    """The axes of an `axis` argument: one, or each of a sequence, as written."""
    if is_one(axis):
        return [axis]
    if isinstance(axis, Iterable) and not isinstance(axis, (str, bytes)):
        return list(axis)
    return [axis]


def several_axes(rule: str, axis: object) -> Refused | None:
    """The refusal of a sequence of axes the library's `rule` does not take in that spelling, or None.

    NumPy's reductions written in C and `squeeze` take several axes only
    as a tuple, and `expand_dims` and `moveaxis` a tuple or a list: each
    raises `TypeError` for the spelling it does not take.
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
    elif is_array(axis):
        written = "an array"
    else:
        return None
    name = rule.removeprefix("reduce_shape:")
    taken = "a tuple" if spelling is SeveralAxes.TUPLE else "a tuple or a list"
    return refused("axis-not-integer", f"{name} takes several axes as {taken}, not {written}", "TypeError")


def wide_axes(rule: str, axis: object) -> Refused | None:
    """The refusal of an axis that does not fit a C `int`, where the library converts it to one, or None.

    `rule` is keyed as `Library.raises` is. The library's map names the
    class raised for an axis that fits `intp`; past it, NumPy raises
    `OverflowError` everywhere.
    """
    if axis is None or type(axis) is int and -C_INT <= axis < C_INT:
        return None
    widths = LIBRARY.get().arguments.c_integers
    if widths is None:
        return None
    for one in axes_listed(axis):
        if type(one) is int and -C_INT <= one < C_INT:
            continue
        value = as_integer(one)
        if type(value) is not int or -C_INT <= value < C_INT:
            continue
        raises = widths.get(rule, "OverflowError") if -INTP <= value < INTP else "OverflowError"
        return refused("argument-overflow", f"axis {value} does not fit a C int", raises)
    return None


def checks_intp() -> bool:
    """Whether the library converts counts, sizes and positions to `intp`, refusing one that does not fit."""
    return LIBRARY.get().arguments.c_integers is not None


def past_intp(value: object) -> bool:
    """Whether a value is an integer that does not fit `intp`, under a library that converts it to one."""
    return type(value) is int and not -INTP <= value < INTP and checks_intp()


def element_kind(values: Iterable[object]) -> str:
    """The kind of the array NumPy makes of these values: `"i"`, `"u"`, `"b"`, `"f"` or `"O"`.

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
        elif type(value) is int:
            if -INTP <= value < INTP:
                kinds.add("i")
            elif INTP <= value < 2 * INTP:
                kinds.add("u")
                wide_unsigned = True
            else:
                kinds.add("O")
        elif not hasattr(value, "dtype"):
            # A size such as `"k"` or a form is a count the rules read; a float or a complex is not.
            kinds.add("f" if isinstance(value, float) else "c" if isinstance(value, complex) else "i")
        else:
            dtype: Any = value.dtype
            kind = getattr(dtype, "kind", "O")
            kinds.add(kind)
            if kind == "u" and getattr(dtype, "itemsize", 0) == 8:
                wide_unsigned = True
    for kind in ("O", "c", "f"):
        if kind in kinds:
            return kind
    if "i" in kinds:
        return "f" if wide_unsigned else "i"
    if "u" in kinds:
        return "u"
    return "b" if "b" in kinds else "f"


def shape_argument(value: object) -> object:
    """A shape argument as NumPy reads it: one integer of any kind is a shape of one axis.

    A sequence keeps its items in order, each integer of any kind read as
    an `int`; a text, a form and anything else are left to `as_shape`.
    """
    if isinstance(value, (str, PolyForm)):
        return value
    if is_one(value):
        return (as_integer(value),)
    if isinstance(value, tuple) or is_array(value) or isinstance(value, list):
        return tuple(as_integer(item) for item in cast("Iterable[object]", value))
    return value


def past_intp_in(rule: str, sizes: object) -> Refused | None:
    """The refusal of a size past `intp` in a shape argument, as NumPy's `ValueError`, or None.

    Only under a library that converts sizes to `intp`; `sizes` is the
    argument as `shape_argument` reads it.
    """
    if not isinstance(sizes, tuple) or isinstance(sizes, PolyForm) or not checks_intp():
        return None
    for size in sizes:
        if type(size) is int and not -INTP <= size < INTP:
            return refused("argument-overflow", f"{rule}: the size {size} does not fit intp", "ValueError")
    return None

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

import sys
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from ._context import LIBRARY
from ._libraries.records import SeveralAxes
from .forms import PolyForm
from .outcome import Refused, refused

if TYPE_CHECKING:
    import numpy as np

    _AxisInt: TypeAlias = int | np.integer[Any]
else:
    _AxisInt = int

C_INT = 2**31
"""An axis fits a C `int`: from -2**31 to 2**31 - 1."""

INTP = 2**63
"""A count, a size or a position fits `intp`: from -2**63 to 2**63 - 1."""

RAVEL_AXIS = -C_INT
"""NumPy's `NPY_RAVEL_AXIS`: the axis some functions read as `axis=None` (`Arguments.ravel_axis`)."""


def is_scalar_int(value: object) -> bool:
    """One supported integer: an exact `int`, or a NumPy integer scalar other than 64-bit unsigned and `timedelta64`."""
    if type(value) is int:
        return True
    numpy = sys.modules.get("numpy")
    if numpy is None or not isinstance(value, numpy.integer) or isinstance(value, numpy.timedelta64):
        return False
    return not (isinstance(value, numpy.unsignedinteger) and value.itemsize >= 8)


def is_bool(value: object) -> bool:
    """Whether a value is an exact Python `bool`."""
    return type(value) is bool


def is_numpy_scalar(value: object) -> bool:
    """Whether a value is a NumPy scalar, such as `np.int64(2)`, rather than an array."""
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(value, numpy.generic)


def is_integral(value: object) -> bool:
    """Whether a value is a supported scalar integer (not a bool, subclass, `uint64`, array or `__index__` object)."""
    return is_scalar_int(value)


def casts() -> bool:
    """Whether the library reads counts, shapes and keys through NumPy's conversions (`Arguments.numpy_casts`)."""
    return LIBRARY.get().arguments.numpy_casts


def is_array(value: object) -> bool:
    """Whether a value is an array with axes, of NumPy or of another library: not a list, a tuple or a text."""
    if isinstance(value, (list, tuple, str, bytes)):
        return False
    ndim = getattr(value, "ndim", None)
    return isinstance(ndim, int) and ndim > 0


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


def ravelled(rule: str, axis: object) -> bool:
    """Whether the library's `rule` reads `axis` as no axis at all: NumPy's -2**31, `NPY_RAVEL_AXIS`."""
    if axis is None or is_bool(axis) or rule not in LIBRARY.get().arguments.ravel_axis or not is_one(axis):
        return False
    return as_integer(axis) == RAVEL_AXIS


def ravelled_by_dtype(rule: str, axis: object) -> bool:
    """Whether the library's `rule` reads `axis` as no axis for some element types only: NumPy's -2**31."""
    if axis is None or is_bool(axis) or rule not in LIBRARY.get().arguments.ravel_axis_by_dtype or not is_one(axis):
        return False
    return as_integer(axis) == RAVEL_AXIS


def one_axis(rule: str, axis: object, *, allow_none: bool = True) -> Refused | None:
    """The refusal of several axes (or `None` when `allow_none` is False) where the library takes one, or None.

    NumPy, torch and JAX each raise `TypeError`: a tuple, a list or an
    array of axes is not an integer.
    """
    if (allow_none and axis is None) or is_one(axis):
        return None
    return refused("axis-not-integer", f"{rule} takes one axis, not {type(axis).__name__}", "TypeError")


def keepdims_read(rule: str, keepdims: object, whole: bool = False) -> bool:
    """`keepdims` as a Python bool: the gate takes no other form."""
    return bool(keepdims)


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


def wide_axes(rule: str, axis: object, rank: int | None = None, in_turn: bool = False) -> Refused | None:
    """Always None: the gate rejects any axis outside C `int` `[-2**31, 2**31 - 1]` before the rule runs."""
    return None


def checks_intp() -> bool:
    """Whether the library converts counts, sizes and positions to `intp`, refusing one that does not fit."""
    return LIBRARY.get().arguments.c_integers is not None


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


def shape_argument(value: object) -> object:
    """A shape argument as NumPy reads it: one size of any kind is a shape of one axis.

    A sequence keeps its items in order, each integer of any kind read
    as an `int`; a text is left to `as_shape`, and one form or `ANY`
    becomes a one-element tuple.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, PolyForm):
        return (value,)
    if is_one(value):
        return (as_integer(value),)
    from .dims import AnyDim

    if isinstance(value, AnyDim):
        return (value,)
    return tuple(as_integer(item) for item in cast("Iterable[object]", value))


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


def past_intp_in(rule: str, sizes: object) -> Refused | None:
    """The refusal of a size past `intp` in a shape argument, as NumPy's `ValueError`, or None.

    Only under a library that converts sizes to `intp`; `sizes` is the
    argument as `shape_argument` reads it.
    """
    if not checks_intp() or isinstance(sizes, PolyForm):
        return None
    if isinstance(sizes, str):
        from .dims import listed

        items: Iterable[object] = listed(sizes)
    elif isinstance(sizes, tuple):
        items = sizes
    else:
        return None
    for size in items:
        value = text_integer(size) if isinstance(size, str) else size
        if type(value) is int and not -INTP <= value < INTP:
            return refused("argument-overflow", f"{rule}: the size {value} does not fit intp", "ValueError")
    return None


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

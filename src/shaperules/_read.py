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
import sys
from collections.abc import Iterable, Iterator, Mapping, MappingView
from collections.abc import Set as AbstractSet
from typing import Any, cast

from ._context import LIBRARY
from ._libraries.records import SeveralAxes
from .forms import PolyForm
from .outcome import Refused, Unknown, refused

C_INT = 2**31
"""An axis fits a C `int`: from -2**31 to 2**31 - 1."""

INTP = 2**63
"""A count, a size or a position fits `intp`: from -2**63 to 2**63 - 1."""

RAVEL_AXIS = -C_INT
"""NumPy's `NPY_RAVEL_AXIS`: the axis some functions read as `axis=None` (`Arguments.ravel_axis`)."""


def is_bool(value: object) -> bool:
    """Whether a value is a bool: a Python bool, a NumPy bool scalar, or a bool array with no axes."""
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return False
    dtype = getattr(value, "dtype", None)
    return getattr(dtype, "kind", None) == "b" and getattr(value, "ndim", None) == 0


def is_numpy_scalar(value: object) -> bool:
    """Whether a value is a NumPy scalar, such as `np.uint64(2)`, rather than an array: NumPy converts them otherwise.

    NumPy is not imported: a value that is one was made with NumPy loaded.
    """
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(value, numpy.generic)


def is_integral(value: object) -> bool:
    """Whether a value is an integer NumPy's Python code computes with: not a bool, nor an object with only `__index__`.

    An `int`, a subclass of it, a NumPy integer or an integer array with no
    axes: what `tile`, `diff`, `broadcast_to` and `tensordot` multiply,
    compare or negate (`Arguments.numpy_casts`).
    """
    if is_bool(value):
        return False
    if isinstance(value, int):
        return True
    dtype = getattr(value, "dtype", None)
    return getattr(dtype, "kind", None) in ("i", "u") and getattr(value, "ndim", None) == 0


def casts() -> bool:
    """Whether the library reads counts, shapes and keys through NumPy's conversions (`Arguments.numpy_casts`)."""
    return LIBRARY.get().arguments.numpy_casts


def not_integral(rule: str, what: str, value: object) -> Refused | None:
    """The refusal of `value` where NumPy computes with it in Python and it is not an integer it can, or None.

    Only under a library that reads arguments as NumPy does; a bool, a
    text and a size such as `"k"` are left to the rule.
    """
    if not casts() or isinstance(value, (str, PolyForm)) or is_bool(value) or is_integral(value):
        return None
    if getattr(type(value), "__index__", None) is None:
        return None
    return refused("argument-type", f"{rule}: {what} {value!r} has only __index__; NumPy computes with it", "TypeError")


def is_unordered(value: object) -> bool:
    """Whether a value is iterable but not a sequence: a set, a mapping, a view of one, or an iterator.

    NumPy's conversions to a shape, an `intp` array or a list of positions
    ask for a sequence and raise `TypeError` for these; `broadcast_to`,
    `tile` and `tensordot` make a tuple or a list of them and take them.
    """
    return isinstance(value, (AbstractSet, Mapping, MappingView, Iterator))


def not_a_sequence(rule: str, what: str, value: object) -> Refused | None:
    """The refusal of `value` where the library asks for a sequence and it is a set, a mapping or an iterator, or None.

    Only under a library that reads arguments as NumPy does (`Arguments.numpy_casts`).
    """
    if not is_unordered(value) or not casts():
        return None
    return refused("argument-type", f"{rule}: {what} must be a sequence, not {type(value).__name__}", "TypeError")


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


def ravelled(rule: str, axis: object) -> bool:
    """Whether the library's `rule` reads `axis` as no axis at all: NumPy's -2**31, `NPY_RAVEL_AXIS`."""
    if axis is None or is_bool(axis) or rule not in LIBRARY.get().arguments.ravel_axis or not is_one(axis):
        return False
    return as_integer(axis) == RAVEL_AXIS


def one_axis(rule: str, axis: object) -> Refused | None:
    """The refusal of a sequence given where the library converts one axis to a C `int`, or None.

    NumPy raises `TypeError`: a list or a tuple is not an integer. Only
    under a library that converts axes so (`Arguments.c_integers`), or
    that reads each argument by its declared type, where one axis must be
    an integer it takes (`declared_axis`).
    """
    if axis is None:
        return None
    arguments = LIBRARY.get().arguments
    if arguments.declared_types:
        if is_one(axis):
            return declared_axis(rule, axis)
        if is_bool(axis):
            return None
        return refused("axis-not-integer", f"{rule} takes one axis, not {type(axis).__name__}", "TypeError")
    if is_one(axis) or not isinstance(axis, (list, tuple)) and not is_array(axis):
        return None
    if arguments.c_integers is None:
        return None
    return refused("axis-not-integer", f"{rule} takes one axis, not {type(axis).__name__}", "TypeError")


def declared_int(value: object) -> bool:
    """Whether a library that reads arguments by their declared type takes `value` as an `int`.

    A Python int and a subclass of it, a NumPy integer, and an integer
    array with no axes that is not NumPy's, such as a tensor: not a bool,
    an object that has only `__index__` or a NumPy array.
    """
    if is_bool(value):
        return False
    if isinstance(value, int) or is_numpy_scalar(value):
        return True
    dtype = getattr(value, "dtype", None)
    if getattr(value, "ndim", None) != 0 or getattr(dtype, "kind", None) not in ("i", "u"):
        return False
    return type(value).__module__.partition(".")[0] != "numpy"


def declared_axis(rule: str, axis: object, what: str = "axis") -> Refused | None:
    """The refusal of one integer argument the library does not take as an `int` (`Arguments.declared_types`), or None.

    A bool is left to the rule, which raises `TypeError` for it as under
    every library.
    """
    if axis is None or is_bool(axis) or not LIBRARY.get().arguments.declared_types or declared_int(axis):
        return None
    name = rule.removeprefix("reduce_shape:")
    kind = "axis-not-integer" if what == "axis" else "argument-type"
    return refused(kind, f"{name}: {what} {axis!r} is not an int, a NumPy integer or a tensor", "TypeError")


def declared_bool(rule: str, what: str, value: object) -> Refused | None:
    """The refusal of a bool given as a count, where the library reads it by its declared type, or None."""
    if not is_bool(value) or not LIBRARY.get().arguments.declared_types:
        return None
    return refused("argument-type", f"{rule}: {what} {value!r} is a bool, not an int", "TypeError")


def keepdims_read(rule: str, keepdims: object, whole: bool = False) -> object:
    """`keepdims` as the library's `rule` reads it: its truth, or the refusal of one it does not take.

    Where the library converts it to an integer (`Arguments.keepdims_integer`),
    a Python bool and an integer are read, and `None`, a float, a text or
    a bool array refused with `TypeError`, and an integer that does not fit
    a C `int` with `OverflowError`. A NumPy bool is `Unknown`: NumPy
    refuses it from 2.3, and reads it as an integer before. Elsewhere it is
    read by its truth, as it is written, but under a library that reads
    each argument by its declared type (`Arguments.declared_types`), where
    anything but a Python bool is refused with `TypeError`. `whole` says
    no axis is given: a rule of `Arguments.keepdims_whole_unread` then
    reads a false `keepdims` by its truth, never converting it.
    """
    arguments = LIBRARY.get().arguments
    if rule not in arguments.keepdims_integer:
        if arguments.declared_types and type(keepdims) is not bool:
            # torch's `keepdim` is a bool, and takes nothing else.
            name = rule.removeprefix("reduce_shape:")
            return refused("argument-type", f"{name}: keepdims={keepdims!r} is not a bool", "TypeError")
        return keepdims
    if isinstance(keepdims, bool):
        return keepdims
    if whole and rule in arguments.keepdims_whole_unread:
        try:
            if not keepdims:
                return False
        except (TypeError, ValueError):
            # An array of several elements has no truth: the conversion refuses it.
            pass
    name = rule.removeprefix("reduce_shape:")
    refusal = refused("argument-type", f"{name}: keepdims={keepdims!r} is not an integer", "TypeError")
    if is_numpy_scalar(keepdims) and is_bool(keepdims):
        return Unknown("keepdims is a NumPy bool, which NumPy refuses from 2.3 and reads as an integer before", refusal)
    if is_bool(keepdims) or not is_one(keepdims):
        return refusal
    value = operator.index(keepdims)  # type: ignore[arg-type]
    if not -C_INT <= value < C_INT:
        return refused("argument-overflow", f"{name}: keepdims={value} does not fit a C int", "OverflowError")
    return value != 0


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
    raises `TypeError` for the spelling it does not take. JAX's reductions
    that hash their axes refuse a list or an array with `ValueError`
    (`SeveralAxes.STATIC`, `STATIC_TUPLE`), and a library that reads one
    axis by its declared type (torch's) refuses one axis it does not take
    as `declared_axis` says.
    """
    if axis is None or isinstance(axis, tuple):
        return None
    arguments = LIBRARY.get().arguments
    if is_one(axis):
        return declared_axis(rule, axis)
    name = rule.removeprefix("reduce_shape:")
    spelling = arguments.several_axes.get(rule, SeveralAxes.ANY)
    if spelling is SeveralAxes.ANY:
        return None
    if spelling in (SeveralAxes.STATIC, SeveralAxes.STATIC_TUPLE):
        if isinstance(axis, list) or is_array(axis):
            message = f"{name} hashes its axis, and {'a list' if isinstance(axis, list) else 'an array'} has no hash"
            return refused("axis-not-integer", message, "ValueError")
        if spelling is SeveralAxes.STATIC or is_bool(axis):
            return None
        return refused("axis-not-integer", f"{name} takes several axes as a tuple, not {axis!r}", "TypeError")
    if isinstance(axis, list):
        if spelling is SeveralAxes.LIST:
            return None
        written = "a list"
    elif is_array(axis):
        written = "an array"
    else:
        # A range, the keys of a dict or `bytes`: NumPy reads it as one axis, and it is not an integer.
        written = type(axis).__name__
    taken = "a tuple" if spelling is SeveralAxes.TUPLE else "a tuple or a list"
    return refused("axis-not-integer", f"{name} takes several axes as {taken}, not {written}", "TypeError")


def wide_axes(rule: str, axis: object, rank: int | None = None, in_turn: bool = False) -> Refused | None:
    """The refusal of an axis that does not fit a C `int`, where the library converts it to one, or None.

    `rule` is keyed as `Library.raises` is. The library's map names the
    class raised for an axis that fits `intp`; past it, NumPy raises
    `OverflowError` everywhere.

    NumPy converts the axes in turn and brings each into range before it
    converts the next, so with the `rank` given, an axis before the wide
    one that is not an integer or out of range is left to the rule, which
    refuses it: `sum` of a 1-d array over `(5, 2**70)` raises `AxisError`.
    `in_turn` leaves the rule an axis named twice before the wide one too,
    as `squeeze` compares each axis with those before it as it goes.
    """
    if axis is None or type(axis) is int and -C_INT <= axis < C_INT:
        return None
    widths = LIBRARY.get().arguments.c_integers
    if widths is None:
        return None
    seen: set[int] = set()
    for one in axes_listed(axis):
        value = one if type(one) is int else as_integer(one)
        if type(value) is not int:
            if rank is not None:
                return None
            continue
        if not -C_INT <= value < C_INT:
            raises = widths.get(rule, "OverflowError") if -INTP <= value < INTP else "OverflowError"
            return refused("argument-overflow", f"axis {value} does not fit a C int", raises)
        if rank is None:
            continue
        if not -rank <= value < rank:
            return None
        if in_turn:
            if value % rank in seen:
                return None
            seen.add(value % rank)
    return None


def checks_intp() -> bool:
    """Whether the library converts counts, sizes and positions to `intp`, refusing one that does not fit."""
    return LIBRARY.get().arguments.c_integers is not None


def past_intp(value: object) -> bool:
    """Whether a value is an integer that does not fit `intp`, under a library that converts it to one."""
    return type(value) is int and not -INTP <= value < INTP and checks_intp()


def element_kind(values: Iterable[object]) -> str:
    """The kind of the array NumPy makes of these values: `"i"`, `"u"`, `"b"`, `"f"`, `"c"`, `"S"` or `"O"`.

    NumPy 2 gives a Python int `int64`, or `uint64` from 2**63 to 2**64,
    or `object` past either; a Python bool `bool`; `bytes` a text `"S"`;
    `None` and an object that has only `__index__` `object`; and promotes the rest:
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
        elif isinstance(value, (bytes, bytearray)):
            kinds.add("S")
        elif hasattr(value, "dtype"):
            dtype: Any = value.dtype
            kind = getattr(dtype, "kind", "O")
            kinds.add(kind)
            if kind == "u" and getattr(dtype, "itemsize", 0) == 8:
                wide_unsigned = True
        elif isinstance(value, float):
            kinds.add("f")
        elif isinstance(value, complex):
            kinds.add("c")
        elif value is None or is_unordered(value) or getattr(type(value), "__index__", None) is not None:
            # NumPy makes an object array of `None`, a set and an object that has only `__index__`.
            kinds.add("O")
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

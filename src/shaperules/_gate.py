"""The gate in front of every public rule: each argument is checked against the forms its kind takes, by exact type.

An argument is refused unless its form is on the list of its kind (#186; see docs/internals/design.md).
The check is by exact type and value range, not by what an object answers to: an integer is `type(x) is int` or a
signed or small unsigned NumPy integer scalar (never a bool, `np.uint64`, an `IntEnum` member, any other `int`
subclass, an `__index__` object or a NumPy `ndarray`), within `[-1024, 1024]` for axes, `[0, 32]` for ranks,
`[-10**15, 10**15]` for sizes and strides, and `[-10**9, 10**9]` for counts, widths, positions, slice bounds and
index items; shapes have at most 32 explicit axes, axis sequences at most 32 items, index-key tuples at most
32 items, and variadic shape rules at most 32 operands; a bool is `type(x) is bool` (never `np.bool_`); a sequence
is a `tuple` or a `list` (never a namedtuple, a generator, a set, a dict or a `range`). Nothing here imports NumPy or
torch: a value that is one of their objects was made with that library loaded.

`TABLE` gives each `Dialect` rule's parameters their kinds, `LAYOUT_TABLE` gives `shaperules.layout`'s functions
theirs, and `gated` / `gated_layout` put the check in front of each function once, at import: the rule body sees only
the forms its kinds take, so no argument is read twice and no foreign `__index__` runs inside a rule. A value of a
supported form that the library rejects, such as a negative count or an axis out of range, is the rule's to refuse.

A library takes fewer forms in some places, and the gate takes fewer there under it: `narrowing` reads them from the
library's record (`Library`), and each rule's gate is built once for each library it is asked under, read from
`_context.LIBRARY`. NumPy and JAX take several axes of a reduction only as a `tuple` (`SeveralAxes.TUPLE` and
`SeveralAxes.STATIC`), whereas torch also takes a `list`; torch and JAX take no single integer as the axes of
`transpose` (`Arguments.int_as_axes`); torch takes a Python `int`, not a NumPy integer, as a scalar operand of
`broadcast` (`Functions.int_as_shape`). See `docs/reference/arguments.md`.
"""
from __future__ import annotations

import functools
import inspect
import reprlib
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

from ._context import LIBRARY
from ._libraries import NUMPY, Library
from ._libraries.records import SeveralAxes
from ._read import _numpy, is_numpy_scalar
from ._read import is_bool as is_bool
from ._read import is_scalar_int as is_scalar_int
from .dims import AnyDim, Run, _formula, listed, prod, sub
from .forms import Floor, PolyForm
from .outcome import UnsupportedArgument
from .rules import AdapterOp, Product, Reduction, Rule

if TYPE_CHECKING:
    from .indexing import IntArray, Mask

P = ParamSpec("P")
R = TypeVar("R")
_K = TypeVar("_K", bound=str)
AXIS_LIMIT = 1024
"""Axis and small-count integer bound: `[-1024, 1024]`."""

MAX_AXES = 32
"""Most explicit axes of an input shape, `rank` argument, or axis sequence: `32`."""

MAX_KEY = 32
"""Most items of an index key tuple: `32`."""

MAX_OPERANDS = 32
"""Most operands of variadic shape rules (`broadcast`, joins, stacks, `repairs`): `32`."""

SIZE_LIMIT = 10**15
"""Shape size and stride integer bound: `[-10**15, 10**15]`."""

CONTROL_LIMIT = 10**9
"""Control-argument integer bound (slices, counts, widths, kth, index items): `[-10**9, 10**9]`."""


def _int_within(value: object, limit: int) -> bool:
    """One supported scalar integer within `[-limit, limit]`."""
    if type(value) is int:
        return -limit <= value <= limit
    if not is_scalar_int(value):
        return False
    return -limit <= int(cast(Any, value)) <= limit


def is_axis_int(value: object) -> bool:
    """One axis-range integer: a supported scalar integer in `[-1024, 1024]`."""
    return _int_within(value, AXIS_LIMIT)


def is_rank(value: object) -> bool:
    """One rank: a supported scalar integer in `[0, 32]`."""
    if type(value) is int:
        return 0 <= value <= MAX_AXES
    if not is_scalar_int(value):
        return False
    return 0 <= int(cast(Any, value)) <= MAX_AXES


def is_int(value: object) -> bool:
    """One size-range integer: a supported scalar integer in `[-10**15, 10**15]`."""
    return _int_within(value, SIZE_LIMIT)


def is_control_int(value: object) -> bool:
    """One control-argument integer: a supported scalar integer in `[-10**9, 10**9]`."""
    return _int_within(value, CONTROL_LIMIT)


def _is_sequence(value: object) -> bool:
    """A `tuple` or a `list`, exactly: not a namedtuple, a `range`, a set, a dict or an iterator."""
    kind = type(value)
    return kind is tuple or kind is list


def _is_shape_sequence(value: object) -> bool:
    """A sequence a shape is written as: a `tuple`, a `list`, or a `torch.Size`, the shape of a tensor."""
    kind = type(value)
    if kind is tuple or kind is list:
        return True
    torch = sys.modules.get("torch")
    return torch is not None and kind is getattr(torch, "Size", None)


def _poly_within(form: PolyForm, limit: int) -> bool:
    """Whether every constant, coefficient and floor divisor inside `form` fits `[-limit, limit]`."""
    seen: set[int] = set()
    stack: list[PolyForm] = [form]
    while stack:
        current = stack.pop()
        key = id(current)
        if key in seen:
            continue
        seen.add(key)
        for mono, coeff in current.terms:
            if not -limit <= coeff <= limit:
                return False
            for atom in mono:
                if type(atom) is Floor:
                    if atom.div > limit:
                        return False
                    stack.append(atom.inner)
    return True


def _text_size_within(text: str, limit: int) -> bool:
    """Whether literal constants in a size formula fit `[-limit, limit]`; malformed text stays for `as_shape`."""
    stripped = text.strip()
    if stripped == "?" or stripped.isidentifier():
        return True
    try:
        parsed = _formula(stripped)
    except ValueError:
        return True
    if type(parsed) is int:
        return -limit <= parsed <= limit
    if type(parsed) is PolyForm:
        return _poly_within(parsed, limit)
    return True


def _text_shape_within(text: str, limit: int) -> bool:
    """Whether every size item in a shape written as text fits `[-limit, limit]` and has at most `MAX_AXES` axes."""
    try:
        parts = listed(text)
    except ValueError:
        return True
    explicit = 0
    for part in parts:
        if part.startswith("*"):
            continue
        explicit += 1
        if explicit > MAX_AXES:
            return False
        if not _text_size_within(part, limit):
            return False
    return True


def _size_within(value: object, limit: int) -> bool:
    """One size whose integer value or literal constants fit `[-limit, limit]`."""
    kind = type(value)
    if kind is int:
        return -limit <= value <= limit  # type: ignore[operator]
    if kind is str:
        return _text_size_within(cast(str, value), limit)
    if kind is PolyForm:
        return _poly_within(cast(PolyForm, value), limit)
    if kind is AnyDim:
        return True
    return _int_within(value, limit)


def is_axis_ints(value: object) -> bool:
    """Several axis-range integers: a `tuple` or a `list` of at most `MAX_AXES` of them."""
    return (
        _is_sequence(value)
        and len(cast(Sequence[object], value)) <= MAX_AXES
        and all(is_axis_int(item) for item in cast(Sequence[object], value))
    )


def is_axes(value: object) -> bool:
    """None, one axis-range integer, or a `tuple` or `list` of them."""
    return value is None or is_axis_int(value) or is_axis_ints(value)


def is_size(value: object) -> bool:
    """One size: a supported integer in `[-10**15, 10**15]`, a formula as text, a form or `ANY`."""
    return _size_within(value, SIZE_LIMIT)


def is_control_size(value: object) -> bool:
    """One control-argument size: a supported integer in `[-10**9, 10**9]`, a formula as text, a form or `ANY`."""
    return _size_within(value, CONTROL_LIMIT)


_WIDE_SHAPES: ContextVar[frozenset[int]] = ContextVar("_WIDE_SHAPES", default=frozenset())
"""Object ids of trusted internally computed shapes allowed to hold non-negative ints or forms past `SIZE_LIMIT`."""


@contextmanager
def _allow_wide_shapes(ids: Iterable[int]) -> Iterator[None]:
    """Permit `is_shape` to accept computed sizes past `SIZE_LIMIT` for the exact objects whose `id`s are given."""
    extra = frozenset(ids)
    if not extra:
        yield
        return
    token = _WIDE_SHAPES.set(_WIDE_SHAPES.get() | extra)
    try:
        yield
    finally:
        _WIDE_SHAPES.reset(token)


def is_shape(value: object) -> bool:
    """A shape: text, or a `tuple`, `list` or `torch.Size` of at most `MAX_AXES` explicit sizes and runs."""
    if _is_shape_sequence(value):
        wide_ids = _WIDE_SHAPES.get()
        wide = bool(wide_ids) and id(value) in wide_ids
        explicit = 0
        for item in value:  # type: ignore[attr-defined]
            if isinstance(item, Run) or (type(item) is str and item.strip().startswith("*")):
                continue
            explicit += 1
            if not wide and explicit > MAX_AXES:
                return False
            if wide and ((type(item) is int and item >= 0) or type(item) is PolyForm):
                continue
            if not is_size(item):
                return False
        return True
    return type(value) is str and _text_shape_within(value, SIZE_LIMIT)


def _optional(check: Callable[[object], bool]) -> Callable[[object], bool]:
    return lambda value: value is None or check(value)


def is_operand(value: object) -> bool:
    """An operand of `broadcast`: a shape, or one size-range integer."""
    return is_shape(value) or is_int(value)


def is_new_shape(value: object) -> bool:
    """A shape given as an argument of the library's function: a shape or one size."""
    if type(value) is str:
        return _text_shape_within(value, SIZE_LIMIT)
    return is_shape(value) or is_size(value)


def is_shapes(value: object) -> bool:
    """Several operands' shapes: a `tuple` or a `list` of at most `MAX_OPERANDS` shapes."""
    return (
        _is_sequence(value)
        and len(cast(Sequence[object], value)) <= MAX_OPERANDS
        and all(is_shape(item) for item in cast(Sequence[object], value))
    )


def is_counts(value: object) -> bool:
    """One count or several: control-range sizes, alone or in a `tuple` or a `list`."""
    if is_control_size(value):
        return True
    return _is_sequence(value) and all(is_control_size(item) for item in value)  # type: ignore[attr-defined]


def is_kth(value: object) -> bool:
    """One position or several: control-range integers, alone or in a `tuple` or a `list`."""
    if is_control_int(value):
        return True
    return _is_sequence(value) and all(is_control_int(item) for item in value)  # type: ignore[attr-defined]


def is_pad_width(value: object) -> bool:
    """One width, a non-empty sequence of widths, or a non-empty regular sequence of non-empty width sequences."""
    if is_control_size(value):
        return True
    if not _is_sequence(value) or not value:
        return False
    items = cast(Sequence[object], value)
    if all(is_control_size(item) for item in items):
        return True
    first = items[0]
    if not _is_sequence(first) or not first:
        return False
    width = len(cast(Sequence[object], first))
    return all(
        _is_sequence(item) and len(cast(Sequence[object], item)) == width
        and all(is_control_size(inner) for inner in cast(Sequence[object], item))
        for item in items
    )


def is_tensordot_axes(value: object) -> bool:
    """A count of axes, or a pair of the axes of each operand: each one axis integer or a tuple/list of them."""
    if is_axis_int(value):
        return True
    if _is_sequence(value):
        items = cast(Sequence[object], value)
        return len(items) == 2 and all(is_axis_int(item) or is_axis_ints(item) for item in items)
    return False


def _is_slice(value: object) -> bool:
    """A slice whose start, stop and step are each None, one control-range integer, a form or `ANY`."""
    if type(value) is not slice:
        return False
    for part in (value.start, value.stop, value.step):
        if part is None or type(part) is AnyDim:
            continue
        if type(part) is PolyForm:
            if not _poly_within(part, CONTROL_LIMIT):
                return False
        elif not is_control_int(part):
            return False
    return True


def _is_listed(value: object) -> bool:
    """A non-empty flat `list` of plain `int`s in `[-10**9, 10**9]`, or a non-empty flat `list` of plain `bool`s."""
    if type(value) is not list or not value:
        return False
    first = type(value[0])
    if first is int:
        return all(type(item) is int and -CONTROL_LIMIT <= item <= CONTROL_LIMIT for item in value)
    if first is bool:
        return all(type(item) is bool for item in value)
    return False


_ARRAYS: tuple[type, ...] = ()
_ZEROD: type | None = None
_LAYOUT_TYPE: type | None = None


def _arrays() -> tuple[type, ...]:
    """`IntArray` and `Mask`, whose module imports this one."""
    global _ARRAYS
    if not _ARRAYS:
        from .indexing import IntArray, Mask

        _ARRAYS = (IntArray, Mask)
    return _ARRAYS


def _is_index_item(value: object) -> bool:
    """One item of an index key."""
    if value is None or value is Ellipsis:
        return True
    kind = type(value)
    if kind is bool:
        return True
    if kind is int:
        return -CONTROL_LIMIT <= value <= CONTROL_LIMIT  # type: ignore[operator]
    if kind is slice:
        return _is_slice(value)
    if kind is list:
        return _is_listed(value)
    if isinstance(value, _arrays()):
        return _is_array_item(value)
    return is_control_int(value)


def _is_array_item(value: object) -> bool:
    """Whether the sizes of an `IntArray` or a `Mask`, and a mask's count, are those of a shape a caller may give.

    The count of `~mask`, `prod(shape) - length`, may be past `SIZE_LIMIT` where every size and `length` are within it,
    so a count is taken too where the count of the elements it leaves out is.
    """
    array = cast("IntArray | Mask", value)
    if not is_shape(array.shape):
        return False
    length = getattr(array, "length", 0)
    if is_size(length):
        return True
    rest = sub(prod(array.shape), length)
    return type(rest) is not AnyDim and is_size(rest)


def is_index_key(value: object) -> bool:
    """An index key: one item, or a `tuple` of at most `MAX_KEY` of them."""
    if type(value) is tuple:
        return len(value) <= MAX_KEY and all(_is_index_item(item) for item in value)
    return _is_index_item(value)


def is_mask(value: object) -> bool:
    """A `Mask` of at most `MAX_AXES` axes, each a size."""
    return isinstance(value, _arrays()[1]) and _is_array_item(value)


def is_text(value: object) -> bool:
    """A `str`, exactly."""
    return type(value) is str


def is_reduction_name(value: object) -> bool:
    """A reduction name, as a `Reduction` or exact `str`."""
    return type(value) is str or type(value) is Reduction


def is_product_name(value: object) -> bool:
    """A product name, as a `Product`, `Rule`, or exact `str`."""
    return type(value) is str or type(value) is Product or type(value) is Rule


def is_rule(value: object) -> bool:
    """A rule, by a `Rule`, `AdapterOp`, its name as exact text, or as the function."""
    return type(value) is str or type(value) is Rule or type(value) is AdapterOp or callable(value)


def is_chain(value: object) -> bool:
    """A `Chain`."""
    from .chains import Chain

    return isinstance(value, Chain)


def _is_python_int(value: object) -> bool:
    """A Python `int` alone (not a bool, subclass or NumPy integer)."""
    return type(value) is int


def is_array_dtype(value: object) -> bool:
    """An array element type: a `str`, `bool` or `object` type, a NumPy dtype or scalar type, or a `torch.dtype`."""
    if type(value) is str or value is bool or value is object:
        return True
    numpy = _numpy()
    if numpy is not None:
        if isinstance(value, numpy.dtype):
            return True
        if isinstance(value, type) and issubclass(value, numpy.generic):
            return True
    torch = sys.modules.get("torch")
    if torch is not None:
        torch_dtype = getattr(torch, "dtype", None)
        if isinstance(torch_dtype, type) and isinstance(value, torch_dtype):
            return True
    return False


_PY_SCALAR_TYPES = frozenset({bool, int, float, complex})


def is_dtype(value: object) -> bool:
    """An element type operand: an array dtype, a Python number type or scalar value, or a `ZeroD`."""
    global _ZEROD
    if type(value) in _PY_SCALAR_TYPES:
        return True
    if value is int or value is float or value is complex:
        return True
    if is_array_dtype(value):
        return True
    if _ZEROD is None:
        from .dtypes import ZeroD

        _ZEROD = ZeroD
    return isinstance(value, _ZEROD)


def is_layout(value: object) -> bool:
    """A `Layout`."""
    global _LAYOUT_TYPE
    if _LAYOUT_TYPE is None:
        from .layout import Layout

        _LAYOUT_TYPE = Layout
    return isinstance(value, _LAYOUT_TYPE)


# Sequence is imported here only for casts inside this module.
from collections.abc import Sequence  # noqa: E402


@dataclass(frozen=True, eq=False)
class Kind:
    """A kind of argument: what checks a value's form, and the forms in words for the message.

    A kind with no check passes every value to the rule: `reason` says why. Kinds are compared by identity:
    two parameters of one check may be narrowed apart.
    """

    name: str
    forms: str
    check: Callable[[object], bool] | None = None
    reason: str = ""
    max_items: int | None = None


_AXIS_INT = "an int or signed/small NumPy integer in [-1024, 1024]"
_SIZE_INT = "an int or signed/small NumPy integer in [-10**15, 10**15]"
_CONTROL_INT = "an int or signed/small NumPy integer in [-10**9, 10**9]"
_SIZES = (
    "sizes (ints or signed/small NumPy integers in [-10**15, 10**15], formulas as text such as 'n+1', forms, ANY) "
    "and at most one run such as '*B'"
)

AXES = Kind("axes", f"None, {_AXIS_INT}, or a tuple or list of at most {MAX_AXES} of them", is_axes)
REDUCED_AXES = Kind("axes", AXES.forms, is_axes)
"""The axes of a reduction: narrowed to tuples under libraries whose reductions take only tuples or hashable axes."""
TRANSPOSE_AXES = Kind("axes", AXES.forms, is_axes)
"""The axes of `transpose`: narrowed apart under a library that takes no one integer there."""
INTEGER = Kind("integer", _AXIS_INT, is_axis_int)
RANK = Kind("rank", f"an int or signed/small NumPy integer in [0, {MAX_AXES}]", is_rank)
BOOL = Kind("bool", "a Python bool", is_bool)
KEEPDIMS = Kind("bool", "a Python bool", is_bool)
SHAPE = Kind(
    "shape",
    f"a shape: a tuple or list of at most {MAX_AXES} {_SIZES}, or the same as text such as '(n, 3)'",
    is_shape,
)
SHAPE_OR_NONE = Kind("shape or None", f"None or {SHAPE.forms}", _optional(is_shape))
OPERAND = Kind(
    "operand",
    f"a shape (a tuple or list of at most {MAX_AXES} {_SIZES}, or text), or {_SIZE_INT}",
    is_operand,
    max_items=MAX_OPERANDS,
)
BROADCAST_OPERAND = Kind("operand", OPERAND.forms, is_operand, max_items=MAX_OPERANDS)
"""An operand of `broadcast`, a shape as written and not an array's: narrowed apart under torch."""
NEW_SHAPE = Kind(
    "new shape",
    f"one size, or a tuple or list of at most {MAX_AXES} sizes ({_SIZES}), or text such as '(n, 3)'",
    is_new_shape,
)
NEW_SHAPE_OR_NONE = Kind("new shape or None", f"None or {NEW_SHAPE.forms}", _optional(is_new_shape))
SHAPES = Kind(
    "shapes",
    f"a tuple or list of at most {MAX_OPERANDS} shapes, each a tuple or list of at most {MAX_AXES} sizes or a text",
    is_shapes,
)
SIZE = Kind("size", f"a size: {_SIZE_INT}, a formula as text, a form or ANY", is_size)
STRIDE = Kind("stride", f"a stride: {_SIZE_INT}, a formula as text, a form or ANY", is_size)
COUNTS = Kind("counts", f"a count ({_CONTROL_INT}, or a size such as 'k'), or a tuple or list of them", is_counts)
KTH = Kind("kth", f"{_CONTROL_INT}, or a tuple or list of them", is_kth)
PAD_WIDTH = Kind(
    "pad widths",
    f"a width ({_CONTROL_INT}, or a size such as 'k'), a non-empty tuple or list of widths, "
    "or a non-empty regular tuple or list of width sequences",
    is_pad_width,
)
TENSORDOT_AXES = Kind(
    "tensordot axes",
    f"{_AXIS_INT}, or a pair of the axes of each operand (each {_AXIS_INT}, or a tuple or list of them)",
    is_tensordot_axes,
)
INDEX_KEY = Kind(
    "index key",
    "an index item (an int or NumPy integer in [-10**9, 10**9], a Python bool, a slice of integers, forms or None, "
    f"None, ..., an IntArray or Mask of at most {MAX_AXES} axes, or a non-empty flat list of plain ints or plain "
    f"bools) or a tuple of at most {MAX_KEY} of them",
    is_index_key,
)
SLICE = Kind(
    "slice", "a slice whose start, stop and step are None, integers in [-10**9, 10**9], forms or ANY", _is_slice
)
MASK = Kind("mask", f"a Mask of at most {MAX_AXES} axes", is_mask)
NAME = Kind("name", "a str", is_text)
REDUCTION_NAME = Kind("reduction name", "a Reduction or str", is_reduction_name)
PRODUCT_NAME = Kind("product name", "a Product, Rule or str", is_product_name)
RULE = Kind("rule", "a Rule, a rule's name as a str, or the rule itself", is_rule)
CHAIN = Kind("chain", "a Chain", is_chain)
LIMIT = Kind("int", "an int", _is_python_int)
DTYPE = Kind(
    "dtype",
    "a dtype name (str), a NumPy or torch dtype, a NumPy scalar type, a Python number or its type, or a ZeroD",
    is_dtype,
)
DTYPE_NAME = Kind("dtype name", "a str", is_text)
CASTING = Kind("casting", "a str", is_text)
LAYOUT = Kind("layout", "a Layout", is_layout)
LAYOUT_OR_NONE = Kind(
    "layout or None", "",
    reason="checked by the rule: a Layout or None, TypeError otherwise",
)

FACTS = Kind("facts", "", reason="checked by the rule: a Facts or None, TypeError otherwise (facts.uses_facts)")
SETTINGS = Kind(
    "settings", "",
    reason="the other arguments of a found function, compared by value with those it was found under, never read",
)

_SHAPED = {"shape": SHAPE, "facts": FACTS}
_TWO = {"a": SHAPE, "b": SHAPE, "facts": FACTS}

TABLE: dict[Rule, dict[str, Kind]] = {
    # Axes.
    Rule.ARG_REDUCE: {**_SHAPED, "axis": AXES, "keepdims": KEEPDIMS},
    Rule.CUMULATIVE: {**_SHAPED, "axis": AXES},
    Rule.EXPAND_DIMS: {**_SHAPED, "axis": AXES},
    Rule.MOVEAXIS: {**_SHAPED, "source": AXES, "destination": AXES},
    Rule.NORMALIZE_AXES: {"axis": AXES, "rank": RANK},
    Rule.NORMALIZE_AXIS: {"axis": AXES, "rank": RANK},
    Rule.REDUCE: {**_SHAPED, "axis": REDUCED_AXES, "keepdims": KEEPDIMS, "needs_elements": BOOL, "scalar_axis": BOOL},
    Rule.REDUCE_SHAPE: {"name": REDUCTION_NAME, **_SHAPED, "axis": REDUCED_AXES, "keepdims": KEEPDIMS},
    Rule.REDUCE_SHAPE_NAMES: {},
    Rule.SQUEEZE: {**_SHAPED, "axis": AXES},
    Rule.SWAPAXES: {**_SHAPED, "axis1": AXES, "axis2": AXES},
    Rule.TRANSPOSE: {**_SHAPED, "axes": TRANSPOSE_AXES},
    # Broadcasting and the matrix product.
    Rule.BROADCAST: {"shapes": BROADCAST_OPERAND, "facts": FACTS},
    Rule.BROADCAST_ARRAYS: {"shapes": OPERAND, "facts": FACTS},
    Rule.BROADCAST_PAIR: {"a": SIZE, "b": SIZE, "facts": FACTS},
    Rule.BROADCAST_TO: {**_SHAPED, "target": NEW_SHAPE},
    Rule.CLIP: {"a": SHAPE, "a_min": SHAPE_OR_NONE, "a_max": SHAPE_OR_NONE, "facts": FACTS},
    Rule.MATCH_PAIR: {"a": SIZE, "b": SIZE, "facts": FACTS},
    Rule.MATMUL: _TWO,
    Rule.WHERE: {"condition": SHAPE, "x": SHAPE, "y": SHAPE, "facts": FACTS},
    # Other products.
    Rule.DOT: _TWO,
    Rule.INNER: _TWO,
    Rule.OUTER: _TWO,
    Rule.TENSORDOT: {**_TWO, "axes": TENSORDOT_AXES},
    Rule.VECDOT: {**_TWO, "axis": AXES},
    # Reshaping and joining.
    Rule.COLUMN_STACK: {"shapes": SHAPES, "facts": FACTS},
    Rule.CONCATENATE: {"shapes": SHAPES, "axis": AXES, "facts": FACTS},
    Rule.DSTACK: {"shapes": SHAPES, "facts": FACTS},
    Rule.HSTACK: {"shapes": SHAPES, "facts": FACTS},
    Rule.RESHAPE: {**_SHAPED, "newshape": NEW_SHAPE},
    Rule.STACK: {"shapes": SHAPES, "axis": AXES, "facts": FACTS},
    Rule.VSTACK: {"shapes": SHAPES, "facts": FACTS},
    # Other functions.
    Rule.ARGPARTITION: {**_SHAPED, "kth": KTH, "axis": AXES},
    Rule.DIFF: {**_SHAPED, "n": INTEGER, "axis": AXES, "prepend": SHAPE_OR_NONE, "append": SHAPE_OR_NONE},
    Rule.FUNCTION_SHAPE: {"name": NAME, "operands": Kind("operand or size", f"{SHAPE.forms}, or {SIZE.forms}",
                                                         is_new_shape),
                          "settings": SETTINGS, "facts": FACTS},
    Rule.LIKE: {**_SHAPED, "new_shape": NEW_SHAPE_OR_NONE},
    Rule.PAD: {**_SHAPED, "pad_width": PAD_WIDTH, "mode": NAME},
    Rule.PARTITION: {**_SHAPED, "kth": KTH, "axis": AXES},
    Rule.REPEAT: {**_SHAPED, "repeats": COUNTS, "axis": AXES},
    Rule.SEARCHSORTED: {"a": SHAPE, "v": SHAPE, "facts": FACTS},
    Rule.TILE: {**_SHAPED, "reps": COUNTS},
    # Indexing.
    Rule.ARGWHERE: {"mask": MASK, "facts": FACTS},
    Rule.FLATNONZERO: {"mask": MASK, "facts": FACTS},
    Rule.INDEX: {**_SHAPED, "key": INDEX_KEY},
    Rule.NONZERO: {"mask": MASK, "facts": FACTS},
    Rule.SLICE_LENGTH: {"size": SIZE, "item": SLICE, "facts": FACTS},
    # Repairs and chains.
    Rule.REPAIRS: {"rule": RULE, "operands": SHAPES, "expect": SHAPE_OR_NONE, "axis": AXES, "facts": FACTS},
    Rule.REPAIR_GRAPH: {
        "chain": CHAIN,
        "expect": SHAPE_OR_NONE,
        "facts": FACTS,
        "max_edits": LIMIT,
        "allow_insert": BOOL,
        "allow_guarded": BOOL,
        "max_candidates": LIMIT,
        "prove_view": BOOL,
    },
    Rule.REQUIRES: {"chain": CHAIN, "facts": FACTS, "expect": SHAPE_OR_NONE, "max_paths": LIMIT, "no_copy": BOOL},
    Rule.SYNTHESIZE_ADAPTER: {
        "source": SHAPE,
        "expect": SHAPE,
        "facts": FACTS,
        "layout": LAYOUT_OR_NONE,
        "zero_copy": BOOL,
        "max_candidates": LIMIT,
        "prove_view": BOOL,
    },
    # Element types.
    Rule.CAN_CAST: {"source": DTYPE, "target": DTYPE, "casting": CASTING},
    Rule.PRODUCT_DTYPE: {"name": PRODUCT_NAME, "a": DTYPE, "b": DTYPE},
    Rule.REDUCE_DTYPE: {"name": REDUCTION_NAME, "dtype": DTYPE},
    Rule.RESULT_TYPE: {"operands": DTYPE},
    Rule.UFUNC_DTYPE: {"name": DTYPE_NAME, "operands": DTYPE, "operator": BOOL},
    Rule.UFUNC_DTYPES: {"name": DTYPE_NAME, "operands": DTYPE, "operator": BOOL},
    Rule.UFUNC_METHOD_DTYPE: {"name": DTYPE_NAME, "dtype": DTYPE},
    Rule.UFUNC_NAMES: {},
    Rule.UFUNC_ARITY: {"name": DTYPE_NAME},
    Rule.REDUCTION_NAMES: {},
    Rule.PRODUCT_NAMES: {},
}
"""Each public rule's parameters, by name, and the kind of each: what the gate takes for it."""

_LAID = {"layout": LAYOUT, "facts": FACTS}

LAYOUT_TABLE: dict[str, dict[str, Kind]] = {
    "c_order": {"shape": SHAPE, "offset": STRIDE},
    "f_order": {"shape": SHAPE, "offset": STRIDE},
    "text": {"layout": LAYOUT},
    "index": {**_LAID, "key": INDEX_KEY},
    "transpose": {**_LAID, "axes": TRANSPOSE_AXES},
    "swapaxes": {**_LAID, "axis1": AXES, "axis2": AXES},
    "moveaxis": {**_LAID, "source": AXES, "destination": AXES},
    "expand_dims": {**_LAID, "axis": AXES},
    "squeeze": {**_LAID, "axis": AXES},
    "c_contiguous": _LAID,
    "f_contiguous": _LAID,
    "reshape": {**_LAID, "newshape": NEW_SHAPE},
    "ravel": _LAID,
    "overlap": {"a": LAYOUT, "b": LAYOUT, "facts": FACTS},
    "in_place": {"target": LAYOUT, "operand": LAYOUT, "facts": FACTS},
}
"""Each public function of `shaperules.layout`, by name, and the kind of each parameter."""


def _shown(value: object) -> str:
    """The type of a value refused, and for a Python number, a sequence or a text the value too, short.

    A NumPy scalar is shown as NumPy writes it, `np.True_` or `np.int64(2)`: its type alone would read as Python's.
    An integer too large to print cleanly is named by its bit length.
    """
    kind = type(value)
    if kind is int and abs(cast(int, value)).bit_length() > 200:
        return f"int of {cast(int, value).bit_length()} bits"
    if kind in (tuple, list, str, bytes, bool, int, float, complex):
        try:
            return f"{kind.__name__} {reprlib.repr(value)}"
        except ValueError:
            return kind.__name__
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.generic):
        return reprlib.repr(value)
    arrays = _arrays()
    if isinstance(value, arrays) and len(cast("IntArray", value).shape) <= MAX_AXES and not _is_array_item(value):
        return f"{kind.__name__} with an integer outside [-10**15, 10**15]"
    return kind.__name__


def _refuse(rule: str, argument: str, kind: Kind, value: object, where: str = "") -> UnsupportedArgument:
    message = f"{rule}: {argument} must be {kind.forms}{where}, not {_shown(value)}"
    return UnsupportedArgument(rule, argument, message)


# --- the forms a library narrows ---------------------------------------------------------------------------------


def _restricted(kind: Kind, forms: str, also: Callable[[object], bool]) -> Kind:
    """`kind`, taking only the values `also` takes too: a narrower kind, whose forms in words are `forms`."""
    check = kind.check
    assert check is not None
    return Kind(kind.name, forms, lambda value: check(value) and also(value), max_items=kind.max_items)


def _tuple_axes(value: object) -> bool:
    """None, one axis integer, or a `tuple` of them: no `list`."""
    return value is None or is_axis_int(value) or type(value) is tuple


def _not_one_axis(value: object) -> bool:
    return not is_axis_int(value)


def _shape_or_int(value: object) -> bool:
    return (type(value) is int and -SIZE_LIMIT <= value <= SIZE_LIMIT) or is_shape(value)


def _python_sizes(value: object) -> bool:
    """Whether an operand holds no NumPy integer inside a shape. One alone is for `Functions.int_as_shape` to take."""
    return not _is_shape_sequence(value) or not any(is_numpy_scalar(item) for item in cast("Sequence[object]", value))


@functools.cache
def narrowing(library: Library) -> Mapping[Kind, Kind]:
    """The kinds `library` takes fewer forms of, each to the narrower kind it takes, read from its record.

    - A library whose reductions take several axes only as tuples (`SeveralAxes.TUPLE`, NumPy) or hashable
      static arguments (`SeveralAxes.STATIC`, JAX) takes `REDUCED_AXES` only as None, one axis integer, or a
      `tuple` of them. torch (`SeveralAxes.LIST`) keeps `list`.
    - A library that takes no one integer as the axes of `transpose` (`Arguments.int_as_axes`, torch and JAX)
      takes None, or a `tuple` or `list` of axis integers.
    - A library that takes no NumPy integer as a scalar operand of `broadcast` (`Functions.int_as_shape`, torch)
      takes a shape or a Python `int` in `intp`.
    - A library whose `broadcast_shapes` takes no NumPy integer inside a shape either
      (`Functions.broadcast_numpy_sizes`, torch) takes shapes of Python `int`s there. `broadcast_arrays` stands for a
      call on arrays, whose shapes hold no NumPy integer, and takes both.
    """
    narrower: dict[Kind, Kind] = {}
    arguments = library.arguments
    if any(spelling in (SeveralAxes.TUPLE, SeveralAxes.STATIC) for spelling in arguments.several_axes.values()):
        narrower[REDUCED_AXES] = _restricted(
            REDUCED_AXES, f"None, {_AXIS_INT}, or a tuple of at most {MAX_AXES} of them", _tuple_axes,
        )
    if not arguments.int_as_axes:
        narrower[TRANSPOSE_AXES] = _restricted(
            TRANSPOSE_AXES, f"None, or a tuple or list of at most {MAX_AXES} integers ({_AXIS_INT})", _not_one_axis,
        )
    if Rule.BROADCAST not in library.functions.int_as_shape:
        forms = (
            f"a shape (a tuple or list of at most {MAX_AXES} {_SIZES}, or text), or an int in [-10**15, 10**15]"
        )
        narrower[OPERAND] = _restricted(OPERAND, forms, _shape_or_int)
        narrower[BROADCAST_OPERAND] = _restricted(BROADCAST_OPERAND, forms, _shape_or_int)
    if not library.functions.broadcast_numpy_sizes:
        forms = (
            f"a shape (a tuple or list of at most {MAX_AXES} sizes (ints in [-10**15, 10**15] and no NumPy integers, "
            "formulas as text such as 'n+1', forms, ANY) and at most one run such as '*B', or text), "
            "or an int in [-10**15, 10**15]"
        )
        narrower[BROADCAST_OPERAND] = _restricted(
            narrower.get(BROADCAST_OPERAND, BROADCAST_OPERAND), forms, _python_sizes,
        )
    return MappingProxyType(narrower)


# --- the check of a call --------------------------------------------------------------------------------------------


Check = Callable[[tuple[Any, ...], dict[str, Any]], None]


@dataclass(frozen=True)
class _Layout:
    """Where a rule's checked parameters are in a call: read from its signature once."""

    positional: tuple[tuple[int, str], ...]
    count: int
    rest: str | None
    keywords: frozenset[str]


def _layout(rule: _K, function: Callable[..., Any], table: Mapping[_K, Mapping[str, Kind]]) -> _Layout:
    kinds = table[rule]
    positional: list[tuple[int, str]] = []
    keywords: set[str] = set()
    rest: str | None = None
    count = 0
    parameters = inspect.signature(function).parameters
    for parameter in parameters.values():
        if parameter.name not in kinds:
            raise KeyError(f"{rule}: the gate's table has no kind for the parameter {parameter.name!r}")
        checked = kinds[parameter.name].check is not None
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD):
            if checked:
                positional.append((count, parameter.name))
            count += 1
        elif parameter.kind is parameter.VAR_POSITIONAL:
            rest = parameter.name if checked else None
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY) and checked:
            keywords.add(parameter.name)
    if stray := set(kinds) - set(parameters):
        raise KeyError(f"{rule}: the gate's table names parameters the rule does not have: {sorted(stray)}")
    return _Layout(tuple(positional), count, rest, frozenset(keywords))


def _check(rule: str, layout: _Layout, kinds: Mapping[str, Kind], where: Mapping[str, str]) -> Check:
    """The check of a call of `rule` against `kinds`, by parameter; `where` names the library a kind is narrowed for."""
    checked = tuple((at, argument, kinds[argument]) for at, argument in layout.positional)
    count = layout.count
    rest = None if layout.rest is None else (layout.rest, kinds[layout.rest])
    keywords = {argument: kinds[argument] for argument in layout.keywords}

    def check(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        given = len(args)
        for at, argument, kind in checked:
            if at < given and not kind.check(args[at]):  # type: ignore[misc]
                raise _refuse(rule, argument, kind, args[at], where.get(argument, ""))
        if rest is not None and given > count:
            argument, kind = rest
            if kind.max_items is not None and given - count > kind.max_items:
                raise UnsupportedArgument(
                    rule,
                    argument,
                    f"{rule}: {argument} takes at most {kind.max_items} operands, not {given - count}",
                )
            for value in args[count:]:
                if not kind.check(value):  # type: ignore[misc]
                    raise _refuse(rule, argument, kind, value, where.get(argument, ""))
        if kwargs:
            for argument, value in kwargs.items():
                kind = keywords.get(argument)  # type: ignore[assignment]
                if kind is not None and not kind.check(value):  # type: ignore[misc]
                    raise _refuse(rule, argument, kind, value, where.get(argument, ""))

    return check


class Gate:
    """What checks a call of one rule against its table, under each library: raising, or returning None.

    Called with the call's arguments and the library: `gate(args, kwargs, library)`. The positions and names of
    the parameters checked are read from the signature once, and the check for a library is made the first time
    the rule is asked under it, from its `narrowing`, and kept: never per call.
    """

    def __init__(
        self, rule: _K, function: Callable[..., Any], table: Mapping[_K, Mapping[str, Kind]],
        label: str | None = None,
    ) -> None:
        self.rule: str = rule.value if isinstance(rule, Rule) else rule
        self._key = rule
        self._label = self.rule if label is None else label
        self._table: Mapping[Any, Mapping[str, Kind]] = table
        self._layout = _layout(rule, function, table)
        self.made: dict[Library, Check] = {}
        self.base = self.of(NUMPY)

    def of(self, library: Library) -> Check:
        """The check of a call under `library`."""
        found = self.made.get(library)
        if found is None:
            narrower = narrowing(library)
            row = self._table[self._key]
            kinds = {argument: narrower.get(kind, kind) for argument, kind in row.items()}
            suffix = "" if library is NUMPY else f" under {library.name}"
            where = {argument: suffix for argument, kind in kinds.items() if kind is not row[argument]}
            found = _check(self._label, self._layout, kinds, where)
            self.made[library] = found
        return found

    def __call__(self, args: tuple[Any, ...], kwargs: dict[str, Any], library: Library) -> None:
        self.of(library)(args, kwargs)


def checker(rule: Rule | str, function: Callable[..., Any]) -> Gate:
    """The gate of `rule`, whose signature is `function`'s: see `Gate`."""
    return Gate(Rule(rule), function, TABLE)


def _decorate(
    key: _K, function: Callable[P, R], table: Mapping[_K, Mapping[str, Kind]], label: str | None = None
) -> Callable[P, R]:
    gate = Gate(key, function, table, label=label)
    made, base, get = gate.made, gate.base, LIBRARY.get

    @functools.wraps(function)
    def rule(*args: P.args, **kwargs: P.kwargs) -> R:
        library = get()
        (base if library is NUMPY else made.get(library) or gate.of(library))(args, kwargs)
        return function(*args, **kwargs)

    rule.gate = gate  # type: ignore[attr-defined]
    return rule


def gated(function: Callable[P, R]) -> Callable[P, R]:
    """Put the gate in front of a public rule: each call's arguments are checked before the rule is asked."""
    return _decorate(Rule(function.__name__), function, TABLE)


def gated_layout(function: Callable[P, R]) -> Callable[P, R]:
    """Put the gate in front of a public function of `shaperules.layout`."""
    return _decorate(function.__name__, function, LAYOUT_TABLE, label=f"layout.{function.__name__}")


def gate_of(function: Callable[..., Any]) -> Gate | None:
    """The check `gated` put in front of a rule, or None for a rule with no parameter checked."""
    return getattr(function, "gate", None)


def ungated(function: Callable[P, R]) -> Callable[P, R]:
    """The rule behind the gate, for a call from inside the library, whose arguments are already of a supported form."""
    return cast("Callable[P, R]", function.__wrapped__) if hasattr(function, "gate") else function  # type: ignore[attr-defined]

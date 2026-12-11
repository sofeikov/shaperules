"""The gate in front of every public rule: each argument is checked against the forms its kind takes, by exact type.

An argument is refused unless its form is on the list of its kind (#186). The check is by exact type, not by what an
object answers to: an `int` is `type(x) is int`, so a bool, an `IntEnum` member and any other subclass of `int` are
refused; a sequence is a `tuple` or a `list`, so a namedtuple, a generator, a set, a dict and a `range` are refused;
an array is exactly `numpy.ndarray` with an integer dtype, so `np.matrix`, a masked array, a string array and a
tensor are refused. Nothing here imports NumPy: a value that is a NumPy object was made with NumPy loaded.

`TABLE` gives each rule's parameters their kinds, and `gated` puts the check in front of a rule once, at import: the
rule body sees only the forms its kinds take, so no argument is read twice and no foreign `__index__` runs inside a
rule. The gate checks forms only: a value of a supported form that the library rejects, a negative count, an axis
out of range or an integer past `intp`, is the rule's to refuse, as before.

The gate passes the forms it takes as they are, not converted: the rules model the libraries' differences between
the spellings it takes (a list of axes where NumPy's reductions written in C take only a tuple, an array of axes JAX
cannot hash, a NumPy array torch does not take as an `int`, a `uint64` NumPy will not cast to `intp`), so converting
a list to a tuple or a NumPy integer to an `int` here would change their answers. See `docs/reference/arguments.md`.

A library takes fewer forms than NumPy in some places, and the gate takes fewer there under it: `narrowing` reads them
from the library's record (`Library`), and each rule's gate is built once for each library it is asked under, the
library read from `_context.LIBRARY`. torch reads each argument by the type its function declares, so no NumPy array
is an argument there and no NumPy bool a bool (`Arguments.declared_types`); JAX hashes the axes of some of its
reductions (`SeveralAxes.STATIC`), so under it the axes of a reduction are only what hashes. A form a library does
not take is unsupported under it: `UnsupportedArgument`, as for a form no library takes.
"""
from __future__ import annotations

import functools
import inspect
import reprlib
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ParamSpec, TypeVar, cast

from ._context import LIBRARY
from ._libraries import NUMPY, Library
from ._libraries.records import SeveralAxes
from .dims import AnyDim, Run
from .forms import PolyForm
from .outcome import UnsupportedArgument

P = ParamSpec("P")
R = TypeVar("R")


class _Numpy:
    """NumPy's types the gate takes, once NumPy is loaded: `numpy.integer`, `numpy.ndarray` and `numpy.bool_`."""

    loaded = False
    integer: type = type(None)
    ndarray: type = type(None)
    bool_: type = type(None)
    timedelta64: type = type(None)


def _numpy() -> type[_Numpy] | None:
    """NumPy's types, or None where NumPy is not loaded: then no value is a NumPy object."""
    if _Numpy.loaded:
        return _Numpy
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return None
    _Numpy.integer, _Numpy.ndarray, _Numpy.bool_ = numpy.integer, numpy.ndarray, numpy.bool_
    # `timedelta64` derives from `numpy.signedinteger`, and is no integer.
    _Numpy.timedelta64 = numpy.timedelta64
    _Numpy.loaded = True
    return _Numpy


def is_int(value: object) -> bool:
    """One integer: an `int` that is not a bool nor of a subclass, a NumPy integer, or a 0-d integer `ndarray`."""
    if type(value) is int:
        return True
    numpy = _numpy()
    if numpy is None:
        return False
    if type(value) is numpy.ndarray:
        return value.ndim == 0 and value.dtype.kind in "iu"  # type: ignore[attr-defined]
    return isinstance(value, numpy.integer) and not isinstance(value, numpy.timedelta64)


def is_scalar_int(value: object) -> bool:
    """One integer that is not an array: an `int` that is not a bool nor of a subclass, or a NumPy integer."""
    if type(value) is int:
        return True
    numpy = _numpy()
    return numpy is not None and isinstance(value, numpy.integer) and not isinstance(value, numpy.timedelta64)


def _holds_array(value: object) -> bool:
    """Whether a value is a NumPy array, or a `tuple` or a `list` that holds one at any depth."""
    numpy = _numpy()
    if numpy is None:
        return False
    if type(value) is numpy.ndarray:
        return True
    kind = type(value)
    return (kind is tuple or kind is list) and any(_holds_array(item) for item in value)  # type: ignore[attr-defined]


def is_bool(value: object) -> bool:
    """One bool: a Python `bool` or a NumPy bool scalar."""
    if type(value) is bool:
        return True
    numpy = _numpy()
    return numpy is not None and type(value) is numpy.bool_


def _is_scalar_mask(value: object) -> bool:
    """A bool in an index key: a Python bool, a NumPy bool scalar, or a 0-d bool `ndarray`."""
    if is_bool(value):
        return True
    numpy = _numpy()
    return (
        numpy is not None and type(value) is numpy.ndarray
        and value.ndim == 0 and value.dtype.kind == "b"  # type: ignore[attr-defined]
    )


def _is_int_array(value: object, most: int) -> bool:
    """Exactly a NumPy `ndarray` of an integer dtype with at most `most` axes."""
    numpy = _numpy()
    return (
        numpy is not None and type(value) is numpy.ndarray
        and value.ndim <= most and value.dtype.kind in "iu"  # type: ignore[attr-defined]
    )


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


_SIZE_TYPES = frozenset({int, str, PolyForm, AnyDim})
_SHAPE_ITEM_TYPES = _SIZE_TYPES | {Run}


def is_ints(value: object) -> bool:
    """Several integers: a `tuple` or a `list` of integers, or a 1-d integer `ndarray`."""
    if _is_sequence(value):
        return all(type(item) is int or is_int(item) for item in value)  # type: ignore[attr-defined]
    return _is_int_array(value, 1)


def is_axes(value: object) -> bool:
    """None, one integer, or several."""
    return value is None or type(value) is int or is_int(value) or is_ints(value)


def is_size(value: object) -> bool:
    """One size: an integer, a formula as text, a form or `ANY`."""
    return type(value) in _SIZE_TYPES or is_int(value)


def is_shape(value: object) -> bool:
    """A shape: a text, or a `tuple` or a `list` of sizes and runs."""
    if _is_shape_sequence(value):
        for item in value:  # type: ignore[attr-defined]
            if type(item) not in _SHAPE_ITEM_TYPES and not is_int(item):
                return False
        return True
    return type(value) is str


def _optional(check: Callable[[object], bool]) -> Callable[[object], bool]:
    return lambda value: value is None or check(value)


def is_operand(value: object) -> bool:
    """An operand of `broadcast`: a shape, or one integer or a 1-d integer array, which the library reads as one."""
    return is_shape(value) or is_int(value) or _is_int_array(value, 1)


def is_new_shape(value: object) -> bool:
    """A shape given as an argument of the library's function: a shape, one size, or a 1-d integer array."""
    return is_shape(value) or is_size(value) or _is_int_array(value, 1)


def is_shapes(value: object) -> bool:
    """Several operands' shapes: a `tuple` or a `list` of shapes."""
    return _is_sequence(value) and all(is_shape(item) for item in value)  # type: ignore[attr-defined]


def is_counts(value: object) -> bool:
    """One count or several: sizes, alone or in a `tuple` or a `list`, or a 1-d integer array."""
    if is_size(value):
        return True
    if _is_sequence(value):
        return all(is_size(item) for item in value)  # type: ignore[attr-defined]
    return _is_int_array(value, 1)


def is_kth(value: object) -> bool:
    """One position or several: integers, alone or in a `tuple` or a `list`, or a 1-d integer array."""
    return is_int(value) or is_ints(value)


def is_pad_width(value: object) -> bool:
    """One width, a sequence of widths, or a sequence of pairs of widths; or an integer array of up to two axes."""
    if is_size(value):
        return True
    if _is_sequence(value):
        for item in value:  # type: ignore[attr-defined]
            if is_size(item):
                continue
            if not _is_sequence(item) or not all(is_size(inner) for inner in item):
                return False
        return True
    return _is_int_array(value, 2)


def is_tensordot_axes(value: object) -> bool:
    """A count of axes, or a pair of the axes of each operand; or an integer array of a pair, of one axis or two.

    A pair has two items: NumPy unpacks a sequence or an array of any other length into two and raises `ValueError`.
    """
    if is_int(value):
        return True
    if _is_sequence(value):
        return len(value) == 2 and all(is_int(item) or is_ints(item) for item in value)  # type: ignore[arg-type, attr-defined]
    return _is_int_array(value, 2) and len(value) == 2  # type: ignore[arg-type]


def _is_slice(value: object) -> bool:
    """A slice whose start, stop and step are each None, one integer, a form or `ANY`."""
    if type(value) is not slice:
        return False
    for part in (value.start, value.stop, value.step):
        if part is not None and type(part) is not PolyForm and type(part) is not AnyDim and not is_int(part):
            return False
    return True


def _is_listed(value: object) -> bool:
    """A list in an index key, or a tuple inside it: integers and bools, nested in lists and tuples."""
    for item in value:  # type: ignore[attr-defined]
        if type(item) is int or is_int(item) or _is_scalar_mask(item):
            continue
        if not _is_sequence(item) or not _is_listed(item):
            return False
    return True


_ARRAYS: tuple[type, ...] = ()


def _is_index_item(value: object) -> bool:
    """One item of an index key."""
    global _ARRAYS
    if value is None or value is Ellipsis:
        return True
    kind = type(value)
    if kind is int or kind is bool:
        return True
    if kind is slice:
        return _is_slice(value)
    if kind is list or kind is tuple:
        return _is_listed(value)
    if not _ARRAYS:
        # `indexing` holds the rule the gate is put in front of: its classes are read once it is loaded.
        from .indexing import IntArray, Mask

        _ARRAYS = (IntArray, Mask)
    return isinstance(value, _ARRAYS) or is_int(value) or _is_scalar_mask(value)


def is_index_key(value: object) -> bool:
    """An index key: one item, or a `tuple` of them."""
    if type(value) is tuple:
        return all(_is_index_item(item) for item in value)
    return _is_index_item(value)


def is_mask(value: object) -> bool:
    """A `Mask`."""
    from .indexing import Mask

    return isinstance(value, Mask)


def is_text(value: object) -> bool:
    """A `str`, exactly."""
    return type(value) is str


def is_rule(value: object) -> bool:
    """A rule, by its name as text or as the function."""
    return type(value) is str or callable(value)


def is_chain(value: object) -> bool:
    """A `Chain`."""
    from .chains import Chain

    return isinstance(value, Chain)


def _is_python_int(value: object) -> bool:
    """A Python `int` alone (not a bool, subclass or NumPy integer)."""
    return type(value) is int


@dataclass(frozen=True, eq=False)
class Kind:
    """A kind of argument: what checks a value's form, and the forms in words for the message.

    A kind with no check passes every value to the rule, for a parameter that is not an integer nor a sequence:
    `reason` says why. `plain` is the forms in words with no NumPy array among them, for a library that takes none
    (`narrowing`). Kinds are compared by identity: two parameters of one check may be narrowed apart.
    """

    name: str
    forms: str
    check: Callable[[object], bool] | None = None
    reason: str = ""
    plain: str = ""


_ONE = "an int, a NumPy integer or a 0-d integer array"
_ONE_PLAIN = "an int or a NumPy integer"
_SIZES = "sizes (ints, NumPy integers, formulas as text such as 'n+1', forms, ANY) and at most one run such as '*B'"

AXES = Kind(
    "axes", f"None, {_ONE}, or a tuple, list or 1-d integer array of them", is_axes,
    plain=f"None, {_ONE_PLAIN}, or a tuple or list of them",
)
REDUCED_AXES = Kind("axes", AXES.forms, is_axes, plain=AXES.plain)
"""The axes of a reduction: those of `AXES`, narrowed apart under a library that hashes them."""
TRANSPOSE_AXES = Kind("axes", AXES.forms, is_axes, plain=AXES.plain)
"""The axes of `transpose`: those of `AXES`, narrowed apart under a library that takes no one integer there."""
INTEGER = Kind("integer", _ONE, is_int, plain=_ONE_PLAIN)
BOOL = Kind("bool", "a bool or a NumPy bool", is_bool)
KEEPDIMS = Kind("bool", BOOL.forms, is_bool)
"""`keepdims` of a reduction: a bool, narrowed apart under a library that takes only Python's."""
SHAPE = Kind("shape", f"a shape: a tuple or list of {_SIZES}, or the same as text such as '(n, 3)'", is_shape)
SHAPE_OR_NONE = Kind("shape or None", f"None or {SHAPE.forms}", _optional(is_shape))
OPERAND = Kind(
    "operand", f"a shape (a tuple or list of {_SIZES}, or text), or {_ONE} or a 1-d integer array", is_operand,
)
NEW_SHAPE = Kind(
    "new shape",
    f"one size, or a tuple, list or 1-d integer array of sizes ({_SIZES}), or text such as '(n, 3)'",
    is_new_shape,
    plain=f"one size, or a tuple or list of sizes ({_SIZES}), or text such as '(n, 3)'",
)
NEW_SHAPE_OR_NONE = Kind(
    "new shape or None", f"None or {NEW_SHAPE.forms}", _optional(is_new_shape), plain=f"None or {NEW_SHAPE.plain}",
)
SHAPES = Kind("shapes", "a tuple or list of shapes, each a tuple or list of sizes or a text", is_shapes)
SIZE = Kind("size", "a size: an int, a NumPy integer, a 0-d integer array, a formula as text, a form or ANY", is_size)
COUNTS = Kind(
    "counts",
    "a count (an int, a NumPy integer, a 0-d integer array, or a size such as 'k'), "
    "or a tuple, list or 1-d integer array of them",
    is_counts,
    plain="a count (an int, a NumPy integer, or a size such as 'k'), or a tuple or list of them",
)
KTH = Kind(
    "kth", f"{_ONE}, or a tuple, list or 1-d integer array of them", is_kth,
    plain=f"{_ONE_PLAIN}, or a tuple or list of them",
)
PAD_WIDTH = Kind(
    "pad widths",
    "a width (an int, a NumPy integer, a 0-d integer array, or a size such as 'k'), a tuple or list of widths "
    "or of pairs of widths, or an integer array of at most two axes",
    is_pad_width,
    plain="a width (an int, a NumPy integer, or a size such as 'k'), or a tuple or list of widths or of pairs of "
    "widths",
)
TENSORDOT_AXES = Kind(
    "tensordot axes",
    f"{_ONE}, a pair of the axes of each operand (each {_ONE}, or a tuple, list or 1-d integer array of them), "
    "or an integer array of a pair",
    is_tensordot_axes,
    plain=f"{_ONE_PLAIN}, or a pair of the axes of each operand (each {_ONE_PLAIN}, or a tuple or list of them)",
)
INDEX_KEY = Kind(
    "index key",
    "an index item (an int, a NumPy integer, a bool, a slice of integers, forms or None, None, ..., an IntArray, "
    "a Mask, or a list of ints and bools) or a tuple of them",
    is_index_key,
)
SLICE = Kind("slice", "a slice whose start, stop and step are None, integers, forms or ANY", _is_slice)
MASK = Kind("mask", "a Mask", is_mask)
NAME = Kind("name", "a str", is_text)
RULE = Kind("rule", "a rule's name as a str, or the rule itself", is_rule)
CHAIN = Kind("chain", "a Chain", is_chain)
LIMIT = Kind("int", "an int", _is_python_int)

FACTS = Kind("facts", "", reason="checked by the rule: a Facts or None, TypeError otherwise (facts.uses_facts)")
DTYPE = Kind(
    "dtype", "",
    reason="an element type, a Python scalar or a 0-d operand, read by the library's element-type tables, which "
    "answer for any value",
)
DTYPE_NAME = Kind(
    "dtype name", "", reason="a function's name, looked up in the library's element-type tables, Unknown when absent",
)
CASTING = Kind(
    "casting", "", reason="a casting rule, read as the library reads it: NumPy's TypeError for one that is not text",
)
SETTINGS = Kind(
    "settings", "",
    reason="the other arguments of a found function, compared by value with those it was found under, never read",
)

_SHAPED = {"shape": SHAPE, "facts": FACTS}
_TWO = {"a": SHAPE, "b": SHAPE, "facts": FACTS}

TABLE: dict[str, dict[str, Kind]] = {
    # Axes.
    "arg_reduce": {**_SHAPED, "axis": AXES, "keepdims": KEEPDIMS},
    "cumulative": {**_SHAPED, "axis": AXES},
    "expand_dims": {**_SHAPED, "axis": AXES},
    "moveaxis": {**_SHAPED, "source": AXES, "destination": AXES},
    "normalize_axes": {"axis": AXES, "rank": INTEGER},
    "normalize_axis": {"axis": AXES, "rank": INTEGER},
    "reduce": {**_SHAPED, "axis": REDUCED_AXES, "keepdims": KEEPDIMS, "needs_elements": BOOL, "scalar_axis": BOOL},
    "reduce_shape": {"name": NAME, **_SHAPED, "axis": REDUCED_AXES, "keepdims": KEEPDIMS},
    "reduce_shape_names": {},
    "squeeze": {**_SHAPED, "axis": AXES},
    "swapaxes": {**_SHAPED, "axis1": AXES, "axis2": AXES},
    "transpose": {**_SHAPED, "axes": TRANSPOSE_AXES},
    # Broadcasting and the matrix product.
    "broadcast": {"shapes": OPERAND, "facts": FACTS},
    "broadcast_arrays": {"shapes": OPERAND, "facts": FACTS},
    "broadcast_pair": {"a": SIZE, "b": SIZE, "facts": FACTS},
    "broadcast_to": {**_SHAPED, "target": NEW_SHAPE},
    "clip": {"a": SHAPE, "a_min": SHAPE_OR_NONE, "a_max": SHAPE_OR_NONE, "facts": FACTS},
    "match_pair": {"a": SIZE, "b": SIZE, "facts": FACTS},
    "matmul": _TWO,
    "where": {"condition": SHAPE, "x": SHAPE, "y": SHAPE, "facts": FACTS},
    # Other products.
    "dot": _TWO,
    "inner": _TWO,
    "outer": _TWO,
    "tensordot": {**_TWO, "axes": TENSORDOT_AXES},
    "vecdot": {**_TWO, "axis": AXES},
    # Reshaping and joining.
    "column_stack": {"shapes": SHAPES, "facts": FACTS},
    "concatenate": {"shapes": SHAPES, "axis": AXES, "facts": FACTS},
    "dstack": {"shapes": SHAPES, "facts": FACTS},
    "hstack": {"shapes": SHAPES, "facts": FACTS},
    "reshape": {**_SHAPED, "newshape": NEW_SHAPE},
    "stack": {"shapes": SHAPES, "axis": AXES, "facts": FACTS},
    "vstack": {"shapes": SHAPES, "facts": FACTS},
    # Other functions.
    "argpartition": {**_SHAPED, "kth": KTH, "axis": AXES},
    "diff": {**_SHAPED, "n": INTEGER, "axis": AXES, "prepend": SHAPE_OR_NONE, "append": SHAPE_OR_NONE},
    "function_shape": {"name": NAME, "operands": Kind("operand or size", f"{SHAPE.forms}, or {SIZE.forms}",
                                                      lambda value: is_shape(value) or is_size(value)),
                       "settings": SETTINGS, "facts": FACTS},
    "like": {**_SHAPED, "new_shape": NEW_SHAPE_OR_NONE},
    "pad": {**_SHAPED, "pad_width": PAD_WIDTH, "mode": NAME},
    "partition": {**_SHAPED, "kth": KTH, "axis": AXES},
    "repeat": {**_SHAPED, "repeats": COUNTS, "axis": AXES},
    "searchsorted": {"a": SHAPE, "v": SHAPE, "facts": FACTS},
    "tile": {**_SHAPED, "reps": COUNTS},
    # Indexing.
    "argwhere": {"mask": MASK, "facts": FACTS},
    "flatnonzero": {"mask": MASK, "facts": FACTS},
    "index": {**_SHAPED, "key": INDEX_KEY},
    "nonzero": {"mask": MASK, "facts": FACTS},
    "slice_length": {"size": SIZE, "item": SLICE, "facts": FACTS},
    # Repairs and chains.
    "repairs": {"rule": RULE, "operands": SHAPES, "expect": SHAPE_OR_NONE, "axis": AXES, "facts": FACTS},
    "requires": {"chain": CHAIN, "facts": FACTS, "expect": SHAPE_OR_NONE, "max_paths": LIMIT},
    # Element types.
    "can_cast": {"source": DTYPE, "target": DTYPE, "casting": CASTING},
    "product_dtype": {"name": DTYPE_NAME, "a": DTYPE, "b": DTYPE},
    "reduce_dtype": {"name": DTYPE_NAME, "dtype": DTYPE},
    "result_type": {"operands": DTYPE},
    "ufunc_dtype": {"name": DTYPE_NAME, "operands": DTYPE, "operator": BOOL},
    "ufunc_dtypes": {"name": DTYPE_NAME, "operands": DTYPE, "operator": BOOL},
    "ufunc_method_dtype": {"name": DTYPE_NAME, "dtype": DTYPE},
    "ufunc_names": {},
    "ufunc_arity": {"name": DTYPE_NAME},
    "reduction_names": {},
    "product_names": {},
}
"""Each public rule's parameters, by name, and the kind of each: what the gate takes for it.

A kind with no check passes its values to the rule, for parameters that are not integers nor sequences of them:
element types, names, `facts`, the settings of a found function. Every rule `Dialect` holds is here, with every
parameter of its signature (`tests/test_gate.py`).
"""


def _shown(value: object) -> str:
    """The type of a value refused, and for a Python number, a sequence or a text the value too, short.

    A NumPy scalar is shown as NumPy writes it, `np.True_` or `np.int64(2)`: its type alone would read as Python's.
    """
    name = type(value).__name__
    if type(value) in (tuple, list, str, bytes, bool, int, float, complex):
        return f"{name} {reprlib.repr(value)}"
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.generic):
        return reprlib.repr(value)
    return name


def _refuse(rule: str, argument: str, kind: Kind, value: object, where: str = "") -> UnsupportedArgument:
    message = f"{rule}: {argument} must be {kind.forms}{where}, not {_shown(value)}"
    return UnsupportedArgument(rule, argument, message)


# --- the forms a library narrows ---------------------------------------------------------------------------------


def _restricted(kind: Kind, forms: str, also: Callable[[object], bool]) -> Kind:
    """`kind`, taking only the values `also` takes too: a narrower kind, whose forms in words are `forms`."""
    check = kind.check
    assert check is not None
    return Kind(kind.name, forms, lambda value: check(value) and also(value), plain=kind.plain)


def _no_array(value: object) -> bool:
    return not _holds_array(value)


def _python_bool(value: object) -> bool:
    return type(value) is bool


def _hashable_axes(value: object) -> bool:
    """None, one integer that is not an array, or a `tuple` of them: what hashes, as a static argument must."""
    if value is None or is_scalar_int(value):
        return True
    return type(value) is tuple and all(is_scalar_int(item) for item in value)


def _not_one(value: object) -> bool:
    return not is_int(value)


def _shape_or_int(value: object) -> bool:
    return type(value) is int or is_shape(value)


def _no_numpy_bool(value: object) -> bool:
    """Whether no item of an index key is a NumPy bool scalar: a list of them is an array, which is a key."""
    numpy = _numpy()
    if numpy is None:
        return True
    items = value if type(value) is tuple else (value,)
    return not any(type(item) is numpy.bool_ for item in items)


_DECLARED: tuple[Kind, ...] = (
    INTEGER, AXES, REDUCED_AXES, TRANSPOSE_AXES, NEW_SHAPE, NEW_SHAPE_OR_NONE, COUNTS, KTH, PAD_WIDTH, TENSORDOT_AXES,
)
"""The kinds that take a NumPy array among their forms, as an argument of the library's own function."""


@functools.cache
def narrowing(library: Library) -> Mapping[Kind, Kind]:
    """The kinds `library` takes fewer forms of than NumPy, each to the narrower kind it takes, read from its record.

    - A library that reads each argument by the type its function declares (`Arguments.declared_types`, torch)
      takes no NumPy array, of any number of axes, alone or in a sequence, where an integer or several go, and
      only a Python bool as `keepdims`: its integers are Python ints and NumPy integers, its bools Python's.
    - A library that hashes the axes of some of its reductions (`SeveralAxes.STATIC`, JAX) takes the axes of
      every reduction only as None, one integer that is not an array, or a `tuple` of them: what hashes.
    - A library that takes no one integer as the axes of `transpose` (`Arguments.int_as_axes`, torch and JAX) takes
      None or several there.
    - A library that takes no one integer of NumPy's as a shape (`Functions.int_as_shape`, torch) takes a shape or
      a Python int as an operand of `broadcast`.
    - A library that takes no NumPy bool as an item of an index key (`Indexing.numpy_bool`, torch and JAX) takes
      no NumPy bool scalar there; a 0-d bool array and a list of NumPy bools are keys under it.

    NumPy's is empty. Made once for each library, and kept.
    """
    narrower: dict[Kind, Kind] = {}
    arguments = library.arguments
    declared = arguments.declared_types
    if declared:
        for kind in _DECLARED:
            narrower[kind] = _restricted(kind, kind.plain, _no_array)
        narrower[KEEPDIMS] = _restricted(KEEPDIMS, "a Python bool", _python_bool)
    if any(spelling is SeveralAxes.STATIC for spelling in arguments.several_axes.values()):
        hashed = narrower.get(REDUCED_AXES, REDUCED_AXES)
        narrower[REDUCED_AXES] = _restricted(hashed, f"None, {_ONE_PLAIN}, or a tuple of them", _hashable_axes)
    if not arguments.int_as_axes:
        several = "a tuple or list" if declared else "a tuple, list or 1-d integer array"
        one = _ONE_PLAIN if declared else _ONE
        axes = narrower.get(TRANSPOSE_AXES, TRANSPOSE_AXES)
        narrower[TRANSPOSE_AXES] = _restricted(axes, f"None, or {several} of integers ({one})", _not_one)
    if not library.functions.int_as_shape:
        forms = f"a shape (a tuple or list of {_SIZES}, or text), or an int"
        narrower[OPERAND] = _restricted(OPERAND, forms, _shape_or_int)
    if not library.indexing.numpy_bool:
        forms = INDEX_KEY.forms.replace("a bool,", "a bool (not a NumPy bool),")
        narrower[INDEX_KEY] = _restricted(INDEX_KEY, forms, _no_numpy_bool)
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


def _layout(rule: str, function: Callable[..., Any]) -> _Layout:
    kinds = TABLE[rule]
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
    """What checks a call of one rule against `TABLE`, under each library: raising, or returning None.

    Called with the call's arguments and the library: `gate(args, kwargs, library)`. The positions and names of
    the parameters checked are read from the signature once, and the check for a library is made the first time
    the rule is asked under it, from its `narrowing`, and kept: never per call.

    Raises:
        KeyError: When made, where `TABLE` has no entry for the rule or for one of its parameters.
    """

    def __init__(self, rule: str, function: Callable[..., Any]) -> None:
        self.rule = rule
        self._layout = _layout(rule, function)
        self.made: dict[Library, Check] = {}
        self.base = self.made[NUMPY] = _check(rule, self._layout, TABLE[rule], {})

    def of(self, library: Library) -> Check:
        """The check of a call under `library`."""
        found = self.made.get(library)
        if found is None:
            narrower = narrowing(library)
            kinds = {argument: narrower.get(kind, kind) for argument, kind in TABLE[self.rule].items()}
            where = {argument: f" under {library.name}" for argument, kind in kinds.items()
                     if kind is not TABLE[self.rule][argument]}
            found = self.base if not where else _check(self.rule, self._layout, kinds, where)
            self.made[library] = found
        return found

    def __call__(self, args: tuple[Any, ...], kwargs: dict[str, Any], library: Library) -> None:
        self.of(library)(args, kwargs)


def checker(rule: str, function: Callable[..., Any]) -> Gate:
    """The gate of `rule`, whose signature is `function`'s: see `Gate`."""
    return Gate(rule, function)


def gated(function: Callable[P, R]) -> Callable[P, R]:
    """Put the gate in front of a public rule: each call's arguments are checked before the rule is asked.

    The rule is found in `TABLE` by the function's name, and checked under the library the call is asked for,
    `_context.LIBRARY`. The gate is kept as the wrapper's `gate`, for the `Dialect`'s guards, which read the
    arguments before the rule does.

    Raises:
        UnsupportedArgument: On a call, for an argument whose form its kind does not take under the library.
    """
    gate = checker(function.__name__, function)
    made, base, get = gate.made, gate.base, LIBRARY.get

    @functools.wraps(function)
    def rule(*args: P.args, **kwargs: P.kwargs) -> R:
        library = get()
        (base if library is NUMPY else made.get(library) or gate.of(library))(args, kwargs)
        return function(*args, **kwargs)

    rule.gate = gate  # type: ignore[attr-defined]
    return rule


def gate_of(function: Callable[..., Any]) -> Gate | None:
    """The check `gated` put in front of a rule, or None for a rule with no parameter checked."""
    return getattr(function, "gate", None)


def ungated(function: Callable[P, R]) -> Callable[P, R]:
    """The rule behind the gate, for a call from inside the library, whose arguments are already of a supported form.

    A rule that calls another public rule calls it so: the gate is not paid twice in one call.
    """
    return cast("Callable[P, R]", function.__wrapped__) if hasattr(function, "gate") else function  # type: ignore[attr-defined]


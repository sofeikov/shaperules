"""The argument forms the rules support, kind by kind, as docs/reference/arguments.md lists them (#186).

Written apart from the gate (`shaperules._gate`), from the page: the tests hold the gate to these, so that a form the
gate lets through or turns away by mistake fails. Every other form raises `sr.UnsupportedArgument`.
"""
from __future__ import annotations

import numpy as np

import shaperules as sr
from shaperules.dims import _formula, listed
from shaperules.forms import Floor

AXIS_LIMIT = 1024
MAX_AXES = 32
MAX_KEY = 32
SIZE_LIMIT = 10**15
CONTROL_LIMIT = 10**9


def _scalar_int(value: object) -> bool:
    """An exact `int`, or a signed or small unsigned NumPy integer scalar (never `uint64` or `timedelta64`)."""
    if type(value) is int:
        return True
    if not isinstance(value, np.integer) or isinstance(value, np.timedelta64):
        return False
    return not (isinstance(value, np.unsignedinteger) and value.itemsize >= 8)


def _int_within(value: object, limit: int) -> bool:
    return _scalar_int(value) and -limit <= int(value) <= limit  # type: ignore[call-overload]


def _poly_within(form: sr.Form, limit: int) -> bool:
    seen: set[int] = set()
    stack = [form]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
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
    stripped = text.strip()
    if stripped == "?" or stripped.isidentifier():
        return True
    try:
        parsed = _formula(stripped)
    except ValueError:
        return True
    if type(parsed) is int:
        return -limit <= parsed <= limit
    if type(parsed) is sr.Form:
        return _poly_within(parsed, limit)
    return True


def _text_shape_within(text: str, limit: int) -> bool:
    try:
        parts = listed(text)
    except ValueError:
        return True
    explicit = 0
    for part in parts:
        if part.startswith("*"):
            continue
        explicit += 1
        if explicit > MAX_AXES or not _text_size_within(part, limit):
            return False
    return True


def _size_within(value: object, limit: int) -> bool:
    if _int_within(value, limit) or value is sr.ANY:
        return True
    if type(value) is str:
        return _text_size_within(value, limit)
    if type(value) is sr.Form:
        return _poly_within(value, limit)
    return False


def axis_int(value: object) -> bool:
    """One axis-range integer: a supported scalar integer in `[-1024, 1024]`."""
    return _int_within(value, AXIS_LIMIT)


def integer(value: object) -> bool:
    """One size-range integer: a supported scalar integer in `[-10**15, 10**15]`."""
    return _int_within(value, SIZE_LIMIT)


def control_int(value: object) -> bool:
    """One control-argument integer: a supported scalar integer in `[-10**9, 10**9]`."""
    return _int_within(value, CONTROL_LIMIT)


def sequence(value: object) -> bool:
    """Exactly a tuple or a list."""
    return type(value) in (tuple, list)


def axis_ints(value: object) -> bool:
    """Several axis-range integers: a tuple or a list of at most `MAX_AXES` of them."""
    return sequence(value) and len(value) <= MAX_AXES and all(axis_int(item) for item in value)  # type: ignore[arg-type,attr-defined]


def control_ints(value: object) -> bool:
    """Several control-range integers: a tuple or a list of them."""
    return sequence(value) and all(control_int(item) for item in value)  # type: ignore[attr-defined]


def axes(value: object) -> bool:
    """An axis argument: None, one axis-range integer, or a tuple or list of them."""
    return value is None or axis_int(value) or axis_ints(value)


def reduced_axes(value: object) -> bool:
    """Reduction axes under NumPy: None, one axis-range integer, or a tuple of at most `MAX_AXES` of them."""
    if value is None or axis_int(value):
        return True
    return type(value) is tuple and len(value) <= MAX_AXES and all(axis_int(item) for item in value)


def boolean(value: object) -> bool:
    """An exact Python `bool`, never `np.bool_`."""
    return type(value) is bool


def size(value: object) -> bool:
    """One size: a size-range integer, a formula as text, a form or `ANY`."""
    return _size_within(value, SIZE_LIMIT)


def control_size(value: object) -> bool:
    """One control-argument size: a control-range integer, a formula as text, a form or `ANY`."""
    return _size_within(value, CONTROL_LIMIT)


def shape(value: object) -> bool:
    """An operand's shape: text, or a tuple or a list of at most `MAX_AXES` explicit sizes and runs."""
    if type(value) is str:
        return _text_shape_within(value, SIZE_LIMIT)
    if not sequence(value):
        return False
    explicit = 0
    for one in value:  # type: ignore[attr-defined]
        if type(one) is sr.Run or (type(one) is str and one.strip().startswith("*")):
            continue
        explicit += 1
        if explicit > MAX_AXES or not size(one):
            return False
    return True


def new_shape(value: object) -> bool:
    """A shape given as the function's argument: a shape or one size."""
    if type(value) is str:
        return _text_shape_within(value, SIZE_LIMIT)
    return shape(value) or size(value)


def operand(value: object) -> bool:
    """An operand of `broadcast`: a shape or one size-range integer."""
    return shape(value) or integer(value)


def counts(value: object) -> bool:
    """One count or several: control-range sizes, alone or in a tuple or a list."""
    return control_size(value) or (sequence(value) and all(control_size(item) for item in value))  # type: ignore[attr-defined]


def kth(value: object) -> bool:
    """One position or several: control-range integers, alone or in a tuple or a list."""
    return control_int(value) or control_ints(value)


def pad_width(value: object) -> bool:
    """One width, a non-empty sequence of widths, or a non-empty regular sequence of non-empty width sequences."""
    if control_size(value):
        return True
    if not sequence(value) or not value:
        return False
    if all(control_size(item) for item in value):  # type: ignore[attr-defined]
        return True
    first = value[0]  # type: ignore[index]
    if not sequence(first) or not first:
        return False
    width = len(first)
    return all(
        sequence(item) and len(item) == width and all(control_size(inner) for inner in item)  # type: ignore[attr-defined]
        for item in value  # type: ignore[attr-defined]
    )


def tensordot_axes(value: object) -> bool:
    """A count of axes, or a pair: the axes of each operand."""
    if axis_int(value):
        return True
    return sequence(value) and len(value) == 2 and all(  # type: ignore[arg-type]
        axis_int(item) or axis_ints(item) for item in value  # type: ignore[attr-defined]
    )


def _listed(value: object) -> bool:
    """A non-empty flat list of plain `int`s in `[-10**9, 10**9]` or plain `bool`s."""
    if type(value) is not list or not value:
        return False
    first = type(value[0])
    if first is int:
        return all(type(item) is int and -CONTROL_LIMIT <= item <= CONTROL_LIMIT for item in value)
    if first is bool:
        return all(type(item) is bool for item in value)
    return False


def _part(value: object) -> bool:
    if value is None or control_int(value) or value is sr.ANY:
        return True
    return type(value) is sr.Form and _poly_within(value, CONTROL_LIMIT)


def item(value: object) -> bool:
    """One item of an index key."""
    if value is None or value is Ellipsis or control_int(value) or boolean(value):
        return True
    if type(value) is slice:
        return all(_part(part) for part in (value.start, value.stop, value.step))
    if type(value) is list:
        return _listed(value)
    if isinstance(value, (sr.IntArray, sr.Mask)):
        return len(value.shape) <= MAX_AXES
    return False


def key(value: object) -> bool:
    """An index key: one item, or a tuple of at most `MAX_KEY` of them."""
    if type(value) is tuple:
        return len(value) <= MAX_KEY and all(item(one) for one in value)
    return item(value)

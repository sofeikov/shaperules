"""The argument forms the rules support, kind by kind, as docs/reference/arguments.md lists them (#186).

Written apart from the gate (`shaperules._gate`), from the page: the tests hold the gate to these, so that a form the
gate lets through or turns away by mistake fails. Every other form raises `sr.UnsupportedArgument`.
"""
from __future__ import annotations

import numpy as np

import shaperules as sr

C_INT = 2**31
INTP = 2**63


def _scalar_int(value: object) -> bool:
    """An exact `int`, or a signed or small unsigned NumPy integer scalar (never `uint64` or `timedelta64`)."""
    if type(value) is int:
        return True
    if not isinstance(value, np.integer) or isinstance(value, np.timedelta64):
        return False
    return not (isinstance(value, np.unsignedinteger) and value.itemsize >= 8)


def axis_int(value: object) -> bool:
    """One axis-range integer: a supported scalar integer in `[-2**31, 2**31 - 1]`."""
    return _scalar_int(value) and -C_INT <= int(value) < C_INT  # type: ignore[call-overload]


def integer(value: object) -> bool:
    """One size-range integer: a supported scalar integer in `[-2**63, 2**63 - 1]`."""
    return _scalar_int(value) and -INTP <= int(value) < INTP  # type: ignore[call-overload]


def sequence(value: object) -> bool:
    """Exactly a tuple or a list."""
    return type(value) in (tuple, list)


def axis_ints(value: object) -> bool:
    """Several axis-range integers: a tuple or a list of them."""
    return sequence(value) and all(axis_int(item) for item in value)  # type: ignore[attr-defined]


def integers(value: object) -> bool:
    """Several size-range integers: a tuple or a list of them."""
    return sequence(value) and all(integer(item) for item in value)  # type: ignore[attr-defined]


def axes(value: object) -> bool:
    """An axis argument: None, one axis-range integer, or a tuple or list of them."""
    return value is None or axis_int(value) or axis_ints(value)


def reduced_axes(value: object) -> bool:
    """Reduction axes under NumPy: None, one axis-range integer, or a tuple of them (never a list)."""
    if value is None or axis_int(value):
        return True
    return type(value) is tuple and all(axis_int(item) for item in value)


def boolean(value: object) -> bool:
    """An exact Python `bool`, never `np.bool_`."""
    return type(value) is bool


def size(value: object) -> bool:
    """One size: a size-range integer, a formula as text, a form or `ANY`."""
    return integer(value) or type(value) in (str, sr.Form) or value is sr.ANY


def shape(value: object) -> bool:
    """An operand's shape: text, or a tuple or a list of sizes and runs."""
    if type(value) is str:
        return True
    return sequence(value) and all(size(item) or type(item) is sr.Run for item in value)  # type: ignore[attr-defined]


def new_shape(value: object) -> bool:
    """A shape given as the function's argument: a shape or one size."""
    return shape(value) or size(value)


def operand(value: object) -> bool:
    """An operand of `broadcast`: a shape or one size-range integer."""
    return shape(value) or integer(value)


def counts(value: object) -> bool:
    """One count or several: sizes, alone or in a tuple or a list."""
    return size(value) or (sequence(value) and all(size(item) for item in value))  # type: ignore[attr-defined]


def kth(value: object) -> bool:
    """One position or several: size-range integers, alone or in a tuple or a list."""
    return integer(value) or integers(value)


def pad_width(value: object) -> bool:
    """One width, a non-empty sequence of widths, or a non-empty regular sequence of non-empty width sequences."""
    if size(value):
        return True
    if not sequence(value) or not value:
        return False
    if all(size(item) for item in value):  # type: ignore[attr-defined]
        return True
    first = value[0]  # type: ignore[index]
    if not sequence(first) or not first:
        return False
    width = len(first)
    return all(
        sequence(item) and len(item) == width and all(size(inner) for inner in item)  # type: ignore[attr-defined]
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
    """A non-empty flat list of plain `intp` `int`s or plain `bool`s."""
    if type(value) is not list or not value:
        return False
    first = type(value[0])
    if first is int:
        return all(type(item) is int and -INTP <= item < INTP for item in value)
    if first is bool:
        return all(type(item) is bool for item in value)
    return False


def _part(value: object) -> bool:
    return value is None or integer(value) or type(value) is sr.Form or value is sr.ANY


def item(value: object) -> bool:
    """One item of an index key."""
    if value is None or value is Ellipsis or integer(value) or boolean(value):
        return True
    if type(value) is slice:
        return all(_part(part) for part in (value.start, value.stop, value.step))
    if type(value) is list:
        return _listed(value)
    return isinstance(value, (sr.IntArray, sr.Mask))


def key(value: object) -> bool:
    """An index key: one item, or a tuple of them."""
    if type(value) is tuple:
        return all(item(one) for one in value)
    return item(value)

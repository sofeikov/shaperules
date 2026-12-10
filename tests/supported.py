"""The argument forms the rules support, kind by kind, as docs/reference/arguments.md lists them (#186).

Written apart from the gate (`shaperules._gate`), from the page: the tests hold the gate to these, so that a form the
gate lets through or turns away by mistake fails. Every other form raises `sr.UnsupportedArgument`.
"""
from __future__ import annotations

from typing import Any

import numpy as np

import shaperules as sr


def integer(value: object) -> bool:
    """One integer: an `int` (not a bool, not a subclass), a NumPy integer, or a 0-d integer array."""
    if type(value) is int:
        return True
    if type(value) is np.ndarray:
        return value.ndim == 0 and value.dtype.kind in "iu"
    return isinstance(value, np.integer) and not isinstance(value, np.timedelta64)


def array(value: object, most: int = 1) -> bool:
    """Exactly a NumPy array of an integer type, with at most `most` axes."""
    return type(value) is np.ndarray and value.ndim <= most and value.dtype.kind in "iu"


def sequence(value: object) -> bool:
    """Exactly a tuple or a list."""
    return type(value) in (tuple, list)


def integers(value: object) -> bool:
    """Several integers: a tuple or a list of them, or a 1-d integer array."""
    return (sequence(value) and all(integer(item) for item in value)) or array(value)  # type: ignore[attr-defined]


def axes(value: object) -> bool:
    """An axis argument: None, one integer, or several."""
    return value is None or integer(value) or integers(value)


def boolean(value: object) -> bool:
    """A bool or a NumPy bool scalar."""
    return type(value) in (bool, np.bool_)


def size(value: object) -> bool:
    """One size: an integer, a formula as text, a form or `ANY`."""
    return integer(value) or type(value) in (str, sr.Form) or value is sr.ANY


def shape(value: object) -> bool:
    """An operand's shape: text, or a tuple or a list of sizes and runs."""
    if type(value) is str:
        return True
    return sequence(value) and all(size(item) or type(item) is sr.Run for item in value)  # type: ignore[attr-defined]


def new_shape(value: object) -> bool:
    """A shape given as the function's argument: a shape, one size, or a 1-d integer array."""
    return shape(value) or size(value) or array(value)


def operand(value: object) -> bool:
    """An operand of `broadcast`: a shape, one integer, or a 1-d integer array."""
    return shape(value) or integer(value) or array(value)


def counts(value: object) -> bool:
    """One count or several: sizes, alone or in a tuple or a list, or a 1-d integer array."""
    return size(value) or (sequence(value) and all(size(item) for item in value)) or array(value)  # type: ignore[attr-defined]


def kth(value: object) -> bool:
    """One position or several."""
    return integer(value) or integers(value)


def pad_width(value: object) -> bool:
    """One width, widths, or pairs of widths; or an integer array of up to two axes."""
    if size(value) or array(value, 2):
        return True
    return sequence(value) and all(
        size(item) or (sequence(item) and all(size(inner) for inner in item)) for item in value  # type: ignore[attr-defined]
    )


def tensordot_axes(value: object) -> bool:
    """A count of axes, or a pair: the axes of each operand; or an integer array of a pair, of one axis or two."""
    if integer(value):
        return True
    if array(value, 2):
        return len(value) == 2  # type: ignore[arg-type]
    return sequence(value) and len(value) == 2 and all(  # type: ignore[arg-type]
        integer(item) or integers(item) for item in value  # type: ignore[attr-defined]
    )


def _scalar_mask(value: object) -> bool:
    return boolean(value) or (type(value) is np.ndarray and value.ndim == 0 and value.dtype.kind == "b")


def _listed(value: Any) -> bool:
    return all(integer(item) or _scalar_mask(item) or (sequence(item) and _listed(item)) for item in value)


def _part(value: object) -> bool:
    return value is None or integer(value) or type(value) is sr.Form or value is sr.ANY


def item(value: object) -> bool:
    """One item of an index key."""
    if value is None or value is Ellipsis or integer(value) or _scalar_mask(value):
        return True
    if type(value) is slice:
        return all(_part(part) for part in (value.start, value.stop, value.step))
    if sequence(value):
        return _listed(value)
    return isinstance(value, (sr.IntArray, sr.Mask))


def key(value: object) -> bool:
    """An index key: one item, or a tuple of them."""
    if type(value) is tuple:
        return all(item(one) for one in value)
    return item(value)

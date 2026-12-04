"""Basic indexing: integers, slices, `None` and `...`."""
from __future__ import annotations

import operator
from collections.abc import Sequence
from types import EllipsisType

from . import _fast, forms
from ._assemble import assemble
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Shape,
    ShapeLike,
    add,
    as_shape,
    at_least,
    at_most,
    dim,
    floordiv,
    fmt,
    fmt_shape,
    sub,
)
from .outcome import Known, Outcome, Unknown, refused

IndexItem = int | slice | None | EllipsisType
"""One item of a basic index."""


def index(shape: ShapeLike | str, key: IndexItem | Sequence[IndexItem]) -> Outcome[Shape]:
    """The shape of `a[key]` for a basic index.

    A basic index holds integers, slices of integers, `None` and at most
    one `...`. An integer removes its axis, a slice keeps it with a new
    size, `None` adds an axis of size 1, and `...` stands for the axes not
    named. Indexing by arrays or masks is not covered.

    Args:
        shape: The shape of the array.
        key: The index: one item, or a tuple of them.

    Returns:
        The shape selected. NumPy raises `IndexError` where this answers
        `Refused`: too many indices, an integer out of bounds, two `...`.

    Example:
        >>> from shaperules import index
        >>> index((10, 4), (slice(2, 8, 2), None, 0)).value
        (3, 1)
    """
    fast = _fast.index(shape, key)
    if fast is not None:
        return fast
    return general_index(shape, key)


def general_index(shape: ShapeLike | str, key: IndexItem | Sequence[IndexItem]) -> Outcome[Shape]:
    """`index` without the fast path for integer shapes; the same answer, slower."""
    operand = as_shape(shape)
    items = [_item(item) for item in (key if isinstance(key, tuple) else (key,))]
    if sum(1 for item in items if item is Ellipsis) > 1:
        return refused("index-ellipsis", "an index can only have a single ellipsis ('...')", "IndexError")
    consuming = sum(1 for item in items if item is not None and item is not Ellipsis)
    if consuming > len(operand):
        return refused(
            "index-too-many",
            f"too many indices for an array of shape {fmt_shape(operand)}: {consuming} given",
            "IndexError",
        )
    if not any(item is Ellipsis for item in items):
        items.append(Ellipsis)
    parts: list[Dim | Outcome[Dim] | Outcome[Shape]] = []
    axis = 0
    for item in items:
        if item is None:
            parts.append(1)
        elif item is Ellipsis:
            skipped = len(operand) - consuming
            parts.extend(operand[axis:axis + skipped])
            axis += skipped
        elif isinstance(item, slice):
            parts.append(_slice_length(operand[axis], item))
            axis += 1
        else:
            parts.append(_integer(operand[axis], item, axis))
            axis += 1
    return assemble(parts)


def _item(item: object) -> IndexItem:
    """One item of a basic index, an integer of any integer type as an `int`."""
    if item is None or item is Ellipsis or isinstance(item, slice):
        return item
    if not isinstance(item, bool):
        try:
            return operator.index(item)  # type: ignore[arg-type]
        except TypeError:
            pass
    raise TypeError(f"not a basic index: {item!r}")


def _integer(size: Dim, position: int, axis: int) -> Outcome[Shape]:
    """An integer index: no axis in the result, and a bounds check."""
    needed = position + 1 if position >= 0 else -position
    if at_least(size, needed):
        return Known(())
    refusal = refused(
        "index-out-of-bounds",
        f"index {position} is out of bounds for axis {axis} with size {fmt(size)}",
        "IndexError",
    )
    if at_most(size, needed - 1):
        return refusal
    return Unknown(f"index {position} needs {fmt(size)} to be at least {needed}", Known(()))


def slice_length(size: DimLike, item: slice) -> Outcome[Dim]:
    """How many elements a slice selects from an axis.

    For a known size this is `len(range(*item.indices(size)))`. For a
    formula the answer is `Known` where one formula holds for every
    assignment (`n[::2]` is `(n+1)//2`, `n[:]` is `n`) and `Unknown`
    with the usual reading otherwise (`n[1:]` is `n-1` unless `n` is 0).

    Args:
        size: The size of the axis.
        item: The slice. Its start, stop and step are integers or None.

    Returns:
        The number of elements selected.

    Raises:
        ValueError: When the step is 0, as NumPy and Python do.
        TypeError: When a part of the slice is not an integer or None.
    """
    return _slice_length(dim(size), item)


def _slice_length(size: Dim, item: slice) -> Outcome[Dim]:
    start, stop, step = (_part(item.start), _part(item.stop), _part(item.step))
    if step == 0:
        raise ValueError("slice step cannot be zero")
    stride = 1 if step is None else step
    if isinstance(size, int):
        return Known(len(range(*slice(start, stop, stride).indices(size))))
    if isinstance(size, AnyDim):
        if start is None and stop is None and abs(stride) == 1:
            return Known(ANY)
        return Unknown("the size of the axis sliced is not known", Known(ANY))
    if stride < 0:
        return _backward(size, start, stop, -stride)
    # Where each end falls, as a formula over the size, when one formula
    # holds for every assignment; `sure` records whether it does.
    low, low_sure = _forward_bound(size, start, default=0)
    high, high_sure = _forward_bound(size, stop, default=None)
    span = sub(high, low)
    if isinstance(span, AnyDim):
        return Unknown(f"the slice of an axis of size {fmt(size)} has no formula", Known(ANY))
    if isinstance(span, int):
        count: Dim = _ceil_div(span, stride) if span > 0 else 0
    else:
        count = _ceil_div(span, stride)
    if low_sure and high_sure:
        if isinstance(span, int) or _never_negative(span):
            return Known(count)
        if _never_positive(span):
            return Known(0)
    return Unknown(
        f"the slice selects {fmt(count)} elements only when the axis, of size {fmt(size)}, is long enough",
        Known(count),
    )


def _forward_bound(size: Dim, bound: int | None, default: int | None) -> tuple[Dim, bool]:
    """Where a start or a stop falls for a positive step.

    Returns the position as a formula and whether that formula is certain.
    The clamped position is `min(bound, size)` for a non-negative bound
    and `max(size + bound, 0)` for a negative one.
    """
    if bound is None:
        return (size, True) if default is None else (default, True)
    if bound >= 0:
        if at_least(size, bound):
            return bound, True
        if at_most(size, bound):
            return size, True
        return bound, False
    moved = add(size, bound)
    if at_least(size, -bound):
        return moved, True
    if at_most(size, -bound):
        return 0, True
    return moved, False


def _backward(size: Dim, start: int | None, stop: int | None, stride: int) -> Outcome[Dim]:
    """A slice with a negative step: only the whole axis has one formula."""
    if start is None and stop is None:
        return Known(_ceil_div(size, stride))
    return Unknown(
        f"a backward slice with bounds over an axis of size {fmt(size)} has no one formula",
        Known(ANY),
    )


def _ceil_div(value: Dim, stride: int) -> Dim:
    if stride == 1:
        return value
    return floordiv(add(value, stride - 1), stride)


def _never_negative(value: Dim) -> bool:
    """Whether a difference of positions is at least 0 for every assignment."""
    if isinstance(value, (int, AnyDim)):
        return isinstance(value, int) and value >= 0
    low = forms.lower_bound(value)
    return low is not None and low >= 0


def _never_positive(value: Dim) -> bool:
    """Whether a difference of positions is at most 0 for every assignment."""
    if isinstance(value, (int, AnyDim)):
        return isinstance(value, int) and value <= 0
    high = forms.upper_bound(value)
    return high is not None and high <= 0


def _part(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        raise TypeError(f"slice indices must be integers or None, not {type(value).__name__}")
    return operator.index(value)

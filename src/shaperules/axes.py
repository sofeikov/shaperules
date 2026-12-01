"""Rules that remove, add or reorder axes: reductions, running totals, transposes, squeezes."""
from __future__ import annotations

import operator
from collections.abc import Sequence

from ._assemble import assemble
from .dims import Dim, Shape, ShapeLike, as_shape, at_least, can_be, fmt, fmt_shape, prod
from .outcome import Known, Outcome, Refused, Unknown, refused

Axis = int | Sequence[int] | None
"""An `axis` argument: one axis, several, or None."""


def normalize_axis(axis: int, rank: int) -> int | Refused:
    """Bring one axis into `range(rank)`, the way NumPy counts from the end.

    Args:
        axis: The axis, negative to count from the last.
        rank: The number of axes.

    Returns:
        The axis as a non-negative index, or the refusal NumPy's
        `AxisError` stands for.
    """
    axis = _index(axis)
    if not -rank <= axis < rank:
        return refused(
            "axis-out-of-range",
            f"axis {axis} is out of bounds for an array of {rank} dimension{'s' if rank != 1 else ''}",
            "AxisError",
        )
    return axis % rank if rank else 0


def normalize_axes(axis: Axis, rank: int) -> tuple[int, ...] | Refused:
    """Bring an `axis` argument to a tuple of distinct non-negative axes.

    Args:
        axis: One axis, several, or None for all of them.
        rank: The number of axes.

    Returns:
        The axes in the order given, or the refusal for an axis out of
        range (`AxisError`) or named twice (`ValueError`).
    """
    if axis is None:
        return tuple(range(rank))
    wanted = (axis,) if isinstance(axis, int) else tuple(axis)
    out: list[int] = []
    for one in wanted:
        fixed = normalize_axis(_index(one), rank)
        if isinstance(fixed, Refused):
            return fixed
        if fixed in out:
            return refused("axis-repeated", f"axis {one} is named twice")
        out.append(fixed)
    return tuple(out)


def reduce(
    shape: ShapeLike | str,
    axis: Axis = None,
    keepdims: bool = False,
    *,
    needs_elements: bool = False,
    scalar_axis: bool = True,
) -> Outcome[Shape]:
    """The shape of a reduction: `sum`, `prod`, `any`, `max`, `mean`, and the like.

    Args:
        shape: The shape of the operand.
        axis: The axis or axes reduced, or None for all of them.
        keepdims: Keep each reduced axis with size 1.
        needs_elements: True for a reduction with no value for an empty
            input (`max`, `min`, `ptp`): NumPy raises `ValueError` when
            the axes reduced hold no element.
        scalar_axis: Whether the function accepts `axis=0` or `axis=-1`
            for an array with no axes, where the axis names nothing.
            `sum`, `prod`, `max`, `min`, `any`, `all`, `ptp` and
            `count_nonzero` do. Pass False for `mean`, `std`, `var`,
            `median` and `average`, which raise `AxisError` there.

    Returns:
        The shape of the result.

    Raises:
        TypeError: When an axis is not an integer. A bool is not one.
    """
    operand = as_shape(shape)
    axes = normalize_axes(_scalar_axis(operand, axis) if scalar_axis else axis, len(operand))
    if isinstance(axes, Refused):
        return axes
    out: Shape = tuple(
        d if i not in axes else 1
        for i, d in enumerate(operand)
        if keepdims or i not in axes
    )
    if not needs_elements:
        return Known(out)
    return _needing_elements(operand, axes, out)


def arg_reduce(shape: ShapeLike | str, axis: int | None = None, keepdims: bool = False) -> Outcome[Shape]:
    """The shape of `argmax` or `argmin`.

    Args:
        shape: The shape of the operand.
        axis: The one axis searched, or None to search the flattened array.
        keepdims: Keep the searched axes with size 1.

    Returns:
        The shape of the result. NumPy raises `ValueError` for an empty
        search, and this answers `Refused` there.
    """
    if axis is not None and not isinstance(axis, int):
        return refused("axis-not-integer", "argmax and argmin take one axis", "TypeError")
    return reduce(shape, axis, keepdims, needs_elements=True)


def _needing_elements(operand: Shape, axes: tuple[int, ...], out: Shape) -> Outcome[Shape]:
    reduced = [operand[i] for i in axes]
    count = prod(reduced)
    if isinstance(count, int) and count == 0:
        return refused("reduce-empty", "the reduction has no identity and its axes hold no element")
    if all(at_least(d, 1) for d in reduced):
        return Known(out)
    listing = ", ".join(fmt(d) for d in reduced if not at_least(d, 1))
    return Unknown(f"the reduction needs an element: {listing} must not be 0", Known(out))


def cumulative(shape: ShapeLike | str, axis: int | None = None) -> Outcome[Shape]:
    """The shape of a running total: `cumsum`, `cumprod`.

    Args:
        shape: The shape of the operand.
        axis: The axis accumulated along, or None to accumulate over the
            flattened array.

    Returns:
        The operand's shape with an axis, else one axis holding every element.
    """
    operand = as_shape(shape)
    if axis is None:
        return Known((prod(operand),))
    if not operand:
        # NumPy treats a scalar as one element along axis 0 or -1.
        if _index(axis) in (0, -1):
            return Known((1,))
        return _as_refused(normalize_axis(axis, 0))
    fixed = normalize_axis(_index(axis), len(operand))
    if isinstance(fixed, Refused):
        return fixed
    return Known(operand)


def transpose(shape: ShapeLike | str, axes: Sequence[int] | None = None) -> Outcome[Shape]:
    """The shape of a transpose: `a.T`, `numpy.transpose`.

    Args:
        shape: The shape of the operand.
        axes: The new order of the axes, or None to reverse them.

    Returns:
        The reordered shape. NumPy raises `ValueError` for a wrong count
        or a repeated axis, `AxisError` for an axis out of range.
    """
    operand = as_shape(shape)
    if axes is None:
        return Known(operand[::-1])
    order = tuple(axes)
    if len(order) != len(operand):
        return refused(
            "transpose-count",
            f"transpose: {len(order)} axes given for an array of {len(operand)} dimensions",
        )
    fixed = normalize_axes(order, len(operand))
    if isinstance(fixed, Refused):
        return fixed
    return Known(tuple(operand[i] for i in fixed))


def swapaxes(shape: ShapeLike | str, axis1: int, axis2: int) -> Outcome[Shape]:
    """The shape after two axes change places: `numpy.swapaxes`.

    Args:
        shape: The shape of the operand.
        axis1: One axis.
        axis2: The other.

    Returns:
        The shape with the two sizes exchanged.
    """
    operand = list(as_shape(shape))
    first = normalize_axis(_index(axis1), len(operand))
    if isinstance(first, Refused):
        return first
    second = normalize_axis(_index(axis2), len(operand))
    if isinstance(second, Refused):
        return second
    operand[first], operand[second] = operand[second], operand[first]
    return Known(tuple(operand))


def moveaxis(
    shape: ShapeLike | str,
    source: int | Sequence[int],
    destination: int | Sequence[int],
) -> Outcome[Shape]:
    """The shape after axes move to new places: `numpy.moveaxis`.

    Args:
        shape: The shape of the operand.
        source: The axis or axes to move.
        destination: Where each goes, in the result.

    Returns:
        The shape with those axes moved and the others kept in order.
    """
    operand = as_shape(shape)
    sources = normalize_axes(_listed(source), len(operand))
    if isinstance(sources, Refused):
        return sources
    targets = normalize_axes(_listed(destination), len(operand))
    if isinstance(targets, Refused):
        return targets
    if len(sources) != len(targets):
        return refused("moveaxis-count", "moveaxis: source and destination name different numbers of axes")
    order = [i for i in range(len(operand)) if i not in sources]
    for target, origin in sorted(zip(targets, sources, strict=True)):
        order.insert(target, origin)
    return Known(tuple(operand[i] for i in order))


def squeeze(shape: ShapeLike | str, axis: Axis = None) -> Outcome[Shape]:
    """The shape with axes of size 1 removed: `numpy.squeeze`.

    Args:
        shape: The shape of the operand.
        axis: The axes to remove, each of which must have size 1, or None
            to remove every axis of size 1.

    Returns:
        The squeezed shape. With `axis=None` a size that may or may not be
        1 makes the answer `Unknown`: the rank itself depends on it.
    """
    operand = as_shape(shape)
    if axis is None:
        doubtful = [d for d in operand if not isinstance(d, int) and can_be(d, 1)]
        kept = tuple(d for d in operand if not (isinstance(d, int) and d == 1))
        if not doubtful:
            return Known(kept)
        listing = ", ".join(fmt(d) for d in doubtful)
        return Unknown(f"an axis is removed only when its size is 1: {listing}", Known(kept))
    axes = normalize_axes(_scalar_axis(operand, axis), len(operand))
    if isinstance(axes, Refused):
        return axes
    parts: list[Dim | Outcome[Dim] | Outcome[Shape]] = []
    for i, d in enumerate(operand):
        if i not in axes:
            parts.append(d)
            continue
        if isinstance(d, int) and d == 1:
            continue
        if not can_be(d, 1):
            return refused(
                "squeeze-size",
                f"squeeze: axis {i} of {fmt_shape(operand)} has size {fmt(d)}, not 1",
            )
        parts.append(Unknown(f"squeeze: {fmt(d)} must be 1", Known(())))
    return assemble(parts)


def expand_dims(shape: ShapeLike | str, axis: int | Sequence[int]) -> Outcome[Shape]:
    """The shape with new axes of size 1: `numpy.expand_dims`.

    Args:
        shape: The shape of the operand.
        axis: Where the new axes go, counted in the result.

    Returns:
        The expanded shape.
    """
    operand = as_shape(shape)
    wanted = _listed(axis)
    axes = normalize_axes(wanted, len(operand) + len(wanted))
    if isinstance(axes, Refused):
        return axes
    rest = iter(operand)
    return Known(tuple(1 if i in axes else next(rest) for i in range(len(operand) + len(wanted))))


def _scalar_axis(operand: Shape, axis: Axis) -> Axis:
    """An `axis` argument as NumPy reads it for an array with no axes.

    NumPy lets a single axis of 0 or -1 through for a scalar, where it
    names nothing; the same axis inside a tuple is out of range.
    """
    if not operand and isinstance(axis, int) and not isinstance(axis, bool) and axis in (0, -1):
        return ()
    return axis


def _listed(axis: int | Sequence[int]) -> tuple[int, ...]:
    return (axis,) if isinstance(axis, int) else tuple(axis)


def _index(value: object) -> int:
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        raise TypeError(f"an axis is an integer, not {type(value).__name__}")
    return operator.index(value)


def _as_refused(value: int | Refused) -> Refused:
    assert isinstance(value, Refused)
    return value

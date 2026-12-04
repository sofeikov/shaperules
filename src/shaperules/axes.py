"""Rules that remove, add or reorder axes: reductions, running totals, transposes, squeezes."""
from __future__ import annotations

import operator
from collections.abc import Sequence

from ._assemble import assemble
from .dims import Dim, Shape, ShapeLike, as_shape, at_least, can_be, fmt, fmt_shape, prod
from .facts import Facts, uses_facts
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
            axis=axis,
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
            return refused("axis-repeated", f"axis {one} is named twice", axis=_index(one))
        out.append(fixed)
    return tuple(out)


@uses_facts
def reduce(
    shape: ShapeLike | str,
    axis: Axis = None,
    keepdims: bool = False,
    *,
    needs_elements: bool = False,
    scalar_axis: bool = True,
    facts: Facts | None = None,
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
        facts: Facts about the names, which the proofs use. None states none.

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


@uses_facts
def arg_reduce(
    shape: ShapeLike | str, axis: int | None = None, keepdims: bool = False, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `argmax` or `argmin`.

    Args:
        shape: The shape of the operand.
        axis: The one axis searched, or None to search the flattened array.
        keepdims: Keep the searched axes with size 1.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the result. NumPy raises `ValueError` for an empty
        search, and this answers `Refused` there.
    """
    if axis is not None and not isinstance(axis, int):
        return refused("axis-not-integer", "argmax and argmin take one axis", "TypeError")
    return reduce(shape, axis, keepdims, needs_elements=True)


# How each reduction NumPy has by name treats the cases the others differ in.
# "plain": any axes, an empty axis is fine, `axis=0` passes for a scalar.
# "needs-elements": the same, and an empty reduction is a ValueError.
# "strict": `axis=0` for a scalar is an AxisError.
# "average": strict, and an empty result is a ZeroDivisionError.
# "arg": one axis only, and an empty search is a ValueError.
# "by-dtype": plain for a float array and strict for an integer one, which
#   NumPy hands to `mean`, `std` or `var` as it holds no NaN.
# "nanarg": arg, except that a tuple of axes that is not valid raises
#   AxisError for a float array and TypeError for an integer one.
# "quantile": strict, and an empty reduction is an IndexError. For one
#   quantile: `q` a number, not an array of them.
_REDUCTIONS: dict[str, str] = {
    "sum": "plain", "prod": "plain", "nansum": "plain", "nanprod": "plain",
    "any": "plain", "all": "plain", "count_nonzero": "plain",
    "nanmean": "by-dtype", "nanstd": "by-dtype", "nanvar": "by-dtype",
    "max": "needs-elements", "min": "needs-elements", "amax": "needs-elements", "amin": "needs-elements",
    "nanmax": "needs-elements", "nanmin": "needs-elements", "ptp": "needs-elements",
    "mean": "strict", "std": "strict", "var": "strict", "median": "strict", "nanmedian": "strict",
    "average": "average",
    "argmax": "arg", "argmin": "arg",
    "nanargmax": "nanarg", "nanargmin": "nanarg",
    "quantile": "quantile", "percentile": "quantile",
    "nanquantile": "strict", "nanpercentile": "strict",
}


# The reductions NumPy 2.1 to 2.4 run through one helper that fails for
# several axes, or none, when an axis that stays is empty.
_SEVERAL_AXES_QUIRK = frozenset({"median", "quantile", "percentile", "nanquantile", "nanpercentile"})


def reduce_shape_names() -> tuple[str, ...]:
    """The reductions `reduce_shape` knows, by their NumPy names.

    Returns:
        The names, sorted.
    """
    return tuple(sorted(_REDUCTIONS))


@uses_facts
def reduce_shape(
    name: str, shape: ShapeLike | str, axis: Axis = None, keepdims: bool = False, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of a reduction, by the name NumPy gives it.

    The reductions agree on the shape of a valid call and differ in what
    they refuse. `numpy.max` raises for an empty axis and `numpy.sum`
    does not. `numpy.mean` and `numpy.median` raise for `axis=0` on an
    array with no axes, where `numpy.sum` and `numpy.nanmean` accept it.
    `numpy.argmax` takes one axis only. `numpy.average` raises
    `ZeroDivisionError` when its result has no elements. `numpy.nanmean`,
    `numpy.nanstd` and `numpy.nanvar` accept `axis=0` on an array with
    no axes when it holds floats and raise when it holds integers, so
    the answer there is `Unknown`. So is `numpy.median` over several
    axes, or over none, when an axis that stays may have size 0: NumPy
    before 2.5 raises there. This rule knows which is which, so a
    caller does not pass the flags of `reduce` itself.

    Args:
        name: The reduction's NumPy name: `"sum"`, `"nanmax"`, `"median"`.
            `reduce_shape_names` lists them.
        shape: The shape of the operand.
        axis: The axis or axes reduced, or None for all of them.
        keepdims: Keep each reduced axis with size 1.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the result. `Unknown` when the name is not covered.

    Raises:
        TypeError: When an axis is not an integer. A bool is not one.

    Example:
        >>> from shaperules import reduce_shape
        >>> reduce_shape("sum", (), axis=0)
        Known(value=())
        >>> reduce_shape("median", (), axis=0).refusal.raises
        'AxisError'
        >>> reduce_shape("max", (0, 3), axis=0).refusal.kind
        'reduce-empty'
    """
    kind = _REDUCTIONS.get(name)
    if kind is None:
        return Unknown(f"reduction {name!r} is not covered")
    if kind == "arg":
        if axis is not None and not isinstance(axis, int):
            return refused("axis-not-integer", f"{name} takes one axis", "TypeError")
        return reduce(shape, axis, keepdims, needs_elements=True)
    if kind == "nanarg":
        if axis is None or isinstance(axis, int):
            return reduce(shape, axis, keepdims, needs_elements=True)
        several = refused("axis-not-integer", f"{name} takes one axis", "TypeError")
        if isinstance(normalize_axes(axis, len(as_shape(shape))), Refused):
            # NumPy looks for NaN along the axes first, for a float array.
            return Unknown(
                f"{name} of axes that are not valid raises AxisError or ValueError for a float array "
                "and TypeError for an integer one",
                several,
            )
        return several
    if kind == "needs-elements":
        return reduce(shape, axis, keepdims, needs_elements=True)
    if kind == "quantile":
        answer = reduce(shape, axis, keepdims, needs_elements=True, scalar_axis=False)
        if isinstance(answer, Refused) and answer.refusal.kind == "reduce-empty":
            answer = refused("quantile-empty", f"{name}: the axes reduced hold no element", "IndexError")
        return _before_numpy_2_5(name, shape, axis, answer)
    if kind == "plain":
        return reduce(shape, axis, keepdims)
    if kind == "by-dtype":
        if not as_shape(shape) and isinstance(axis, int) and not isinstance(axis, bool) and axis in (0, -1):
            return Unknown(
                f"{name} of an array with no axes takes axis={axis} for a float array "
                "and raises AxisError for an integer one",
                Known(()),
            )
        return reduce(shape, axis, keepdims)
    answer = reduce(shape, axis, keepdims, scalar_axis=False)
    if kind == "average" and isinstance(answer, Known):
        return _with_an_element(answer.value)
    return _before_numpy_2_5(name, shape, axis, answer)


def _before_numpy_2_5(name: str, shape: ShapeLike | str, axis: Axis, answer: Outcome[Shape]) -> Outcome[Shape]:
    """An answer NumPy 2.1 to 2.4 do not give: `median` and the quantiles over several axes.

    Those versions run these reductions through one helper that raises
    `ValueError` for several axes, or none, when an axis that stays has
    size 0. NumPy 2.5 gives the answer the other reductions give. Where
    that can happen the answer is `Unknown`, and the likely reading is
    the newer one.
    """
    if name not in _SEVERAL_AXES_QUIRK or isinstance(answer, Unknown) or axis is None or isinstance(axis, int):
        return answer
    operand = as_shape(shape)
    axes = normalize_axes(axis, len(operand))
    if isinstance(axes, Refused):
        return answer
    kept = [d for i, d in enumerate(operand) if i not in axes]
    if len(axes) == 1 or all(at_least(d, 1) for d in kept):
        return answer
    return Unknown(
        f"{name} over several axes or none, with an empty axis kept, is a ValueError before NumPy 2.5",
        answer,
    )


def _with_an_element(out: Shape) -> Outcome[Shape]:
    """`numpy.average` divides by the number of results: none is a ZeroDivisionError."""
    count = prod(out)
    if isinstance(count, int) and count == 0:
        return refused("average-empty", "average: the result has no elements", "ZeroDivisionError")
    if all(at_least(d, 1) for d in out):
        return Known(out)
    listing = ", ".join(fmt(d) for d in out if not at_least(d, 1))
    return Unknown(f"average needs a result with an element: {listing} must not be 0", Known(out))


def _needing_elements(operand: Shape, axes: tuple[int, ...], out: Shape) -> Outcome[Shape]:
    reduced = [operand[i] for i in axes]
    count = prod(reduced)
    if isinstance(count, int) and count == 0:
        return refused("reduce-empty", "the reduction has no identity and its axes hold no element")
    if all(at_least(d, 1) for d in reduced):
        return Known(out)
    listing = ", ".join(fmt(d) for d in reduced if not at_least(d, 1))
    return Unknown(f"the reduction needs an element: {listing} must not be 0", Known(out))


@uses_facts
def cumulative(shape: ShapeLike | str, axis: int | None = None, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of a running total: `cumsum`, `cumprod`.

    Args:
        shape: The shape of the operand.
        axis: The axis accumulated along, or None to accumulate over the
            flattened array.
        facts: Facts about the names, which the proofs use. None states none.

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


@uses_facts
def transpose(
    shape: ShapeLike | str, axes: Sequence[int] | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of a transpose: `a.T`, `numpy.transpose`.

    Args:
        shape: The shape of the operand.
        axes: The new order of the axes, or None to reverse them.
        facts: Facts about the names, which the proofs use. None states none.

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


@uses_facts
def swapaxes(shape: ShapeLike | str, axis1: int, axis2: int, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape after two axes change places: `numpy.swapaxes`.

    Args:
        shape: The shape of the operand.
        axis1: One axis.
        axis2: The other.
        facts: Facts about the names, which the proofs use. None states none.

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


@uses_facts
def moveaxis(
    shape: ShapeLike | str,
    source: int | Sequence[int],
    destination: int | Sequence[int],
    *, facts: Facts | None = None,
) -> Outcome[Shape]:
    """The shape after axes move to new places: `numpy.moveaxis`.

    Args:
        shape: The shape of the operand.
        source: The axis or axes to move.
        destination: Where each goes, in the result.
        facts: Facts about the names, which the proofs use. None states none.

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


@uses_facts
def squeeze(shape: ShapeLike | str, axis: Axis = None, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape with axes of size 1 removed: `numpy.squeeze`.

    Args:
        shape: The shape of the operand.
        axis: The axes to remove, each of which must have size 1, or None
            to remove every axis of size 1.
        facts: Facts about the names, which the proofs use. None states none.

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
                axis=i,
            )
        parts.append(Unknown(f"squeeze: {fmt(d)} must be 1", Known(())))
    return assemble(parts)


@uses_facts
def expand_dims(shape: ShapeLike | str, axis: int | Sequence[int], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape with new axes of size 1: `numpy.expand_dims`.

    Args:
        shape: The shape of the operand.
        axis: Where the new axes go, counted in the result.
        facts: Facts about the names, which the proofs use. None states none.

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

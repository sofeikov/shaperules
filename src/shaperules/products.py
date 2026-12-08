"""Products other than `matmul`: `dot`, `inner`, `outer`, `tensordot`, `vecdot`."""
from __future__ import annotations

import operator
import warnings
from collections.abc import Sequence

from ._assemble import assemble, check_only, meet, stretch
from ._context import LIBRARY
from ._libraries.records import RepeatedAxisOrder
from .axes import _index, _is_one_axis, _reduce, normalize_axis
from .dims import Dim, Shape, ShapeLike, Sizes, fmt_shape, prod, ranked
from .elementwise import batch
from .facts import Facts, uses_facts
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused

TensordotAxes = int | tuple[int | Sequence[int], int | Sequence[int]] | Sequence[int | Sequence[int]]
"""The `axes` argument of `tensordot`: a count, or the axes of each operand."""


@uses_facts
def dot(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.dot`.

    With an operand that has no axes, `dot` multiplies, and the result has
    the other operand's shape. Otherwise it sums over the last axis of `a`
    and the last-but-one of `b` (the only axis of `b`, when it has one).
    The other axes are kept in order, those of `a` first, and nothing
    broadcasts. This differs from `matmul` for operands of three or more
    axes, and for an operand with none.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`. A library whose `dot` takes only operands of one
        axis, as torch's does, refuses any other.

    Example:
        >>> from shaperules import dot, fmt_shape
        >>> fmt_shape(dot((2, 3, "n"), (5, "n", 6)).value)
        '(2, 3, 5, 6)'
    """
    left, right = ranked(a), ranked(b)
    if (len(left) != 1 or len(right) != 1) and LIBRARY.get().products.dot_vectors_only:
        return _not_vectors("dot", left, right)
    if not left:
        return Known(right)
    if not right:
        return Known(left)
    summed = right[-2] if len(right) >= 2 else right[-1]
    refusal = Refusal(
        "dot-core",
        f"dot: shapes {fmt_shape(left)} and {fmt_shape(right)} are not aligned: "
        f"the last axis of the first must equal the last-but-one of the second",
    )
    core = meet([left[-1], summed], refusal, "the summed sizes of the product")
    kept: Sizes = left[:-1] + (right[:-2] + right[-1:] if len(right) >= 2 else ())
    return assemble([check_only(core), *kept])


@uses_facts
def inner(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.inner`.

    With an operand that has no axes, `inner` multiplies. Otherwise it
    sums over the last axis of each, and the result has the other axes
    of `a` followed by those of `b`.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`.

    Example:
        >>> from shaperules import fmt_shape, inner
        >>> fmt_shape(inner((2, "n"), (4, 5, "n")).value)
        '(2, 4, 5)'
    """
    left, right = ranked(a), ranked(b)
    if not left:
        return Known(right)
    if not right:
        return Known(left)
    refusal = Refusal(
        "inner-core",
        f"inner: shapes {fmt_shape(left)} and {fmt_shape(right)} are not aligned: their last axes differ",
    )
    core = meet([left[-1], right[-1]], refusal, "the last sizes of the product")
    return assemble([check_only(core), *left[:-1], *right[:-1]])


@uses_facts
def outer(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.outer`.

    Each operand is flattened first, so the result has two axes: the
    number of elements of `a`, then that of `b`. NumPy never refuses it.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. A library whose `outer` takes only
        operands of one axis, as torch's does, refuses any other.

    Example:
        >>> from shaperules import fmt_shape, outer
        >>> fmt_shape(outer((2, "n"), ()).value)
        '(2*n, 1)'
    """
    left, right = ranked(a), ranked(b)
    if (len(left) != 1 or len(right) != 1) and LIBRARY.get().products.outer_vectors_only:
        return _not_vectors("outer", left, right)
    return Known((prod(left), prod(right)))


@uses_facts
def tensordot(
    a: ShapeLike | str, b: ShapeLike | str, axes: TensordotAxes = 2, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.tensordot`.

    `axes` is a count `n`, which sums over the last `n` axes of `a` and
    the first `n` of `b`, or a pair: the axes of `a` and the axes of `b`,
    summed in pairs. Each pair of sizes must be equal, with no stretching
    of a 1, except under a library where a 1 broadcasts, as in torch. The
    result has the other axes of `a`, then the other axes of `b`, each in
    order.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        axes: A count, or the axes summed over in each operand. A count of
            0 or less sums over nothing: the result is the outer product.
            A library that refuses a negative count, as torch does,
            refuses it.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where the sizes
        differ, where the two lists of axes have different lengths and
        where an axis is named twice, and `IndexError` for an axis out of
        range.

    Example:
        >>> from shaperules import fmt_shape, tensordot
        >>> fmt_shape(tensordot((2, "n", "m"), ("m", "n", 5), ([1, 2], [1, 0])).value)
        '(2, 5)'
    """
    left, right = ranked(a), ranked(b)
    axes_a, axes_b = _tensordot_axes(axes)
    # Only a count of 0 or less, or two empty lists, sums over nothing.
    if not axes_a and not axes_b and LIBRARY.get().products.negative_count_refused and _negative(axes):
        return refused("tensordot-axes", f"tensordot: the count of axes summed must not be negative, not {axes}")
    listing = f"{fmt_shape(left)} and {fmt_shape(right)}"
    duplicated = len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b)
    if duplicated:
        message = f"tensordot: an axis is named twice in {axes!r}"
        in_range = all(-len(left) <= x < len(left) for x in axes_a) and all(
            -len(right) <= x < len(right) for x in axes_b
        )
        if in_range or len(axes_a) != len(axes_b):
            return refused("tensordot-axes", message)
        order = LIBRARY.get().products.repeated_axis_out_of_range
        if order is RepeatedAxisOrder.REPEATED_FIRST:
            return refused("tensordot-axes", message)
        if order is RepeatedAxisOrder.DEPENDS:
            # NumPy 2.5 checks for a repeated axis first; 2.1 indexes the
            # shapes first and raises IndexError.
            return Unknown(f"{message}, and one is out of range: the exception depends on the NumPy version")
        # RANGE_FIRST: the pairs are walked below, and meet the axis out of range before the repeat is seen.
    if len(axes_a) != len(axes_b):
        return refused(
            "tensordot-axes", f"tensordot: {len(axes_a)} axes of the first operand and {len(axes_b)} of the second"
        )
    broadcasts = LIBRARY.get().products.contracted_one_broadcasts
    summed, unless = (stretch, ", and neither is 1") if broadcasts else (meet, "")
    checks: list[Outcome[Dim]] = []
    fixed_a: list[int] = []
    fixed_b: list[int] = []
    for x, y in zip(axes_a, axes_b, strict=True):
        found = [_tensordot_axis(x, left, "first"), _tensordot_axis(y, right, "second")]
        for one in found:
            if isinstance(one, Refused):
                if any(isinstance(check, Unknown) for check in checks):
                    # Sizes that turn out to differ raise ValueError first.
                    return Unknown(f"{one.refusal.message}, unless sizes summed before it differ")
                return one
        i, j = found
        assert isinstance(i, int) and isinstance(j, int)
        refusal = Refusal(
            "tensordot-size",
            f"tensordot: shapes {listing} differ at axes {x} and {y}, which are summed{unless}",
        )
        check = summed([left[i], right[j]], refusal, f"the sizes summed at axes {x} and {y}")
        if isinstance(check, Refused):
            return check
        checks.append(check)
        fixed_a.append(i)
        fixed_b.append(j)
    if len(set(fixed_a)) != len(fixed_a) or len(set(fixed_b)) != len(fixed_b):
        # Two spellings of one axis, such as 1 and -1: the transposition
        # raises, and so would differing sizes.
        return refused("tensordot-axes", f"tensordot: an axis is named twice in {axes!r}")
    kept = [d for i, d in enumerate(left) if i not in fixed_a] + [d for j, d in enumerate(right) if j not in fixed_b]
    return assemble([*(check_only(c) for c in checks), *kept])


@uses_facts
def vecdot(a: ShapeLike | str, b: ShapeLike | str, axis: int = -1, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.vecdot`.

    The dot product of vectors along `axis`, which is removed. The two
    sizes there must be equal, with no stretching of a 1, and the other
    axes broadcast.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        axis: The axis summed over, in each operand.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`, and `AxisError` for an axis out of range. A
        library that broadcasts first, as torch does, broadcasts the
        operands whole and removes `axis` from the result, counted in it,
        as a sum over it would; two operands of one axis each must then be
        of one size, whatever the axis.

    Example:
        >>> from shaperules import fmt_shape, vecdot
        >>> fmt_shape(vecdot(("batch", "n", 3), ("n", 3)).value)
        '(batch, n)'
    """
    left, right = ranked(a), ranked(b)
    if LIBRARY.get().products.vecdot_broadcasts_first:
        return _vecdot_broadcast(left, right, axis)
    if not left or not right:
        which = 0 if not left else 1
        return refused("vecdot-scalar", f"vecdot: operand {which} has no axes")
    i = normalize_axis(axis, len(left))
    if isinstance(i, Refused):
        return i
    j = normalize_axis(axis, len(right))
    if isinstance(j, Refused):
        return j
    refusal = Refusal(
        "vecdot-core",
        f"vecdot: shapes {fmt_shape(left)} and {fmt_shape(right)} differ at the axis summed over",
    )
    core = meet([left[i], right[j]], refusal, "the sizes summed over")
    rest_a = left[:i] + left[i + 1:]
    rest_b = right[:j] + right[j + 1:]
    return assemble([check_only(core), batch(rest_a, rest_b, left, right, "vecdot")])


def _vecdot_broadcast(left: Sizes, right: Sizes, axis: int) -> Outcome[Shape]:
    """`vecdot` as torch computes it: the operands broadcast whole, and the result summed over `axis`.

    Two operands of one axis each are `vdot`'s instead, whatever the axis.
    """
    axis = _index(axis)
    listing = f"{fmt_shape(left)} and {fmt_shape(right)}"
    if len(left) == 1 and len(right) == 1:
        # Two vectors go to vdot, which takes no axis and stretches no 1.
        refusal = Refusal("vecdot-core", f"vecdot: shapes {listing} differ at the axis summed over")
        return check_only(meet([left[0], right[0]], refusal, "the sizes summed over"))
    rank = max(len(left), len(right))
    if not rank:
        # The sum of an array with no axes, which the library's axis rules settle.
        return _reduce((), axis, False, False, True)
    parts: list[Outcome[Dim]] = []
    for t in range(rank):
        back = rank - t
        column = [s[len(s) - back] for s in (left, right) if len(s) >= back]
        # Counted from the end of the result, as `broadcast` counts it.
        refusal = Refusal("vecdot-batch", f"vecdot: shapes {listing} do not broadcast", axis=t - rank)
        parts.append(stretch(column, refusal, "the sizes broadcast"))
    # The refusal nearest the last axis, as `broadcast` gives it.
    for part in reversed(parts):
        if isinstance(part, Refused):
            return part
    place = normalize_axis(axis, rank)
    if isinstance(place, Refused):
        if all(isinstance(part, Known) for part in parts):
            return place
        # Shapes that turn out not to broadcast are refused first, with another exception.
        return Unknown(f"{place.refusal.message}, unless the shapes do not broadcast", place)
    return assemble([check_only(part) if t == place else part for t, part in enumerate(parts)])


def _not_vectors(name: str, left: Sizes, right: Sizes) -> Refused:
    return refused(
        f"{name}-vectors", f"{name}: takes operands of one axis each, not {fmt_shape(left)} and {fmt_shape(right)}"
    )


def _tensordot_axes(axes: TensordotAxes) -> tuple[list[int], list[int]]:
    """The axes of each operand, as NumPy reads the `axes` argument, before they are brought into range."""
    if not isinstance(axes, bool) and _is_one_axis(axes):
        # NumPy negates the count as given: an unsigned NumPy integer wraps
        # around, and the first operand then has no axes summed over.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            negated = operator.index(-axes)  # type: ignore[operator]
        return list(range(negated, 0)), list(range(operator.index(axes)))  # type: ignore[arg-type]
    first, second = axes  # type: ignore[misc]
    return _listed(first), _listed(second)


def _negative(axes: TensordotAxes) -> bool:
    """Whether `axes` is a negative count."""
    return not isinstance(axes, bool) and _is_one_axis(axes) and operator.index(axes) < 0  # type: ignore[arg-type]


def _listed(value: object) -> list[int]:
    if isinstance(value, Sequence):
        return [operator.index(x) for x in value]
    return [operator.index(value)]  # type: ignore[arg-type]


def _tensordot_axis(axis: int, shape: Sizes, which: str) -> int | Refused:
    rank = len(shape)
    if not -rank <= axis < rank:
        return refused(
            "axis-out-of-range",
            f"tensordot: axis {axis} is out of range for the {which} operand, of {rank} dimensions",
            "IndexError",
            axis=axis,
        )
    return axis % rank

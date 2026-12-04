"""Rules that regroup elements: reshape, concatenate, stack, and the stacks built on concatenate."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from . import forms
from ._assemble import assemble, meet
from .axes import normalize_axis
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
    dim,
    equal,
    exact_div,
    fmt,
    fmt_shape,
    prod,
    unequal,
)
from .facts import Facts, uses_facts
from .forms import LinForm
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused


@uses_facts
def reshape(
    shape: ShapeLike | str, newshape: Sequence[DimLike] | DimLike, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape after `numpy.reshape`.

    Args:
        shape: The shape of the operand.
        newshape: The shape asked for. One size may be -1, to be worked
            out from the number of elements. A single size stands for a
            one-axis shape.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The new shape, with -1 replaced. NumPy raises `ValueError` where
        this answers `Refused`: the element counts differ, two sizes are
        -1, or -1 has no one value.
    """
    operand = as_shape(shape)
    asked = _asked(newshape)
    holes = [i for i, d in enumerate(asked) if d is None]
    if len(holes) > 1:
        return refused("reshape-two-unknowns", "reshape: only one size can be -1")
    total = prod(operand)
    given: list[Dim] = [d for d in asked if d is not None]
    rest = prod(given)
    wanted = "(" + ", ".join("-1" if d is None else fmt(d) for d in asked) + ("," if len(asked) == 1 else "") + ")"
    mismatch = Refusal(
        "reshape-size",
        f"reshape: cannot reshape {fmt_shape(operand)} ({fmt(total)} elements) into {wanted}",
    )
    if not holes:
        target: Shape = tuple(given)
        if equal(total, rest):
            return Known(target)
        if unequal(total, rest):
            return Refused(mismatch)
        reason = f"reshape: {fmt(total)} elements must be {fmt(rest)}"
        if forms.provably_ne(_lin(total), _lin(rest), nonzero=True):
            # Equal only where a name is 0: `2*n` elements into `(n,)`.
            return Unknown(reason, Refused(mismatch))
        if _one_axis_differs(operand, target):
            # `(n + 1, m)` into `(n, m)`: the counts have no form to
            # compare (a sum of products), and they differ all the same,
            # except where a size both shapes share is 0.
            return Unknown(reason, Refused(mismatch))
        return Unknown(reason, Known(target))

    def filled(size: Dim) -> Shape:
        return tuple(size if d is None else d for d in asked)

    if isinstance(rest, int) and rest == 0:
        # With a 0 among the other sizes, -1 could be any size at all.
        return Refused(mismatch)
    if isinstance(total, AnyDim) or isinstance(rest, AnyDim):
        return Unknown("reshape: the number of elements is not known", Known(filled(ANY)))
    quotient = 0 if isinstance(total, int) and total == 0 else exact_div(total, rest)
    if quotient is not None:
        if at_least(rest, 1):
            return Known(filled(quotient))
        return Unknown(f"reshape: {fmt(rest)} must not be 0 for -1 to have a value", Known(filled(quotient)))
    if isinstance(rest, int) and _never_divides(total, rest):
        return Refused(mismatch)
    if _a_multiple_of(rest, total):
        # `p` elements into `(2 * p, -1)`: half an element a row. And
        # where `p` is 0 the other sizes multiply to 0, so -1 has no one
        # value. NumPy raises either way.
        return Refused(mismatch)
    return Unknown(f"reshape: {fmt(total)} elements must divide by {fmt(rest)}", Known(filled(ANY)))


def _asked(newshape: Sequence[DimLike] | DimLike) -> list[Dim | None]:
    """The sizes asked for, with None where the caller wrote -1."""
    if isinstance(newshape, str) and "," in newshape:
        items: Sequence[object] = [part.strip() for part in newshape.strip().strip("()").split(",") if part.strip()]
    elif isinstance(newshape, (int, str, AnyDim)) or hasattr(newshape, "_fields"):
        items = [newshape]
    else:
        items = list(newshape)
    out: list[Dim | None] = []
    for item in items:
        if (isinstance(item, int) and not isinstance(item, bool) and item == -1) or item == "-1":
            out.append(None)
        else:
            out.append(dim(item))  # type: ignore[arg-type]
    return out


def _lin(value: Dim) -> object:
    """A size as a form, an integer as a constant form, for the form-level proofs."""
    if isinstance(value, int):
        return LinForm((), value)
    return None if isinstance(value, AnyDim) else value


def _one_axis_differs(operand: Shape, target: Shape) -> bool:
    """Whether two shapes of one rank differ at exactly one axis, and never agree there.

    Every other axis holds the same size in both, so the element counts
    are that size's product times two sizes that are never equal: the
    counts differ unless a shared size is 0.
    """
    if len(operand) != len(target):
        return False
    differing = [(a, b) for a, b in zip(operand, target, strict=True) if not equal(a, b)]
    if len(differing) != 1:
        return False
    a, b = differing[0]
    return forms.provably_ne(_lin(a), _lin(b), nonzero=True)


def _a_multiple_of(rest: Dim, total: Dim) -> bool:
    """Whether `rest` is `total` times a whole number greater than 1, for every assignment."""
    if isinstance(rest, AnyDim) or isinstance(total, AnyDim) or isinstance(total, int):
        return False
    times = exact_div(rest, total)
    if isinstance(times, LinForm) and not times.coeffs:
        times = times.const
    return isinstance(times, int) and times > 1


def _never_divides(total: Dim, divisor: int) -> bool:
    """Whether `total` leaves a remainder by `divisor` for every assignment."""
    if isinstance(total, int):
        return total % divisor != 0
    if isinstance(total, LinForm):
        return all(c % divisor == 0 for _, c in total.coeffs) and total.const % divisor != 0
    return False


@uses_facts
def concatenate(
    shapes: Sequence[ShapeLike | str], axis: int | None = 0, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.concatenate`.

    Args:
        shapes: The shapes of the arrays joined.
        axis: The axis they are joined along, or None to flatten each first.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape: the sizes along `axis` added, every other size
        as it is. NumPy raises `ValueError` where the other sizes differ,
        the ranks differ, an array has no axes, or no array is given, and
        `AxisError` for an axis out of range.
    """
    operands = [as_shape(s) for s in shapes]
    if not operands:
        return refused("join-empty", "concatenate: need at least one array")
    if axis is None:
        return Known((_sum(prod(s) for s in operands),))
    if any(not s for s in operands):
        return refused("join-scalar", "concatenate: an array with no axes cannot be concatenated")
    rank = len(operands[0])
    if any(len(s) != rank for s in operands):
        listing = " ".join(fmt_shape(s) for s in operands)
        return refused("join-rank", f"concatenate: the arrays have different numbers of dimensions: {listing}")
    fixed = normalize_axis(axis, rank)
    if isinstance(fixed, Refused):
        return fixed
    listing = " ".join(fmt_shape(s) for s in operands)
    parts: list[Dim | Outcome[Dim] | Outcome[Shape]] = []
    for i in range(rank):
        column = [s[i] for s in operands]
        if i == fixed:
            parts.append(_sum(column))
            continue
        refusal = Refusal(
            "join-mismatch",
            f"concatenate: shapes {listing} differ at axis {i}, which is not the axis joined",
            axis=i,
        )
        parts.append(meet(column, refusal, f"sizes at axis {i}"))
    return assemble(parts)


@uses_facts
def stack(shapes: Sequence[ShapeLike | str], axis: int = 0, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.stack`.

    Args:
        shapes: The shapes of the arrays stacked, which must all be one shape.
        axis: Where the new axis goes, counted in the result.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The stacked shape: the common shape with a new axis holding the
        number of arrays.
    """
    operands = [as_shape(s) for s in shapes]
    if not operands:
        return refused("join-empty", "stack: need at least one array")
    rank = len(operands[0])
    listing = " ".join(fmt_shape(s) for s in operands)
    if any(len(s) != rank for s in operands):
        return refused("stack-mismatch", f"stack: all arrays must have one shape: {listing}")
    parts: list[Dim | Outcome[Dim] | Outcome[Shape]] = [
        meet(
            [s[i] for s in operands],
            Refusal("stack-mismatch", f"stack: all arrays must have one shape: {listing}", axis=i),
            f"sizes at axis {i}",
        )
        for i in range(rank)
    ]
    # NumPy compares the shapes before it looks at the axis.
    for part in parts:
        if isinstance(part, Refused):
            return part
    fixed = normalize_axis(axis, rank + 1)
    if isinstance(fixed, Refused):
        if all(isinstance(part, Known) for part in parts):
            return fixed
        # Shapes that turn out to differ raise ValueError first; AxisError is one too.
        return refused(fixed.refusal.kind, fixed.refusal.message, "ValueError")
    parts.insert(fixed, len(operands))
    return assemble(parts)


@uses_facts
def hstack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.hstack`.

    Each array gets at least one axis. Arrays of one axis are joined along
    it; others along their second axis.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    operands = [_at_least(as_shape(s), 1) for s in shapes]
    if not operands:
        return refused("join-empty", "hstack: need at least one array")
    return concatenate(operands, 0 if len(operands[0]) == 1 else 1)


@uses_facts
def vstack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.vstack`: each array gets at least two axes, and they are joined along the first.

    A shape `(n,)` becomes `(1, n)`.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    return concatenate([_at_least(as_shape(s), 2) for s in shapes], 0)


@uses_facts
def dstack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.dstack`: each array gets at least three axes, and they are joined along the third.

    A shape `(n,)` becomes `(1, n, 1)` and `(m, n)` becomes `(m, n, 1)`.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    return concatenate([_at_least(as_shape(s), 3) for s in shapes], 2)


@uses_facts
def column_stack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.column_stack`.

    An array of one axis becomes a column, `(n,)` to `(n, 1)`; one with no
    axes becomes `(1, 1)`. The arrays are joined along their second axis.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    operands: list[Shape] = []
    for s in shapes:
        operand = as_shape(s)
        operands.append(operand if len(operand) >= 2 else (operand or (1,)) + (1,))
    if not operands:
        return refused("join-empty", "column_stack: need at least one array")
    return concatenate(operands, 1)


def _at_least(shape: Shape, rank: int) -> Shape:
    """The shape `numpy.atleast_1d`, `atleast_2d` or `atleast_3d` gives."""
    if len(shape) >= rank:
        return shape
    if rank == 1 or not shape:
        return (1,) * (rank - len(shape)) + shape
    if rank == 2:
        return (1,) + shape
    return ((1,) + shape + (1,)) if len(shape) == 1 else (shape + (1,))


def _sum(dims: Iterable[Dim]) -> Dim:
    out: Dim = 0
    for d in dims:
        out = add(out, d)
    return out

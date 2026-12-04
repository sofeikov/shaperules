"""Broadcasting and the matrix product."""
from __future__ import annotations

from ._assemble import assemble, check_only, meet, stretch
from .dims import Dim, DimLike, Shape, ShapeLike, as_shape, dim, fmt, fmt_shape
from .outcome import Outcome, Refusal, Refused, refused


def broadcast_pair(a: DimLike, b: DimLike) -> Outcome[Dim]:
    """The size two sizes broadcast to along one axis.

    Args:
        a: The size on one operand.
        b: The size on the other.

    Returns:
        `Known` when the result is certain (`3` and `1`, `n` and `n`),
        `Refused` when they never broadcast (`3` and `4`, `n + 2` and
        `n + 3`), else `Unknown` (`n` and `3`, `n` and `m`, `n` and `n - 1`).
    """
    x, y = dim(a), dim(b)
    refusal = Refusal("broadcast", f"sizes {fmt(x)} and {fmt(y)} do not broadcast")
    return stretch([x, y], refusal, "sizes")


def match_pair(a: DimLike, b: DimLike) -> Outcome[Dim]:
    """The size of two sizes that must be equal.

    For the places where NumPy does not stretch a 1: the inner sizes of a
    matrix product, the other axes of a concatenation.

    Args:
        a: One size.
        b: The other.

    Returns:
        `Known` when they are provably equal, `Refused` when they provably
        differ, else `Unknown`.
    """
    x, y = dim(a), dim(b)
    refusal = Refusal("mismatch", f"sizes {fmt(x)} and {fmt(y)} differ")
    return meet([x, y], refusal, "sizes")


def broadcast(*shapes: ShapeLike | str) -> Outcome[Shape]:
    """The shape several shapes broadcast to: `numpy.broadcast_shapes`.

    Shapes align at their last axis. Along each axis the sizes that are
    not 1 must agree, and a missing leading axis counts as 1.

    Args:
        *shapes: The shapes of the operands. None at all gives `()`.

    Returns:
        The broadcast shape. NumPy raises `ValueError` where this answers
        `Refused`.

    Example:
        >>> from shaperules import broadcast, fmt_shape
        >>> fmt_shape(broadcast((8, 1, 3), ("n", 3)).value)
        '(8, n, 3)'
    """
    operands = [as_shape(s) for s in shapes]
    rank = max((len(s) for s in operands), default=0)
    listing = " ".join(fmt_shape(s) for s in operands)
    parts: list[Outcome[Dim]] = []
    for axis in range(rank):
        back = rank - axis
        column = [s[len(s) - back] for s in operands if len(s) >= back]
        refusal = Refusal(
            "broadcast",
            f"shapes {listing} do not broadcast: they disagree at axis {axis - rank}",
            axis=axis - rank,
        )
        parts.append(stretch(column, refusal, f"sizes at axis {axis - rank}"))
    return assemble(_last_refusal_first(parts))


def matmul(a: ShapeLike | str, b: ShapeLike | str) -> Outcome[Shape]:
    """The shape of a matrix product: `a @ b`, `numpy.matmul`.

    A one-dimensional operand is a row on the left and a column on the
    right, and its axis is dropped from the result. The last axis of `a`
    must equal the last-but-one of `b`, with no stretching of a 1. The
    axes before the last two broadcast.

    Args:
        a: The shape of the left operand.
        b: The shape of the right operand.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`.
    """
    left, right = as_shape(a), as_shape(b)
    if not left or not right:
        which = 0 if not left else 1
        return refused("matmul-scalar", f"matmul: operand {which} has no axes; use * for a scalar")
    left_vector, right_vector = len(left) == 1, len(right) == 1
    rows = (1,) + left if left_vector else left
    columns = right + (1,) if right_vector else right
    refusal = Refusal(
        "matmul-core",
        f"matmul: shapes {fmt_shape(left)} and {fmt_shape(right)} do not align: "
        f"the last axis of the first must equal the last-but-one of the second",
    )
    core = meet([rows[-1], columns[-2]], refusal, "the inner sizes of the product")
    parts: list[Dim | Outcome[Dim] | Outcome[Shape]] = [check_only(core)]
    parts.append(batch(rows[:-2], columns[:-2], left, right))
    if not left_vector:
        parts.append(rows[-2])
    if not right_vector:
        parts.append(columns[-1])
    return assemble(parts)


def batch(a: Shape, b: Shape, left: Shape, right: Shape, name: str = "matmul") -> Outcome[Shape]:
    """The broadcast of the leading axes of a generalized ufunc's two operands.

    Args:
        a: The leading axes of the first operand.
        b: The leading axes of the second.
        left: The whole first operand, for the message.
        right: The whole second operand, for the message.
        name: The function, which names the refusal: `matmul-batch`.

    Returns:
        The broadcast shape, or the refusal nearest the last axis.
    """
    rank = max(len(a), len(b))
    parts: list[Outcome[Dim]] = []
    for axis in range(rank):
        back = rank - axis
        column = [s[len(s) - back] for s in (a, b) if len(s) >= back]
        refusal = Refusal(
            f"{name}-batch",
            f"{name}: the leading axes of {fmt_shape(left)} and {fmt_shape(right)} do not broadcast",
            # Counted from the end of the leading axes: -1 is the last of them.
            axis=axis - rank,
        )
        parts.append(stretch(column, refusal, "leading sizes"))
    return assemble(_last_refusal_first(parts))


def _last_refusal_first(parts: list[Outcome[Dim]]) -> list[Outcome[Dim]]:
    """The parts, or the one refusal nearest the last axis when there is any.

    Shapes align at their last axis, so that is where a reader looks
    first: of several axes that do not broadcast, the last is reported.
    """
    for part in reversed(parts):
        if isinstance(part, Refused):
            return [part]
    return parts

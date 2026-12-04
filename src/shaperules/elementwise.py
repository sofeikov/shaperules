"""Broadcasting, the functions that broadcast their operands, and the matrix product."""
from __future__ import annotations

from collections.abc import Sequence

from . import _fast
from ._assemble import assemble, check_only, meet, stretch
from .dims import Dim, DimLike, Shape, ShapeLike, as_shape, can_be, dim, equal, fmt, fmt_shape, unequal
from .facts import Facts, _given, uses_facts
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused


@uses_facts
def broadcast_pair(a: DimLike, b: DimLike, *, facts: Facts | None = None) -> Outcome[Dim]:
    """The size two sizes broadcast to along one axis.

    Args:
        a: The size on one operand.
        b: The size on the other.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known` when the result is certain (`3` and `1`, `n` and `n`),
        `Refused` when they never broadcast (`3` and `4`, `n + 2` and
        `n + 3`), else `Unknown` (`n` and `3`, `n` and `m`, `n` and `n - 1`).
    """
    x, y = dim(a), dim(b)
    refusal = Refusal("broadcast", f"sizes {fmt(x)} and {fmt(y)} do not broadcast")
    return stretch([x, y], refusal, "sizes")


@uses_facts
def match_pair(a: DimLike, b: DimLike, *, facts: Facts | None = None) -> Outcome[Dim]:
    """The size of two sizes that must be equal.

    For the places where NumPy does not stretch a 1: the inner sizes of a
    matrix product, the other axes of a concatenation.

    Args:
        a: One size.
        b: The other.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known` when they are provably equal, `Refused` when they provably
        differ, else `Unknown`.
    """
    x, y = dim(a), dim(b)
    refusal = Refusal("mismatch", f"sizes {fmt(x)} and {fmt(y)} differ")
    return meet([x, y], refusal, "sizes")


def broadcast(*shapes: ShapeLike | str, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape several shapes broadcast to: `numpy.broadcast_shapes`.

    Shapes align at their last axis. Along each axis the sizes that are
    not 1 must agree, and a missing leading axis counts as 1.

    Args:
        *shapes: The shapes of the operands. None at all gives `()`.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The broadcast shape. NumPy raises `ValueError` where this answers
        `Refused`.

    Example:
        >>> from shaperules import broadcast, fmt_shape
        >>> fmt_shape(broadcast((8, 1, 3), ("n", 3)).value)
        '(8, n, 3)'
    """
    fast = _fast.broadcast(shapes)
    if fast is not None:
        return fast
    return _given(facts, general_broadcast, *shapes)


def general_broadcast(*shapes: ShapeLike | str) -> Outcome[Shape]:
    """`broadcast` without the fast path for integer shapes; the same answer, slower."""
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


@uses_facts
def broadcast_arrays(*shapes: ShapeLike | str, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of every array `numpy.broadcast_arrays` returns.

    They all have one shape, `broadcast` of the operands.

    Args:
        *shapes: The shapes of the operands.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The common shape, with `broadcast`'s answers.
    """
    return broadcast(*shapes)


@uses_facts
def broadcast_to(
    shape: ShapeLike | str, target: ShapeLike | str | int, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.broadcast_to`: the target, when the array stretches to it.

    Unlike `broadcast`, only the array's sizes stretch. Aligned at the last
    axis, each of its sizes must equal the target's or be 1, and it may not
    have more axes than the target.

    Args:
        shape: The shape of the array.
        target: The shape asked for. An integer is a shape of one axis.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The target shape. NumPy raises `ValueError` where this answers
        `Refused`: a size that never fits, too many axes, or a negative
        size in the target.

    Example:
        >>> from shaperules import broadcast_to, fmt_shape
        >>> fmt_shape(broadcast_to((1, "n"), ("m", "n")).value)
        '(m, n)'
        >>> broadcast_to((2, 3), (3,)).refusal.kind
        'broadcast-to-rank'
    """
    source = as_shape(shape)
    wanted = (target,) if isinstance(target, int) else target
    if not isinstance(wanted, str) and any(isinstance(d, int) and d < 0 for d in wanted):
        return refused("broadcast-to-negative", f"broadcast_to: the target {tuple(wanted)} has a negative size")
    goal = as_shape(wanted)
    if len(source) > len(goal):
        return refused(
            "broadcast-to-rank",
            f"broadcast_to: {fmt_shape(source)} has more axes than the target {fmt_shape(goal)}",
        )
    parts: list[Dim | Outcome[Dim]] = list(goal[: len(goal) - len(source)])
    for axis, (have, want) in enumerate(zip(source, goal[len(goal) - len(source):], strict=True)):
        where = axis - len(source)
        if equal(have, want) or (isinstance(have, int) and have == 1):
            parts.append(want)
            continue
        refusal = Refusal(
            "broadcast-to",
            f"broadcast_to: {fmt_shape(source)} does not stretch to {fmt_shape(goal)} at axis {where}",
            axis=where,
            sizes=(have, want),
        )
        if unequal(have, want) and not can_be(have, 1):
            return Refused(refusal)
        parts.append(Unknown(f"size {fmt(have)} at axis {where} must be {fmt(want)} or 1", Known(want)))
    return assemble(parts)


@uses_facts
def where(
    condition: ShapeLike | str, x: ShapeLike | str, y: ShapeLike | str, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.where(condition, x, y)`: the three operands broadcast.

    The element type is `result_type(x, y)`. With one operand, `np.where`
    is `np.nonzero`, which is not this rule.

    Args:
        condition: The shape of the condition.
        x: The shape of the values taken where it holds.
        y: The shape of the values taken where it does not.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The broadcast shape, with `broadcast`'s answers.
    """
    return broadcast(condition, x, y)


@uses_facts
def clip(
    a: ShapeLike | str, a_min: ShapeLike | str | None, a_max: ShapeLike | str | None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.clip`: the array and the bounds given broadcast.

    A bound of None is left out. The element type is `result_type` of the
    array and the bounds given, a Python number among them as its type.

    Args:
        a: The shape of the array.
        a_min: The shape of the lower bound, or None.
        a_max: The shape of the upper bound, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The broadcast shape, with `broadcast`'s answers.
    """
    operands: Sequence[ShapeLike | str] = [s for s in (a, a_min, a_max) if s is not None]
    return broadcast(*operands)


def matmul(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of a matrix product: `a @ b`, `numpy.matmul`.

    A one-dimensional operand is a row on the left and a column on the
    right, and its axis is dropped from the result. The last axis of `a`
    must equal the last-but-one of `b`, with no stretching of a 1. The
    axes before the last two broadcast.

    Args:
        a: The shape of the left operand.
        b: The shape of the right operand.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`.
    """
    fast = _fast.matmul(a, b)
    if fast is not None:
        return fast
    return _given(facts, general_matmul, a, b)


def general_matmul(a: ShapeLike | str, b: ShapeLike | str) -> Outcome[Shape]:
    """`matmul` without the fast path for integer shapes; the same answer, slower."""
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

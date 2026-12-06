"""Where an axis falls in a shape with a run of axes, and how axes are put into one.

A shape with a run is `head + (run,) + tail`. Its rank is not known, so an
axis is settled only when it falls in the head, counted from the front, or
in the tail, counted from the back. Every other axis falls in the run, or
moves with its length. The rules that take a run work on the entries of
the shape, the run being one entry, and use these two helpers to stay on
the settled side.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from .dims import Run, Shape, fmt_shape, rank_low, run_at
from .outcome import Unknown

T = TypeVar("T")


def settle(axis: int, shape: Shape, at: int) -> int | None:
    """The entry an axis names in a shape whose run is at `at`.

    Args:
        axis: The axis, negative to count from the last.
        shape: The shape.
        at: The index of its run.

    Returns:
        The index of the entry, never the run's; None when the axis falls
        in the run or depends on its length.
    """
    if 0 <= axis < at:
        return axis
    if at - len(shape) < axis < 0:
        return len(shape) + axis
    return None


def place(entries: Sequence[T], at: int, placed: Sequence[tuple[int, T]]) -> list[T] | None:
    """The entries with new ones put at axes of the result, around the run at `at`.

    An axis from the front, 0 or more, must fall before the run in the
    result, and one from the back must fall after it. Then the result is
    the same for every length of the run: the new entries take their axes,
    and the old ones fill the rest in order.

    Args:
        entries: The entries of the shape, its run among them.
        at: The index of the run.
        placed: Each new entry and its axis in the result. No two axes on
            one side are equal.

    Returns:
        The entries of the result, or None when an axis falls in the run,
        or past it, for some length.
    """
    before, after = entries[:at], entries[at + 1:]
    front = {axis: entry for axis, entry in placed if axis >= 0}
    back = {-axis: entry for axis, entry in placed if axis < 0}
    head, tail = len(before) + len(front), len(after) + len(back)
    if any(axis >= head for axis in front) or any(axis > tail for axis in back):
        return None
    rest = iter(before)
    out = [front[i] if i in front else next(rest) for i in range(head)]
    out.append(entries[at])
    rest = iter(after)
    out.extend(back[tail - i] if tail - i in back else next(rest) for i in range(tail))
    return out


def min_rank(shape: Shape) -> int:
    """The fewest axes a shape can have: its sizes, and the fewest of its run.

    Args:
        shape: The shape.

    Returns:
        The rank, when the shape has no run.
    """
    at = run_at(shape)
    if at is None:
        return len(shape)
    run = shape[at]
    assert isinstance(run, Run)
    return len(shape) - 1 + rank_low(run)


def in_run(rule: str, axis: object, shape: Shape) -> Unknown[Shape]:
    """The answer for an axis that falls in the run, or moves with its length."""
    return Unknown(f"{rule}: axis {axis} of {fmt_shape(shape)} falls in its run, or moves with the run's length")

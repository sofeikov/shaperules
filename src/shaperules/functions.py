"""Rules for single NumPy functions: `pad`, `diff`, `tile`, `repeat`, `searchsorted` and the `*_like` functions."""
from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import cast

from ._assemble import assemble
from .axes import normalize_axis
from .dims import (
    Dim,
    Shape,
    ShapeLike,
    Sizes,
    add,
    at_least,
    at_most,
    can_be,
    equal,
    fmt,
    fmt_shape,
    mul,
    prod,
    ranked,
    sub,
    unequal,
)
from .facts import Facts, uses_facts
from .outcome import Known, Outcome, Refused, Unknown, refused
from .reshaping import concatenate

PadWidth = int | Sequence[int] | Sequence[Sequence[int]]
"""The `pad_width` argument of `pad`: one width, one pair, or one pair per axis."""

PAD_MODES = (
    "constant", "edge", "linear_ramp", "maximum", "mean", "median", "minimum", "reflect", "symmetric", "wrap", "empty",
)
"""The modes of `numpy.pad`."""


@uses_facts
def like(
    shape: ShapeLike | str, new_shape: ShapeLike | str | int | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.zeros_like`, `ones_like`, `empty_like` and `full_like`.

    The operand's shape, or `new_shape` when it is given. The element type
    is the operand's, or `dtype=` when it is given.

    Args:
        shape: The shape of the operand.
        new_shape: The `shape=` argument. An integer is a shape of one axis.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. `Refused`, raising `ValueError`, for a negative size.
    """
    if new_shape is None:
        return Known(ranked(shape))
    wanted = (new_shape,) if isinstance(new_shape, int) else new_shape
    if not isinstance(wanted, str) and any(isinstance(d, int) and d < 0 for d in wanted):
        return refused("negative-size", f"the shape {tuple(wanted)} has a negative size")
    return Known(ranked(wanted))


@uses_facts
def pad(
    shape: ShapeLike | str, pad_width: PadWidth, mode: str = "constant", *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.pad`.

    Each axis grows by the widths before and after it. `pad_width` is read
    as NumPy reads it: one integer for every side, one pair `(before,
    after)` for every axis, or one pair per axis; a sequence of one-element
    sequences gives each axis one width on both sides.

    Every mode but `"constant"` and `"empty"` reads the array, so it
    refuses to pad an axis that holds no element.

    Args:
        shape: The shape of the array.
        pad_width: The widths, non-negative integers.
        mode: The `mode=` argument.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The padded shape. NumPy raises `ValueError` where this answers
        `Refused`: a negative width, widths that do not fit the number of
        axes, or an empty axis padded in a mode that reads the array.

    Example:
        >>> from shaperules import fmt_shape, pad
        >>> fmt_shape(pad(("b", "h", "w"), ((0, 0), (1, 1), (2, 2))).value)
        '(b, h+2, w+4)'
    """
    operand = ranked(shape)
    if mode not in PAD_MODES:
        return Unknown(f"pad: mode {mode!r} is not covered")
    pairs = _pad_pairs(pad_width, len(operand))
    if isinstance(pairs, Refused):
        return pairs
    parts: list[Dim | Outcome[Dim]] = []
    doubt: str | None = None
    for axis, (size, (before, after)) in enumerate(zip(operand, pairs, strict=True)):
        parts.append(add(add(size, before), after))
        if mode in ("constant", "empty") or not (before or after) or not can_be(size, 0):
            continue
        refusal = refused(
            "pad-empty-axis",
            f"pad: axis {axis} of {fmt_shape(operand)} holds no element, and mode {mode!r} reads the array",
            axis=axis,
        )
        if isinstance(size, int):
            return refusal
        doubt = doubt or f"pad: mode {mode!r} refuses to extend axis {axis}, of size {fmt(size)}, when it is 0"
    answer = assemble(parts)
    if doubt is not None and isinstance(answer, Known):
        return Unknown(doubt, answer)
    return answer


@uses_facts
def diff(
    shape: ShapeLike | str,
    n: int = 1,
    axis: int = -1,
    prepend: ShapeLike | str | None = None,
    append: ShapeLike | str | None = None,
    *, facts: Facts | None = None,
) -> Outcome[Shape]:
    """The shape of `numpy.diff`.

    `prepend` and `append` are joined to the array along `axis` first; one
    with no axes counts as one element there. Each of the `n` differences
    then makes that axis one shorter, down to 0.

    Args:
        shape: The shape of the array.
        n: How many times the difference is taken.
        axis: The axis it is taken along.
        prepend: The shape of the `prepend=` values, or None.
        append: The shape of the `append=` values, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. NumPy raises `ValueError` for a negative `n`, an array
        with no axes, or values to join that do not fit, and `AxisError`
        for an axis out of range. With `n` 0 the array comes back as it is.

    Example:
        >>> from shaperules import diff, fmt_shape
        >>> fmt_shape(diff(("m", "n + 2"), n=2).value)
        '(m, n)'
    """
    operand = ranked(shape)
    if n == 0:
        return Known(operand)
    if n < 0:
        return refused("diff-order", f"diff: the order must be non-negative, not {n}")
    if not operand:
        return refused("diff-scalar", "diff: the array has no axes")
    fixed = normalize_axis(axis, len(operand))
    if isinstance(fixed, Refused):
        return fixed
    joined: Outcome[Shape] = Known(operand)
    if prepend is not None or append is not None:
        edge = operand[:fixed] + (1,) + operand[fixed + 1:]
        operands: list[Sizes] = []
        if prepend is not None:
            operands.append(ranked(prepend) or edge)
        operands.append(operand)
        if append is not None:
            operands.append(ranked(append) or edge)
        joined = concatenate(operands, fixed)
    if isinstance(joined, Refused):
        return joined
    if isinstance(joined, Unknown):
        likely = joined.likely
        if isinstance(likely, Known):
            shortened = _shorten(cast(Sizes, likely.value), fixed, n)
            likely = shortened if isinstance(shortened, Known) else shortened.likely  # type: ignore[union-attr]
        return Unknown(joined.reason, likely)
    return _shorten(cast(Sizes, joined.value), fixed, n)


@uses_facts
def tile(shape: ShapeLike | str, reps: int | Sequence[int], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.tile`.

    The array and `reps` are brought to one length by putting 1s in front
    of the shorter, and each size is multiplied by its repetition.

    Args:
        shape: The shape of the array.
        reps: One repetition, or one per axis, counted from the last.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. `Refused`, raising `ValueError`, for a negative
        repetition of an array that holds elements.

    Example:
        >>> from shaperules import fmt_shape, tile
        >>> fmt_shape(tile(("n", 3), (2, 1, 2)).value)
        '(2, n, 6)'
    """
    operand = ranked(shape)
    counts = [operator.index(r) for r in ((reps,) if isinstance(reps, int) else reps)]
    rank = max(len(operand), len(counts))
    operand = (1,) * (rank - len(operand)) + operand
    counts = [1] * (rank - len(counts)) + counts
    out = tuple(mul(size, count) for size, count in zip(operand, counts, strict=True))
    if all(count >= 0 for count in counts):
        return Known(out)
    message = f"tile: a negative repetition in {tuple(counts)}"
    total = prod(operand)
    if at_least(total, 1):
        return refused("negative-size", message)
    # An empty array is only reshaped to the sizes times the repetitions,
    # which is refused where one of them is negative: a negative
    # repetition of a size that is not 0.
    sizes = [size for size, count in zip(operand, counts, strict=True) if count < 0]
    if any(at_least(size, 1) for size in sizes):
        return refused("negative-size", message)
    if all(isinstance(size, int) and size == 0 for size in sizes):
        return Known(out)
    return Unknown(f"{message}: refused unless the array is empty", refused("negative-size", message))


@uses_facts
def repeat(
    shape: ShapeLike | str, repeats: int | Sequence[int], axis: int | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.repeat`.

    With no axis the array is flattened first. An array with no axes counts
    as one of one element. `repeats` is one count for every element, or
    one count per element along the axis, whose sum is the new size.

    Args:
        shape: The shape of the array.
        repeats: One count, or a sequence of counts.
        axis: The axis repeated along, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. NumPy raises `ValueError` for a negative count and for
        a sequence whose length is neither 1 nor the size of the axis, and
        `AxisError` for an axis out of range.

    Example:
        >>> from shaperules import fmt_shape, repeat
        >>> fmt_shape(repeat(("n", 3), 2, axis=0).value)
        '(2*n, 3)'
        >>> fmt_shape(repeat(("n", 3), [1, 2, 3], axis=1).value)
        '(n, 6)'
    """
    operand = ranked(shape)
    if axis is None:
        operand, fixed = (prod(operand),), 0
    else:
        operand = operand or (1,)
        found = normalize_axis(axis, len(operand))
        if isinstance(found, Refused):
            return found
        fixed = found
    counts = [operator.index(r) for r in ((repeats,) if isinstance(repeats, int) else repeats)]
    size = operand[fixed]
    before, after = operand[:fixed], operand[fixed + 1:]
    negative = refused("negative-size", f"repeat: a negative count in {repeats!r}")
    if len(counts) == 1:
        if counts[0] >= 0 or (isinstance(size, int) and size == 0):
            # A count is read once for each element repeated: none for an empty axis.
            return Known(before + (mul(size, counts[0]),) + after)
        if at_least(size, 1):
            return negative
        return Unknown(f"repeat: a negative count, refused unless axis {fixed} is empty", negative)
    if any(count < 0 for count in counts):
        # Refused either way: the counts do not fit the axis, or one is negative.
        return negative
    total = sum(counts)
    if equal(size, len(counts)):
        return Known(before + (total,) + after)
    message = f"repeat: {len(counts)} counts for an axis of size {fmt(size)}"
    if unequal(size, len(counts)):
        return refused("repeat-count", message, sizes=(size, len(counts)))
    return Unknown(message, Known(before + (total,) + after))


@uses_facts
def searchsorted(a: ShapeLike | str, v: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.searchsorted(a, v)`: that of `v`.

    The element type is the index type, `int64`.

    Args:
        a: The shape of the sorted array, which must have one axis.
        v: The shape of the values looked for.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of `v`. `Refused`, raising `ValueError`, when `a` does
        not have exactly one axis.
    """
    sorted_ = ranked(a)
    if len(sorted_) != 1:
        return refused("searchsorted-rank", f"searchsorted: the sorted array {fmt_shape(sorted_)} must have one axis")
    return Known(ranked(v))


def _shorten(shape: Sizes, axis: int, n: int) -> Outcome[Shape]:
    """The shape with one axis `n` shorter, down to 0."""
    size = shape[axis]
    if at_most(size, n):
        length: Dim | Outcome[Dim] = 0
    elif at_least(size, n):
        length = sub(size, n)
    else:
        reason = f"diff: axis {axis}, of size {fmt(size)}, is {fmt(sub(size, n))} long only when it is at least {n}"
        length = Unknown(reason, Known(sub(size, n)))
    return assemble([*shape[:axis], length, *shape[axis + 1:]])


def _pad_pairs(pad_width: PadWidth, rank: int) -> list[tuple[int, int]] | Refused:
    """The widths before and after each axis, read the way NumPy's `pad` reads them."""
    negative = refused("pad-width", f"pad: a negative width in {pad_width!r}")
    if isinstance(pad_width, int):
        rows: list[list[int]] = [[operator.index(pad_width)]]
        shape: tuple[int, ...] = ()
    else:
        items = list(pad_width)
        if not items:
            return refused("pad-width", "pad: pad_width is empty", "TypeError")
        if all(isinstance(item, int) for item in items):
            rows = [[operator.index(item) for item in items]]  # type: ignore[arg-type]
            shape = (len(items),)
        else:
            rows = [[operator.index(x) for x in item] for item in items]  # type: ignore[attr-defined]
            if len({len(row) for row in rows}) != 1:
                return refused("pad-width", f"pad: pad_width {pad_width!r} is not rectangular")
            shape = (len(rows), len(rows[0]))
    flat = [x for row in rows for x in row]
    if any(x < 0 for x in flat):
        return negative
    if len(flat) == 1:
        return [(flat[0], flat[0])] * rank
    if len(flat) == 2 and shape != (2, 1):
        return [(flat[0], flat[1])] * rank
    if len(shape) == 1:
        shape, rows = (1, shape[0]), rows
    count, width = shape
    if count not in (1, rank) or width not in (1, 2):
        return refused("pad-width", f"pad: pad_width {pad_width!r} does not fit an array of {rank} dimensions")
    out = []
    for axis in range(rank):
        row = rows[0 if count == 1 else axis]
        out.append((row[0], row[-1]))
    return out


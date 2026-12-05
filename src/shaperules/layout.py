"""Layouts: where each element of an array lies in its buffer.

A `Layout` is a shape, one stride per axis and an offset, all counted in
elements and all sizes, so they can be formulas over names. The element at
index `(i, j, ...)` lies at `offset + i * strides[0] + j * strides[1] + ...`
in the buffer. The rules here follow a layout through the calls that make
views, and say whether a layout is contiguous and whether `reshape` can
keep the buffer.

A layout claims the address of each element, and nothing more. The stride
of an axis of length 1 is never used, nor is anything about an array with
no elements, and NumPy itself gives those values that depend on how the
array was made. They are not part of an answer, and the tests do not hold
them to NumPy's.

    >>> from shaperules import layout
    >>> a = layout.c_order((4, "n"))
    >>> layout.text(a)
    'shape (4, n), strides (n, 1), offset 0'
    >>> v = layout.index(a, (slice(1, None), slice(None, None, 2))).unwrap()
    >>> layout.text(v)
    'shape (3, (n+1)//2), strides (n, 2), offset n'
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from . import axes as _axes
from . import indexing as _indexing
from . import reshaping as _reshaping
from ._context import ACTIVE
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Shape,
    ShapeLike,
    Sizes,
    add,
    at_least,
    at_most,
    can_be,
    dim_or_int,
    equal,
    exact_div,
    fmt,
    fmt_shape,
    mul,
    names,
    ranked,
    unequal,
)
from .facts import Facts, _given, uses_facts
from .outcome import Known, Outcome, Refused, Unknown

Stride = Dim | int
"""A stride in elements: a size that may be negative, such as `-1` or `-n`."""


@dataclass(frozen=True, init=False)
class Layout:
    """Where each element of an array lies in its buffer, counted in elements.

    A layout has one stride per axis, so its shape has no run of axes:
    building one with a run raises `dims.RunNotModelled`, a `ValueError`.

    Attributes:
        shape: The shape of the array.
        strides: How far apart in the buffer two neighbours along each axis
            are, in elements. A stride can be negative.
        offset: Where the first element, at index `(0, 0, ...)`, lies.
    """

    shape: Sizes
    strides: tuple[Stride, ...]
    offset: Stride

    def __init__(
        self, shape: ShapeLike | str, strides: Sequence[DimLike | int], offset: DimLike | int = 0
    ) -> None:
        sizes = ranked(shape)
        steps = tuple(dim_or_int(s) for s in strides)
        if len(steps) != len(sizes):
            raise ValueError(f"a layout of {len(sizes)} axes needs {len(sizes)} strides, not {len(steps)}")
        object.__setattr__(self, "shape", sizes)
        object.__setattr__(self, "strides", steps)
        object.__setattr__(self, "offset", dim_or_int(offset))


@dataclass(frozen=True)
class Reshaped:
    """What `reshape` gives: a view of the operand's buffer, or a copy.

    Attributes:
        view: True when the result shares the operand's buffer.
        layout: The result's layout: in the operand's buffer for a view,
            in a new buffer of its own, in C order, for a copy.
    """

    view: bool
    layout: Layout


def c_order(shape: ShapeLike | str, offset: DimLike | int = 0) -> Layout:
    """The layout of an array in C order: the last axis varies fastest.

    `numpy.zeros`, `numpy.arange(...).reshape(...)` and every copy NumPy
    makes without being told an order are laid out this way.

    Args:
        shape: The shape of the array.
        offset: Where its first element lies.

    Returns:
        The layout.
    """
    sizes = ranked(shape)
    return Layout(sizes, _c_strides(sizes), offset)


def f_order(shape: ShapeLike | str, offset: DimLike | int = 0) -> Layout:
    """The layout of an array in Fortran order: the first axis varies fastest.

    Args:
        shape: The shape of the array.
        offset: Where its first element lies.

    Returns:
        The layout.
    """
    sizes = ranked(shape)
    return Layout(sizes, _c_strides(sizes[::-1])[::-1], offset)


def text(layout: Layout) -> str:
    """A layout as one line: `shape (4, n), strides (n, 1), offset 0`."""
    strides = ", ".join(_show(s) for s in layout.strides)
    if len(layout.strides) == 1:
        strides += ","
    return f"shape {fmt_shape(layout.shape)}, strides ({strides}), offset {_show(layout.offset)}"


def _show(value: Stride) -> str:
    return str(value) if isinstance(value, int) else fmt(value)


# The view rules.


@uses_facts
def index(layout: Layout, key: Any, *, facts: Facts | None = None) -> Outcome[Layout]:
    """The layout of `a[key]` for a basic index, which NumPy answers with a view.

    Args:
        layout: The layout of the array.
        key: Integers, slices of integers, `None` and `...`, alone or in a
            tuple. Arrays and masks make a copy, which has no layout in
            the operand's buffer.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view. `Refused` where NumPy raises, `Unknown`
        where the shape or where the first element lies depends on sizes.
        When an integer indexes every axis, NumPy gives the element itself
        rather than a view; the layout, of shape `()`, then says where that
        element lies.

    Raises:
        TypeError: For an array or a mask in the key.
    """
    items = list(key) if isinstance(key, tuple) else [key]
    for item in items:
        if not (item is None or item is Ellipsis or isinstance(item, slice) or _is_int(item)):
            raise TypeError(f"a layout follows basic indexing only, not {item!r}: arrays and masks copy")
    answer = _indexing.index(layout.shape, key)
    if isinstance(answer, Refused):
        return answer
    rank = len(layout.shape)
    consuming = sum(1 for item in items if item is not None and item is not Ellipsis)
    if not any(item is Ellipsis for item in items):
        items.append(Ellipsis)
    strides: list[Stride] = []
    offset: Stride = layout.offset
    doubts: list[str] = []
    likely_offset: Stride = layout.offset
    axis = 0
    for item in items:
        if item is None:
            strides.append(0)
        elif item is Ellipsis:
            skipped = rank - consuming
            strides.extend(layout.strides[axis:axis + skipped])
            axis += skipped
        elif isinstance(item, slice):
            size, stride = layout.shape[axis], layout.strides[axis]
            step = 1 if item.step is None else int(item.step)
            first = _first(size, item, step)
            strides.append(mul(stride, step))
            if isinstance(first, Unknown):
                doubts.append(first.reason)
                guess = first.best()
                likely_offset = add(likely_offset, mul(guess if guess is not None else ANY, stride))
            else:
                assert isinstance(first, Known)
                offset = add(offset, mul(first.value, stride))
                likely_offset = add(likely_offset, mul(first.value, stride))
            axis += 1
        else:
            position = int(item)
            size, stride = layout.shape[axis], layout.strides[axis]
            where: Stride = position if position >= 0 else add(size, position)
            offset = add(offset, mul(where, stride))
            likely_offset = add(likely_offset, mul(where, stride))
            axis += 1
    if isinstance(answer, Known) and not doubts:
        return Known(Layout(answer.value, strides, offset))
    reasons = ([answer.reason] if isinstance(answer, Unknown) else []) + doubts
    shape = answer.value if isinstance(answer, Known) else answer.best()
    likely = None if shape is None else Known(Layout(shape, strides, likely_offset))
    return Unknown("; ".join(reasons), likely)


@uses_facts
def transpose(layout: Layout, axes: Sequence[int] | None = None, *, facts: Facts | None = None) -> Outcome[Layout]:
    """The layout of `numpy.transpose(a, axes)`, a view with its axes reordered.

    Args:
        layout: The layout of the array.
        axes: The new order of the axes, or None to reverse them.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view, or the refusal of the shape rule.
    """
    return _moved(layout, lambda tags: _axes.transpose(tags, axes))


@uses_facts
def swapaxes(layout: Layout, axis1: int, axis2: int, *, facts: Facts | None = None) -> Outcome[Layout]:
    """The layout of `numpy.swapaxes(a, axis1, axis2)`.

    Args:
        layout: The layout of the array.
        axis1: One axis.
        axis2: The other.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view, or the refusal of the shape rule.
    """
    return _moved(layout, lambda tags: _axes.swapaxes(tags, axis1, axis2))


@uses_facts
def moveaxis(
    layout: Layout,
    source: int | Sequence[int],
    destination: int | Sequence[int],
    *,
    facts: Facts | None = None,
) -> Outcome[Layout]:
    """The layout of `numpy.moveaxis(a, source, destination)`.

    Args:
        layout: The layout of the array.
        source: The axis or axes to move.
        destination: Where each goes.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view, or the refusal of the shape rule.
    """
    return _moved(layout, lambda tags: _axes.moveaxis(tags, source, destination))


@uses_facts
def expand_dims(layout: Layout, axis: int | Sequence[int], *, facts: Facts | None = None) -> Outcome[Layout]:
    """The layout of `numpy.expand_dims(a, axis)`: new axes of length 1.

    Args:
        layout: The layout of the array.
        axis: Where the new axes go, in the result.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view, or the refusal of the shape rule.
    """
    return _moved(layout, lambda tags: _axes.expand_dims(tags, axis))


@uses_facts
def squeeze(layout: Layout, axis: int | Sequence[int] | None = None, *, facts: Facts | None = None) -> Outcome[Layout]:
    """The layout of `numpy.squeeze(a, axis)`: axes of length 1 removed.

    Args:
        layout: The layout of the array.
        axis: The axes to remove, or None for every axis of length 1.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view. `Unknown` where the shape rule is: an axis
        that may or may not be 1.
    """
    answer = _axes.squeeze(layout.shape, axis)
    if isinstance(answer, Refused):
        return answer
    rank = len(layout.shape)
    if axis is None:
        gone = [i for i in range(rank) if equal(layout.shape[i], 1)]
    else:
        # A scalar takes axis 0 or -1 and keeps its no axes.
        found = _axes.normalize_axes(axis, rank) if rank else ()
        assert not isinstance(found, Refused)
        gone = list(found)
    kept = [i for i in range(rank) if i not in gone]
    out = Layout(tuple(layout.shape[i] for i in kept), [layout.strides[i] for i in kept], layout.offset)
    if isinstance(answer, Known):
        return Known(out)
    likely = answer.best()
    if likely is not None and len(likely) != len(kept):
        kept = [i for i in range(rank) if not (isinstance(layout.shape[i], int) and layout.shape[i] == 1)]
        out = Layout(likely, [layout.strides[i] for i in kept], layout.offset) if len(likely) == len(kept) else out
    return Unknown(answer.reason, Known(out) if likely is not None and len(out.shape) == len(likely) else None)


# Contiguity.


@uses_facts
def c_contiguous(layout: Layout, *, facts: Facts | None = None) -> Outcome[bool]:
    """Whether a layout is C-contiguous, as NumPy's `flags.c_contiguous` says.

    It is when the array has no elements, or when the stride of every axis
    longer than 1 is the product of the sizes after it.

    Args:
        layout: The layout.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known(True)` or `Known(False)`, or `Unknown` where it depends on
        whether a size is 0 or 1.
    """
    return _contiguous(layout.shape, layout.strides, "C")


@uses_facts
def f_contiguous(layout: Layout, *, facts: Facts | None = None) -> Outcome[bool]:
    """Whether a layout is Fortran-contiguous, as NumPy's `flags.f_contiguous` says.

    Args:
        layout: The layout.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known(True)` or `Known(False)`, or `Unknown` where it depends on
        whether a size is 0 or 1.
    """
    return _contiguous(layout.shape[::-1], layout.strides[::-1], "Fortran")


# Reshaping.


@uses_facts
def reshape(
    layout: Layout, newshape: Sequence[DimLike] | DimLike, *, facts: Facts | None = None
) -> Outcome[Reshaped]:
    """What `numpy.reshape(a, newshape)` gives, in C order: a view or a copy.

    NumPy keeps the buffer when the axes it joins or splits lie in it as
    they would in C order, and copies otherwise. This follows NumPy's own
    procedure, with the sizes as formulas.

    Args:
        layout: The layout of the array.
        newshape: The new shape; one `-1` is worked out.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        A `Reshaped`: a view and its layout, or a copy in C order. `Refused`
        where the shape rule refuses, `Unknown` where the answer depends on
        whether a size is 0 or 1, or on which of two products is larger.
        The likely reading of an `Unknown` is the answer when every name
        is at least 2.
    """
    answer = _reshape(layout, newshape)
    if not isinstance(answer, Unknown) or answer.likely is not None:
        return answer
    return Unknown(answer.reason, _guess(layout, newshape))


def _guess(layout: Layout, newshape: Sequence[DimLike] | DimLike) -> Known[Reshaped] | None:
    """The answer of `reshape` when every name is at least 2, if the facts allow it."""
    found: set[str] = set()
    for d in (*layout.shape, *layout.strides, layout.offset):
        if not isinstance(d, (int, AnyDim)):
            found.update(names(d))
    guess = ACTIVE.get() or Facts()
    try:
        for name in sorted(found):
            guess = guess.at_least(name, max(2, guess.low(name)))
    except ValueError:
        return None
    answer = _given(guess, _reshape, layout, newshape)
    return answer if isinstance(answer, Known) else None


def _reshape(layout: Layout, newshape: Sequence[DimLike] | DimLike) -> Outcome[Reshaped]:
    answer = _reshaping.reshape(layout.shape, newshape)
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown):
        return Unknown(answer.reason)
    target = cast(Sizes, answer.value)
    if any(_is_zero(d) for d in layout.shape) or _proven(c_contiguous(layout)):
        # No element, or every element in place: NumPy only relabels.
        return Known(Reshaped(True, Layout(target, _c_strides(target), layout.offset)))
    kept = _without_ones(layout)
    if isinstance(kept, Unknown):
        return Unknown(kept.reason)
    found = _split(kept, target, layout.offset)
    if isinstance(found, Unknown):
        return Unknown(found.reason)
    if found.value is None:
        if all(at_least(d, 1) for d in layout.shape):
            return Known(Reshaped(False, c_order(target)))
        return Unknown(
            "reshape copies unless the array has no elements: "
            + ", ".join(fmt(d) for d in layout.shape if not at_least(d, 1))
            + " must not be 0",
            Known(Reshaped(False, c_order(target))),
        )
    return Known(Reshaped(True, found.value))


@uses_facts
def ravel(layout: Layout, *, facts: Facts | None = None) -> Outcome[Reshaped]:
    """What `numpy.ravel(a)` gives: `reshape(a, -1)`.

    Args:
        layout: The layout of the array.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        As `reshape`.
    """
    return reshape(layout, (-1,))


# Helpers.


def _is_int(item: object) -> bool:
    return isinstance(item, int) or (not isinstance(item, (bool, slice)) and hasattr(item, "__index__"))


def _is_zero(d: Dim) -> bool:
    return at_most(d, 0)


def _proven(answer: Outcome[bool]) -> bool:
    return isinstance(answer, Known) and answer.value


def _c_strides(shape: Sizes) -> tuple[Stride, ...]:
    """The strides of C order: each the product of the sizes after it."""
    out: list[Stride] = []
    step: Stride = 1
    for d in reversed(shape):
        out.append(step)
        step = mul(step, d)
    return tuple(reversed(out))


def _first(size: Dim, item: slice, step: int) -> Outcome[Stride]:
    """Where along its axis the first element a slice selects lies, when it selects one."""
    start = item.start
    if step > 0:
        if start is None:
            return Known(0)
        start = int(start)
        if start >= 0:
            # A start past the end selects nothing, and nothing has a place.
            return Known(start)
        if at_least(size, -start):
            return Known(add(size, start))
        if at_most(size, -start):
            return Known(0)
        return Unknown(
            f"the slice starts at {fmt(size)}{start} only when that is not negative", Known(add(size, start))
        )
    if start is None:
        return Known(add(size, -1))
    start = int(start)
    if start < 0:
        # A start before the beginning selects nothing.
        return Known(add(size, start))
    if at_least(size, start + 1):
        return Known(start)
    if at_most(size, start + 1):
        return Known(add(size, -1))
    return Unknown(f"the slice starts at {start} only when the axis, of size {fmt(size)}, is longer", Known(start))


def _moved(layout: Layout, rule: Callable[[Sizes], Outcome[Shape]]) -> Outcome[Layout]:
    """A rule that only moves axes or adds axes of length 1, followed on the layout.

    The shape rule is asked about a shape of distinct sizes, all above 1,
    so where each axis went can be read from its result.
    """
    tags = tuple(range(2, 2 + len(layout.shape)))
    answer = rule(tags)
    if isinstance(answer, Refused):
        return answer
    assert isinstance(answer, Known)
    shape: list[Dim] = []
    strides: list[Stride] = []
    for tag in answer.value:
        assert isinstance(tag, int)
        if tag == 1:
            shape.append(1)
            strides.append(0)
        else:
            shape.append(layout.shape[tag - 2])
            strides.append(layout.strides[tag - 2])
    return Known(Layout(tuple(shape), strides, layout.offset))


def _contiguous(shape: Sizes, strides: tuple[Stride, ...], order: str) -> Outcome[bool]:
    """NumPy's test, last axis first: empty, or each axis longer than 1 at the running product."""
    if any(_is_zero(d) for d in shape):
        return Known(True)
    holds = True
    broken = False
    reasons: list[str] = []
    likely = True
    step: Stride = 1
    for d, s in zip(reversed(shape), reversed(strides), strict=True):
        if equal(d, 1) or equal(s, step):
            pass
        elif not can_be(d, 1) and unequal(s, step):
            broken = True
            likely = False
        else:
            holds = False
            reasons.append(f"the stride {_show(s)} must be {_show(step)} or the size {fmt(d)} must be 1")
            if not isinstance(d, int):
                likely = False
        step = mul(step, d)
    may_be_empty = [d for d in shape if not at_least(d, 1)]
    if broken:
        if not may_be_empty:
            return Known(False)
        listing = ", ".join(fmt(d) for d in may_be_empty)
        reasons.append(f"an empty array is {order}-contiguous: {listing} may be 0")
        return Unknown("; ".join(reasons), Known(False))
    if holds:
        return Known(True)
    return Unknown("; ".join(reasons), Known(likely))


def _without_ones(layout: Layout) -> list[tuple[Dim, Stride]] | Unknown[Any]:
    """The axes NumPy's reshape works with: every axis but those of length 1."""
    kept: list[tuple[Dim, Stride]] = []
    for d, s in zip(layout.shape, layout.strides, strict=True):
        if equal(d, 1):
            continue
        if can_be(d, 1):
            return Unknown(f"reshape keeps the buffer or not depending on whether {fmt(d)} is 1")
        kept.append((d, s))
    return kept


def _compare(a: Dim, b: Dim) -> int | None:
    """-1, 0 or 1 as a product of sizes is smaller, equal or larger, for arrays with an element."""
    if equal(a, b):
        return 0
    if isinstance(a, int) and isinstance(b, int):
        return -1 if a < b else 1
    q = exact_div(b, a)
    if q is not None and at_least(q, 2):
        return -1
    q = exact_div(a, b)
    if q is not None and at_least(q, 2):
        return 1
    return None


def _split(kept: list[tuple[Dim, Stride]], target: Sizes, offset: Stride) -> Known[Layout | None] | Unknown[Any]:
    """NumPy's `_attempt_nocopy_reshape` in C order: the view's layout, or None for a copy.

    Old and new axes are matched in groups of equal products. The old axes
    of a group must lie in the buffer as in C order; the new ones then get
    their strides from the last old one.
    """
    olddims = [d for d, _ in kept]
    oldstrides = [s for _, s in kept]
    newdims = list(target)
    newstrides: list[Stride] = [0] * len(newdims)
    oi, oj, ni, nj = 0, 1, 0, 1
    while ni < len(newdims) and oi < len(olddims):
        np_: Dim = newdims[ni]
        op: Dim = olddims[oi]
        while True:
            order = _compare(np_, op)
            if order is None:
                return Unknown(f"reshape depends on which of {fmt(np_)} and {fmt(op)} is larger")
            if order == 0:
                break
            if order < 0:
                if nj >= len(newdims):
                    return Unknown("reshape: the sizes could not be matched")
                np_ = mul(np_, newdims[nj])
                nj += 1
            else:
                if oj >= len(olddims):
                    return Unknown("reshape: the sizes could not be matched")
                op = mul(op, olddims[oj])
                oj += 1
        for ok in range(oi, oj - 1):
            wanted = mul(olddims[ok + 1], oldstrides[ok + 1])
            if equal(oldstrides[ok], wanted):
                continue
            if unequal(oldstrides[ok], wanted):
                return Known(None)
            return Unknown(f"reshape keeps the buffer only if the stride {_show(oldstrides[ok])} is {_show(wanted)}")
        newstrides[nj - 1] = oldstrides[oj - 1]
        for nk in range(nj - 1, ni, -1):
            newstrides[nk - 1] = mul(newstrides[nk], newdims[nk])
        ni = nj
        nj += 1
        oi = oj
        oj += 1
    # Trailing new axes of length 1: their strides are never used.
    return Known(Layout(target, newstrides, offset))


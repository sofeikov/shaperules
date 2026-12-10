"""Layouts: where each element of an array lies in its buffer.

A `Layout` is a shape, one stride per axis and an offset, all counted in
elements and all sizes, so they can be formulas over names. The element at
index `(i, j, ...)` lies at `offset + i * strides[0] + j * strides[1] + ...`
in the buffer. The rules here follow a layout through the calls that make
views, and say whether a layout is contiguous, whether `reshape` can keep
the buffer, whether two views of one buffer share an element, and whether
a loop can write one view in place while it reads another.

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

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import gcd
from typing import Any, cast

from . import axes as _axes
from . import forms
from . import indexing as _indexing
from . import reshaping as _reshaping
from ._assemble import apart_when_large
from ._context import ACTIVE, LIBRARY
from ._libraries.records import SqueezeOther
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Shape,
    ShapeLike,
    Sizes,
    _formula,
    add,
    at_least,
    at_most,
    bounds,
    can_be,
    dim_or_int,
    equal,
    exact_div,
    fmt,
    fmt_shape,
    mul,
    names,
    neg,
    normalize,
    ranked,
    sub,
    sym,
    unequal,
)
from .elementwise import broadcast_to as _broadcast_to
from .facts import Facts, _given, uses_facts
from .forms import PolyForm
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
            are, in elements. A stride can be negative, given as an integer
            or as text: `-2`, `"-2"`, `"-m-1"`.
        offset: Where the first element, at index `(0, 0, ...)`, lies.
    """

    shape: Sizes
    strides: tuple[Stride, ...]
    offset: Stride

    def __init__(
        self, shape: ShapeLike | str, strides: Sequence[DimLike | int], offset: DimLike | int = 0
    ) -> None:
        sizes = ranked(shape)
        steps = tuple(_stride(s) for s in strides)
        if len(steps) != len(sizes):
            raise ValueError(f"a layout of {len(sizes)} axes needs {len(sizes)} strides, not {len(steps)}")
        object.__setattr__(self, "shape", sizes)
        object.__setattr__(self, "strides", steps)
        object.__setattr__(self, "offset", _stride(offset))


def _stride(value: DimLike | int) -> Stride:
    """A stride or an offset: as `dim_or_int` reads it, but a formula written as text may be negative, `"-m-1"`.

    `text` writes a stride of a reversed axis so, and an integer stride may
    be negative too.
    """
    return _formula(value) if isinstance(value, str) else dim_or_int(value)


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
            tuple. Arrays, masks and bools make a copy, which has no layout
            in the operand's buffer: an array of no axes, such as
            `numpy.array(1)`, is an index array, and a bool is a mask of no
            axes.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view. `Refused` where NumPy raises, `Unknown`
        where the shape or where the first element lies depends on sizes.
        When an integer indexes every axis, NumPy gives the element itself
        rather than a view; the layout, of shape `()`, then says where that
        element lies.

    Raises:
        TypeError: For an array, a mask or a bool in the key.
    """
    items = list(key) if isinstance(key, tuple) else [key]
    for item in items:
        if not (item is None or item is Ellipsis or isinstance(item, slice) or _is_int(item)):
            raise TypeError(f"a layout follows basic indexing only, not {item!r}: arrays, masks and bools copy")
    answer = _indexing.index(layout.shape, key)
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown) and isinstance(answer.likely, Refused):
        # NumPy likely raises, as for a step that is a size before an integer out of bounds: no view is likely.
        return Unknown(answer.reason, answer.likely)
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
            step = _indexing._part(item.step)
            step = 1 if step is None else step
            if not isinstance(step, int) and not at_least(step, 1):
                return Unknown(f"a slice whose step is the size {fmt(step)} may not step forward", None)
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
        if LIBRARY.get().axes.squeeze_other is SqueezeOther.IGNORE:
            # A library that keeps an axis named whose size is not 1 drops only those the shape rule drops.
            known = ACTIVE.get()
            gone = [i for i in gone if _axes._is_one(layout.shape[i], known) is True]
    kept = [i for i in range(rank) if i not in gone]
    out = Layout(tuple(layout.shape[i] for i in kept), [layout.strides[i] for i in kept], layout.offset)
    if isinstance(answer, Known):
        return Known(out)
    if isinstance(answer.likely, Refused):
        # An axis named that is 1 only where a name is 0 or 1: likely refused, as the shape is.
        return Unknown(answer.reason, answer.likely)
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
    return Unknown(answer.reason, _guess(layout, lambda lay: _reshape(lay, newshape)))


def _guess(layout: Layout, rule: Callable[[Layout], Outcome[Reshaped]]) -> Known[Reshaped] | None:
    """The answer of `reshape` or `ravel` when every name is at least 2, if the facts allow it."""
    found: set[str] = set()
    for d in (*layout.shape, *layout.strides, layout.offset):
        if not isinstance(d, (int, AnyDim)):
            found.update(names(d))
    guess = ACTIVE.get() or Facts()
    try:
        for name in sorted(found):
            guess = guess.at_least(sym(name), max(2, guess.low(sym(name))))
    except ValueError:
        return None
    answer = _given(guess, rule, layout)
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
    """What `numpy.ravel(a)` gives: a view where the array is C-contiguous, a copy otherwise.

    It is not `reshape(a, -1)`. NumPy's `ravel` keeps the buffer only when
    `a.flags.c_contiguous` holds, as `c_contiguous` says, and copies every
    other array, even one that `reshape` flattens into a view: every other
    element of a vector, a reversed axis, or an axis broadcast with stride 0.

    Args:
        layout: The layout of the array.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        A `Reshaped`: a view of stride 1, or a copy in C order. `Unknown`
        where contiguity is, on whether a size is 0 or 1 or two strides
        are equal; its likely reading is the answer when every name is at
        least 2, or else the likely reading of `c_contiguous`.
    """
    answer = _ravel(layout)
    if not isinstance(answer, Unknown):
        return answer
    guess = _guess(layout, _ravel)
    return Unknown(answer.reason, guess if guess is not None else answer.likely)


def _ravel(layout: Layout) -> Outcome[Reshaped]:
    answer = _reshaping.reshape(layout.shape, (-1,))
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown):
        return Unknown(answer.reason)
    target = cast(Sizes, answer.value)
    view = Reshaped(True, Layout(target, _c_strides(target), layout.offset))
    copy = Reshaped(False, c_order(target))
    contiguous = c_contiguous(layout)
    if isinstance(contiguous, Known):
        return Known(view if contiguous.value else copy)
    assert isinstance(contiguous, Unknown)
    likely = contiguous.best()
    return Unknown(contiguous.reason, None if likely is None else Known(view if likely else copy))


# Overlap.


@uses_facts
def overlap(a: Layout, b: Layout, *, facts: Facts | None = None) -> Outcome[bool]:
    """Whether two layouts over one buffer share an element, as `numpy.shares_memory` says.

    A layout does not say which buffer it is over: the caller vouches that
    the two are over the same one. Two proofs say they share nothing:

    - the ranges of offsets they reach are apart, as for `u[:3]` and `u[3:]`;
    - the difference of their offsets is not a multiple of a divisor common
      to every stride, as for `u[::2]` and `u[1::2]`, whose strides are 2
      and whose offsets differ by 1. The divisor can be a formula: the
      columns `a[:, 0]` and `a[:, 1]` of an `(n, m)` array have stride
      `m`, and offsets 1 apart.

    They are proven to share one only when an element can be named in both:
    the first element of one layout, at an index of the other that is in
    bounds for every assignment.

        >>> import shaperules as sr
        >>> from shaperules import layout
        >>> f = sr.Facts().at_least("n", 3)
        >>> u = layout.c_order(("n",))
        >>> evens = layout.index(u, slice(None, None, 2), facts=f).unwrap()
        >>> odds = layout.index(u, slice(1, None, 2), facts=f).unwrap()
        >>> layout.overlap(evens, odds)
        Known(value=False)

    Args:
        a: One layout.
        b: The other, over the same buffer.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known(False)` when they share no element, `Known(True)` when they
        share one. `Unknown` otherwise, and its likely reading is `True`:
        the safe one for a client deciding whether to copy, not a claim
        that they meet. An array with no elements shares nothing, so a
        layout and itself are `Unknown` while one of its sizes can be 0.
    """
    if any(_is_zero(d) for d in (*a.shape, *b.shape)):
        return Known(False)
    one, two = _span(a), _span(b)
    if _apart(one, two) or _apart(two, one) or _separated(a, b):
        return Known(False)
    doubts: list[str] = []
    for first, other in ((a, b), (b, a)):
        found = _shared(first, other)
        if found is None:
            continue
        if not found:
            return Known(True)
        doubts.append(f"the element at offset {_show(first.offset)} is in both if " + " and ".join(found))
    reason = "the layouts are not proven apart"
    if doubts:
        reason += "; " + min(doubts, key=len)
    elif one is not None and two is not None:
        reason += (
            f": one reaches offsets {_show(one[0])} to {_show(one[1])}, the other {_show(two[0])} to {_show(two[1])},"
            " and no element is proven to be in both"
        )
    return Unknown(reason, Known(True))


def _span(layout: Layout) -> tuple[Stride, Stride] | None:
    """The least and greatest offset a layout with an element reaches; None where a stride's sign is not known."""
    low = high = layout.offset
    for d, s in zip(layout.shape, layout.strides, strict=True):
        if s == 0 or at_most(d, 1):
            continue
        reach = mul(add(d, -1), s)
        if _at_least(s, 0):
            high = add(high, reach)
        elif _at_least(neg(s), 0):
            low = add(low, reach)
        else:
            return None
    return low, high


def _apart(one: tuple[Stride, Stride] | None, two: tuple[Stride, Stride] | None) -> bool:
    """Whether every offset of the second range lies after every offset of the first."""
    return one is not None and two is not None and _positive(sub(two[0], one[1]))


def _positive(value: Stride) -> bool:
    return _at_least(value, 1)


def _at_least(value: Stride, bound: int) -> bool:
    """Whether a formula, which may be negative, is at least an integer for every assignment.

    `bounds` adds up the least value of each term, so it finds none for
    `m*n - 2*m + 1`, where the first and the last row of an `(n, m)` array
    are apart: `-2*m` alone has no least value. With each name written as
    its least size under the facts plus a new name, the terms often all
    have positive coefficients: for `n >= 2` it is `m*q + 1`, with `q`
    standing for `n - 2`, and that is at least 1.

    A term of `d` names so written becomes `2**d` terms. Past
    `forms.MAX_TERMS` in all, counted before writing them, this gives up,
    as a size of more terms is `ANY`: a stride of a C-order array of rank
    24 is a product of 23 names.
    """
    least = bounds(value)[0]
    if least is not None and least >= bound:
        return True
    known = ACTIVE.get()
    if known is None or not isinstance(value, PolyForm):
        return False
    if any(isinstance(a, forms.Floor) for m, _ in value.terms for a in m):
        return False
    lows = {x: low for x in forms.names(value) if (low := known.low(sym(x)))}
    count = 0
    for m, _ in value.terms:
        terms = 1
        for x in set(m):
            if x in lows:
                terms *= m.count(x) + 1
        count += terms
        if count > forms.MAX_TERMS:
            return False
    moved = forms.substitute(value, {x: forms.add(forms.atom(x), forms.const(low)) for x, low in lows.items()})
    least = forms.lower_bound(moved)
    return least is not None and least >= bound


def _separated(a: Layout, b: Layout) -> bool:
    """Whether the offsets differ by no multiple of a divisor common to every stride.

    Every offset a layout reaches is its first offset plus a multiple of
    that divisor, so two layouts whose first offsets differ by something
    else never meet. Axes of length 1 are left out: they move nothing.
    """
    steps: list[int | PolyForm] = []
    for layout in (a, b):
        for d, s in zip(layout.shape, layout.strides, strict=True):
            if isinstance(s, AnyDim):
                return False
            if s != 0 and not at_most(d, 1):
                steps.append(s)
    distance = sub(a.offset, b.offset)
    if isinstance(distance, AnyDim):
        return False
    if not steps:
        return unequal(a.offset, b.offset)
    # An integer: what divides every coefficient of every stride. The
    # distance is its constant term modulo what also divides its other terms.
    common = 0
    for s in steps:
        for _, c in _as_poly(s).terms:
            common = gcd(common, c)
    for mono, c in _as_poly(distance).terms:
        if mono:
            common = gcd(common, c)
    if common > 1 and forms.constant(_as_poly(distance)) % common:
        return True
    # A formula: a stride that divides every other. The distance is a
    # multiple of it plus a remainder, which must lie strictly between 0
    # and the divisor.
    for s in steps:
        if isinstance(s, int):
            continue
        divisor = s if _positive(s) else forms.neg(s)
        if not _positive(divisor) or any(exact_div(t, divisor) is None for t in steps):
            continue
        rest = sub(distance, mul(_quotient(distance, divisor), divisor))
        for r in (rest, add(rest, divisor), sub(rest, divisor)):
            if _positive(r) and _positive(sub(divisor, r)):
                return True
    return False


def _shared(first: Layout, other: Layout) -> list[str] | None:
    """What it takes for the first element of `first` to be an element of `other`.

    Returns:
        The conditions not proven, in words; an empty list when each is.
        None when no index of `other` was found for it, or one of the
        conditions never holds, or fails once the names are large: `-m`
        is not negative only for an empty axis `m`. That changes only the
        words of an `Unknown`.
    """
    index = _index_of(other, sub(first.offset, other.offset))
    if index is None:
        return None
    needs: list[tuple[Stride, str]] = [(add(d, -1), f"{fmt(d)} is at least 1") for d in first.shape]
    needs.extend(_in_bounds(other.shape, index))
    return _unproven(needs)


def _in_bounds(shape: Sizes, index: Sequence[Stride]) -> list[tuple[Stride, str]]:
    """What it takes for an index to be in bounds: values that must not be negative, each with its words."""
    needs: list[tuple[Stride, str]] = []
    for d, i in zip(shape, index, strict=True):
        needs.append((i, f"{_show(i)} is not negative"))
        needs.append((sub(sub(d, i), 1), f"{fmt(d)} is at least {_show(add(i, 1))}"))
    return needs


def _unproven(needs: list[tuple[Stride, str]]) -> list[str] | None:
    """The words of each value that must not be negative and is not proven so.

    None when one of them never holds, or fails once the names are large.
    """
    left: list[str] = []
    for value, words in needs:
        if _at_least(value, 0):
            continue
        most = bounds(value)[1]
        if (most is not None and most < 0) or _falls(value):
            return None
        if words not in left:
            left.append(words)
    return left


def _falls(value: Stride) -> bool:
    """Whether a formula goes below 0 as its names grow: each term of its highest degree is negative."""
    if not isinstance(value, PolyForm) or not value.terms or not value.terms[0][0]:
        return False
    top = len(value.terms[0][0])
    return all(c < 0 for m, c in value.terms if len(m) == top)


def _index_of(layout: Layout, distance: Stride) -> list[Stride] | None:
    """An index of a layout whose element lies `distance` past its first, found greedily.

    The axes are taken from the largest stride down, and each takes the
    multiple of its stride that is left of the distance, term by term, or
    from the leading terms when no term holds it. When the strides
    after it all have one sign and what would be left has the other, the
    multiple moves by one, so that the rest can be made of them: `n - 1`
    past the first element, along strides `-n` and 1, is at `(0, n - 1)`.
    An axis of length 1 keeps index 0. The index is a formula per axis and
    need not be in bounds: the caller checks that. None when something is
    left over.
    """
    index: list[Stride] = [0] * len(layout.shape)
    rest = distance
    axes = sorted(
        (k for k in range(len(layout.shape)) if not at_most(layout.shape[k], 1)),
        key=lambda k: _weight(layout.strides[k]),
        reverse=True,
    )
    for position, k in enumerate(axes):
        step = layout.strides[k]
        q = _quotient(rest, step)
        if q == 0:
            q = _leading_quotient(rest, step)
        left = sub(rest, mul(q, step))
        after = [layout.strides[j] for j in axes[position + 1:]]
        sign = 1 if _positive(step) else -1 if _positive(neg(step)) else 0
        if after and sign and all(_positive(s) for s in after) and _positive(neg(left)):
            q = add(q, -sign)
        elif after and sign and all(_positive(neg(s)) for s in after) and _positive(left):
            q = add(q, sign)
        if q != 0:
            index[k] = q
            rest = sub(rest, mul(q, step))
    return index if rest == 0 else None


def _quotient(value: Stride, step: Stride) -> Stride:
    """The multiple of `step` that `value` holds, term by term, rounded toward 0."""
    if isinstance(value, AnyDim) or isinstance(step, AnyDim) or step == 0:
        return 0
    if isinstance(value, int) and isinstance(step, int):
        return _toward_zero(value, step)
    terms = _as_poly(value).terms
    if isinstance(step, int):
        parts = [PolyForm(((m, _toward_zero(c, step)),)) for m, c in terms if _toward_zero(c, step)]
    else:
        whole = forms.exact_div(_as_poly(value), step)
        if whole is not None:
            return normalize(whole)
        parts = [q for m, c in terms if (q := forms.exact_div(PolyForm(((m, c),)), step)) is not None]
    out = forms.ZERO
    for part in parts:
        out = forms.add(out, part)
    return normalize(out)


def _leading_quotient(value: Stride, step: Stride) -> Stride:
    """The quotient of the leading terms, where a formula `step` divides no term: `m + 2` holds `m + 1` once."""
    if not isinstance(value, PolyForm) or not isinstance(step, PolyForm) or not value.terms or not step.terms:
        return 0
    lead = forms.exact_div(PolyForm((value.terms[0],)), PolyForm((step.terms[0],)))
    return 0 if lead is None else normalize(lead)


def _toward_zero(value: int, step: int) -> int:
    q = abs(value) // abs(step)
    return q if (value >= 0) == (step > 0) else -q


def _weight(step: Stride) -> tuple[int, int]:
    """How large a stride is, to order the axes: formulas of higher degree first, then larger coefficients."""
    if isinstance(step, int):
        return 0, abs(step)
    if isinstance(step, AnyDim):
        return -1, 0
    return max(len(m) for m, _ in step.terms), abs(step.terms[0][1])


def _as_poly(value: int | PolyForm) -> PolyForm:
    return forms.const(value) if isinstance(value, int) else value


# Loops in place.


@uses_facts
def in_place(target: Layout, operand: Layout, *, facts: Facts | None = None) -> Outcome[bool]:
    """Whether a loop in C order over the target can write it while it reads the operand.

    NumPy computes `target[...] = f(operand)` as if `f(operand)` were finished
    before the first write. A loop that fuses the two takes one step per
    element of the target, in C order: it reads the operand's element and
    then writes the target's. It gives NumPy's result unless a step reads
    an element that an earlier step wrote. This says whether one does: the
    dependence test of a loop compiler, for two layouts over one buffer.
    A target that holds an element twice also breaks the loop when the two
    steps that write the element read two elements: NumPy's assignment
    walks the target in the order of its addresses, not in C order, so the
    write it leaves need not be the loop's.

    `u[:-1] = u[1:] + 1` is safe going forward: each step reads the element
    after the one it writes, which no step has written yet. `u[1:] = u[:-1] + 1`
    is not: each step after the first reads what the step before it wrote.

        >>> import shaperules as sr
        >>> from shaperules import layout
        >>> f = sr.Facts().at_least("n", 3)
        >>> u = layout.c_order(("n",))
        >>> head = layout.index(u, slice(None, -1), facts=f).unwrap()
        >>> tail = layout.index(u, slice(1, None), facts=f).unwrap()
        >>> layout.in_place(head, tail, facts=f)
        Known(value=True)
        >>> layout.in_place(tail, head, facts=f)
        Known(value=False)

    The operand is broadcast to the target's shape as an assignment does:
    as `numpy.broadcast_to` does, after dropping leading axes of length 1
    past the target's. The element a step reads is the operand's at that
    step's index. A client with several operands asks about each. As for
    `overlap`, the caller vouches that the two layouts are over one buffer.

    Args:
        target: The layout written, one element per step.
        operand: The layout read, over the same buffer.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known(True)` when the loop is proven to give NumPy's result: it
        has at most one step; or the two share no element, and the target
        holds each element once or the two steps that write one element
        read one; or each step reads the element it writes, and the target
        holds each element once; or the target's
        elements rise in the buffer in C order and each step reads at or
        past the element it writes (or they fall, and it reads at or
        before); or the strides are equal and each step reads only what a
        later step writes. `Known(False)` when a step that reads an earlier
        step's element is named, or two steps that write one element of the
        target from two elements of the operand, for every assignment.
        `Refused` where the operand's shape never broadcasts to
        the target's, and NumPy's assignment raises `ValueError`, with the
        refusal of `broadcast_to`. `Unknown` otherwise, and its likely reading
        is `False`: the safe one for a client deciding whether to fuse, not
        a claim that the loop goes wrong.
    """
    reader = _stretched(operand, target.shape)
    if not isinstance(reader, Layout):
        return reader
    if any(_is_zero(d) for d in target.shape) or all(at_most(d, 1) for d in target.shape):
        return Known(True)
    once = _once(target)
    if overlap(target, reader) == Known(False) and (once or _same_reads(target, reader)):
        return Known(True)
    # Each of these proves that the target holds each element once.
    if (
        _reads_own(target, reader)
        or _ahead(target, reader)
        or _ahead(_negated(target), _negated(reader))
        or _shifted_back(target, reader)
    ):
        return Known(True)
    doubts: list[str] = []
    if not once:
        for first, second, left in _written_twice(target, reader):
            if not left:
                return Known(False)
            doubts.append(
                f"the steps at {_index_text(first)} and {_index_text(second)} write one element"
                " from two different elements if " + " and ".join(left)
            )
    for step in _steps(target, reader):
        found = _written_before(target, reader, step)
        if found is None:
            continue
        earlier, left = found
        if not left:
            return Known(False)
        doubts.append(
            f"the step at {_index_text(step)} reads the element the step at {_index_text(earlier)} wrote if "
            + " and ".join(left)
        )
    reason = "the loop in place is not proven safe"
    if doubts:
        reason += "; " + min(doubts, key=len)
    else:
        reason += ": the two may share an element, and no step is proven to read one an earlier step wrote"
    return Unknown(reason, Known(False))


def _same_reads(target: Layout, reader: Layout) -> bool:
    """Whether two steps that write one element of the target read one element: the strides are the target's, or all 0.

    Steps `i` and `j` write one element when `(i - j)` times the target's
    strides is 0, and then `(i - j)` times the reader's is 0 too.
    """
    long = [(s, t) for d, s, t in zip(target.shape, reader.strides, target.strides, strict=True) if not at_most(d, 1)]
    return all(sub(s, t) == 0 for s, t in long) or all(equal(s, 0) for s, _ in long)


def _written_twice(target: Layout, reader: Layout) -> list[tuple[list[Stride], list[Stride], list[str]]]:
    """Pairs of steps that write one element of the target and read two elements, with the conditions not proven.

    NumPy's assignment walks a target that holds an element twice in an
    order of its own, the order of the addresses, so which of the two
    writes is left need not be the one a loop in C order leaves. The pairs
    tried: one step along an axis of stride 0, and `q` steps along one
    axis against one along another whose stride is `q` times its stride.
    A pair is left out when a condition never holds, or the two reads are
    not proven apart.
    """
    rank = len(target.shape)
    axes = [k for k in range(rank) if not at_most(target.shape[k], 1)]
    out: list[tuple[list[Stride], list[Stride], list[str]]] = []

    def unit(k: int, x: Stride, base: list[Stride] | None = None) -> list[Stride]:
        index: list[Stride] = list(base) if base is not None else [0] * rank
        index[k] = add(index[k], x)
        return index

    def tried(first: list[Stride], second: list[Stride]) -> None:
        gap: Stride = 0
        for s, x, y in zip(reader.strides, first, second, strict=True):
            gap = add(gap, mul(s, sub(x, y)))
        if not _differ(gap, 0):
            return
        # Each axis is 0 in one of the two, and the other is not negative: both are in bounds when this is.
        reach = [y if x == 0 else x for x, y in zip(first, second, strict=True)]
        left = _unproven(_in_bounds(target.shape, reach))
        if left is not None:
            out.append((first, second, left))

    for a in axes:
        if equal(target.strides[a], 0):
            tried([0] * rank, unit(a, 1))
            continue
        for b in axes:
            if b == a or equal(target.strides[b], 0):
                continue
            q = _quotient(target.strides[b], target.strides[a])
            if q == 0 or sub(target.strides[b], mul(q, target.strides[a])) != 0:
                continue
            # q steps along a reach what one step along b does.
            if _at_least(q, 0):
                tried(unit(b, 1), unit(a, q))
            elif _at_least(neg(q), 0):
                tried([0] * rank, unit(b, 1, unit(a, neg(q))))
    return out


def _stretched(operand: Layout, shape: Sizes) -> Layout | Refused | Unknown[bool]:
    """The operand as an assignment into a target of a shape reads it: stride 0 along each axis it is stretched over.

    An assignment broadcasts its right side as `numpy.broadcast_to` does,
    and also drops leading axes of length 1 past the target's.
    """
    sizes, steps = operand.shape, operand.strides
    extra = len(sizes) - len(shape)
    if extra > 0:
        lead = sizes[:extra]
        if any(not can_be(d, 1) for d in lead):
            refusal = _broadcast_to(sizes, shape)
            if isinstance(refusal, Unknown):
                # A size of the target that may be negative: no shape, and no assignment, at those sizes.
                return Unknown(refusal.reason, Known(False))
            assert isinstance(refusal, Refused)
            return refusal
        if not all(equal(d, 1) for d in lead):
            listing = ", ".join(fmt(d) for d in lead if not equal(d, 1))
            return Unknown(f"the operand has more axes than the target, so {listing} must be 1", Known(False))
        sizes, steps = sizes[extra:], steps[extra:]
    answer = _broadcast_to(sizes, shape)
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown):
        return Unknown(answer.reason, Known(False))
    lead_count = len(shape) - len(sizes)
    strides: list[Stride] = [0] * lead_count
    for have, want, s in zip(sizes, shape[lead_count:], steps, strict=True):
        strides.append(s if equal(have, want) else 0)
    return Layout(shape, strides, operand.offset)


def _negated(layout: Layout) -> Layout:
    """The layout over the buffer read backward: each stride and the offset negated."""
    return Layout(layout.shape, [neg(s) for s in layout.strides], neg(layout.offset))


def _reads_own(target: Layout, reader: Layout) -> bool:
    """Whether each step reads the element it writes, and the target holds each element once."""
    if sub(reader.offset, target.offset) != 0:
        return False
    for d, s, t in zip(target.shape, reader.strides, target.strides, strict=True):
        if not at_most(d, 1) and sub(s, t) != 0:
            return False
    return _once(target)


def _once(layout: Layout) -> bool:
    """Whether a layout holds each element once: in order of stride, each axis steps past the ones after it."""
    axes: list[tuple[Dim, Stride]] = []
    for d, s in zip(layout.shape, layout.strides, strict=True):
        if at_most(d, 1):
            continue
        # A stride that may be 0 is let through: `_rising` then needs it above the reach after it.
        if _at_least(s, 0):
            axes.append((d, s))
        elif _at_least(neg(s), 0):
            axes.append((d, neg(s)))
        else:
            return False
    axes.sort(key=lambda axis: _weight(axis[1]), reverse=True)
    return _rising(tuple(d for d, _ in axes), [s for _, s in axes])


def _rising(shape: Sizes, strides: Sequence[Stride]) -> bool:
    """Whether a loop in C order meets the addresses in rising order.

    The next step after an index adds 1 at some axis and resets every axis
    after it to 0. The address then moves by the stride of that axis less
    the reach of the axes after it, which must be at least 1. An array with
    no elements has no steps, so a size that may be 0 is let through.
    """
    reach: Stride = 0
    for d, s in zip(reversed(shape), reversed(strides), strict=True):
        if at_most(d, 1):
            continue
        if not _positive(sub(s, reach)):
            return False
        reach = add(reach, mul(add(d, -1), s))
    return True


def _ahead(target: Layout, reader: Layout) -> bool:
    """Whether the target's addresses rise in C order and each step reads at or past the one it writes.

    Every element written before a step then lies before the one it
    writes, and so before the one it reads.
    """
    if not _rising(target.shape, target.strides):
        return False
    least = sub(reader.offset, target.offset)
    for d, s, t in zip(target.shape, reader.strides, target.strides, strict=True):
        if at_most(d, 1):
            continue
        gap = sub(s, t)
        if gap == 0 or _at_least(gap, 0):
            continue
        if not _at_least(neg(gap), 0):
            return False
        least = add(least, mul(gap, add(d, -1)))
    return _at_least(least, 0)


def _shifted_back(target: Layout, reader: Layout) -> bool:
    """With the strides equal, whether a step reads only what a later step writes, axis by axis.

    A step `j` that reads what step `i` writes is then a fixed distance
    from it: `j - i` times the strides is the target's offset less the
    reader's. When each axis, taken in C order, steps past the reach of
    the axes after it, the first axis on which `j` and `i` differ decides
    the sign of that distance: it is the sign of the stride times the sign
    of the difference. So it is enough that on every axis that can be the
    first to differ, the stride has the sign opposite to the distance's:
    then `j` comes before `i`. This covers layouts with axes that run in
    opposite directions, such as rows reversed and columns not.
    """
    for d, s, t in zip(target.shape, reader.strides, target.strides, strict=True):
        if not at_most(d, 1) and sub(s, t) != 0:
            return False
    distance = sub(target.offset, reader.offset)
    sign = 1 if _positive(distance) else -1 if _positive(neg(distance)) else 0
    if not sign:
        return False
    size = distance if sign > 0 else neg(distance)
    axes = [(d, s) for d, s in zip(target.shape, target.strides, strict=True) if not at_most(d, 1)]
    lengths: list[Stride] = []
    for _, s in axes:
        length = s if _positive(s) else neg(s) if _positive(neg(s)) else None
        if length is None:
            return False
        lengths.append(length)
    for k, (d, s) in enumerate(axes):
        reach: Stride = 0
        for (e, _), length in zip(axes[k + 1:], lengths[k + 1:], strict=True):
            reach = add(reach, mul(add(e, -1), length))
        least = sub(lengths[k], reach)
        if not _positive(least):
            return False
        too_small = _positive(sub(least, size))
        too_large = _positive(sub(size, add(mul(add(d, -1), lengths[k]), reach)))
        if too_small or too_large:
            continue
        if (sign > 0) == _positive(s):
            return False
    return True


def _steps(target: Layout, reader: Layout) -> list[list[Stride]]:
    """Steps that may read an element an earlier step wrote, to try.

    When the strides agree, every such pair of steps is the same distance
    apart, the distance of the offsets split along the target's strides,
    and the first step that can have one is that distance's positive part.
    Otherwise: the step that reads the target's first element, which the
    first step writes, one step along each axis, and the last step.
    """
    rank = len(target.shape)
    out: list[list[Stride]] = []
    first = _index_of(reader, sub(target.offset, reader.offset))
    if first is not None:
        out.append(first)
    pairs = zip(target.shape, reader.strides, target.strides, strict=True)
    if all(at_most(d, 1) or sub(s, t) == 0 for d, s, t in pairs):
        apart = _index_of(target, sub(target.offset, reader.offset))
        if apart is not None:
            step: list[Stride] = []
            for x in apart:
                if _at_least(x, 0):
                    step.append(x)
                elif _at_least(neg(x), 0):
                    step.append(0)
                else:
                    break
            else:
                out.append(step)
    for k in range(rank):
        if not at_most(target.shape[k], 1):
            out.append([1 if j == k else 0 for j in range(rank)])
    out.append([0 if at_most(d, 1) else add(d, -1) for d in target.shape])
    return out


def _written_before(target: Layout, reader: Layout, step: list[Stride]) -> tuple[list[Stride], list[str]] | None:
    """The earlier step that writes what a step reads, and what it takes for both to be steps of the loop.

    Returns:
        The earlier step's index and the conditions not proven, in words.
        None when no index of the target was found for the element read,
        or it is not an earlier step, or a condition never holds.
    """
    where = reader.offset
    for s, x in zip(reader.strides, step, strict=True):
        where = add(where, mul(s, x))
    earlier = _index_of(target, sub(where, target.offset))
    if earlier is None:
        return None
    needs = _in_bounds(target.shape, step) + _in_bounds(target.shape, earlier)
    for x, y in zip(earlier, step, strict=True):
        gap = sub(y, x)
        if gap != 0:
            needs.append((add(gap, -1), f"{_show(gap)} is at least 1"))
            break
    else:
        return None
    left = _unproven(needs)
    return None if left is None else (earlier, left)


def _index_text(index: Sequence[Stride]) -> str:
    if len(index) == 1:
        return _show(index[0])
    return "(" + ", ".join(_show(x) for x in index) + ")"


# Helpers.


def _is_int(item: object) -> bool:
    """Whether an item of a key is an integer, which NumPy answers with a view.

    A bool is a mask of no axes, and NumPy copies. So does an array of no
    axes: `numpy.array(1)` has `__index__`, but it is an index array. A
    NumPy scalar such as `numpy.int64(1)` has a shape too, and is an integer.
    """
    if isinstance(item, (bool, slice)):
        return False
    if isinstance(item, int):
        return True
    if not hasattr(item, "__index__"):
        return False
    if hasattr(item, "shape"):
        numpy = sys.modules.get("numpy")
        return numpy is not None and isinstance(item, numpy.integer)
    return True


def _differ(a: Stride, b: Stride) -> bool:
    """Whether two strides differ for every assignment: `unequal`, or one proven above the other.

    `unequal` finds no bound for `m*m*n - n`, whose terms have mixed signs;
    `_at_least` writes each name as its least size plus a new name.
    """
    return unequal(a, b) or _positive(sub(a, b)) or _positive(sub(b, a))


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


def _first(size: Dim, item: slice, step: Dim) -> Outcome[Stride]:
    """Where along its axis the first element a slice selects lies, when it selects one.

    The start may be a size, as `k` or `n - 1`; a step that is not an
    integer is known to be positive.
    """
    start = _indexing._part(item.start)
    if isinstance(start, AnyDim):
        return Unknown("the start of the slice is not known", None)
    never_negative, never_positive = _indexing._never_negative, _indexing._never_positive
    if start is not None and never_positive(start) and not never_positive(add(start, 1)) and never_positive(
        add(size, start)
    ):
        # At 0, or at or before the start of the axis, as `-n` is for `n`: the first element, if any, is at 0.
        return Known(0)
    if not isinstance(step, int) or step > 0:
        if start is None:
            return Known(0)
        moved = add(size, start)
        if never_negative(start):
            # A start past the end selects nothing, and nothing has a place.
            return Known(start)
        if never_positive(add(start, 1)):
            if never_negative(moved):
                return Known(moved)
            if never_positive(moved):
                return Known(0)
            return Unknown(
                f"the slice starts at {fmt(moved)} only when that is not negative", Known(_likely_first(size, start, 1))
            )
        return Unknown(
            f"the slice starts at {fmt(start)} only when that is not negative", Known(_likely_first(size, start, 1))
        )
    if start is None:
        return Known(add(size, -1))
    if never_positive(add(start, 1)):
        # A start before the beginning selects nothing.
        return Known(add(size, start))
    if never_negative(start):
        if never_negative(sub(size, add(start, 1))):
            return Known(start)
        if never_positive(sub(size, add(start, 1))):
            return Known(add(size, -1))
        return Unknown(
            f"the slice starts at {fmt(start)} only when the axis, of size {fmt(size)}, is longer", Known(start)
        )
    return Unknown(
        f"the slice starts at {fmt(start)} only when that is not negative", Known(_likely_first(size, start, -1))
    )


def _likely_first(size: Dim, start: Dim, step: int) -> Dim:
    """Where a slice likely starts: the start read with the sign it has on a long axis, clamped to the axis.

    A negative start counts from the end, and one before the start of
    the axis is 0, as `-n` is for an axis of `n` read backward; a start
    past the end is the last element for a negative step and the end for
    a positive one. Never negative.
    """
    on_long = _indexing._on_a_long_axis
    if on_long(start, size) < 0:
        moved = add(size, start)
        return 0 if on_long(moved, size) < 0 or _indexing._never_positive(moved) else moved
    last = size if step > 0 else add(size, -1)
    return last if on_long(sub(last, start), size) < 0 else start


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
            if not isinstance(d, int) or _apart_when_large(s, step):
                # The size is likely not 1, and the stride likely not the product: equal only where a name is 0 or 1.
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


def _apart_when_large(a: Stride, b: Stride) -> bool:
    """`apart_when_large` for strides, which may be negative: whether they differ wherever no name is 0 or 1."""
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return False
    return apart_when_large(sub(a, b), 0)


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
        # Where the old product is the new one times a size that may be 1, the group is taken to grow on
        # the new side. If the size is 1, the new axes it then takes in are all 1: NumPy ends the group
        # before them and they open the next one, which changes no stride that is used. Growing the old
        # side too would not be so, and gives up.
        # The mirror: where the new product is the old one times a size that is never 1, the group grows on
        # the old side. That size is 2 or more, or 0, where the array is empty and NumPy's reshape is a view.
        doubt: str | None = None
        merged = False
        while True:
            order = _compare(np_, op)
            times = exact_div(np_, op) if order is None else None
            if order is None and exact_div(op, np_) is not None:
                doubt = doubt or f"reshape depends on which of {fmt(np_)} and {fmt(op)} is larger"
                order = -1
            elif times is not None and not can_be(times, 1):
                merged = True
                order = 1
            if order is None or (order > 0 and doubt is not None) or (order < 0 and merged):
                return Unknown(doubt or f"reshape depends on which of {fmt(np_)} and {fmt(op)} is larger")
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
            if _differ(oldstrides[ok], wanted):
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


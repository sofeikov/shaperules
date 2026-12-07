"""Layouts: where each element of an array lies in its buffer.

A `Layout` is a shape, one stride per axis and an offset, all counted in
elements and all sizes, so they can be formulas over names. The element at
index `(i, j, ...)` lies at `offset + i * strides[0] + j * strides[1] + ...`
in the buffer. The rules here follow a layout through the calls that make
views, and say whether a layout is contiguous, whether `reshape` can keep
the buffer, and whether two views of one buffer share an element.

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
from math import gcd
from typing import Any, cast

from . import axes as _axes
from . import forms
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
    unequal,
)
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
    """
    least = bounds(value)[0]
    if least is not None and least >= bound:
        return True
    known = ACTIVE.get()
    if known is None or not isinstance(value, PolyForm):
        return False
    if any(isinstance(a, forms.Floor) for m, _ in value.terms for a in m):
        return False
    moved = forms.substitute(
        value, {x: forms.add(forms.atom(x), forms.const(known.low(x))) for x in forms.names(value) if known.low(x)}
    )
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
    for d, i in zip(other.shape, index, strict=True):
        needs.append((i, f"{_show(i)} is not negative"))
        needs.append((sub(sub(d, i), 1), f"{fmt(d)} is at least {_show(add(i, 1))}"))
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
    multiple of its stride that is left of the distance. The index is a
    formula per axis and need not be in bounds: the caller checks that.
    None when something is left over.
    """
    index: list[Stride] = [0] * len(layout.shape)
    rest = distance
    for k in sorted(range(len(layout.shape)), key=lambda k: _weight(layout.strides[k]), reverse=True):
        q = _quotient(rest, layout.strides[k])
        if q != 0:
            index[k] = q
            rest = sub(rest, mul(q, layout.strides[k]))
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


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

import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from math import gcd
from typing import Any, cast

from . import _cases, _diophantine, _points, _slices, _smt, forms
from . import axes as _axes
from . import indexing as _indexing
from . import reshaping as _reshaping
from ._assemble import apart_when_large
from ._context import ACTIVE, LIBRARY, charge_layout
from ._gate import _allow_wide_shapes, _is_sequence, _shown, gated_layout, is_scalar_int, is_shape, ungated
from ._libraries.records import SqueezeOther
from ._read import _AxisInt
from .cases import (
    _LAYOUT_RLIMIT,
    FALSE,
    TRUE,
    AllOf,
    Case,
    Compare,
    Condition,
    Split,
    _reduce,
    _values_under,
    all_of,
    any_of,
    compare,
)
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
    never_negative,
    never_positive,
    normalize,
    prod,
    ranked,
    sub,
    unequal,
)
from .dims import (
    _substitute as _sub_dim,
)
from .elementwise import broadcast_to as _broadcast_to
from .facts import Contradiction, Facts, _given, _with_points, uses_facts
from .forms import PolyForm
from .outcome import Known, Outcome, Refused, Unknown, UnsupportedArgument, refused

_index_shape = ungated(_indexing.index)
_squeeze_shape = ungated(_axes.squeeze)
_reshape_shape = ungated(_reshaping.reshape)
_broadcast_to_shape = ungated(_broadcast_to)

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
        if not is_shape(shape):
            raise UnsupportedArgument("Layout", "shape", f"Layout: shape must be a shape, not {_shown(shape)}")
        if not _is_sequence(strides):
            raise UnsupportedArgument(
                "Layout", "strides", f"Layout: strides must be a tuple or list of strides, not {_shown(strides)}",
            )
        sizes = ranked(shape)
        steps = tuple(_stride(s) for s in strides)
        if len(steps) != len(sizes):
            raise ValueError(f"a layout of {len(sizes)} axes needs {len(sizes)} strides, not {len(steps)}")
        object.__setattr__(self, "shape", sizes)
        object.__setattr__(self, "strides", steps)
        object.__setattr__(self, "offset", _stride(offset, "offset"))

    @classmethod
    def _from_parts(cls, shape: Sizes, strides: tuple[Stride, ...], offset: Stride = 0) -> Layout:
        """Build a `Layout` from already-validated internal parts, allowing computed `int`s `>= INTP`."""
        self = object.__new__(cls)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "strides", strides)
        object.__setattr__(self, "offset", offset)
        return self

    def _substitute(self, sizes: Mapping[str, int]) -> Layout:
        shape = tuple(_sub_dim(d, sizes) for d in self.shape)
        strides = tuple(_sub_stride(s, sizes) for s in self.strides)
        offset = _sub_stride(self.offset, sizes)
        return Layout._from_parts(shape, strides, offset)


def _sub_stride(value: Stride, sizes: Mapping[str, int]) -> Stride:
    if isinstance(value, (int, AnyDim)):
        return value
    out = forms.substitute(value, sizes)
    if out is value:
        return value
    const = forms.as_constant(out)
    return out if const is None else const


def _stride(value: DimLike | int, argument: str = "stride") -> Stride:
    """A stride or an offset: as `dim_or_int` reads it, but a formula written as text may be negative, `"-m-1"`.

    `text` writes a stride of a reversed axis so, and an integer stride may
    be negative too.
    """
    if type(value) is str:
        return _formula(value)
    if type(value) is int:
        return value
    if type(value) in (PolyForm, AnyDim):
        return dim_or_int(value)
    if is_scalar_int(value):
        return int(cast(Any, value))
    raise UnsupportedArgument(
        "Layout", argument, f"Layout: {argument} must be an integer, a formula or ANY, not {_shown(value)}",
    )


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

    def _substitute(self, sizes: Mapping[str, int]) -> Reshaped:
        return Reshaped(self.view, self.layout._substitute(sizes))


@gated_layout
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


@gated_layout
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


@gated_layout
def text(layout: Layout) -> str:
    """A layout as one line: `shape (4, n), strides (n, 1), offset 0`."""
    strides = ", ".join(_show(s) for s in layout.strides)
    if len(layout.strides) == 1:
        strides += ","
    return f"shape {fmt_shape(layout.shape)}, strides ({strides}), offset {_show(layout.offset)}"


def _show(value: Stride) -> str:
    return str(value) if isinstance(value, int) else fmt(value)


# The view rules.


@gated_layout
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
        if not (item is None or item is Ellipsis or isinstance(item, slice) or is_scalar_int(item)):
            raise TypeError(f"a layout follows basic indexing only, not {item!r}: arrays, masks and bools copy")
    answer = _index_shape(layout.shape, key)
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown) and isinstance(answer.likely, Refused):
        # NumPy likely raises, as for a step that is a size before an integer out of bounds: no view is likely.
        return _with_layout_cases(
            Unknown(answer.reason, answer.likely), partial(_layout_index_cases, layout, key, answer)
        )
    walk = _slices.placed(items, len(layout.shape))
    # The shape rule refuses a key of too many indices.
    assert walk is not None
    strides: list[Stride] = []
    offset: Stride = layout.offset
    doubts: list[str] = []
    likely_offset: Stride = layout.offset
    for item, axis, count in walk:
        if item is None:
            strides.append(0)
        elif item is Ellipsis:
            strides.extend(layout.strides[axis:axis + count])
        elif isinstance(item, slice):
            size, stride = layout.shape[axis], layout.strides[axis]
            step = _slices.part(item.step)
            if step is not None and not isinstance(step, int) and _slices.step_sign(step) != 1:
                return Unknown(f"a slice whose step is the size {fmt(step)} may not step forward", None)
            step = 1 if step is None else step
            first = _first(size, item, step)
            if isinstance(first, Unknown) and isinstance(answer, Known):
                # Where the shape is open too, the layout is, wherever the slice starts.
                first = _one_first(size, item, step, cast("Dim", answer.value[len(strides)])) or first
            strides.append(mul(stride, step))
            if isinstance(first, Unknown):
                doubts.append(first.reason)
                guess = first.best()
                likely_offset = add(likely_offset, mul(guess if guess is not None else ANY, stride))
            else:
                assert isinstance(first, Known)
                offset = add(offset, mul(first.value, stride))
                likely_offset = add(likely_offset, mul(first.value, stride))
        else:
            position = int(item)
            size, stride = layout.shape[axis], layout.strides[axis]
            where: Stride = position if position >= 0 else add(size, position)
            offset = add(offset, mul(where, stride))
            likely_offset = add(likely_offset, mul(where, stride))
    if isinstance(answer, Known) and not doubts:
        return Known(Layout._from_parts(cast(Sizes, answer.value), tuple(strides), offset))
    reasons = ([answer.reason] if isinstance(answer, Unknown) else []) + doubts
    shape = answer.value if isinstance(answer, Known) else answer.best()
    likely = None if shape is None else Known(Layout._from_parts(cast(Sizes, shape), tuple(strides), likely_offset))
    return _with_layout_cases(Unknown("; ".join(reasons), likely), partial(_layout_index_cases, layout, key, answer))


@gated_layout
@uses_facts
def transpose(layout: Layout, axes: _axes.Axis = None, *, facts: Facts | None = None) -> Outcome[Layout]:
    """The layout of `numpy.transpose(a, axes)`, a view with its axes reordered.

    Args:
        layout: The layout of the array.
        axes: The new order of the axes, or None to reverse them.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view, or the refusal of the shape rule.
    """
    return _moved(layout, lambda tags: _axes.transpose(tags, axes))


@gated_layout
@uses_facts
def swapaxes(layout: Layout, axis1: _AxisInt, axis2: _AxisInt, *, facts: Facts | None = None) -> Outcome[Layout]:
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


@gated_layout
@uses_facts
def moveaxis(
    layout: Layout,
    source: _AxisInt | Sequence[_AxisInt],
    destination: _AxisInt | Sequence[_AxisInt],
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


@gated_layout
@uses_facts
def expand_dims(
    layout: Layout, axis: _AxisInt | Sequence[_AxisInt], *, facts: Facts | None = None
) -> Outcome[Layout]:
    """The layout of `numpy.expand_dims(a, axis)`: new axes of length 1.

    Args:
        layout: The layout of the array.
        axis: Where the new axes go, in the result.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view, or the refusal of the shape rule.
    """
    return _moved(layout, lambda tags: _axes.expand_dims(tags, axis))


@gated_layout
@uses_facts
def squeeze(
    layout: Layout, axis: _AxisInt | Sequence[_AxisInt] | None = None, *, facts: Facts | None = None
) -> Outcome[Layout]:
    """The layout of `numpy.squeeze(a, axis)`: axes of length 1 removed.

    Args:
        layout: The layout of the array.
        axis: The axes to remove, or None for every axis of length 1.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The layout of the view. `Unknown` where the shape rule is: an axis
        that may or may not be 1.
    """
    answer = _squeeze_shape(layout.shape, axis)
    if isinstance(answer, Refused):
        return answer
    rank = len(layout.shape)
    if axis is None:
        gone = [i for i in range(rank) if equal(layout.shape[i], 1)]
    else:
        # A scalar takes axis 0 or -1 and keeps its no axes.
        found = _axes._normalize_axes(axis, rank) if rank else ()
        assert not isinstance(found, Refused)
        gone = list(found)
        if LIBRARY.get().axes.squeeze_other is SqueezeOther.IGNORE:
            # A library that keeps an axis named whose size is not 1 drops only those the shape rule drops.
            known = ACTIVE.get()
            gone = [i for i in gone if _axes._is_one(layout.shape[i], known) is True]
    kept = [i for i in range(rank) if i not in gone]
    out = Layout._from_parts(
        tuple(layout.shape[i] for i in kept), tuple(layout.strides[i] for i in kept), layout.offset
    )
    if isinstance(answer, Known):
        return Known(out)
    squeeze_other = LIBRARY.get().axes.squeeze_other is SqueezeOther.IGNORE
    if isinstance(answer.likely, Refused):
        # An axis named that is 1 only where a name is 0 or 1: likely refused, as the shape is.
        return _with_layout_cases(
            Unknown(answer.reason, answer.likely),
            partial(_layout_squeeze_cases, layout, axis, answer, squeeze_other),
        )
    likely = answer.best()
    if likely is not None and len(likely) != len(kept):
        kept = [i for i in range(rank) if not (isinstance(layout.shape[i], int) and layout.shape[i] == 1)]
        out = (
            Layout._from_parts(cast(Sizes, likely), tuple(layout.strides[i] for i in kept), layout.offset)
            if len(likely) == len(kept)
            else out
        )
    return _with_layout_cases(
        Unknown(answer.reason, Known(out) if likely is not None and len(out.shape) == len(likely) else None),
        partial(_layout_squeeze_cases, layout, axis, answer, squeeze_other),
    )


# Contiguity.


@gated_layout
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


@gated_layout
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


@gated_layout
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
    shape_answer = _reshape_shape(layout.shape, newshape)
    answer = _reshape(layout, newshape, shape_answer)
    if not isinstance(answer, Unknown):
        return answer
    if answer.likely is None:
        answer = Unknown(answer.reason, _guess(layout, lambda lay: _reshape(lay, newshape)))
    return _with_layout_cases(answer, partial(_layout_reshape_cases, layout, shape_answer, ACTIVE.get()))


def _guess(layout: Layout, rule: Callable[[Layout], Outcome[Reshaped]]) -> Known[Reshaped] | None:
    """The answer of `reshape` or `ravel` when every name is at least 2, if the facts allow it."""
    found: set[str] = set()
    for d in (*layout.shape, *layout.strides, layout.offset):
        if not isinstance(d, (int, AnyDim)):
            found.update(names(d))
    guess = ACTIVE.get() or Facts()
    try:
        for name in sorted(found):
            atom = forms.atom(name)
            guess = guess.at_least(atom, max(2, guess.low(atom)))
    except ValueError:
        return None
    answer = _given(guess, rule, layout)
    return answer if isinstance(answer, Known) else None


def _reshape(
    layout: Layout, newshape: Sequence[DimLike] | DimLike, shape_answer: Outcome[Shape] | None = None
) -> Outcome[Reshaped]:
    if shape_answer is None:
        answer = _reshape_shape(layout.shape, newshape)
    else:
        answer = shape_answer
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown):
        return Unknown(answer.reason)
    target = cast(Sizes, answer.value)
    if _in_c_order(layout.shape, layout.strides):
        # No element, or every element in place: NumPy only relabels.
        return Known(Reshaped(True, _c_order_unchecked(target, layout.offset)))
    kept = _without_ones(layout)
    if isinstance(kept, Unknown):
        return Unknown(kept.reason)
    found = _split(kept, target, layout.offset)
    if isinstance(found, Unknown):
        return Unknown(found.reason)
    if found.value is None:
        if all(at_least(d, 1) for d in layout.shape):
            return Known(Reshaped(False, _c_order_unchecked(target)))
        return Unknown(
            "reshape copies unless the array has no elements: "
            + ", ".join(fmt(d) for d in layout.shape if not at_least(d, 1))
            + " must not be 0",
            Known(Reshaped(False, _c_order_unchecked(target))),
        )
    return Known(Reshaped(True, found.value))


@gated_layout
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
    shape_answer = _reshape_shape(layout.shape, (-1,))
    answer = _ravel(layout, shape_answer)
    if not isinstance(answer, Unknown):
        return answer
    guess = _guess(layout, _ravel)
    out = Unknown(answer.reason, guess if guess is not None else answer.likely)
    return _with_layout_cases(out, partial(_layout_ravel_cases, layout, shape_answer))


def _ravel(layout: Layout, shape_answer: Outcome[Shape] | None = None) -> Outcome[Reshaped]:
    if shape_answer is None:
        answer = _reshape_shape(layout.shape, (-1,))
    else:
        answer = shape_answer
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown):
        return Unknown(answer.reason)
    target = cast(Sizes, answer.value)
    view = Reshaped(True, _c_order_unchecked(target, layout.offset))
    copy = Reshaped(False, _c_order_unchecked(target))
    contiguous = c_contiguous(layout)
    if isinstance(contiguous, Known):
        return Known(view if contiguous.value else copy)
    assert isinstance(contiguous, Unknown)
    likely = contiguous.best()
    return Unknown(contiguous.reason, None if likely is None else Known(view if likely else copy))


# Overlap.


@gated_layout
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
    dio_verdict, dio_doubts = _overlap_diophantine(a, b)
    if dio_verdict is not None:
        return Known(dio_verdict)
    if not doubts and dio_doubts:
        doubts.extend(dio_doubts)
    active = ACTIVE.get()
    stated = active._stated if active is not None else ()
    if _smt.prove_layouts_disjoint(a, b, stated, rlimit=_LAYOUT_RLIMIT) is True:
        return Known(False)
    reason = "the layouts are not proven apart"
    if doubts:
        reason += "; " + min(doubts, key=len)
    elif one is not None and two is not None:
        reason += (
            f": one reaches offsets {_show(one[0])} to {_show(one[1])}, the other {_show(two[0])} to {_show(two[1])},"
            " and no element is proven to be in both"
        )
    return Unknown(reason, Known(True))


def _overlap_diophantine(a: Layout, b: Layout) -> tuple[bool | None, list[str]]:
    """Run Layer 1 (EEA, coalescing, block decomposition) and Layer 2 (QF_LIA) overlap checks."""
    axes_a, nonempty_a = _diophantine.normalize_overlap_axes(a.shape, a.strides)
    axes_b, nonempty_b = _diophantine.normalize_overlap_axes(b.shape, b.strides)
    return _overlap_axes(axes_a, axes_b, a.offset, b.offset, nonempty_a and nonempty_b, depth=0)


def _overlap_axes(
    axes_a: list[_diophantine.OverlapAxis],
    axes_b: list[_diophantine.OverlapAxis],
    offset_a: Stride,
    offset_b: Stride,
    dropped_nonempty: bool,
    *,
    depth: int,
) -> tuple[bool | None, list[str]]:
    if depth > 0:
        # Axes joined into one may have more elements than a caller may write as a size.
        sub_a = Layout._from_parts(tuple(d for d, _ in axes_a), tuple(s for _, s in axes_a), offset_a)
        sub_b = Layout._from_parts(tuple(d for d, _ in axes_b), tuple(s for _, s in axes_b), offset_b)
        one, two = _span(sub_a), _span(sub_b)
        if _apart(one, two) or _apart(two, one) or _separated(sub_a, sub_b):
            return False, []
        if dropped_nonempty:
            for first, other in ((sub_a, sub_b), (sub_b, sub_a)):
                found = _shared(first, other)
                if found is not None and not found:
                    return True, []

    doubts: list[str] = []
    if len(axes_a) <= 1 and len(axes_b) <= 1:
        d_a, s_a = axes_a[0] if axes_a else (1, 0)
        d_b, s_b = axes_b[0] if axes_b else (1, 0)
        if isinstance(s_a, int) and isinstance(s_b, int):
            res = _diophantine.solve_1d(d_a, s_a, offset_a, d_b, s_b, offset_b, order="any")
            if res.verdict is False:
                return False, []
            if res.verdict is True and dropped_nonempty:
                return True, []
            if res.witness is not None and depth == 0:
                wi, wj = res.witness
                where = add(offset_a, mul(s_a, wi))
                needs = _in_bounds((d_a,), (wi,)) + _in_bounds((d_b,), (wj,))
                left = _unproven(needs)
                if left:
                    doubts.append(f"the element at offset {_show(where)} is in both if " + " and ".join(left))

    if depth < 4 and len(axes_a) + len(axes_b) >= 2:
        delta = sub(offset_b, offset_a)
        split = _diophantine.block_decompose_overlap(axes_a, axes_b, delta, _quotient)
        if split is not None:
            (out_a, out_b, q_d), (in_a, in_b, r_d) = split
            out_a_n, out_ne_a = _diophantine.normalize_overlap_axes(
                tuple(d for d, _ in out_a), tuple(s for _, s in out_a)
            )
            out_b_n, out_ne_b = _diophantine.normalize_overlap_axes(
                tuple(d for d, _ in out_b), tuple(s for _, s in out_b)
            )
            out_nonempty = dropped_nonempty and out_ne_a and out_ne_b
            out_res, _ = _overlap_axes(out_a_n, out_b_n, 0, q_d, out_nonempty, depth=depth + 1)
            if out_res is False:
                return False, []
            in_a_n, in_ne_a = _diophantine.normalize_overlap_axes(
                tuple(d for d, _ in in_a), tuple(s for _, s in in_a)
            )
            in_b_n, in_ne_b = _diophantine.normalize_overlap_axes(
                tuple(d for d, _ in in_b), tuple(s for _, s in in_b)
            )
            in_res, _ = _overlap_axes(in_a_n, in_b_n, 0, r_d, dropped_nonempty and in_ne_a and in_ne_b, depth=depth + 1)
            if in_res is False:
                return False, []
            if out_res is True and in_res is True and dropped_nonempty:
                return True, []

    if dropped_nonempty and (len(axes_a) > 1 or len(axes_b) > 1):
        if all(at_least(d, 1) for d, _ in axes_a) and all(at_least(d, 1) for d, _ in axes_b):
            cands_a = axes_a if axes_a else [(1, 0)]
            cands_b = axes_b if axes_b else [(1, 0)]
            for d_a, s_a in cands_a:
                if not isinstance(s_a, int):
                    continue
                for d_b, s_b in cands_b:
                    if not isinstance(s_b, int):
                        continue
                    if _diophantine.solve_1d(d_a, s_a, offset_a, d_b, s_b, offset_b, order="any").verdict is True:
                        return True, []

    if (
        len(axes_a) + len(axes_b) <= _diophantine.MAX_DIOPHANTINE_AXES
        and not isinstance(offset_a, AnyDim)
        and not isinstance(offset_b, AnyDim)
        and all(not isinstance(d, AnyDim) and isinstance(s, int) for d, s in axes_a)
        and all(not isinstance(d, AnyDim) and isinstance(s, int) for d, s in axes_b)
    ):
        active = ACTIVE.get()
        stated = active._stated if active is not None else ()
        shape_a = tuple(d for d, _ in axes_a)
        strides_a = tuple(cast(int, s) for _, s in axes_a)
        shape_b = tuple(d for d, _ in axes_b)
        strides_b = tuple(cast(int, s) for _, s in axes_b)
        lows_a = tuple(bounds(d)[0] or 0 for d in shape_a)
        lows_b = tuple(bounds(d)[0] or 0 for d in shape_b)
        verdict = _smt.layout_overlap_smt(
            shape_a, strides_a, offset_a, shape_b, strides_b, offset_b, stated, lows_a, lows_b, dropped_nonempty
        )
        if verdict is not None:
            return verdict, []

    return None, doubts


def _span(layout: Layout) -> tuple[Stride, Stride] | None:
    """The least and greatest offset a layout with an element reaches; None where a stride's sign is not known."""
    low = high = layout.offset
    for d, s in zip(layout.shape, layout.strides, strict=True):
        if s == 0 or at_most(d, 1):
            continue
        reach = mul(add(d, -1), s)
        if never_negative(s):
            high = add(high, reach)
        elif never_positive(s):
            low = add(low, reach)
        else:
            return None
    return low, high


def _apart(one: tuple[Stride, Stride] | None, two: tuple[Stride, Stride] | None) -> bool:
    """Whether every offset of the second range lies after every offset of the first."""
    return one is not None and two is not None and never_negative(add(sub(two[0], one[1]), -1))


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
        divisor = s if never_negative(add(s, -1)) else forms.neg(s)
        if not never_negative(add(divisor, -1)) or any(exact_div(t, divisor) is None for t in steps):
            continue
        rest = sub(distance, mul(_quotient(distance, divisor), divisor))
        for r in (rest, add(rest, divisor), sub(rest, divisor)):
            if never_negative(add(r, -1)) and never_negative(add(sub(divisor, r), -1)):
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
        if never_negative(value):
            continue
        if at_most(value, -1) or _falls(value):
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
        sign = 1 if never_negative(add(step, -1)) else -1 if never_positive(add(step, 1)) else 0
        if after and sign and all(never_negative(add(s, -1)) for s in after) and never_positive(add(left, 1)):
            q = add(q, -sign)
        elif after and sign and all(never_positive(add(s, 1)) for s in after) and never_negative(add(left, -1)):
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


@gated_layout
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
    step's index. Where the facts leave a size at 1 or the target's, as
    `1 <= n <= 2` does beside 2, the answer is the one that holds both with
    that axis stretched and without. With more than three such sizes it is
    `Unknown`. A client with several operands asks about each. As for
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
    readers = _stretched(operand, target.shape)
    if not isinstance(readers, list):
        return readers
    answer = _fused(target, readers[0])
    if isinstance(answer, Unknown) or all(_fused(target, reader) == answer for reader in readers[1:]):
        return answer
    return _stretch_unknown(operand, target.shape)


def _fused(target: Layout, reader: Layout) -> Outcome[bool]:
    """`in_place` for an operand already broadcast to the target's shape."""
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
    same_reads = _same_reads(target, reader)
    dio_verdict, dio_doubts = _in_place_diophantine(target, reader, once=once, same_reads=same_reads)
    if dio_verdict is not None:
        return Known(dio_verdict)
    if not doubts and dio_doubts:
        doubts.extend(dio_doubts)
    active = ACTIVE.get()
    stated = active._stated if active is not None else ()
    check_dw = not (once or same_reads)
    if _smt.prove_in_place_safe(target, reader, stated, check_double_write=check_dw, rlimit=_LAYOUT_RLIMIT) is True:
        return Known(True)
    reason = "the loop in place is not proven safe"
    if doubts:
        reason += "; " + min(doubts, key=len)
    else:
        reason += ": the two may share an element, and no step is proven to read one an earlier step wrote"
    return Unknown(reason, Known(False))


def _in_place_diophantine(
    target: Layout,
    reader: Layout,
    *,
    once: bool,
    same_reads: bool,
) -> tuple[bool | None, list[str]]:
    """Run Layer 1 (EEA, coalescing, block decomposition) and Layer 2 (QF_LIA) `in_place` checks."""
    axes, dropped_nonempty = _diophantine.normalize_in_place_axes(target.shape, target.strides, reader.strides)
    return _in_place_axes(
        axes,
        target.offset,
        reader.offset,
        dropped_nonempty,
        target_waw_safe=once or same_reads,
        depth=0,
    )


def _in_place_axes(
    axes: list[_diophantine.InPlaceAxis],
    offset_t: Stride,
    offset_r: Stride,
    dropped_nonempty: bool,
    *,
    target_waw_safe: bool,
    depth: int,
) -> tuple[bool | None, list[str]]:
    if not axes:
        return True, []
    doubts: list[str] = []
    if len(axes) == 1:
        d, t_s, r_s = axes[0]
        if isinstance(t_s, int) and isinstance(r_s, int):
            res = _diophantine.solve_1d(d, t_s, offset_t, d, r_s, offset_r, order="lt")
            if res.verdict is False and (target_waw_safe or t_s != 0):
                return True, []
            if res.verdict is True and dropped_nonempty:
                return False, []
            if res.witness is not None and depth == 0:
                wi, wj = res.witness
                needs = _in_bounds((d,), (wj,)) + _in_bounds((d,), (wi,))
                gap = sub(wj, wi)
                needs.append((add(gap, -1), f"{_show(gap)} is at least 1"))
                left = _unproven(needs)
                if left:
                    doubts.append(
                        f"the step at {_index_text((wj,))} reads the element the step at {_index_text((wi,))} wrote if "
                        + " and ".join(left)
                    )

    if depth < 4 and len(axes) >= 2:
        delta = sub(offset_r, offset_t)
        split = _diophantine.block_decompose_in_place(axes, delta, _quotient)
        if split is not None:
            outer, q_d, inner, r_d, target_nonwrapping = split
            outer_t = Layout._from_parts(tuple(d for d, _, _ in outer), tuple(st for _, st, _ in outer), 0)
            outer_r = Layout._from_parts(tuple(d for d, _, _ in outer), tuple(sr for _, _, sr in outer), q_d)
            inner_t = Layout._from_parts(tuple(d for d, _, _ in inner), tuple(st for _, st, _ in inner), 0)
            inner_r = Layout._from_parts(tuple(d for d, _, _ in inner), tuple(sr for _, _, sr in inner), r_d)
            sub_waw_safe = target_waw_safe or (target_nonwrapping and _once(outer_t) and _once(inner_t))
            out_a_n, out_ne_a = _diophantine.normalize_overlap_axes(outer_t.shape, outer_t.strides)
            out_b_n, out_ne_b = _diophantine.normalize_overlap_axes(outer_r.shape, outer_r.strides)
            out_ov, _ = _overlap_axes(out_a_n, out_b_n, 0, q_d, dropped_nonempty and out_ne_a and out_ne_b, depth=1)
            in_a_n, in_ne_a = _diophantine.normalize_overlap_axes(inner_t.shape, inner_t.strides)
            in_b_n, in_ne_b = _diophantine.normalize_overlap_axes(inner_r.shape, inner_r.strides)
            in_ov, _ = _overlap_axes(in_a_n, in_b_n, 0, r_d, dropped_nonempty and in_ne_a and in_ne_b, depth=1)
            if sub_waw_safe and (out_ov is False or in_ov is False):
                return True, []
            out_raw, _ = _in_place_axes(outer, 0, q_d, dropped_nonempty, target_waw_safe=True, depth=depth + 1)
            in_raw, _ = _in_place_axes(inner, 0, r_d, dropped_nonempty, target_waw_safe=True, depth=depth + 1)
            out_same: bool | None = None
            if len(outer) == 1:
                od, ost, osr = outer[0]
                if isinstance(ost, int) and isinstance(osr, int):
                    out_same = _diophantine.solve_1d(od, ost - osr, 0, 1, 0, q_d, order="any").verdict
            if sub_waw_safe and out_raw is True and (in_raw is True or out_same is False):
                return True, []
            if dropped_nonempty and (
                (out_raw is False and in_ov is True) or (out_same is True and in_raw is False)
            ):
                return False, []

    if dropped_nonempty and len(axes) >= 2 and all(at_least(d, 1) for d, _, _ in axes):
        for d, t_s, r_s in axes:
            if not isinstance(t_s, int) or not isinstance(r_s, int):
                continue
            if _diophantine.solve_1d(d, t_s, offset_t, d, r_s, offset_r, order="lt").verdict is True:
                return False, []

    if (
        1 <= len(axes) <= 4
        and not isinstance(offset_t, AnyDim)
        and not isinstance(offset_r, AnyDim)
        and all(not isinstance(d, AnyDim) and isinstance(st, int) and isinstance(sr, int) for d, st, sr in axes)
    ):
        active = ACTIVE.get()
        stated = active._stated if active is not None else ()
        shape = tuple(d for d, _, _ in axes)
        strides_t = tuple(cast(int, st) for _, st, _ in axes)
        strides_r = tuple(cast(int, sr) for _, _, sr in axes)
        lows = tuple(bounds(d)[0] or 0 for d in shape)
        verdict = _smt.layout_in_place_smt(
            shape, strides_t, offset_t, strides_r, offset_r, stated, lows, dropped_nonempty, not target_waw_safe
        )
        if verdict is not None:
            return verdict, []

    return None, doubts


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
            if q != 0 and sub(target.strides[b], mul(q, target.strides[a])) == 0:
                # q steps along a reach what one step along b does.
                if never_negative(q):
                    tried(unit(b, 1), unit(a, q))
                elif never_positive(q):
                    tried([0] * rank, unit(b, 1, unit(a, neg(q))))
                continue
            sa, sb = target.strides[a], target.strides[b]
            if a < b and isinstance(sa, int) and isinstance(sb, int):
                (ia, ib), (ja, jb) = _diophantine.self_collision_2d(sa, sb)
                first: list[Stride] = [0] * rank
                second: list[Stride] = [0] * rank
                first[a], first[b] = ia, ib
                second[a], second[b] = ja, jb
                tried(first, second)
    return out


_MOST_OPEN_SIZES = 3
"""The most sizes that may be stretched or not whose readings `in_place` compares."""


def _stretch_unknown(operand: Layout, shape: Sizes) -> Unknown[bool]:
    return Unknown(
        "the loop in place is not proven safe; the facts leave open over which axes"
        f" {fmt_shape(operand.shape)} is stretched to {fmt_shape(shape)}",
        Known(False),
    )


def _stretched(operand: Layout, shape: Sizes) -> list[Layout] | Refused | Unknown[bool]:
    """The operand as an assignment into a target of a shape reads it: stride 0 along each axis it is stretched over.

    An assignment broadcasts its right side as `numpy.broadcast_to` does,
    and also drops leading axes of length 1 past the target's.

    Returns:
        Each reading the facts allow, most often one. An axis whose size
        they leave at 1 or the target's is read with stride 0 and with its
        own; axes of one size over one size of the target go together.
        `Unknown` past `_MOST_OPEN_SIZES` such sizes.
    """
    sizes, steps = operand.shape, operand.strides
    extra = len(sizes) - len(shape)
    if extra > 0:
        lead = sizes[:extra]
        if any(not can_be(d, 1) for d in lead):
            refusal = _broadcast_to_shape(sizes, shape)
            if isinstance(refusal, Unknown):
                # A size of the target that may be negative: no shape, and no assignment, at those sizes.
                return Unknown(refusal.reason, Known(False))
            assert isinstance(refusal, Refused)
            return refusal
        if not all(equal(d, 1) for d in lead):
            listing = ", ".join(fmt(d) for d in lead if not equal(d, 1))
            return Unknown(f"the operand has more axes than the target, so {listing} must be 1", Known(False))
        sizes, steps = sizes[extra:], steps[extra:]
    answer = _broadcast_to_shape(sizes, shape)
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Unknown):
        return Unknown(answer.reason, Known(False))
    lead_count = len(shape) - len(sizes)
    strides: list[Stride] = [0] * lead_count
    open_axes: dict[tuple[object, object], list[int]] = {}
    for have, want, s in zip(sizes, shape[lead_count:], steps, strict=True):
        if equal(have, want):
            strides.append(s)
            continue
        if not (s == 0 or equal(have, 1) or at_most(want, 1)):
            open_axes.setdefault((have, want), []).append(len(strides))
        strides.append(0)
    if len(open_axes) > _MOST_OPEN_SIZES:
        return _stretch_unknown(operand, shape)
    readers = [strides]
    for axes in open_axes.values():
        readers += [[steps[i - lead_count] if i in axes else s for i, s in enumerate(read)] for read in readers]
    return [Layout._from_parts(shape, tuple(read), operand.offset) for read in readers]


def _negated(layout: Layout) -> Layout:
    """The layout over the buffer read backward: each stride and the offset negated."""
    return Layout._from_parts(layout.shape, tuple(neg(s) for s in layout.strides), neg(layout.offset))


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
        if never_negative(s):
            axes.append((d, s))
        elif never_positive(s):
            axes.append((d, neg(s)))
        else:
            return False
    axes.sort(key=lambda axis: _weight(axis[1]), reverse=True)
    if _rising(tuple(d for d, _ in axes), [s for _, s in axes]):
        return True
    if (
        len(axes) == 2
        and isinstance(axes[0][1], int)
        and isinstance(axes[1][1], int)
        and axes[0][1] != 0
        and axes[1][1] != 0
    ):
        return _diophantine.is_2d_injective(axes[0][0], axes[0][1], axes[1][0], axes[1][1])
    return False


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
        if not never_negative(add(sub(s, reach), -1)):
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
        if gap == 0 or never_negative(gap):
            continue
        if not never_positive(gap):
            return False
        least = add(least, mul(gap, add(d, -1)))
    return never_negative(least)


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
    sign = 1 if never_negative(add(distance, -1)) else -1 if never_positive(add(distance, 1)) else 0
    if not sign:
        return False
    size = distance if sign > 0 else neg(distance)
    axes = [(d, s) for d, s in zip(target.shape, target.strides, strict=True) if not at_most(d, 1)]
    lengths: list[Stride] = []
    for _, s in axes:
        length = s if never_negative(add(s, -1)) else neg(s) if never_positive(add(s, 1)) else None
        if length is None:
            return False
        lengths.append(length)
    for k, (d, s) in enumerate(axes):
        reach: Stride = 0
        for (e, _), length in zip(axes[k + 1:], lengths[k + 1:], strict=True):
            reach = add(reach, mul(add(e, -1), length))
        least = sub(lengths[k], reach)
        if not never_negative(add(least, -1)):
            return False
        too_small = never_negative(add(sub(least, size), -1))
        too_large = never_negative(add(sub(size, add(mul(add(d, -1), lengths[k]), reach)), -1))
        if too_small or too_large:
            continue
        if (sign > 0) == never_negative(add(s, -1)):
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
                if never_negative(x):
                    step.append(x)
                elif never_positive(x):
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


def _differ(a: Stride, b: Stride) -> bool:
    """Whether two strides differ for every assignment: `unequal`, or one proven above the other.

    `unequal` finds no bound for `m*m*n - n`, whose terms have mixed signs;
    `never_negative` writes each name as its least size plus a new name.
    """
    return unequal(a, b) or never_negative(add(sub(a, b), -1)) or never_negative(add(sub(b, a), -1))


def _strides_differ(a: Stride, b: Stride, facts: Facts | None = None) -> bool:
    """Return True when two strides differ for every assignment allowed by `facts`.

    Internal contract shared with `shaperules.adapters`: runs `_differ` under
    `facts` without exposing an ungated public helper in `layout`.
    """
    return _given(facts, _differ, a, b)


def _is_zero(d: Dim) -> bool:
    return at_most(d, 0)


def _c_strides(shape: Sizes) -> tuple[Stride, ...]:
    """The strides of C order: each the product of the sizes after it."""
    out: list[Stride] = []
    step: Stride = 1
    for d in reversed(shape):
        out.append(step)
        step = mul(step, d)
    return tuple(reversed(out))


def _c_order_unchecked(shape: Sizes, offset: Stride = 0) -> Layout:
    """The C-order layout of already-validated internal `Sizes` without calling `_gate.is_shape`."""
    return Layout._from_parts(shape, _c_strides(shape), offset)


def _first(size: Dim, item: slice, step: Dim) -> Outcome[Stride]:
    """Where along its axis the first element a slice selects lies, when it selects one.

    The start may be a size, as `k` or `n - 1`; a step that is not an
    integer is known to be positive. Where the start is in doubt, the
    likely place is where it falls on a long axis, as `_slices.bound_at`
    reads it, and 0 where nothing is selected there, as NumPy places a
    view of no elements.
    """
    start = _slices.part(item.start)
    if isinstance(start, AnyDim):
        return Unknown("the start of the slice is not known", None)
    if start is not None and never_positive(start) and not never_positive(add(start, 1)) and never_positive(
        add(size, start)
    ):
        # At 0, or at or before the start of the axis, as `-n` is for `n`: the first element, if any, is at 0.
        return Known(0)
    forward = _slices.step_sign(step) == 1
    if start is not None and forward and never_negative(start):
        # A start past the end selects nothing, and nothing has a place.
        return Known(start)
    if start is not None and not forward and never_positive(add(start, 1)):
        # A start before the beginning selects nothing.
        return Known(add(size, start))
    where, sure = _slices.bound_at(size, start, forward, 0 if forward else add(size, -1))
    if sure:
        assert where is not None
        return Known(where)
    if where is not None and not forward and where == -1:
        # Before the start of a long axis read backward: nothing is selected, and NumPy places that at 0.
        where = 0
    assert start is not None
    if never_negative(start):
        reason = f"the slice starts at {fmt(start)} only when the axis, of size {fmt(size)}, is longer"
    elif never_positive(add(start, 1)):
        reason = f"the slice starts at {fmt(add(size, start))} only when that is not negative"
    else:
        reason = f"the slice starts at {fmt(start)} only when that is not negative"
    return Unknown(reason, None if where is None else Known(where))


def _one_first(size: Dim, item: slice, step: Dim, length: Dim) -> Known[Stride] | None:
    """The place that is right in every case of `_first_cases` in which the slice selects an element, or None.

    Only where it selects one does the place matter: `x[n-1::-1]` starts at
    `n - 1`, since at `n == 0` it selects nothing. A slice that never
    selects anything is placed at 0, as `_first` places it.
    """
    if at_most(length, 0):
        return Known(0)
    choices = _first_cases(size, item, step)
    if choices is None or any(isinstance(value, AnyDim) for value in (length, *(first for _, first in choices))):
        return None
    some = compare(length, ">=", 1)
    asked = {name for part in (size, _slices.part(item.start), length) for name in forms.names(part)}
    return _slices.right_in_all(
        [(all_of(when, some), first) for when, first in choices], ACTIVE.get() or _NO_FACTS, asked
    )


def _moved(layout: Layout, rule: Callable[[Sizes], Outcome[Shape]]) -> Outcome[Layout]:
    """A rule that only moves axes or adds axes of length 1, followed on the layout.

    The shape rule is asked about a shape of distinct sizes, all above 1,
    so where each axis went can be read from its result.
    """
    tags = tuple(range(2, 2 + len(layout.shape)))
    # A layout made by `expand_dims` may have more axes than a caller may write.
    with _allow_wide_shapes((id(tags),)):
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
    return Known(Layout._from_parts(tuple(shape), tuple(strides), layout.offset))


def _contiguous(shape: Sizes, strides: tuple[Stride, ...], order: str) -> Outcome[bool]:
    """NumPy's test, last axis first: empty, or each axis longer than 1 at the running product."""
    if any(_is_zero(d) for d in shape):
        return Known(True)
    holds = True
    broken = False
    reasons: list[str] = []
    likely = True
    step: Stride = 1
    ones: list[Dim] = []
    for d, s in zip(reversed(shape), reversed(strides), strict=True):
        if at_most(d, 1):
            ones.append(d)
            continue
        if _continues(s, step, ones):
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
        return _with_layout_cases(
            Unknown("; ".join(reasons), Known(False)), partial(_layout_contiguous_cases, shape, strides)
        )
    if holds:
        return Known(True)
    if len(shape) <= 8:
        cond = _contiguous_condition(shape, strides)
        if cond == TRUE:
            likely = True
        elif cond == FALSE:
            likely = False
    return _with_layout_cases(
        Unknown("; ".join(reasons), Known(likely)), partial(_layout_contiguous_cases, shape, strides)
    )


def _in_c_order(shape: Sizes, strides: tuple[Stride, ...]) -> bool:
    """Whether `_contiguous` answers `Known(True)`: it stops at the first axis that is not proven to fit."""
    if any(_is_zero(d) for d in shape):
        return True
    step: Stride = 1
    ones: list[Dim] = []
    for d, s in zip(reversed(shape), reversed(strides), strict=True):
        if at_most(d, 1):
            ones.append(d)
            continue
        if not _continues(s, step, ones):
            return False
        step = mul(step, d)
    return True


def _continues(stride: Stride, step: Stride, ones: Sequence[Dim]) -> bool:
    """Whether a stride is proven to be `step` in every array with elements, where each of `ones` is at most 1.

    `step` is the product of the sizes after the axis without `ones`, each of which is 1 where the array has an
    element. The stride may be written with any of them: with `m <= 1`, `c_order((n, m))` has the stride `m`.
    """
    if equal(stride, step):
        return True
    ones = [d for d in ones if not equal(d, 1)]
    if not ones:
        return False
    if equal(stride, mul(step, prod(ones))):
        return True
    try:
        facts = _expand_layout_products(all_of(*(compare(d, "==", 1) for d in ones))).facts_part(ACTIVE.get())
    except Contradiction:
        # They are never all 1: the array has no element at any size.
        return True
    return equal(stride, step, facts)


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
    return Known(Layout._from_parts(target, tuple(newstrides), offset))


# Cases for contiguity, ravel, reshape, index and squeeze (#184).

_MAX_LAYOUT_CASES = 256
"""The most cases of one call, and the most places in the tree of `reshape`.

A place asks Z3 a few questions, each within Z3's own resource limit, so this bounds the solver work too.
"""

_RAN_OUT = "too many layout cases"

_NO_FACTS = Facts()


class _NoLayoutCases(Exception):
    """Raised internally when a layout call's cases cannot be written: a size or a stride is `ANY`."""


def _copy_refusal(message: str = "reshape copies the array") -> Refused:
    return refused("reshape-copies", message)


def _with_layout_cases(answer: Unknown[Any], writer: Callable[[], Split | None]) -> Unknown[Any]:
    """The `Unknown` with its cases, written when they are first read, and narrowed by the facts active now, if any."""
    facts = ACTIVE.get()
    return cast(
        "Unknown[Any]", _cases.later(answer, [writer if facts is None else partial(_narrowed, writer, facts)])
    )


def _narrowed(writer: Callable[[], Split | None], facts: Facts) -> Split | None:
    made = writer()
    if made is None:
        return None
    left = _values_under(made, _points.seeing(facts, (name for case in made.cases for name in case.when.names())))
    return Split((Case(TRUE, left[0].then),) if len(left) == 1 else left)


def _contiguous_condition(shape: Sizes, strides: tuple[Stride, ...]) -> Condition | None:
    """Exact condition under which `(shape, strides)` is C-contiguous, or None if ANY appears."""
    if any(isinstance(d, AnyDim) for d in shape) or any(isinstance(s, AnyDim) for s in strides):
        return None
    empty_cond = any_of(*(compare(d, "==", 0) for d in shape))
    axis_ok: list[Condition] = []
    step: Stride = 1
    for d, s in zip(reversed(shape), reversed(strides), strict=True):
        if isinstance(step, AnyDim):
            return None
        one, eq = compare(d, "==", 1), compare(s, "==", step)
        axis_ok.append(any_of(*sorted((one, eq), key=str)))
        step = mul(step, d)
    return any_of(empty_cond, all_of(*axis_ok))


def _layout_contiguous_cases(shape: Sizes, strides: tuple[Stride, ...]) -> Split | None:
    charge_layout(1)
    cond = _contiguous_condition(shape, strides)
    if cond is None:
        return None
    if cond == TRUE:
        return Split((Case(TRUE, Known(True)),))
    if cond == FALSE:
        return Split((Case(TRUE, Known(False)),))
    return Split((Case(cond, Known(True)), Case(~cond, Known(False))))


def _layout_ravel_cases(layout: Layout, shape_answer: Outcome[Shape]) -> Split | None:
    charge_layout(1)
    if not isinstance(shape_answer, Known):
        return None
    target = cast(Sizes, shape_answer.value)
    if any(isinstance(d, AnyDim) for d in target) or isinstance(layout.offset, AnyDim):
        return None
    cond = _contiguous_condition(layout.shape, layout.strides)
    if cond is None:
        return None
    view = Known(Reshaped(True, _c_order_unchecked(target, layout.offset)))
    copy = _copy_refusal("ravel copies unless the array is C-contiguous")
    if cond == TRUE:
        return Split((Case(TRUE, view),))
    if cond == FALSE:
        return Split((Case(TRUE, copy),))
    return Split((Case(cond, view), Case(~cond, copy)))


def _expand_layout_products(when: Condition) -> Condition:
    """Expand exact monomial-product constraints over non-negative name atoms."""
    parts = when.parts if isinstance(when, AllOf) else (when,)
    extra: list[Condition] = []
    changed = False
    for part in parts:
        if (
            isinstance(part, Compare)
            and isinstance(part.left, PolyForm)
            and isinstance(part.right, int)
            and len(part.left.terms) == 1
        ):
            mono, coeff = part.left.terms[0]
            if coeff >= 1 and len(mono) > 1 and all(isinstance(atom, str) for atom in mono):
                if part.op == "==" and part.right == 1:
                    if coeff > 1:
                        return FALSE
                    for name in dict.fromkeys(mono):
                        assert isinstance(name, str)
                        extra.append(compare(forms.atom(name), "==", 1))
                    changed = True
                    continue
                if (part.op == "!=" and part.right == 0) or (part.op == ">=" and part.right == 1):
                    for name in dict.fromkeys(mono):
                        assert isinstance(name, str)
                        extra.append(compare(forms.atom(name), ">=", 1))
                    changed = True
                    continue
        extra.append(part)
    return all_of(*extra) if changed else when


def _carry_layout_pins(when: Condition) -> tuple[Condition, dict[str, int]]:
    when = _expand_layout_products(when)
    if when == FALSE:
        return FALSE, {}
    pins: dict[str, int] = {}
    rest = when
    while True:
        rest = _expand_layout_products(rest)
        if rest == FALSE:
            return FALSE, {}
        found = rest.pins()
        if not found:
            break
        for name, value in found.items():
            if name in pins and pins[name] != value:
                return FALSE, {}
        pins.update(found)
        rest = rest.substitute(found)
        if rest == FALSE:
            return FALSE, {}
    if not pins:
        return rest, {}
    rebuilt = all_of(rest, *(compare(forms.atom(name), "==", value) for name, value in pins.items()))
    return (FALSE, {}) if rebuilt == FALSE else (rebuilt, pins)


class _Reshaping:
    """The cases of one `reshape` as its tree is written, and what every place of the tree reads.

    Attributes:
        out: The cases written so far.
        budget: How many more places the tree may have.
        under: The facts the cases are read under, with points: a branch they rule out is not written. None writes
            every branch.
        none: No facts, with the points of `under`, which go with the facts of each branch at which these hold.
    """

    __slots__ = ("out", "budget", "under", "none")

    def __init__(self, under: Facts | None, names: Iterable[str]) -> None:
        given = _points.seeing(Facts() if under is None else under, names)
        self.out: list[Case[Any]] = []
        self.budget = _MAX_LAYOUT_CASES
        self.under = None if under is None else given
        self.none = _with_points(Facts(), given._seen)

    def place(self) -> None:
        """Count one more place of the tree."""
        charge_layout(1)
        self.budget -= 1
        if self.budget < 0:
            raise _cases.RanOut(_RAN_OUT)

    def facts(self, when: Condition) -> Facts | None:
        """The facts of a branch, None where it holds at no size: they contradict, or `under` rules it out."""
        try:
            facts = when.facts_part(self.none)
        except Contradiction:
            return None
        # A branch that holds at none of the points is likely ruled out. Asked here it is asked once, and not for each
        # of the cases it would grow to.
        if self.under is not None and not _points.holds_somewhere(self.under, when):
            if _reduce(when, self.under, rlimit=_LAYOUT_RLIMIT) == FALSE:
                return None
        return facts


def _advance_reshape(
    when: Condition, extra: Condition, lay: Layout, target: Sizes, tree: _Reshaping
) -> tuple[Condition, Layout, Sizes, Facts] | None:
    new_when, pins = _carry_layout_pins(all_of(when, extra))
    if new_when == FALSE:
        return None
    facts = tree.facts(new_when)
    if facts is None:
        return None
    if pins:
        try:
            lay = lay._substitute(pins)
            target = tuple(_sub_dim(d, pins) for d in target)
        except ValueError:
            return None
    return new_when, lay, target, facts


def _c_layout(target: Sizes, offset: Stride) -> Layout:
    strides = _c_strides(target)
    if any(isinstance(s, AnyDim) for s in strides):
        raise _NoLayoutCases
    return Layout._from_parts(target, strides, offset)


def _layout_reshape_cases(layout: Layout, shape_answer: Outcome[Shape], under: Facts | None = None) -> Split | None:
    if isinstance(shape_answer, Refused):
        return Split((Case(TRUE, shape_answer),))
    if isinstance(shape_answer, Known):
        shape_cases: list[Case[Any]] = [Case(TRUE, shape_answer)]
    else:
        assert isinstance(shape_answer, Unknown)
        if shape_answer.cases is None:
            if isinstance(shape_answer._cases, str):
                raise _cases.RanOut(shape_answer._cases)
            return None
        bounded = shape_answer.cases._expanded_bounded(_MAX_LAYOUT_CASES)
        if bounded is None:
            raise _cases.RanOut(_RAN_OUT)
        shape_cases = list(bounded)

    found: set[str] = set()
    for size in (*layout.shape, *layout.strides, layout.offset):
        if isinstance(size, PolyForm):
            found.update(forms.names(size))
    for sc in shape_cases:
        found.update(sc.when.names())
        if isinstance(sc.then, Known):
            found.update(names(sc.then.value))
    tree = _Reshaping(under, found)
    try:
        for sc in shape_cases:
            if isinstance(sc.then, (Refused, Unknown)):
                tree.out.append(sc)
                continue
            target = cast(Sizes, sc.then.value)
            stepped = _advance_reshape(TRUE, sc.when, layout, target, tree)
            if stepped is None:
                continue
            when, lay, tgt, facts = stepped
            _reshape_tree(lay, tgt, when, facts, tree)
    except _NoLayoutCases:
        return None
    if not tree.out:
        # Facts that contradict each other in a way not seen when they were stated: the cases are then all kept.
        return None if under is None else _layout_reshape_cases(layout, shape_answer)
    return Split(tuple(tree.out))


def _reshape_tree(
    lay: Layout,
    target: Sizes,
    when: Condition,
    facts: Facts,
    tree: _Reshaping,
    *,
    nonempty: bool = False,
    axis_idx: int = 0,
    kept: tuple[tuple[Dim, Stride], ...] = (),
) -> None:
    tree.place()
    if (
        any(isinstance(d, AnyDim) for d in lay.shape)
        or any(isinstance(s, AnyDim) for s in lay.strides)
        or isinstance(lay.offset, AnyDim)
        or any(isinstance(d, AnyDim) for d in target)
    ):
        raise _NoLayoutCases

    # Place 0: already empty or C-contiguous under branch facts.
    if any(at_most(d, 0, facts) for d in lay.shape) or _given(facts, _in_c_order, lay.shape, lay.strides):
        tree.out.append(Case(when, Known(Reshaped(True, _c_layout(target, lay.offset)))))
        return

    # Place 1: an array that may be empty reshapes into a view.
    if not nonempty:
        may_zero = [d for d in lay.shape if not at_least(d, 1, facts)]
        if may_zero:
            empty_cond = any_of(*(compare(d, "==", 0) for d in may_zero))
            emp = _advance_reshape(when, empty_cond, lay, target, tree)
            if emp is not None:
                w_emp, lay_emp, tgt_emp, _ = emp
                tree.out.append(Case(w_emp, Known(Reshaped(True, _c_layout(tgt_emp, lay_emp.offset)))))
            non_emp = _advance_reshape(when, ~empty_cond, lay, target, tree)
            if non_emp is not None:
                w_non, lay_non, tgt_non, f_non = non_emp
                _reshape_tree(lay_non, tgt_non, w_non, f_non, tree, nonempty=True)
            return

    # Place 2: a size that may be 1 (`_without_ones`). Every axis is now non-empty.
    kept_list = list(kept)
    for i in range(axis_idx, len(lay.shape)):
        d, s = lay.shape[i], lay.strides[i]
        if equal(d, 1, facts):
            continue
        if can_be(d, 1, facts):
            is_one = compare(d, "==", 1)
            b1 = _advance_reshape(when, is_one, lay, target, tree)
            if b1 is not None:
                w1, lay1, tgt1, f1 = b1
                pins1 = w1.pins()
                k1 = (
                    tuple((_sub_dim(kd, pins1), _sub_stride(ks, pins1)) for kd, ks in kept_list)
                    if pins1
                    else tuple(kept_list)
                )
                _reshape_tree(lay1, tgt1, w1, f1, tree, nonempty=True, axis_idx=i + 1, kept=k1)
            b2 = _advance_reshape(when, ~is_one, lay, target, tree)
            if b2 is not None:
                w2, lay2, tgt2, f2 = b2
                pins2 = w2.pins()
                k2_base = [*kept_list, (d, s)]
                k2 = (
                    tuple((_sub_dim(kd, pins2), _sub_stride(ks, pins2)) for kd, ks in k2_base)
                    if pins2
                    else tuple(k2_base)
                )
                _reshape_tree(lay2, tgt2, w2, f2, tree, nonempty=True, axis_idx=i + 1, kept=k2)
            return
        kept_list.append((d, s))

    if not kept_list:
        tree.out.append(Case(when, Known(Reshaped(True, _c_layout(target, lay.offset)))))
        return

    olddims = [d for d, _ in kept_list]
    oldstrides = [s for _, s in kept_list]
    newdims = list(target)
    newstrides: list[Stride] = [0] * len(newdims)
    _split_tree(
        olddims, oldstrides, newdims, newstrides,
        0, 1, 0, 1, newdims[0] if newdims else 1, olddims[0],
        lay.offset, when, facts, tree,
    )


def _sub_split_state(
    olddims: list[Dim],
    oldstrides: list[Stride],
    newdims: list[Dim],
    newstrides: list[Stride],
    np_: Dim,
    op: Dim,
    offset: Stride,
    pins: dict[str, int],
) -> tuple[list[Dim], list[Stride], list[Dim], list[Stride], Dim, Dim, Stride] | None:
    if not pins:
        return olddims, oldstrides, newdims, newstrides, np_, op, offset
    try:
        od = [_sub_dim(d, pins) for d in olddims]
        nd = [_sub_dim(d, pins) for d in newdims]
        np2 = _sub_dim(np_, pins)
        op2 = _sub_dim(op, pins)
    except ValueError:
        return None
    os_ = [_sub_stride(s, pins) for s in oldstrides]
    ns = [_sub_stride(s, pins) for s in newstrides]
    off = _sub_stride(offset, pins)
    return od, os_, nd, ns, np2, op2, off


def _hardness(pair: tuple[Dim, Dim]) -> tuple[bool, bool, int]:
    """How hard two products are to compare: a product that is `ANY`, a division, then the degree of the difference."""
    diff = sub(*pair)
    if not isinstance(diff, PolyForm):
        return isinstance(diff, AnyDim), False, 0
    return False, forms.has_floor(diff), max(len(mono) for mono, _ in diff.terms)


def _split_tree(
    olddims: list[Dim],
    oldstrides: list[Stride],
    newdims: list[Dim],
    newstrides: list[Stride],
    oi: int,
    oj: int,
    ni: int,
    nj: int,
    np_: Dim,
    op: Dim,
    offset: Stride,
    when: Condition,
    facts: Facts,
    tree: _Reshaping,
) -> None:
    tree.place()
    if ni >= len(newdims) or oi >= len(olddims):
        made = Layout._from_parts(tuple(newdims), tuple(newstrides), offset)
        tree.out.append(Case(when, Known(Reshaped(True, made))))
        return
    # The sizes from `ni` and from `oi` on have equal products, so the group's new product is the smaller one
    # just where the product of the new sizes after it is the larger one.
    new, old = min((np_, op), (prod(olddims[oj:]), prod(newdims[nj:])), key=_hardness)
    if isinstance(new, AnyDim) or isinstance(old, AnyDim):
        raise _NoLayoutCases
    known_order = _given(facts, _compare, new, old)
    c_eq = TRUE if known_order == 0 else compare(new, "==", old)
    v_eq: bool | None = True if known_order == 0 else False if known_order is not None else c_eq.under(facts)

    # Branch 1: np_ == op -> check C-order strides inside group [oi, oj) and advance.
    if v_eq is not False:
        w_eq, pins_eq = _carry_layout_pins(all_of(when, c_eq))
        if w_eq != FALSE:
            f_eq = tree.facts(w_eq)
            if f_eq is not None:
                subbed = _sub_split_state(olddims, oldstrides, newdims, newstrides, np_, op, offset, pins_eq)
                if subbed is not None:
                    od, os_, nd, ns, _, _, off = subbed
                    _check_group_strides(od, os_, nd, list(ns), oi, oj, ni, nj, oi, off, w_eq, f_eq, tree)

    if v_eq is True:
        return

    # Branch 2: np_ < op -> grow new side.
    if nj < len(newdims) and known_order != 1:
        c_lt = TRUE if known_order == -1 else compare(new, "<=", add(old, -1))
        if known_order == -1 or c_lt.under(facts) is not False:
            w_lt, pins_lt = _carry_layout_pins(all_of(when, c_lt))
            if w_lt != FALSE:
                f_lt = tree.facts(w_lt)
                if f_lt is not None:
                    subbed = _sub_split_state(olddims, oldstrides, newdims, newstrides, np_, op, offset, pins_lt)
                    if subbed is not None:
                        od, os_, nd, ns, np2, op2, off = subbed
                        _split_tree(
                            od, os_, nd, ns, oi, oj, ni, nj + 1, mul(np2, nd[nj]), op2, off, w_lt, f_lt, tree
                        )

    # Branch 3: np_ > op -> grow old side.
    if oj < len(olddims) and known_order != -1:
        c_gt = TRUE if known_order == 1 else compare(new, ">=", add(old, 1))
        if known_order == 1 or c_gt.under(facts) is not False:
            w_gt, pins_gt = _carry_layout_pins(all_of(when, c_gt))
            if w_gt != FALSE:
                f_gt = tree.facts(w_gt)
                if f_gt is not None:
                    subbed = _sub_split_state(olddims, oldstrides, newdims, newstrides, np_, op, offset, pins_gt)
                    if subbed is not None:
                        od, os_, nd, ns, np2, op2, off = subbed
                        _split_tree(
                            od, os_, nd, ns, oi, oj + 1, ni, nj, np2, mul(op2, od[oj]), off, w_gt, f_gt, tree
                        )


def _check_group_strides(
    olddims: list[Dim],
    oldstrides: list[Stride],
    newdims: list[Dim],
    newstrides: list[Stride],
    oi: int,
    oj: int,
    ni: int,
    nj: int,
    ok: int,
    offset: Stride,
    when: Condition,
    facts: Facts,
    tree: _Reshaping,
) -> None:
    """Place 4: check that old axes `[oi, oj)` lie in C order, branching if a stride check is undecided."""
    while ok < oj - 1:
        wanted = mul(olddims[ok + 1], oldstrides[ok + 1])
        if isinstance(oldstrides[ok], AnyDim) or isinstance(wanted, AnyDim):
            raise _NoLayoutCases
        s_eq = compare(oldstrides[ok], "==", wanted)
        verdict = s_eq.under(facts)
        if verdict is True:
            ok += 1
            continue
        if verdict is False:
            tree.out.append(Case(when, _copy_refusal()))
            return
        # Split on stride equality.
        w_copy = all_of(when, ~s_eq)
        if w_copy != FALSE:
            tree.out.append(Case(w_copy, _copy_refusal()))
        w_view, pins = _carry_layout_pins(all_of(when, s_eq))
        if w_view == FALSE:
            return
        held = tree.facts(w_view)
        if held is None:
            return
        facts = held
        subbed = _sub_split_state(olddims, oldstrides, newdims, newstrides, 1, 1, offset, pins)
        if subbed is None:
            return
        olddims, oldstrides, newdims, newstrides, _, _, offset = subbed
        when = w_view
        ok += 1

    ns = list(newstrides)
    ns[nj - 1] = oldstrides[oj - 1]
    for nk in range(nj - 1, ni, -1):
        ns[nk - 1] = mul(ns[nk], newdims[nk])
    next_ni, next_oi = nj, oj
    next_np: Dim = newdims[next_ni] if next_ni < len(newdims) else 1
    next_op: Dim = olddims[next_oi] if next_oi < len(olddims) else 1
    _split_tree(
        olddims, oldstrides, newdims, ns,
        next_oi, next_oi + 1, next_ni, next_ni + 1, next_np, next_op,
        offset, when, facts, tree,
    )


def _first_cases(size: Dim, item: slice, step: Dim) -> list[tuple[Condition, Stride]] | None:
    """Cases for where along an axis the first element of a slice lies."""
    start = _slices.part(item.start)
    if isinstance(start, AnyDim) or isinstance(size, AnyDim) or isinstance(step, AnyDim):
        return None
    if not isinstance(step, int) and not at_least(step, 1):
        return None
    if not isinstance(step, int) or step > 0:
        if start is None:
            return [(TRUE, 0)]
        if never_negative(start):
            return [(TRUE, start)]
        moved = add(size, start)
        if never_positive(add(start, 1)):
            if never_negative(moved):
                return [(TRUE, moved)]
            if never_positive(moved):
                return [(TRUE, 0)]
            cond = compare(moved, ">=", 0)
            return [(cond, moved), (~cond, 0)]
        nonneg = compare(start, ">=", 0)
        in_range = compare(moved, ">=", 0)
        return [
            (nonneg, start),
            (all_of(~nonneg, in_range), moved),
            (all_of(~nonneg, ~in_range), 0),
        ]
    # Negative step.
    if start is None:
        return [(TRUE, add(size, -1))]
    if never_positive(add(start, 1)):
        return [(TRUE, add(size, start))]
    limit = sub(size, add(start, 1))
    if never_negative(start):
        if never_negative(limit):
            return [(TRUE, start)]
        if never_positive(limit):
            return [(TRUE, add(size, -1))]
        cond = compare(limit, ">=", 0)
        return [(cond, start), (~cond, add(size, -1))]
    neg_start = compare(start, "<=", -1)
    in_range = compare(limit, ">=", 0)
    return [
        (neg_start, add(size, start)),
        (all_of(~neg_start, in_range), start),
        (all_of(~neg_start, ~in_range), add(size, -1)),
    ]


def _layout_index_cases(layout: Layout, key: Any, shape_answer: Outcome[Shape]) -> Split | None:
    if isinstance(shape_answer, Refused):
        return Split((Case(TRUE, shape_answer),))
    if isinstance(shape_answer, Known):
        shape_cases: list[Case[Any]] = [Case(TRUE, shape_answer)]
    else:
        assert isinstance(shape_answer, Unknown)
        if shape_answer.cases is None:
            if isinstance(shape_answer._cases, str):
                raise _cases.RanOut(shape_answer._cases)
            return None
        bounded = shape_answer.cases._expanded_bounded(_MAX_LAYOUT_CASES)
        if bounded is None:
            raise _cases.RanOut(_RAN_OUT)
        shape_cases = list(bounded)

    items = list(key) if isinstance(key, tuple) else [key]
    walk = _slices.placed(items, len(layout.shape))
    assert walk is not None

    strides: list[Stride] = []
    base_offset: Stride = layout.offset
    slice_choices: list[tuple[Stride, list[tuple[Condition, Stride]]]] = []
    for item, axis, count in walk:
        if item is None:
            strides.append(0)
        elif item is Ellipsis:
            strides.extend(layout.strides[axis:axis + count])
        elif isinstance(item, slice):
            size, stride = layout.shape[axis], layout.strides[axis]
            step = _slices.part(item.step)
            step = 1 if step is None else step
            choices = _first_cases(size, item, step)
            if choices is None:
                return None
            strides.append(mul(stride, step))
            slice_choices.append((stride, choices))
        else:
            position = int(item)
            size, stride = layout.shape[axis], layout.strides[axis]
            where: Stride = position if position >= 0 else add(size, position)
            base_offset = add(base_offset, mul(where, stride))

    # Check combinatorial count before expanding.
    choice_count = 1
    for _, opts in slice_choices:
        choice_count *= len(opts)
    total_choices = choice_count * len(shape_cases)
    if total_choices > _MAX_LAYOUT_CASES:
        raise _cases.RanOut(_RAN_OUT)
    charge_layout(total_choices)

    out: list[Case[Any]] = []
    for sc in shape_cases:
        if isinstance(sc.then, (Refused, Unknown)):
            out.append(sc)
            continue
        shape = cast(Sizes, sc.then.value)
        for combo in itertools.product(*(opts for _, opts in slice_choices)):
            when, pins = _carry_layout_pins(all_of(sc.when, *(c for c, _ in combo)))
            if when == FALSE:
                continue
            try:
                when.facts_part()
            except Contradiction:
                continue
            off = base_offset
            for (stride, _), (_, first) in zip(slice_choices, combo, strict=True):
                off = add(off, mul(first, stride))
            lay = Layout._from_parts(shape, tuple(strides), off)
            if pins:
                try:
                    lay = lay._substitute(pins)
                except ValueError:
                    continue
            out.append(Case(when, Known(lay)))
    return Split(tuple(out)) if out else None


def _layout_squeeze_cases(
    layout: Layout, axis: _AxisInt | Sequence[_AxisInt] | None, shape_answer: Outcome[Shape], ignore_other: bool
) -> Split | None:
    if isinstance(shape_answer, Refused):
        return Split((Case(TRUE, shape_answer),))
    if isinstance(shape_answer, Known):
        return None
    assert isinstance(shape_answer, Unknown)
    if shape_answer.cases is None:
        if isinstance(shape_answer._cases, str):
            raise _cases.RanOut(shape_answer._cases)
        return None
    rank = len(layout.shape)
    if axis is None:
        targets = set(range(rank))
    else:
        found = _axes._normalize_axes(axis, rank) if rank else ()
        if isinstance(found, Refused):
            return Split((Case(TRUE, found),))
        targets = set(found)

    # Check if any targeted size is ANY.
    if any(isinstance(layout.shape[i], AnyDim) for i in targets):
        return None

    refusal_by_axis: dict[int, Refused] = {}
    if axis is not None and not ignore_other:
        for split in shape_answer.cases.splits:
            for case in split.cases:
                if isinstance(case.then, Refused):
                    ref_axis = case.then.refusal.axis
                    if ref_axis is None:
                        refusal_by_axis.setdefault(-1, case.then)
                    else:
                        norm_axis = ref_axis % rank if rank else ref_axis
                        refusal_by_axis.setdefault(norm_axis, case.then)

    axis_choices: list[list[tuple[Condition, tuple[tuple[Dim, Stride], ...] | Refused]]] = []
    for i, (d, s) in enumerate(zip(layout.shape, layout.strides, strict=True)):
        if i not in targets:
            axis_choices.append([(TRUE, ((d, s),))])
            continue
        if equal(d, 1):
            axis_choices.append([(TRUE, ())])
        elif not can_be(d, 1):
            if axis is None or ignore_other:
                axis_choices.append([(TRUE, ((d, s),))])
            else:
                ref = refusal_by_axis.get(i, refusal_by_axis.get(-1))
                if ref is None:
                    return None
                axis_choices.append([(TRUE, ref)])
        else:
            is_one = compare(d, "==", 1)
            if axis is None or ignore_other:
                axis_choices.append([(is_one, ()), (~is_one, ((d, s),))])
            else:
                ref = refusal_by_axis.get(i, refusal_by_axis.get(-1))
                if ref is None:
                    return None
                axis_choices.append([(is_one, ()), (~is_one, ref)])

    count = 1
    for opts in axis_choices:
        count *= len(opts)
    if count > _MAX_LAYOUT_CASES:
        raise _cases.RanOut(_RAN_OUT)
    charge_layout(count)

    out: list[Case[Any]] = []
    for combo in itertools.product(*axis_choices):
        when, pins = _carry_layout_pins(all_of(*(c for c, _ in combo)))
        if when == FALSE:
            continue
        try:
            when.facts_part()
        except Contradiction:
            continue
        ref = next((val for _, val in combo if isinstance(val, Refused)), None)
        if ref is not None:
            out.append(Case(when, ref))
            continue
        kept_shape: list[Dim] = []
        kept_strides: list[Stride] = []
        for _, val in combo:
            assert not isinstance(val, Refused)
            for d, s in val:
                kept_shape.append(d)
                kept_strides.append(s)
        lay = Layout._from_parts(tuple(kept_shape), tuple(kept_strides), layout.offset)
        if pins:
            try:
                lay = lay._substitute(pins)
            except ValueError:
                continue
        out.append(Case(when, Known(lay)))
    return Split(tuple(out)) if out else None


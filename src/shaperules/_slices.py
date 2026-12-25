"""Slices and the walk of a key: which axes each item takes, and of one slice its parts, step and length.

`placed` walks a key over the axes, for `indexing` and `layout` alike.
Of one slice over one axis: its parts, its step's sign, where each end
falls and how many elements it selects; `indexing` asks this module about
each slice, and `layout` where a slice starts. Python clamps a bound to
the axis as `slice.indices` does: a positive step clamps a start or a stop
to `[0, size]`, a negative one to `[-1, size - 1]`. `bound_at` is that
clamp over a size that is a formula, `_clamped` its cases, `_end` its
integer form.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from . import forms
from ._cases import split
from ._context import ACTIVE
from ._read import is_scalar_int
from .cases import TRUE, Case, Condition, Split, all_of, compare
from .dims import (
    ANY,
    AnyDim,
    Dim,
    Sizes,
    add,
    at_least,
    bounds,
    floordiv,
    fmt,
    never_negative,
    never_positive,
    normalize,
    sub,
)
from .forms import PolyForm
from .outcome import Known, Outcome, Refused, Unknown


def one_axis(item: object) -> int:
    """How many axes of the array one basic item of a key takes: an integer or a slice one, `None` and `...` none."""
    return int(item is not None and item is not Ellipsis)


def placed(
    items: Sequence[Any], rank: int, takes: Callable[[Any], int] = one_axis
) -> list[tuple[Any, int, int]] | None:
    """Each item of a key with one `...` at most, the first axis it takes, and how many it takes.

    `...` stands for the axes the other items leave, and is put at the end
    of a key that has none. `takes` says how many axes an item other than
    `...` takes. None where the items take more axes than `rank`.
    """
    taken = sum(takes(item) for item in items if item is not Ellipsis)
    if taken > rank:
        return None
    walk: list[tuple[Any, int, int]] = []
    axis = 0
    for item in [*items, Ellipsis] if all(item is not Ellipsis for item in items) else items:
        count = rank - taken if item is Ellipsis else takes(item)
        walk.append((item, axis, count))
        axis += count
    return walk


def part(value: object) -> Dim | None:
    """A start, stop or step: an integer of either sign, a size such as `k` or `n - 1`, or None."""
    if value is None:
        return None
    if isinstance(value, (PolyForm, AnyDim)):
        return normalize(value)
    if is_scalar_int(value):
        return int(cast(Any, value))
    raise TypeError(f"slice indices must be integers, sizes or None, not {type(value).__name__}")


def step_sign(step: Dim | None) -> int | None:
    """The sign of a step as `part` reads it: 1, -1 or 0, or None where it is not proven.

    No step is a step of 1. A step that is a size has a sign where it is
    proven at least 1 or at most -1; one that may be 0, or of either sign,
    has none.
    """
    if step is None:
        return 1
    if isinstance(step, int):
        return (step > 0) - (step < 0)
    if isinstance(step, AnyDim):
        return None
    if at_least(step, 1):
        return 1
    if never_positive(add(step, 1)):
        return -1
    return None


def slice_count(size: int, item: slice) -> int:
    """How many elements `item` selects from an axis of `size`: `len(range(*item.indices(size)))`.

    Worked out in Python's integers, since `len` of a range raises
    `OverflowError` past `sys.maxsize`, a size the rules answer for.
    """
    start, stop, step = item.indices(size)
    if step > 0:
        return (stop - start + step - 1) // step if stop > start else 0
    return (start - stop - step - 1) // -step if start > stop else 0


def on_a_long_axis(value: Dim, size: Dim) -> int:
    """The value of a formula where the axis is long: its size's names far larger than the other names."""
    if not isinstance(value, PolyForm):
        return value if isinstance(value, int) else 1
    facts = ACTIVE.get()
    if facts is not None:
        simplified = facts.simplify(value)
        if not isinstance(simplified, PolyForm):
            return simplified if isinstance(simplified, int) else 1
        value = simplified
    axis = set(forms.names(size))
    values: dict[str, int] = {}
    for name in forms.names(value):
        wanted = 1 << 20 if name in axis else 1 << 10
        if facts is not None:
            low = facts._low.get(name, 0)
            high = facts._high.get(name)
            wanted = max(wanted, low)
            if high is not None:
                wanted = min(wanted, high)
        values[name] = wanted
    return forms.evaluate(value, values)


def bound_at(size: Dim, bound: Dim | None, forward: bool, default: Dim) -> tuple[Dim, bool]:
    """Where a start or a stop falls on an axis of `size`, and whether that formula holds at every size.

    A positive step clamps the bound to `[0, size]`, a negative one to
    `[-1, size - 1]`: `min(bound, last)` from 0 up and `max(size + bound,
    first)` below. `default` is where a bound of None falls. A bound that
    is a formula of either sign, such as `n - 1` or `-k`, is read with the
    sign it has on a long axis, and is not certain; so is one whose clamp
    depends on the size.
    """
    if bound is None:
        return default, True
    lower: Dim = 0 if forward else -1
    upper = size if forward else add(size, -1)
    if never_negative(bound):
        room = sub(upper, bound)
        if never_negative(room):
            return bound, True
        if never_positive(room):
            return upper, True
        # Past the end of the axis where the bound's names are large beside it, as `m` is for an axis of 3.
        return (upper if on_a_long_axis(room, size) < 0 else bound), False
    moved = add(size, bound)
    below = sub(moved, lower)
    if never_positive(bound) and never_positive(below):
        # At the first place, or before the start of the axis, as `-2*n` is for `n`: clamped there either way.
        return lower, True
    either = not never_positive(add(bound, 1))
    if either and on_a_long_axis(bound, size) >= 0:
        # Of either sign, and not negative on a long axis, `k - 1`: read as it is there, clamped to the axis.
        return (upper if on_a_long_axis(sub(upper, bound), size) < 0 else bound), False
    # Negative, or of either sign and negative on a long axis, `-k` or `1 - k`: counted from the end.
    if never_negative(below):
        return moved, not either
    if never_positive(below):
        return lower, not either
    # Before the start of a long axis, as `-n` of `n - 1` is, the bound is clamped to the first place.
    return (lower if on_a_long_axis(below, size) < 0 else moved), False


def length(size: Dim, item: slice) -> Outcome[Dim]:
    """How many elements a slice selects from an axis: `indexing.slice_length` with its arguments read."""
    start, stop, step = (part(item.start), part(item.stop), part(item.step))
    if step == 0:
        raise ValueError("slice step cannot be zero")
    if step is not None and not isinstance(step, int):
        # `ceil(n / k)` has no formula here, and a step of 0 raises.
        return Unknown(f"a slice whose step is the size {fmt(step)} has no formula", Known(ANY))
    stride = 1 if step is None else step
    if not isinstance(size, AnyDim) and bounds(size) == (0, 0):
        # An empty axis, as the facts may hold a name to be: no slice selects anything.
        return Known(0)
    if isinstance(start, AnyDim) or isinstance(stop, AnyDim):
        return Unknown("a bound of the slice is not known", Known(ANY))
    if isinstance(size, int) and isinstance(start, (int, type(None))) and isinstance(stop, (int, type(None))):
        return Known(slice_count(size, slice(start, stop, stride)))
    if isinstance(size, AnyDim):
        if start is None and stop is None and abs(stride) == 1:
            return Known(ANY)
        return Unknown("the size of the axis sliced is not known", Known(ANY))
    if isinstance(start, (int, type(None))) and isinstance(stop, (int, type(None))):
        return _integer_bounds(size, start, stop, stride)
    if _crossed(start, stop, stride):
        return Known(0)
    # Where each end falls, as a formula over the size, when one formula
    # holds for every assignment; `sure` records whether it does.
    forward = stride > 0
    first, first_sure = bound_at(size, start, forward, 0 if forward else add(size, -1))
    last, last_sure = bound_at(size, stop, forward, size if forward else -1)
    if first_sure and first == (size if forward else -1):
        # The start is past the axis at every size, as `a` of at least 1 is for an axis of 1.
        return Known(0)
    span = sub(last, first) if forward else sub(first, last)
    if isinstance(span, AnyDim):
        return Unknown(f"the slice of an axis of size {fmt(size)} has no formula", Known(ANY))
    k = abs(stride)
    count: Dim = (_ceil_div(span, k) if span > 0 else 0) if isinstance(span, int) else _ceil_div(span, k)
    if first_sure and last_sure:
        if isinstance(span, int) or never_negative(span) or span == size:
            # A span of the whole axis is never negative, as `(n - m)[-n:]` is.
            return Known(count)
        if never_positive(span):
            return Known(0)
    crossed = never_positive(span) or on_a_long_axis(span, size) <= 0
    if crossed or isinstance(count, int):
        # One length at every size is likely here, as for a start past the end: the cases say whether.
        one = _sized_split(size, start, stop, stride)
        if isinstance(one, Known):
            return Known(one.value[0])
    if crossed:
        # The ends cross on a long axis: no element is selected.
        count = 0
    return Unknown(
        f"the slice selects {fmt(count)} elements only when the axis, of size {fmt(size)}, is long enough",
        Known(count),
    )


def length_split(size: Dim, item: slice) -> Split | Known[Sizes] | Refused | None:
    """The cases of a slice of an axis whose size is a formula.

    Python clamps each end of a slice to the axis, and which way it clamps
    changes at a few sizes set by the bounds. Between two of those sizes,
    each end is a constant or the size plus a constant, so the length is a
    constant or one formula in the size. Each stretch of sizes is a case:
    `a[:5]` is 5 where the axis has at least 5 elements, and the size of
    the axis where it has at most 4.
    """
    start, stop, step = (part(item.start), part(item.stop), part(item.step))
    if isinstance(size, AnyDim) or any(isinstance(one, AnyDim) for one in (start, stop, step)):
        return None
    if not isinstance(step, (int, type(None))):
        return None
    stride = 1 if step is None else step
    if not isinstance(start, (int, type(None))) or not isinstance(stop, (int, type(None))):
        return _sized_split(size, start, stop, stride)
    if isinstance(size, int):
        return Known((slice_count(size, slice(start, stop, stride)),))
    found = _stretch_lengths(size, start, stop, stride)
    cases: list[Case[Sizes]] = []
    for low, high, count in reversed(found):
        when = compare(size, ">=", low)
        if high is not None:
            when = all_of(when, compare(size, "<=", high))
        cases.append(Case(when, Known((count,))))
    return split(cases)


Stretch = tuple[int, int | None, Dim, tuple[int, int] | None]
"""Sizes from `low` to `high` (None: no end), the slice's length there, and its rate `(a, b)`, where the
length is `ceil((a*size + b) / k)`, or None where it is a constant."""


def _stretch_lengths(
    size: Dim, start: int | None, stop: int | None, stride: int, least: int = 0, most: int | None = None
) -> list[tuple[int, int | None, Dim]]:
    """The length of a slice with integer bounds on each stretch of sizes, as `(low, high, length)`.

    The stretches run from size `least` up to `most`, or with no end, and
    two next to each other never have the same length.
    """
    marks = {least}
    for bound in (start, stop):
        if bound is not None:
            marks.update(v for v in (bound, bound + 1, -bound, -bound - 1) if v >= least)
    # Where the span crosses the point below which the length is 0.
    k = abs(stride)
    for low, _ in _stretches(marks):
        alpha, beta = _span(low, start, stop, stride)
        if alpha == 1:
            marks.add(max(least, 1 - k - beta))
        elif alpha == -1:
            marks.add(max(least, beta + k))
    found: list[Stretch] = []
    for low, high in _stretches(marks):
        if most is not None:
            if low > most:
                break
            high = most if high is None else min(high, most)
        alpha, beta = _span(low, start, stop, stride)
        entry: Stretch
        if alpha == 0 or alpha * low + beta <= -k:
            entry = (low, high, max(0, -(-(alpha * low + beta) // k)), None)
        elif alpha == 1:
            entry = (low, high, floordiv(add(size, beta + k - 1), k), (alpha, beta))
        else:
            entry = (low, high, floordiv(sub(beta + k - 1, size), k), (alpha, beta))
        if found and found[-1][2] == entry[2]:
            found[-1] = (found[-1][0], high, entry[2], entry[3])
        else:
            found.append(entry)
    joined: list[Stretch] = []
    for entry in found:
        while joined:
            both = _joined(joined[-1], entry, k)
            if both is None:
                break
            joined.pop()
            entry = both
        joined.append(entry)
    out: list[tuple[int, int | None, Dim]] = []
    for entry in joined:
        # A formula that is one integer on all of its stretch is that integer, as `(n - 1)//2 - n + 1` is 0 for
        # `n` of 1 or 2: where the facts bound the size, the formula need not hold beyond them.
        constant = _constant(entry, k)
        count = entry[2] if constant is None else constant
        if out and out[-1][2] == count:
            out[-1] = (out[-1][0], entry[1], count)
        else:
            out.append((entry[0], entry[1], count))
    return out


def _joined(before: Stretch, after: Stretch, k: int) -> Stretch | None:
    """Two stretches next to each other as one, where one length holds on both, or None.

    A formula that is one integer on its stretch, as `2 - n` is 0 where
    `n` is 2, is that integer. A formula that also gives the integer of
    the stretch beside it, as `n // 2` gives 0 at size 0, holds on both.
    """
    one, other = _constant(before, k), _constant(after, k)
    if one is not None and one == other:
        return (before[0], after[1], one, None)
    for value, ends, formula in ((one, before, after), (other, after, before)):
        rate = formula[3]
        if value is not None and rate is not None and ends[1] is not None:
            if all(-(-(rate[0] * v + rate[1]) // k) == value for v in (ends[0], ends[1])):
                return (before[0], after[1], formula[2], rate)
    return None


def _constant(stretch: Stretch, k: int) -> int | None:
    """The length on a stretch where it is one integer: a constant, or a rate equal at both ends of the stretch.

    A rate never falls or never rises, so equal at both ends it is equal on all of it.
    """
    low, high, count, rate = stretch
    if rate is None:
        return cast(int, count)
    if high is None:
        return None
    first, last = (-(-(rate[0] * v + rate[1]) // k) for v in (low, high))
    return first if first == last else None


def _integer_bounds(size: Dim, start: int | None, stop: int | None, stride: int) -> Outcome[Dim]:
    """A slice with integer bounds of an axis whose size is a formula, by its stretches of sizes.

    Only the sizes the axis can take, by its bounds, are read. One length
    on all of them is the answer. Otherwise the likely reading is the
    length on a long axis, the last stretch, which is never negative.
    """
    low, high = bounds(size)
    least = 0 if low is None else max(0, low)
    found = _stretch_lengths(size, start, stop, stride, least, None if high is None or high < least else high)
    if len(found) == 1:
        return Known(found[0][2])
    likely = found[-1][2]
    if stride < 0 and (start is not None or stop is not None):
        reason = f"a backward slice with bounds over an axis of size {fmt(size)} has no one formula"
    else:
        reason = f"the slice selects {fmt(likely)} elements only when the axis, of size {fmt(size)}, is long enough"
    return Unknown(reason, Known(likely))


def _sized_split(size: Dim, start: Dim | None, stop: Dim | None, stride: int) -> Split | Known[Sizes] | Refused | None:
    """The cases of a slice with a bound that is a size: each end clamped one way or the other.

    An end that is never negative is the bound where it is at most the
    last place, and the last place beyond. One never above -1 counts from
    the end. One of either sign has both. Each pair of ends gives the
    length, or 0 where they cross.
    """
    forward = stride > 0
    starts = _clamped(size, start, forward, 0 if forward else add(size, -1))
    stops = _clamped(size, stop, forward, size if forward else -1)
    if starts is None or stops is None:
        return None
    k = abs(stride)
    cases: list[Case[Sizes]] = []
    for when_start, first in starts:
        for when_stop, last in stops:
            when = all_of(when_start, when_stop)
            span = sub(last, first) if forward else sub(first, last)
            count = _ceil_div(span, k)
            if isinstance(span, AnyDim) or isinstance(count, AnyDim):
                # Past `forms.MAX_TERMS` terms, which a condition cannot mention: no cases.
                return None
            if never_negative(span):
                cases.append(Case(when, Known((count,))))
            elif never_positive(span):
                cases.append(Case(when, Known((0,))))
            else:
                cases.append(Case(all_of(when, compare(span, ">=", 1)), Known((count,))))
                cases.append(Case(all_of(when, compare(span, "<=", 0)), Known((0,))))
    return split(cases)


def _clamped(size: Dim, bound: Dim | None, forward: bool, default: Dim) -> list[tuple[Condition, Dim]] | None:
    """Where one end of a slice falls, by cases: `bound_at` with a case for each way it clamps.

    From 0 up the bound is `min(bound, last)`, below it `max(size + bound,
    first)`, where a positive step's places run from 0 to `size` and a
    negative one's from -1 to `size - 1`. None where a formula has more
    than `forms.MAX_TERMS` terms, and so is `ANY`, which a condition
    cannot mention.
    """
    if bound is None:
        return [(TRUE, default)]
    lower: Dim = 0 if forward else -1
    upper = size if forward else add(size, -1)
    moved, past = add(size, bound), add(upper, 1)
    if isinstance(moved, AnyDim) or isinstance(past, AnyDim) or isinstance(upper, AnyDim):
        return None
    ahead: list[tuple[Condition, Dim]] = [(compare(bound, "<=", upper), bound), (compare(bound, ">=", past), upper)]
    behind: list[tuple[Condition, Dim]] = [
        (compare(moved, ">=", lower), moved),
        (compare(moved, "<=", add(lower, -1)), lower),
    ]
    if never_negative(bound):
        return ahead
    if never_positive(add(bound, 1)):
        return behind
    return [
        (all_of(compare(bound, ">=", 0), ahead[0][0]), bound),
        ahead[1],
        (all_of(compare(bound, "<=", -1), behind[0][0]), moved),
        behind[1],
    ]


def _stretches(marks: set[int]) -> list[tuple[int, int | None]]:
    """The stretches of sizes between the marks: `[(0, 2), (3, 4), (5, None)]` for marks 0, 3 and 5."""
    ordered = sorted(marks)
    return [(low, ordered[i + 1] - 1 if i + 1 < len(ordered) else None) for i, low in enumerate(ordered)]


def _span(size: int, start: int | None, stop: int | None, stride: int) -> tuple[int, int]:
    """The distance a slice covers at an axis of this size, as `(a, b)` for `a*size + b`.

    It is the stop less the start for a positive step and the start less
    the stop for a negative one, each end clamped as `slice.indices` does.
    The pair holds for every size between the same two marks.
    """
    first = _end(size, start, stride, is_start=True)
    last = _end(size, stop, stride, is_start=False)
    if stride < 0:
        first, last = last, first
    return last[0] - first[0], last[1] - first[1]


def _end(size: int, bound: int | None, stride: int, is_start: bool) -> tuple[int, int]:
    """Where a start or a stop falls, as `(a, b)` for `a*size + b`: CPython's `PySlice_AdjustIndices`.

    The integer form of `bound_at`, at every size between the same two marks.
    """
    forward = stride > 0
    lower, upper = ((0, 0), (1, 0)) if forward else ((0, -1), (1, -1))
    if bound is None:
        return lower if is_start == forward else upper
    if bound < 0:
        return lower if size + bound < lower[1] else (1, bound)
    return upper if bound > size + upper[1] else (0, bound)


def _crossed(start: Dim | None, stop: Dim | None, stride: int) -> bool:
    """Whether a slice selects nothing at every size: two bounds of one sign, the stop not past the start.

    Python clamps a bound of either sign to the axis without changing the
    order of two bounds of the same sign.
    """
    if start is None or stop is None:
        return False
    if not never_positive(sub(stop, start) if stride > 0 else sub(start, stop)):
        return False
    if never_negative(start) and never_negative(stop):
        return True
    return never_positive(add(start, 1)) and never_positive(add(stop, 1))


def _ceil_div(value: Dim, stride: int) -> Dim:
    if stride == 1:
        return value
    return floordiv(add(value, stride - 1), stride)

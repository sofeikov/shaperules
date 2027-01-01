"""Sketches of one step: its arguments with holes, which the forward rules fill.

`_step_edits` asks what later steps want of a result and solves each rule by
hand for it. Here nothing is asked backward. The suspect argument is written
with a fresh name for each size in it, the chain is walked forward from that
step as `sr.requires` walks it, and each path that reaches the end holds under
equations over the fresh names. A solution of them is a candidate.

What can be written in an argument depends on what the argument is, never on
the rule: `SORTS` gives the sort of each parameter name. Sizes, repetitions and
pad widths are numbers, so they get holes. Axes, orders of axes, flags and keys
are finite, so they are listed and run forward.

Nothing here is a proof. The search walks a sketch with every name of the
user's at 2 or more, which leaves out the paths that hold only where a size is
0 or 1, and it proves each candidate under the user's own facts.
"""
from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

from . import forms
from ._read import as_integer
from ._step_edits import _first_operand_shape, _is_minus_one, _shape_at
from .cases import AllOf, AnyOf, Compare, Condition
from .chains import Step, _bind_step, _replace_fields
from .dims import AnyDim, Run, Shape, _difference, as_shape, equal, exact_div, never_negative, normalize, run_at
from .facts import Facts
from .forms import PolyForm, atom
from .functions import _pad_pairs
from .outcome import Refused
from .reshaping import _one_size

SORTS: dict[str, str] = {
    "keepdims": "flag", "axis": "axes", "axes": "order", "source": "axis", "destination": "axis", "axis1": "axis",
    "axis2": "axis", "newshape": "sizes", "target": "sizes", "key": "key", "new_shape": "sizes", "reps": "times",
    "repeats": "count", "pad_width": "widths", "n": "small", "kth": "small",
}
"""What each parameter of a rule may hold, in the order in which an edit of several names them."""

NUMBERS = frozenset({"sizes", "times", "count", "widths"})
"""The sorts that are written with sizes, and get holes."""

SLACK = 1
"""How many entries more than the nearest solution of a sketch another one may change."""

_MAX_SOLUTIONS = 64
"""Maximum number of steps returned for one sketch, and of ways to hold the condition of one path."""

_MAX_TRIED = 2048
"""Maximum number of ways tried to fill the holes of one sketch, those that fail counted too."""

_MAX_HINTS = 24
"""Maximum number of ways to lay the written entries over the holes."""

_MAX_SETS = 100
"""The most sets of axes of one length above 2. Where there are more, only those one axis off are listed."""

_MAX_ORDERED_RANK = 5
"""The most axes of which every order is listed."""

_MAX_KEYS = 1024
"""The most keys listed for one step."""

_MAX_RANK = 16
"""The most holes for the sizes of one result."""

_MAX_UNIT_HOLES = 6
"""The most holes for sizes of which each may be 1. Broadcasting doubles the paths with each of them."""

_MAX_COMPARED = 10_000
"""The most pairs of entries compared to tell two arguments apart."""

Size: TypeAlias = int | PolyForm
Sizes: TypeAlias = tuple[Size, ...]
Fits: TypeAlias = Callable[[Shape], bool]


@dataclass(frozen=True, slots=True)
class Sketch:
    """One step with holes.

    Attributes:
        step: The step to walk, with the holes in it.
        holes: Their names.
        hints: What the holes may hold where no equation gives it, the likeliest first.
        least: The least that each hole is, for the walk.
        filled: The step with a size for each hole, in each way to write it, each with how many entries of the
            user's it changes. There is none where the sizes do not serve.
    """

    step: Step
    holes: tuple[str, ...]
    hints: tuple[Sizes, ...]
    least: int
    filled: Callable[[Sequence[Size]], list[tuple[int, Step]]]


def changed_entries(old: Any, new: Any) -> int:
    """How many entries of the argument `old` to change, add or leave out to write `new`.

    It is 1 to exchange two, and to put all axes in another order.
    """
    was, now = list(flat(old)), list(flat(new))
    if len(was) == len(now):
        moved = [(a, b) for a, b in zip(was, now, strict=True) if not _alike(a, b)]
        if len(moved) == 2 and moved[0] == moved[1][::-1]:
            return 1
        axes = set(range(len(was)))
        if moved and set(map(type, was + now)) == {int} and set(was) == set(now) == axes:
            return 1
    for _ in range(2):
        # What both begin with, then what both end with, is no change. A list of indices can be long.
        same = sum(1 for _ in itertools.takewhile(lambda pair: _alike(*pair), zip(was, now, strict=False)))
        was, now = was[same:][::-1], now[same:][::-1]
    if len(was) * len(now) > _MAX_COMPARED:
        return max(len(was), len(now))
    row = list(range(len(now) + 1))
    for i, a in enumerate(was, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(now, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (not _alike(a, b)))
    return row[-1]


def _alike(one: Any, other: Any) -> bool:
    """Whether two entries of an argument are written alike: `1` is not `True`."""
    return one is other or type(one) is type(other) and bool(one == other)


def flat(value: Any) -> Iterator[Any]:
    """The entries of an argument, those in nested sequences one by one, each size and integer as the rules read it."""
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from flat(item)
    elif isinstance(value, str):
        size = _size(value)
        yield value if size is None else size
    else:
        yield as_integer(value)


def _size(value: Any) -> Size | None:
    """The size that `value` gives, or None where it gives none, as -1 does."""
    try:
        size = as_shape((value,))[0]
    except (TypeError, ValueError):
        return None
    return None if isinstance(size, (AnyDim, Run)) else size


# --- Finite arguments -------------------------------------------------------------------


def listed(step: Step, values: Mapping[str | int, Shape]) -> list[Step]:
    """`step` over the shapes in `values` with each other value of its finite arguments, the nearest first."""
    bound = _bind_step(step)
    if bound is None:
        return []
    rank, other = (
        None if shape is None or run_at(shape) is not None else len(shape)
        for shape in (_first_operand_shape(step, values), _shape_at(bound.explicit.get("b"), values))
    )
    found: list[tuple[int, Step]] = []
    choices: list[list[tuple[str, Any] | None]] = []
    for name in bound.signature.parameter_order:
        sort = SORTS.get(name)
        # A rule of two operands contracts their axes: `axes` are pairs, and `axis` is one of both.
        if sort in ("order", "axes") and "b" in bound.signature.named:
            sort = "pairs" if sort == "order" else "shared"
        back = any(type(axis) is int and axis < 0 for axis in flat(bound.explicit.get(name)))
        others = _values(sort, back, bound.effective.get(name), rank, other)
        choices.append([None, *((name, value) for value in others)])
    for some in itertools.product(*choices):
        updates = [update for update in some if update is not None]
        if updates:
            cost = sum(changed_entries(bound.effective.get(name), value) for name, value in updates)
            found.append((cost, _replace_fields(step, *updates)))
    if {"a", "b"} <= bound.explicit.keys():
        found.append((1, _replace_fields(step, ("a", bound.explicit["b"]), ("b", bound.explicit["a"]))))
    return [step for _, step in sorted(found, key=lambda one: one[0])]


def _values(sort: str | None, back: bool, written: Any, rank: int | None, other: int | None) -> Iterator[Any]:
    """The values that an argument of `sort` may have, axes counted from the end where `back`.

    `rank` is that of the first operand, and `other` that of the second.
    """
    if sort in ("sizes", "times"):
        # Some libraries take sizes as a tuple only.
        if isinstance(written, list) or _one_size(written):
            yield tuple(written) if isinstance(written, list) else (written,)
    elif sort == "flag":
        yield not written
    elif sort == "small":
        yield from (*range(4), -1)
    elif rank is None:
        return
    elif sort == "axis":
        yield from range(-rank, 0) if back else range(rank)
    elif sort == "axes":
        yield None
        yield from _sets(written, back, rank)
    elif sort == "order" and rank <= _MAX_ORDERED_RANK:
        yield None
        yield from itertools.permutations(range(rank))
    elif sort == "pairs" and other is not None:
        yield from range(min(rank, other) + 1)
        yield from (([i], [j]) for i in range(rank) for j in range(other))
    elif sort == "shared" and other is not None:
        # From the front and from the end it is not the same axis of both, where their ranks differ.
        yield from range(-min(rank, other), min(rank, other))
    elif sort == "key":
        yield from _keys(written, rank)


def _sets(written: Any, back: bool, rank: int) -> Iterator[Any]:
    """Axes of an operand of `rank`, or new ones, which it does not have: of these up to one more than are written."""
    entries = list(flat(written))
    for count in range(1, max(rank, len(entries) + 1) + 1):
        axes = rank + count if count <= len(entries) + 1 else rank
        pool, own = (range(-most, 0) if back else range(most) for most in (axes, rank))
        found: Iterable[tuple[int, ...]]
        if count <= 2 or math.comb(axes, count) <= _MAX_SETS:
            found = itertools.combinations(pool, count)
        else:
            near = _near_sets(pool, {pool[at] for at in entries if type(at) is int and -axes <= at < axes}, count)
            few = math.comb(rank, count) <= _MAX_SETS
            found = dict.fromkeys((*near, *(itertools.combinations(own, count) if few else ())))
        yield from found if count > 1 else (axis for axis, in found)


def _near_sets(pool: Sequence[int], written: Collection[int], count: int) -> Iterator[tuple[int, ...]]:
    """The sets of `count` axes of `pool` that are the `written` ones with one added, left out or changed."""
    for kept in [tuple(written)] if count > len(written) else itertools.combinations(written, len(written) - 1):
        if abs(count - len(written)) <= 1:
            for more in itertools.combinations([axis for axis in pool if axis not in written], count - len(kept)):
                yield tuple(sorted((*kept, *more)))


def _keys(written: Any, rank: int) -> Iterator[Any]:
    """Keys one item away from `written`, and those that take one entry of one axis, one item alone as the user's."""
    for key in itertools.islice(_key_items(written, rank), _MAX_KEYS):
        yield key[0] if len(key) == 1 and not isinstance(written, tuple) else key


def _key_items(written: Any, rank: int) -> Iterator[tuple[Any, ...]]:
    """The items of each of the `_keys`."""
    every = slice(None)
    items = list(written) if isinstance(written, tuple) else [written]
    kinds: list[Any] = [every, -1, 0, None]
    for item in items:
        if isinstance(item, slice):
            # The slice may belong to another axis too, and an axis taken by a slice may be meant to go.
            kinds += [part for part in (item, item.start, item.stop) if part is not None]
        elif type(place := as_integer(item)) is int:
            kinds.append(slice(place, None) if place == -1 else slice(place, place + 1))
        elif item is not None and item is not Ellipsis:
            # An array of indices is no slip for a slice or an integer.
            return
    for at in range(len(items) + 1):
        for kind in kinds:
            yield (*items[:at], kind, *items[at:])
    for at in range(len(items)):
        yield (*items[:at], *items[at + 1:])
        for kind in kinds:
            yield (*items[:at], kind, *items[at + 1:])
    for i, j in itertools.combinations(range(len(items)), 2):
        moved = list(items)
        moved[i], moved[j] = moved[j], moved[i]
        yield tuple(moved)
    for at, item in enumerate(items):
        if item is None:
            rest = items[:at] + items[at + 1:]
            yield from ((*rest[:to], None, *rest[to:]) for to in range(len(items)) if to != at)
    for axis in range(rank):
        yield from ((*[every] * axis, kind) for kind in kinds if kind is not every)


# --- Arguments with holes ----------------------------------------------------------------


def sketches(
    step: Step, shape: Shape | None, ranks: Iterable[int], fits: Fits, facts: Facts | None
) -> Iterator[Sketch]:
    """`step` with holes for the sizes, repetitions or widths it is given.

    A step that is given sizes may give a result of another rank. Those tried
    are `ranks` and the ones near that of the sizes written, where it `fits`
    the steps after this one.
    """
    bound = _bind_step(step, partial=True)
    if bound is None:
        return
    known: Sizes | None = None
    if shape is not None and run_at(shape) is None:
        known = tuple(1 if isinstance(size, AnyDim) else cast(Size, size) for size in shape)

    def sketch(field: str, count: int, hints: Iterable[Sizes], write: Callable[[Sequence[Size]], list[Any]]) -> Sketch:
        """A sketch with `count` holes in `field`, of which `write` gives the values for a size of each."""
        def filled(sizes: Sequence[Size]) -> list[tuple[int, Step]]:
            return [
                (changed_entries(bound.explicit[field], value), _replace_fields(step, (field, value)))
                for value in write(sizes)
            ]

        # No size is written so, and `dims.fresh` puts a label first.
        holes = tuple(f"#{at}" for at in range(count))
        least = 2 if SORTS[field] in ("sizes", "times") and count > _MAX_UNIT_HOLES else 0
        walked = _replace_fields(step, (field, write(tuple(map(atom, holes)))[0]))
        return Sketch(walked, holes, tuple(hints), least, filled)

    for field, written in bound.explicit.items():
        sort = SORTS.get(field)
        if sort in ("sizes", "times"):
            entries = [_size(item) for item in (written if isinstance(written, (tuple, list)) else (written,))]
            own = len(entries)
            for rank in sorted({*ranks, *range(max(own - 1, 0), own + 3)}):
                if rank > _MAX_RANK or not fits(tuple(atom(f"#{at}") for at in range(rank))):
                    continue
                # What broadcasting lines up with each axis, 1 where there is nothing.
                lined = (1,) * rank if sort == "times" or known is None else ((1,) * rank + known)[len(known):]
                hints = [
                    tuple(have if size is None else size for size, have in zip(hint, lined, strict=True))
                    for hint in _laid_over(entries, rank)
                ]
                write = functools.partial(_with_open_size, written) if field == "newshape" else _alone
                turned = (*lined[:-2], *lined[:-3:-1])
                yield sketch(field, rank, dict.fromkeys((*hints, lined, turned)), write)
        elif sort == "count":
            # Where nothing asks for a size, no count is likelier than another.
            yield sketch(field, 1, (), list)
        elif sort == "widths" and known:
            none = (0,) * (2 * len(known))
            widths = (*_widths(written, len(known)), *none)[:len(none)]
            # A library may take a negative width and cut the axis. No user who pads means that.
            cuts = any(not never_negative(width, facts) for width in widths)
            write = functools.partial(_in_pairs, None if cuts else (facts,))
            yield sketch(field, len(none), (widths, none), write)


def _widths(written: Any, rank: int) -> list[Size]:
    """The widths before and after each axis as the rule reads them, or as they stand where it refuses them."""
    try:
        read = _pad_pairs(written, rank, negative_refused=False)
    except (TypeError, ValueError):
        return []
    return [_size(width) or 0 for width in flat(written if isinstance(read, Refused) else read[0])]


def _alone(sizes: Sequence[Size]) -> list[Any]:
    """The sizes as one value."""
    return [tuple(sizes)]


def _with_open_size(written: Any, sizes: Sequence[Size]) -> list[Any]:
    """`sizes`, then with -1 for one of them where the user wrote one, as near as can be to what was written."""
    out = [tuple(sizes)]
    if sizes and any(map(_is_minus_one, flat(written))):
        out.append(min(
            ((*sizes[:at], -1, *sizes[at + 1:]) for at in reversed(range(len(sizes)))),
            key=functools.partial(changed_entries, written),
        ))
    return out


def _in_pairs(grown: tuple[Facts | None] | None, widths: Sequence[Size]) -> list[Any]:
    """`widths` in pairs, none where one of them may be negative under the facts in `grown`."""
    if grown is not None and not all(never_negative(width, grown[0]) for width in widths):
        return []
    return [tuple(zip(widths[::2], widths[1::2], strict=True))]


def _laid_over(entries: Sequence[Size | None], rank: int) -> Iterator[tuple[Size | None, ...]]:
    """The written entries laid over `rank` holes in their order: less some, or with None for a new one."""
    more = rank - len(entries)
    ways: Iterable[tuple[Size | None, ...]]
    if more >= 0:
        ways = (
            tuple(next(rest) if at in kept else None for at in range(rank))
            for kept in itertools.combinations(range(rank), len(entries))
            for rest in (iter(entries),)
        )
    else:
        ways = itertools.combinations(entries, rank)
    return iter(dict.fromkeys(itertools.islice(ways, _MAX_HINTS)))


# --- Solving the equations ---------------------------------------------------------------


def solved(sketch: Sketch, whens: Iterable[Condition], facts: Facts) -> list[tuple[int, Step]]:
    """`sketch` filled so that the equations of one of `whens` hold, the nearest to what the user wrote first.

    Each comes with how many entries it changes.
    """
    given = dict.fromkeys(itertools.islice(_tried(sketch, whens, facts), _MAX_TRIED))
    filled = (one for sizes in given if sizes is not None for one in sketch.filled(sizes))
    return sorted(filled, key=lambda one: one[0])[:_MAX_SOLUTIONS]


def _tried(sketch: Sketch, whens: Iterable[Condition], facts: Facts) -> Iterator[Sizes | None]:
    """A size for each hole, for each way to solve the equations with the help of each hint. None where one fails."""
    holes = frozenset(sketch.holes)
    # Many paths differ in what is no equation, and many hints in a hole that the equations give.
    for equations in dict.fromkeys(way for when in whens for way in itertools.islice(_ways([when]), _MAX_SOLUTIONS)):
        start = _settled({}, equations, holes, facts)
        if start is None:
            yield None
            continue
        values, left = start
        if len(values) == len(holes):
            yield tuple(values[hole] for hole in sketch.holes)
            continue
        guesses = ({**dict(zip(sketch.holes, hint, strict=True)), **values} for hint in sketch.hints)
        for guess in {tuple(guess.values()): guess for guess in guesses}.values():
            for found in _completed(values, left, guess, holes, facts):
                yield None if found is None else tuple({**guess, **found}[hole] for hole in sketch.holes)


def _ways(conditions: list[Condition]) -> Iterator[tuple[PolyForm, ...]]:
    """The equations of each way to hold all of `conditions`, each as a form that is 0. Other comparisons are left."""
    found: list[PolyForm] = []
    stack = list(conditions)
    while stack:
        part = stack.pop()
        if isinstance(part, AllOf):
            stack += part.parts
        elif isinstance(part, AnyOf):
            for way in part.parts:
                yield from ((*found, *more) for more in _ways([*stack, way]))
            return
        elif isinstance(part, Compare) and part.op == "==":
            left = _difference(part.left, part.right)
            if isinstance(left, PolyForm):
                found.append(left)
            elif left != 0:
                return
    yield tuple(dict.fromkeys(found))


def _settled(
    values: Mapping[str, Size], left: Sequence[PolyForm], holes: frozenset[str], facts: Facts
) -> tuple[dict[str, Size], tuple[PolyForm, ...]] | None:
    """Solve each equation that has one hole, till none has: the sizes, and what is left. None where one has none."""
    values = dict(values)
    while True:
        rest: list[PolyForm] = []
        settled = len(values)
        for form in left:
            now = forms.substitute(form, {name: values[name] for name in forms.names(form) if name in values})
            open_holes = holes.intersection(forms.names(now))
            if len(open_holes) > 1:
                rest.append(now)
            elif open_holes:
                (hole,) = open_holes
                size = _root(now, hole, facts)
                if size is None:
                    return None
                values[hole] = size
            elif not _is_zero(now, facts):
                return None
        if len(values) == settled:
            return values, tuple(rest)
        left = rest


def _completed(
    values: dict[str, Size], left: tuple[PolyForm, ...], guess: Mapping[str, Size], holes: frozenset[str], facts: Facts
) -> Iterator[dict[str, Size] | None]:
    """Give the holes that share an equation their guesses, all but one, which the equation then gives, if it can."""
    if not left:
        yield values
        return
    shared = sorted(holes.intersection(forms.names(left[0])))
    for one in shared:
        tried = _settled({**values, **{hole: guess[hole] for hole in shared if hole != one}}, left, holes, facts)
        if tried is None:
            yield None
        else:
            yield from _completed(*tried, guess, holes, facts)


def _is_zero(form: PolyForm, facts: Facts) -> bool:
    """Whether `form` is 0 at every size."""
    more, less = (PolyForm(tuple((mono, abs(c)) for mono, c in form.terms if (c > 0) is up)) for up in (True, False))
    return more == less or bool(more.terms and less.terms) and equal(more, less, facts)


def _root(form: PolyForm, hole: str, facts: Facts) -> Size | None:
    """The one size of `hole` at which `form` is 0. None where there is none, or `hole` is not to the first power."""
    times: dict[Any, int] = {}
    rest: dict[Any, int] = {}
    for mono, coeff in form.terms:
        count = sum(atom == hole for atom in mono)
        if count > 1 or any(not isinstance(atom, str) and hole in forms.names(atom.inner) for atom in mono):
            return None
        if count:
            times[tuple(atom for atom in mono if atom != hole)] = coeff
        else:
            rest[mono] = -coeff
    sign = -1 if all(coeff < 0 for coeff in times.values()) else 1
    below, above = (
        _as_size({mono: sign * coeff for mono, coeff in terms.items()}) for terms in (times, rest)
    )
    if above is None or below is None:
        return None
    return above if below == 1 or above == 0 else cast("Size | None", exact_div(above, below, facts=facts))


def _as_size(terms: dict[Any, int]) -> Size | None:
    """The size of these terms, or None where they are no size."""
    form = forms._build(terms)
    const = forms.as_constant(form)
    if const is not None:
        return const if const >= 0 else None
    return None if forms.never_size(form) else cast(Size, normalize(form))


__all__ = ["NUMBERS", "SLACK", "SORTS", "Sketch", "changed_entries", "flat", "listed", "sketches", "solved"]

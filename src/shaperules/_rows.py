"""Calls that some sizes break, found without asking a rule: the filter of `repairs`.

A `Known` holds at every size that the facts allow. So a call that fails at
one of them has no `Known`, and a search need not ask for it. Each operand
and each edit of one is read at a few sizes, as a row: the size it asks for
at each slot of the call. Operands run together at a point just when their
rows agree on every slot that they share, so which of thousands of pairs of
edited operands fail is found by comparing integers, all pairs at once.

The rows leave out what they cannot say, never the other way: where no
sizes are found that keep to some of the facts, the names that these tie to
each other have none, and a slot with such a name asks for nothing. A call
that is left is not proven. It goes to the rule.
"""
from __future__ import annotations

import functools
import operator
from collections import ChainMap
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from itertools import chain, combinations, islice, zip_longest
from random import Random
from typing import TypeAlias, cast

from . import _points, _smt, _witness, forms
from ._context import LIBRARY
from ._gate import MAX_AXES
from ._libraries.records import EmptyOperand
from .dims import AnyDim, Dim, Run, Shape, run_at
from .facts import Facts
from .forms import PolyForm
from .rules import Rule

Row: TypeAlias = "dict[Hashable, int]"
"""The size an operand asks for at each slot of a call."""

Edited: TypeAlias = "tuple[int, int]"
"""An edit of a call: the operand, and which of the edits of that operand."""

_MOST_POINTS = 8
"""How many points of sizes are kept."""

_MOST_PAIRED = 48
"""Up to this many sizes, points are chosen so that each two of them differ at one; past it the first few are taken."""

_LENGTHS = ((1, 1), (2, 2), (0, 0), (0, 2), (2, 0), (3, 1))
"""How many axes above its fewest each run has at each point: the runs at even and at odd places."""

_LARGE = Random(0).sample(range(1_009, 1_000_003), 4096)
"""Sizes for names no fact is about, for runs and for `ANY`: far apart, so that no two formulas meet by chance."""

_NO_FACTS = Facts()


def row(rule: Rule, shape: Sequence[int | None], axis: int | None, *, right: bool = False) -> Row | None:
    """What an operand of `rule` asks of the call, where a size None is not known. None where every call with it fails.

    The one place that says how these rules read sizes. `tests/test_rows.py` holds it to the rules under every
    library: a call of integer shapes is `Known` just when no row is None and all agree where they share a slot.
    """
    if rule is Rule.BROADCAST:
        return {back: d for back, d in enumerate(reversed(shape)) if d is not None and d != 1}
    if rule is Rule.MATMUL:
        if not shape:
            return None
        found: Row = {back: d for back, d in enumerate(reversed(shape[:-2])) if d is not None and d != 1}
        if (inner := shape[-2 if right and len(shape) > 1 else -1]) is not None:
            found["inner"] = inner
        return found
    rank = len(shape)
    if rule is Rule.STACK:
        if axis is None or not -rank - 1 <= axis <= rank:
            return None
        along = -1
    else:
        if axis is None or (
            rank == 1 and not shape[0] and LIBRARY.get().joins.empty_1d_operand is EmptyOperand.DROPPED
        ):
            return {}
        if not -rank <= axis < rank:
            return None
        along = axis % rank
    found = {at: d for at, d in enumerate(shape) if d is not None and at != along}
    found["rank"] = rank
    return found


class Points:
    """A few points that keep to the facts, each with a size for every name and axes for every run of a call.

    No size of the call is negative at any of them, since a rule may use that no shape has a negative size.
    `apart` says whether each two sizes of the call differ at one, so that no point breaks a call only where the
    same sizes meet.
    """

    __slots__ = ("_sizes", "_runs", "count", "apart")

    def __init__(self, shapes: Sequence[Shape], facts: Facts | None) -> None:
        read = (d for s in shapes for d in s if isinstance(d, (int, PolyForm)))
        # An edit may add an axis of size 1, and a size of 0 says the most.
        named, self.apart = _named(list(dict.fromkeys((0, 1, *read))), facts)
        runs = list(dict.fromkeys(d.name for s in shapes for d in s if isinstance(d, Run)))
        self.count = max(len(named), len(_LENGTHS)) if runs else len(named)
        self._sizes = [named[at % len(named)] for at in range(self.count)]
        self._runs: list[dict[str | None, list[int]]] = []
        for at in range(self.count if runs else 0):
            here: dict[str | None, list[int]] = {}
            for place, name in enumerate(runs):
                low = facts.rank_low(name) if facts is not None and name is not None else 0
                length = low + _LENGTHS[at % len(_LENGTHS)][place % 2]
                here[name] = [_LARGE[(-1 - 40 * place - i) % len(_LARGE)] for i in range(length)]
            self._runs.append(here)

    def at(self, point: int, shape: Shape, operand: int) -> list[int | None]:
        """The sizes of a shape at a point. Each `ANY` and each `ANY_RUN` of an operand has sizes of its own."""
        sizes = self._sizes[point]
        try:
            return [sizes[cast(Dim, d)] for d in shape]
        except KeyError:
            pass
        out: list[int | None] = []
        for place, d in enumerate(shape):
            if isinstance(d, Run):
                axes = self._runs[point][d.name]
                out.extend(axes if d.name is not None else (size + operand + 1 for size in axes))
            elif isinstance(d, AnyDim):
                out.append(2_000_003 + 64 * operand + place)
            else:
                out.append(sizes[d])
        return out


def _joined(some: Iterable[set[str]]) -> list[set[str]]:
    """Sets of names joined where they share one, so that no two of those left do."""
    out: list[set[str]] = []
    for names in filter(None, some):
        meets = [other for other in out if not other.isdisjoint(names)]
        out = [*(other for other in out if other.isdisjoint(names)), names.union(*meets)]
    return out


class _Sizes:
    """The sizes of a call under facts, read where only some of their names have a size.

    `known` are the sizes that some names have at every point.
    """

    def __init__(self, sizes: Sequence[Dim | int], facts: Facts | None) -> None:
        self.sizes = sizes
        self.facts = _NO_FACTS if facts is None else facts
        self.names = {d: set(forms.names(d)) for d in sizes}
        self.known: dict[str, int] = {}
        self.signed = [d for d in sizes if isinstance(d, PolyForm) and not _smt._never_below_0(d)]
        self.about = [(fact, _smt.stated_names((fact,))) for fact in _smt._canonical(self.facts._stated)]
        self._differ = [(fact, some) for fact, some in self.about if fact[1] == "!="]

    def read(self, at: Mapping[str, int]) -> dict[Dim, int | None]:
        """The value of each size, None where a name of it has none."""
        here = {**self.known, **at}
        return {d: _witness.value(d, here) if some <= here.keys() else None for d, some in self.names.items()}

    def broken(self, at: Mapping[str, int]) -> set[str]:
        """The names of the sizes that are negative, and of those that are equal where the facts say they differ."""
        here = {**self.known, **at}
        return set().union(
            *(self.names[d] for d in self.signed if self.names[d] <= here.keys() and _witness.value(d, here) < 0),
            *(some for fact, some in self._differ if some <= here.keys() and not _witness.keeps(fact, here)),
        )

    def large(self, at: int, name: str) -> int:
        """The large size of the name at place `at`: at least its lower bound, and a multiple of its divisor."""
        step = self.facts._divisors.get(name, 1)
        return (self.facts._low.get(name, 0) + _LARGE[at % 2048] * step) // step * step

    def allowed(self, group: set[str], asked: Sequence[Dim]) -> Iterator[dict[str, int]]:
        """Sizes for the names of a group that keep to its facts and leave no size of the call negative."""
        none = True
        for tried in _smt._tried(tuple(fact for fact, some in self.about if some <= group), asked):
            at = {name: tried[name] for name in group}
            if not self.broken(at):
                none = False
                yield at
        drawn = _points.drawn(self.facts, tuple(sorted(group)), alone=True) if none else None
        if drawn is not None:
            yield from islice((at for at in drawn.rows(drawn.all, _points._MOST) if not self.broken(at)), _MOST_POINTS)


def _named(sizes: Sequence[Dim | int], facts: Facts | None) -> tuple[list[dict[Dim, int | None]], bool]:
    """The values of `sizes` at each of a few points, and whether each two of them differ at one.

    A name that the facts neither bound above nor equate is large, except where a size would then be negative. The
    others are read in groups that nothing ties to each other. Where no sizes are found for a group, those of `sizes`
    that need its names are None, and the rest are read as they would be without it.
    """
    call = _Sizes(sizes, facts)
    every = sorted(set().union(*call.names.values()))
    large = {name: call.large(at, name) for at, name in enumerate(every)}
    pinned = {name: size for name, size in call.facts._fixed.items() if isinstance(size, int)}
    ruled = set(pinned).union(*(some for (_, relation, _), some in call.about if relation in ("<=", "==")))
    while low := call.broken({**large, **dict.fromkeys(ruled, 0), **pinned}) - ruled:
        ruled |= low
    call.known = {name: size for name, size in large.items() if name not in ruled}
    one = call.read({})
    alone = [size for d, size in one.items() if d != 1 and size is not None]
    apart = 1 not in alone and len(set(alone)) == len(alone)
    if ruled.isdisjoint(every):
        return [one], apart

    # A bound that is an integer ties its name to no other.
    ties = [some for (_, relation, bound), some in call.about
            if relation in ("!=", "%") or isinstance(bound, PolyForm)]
    tied = _joined(some & ruled for some in (*ties, *(call.names[d] for d in call.signed)))
    groups = [group for group in (*tied, ruled.intersection(every).difference(*tied)) if not group.isdisjoint(every)]
    asked = [forms.atom(name) for name in sorted(set().union(*groups))]
    found = [(first, some) for group in groups
             if (first := next(some := call.allowed(group, asked), None)) is not None]
    given = set().union(*(first for first, _ in found))
    lost = set().union(*groups) - given
    # Beside a name with no size, a large one may make a size negative.
    unsure = set().union(*(call.names[d] for d in call.signed if not call.names[d].isdisjoint(lost)))
    call.known.update((name, pinned[name]) for name in lost & pinned.keys())
    call.known = {name: size for name, size in call.known.items() if name not in unsure}
    if not found:
        return [call.read({})], False
    kept, told = _told_apart(call, ruled, found)
    return kept, apart and told


def _told_apart(
    call: _Sizes, ruled: set[str], found: Sequence[tuple[dict[str, int], Iterator[dict[str, int]]]]
) -> tuple[list[dict[Dim, int | None]], bool]:
    """Points at which the sizes with `ruled` names differ from each other and from the integers, and whether all do.

    `found` has the sizes of each group of names, the first of them by themselves.
    """
    names, given = call.names, set().union(*(first for first, _ in found))
    read = [d for d in call.sizes if names[d] <= given | call.known.keys()]
    bound = [d for d in read if not ruled.isdisjoint(names[d])]
    paired = len(call.sizes) <= _MOST_PAIRED
    # Each two sizes should differ at one point, and neither be 1 there, which fits any size of a broadcast.
    near = [d for d in call.sizes if d != 1 and not names[d]] + bound
    left = {(d, e) for d, e in combinations(near, 2) if names[d] or names[e]} if paired else set()
    kept: list[dict[Dim, int | None]] = []

    def keep(at: Mapping[str, int]) -> bool:
        """Keep a point that tells more sizes apart. Whether that is all that is wanted."""
        point = call.read(at)
        told = {(d, e) for d, e in left if 1 != point[d] != point[e] != 1}
        if told or not kept or not paired:
            kept.append(point)
            left.difference_update(told)
        return not left and paired or len(kept) >= _MOST_POINTS

    # The groups take their sizes in step, and one that has no more goes back to its first.
    for turn in zip_longest(*(chain([first], some) for first, some in found)):
        if keep(dict(ChainMap(*(at or first for (first, _), at in zip(found, turn, strict=True))))):
            break
    else:
        asked = tuple(sorted(given.union(*(names[d] for d in bound))))
        drawn = _points.drawn(call.facts, asked, alone=True) if left else None
        if drawn is not None:
            sound = drawn.all
            for size in call.signed:
                if names[size] <= drawn.names:
                    sound &= drawn.compared(size, ">=", 0)
            for d, e in sorted(left, key=str):
                if (d, e) in left:
                    where = drawn.compared(d, "!=", e) & drawn.compared(d, "!=", 1) & drawn.compared(e, "!=", 1)
                    rows = ({name: at[name] for name in given} for at in drawn.rows(where & sound, 1))
                    if any(keep(at) for at in rows if not call.broken(at)):
                        break
    return kept, paired and not left and len(read) == len(call.sizes)


class _Asked:
    """Who asks for which size at each slot of a call, at one point, as sets of bits."""

    __slots__ = ("_every", "_who")

    def __init__(self) -> None:
        self._every: dict[Hashable, int] = {}
        self._who: dict[tuple[Hashable, int], int] = {}

    def add(self, one: Row, who: int) -> None:
        for slot in one.items():
            self._who[slot] = self._who.get(slot, 0) | who
            self._every[slot[0]] = self._every.get(slot[0], 0) | who

    def against(self, one: Row) -> int:
        """Who asks for another size than `one` does, at a slot of both."""
        out = 0
        for slot in one.items():
            out |= self._every.get(slot[0], 0) ^ self._who.get(slot, 0)
        return out


class Calls:
    """The calls of at most two edited operands that no point breaks, in the order of the edits.

    Two operands as written that clash stay so until one of them is edited, which alone leaves out most edits and
    pairs of edits. The calls it leaves are counted, `singles` of one edit and `pairs` of two: `one` and `two` take the
    first `most` of them, and give those that no point breaks. A pair of a `broadcast` also counts where an operand
    still clashes with a single other one. Where most sizes are 1 nearly all pairs are such, and `most` of the others
    would be far more calls to prove.
    """

    def __init__(
        self,
        rule: Rule,
        axis: int | None,
        points: Points,
        operands: Sequence[Shape],
        edits: Sequence[Sequence[Shape]],
        *,
        exchanged: bool = False,
    ) -> None:
        """`edits` are the shapes that the edits of each operand give."""
        # Operands of one shape have the same edits, and the same rows where no size is their own.
        kinds: dict[tuple[bool, int, Shape], int] = {}
        for i, s in enumerate(operands):
            own = any(isinstance(d, AnyDim) or isinstance(d, Run) and d.name is None for d in s)
            kind = i == (0 if exchanged else 1), i if own else 0, s
            kinds[kind] = kinds.get(kind, 0) | 1 << i

        def read(kind: tuple[bool, int, Shape], shape: Shape, point: int) -> Row | None:
            return row(rule, points.at(point, shape, kind[1]), axis, right=kind[0])

        self._every = (1 << len(operands)) - 1
        self._points = range(points.count)
        written = [_Asked() for _ in self._points]
        for kind, group in kinds.items():
            for point in self._points:
                if (one := read(kind, kind[2], point)) is not None:
                    written[point].add(one, group)

        def clashes(kind: tuple[bool, int, Shape], shape: Shape, most: int) -> tuple[int, list[Row]] | None:
            """The operands as written that a shape clashes with, and its rows. None past `most`, or where it fails."""
            found, rows = 0, []
            for point in self._points:
                if (one := read(kind, shape, point)) is None:
                    return None
                found |= written[point].against(one)
                if found.bit_count() > most:
                    return None
                rows.append(one)
            return found, rows

        # An operand that no call takes clashes with all, itself too.
        self._clash = [self._every] * len(operands)
        kept: list[list[tuple[int, int, list[Row]]]] = [[] for _ in operands]
        for kind, group in kinds.items():
            as_written = clashes(kind, kind[2], len(operands))
            # The operand itself, and one that is edited with it.
            fitting = [(at, clashes(kind, s, 2)) for at, s in enumerate(edits[next(bits(group))])]
            for i in bits(group):
                if as_written is not None:
                    self._clash[i] = as_written[0]
                for at, found in fitting:
                    if found is not None and (left := found[0] & ~(1 << i)).bit_count() < 2:
                        kept[i].append((at, left, found[1]))
        # Every edit left: its operand, its place among the edits of that, the operand it clashes with, and its rows.
        self._edits = [(i, *edit) for i, some in enumerate(kept) for edit in some]
        of: list[dict[int, int]] = [{} for _ in operands]
        for place, (i, _, clash, _) in enumerate(self._edits):
            of[i][clash] = of[i].get(clash, 0) | 1 << place
        # Those after an edit that may go with it, by its operand and the one it clashes with, and those that count.
        self._later: dict[tuple[int, int], tuple[int, int]] = {}
        self._alone = [edit[:2] for edit in self._edits if not edit[2] and self._second(edit[0]) == self._every]
        self.singles, self.pairs = len(self._alone), 0
        for i, some_of in enumerate(of):
            counted = 0
            for j in bits(self._second(i, 2) & -(2 << i)) if rule is Rule.BROADCAST else ():
                counted |= functools.reduce(operator.or_, of[j].values(), 0)
            for clash, places in some_of.items():
                later = 0
                for j in bits(self._second(i) & (clash or self._every) & -(2 << i)):
                    later |= of[j].get(0, 0) | of[j].get(1 << i, 0)
                self._later[i, clash] = later, counted | later
                self.pairs += places.bit_count() * (counted | later).bit_count()

    def _second(self, first: int, least: int = 1) -> int:
        """The operands of which one edit, beside an edit of `first`, leaves no clash of two operands as written.

        Or none of one operand with `least` others.
        """
        out = self._every
        for k, clash in enumerate(self._clash):
            left = clash & ~(1 << first)
            if left.bit_count() >= least and k != first:
                out &= 1 << k | (left if left.bit_count() == 1 else 0)
        return out

    def none(self) -> bool:
        """Whether no point breaks the call as written."""
        return not any(self._clash)

    def one(self, most: int) -> Sequence[Edited]:
        """The edits that may do alone."""
        return self._alone[:most]

    def two(self, most: int) -> Iterator[tuple[Edited, Edited]]:
        """The pairs of edits, of two operands, that may do."""
        asked = [_Asked() for _ in self._points]
        for place, (*_, rows) in enumerate(self._edits):
            for here, one in zip(asked, rows, strict=True):
                here.add(one, 1 << place)
        for i, at, clash, rows in self._edits:
            later, counted = self._later[i, clash]
            if counted.bit_count() > most:
                past = counted
                for _ in range(most):
                    past &= past - 1
                counted ^= past
                later &= counted
            most -= counted.bit_count()
            for here, one in zip(asked, rows, strict=True):
                later &= ~here.against(one)
            for place in bits(later):
                yield (i, at), self._edits[place][:2]


def bits(of: int) -> Iterator[int]:
    """The places of the 1s, the lowest first."""
    while of:
        yield (of & -of).bit_length() - 1
        of &= of - 1


def columns(rule: Rule, shapes: Sequence[Shape], axis: int | None) -> Iterator[tuple[bool, tuple[Dim, ...]]]:
    """The sizes that meet at an axis of a call, and whether a 1 stretches there.

    The call is `Known` only where the rule proves each of these by itself. Sizes that a run of axes keeps from meeting
    at every length of it are in none, so a call may fail where all of its columns are proven.
    """
    joined = rule in (Rule.STACK, Rule.CONCATENATE)
    if joined and axis is None or rule is Rule.MATMUL and () in shapes:
        return
    if rule is Rule.CONCATENATE and LIBRARY.get().joins.empty_1d_operand is EmptyOperand.DROPPED:
        # One that may be left out leaves the others to fit each other.
        shapes = [s for s in shapes if len(s) != 1]
    ats = [run_at(s) for s in shapes]
    runs = {cast(Run, s[at]).name for s, at in zip(shapes, ats, strict=True) if at is not None}
    tails = [s[at + 1:] if at is not None else s for s, at in zip(shapes, ats, strict=True)]
    settled = min((len(s) for s, at in zip(tails, ats, strict=True) if at is not None), default=MAX_AXES)
    fronts = [s[:at] for s, at in zip(shapes, ats, strict=True)]
    if None in ats or None in runs or len(runs) != 1 or len(set(map(len, tails))) != 1:
        # The axes before a run line up only where all have the same one, and as many axes after it.
        fronts = []
    if rule is Rule.MATMUL:
        if settled < 2:
            return
        left, right = tails
        yield False, cast("tuple[Dim, ...]", (left[-1], right[-2 if len(right) > 1 else -1]))
        tails, settled = [left[:-2], right[:-2]], settled - 2
    for part, most in ((fronts, MAX_AXES), (tails, settled)):
        along = None
        if rule is Rule.CONCATENATE and axis is not None and part:
            # The axis joined, from the back. One counted from the front of a run is past the axes after it.
            along = axis if part is tails and (axis < 0 or runs) else axis - len(part[0])
        for back in range(1, min(most, max(map(len, part), default=0)) + 1):
            if -back != along:
                yield not joined, cast("tuple[Dim, ...]", tuple(s[-back] for s in part if len(s) >= back))


def proven_columns(
    known: Callable[[bool, tuple[Dim, ...]], bool]
) -> Callable[[bool, tuple[Dim, ...]], bool]:
    """`known` asked once for the sizes of a column, whatever their order and however often a name is there."""
    asked: dict[tuple[bool, frozenset[Dim], int], bool] = {}

    def ask(stretches: bool, column: tuple[Dim, ...]) -> bool:
        # Two `ANY` need not be one size, so how many there are counts.
        unknown = sum(isinstance(d, AnyDim) for d in column)
        sizes = frozenset(d for d in column if not stretches or d != 1)
        if len(sizes) < 2 and not unknown:
            return True
        key = stretches, sizes, unknown
        if key not in asked:
            asked[key] = known(stretches, column)
        return asked[key]

    return ask

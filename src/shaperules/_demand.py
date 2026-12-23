"""Shape-demand meet-semilattice, backward adjoints, and local parameter solvers.

Whole-DAG shape repair propagates shape demands backward over a bounded
meet-semilattice `(ShapeDemand, <=, meet, TOP_DEMAND, BOT_DEMAND)`:

- `TOP_DEMAND` accepts every shape; `BOT_DEMAND` accepts none.
- `meet_demand(a, b, facts)` combines two constraints (greatest lower bound)
  and cross-tightens `Fixed` slots against `Numel` via `dims.exact_div`.
- `join_demand(...)` accepts what any of its demands accepts, for a step that
  takes operands of more than one rank.
- Every backward adjoint over-approximates the true pre-image of its rule so
  valid upstream repairs are never pruned. `_EdgeCall` holds the step without
  the operand asked about, so no adjoint can read that operand's own shape,
  which may be the fault under repair. A rule that acts axis by axis is
  inverted from its own answer for an operand of unknown sizes
  (`_axiswise_backward`), under the library the rules answer for.
- Local solvers solve rule parameters directly from input shapes and output
  demands without rank-factorial or subset-exponential cutoffs.
"""
from __future__ import annotations

import functools
import inspect
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Any, TypeAlias, cast

from . import forms
from ._context import LIBRARY
from ._libraries import Library
from .axes import _normalize_axis
from .cases import AllOf, Case, Cases, Compare, Condition, Split
from .chains import _SHAPE_RULES, Ref, Step, _resolve
from .dims import (
    AnyDim,
    Dim,
    Run,
    Shape,
    as_shape,
    at_least,
    at_most,
    can_be,
    equal,
    exact_div,
    fmt,
    normalize,
    prod,
    run_at,
    sub,
    unequal,
)
from .facts import Facts
from .forms import PolyForm
from .outcome import Known, Refused, Unknown

ArgLoc: TypeAlias = int | str | tuple[int | str, ...]
"""Location of an operand `Ref` in a `Step`.

A position `i` in `Step.args` or a name in `Step.kwargs`; inside a sequence,
a tuple of that and the index there: `(0, 1)`, or `("shapes", 1)`.
"""

EdgeDemand: TypeAlias = tuple[ArgLoc, Ref, "ShapeDemand"]
"""A backward demand attached to one operand edge of a step."""

FieldUpdate: TypeAlias = tuple[str, Any]
"""One argument replacement `(field_name, value)` for a `Step`."""


class SlotKind(StrEnum):
    """Kind of constraint on a single axis size."""

    TOP = "top"
    """Unconstrained axis size."""

    BOT = "bot"
    """Unsatisfiable axis constraint."""

    AT_LEAST = "at_least"
    """Axis size at least `bound`."""

    AT_MOST = "at_most"
    """Axis size at most `bound`."""

    BCAST = "bcast"
    """Axis size equal to 1 or `dim`."""

    EXACT = "exact"
    """Axis size equal to `dim`."""


@dataclass(frozen=True, slots=True)
class SlotDemand:
    """One axis constraint in the bounded meet-semilattice `S`."""

    kind: SlotKind
    dim: Dim | None = None
    bound: int = 0

    def __str__(self) -> str:
        """Render this slot constraint compactly."""
        if self.kind is SlotKind.TOP:
            return "?"
        if self.kind is SlotKind.BOT:
            return "⊥"
        if self.kind is SlotKind.AT_LEAST:
            return f">={self.bound}"
        if self.kind is SlotKind.AT_MOST:
            return f"<={self.bound}"
        assert self.dim is not None
        if self.kind is SlotKind.BCAST:
            return f"1|{fmt(self.dim)}"
        return fmt(self.dim)


TOP_SLOT = SlotDemand(SlotKind.TOP)
"""Unconstrained slot accepting any size."""

BOT_SLOT = SlotDemand(SlotKind.BOT)
"""Contradictory slot accepting no size."""


def exact_slot(size: Dim, facts: Facts | None = None) -> SlotDemand:
    """Build an `Exact(size)` slot, returning `TOP_SLOT` for `ANY`."""
    if isinstance(size, AnyDim):
        return TOP_SLOT
    simplified = facts.simplify(size) if facts is not None else size
    return SlotDemand(SlotKind.EXACT, dim=simplified)


def bcast_slot(size: Dim, facts: Facts | None = None) -> SlotDemand:
    """Build a `Bcast(size)` slot accepting `1` or `size`."""
    if isinstance(size, AnyDim):
        return TOP_SLOT
    simplified = facts.simplify(size) if facts is not None else size
    if equal(simplified, 1, facts):
        return exact_slot(1, facts)
    return SlotDemand(SlotKind.BCAST, dim=simplified)


def at_least_slot(bound: int) -> SlotDemand:
    """Build an `AtLeast(bound)` slot, normalizing `bound <= 0` to `TOP_SLOT`."""
    if bound <= 0:
        return TOP_SLOT
    return SlotDemand(SlotKind.AT_LEAST, bound=bound)


def at_most_slot(bound: int) -> SlotDemand:
    """Build an `AtMost(bound)` slot, normalizing a bound of 0 to `Exact(0)` and a negative one to `BOT_SLOT`."""
    if bound < 0:
        return BOT_SLOT
    if bound == 0:
        return SlotDemand(SlotKind.EXACT, dim=0)
    return SlotDemand(SlotKind.AT_MOST, bound=bound)


def _canonical_dim(a: Dim, b: Dim) -> Dim:
    """Pick a deterministic representative between two dimensions for commutativity."""
    return a if (fmt(a), repr(a)) <= (fmt(b), repr(b)) else b


def meet_slot(a: SlotDemand, b: SlotDemand, facts: Facts | None = None) -> SlotDemand:
    """Compute the sound greatest lower bound of two axis constraints."""
    if a.kind is SlotKind.BOT or b.kind is SlotKind.BOT:
        return BOT_SLOT
    if a.kind is SlotKind.TOP:
        return b
    if b.kind is SlotKind.TOP:
        return a

    # Canonicalize pair order so the implementation is symmetric by construction.
    if _slot_order(a.kind) > _slot_order(b.kind):
        a, b = b, a

    if a.kind is SlotKind.AT_MOST:
        if b.kind is SlotKind.AT_MOST:
            return at_most_slot(min(a.bound, b.bound))
        if b.kind is SlotKind.AT_LEAST:
            if b.bound > a.bound:
                return BOT_SLOT
            # A range of sizes has no slot of its own: keep one end of it.
            return a if b.bound < a.bound else exact_slot(a.bound, facts)
        assert b.dim is not None
        if at_least(b.dim, a.bound + 1, facts):
            return BOT_SLOT if b.kind is SlotKind.EXACT else exact_slot(1, facts)
        return b

    if a.kind is SlotKind.AT_LEAST:
        if b.kind is SlotKind.AT_LEAST:
            return at_least_slot(max(a.bound, b.bound))
        assert b.dim is not None
        if b.kind is SlotKind.BCAST:
            if a.bound >= 2:
                if at_most(b.dim, a.bound - 1, facts):
                    return BOT_SLOT
                return exact_slot(b.dim, facts)
            if at_most(b.dim, 0, facts):
                return exact_slot(1, facts)
            return b
        # b is EXACT
        if at_most(b.dim, a.bound - 1, facts):
            return BOT_SLOT
        return b

    if a.kind is SlotKind.BCAST:
        assert a.dim is not None and b.dim is not None
        if b.kind is SlotKind.BCAST:
            if equal(a.dim, b.dim, facts):
                return SlotDemand(SlotKind.BCAST, dim=_canonical_dim(a.dim, b.dim))
            if unequal(a.dim, b.dim, facts):
                return exact_slot(1, facts)
            # Neither proven equal nor unequal: keep sound over-approximation.
            return SlotDemand(SlotKind.BCAST, dim=_canonical_dim(a.dim, b.dim))
        # b is EXACT
        if equal(b.dim, 1, facts) or equal(b.dim, a.dim, facts):
            return b
        if unequal(b.dim, 1, facts) and unequal(b.dim, a.dim, facts):
            return BOT_SLOT
        return b

    # Both are EXACT.
    assert a.dim is not None and b.dim is not None
    if equal(a.dim, b.dim, facts):
        return SlotDemand(SlotKind.EXACT, dim=_canonical_dim(a.dim, b.dim))
    if unequal(a.dim, b.dim, facts):
        return BOT_SLOT
    return SlotDemand(SlotKind.EXACT, dim=_canonical_dim(a.dim, b.dim))


def _slot_order(kind: SlotKind) -> int:
    """Order slot kinds for symmetric dispatch in `meet_slot`."""
    order = {
        SlotKind.AT_MOST: 0,
        SlotKind.AT_LEAST: 1,
        SlotKind.BCAST: 2,
        SlotKind.EXACT: 3,
    }
    return order[kind]


def slot_accepts(slot: SlotDemand, size: Dim | Run, facts: Facts | None = None) -> bool:
    """Return True when `size` may satisfy `slot` (sound over-approximation)."""
    if slot.kind is SlotKind.BOT:
        return False
    if slot.kind is SlotKind.TOP or isinstance(size, (AnyDim, Run)):
        return True
    if slot.kind is SlotKind.AT_LEAST:
        return not at_most(size, slot.bound - 1, facts)
    if slot.kind is SlotKind.AT_MOST:
        return not at_least(size, slot.bound + 1, facts)
    assert slot.dim is not None
    if slot.kind is SlotKind.BCAST:
        return (not unequal(size, 1, facts)) or (not unequal(size, slot.dim, facts))
    return not unequal(size, slot.dim, facts)


def slot_proven(slot: SlotDemand, size: Dim | Run, facts: Facts | None = None) -> bool:
    """Return True when `size` is proven to satisfy `slot` for all admissible sizes."""
    if slot.kind is SlotKind.TOP:
        return True
    if slot.kind is SlotKind.BOT or isinstance(size, (AnyDim, Run)):
        return False
    if slot.kind is SlotKind.AT_LEAST:
        return at_least(size, slot.bound, facts)
    if slot.kind is SlotKind.AT_MOST:
        return at_most(size, slot.bound, facts)
    assert slot.dim is not None
    if slot.kind is SlotKind.BCAST:
        return equal(size, 1, facts) or equal(size, slot.dim, facts)
    return equal(size, slot.dim, facts)


class PatternKind(StrEnum):
    """Rank-pattern component of a `ShapeDemand`."""

    TOP = "top"
    """Any rank and any axes."""

    BOT = "bot"
    """Unsatisfiable shape demand."""

    FIXED = "fixed"
    """Exact rank matching `slots` element by element."""

    SUFFIX = "suffix"
    """Right-aligned broadcast suffix matching `slots` from the end."""

    ANY_OF = "any_of"
    """Any of the demands in `options`."""


@dataclass(frozen=True, slots=True)
class ShapeDemand:
    """An element `(pattern, numel, min_rank)` of the shape-demand semilattice `L`, or a finite join of them."""

    kind: PatternKind
    slots: tuple[SlotDemand, ...] = ()
    numel: Dim | None = None
    min_rank: int = 0
    options: tuple[ShapeDemand, ...] = ()

    def is_bot(self) -> bool:
        """Return True when this demand is unsatisfiable."""
        return self.kind is PatternKind.BOT

    def is_top(self) -> bool:
        """Return True when this demand imposes no constraint."""
        return self.kind is PatternKind.TOP and self.numel is None and self.min_rank == 0

    def __str__(self) -> str:
        """Render this demand compactly."""
        if self.kind is PatternKind.BOT:
            return "⊥"
        if self.kind is PatternKind.ANY_OF:
            return " or ".join(str(option) for option in self.options)
        parts: list[str] = []
        if self.kind is PatternKind.FIXED:
            parts.append("(" + ", ".join(str(s) for s in self.slots) + ")")
        elif self.kind is PatternKind.SUFFIX:
            parts.append("(*, " + ", ".join(str(s) for s in self.slots) + ")")
        if self.numel is not None:
            parts.append(f"numel={fmt(self.numel)}")
        if self.min_rank > 0:
            parts.append(f"rank>={self.min_rank}")
        return " & ".join(parts) if parts else "⊤"


TOP_DEMAND = ShapeDemand(PatternKind.TOP)
"""Unconstrained shape demand accepting every shape."""

BOT_DEMAND = ShapeDemand(PatternKind.BOT)
"""Contradictory shape demand accepting no shape."""


def fixed_demand(
    slots: Sequence[SlotDemand],
    *,
    numel: Dim | None = None,
    min_rank: int = 0,
    facts: Facts | None = None,
) -> ShapeDemand:
    """Build a `FIXED` demand, collapsing to `BOT_DEMAND` on contradiction and cross-tightening."""
    slot_tuple = tuple(slots)
    if any(s.kind is SlotKind.BOT for s in slot_tuple):
        return BOT_DEMAND
    if len(slot_tuple) < min_rank:
        return BOT_DEMAND
    return _cross_tighten(ShapeDemand(PatternKind.FIXED, slot_tuple, numel, len(slot_tuple)), facts)


def suffix_demand(
    slots: Sequence[SlotDemand],
    *,
    numel: Dim | None = None,
    min_rank: int = 0,
) -> ShapeDemand:
    """Build a `SUFFIX` demand, stripping leading `TOP_SLOT`s that impose no constraint."""
    slot_tuple = tuple(slots)
    if any(s.kind is SlotKind.BOT for s in slot_tuple):
        return BOT_DEMAND
    start = 0
    while start < len(slot_tuple) and slot_tuple[start].kind is SlotKind.TOP:
        start += 1
    trimmed = slot_tuple[start:]
    if not trimmed:
        return ShapeDemand(PatternKind.TOP, (), numel, min_rank)
    return ShapeDemand(PatternKind.SUFFIX, trimmed, numel, min_rank)


def numel_demand(volume: Dim, *, min_rank: int = 0, facts: Facts | None = None) -> ShapeDemand:
    """Build a volume-only demand requiring `vol(S) == volume`."""
    if isinstance(volume, AnyDim):
        return ShapeDemand(PatternKind.TOP, (), None, min_rank)
    simplified = facts.simplify(volume) if facts is not None else volume
    return ShapeDemand(PatternKind.TOP, (), simplified, min_rank)


_MAX_OPTIONS = 12
"""Maximum number of demands kept apart in one join; past it they are widened to one demand."""


def _options(demand: ShapeDemand) -> tuple[ShapeDemand, ...]:
    """The demands `demand` is the join of: itself where it is not one, none for `BOT_DEMAND`."""
    if demand.kind is PatternKind.ANY_OF:
        return demand.options
    return () if demand.is_bot() else (demand,)


def _covers(wide: ShapeDemand, narrow: ShapeDemand) -> bool:
    """Return True when `wide` plainly accepts every shape `narrow` accepts, both of them not joins."""
    if wide == narrow or wide.is_top():
        return True
    if wide.kind is not PatternKind.FIXED or narrow.kind is not PatternKind.FIXED:
        return False
    return (
        len(wide.slots) == len(narrow.slots)
        and wide.numel in (None, narrow.numel)
        and all(_slot_covers(w, n) for w, n in zip(wide.slots, narrow.slots, strict=True))
    )


def _slot_covers(wide: SlotDemand, narrow: SlotDemand) -> bool:
    """Return True when `wide` plainly accepts every size `narrow` accepts."""
    if wide == narrow or wide.kind is SlotKind.TOP:
        return True
    if wide.kind is SlotKind.BCAST and narrow.kind is SlotKind.EXACT and wide.dim == narrow.dim:
        return True
    if wide.kind is narrow.kind is SlotKind.AT_LEAST:
        return wide.bound <= narrow.bound
    if wide.kind is narrow.kind is SlotKind.AT_MOST:
        return wide.bound >= narrow.bound
    if wide.kind is SlotKind.EXACT or not isinstance(narrow.dim, int) or isinstance(wide.dim, PolyForm):
        return False
    # `narrow` is one number, or 1 and a number.
    return slot_accepts(wide, narrow.dim) and (narrow.kind is SlotKind.EXACT or slot_accepts(wide, 1))


def join_demand(*demands: ShapeDemand) -> ShapeDemand:
    """Accept every shape that one of `demands` accepts.

    The demands are kept apart, in the order given, which is the order the
    solvers try them in. More than `_MAX_OPTIONS` of them are widened to one
    demand: axis by axis where they have one rank, else to what they share of
    the last axes, the volume and the least rank.
    """
    kept: list[ShapeDemand] = []
    for demand in demands:
        for option in _options(demand):
            if any(_covers(other, option) for other in kept):
                continue
            kept = [other for other in kept if not _covers(option, other)]
            kept.append(option)
    if not kept:
        return BOT_DEMAND
    if len(kept) == 1:
        return kept[0]
    if len(kept) <= _MAX_OPTIONS:
        return ShapeDemand(PatternKind.ANY_OF, min_rank=min(d.min_rank for d in kept), options=tuple(kept))
    first = kept[0]
    numel = first.numel if all(d.numel == first.numel for d in kept) else None
    if all(d.kind is PatternKind.FIXED and len(d.slots) == len(first.slots) for d in kept):
        slots = tuple(
            column[0] if all(slot == column[0] for slot in column) else TOP_SLOT
            for column in zip(*(d.slots for d in kept), strict=True)
        )
        return ShapeDemand(PatternKind.FIXED, slots, numel, len(slots))
    shared = [
        column[0] if all(slot == column[0] for slot in column) else TOP_SLOT
        for column in zip(*(reversed(d.slots) for d in kept), strict=False)
    ]
    return suffix_demand(shared[::-1], numel=numel, min_rank=min(d.min_rank for d in kept))


def demand_from_shape(shape: Shape, facts: Facts | None = None, *, most_axes: int = 0) -> ShapeDemand:
    """Convert an expected `Shape` (possibly containing `ANY` or `Run`) into a `ShapeDemand`.

    A run may have any number of axes, so only the axes after it have a known
    place, counted from the end. Those before it have one in a shape of a
    known rank: each rank up to `most_axes` is one option of the demand, and a
    longer shape another one that keeps the count of those axes only.
    """
    at = run_at(shape)
    if at is not None:
        before, after = ([exact_slot(cast(Dim, d), facts) for d in part] for part in (shape[:at], shape[at + 1:]))
        least = len(before) + len(after)
        ranks = range(least, min(most_axes + 1, least + _MAX_OPTIONS - 1)) if before else ()
        return join_demand(
            *(fixed_demand((*before, *(TOP_SLOT,) * (rank - least), *after), facts=facts) for rank in ranks),
            suffix_demand(after, min_rank=least + len(ranks)),
        )
    slots = tuple(exact_slot(cast(Dim, d), facts) for d in shape)
    return fixed_demand(slots, facts=facts)


def _cross_tighten(demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """Cross-tighten `FIXED` slots against `numel` via `dims.exact_div`."""
    if demand.kind is not PatternKind.FIXED or demand.numel is None:
        return demand
    open_indices = [i for i, s in enumerate(demand.slots) if s.kind is not SlotKind.EXACT]
    if not open_indices:
        dims = tuple(s.dim for s in demand.slots if s.dim is not None)
        vol = prod(dims)
        if unequal(vol, demand.numel, facts):
            return BOT_DEMAND
        return demand
    if len(open_indices) == 1:
        idx = open_indices[0]
        target_slot = demand.slots[idx]
        if target_slot.kind not in (SlotKind.TOP, SlotKind.AT_LEAST, SlotKind.AT_MOST):
            return demand
        others = tuple(s.dim for i, s in enumerate(demand.slots) if i != idx and s.dim is not None)
        known_prod = prod(others)
        if can_be(known_prod, 0, facts):
            return demand
        quot = exact_div(demand.numel, known_prod)
        if quot is None:
            return demand
        tightened = meet_slot(target_slot, exact_slot(quot, facts), facts)
        if tightened.kind is SlotKind.BOT:
            return BOT_DEMAND
        new_slots = list(demand.slots)
        new_slots[idx] = tightened
        return ShapeDemand(PatternKind.FIXED, tuple(new_slots), demand.numel, demand.min_rank)
    return demand


def meet_demand(a: ShapeDemand, b: ShapeDemand, facts: Facts | None = None) -> ShapeDemand:
    """Compute the sound greatest lower bound of two `ShapeDemand`s."""
    if a.is_bot() or b.is_bot():
        return BOT_DEMAND
    if a.is_top():
        return b
    if b.is_top() or a == b:
        return a
    if a.kind is PatternKind.ANY_OF or b.kind is PatternKind.ANY_OF:
        return join_demand(*(meet_demand(x, y, facts) for x in _options(a) for y in _options(b)))

    # Meet volume invariants.
    if a.numel is None:
        numel = b.numel
    elif b.numel is None:
        numel = a.numel
    elif equal(a.numel, b.numel, facts):
        numel = _canonical_dim(a.numel, b.numel)
    elif unequal(a.numel, b.numel, facts):
        return BOT_DEMAND
    else:
        numel = _canonical_dim(a.numel, b.numel)

    min_rank = max(a.min_rank, b.min_rank)

    # Meet rank patterns.
    if a.kind is PatternKind.TOP:
        kind, slots = b.kind, b.slots
    elif b.kind is PatternKind.TOP:
        kind, slots = a.kind, a.slots
    elif a.kind is PatternKind.FIXED and b.kind is PatternKind.FIXED:
        if len(a.slots) != len(b.slots):
            return BOT_DEMAND
        met = tuple(meet_slot(x, y, facts) for x, y in zip(a.slots, b.slots, strict=True))
        if any(s.kind is SlotKind.BOT for s in met):
            return BOT_DEMAND
        kind, slots = PatternKind.FIXED, met
    elif a.kind is PatternKind.SUFFIX and b.kind is PatternKind.SUFFIX:
        k1, k2 = len(a.slots), len(b.slots)
        length = max(k1, k2)
        out_slots: list[SlotDemand] = []
        for idx in range(length):
            i1 = idx - (length - k1)
            i2 = idx - (length - k2)
            s1 = a.slots[i1] if i1 >= 0 else TOP_SLOT
            s2 = b.slots[i2] if i2 >= 0 else TOP_SLOT
            ms = meet_slot(s1, s2, facts)
            if ms.kind is SlotKind.BOT:
                return BOT_DEMAND
            out_slots.append(ms)
        return suffix_demand(out_slots, numel=numel, min_rank=min_rank)
    else:
        fixed, suf = (a, b) if a.kind is PatternKind.FIXED else (b, a)
        r = len(fixed.slots)
        k = len(suf.slots)
        if r < min_rank:
            return BOT_DEMAND
        new_fixed = list(fixed.slots)
        for j in range(k):
            fi = r - k + j
            if fi >= 0:
                ms = meet_slot(new_fixed[fi], suf.slots[j], facts)
                if ms.kind is SlotKind.BOT:
                    return BOT_DEMAND
                new_fixed[fi] = ms
            elif not slot_accepts(suf.slots[j], 1, facts):
                return BOT_DEMAND
        kind, slots = PatternKind.FIXED, tuple(new_fixed)

    if kind is PatternKind.FIXED:
        if len(slots) < min_rank:
            return BOT_DEMAND
        return _cross_tighten(ShapeDemand(kind, slots, numel, len(slots)), facts)
    return ShapeDemand(kind, slots, numel, min_rank)


def demand_accepts(demand: ShapeDemand, shape: Shape, facts: Facts | None = None) -> bool:
    """Return True when `shape` may satisfy `demand` (sound over-approximation)."""
    if demand.is_bot():
        return False
    if demand.kind is PatternKind.ANY_OF:
        return any(demand_accepts(option, shape, facts) for option in demand.options)
    if run_at(shape) is not None:
        return True
    if len(shape) < demand.min_rank:
        return False
    if demand.kind is PatternKind.FIXED:
        if len(shape) != len(demand.slots):
            return False
        if not all(slot_accepts(s, d, facts) for s, d in zip(demand.slots, shape, strict=True)):
            return False
    elif demand.kind is PatternKind.SUFFIX:
        k = len(demand.slots)
        r = len(shape)
        for j in range(k):
            si = r - k + j
            val: Dim = cast(Dim, shape[si]) if si >= 0 else 1
            if not slot_accepts(demand.slots[j], val, facts):
                return False
    if demand.numel is not None:
        vol = prod(cast(tuple[Dim, ...], shape))
        if unequal(vol, demand.numel, facts):
            return False
    return True


def demand_proven(demand: ShapeDemand, shape: Shape, facts: Facts | None = None) -> bool:
    """Return True when `shape` is proven to satisfy `demand`."""
    if demand.is_bot():
        return False
    if demand.kind is PatternKind.ANY_OF:
        return any(demand_proven(option, shape, facts) for option in demand.options)
    if run_at(shape) is not None:
        return demand.is_top()
    if len(shape) < demand.min_rank:
        return False
    if demand.kind is PatternKind.FIXED:
        if len(shape) != len(demand.slots):
            return False
        if not all(slot_proven(s, d, facts) for s, d in zip(demand.slots, shape, strict=True)):
            return False
    elif demand.kind is PatternKind.SUFFIX:
        k = len(demand.slots)
        r = len(shape)
        for j in range(k):
            si = r - k + j
            val: Dim = cast(Dim, shape[si]) if si >= 0 else 1
            if not slot_proven(demand.slots[j], val, facts):
                return False
    if demand.numel is not None:
        vol = prod(cast(tuple[Dim, ...], shape))
        if not equal(vol, demand.numel, facts):
            return False
    return True


def _operand_refs(step: Step) -> list[tuple[ArgLoc, Ref]]:
    """Collect every `(arg_location, Ref)` of `step`, given by position or by keyword, in a sequence or not."""
    out: list[tuple[ArgLoc, Ref]] = []
    for position, value in enumerate(step.args):
        _collect_refs((position,), value, out)
    for name, value in step.kwargs.items():
        _collect_refs((name,), value, out)
    return out


def _collect_refs(path: tuple[int | str, ...], value: Any, out: list[tuple[ArgLoc, Ref]]) -> None:
    """Append each `Ref` in `value`, which is at `path`, reading lists and tuples as `chains._resolve` does."""
    if isinstance(value, Ref):
        out.append((path[0] if len(path) == 1 else path, value))
    elif type(value) is list or type(value) is tuple:
        for index, item in enumerate(value):
            _collect_refs((*path, index), item, out)


def _shape_at(arg: Any, known: Mapping[str | int, Shape]) -> Shape | None:
    """Resolve an operand `Ref` or constant shape against `known`, returning None if absent."""
    if isinstance(arg, Ref):
        return known.get(arg.to)
    try:
        resolved = _resolve(arg, known)
        return as_shape(resolved)
    except (KeyError, TypeError, ValueError):
        return None


def _argument(step: Step, name: str, default: Any = None) -> Any:
    """Read a step argument positionally or by keyword."""
    if name in step.kwargs:
        return step.kwargs[name]
    order = _field_order(step.rule)
    if name in order:
        idx = order.index(name)
        if idx < len(step.args):
            return step.args[idx]
    return default


@functools.cache
def _signature(rule: str) -> tuple[tuple[str, ...], str | None, frozenset[str]]:
    """The parameters of `rule`: those a position fills, in order; the one that takes the rest; and every name."""
    parameters = inspect.signature(_SHAPE_RULES[rule]).parameters.values()
    order = tuple(p.name for p in parameters if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD)
    rest = next((p.name for p in parameters if p.kind is inspect.Parameter.VAR_POSITIONAL), None)
    named = frozenset(p.name for p in parameters if p.kind is not inspect.Parameter.VAR_POSITIONAL)
    return order, rest, named - {"facts"}


def _field_order(rule: str) -> tuple[str, ...]:
    """The parameters of `rule` a position fills, in order, by name."""
    return _signature(rule)[0]


def _has_field(step: Step, name: str) -> bool:
    """Return True when `step` specifies `name` positionally or by keyword."""
    if name in step.kwargs:
        return True
    order = _field_order(step.rule)
    return name in order and order.index(name) < len(step.args)


def _replace_fields(step: Step, *updates: FieldUpdate) -> Step:
    """Return a copy of `step` with `updates` preserving positional/keyword style."""
    args = list(step.args)
    kwargs = dict(step.kwargs)
    order = _field_order(step.rule)
    for name, value in updates:
        if name in kwargs:
            kwargs[name] = value
        elif name in order and order.index(name) < len(args):
            args[order.index(name)] = value
        else:
            kwargs[name] = value
    return Step(step.rule, *args, **kwargs)


def _moveaxis_perm(rank: int, source: int, destination: int) -> tuple[int, ...]:
    """Return the permutation tuple produced by `moveaxis(a, source, destination)`."""
    order = [i for i in range(rank) if i != source]
    order.insert(destination, source)
    return tuple(order)


def _bcast_or_top(size: Dim, facts: Facts | None) -> SlotDemand:
    """Return `TOP_SLOT` for sibling size `1`, else `Bcast(size)`."""
    if isinstance(size, AnyDim) or equal(size, 1, facts):
        return TOP_SLOT
    return bcast_slot(size, facts)


def _broadcast_invert(
    out_demand: ShapeDemand,
    sibling: Shape | None,
    facts: Facts | None,
) -> ShapeDemand:
    """Invert a binary broadcast against a known sibling shape (sound over-approximation)."""
    if sibling is not None and run_at(sibling) is not None:
        return TOP_DEMAND
    if out_demand.kind is PatternKind.BOT:
        return BOT_DEMAND
    if out_demand.kind is PatternKind.TOP and sibling is None:
        return TOP_DEMAND
    if out_demand.kind is PatternKind.FIXED and not out_demand.slots:
        return out_demand if not sibling else BOT_DEMAND
    if sibling is None:
        # An axis of size 1, or none at all, is stretched to what the others ask for.
        return suffix_demand([
            bcast_slot(s.dim, facts) if s.kind in (SlotKind.EXACT, SlotKind.BCAST) and s.dim is not None else TOP_SLOT
            for s in out_demand.slots
        ])

    out_slots = out_demand.slots
    r_out = len(out_slots)
    r_sib = len(sibling)
    length = max(r_out, r_sib)
    req: list[SlotDemand] = []
    for k in range(1, length + 1):
        t = out_slots[r_out - k] if k <= r_out else TOP_SLOT
        b_dim: Dim = cast(Dim, sibling[r_sib - k]) if k <= r_sib else 1
        if t.kind is SlotKind.EXACT and t.dim is not None:
            if equal(b_dim, t.dim, facts):
                req.append(bcast_slot(t.dim, facts))
            elif equal(b_dim, 1, facts):
                req.append(t)
            elif not unequal(b_dim, 1, facts) or not unequal(b_dim, t.dim, facts):
                req.append(bcast_slot(t.dim, facts))
            else:
                return BOT_DEMAND
        elif t.kind is SlotKind.BCAST and t.dim is not None:
            if equal(b_dim, t.dim, facts):
                req.append(bcast_slot(t.dim, facts))
            elif equal(b_dim, 1, facts):
                req.append(t)
            else:
                req.append(bcast_slot(t.dim, facts))
        elif t.kind is SlotKind.AT_LEAST:
            if equal(b_dim, 1, facts):
                req.append(t)
            elif at_least(b_dim, t.bound, facts):
                req.append(bcast_slot(b_dim, facts))
            else:
                req.append(TOP_SLOT)
        else:
            req.append(_bcast_or_top(b_dim, facts))
    req.reverse()
    # Siblings with no axis but of size 1 stretch no axis of the operand, so the volume is its own.
    volume = out_demand.numel if all(equal(cast(Dim, d), 1, facts) for d in sibling) else None
    # Only the operand can give more axes than the siblings have.
    min_rank = out_demand.min_rank if out_demand.min_rank > r_sib else 0
    # A missing leading axis of the target operand acts as 1; collapse satisfied prefixes.
    return suffix_demand(req, numel=volume, min_rank=min_rank)


def _exact_volume(demand: ShapeDemand) -> Dim | None:
    """Return the exact volume of `demand` if `numel` is set or all `FIXED` slots are `EXACT`."""
    if demand.numel is not None:
        return demand.numel
    if demand.kind is PatternKind.FIXED and all(s.kind is SlotKind.EXACT and s.dim is not None for s in demand.slots):
        return prod(tuple(s.dim for s in demand.slots if s.dim is not None))
    return None


class _Unseen(Enum):
    """What stands in an `_EdgeCall` for an operand whose shape an adjoint may not read."""

    ASKED = "asked"
    """The operand the demand is for: its shape is what the repair may change, so it is no fact."""

    UNKNOWN = "unknown"
    """Another operand whose shape is not proven."""


@dataclass(frozen=True, slots=True, eq=False)
class _EdgeCall:
    """A step as the adjoint of one operand sees it: every argument by name, without that operand's shape.

    Attributes:
        rule: The rule's name.
        arguments: The arguments by parameter name, each `Ref` replaced by its
            proven shape or by an `_Unseen`. A rule that takes its operands one
            by one holds them as a tuple under that parameter's name.
        key: The arguments as text, which tells `True` from `1`, for the cache of `_branches`.
    """

    rule: str
    arguments: Mapping[str, Any]
    key: str

    def get(self, name: str, default: Any = None) -> Any:
        """Return the argument `name`, or `default` where the step leaves it out."""
        return self.arguments.get(name, default)

    def asks(self, name: str) -> bool:
        """Return True when the operand asked about is the argument `name`."""
        return self.arguments.get(name) is _Unseen.ASKED

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _EdgeCall) and (self.rule, self.key) == (other.rule, other.key)

    def __hash__(self) -> int:
        return hash((self.rule, self.key))


def _edge_call(step: Step, loc: ArgLoc, known: Mapping[str | int, Shape]) -> _EdgeCall | None:
    """Bind `step` for the operand at `loc`, or return None where its arguments do not fit the rule."""
    asked = loc if isinstance(loc, tuple) else (loc,)

    def fill(path: tuple[int | str, ...], value: Any) -> Any:
        if isinstance(value, Ref):
            return _Unseen.ASKED if path == asked else known.get(value.to, _Unseen.UNKNOWN)
        if type(value) is list:
            return [fill((*path, i), item) for i, item in enumerate(value)]
        if type(value) is tuple:
            return tuple(fill((*path, i), item) for i, item in enumerate(value))
        return value

    order, rest, named = _signature(step.rule)
    given = [fill((i,), value) for i, value in enumerate(step.args)]
    arguments: dict[str, Any] = dict(zip(order, given, strict=False))
    if rest is not None:
        arguments[rest] = tuple(given[len(order):])
    elif len(given) > len(order):
        return None
    for name, value in step.kwargs.items():
        if name in arguments or name not in named:
            return None
        arguments[name] = fill((name,), value)
    return _EdgeCall(step.rule, arguments, repr(sorted(arguments.items(), key=lambda item: item[0])))


def _holds_unknown(value: Any) -> bool:
    """Return True when `value` is an operand whose shape is not proven, or holds one."""
    if type(value) is list or type(value) is tuple:
        return any(_holds_unknown(item) for item in value)
    return value is _Unseen.UNKNOWN


def _as_proven(value: Any) -> Shape | None:
    """The shape of an operand of an `_EdgeCall`, or None where it is not proven or not a shape."""
    if isinstance(value, _Unseen) or value is None:
        return None
    try:
        return as_shape(value)
    except (TypeError, ValueError):
        return None


def backward_demands(
    step: Step,
    out_demand: ShapeDemand,
    known_shapes: Mapping[str | int, Shape],
    *,
    facts: Facts | None = None,
    self_interfering: bool = False,
    one_edge: bool = False,
) -> list[EdgeDemand]:
    """Compute sound backward `ShapeDemand`s for every `Ref` operand of `step`.

    The demand on an operand is read from `out_demand`, the step's parameters
    and the shapes of its other operands, for the library the rules answer
    for. What `known_shapes` says of the operand itself is not read: that
    shape is what the repair may change. Another operand whose shape is not
    known may have any shape. With `self_interfering`, a repair may change
    more than one operand at once, so none of the others is taken as known.

    A step may take one producer twice, as `broadcast(x, x)` does. A repair of
    the producer changes both operands, so neither is known to the other.
    With `one_edge` the demands are for a repair of one operand alone, on its
    edge, which leaves the other as it is.
    """
    known = {} if self_interfering else known_shapes
    edges: list[EdgeDemand] = []
    for loc, ref in _operand_refs(step):
        others = known if one_edge else {name: shape for name, shape in known.items() if name != ref.to}
        call = _edge_call(step, loc, others)
        if call is None:
            edges.append((loc, ref, TOP_DEMAND))
            continue
        solved = [demand for option in _options(out_demand) for demand in _solved_demands(call, option, facts)]
        fitting = [demand for demand in solved if demand is not None]
        if solved and not fitting:
            # The parameters fit no operand: this step is at fault, and says little about its operand.
            fitting = [_misfit_demand(call, option, facts) for option in _options(out_demand)]
        edges.append((loc, ref, join_demand(*fitting)))
    return edges


def _solved_demands(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> list[ShapeDemand | None]:
    """The demands `_operand_demand` gives for one `out_demand`, which may be a volume of any rank.

    A volume alone, as a later `cumulative` with `axis=None` asks for, is a
    size where the output has one axis. Where the step neither keeps the
    volume nor fixes the operand's rank, the output of one axis, of none and
    of more are asked about apart, so that this size is not lost.
    """
    found = _operand_demand(call, out_demand, facts)
    volume = out_demand.numel
    if (
        found is None or volume is None or out_demand.kind is not PatternKind.TOP or out_demand.min_rank > 1
        or all(option.numel is not None or option.kind is PatternKind.FIXED for option in _options(found))
    ):
        return [found]
    by_rank = [fixed_demand((exact_slot(volume, facts),))]
    if out_demand.min_rank == 0:
        by_rank.append(fixed_demand((), numel=volume, facts=facts))
    by_rank.append(ShapeDemand(PatternKind.TOP, (), volume, 2))
    return [_operand_demand(call, option, facts) for option in by_rank if not option.is_bot()]


def _misfit_demand(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """The demand of a step whose parameters fit no operand: what holds for any parameters it may be given."""
    if call.rule not in _PERMUTATIONS:
        return TOP_DEMAND
    if out_demand.kind is not PatternKind.FIXED:
        return ShapeDemand(PatternKind.TOP, (), out_demand.numel, out_demand.min_rank)
    return fixed_demand((TOP_SLOT,) * len(out_demand.slots), numel=_exact_volume(out_demand), facts=facts)


def _operand_demand(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand | None:
    """Compute the demand on the operand `call` asks about, for one `out_demand` that is no join and not `BOT`.

    None where the step's parameters fit no operand that gives such an output.
    """
    rule = call.rule
    if rule in _AXISWISE:
        return _axiswise_backward(call, out_demand, facts)
    if rule in ("broadcast", "broadcast_arrays"):
        return _broadcast_backward(call.get("shapes"), out_demand, facts)
    if rule == "where":
        return _broadcast_backward([call.get(name) for name in ("condition", "x", "y")], out_demand, facts)
    if rule == "clip":
        bounds = [call.get(name) for name in ("a_min", "a_max")]
        return _broadcast_backward([call.get("a"), *(b for b in bounds if b is not None)], out_demand, facts)
    if rule == "broadcast_to" and call.asks("shape"):
        target = _as_proven(call.get("target"))
        if target is None or run_at(target) is not None:
            return TOP_DEMAND
        return suffix_demand([bcast_slot(cast(Dim, d), facts) for d in target])
    if rule in ("matmul", "dot", "inner", "outer"):
        for side, other in (("a", "b"), ("b", "a")):
            if call.asks(side):
                sibling = _as_proven(call.get(other))
                if rule == "matmul":
                    return _matmul_operand_demand(out_demand, sibling, is_left=side == "a", facts=facts)
                return _product_operand_demand(rule, out_demand, sibling, is_left=side == "a", facts=facts)
        return TOP_DEMAND
    if rule in ("reshape", "ravel") and call.asks("shape"):
        return _reshape_backward(call, out_demand, facts)
    if rule == "concatenate":
        return _concatenate_backward(call, out_demand, facts)
    if rule == "stack":
        return _stack_backward(call, out_demand, facts)
    return TOP_DEMAND


def _broadcast_backward(operands: Sequence[Any], out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """Sound backward demand for one operand of a broadcast, given all of them."""
    if not any(operand is _Unseen.ASKED for operand in operands):
        return TOP_DEMAND
    siblings = [_as_proven(operand) for operand in operands if operand is not _Unseen.ASKED]
    proven = [s for s in siblings if s is not None and run_at(s) is None]
    if not siblings or len(proven) < len(siblings):
        # An operand that may have any shape may stretch every axis, and add axes.
        return _broadcast_invert(out_demand, None, facts)
    return _broadcast_invert(out_demand, _combine_sibling_broadcast(proven, facts), facts)


def _reshape_backward(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """Sound backward demand for `reshape` and `ravel`: the volume, from the output or from `newshape`."""
    volume = _exact_volume(out_demand)
    newshape = call.get("newshape")
    if volume is None and isinstance(newshape, Sequence) and not isinstance(newshape, (str, bytes)):
        try:
            parsed = as_shape(newshape)
        except (TypeError, ValueError):
            return TOP_DEMAND
        if run_at(parsed) is None:
            volume = prod(cast(tuple[Dim, ...], parsed))
    return TOP_DEMAND if volume is None else numel_demand(volume, facts=facts)


# --- Rules that act axis by axis ------------------------------------------------------

_PERMUTATIONS = frozenset({"transpose", "swapaxes", "moveaxis"})
_REDUCTIONS = frozenset({"reduce", "reduce_shape", "arg_reduce"})
_FLATTENING = frozenset({"cumulative", "partition", "argpartition", "repeat"})
"""Rules that flatten the operand first where `axis` is None."""

_AXISWISE: Mapping[str, frozenset[str]] = {
    **dict.fromkeys(_PERMUTATIONS | _REDUCTIONS | _FLATTENING, frozenset({"shape"})),
    "squeeze": frozenset({"shape"}),
    "expand_dims": frozenset({"shape"}),
    "pad": frozenset({"shape"}),
    "tile": frozenset({"shape"}),
    "diff": frozenset({"shape", "prepend", "append"}),
}
"""The rules whose output axes each come from one axis of the operand, and which parameters are operands."""

_MAX_BRANCHES = 32
"""Maximum number of cases of one answer read by `_branches`."""


@dataclass(frozen=True, slots=True)
class _Branch:
    """One case of a rule's answer for an operand of one rank and any sizes: how input axes map to output axes.

    *Example:* `diff(x, n=2)` of rank 1 has two: where axis 0 is at least 2,
    the output is `(axis 0 - 2,)`; where it is at most 1, `(0,)`.

    Attributes:
        needs: What the case asks of each axis of the operand.
        out: The output's sizes as formulas in the operand's axes, or None
            where the rule does not say.
    """

    needs: tuple[SlotDemand, ...]
    out: tuple[Dim, ...] | None


def _axis_atom(index: int) -> PolyForm:
    """The size of axis `index` of the operand asked about: a name no caller can write."""
    return forms.atom(f"<axis {index}>")


_AXIS_INDEX: Mapping[str, int] = {f"<axis {i}>": i for i in range(256)}
"""The index of each axis by the name `_axis_atom` gives it."""

_OTHER = "<other"
"""How the name of a size of another, unknown operand starts."""


@functools.lru_cache(maxsize=4096)
def _branches(library: Library, call: _EdgeCall, rank: int, other_rank: int) -> tuple[_Branch, ...] | None:
    """Ask the rule itself how it maps the axes of an operand of `rank` axes, whatever their sizes.

    The operand asked about gets one unknown size for each axis, and so does
    every operand not proven, with `other_rank` axes. The answer then holds
    at every size, for `library`, which must be the library the rules answer
    for. None where the rule does not take the call at any size. A rule that
    does not answer gives one branch that says nothing.
    """
    silent = (_Branch((TOP_SLOT,) * rank, None),)
    if rank >= len(_AXIS_INDEX):
        return silent
    atoms = tuple(_axis_atom(i) for i in range(rank))
    found = _ask_rule(call, atoms, other_rank, None)
    if found != silent or not rank:
        return found
    # Some rules are in doubt only where an axis is empty: ask for no empty axis, then for each axis empty.
    filled = Facts()
    for atom in atoms:
        filled = filled.at_least(atom, 1)
    parts = [(at_least_slot(1), range(rank), _ask_rule(call, atoms, other_rank, filled))]
    if parts[0][2] == silent:
        return silent
    for i in range(rank):
        emptied: tuple[Dim, ...] = (*atoms[:i], 0, *atoms[i + 1:])
        parts.append((exact_slot(0), range(i, i + 1), _ask_rule(call, emptied, other_rank, None)))
    return tuple(
        _Branch(
            tuple(meet_slot(need, slot) if i in axes else need for i, need in enumerate(branch.needs)), branch.out
        )
        for slot, axes, branches in parts for branch in branches or ()
    )


def _ask_rule(
    call: _EdgeCall, sizes: tuple[Dim, ...], other_rank: int, facts: Facts | None
) -> tuple[_Branch, ...] | None:
    """The branches of the rule's answer for an operand of `sizes`: see `_branches`."""
    rank = len(sizes)
    silent = (_Branch((TOP_SLOT,) * rank, None),)
    arguments = dict(call.arguments)
    for name in _AXISWISE[call.rule]:
        if arguments.get(name) is _Unseen.ASKED:
            arguments[name] = sizes
        elif arguments.get(name) is _Unseen.UNKNOWN:
            arguments[name] = tuple(forms.atom(f"{_OTHER} {name} {i}>") for i in range(other_rank))
    try:
        answer = _SHAPE_RULES[call.rule](**arguments, facts=facts)
    except (TypeError, ValueError):
        # The rule does not take an argument of this form.
        return None
    if isinstance(answer, Refused):
        return None
    if isinstance(answer, Known):
        return (_Branch((TOP_SLOT,) * rank, answer.value),) if run_at(answer.value) is None else silent
    cases = answer.cases if isinstance(answer, Unknown) else None
    if isinstance(cases, (Known, Refused)) or cases is None:
        return silent
    return _branches_of(cases, rank) or silent


def _branches_of(cases: Cases, rank: int) -> tuple[_Branch, ...]:
    """The branches of an answer in cases, one for each choice of cases that are no refusal; none past the cap."""
    places: list[list[Case[Any]] | Dim] = []
    count = 1
    for part in cases.parts:
        if isinstance(part, Split):
            open_cases = [case for case in part.cases if isinstance(case.then, Known)]
            count *= len(open_cases)
            places.append(open_cases)
        else:
            places.append(part)
    if not 0 < count <= _MAX_BRANCHES:
        return ()
    found: list[_Branch] = []
    for chosen in itertools.product(*(place for place in places if isinstance(place, list))):
        needs = [TOP_SLOT] * rank
        same: dict[str, int] = {}
        for case in chosen:
            _read_condition(case.when, needs, same)
        left = iter(chosen)
        sizes: list[Any] = []
        for place in places:
            sizes.extend(cast("Known[Any]", next(left).then).value if isinstance(place, list) else (place,))
        if any(isinstance(size, Run) for size in sizes):
            return ()
        out = tuple(_axis_atom(same[_lone_name(size)]) if _lone_name(size) in same else size for size in sizes)
        if all(slot.kind is not SlotKind.BOT for slot in needs):
            found.append(_Branch(tuple(needs), out))
    return tuple(found)


def _lone_name(size: Dim) -> str:
    """The name `size` is, or no name where it is a number or a larger formula."""
    if isinstance(size, PolyForm) and len(size.terms) == 1:
        (monomial, coefficient), = size.terms
        if coefficient == 1 and len(monomial) == 1 and isinstance(monomial[0], str):
            return monomial[0]
    return ""


def _read_condition(when: Condition, needs: list[SlotDemand], same: dict[str, int]) -> None:
    """Meet into `needs` what `when` asks of one axis alone, and drop the rest, which only widens the branch.

    An axis that equals a size of an unknown operand is noted in `same`.
    """
    if isinstance(when, AllOf):
        for part in when.parts:
            _read_condition(part, needs, same)
        return
    if not isinstance(when, Compare) or isinstance(when.left, AnyDim) or isinstance(when.right, AnyDim):
        return
    if when.op == "==":
        for one, other in ((when.left, when.right), (when.right, when.left)):
            if _lone_name(one) in _AXIS_INDEX and _lone_name(other).startswith(_OTHER):
                same[_lone_name(other)] = _AXIS_INDEX[_lone_name(one)]
                return
    term = _axis_term(sub(when.left, when.right))
    if term is None or term.axis is None or not isinstance(term.scale, int):
        return
    slot = TOP_SLOT
    if when.op == "==":
        slot = _solve_axis(exact_slot(0), term, None)
    elif isinstance(term.offset, int) and when.op in (">=", "<="):
        upward = (when.op == ">=") == (term.scale > 0)
        bound = -term.offset if term.scale > 0 else term.offset
        size = abs(term.scale)
        slot = at_least_slot(-(-bound // size)) if upward else at_most_slot(bound // size)
    needs[term.axis] = meet_slot(needs[term.axis], slot)


@dataclass(frozen=True, slots=True)
class _AxisTerm:
    """An output size as `scale * (axis of the operand) + offset`; `axis` is None where it depends on no axis."""

    axis: int | None
    scale: Dim
    offset: Dim


def _axis_term(size: Dim) -> _AxisTerm | None:
    """Read `size` as a multiple of one axis of the operand plus a rest, or return None where it is not one."""
    found = forms.names(size)
    if any(name.startswith(_OTHER) for name in found) or isinstance(size, AnyDim):
        return None
    axes = [name for name in found if name in _AXIS_INDEX]
    if not axes:
        return _AxisTerm(None, 0, size)
    if len(axes) > 1 or not isinstance(size, PolyForm):
        return None
    name = axes[0]
    scale: list[tuple[Any, int]] = []
    offset: list[tuple[Any, int]] = []
    for monomial, coefficient in size.terms:
        rest = tuple(atom for atom in monomial if atom != name)
        if len(rest) == len(monomial):
            offset.append((monomial, coefficient))
        elif len(rest) == len(monomial) - 1:
            scale.append((rest, coefficient))
        else:
            return None
    term = _AxisTerm(_AXIS_INDEX[name], _sum_of(scale), _sum_of(offset))
    # The axis may still stand inside a rounded division.
    return None if name in (*forms.names(term.scale), *forms.names(term.offset)) else term


def _sum_of(terms: Sequence[tuple[Any, int]]) -> Dim:
    """The size `terms`, taken from a size's own terms, add up to."""
    return normalize(PolyForm(tuple(terms)))


def _solve_axis(slot: SlotDemand, term: _AxisTerm, facts: Facts | None) -> SlotDemand:
    """What an axis of the operand must be so that `slot` accepts `scale * axis + offset`."""
    scale, offset = term.scale, term.offset
    if slot.kind is SlotKind.TOP or slot.kind is SlotKind.BOT or (scale == 1 and offset == 0):
        return slot
    if slot.kind is SlotKind.EXACT:
        assert slot.dim is not None
        left = sub(slot.dim, offset)
        if isinstance(left, AnyDim):
            return TOP_SLOT
        if isinstance(scale, int) and scale < 0:
            left, scale = sub(0, left), -scale
        if at_most(left, -1, facts):
            return BOT_SLOT
        if can_be(scale, 0, facts):
            return TOP_SLOT
        quotient = exact_div(left, scale)
        if quotient is not None:
            return exact_slot(quotient, facts)
        return BOT_SLOT if isinstance(left, int) and isinstance(scale, int) else TOP_SLOT
    if isinstance(scale, int) and scale > 0 and isinstance(offset, int):
        if slot.kind is SlotKind.AT_LEAST:
            return at_least_slot(-(-(slot.bound - offset) // scale))
        if slot.kind is SlotKind.AT_MOST:
            return at_most_slot((slot.bound - offset) // scale)
    return TOP_SLOT


def _volume_factor(branch: _Branch) -> Dim | None:
    """How many times the operand's volume the output's is under one case, or None where the case does not say.

    *Example:* it is 6 for `tile(x, (2, 3))`, and 1 for `squeeze`, which only
    takes away axes of size 1. `sum` over an axis has none.
    """
    if branch.out is None:
        return None
    factors: list[Dim] = []
    used: set[int] = set()
    for size in branch.out:
        term = _axis_term(size)
        if term is None:
            return None
        if term.axis is None:
            factors.append(term.offset)
        elif term.offset != 0 or term.axis in used:
            return None
        else:
            used.add(term.axis)
            factors.append(term.scale)
    if any(slot != exact_slot(1) for i, slot in enumerate(branch.needs) if i not in used):
        return None
    return prod(tuple(factors))


def _volume_before(volume: Dim | None, branches: Sequence[_Branch], facts: Facts | None) -> Dim | None:
    """The operand's volume where the output's is `volume`, or None where the cases in `branches` do not fix it."""
    factors = {_volume_factor(branch) for branch in branches}
    factor = factors.pop() if len(factors) == 1 else None
    if volume is None or factor is None or can_be(factor, 0, facts):
        return None
    return exact_div(volume, factor)


def _branch_demand(branch: _Branch, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """The demand on an operand of one rank under one case: what the case needs, and `out_demand` solved for it."""
    slots = list(branch.needs)
    if branch.out is None:
        return fixed_demand(slots, facts=facts)
    wanted = meet_demand(out_demand, fixed_demand((TOP_SLOT,) * len(branch.out)), facts)
    if wanted.is_bot():
        return BOT_DEMAND
    for slot, size in zip(wanted.slots, branch.out, strict=True):
        term = _axis_term(size)
        if term is None:
            continue
        if term.axis is None:
            if not slot_accepts(slot, term.offset, facts):
                return BOT_DEMAND
            continue
        slots[term.axis] = meet_slot(slots[term.axis], _solve_axis(slot, term, facts), facts)
    return fixed_demand(slots, numel=_volume_before(wanted.numel, (branch,), facts), facts=facts)


def _axiswise_backward(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand | None:
    """Sound backward demand for a rule that maps each axis of its operand on its own.

    The rank of the operand comes from the rank `out_demand` asks for and the
    axes the parameters name (`_operand_ranks`). For each rank it may be, the
    rule says how it maps the axes (`_branches`), and `out_demand` is solved
    for them (`_branch_demand`). The demand accepts all the ranks and cases
    that fit; it is None where the rule takes the parameters at none of them.
    """
    operands = _AXISWISE[call.rule]
    if not any(call.asks(name) for name in operands) or any(
        _holds_unknown(value) for name, value in call.arguments.items() if name not in operands
    ):
        return TOP_DEMAND
    library = LIBRARY.get()
    rule = call.rule
    out_rank = len(out_demand.slots) if out_demand.kind is PatternKind.FIXED else None

    ask = _branches if _is_plain(call.arguments) else _branches.__wrapped__

    def cases_of(rank: int) -> tuple[_Branch, ...] | None:
        return ask(library, call, rank, rank if out_rank is None else out_rank)

    def of_rank(rank: int) -> list[ShapeDemand] | None:
        found = cases_of(rank)
        return None if found is None else [_branch_demand(branch, out_demand, facts) for branch in found]

    if call.get("axis", _default_axis(rule)) is None and rule in _FLATTENING:
        # The operand is flattened first, so its volume is what an operand of one axis has as its size.
        volumes = of_rank(1)
        if volumes is None:
            return None
        flat = [
            numel_demand(d.slots[0].dim, facts=facts)
            if d.slots[0].kind is SlotKind.EXACT and d.slots[0].dim is not None else TOP_DEMAND
            for option in volumes for d in _options(option)
        ]
        return join_demand(*flat, *(of_rank(0) or ()))
    if _takes_every_axis(library, call):
        return _every_axis_backward(call, out_demand, of_rank, out_rank, facts)

    ranks = _operand_ranks(call, out_rank)
    if ranks is None:
        ranked = _unranked_backward(call, out_demand, cases_of, facts)
        # An operand with no axes may come back with one.
        scalar = of_rank(0)
        if ranked is None and scalar is None:
            return None
        return join_demand(*(() if ranked is None else (ranked,)), *(scalar or ()))
    if not call.asks("shape") and of_rank(max(ranks) + 1) is not None:
        # The rule takes an end of a rank that does not fit the array, so it does not read the ends at all.
        return TOP_DEMAND
    solved = [of_rank(rank) for rank in ranks]
    if all(found is None for found in solved):
        return None
    return join_demand(*(demand for found in solved if found is not None for demand in found))


def _is_plain(value: Any) -> bool:
    """Return True when the text of `value` names it in full, as that of a large NumPy array does not."""
    if isinstance(value, Mapping):
        return all(_is_plain(item) for item in value.values())
    if type(value) in (list, tuple, PolyForm):
        return type(value) is PolyForm or all(_is_plain(item) for item in value)
    return value is None or type(value) in (bool, int, str, float, AnyDim, _Unseen)


@functools.cache
def _default_axis(rule: str) -> Any:
    """The default of the parameter `axis` of `rule`; a value that is not None where it has no such parameter."""
    parameter = inspect.signature(_SHAPE_RULES[rule]).parameters.get("axis")
    return 0 if parameter is None else parameter.default


def _takes_every_axis(library: Library, call: _EdgeCall) -> bool:
    """Return True when a reduction or `squeeze` acts on every axis of its operand, whatever its rank.

    It does for `axis=None`, and in some libraries for `axis=()`: the rule
    says which, for an operand of two axes.
    """
    if call.rule not in _REDUCTIONS and call.rule != "squeeze":
        return False
    axis = call.get("axis")
    if axis is None:
        return True
    if not isinstance(axis, (tuple, list)) or len(axis) > 0:
        return False
    untouched = _Branch((TOP_SLOT,) * 2, (_axis_atom(0), _axis_atom(1)))
    return _branches(library, call, 2, 2) != (untouched,)


def _every_axis_backward(
    call: _EdgeCall,
    out_demand: ShapeDemand,
    of_rank: Callable[[int], list[ShapeDemand] | None],
    out_rank: int | None,
    facts: Facts | None,
) -> ShapeDemand | None:
    """Sound backward demand for a reduction or `squeeze` over every axis, whose operand may have any rank."""
    if call.rule == "squeeze":
        # Only axes of size 1 are taken away, so the volume stays and the rank does not grow.
        volume = _exact_volume(out_demand)
        widest = ShapeDemand(PatternKind.TOP, (), None, out_demand.min_rank)
        return widest if volume is None else numel_demand(volume, min_rank=out_demand.min_rank, facts=facts)
    if out_rank is None:
        return TOP_DEMAND
    if out_rank == 0 and any(not branch.out for branch in _branches(LIBRARY.get(), call, 2, 2) or ()):
        return TOP_DEMAND
    # A result with axes has them from `keepdims`, one for each axis of the operand.
    solved = [of_rank(rank) for rank in (out_rank, 0)]
    if all(found is None for found in solved):
        return None
    return join_demand(*(demand for found in solved for demand in found or ()))


def _operand_ranks(call: _EdgeCall, out_rank: int | None) -> tuple[int, ...] | None:
    """Every rank the operand may have for an output of `out_rank` axes, likeliest first, or None where any.

    A rule adds or takes away at most the axes its parameters name. An operand
    with no axes is always asked about: some libraries read it as one with one.
    """
    rule = call.rule
    if out_rank is None:
        return None
    if rule == "tile":
        return tuple(range(out_rank, -1, -1))
    if not call.asks("shape"):
        # An end of `diff`: an array of as many axes, or one element.
        return (out_rank, 0)
    shift = 0
    if rule in _REDUCTIONS or rule in ("squeeze", "expand_dims"):
        axis = call.get("axis")
        shift = len(axis) if isinstance(axis, (tuple, list)) else 1
    likely = max(0, out_rank - shift if rule == "expand_dims" else out_rank + shift)
    ranks = (likely, *range(out_rank + shift, max(out_rank - shift, 0) - 1, -1), 0)
    return tuple(dict.fromkeys(ranks))


_MAX_NAMED_RANK = 32
"""Maximum rank at which `_unranked_backward` asks a rule for its map."""


def _named_rank(call: _EdgeCall) -> int:
    """The least rank of an operand that has every axis the parameters of `call` name, and at least 1."""
    named = 1
    for name in ("axis", "axes", "axis1", "axis2", "source", "destination"):
        value = call.get(name)
        for axis in value if isinstance(value, (tuple, list)) else (value,):
            if isinstance(axis, int):
                named = max(named, axis + 1, -axis)
    for name in ("reps", "pad_width", "prepend", "append"):
        value = call.get(name)
        if isinstance(value, (tuple, list)):
            named = max(named, len(value))
    return min(named, _MAX_NAMED_RANK)


def _unranked_backward(
    call: _EdgeCall,
    out_demand: ShapeDemand,
    cases_of: Callable[[int], tuple[_Branch, ...] | None],
    facts: Facts | None,
) -> ShapeDemand | None:
    """Sound backward demand on an operand with axes, where `out_demand` leaves the rank of the output open.

    A rule leaves alone every axis its parameters do not name. So its maps for
    the ranks up to the last axis named, and for two more, show what it does
    at every rank: whether the output is the operand, by how much it changes
    the volume, and how many axes it takes away. None where the rule takes the
    parameters at no such rank.
    """
    if not call.asks("shape"):
        return TOP_DEMAND
    maps = [(rank, branch) for rank in range(1, _named_rank(call) + 3) for branch in cases_of(rank) or ()]
    if not maps:
        return None
    if all(branch.out == tuple(_axis_atom(i) for i in range(rank)) for rank, branch in maps):
        return out_demand
    least: int | None = None
    for rank, branch in maps:
        if branch.out is None:
            return TOP_DEMAND
        taken = rank - len(branch.out)
        least = taken if least is None else min(least, taken)
    volume = _volume_before(out_demand.numel, [branch for _, branch in maps], facts)
    return ShapeDemand(PatternKind.TOP, (), volume, max(0, out_demand.min_rank + (least or 0)))


def _combine_sibling_broadcast(siblings: Sequence[Shape], facts: Facts | None) -> Shape | None:
    """Compute the broadcast shape of known sibling shapes, or None if incompatible."""
    if not siblings:
        return None
    rank = max(len(s) for s in siblings)
    out: list[Dim] = []
    for k in range(1, rank + 1):
        chosen: Dim = 1
        for s in siblings:
            if k > len(s):
                continue
            d = cast(Dim, s[-k])
            if equal(chosen, 1, facts):
                chosen = d
            elif equal(d, 1, facts) or equal(d, chosen, facts):
                continue
            else:
                return None
        out.append(chosen)
    out.reverse()
    return tuple(out)


def _matmul_operand_demand(
    out_demand: ShapeDemand,
    sibling: Shape | None,
    *,
    is_left: bool,
    facts: Facts | None,
) -> ShapeDemand:
    """Compute backward demand for one operand of `matmul` given the other's shape."""
    if sibling is not None and run_at(sibling) is not None:
        return TOP_DEMAND
    if out_demand.kind is PatternKind.BOT:
        return BOT_DEMAND
    if sibling is None or len(sibling) == 0:
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    if len(sibling) == 1:
        contract_slot = exact_slot(cast(Dim, sibling[0]), facts)
    elif is_left:
        contract_slot = exact_slot(cast(Dim, sibling[-2]), facts)
    else:
        contract_slot = exact_slot(cast(Dim, sibling[-1]), facts)

    if out_demand.kind is PatternKind.TOP:
        if is_left:
            if len(sibling) == 1:
                return suffix_demand((contract_slot,), min_rank=1)
            return suffix_demand((TOP_SLOT, contract_slot), min_rank=1)
        # Right operand may be 1-D `(k,)` or rank >= 2 `(..., k, n)`.
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    out_slots = out_demand.slots
    if len(out_slots) == 0:
        return suffix_demand((contract_slot,), min_rank=1)

    if len(sibling) == 1:
        if is_left:
            return suffix_demand((*out_slots, contract_slot), min_rank=1)
        if out_demand.kind is PatternKind.FIXED or not demand_accepts(out_demand, (), facts):
            return suffix_demand((*out_slots[:-1], contract_slot, out_slots[-1]), min_rank=1)
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    # `sibling` has rank >= 2.
    one_d_out: Shape = (*sibling[:-2], sibling[-1]) if is_left else sibling[:-1]
    if out_demand.kind is PatternKind.FIXED:
        if len(out_slots) < len(sibling) - 1:
            return BOT_DEMAND
        if len(out_slots) == len(sibling) - 1:
            # Output rank forces this operand to be 1-D `(k,)`.
            if demand_accepts(out_demand, one_d_out, facts):
                return suffix_demand((contract_slot,), min_rank=1)
            return BOT_DEMAND
    elif demand_accepts(out_demand, one_d_out, facts):
        # Operand may be 1-D `(k,)`.
        if is_left:
            return suffix_demand((contract_slot,), min_rank=1)
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    # Operand is proven to have rank >= 2.
    # The output's last axis is the right operand's, and the one before it the left operand's.
    t_col = out_slots[-1]
    t_row = out_slots[-2] if len(out_slots) >= 2 else TOP_SLOT
    batch_out = out_slots[:-2]

    sib_batch: Shape = sibling[:-2]
    batch_demand = _broadcast_invert(
        suffix_demand(batch_out) if batch_out else TOP_DEMAND,
        sib_batch,
        facts,
    )
    batch_slots = batch_demand.slots if batch_demand.kind is PatternKind.SUFFIX else ()

    if is_left:
        return suffix_demand((*batch_slots, t_row, contract_slot), min_rank=2)
    return suffix_demand((*batch_slots, contract_slot, t_col), min_rank=2)


def _product_operand_demand(
    rule: str,
    out_demand: ShapeDemand,
    sibling: Shape | None,
    *,
    is_left: bool,
    facts: Facts | None,
) -> ShapeDemand:
    """Sound backward demand for one operand of `dot`, `inner` or `outer` given the other's shape."""
    if out_demand.kind is not PatternKind.FIXED:
        return TOP_DEMAND
    if rule == "outer":
        if len(out_demand.slots) != 2:
            return TOP_DEMAND
        slot = out_demand.slots[0 if is_left else 1]
        if slot.kind is not SlotKind.EXACT or slot.dim is None:
            return TOP_DEMAND
        return numel_demand(slot.dim, facts=facts)
    # An operand with no axes multiplies, and gives the other's shape back.
    if not sibling or run_at(sibling) is not None or demand_accepts(out_demand, sibling, facts):
        return TOP_DEMAND
    if rule == "inner" or not is_left:
        contracted = exact_slot(cast(Dim, sibling[-1]), facts)
    else:
        contracted = exact_slot(cast(Dim, sibling[-2] if len(sibling) >= 2 else sibling[-1]), facts)
    if rule == "dot" and not is_left:
        # The right operand is joined on its last axis but one, or on its only one.
        if len(out_demand.slots) > len(sibling) - 1:
            return suffix_demand((contracted, TOP_SLOT), min_rank=2)
        if len(out_demand.slots) < len(sibling) - 1:
            return TOP_DEMAND
    return suffix_demand((contracted,), min_rank=1)


def _drops_empty_vectors(operands: int) -> bool:
    """Return True when the library's `concatenate` of so many leaves out one of shape `(0,)`, as torch's does.

    It then reads no axis of them, so it takes an axis they do not have.
    """
    return isinstance(_SHAPE_RULES["concatenate"]([(0,)] * operands, 1), Known)


def _joined_outputs(
    out_demand: ShapeDemand, siblings: Sequence[ShapeDemand], facts: Facts | None
) -> list[ShapeDemand]:
    """What the output of a join must be, of one rank each, given what each of its proven operands asks of it.

    One demand where all of them agree with `out_demand`, or none where the
    rank stays open. Where they do not agree, no operand asked about fits, and
    one of them is at fault for another edit to mend: each then stands on its
    own.
    """
    met = functools.reduce(lambda found, sibling: meet_demand(found, sibling, facts), siblings, out_demand)
    sides = (out_demand, *siblings) if met.is_bot() else (met,)
    return [side for side in sides if side.kind is PatternKind.FIXED]


def _off_axis_demand(shape: Shape, axis: int, inserted: SlotDemand | None, facts: Facts | None) -> ShapeDemand:
    """What an operand of `shape` asks of the output of a join: its sizes, but any at `axis`.

    With `inserted`, `axis` is a new axis of the output, which that slot is for.
    """
    slots = [exact_slot(cast(Dim, d), facts) for d in shape]
    fixed = _normalize_axis(axis, len(slots) + (inserted is not None))
    if isinstance(fixed, Refused):
        return BOT_DEMAND
    if inserted is None:
        slots[fixed] = TOP_SLOT
    else:
        slots.insert(fixed, inserted)
    return fixed_demand(slots, facts=facts)


def _concatenate_backward(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand | None:
    """Sound backward demand for one operand of `concatenate`, from the output and the operands proven."""
    operands = call.get("shapes")
    axis = call.get("axis", 0)
    if not isinstance(operands, (list, tuple)) or not any(op is _Unseen.ASKED for op in operands):
        return TOP_DEMAND
    siblings = [_as_proven(op) for op in operands if op is not _Unseen.ASKED]
    proven = [s for s in siblings if s is not None and run_at(s) is None]
    all_proven = len(proven) == len(siblings)
    if axis is None:
        slot = out_demand.slots[0] if out_demand.kind is PatternKind.FIXED and len(out_demand.slots) == 1 else TOP_SLOT
        if slot.kind is not SlotKind.EXACT or slot.dim is None or not all_proven:
            return TOP_DEMAND
        rest = _left_over(slot.dim, [prod(cast(tuple[Dim, ...], s)) for s in proven], facts)
        if rest.kind is SlotKind.EXACT and rest.dim is not None:
            return numel_demand(rest.dim, facts=facts)
        return BOT_DEMAND if rest.kind is SlotKind.BOT else TOP_DEMAND
    if not isinstance(axis, int) or isinstance(axis, bool):
        return TOP_DEMAND

    dropped = BOT_DEMAND
    drops = _drops_empty_vectors(len(operands))
    if drops:
        dropped = fixed_demand((exact_slot(0),))
        if all_proven:
            left = _SHAPE_RULES["concatenate"]([(0,) if op is _Unseen.ASKED else op for op in operands], axis)
            if isinstance(left, Refused) or (
                isinstance(left, Known) and not demand_accepts(out_demand, left.value, facts)
            ):
                dropped = BOT_DEMAND
    # A sibling that may be left out says nothing about the others.
    kept = [s for s in proven if not (drops and len(s) == 1 and can_be(cast(Dim, s[0]), 0, facts))]

    outputs = _joined_outputs(out_demand, [_off_axis_demand(s, axis, None, facts) for s in kept], facts)
    if not outputs:
        return TOP_DEMAND
    found: list[ShapeDemand] = []
    for output in outputs:
        fixed = _normalize_axis(axis, len(output.slots))
        if isinstance(fixed, Refused):
            continue
        slots = list(output.slots)
        ranked = [s for s in proven if len(s) == len(slots)]
        total = slots[fixed].dim if slots[fixed].kind is SlotKind.EXACT else None
        slots[fixed] = TOP_SLOT
        if total is not None and all_proven and all(s in ranked for s in kept):
            slots[fixed] = _left_over(total, [cast(Dim, s[fixed]) for s in ranked], facts)
        found.append(fixed_demand(slots, facts=facts))
    # Where no operand has such an axis, only one that is left out fits.
    return None if not found and dropped.is_bot() else join_demand(*found, dropped)


def _left_over(total: Dim, taken: Sequence[Dim], facts: Facts | None) -> SlotDemand:
    """The size left of `total` once the sizes in `taken` are taken away."""
    rest = total
    for size in taken:
        rest = sub(rest, size)
    if isinstance(rest, AnyDim):
        return TOP_SLOT
    return BOT_SLOT if at_most(rest, -1, facts) else exact_slot(rest, facts)


def _stack_backward(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand | None:
    """Sound backward demand for one operand of `stack`: the output without its new axis, and a sibling's shape."""
    operands = call.get("shapes")
    axis = call.get("axis", 0)
    if not isinstance(operands, (list, tuple)) or not any(op is _Unseen.ASKED for op in operands):
        return TOP_DEMAND
    if not isinstance(axis, int) or isinstance(axis, bool):
        return TOP_DEMAND
    count = len(operands)
    siblings = [s for s in map(_as_proven, operands) if s is not None and run_at(s) is None]
    outputs = _joined_outputs(
        out_demand, [_off_axis_demand(s, axis, exact_slot(count), facts) for s in siblings], facts
    )
    if not outputs:
        # The new axis is `count` long, and the others are the operand's.
        volume = None if out_demand.numel is None else exact_div(out_demand.numel, count)
        return ShapeDemand(PatternKind.TOP, (), volume, max(0, out_demand.min_rank - 1))
    found: list[ShapeDemand] = []
    for output in outputs:
        fixed = _normalize_axis(axis, len(output.slots))
        if isinstance(fixed, Refused):
            continue
        slots = list(output.slots)
        # However long the operands are, there must be as many as the output asks for.
        fits = slot_accepts(slots.pop(fixed), count, facts)
        volume = None if output.numel is None else exact_div(output.numel, count)
        found.append(fixed_demand(slots, numel=volume, facts=facts) if fits else BOT_DEMAND)
    return join_demand(*found) if found else None


# --- Local algebraic parameter solvers ------------------------------------------------


def solve_step_edits(
    step: Step,
    out_demand: ShapeDemand,
    values: Mapping[str | int, Shape],
    *,
    facts: Facts | None = None,
    max_solutions: int = 32,
) -> list[Step]:
    """Solve candidate argument edits for `step` directly from input shapes and `out_demand`."""
    if out_demand.kind is PatternKind.ANY_OF:
        return _unique_steps([
            candidate for option in out_demand.options
            for candidate in solve_step_edits(step, option, values, facts=facts, max_solutions=max_solutions)
        ])
    if out_demand.kind is PatternKind.TOP and out_demand.numel is not None:
        # Of the shapes of one volume, the solvers can aim at the flat one, as `instantiate_targets` does.
        flat = fixed_demand((exact_slot(out_demand.numel),))
        return _unique_steps([
            candidate for demand in (out_demand, flat)
            for candidate in _solve_one(step, demand, values, facts, max_solutions)
        ])
    return _solve_one(step, out_demand, values, facts, max_solutions)


def _solve_one(
    step: Step,
    out_demand: ShapeDemand,
    values: Mapping[str | int, Shape],
    facts: Facts | None,
    max_solutions: int,
) -> list[Step]:
    """`solve_step_edits` for a demand on the axes, or for none."""
    rule = step.rule
    first_shape = _first_operand_shape(step, values)
    if rule in ("reduce", "reduce_shape", "arg_reduce"):
        cands = _solve_reduce(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "transpose":
        cands = _solve_transpose(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "swapaxes":
        cands = _solve_swapaxes(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "moveaxis":
        cands = _solve_moveaxis(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "squeeze":
        cands = _solve_squeeze(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "expand_dims":
        cands = _solve_expand_dims(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "reshape":
        cands = _solve_reshape(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "broadcast_to":
        cands = _solve_broadcast_to(step, out_demand, facts, max_solutions)
    elif rule == "index":
        cands = _solve_index(step, first_shape, out_demand, facts, max_solutions)
    elif rule in ("concatenate", "stack"):
        cands = _solve_join(step, values, out_demand, facts, max_solutions)
    elif rule in ("matmul", "dot", "inner"):
        cands = _solve_exchange(step)
    elif rule == "tensordot":
        cands = _solve_tensordot(step, values, out_demand, facts, max_solutions)
    elif rule == "vecdot":
        cands = _solve_vecdot(step, values, out_demand, facts, max_solutions)
    else:
        return []
    return _unique_steps(cands)[:max_solutions]


def _first_operand_shape(step: Step, values: Mapping[str | int, Shape]) -> Shape | None:
    """Return the proven shape of `step`'s first array operand, or None."""
    order = _field_order(step.rule)
    name = "shape" if "shape" in order else order[0] if order else None
    arg = None if name is None else _argument(step, name)
    if arg is None:
        return None
    if step.rule in ("concatenate", "stack"):
        try:
            listed = _resolve(arg, values)
        except KeyError:
            return None
        if not isinstance(listed, Sequence) or isinstance(listed, (str, bytes)) or not listed:
            return None
        arg = listed[0]
    return _shape_at(arg, values)


def _solve_transpose(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `transpose` axes via bipartite matching against `out_demand` (any rank)."""
    if in_shape is None or run_at(in_shape) is not None:
        return [_replace_fields(step, ("axes", None))]
    if not in_shape:
        # There are no axes to put in another order.
        return [_replace_fields(step, ("axes", None)), _replace_fields(step, ("axes", ()))]
    rank = len(in_shape)
    edits: list[Step] = [_replace_fields(step, ("axes", None))]
    if out_demand.kind is PatternKind.FIXED and len(out_demand.slots) == rank:
        perms = _bipartite_perms(in_shape, out_demand.slots, facts, limit)
    elif out_demand.kind is PatternKind.SUFFIX and len(out_demand.slots) <= rank:
        padded = [TOP_SLOT] * (rank - len(out_demand.slots)) + list(out_demand.slots)
        perms = _bipartite_perms(in_shape, padded, facts, limit)
    else:
        perms = _local_perm_neighbors(step, rank, limit)
    for perm in perms:
        edits.append(_replace_fields(step, ("axes", perm)))
    return edits


def _bipartite_perms(
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    facts: Facts | None,
    limit: int,
) -> list[tuple[int, ...]]:
    """Find permutations `perm` with `in_shape[perm[j]]` accepted by `target_slots[j]`.

    Those proven at every axis come first, then those that only may fit.
    Axes of one size that fit the same slots are interchangeable: every order
    of the sizes is found before a second way to write one of them.
    """
    axes = range(len(in_shape))
    proven = [[i for i in axes if slot_proven(slot, in_shape[i], facts)] for slot in target_slots]
    fitting = [
        [*sure, *(i for i in axes if i not in sure and slot_accepts(slot, in_shape[i], facts))]
        for slot, sure in zip(target_slots, proven, strict=True)
    ]
    found: dict[tuple[int, ...], None] = {}
    for options in (proven, fitting):
        kinds: list[int] = []
        for i in axes:
            alike = (
                k for k in range(i)
                if in_shape[k] == in_shape[i] and all((k in row) == (i in row) for row in options)
            )
            kinds.append(next(alike, i))
        # Each may repeat an order found before, of which there are fewer than `limit`.
        orders = list(itertools.islice(_matchings(options, kinds), 2 * limit))
        again = (_same_sizes(order, kinds, limit) for order in orders)
        for order in itertools.chain(orders, itertools.islice(itertools.chain.from_iterable(again), 3 * limit)):
            if len(found) >= limit:
                return list(found)
            found[order] = None
    return list(found)


def _matchings(options: Sequence[Sequence[int]], kinds: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """Give each slot one of its `options`, all different: every way, up to axes of one kind.

    A perfect matching is kept at every step, and a choice that leaves none is
    not entered. So the search ends at once where there is no matching, and
    each `len(options)` steps give one where there is.
    """
    rank = len(options)
    match = [-1] * rank
    fixed: set[int] = set()

    def place(slot: int, seen: set[int]) -> bool:
        """Find `slot` an axis, moving slots that are not fixed to others of their axes."""
        for axis in options[slot]:
            if axis in seen:
                continue
            seen.add(axis)
            holder = match.index(axis) if axis in match else None
            if holder is None or (holder not in fixed and place(holder, seen)):
                match[slot] = axis
                return True
        return False

    if not all(place(slot, set()) for slot in range(rank)):
        return
    # The slots with the fewest choices first.
    by_choice = sorted(range(rank), key=lambda slot: (len({kinds[axis] for axis in options[slot]}), slot))

    def choose(depth: int) -> Iterator[tuple[int, ...]]:
        if depth == rank:
            yield _in_order(match, kinds)
            return
        slot = by_choice[depth]
        taken = {match[other] for other in fixed}
        tried: set[int] = set()
        for axis in options[slot]:
            if axis in taken or kinds[axis] in tried:
                continue
            tried.add(kinds[axis])
            before = list(match)
            holder = match.index(axis)
            fixed.add(slot)
            if holder != slot:
                match[slot], match[holder] = axis, -1
            if holder == slot or place(holder, {axis}):
                yield from choose(depth + 1)
            fixed.discard(slot)
            match[:] = before

    yield from choose(0)


def _in_order(match: Sequence[int], kinds: Sequence[int]) -> tuple[int, ...]:
    """`match` with the axes of each kind in the order they have in the operand."""
    axes = {kind: iter(sorted(axis for axis in match if kinds[axis] == kind)) for kind in {*kinds}}
    return tuple(next(axes[kinds[axis]]) for axis in match)


def _same_sizes(order: Sequence[int], kinds: Sequence[int], limit: int) -> Iterator[tuple[int, ...]]:
    """The orders that give the sizes `order` gives: axes of one kind change places, up to `limit` ways for each."""
    groups = [[axis for axis in sorted(order) if kinds[axis] == kind] for kind in sorted({*kinds})]
    # `product` holds all that it is given, so it is not given each order of ten axes.
    ways = [list(itertools.islice(itertools.permutations(group), limit)) for group in groups]
    for shuffled in itertools.product(*ways):
        moved = dict(zip(itertools.chain(*groups), itertools.chain(*shuffled), strict=True))
        yield tuple(moved[axis] for axis in order)


def _local_perm_neighbors(step: Step, rank: int, limit: int) -> list[tuple[int, ...]]:
    """Identity, reverse and swaps, those near the axes a step names first, then the other orders up to `limit`."""
    written = _argument(step, "axes")
    if rank and isinstance(written, Sequence) and not isinstance(written, (str, bytes)):
        try:
            base_list = [int(a) % rank for a in written]
            if len(base_list) == rank and sorted(base_list) == list(range(rank)):
                base = base_list
            else:
                base = list(range(rank))
        except (TypeError, ValueError):
            base = list(range(rank))
    else:
        base = list(range(rank))
    out: list[tuple[int, ...]] = [tuple(range(rank)), tuple(reversed(range(rank))), tuple(reversed(base))]
    for i in range(rank):
        for j in range(i + 1, rank):
            swapped = list(range(rank))
            swapped[i], swapped[j] = swapped[j], swapped[i]
            out.append(tuple(swapped))
    # The first `limit` orders of all hold as many new ones as there is room for, or every order there is.
    out += itertools.islice(itertools.permutations(range(rank)), limit)
    return list(dict.fromkeys(out))[:limit]


def _solve_swapaxes(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `swapaxes` pairs matching `out_demand`: two axes, or last one axis with itself, which leaves all as is."""
    if in_shape is None or run_at(in_shape) is not None:
        return []
    rank = len(in_shape)
    first, second = _argument(step, "axis1"), _argument(step, "axis2")
    edits: list[Step] = []
    for i, j in (*itertools.combinations(range(rank), 2), *((i, i) for i in range(rank))):
        swapped = list(in_shape)
        swapped[i], swapped[j] = swapped[j], swapped[i]
        if demand_accepts(out_demand, tuple(swapped), facts):
            # An axis the user wrote stays where he wrote it.
            turned = i != first and j != second and (j == first or i == second)
            edits.append(_replace_fields(step, ("axis1", j if turned else i), ("axis2", i if turned else j)))
            if len(edits) >= limit:
                return edits
    return edits


def _solve_moveaxis(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `moveaxis(src, dst)` pairs matching `out_demand`."""
    if in_shape is None or run_at(in_shape) is not None:
        return []
    rank = len(in_shape)
    # Two axes side by side change places by either's move, and a move to its own place does nothing: the first
    # spelling of each order goes first, so that the limit leaves out second spellings before other orders.
    orders: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for src in range(rank):
        for dst in range(rank):
            orders.setdefault(_moveaxis_perm(rank, src, dst), []).append((src, dst))
    fitting = [
        moves for perm, moves in orders.items() if demand_accepts(out_demand, tuple(in_shape[k] for k in perm), facts)
    ]
    spelled = [moves[0] for moves in fitting] + [move for moves in fitting for move in moves[1:]]
    return [_replace_fields(step, ("source", src), ("destination", dst)) for src, dst in spelled[:limit]]


def _solve_reduce(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `(axis, keepdims)` via DP subsequence alignment for any rank."""
    keepdims = bool(_argument(step, "keepdims", False))
    # An arg reduction takes one axis or all of them, never a tuple.
    one_axis = step.rule == "arg_reduce"
    edits: list[Step] = []
    edits.append(_replace_fields(step, ("keepdims", not keepdims)))
    if in_shape is None or run_at(in_shape) is not None:
        return edits
    rank = len(in_shape)

    # Always try toggling keepdims with the existing axis first.
    if out_demand.kind is PatternKind.FIXED:
        t_slots = out_demand.slots
        # keepdims=True solutions (exact rank match: dropped axes must accept 1).
        if len(t_slots) == rank:
            dropped = [
                i for i in range(rank)
                if not slot_accepts(t_slots[i], in_shape[i], facts) and slot_accepts(t_slots[i], 1, facts)
            ]
            # Also try dropping any single axis where target accepts 1 (e.g. axis=-1 -> keepdims=True).
            # An axis that only may fit as it is, such as `B` where 1 is asked for, may have to go too.
            doubtful = [
                i for i in range(rank)
                if not slot_proven(t_slots[i], in_shape[i], facts) and slot_accepts(t_slots[i], 1, facts)
            ]
            for found in (dropped, doubtful):
                if found and (len(found) == 1 or not one_axis):
                    axis_val: Any = found[0] if len(found) == 1 else tuple(found)
                    edits.append(_reduction(step, axis_val, True))
            for i in range(rank):
                if slot_accepts(t_slots[i], 1, facts):
                    kept_ok = all(slot_accepts(t_slots[j], in_shape[j], facts) for j in range(rank) if j != i)
                    if kept_ok:
                        edits.append(_reduction(step, i, True))
        # keepdims=False solutions via DP subsequence alignment (skip degenerate axis=(), except
        # for an operand with no axes, where dropping none of them is axis=None).
        for drop_axes in _subsequence_drops(in_shape, t_slots, facts, limit):
            if not drop_axes and rank:
                continue
            axis_val = None if len(drop_axes) == rank else (drop_axes[0] if len(drop_axes) == 1 else drop_axes)
            edits.append(_reduction(step, axis_val, False))
            if len(edits) >= limit:
                return edits
        edits += _single_reductions(step, in_shape, out_demand, facts)
        if rank and not one_axis and demand_proven(out_demand, in_shape, facts):
            # The operand is what is asked for. Where none of its axes is 1, only a reduction over no axis gives it.
            if not any(equal(cast(Dim, size), 1, facts) for size in in_shape):
                edits.append(_reduction(step, (), keepdims))
    elif out_demand.kind is PatternKind.SUFFIX:
        t_slots = out_demand.slots
        # For suffix demands (like broadcast upstream), check keepdims=True first.
        cur_axis = _argument(step, "axis")
        if cur_axis is None:
            edits.append(_reduction(step, None, True))
        elif isinstance(cur_axis, int):
            edits.append(_reduction(step, cur_axis, True))
        for i in range(rank):
            edits.append(_reduction(step, i, True))
        if len(t_slots) <= rank:
            padded = [TOP_SLOT] * (rank - len(t_slots)) + list(t_slots)
            for i in range(rank):
                if slot_accepts(padded[i], 1, facts):
                    edits.append(_reduction(step, i, True))
        # A result shorter than the suffix fits too, where the axes it lacks may be 1, and so does a longer one.
        for slots in _suffix_results(t_slots, rank, facts):
            for drop_axes in _subsequence_drops(in_shape, slots, facts, limit):
                if not drop_axes:
                    continue
                axis_val = None if len(drop_axes) == rank else (drop_axes[0] if len(drop_axes) == 1 else drop_axes)
                edits.append(_reduction(step, axis_val, False))
                if len(edits) >= limit:
                    return edits
        edits += _single_reductions(step, in_shape, out_demand, facts)
    else:
        # Unconstrained demand, or a volume: try None, each single axis, then each pair.
        edits.append(_replace_fields(step, ("axis", None)))
        for i in range(rank):
            edits.append(_replace_fields(step, ("axis", i)))
            if i:
                edits.append(_replace_fields(step, ("axis", i - rank)))
        edits += _single_reductions(step, in_shape, out_demand, facts)
        if not one_axis and rank > 2:
            edits += [
                _reduction(step, pair, kept)
                for kept in (keepdims, not keepdims) for pair in itertools.combinations(range(rank), 2)
            ]
    return edits


def _suffix_results(slots: Sequence[SlotDemand], rank: int, facts: Facts | None) -> list[tuple[SlotDemand, ...]]:
    """The axes a suffix `slots` asks of a result of each rank below `rank`: of its own length, shorter, then longer."""
    k = len(slots)
    lengths = (k, *range(k - 1, -1, -1), *range(k + 1, rank))
    return [
        (*(TOP_SLOT,) * (length - k), *slots[max(0, k - length):])
        for length in lengths
        if length <= rank and all(slot_accepts(slot, 1, facts) for slot in slots[:max(0, k - length)])
    ]


def _reduction(step: Step, axis: Any, keepdims: bool) -> Step:
    """The reduction `step` over `axis`, with `keepdims` written only where it changes."""
    if bool(_argument(step, "keepdims", False)) == keepdims:
        return _replace_fields(step, ("axis", axis))
    return _replace_fields(step, ("axis", axis), ("keepdims", keepdims))


def _single_reductions(step: Step, in_shape: Shape, out_demand: ShapeDemand, facts: Facts | None) -> list[Step]:
    """Reductions of `in_shape` over one axis, or over all, whose result `out_demand` accepts."""
    rank = len(in_shape)
    edits: list[Step] = []
    for keepdims in (False, True):
        for axis in (*range(rank), None):
            kept: Shape = tuple(
                1 if i == axis or axis is None else size
                for i, size in enumerate(in_shape) if keepdims or not (i == axis or axis is None)
            )
            if demand_accepts(out_demand, kept, facts):
                edits.append(_reduction(step, axis, keepdims))
    return edits


def _subsequence_drops(
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    facts: Facts | None,
    limit: int,
) -> list[tuple[int, ...]]:
    """Use DP subsequence alignment to find dropped axes turning `in_shape` into `target_slots`."""
    n = len(in_shape)
    m = len(target_slots)
    if m > n:
        return []
    # dp[i][j] = True iff target_slots[j:] can match a subsequence of in_shape[i:].
    dp = [[False] * (m + 1) for _ in range(n + 1)]
    dp[n][m] = True
    for i in range(n - 1, -1, -1):
        dp[i][m] = True
        for j in range(m - 1, -1, -1):
            skip = dp[i + 1][j]
            take = slot_accepts(target_slots[j], in_shape[i], facts) and dp[i + 1][j + 1]
            dp[i][j] = skip or take
    if not dp[0][0]:
        return []
    out: list[tuple[int, ...]] = []
    _collect_subseq_drops(0, 0, in_shape, target_slots, dp, facts, [], out, limit)
    return out


def _collect_subseq_drops(
    i: int,
    j: int,
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    dp: Sequence[Sequence[bool]],
    facts: Facts | None,
    dropped: list[int],
    out: list[tuple[int, ...]],
    limit: int,
) -> None:
    """Reconstruct dropped-axis tuples from the DP reachability table."""
    if len(out) >= limit:
        return
    if j == len(target_slots):
        out.append(tuple(dropped) + tuple(range(i, len(in_shape))))
        return
    if i == len(in_shape):
        return
    # Prefer keeping matching axes before dropping them.
    if slot_accepts(target_slots[j], in_shape[i], facts) and dp[i + 1][j + 1]:
        _collect_subseq_drops(i + 1, j + 1, in_shape, target_slots, dp, facts, dropped, out, limit)
    if dp[i + 1][j]:
        dropped.append(i)
        _collect_subseq_drops(i + 1, j, in_shape, target_slots, dp, facts, dropped, out, limit)
        dropped.pop()


def _solve_squeeze(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `squeeze` axes using unit-axis subsequence alignment (any rank)."""
    edits: list[Step] = [_replace_fields(step, ("axis", None))]
    if in_shape is None or run_at(in_shape) is not None:
        return edits
    rank = len(in_shape)
    unit_axes = [i for i in range(rank) if not isinstance(in_shape[i], Run) and equal(cast(Dim, in_shape[i]), 1, facts)]
    if out_demand.kind is PatternKind.FIXED:
        for dropped in _subsequence_drops(in_shape, out_demand.slots, facts, limit):
            if all(i in unit_axes for i in dropped):
                axis_val: Any = None if not dropped else (dropped[0] if len(dropped) == 1 else dropped)
                if axis_val is not None:
                    edits.append(_replace_fields(step, ("axis", axis_val)))
    for i in unit_axes:
        edits.append(_replace_fields(step, ("axis", i)))
    return edits


def _solve_expand_dims(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `expand_dims` insertion axes using subsequence alignment (any rank)."""
    if in_shape is None or run_at(in_shape) is not None:
        return []
    rank = len(in_shape)
    edits: list[Step] = []
    if out_demand.kind is PatternKind.FIXED and len(out_demand.slots) > rank:
        for inserted in _unit_positions(in_shape, out_demand.slots, facts, limit):
            axis_val: Any = inserted[0] if len(inserted) == 1 else inserted
            edits.append(_replace_fields(step, ("axis", axis_val)))
    if not edits:
        new_rank = rank + 1
        for i in range(-new_rank, new_rank):
            edits.append(_replace_fields(step, ("axis", i)))
            if len(edits) >= limit:
                break
    return edits


def _unit_positions(
    sizes: Sequence[Dim | Run], slots: Sequence[SlotDemand], facts: Facts | None, limit: int
) -> list[tuple[int, ...]]:
    """Where to put axes of size 1 so that `sizes`, in their order, and those fit `slots`: one tuple for each way."""
    m, rank = len(slots), len(sizes)
    if m < rank:
        return []
    # Align the sizes as a subsequence of the slots; gaps must accept 1.
    dp = [[False] * (rank + 1) for _ in range(m + 1)]
    dp[m][rank] = True
    for i in range(m - 1, -1, -1):
        dp[i][rank] = slot_accepts(slots[i], 1, facts) and dp[i + 1][rank]
        for j in range(rank - 1, -1, -1):
            skip = slot_accepts(slots[i], 1, facts) and dp[i + 1][j]
            take = slot_accepts(slots[i], sizes[j], facts) and dp[i + 1][j + 1]
            dp[i][j] = skip or take
    out: list[tuple[int, ...]] = []
    if dp[0][0]:
        _collect_expand_positions(0, 0, sizes, slots, dp, facts, [], out, limit)
    return out


def _collect_expand_positions(
    i: int,
    j: int,
    in_shape: Sequence[Dim | Run],
    target_slots: Sequence[SlotDemand],
    dp: Sequence[Sequence[bool]],
    facts: Facts | None,
    inserted: list[int],
    out: list[tuple[int, ...]],
    limit: int,
) -> None:
    """Reconstruct inserted axis tuples for `expand_dims` from the DP table."""
    if len(out) >= limit:
        return
    if j == len(in_shape):
        rest = tuple(range(i, len(target_slots)))
        if all(slot_accepts(target_slots[k], 1, facts) for k in rest):
            out.append(tuple(inserted) + rest)
        return
    if i == len(target_slots):
        return
    if slot_accepts(target_slots[i], in_shape[j], facts) and dp[i + 1][j + 1]:
        _collect_expand_positions(i + 1, j + 1, in_shape, target_slots, dp, facts, inserted, out, limit)
    if slot_accepts(target_slots[i], 1, facts) and dp[i + 1][j]:
        inserted.append(i)
        _collect_expand_positions(i + 1, j, in_shape, target_slots, dp, facts, inserted, out, limit)
        inserted.pop()


def _solve_reshape(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `reshape` `newshape` directly from `out_demand` at any DAG depth."""
    if not _has_field(step, "newshape"):
        return []
    edits: list[Step] = []

    # Instantiate concrete target shapes directly from out_demand.
    for target in instantiate_targets(out_demand, in_shape, facts=facts, limit=limit):
        edits.append(_replace_fields(step, ("newshape", target)))

    # Also try replacing one open dim with -1 if the demand has an open slot.
    if out_demand.kind is PatternKind.FIXED:
        open_idx = [i for i, s in enumerate(out_demand.slots) if s.kind is not SlotKind.EXACT]
        if len(open_idx) == 1:
            idx = open_idx[0]
            spec: list[Any] = [s.dim if s.kind is SlotKind.EXACT else -1 for s in out_demand.slots]
            if all(d is not None for d in spec):
                edits.append(_replace_fields(step, ("newshape", tuple(spec))))
            if in_shape is not None and run_at(in_shape) is None:
                in_vol = prod(cast(tuple[Dim, ...], in_shape))
                others = prod(tuple(spec[i] for i in range(len(spec)) if i != idx))
                quot = exact_div(in_vol, others)
                if quot is not None:
                    exact_spec = list(spec)
                    exact_spec[idx] = quot
                    edits.append(_replace_fields(step, ("newshape", tuple(exact_spec))))

    # One entry of the written newshape anew: the size the others leave it, and -1.
    newshape = _argument(step, "newshape")
    if isinstance(newshape, Sequence) and not isinstance(newshape, (str, bytes)):
        dims = list(newshape)
        if -1 not in dims and "-1" not in dims:
            for i in range(len(dims)):
                left = _size_left(in_shape, (*dims[:i], *dims[i + 1:]))
                for size in (-1,) if left is None else (left, -1):
                    edits.append(_replace_fields(step, ("newshape", (*dims[:i], size, *dims[i + 1:]))))
    edits.append(_replace_fields(step, ("newshape", (-1,))))
    for target in rearranged_targets(out_demand, in_shape, facts=facts, limit=limit):
        edits.append(_replace_fields(step, ("newshape", target)))
    return edits


def _size_left(in_shape: Shape | None, others: Sequence[Any]) -> Dim | None:
    """The size that one more axis has where `others` and it hold the elements of `in_shape`, None where not known."""
    if in_shape is None or run_at(in_shape) is not None:
        return None
    try:
        sizes = as_shape(tuple(others))
    except (TypeError, ValueError):
        return None
    if run_at(sizes) is not None or any(isinstance(size, AnyDim) for size in sizes):
        return None
    return exact_div(prod(cast(tuple[Dim, ...], in_shape)), prod(cast(tuple[Dim, ...], sizes)))


def _solve_broadcast_to(
    step: Step,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `broadcast_to` target directly from `out_demand` at any DAG depth."""
    if not _has_field(step, "target"):
        return []
    edits: list[Step] = []
    for target in instantiate_targets(out_demand, None, facts=facts, limit=limit):
        edits.append(_replace_fields(step, ("target", target)))
    return edits


def _solve_index(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve basic `index` key edits: add/remove/move `None` and int <-> unit-slice."""
    del in_shape, out_demand, facts
    if not _has_field(step, "key"):
        return []
    key = _argument(step, "key")
    items: list[Any] = list(key) if isinstance(key, tuple) else [key]
    variants: list[object] = []
    seen: set[str] = set()

    # Toggle integer indices to length-1 slices to preserve axes.
    for i, item in enumerate(items):
        if isinstance(item, int) and not isinstance(item, bool):
            stop = None if item == -1 else item + 1
            changed = list(items)
            changed[i] = slice(item, stop)
            _append_key(variants, seen, changed[0] if len(changed) == 1 else tuple(changed))

    # Remove each existing None.
    for i, item in enumerate(items):
        if item is None:
            rest = [x for j, x in enumerate(items) if j != i]
            _append_key(variants, seen, rest[0] if len(rest) == 1 else tuple(rest))

    # Insert a None at every position.
    for pos in range(len(items) + 1):
        _append_key(variants, seen, tuple([*items[:pos], None, *items[pos:]]))

    # Move an existing None or strip all Nones.
    for i, item in enumerate(items):
        if item is not None:
            rest = [x for j, x in enumerate(items) if j != i]
            for pos in range(len(rest) + 1):
                _append_key(variants, seen, tuple([*rest[:pos], item, None, *rest[pos:]]))
                _append_key(variants, seen, tuple([*rest[:pos], None, item, *rest[pos:]]))
    _append_key(variants, seen, tuple(x for x in items if x is not None))

    return [_replace_fields(step, ("key", variant)) for variant in variants[:limit]]


def _append_key(out: list[object], seen: set[str], variant: object) -> None:
    """Append an index key variant unless its repr was already seen."""
    text = repr(variant)
    if text not in seen:
        seen.add(text)
        out.append(variant)


def _solve_join(
    step: Step,
    values: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `concatenate` and `stack` axis by checking off-axis compatibility."""
    del out_demand, facts
    first = _first_operand_shape(step, values)
    if first is None or run_at(first) is not None:
        return []
    rank = len(first) + (1 if step.rule == "stack" else 0)
    edits: list[Step] = []
    for axis in range(-rank, rank):
        edits.append(_replace_fields(step, ("axis", axis)))
        if len(edits) >= limit:
            break
    return edits


def _solve_exchange(step: Step) -> list[Step]:
    """Exchange the two operands of a binary contraction."""
    if len(step.args) != 2:
        return []
    return [Step(step.rule, step.args[1], step.args[0], **dict(step.kwargs))]


def _solve_tensordot(
    step: Step,
    values: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `tensordot` operand exchange or contraction `axes`."""
    del out_demand
    edits = _solve_exchange(step)
    if len(step.args) != 2:
        return edits
    a = _shape_at(step.args[0], values)
    b = _shape_at(step.args[1], values)
    if a is None or b is None or run_at(a) is not None or run_at(b) is not None:
        return edits
    max_n = min(len(a), len(b))
    for count in range(max_n + 1):
        edits.append(_replace_fields(step, ("axes", count)))
        if len(edits) >= limit:
            return edits
    for i in range(len(a)):
        for j in range(len(b)):
            if equal(cast(Dim, a[i]), cast(Dim, b[j]), facts):
                edits.append(_replace_fields(step, ("axes", ([i], [j]))))
                if len(edits) >= limit:
                    return edits
    return edits


def _solve_vecdot(
    step: Step,
    values: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `vecdot` contraction axis."""
    del out_demand, facts
    if len(step.args) < 2:
        return []
    a = _shape_at(step.args[0], values)
    b = _shape_at(step.args[1], values)
    if a is None or b is None or run_at(a) is not None or run_at(b) is not None:
        return []
    rank = max(len(a), len(b))
    edits: list[Step] = []
    for axis in range(-rank, rank):
        edits.append(_replace_fields(step, ("axis", axis)))
        if len(edits) >= limit:
            break
    return edits


_MAX_CONSIDERED = 256
"""How many shapes of one kind are looked at for the targets of one demand, fitting or not."""


def instantiate_targets(
    demand: ShapeDemand,
    source_shape: Shape | None,
    *,
    facts: Facts | None = None,
    limit: int = 16,
) -> list[Shape]:
    """Instantiate target shapes satisfying `demand`, as large as `source_shape` where that is known."""
    found = [
        target for option in _options(demand)
        for target in _kept_targets(_demanded_shapes(option, source_shape, facts), source_shape, facts, limit)
    ]
    return list(dict.fromkeys(found))


def rearranged_targets(
    demand: ShapeDemand,
    source_shape: Shape | None,
    *,
    facts: Facts | None = None,
    limit: int = 16,
) -> list[Shape]:
    """The shapes `demand` accepts that hold the axes of `source_shape` in another order.

    They serve where `demand` gives no shape to aim at, such as `rank>=1`
    from a product whose other sizes are open. Two axes exchanged come first,
    the last ones before others, then one axis moved, then the other orders.
    """
    if source_shape is None or run_at(source_shape) is not None:
        return []
    orders = dict.fromkeys(itertools.islice(_rearranged(source_shape), _MAX_CONSIDERED))
    return list(itertools.islice((shape for shape in orders if demand_accepts(demand, shape, facts)), limit))


def resized_targets(demand: ShapeDemand, source_shape: Shape, *, facts: Facts | None = None) -> list[Shape]:
    """The shapes `demand` accepts that `source_shape` gives with one axis of size 1 put in, then with one taken out."""
    rank = len(source_shape)
    # A missing axis in front counts as a 1, so one is put there only where the rank asks for it.
    places = range(0 if demand.min_rank > rank else 1, rank + 1)
    ones = [at for at, size in enumerate(source_shape) if equal(cast(Dim, size), 1, facts)]
    shapes = [(*source_shape[:at], 1, *source_shape[at:]) for at in places]
    shapes += [(*source_shape[:at], *source_shape[at + 1:]) for at in ones]
    return [shape for shape in dict.fromkeys(shapes) if demand_accepts(demand, shape, facts)]


def _kept_targets(
    shapes: Iterator[Shape], source_shape: Shape | None, facts: Facts | None, limit: int
) -> list[Shape]:
    """The first `limit` different `shapes` that may be as large as `source_shape`, where it is known."""
    volume = None
    if source_shape is not None and run_at(source_shape) is None:
        volume = prod(cast(tuple[Dim, ...], source_shape))
    out: dict[Shape, None] = {}
    for shape in shapes:
        if shape in out or (volume is not None and unequal(prod(cast(tuple[Dim, ...], shape)), volume, facts)):
            continue
        out[shape] = None
        if len(out) >= limit:
            break
    return list(out)


def _rearranged(shape: Shape) -> Iterator[Shape]:
    """Every order of the axes of `shape`: one exchange first, then one move, then all."""
    axes = range(len(shape))
    for j in reversed(axes):
        for i in reversed(range(j)):
            order = list(axes)
            order[i], order[j] = j, i
            yield tuple(shape[k] for k in order)
    for source in axes:
        for destination in axes:
            yield tuple(shape[k] for k in _moveaxis_perm(len(shape), source, destination))
    yield from itertools.permutations(shape)


def _demanded_shapes(demand: ShapeDemand, source_shape: Shape | None, facts: Facts | None) -> Iterator[Shape]:
    """The shapes that `demand`, which is no join, writes out by itself, likeliest first."""
    if demand.kind is PatternKind.TOP:
        if demand.numel is not None:
            yield (demand.numel,)
        return
    source = None if source_shape is None or run_at(source_shape) is not None else source_shape
    slots = demand.slots
    if demand.kind is PatternKind.FIXED:
        yield from _sized_shapes(slots, source, demand.numel, facts)
        return
    if source is None:
        if all(s.kind is SlotKind.EXACT and s.dim is not None for s in slots):
            yield tuple(s.dim for s in slots if s.dim is not None)
        return

    # A suffix is lined up with the last axes of the source.
    rank = max(len(source), len(slots), demand.min_rank)
    aligned = (*(TOP_SLOT,) * (rank - len(slots)), *slots)
    have = (*(1,) * (rank - len(source)), *cast(tuple[Dim, ...], source))
    choices = []
    for slot, size in zip(aligned, have, strict=True):
        if slot.dim is None:
            choices.append([size])
        elif slot.kind is SlotKind.EXACT:
            choices.append([slot.dim])
        else:
            choices.append([1, slot.dim] if equal(size, 1, facts) else [slot.dim])
    shapes: list[Iterator[Shape]] = [itertools.islice(itertools.product(*choices), _MAX_CONSIDERED)]
    # The source may also give as few axes as the demand allows, `(A, C*D)` from `(A, C, D)`.
    least = max(len(slots), demand.min_rank)
    shapes.append(_sized_shapes(aligned[rank - least:], source, demand.numel, facts))
    shapes += [_with_unit_axes(source, aligned[rank - length:], facts) for length in range(least, rank + 1)]
    for shape in itertools.chain(*shapes):
        # A missing axis in front counts as a 1, so the source gets no new one there.
        new = _leading_ones(shape) - _leading_ones(source)
        yield shape[max(0, min(new, len(shape) - max(demand.min_rank, len(source)))):]


def _leading_ones(shape: Shape) -> int:
    """How many axes of size 1 `shape` starts with."""
    return sum(1 for _ in itertools.takewhile(lambda size: size == 1, shape))


def _sized_shapes(
    slots: Sequence[SlotDemand], source: Shape | None, numel: Dim | None, facts: Facts | None
) -> Iterator[Shape]:
    """The shapes with one axis for each of `slots`, of the sizes these ask for and those of `source`."""
    choices = [_slot_options(slot, source, idx, len(slots), facts) for idx, slot in enumerate(slots)]
    for sizes in itertools.islice(itertools.product(*choices), _MAX_CONSIDERED):
        if numel is None or not unequal(prod(sizes), numel, facts):
            yield sizes
    if source is not None:
        yield from _with_unit_axes(source, slots, facts)
        yield from _with_open_axis_filled(source, slots, facts)


def _with_unit_axes(source: Shape, slots: Sequence[SlotDemand], facts: Facts | None) -> Iterator[Shape]:
    """The axes of `source` that are not 1, in their order, with a 1 in each slot left over: `(n, 1)` from `(n,)`."""
    kept = [size for size in cast(tuple[Dim, ...], source) if not equal(size, 1, facts)]
    for ones in _unit_positions(kept, slots, facts, 32):
        sizes = iter(kept)
        yield tuple(1 if i in ones else next(sizes) for i in range(len(slots)))


def _with_open_axis_filled(source: Shape, slots: Sequence[SlotDemand], facts: Facts | None) -> Iterator[Shape]:
    """The sizes `slots` ask for, with the one open axis as large as the elements of `source` leave it."""
    open_axes = [i for i, slot in enumerate(slots) if slot.dim is None] or [
        i for i, slot in enumerate(slots) if slot.kind is not SlotKind.EXACT
    ]
    if len(open_axes) != 1:
        return
    sizes = [1 if i in open_axes or slot.dim is None else slot.dim for i, slot in enumerate(slots)]
    size = exact_div(prod(cast(tuple[Dim, ...], source)), prod(sizes))
    if size is not None and slot_accepts(slots[open_axes[0]], size, facts):
        sizes[open_axes[0]] = size
        yield tuple(sizes)


def _slot_options(
    slot: SlotDemand,
    source_shape: Shape | None,
    idx: int,
    target_rank: int,
    facts: Facts | None,
) -> list[Dim]:
    """Return candidate concrete dimensions for one slot in `FIXED` instantiation."""
    if slot.kind is SlotKind.EXACT and slot.dim is not None:
        return [slot.dim]
    if slot.kind is SlotKind.BCAST and slot.dim is not None:
        if source_shape is not None and run_at(source_shape) is None and idx < len(source_shape):
            d = cast(Dim, source_shape[idx])
            if equal(d, 1, facts):
                return [1, slot.dim]
        return [slot.dim, 1]
    if source_shape is not None and run_at(source_shape) is None:
        # Try matching position from front or back if rank matches.
        if len(source_shape) == target_rank:
            return [cast(Dim, source_shape[idx])]
        back = target_rank - idx
        if back <= len(source_shape):
            return [cast(Dim, source_shape[-back])]
    return []


def _unique_steps(steps: Sequence[Step]) -> list[Step]:
    """Deduplicate steps preserving first occurrence order."""
    out: list[Step] = []
    seen: set[tuple[str, str, str]] = set()
    for step in steps:
        key = (step.rule, repr(step.args), repr(sorted(step.kwargs.items())))
        if key not in seen:
            seen.add(key)
            out.append(step)
    return out

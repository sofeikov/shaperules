"""Shape-demand meet-semilattice and backward adjoints.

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
- Local step-parameter solvers live in `shaperules._step_edits` and are
  re-exported lazily here.
"""
from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from . import forms
from ._context import LIBRARY
from ._libraries import Library
from ._read import as_integer, is_scalar_int
from .axes import _normalize_axis
from .cases import AllOf, Case, Cases, Compare, Condition, Split
from .chains import _SHAPE_RULES, Ref, Step, _rule_signature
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
from .rules import Rule

ArgLoc: TypeAlias = int | str | tuple[int | str, ...]
"""Location of an operand `Ref` in a `Step`.

A position `i` in `Step.args` or a name in `Step.kwargs`; inside a sequence,
a tuple of that and the index there: `(0, 1)`, or `("shapes", 1)`.
"""

EdgeDemand: TypeAlias = tuple[ArgLoc, Ref, "ShapeDemand"]
"""A backward demand attached to one operand edge of a step."""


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


def _dim_key(dim: Dim) -> tuple[str, str]:
    """Return a deterministic sort key for dimensions."""
    return (fmt(dim), repr(dim))


def _dedup_dims(dims: Sequence[Dim], facts: Facts | None) -> list[Dim]:
    """Deduplicate dimensions modulo `equal(..., facts)`, keeping the minimum key per class."""
    kept: list[Dim] = []
    for dim in sorted(set(dims), key=_dim_key):
        if not any(equal(prev, dim, facts) for prev in kept):
            kept.append(dim)
    return kept


@dataclass(frozen=True, slots=True)
class SlotDemand:
    """One axis constraint in the bounded meet-semilattice `S`.

    Represents the conjunction:
    - `bot=True`: unsatisfiable (`⊥`)
    - otherwise: `lo <= x`, `x <= hi` (when `hi is not None`),
      `x == d` for every `d` in `exact`, and `x == 1 or x == d` for every `d` in `bcast`.
    """

    lo: int = 0
    hi: int | None = None
    exact: frozenset[Dim] = frozenset()
    bcast: frozenset[Dim] = frozenset()
    bot: bool = False

    def is_bot(self) -> bool:
        """Return True when this slot constraint is unsatisfiable."""
        return self.bot

    def is_top(self) -> bool:
        """Return True when this slot imposes no constraint."""
        return not self.bot and self.lo == 0 and self.hi is None and not self.exact and not self.bcast

    @property
    def kind(self) -> SlotKind:
        """Return the primary `SlotKind` for compatibility with single-constraint callers."""
        if self.bot:
            return SlotKind.BOT
        if self.exact:
            return SlotKind.EXACT
        if self.bcast:
            return SlotKind.BCAST
        if self.hi is not None:
            return SlotKind.AT_MOST
        if self.lo > 0:
            return SlotKind.AT_LEAST
        return SlotKind.TOP

    @property
    def dim(self) -> Dim | None:
        """Return the canonical representative dimension for `exact` or `bcast`, or `None`."""
        if self.exact:
            return min(self.exact, key=_dim_key)
        if self.bcast:
            return min(self.bcast, key=_dim_key)
        return None

    @property
    def bound(self) -> int:
        """Return the numeric bound for pure `AT_MOST` or `AT_LEAST` slots."""
        if self.exact or self.bcast:
            return 0
        if self.hi is not None:
            return self.hi
        return self.lo

    def __str__(self) -> str:
        """Render this slot constraint compactly."""
        if self.bot:
            return "⊥"
        parts: list[str] = []
        if self.lo > 0:
            parts.append(f">={self.lo}")
        if self.hi is not None:
            parts.append(f"<={self.hi}")
        for d in sorted(self.exact, key=_dim_key):
            parts.append(fmt(d))
        for d in sorted(self.bcast, key=_dim_key):
            parts.append(f"1|{fmt(d)}")
        return "&".join(parts) if parts else "?"


TOP_SLOT = SlotDemand()
"""Unconstrained slot accepting any size."""

BOT_SLOT = SlotDemand(bot=True)
"""Contradictory slot accepting no size."""


def _norm_slot(
    lo: int = 0,
    hi: int | None = None,
    exact: frozenset[Dim] = frozenset(),
    bcast: frozenset[Dim] = frozenset(),
    facts: Facts | None = None,
) -> SlotDemand:
    """Canonicalize a conjunction of axis constraints, returning `BOT_SLOT` on contradiction."""
    if lo < 0:
        lo = 0
    if hi is not None:
        if hi < 0 or lo > hi:
            return BOT_SLOT
        if lo == hi:
            exact = exact | frozenset((lo,))
            lo, hi = 0, None

    if not exact and not bcast:
        return SlotDemand(lo=lo, hi=hi)

    raw_exact: list[Dim] = []
    for d in exact:
        s = facts.simplify(d) if facts is not None else d
        if not isinstance(s, AnyDim):
            raw_exact.append(s)
    raw_bcast: list[Dim] = []
    for d in bcast:
        s = facts.simplify(d) if facts is not None else d
        if not isinstance(s, AnyDim):
            raw_bcast.append(s)

    ex = _dedup_dims(raw_exact, facts)
    bc = _dedup_dims(raw_bcast, facts)

    while True:
        changed = False
        ints = [d for d in ex if isinstance(d, int)]
        if len(ints) > 1:
            return BOT_SLOT
        if ints:
            k = ints[0]
            if k < lo or (hi is not None and k > hi):
                return BOT_SLOT
            lo, hi = 0, None
            if k == 1 and bc:
                bc = []
                changed = True
            elif k != 1 and bc:
                ex = _dedup_dims([*ex, *bc], facts)
                bc = []
                changed = True

        for i, d in enumerate(ex):
            if lo > 0 and at_most(d, lo - 1, facts):
                return BOT_SLOT
            if hi is not None and at_least(d, hi + 1, facts):
                return BOT_SLOT
            for d2 in ex[i + 1:]:
                if unequal(d, d2, facts):
                    return BOT_SLOT

        if not bc:
            break

        must_ne_one = (
            lo >= 2
            or (hi is not None and hi == 0)
            or any(unequal(d, 1, facts) for d in ex)
        )
        if must_ne_one:
            ex = _dedup_dims([*ex, *bc], facts)
            bc = []
            continue

        if any(equal(d, 1, facts) for d in bc):
            ex = _dedup_dims([*ex, 1], facts)
            bc = []
            continue

        new_bc = [b for b in bc if not any(equal(b, e, facts) for e in ex)]
        if len(new_bc) != len(bc):
            bc = new_bc
            changed = True

        force_one = False
        for i, b in enumerate(bc):
            if lo > 0 and at_most(b, lo - 1, facts):
                force_one = True
                break
            if hi is not None and at_least(b, hi + 1, facts):
                force_one = True
                break
            if any(unequal(b, e, facts) for e in ex):
                force_one = True
                break
            if any(unequal(b, b2, facts) for b2 in bc[i + 1:]):
                force_one = True
                break
        if force_one:
            ex = _dedup_dims([*ex, 1], facts)
            bc = []
            continue

        if not changed:
            break

    return SlotDemand(lo=lo, hi=hi, exact=frozenset(ex), bcast=frozenset(bc))


def exact_slot(size: Dim, facts: Facts | None = None) -> SlotDemand:
    """Build an `Exact(size)` slot, returning `TOP_SLOT` for `ANY`."""
    if isinstance(size, AnyDim):
        return TOP_SLOT
    simplified = facts.simplify(size) if facts is not None else size
    return _norm_slot(exact=frozenset((simplified,)), facts=facts)


def bcast_slot(size: Dim, facts: Facts | None = None) -> SlotDemand:
    """Build a `Bcast(size)` slot accepting `1` or `size`."""
    if isinstance(size, AnyDim):
        return TOP_SLOT
    simplified = facts.simplify(size) if facts is not None else size
    if equal(simplified, 1, facts):
        return exact_slot(1, facts)
    return _norm_slot(bcast=frozenset((simplified,)), facts=facts)


def at_least_slot(bound: int) -> SlotDemand:
    """Build an `AtLeast(bound)` slot, normalizing `bound <= 0` to `TOP_SLOT`."""
    if bound <= 0:
        return TOP_SLOT
    return SlotDemand(lo=bound)


def at_most_slot(bound: int) -> SlotDemand:
    """Build an `AtMost(bound)` slot, normalizing a bound of 0 to `Exact(0)` and a negative one to `BOT_SLOT`."""
    if bound < 0:
        return BOT_SLOT
    if bound == 0:
        return SlotDemand(exact=frozenset((0,)))
    return SlotDemand(hi=bound)


def meet_slot(a: SlotDemand, b: SlotDemand, facts: Facts | None = None) -> SlotDemand:
    """Compute the sound greatest lower bound of two axis constraints."""
    if a.bot or b.bot:
        return BOT_SLOT
    if a.is_top():
        return b
    if b.is_top():
        return a
    lo = max(a.lo, b.lo)
    if a.hi is None:
        hi = b.hi
    elif b.hi is None:
        hi = a.hi
    else:
        hi = min(a.hi, b.hi)
    return _norm_slot(lo=lo, hi=hi, exact=a.exact | b.exact, bcast=a.bcast | b.bcast, facts=facts)


def slot_accepts(slot: SlotDemand, size: Dim | Run, facts: Facts | None = None) -> bool:
    """Return True when `size` may satisfy `slot` (sound over-approximation)."""
    if slot.bot:
        return False
    if slot.is_top() or isinstance(size, (AnyDim, Run)):
        return True
    if slot.lo > 0 and at_most(size, slot.lo - 1, facts):
        return False
    if slot.hi is not None and at_least(size, slot.hi + 1, facts):
        return False
    if any(unequal(size, d, facts) for d in slot.exact):
        return False
    if slot.bcast and unequal(size, 1, facts) and any(unequal(size, d, facts) for d in slot.bcast):
        return False
    return True


def slot_proven(slot: SlotDemand, size: Dim | Run, facts: Facts | None = None) -> bool:
    """Return True when `size` is proven to satisfy `slot` for all admissible sizes."""
    if slot.is_top():
        return True
    if slot.bot or isinstance(size, (AnyDim, Run)):
        return False
    if slot.lo > 0 and not at_least(size, slot.lo, facts):
        return False
    if slot.hi is not None and not at_most(size, slot.hi, facts):
        return False
    if not all(equal(size, d, facts) for d in slot.exact):
        return False
    if slot.bcast and not (equal(size, 1, facts) or all(equal(size, d, facts) for d in slot.bcast)):
        return False
    return True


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


@dataclass(frozen=True, slots=True, init=False)
class ShapeDemand:
    """An element `(pattern, numels, min_rank, unit_dims)` of the shape-demand semilattice `L`, or a finite join."""

    kind: PatternKind
    slots: tuple[SlotDemand, ...]
    numels: frozenset[Dim]
    min_rank: int
    options: tuple[ShapeDemand, ...]
    unit_dims: frozenset[Dim]

    def __init__(
        self,
        kind: PatternKind,
        slots: tuple[SlotDemand, ...] = (),
        numel: Dim | None = None,
        min_rank: int = 0,
        options: tuple[ShapeDemand, ...] = (),
        *,
        numels: frozenset[Dim] | None = None,
        unit_dims: frozenset[Dim] = frozenset(),
    ) -> None:
        all_numels = (
            numels if numels is not None else (frozenset((numel,)) if numel is not None else frozenset())
        )
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "numels", all_numels)
        object.__setattr__(self, "min_rank", min_rank)
        object.__setattr__(self, "options", options)
        object.__setattr__(self, "unit_dims", unit_dims)

    @property
    def numel(self) -> Dim | None:
        """Canonical volume constraint, or `None` when unconstrained."""
        return min(self.numels, key=_dim_key) if self.numels else None

    def is_bot(self) -> bool:
        """Return True when this demand is unsatisfiable."""
        return self.kind is PatternKind.BOT

    def is_top(self) -> bool:
        """Return True when this demand imposes no constraint."""
        return self.kind is PatternKind.TOP and not self.numels and self.min_rank == 0 and not self.unit_dims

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
        if self.numels:
            parts.extend(f"numel={fmt(v)}" for v in sorted(self.numels, key=_dim_key))
        if self.unit_dims:
            parts.extend(f"{fmt(u)}=1" for u in sorted(self.unit_dims, key=_dim_key))
        if self.min_rank > 0:
            parts.append(f"rank>={self.min_rank}")
        return " & ".join(parts) if parts else "⊤"


TOP_DEMAND = ShapeDemand(PatternKind.TOP)
"""Unconstrained shape demand accepting every shape."""

BOT_DEMAND = ShapeDemand(PatternKind.BOT)
"""Contradictory shape demand accepting no shape."""


def _norm_numels(numels: frozenset[Dim], facts: Facts | None) -> frozenset[Dim] | None:
    """Normalize a conjunction of volume equalities, returning `None` on contradiction."""
    if not numels:
        return frozenset()
    slot = _norm_slot(exact=numels, facts=facts)
    return None if slot.bot else slot.exact


def _norm_unit_dims(unit_dims: frozenset[Dim], facts: Facts | None) -> frozenset[Dim] | None:
    """Normalize a conjunction of `dim == 1` constraints, returning `None` on contradiction."""
    if not unit_dims:
        return frozenset()
    slot = _norm_slot(exact=unit_dims | frozenset((1,)), facts=facts)
    return None if slot.bot else slot.exact - frozenset((1,))


def fixed_demand(
    slots: Sequence[SlotDemand],
    *,
    numel: Dim | None = None,
    min_rank: int = 0,
    facts: Facts | None = None,
    numels: frozenset[Dim] | None = None,
    unit_dims: frozenset[Dim] = frozenset(),
) -> ShapeDemand:
    """Build a `FIXED` demand, collapsing to `BOT_DEMAND` on contradiction and cross-tightening."""
    slot_tuple = tuple(slots)
    if any(s.bot for s in slot_tuple):
        return BOT_DEMAND
    if len(slot_tuple) < min_rank:
        return BOT_DEMAND
    raw_numels = numels if numels is not None else (frozenset((numel,)) if numel is not None else frozenset())
    norm_n = _norm_numels(raw_numels, facts)
    norm_u = _norm_unit_dims(unit_dims, facts)
    if norm_n is None or norm_u is None:
        return BOT_DEMAND
    return _cross_tighten(
        ShapeDemand(PatternKind.FIXED, slot_tuple, min_rank=len(slot_tuple), numels=norm_n, unit_dims=norm_u),
        facts,
    )


def suffix_demand(
    slots: Sequence[SlotDemand],
    *,
    numel: Dim | None = None,
    min_rank: int = 0,
    facts: Facts | None = None,
    numels: frozenset[Dim] | None = None,
    unit_dims: frozenset[Dim] = frozenset(),
) -> ShapeDemand:
    """Build a `SUFFIX` demand, stripping leading `TOP_SLOT`s that impose no constraint."""
    slot_tuple = tuple(slots)
    if any(s.bot for s in slot_tuple):
        return BOT_DEMAND
    raw_numels = numels if numels is not None else (frozenset((numel,)) if numel is not None else frozenset())
    norm_n = _norm_numels(raw_numels, facts)
    norm_u = _norm_unit_dims(unit_dims, facts)
    if norm_n is None or norm_u is None:
        return BOT_DEMAND
    start = 0
    while start < len(slot_tuple) and slot_tuple[start].is_top():
        start += 1
    trimmed = slot_tuple[start:]
    if not trimmed:
        return ShapeDemand(PatternKind.TOP, (), min_rank=min_rank, numels=norm_n, unit_dims=norm_u)
    return ShapeDemand(PatternKind.SUFFIX, trimmed, min_rank=min_rank, numels=norm_n, unit_dims=norm_u)


def numel_demand(volume: Dim, *, min_rank: int = 0, facts: Facts | None = None) -> ShapeDemand:
    """Build a volume-only demand requiring `vol(S) == volume`."""
    if isinstance(volume, AnyDim):
        return ShapeDemand(PatternKind.TOP, (), None, min_rank)
    norm_n = _norm_numels(frozenset((volume,)), facts)
    if norm_n is None:
        return BOT_DEMAND
    return ShapeDemand(PatternKind.TOP, (), min_rank=min_rank, numels=norm_n)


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
    if not (wide.numels <= narrow.numels and wide.unit_dims <= narrow.unit_dims and wide.min_rank <= narrow.min_rank):
        return False
    if wide.kind is PatternKind.TOP:
        return True
    if wide.kind is not PatternKind.FIXED or narrow.kind is not PatternKind.FIXED:
        return False
    return len(wide.slots) == len(narrow.slots) and all(
        _slot_covers(w, n) for w, n in zip(wide.slots, narrow.slots, strict=True)
    )


def _slot_covers(wide: SlotDemand, narrow: SlotDemand) -> bool:
    """Return True when `wide` plainly accepts every size `narrow` accepts."""
    if wide == narrow or wide.is_top() or narrow.bot:
        return True
    if wide.bot or narrow.is_top():
        return False
    narrow_int = next((d for d in narrow.exact if isinstance(d, int)), None)
    if wide.lo > 0 and not (narrow.lo >= wide.lo or (narrow_int is not None and narrow_int >= wide.lo)):
        return False
    if wide.hi is not None and not (
        (narrow.hi is not None and narrow.hi <= wide.hi) or (narrow_int is not None and narrow_int <= wide.hi)
    ):
        return False
    if not (wide.exact <= narrow.exact):
        return False
    if wide.bcast and not (narrow_int == 1 or wide.bcast <= (narrow.exact | narrow.bcast)):
        return False
    return True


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
    numels = first.numels if all(d.numels == first.numels for d in kept) else frozenset()
    unit_dims = functools.reduce(lambda a, b: a & b, (d.unit_dims for d in kept))
    if all(d.kind is PatternKind.FIXED and len(d.slots) == len(first.slots) for d in kept):
        slots = tuple(
            column[0] if all(slot == column[0] for slot in column) else TOP_SLOT
            for column in zip(*(d.slots for d in kept), strict=True)
        )
        return ShapeDemand(PatternKind.FIXED, slots, min_rank=len(slots), numels=numels, unit_dims=unit_dims)
    shared = [
        column[0] if all(slot == column[0] for slot in column) else TOP_SLOT
        for column in zip(*(reversed(d.slots) for d in kept), strict=False)
    ]
    return suffix_demand(shared[::-1], min_rank=min(d.min_rank for d in kept), numels=numels, unit_dims=unit_dims)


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


_MAX_EXACT_COMBOS = 8
"""Cap on exact-dim combinations inspected per cross-tightening step."""


def _exact_products(slots: Sequence[SlotDemand], skip: int) -> list[Dim]:
    """Return products of exact representatives for every slot except `skip`."""
    exact_lists = [sorted(s.exact, key=_dim_key) for i, s in enumerate(slots) if i != skip]
    if any(not dims for dims in exact_lists):
        return []
    combos = 1
    for dims in exact_lists:
        combos *= len(dims)
        if combos > _MAX_EXACT_COMBOS:
            return [prod(tuple(dims[0] for dims in exact_lists))]
    return [prod(choice) for choice in itertools.product(*exact_lists)]


def _cross_tighten(demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """Cross-tighten `FIXED` slots against `numels` via `dims.exact_div`."""
    if demand.kind is not PatternKind.FIXED or not demand.numels:
        return demand
    slots = list(demand.slots)
    rank = len(slots)
    for _ in range(rank + 2):
        changed = False
        for idx in range(rank):
            others = _exact_products(slots, idx)
            if not others:
                continue
            target = slots[idx]
            for known_prod in others:
                if can_be(known_prod, 0, facts):
                    continue
                for vol_target in demand.numels:
                    quot = exact_div(vol_target, known_prod, facts=facts)
                    if quot is None:
                        continue
                    tightened = meet_slot(target, exact_slot(quot, facts), facts)
                    if tightened.bot:
                        return BOT_DEMAND
                    if tightened != target:
                        target = tightened
                        changed = True
            slots[idx] = target
        if not changed:
            break
    # Check volume consistency when every slot is exact.
    if all(s.exact for s in slots):
        exact_lists = [sorted(s.exact, key=_dim_key) for s in slots]
        combos = 1
        for dims in exact_lists:
            combos *= len(dims)
        choices = (
            itertools.product(*exact_lists)
            if combos <= _MAX_EXACT_COMBOS
            else iter([tuple(dims[0] for dims in exact_lists)])
        )
        for choice in choices:
            vol = prod(choice)
            for vol_target in demand.numels:
                if unequal(vol, vol_target, facts):
                    return BOT_DEMAND
    return ShapeDemand(
        PatternKind.FIXED,
        tuple(slots),
        min_rank=demand.min_rank,
        numels=demand.numels,
        unit_dims=demand.unit_dims,
    )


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
    numels = _norm_numels(a.numels | b.numels, facts)
    if numels is None:
        return BOT_DEMAND

    unit_set: set[Dim] = set(a.unit_dims) | set(b.unit_dims)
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
        if any(s.bot for s in met):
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
            if ms.bot:
                return BOT_DEMAND
            out_slots.append(ms)
        unit_dims = _norm_unit_dims(frozenset(unit_set), facts)
        if unit_dims is None:
            return BOT_DEMAND
        return suffix_demand(out_slots, min_rank=min_rank, facts=facts, numels=numels, unit_dims=unit_dims)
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
                if ms.bot:
                    return BOT_DEMAND
                new_fixed[fi] = ms
            else:
                ms = meet_slot(exact_slot(1, facts), suf.slots[j], facts)
                if ms.bot:
                    return BOT_DEMAND
                unit_set.update(d for d in ms.exact if d != 1)
        kind, slots = PatternKind.FIXED, tuple(new_fixed)

    unit_dims = _norm_unit_dims(frozenset(unit_set), facts)
    if unit_dims is None:
        return BOT_DEMAND

    if kind is PatternKind.FIXED:
        if len(slots) < min_rank:
            return BOT_DEMAND
        return _cross_tighten(
            ShapeDemand(kind, slots, min_rank=len(slots), numels=numels, unit_dims=unit_dims),
            facts,
        )
    return ShapeDemand(kind, slots, min_rank=min_rank, numels=numels, unit_dims=unit_dims)


def demand_accepts(demand: ShapeDemand, shape: Shape, facts: Facts | None = None) -> bool:
    """Return True when `shape` may satisfy `demand` (sound over-approximation)."""
    if demand.is_bot():
        return False
    if demand.kind is PatternKind.ANY_OF:
        return any(demand_accepts(option, shape, facts) for option in demand.options)
    if any(unequal(u, 1, facts) for u in demand.unit_dims):
        return False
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
    if demand.numels:
        vol = prod(cast(tuple[Dim, ...], shape))
        if any(unequal(vol, target, facts) for target in demand.numels):
            return False
    return True


def demand_proven(demand: ShapeDemand, shape: Shape, facts: Facts | None = None) -> bool:
    """Return True when `shape` is proven to satisfy `demand`."""
    if demand.is_bot():
        return False
    if demand.kind is PatternKind.ANY_OF:
        return any(demand_proven(option, shape, facts) for option in demand.options)
    if not all(equal(u, 1, facts) for u in demand.unit_dims):
        return False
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
    if demand.numels:
        vol = prod(cast(tuple[Dim, ...], shape))
        if not all(equal(vol, target, facts) for target in demand.numels):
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


def _bcast_or_top(size: Dim, facts: Facts | None, *, assume_ne_one: bool = False) -> SlotDemand:
    """Return `Bcast(size)` when sibling size is proven not `1` (or assumed so for hints), else `TOP_SLOT`."""
    if isinstance(size, AnyDim) or (equal(size, 1, facts) if assume_ne_one else not unequal(size, 1, facts)):
        return TOP_SLOT
    return bcast_slot(size, facts)


def _broadcast_invert(
    out_demand: ShapeDemand,
    sibling: Shape | None,
    facts: Facts | None,
    *,
    assume_ne_one: bool = False,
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
            functools.reduce(
                lambda acc, d: meet_slot(acc, bcast_slot(d, facts), facts),
                sorted(s.exact | s.bcast, key=_dim_key),
                TOP_SLOT,
            )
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
            elif at_least(b_dim, t.bound, facts) and (assume_ne_one or unequal(b_dim, 1, facts)):
                req.append(bcast_slot(b_dim, facts))
            else:
                req.append(TOP_SLOT)
        else:
            req.append(_bcast_or_top(b_dim, facts, assume_ne_one=assume_ne_one))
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

    rule: Rule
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


def _canonical_key(value: Any) -> Any:
    """Normalize `StrEnum` members to plain `str` so enum and string calls share cache keys."""
    if isinstance(value, StrEnum):
        return value.value
    if type(value) is list:
        return [_canonical_key(item) for item in value]
    if type(value) is tuple:
        return tuple(_canonical_key(item) for item in value)
    if isinstance(value, Mapping):
        return {k: _canonical_key(v) for k, v in value.items()}
    return value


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

    sig = _rule_signature(step.rule)
    given = [fill((i,), value) for i, value in enumerate(step.args)]
    filled_kwargs = {name: fill((name,), value) for name, value in step.kwargs.items()}
    bound = sig.bind_args(given, filled_kwargs, partial=True)
    if bound is None:
        return None
    arguments = dict(bound.explicit)
    if sig.var_positional is not None:
        arguments.setdefault(sig.var_positional, ())
    normalized = sorted(((k, _canonical_key(v)) for k, v in arguments.items()), key=lambda item: item[0])
    return _EdgeCall(step.rule, arguments, repr(normalized))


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
    ranks: Sequence[int] = (),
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

    Where `out_demand` leaves the rank open, a rule that acts axis by axis is
    asked at each rank of its operand up to one more than the largest of
    `ranks`, those first, and once for all larger ones. So `ranks`, such as
    the ranks of the shapes in a chain, says how sharp the demand is and which
    of its options come first. Whatever they are, no operand that gives such
    an output is refused.
    """
    known = {} if self_interfering else known_shapes
    edges: list[EdgeDemand] = []
    for loc, ref in _operand_refs(step):
        others = known if one_edge else {name: shape for name, shape in known.items() if name != ref.to}
        call = _edge_call(step, loc, others)
        if call is None:
            edges.append((loc, ref, TOP_DEMAND))
            continue
        options = _options(out_demand)
        if len(options) > 1 and call.rule in (Rule.CONCATENATE, Rule.STACK):
            # Where the proven operands agree with one option, one they do not agree with is no output of theirs.
            sides = _sides(call, facts)
            options = tuple(option for option in options if not _met(option, sides, facts).is_bot()) or options
        solved = [_operand_demand(call, option, ranks, facts) for option in options]
        fitting = [demand for demand in solved if demand is not None]
        if solved and not fitting:
            # The parameters fit no operand: this step is at fault, and says little about its operand.
            fitting = [_misfit_demand(call, option, facts) for option in options]
        edges.append((loc, ref, join_demand(*fitting)))
    return edges


def _misfit_demand(call: _EdgeCall, out_demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """The demand of a step whose parameters fit no operand: what holds for any parameters it may be given."""
    if call.rule not in _PERMUTATIONS:
        return TOP_DEMAND
    if out_demand.kind is not PatternKind.FIXED:
        return ShapeDemand(PatternKind.TOP, (), out_demand.numel, out_demand.min_rank)
    return fixed_demand((TOP_SLOT,) * len(out_demand.slots), numel=_exact_volume(out_demand), facts=facts)


def _operand_demand(
    call: _EdgeCall, out_demand: ShapeDemand, ranks: Sequence[int], facts: Facts | None
) -> ShapeDemand | None:
    """Compute the demand on the operand `call` asks about, for one `out_demand` that is no join and not `BOT`.

    None where the step's parameters fit no operand that gives such an output.
    """
    rule = call.rule
    if rule in _AXISWISE:
        return _axiswise_backward(call, out_demand, ranks, facts)
    broadcast_ops = _broadcast_operands(call)
    if broadcast_ops is not None:
        return _broadcast_backward(broadcast_ops, out_demand, facts)
    if rule is Rule.BROADCAST_TO and call.asks("shape"):
        target = _as_proven(call.get("target"))
        if target is None or run_at(target) is not None:
            return TOP_DEMAND
        return suffix_demand([bcast_slot(cast(Dim, d), facts) for d in target])
    if rule in (Rule.MATMUL, Rule.DOT, Rule.INNER, Rule.OUTER):
        for side, other in (("a", "b"), ("b", "a")):
            if call.asks(side):
                sibling = _as_proven(call.get(other))
                if rule is Rule.MATMUL:
                    return _matmul_operand_demand(out_demand, sibling, is_left=side == "a", facts=facts)
                return _product_operand_demand(rule, out_demand, sibling, is_left=side == "a", facts=facts)
        return TOP_DEMAND
    if rule in (Rule.RESHAPE, Rule.RAVEL) and call.asks("shape"):
        return _reshape_backward(call, out_demand, facts)
    if rule is Rule.CONCATENATE:
        return _concatenate_backward(call, out_demand, facts)
    if rule is Rule.STACK:
        return _stack_backward(call, out_demand, facts)
    return TOP_DEMAND


def _broadcast_backward(
    operands: Sequence[Any],
    out_demand: ShapeDemand,
    facts: Facts | None,
    *,
    assume_ne_one: bool = False,
) -> ShapeDemand:
    """Sound backward demand for one operand of a broadcast, given all of them."""
    if not any(operand is _Unseen.ASKED for operand in operands):
        return TOP_DEMAND
    siblings = [_as_proven(operand) for operand in operands if operand is not _Unseen.ASKED]
    proven = [s for s in siblings if s is not None and run_at(s) is None]
    if not siblings or len(proven) < len(siblings):
        # An operand that may have any shape may stretch every axis, and add axes.
        return _broadcast_invert(out_demand, None, facts, assume_ne_one=assume_ne_one)
    return _broadcast_invert(
        out_demand, _combine_sibling_broadcast(proven, facts), facts, assume_ne_one=assume_ne_one
    )


def _broadcast_operands(call: _EdgeCall) -> Sequence[Any] | None:
    """Return the broadcast operand list for broadcast rules, or None for other rules."""
    if call.rule in (Rule.BROADCAST, Rule.BROADCAST_ARRAYS):
        return cast(Sequence[Any], call.get("shapes"))
    if call.rule is Rule.WHERE:
        return [call.get(name) for name in ("condition", "x", "y")]
    if call.rule is Rule.CLIP:
        bounds = [call.get(name) for name in ("a_min", "a_max")]
        return [call.get("a"), *(b for b in bounds if b is not None)]
    return None


def _broadcast_target_hint(
    step: Step,
    loc: ArgLoc,
    out_demand: ShapeDemand,
    known_shapes: Mapping[str | int, Shape],
    *,
    facts: Facts | None = None,
) -> ShapeDemand | None:
    """Optimistic sibling-matching hint for `EdgeEdit` target proposals only (not Galois-sound for pruning).

    Treats symbolic sibling axes not proven equal to `1` as `Bcast(size)` so
    edge-adapter target generation aligns with siblings instead of falling back
    to `TOP_DEMAND` and proposing extra size-1 axes.
    """
    call = _edge_call(step, loc, known_shapes)
    if call is None:
        return None
    operands = _broadcast_operands(call)
    if operands is None:
        return None
    options = _options(out_demand)
    if not options:
        return BOT_DEMAND
    return join_demand(*(_broadcast_backward(operands, option, facts, assume_ne_one=True) for option in options))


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

_PERMUTATIONS: frozenset[Rule] = frozenset({Rule.TRANSPOSE, Rule.SWAPAXES, Rule.MOVEAXIS})
_REDUCTIONS: frozenset[Rule] = frozenset({Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.ARG_REDUCE})
_FLATTENING: frozenset[Rule] = frozenset({Rule.CUMULATIVE, Rule.PARTITION, Rule.ARGPARTITION, Rule.REPEAT})
"""Rules that flatten the operand first where `axis` is None."""

_AXISWISE: Mapping[Rule, frozenset[str]] = {
    **dict.fromkeys(_PERMUTATIONS | _REDUCTIONS | _FLATTENING, frozenset({"shape"})),
    Rule.SQUEEZE: frozenset({"shape"}),
    Rule.EXPAND_DIMS: frozenset({"shape"}),
    Rule.PAD: frozenset({"shape"}),
    Rule.TILE: frozenset({"shape"}),
    Rule.INDEX: frozenset({"shape"}),
    Rule.DIFF: frozenset({"shape", "prepend", "append"}),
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
    if slot.is_top() or slot.bot or (scale == 1 and offset == 0):
        return slot
    result = TOP_SLOT
    if slot.exact:
        for dim in sorted(slot.exact, key=_dim_key):
            left = sub(dim, offset)
            if isinstance(left, AnyDim):
                continue
            cur_scale = scale
            if isinstance(cur_scale, int) and cur_scale < 0:
                left, cur_scale = sub(0, left), -cur_scale
            if at_most(left, -1, facts):
                return BOT_SLOT
            if can_be(cur_scale, 0, facts):
                continue
            quotient = exact_div(left, cur_scale, facts=facts)
            if quotient is not None:
                result = meet_slot(result, exact_slot(quotient, facts), facts)
            elif isinstance(left, int) and isinstance(cur_scale, int):
                return BOT_SLOT
    if isinstance(scale, int) and scale > 0 and isinstance(offset, int):
        if slot.lo > 0:
            result = meet_slot(result, at_least_slot(-(-(slot.lo - offset) // scale)), facts)
        if slot.hi is not None:
            result = meet_slot(result, at_most_slot((slot.hi - offset) // scale), facts)
    return result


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
    return exact_div(volume, factor, facts=facts)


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


def _axiswise_backward(
    call: _EdgeCall, out_demand: ShapeDemand, ranks: Sequence[int], facts: Facts | None
) -> ShapeDemand | None:
    """Sound backward demand for a rule that maps each axis of its operand on its own.

    The rank of the operand comes from the rank `out_demand` asks for and the
    axes the parameters name (`_operand_ranks`), or from `ranks` where that is
    open (`_open_rank_backward`). For each rank it may be, the rule says how
    it maps the axes (`_branches`), and `out_demand` is solved for them
    (`_branch_demand`). The demand accepts all the ranks and cases that fit;
    it is None where the rule takes the parameters at none of them.
    """
    operands = _AXISWISE[call.rule]
    if not any(call.asks(name) for name in operands) or any(
        _holds_unknown(value) for name, value in call.arguments.items() if name not in operands
    ) or (call.rule is Rule.INDEX and not all(map(_is_basic, _key_items(call)))):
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

    if call.get("axis", _rule_signature(rule).defaults.get("axis", 0)) is None and rule in _FLATTENING:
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

    if out_rank is None:
        return _open_rank_backward(call, out_demand, ranks, cases_of, of_rank, facts)
    ranks = _operand_ranks(call, out_rank)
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
    if type(value) is slice:
        return all(_is_plain(end) for end in (value.start, value.stop, value.step))
    return (
        value is None or value is Ellipsis or type(value) in (bool, int, str, float, AnyDim, _Unseen)
        or isinstance(value, StrEnum)
    )


def _key_items(call: _EdgeCall) -> tuple[Any, ...]:
    """The items of the key of `index`."""
    key = call.get("key")
    return key if type(key) is tuple else (key,)


def _is_basic(item: Any) -> bool:
    """Return True for an item of an index key that acts on one axis alone, or adds one: no array, mask or list."""
    if type(item) is slice:
        return all(end is None or is_scalar_int(end) for end in (item.start, item.stop, item.step))
    return item is None or item is Ellipsis or is_scalar_int(item)


def _takes_every_axis(library: Library, call: _EdgeCall) -> bool:
    """Return True when a reduction or `squeeze` acts on every axis of its operand, whatever its rank.

    It does for `axis=None`, and in some libraries for `axis=()`: the rule
    says which, for an operand of two axes.
    """
    if call.rule not in _REDUCTIONS and call.rule is not Rule.SQUEEZE:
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
    if call.rule is Rule.SQUEEZE:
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


def _operand_ranks(call: _EdgeCall, out_rank: int) -> tuple[int, ...]:
    """Every rank the operand may have for an output of `out_rank` axes, likeliest first.

    A rule adds or takes away at most the axes its parameters name. An operand
    with no axes is always asked about: some libraries read it as one with one.
    """
    rule = call.rule
    if rule is Rule.TILE:
        return tuple(range(out_rank, -1, -1))
    if rule is Rule.INDEX:
        # An integer takes its axis away, and `None` adds one.
        return (max(0, out_rank + sum(is_scalar_int(item) - (item is None) for item in _key_items(call))),)
    if not call.asks("shape"):
        # An end of `diff`: an array of as many axes, or one element.
        return (out_rank, 0)
    shift = 0
    if rule in _REDUCTIONS or rule in (Rule.SQUEEZE, Rule.EXPAND_DIMS):
        axis = call.get("axis")
        shift = len(axis) if isinstance(axis, (tuple, list)) else 1
    likely = max(0, out_rank - shift if rule is Rule.EXPAND_DIMS else out_rank + shift)
    ranks = (likely, *range(out_rank + shift, max(out_rank - shift, 0) - 1, -1), 0)
    return tuple(dict.fromkeys(ranks))


_MAX_ASKED_RANK = 32
"""Maximum rank at which a rule is asked for its map: the gate refuses a shape of more axes (`_gate.MAX_AXES`)."""


def _named_rank(call: _EdgeCall) -> int:
    """From which rank on a rule treats every operand alike: one more axis is left alone, or refused at any rank.

    A rule of `_AXISWISE` reads the rank of its operand to place the axes
    named, to compare it with the length of a parameter, and to refuse too
    many axes. Where the parameters reach `start` axes in from the front and
    `end` from the back, an operand of `start + end` axes has all of them, and
    none is reached from both sides: `reduce` over the axes 3, -2 and -3
    refuses 5 and 6 axes, where two of them meet, and takes 7. An operand of
    more axes than the longest parameter has items is longer than all of them.
    At least 1, since `transpose` leaves one axis where it is, and some modes
    of torch's `pad` refuse it.
    """
    start = end = 0
    longest = 1
    for name in ("axis", "axes", "axis1", "axis2", "source", "destination"):
        value = call.get(name)
        for axis in map(as_integer, value if isinstance(value, (tuple, list)) else (value,)):
            if isinstance(axis, int):
                start, end = max(start, axis + 1), max(end, -axis)
    for name in ("axes", "reps", "pad_width", "prepend", "append"):
        value = call.get(name)
        if isinstance(value, (tuple, list)):
            longest = max(longest, len(value))
    if call.rule is Rule.INDEX:
        longest = max(longest, len(_key_items(call)))
    return max(start + end, longest)


def _open_rank_backward(
    call: _EdgeCall,
    out_demand: ShapeDemand,
    ranks: Sequence[int],
    cases_of: Callable[[int], tuple[_Branch, ...] | None],
    of_rank: Callable[[int], list[ShapeDemand] | None],
    facts: Facts | None,
) -> ShapeDemand | None:
    """Sound backward demand on an operand where `out_demand` leaves the rank of the output open.

    Each rank up to one more than `ranks` have is asked about by itself, those
    of `ranks` first, and all larger ones together. Where the rule refuses the
    first rank past the ones it tells apart (`_named_rank`), as `transpose`
    does past its `axes`, it refuses all larger ones too, and the ranks up to
    there are asked about instead. None where the rule takes the parameters at
    no rank.
    """
    if not call.asks("shape"):
        return TOP_DEMAND
    named = _named_rank(call)
    if named < _MAX_ASKED_RANK and cases_of(named + 1) is None:
        most, longer = named, BOT_DEMAND
    else:
        # A join keeps one option for each of these ranks and one for the larger ones.
        most = min(max(ranks, default=1) + 1, out_demand.min_rank + _MAX_OPTIONS - 2, _MAX_ASKED_RANK)
        longer = _longer_demand(out_demand, most, named, cases_of, facts)
    solved = {rank: of_rank(rank) for rank in dict.fromkeys((*ranks, *range(most, -1, -1))) if rank <= most}
    if all(found is None for found in solved.values()) and (longer.is_bot() or named >= _MAX_ASKED_RANK):
        return None
    by_rank = {rank: join_demand(*found) for rank, found in solved.items() if found is not None}
    # A rank of which the rule asks no more than of the larger ones needs no option of its own.
    while not longer.is_bot() and longer.min_rank > 0:
        rank = longer.min_rank - 1
        wider = ShapeDemand(longer.kind, longer.slots, min_rank=rank, numels=longer.numels, unit_dims=longer.unit_dims)
        if by_rank.get(rank) != meet_demand(wider, fixed_demand((TOP_SLOT,) * rank), facts):
            break
        del by_rank[rank]
        longer = wider
    return join_demand(*by_rank.values(), longer)


def _longer_demand(
    out_demand: ShapeDemand,
    most: int,
    named: int,
    cases_of: Callable[[int], tuple[_Branch, ...] | None],
    facts: Facts | None,
) -> ShapeDemand:
    """Sound backward demand on every operand of more than `most` axes, for a rule that tells apart `named` ranks.

    The rule's maps for the ranks past `most`, up to the first one past
    `named`, show what it does at every larger rank: whether the output is the
    operand, by how much it changes the volume, and how many axes it takes away.
    """
    if max(most, named) >= _MAX_ASKED_RANK:
        return ShapeDemand(PatternKind.TOP, min_rank=most + 1)
    maps = [(rank, branch) for rank in range(most + 1, max(most, named) + 2) for branch in cases_of(rank) or ()]
    if not maps:
        return BOT_DEMAND
    if all(branch.out == tuple(_axis_atom(i) for i in range(rank)) for rank, branch in maps):
        return meet_demand(out_demand, ShapeDemand(PatternKind.TOP, min_rank=most + 1), facts)
    if any(branch.out is None for _, branch in maps):
        return ShapeDemand(PatternKind.TOP, min_rank=most + 1)
    taken = min(rank - len(branch.out or ()) for rank, branch in maps)
    volume = _volume_before(out_demand.numel, [branch for _, branch in maps], facts)
    return ShapeDemand(PatternKind.TOP, (), volume, max(most + 1, out_demand.min_rank + taken))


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
    if rule is Rule.OUTER:
        if len(out_demand.slots) != 2:
            return TOP_DEMAND
        slot = out_demand.slots[0 if is_left else 1]
        if slot.kind is not SlotKind.EXACT or slot.dim is None:
            return TOP_DEMAND
        return numel_demand(slot.dim, facts=facts)
    # An operand with no axes multiplies, and gives the other's shape back.
    if not sibling or run_at(sibling) is not None or demand_accepts(out_demand, sibling, facts):
        return TOP_DEMAND
    if rule is Rule.INNER or not is_left:
        contracted = exact_slot(cast(Dim, sibling[-1]), facts)
    else:
        contracted = exact_slot(cast(Dim, sibling[-2] if len(sibling) >= 2 else sibling[-1]), facts)
    if rule is Rule.DOT and not is_left:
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
    return isinstance(_SHAPE_RULES[Rule.CONCATENATE]([(0,)] * operands, 1), Known)


def _sides(call: _EdgeCall, facts: Facts | None) -> list[ShapeDemand]:
    """What each proven operand of `concatenate` or `stack` asks of the output: its sizes off the axis joined.

    An operand that the library may leave out of the join asks nothing.
    """
    operands = call.get("shapes")
    axis = call.get("axis", 0)
    if not isinstance(operands, (list, tuple)) or not isinstance(axis, int) or isinstance(axis, bool):
        return []
    count = exact_slot(len(operands)) if call.rule is Rule.STACK else None
    drops = count is None and _drops_empty_vectors(len(operands))
    proven = [s for s in map(_as_proven, operands) if s is not None and run_at(s) is None]
    return [
        _off_axis_demand(s, axis, count, facts) for s in proven
        if not (drops and len(s) == 1 and can_be(cast(Dim, s[0]), 0, facts))
    ]


def _met(out_demand: ShapeDemand, sides: Sequence[ShapeDemand], facts: Facts | None) -> ShapeDemand:
    """The demand that asks for all that `out_demand` and `sides` do."""
    return functools.reduce(lambda found, side: meet_demand(found, side, facts), sides, out_demand)


def _joined_outputs(
    out_demand: ShapeDemand, sides: Sequence[ShapeDemand], facts: Facts | None
) -> list[ShapeDemand]:
    """What the output of a join must be, of one rank each, given what each of its proven operands asks of it.

    One demand where all of them agree with `out_demand`, or none where the
    rank stays open. Where they do not agree, no operand asked about fits, and
    one of them is at fault for another edit to mend: each then stands on its
    own.
    """
    met = _met(out_demand, sides, facts)
    return [side for side in ((out_demand, *sides) if met.is_bot() else (met,)) if side.kind is PatternKind.FIXED]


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
    if _drops_empty_vectors(len(operands)):
        dropped = fixed_demand((exact_slot(0),))
        if all_proven:
            left = _SHAPE_RULES[Rule.CONCATENATE]([(0,) if op is _Unseen.ASKED else op for op in operands], axis)
            if isinstance(left, Refused) or (
                isinstance(left, Known) and not demand_accepts(out_demand, left.value, facts)
            ):
                dropped = BOT_DEMAND

    sides = _sides(call, facts)
    outputs = _joined_outputs(out_demand, sides, facts)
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
        if total is not None and all_proven and all(len(side.slots) == len(slots) for side in sides):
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
    outputs = _joined_outputs(out_demand, _sides(call, facts), facts)
    if not outputs:
        # The new axis is `count` long, and the others are the operand's.
        volume = None if out_demand.numel is None else exact_div(out_demand.numel, count, facts=facts)
        return ShapeDemand(PatternKind.TOP, (), volume, max(0, out_demand.min_rank - 1))
    found: list[ShapeDemand] = []
    for output in outputs:
        fixed = _normalize_axis(axis, len(output.slots))
        if isinstance(fixed, Refused):
            continue
        slots = list(output.slots)
        # However long the operands are, there must be as many as the output asks for.
        fits = slot_accepts(slots.pop(fixed), count, facts)
        volume = None if output.numel is None else exact_div(output.numel, count, facts=facts)
        found.append(fixed_demand(slots, numel=volume, facts=facts) if fits else BOT_DEMAND)
    return join_demand(*found) if found else None


_STEP_EDIT_REEXPORTS = frozenset({
    "instantiate_targets",
    "rearranged_targets",
    "resized_targets",
    "solve_step_edits",
})


if TYPE_CHECKING:
    from ._step_edits import (
        instantiate_targets as instantiate_targets,
    )
    from ._step_edits import (
        rearranged_targets as rearranged_targets,
    )
    from ._step_edits import (
        resized_targets as resized_targets,
    )
    from ._step_edits import (
        solve_step_edits as solve_step_edits,
    )


def __getattr__(name: str) -> Any:
    """Re-export step-edit solver entry points without importing `_step_edits` eagerly."""
    if name in _STEP_EDIT_REEXPORTS:
        from . import _step_edits

        return getattr(_step_edits, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

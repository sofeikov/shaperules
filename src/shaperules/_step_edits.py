"""Local algebraic step-parameter solvers for whole-DAG shape repair.

Given a `Step`, its known input shapes, and a target `ShapeDemand`, these
solvers produce candidate in-place argument edits (`solve_step_edits`) and
concrete target shapes (`instantiate_targets`, `rearranged_targets`,
`resized_targets`) without rank-factorial or subset-exponential cutoffs.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, cast

from ._demand import (
    TOP_SLOT,
    PatternKind,
    ShapeDemand,
    SlotDemand,
    SlotKind,
    _options,
    demand_accepts,
    demand_proven,
    exact_slot,
    fixed_demand,
    slot_accepts,
    slot_proven,
)
from ._read import as_integer
from .chains import Ref, Step, _bind_step, _replace_fields, _resolve
from .dims import AnyDim, Dim, Run, Shape, as_shape, equal, exact_div, prod, run_at, unequal
from .facts import Facts
from .reshaping import _one_size, _text_integer
from .rules import Rule


def _shape_at(arg: Any, known: Mapping[str | int, Shape]) -> Shape | None:
    """Resolve an operand `Ref` or constant shape against `known`, returning None if absent."""
    if isinstance(arg, Ref):
        return known.get(arg.to)
    try:
        resolved = _resolve(arg, known)
        return as_shape(resolved)
    except (KeyError, TypeError, ValueError):
        return None


def _moveaxis_perm(rank: int, source: int, destination: int) -> tuple[int, ...]:
    """Return the permutation tuple produced by `moveaxis(a, source, destination)`."""
    order = [i for i in range(rank) if i != source]
    order.insert(destination, source)
    return tuple(order)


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
    if rule in (Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.ARG_REDUCE):
        cands = _solve_reduce(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.TRANSPOSE:
        cands = _solve_transpose(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.SWAPAXES:
        cands = _solve_swapaxes(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.MOVEAXIS:
        cands = _solve_moveaxis(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.SQUEEZE:
        cands = _solve_squeeze(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.EXPAND_DIMS:
        cands = _solve_expand_dims(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.RESHAPE:
        cands = _solve_reshape(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.BROADCAST_TO:
        cands = _solve_broadcast_to(step, first_shape, out_demand, facts, max_solutions)
    elif rule is Rule.INDEX:
        cands = _solve_index(step, first_shape, out_demand, facts, max_solutions)
    elif rule in (Rule.CONCATENATE, Rule.STACK):
        cands = _solve_join(step, values, out_demand, facts, max_solutions)
    elif rule in (Rule.MATMUL, Rule.DOT, Rule.INNER):
        cands = _solve_exchange(step)
    elif rule is Rule.TENSORDOT:
        cands = _solve_tensordot(step, values, out_demand, facts, max_solutions)
    elif rule is Rule.VECDOT:
        cands = _solve_vecdot(step, values, out_demand, facts, max_solutions)
    else:
        return []
    return _unique_steps(cands)[:max_solutions]


def _first_operand_shape(step: Step, values: Mapping[str | int, Shape]) -> Shape | None:
    """Return the proven shape of `step`'s first array operand, or None."""
    bound = _bind_step(step, partial=True)
    if bound is None:
        return None
    order = bound.signature.positional
    name = "shape" if "shape" in order else order[0] if order else None
    arg = None if name is None else bound.explicit.get(name)
    if arg is None:
        return None
    if step.rule in (Rule.CONCATENATE, Rule.STACK):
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
    bound = _bind_step(step, partial=True)
    written = None if bound is None else bound.explicit.get("axes")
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
    bound = _bind_step(step, partial=True)
    first = None if bound is None else bound.explicit.get("axis1")
    second = None if bound is None else bound.explicit.get("axis2")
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
    bound = _bind_step(step, partial=True)
    keepdims = False if bound is None else bool(bound.effective.get("keepdims", False))
    # An arg reduction takes one axis or all of them, never a tuple.
    one_axis = step.rule is Rule.ARG_REDUCE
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
        cur_axis = None if bound is None else bound.explicit.get("axis")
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
    bound = _bind_step(step, partial=True)
    if (False if bound is None else bool(bound.effective.get("keepdims", False))) == keepdims:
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


def _subsequence_skips(
    outer_len: int,
    inner_len: int,
    can_match: Callable[[int, int], bool],
    can_skip: Callable[[int], bool],
    limit: int,
) -> list[tuple[int, ...]]:
    """Find up to `limit` tuples of skipped indices aligning `inner_len` items into `outer_len`."""
    if inner_len > outer_len:
        return []
    skippable = [can_skip(i) for i in range(outer_len)]
    # dp[i][j] = True iff items j..inner_len can match a subsequence of positions i..outer_len.
    dp = [[False] * (inner_len + 1) for _ in range(outer_len + 1)]
    dp[outer_len][inner_len] = True
    for i in range(outer_len - 1, -1, -1):
        dp[i][inner_len] = skippable[i] and dp[i + 1][inner_len]
        for j in range(inner_len - 1, -1, -1):
            skip = skippable[i] and dp[i + 1][j]
            take = dp[i + 1][j + 1] and can_match(i, j)
            dp[i][j] = skip or take
    if not dp[0][0]:
        return []
    out: list[tuple[int, ...]] = []
    skipped: list[int] = []

    def collect(i: int, j: int) -> None:
        if len(out) >= limit:
            return
        if j == inner_len:
            if dp[i][inner_len]:
                out.append(tuple(skipped) + tuple(range(i, outer_len)))
            return
        if i == outer_len:
            return
        # Prefer matching positions before skipping them.
        if dp[i + 1][j + 1] and can_match(i, j):
            collect(i + 1, j + 1)
        if skippable[i] and dp[i + 1][j]:
            skipped.append(i)
            collect(i + 1, j)
            skipped.pop()

    collect(0, 0)
    return out


def _subsequence_drops(
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    facts: Facts | None,
    limit: int,
) -> list[tuple[int, ...]]:
    """Use DP subsequence alignment to find dropped axes turning `in_shape` into `target_slots`."""
    return _subsequence_skips(
        len(in_shape),
        len(target_slots),
        lambda i, j: slot_accepts(target_slots[j], in_shape[i], facts),
        lambda _i: True,
        limit,
    )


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
    return _subsequence_skips(
        len(slots),
        len(sizes),
        lambda i, j: slot_accepts(slots[i], sizes[j], facts),
        lambda i: slot_accepts(slots[i], 1, facts),
        limit,
    )


def _solve_reshape(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `reshape` `newshape` directly from `out_demand` at any DAG depth."""
    bound = _bind_step(step, partial=True)
    if bound is None or "newshape" not in bound.explicit:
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
    newshape = bound.explicit["newshape"]
    if isinstance(newshape, Sequence) and not isinstance(newshape, (str, bytes)):
        dims = list(newshape)
        if not isinstance(newshape, tuple):
            edits.append(_replace_fields(step, ("newshape", tuple(dims))))
        holes = [i for i, d in enumerate(dims) if _is_minus_one(d)]
        if not holes:
            for i in range(len(dims)):
                left = _size_left(in_shape, (*dims[:i], *dims[i + 1:]), facts)
                for size in (-1,) if left is None else (left, -1):
                    edits.append(_replace_fields(step, ("newshape", (*dims[:i], size, *dims[i + 1:]))))
        elif len(holes) == 1:
            i = holes[0]
            left = _size_left(in_shape, (*dims[:i], *dims[i + 1:]), facts)
            if left is not None:
                edits.append(_replace_fields(step, ("newshape", (*dims[:i], left, *dims[i + 1:]))))
    elif _one_size(newshape):
        edits.append(_replace_fields(step, ("newshape", (newshape,))))
    edits.append(_replace_fields(step, ("newshape", (-1,))))
    for target in rearranged_targets(out_demand, in_shape, facts=facts, limit=limit):
        edits.append(_replace_fields(step, ("newshape", target)))
    return edits


def _is_minus_one(item: Any) -> bool:
    """Whether `item` spells `-1` as a `reshape` placeholder."""
    value = _text_integer(item) if isinstance(item, str) else as_integer(item)
    return type(value) is int and value == -1


def _size_left(in_shape: Shape | None, others: Sequence[Any], facts: Facts | None = None) -> Dim | None:
    """The size that one more axis has where `others` and it hold the elements of `in_shape`, None where not known."""
    if in_shape is None or run_at(in_shape) is not None:
        return None
    try:
        sizes = as_shape(tuple(others))
    except (TypeError, ValueError):
        return None
    if run_at(sizes) is not None or any(isinstance(size, AnyDim) for size in sizes):
        return None
    total = prod(cast(tuple[Dim, ...], in_shape))
    rest = prod(cast(tuple[Dim, ...], sizes))
    left = exact_div(total, rest)
    if left is None and facts is not None:
        left = exact_div(facts.simplify(total), facts.simplify(rest))
    return left


def _solve_broadcast_to(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `broadcast_to` target directly from `out_demand` at any DAG depth."""
    bound = _bind_step(step, partial=True)
    if bound is None or "target" not in bound.explicit:
        return []
    targets = instantiate_targets(out_demand, None, facts=facts, limit=limit)
    if not targets and in_shape is not None and run_at(in_shape) is None:
        # Fill open slots from `in_shape` without filtering by element count.
        found = [
            target for option in _options(out_demand)
            for target in _demanded_shapes(option, in_shape, facts)
            if demand_accepts(out_demand, target, facts)
        ]
        unique = list(dict.fromkeys(found))
        proven = [target for target in unique if demand_proven(out_demand, target, facts)]
        targets = (proven + [target for target in unique if target not in proven])[:limit]
    edits = [_replace_fields(step, ("target", target)) for target in targets]
    target_arg = bound.explicit["target"]
    if _one_size(target_arg):
        edits.append(_replace_fields(step, ("target", (target_arg,))))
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
    bound = _bind_step(step, partial=True)
    if bound is None or "key" not in bound.explicit:
        return []
    key = bound.explicit["key"]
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

    # Move each existing None to every other position.
    for i, item in enumerate(items):
        if item is None:
            rest = [x for j, x in enumerate(items) if j != i]
            for pos in range(len(rest) + 1):
                if pos != i:
                    _append_key(variants, seen, tuple([*rest[:pos], None, *rest[pos:]]))

    # Insert a None at every position, or strip all Nones.
    for pos in range(len(items) + 1):
        _append_key(variants, seen, tuple([*items[:pos], None, *items[pos:]]))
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
    rank = len(first) + (1 if step.rule is Rule.STACK else 0)
    edits: list[Step] = []
    for axis in range(-rank, rank):
        edits.append(_replace_fields(step, ("axis", axis)))
        if len(edits) >= limit:
            break
    return edits


def _solve_exchange(step: Step) -> list[Step]:
    """Exchange the two operands of a binary contraction."""
    bound = _bind_step(step)
    if bound is None or "a" not in bound.explicit or "b" not in bound.explicit:
        return []
    return [_replace_fields(step, ("a", bound.explicit["b"]), ("b", bound.explicit["a"]))]


def _solve_tensordot(
    step: Step,
    values: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `tensordot` operand exchange or contraction `axes`."""
    del out_demand
    bound = _bind_step(step)
    if bound is None or "a" not in bound.explicit or "b" not in bound.explicit:
        return []
    edits = [_replace_fields(step, ("a", bound.explicit["b"]), ("b", bound.explicit["a"]))]
    a = _shape_at(bound.explicit["a"], values)
    b = _shape_at(bound.explicit["b"], values)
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
    bound = _bind_step(step)
    if bound is None or "a" not in bound.explicit or "b" not in bound.explicit:
        return []
    a = _shape_at(bound.explicit["a"], values)
    b = _shape_at(bound.explicit["b"], values)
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
        if slots and len(slots) >= demand.min_rank:
            yield from _sized_shapes(slots, None, demand.numel, facts)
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

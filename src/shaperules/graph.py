"""Bidirectional whole-DAG shape repair over `shaperules.chains.Chain`.

`sr.repairs` answers for one call. A failure at the sink of a computation graph
often originates earlier—for example, a missing `keepdims=True` in a reduction,
a wrong non-sink `reshape` target, or a missing `swapaxes` before a `matmul`.

`repair_graph` runs bidirectional abstract interpretation over the bounded
shape-demand meet-semilattice in `shaperules._demand`:

1. A forward pass computes `Known` shapes on valid prefixes and branches.
2. A reverse topological pass propagates shape demands backward, meeting
   constraints at fan-outs and relaxing self-interfering diamond nodes.
3. Local algebraic solvers generate in-place `StepEdit`s, while
   `synthesize_adapter` generates structural `EdgeEdit`s on blamed edges.
4. Every candidate is verified forward through the active `Dialect`'s rules.
   With `allow_guarded=True` a candidate they do not prove is walked as
   `sr.requires` walks it, and each path that reaches the end is one repair
   under that path's condition.
"""
from __future__ import annotations

import functools
import heapq
import inspect
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from operator import itemgetter
from types import MappingProxyType
from typing import Any, TypeAlias, cast

from ._demand import (
    TOP_DEMAND,
    ArgLoc,
    ShapeDemand,
    _argument,
    _operand_refs,
    backward_demands,
    demand_from_shape,
    demand_proven,
    instantiate_targets,
    meet_demand,
    solve_step_edits,
)
from ._gate import gated
from .adapters import Adapter, _synthesize_adapter_bound
from .axes import normalize_axes
from .cases import TRUE, AllOf, AnyOf, Condition, any_of
from .chains import _SHAPE_RULES, Chain, Ref, Step, _resolve, _step_paths
from .dims import AnyDim, Run, Shape, ShapeLike, as_shape, can_be, equal, fmt_shape, names, run_at, run_names
from .facts import Contradiction, Facts
from .outcome import Known, Outcome, Refused, Unknown

_MAX_STATES = 512
"""Maximum number of search states expanded during multi-edit repair."""

_MAX_LOCAL_SOLUTIONS = 32
"""Maximum number of local parameter edits explored per node."""

_MAX_TARGETS_PER_EDGE = 12
"""Maximum number of target shapes instantiated for one blamed edge."""

_LEADING_PATHS = 4
"""How many conditional repairs of one candidate are ranked before the rest of every candidate."""

Edit: TypeAlias = "StepEdit | EdgeEdit"
"""One repair edit: an in-place argument change or an edge-adapter insertion."""

RepairOrder: TypeAlias = tuple["_Proof", bool, int, int, int, bool, int, int, bool, int, str]
"""Deterministic sort key for a `GraphRepair`."""

ShapeList: TypeAlias = tuple[Shape, ...]
"""Proven output shape of every step in topological order."""

RankedRepair: TypeAlias = tuple[RepairOrder, "GraphRepair"]
"""One repair with its sort key."""

SearchItem: TypeAlias = tuple[int, int, int, Chain, tuple[Edit, ...]]
"""Priority-queue item `(cost, late, serial, chain, edits)` for multi-edit search.

`late` is 1 where an edit gives what the steps after it do not take yet, so
that such items come after the others of their cost.
"""


class _Proof(IntEnum):
    """How a repair was verified, best first: the first key of the ranking."""

    RULES = 0
    """Every step is `Known`: what the call without `allow_guarded` returns."""

    CASES = 1
    """A path of the cases whose condition the facts prove: the guard is `TRUE` too."""

    GUARD = 2
    """A path of the cases that holds only under its condition."""


class _Standing(IntEnum):
    """How far a rule accepts a call, worst first."""

    REFUSED = 0
    """The rule refuses it, or raises."""

    OPEN = 1
    """`Unknown`, with no cases that say when it runs."""

    CASES = 2
    """`Unknown`, with the cases in which it runs."""

    PROVEN = 3
    """`Known`."""


@dataclass(frozen=True, slots=True)
class StepEdit:
    """One in-place edit replacing the step at `step` in `chain.steps`.

    Attributes:
        step: The 0-based index of the edited step.
        before: The original step.
        after: The edited step.
    """

    step: int
    before: Step
    after: Step

    def __str__(self) -> str:
        """Describe this step edit concisely."""
        return f"node {self.step} ({self.before.rule}): {_describe_step(self.before, self.after)}"


@dataclass(frozen=True, slots=True)
class EdgeEdit:
    """One structural edit inserting an `Adapter` along an operand edge.

    Attributes:
        consumer: The 0-based index of the consumer step receiving the adapter.
        arg_index: Operand location in the consumer: a position `i` in
            `consumer.args` or a name in `consumer.kwargs`, or a tuple of
            that and an index for joins taking a list of operands: `(0, 1)`
            or `("shapes", 1)`.
        source_ref: The original producer `Ref` adapted by `adapter`.
        adapter: The proven view pipeline inserted on this edge.
    """

    consumer: int
    arg_index: ArgLoc
    source_ref: Ref
    adapter: Adapter

    def __str__(self) -> str:
        """Describe this edge-adapter insertion concisely."""
        return f"edge {self.source_ref.to} -> node {self.consumer}[{self.arg_index}]: {self.adapter}"


@dataclass(frozen=True, slots=True)
class GraphRepair:
    """One proven repair of a `Chain`, with the shape of every step and the guard they hold under.

    Attributes:
        edits: The edits applied, empty when the original graph already passed.
        chain: The repaired `Chain`.
        shapes: Read-only mapping from each input name and each 0-based step
            index of `chain` to its `Shape`, right wherever `guard` holds.
        result: The shape of the sink step, right wherever `guard` holds.
        guard: `TRUE` for a repair that runs at every size the facts allow.
            Otherwise (`allow_guarded=True`) a `Condition` that suffices:
            wherever it and the facts hold, every step of `chain` runs and
            gives `shapes`. It need not be exact. The same edits may also run
            elsewhere with other shapes, which is then a repair of its own.
    """

    edits: tuple[Edit, ...]
    chain: Chain
    shapes: Mapping[str | int, Shape]
    result: Shape
    guard: Condition = field(default=TRUE)

    def __str__(self) -> str:
        """Format all edits separated by semicolons, or `no edit`."""
        return "; ".join(str(edit) for edit in self.edits) or "no edit"


@gated
def repair_graph(
    chain: Chain,
    *,
    expect: ShapeLike | str | None = None,
    facts: Facts | None = None,
    max_edits: int = 1,
    allow_insert: bool = True,
    allow_guarded: bool = False,
    max_candidates: int = 64,
) -> tuple[GraphRepair, ...]:
    """Find minimal proven repairs for a `Chain` using bidirectional shape demands.

    Propagates shape demands backward from `expect` and failing nodes over a
    bounded meet-semilattice, synthesizes in-place `StepEdit`s and optional
    `EdgeEdit` adapter insertions, and verifies every candidate forward through
    the shape rules. An edit that writes the same call in another way, such as
    `axis=-1` for the last axis by its number, is never proposed. A spelling
    the library refuses is another call: NumPy takes no `axis=[0]` in a sum,
    so `axis=0` repairs it.

    Args:
        chain: The computation graph to repair.
        expect: Optional target shape for the sink (`ANY` and `ANY_RUN` match
            any size/run). None requires only that every step is proven.
        facts: Facts restricting admissible dimension assignments, or None.
        max_edits: Maximum number of edits in one repair (must be >= 1).
        allow_insert: When True, also propose `EdgeEdit` adapter insertions.
        allow_guarded: When True, also return conditional repairs, after every
            repair the call without it returns. Each path `sr.requires` finds
            through a candidate gives one repair, with the condition of that
            path as `guard` and the shapes of that path. Where no single shape
            is known to fit some step on the whole path, the path gives one
            repair for each shape, up to 8. A chain that already runs under a
            guard is returned with no edit. A repair of several edits is left
            out where fewer of them are a repair at every size its guard
            allows.
        max_candidates: Maximum number of ranked repairs returned.

    Returns:
        Repairs sorted by: proven before conditional, fewer edits, `StepEdit`
        before `EdgeEdit`, adapter view class (`Known(True)` before `Unknown`
        before `Known(False)`), input-name preservation, minimal node
        disturbance, no extra size-1 axes, earliest edited step index, and
        canonical edit text. Of the conditional repairs of one candidate, the
        first 4 are ranked so, and the others come after those of every other
        candidate.

    Raises:
        TypeError: When `chain` is not a `Chain`, or `facts` is neither `Facts`
            nor None.
        ValueError: When `max_edits < 1`, `max_candidates < 1`, or `expect` is
            not a valid shape.

    Example:
        >>> import shaperules as sr
        >>> from shaperules.chains import Chain, Ref, Step
        >>> broken = Chain(
        ...     inputs={"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        ...     steps=[
        ...         Step("reduce", Ref("x"), axis=-1, keepdims=False),
        ...         Step("broadcast", Ref(0), Ref("x")),
        ...         Step("matmul", Ref(1), Ref("w")),
        ...     ],
        ... )
        >>> found = sr.repair_graph(broken, expect=("B", "H", "T", "K"))
        >>> str(found[0])
        'node 0 (reduce): keepdims False -> True'
    """
    return _repair_graph_bound(
        None,
        chain,
        expect=expect,
        facts=facts,
        max_edits=max_edits,
        allow_insert=allow_insert,
        allow_guarded=allow_guarded,
        max_candidates=max_candidates,
    )


def _repair_graph_bound(
    dialect: Any | None,
    chain: Chain,
    *,
    expect: ShapeLike | str | None = None,
    facts: Facts | None = None,
    max_edits: int = 1,
    allow_insert: bool = True,
    allow_guarded: bool = False,
    max_candidates: int = 64,
) -> tuple[GraphRepair, ...]:
    """Run `repair_graph` verifying steps through `dialect` when provided."""
    if not isinstance(chain, Chain):
        raise TypeError(f"repair_graph asks for a Chain, not {type(chain).__name__}")
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if isinstance(max_edits, bool) or type(max_edits) is not int or max_edits < 1:
        raise ValueError(f"max_edits must be a positive int, not {max_edits!r}")
    if isinstance(max_candidates, bool) or type(max_candidates) is not int or max_candidates < 1:
        raise ValueError(f"max_candidates must be a positive int, not {max_candidates!r}")

    wanted = None if expect is None else as_shape(expect)
    input_names = {n for shape in chain.inputs.values() for n in (*names(shape), *run_names(shape))}
    expect_ones = max((_ones(s) for s in (*chain.inputs.values(), *(() if wanted is None else (wanted,)))), default=0)

    # Check if the original graph is already proven and matches `expect`.
    orig_shapes, first_fail = _forward_pass(chain, facts, dialect)
    if first_fail == len(chain.steps):
        if wanted is None or _matches(orig_shapes[-1], wanted, facts):
            return (_build_repair((), chain, orig_shapes, TRUE),)

    ranked: list[RankedRepair] = []
    if allow_guarded:
        # The chain may already run under a guard, with nothing edited.
        proof, repairs = _verify_candidate((), chain, wanted, facts, dialect, True)
        known_map = _known_map(chain, orig_shapes)
        ranked += _ranked(proof, repairs, 0, known_map, input_names, expect_ones)

    # Single-edit pass uses exact bidirectional demands; more edits need a bounded best-first search over residual ones.
    if max_edits == 1:
        ranked += _search_single_edit(
            chain, wanted, facts, dialect, allow_insert, allow_guarded, input_names, expect_ones
        )
    else:
        ranked += _search_multi_edit(
            chain, wanted, facts, dialect, max_edits, allow_insert, allow_guarded, input_names, expect_ones
        )
    ranked.sort(key=itemgetter(0))
    return tuple(repair for _, repair in ranked[:max_candidates])


def _search_single_edit(
    chain: Chain,
    wanted: Shape | None,
    facts: Facts | None,
    dialect: Any | None,
    allow_insert: bool,
    allow_guarded: bool,
    input_names: set[str],
    expect_ones: int,
) -> list[RankedRepair]:
    """Find all valid single-edit (`StepEdit` or `EdgeEdit`) repairs for `chain`."""
    known_shapes, first_fail = _forward_pass(chain, facts, dialect)
    known_map = _known_map(chain, known_shapes)
    reach = _forward_reachability(chain)
    limit_node = min(first_fail, len(chain.steps) - 1)
    shared_demands, shared_edges = _backward_pass(chain, wanted, known_map, facts, blame_node=None, reach=reach)

    found: list[RankedRepair] = []
    seen_chains: set[str] = set()
    reached: dict[tuple[int, Shape], bool] = {}

    for node_idx in range(limit_node + 1):
        # Stop past the proven prefix; no later edit can fix an earlier unproven node.
        if node_idx > first_fail:
            break
        step = chain.steps[node_idx]
        if _has_self_interference(chain, node_idx, reach):
            node_demands, edge_demands = _backward_pass(
                chain, wanted, known_map, facts, blame_node=node_idx, reach=reach
            )
        else:
            node_demands, edge_demands = shared_demands, shared_edges

        out_demand = node_demands[node_idx]
        if out_demand.is_bot():
            continue

        # 1. In-place parameter edits (`StepEdit`).
        for candidate in _step_solutions(step, out_demand, known_map, facts, _MAX_LOCAL_SOLUTIONS):
            edited = _with_step(chain, node_idx, candidate)
            chain_key = _chain_key(edited)
            if chain_key in seen_chains:
                continue
            proof, repairs = _verify_candidate(
                (StepEdit(node_idx, step, candidate),), edited, wanted, facts, dialect, allow_guarded
            )
            if repairs:
                seen_chains.add(chain_key)
            found += _ranked(proof, repairs, node_idx, known_map, input_names, expect_ones)

        # 2. Structural edge-adapter insertions (`EdgeEdit`).
        if allow_insert:
            for loc, ref in _operand_refs(step):
                src_shape = known_map.get(ref.to)
                if src_shape is None or run_at(src_shape) is not None:
                    continue
                edge_demand = edge_demands.get((node_idx, loc), TOP_DEMAND)
                if edge_demand.is_bot():
                    continue
                # Where the shape only may fit, as an axis of `n` that could be 0, the edge may still be at fault.
                if demand_proven(edge_demand, src_shape, facts) and node_idx < first_fail:
                    continue
                src_layout = chain.layouts.get(ref.to) if isinstance(ref.to, str) else None
                for target in _edge_targets(edge_demand, src_shape, facts):
                    if run_at(target) is not None:
                        continue
                    fed = _replace_operand(step, loc, target)
                    if not allow_guarded and not _reaches(
                        chain, node_idx, fed, known_map, wanted, facts, dialect, reached
                    ):
                        continue
                    adapters = _synthesize_adapter_bound(
                        dialect, src_shape, target, facts=facts, layout=src_layout, max_candidates=4
                    )
                    for adapter in adapters:
                        if not adapter.steps:
                            continue
                        edited = _splice_adapter(chain, node_idx, loc, ref, adapter)
                        chain_key = _chain_key(edited)
                        if chain_key in seen_chains:
                            continue
                        edit = EdgeEdit(node_idx, loc, ref, adapter)
                        proof, repairs = _verify_candidate((edit,), edited, wanted, facts, dialect, allow_guarded)
                        if repairs:
                            seen_chains.add(chain_key)
                        found += _ranked(proof, repairs, node_idx, known_map, input_names, expect_ones)
    return found


def _search_multi_edit(
    chain: Chain,
    wanted: Shape | None,
    facts: Facts | None,
    dialect: Any | None,
    max_edits: int,
    allow_insert: bool,
    allow_guarded: bool,
    input_names: set[str],
    expect_ones: int,
) -> list[RankedRepair]:
    """Bounded best-first search for repairs of up to `max_edits` edits."""
    heap: list[SearchItem] = [(0, 0, 0, chain, ())]
    serial = 1
    visited_states: set[str] = {_chain_key(chain)}
    found: list[RankedRepair] = []
    made: dict[str, tuple[Adapter, ...]] = {}
    expanded = 0
    # With `allow_guarded`, where each chain already checked runs, by its key: under its own guards or with fewer edits.
    runs_where: dict[str, tuple[Condition, ...]] = {}

    while heap and expanded < _MAX_STATES:
        cost, late, _, current_chain, edits = heapq.heappop(heap)
        expanded += 1

        if edits:
            # A repair the rules prove ends this branch. A conditional one does not: the search goes on as it does
            # without `allow_guarded`, so it finds the same proven repairs.
            # Chains with fewer edits are checked first, so the order of the edits that led here makes no difference.
            fewer: tuple[Condition, ...] = tuple(dict.fromkeys(
                guard
                for less in (_with_one_edit_less(edits, current_chain) if allow_guarded else ())
                for guard in runs_where.get(_chain_key(less), ())
            ))
            proof, repairs = _verify_candidate(
                edits, current_chain, wanted, facts, dialect, allow_guarded and TRUE not in fewer
            )
            if proof is _Proof.RULES:
                fewer = (TRUE,)
            else:
                repairs = tuple(repair for repair in repairs if not _implies(repair.guard, fewer, facts))
                fewer += tuple(repair.guard for repair in repairs)
            runs_where[_chain_key(current_chain)] = fewer
            found += _ranked(
                proof, repairs, _first_edit_step(edits), _known_map(chain, ()), input_names, expect_ones
            )
            if proof is _Proof.RULES:
                continue

        if cost >= max_edits:
            continue

        # Generate next single-edit transitions from `current_chain`.
        cur_shapes, cur_fail = _forward_pass(current_chain, facts, dialect)
        cur_known = _known_map(current_chain, cur_shapes)
        cur_reach = _forward_reachability(current_chain)
        shared_d, shared_e = _backward_pass(current_chain, wanted, cur_known, facts, blame_node=None, reach=cur_reach)
        limit_node = min(cur_fail, len(current_chain.steps) - 1)

        # No edit follows the last one, so its result must hold as it is. Asking that first costs little: it saves
        # the search for adapters to shapes that mend nothing, and keeps such states out of the count of `_MAX_STATES`.
        # A guard may still make a step hold that is not proven, so guarded repairs are left to `_verify_candidate`.
        check = cost + 1 == max_edits and not allow_guarded
        reached: dict[tuple[int, Shape], bool] = {}

        # Track edited indices so we avoid repeating identical edits.
        edited_nodes = {e.step for e in edits if isinstance(e, StepEdit)}
        for node_idx in range(limit_node + 1):
            if node_idx in edited_nodes:
                continue
            step = current_chain.steps[node_idx]
            if _has_self_interference(current_chain, node_idx, cur_reach):
                node_d, edge_d = _backward_pass(
                    current_chain, wanted, cur_known, facts, blame_node=node_idx, reach=cur_reach
                )
            else:
                node_d, edge_d = shared_d, shared_e

            # The demand holds for the steps after this one as they are. Where the budget leaves an edit for one
            # of them, this step may also give what they do not take yet: such edits are tried last.
            out_demand = node_d[node_idx]
            next_cands = [
                (max(late, relaxed), candidate)
                for relaxed, demand in enumerate((out_demand, TOP_DEMAND) if cost + 1 < max_edits else (out_demand,))
                if not demand.is_bot()
                for candidate in _step_solutions(step, demand, cur_known, facts, min(12, _MAX_LOCAL_SOLUTIONS))
            ]
            for place, candidate in next_cands:
                if candidate == step:
                    continue
                if check and not _reaches(
                    current_chain, node_idx, candidate, cur_known, wanted, facts, dialect, reached
                ):
                    continue
                nxt_chain = _with_step(current_chain, node_idx, candidate)
                nxt_key = _chain_key(nxt_chain)
                if nxt_key in visited_states:
                    continue
                visited_states.add(nxt_key)
                nxt_edits = (*edits, StepEdit(node_idx, step, candidate))
                heapq.heappush(heap, (cost + 1, place, serial, nxt_chain, nxt_edits))
                serial += 1

            if allow_insert:
                for loc, ref in _operand_refs(step):
                    src_shape = cur_known.get(ref.to)
                    if src_shape is None or run_at(src_shape) is not None:
                        continue
                    ed = edge_d.get((node_idx, loc), TOP_DEMAND)
                    if ed.is_bot():
                        continue
                    src_layout = current_chain.layouts.get(ref.to) if isinstance(ref.to, str) else None
                    for target in _edge_targets(ed, src_shape, facts)[:4]:
                        if run_at(target) is not None:
                            continue
                        fed = _replace_operand(step, loc, target)
                        if check and not _reaches(
                            current_chain, node_idx, fed, cur_known, wanted, facts, dialect, reached
                        ):
                            continue
                        # Many states ask for one adapter, and finding it is most of the work of the search.
                        asked = f"{src_shape!r} {target!r} {src_layout!r}"
                        if asked not in made:
                            made[asked] = _synthesize_adapter_bound(
                                dialect, src_shape, target, facts=facts, layout=src_layout, max_candidates=2
                            )
                        for adapter in made[asked]:
                            if not adapter.steps:
                                continue
                            nxt_chain = _splice_adapter(current_chain, node_idx, loc, ref, adapter)
                            nxt_key = _chain_key(nxt_chain)
                            if nxt_key in visited_states:
                                continue
                            visited_states.add(nxt_key)
                            nxt_edits = (*edits, EdgeEdit(node_idx, loc, ref, adapter))
                            heapq.heappush(heap, (cost + 1, late, serial, nxt_chain, nxt_edits))
                            serial += 1

    return found


def _input_map(inputs: Mapping[str, Shape]) -> dict[str | int, Shape]:
    """Copy string-keyed input shapes into a mutable `str | int` mapping."""
    out: dict[str | int, Shape] = {}
    for key, shape in inputs.items():
        out[key] = shape
    return out


def _forward_pass(chain: Chain, facts: Facts | None, dialect: Any | None) -> tuple[ShapeList, int]:
    """Evaluate steps forward while `Known`, returning `(proven_shapes, first_fail_index)`."""
    values = _input_map(chain.inputs)
    shapes: list[Shape] = []
    for index, step in enumerate(chain.steps):
        try:
            outcome = _ask_step(step, values, facts, dialect)
        except (TypeError, ValueError):
            return tuple(shapes), index
        if not isinstance(outcome, Known):
            return tuple(shapes), index
        values[index] = outcome.value
        shapes.append(outcome.value)
    return tuple(shapes), len(chain.steps)


def _reaches(
    chain: Chain,
    index: int,
    step: Step,
    known: Mapping[str | int, Shape],
    wanted: Shape | None,
    facts: Facts | None,
    dialect: Any | None,
    reached: dict[tuple[int, Shape], bool],
) -> bool:
    """Return True when `chain` with `step` at `index` is proven from there on and gives `wanted`.

    The steps before it are as `known`. An operand of `step` may be a shape
    written out, which stands for what any adapter to that shape gives.
    `reached` remembers the answer by the shape `step` gives, since the steps
    after it see no more of it.
    """
    values = {name: shape for name, shape in known.items() if isinstance(name, str) or name < index}
    try:
        outcome = _ask_step(step, values, facts, dialect)
        if not isinstance(outcome, Known):
            return False
        key = (index, outcome.value)
        if key not in reached:
            # Until a later step is proven to work, this shape is one that does not.
            reached[key] = False
            values[index] = outcome.value
            for later in range(index + 1, len(chain.steps)):
                outcome = _ask_step(chain.steps[later], values, facts, dialect)
                if not isinstance(outcome, Known):
                    return False
                values[later] = outcome.value
            reached[key] = wanted is None or _matches(values[len(chain.steps) - 1], wanted, facts)
    except (TypeError, ValueError):
        return False
    return reached[key]


def _known_map(chain: Chain, shapes: Sequence[Shape]) -> dict[str | int, Shape]:
    """Combine `chain.inputs` and proven step shapes into one lookup mapping."""
    out = _input_map(chain.inputs)
    for index, shape in enumerate(shapes):
        out[index] = shape
    return out


def _ask_step(
    step: Step,
    values: Mapping[str | int, Shape],
    facts: Facts | None,
    dialect: Any | None,
) -> Outcome[Shape]:
    """Resolve `step`'s references against `values` and invoke its shape rule."""
    try:
        args = tuple(_resolve(arg, values) for arg in step.args)
        kwargs = {key: _resolve(value, values) for key, value in step.kwargs.items()}
    except KeyError:
        return Unknown("an operand of this step is not proven")
    kwargs["facts"] = facts
    if dialect is not None and step.rule == "ravel":
        return cast("Outcome[Shape]", dialect.reshape(*args, (-1,), **kwargs))
    rule = _lookup_rule(step.rule, dialect)
    return rule(*args, **kwargs)


def _lookup_rule(name: str, dialect: Any | None) -> Callable[..., Outcome[Any]]:
    """Return the shape rule function for `name`, using `dialect` when provided."""
    if dialect is None:
        return _SHAPE_RULES[name]
    return cast("Callable[..., Outcome[Any]]", getattr(dialect, name))


def _forward_reachability(chain: Chain) -> tuple[frozenset[int], ...]:
    """Compute for each step `v` the set of steps reachable from `v` (including `v`)."""
    n = len(chain.steps)
    consumers: list[list[int]] = [[] for _ in range(n)]
    for i, step in enumerate(chain.steps):
        for _, ref in _operand_refs(step):
            if isinstance(ref.to, int):
                consumers[ref.to].append(i)
    reach: list[frozenset[int]] = [frozenset() for _ in range(n)]
    for i in range(n - 1, -1, -1):
        items = {i}
        for c in consumers[i]:
            items.update(reach[c])
        reach[i] = frozenset(items)
    return tuple(reach)


def _has_self_interference(chain: Chain, blame_node: int, reach: Sequence[frozenset[int]]) -> bool:
    """Return True when `blame_node` reaches two or more operands of some downstream step."""
    reachable = reach[blame_node]
    for idx in reachable:
        if idx == blame_node:
            continue
        hits = 0
        for _, ref in _operand_refs(chain.steps[idx]):
            if isinstance(ref.to, int) and ref.to in reachable:
                hits += 1
                if hits >= 2:
                    return True
    return False


def _backward_pass(
    chain: Chain,
    wanted: Shape | None,
    known_map: Mapping[str | int, Shape],
    facts: Facts | None,
    *,
    blame_node: int | None,
    reach: Sequence[frozenset[int]],
) -> tuple[list[ShapeDemand], dict[tuple[int, ArgLoc], ShapeDemand]]:
    """Run reverse topological demand propagation across `chain`."""
    n = len(chain.steps)
    demands: list[ShapeDemand] = [TOP_DEMAND] * n
    edge_demands: dict[tuple[int, ArgLoc], ShapeDemand] = {}
    if wanted is not None:
        demands[n - 1] = demand_from_shape(wanted, facts)

    reachable = reach[blame_node] if blame_node is not None else None
    for idx in range(n - 1, -1, -1):
        step = chain.steps[idx]
        self_int = False
        if reachable is not None and idx != blame_node and idx in reachable:
            hits = sum(1 for _, ref in _operand_refs(step) if isinstance(ref.to, int) and ref.to in reachable)
            self_int = hits >= 2
        try:
            edges = backward_demands(step, demands[idx], known_map, facts=facts, self_interfering=self_int)
        except (TypeError, ValueError):
            # A malformed argument, such as `axes="bad"`: the step says nothing of its operands.
            continue
        for loc, ref, demand in edges:
            edge_demands[(idx, loc)] = demand
            if isinstance(ref.to, int):
                demands[ref.to] = meet_demand(demands[ref.to], demand, facts)
        if len({ref.to for _, ref, _ in edges}) < len(edges):
            # A producer read twice: an adapter on one of its edges leaves the other operand as it is.
            alone = backward_demands(
                step, demands[idx], known_map, facts=facts, self_interfering=self_int, one_edge=True
            )
            edge_demands.update({(idx, loc): demand for loc, _, demand in alone})
    return demands, edge_demands


def _step_solutions(
    step: Step, out_demand: ShapeDemand, values: Mapping[str | int, Shape], facts: Facts | None, limit: int
) -> list[Step]:
    """The candidate edits of `step`, or none where its arguments cannot be read."""
    try:
        return solve_step_edits(step, out_demand, values, facts=facts, max_solutions=limit)
    except (TypeError, ValueError):
        return []


def _edge_targets(demand: ShapeDemand, src_shape: Shape, facts: Facts | None) -> list[Shape]:
    """Instantiate candidate target shapes for adapting `src_shape` to satisfy `demand`."""
    targets = instantiate_targets(demand, src_shape, facts=facts, limit=_MAX_TARGETS_PER_EDGE)
    # Remove the no-op source shape when present.
    return [t for t in targets if t != src_shape]


def _verify_candidate(
    edits: tuple[Edit, ...],
    edited: Chain,
    wanted: Shape | None,
    facts: Facts | None,
    dialect: Any | None,
    allow_guarded: bool,
) -> tuple[_Proof, tuple[GraphRepair, ...]]:
    """Verify `edited` forward: the one repair the rules prove, else one for each path when `allow_guarded=True`.

    An edit is compared with the call it replaced here alone, among the other edits: `axis` 0 and -1 are one axis of
    a vector, and two once another edit makes that vector a matrix. No repair is returned where a step cannot be
    asked, such as a `reshape` to None, whatever path reaches it.
    """
    shapes, fail_at = _forward_pass(edited, facts, dialect)
    if fail_at == len(edited.steps) and (wanted is None or _matches(shapes[-1], wanted, facts)):
        if _undone_by(TRUE, edits, edited, shapes, facts, dialect, _Standing.PROVEN):
            return _Proof.RULES, ()
        return _Proof.RULES, (_build_repair(edits, edited, shapes, TRUE),)
    if not allow_guarded:
        return _Proof.GUARD, ()
    try:
        paths = _step_paths(dialect, edited, facts=facts, expect=wanted)
    except (TypeError, ValueError):
        return _Proof.GUARD, ()
    conditional: list[GraphRepair] = []
    for path in paths:
        verdict = path.when.under(facts)
        if verdict is False or _undone_by(
            path.when, edits, edited, path.shapes, facts, dialect, _Standing.CASES
        ):
            continue
        if verdict is True:
            # Paths exclude one another, so no other one is left.
            return _Proof.CASES, (_build_repair(edits, edited, path.shapes, TRUE),)
        conditional.append(_build_repair(edits, edited, path.shapes, path.when))
    return _Proof.GUARD, tuple(conditional)


def _undone_by(
    when: Condition,
    edits: tuple[Edit, ...],
    edited: Chain,
    shapes: ShapeList,
    facts: Facts | None,
    dialect: Any | None,
    runs: _Standing,
) -> bool:
    """Whether some edit changes nothing where `when` holds, as `axis=None` for `axis=0` where only axis 0 has size 1.

    The chain without that edit then runs under `when` too, with the same shapes. `runs` says how the edited steps
    were found to run: the replaced call must stand as well as that.
    """
    try:
        known = when.facts_part(facts)
    except Contradiction:
        return True
    values = _known_map(edited, shapes)
    return any(
        _same_call(before, edited.steps[index], values, known, dialect, shapes[index], runs)
        for index, before in _written_before(edits)
    )


def _with_one_edit_less(edits: tuple[Edit, ...], edited: Chain) -> Iterator[Chain]:
    """The chains that `edited` is with one of its edits undone, each edit that others build on left in."""
    for index, before in _written_before(edits):
        yield _with_step(edited, index, before)
    for position, edit in enumerate(edits):
        if not isinstance(edit, EdgeEdit):
            continue
        start, count, source = edit.consumer, len(edit.adapter.steps), edit.source_ref
        for later in edits[position + 1:]:
            if isinstance(later, StepEdit):
                if start <= later.step < start + count:
                    break
                continue
            if start <= later.consumer < start + count:
                break
            added = len(later.adapter.steps)
            source = cast(Ref, _shift_value(source, later.consumer, added))
            if later.consumer < start:
                start += added
        else:
            yield _without_steps(edited, start, count, source)


def _without_steps(chain: Chain, start: int, count: int, source: Ref) -> Chain:
    """`chain` without `count` steps from `start` on, what read the last of them reading `source`."""
    last = start + count - 1
    kept = [
        Step(step.rule, *(_reread(arg, last, source) for arg in step.args),
             **{key: _reread(value, last, source) for key, value in step.kwargs.items()})
        for step in chain.steps[start + count:]
    ]
    steps = [*chain.steps[:start], *(_shift_step(step, last, -count) for step in kept)]
    return Chain(dict(chain.inputs), steps, layouts=dict(chain.layouts) if chain.layouts else None)


def _reread(value: Any, index: int, source: Ref) -> Any:
    """`value` with every reference to step `index` replaced by `source`."""
    if isinstance(value, Ref):
        return source if value.to == index else value
    if type(value) in (list, tuple):
        return type(value)(_reread(item, index, source) for item in value)
    return value


def _implies(when: Condition, guards: Sequence[Condition], facts: Facts | None) -> bool:
    """Whether one of `guards` is known to hold wherever `when` and the facts do, one for each case of `when`."""
    if isinstance(when, AnyOf):
        return all(_implies(part, guards, facts) for part in when.parts)
    parts = when.parts if isinstance(when, AllOf) else (when,)
    if any(guard == when or guard in parts for guard in guards):
        return True
    if not guards:
        return False
    try:
        known = when.facts_part(facts)
    except Contradiction:
        return True
    return any_of(*guards).under(known) is True


def _written_before(edits: tuple[Edit, ...]) -> Iterator[tuple[int, Step]]:
    """For each `StepEdit`, its step's index in the final chain and the step as it would stand there unedited."""
    for position, edit in enumerate(edits):
        if not isinstance(edit, StepEdit):
            continue
        index, step = edit.step, edit.before
        for later in edits[position + 1:]:
            if not isinstance(later, EdgeEdit) or later.consumer > index:
                continue
            added = len(later.adapter.steps)
            if later.consumer == index:
                step = _replace_operand(step, later.arg_index, Ref(index + added - 1))
            else:
                step = _shift_step(step, later.consumer, added)
            index += added
        yield index, step


@functools.cache
def _signature(rule: str) -> inspect.Signature:
    """The signature of a shape rule."""
    return inspect.signature(_SHAPE_RULES[rule])


def _same_call(
    before: Step,
    after: Step,
    values: Mapping[str | int, Shape],
    facts: Facts | None,
    dialect: Any | None,
    gives: Shape,
    runs: _Standing,
) -> bool:
    """Whether two steps over the same operands are one call written in two ways.

    `values` holds the operands' shapes, and `gives` the shape `after` gives. False where the calls differ, where one
    of them cannot be read, and where `before` stands below `runs`: a spelling the library refuses, such as NumPy's
    `axis=[0]`, is not the call it runs for `axis=0`. Calls are compared by their text, as `_chain_key` compares
    chains: an index array has no plain equality.
    """
    if before.rule != after.rule:
        return False
    if repr(before) == repr(after):
        return True
    one, two = (_normal_call(step, values, facts) for step in (before, after))
    if one is None or two is None:
        return False
    if before.rule not in ("reshape", "broadcast_to"):
        if repr(one) != repr(two):
            return False
    else:
        # The operand and the shape these give are all there is to the call.
        if one["shape"] != two["shape"]:
            return False
        given = _given_shape(before, values, facts, dialect)
        if given is None or not _same_shape(given, gives, facts):
            return False
    return _standing(before, values, facts, dialect) >= runs


def _standing(step: Step, values: Mapping[str | int, Shape], facts: Facts | None, dialect: Any | None) -> _Standing:
    """How far the library's rule accepts a step as it is written."""
    try:
        outcome = _ask_step(step, values, facts, dialect)
    except (TypeError, ValueError):
        return _Standing.REFUSED
    if isinstance(outcome, Known):
        return _Standing.PROVEN
    if isinstance(outcome, Refused):
        return _Standing.REFUSED
    return _Standing.OPEN if outcome.cases is None else _Standing.CASES


def _given_shape(
    step: Step, values: Mapping[str | int, Shape], facts: Facts | None, dialect: Any | None
) -> Shape | None:
    """The shape a `reshape` or `broadcast_to` gives: the one proven, else the one written, or None for neither."""
    try:
        outcome = _ask_step(step, values, facts, dialect)
        if isinstance(outcome, Known):
            return outcome.value
        written = _argument(step, "newshape" if step.rule == "reshape" else "target")
        return as_shape((written,) if isinstance(written, int) else written)
    except (TypeError, ValueError):
        return None


def _same_shape(one: Shape, two: Shape, facts: Facts | None) -> bool:
    """Whether two shapes are proven the same on every axis."""
    return len(one) == len(two) and all(
        a == b or not (isinstance(a, (Run, AnyDim)) or isinstance(b, (Run, AnyDim))) and equal(a, b, facts)
        for a, b in zip(one, two, strict=True)
    )


def _normal_call(step: Step, values: Mapping[str | int, Shape], facts: Facts | None) -> dict[str, Any] | None:
    """A step's arguments by name, each default written out and each axis counted from the front.

    None where the arguments do not fit the rule. An argument that cannot be
    read, such as an axis out of range, is left as written.
    """
    try:
        bound = _signature(step.rule).bind(*step.args, **step.kwargs)
        bound.apply_defaults()
    except TypeError:
        return None
    call = dict(bound.arguments)
    try:
        if "keepdims" in call:
            call["keepdims"] = bool(call["keepdims"])
        operands = _operand_shapes(call, values)
    except (KeyError, TypeError, ValueError):
        return call
    if not operands or any(run_at(operand) is not None for operand in operands):
        return call
    shape = operands[0]
    rank = len(shape)
    if step.rule in ("transpose", "swapaxes", "moveaxis"):
        return {"shape": call["shape"], "axes": _permutation(step, call, rank)}
    if step.rule in ("reduce", "reduce_shape", "arg_reduce"):
        call["axis"] = tuple(range(rank)) if call["axis"] is None else _axes_from_front(call["axis"], rank)
    elif step.rule == "squeeze":
        ones = tuple(i for i, d in enumerate(shape) if equal(cast(Any, d), 1, facts))
        if call["axis"] is not None:
            call["axis"] = _axes_from_front(call["axis"], rank)
        elif not any(can_be(cast(Any, d), 1, facts) for i, d in enumerate(shape) if i not in ones):
            call["axis"] = ones
    elif step.rule == "expand_dims":
        axis = call["axis"]
        call["axis"] = _axes_from_front(axis, rank + (len(axis) if isinstance(axis, (tuple, list)) else 1))
    elif step.rule == "concatenate" and call["axis"] is not None:
        call["axis"] = _axes_from_front(call["axis"], rank)
    elif step.rule == "stack":
        call["axis"] = _axes_from_front(call["axis"], rank + 1)
    elif step.rule == "vecdot" and len({len(operand) for operand in operands}) == 1:
        call["axis"] = _axes_from_front(call["axis"], rank)
    elif step.rule == "tensordot":
        call["axes"] = _contracted(call["axes"], rank, len(operands[1]))
    elif step.rule == "index":
        call["key"] = _normal_key(call["key"], shape, facts)
    return call


def _operand_shapes(call: Mapping[str, Any], values: Mapping[str | int, Shape]) -> list[Shape]:
    """The shapes of a call's operands, from its arguments by name."""
    if "shapes" in call:
        return [as_shape(_resolve(shape, values)) for shape in call["shapes"]]
    return [as_shape(_resolve(call[name], values)) for name in ("shape", "a", "b") if name in call]


def _axes_from_front(axis: Any, rank: int) -> Any:
    """Axes as a sorted tuple counted from the front, or as written where they are not axes of `rank`."""
    try:
        found = normalize_axes(axis, rank)
    except (TypeError, ValueError):
        return axis
    return tuple(sorted(found)) if isinstance(found, tuple) else axis


def _permutation(step: Step, call: Mapping[str, Any], rank: int) -> Any:
    """The order of the operand's axes a transpose, swapaxes or moveaxis gives, or the arguments as written."""
    written = tuple(value for name, value in call.items() if name not in ("shape", "facts"))
    try:
        if step.rule == "moveaxis":
            source, target = (normalize_axes(axis, rank) for axis in written)
            if not isinstance(source, tuple) or not isinstance(target, tuple) or len(source) != len(target):
                return written
            order = [i for i in range(rank) if i not in source]
            for to, axis in sorted(zip(target, source, strict=True)):
                order.insert(to, axis)
            return order
        if step.rule == "swapaxes":
            pair = [normalize_axes(axis, rank) for axis in written]
            if any(not isinstance(axis, tuple) or len(axis) != 1 for axis in pair):
                return written
            order = list(range(rank))
            (first,), (second,) = cast(list[tuple[int]], pair)
            order[first], order[second] = second, first
            return order
        (axes,) = written
        if axes is None:
            return list(range(rank))[::-1]
        found = normalize_axes(axes, rank)
    except (TypeError, ValueError):
        return written
    return list(found) if isinstance(found, tuple) and len(found) == rank else written


def _contracted(axes: Any, rank_a: int, rank_b: int) -> Any:
    """The pairs of axes `tensordot` sums over, sorted, or `axes` as written where they cannot be read."""
    try:
        if isinstance(axes, int):
            return [(rank_a - axes + i, i) for i in range(axes)] if 0 <= axes <= min(rank_a, rank_b) else axes
        first, second = axes
        one, two = normalize_axes(first, rank_a), normalize_axes(second, rank_b)
        return sorted(zip(one, two, strict=True)) if isinstance(one, tuple) and isinstance(two, tuple) else axes
    except (TypeError, ValueError):
        return axes


def _normal_key(key: Any, shape: Shape, facts: Facts | None) -> Any:
    """A basic index as what it takes of each axis and where the axes and the new ones land, else its text."""
    items = list(key) if isinstance(key, tuple) else [key]
    if not all(item is None or item is Ellipsis or type(item) in (int, slice) for item in items):
        return repr(items)
    if items.count(Ellipsis) > 1:
        return repr(items)
    free = len(shape) - sum(1 for item in items if item is not None and item is not Ellipsis)
    if free < 0:
        return repr(items)
    if Ellipsis not in items:
        items.append(Ellipsis)
    at = items.index(Ellipsis)
    items[at:at + 1] = [slice(None)] * free

    taken: list[Any] = []
    landed: list[int | None] = []
    for item in items:
        if item is None:
            landed.append(None)
            continue
        size = cast(Any, shape[len(taken)])
        if equal(size, 1, facts):
            size = 1
        if isinstance(item, slice):
            landed.append(len(taken))
            taken.append(_normal_slice(item, size, facts))
        else:
            taken.append(item + size if isinstance(size, int) and -size <= item < 0 else item)
    return taken, landed


def _normal_slice(item: slice, size: Any, facts: Facts | None) -> Any:
    """What a slice takes of an axis: its range where the sizes are integers, else its parts with defaults written."""
    parts = (item.start, item.stop, item.step)
    if isinstance(size, int) and all(part is None or type(part) is int for part in parts) and item.step != 0:
        return range(*item.indices(size))
    step = 1 if item.step is None else item.step
    if type(step) is not int or step <= 0:
        return (item.start, item.stop, step)
    stop = item.stop
    if stop is not None and equal(stop, size, facts):
        stop = None
    return (0 if item.start is None else item.start, stop, step)


def _build_repair(edits: tuple[Edit, ...], chain: Chain, shapes: ShapeList, guard: Condition) -> GraphRepair:
    """Build a `GraphRepair` with read-only `shapes` mapping."""
    shape_map = _input_map(chain.inputs)
    for idx, shape in enumerate(shapes):
        shape_map[idx] = shape
    return GraphRepair(edits, chain, MappingProxyType(shape_map), shapes[-1], guard)


def _with_step(chain: Chain, index: int, step: Step) -> Chain:
    """Return a copy of `chain` replacing step `index` with `step`."""
    steps = list(chain.steps)
    steps[index] = step
    return Chain(dict(chain.inputs), steps, layouts=dict(chain.layouts) if chain.layouts else None)


def _splice_adapter(chain: Chain, consumer: int, loc: ArgLoc, source_ref: Ref, adapter: Adapter) -> Chain:
    """Splice `adapter.steps` immediately before `consumer`, shifting later step references."""
    k = len(adapter.steps)
    prefix = [_shift_step(s, 0, 0) for s in chain.steps[:consumer]]
    inserted: list[Step] = []
    for i, astep in enumerate(adapter.steps):
        operand = source_ref if i == 0 else Ref(consumer + i - 1)
        inserted.append(astep.to_step(operand))
    new_consumer = _replace_operand(chain.steps[consumer], loc, Ref(consumer + k - 1))
    suffix = [_shift_step(s, consumer, k) for s in chain.steps[consumer + 1:]]
    all_steps = [*prefix, *inserted, new_consumer, *suffix]
    return Chain(dict(chain.inputs), all_steps, layouts=dict(chain.layouts) if chain.layouts else None)


def _shift_step(step: Step, threshold: int, delta: int) -> Step:
    """Shift integer `Ref` targets `>= threshold` by `+delta`."""
    if delta == 0:
        return step
    args = tuple(_shift_value(arg, threshold, delta) for arg in step.args)
    kwargs = {key: _shift_value(val, threshold, delta) for key, val in step.kwargs.items()}
    return Step(step.rule, *args, **kwargs)


def _shift_value(value: Any, threshold: int, delta: int) -> Any:
    """Recursively shift integer `Ref` targets `>= threshold` by `+delta`."""
    if isinstance(value, Ref):
        if isinstance(value.to, int) and value.to >= threshold:
            return Ref(value.to + delta)
        return value
    if type(value) is list:
        return [_shift_value(item, threshold, delta) for item in value]
    if type(value) is tuple:
        return tuple(_shift_value(item, threshold, delta) for item in value)
    return value


def _replace_operand(step: Step, loc: ArgLoc, new_ref: Ref | Shape) -> Step:
    """Return a copy of `step` replacing the operand at `loc` with `new_ref`, a reference or a shape written out."""
    path = loc if isinstance(loc, tuple) else (loc,)
    args = list(step.args)
    kwargs = dict(step.kwargs)
    first = path[0]
    if isinstance(first, str):
        kwargs[first] = _with_item(kwargs[first], path[1:], new_ref)
    else:
        args[first] = _with_item(args[first], path[1:], new_ref)
    return Step(step.rule, *args, **kwargs)


def _with_item(value: Any, path: tuple[int | str, ...], new_ref: Ref | Shape) -> Any:
    """Return a copy of the argument `value` with `new_ref` at `path` inside it, or `new_ref` for no path."""
    if not path:
        return new_ref
    items = list(value)
    index = cast(int, path[0])
    items[index] = _with_item(items[index], path[1:], new_ref)
    return tuple(items) if isinstance(value, tuple) else items


def _first_edit_step(edits: Sequence[Edit]) -> int:
    """Return the earliest step index touched by `edits`."""
    if not edits:
        return 0
    return min(e.step if isinstance(e, StepEdit) else e.consumer for e in edits)


def _ranked(
    proof: _Proof,
    repairs: Sequence[GraphRepair],
    first_step: int,
    known_map: Mapping[str | int, Shape],
    input_names: set[str],
    expect_ones: int,
) -> list[RankedRepair]:
    """The repairs of one candidate with their sort keys."""
    return [
        (_repair_order(proof, at, repair, first_step, known_map, input_names, expect_ones), repair)
        for at, repair in enumerate(repairs)
    ]


def _repair_order(
    proof: _Proof,
    position: int,
    repair: GraphRepair,
    first_step: int,
    known_map: Mapping[str | int, Shape],
    input_names: set[str],
    expect_ones: int,
) -> RepairOrder:
    """Compute the deterministic ranking key for `repair`, the one at `position` among those of its candidate."""
    n_edits = len(repair.edits)
    has_edge = 1 if any(isinstance(e, EdgeEdit) for e in repair.edits) else 0
    edge_view_rank = 0
    for e in repair.edits:
        if isinstance(e, EdgeEdit):
            if isinstance(e.adapter.view, Known):
                vr = 0 if e.adapter.view.value else 2
            else:
                vr = 1
            edge_view_rank = max(edge_view_rank, vr)
    kept = input_names <= {*names(repair.result), *run_names(repair.result)}
    extra_ones = _ones(repair.result) > expect_ones

    lost = 0
    rank_change = 0
    for e in repair.edits:
        if isinstance(e, StepEdit):
            refs = _operand_refs(e.before)
            in_shape = known_map.get(refs[0][1].to) if refs else None
            out_shape = repair.shapes.get(e.step, ())
            lost += len(set(_shape_names(in_shape or ())) - set(_shape_names(out_shape)))
            rank_change += abs(len(out_shape) - len(in_shape or ()))
    # Paths past the first few of a candidate come last, so that one candidate cannot fill `max_candidates`.
    crowded = position >= _LEADING_PATHS
    return (
        proof, crowded, n_edits, has_edge, edge_view_rank, not kept, lost, rank_change, extra_ones, first_step,
        str(repair),
    )


def _matches(result: Shape, wanted: Shape, facts: Facts | None = None) -> bool:
    """Return True when `result` matches `wanted`, allowing `ANY` and `ANY_RUN`."""
    if len(result) != len(wanted):
        return False
    for got, want in zip(result, wanted, strict=True):
        if isinstance(want, Run):
            if not isinstance(got, Run) or (want.name is not None and got != want):
                return False
        elif isinstance(got, Run) or (
            not isinstance(want, AnyDim) and (isinstance(got, AnyDim) or not equal(got, want, facts))
        ):
            return False
    return True


def _ones(shape: Shape) -> int:
    """Count literal size-1 axes in `shape`."""
    return sum(1 for dim in shape if isinstance(dim, int) and dim == 1)


def _shape_names(shape: Shape) -> tuple[str, ...]:
    """Return every symbolic name in `shape`, including named runs."""
    out: list[str] = []
    for dim in shape:
        out.extend(run_names((dim,)) if isinstance(dim, Run) else names(dim))
    return tuple(out)


def _chain_key(chain: Chain) -> str:
    """Return a deterministic structural key for deduplicating candidate chains."""
    parts = [f"{s.rule}({s.args!r}, {sorted(s.kwargs.items())!r})" for s in chain.steps]
    return "|".join(parts)


def _describe_step(before: Step, after: Step) -> str:
    """Describe how `after` differs from `before`."""
    if before.rule != after.rule:
        return f"{before.rule} -> {after.rule}"

    changed: list[str] = []
    for field_name in (
        "keepdims", "axis", "axes", "source", "destination", "axis1", "axis2", "newshape", "target", "key"
    ):
        old_val = _argument(before, field_name)
        new_val = _argument(after, field_name)
        if field_name == "keepdims" and bool(old_val) == bool(new_val):
            continue
        if old_val != new_val:
            if field_name in ("newshape", "target"):
                changed.append(f"{field_name} {_format_shape_arg(old_val)} -> {_format_shape_arg(new_val)}")
            else:
                changed.append(f"{field_name} {old_val!r} -> {new_val!r}")
    if changed:
        return ", ".join(changed)
    if before.args != after.args:
        return f"args {before.args!r} -> {after.args!r}"
    return "edit"


def _format_shape_arg(value: Any) -> str:
    """Format a shape-like step argument cleanly, falling back to `repr`."""
    if isinstance(value, (tuple, list)):
        try:
            return fmt_shape(as_shape(value))
        except (TypeError, ValueError):
            pass
    return repr(value)

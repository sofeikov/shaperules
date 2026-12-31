"""Bidirectional whole-DAG shape repair over `shaperules.chains.Chain`.

`sr.repairs` answers for one call. A failure at the sink of a computation graph
often originates earlier—for example, a missing `keepdims=True` in a reduction,
a wrong non-sink `reshape` target, or a missing `swapaxes` before a `matmul`.

`repair_graph` runs bidirectional abstract interpretation over the bounded
shape-demand meet-semilattice in `shaperules._demand`:

1. A forward pass computes `Known` shapes on valid prefixes and branches.
2. A reverse topological pass propagates shape demands backward, meeting
   constraints at fan-outs and relaxing self-interfering diamond nodes.
3. The last `StepEdit` of a repair comes from a sketch of its step
   (`shaperules._sketch`): the suspect argument with holes, walked forward,
   and the equations of the paths that reach the end. Local algebraic solvers
   give the edits before the last, and all edits of a step no sketch mends.
   The demands and new orders of the axes give the shapes for `EdgeEdit`s on
   blamed edges. `synthesize_adapter` makes the adapters for the repairs
   returned.
4. One search tries sets of up to `max_edits` edits, the smallest first. All
   edits name steps of the user's chain.
5. Every candidate is verified forward through the active `Dialect`'s rules.
   With `allow_guarded=True` a candidate they do not prove is walked as
   `sr.requires` walks it, and each path that reaches the end is one repair
   under that path's condition.
"""
from __future__ import annotations

import contextlib
import functools
import heapq
import itertools
import operator
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from types import MappingProxyType
from typing import Any, TypeAlias, TypeVar, cast

from . import _sketch
from ._demand import (
    TOP_DEMAND,
    ArgLoc,
    ShapeDemand,
    _broadcast_target_hint,
    _operand_refs,
    backward_demands,
    demand_accepts,
    demand_from_shape,
    instantiate_targets,
    meet_demand,
    numel_demand,
    rearranged_targets,
    resized_targets,
    solve_step_edits,
)
from ._gate import _allow_wide_shapes, gated, is_shape
from ._step_edits import _first_operand_shape
from .adapters import Adapter, _reshape_mixes_axes, _shapes_equal, _synthesize_adapter_bound
from .axes import normalize_axes
from .cases import FALSE, TRUE, AllOf, AnyOf, Condition, all_of, any_of
from .chains import (
    Chain,
    Ref,
    Step,
    _bind_step,
    _chain,
    _fresh_in,
    _given_by,
    _Known,
    _minted,
    _refs,
    _replace_fields,
    _resolve,
    _Scalar,
    _Source,
    _step_lookup,
    _step_paths,
    _Unlaid,
)
from .dims import (
    ANY,
    AnyDim,
    Dim,
    Run,
    RunNotModelled,
    Shape,
    ShapeLike,
    Sizes,
    as_shape,
    can_be,
    equal,
    fmt,
    fmt_shape,
    names,
    prod,
    run_at,
    run_names,
    substitute_shape,
    unequal,
)
from .facts import Contradiction, Facts
from .forms import PolyForm, atom, lower_bound
from .indexing import IntArray, Mask
from .layout import Layout, _c_order_unchecked
from .outcome import Known, Outcome, Unknown
from .repairs import _fits, _matches, _one_spelling, _ones, _open_run
from .reshaping import _asked, _one_size
from .rules import Rule

_T = TypeVar("_T")

_MAX_STATES = 512
"""Maximum number of drafts expanded in one search."""

_MAX_WALKS = (256, 32)
"""Maximum number of drafts that `allow_guarded` follows path by path: those of one edit or none, and longer ones."""

_MAX_WALKED = 4096
"""Maximum number of steps that the walks of sketches cover in one search, those of a sketched step counted once."""

_MAX_GUESSES = 2
"""Maximum number of drafts that `allow_guarded` follows for an order of axes that no step asks for."""

_MAX_LOCAL_SOLUTIONS = (32, 12)
"""Maximum number of edits of one step tried for one demand: on the user's chain, and on one edited already."""

_MAX_TARGETS_PER_EDGE = (12, 8)
"""Maximum number of shapes one edge is adapted to: those its demand writes out, then as many new orders of axes."""

_MAX_ADAPTERS = (4, 2)
"""Maximum number of adapters to one shape listed: for a repair of one edit, and for a longer one."""

_MAX_KEPT = 1024
"""Maximum number of answers of one kind that a search keeps for drafts to share, those read last."""

_LEADING_PATHS = 4
"""How many conditional repairs of one candidate are ranked before the rest of every candidate."""

Edit: TypeAlias = "StepEdit | EdgeEdit"
"""One repair edit: an in-place argument change or an edge-adapter insertion."""

Nearness: TypeAlias = tuple[int, int, int, int]
"""How far edits are from what the user wrote: axes given up, entries changed, names left out, and sizes from nowhere.

The first are None for axes the user gave, which flattens or drops all of them. The
last are met nowhere else in the chain, or written once more in an argument
that has them.
"""

RepairOrder: TypeAlias = tuple[
    "_Proof", bool, int, int, int, bool, Nearness, int, int, bool, int, int, bool, int, str
]
"""Deterministic sort key for a `GraphRepair`."""

ShapeList: TypeAlias = tuple[Shape, ...]
"""Proven output shape of every step in topological order."""

Values: TypeAlias = dict["str | int", Shape]
"""The shape of each input, by name, and of each step, by index."""

Draft: TypeAlias = tuple["_Node", ...]
"""The user's chain with some edits made: the steps that differ from the user's, by index. `()` is that chain."""

Changed: TypeAlias = Mapping[int, "Shape | None"]
"""The steps of a draft with another shape than in the user's chain, by index, `None` where none is proven."""


class _Proof(IntEnum):
    """How a repair was verified, best first: the first key of the ranking."""

    RULES = 0
    """Every step is `Known`: what the call without `allow_guarded` returns."""

    CASES = 1
    """A path of the cases whose condition the facts prove: the guard is `TRUE` too."""

    GUARD = 2
    """A path of the cases that holds only under its condition."""


class _Standing(IntEnum):
    """How far a draft runs, worst first."""

    REFUSED = 0
    """A step is refused, raises or is `Unknown` without cases, or the result is another shape than `expect`.

    Where no guard is asked for, so is each draft that is not `PROVEN`: whether it has cases is not looked up.
    """

    CASES = 1
    """A step is `Unknown` with cases, or the result may be `expect`: it may run under a guard."""

    PROVEN = 2
    """Every step is `Known`, and the result is `expect`."""


@dataclass(frozen=True, slots=True)
class _Fed(Ref):
    """What a step reads where an adapter feeds it: a shape of its own, by a name no input has.

    Attributes:
        source: The operand of the user's chain that the adapter reads.
        target: The shape the adapter gives. Any adapter to it will do.
    """

    source: Ref
    target: Shape


@dataclass(frozen=True, slots=True, eq=False)
class _Node:
    """One step of a draft. The search makes one for each step it meets, and knows it by `number`.

    Attributes:
        index: Its place in the chain.
        step: The step, reading a `_Fed` where an adapter feeds it.
        number: What tells it from the other nodes of the search.
        call: What it shares with the nodes that make the same call, whatever operands they read.
        reads: Its operands, each with its place.
    """

    index: int
    step: Step
    number: int
    call: int
    reads: tuple[tuple[ArgLoc, Ref], ...]


@dataclass(frozen=True, slots=True)
class _Run:
    """How a draft runs.

    Attributes:
        changed: The shape of each step before `fail` that has another one in the user's chain, in their order.
        fail: The first step that is not proven, or the number of steps.
        standing: How far the draft runs.
    """

    changed: Mapping[int, Shape]
    fail: int
    standing: _Standing


@dataclass(frozen=True, slots=True)
class _Change:
    """One edit of a draft, before an adapter is chosen: a step written anew, or a place in it that is fed."""

    step: int
    after: Step | None = None
    loc: ArgLoc = 0
    fed: _Fed | None = None


@dataclass(frozen=True, slots=True)
class _Found:
    """A draft that runs under `guard`, with the shape of each of its steps."""

    draft: Draft
    proof: _Proof
    guard: Condition
    shapes: ShapeList
    inputs: Mapping[str | int, Shape]
    position: int = 0

    @property
    def values(self) -> Values:
        """The shape of each input, of each step and of what each adapter gives."""
        values = dict(self.inputs)
        values.update(enumerate(self.shapes))
        values.update({ref.to: ref.target for node in self.draft for _, ref in node.reads if isinstance(ref, _Fed)})
        return values


@dataclass(frozen=True, slots=True)
class StepEdit:
    """One in-place edit replacing the step at `step` in `chain.steps`.

    Attributes:
        step: The 0-based index of the edited step in the chain given to `repair_graph`.
        before: The original step.
        after: The edited step. Its `Ref`s name operands of the chain given, also where an `EdgeEdit` adapts one.
        no_op: True when `after` (`transpose`, `swapaxes`, or `moveaxis`) leaves
            its operand's shape and axis order unchanged, so callers can remove
            the step instead of rewriting it.
    """

    step: int
    before: Step
    after: Step
    no_op: bool = False

    def __repr__(self) -> str:
        """Represent this edit, showing `no_op=True` only when set."""
        extra = ", no_op=True" if self.no_op else ""
        return f"StepEdit(step={self.step!r}, before={self.before!r}, after={self.after!r}{extra})"

    def __str__(self) -> str:
        """Describe this step edit concisely."""
        text = f"node {self.step} ({self.before.rule}): {_describe_step(self.before, self.after)}"
        return f"{text} (no-op; remove step)" if self.no_op else text


@dataclass(frozen=True, slots=True)
class EdgeEdit:
    """One structural edit inserting an `Adapter` along an operand edge.

    Attributes:
        consumer: The 0-based index, in the chain given to `repair_graph`, of
            the consumer step receiving the adapter.
        arg_index: Operand location in the consumer, as its own `StepEdit`
            leaves it where the repair has one: a position `i` in
            `consumer.args` or a name in `consumer.kwargs`, or a tuple of
            that and an index for joins taking a list of operands: `(0, 1)`
            or `("shapes", 1)`.
        source_ref: The original producer `Ref` adapted by `adapter`.
        adapter: The proven view pipeline inserted on this edge. Its `view`,
            `guard` and `complete` are those of the array it reads in the
            repaired chain: an input as `Chain.layouts` lays it out, or the
            result of a step as NumPy lays it out after the other edits.
            `view` is `Unknown` where that layout is not known and matters.
    """

    consumer: int
    arg_index: ArgLoc
    source_ref: Ref
    adapter: Adapter

    def __str__(self) -> str:
        """Describe this edge-adapter insertion concisely."""
        return f"edge {self.source_ref.to} -> node {self.consumer}[{self.arg_index}]: {self.adapter}"


def _graph_repair(
    edits: tuple[Edit, ...], chain: Chain, shapes: dict[str | int, Shape], result: Shape, guard: Condition
) -> GraphRepair:
    return GraphRepair(edits, chain, MappingProxyType(shapes), result, guard)


@dataclass(frozen=True, slots=True)
class GraphRepair:
    """One proven repair of a `Chain`, with the shape of every step and the guard they hold under.

    Attributes:
        edits: The edits, empty when the original graph already passed. Each
            names steps of the chain given to `repair_graph`, by their index
            there, so they can be made in any order. A step has one
            `StepEdit` at most, and an operand one `EdgeEdit`.
        chain: The repaired `Chain`: the chain given with its edited steps,
            and the steps of each adapter right before the step it feeds. Those
            may take it past `chains.MAX_CHAIN_STEPS`.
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

    def __hash__(self) -> int:
        return hash((self.edits, self.chain, frozenset(self.shapes.items()), self.result, self.guard))

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[tuple[Edit, ...], Chain, dict[str | int, Shape], Shape, Condition], GraphRepair],
        tuple[tuple[Edit, ...], Chain, dict[str | int, Shape], Shape, Condition],
    ]:
        # A read-only mapping is not pickled: the repair is rebuilt from a plain one.
        return (_graph_repair, (self.edits, self.chain, dict(self.shapes), self.result, self.guard))

    def __str__(self) -> str:
        """Format all edits separated by semicolons, or `no edit`."""
        return "; ".join(str(edit) for edit in self.edits) or "no edit"


MAX_EDITS = 4
"""The largest `max_edits` value `repair_graph` accepts."""

MAX_CANDIDATES = 1024
"""The largest `max_candidates` value `repair_graph` accepts."""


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
    prove_view: bool = True,
) -> tuple[GraphRepair, ...]:
    """Find minimal proven repairs for a `Chain` using bidirectional shape demands.

    Propagates shape demands backward from `expect` and failing nodes over a
    bounded meet-semilattice, synthesizes in-place `StepEdit`s and optional
    `EdgeEdit` adapter insertions, and verifies every candidate forward through
    the shape rules. For NumPy the layout of what an adapter reads is followed
    through the repaired chain when `prove_view=True`, so `Adapter.view` says
    whether that call keeps the buffer. An edit that writes the same call in another way, such as
    `axis=-1` for the last axis by its number, is never proposed. A spelling
    the library refuses is another call: NumPy takes no `axis=[0]` in a sum,
    so `axis=0` repairs it.

    No repair holds another one: it is left out where fewer of its edits do,
    or an edit of fewer of the arguments that one changes. Two that write the
    same calls in two ways are given once, in the way nearest to the user's
    own. Two shapes that `facts` make equal are one here.

    For torch, name a reduction: `Step("reduce_shape", "sum", x, axis=-1)`
    and not `Step("reduce", x, axis=-1)`. torch's reductions do not agree on
    `keepdims`, so without a name `keepdims=True` is `Unknown` there and is
    not proposed.

    Args:
        chain: The computation graph to repair.
        expect: Optional target shape for the sink. `ANY` matches any size of
            one axis. `ANY_RUN` matches any number of axes, none included, at
            the front, at the end or between others; a shape holds one run at
            most. A run with a name, `"*S"`, matches that run only. None
            requires only that every step is proven.
        facts: Facts restricting admissible dimension assignments, or None.
        max_edits: Maximum number of edits in one repair (1 to `MAX_EDITS`).
        allow_insert: When True, also propose `EdgeEdit` adapter insertions. An
            operand whose shape holds a run of axes gets none.
        allow_guarded: When True, also return conditional repairs, after every
            repair the call without it returns. Each path `sr.requires` finds
            through a candidate gives one repair, with the condition of that
            path as `guard` and the shapes of that path. Where no single shape
            is known to fit some step on the whole path, the path gives one
            repair for each shape, up to 8. A chain that already runs under a
            guard is returned with no edit. A repair is left out where fewer
            of its edits, or none, are proven to do at every size its guard
            allows. The check splits `"or"` parts inside the guard into up to
            32 cases (2 levels deep), with a budget of 512 non-syntactic cases
            across one call; past either limit it keeps the repair.
        max_candidates: Maximum number of ranked repairs returned (1 to `MAX_CANDIDATES`).
        prove_view: When False, skip layout tracking for intermediate steps and
            skip view proofs for synthesized `EdgeEdit` adapters. Non-identity
            adapters report `view=Unknown(...)`, `guard=FALSE`, and
            `complete=False`.

    Returns:
        Repairs sorted by: proven before conditional, fewer edits, `StepEdit`
        before `EdgeEdit`, edits keeping the shape asked for by `reshape` or
        `broadcast_to`, adapters and `reshape` edits that keep the axes before
        those that mix them (`Adapter.mixes_axes`), step edits nearer to what
        you wrote (axes you gave not turned to None, fewer entries changed,
        fewer names left out, fewer sizes met nowhere else in the chain),
        adapter view class (`Known(True)` before `Unknown` before
        `Known(False)`), fewer adapter order inversions (of pieces of a cut
        axis and of equal-sized axes), input-name preservation, minimal node
        disturbance (names lost relative to what the original step kept, or
        its input when it failed, and rank change), no extra size-1 axes,
        earliest edited step index, and canonical edit text. Of the
        conditional repairs of one candidate, the first 4 are ranked so, and
        the others come after those of every other candidate.

    Raises:
        TypeError: When `chain` is not a `Chain`, or `facts` is neither `Facts`
            nor None.
        ValueError: When `max_edits` is outside `1..MAX_EDITS`,
            `max_candidates` is outside `1..MAX_CANDIDATES`, or `expect` is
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
        >>> turned = Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))])
        >>> str(sr.repair_graph(turned, expect=(sr.ANY_RUN, "T", "K"))[0])
        'edge w -> node 0[1]: swapaxes(0, 1)'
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
        prove_view=prove_view,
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
    prove_view: bool = True,
) -> tuple[GraphRepair, ...]:
    """Run `repair_graph` verifying steps through `dialect` when provided."""
    if not isinstance(chain, Chain):
        raise TypeError(f"repair_graph asks for a Chain, not {type(chain).__name__}")
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if isinstance(max_edits, bool) or type(max_edits) is not int or not (1 <= max_edits <= MAX_EDITS):
        raise ValueError(f"max_edits must be an int between 1 and {MAX_EDITS}, not {max_edits!r}")
    if (
        isinstance(max_candidates, bool)
        or type(max_candidates) is not int
        or not (1 <= max_candidates <= MAX_CANDIDATES)
    ):
        raise ValueError(f"max_candidates must be an int between 1 and {MAX_CANDIDATES}, not {max_candidates!r}")

    wanted = None if expect is None else as_shape(expect)
    search = _Search(chain, wanted, facts, dialect, allow_guarded, prove_view)
    if search.run(()).standing is _Standing.PROVEN:
        return (_build_repair((), chain, _forward_pass(chain, facts, dialect)[0], TRUE),)
    found = search.repairs(max_edits, allow_insert)
    return tuple(itertools.islice(search.ranked(found), max_candidates))


class _Search:
    """One call of `repair_graph`: the chain, what is asked of it, and every answer had so far.

    A draft is the user's chain with some edits made. It has the steps the
    user's chain has, so an index means the same step in all of them: an
    adapter adds no step, and the step it feeds reads a `_Fed` instead. So a
    draft is told by the few steps that differ, and its run by the few shapes
    that do. A search meets many more drafts than it lists, and what it keeps
    for one that it does not list does not grow with the chain.

    What follows an edit depends on the shapes that later steps read, and on
    nothing else of the draft. So that answer is kept by those shapes (`run`,
    `paths`), and every draft that gives them shares it.
    """

    def __init__(
        self,
        chain: Chain,
        wanted: Shape | None,
        facts: Facts | None,
        dialect: Any | None,
        allow_guarded: bool,
        prove_view: bool = True,
    ) -> None:
        self.chain = chain
        self.wanted = wanted
        self.minted = _minted(chain)
        self.facts = facts
        self.dialect = dialect
        self.allow_guarded = allow_guarded
        self.prove_view = prove_view
        prefix = "\0"
        while any(name.startswith(prefix) for name in chain.inputs):
            prefix += "\0"
        self._prefix = prefix
        # An input past the gate's limits is refused by the steps of an adapter as it is by the step that reads it.
        self._refused = {name for name, shape in chain.inputs.items() if not is_shape(shape)}
        self.same = _one_spelling(facts)
        self.known = _Known(Facts() if facts is None else facts)
        self._nodes: dict[str, _Node] = {}
        self._calls: dict[str, int] = {}
        self._answers: dict[tuple[int, tuple[Shape | None, ...]], Outcome[Shape] | None] = {}
        self._edges: dict[tuple[Any, ...], list[tuple[ArgLoc, Ref, ShapeDemand, ShapeDemand]]] = {}
        self._solutions: dict[tuple[Any, ...], list[Step]] = {}
        self._targets: dict[tuple[ShapeDemand, Shape, int], list[tuple[Shape, int]]] = {}
        self._held: dict[tuple[Any, ...], _Source] = {}
        self._adapters: dict[tuple[_Source, Shape, Shape], tuple[Adapter, ...]] = {}
        self._adaptable: dict[tuple[Shape, Shape], bool] = {}
        self._reshape_mixed: dict[tuple[Shape, Shape], bool] = {}
        self._followed: dict[tuple[Any, ...], _Run] = {}
        self._paths: dict[tuple[Any, ...], tuple[tuple[Condition, ShapeList], ...]] = {}
        self._whole_paths: dict[tuple[Any, ...], tuple[tuple[Condition, ShapeList], ...]] = {}
        self._unwalked: set[Draft] = set()
        self._changes: dict[_Node, tuple[_Change, ...]] = {}
        self._parts: dict[_Node, tuple[Draft | None, ...]] = {}
        self._unfed: dict[_Node, _Node] = {}
        self._sub_shapes: dict[tuple[Shape, tuple[tuple[str, int], ...]], Shape | None] = {}
        self._walks = [0, 0]
        self._room = _MAX_WALKED
        self._gives_one: dict[_Node, bool] = {}
        self._implies_budget: list[int] = [_MAX_IMPLIES_CASES]
        self.user = tuple(self.node(index, step) for index, step in enumerate(chain.steps))
        self.inputs = _input_map(chain.inputs)
        count = len(self.user)
        readers: list[list[int]] = [[] for _ in self.user]
        for node in self.user:
            for to in {ref.to for _, ref in node.reads if isinstance(ref.to, int)}:
                readers[to].append(node.index)
        self.readers = tuple(map(tuple, readers))
        # What the last step gives is read once more, by `expect`.
        self.last_reader = (*(max(some, default=-1) for some in readers[:-1]), count)
        # The shape of each step of the user's chain, also after the first that fails where it reads none of those.
        self.base: list[Shape | None] = []
        for node in self.user:
            self.base.append(self.shape(node, {}))
        self.broken = frozenset(index for index, shape in enumerate(self.base) if shape is None)
        self.wide = tuple(index for index, shape in enumerate(self.base) if shape and not is_shape(shape))
        self.user_run = self.follow(0, ())
        # Where a demand leaves the rank open, a step is asked about operands of these ranks first.
        self.ranks = tuple(dict.fromkeys(map(len, self.proven((), self.user_run).values())))
        # A run in `expect` may have one axis more than any shape of the chain has.
        most = 1 + max(self.ranks, default=0)
        self.asked_for = TOP_DEMAND if wanted is None else demand_from_shape(wanted, facts, most_axes=most)

    # --- Drafts and their edits ---

    def node(self, index: int, step: Step) -> _Node:
        """The one node of `step` at `index`."""
        text = f"{index} {_call_text(step)}"
        if text not in self._nodes:
            places = itertools.count()
            call = _call_text(_with_refs(step, lambda _: Ref(next(places))))
            self._nodes[text] = _Node(
                index, step, len(self._nodes), self._calls.setdefault(call, len(self._calls)),
                tuple(_operand_refs(step)),
            )
        return self._nodes[text]

    def unfed(self, node: _Node) -> _Node:
        """`node` without the adapters that feed it: it reads operands of the user's chain only."""
        if node not in self._unfed:
            if any(isinstance(ref, _Fed) for _, ref in node.reads):
                self._unfed[node] = self.node(
                    node.index, _with_refs(node.step, lambda ref: ref.source if isinstance(ref, _Fed) else ref)
                )
            else:
                self._unfed[node] = node
        return self._unfed[node]

    def steps(self, draft: Draft) -> list[_Node]:
        """Every step of `draft`, those of the user's chain among them."""
        nodes = list(self.user)
        for node in draft:
            nodes[node.index] = node
        return nodes

    def changes(self, draft: Draft) -> tuple[_Change, ...]:
        """The edits that make `draft` of the user's chain, by step, the edit of a step before what feeds it."""
        return tuple(change for node in draft for change in self.changes_of(node))

    def changes_of(self, node: _Node) -> tuple[_Change, ...]:
        """The edits that make `node` of the user's step."""
        if node not in self._changes:
            index, plain = node.index, self.unfed(node)
            out = [] if plain is self.user[index] else [_Change(index, plain.step)]
            out += [_Change(index, loc=loc, fed=ref) for loc, ref in node.reads if isinstance(ref, _Fed)]
            self._changes[node] = tuple(out)
        return self._changes[node]

    def made(self, index: int, changes: Sequence[_Change]) -> Draft | None:
        """The step at `index` with `changes` made, or None where one needs another that is not among them."""
        step = next((change.after for change in changes if change.after is not None), self.chain.steps[index])
        for change in changes:
            if change.fed is None:
                continue
            source = change.fed.source
            places = [loc for loc, ref in _operand_refs(step) if ref == source]
            if not places:
                return None
            # Where the edit that exchanged the operands is not among `changes`, the operand is in its old place.
            place = change.loc if change.loc in places else places[0]
            step = _replace_operand(step, place, change.fed)
        node = self.node(index, step)
        return () if node is self.user[index] else (node,)

    def parts(self, node: _Node) -> tuple[Draft | None, ...]:
        """What `made` gives for each part of the edits of `node`: none of them first, all of them last."""
        if node not in self._parts:
            choices: list[list[_Change | None]] = []
            for change in self.changes_of(node):
                steps = [] if change.after is None else _partial_steps(self.chain.steps[node.index], change.after)
                choices.append([None, *(_Change(node.index, step) for step in steps), change])
            self._parts[node] = tuple(
                self.made(node.index, [change for change in some if change is not None])
                for some in itertools.product(*choices)
            )
        return self._parts[node]

    def fewer(self, draft: Draft) -> Iterator[Draft]:
        """The drafts with a part of the edits of `draft`: fewer of them, or of the arguments that one changes."""
        for some in list(itertools.product(*map(self.parts, draft)))[:-1]:
            if None not in some:
                yield tuple(itertools.chain.from_iterable(cast(tuple[Draft, ...], some)))

    # --- Forward ---

    def adaptable(self, source: Shape | None, target: Shape) -> bool:
        """Whether views of `source` give `target`: another shape with as many elements."""
        if source is None or run_at(source) is not None:
            return False
        key = (source, target)
        if key not in self._adaptable:
            before, after = (prod(cast(tuple[Dim, ...], shape)) for shape in key)
            self._adaptable[key] = equal(before, after, self.facts) and not _matches(source, target, self.facts)
        return self._adaptable[key]

    def reshape_mixes_axes(self, source: Shape, target: Shape) -> bool:
        """Whether reshaping `source` to `target` mixes axes, memoized per search."""
        key = (source, target)
        if key not in self._reshape_mixed:
            self._reshape_mixed[key] = _reshape_mixes_axes(source, target, self.facts)
        return self._reshape_mixed[key]

    def adapters(
        self, fed: _Fed, values: Mapping[str | int, Shape], edits: Sequence[Edit]
    ) -> tuple[Adapter, ...]:
        """The adapters that give what `fed` stands for. Dear to find, so asked only of a repair to be listed.

        `edits` are those made before the step that `fed` feeds: they settle
        the layout an adapter of an earlier step's result reads.
        """
        source = values[fed.source.to]
        held = self.held(fed.source.to, source, edits)
        key = (held, source, fed.target)
        if key not in self._adapters:
            layout = held if isinstance(held, Layout) else None
            other = held if isinstance(held, (_Scalar, _Unlaid)) else None
            made = _synthesize_adapter_bound(
                self.dialect, source, fed.target, facts=self.facts, layout=layout, held=other,
                max_candidates=_MAX_ADAPTERS[0], prove_view=self.prove_view,
            )
            self._adapters[key] = tuple(adapter for adapter in made if adapter.steps)
        return self._adapters[key]

    def held(self, to: str | int, shape: Shape, edits: Sequence[Edit]) -> _Source:
        """What NumPy gives for an input, or for a step of the user's chain with `edits`. None stands for C order."""
        if isinstance(to, str):
            return self.chain.layouts.get(to)
        if not self.prove_view or (self.dialect is not None and self.dialect.name != "numpy"):
            return None
        before = [edit for edit in edits if (edit.step if isinstance(edit, StepEdit) else edit.consumer) <= to]
        key = (to, shape, *(
            self.node(edit.step, edit.after).number if isinstance(edit, StepEdit)
            else (edit.consumer, edit.arg_index, edit.adapter.steps)
            for edit in before
        ))
        if key not in self._held:
            start = _chain(dict(self.chain.inputs), self.chain.steps[:to + 1], dict(self.chain.layouts))
            made = _with_edits(start, before)
            held = _given_by(made, _places(to + 1, before)[to], self.facts, _step_lookup(self.dialect))
            if isinstance(held, Layout) and (held.shape == shape or _shapes_equal(held.shape, shape, self.facts)):
                # In the names the adapter is made for. Where the first element lies says nothing of a view.
                held = Layout._from_parts(cast(Sizes, shape), held.strides)
                held = None if held == _c_order_unchecked(held.shape) else held
            elif not isinstance(held, _Scalar):
                # A result with no axes may be a scalar where the walk does not settle it.
                reason = held.reason if isinstance(held, _Unlaid) else "the layout of the operand is not known"
                held = _Unlaid(reason, shape) if shape else _Scalar(maybe=True)
            self._held[key] = held
        return self._held[key]

    def operand(self, ref: Ref, changed: Changed) -> Shape | None:
        """The shape of an input or an earlier step, None where it is not proven."""
        if isinstance(ref.to, str):
            return self.inputs[ref.to]
        return changed[ref.to] if ref.to in changed else self.base[ref.to]

    def shape(self, node: _Node, changed: Changed) -> Shape | None:
        """The shape of a step over those of a draft, or None where the rules prove none."""
        outcome = self.outcome(node, changed)
        return outcome.value if isinstance(outcome, Known) else None

    def outcome(self, node: _Node, changed: Changed) -> Outcome[Shape] | None:
        """What the rule says of a step over the shapes of a draft, None where one is not proven or the rule raises."""
        shapes = []
        for _, ref in node.reads:
            if isinstance(ref, _Fed):
                shape = ref.target if self.adaptable(self.operand(ref.source, changed), ref.target) else None
            else:
                shape = self.operand(ref, changed)
            if shape is None:
                return None
            shapes.append(shape)
        key = (node.call, tuple(shapes))
        if key not in self._answers:
            values = {ref.to: shape for (_, ref), shape in zip(node.reads, shapes, strict=True)}
            try:
                self._answers[key] = _ask_step(node.step, values, self.facts, self.dialect)
            except (TypeError, ValueError):
                self._answers[key] = None
        return self._answers[key]

    def run(self, draft: Draft, known: _Run | None = None) -> _Run:
        """How `draft` runs, as if each shape that may be adapted has an adapter.

        With `known`, the run of a draft that arrives at the first step of
        `draft`, the edits which that one has before this step are made too.
        """
        run = self.user_run if known is None else known
        for node in draft:
            index = node.index
            if run.fail < index:
                break
            changed = {step: shape for step, shape in run.changed.items() if step < index}
            outcome = self.outcome(node, changed)
            if not isinstance(outcome, Known):
                return _Run(changed, index, self.unproven(outcome))
            if outcome.value != self.base[index]:
                changed[index] = outcome.value
            live = tuple(item for item in changed.items() if self.last_reader[item[0]] > index)
            rest = _recent(self._followed, self.follow, index + 1, live)
            run = rest if len(live) == len(changed) else _Run({**changed, **rest.changed}, rest.fail, rest.standing)
        return run

    def follow(self, start: int, given: tuple[tuple[int, Shape], ...]) -> _Run:
        """How the user's chain goes on from the step at `start`, with the shapes `given` of steps before it.

        Only the steps that read another shape than in the user's chain are
        asked again, and those that the rules do not prove there.
        """
        changed = dict(given)
        # Any other step gives what it gives in the user's chain.
        due = {*self.broken, *(reader for step in changed for reader in self.readers[step])}
        for index in range(start, len(self.user)):
            if index not in due:
                continue
            outcome = self.outcome(self.user[index], changed)
            if not isinstance(outcome, Known):
                return _Run(changed, index, self.unproven(outcome))
            if outcome.value != self.base[index]:
                changed[index] = outcome.value
                due.update(self.readers[index])
        last = len(self.user) - 1
        return _Run(changed, last + 1, self.result(cast(Shape, changed.get(last, self.base[last]))))

    def proven(self, draft: Draft, run: _Run) -> Values:
        """The shapes `run` proves, and what the adapters of `draft` give."""
        return self.values(draft, run.changed, run.fail)

    def beyond(self, draft: Draft, run: _Run) -> Values:
        """`proven`, and the shapes of later steps that read nothing of a step the rules do not prove."""
        changed: dict[int, Shape | None] = {**run.changed, run.fail: None}
        nodes = self.steps(draft)
        for index in range(run.fail + 1, len(nodes)):
            changed[index] = self.shape(nodes[index], changed)
        return self.values(draft, changed, len(nodes))

    def shapes(self, changed: Mapping[int, Shape], end: int) -> ShapeList:
        """The shape of each step before `end`, where all are proven."""
        return tuple(cast(Shape, changed.get(index, self.base[index])) for index in range(end))

    def values(self, draft: Draft, changed: Changed, end: int) -> Values:
        """The shapes there are of the inputs, of the steps before `end` and of what the adapters of `draft` give."""
        values = dict(self.inputs)
        for index, shape in enumerate(self.base[:end]):
            shape = changed.get(index, shape)
            if shape is not None:
                values[index] = shape
        for ref in (ref for node in draft for _, ref in node.reads if isinstance(ref, _Fed)):
            if self.adaptable(values.get(ref.source.to), ref.target):
                values[ref.to] = ref.target
        return values

    def unproven(self, outcome: Outcome[Shape] | None) -> _Standing:
        """How far a step stands that is not `Known`."""
        # The cases are written when they are first read, which can cost more than the rule itself.
        split = self.allow_guarded and isinstance(outcome, Unknown) and outcome.cases is not None
        return _Standing.CASES if split else _Standing.REFUSED

    def result(self, shape: Shape) -> _Standing:
        """How well the shape of the last step fits what is asked for."""
        if self.wanted is None or _matches(shape, self.wanted, self.facts):
            return _Standing.PROVEN
        if not self.allow_guarded:
            return _Standing.REFUSED
        return _Standing.CASES if _may_match(shape, self.wanted, self.facts) else _Standing.REFUSED

    # --- Backward ---

    def demands(
        self, draft: Sequence[_Node], values: Mapping[str | int, Shape], reach: Sequence[frozenset[int]],
        blame: int | None,
    ) -> tuple[list[ShapeDemand], dict[tuple[int, ArgLoc], ShapeDemand]]:
        """What the steps after each step ask of its result, and what each step asks of each operand.

        With `blame` the demands are for a repair of that step, which may change
        more than one operand of a later one.
        """
        demands: list[ShapeDemand] = [TOP_DEMAND] * len(draft)
        demands[-1] = self.asked_for
        edges: dict[tuple[int, ArgLoc], ShapeDemand] = {}
        for index in range(len(draft) - 1, -1, -1):
            changed = blame is not None and index != blame and _reads_twice(draft[index], reach[blame])
            for loc, ref, demand, alone in self.asked(draft[index], demands[index], values, changed):
                edges[index, loc] = alone
                if isinstance(ref, _Fed):
                    # The adapter gives what is asked for, from any shape with as many elements.
                    demand = numel_demand(prod(cast(tuple[Dim, ...], ref.target)), facts=self.facts)
                    ref = ref.source
                if isinstance(ref.to, int):
                    demands[ref.to] = meet_demand(demands[ref.to], demand, self.facts)
        return demands, edges

    def asked(
        self, node: _Node, demand: ShapeDemand, values: Mapping[str | int, Shape], changed: bool
    ) -> list[tuple[ArgLoc, Ref, ShapeDemand, ShapeDemand]]:
        """`backward_demands` of one step: for each operand the demand on what gives it, and that on its edge alone."""
        key = (node.number, demand, tuple(values.get(ref.to) for _, ref in node.reads), changed)
        if key not in self._edges:
            ask = functools.partial(
                backward_demands, node.step, demand, values, facts=self.facts, self_interfering=changed,
                ranks=self.ranks,
            )
            try:
                with _allow_wide_shapes(_computed(node.step, values)):
                    edges = ask()
                    # A producer read twice: an adapter on one of its edges leaves the other operand as it is.
                    twice = len({ref.to for _, ref, _ in edges}) < len(edges)
                    alone = {loc: on_edge for loc, _, on_edge in (ask(one_edge=True) if twice else edges)}
                self._edges[key] = [(loc, ref, on_result, alone[loc]) for loc, ref, on_result in edges]
            except (TypeError, ValueError):
                # A malformed argument, such as `axes="bad"`: the step says nothing of its operands.
                self._edges[key] = []
        return self._edges[key]

    # --- The search ---

    def repairs(self, max_edits: int, allow_insert: bool) -> list[_Found]:
        """Every draft found that runs, of up to `max_edits` edits.

        The drafts are expanded in the order of their edits' number. One the
        rules prove is a repair and is not expanded. The others are, whether
        they run under a guard or not, so the search with `allow_guarded` is
        the search without it, and more is told of what it meets.
        """
        proven: dict[Draft, None] = {}
        min_proven = max_edits + 1
        # The drafts not proven, each with how far its edits are a guess.
        others: dict[Draft, int] = {(): 0}
        # Those of them where no edit moves the first failure earlier than its parent's.
        steady: set[Draft] = {()}
        # The drafts to expand by `(edits, late, back)`, the least first, each in the order they were found. `late` is 1
        # where an edit gives what later steps do not take yet, and `back` where the draft is not `steady`.
        queues: dict[tuple[int, int, bool], deque[Draft]] = {(0, 0, False): deque([()])}
        expanded = 0
        while queues and expanded < _MAX_STATES:
            count, late, back = first = min(queues)
            draft = queues[first].popleft()
            if not queues[first]:
                del queues[first]
            if back and min_proven <= count:
                continue
            expanded += 1
            parent_fail = self.run(draft).fail
            for place, guess, child, child_run in self.children(draft, max_edits - count, allow_insert, bool(proven)):
                guess = max(others[draft], guess)
                if child in proven:
                    continue
                if child_run.standing is _Standing.PROVEN:
                    proven[child] = None
                    if count + 1 < min_proven:
                        min_proven = count + 1
                    continue
                child_back = back or child_run.fail < parent_fail
                if not child_back:
                    steady.add(child)
                if child in others:
                    others[child] = min(others[child], guess)
                    continue
                others[child] = guess
                if count + 1 < max_edits:
                    queues.setdefault((count + 1, max(late, place), child_back), deque()).append(child)

        found: dict[Draft, _Found] = {}
        for draft in proven:
            # Where fewer of the edits are a repair already, that is the one to list.
            smaller = [less for less in self.fewer(draft) if self.run(less).standing is _Standing.PROVEN]
            for least in [less for less in smaller if not any(sub in smaller for sub in self.fewer(less))] or [draft]:
                if least not in found:
                    shapes = self.shapes(self.run(least).changed, len(self.user))
                    found[least] = _Found(least, _Proof.RULES, TRUE, shapes, self.inputs)
        listed = list(found.values())
        if self.allow_guarded:
            # An order of axes that no step asks for fits where enough sizes are equal, and a path costs much to follow.
            # So only the likeliest are followed, each as the one edit, and none where a repair is proven.
            alone = [draft for draft, guess in others.items() if guess and len(self.changes(draft)) == 1]
            guesses = () if proven else sorted(alone, key=others.__getitem__)[:_MAX_GUESSES]
            waiting = [
                *(draft for draft, guess in others.items() if not guess and (not proven or draft in steady)),
                *guesses,
            ]
            told: set[Draft] = set()
            for draft in waiting:
                paths = self.guarded(draft)
                if paths is None:
                    continue
                listed += paths
                # The search makes some edits of two arguments and never the one of them that does as well.
                for less in self.fewer(draft):
                    if less not in others and less not in told and self.paths(less):
                        told.add(less)
                        waiting.append(less)
        return listed

    def children(
        self, draft: Draft, left: int, allow_insert: bool, mended: bool = False
    ) -> Iterator[tuple[int, int, Draft, _Run]]:
        """The drafts one edit on from `draft`, with 1 where the edit is `late`, how far it is a guess, and its run.

        `left` edits may still be made. A repair edits the first step that is
        not proven or one before it: none after it makes it run. The last edit
        must leave a chain that runs, or that may run under a guard where
        those are asked for.

        Sketches give the last edit. The demands give those that need another
        one after them, and the edits of a step of which no sketch is proven.
        A walk costs more than a demand, so once the chain is `mended` by some
        draft, those with an edit already get no sketches.
        """
        run = self.run(draft)
        values = self.beyond(draft, run)
        nodes = self.steps(draft)
        reach = _forward_reachability(nodes)
        shared = self.demands(nodes, values, reach, None)
        runs = [_Standing.PROVEN, _Standing.CASES] if self.allow_guarded else [_Standing.PROVEN]
        deep = 1 if draft else 0
        suspects = frozenset() if draft and mended else self.suspects(nodes, run.fail, reach)

        for index in range(min(run.fail, len(nodes) - 1) + 1):
            node = nodes[index]
            on_steps, on_edges = (
                self.demands(nodes, values, reach, index) if _interferes(nodes, index, reach) else shared
            )
            demand = on_steps[index]
            if self.unfed(node) is self.user[index]:
                proven = 0
                most: int | None = None
                tried = self.sketched(nodes, index, reach[index], values, demand) if index in suspects else []
                for cost, step in tried:
                    if proven >= _MAX_LOCAL_SOLUTIONS[deep] or (most is not None and cost > most):
                        break
                    edits = [(0, 0, edited)] if (edited := self.node(index, step)) is not node else []
                    for child in self.followed(draft, run, edits, runs if left == 1 else runs[:1]):
                        if child[-1].standing is _Standing.PROVEN:
                            proven += 1
                            most = cost + _sketch.SLACK if cost and most is None else most
                        yield child
                if left > 1 or self.allow_guarded or not proven:
                    # Under a guard more edits run, and more may with another one. Those proven are the sketches'.
                    solved = self.step_edits(node, demand, values, left, _MAX_LOCAL_SOLUTIONS[deep])
                    kept = list(_Standing) if left > 1 else runs
                    yield from self.followed(
                        draft, run, solved, [one for one in kept if not proven or one is not _Standing.PROVEN]
                    )
            if allow_insert:
                fed = self.edge_edits(node, demand, on_edges, values, left, _MAX_TARGETS_PER_EDGE[deep])
                yield from self.followed(draft, run, fed, _Standing if left > 1 else runs)

    def suspects(self, nodes: Sequence[_Node], fail: int, reach: Sequence[frozenset[int]]) -> frozenset[int]:
        """The steps to sketch in a draft that fails at the step `fail`: those that may give that step other shapes.

        A step that asks for one shape, as `reshape` does, gives it whatever it
        reads, so no edit before it changes what comes after. The steps nearest
        to the failure come first, as long as there is room to walk on from them.
        """
        found: set[int] = set()
        due = {min(fail, len(nodes) - 1)}
        while due:
            due.remove(index := max(due))
            self._room -= len(reach[index])
            if self._room < 0:
                break
            found.add(index)
            node = nodes[index]
            if node not in self._gives_one:
                asked = _asked_shape(node.step)
                self._gives_one[node] = asked is not None and all(isinstance(size, (int, PolyForm)) for size in asked)
            if index == fail or not self._gives_one[node]:
                due.update(ref.to for _, ref in node.reads if isinstance(ref.to, int))
        return frozenset(found)

    def followed(
        self, draft: Draft, run: _Run, edits: Iterable[tuple[int, int, _Node]], kept: Iterable[_Standing]
    ) -> Iterator[tuple[int, int, Draft, _Run]]:
        """What `children` gives for `edits` of one step of `draft`, which runs as `run`: those of a standing `kept`."""
        kept = frozenset(kept)
        for late, guess, edited in edits:
            before = tuple(node for node in draft if node.index < edited.index)
            made = (edited, *(node for node in draft if node.index > edited.index))
            child_run = self.run(made, run)
            if child_run.standing in kept:
                yield late, guess, (*before, *made), child_run

    def sketched(
        self, nodes: Sequence[_Node], index: int, reach: frozenset[int], values: Values, demand: ShapeDemand
    ) -> list[tuple[int, Step]]:
        """The step at `index` with its finite arguments changed, then with its holes filled, each the nearest first.

        Those filled come with how many entries they change
        (`_sketch.changed_entries`), the others with 0: all of them are tried.
        The holes are filled so that the steps in `reach`, which read what the
        step gives, run. Where another step keeps the chain from running, no
        edit of this one alone mends it, and there are none.
        """
        node = nodes[index]
        if (
            demand.is_bot()
            or any(ref.to not in values for _, ref in node.reads)
            or any(at not in reach and at not in values for at in range(index + 1, len(nodes)))
        ):
            return []
        later = [nodes[at] for at in sorted(reach) if at != index]
        shape = _first_operand_shape(node.step, values)
        found = [(0, step) for step in _sketch.listed(node.step, values)]
        filled: list[tuple[int, Step]] = []
        fits = functools.partial(demand_accepts, demand, facts=self.facts)
        for sketch in _sketch.sketches(node.step, shape, self.ranks, fits, self.facts):
            # An argument beside the holes that the rule cannot read, or a formula past the limits of one.
            with contextlib.suppress(TypeError, ValueError):
                filled += _sketch.solved(sketch, self.walked(sketch, index, later, values), self.generic.facts)
        return found + sorted(filled, key=operator.itemgetter(0))

    def walked(
        self, sketch: _sketch.Sketch, index: int, later: Sequence[_Node], values: Values
    ) -> Iterator[Condition]:
        """The conditions under which the chain runs on through `later` with `sketch` at `index`."""
        nodes = (_Node(index, sketch.step, -1, -1, tuple(_operand_refs(sketch.step))), *later)
        known = self.generic
        if sketch.least:
            facts = known.facts
            for hole in sketch.holes:
                facts = facts.at_least(atom(hole), sketch.least)
            known = _Known(facts)
        wanted = self.wanted if nodes[-1].index == len(self.user) - 1 else None
        if wanted is not None and _open_run(wanted) is not None:
            wanted = None
        chain = self.chain_of(nodes, lambda ref: values[ref.to])
        with _allow_wide_shapes(map(id, chain.inputs.values())):
            trails = _step_paths(
                self.dialect, chain, facts=known.facts, expect=wanted, known=known, unknown=self.minted
            )
        yield from (trail.when for trail in trails)

    @functools.cached_property
    def sizes(self) -> frozenset[Any]:
        """The sizes that the inputs, the arguments of the steps and `expect` are written with."""
        written = (*self.chain.inputs.values(), self.wanted, *((*s.args, *s.kwargs.values()) for s in self.chain.steps))
        return frozenset(size for size in _sketch.flat(written) if isinstance(size, PolyForm))

    @functools.cached_property
    def generic(self) -> _Known:
        """The facts and each name at 2 or more, where they allow it."""
        generic = self.known.facts
        for name in sorted({name for size in self.sizes for name in names(size)}):
            with contextlib.suppress(Contradiction):
                generic = generic.at_least(name, 2)
        return _Known(generic)

    def step_edits(
        self, node: _Node, demand: ShapeDemand, values: Mapping[str | int, Shape], left: int, limit: int
    ) -> Iterator[tuple[int, int, _Node]]:
        """`node` with its arguments changed, up to `limit` for each demand, none where the draft changes them already.

        `demand` holds for the steps after this one as they are. Where an edit
        is left for one of them, this step may also give what they do not take
        yet: such an edit is `late`.
        """
        if self.unfed(node) is not self.user[node.index]:
            return
        for late, wanted in enumerate((demand, TOP_DEMAND)[:left]):
            for step in self.solutions(node, wanted, values, limit):
                edited = self.node(node.index, step)
                if edited is not node:
                    yield late, 0, edited

    def edge_edits(
        self, node: _Node, asked: ShapeDemand, on_edges: Mapping[tuple[int, ArgLoc], ShapeDemand],
        values: Mapping[str | int, Shape], left: int, limit: int,
    ) -> Iterator[tuple[int, int, _Node]]:
        """`node` with an adapter on one operand, for what is `asked` of its result and the demands `on_edges`."""
        # What the step asks of an operand by itself, whatever is asked of its result.
        own = {loc: alone for loc, _, _, alone in self.asked(node, TOP_DEMAND, values, False)} if left > 1 else {}
        for loc, ref in node.reads:
            source = values.get(ref.to)
            if isinstance(ref, _Fed) or source is None or run_at(source) is not None or ref.to in self._refused:
                continue
            exact = on_edges.get((node.index, loc), TOP_DEMAND)
            for late, (out_d, demand) in enumerate(((asked, exact), (TOP_DEMAND, own.get(loc, TOP_DEMAND)))[:left]):
                hint = _broadcast_target_hint(node.step, loc, out_d, values, facts=self.facts)
                for target, guess in self.targets(demand if hint is None else hint, source, limit):
                    fed = _Fed(f"{self._prefix}f:{ref.to!r} as {target!r}", ref, target)
                    yield late, guess, self.node(node.index, _replace_operand(node.step, loc, fed))

    def solutions(
        self, node: _Node, demand: ShapeDemand, values: Mapping[str | int, Shape], limit: int
    ) -> list[Step]:
        """The edits of a step to try for `demand`, none where its arguments cannot be read."""
        if demand.is_bot():
            return []
        key = (node.number, demand, tuple(values.get(ref.to) for _, ref in node.reads), limit)
        if key not in self._solutions:
            try:
                self._solutions[key] = solve_step_edits(
                    node.step, demand, values, facts=self.facts, max_solutions=limit
                )
            except (TypeError, ValueError):
                self._solutions[key] = []
        return self._solutions[key]

    def targets(self, demand: ShapeDemand, source: Shape, limit: int) -> list[tuple[Shape, int]]:
        """The shapes to adapt `source` to, the likeliest first, each with how far it is a guess.

        Those `demand` writes out are none, with 0, and neither are two axes
        exchanged where it asks for the size of some axis. The other orders of
        the axes count from 1 on. So do the axes with one of size 1 more or
        less, which are tried where `demand` writes out no shape at all.
        """
        key = (demand, source, limit)
        if key not in self._targets:
            # Some shapes only may be as large as the source, so more are written out than are kept.
            written = instantiate_targets(demand, source, facts=self.facts, limit=4 * limit)
            found = dict.fromkeys([shape for shape in written if self.adaptable(source, shape)][:limit], 0)
            guesses = rearranged_targets(demand, source, facts=self.facts, limit=limit)
            if not written:
                guesses += resized_targets(demand, source, facts=self.facts)
            told = any(option.slots for option in (demand, *demand.options))
            for place, shape in enumerate(guesses, 1):
                if self.adaptable(source, shape):
                    found.setdefault(shape, 0 if told and _exchanged(source, shape) else place)
            self._targets[key] = list(found.items())
        return self._targets[key]

    # --- Conditional repairs ---

    def guarded(self, draft: Draft) -> list[_Found] | None:
        """The paths by which a draft the rules do not prove runs, less those by which fewer of its edits do.

        None where it has no path, or fewer of its edits are proven to do.
        """
        smaller = [less for less in self.fewer(draft) if less]
        if any(self.run(less).standing is _Standing.PROVEN for less in smaller):
            return None
        paths = self.paths(draft)
        if not paths:
            return None
        as_written = self.paths(())
        # A part that runs just as the chain given does, such as `axis=1` for `axis=-1`, is no edit at all.
        real = [gives for less in smaller if (gives := self.paths(less)) != as_written]
        fewer = dict.fromkeys(when for gives in real for when, _ in gives)
        out: list[_Found] = []
        for when, shapes in paths:
            # Where no shape is asked for, an edit that gives another result than the chain as written is news.
            plain = [] if not draft else [
                guard for guard, gives in as_written if self.wanted is not None or gives[-1] == shapes[-1]
            ]
            if when in fewer or when in plain:
                continue
            verdict = when.under(self.facts)
            if verdict is False or _implies(when, (*fewer, *plain), self.known, budget=self._implies_budget):
                continue
            if verdict is True:
                # Paths exclude one another, so no other one is left.
                return [_Found(draft, _Proof.CASES, TRUE, shapes, self.inputs)]
            out.append(_Found(draft, _Proof.GUARD, when, shapes, self.inputs, len(out)))
        return out

    def paths(self, draft: Draft) -> tuple[tuple[Condition, ShapeList], ...]:
        """The paths of `sr.requires` through a draft, each with the shape of every step.

        The steps the rules prove add no condition, so the walk starts at the
        first one they do not. Drafts that are alike from there on share it.
        """
        run = self.run(draft)
        if run.standing is not _Standing.CASES or draft in self._unwalked:
            return ()
        changed = run.changed
        start = min(run.fail, len(self.user) - 1)
        if (
            any(index < start and not is_shape(shape) for index, shape in changed.items())
            or any(index < start and index not in changed for index in self.wide)
        ):
            # The walk takes a shape past the gate's limits from a step of its own, and not as an input.
            start = 0
        later = {node.index: node for node in draft if node.index >= start}
        read = set()
        for ref in (ref for node in later.values() for _, ref in node.reads):
            read.add(ref.to)
            if isinstance(ref, _Fed):
                proven = isinstance(ref.source.to, str) or ref.source.to < run.fail
                if not proven or not self.adaptable(self.operand(ref.source, changed), ref.target):
                    return ()
        before = tuple((index, shape) for index, shape in changed.items() if index < start)
        live = tuple(
            (index, shape) for index, shape in before
            if index in read or any(reader >= start and reader not in later for reader in self.readers[index])
        )
        key = (start, tuple(node.number for node in later.values()), live)
        if key not in self._paths:
            longer = len(self.changes(draft)) > 1
            if self._walks[longer] >= _MAX_WALKS[longer]:
                self._unwalked.add(draft)
                return ()
            self._walks[longer] += 1
            self._paths[key] = self.walk(
                self.chain_of(self.steps(draft)[start:], functools.partial(self.operand, changed=run.changed))
            )
        return _recent(self._whole_paths, self.whole, key, before)

    def chain_of(self, nodes: Sequence[_Node], shape: Callable[[Ref], Shape | None]) -> Chain:
        """`nodes`, steps of one draft in their order, as a chain of which the shapes of the others are inputs."""
        places = {node.index: at for at, node in enumerate(nodes)}

        def renamed(ref: Ref) -> Ref:
            """The operand in that chain."""
            if isinstance(ref.to, int) and ref.to in places:
                return Ref(places[ref.to])
            return Ref(ref.to if isinstance(ref.to, str) else f"{self._prefix}s:{ref.to}")

        inputs = {
            cast(str, renamed(ref).to): ref.target if isinstance(ref, _Fed) else cast(Shape, shape(ref))
            for node in nodes for _, ref in node.reads if ref.to not in places
        }
        return _chain(inputs, tuple(_with_refs(node.step, renamed) for node in nodes), {})

    def whole(
        self, key: tuple[Any, ...], given: tuple[tuple[int, Shape], ...]
    ) -> tuple[tuple[Condition, ShapeList], ...]:
        """The paths kept by `key`, with the shapes of the steps before them, less those that no sizes take.

        `given` are the shapes before them that the user's chain does not have.
        """
        found = []
        before = self.shapes(dict(given), key[0])
        input_shapes = tuple(self.chain.inputs.values())
        for when, shapes in self._paths[key]:
            pins = when.pins()
            proven = before
            if pins:
                pin_key = tuple(sorted(pins.items()))
                pinned = set(pins)
                put_in = [self._sub(shape, pins, pin_key, pinned) for shape in (*input_shapes, *before)]
                if None in put_in:
                    continue
                proven = tuple(cast("list[Shape]", put_in[len(input_shapes):]))
            known = self.known.where(when)
            if known is None or _has_negative_dim((*input_shapes, *proven, *shapes), known):
                continue
            found.append((when, (*proven, *shapes)))
        return tuple(found)

    def _sub(
        self, shape: Shape, pins: Mapping[str, int], pin_key: tuple[tuple[str, int], ...], pinned: set[str]
    ) -> Shape | None:
        """Substitute `pins` into `shape` once per `(shape, pin_key)`, returning None on negative sizes."""
        sub_key = (shape, pin_key)
        if sub_key not in self._sub_shapes:
            if pinned.isdisjoint(names(shape)):
                self._sub_shapes[sub_key] = shape
            else:
                try:
                    self._sub_shapes[sub_key] = substitute_shape(shape, pins)
                except ValueError:
                    self._sub_shapes[sub_key] = None
        return self._sub_shapes[sub_key]

    def walk(self, chain: Chain) -> tuple[tuple[Condition, ShapeList], ...]:
        """The paths through `chain` that give the shape asked for, none where a step cannot be asked."""
        # `chain` may start after the step of a mask, whose length its inputs then hold.
        ask = functools.partial(
            _step_paths, self.dialect, chain, facts=self.facts, known=self.known, unknown=self.minted
        )
        wanted = self.wanted
        # What an adapter gives is computed too, and is an input of `chain` that the user's chain does not have.
        fed = [id(shape) for name, shape in chain.inputs.items() if name not in self.chain.inputs]
        try:
            with _allow_wide_shapes(fed):
                if wanted is None or _open_run(wanted) is None:
                    trails = ask(expect=wanted)
                else:
                    # A run has one length on each path: ask again for each length there is.
                    ends = {trail.shapes[-1]: None for trail in ask()}
                    spread = dict.fromkeys(_spread(wanted, end) for end in ends)
                    trails = tuple(trail for goal in spread if goal is not None for trail in ask(expect=goal))
        except (TypeError, ValueError):
            return ()
        return tuple((trail.when, trail.shapes) for trail in trails if not _fresh_in(trail.when, self.minted))

    # --- What is told of them ---

    def ranked(self, found: Sequence[_Found]) -> Iterator[GraphRepair]:
        """The repairs in the order of their rank, one for each set of calls: the one nearest to what the user wrote.

        Adapters are dear to find, so a draft waits at the best rank any adapter could give it.
        """
        shapes = (*self.chain.inputs.values(), *(() if self.wanted is None else (self.wanted,)))
        input_names = {n for shape in self.chain.inputs.values() for n in (*names(shape), *run_names(shape))}
        most_ones = max(map(_ones, shapes), default=0)
        nearest: dict[tuple[Any, ...], tuple[tuple[int, int, int, int, int, int, str], _Found]] = {}
        for one in found:
            changes = self.changes(one.draft)
            key = (
                one.guard, one.shapes, tuple(self.call(change, one) for change in changes),
            )
            distance = _distance([
                (self.chain.steps[change.step], change.after) for change in changes if change.after is not None
            ])
            if key not in nearest or distance < nearest[key][0]:
                nearest[key] = distance, one
        user_values = self.beyond((), self.user_run)
        order = functools.partial(
            _repair_order,
            user=self.user,
            input_names=input_names,
            most_ones=most_ones,
            facts=self.facts,
            user_values=user_values,
            nearness=self.nearness,
            reshape_mixes_axes=self.reshape_mixes_axes,
        )
        serial = itertools.count()
        heap: list[tuple[RepairOrder, int, _Found | GraphRepair]] = [
            (order(one, self.changes(one.draft), ()), next(serial), one) for _, one in nearest.values()
        ]
        heapq.heapify(heap)
        listed: set[tuple[Any, ...]] = set()
        while heap:
            _, _, best = heapq.heappop(heap)
            if isinstance(best, GraphRepair):
                # Two sets of edits can make one chain, and the facts can make two spellings of a shape one.
                steps = [(step.rule, step.args, sorted(step.kwargs.items())) for step in best.chain.steps]
                calls = best.guard, *map(self.same, best.shapes.values()), _text(self.alike(steps))
                if calls not in listed:
                    listed.add(calls)
                    yield best
                continue
            for repair in self.built(best):
                heapq.heappush(heap, (order(best, self.changes(best.draft), repair.edits), next(serial), repair))

    def nearness(self, draft: Draft) -> Nearness:
        """How far the steps written anew in `draft` are from what the user wrote."""
        given_up = changed = lost = new = 0
        for change in self.changes(draft):
            if change.after is None:
                continue
            fields = _changed_fields(self.chain.steps[change.step], change.after)
            # Where no argument differs, the operands are exchanged.
            changed += not fields
            for _, old, value in fields:
                given_up += value is None and old is not None
                changed += _sketch.changed_entries(old, value)
                was, now = (
                    Counter(size for size in _sketch.flat(entries) if isinstance(size, PolyForm))
                    for entries in (old, value)
                )
                lost += len({name for size in was for name in names(size)}.difference(*map(names, now)))
                new += sum(count for size, count in (now - was).items() if size not in self.sizes or size in was)
        return given_up, changed, lost, new

    def alike(self, value: Any) -> Any:
        """An argument of a step with each size as `same` writes it, those in lists and tuples too."""
        if type(value) in (list, tuple):
            return type(value)(map(self.alike, value))
        return self.same((value,))[0] if type(value) is int or isinstance(value, PolyForm) else value

    def call(self, change: _Change, found: _Found) -> str:
        """The text of a changed call, the same for two ways to write one call over the operands of `found`."""
        if change.after is None:
            return f"{change.step} {change.loc!r} {change.fed!r}"
        try:
            known = found.guard.facts_part(self.facts)
        except Contradiction:
            known = self.facts or Facts()
        node = next(node for node in found.draft if node.index == change.step)
        call = _normal_call(node.step, found.values, known)
        if call is None:
            return f"{change.step} {node.number}"
        if node.step.rule in (Rule.RESHAPE, Rule.BROADCAST_TO):
            # The operand and the shape these give, which is part of the key, are all there is to the call.
            call = {"shape": call["shape"]}
        return f"{change.step} {_text(sorted(call.items()))}"

    def built(self, found: _Found) -> Iterator[GraphRepair]:
        """The repairs of one draft: one for each choice of its adapters."""
        changes = self.changes(found.draft)
        # The guard may give a size, such as `D == 1`. The adapters are made for the shapes as they are without it.
        values = self.proven(found.draft, self.run(found.draft))
        most = _MAX_ADAPTERS[0 if len(changes) == 1 else 1]
        for edits in self.chosen(changes, values, most, ()):
            if any(map(self.mends, _fewer_edits(edits))):
                continue
            chain = _with_edits(self.chain, edits)
            if found.proof is _Proof.RULES:
                shapes, fail = _forward_pass(chain, self.facts, self.dialect)
                if fail == len(chain.steps) and (self.wanted is None or _matches(shapes[-1], self.wanted, self.facts)):
                    marked = _mark_no_ops(edits, chain, shapes, len(self.chain.steps))
                    yield _build_repair(marked, chain, shapes, TRUE)
                continue
            try:
                shapes = self.all_shapes(edits, chain, found)
            except ValueError:
                continue
            marked = _mark_no_ops(edits, chain, shapes, len(self.chain.steps))
            yield _build_repair(marked, chain, shapes, found.guard)

    def chosen(
        self, changes: Sequence[_Change], values: Mapping[str | int, Shape], most: int, edits: tuple[Edit, ...]
    ) -> Iterator[tuple[Edit, ...]]:
        """The edits that make `changes`, one tuple for each choice of adapters, after the `edits` chosen already.

        `changes` are in the order of the steps, so what an adapter reads is
        settled by the edits chosen before it.
        """
        if len(edits) == len(changes):
            yield edits
            return
        change = changes[len(edits)]
        fed = change.fed
        options: list[Edit]
        if fed is None:
            options = [StepEdit(change.step, self.chain.steps[change.step], cast(Step, change.after))]
        else:
            options = [
                EdgeEdit(change.step, change.loc, fed.source, adapter)
                for adapter in self.adapters(fed, values, edits)[:most]
            ]
        for edit in options:
            yield from self.chosen(changes, values, most, (*edits, edit))

    def mends(self, edits: Sequence[Edit]) -> bool:
        """Whether the rules prove the user's chain with `edits`, when an adapter in them may read another shape.

        The search compares drafts by the shape an adapter gives. Without the
        edit before it, `squeeze(0)` gives another one, which may do as well.
        """
        fed = [edit for edit in edits if isinstance(edit, EdgeEdit)]
        steps = dict(enumerate(self.chain.steps))
        steps.update({edit.step: edit.after for edit in edits if isinstance(edit, StepEdit)})
        if not fed or any((edit.arg_index, edit.source_ref) not in _operand_refs(steps[edit.consumer]) for edit in fed):
            return False
        chain = _with_edits(self.chain, edits)
        shapes, fail = _forward_pass(chain, self.facts, self.dialect)
        return fail == len(chain.steps) and self.result(shapes[-1]) is _Standing.PROVEN

    def all_shapes(self, edits: Sequence[Edit], chain: Chain, found: _Found) -> ShapeList:
        """The shape of every step of `chain`, those of the adapters' steps among them."""
        places = _places(len(self.chain.steps), edits)
        pins = found.guard.pins()
        without = self.proven(found.draft, self.run(found.draft))
        values = _input_map(chain.inputs)
        values.update({at: without[index] for index, at in enumerate(places) if index in without})
        shapes = {at: found.shapes[index] for index, at in enumerate(places)}
        for index, step in enumerate(chain.steps):
            if index not in shapes:
                # An adapter's step is `Known` over the shape it was made for.
                values[index] = cast("Known[Shape]", _ask_step(step, values, self.facts, self.dialect)).value
                shapes[index] = substitute_shape(values[index], pins) if pins else values[index]
        return tuple(shapes[index] for index in range(len(chain.steps)))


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


def _computed(step: Step, values: Mapping[str | int, Shape]) -> list[int]:
    """The `id` of each shape `step` reads that an earlier step or an adapter gives, for `_allow_wide_shapes`.

    As in `requires`, the gate's limits hold what the caller gives, and not these.
    """
    return [
        id(values[ref.to]) for ref in _refs((step.args, *step.kwargs.values()))
        if ref.to in values and (isinstance(ref.to, int) or isinstance(ref, _Fed))
    ]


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
    with _allow_wide_shapes(_computed(step, values)):
        return _step_lookup(dialect)(step.rule)(*args, **kwargs)


def _recent(kept: dict[Any, _T], find: Callable[..., _T], *key: Any) -> _T:
    """What `find` gives for `key`, asked again only where it is not among the `_MAX_KEPT` answers read last."""
    if key in kept:
        answer = kept.pop(key)
    else:
        answer = find(*key)
        if len(kept) >= _MAX_KEPT:
            del kept[next(iter(kept))]
    kept[key] = answer
    return answer


def _forward_reachability(draft: Sequence[_Node]) -> tuple[frozenset[int], ...]:
    """Compute for each step `v` the set of steps reachable from `v` (including `v`), but through no adapter."""
    reach: list[frozenset[int]] = [frozenset((index,)) for index in range(len(draft))]
    for index in range(len(draft) - 1, -1, -1):
        for _, ref in draft[index].reads:
            if isinstance(ref.to, int):
                reach[ref.to] |= reach[index]
    return tuple(reach)


def _reads_twice(node: _Node, reachable: frozenset[int]) -> bool:
    """Whether a step reads two or more operands that a repair of one step may change, all of them in `reachable`."""
    return sum(ref.to in reachable for _, ref in node.reads) >= 2


def _interferes(draft: Sequence[_Node], blame: int, reach: Sequence[frozenset[int]]) -> bool:
    """Return True when the step `blame` reaches two or more operands of some later step."""
    return any(index != blame and _reads_twice(draft[index], reach[blame]) for index in reach[blame])


_MAX_CASES = 32
"""Maximum number of cases `_cases_of` splits a guard into when checking implication."""

_MAX_IMPLIES_CASES = 512
"""Maximum number of non-syntactic implication cases checked across one `repair_graph` call."""


def _cases_of(when: Condition, depth: int = 2, limit: int = _MAX_CASES) -> tuple[Condition, ...]:
    """Split `AnyOf` parts anywhere inside an `AllOf` into cases, up to `limit` cases.

    Drops contradictory branches immediately and stops splitting a case when
    expanding it would exceed `depth` levels of nested `AnyOf` or `limit` total
    cases, leaving that case partially split (which still implies `when`).
    """
    if not depth or limit < 1:
        return (when,)
    current: list[tuple[int, Condition]] = [(0, when)]
    while True:
        expanded = False
        for i, (level, item) in enumerate(current):
            if level >= depth:
                continue
            parts = _parts(item)
            at = next(
                (
                    j
                    for j, part in enumerate(parts)
                    if isinstance(part, AnyOf) and any(isinstance(b, (AllOf, AnyOf)) for b in part.parts)
                ),
                next((j for j, part in enumerate(parts) if isinstance(part, AnyOf)), None),
            )
            if at is None:
                continue
            choice = parts[at]
            assert isinstance(choice, AnyOf)
            rest = parts[:at] + parts[at + 1:]
            children: list[tuple[int, Condition]] = []
            for branch in choice.parts:
                combined = all_of(*rest, branch)
                if combined == FALSE:
                    continue
                nested = any(isinstance(p, AnyOf) for p in _parts(branch))
                children.append((level + 1 if nested or not rest else level, combined))
            if len(current) - 1 + len(children) > limit:
                continue
            current[i:i + 1] = children
            if not current:
                return (FALSE,)
            expanded = True
            break
        if not expanded:
            break
    return tuple(item for _, item in current)


def _implies(
    when: Condition,
    guards: Sequence[Condition],
    known: _Known,
    *,
    budget: list[int] | None = None,
) -> bool:
    """Whether one of `guards` is known to hold wherever `when` and the facts do, one for each case of `when`."""
    if not guards or (budget is not None and budget[0] <= 0):
        return False
    return all(
        _way_implies(when, way, guards, known.where_light, budget=budget)
        for way in _cases_of(when)
    )


def _way_implies(
    when: Condition,
    way: Condition,
    guards: Sequence[Condition],
    where: Callable[[Condition], Facts | None],
    *,
    budget: list[int] | None = None,
) -> bool:
    """`_implies` for `way`, one case of `when`."""
    if not guards:
        return False
    stated = (*_parts(when), *_parts(way))
    if any(all(part in stated for part in _parts(guard)) for guard in guards):
        return True
    if budget is not None:
        if budget[0] <= 0:
            return False
        budget[0] -= 1
    known = where(way)
    if known is None:
        return True
    # What `when` states may be more than facts can hold, such as `A == 0 or A+1 == B` or `t//2 != 1`.
    stated_set = frozenset(stated)
    if any(all(_part_holds(part, stated_set, known) for part in _parts(guard)) for guard in guards):
        return True
    return len(guards) > 1 and any_of(*guards).under(known) is True


def _part_holds(part: Condition, stated: frozenset[Condition], known: Facts) -> bool:
    """Whether `part` follows from `stated` or `known`, including any branch of an `AnyOf`."""
    if part in stated or part.under(known) is True:
        return True
    return isinstance(part, AnyOf) and any(
        all(sub in stated or sub.under(known) is True for sub in _parts(branch))
        for branch in part.parts
    )


def _parts(when: Condition) -> tuple[Condition, ...]:
    """The conditions that `when` states together."""
    return when.parts if isinstance(when, AllOf) else (when,)


def _normal_call(step: Step, values: Mapping[str | int, Shape], facts: Facts | None) -> dict[str, Any] | None:
    """A step's arguments by name, each default written out and each axis counted from the front.

    None where the arguments do not fit the rule. An argument that cannot be
    read, such as an axis out of range, is left as written.
    """
    bound = _bind_step(step)
    if bound is None:
        return None
    call = dict(bound.effective)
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
    if step.rule in (Rule.TRANSPOSE, Rule.SWAPAXES, Rule.MOVEAXIS):
        return {"shape": call["shape"], "axes": _permutation(step, call, rank)}
    if step.rule in (Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.ARG_REDUCE):
        call["axis"] = tuple(range(rank)) if call["axis"] is None else _axes_from_front(call["axis"], rank)
    elif step.rule is Rule.SQUEEZE:
        ones = tuple(i for i, d in enumerate(shape) if equal(cast(Any, d), 1, facts))
        if call["axis"] is not None:
            call["axis"] = _axes_from_front(call["axis"], rank)
        elif not any(can_be(cast(Any, d), 1, facts) for i, d in enumerate(shape) if i not in ones):
            call["axis"] = ones
    elif step.rule is Rule.EXPAND_DIMS:
        axis = call["axis"]
        call["axis"] = _axes_from_front(axis, rank + (len(axis) if isinstance(axis, (tuple, list)) else 1))
    elif step.rule is Rule.CONCATENATE and call["axis"] is not None:
        call["axis"] = _axes_from_front(call["axis"], rank)
    elif step.rule is Rule.STACK:
        call["axis"] = _axes_from_front(call["axis"], rank + 1)
    elif step.rule is Rule.VECDOT and len({len(operand) for operand in operands}) == 1:
        call["axis"] = _axes_from_front(call["axis"], rank)
    elif step.rule is Rule.TENSORDOT:
        call["axes"] = _contracted(call["axes"], rank, len(operands[1]))
    elif step.rule is Rule.INDEX:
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
        if step.rule is Rule.MOVEAXIS:
            source, target = (normalize_axes(axis, rank) for axis in written)
            if not isinstance(source, tuple) or not isinstance(target, tuple) or len(source) != len(target):
                return written
            order = [i for i in range(rank) if i not in source]
            for to, axis in sorted(zip(target, source, strict=True)):
                order.insert(to, axis)
            return order
        if step.rule is Rule.SWAPAXES:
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
        return items
    if items.count(Ellipsis) > 1:
        return items
    free = len(shape) - sum(1 for item in items if item is not None and item is not Ellipsis)
    if free < 0:
        return items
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
    """What a slice takes of an axis: where the sizes are integers the first one, how many and their step.

    Else its parts, with the defaults written out.
    """
    parts = (item.start, item.stop, item.step)
    if isinstance(size, int) and all(part is None or type(part) is int for part in parts) and item.step != 0:
        # Two ranges are one where they take the same axes: `[0:1]` and `[0:1:2]`.
        first, end, by = item.indices(size)
        # Not `len` of a range, which stops at `sys.maxsize`: a computed size may be larger.
        count = max(0, (end - first + by - (1 if by > 0 else -1)) // by)
        return (*((first,) if count else ()), count, by if count > 1 else 1)
    step = 1 if item.step is None else item.step
    if type(step) is not int or step <= 0:
        return (item.start, item.stop, step)
    stop = item.stop
    if stop is not None and equal(stop, size, facts):
        stop = None
    return (0 if item.start is None else item.start, stop, step)


_PERMUTE_RULES: frozenset[Rule] = frozenset({Rule.TRANSPOSE, Rule.SWAPAXES, Rule.MOVEAXIS})


def _is_no_op_step(step: Step, values: Mapping[str | int, Shape]) -> bool:
    """Whether `step` (`transpose`, `swapaxes`, or `moveaxis`) leaves its operand's shape and axis order unchanged."""
    if step.rule not in _PERMUTE_RULES:
        return False
    bound = _bind_step(step)
    if bound is None:
        return False
    call = bound.effective
    try:
        operands = _operand_shapes(call, values)
    except (KeyError, TypeError, ValueError):
        return False
    if not operands or run_at(operands[0]) is not None:
        return False
    rank = len(operands[0])
    perm = _permutation(step, call, rank)
    return isinstance(perm, list) and perm == list(range(rank))


def _mark_no_ops(edits: tuple[Edit, ...], chain: Chain, shapes: ShapeList, count: int) -> tuple[Edit, ...]:
    """Return `edits` with `no_op=True` on any `StepEdit` that leaves its operand unchanged."""
    if not any(isinstance(edit, StepEdit) and edit.after.rule in _PERMUTE_RULES for edit in edits):
        return edits
    shape_map = _input_map(chain.inputs)
    for idx, shape in enumerate(shapes):
        shape_map[idx] = shape
    places = _places(count, edits)
    return tuple(
        StepEdit(edit.step, edit.before, edit.after, no_op=True)
        if isinstance(edit, StepEdit) and _is_no_op_step(chain.steps[places[edit.step]], shape_map)
        else edit
        for edit in edits
    )


def _build_repair(edits: tuple[Edit, ...], chain: Chain, shapes: ShapeList, guard: Condition) -> GraphRepair:
    """Build a `GraphRepair` with read-only `shapes` mapping."""
    shape_map = _input_map(chain.inputs)
    for idx, shape in enumerate(shapes):
        shape_map[idx] = shape
    return GraphRepair(edits, chain, MappingProxyType(shape_map), shapes[-1], guard)


def _partial_steps(before: Step, after: Step) -> list[Step]:
    """The steps with some of the arguments that `after` changes in `before`, and not all."""
    updates = [(name, new) for name, _, new in _changed_fields(before, after)]
    counts = range(1, len(updates))
    return [_replace_fields(before, *some) for count in counts for some in itertools.combinations(updates, count)]


def _fewer_edits(edits: Sequence[Edit]) -> list[tuple[Edit, ...]]:
    """The parts of `edits`, one of them at least: fewer edits, or fewer of the arguments that one changes."""
    choices: list[list[Edit | None]] = []
    for edit in edits:
        parts: list[Edit] = []
        if isinstance(edit, StepEdit):
            parts += [StepEdit(edit.step, edit.before, step) for step in _partial_steps(edit.before, edit.after)]
        choices.append([None, *parts, edit])
    return [tuple(edit for edit in some if edit is not None) for some in list(itertools.product(*choices))[1:-1]]


def _with_edits(chain: Chain, edits: Sequence[Edit]) -> Chain:
    """The chain that `edits` make of the user's `chain`: each step edited, then the adapters put before what they feed.

    This is what the indices and the `Ref`s of an edit mean: all of them name steps of `chain`.
    """
    steps = list(chain.steps)
    for edit in edits:
        if isinstance(edit, StepEdit):
            steps[edit.step] = edit.after
    places = _places(len(steps), edits)

    def moved(ref: Ref) -> Ref:
        return Ref(places[ref.to]) if isinstance(ref.to, int) else ref

    out: list[Step] = []
    for index, step in enumerate(steps):
        step = _with_refs(step, moved)
        for edit in edits:
            if isinstance(edit, EdgeEdit) and edit.consumer == index:
                source = moved(edit.source_ref)
                for adapting in edit.adapter.steps:
                    out.append(adapting.to_step(source))
                    source = Ref(len(out) - 1)
                step = _replace_operand(step, edit.arg_index, source)
        out.append(step)
    return _chain(dict(chain.inputs), tuple(out), dict(chain.layouts))


def _places(count: int, edits: Sequence[Edit]) -> list[int]:
    """Where each of the user's `count` steps stands in the chain `edits` make."""
    added = [0] * count
    for edit in edits:
        if isinstance(edit, EdgeEdit):
            added[edit.consumer] += len(edit.adapter.steps)
    return [index + total for index, total in enumerate(itertools.accumulate(added))]


def _with_refs(step: Step, change: Callable[[Ref], Ref]) -> Step:
    """Return a copy of `step` with each `Ref` changed, those in lists and tuples too."""
    def changed(value: Any) -> Any:
        if isinstance(value, Ref):
            return change(value)
        if type(value) is list:
            return [changed(item) for item in value]
        if type(value) is tuple:
            return tuple(changed(item) for item in value)
        return value

    return Step(step.rule, *map(changed, step.args), **{key: changed(value) for key, value in step.kwargs.items()})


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


def _asked_shape(step: Step) -> tuple[Dim | None, ...] | None:
    """The shape `step` asks for (`reshape` or `broadcast_to`), with `None` for `-1`, or `None` if unavailable."""
    bound = _bind_step(step, partial=True)
    if bound is None:
        return None
    if step.rule is Rule.RESHAPE:
        newshape = bound.explicit.get("newshape")
        if newshape is None:
            return None
        try:
            return tuple(_asked(newshape))
        except (RunNotModelled, TypeError, ValueError):
            return None
    if step.rule is Rule.BROADCAST_TO:
        target = bound.explicit.get("target")
        if target is None:
            return None
        try:
            parsed = as_shape((target,) if _one_size(target) else target)
        except (TypeError, ValueError):
            return None
        return None if run_at(parsed) is not None else cast("tuple[Dim, ...]", parsed)
    return None


def _matches_asked(out_shape: Shape, asked: Sequence[Dim | None], facts: Facts | None) -> bool:
    """Whether `out_shape` matches `asked`, letting a single `None` (`-1`) match any non-run size."""
    if len(out_shape) != len(asked) or asked.count(None) > 1:
        return False
    return all(
        want is None or (not isinstance(got, Run) and equal(got, want, facts))
        for got, want in zip(out_shape, asked, strict=True)
    )


def _repair_order(
    found: _Found,
    changes: Sequence[_Change],
    edits: Sequence[Edit],
    user: Sequence[_Node],
    input_names: set[str],
    most_ones: int,
    facts: Facts | None = None,
    user_values: Mapping[str | int, Shape] | None = None,
    nearness: Callable[[Draft], Nearness] = lambda draft: (0, 0, 0, 0),
    reshape_mixes_axes: Callable[[Shape, Shape], bool] | None = None,
) -> RepairOrder:
    """The rank of the repair of `found` that makes `edits`, or without them a rank none of its repairs is before."""
    adapters = [edit.adapter for edit in edits if isinstance(edit, EdgeEdit)]
    # An adapter or reshape that mixes axes has the right shape and other elements in it, so it may hide the fault.
    mixes_axes = any(adapter.mixes_axes for adapter in adapters)
    views = [adapter.view for adapter in adapters]
    edge_view_rank = max([(0 if view.value else 2) if isinstance(view, Known) else 1 for view in views], default=0)
    edge_inversions = sum(adapter._inversions for adapter in adapters)
    values = found.values
    other_shape = 0
    lost = 0
    rank_change = 0
    for change in changes:
        if change.fed is not None:
            other_shape += 1
            continue
        before = user[change.step].step
        reads = user[change.step].reads
        in_shape = values.get(reads[0][1].to, ()) if reads else ()
        out_shape = values[change.step]
        asked = _asked_shape(before)
        if asked is None or not _matches_asked(out_shape, asked, facts):
            other_shape += 1
        if before.rule is Rule.RESHAPE and (
            _reshape_mixes_axes(in_shape, out_shape, facts)
            if reshape_mixes_axes is None
            else reshape_mixes_axes(in_shape, out_shape)
        ):
            mixes_axes = True
        kept_in = set(_shape_names(in_shape))
        if user_values is not None and (before_out := user_values.get(change.step)) is not None:
            kept_in &= set(_shape_names(before_out))
        lost += len(kept_in - set(_shape_names(out_shape)))
        rank_change += abs(len(out_shape) - (len(in_shape) if asked is None else len(asked)))
    result = found.shapes[-1]
    kept = input_names <= {*names(result), *run_names(result)}
    # Paths past the first few of a candidate come last, so that one candidate cannot fill `max_candidates`.
    crowded = found.position >= _LEADING_PATHS
    return (
        found.proof, crowded, len(changes), sum(change.fed is not None for change in changes), other_shape,
        mixes_axes, nearness(found.draft), edge_view_rank, edge_inversions, not kept, lost, rank_change,
        _ones(result) > most_ones, min((change.step for change in changes), default=0), "; ".join(map(str, edits)),
    )


def _may_match(result: Shape, wanted: Shape, facts: Facts | None) -> bool:
    """Return True where `result` is not proven to differ from `wanted`, so it may match it under a guard."""
    return _fits(result, wanted, lambda got, want: not unequal(got, want, facts))


def _spread(wanted: Shape, end: Shape) -> Shape | None:
    """`wanted` with its unnamed run written as the axes it takes of a result `end`, None where `end` is too short."""
    at = _open_run(wanted)
    if at is None or len(end) < len(wanted) - 1:
        return None
    taken = end[at:len(end) - (len(wanted) - 1 - at)]
    return (*wanted[:at], *(size if isinstance(size, Run) else ANY for size in taken), *wanted[at + 1:])


def _exchanged(source: Shape, target: Shape) -> bool:
    """Whether `target` is `source` with two axes exchanged."""
    return len(source) == len(target) and sum(one != two for one, two in zip(source, target, strict=True)) == 2


def _shape_names(shape: Shape) -> tuple[str, ...]:
    """Return every symbolic name in `shape`, including named runs."""
    out: list[str] = []
    for dim in shape:
        out.extend(run_names((dim,)) if isinstance(dim, Run) else names(dim))
    return tuple(out)


def _text(value: Any) -> str:
    """A step's argument as text that two arguments share only where they are one: `1` is not `True`.

    An array is known by the object it is: the repr of a large one leaves elements out.
    """
    if type(value) in (list, tuple):
        inside = ", ".join(map(_text, value))
        return f"[{inside}]" if type(value) is list else f"({inside},)"
    if isinstance(value, slice):
        return f"slice({_text(value.start)}, {_text(value.stop)}, {_text(value.step)})"
    if isinstance(value, StrEnum):
        return repr(value.value)
    if value is None or value is Ellipsis or isinstance(value, (bool, int, float, str, PolyForm, AnyDim, Run, Ref)):
        return repr(value)
    try:
        return f"{type(value).__name__}({operator.index(value)})"
    except TypeError:
        return f"{type(value).__name__} at {id(value)}"


def _call_text(step: Step) -> str:
    """A step as text, the same for two steps only where they are one."""
    return f"{step.rule}({_text(step.args)}, {_text(sorted(step.kwargs.items()))})"


def _has_negative_dim(shapes: Iterable[Shape], known: Facts) -> bool:
    """Whether any shape holds a formula that `known` proves negative."""
    for shape in shapes:
        for d in shape:
            if type(d) is PolyForm:
                low = lower_bound(d)
                if low is None or low < 0:
                    high = known.bounds(d)[1]
                    if high is not None and high < 0:
                        return True
    return False


def _field_changes(before: Step, after: Step) -> list[tuple[str, Any, Any, bool, Any]]:
    """Return `(name, old, new, written, explicit_old)` for each argument where `before` and `after` differ."""
    old_bound = _bind_step(before, partial=True)
    new_bound = _bind_step(after, partial=True)
    changes: list[tuple[str, Any, Any, bool, Any]] = []
    for name in _sketch.SORTS:
        old = None if old_bound is None else old_bound.effective.get(name)
        new = None if new_bound is None else new_bound.effective.get(name)
        if (bool(old) != bool(new)) if name == "keepdims" else (_text(old) != _text(new)):
            if old_bound is not None and name in old_bound.explicit:
                changes.append((name, old, new, True, old_bound.explicit[name]))
            else:
                changes.append((name, old, new, False, None))
    return changes


def _changed_fields(before: Step, after: Step) -> list[tuple[str, Any, Any]]:
    """The arguments two calls of one rule differ in, as `(name, before, after)`."""
    return [(name, old, new) for name, old, new, _, _ in _field_changes(before, after)]


def _describe_step(before: Step, after: Step) -> str:
    """Describe how `after` differs from `before`."""
    if before.rule != after.rule:
        return f"{before.rule} -> {after.rule}"
    changed = _changed_fields(before, after)
    if changed:
        parts: list[str] = []
        for name, old, new in changed:
            if _sketch.SORTS[name] in _sketch.NUMBERS:
                parts.append(f"{name} {_format_shape_arg(old)} -> {_format_shape_arg(new)}")
            elif name == "key":
                parts.append(f"{name} {_format_key_arg(old)} -> {_format_key_arg(new)}")
            else:
                parts.append(f"{name} {_format_arg(old)} -> {_format_arg(new)}")
        return ", ".join(parts)
    if before.args != after.args and before.kwargs == after.kwargs:
        return f"args {_format_arg(before.args)} -> {_format_arg(after.args)}"
    old, new = _operands(before), _operands(after)
    return "edit" if old == new else f"args {_format_arg(old)} -> {_format_arg(new)}"


def _operands(step: Step) -> tuple[Any, ...]:
    """The operands of a step in the order of the rule, those given by keyword too."""
    bound = _bind_step(step, partial=True)
    return () if bound is None else tuple(
        value for name, value in bound.explicit.items() if name not in _sketch.SORTS
    )


def _format_arg(value: Any) -> str:
    """Format a step argument without exposing raw `PolyForm(terms=...)`, `Run(...)`, or `AnyDim` reprs."""
    if isinstance(value, (PolyForm, AnyDim, Run)):
        return fmt(value)
    if isinstance(value, Mask):
        return f"Mask({fmt_shape(value.shape)}, {fmt(value.length)})"
    if isinstance(value, IntArray):
        return f"IntArray({fmt_shape(value.shape)})"
    if isinstance(value, slice):
        return f"slice({_format_arg(value.start)}, {_format_arg(value.stop)}, {_format_arg(value.step)})"
    if isinstance(value, tuple):
        if len(value) == 1:
            return f"({_format_arg(value[0])},)"
        return "(" + ", ".join(_format_arg(item) for item in value) + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_format_arg(item) for item in value) + "]"
    if isinstance(value, StrEnum):
        return repr(value.value)
    return repr(value)


def _format_key_arg(value: Any) -> str:
    """Format an index `key` argument concisely without exposing `PolyForm(terms=...)`."""
    if value is None:
        return "None"
    if value is Ellipsis:
        return "..."
    if isinstance(value, (PolyForm, AnyDim, Run, Mask, IntArray)):
        return _format_arg(value)
    if isinstance(value, slice):
        start = "" if value.start is None else _format_key_arg(value.start)
        stop = "" if value.stop is None else _format_key_arg(value.stop)
        if value.step is None:
            return f"{start}:{stop}"
        return f"{start}:{stop}:{_format_key_arg(value.step)}"
    if isinstance(value, tuple):
        if len(value) == 1:
            return f"({_format_key_arg(value[0])},)"
        return "(" + ", ".join(_format_key_arg(item) for item in value) + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_format_key_arg(item) for item in value) + "]"
    return repr(value)


def _only_tuple(old: Any, new: Any) -> bool:
    """Whether `new` is `old` rewritten only as a tuple (from a list or a single size)."""
    if not isinstance(new, tuple):
        return False
    if isinstance(old, list) and _text(tuple(old)) == _text(new):
        return True
    return _one_size(old) and len(new) == 1 and _text(old) == _text(new[0])


def _different_kind(old: Any, new: Any) -> bool:
    """Whether `new` switches between an integer spelling and a tuple or list spelling."""
    if type(old) is int:
        return type(new) is not int
    if isinstance(old, (tuple, list)):
        return not isinstance(new, (tuple, list))
    return False


def _distance(steps: Sequence[tuple[Step, Step]]) -> tuple[int, int, int, int, int, int, str]:
    """How far edited calls are from what the user wrote, to choose between two ways to write the same calls.

    Fewer changed arguments are nearer, then fewer entries that the user did
    not write, then keeping the values written (turning only a list or a single
    size into a tuple), then those in the user's own style: no axis from the end
    and no -1 where there was none, and no None for an argument that was given;
    then matching whether an integer or a sequence was written; then simpler
    (non-sequence) values before sequences.
    """
    changed = [change for before, after in steps for change in _field_changes(before, after)]
    added = sum(
        (Counter(map(_text, _sketch.flat(new))) - Counter(map(_text, _sketch.flat(old)))).total()
        for _, old, new, _, _ in changed
    )
    reworded = sum(not _only_tuple(old, new) for _, old, new, _, _ in changed)
    # Count "-" against the argument the user wrote, not an omitted rule default such as `vecdot`'s `-1`.
    foreign = sum(
        (new is None and old is not None)
        + ("-" in _text(new) and (not written or "-" not in _text(explicit_old)))
        for _, old, new, written, explicit_old in changed
    )
    other_kind = sum(_different_kind(old, new) for _, old, new, _, _ in changed)
    nested = sum(isinstance(new, (tuple, list)) for _, _, new, _, _ in changed)
    texts = "; ".join(_text(new) for _, _, new, _, _ in changed)
    return len(changed), added, reworded, foreign, other_kind, nested, texts


def _format_shape_item(item: Any) -> str:
    """Format one item of a shape-like step argument, leaving `-1` and valid dimensions unquoted."""
    if type(item) is int and item < 0:
        return str(item)
    try:
        return fmt(as_shape((item,))[0])
    except (TypeError, ValueError):
        return _format_shape_arg(item) if isinstance(item, (tuple, list)) else _format_arg(item)


def _format_shape_arg(value: Any) -> str:
    """Format a shape-like step argument cleanly without exposing raw `PolyForm`, `Run`, or `AnyDim` reprs."""
    if isinstance(value, (tuple, list)):
        try:
            shape = as_shape(value)
        except (TypeError, ValueError):
            parts = [_format_shape_item(item) for item in value]
            if isinstance(value, list):
                return "[" + ", ".join(parts) + "]"
            return f"({parts[0]},)" if len(parts) == 1 else "(" + ", ".join(parts) + ")"
        if isinstance(value, list):
            return "[" + ", ".join(fmt(d) for d in shape) + "]"
        return fmt_shape(shape)
    return _format_arg(value)

"""Strided layout morphism algebra: synthesize proven view pipelines between shapes.

An adapter sits between a producer tensor (with shape and strided `Layout`) and
a consumer expecting another shape. `synthesize_adapter` factors the
coordinate-preserving map into three canonical phases over strided row-major
(C-order) memory layouts:

1. drop size-1 axes and split source modes into common `PolyForm` atoms;
2. permute the atomic modes using the coalescence digraph to keep contiguous
   merges zero-copy;
3. merge atomic groups into target axes and insert target size-1 axes.

Every candidate is checked forward through the active shape rules and
`shaperules.layout` (and `sr.requires(..., no_copy=True)` where a `reshape` is
in doubt). The search is best-first: `_Search` proves a pipeline only when no
other one can come before it in the documented order. Emitted `AdapterStep`s
use `shaperules`'s library-neutral canonical operation names rather than any
single runtime's syntax.
"""
from __future__ import annotations

import heapq
import itertools
import math
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any, NamedTuple, Self, TypeAlias, cast

from . import _witness, forms
from . import layout as _layout
from ._context import _ADAPTER_LAYOUT_BUDGET, LAYOUT_BUDGET, LayoutBudget, RanOut
from ._gate import _allow_wide_shapes, gated
from ._points import seeing
from .axes import expand_dims, moveaxis, squeeze, swapaxes, transpose
from .cases import _LAYOUT_RLIMIT, FALSE, TRUE, Condition, _reduce
from .chains import Chain, Ref, Step, _requires_impl, _Scalar, _Unlaid
from .dims import (
    AnyDim,
    Dim,
    Shape,
    ShapeLike,
    Sizes,
    as_shape,
    at_least,
    at_most,
    equal,
    exact_div,
    fmt_shape,
    mul,
    normalize,
    prod,
    run_at,
    substitute,
)
from .facts import _RANK, Facts
from .forms import PolyForm
from .layout import Layout, Reshaped, Stride
from .outcome import Known, Outcome, Unknown, UnsupportedArgument
from .reshaping import reshape
from .rules import AdapterOp as AdapterOp
from .rules import Rule

_MAX_PLANS = 256
"""Most transport plans explored in one pass of the search."""

_MAX_PLAN_NODES = 20_000
"""Most partial transport plans visited in one pass of the search."""

_MAX_CHUNK_ORDERS = 36
"""Most orders of the pieces of the split source modes tried for one transport plan."""

_MAX_PIPELINES = 512
"""Most distinct pipelines one pass of the search adds."""

_MAX_PATH_NODES = 1000
"""Most partial paths visited in one search for a Hamiltonian path."""

_MAX_SPARE_PROOFS = 128
"""Most pipelines proven in one call beyond the ones it has returned."""

Pipeline: TypeAlias = tuple["AdapterStep", ...]
"""Sequence of canonical adapter steps; empty for the identity."""

AdapterOrder: TypeAlias = tuple[bool, int, int, int, int, int, tuple[tuple[str, str], ...]]
"""Deterministic sort key: mixed axes, view class, steps, reshapes, inversions, axis move cost, step text."""

Atom: TypeAlias = tuple[Dim, Stride]
"""One refined mode `(size, stride)`."""

Chunk: TypeAlias = tuple[int, int, Dim, Stride]
"""One split chunk `(source_index, target_index, size, induced_stride)`."""

Piece: TypeAlias = tuple[int, tuple[int, ...], Dim]
"""A piece of a source axis, `(axis, position, size)`; the positions of one axis sort from the outermost piece in."""

Counts: TypeAlias = tuple[int, ...]
"""How many times a mode, or a part of one, holds each atomic factor."""

BufferProof: TypeAlias = tuple[Condition, bool, Unknown[bool]]
"""When a pipeline keeps the buffer: `(guard, complete, doubt)`, with the view to give where these settle nothing."""

FactoredMode: TypeAlias = tuple[int, Counter[PolyForm]]
"""Uniform content-primitive factorization `(integer_content, symbolic_factor_counts)`."""


@dataclass(frozen=True, slots=True, init=False)
class AdapterStep:
    """One library-neutral view operation in an adapter pipeline.

    Attributes:
        op: The canonical view operation, stored as an `AdapterOp`.
        args: Arguments after the implicit operand shape.
    """

    op: AdapterOp
    args: tuple[Any, ...] = ()

    def __init__(self, op: AdapterOp | Rule | str, args: Sequence[Any] = ()) -> None:
        """Normalize `op` to an `AdapterOp` and `args` to a tuple.

        Raises:
            ValueError: When `op` is not one of the six adapter operations.
        """
        try:
            normalized = AdapterOp(op)
        except ValueError as error:
            allowed = ", ".join(member.value for member in AdapterOp)
            raise ValueError(f"AdapterStep op must be one of {allowed}, not {op!r}") from error
        object.__setattr__(self, "op", normalized)
        object.__setattr__(self, "args", tuple(args))

    def to_step(self, operand: Ref) -> Step:
        """Convert this step into a `shaperules.chains.Step` consuming `operand`."""
        return Step(Rule(self.op), operand, *self.args)

    def __str__(self) -> str:
        """Format this step in library-neutral syntax."""
        if not self.args:
            return f"{self.op.value}()"
        shown = ", ".join(_show_arg(arg) for arg in self.args)
        return f"{self.op.value}({shown})"


@dataclass(frozen=True, slots=True)
class Adapter:
    """A proven pipeline of canonical view operations and its buffer behavior.

    Attributes:
        steps: The steps in execution order; empty for the identity.
        result: The target shape, proven equal to the final output under `facts`.
        view: Whether the pipeline keeps the buffer, as `guard` and `complete`
            say it. `Known(True)` when it does at every size the facts allow,
            `Known(False)` when it is proven to copy at every size the facts
            allow that has elements, and `Unknown` otherwise.
        guard: A `Condition` under which the pipeline is a view: wherever it
            and the facts hold, no step copies. `TRUE` exactly when `view` is
            `Known(True)`. `FALSE` says that no size is proven to give a view,
            which is a proven copy only where `complete` is True.
        complete: Whether `guard` is exact: when True, the pipeline copies
            wherever `guard` fails. When False, it may still be a view there.
            It is False when `shaperules.requires` left a path open, when the
            search spent its shared 4,096-unit view-proof budget, when
            `prove_view=False` skipped view proofs, and for a library whose
            buffers are not modelled. This is about the view guard, not whether
            `synthesize_adapter` cut its returned list short (see
            `Adapters.truncated`).
        mixes_axes: Whether the pipeline cuts an axis of the source and joins
            a piece of it with a piece of another axis. False says that each
            axis of the result is one piece of one source axis, or a join of
            whole source axes, at every size the facts allow. True says that
            some axes are mixed, or that they are not proven apart.

    `mixes_axes` compares the source with the result, so it does not count
    what a later step undoes: axes joined whole and cut again at the same
    place are not mixed. An axis proven to have size 1 has no piece, so
    moving, dropping or adding one mixes nothing. A plain
    `reshape((3, 4))` of `(4, 3)` reads the elements across the border of
    the two axes, so it mixes them. A join of whole axes, `(2, 3)` to
    `(6,)`, and a cut, `(6,)` to `(2, 3)`, do not. Where the sizes of a
    `reshape` do not show where it cuts, as for names no fact relates or for
    a size of 0, the answer is True.

    An array with no elements is always reshaped into a view: NumPy only
    relabels it. A `guard` therefore holds where a size is 0, and
    `Known(False)` is given only where the facts leave no such size.
    `numpy.shares_memory` says False for a view with no elements, since there
    is no element to share.
    """

    steps: Pipeline
    result: Shape
    view: Outcome[bool]
    guard: Condition = field(default=TRUE)
    complete: bool = True
    mixes_axes: bool = False
    _inversions: int = field(default=0, repr=False, compare=False)

    @property
    def zero_copy(self) -> bool | None:
        """Return `True` for `Known(True)`, `False` for `Known(False)`, else `None`."""
        return self.view.value if isinstance(self.view, Known) else None

    def __str__(self) -> str:
        """Format the pipeline as semicolon-separated steps, or `identity`."""
        return "; ".join(str(step) for step in self.steps) or "identity"


def _rebuild_adapters(items: tuple[Adapter, ...], truncated: bool) -> Adapters:
    """Reconstruct an `Adapters` tuple during `copy`, `deepcopy`, or `pickle`."""
    return Adapters(items, truncated=truncated)


class Adapters(tuple[Adapter, ...]):
    """Tuple of proven `Adapter` pipelines with a read-only `truncated` flag.

    Behaves like a plain `tuple[Adapter, ...]` for indexing, iteration,
    equality, hashing, and immutability.

    Attributes:
        truncated: True when `max_candidates` or an internal search limit cut
            the result short. False when the tuple holds every adapter the
            search can reach.
    """

    _truncated: bool

    def __new__(cls, items: Iterable[Adapter] = (), *, truncated: bool = False) -> Self:
        """Create an `Adapters` tuple with the given `truncated` flag."""
        self = super().__new__(cls, items)
        self._truncated = bool(truncated)
        return self

    @property
    def truncated(self) -> bool:
        """Whether `max_candidates` or an internal search limit cut the result short."""
        return self._truncated

    def __reduce__(
        self,
    ) -> tuple[Callable[[tuple[Adapter, ...], bool], Adapters], tuple[tuple[Adapter, ...], bool]]:
        """Preserve `truncated` across `copy`, `deepcopy`, and `pickle`."""
        return (_rebuild_adapters, (tuple(self), self._truncated))

    def __repr__(self) -> str:
        """Show `truncated=True` when the result was cut short, else the tuple repr."""
        inner = super().__repr__()
        return f"Adapters({inner}, truncated=True)" if self._truncated else inner


MAX_CANDIDATES = 1024
"""The largest `max_candidates` value `synthesize_adapter` accepts."""


@gated
def synthesize_adapter(
    source: ShapeLike | str,
    expect: ShapeLike | str,
    *,
    facts: Facts | None = None,
    layout: Layout | None = None,
    zero_copy: bool = False,
    max_candidates: int = 64,
    prove_view: bool = True,
) -> Adapters:
    """Synthesize the shortest proven view pipelines from `source` to `expect`.

    Models strided row-major (C-order) memory layouts using a three-phase
    factorization (drop units and split, permute using the coalescence digraph,
    merge and insert units) over a uniform content-primitive `PolyForm`
    factorization. A `reshape(expect)` that reads the whole tensor as one
    axis follows no axis, so it is given only when no other pipeline is
    proven, or when all sizes are literal and it keeps the axes: it joins
    whole axes and cuts others, as `reshape((4, 2, 2))` of `(2, 2, 4)` does.
    One that reads neighbouring axes of literal sizes in another way
    can be listed too, with `mixes_axes` True, after every pipeline that keeps
    the axes. Under `sr.library(...)` a pipeline has only steps that library
    takes: without `swapaxes`, two axes are exchanged by a `moveaxis` or a
    `transpose`.

    The search takes the pipelines in the order of the result and proves only
    those it has to, so a small `max_candidates` costs less and gives the
    first adapters of the full list. Every part of it stops at a fixed count
    of plans, pipelines and proofs (including a shared 4,096-unit view-proof
    budget across all candidate proofs), so for many equal axes the list may
    miss some pipelines. When `max_candidates` or an internal limit cuts the
    search short, the returned `Adapters` tuple has `truncated=True`. It is
    empty where the facts make a size of either shape negative: no array has
    that shape.

    Args:
        source: Producer shape without a run of axes.
        expect: Target consumer shape without a run of axes. Every size is
            given: `-1` is refused.
        facts: Facts restricting admissible dimension assignments, or None.
        layout: Producer buffer `Layout`. None assumes C order.
        zero_copy: When True, drop pipelines proven to copy. A pipeline whose
            view is `Unknown` is kept.
        max_candidates: Maximum number of ranked adapters returned (1 to `MAX_CANDIDATES`).
        prove_view: When False, skip view and layout proofs for non-identity
            pipelines. Non-identity adapters report `view=Unknown(...)`,
            `guard=FALSE`, and `complete=False`, matching non-NumPy dialects.
            The identity remains a proven view. `layout` validation still runs.

    Returns:
        An `Adapters` tuple (a `tuple[Adapter, ...]` subclass with a read-only
        `truncated` flag) of proven adapters ordered by: `mixes_axes` False
        before True, `Known(True)` before `Unknown` before `Known(False)`,
        fewer steps, fewer reshapes, fewer order inversions (of pieces of a cut
        axis and of equal-sized source axes), the simpler axis move (none,
        `swapaxes`, `moveaxis`, `transpose`), and canonical step text.

    Raises:
        TypeError: When `facts` is not a `Facts` or None, or `layout` is not a
            `Layout` or None.
        ValueError: When `max_candidates` is outside `1..MAX_CANDIDATES`,
            either shape contains a run of axes or a negative size, such as
            `-1`, or `layout.shape` does not match `source`.

    Example:
        >>> import shaperules as sr
        >>> found = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
        >>> str(found[0])
        'reshape((B, T, H, D)); swapaxes(1, 2)'
        >>> found[0].zero_copy, found[0].mixes_axes
        (True, False)
        >>> regrouped = sr.synthesize_adapter((3, 4), expect=(2, 6))[0]
        >>> str(regrouped), regrouped.mixes_axes
        ('reshape((3, 2, 2)); moveaxis(2, 0); reshape((2, 6))', True)
    """
    return _synthesize_adapter_bound(
        None,
        source,
        expect,
        facts=facts,
        layout=layout,
        zero_copy=zero_copy,
        max_candidates=max_candidates,
        prove_view=prove_view,
    )


def _synthesize_adapter_bound(
    dialect: Any | None,
    source: ShapeLike | str,
    expect: ShapeLike | str,
    *,
    facts: Facts | None = None,
    layout: Layout | None = None,
    held: _Scalar | _Unlaid | None = None,
    zero_copy: bool = False,
    max_candidates: int = 64,
    prove_view: bool = True,
) -> Adapters:
    """Run `synthesize_adapter` verifying shapes through `dialect` when provided.

    `held` stands in for `layout` where the source is a NumPy scalar or its
    layout is not known. An unknown layout is searched with an unknown stride
    for each axis: what is proven a view is one for every layout. The rest is
    left open, since a `reshape` of an array of one element broadcast to the
    whole shape is always a view.
    """
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if layout is not None and not isinstance(layout, Layout):
        raise TypeError(f"layout must be a Layout object or None, not {layout!r}")
    if (
        isinstance(max_candidates, bool)
        or type(max_candidates) is not int
        or not (1 <= max_candidates <= MAX_CANDIDATES)
    ):
        raise ValueError(f"max_candidates must be an int between 1 and {MAX_CANDIDATES}, not {max_candidates!r}")

    raw_source = as_shape(source)
    raw_target = as_shape(expect)
    if run_at(raw_source) is not None or run_at(raw_target) is not None:
        raise ValueError("synthesize_adapter does not support a run of axes")
    source_shape = cast(Sizes, raw_source)
    target = cast(Sizes, raw_target)
    if layout is not None and layout.shape != source_shape:
        raise ValueError(f"layout has shape {fmt_shape(layout.shape)}, expected {fmt_shape(source_shape)}")
    if any(_never_a_size(size, facts) for size in (*source_shape, *target)):
        return Adapters()
    if isinstance(held, _Unlaid):
        unknown = tuple(forms.atom(f"stride {axis}") for axis in range(len(source_shape)))
        initial_layout = Layout._from_parts(source_shape, unknown)
    else:
        initial_layout = _layout._c_order_unchecked(source_shape) if layout is None else layout
    search = _Search(source_shape, target, initial_layout, facts, dialect, zero_copy, held, prove_view)
    ranked = search.ranked()
    items = list(itertools.islice(ranked, max_candidates))
    truncated = search.has_more(ranked) if len(items) == max_candidates else search.truncated
    return Adapters(items, truncated=truncated)


def _never_a_size(size: Dim, facts: Facts | None) -> bool:
    """Say whether a size is proven negative, as `b-1` is where `b == 0`."""
    return isinstance(size, PolyForm) and any(coeff < 0 for _, coeff in size.terms) and at_most(size, -1, facts)


def _move_cost(step: AdapterStep) -> int:
    """Cost of an axis-move step, counting an adjacent `moveaxis` like `swapaxes` so ties match NumPy's order."""
    if step.op is AdapterOp.SWAPAXES:
        return 1
    if step.op is AdapterOp.MOVEAXIS:
        return 1 if abs(step.args[0] - step.args[1]) == 1 else 2
    if step.op is AdapterOp.TRANSPOSE:
        return 3
    return 0


def _adapter_order(steps: Pipeline, mixes_axes: bool, view_class: int, inversions: int = 0) -> AdapterOrder:
    """Compute the documented sort key of a pipeline from its steps and the facts proven about it."""
    reshapes = sum(1 for step in steps if step.op is AdapterOp.RESHAPE)
    move_cost = sum(_move_cost(step) for step in steps)
    canonical = tuple((step.op.value, repr(step.args)) for step in steps)
    return (mixes_axes, view_class, len(steps), reshapes, inversions, move_cost, canonical)


def _view_class(view: Outcome[bool]) -> int:
    """Rank a proven view before an open question, and that before a proven copy."""
    if isinstance(view, Known):
        return 0 if view.value else 2
    return 1


class _Sizes:
    """Questions about sizes under the facts of one search, each asked once.

    `witness` is one assignment that keeps to the facts and leaves the source
    with elements, or None where none was found. Sizes that differ there are
    not equal, which settles most questions without a proof.
    """

    def __init__(self, source: Sizes, layout: Layout | None, target: Sizes, facts: Facts | None) -> None:
        self.facts = facts
        self._equal: dict[tuple[Stride, Stride], bool] = {}
        self._apart: dict[tuple[Dim, Stride, Dim, Stride], bool] = {}
        self._quotients: dict[tuple[Dim, Dim], Dim | None] = {}
        self._values: dict[Stride, int | None] = {}
        strides: tuple[Stride, ...] = () if layout is None else layout.strides
        self.witness = self._find_witness(source, (*source, *strides, *target))
        self.concrete = all(type(value) is int for value in (*source, *strides))
        self.nonempty = all(at_least(size, 1, facts) for size in source)
        self.empty = any(self.equal(size, 0) for size in source)

    def _find_witness(self, source: Sizes, values: Sequence[Stride]) -> dict[str, int] | None:
        """Try a few assignments: distinct sizes of at least 2 where the facts allow it."""
        if any(isinstance(value, AnyDim) for value in values):
            return None
        facts = self.facts
        found = {name for value in values for name in forms.names(value)}
        if facts is not None:
            for who, relation, bound in facts._stated:
                if relation != _RANK:
                    found.update((who, *forms.names(bound)))
        named = sorted(found)
        for shift in (0, 1, 7, 100):
            sizes = {
                name: _witness.PRIMES[(at + shift) % len(_witness.PRIMES)] + shift
                for at, name in enumerate(named)
            }
            if facts is not None:
                for name, size in sizes.items():
                    atom = forms.atom(name)
                    _, high, step, _ = facts._name_domain(name)
                    size = -(-max(size, facts.low(atom)) // step) * step
                    sizes[name] = size if high is None or size <= high else high // step * step
                try:
                    fixed = {name: substitute(facts.simplify(forms.atom(name)), sizes) for name in named}
                    sizes = {name: value for name, value in fixed.items() if type(value) is int}
                    if len(sizes) < len(named) or not facts.holds(sizes):
                        continue
                except ValueError:
                    continue
            if all((value := _value_at(size, sizes)) is not None and value >= 1 for size in source):
                return sizes
        return None

    def at_witness(self, value: Stride) -> int | None:
        """Give a size or a stride at the witness, or None without one."""
        if type(value) is int:
            return value
        if self.witness is None:
            return None
        if value not in self._values:
            self._values[value] = _value_at(value, self.witness)
        return self._values[value]

    def equal(self, a: Stride, b: Stride) -> bool:
        """Say whether two sizes or strides are proven equal."""
        if type(a) is int and type(b) is int:
            return a == b
        key = (a, b)
        if key not in self._equal:
            here, there = self.at_witness(a), self.at_witness(b)
            settled = here is not None and there is not None and here != there
            self._equal[key] = not settled and equal(a, b, self.facts)
        return self._equal[key]

    def same_shape(self, a: Sizes, b: Sizes) -> bool:
        """Say whether two shapes are proven equal."""
        return len(a) == len(b) and all(map(self.equal, a, b))

    def linked(self, tau_u: Stride, a_v: Dim, tau_v: Stride) -> bool:
        """Say whether a mode of stride `tau_u` is proven to continue the mode `(a_v, tau_v)` outwards."""
        return self.equal(tau_u, mul(a_v, tau_v))

    def apart(self, u: Atom, v: Atom) -> bool:
        """Say whether joining `u` before `v` is proven to copy an array with elements."""
        key = (*u, *v)
        if key not in self._apart:
            wanted = mul(*v)
            self._apart[key] = (
                not isinstance(u[1], AnyDim)
                and not isinstance(wanted, AnyDim)
                and at_least(u[0], 2, self.facts)
                and at_least(v[0], 2, self.facts)
                and _layout._strides_differ(u[1], wanted, self.facts)
            )
        return self._apart[key]

    def quotient(self, whole: Dim, part: Dim) -> Dim | None:
        """Divide one size by another where the quotient is proven to be a size, as `_quotient` does."""
        key = (whole, part)
        if key not in self._quotients:
            found = exact_div(whole, part, facts=self.facts)
            if found is None or isinstance(found, AnyDim):
                result: Dim | None = None
            elif isinstance(found, int):
                result = found if found > 0 else None
            else:
                result = found if any(coeff > 0 for _, coeff in found.terms) else None
            self._quotients[key] = result
        return self._quotients[key]


def _value_at(value: Stride, sizes: Mapping[str, int]) -> int | None:
    """Give a size or a stride at concrete sizes, or None where a name is left."""
    if isinstance(value, AnyDim):
        return None
    return value if isinstance(value, int) else forms.as_constant(forms.substitute(value, sizes))


class _Search:
    """One best-first search for the pipelines from a source shape to a target.

    `ranked` gives the proven adapters in the documented order, one at a
    time. A pipeline waits in a heap under a lower bound of its key, and is
    proven only when no other can come before it. Whoever takes fewer
    adapters therefore takes a prefix of the same list, for less work.
    """

    def __init__(
        self,
        source: Sizes,
        target: Sizes,
        layout: Layout,
        facts: Facts | None,
        dialect: Any | None,
        zero_copy: bool,
        held: _Scalar | _Unlaid | None = None,
        prove_view: bool = True,
    ) -> None:
        self.source = source
        self.target = target
        self.layout = layout
        self.facts = facts
        self.dialect = dialect
        self.zero_copy = zero_copy
        self.held = held
        self.prove_view = prove_view
        self.models_buffers = prove_view and (dialect is None or dialect.name == "numpy")
        self.sizes = _Sizes(source, layout, target, facts)
        # Not every library has `swapaxes`, nor an `expand_dims` that takes several axes.
        self.swaps = self._takes(AdapterOp.SWAPAXES, (1, 1), 0, 1)
        self.adds_several = self._takes(AdapterOp.EXPAND_DIMS, (), (0, 1))
        self.seen: set[Pipeline] = set()
        self.heap: list[tuple[AdapterOrder, Pipeline, Adapter | None]] = []
        self.truncated = False
        self.budget = LayoutBudget(_ADAPTER_LAYOUT_BUDGET, _layout._RAN_OUT)
        self._shape_proven = False
        self._pass_iter: Iterator[tuple[tuple[bool, int, int], Iterator[tuple[Pipeline, int]]]] = iter(())
        self.coming: tuple[tuple[bool, int, int], Iterator[tuple[Pipeline, int]]] | None = None
        self.src_kept = [i for i, size in enumerate(source) if not self.sizes.equal(size, 1)]
        self.tgt_kept = [j for j, size in enumerate(target) if not self.sizes.equal(size, 1)]

    def _takes(self, op: AdapterOp, *args: Any) -> bool:
        """Say whether the library's own rule proves a call."""
        return isinstance(_shape_rule(op, self.dialect)(*args), Known)

    def has_more(self, ranked: Iterator[Adapter]) -> bool:
        """Say whether `ranked`, stopped after an adapter, would give another one, or an internal cap cut it short.

        A pipeline that waits is an adapter once its shape is proven, which costs much less than its view. Where proven
        copies are dropped, the view decides too, and the search goes on to the next adapter.
        """
        if self.truncated or any(adapter is not None for *_, adapter in self.heap):
            return True
        if self.zero_copy and self.models_buffers:
            return next(ranked, None) is not None or self.truncated
        spare = _MAX_SPARE_PROOFS
        for steps in itertools.chain([steps for _, steps, _ in self.heap], self._unseen()):
            if spare <= 0 or self._fits(steps):
                return True
            spare -= 1
        return self.truncated

    def _unseen(self) -> Iterator[Pipeline]:
        """Yield the pipelines that the passes left would add."""
        while self.coming is not None:
            for steps, _ in self.coming[1]:
                if steps not in self.seen:
                    self.seen.add(steps)
                    yield steps
            self.coming = next(self._pass_iter, None)

    def ranked(self) -> Iterator[Adapter]:
        """Yield the proven adapters, the first of the documented order first."""
        if self.sizes.same_shape(self.source, self.target):
            self._push((), 0)
        self._pass_iter = self._passes()
        self.coming = next(self._pass_iter, None)
        spare = _MAX_SPARE_PROOFS
        self._shape_proven = False
        while True:
            while self.coming is not None and (not self.heap or self.heap[0][0][:3] >= self.coming[0]):
                room = _MAX_PIPELINES
                for steps, view_class in self.coming[1]:
                    if room <= 0:
                        if steps not in self.seen:
                            self.truncated = True
                            break
                        continue
                    room -= self._push(steps, view_class)
                self.coming = next(self._pass_iter, None)
            if not self.heap:
                break
            if spare <= 0:
                skip_copies = self.zero_copy and self._shape_proven
                if self.coming is not None or any(
                    adapter is None and not (skip_copies and key[1] == 2) for key, _, adapter in self.heap
                ):
                    self.truncated = True
                break
            key, steps, adapter = heapq.heappop(self.heap)
            if adapter is not None:
                spare += 1
                yield adapter
                continue
            if self.zero_copy and self._shape_proven and key[1] == 2:
                continue
            spare -= 1
            adapter = self._prove(steps, key[0], key[4], copies=key[1] == 2)
            if adapter is None:
                continue
            self._shape_proven = True
            view_class = _view_class(adapter.view)
            if self.zero_copy and view_class == 2:
                continue
            heapq.heappush(self.heap, ((key[0], view_class, *key[2:]), steps, adapter))
        yield from (adapter for *_, adapter in sorted(self.heap, key=itemgetter(0)) if adapter is not None)
        if not self._shape_proven:
            # No pipeline follows the axes: only then is the bare reshape given.
            steps = (AdapterStep(AdapterOp.RESHAPE, (self.target,)),)
            mixes_axes, inversions = _axis_flow(steps, self.source, self.sizes)
            adapter = self._prove(steps, mixes_axes, inversions)
            if adapter is not None and not (self.zero_copy and adapter.zero_copy is False):
                yield adapter

    def _push(self, steps: Pipeline, view_class: int) -> int:
        """Add a pipeline whose view class is at least `view_class`; give how many were added, 0 or 1."""
        if steps in self.seen:
            return 0
        self.seen.add(steps)
        mixes_axes, inversions = _axis_flow(steps, self.source, self.sizes)
        key = _adapter_order(steps, mixes_axes, view_class, inversions)
        heapq.heappush(self.heap, (key, steps, None))
        return 1

    def _fits(self, steps: Pipeline) -> bool:
        return _fits(steps, self.source, self.target, self.facts, self.dialect)

    def _prove(
        self, steps: Pipeline, mixes_axes: bool, inversions: int = 0, *, copies: bool = False
    ) -> Adapter | None:
        return _prove(
            steps,
            self.source,
            self.target,
            self.layout,
            self.facts,
            self.dialect,
            self.sizes,
            mixes_axes,
            inversions,
            self.held,
            self.budget,
            self.prove_view,
            copies,
        )

    def _passes(self) -> Iterator[tuple[tuple[bool, int, int], Iterator[tuple[Pipeline, int]]]]:
        """Yield the passes of the search, each with a lower bound of the keys it can add.

        Pipelines that keep the axes come first, and the plans that show a
        view before the others. Every pass is one enumeration of the transport
        plans under other rules, so a later pass finds the pipelines of an
        earlier one again. The bound does not tell the two kinds of plan
        apart: a proof can find a view that no plan shows, where a size may be
        0 or 1.
        """
        if not self.src_kept or not self.tgt_kept:
            if not self.src_kept and not self.tgt_kept:
                yield (False, 0, 1), ((steps, 0) for steps in self._unit_moves(()))
            return
        modes: list[Atom] = [(self.source[i], self.layout.strides[i]) for i in self.src_kept]
        # Adjacent literal axes, such as (4, 3), are read as one of 12 too, but never the whole tensor as one axis:
        # that reading follows no axis.
        joined = self._coalesced(modes, literal=True)
        blocks = [joined] if 1 < len(joined) < len(modes) else []
        whole = self._whole_reshape() if len(joined) == 1 < len(modes) else ()
        for views in (True, False):
            found = [self._pipelines(modes, keep=True, views=views), *(self._pipelines(b, views=views) for b in blocks)]
            yield (False, 0, 1), itertools.chain(whole, *found)
        mixes = not self._has_a_name_of_0_or_1()
        for views in (True, False):
            yield (mixes, 0, 1), self._pipelines(modes, views=views)
        if not self.seen:
            joined = self._coalesced(modes, literal=False)
            if 1 < len(joined) < len(modes):
                yield (False, 0, 1), self._pipelines(joined)

    def _has_a_name_of_0_or_1(self) -> bool:
        """Say whether the facts leave a name 0 and 1 alone: `n*n` is then `n`.

        A plan that cuts an axis and joins a piece of it may then keep the axes after all.
        """
        facts = self.facts
        if facts is None:
            return False
        atoms = {forms.atom(name) for size in (*self.source, *self.target) for name in forms.names(size)}
        return any(facts.low(atom) == 0 and facts.high(atom) == 1 for atom in atoms)

    def _whole_reshape(self) -> tuple[tuple[Pipeline, int], ...]:
        """Give the reshape to the target of one contiguous block of literal axes, where it keeps the axes.

        `_refine` leaves the sizes whole where both shapes have the same ones, so no plan cuts and joins them.
        """
        steps = (AdapterStep(AdapterOp.RESHAPE, (self.target,)),)
        if self.sizes.same_shape(self.source, self.target) or _mixes_axes(steps, self.source, self.sizes):
            return ()
        return ((steps, 0),)

    def _coalesced(self, modes: Sequence[Atom], *, literal: bool) -> list[Atom]:
        """Join adjacent contiguous modes, or only those whose sizes are both literal integers."""
        out: list[Atom] = []
        for size, stride in modes:
            if (
                out
                and (not literal or (type(out[-1][0]) is int and type(size) is int))
                and not self.sizes.equal(out[-1][0], 0)
                and not self.sizes.equal(size, 0)
                and self.sizes.linked(out[-1][1], size, stride)
            ):
                out[-1] = (mul(out[-1][0], size), stride)
            else:
                out.append((size, stride))
        return out

    def _pipelines(
        self, modes: Sequence[Atom], *, keep: bool = False, views: bool = False
    ) -> Iterator[tuple[Pipeline, int]]:
        """Yield the pipelines of each transport plan from `modes`, each with a lower bound of its view class."""
        refined = _refine([size for size, _ in modes], [self.target[j] for j in self.tgt_kept], self.facts)
        if refined is None:
            return
        plans = _Plans(modes, refined, self.sizes, keep=keep, views=views)
        count = 0
        for plan in plans.found():
            if count >= _MAX_PLANS:
                self.truncated = True
                break
            count += 1
            orders, cut = _chunk_orders(plan)
            if cut:
                self.truncated = True
            for rows in orders:
                yield from self._lower(modes, rows)
        if plans.truncated:
            self.truncated = True

    def _lower(
        self, modes: Sequence[Atom], rows: Sequence[Sequence[tuple[int, Dim]]]
    ) -> Iterator[tuple[Pipeline, int]]:
        """Lower one order of the pieces of each mode, `(target_index, size)` from the outermost in, to pipelines."""
        chunks: list[Chunk] = []
        for i, row in enumerate(rows):
            stride = modes[i][1]
            inner_first: list[Chunk] = []
            for j, size in reversed(row):
                inner_first.append((i, j, size, stride))
                stride = mul(stride, size)
            chunks.extend(reversed(inner_first))
        groups: list[list[int]] = [[] for _ in self.tgt_kept]
        for at, chunk in enumerate(chunks):
            groups[chunk[1]].append(at)
        groups = [self._memory_order(group, chunks) for group in groups]
        atoms = tuple(chunk[2] for chunk in chunks)
        # A coalesced mode can be cut back into the axes it joins, and a reshape to them does nothing.
        split = not self.sizes.same_shape(atoms, tuple(self.source[i] for i in self.src_kept))
        view_class = self._view_bound(groups, chunks)
        for steps in self._emit(atoms, groups, split):
            yield steps, 0 if not steps else view_class

    def _memory_order(self, group: Sequence[int], chunks: Sequence[Chunk]) -> list[int]:
        """Order the chunks of one target axis so that the join is proven a view, or else may be one."""
        if len(group) <= 1:
            return list(group)
        after = {u: [v for v in group if v != u and self.sizes.linked(chunks[u][3], *chunks[v][2:])] for u in group}
        path, cut = _hamiltonian_path(group, after)
        if cut:
            self.truncated = True
        if path is None:
            for u in group:
                after[u] = [
                    v for v in group
                    if v != u and (v in after[u] or not self.sizes.apart(chunks[u][2:], chunks[v][2:]))
                ]
            path, cut = _hamiltonian_path(group, after)
            if cut:
                self.truncated = True
        return list(group) if path is None else path

    def _view_bound(self, groups: Sequence[Sequence[int]], chunks: Sequence[Chunk]) -> int:
        """Give a lower bound of the view class of a pipeline without a proof.

        The bound is 1 where the join copies at the witness, so no proof can say that it is always a view, and 2
        where it copies at every size.
        """
        if not self.models_buffers:
            return 1
        if self.sizes.empty:
            return 0
        bound = 0
        for group in groups:
            last: tuple[int, int] | None = None
            for at in group:
                size, stride = (self.sizes.at_witness(value) for value in chunks[at][2:])
                if size is None or stride is None:
                    break
                if size == 1:
                    continue
                if last is not None and last[1] != size * stride:
                    if self.sizes.concrete:
                        return 2
                    bound = 1
                last = (size, stride)
        if self.sizes.nonempty and (bound or self.sizes.witness is None):
            joins = (join for group in groups for join in itertools.pairwise(group))
            if any(self.sizes.apart(chunks[u][2:], chunks[v][2:]) for u, v in joins):
                return 2
        return bound

    def _emit(self, atoms: Sizes, groups: Sequence[Sequence[int]], split: bool) -> Iterator[Pipeline]:
        """Yield the shortest pipelines that cut the source into `atoms`, order them by `groups` and join each group."""
        target = self.target
        perm = tuple(at for group in groups for at in group)
        merge = any(len(group) > 1 for group in groups)
        join = AdapterStep(AdapterOp.RESHAPE, (target,))
        if perm == tuple(range(len(atoms))):
            if self.sizes.same_shape(self.source, target):
                yield ()
                return
            yield (join,)
            if not split and not merge:
                yield from self._unit_moves(perm)
        elif merge:
            if split:
                yield (AdapterStep(AdapterOp.RESHAPE, (atoms,)), *_axis_move(range(len(atoms)), perm, self.swaps), join)
                return
            # The last reshape drops the unit axes of the source, wherever the move leaves them.
            axes = self._axes_of(self.source, self.src_kept, range(len(atoms)))
            yield (*_axis_move(axes, _placed(axes, perm, swaps=self.swaps), self.swaps), join)
        elif split:
            # The first reshape makes the unit axes of the target too, where the simplest move takes them from.
            axes = self._axes_of(target, self.tgt_kept, perm)
            made = _placed(axes, range(len(atoms)))
            shape = tuple(1 if at == _UNIT else atoms[at] for at in made)
            yield (AdapterStep(AdapterOp.RESHAPE, (shape,)), *_axis_move(made, axes, self.swaps))
        else:
            yield from self._unit_moves(perm)

    def _axes_of(self, shape: Sizes, kept: Sequence[int], names: Sequence[int]) -> tuple[int, ...]:
        """Name the axes of `shape`: those at `kept` by `names` in turn, and each unit axis `_UNIT`."""
        named = dict(zip(kept, names, strict=True))
        return tuple(named.get(at, _UNIT) for at in range(len(shape)))

    def _unit_moves(self, perm: Sequence[int]) -> Iterator[Pipeline]:
        """Yield the pipeline that moves unit axes with the others, and drops or adds only those in excess."""
        source = self._axes_of(self.source, self.src_kept, range(len(perm)))
        target = self._axes_of(self.target, self.tgt_kept, perm)
        # Every move can be undone by one of its kind, so the search starts from the side with fewer unit axes and
        # stops where the other side has all it needs.
        adds = len(source) <= len(target)
        few, many = (source, target) if adds else (target, source)
        order = perm if adds else range(len(perm))
        units = [at for at, axis in enumerate(many) if axis == _UNIT]
        last = units[len(units) - (len(many) - len(few)):]
        held = tuple(axis for at, axis in enumerate(many) if at not in last)
        if last:
            held = next(
                (made for made in _one_move_away(few, order, swaps=self.swaps) if _left_out(made, many) is not None),
                held,
            )
        extra = _left_out(held, many)
        assert extra is not None
        named = extra[0] if len(extra) == 1 else extra
        if adds:
            # One at a time, from the first on, each new axis lands at its place in the target.
            new = [named] if extra and self.adds_several else extra
            added = [AdapterStep(AdapterOp.EXPAND_DIMS, (axis,)) for axis in new]
            yield (*_axis_move(source, held, self.swaps), *added)
        else:
            yield (AdapterStep(AdapterOp.SQUEEZE, (named,)), *_axis_move(held, target, self.swaps))


def _axis_flow(steps: Pipeline, source: Sizes, sizes: _Sizes) -> tuple[bool, int]:
    """Follow source-axis pieces through `steps`, returning `(mixes_axes, inversions)`.

    Each axis of the array is followed as the list of pieces of source axes it is made of, the outermost first. A size
    proven 1 has no piece. An axis is whole, not cut, while its pieces lie beside each other in their order.
    `mixes_axes` is False only as a proof for every size; it is True also where the sizes of a reshape do not say
    where it cuts. `inversions` counts pairs of pieces of the same cut source axis or equal-sized separate source axes
    that appear reversed in the final order.
    """
    axes: list[list[Piece]] = [[] if sizes.equal(size, 1) else [(i, (), size)] for i, size in enumerate(source)]
    for step in steps:
        rank = len(axes)
        if step.op is AdapterOp.RESHAPE:
            regrouped = _regroup([piece for axis in axes for piece in axis], step.args[0], sizes)
            if regrouped is None:
                return True, 0
            axes = regrouped
        elif step.op is AdapterOp.SQUEEZE:
            named = _named_axes(step.args[0], rank)
            axes = [axis for at, axis in enumerate(axes) if at not in named]
        elif step.op is AdapterOp.EXPAND_DIMS:
            given = step.args[0]
            rank += len(given) if isinstance(given, tuple) else 1
            named = _named_axes(given, rank)
            kept = iter(axes)
            axes = [[] if at in named else next(kept) for at in range(rank)]
        elif step.op is AdapterOp.TRANSPOSE:
            axes = [axes[at] for at in step.args[0]]
        else:
            first, second = (at % rank for at in step.args)
            if step.op is AdapterOp.SWAPAXES:
                axes[first], axes[second] = axes[second], axes[first]
            else:
                axes.insert(second, axes.pop(first))
    flat = [piece for axis in axes for piece in axis]
    pieces: dict[int, list[Piece]] = {}
    for piece in sorted(flat, key=itemgetter(0, 1)):
        pieces.setdefault(piece[0], []).append(piece)
    mixed = False
    for axis in axes:
        joined = dict.fromkeys(piece[0] for piece in axis)
        if len(joined) > 1 and axis != [piece for i in joined for piece in pieces[i]]:
            mixed = True
            break
    inversions = sum(
        (p[0] == q[0] and p[1] > q[1]) or (p[0] > q[0] and sizes.equal(p[2], q[2]))
        for at, p in enumerate(flat)
        for q in flat[at + 1:]
    )
    return mixed, inversions


def _mixes_axes(steps: Pipeline, source: Sizes, sizes: _Sizes) -> bool:
    """Say whether the net effect of `steps` cuts an axis and joins a piece of it with a piece of another one."""
    return _axis_flow(steps, source, sizes)[0]


def _axis_inversions(steps: Pipeline, source: Shape, facts: Facts | None = None) -> int:
    """Count pairs of split pieces or equal-sized source axes inverted in the output of `steps`."""
    if not steps or run_at(source) is not None:
        return 0
    src = cast(Sizes, source)
    return _axis_flow(steps, src, _Sizes(src, None, src, facts))[1]


def _reshape_mixes_axes(source: Shape, target: Shape, facts: Facts | None = None) -> bool:
    """Whether reshaping `source` to `target` cuts an axis and joins a piece of it with another axis."""
    if run_at(source) is not None or run_at(target) is not None:
        return not _shapes_equal(source, target, facts)
    if _shapes_equal(source, target, facts):
        return False
    src, tgt = cast(Sizes, source), cast(Sizes, target)
    return _mixes_axes((AdapterStep(AdapterOp.RESHAPE, (tgt,)),), src, _Sizes(src, None, tgt, facts))


def _named_axes(axis: Any, rank: int) -> set[int]:
    """Give the axes an `axis` argument names, counted from the front."""
    return {at % rank for at in (axis if isinstance(axis, tuple) else (axis,))}


def _regroup(pieces: list[Piece], shape: Sizes, sizes: _Sizes) -> list[list[Piece]] | None:
    """Share pieces, in order, among the axes of a reshape, cutting them where its sizes do; None where that is open."""
    groups: list[list[Piece]] = [[] for _ in shape]
    wanted = [at for at, size in enumerate(shape) if not sizes.equal(size, 1)]
    if len(wanted) == 1:
        groups[wanted[0]] = pieces
        return groups
    if len(pieces) == 1:
        axis, position, _ = pieces[0]
        for order, at in enumerate(wanted):
            groups[at] = [(axis, (*position, order), shape[at])]
        return groups
    left = pieces[::-1]
    for at in wanted:
        need: Dim = shape[at]
        while not sizes.equal(need, 1):
            if not left:
                return None
            axis, position, size = left.pop()
            if sizes.equal(size, need):
                need = 1
            elif (rest := sizes.quotient(need, size)) is not None:
                need = rest
            elif (rest := sizes.quotient(size, need)) is not None:
                left.append((axis, (*position, 1), rest))
                position, size, need = (*position, 0), need, 1
            else:
                return None
            groups[at].append((axis, position, size))
    return None if left else groups


def _to_poly(value: Dim) -> PolyForm | None:
    """Convert a non-ANY dimension into its `PolyForm`, or None for `ANY`."""
    if isinstance(value, AnyDim):
        return None
    if isinstance(value, int):
        return forms.const(value)
    return value


def _factor_poly(poly: PolyForm) -> tuple[int, Counter[PolyForm], PolyForm]:
    """Apply uniform content-primitive factorization `p = c * prod(x_k^e_k) * prim`."""
    if not poly.terms:
        return 0, Counter(), forms.const(1)
    content = math.gcd(*(abs(coeff) for _, coeff in poly.terms))
    common_atoms: Counter[Any] | None = None
    for mono, _ in poly.terms:
        counts = Counter(mono)
        common_atoms = counts if common_atoms is None else (common_atoms & counts)
    sym_factors: Counter[PolyForm] = Counter()
    mono_atoms: list[Any] = []
    if common_atoms:
        for atom, power in common_atoms.items():
            sym_factors[forms.atom(atom)] += power
            mono_atoms.extend([atom] * power)
    divisor = forms.mul(forms.const(content), forms.monomial(mono_atoms))
    prim = forms.exact_div(poly, divisor)
    if prim is None:
        return content, Counter(), poly
    return content, sym_factors, prim


def _quotient(whole: PolyForm, part: PolyForm) -> PolyForm | None:
    """Divide one size by another where the quotient can be a size.

    A quotient without a positive term is never one: `A - B` and `B - A` are both sizes only where both are 0, and
    neither is a factor of the other.
    """
    found = forms.exact_div(whole, part)
    return found if found is not None and any(coeff > 0 for _, coeff in found.terms) else None


def _refine_primitives(
    factors_list: Sequence[Counter[PolyForm]],
) -> list[Counter[PolyForm]]:
    """Refine distinct primitive polynomial factors by pairwise exact division."""
    all_prims = {
        p for counter in factors_list for p in counter if len(p.terms) > 1
    }
    if len(all_prims) <= 1:
        return [Counter(c) for c in factors_list]

    split_map: dict[PolyForm, Counter[PolyForm]] = {}
    changed = True
    while changed:
        changed = False
        for small in sorted(all_prims, key=_prim_sort_key):
            for big in sorted(all_prims, key=_prim_sort_key):
                # A factor split earlier in this round no longer divides others, so `split_map` has no cycle.
                if small not in all_prims:
                    break
                if big == small or len(big.terms) < len(small.terms):
                    continue
                quot = _quotient(big, small)
                if quot is not None:
                    c_q, sym_q, prim_q = _factor_poly(quot)
                    piece = Counter(sym_q)
                    if c_q > 1:
                        piece[forms.const(c_q)] += 1
                    if prim_q != forms.const(1):
                        piece[prim_q] += 1
                        if len(prim_q.terms) > 1:
                            all_prims.add(prim_q)
                    piece[small] += 1
                    split_map[big] = piece
                    all_prims.discard(big)
                    changed = True

    out: list[Counter[PolyForm]] = []
    for counter in factors_list:
        refined: Counter[PolyForm] = Counter()
        for factor, mult in counter.items():
            expanded = _expand_factor(factor, split_map)
            for atom, count in expanded.items():
                refined[atom] += count * mult
        out.append(refined)
    return out


def _expand_factor(factor: PolyForm, split_map: Mapping[PolyForm, Counter[PolyForm]]) -> Counter[PolyForm]:
    """Recursively expand a factor through `split_map`."""
    if factor not in split_map:
        return Counter({factor: 1})
    out: Counter[PolyForm] = Counter()
    for part, mult in split_map[factor].items():
        for leaf, leaf_mult in _expand_factor(part, split_map).items():
            out[leaf] += mult * leaf_mult
    return out


def _coprime_base(values: Iterable[int]) -> list[int]:
    """Return a pairwise-coprime basis of integers greater than 1 generating all `values`."""
    base: list[int] = []
    pending = [value for value in values if value > 1]
    while pending:
        item = pending.pop()
        if item <= 1:
            continue
        for index, atom in enumerate(base):
            common = math.gcd(item, atom)
            if common == 1:
                continue
            atom_rest = atom // common
            item_rest = item // common
            if atom_rest == 1:
                # `atom` divides `item`: keep `atom` and re-check the stripped remainder.
                while item_rest % atom == 0:
                    item_rest //= atom
                if item_rest > 1:
                    pending.append(item_rest)
            else:
                while atom_rest % common == 0:
                    atom_rest //= common
                while item_rest % common == 0:
                    item_rest //= common
                if atom_rest > 1:
                    base[index] = atom_rest
                else:
                    base.pop(index)
                pending.append(common)
                if item_rest > 1:
                    pending.append(item_rest)
            break
        else:
            base.append(item)
    return base


def _coprime_factors(value: int, base: Sequence[int]) -> Counter[int]:
    """Factor a positive integer into powers of the pairwise-coprime integers in `base`."""
    out: Counter[int] = Counter()
    remaining = value
    for atom in base:
        count = 0
        while remaining % atom == 0:
            remaining //= atom
            count += 1
        if count:
            out[atom] = count
            if remaining == 1:
                break
    return out


class _Refined(NamedTuple):
    """The atomic factors shared by source modes and target axes, and how often each side holds each of them."""

    atoms: tuple[Dim, ...]
    supply: tuple[Counts, ...]
    demand: tuple[Counts, ...]


def _apply_subs(polys: Sequence[PolyForm], subs: Mapping[str, PolyForm]) -> list[PolyForm] | None:
    """Substitute `subs` into each polynomial, returning None if any exceeds form bounds."""
    out: list[PolyForm] = []
    for poly in polys:
        replaced = forms.substitute_bounded(poly, subs)
        if replaced is None:
            return None
        out.append(replaced)
    return out


def _refine_polys(polys: Sequence[PolyForm], n_src: int) -> _Refined | None:
    """Split source and target polynomials into common atomic factors, or None where their products do not match."""
    ints: list[int] = []
    zeros: list[bool] = []
    syms_list: list[Counter[PolyForm]] = []
    for poly in polys:
        content, syms, prim = _factor_poly(poly)
        if content == 0:
            # Track a zero-sized axis as its own indivisible atom so matching zeros can be aligned/permuted
            # without dropping zero constraints or sending 0 through primitive/coprime factorization.
            zeros.append(True)
            ints.append(1)
            syms_list.append(Counter())
            continue
        zeros.append(False)
        if prim != forms.const(1):
            syms[prim] += 1
        ints.append(content)
        syms_list.append(syms)

    # Cross-axis primitive division refinement (handles (n*n - 1) vs (n - 1, n + 1)).
    factors: list[Counter[Dim]] = []
    for index, (content, refined) in enumerate(zip(ints, _refine_primitives(syms_list), strict=True)):
        counts: Counter[Dim] = Counter()
        for factor, times in refined.items():
            value = forms.as_constant(factor)
            if value is None:
                counts[normalize(factor)] += times
            else:
                content *= value**times
        ints[index] = content
        factors.append(counts)

    # Keep integer contents unsplit when their multisets (>1) already match 1-to-1;
    # otherwise refine them into a pairwise-coprime GCD basis without factoring large primes.
    matched = Counter(v for v in ints[:n_src] if v > 1) == Counter(v for v in ints[n_src:] if v > 1)
    basis = [] if matched else _coprime_base(v for v in ints if v > 1)
    for is_zero, content, counts in zip(zeros, ints, factors, strict=True):
        if is_zero:
            counts[0] += 1
        elif content > 1:
            counts.update({content: 1} if matched else _coprime_factors(content, basis))

    # Order the distinct atoms deterministically.
    atoms = tuple(sorted({atom for counts in factors for atom in counts}, key=_dim_sort_key))
    rows = [tuple(counts[atom] for atom in atoms) for counts in factors]
    supply, demand = tuple(rows[:n_src]), tuple(rows[n_src:])
    if [sum(column) for column in zip(*supply, strict=True)] != [sum(column) for column in zip(*demand, strict=True)]:
        return None
    return _Refined(atoms, supply, demand)


def _refine(src_dims: Sequence[Dim], tgt_dims: Sequence[Dim], facts: Facts | None) -> _Refined | None:
    """Split source modes and target axes into common atomic factors, or None where their products do not match."""
    n_src = len(src_dims)
    polys: list[PolyForm] = []
    for size in (*src_dims, *tgt_dims):
        poly = _to_poly(facts.simplify(size) if facts is not None else size)
        if poly is None:
            return None
        polys.append(poly)
    found = _refine_polys(polys, n_src)
    if found is not None or facts is None:
        return found
    for minimal in (True, False):
        subs = facts._divisor_subs(polys, minimal=minimal)
        if not subs:
            continue
        replaced = _apply_subs(polys, subs)
        if replaced is not None:
            found = _refine_polys(replaced, n_src)
            if found is not None:
                return found
    return None


class _Plan(NamedTuple):
    """One transport plan: the pieces of each source mode, and which of them must be at an end of it for a view."""

    rows: tuple[tuple[tuple[int, Dim], ...], ...]
    """For each source mode, `(target_index, size)` of its pieces, in the order of the target axes."""

    outer: Mapping[int, int]
    """The target axis that must take the outermost piece of a source mode."""

    inner: Mapping[int, int]
    """The target axis that must take the innermost piece of a source mode."""


class _Plans:
    """The transport plans from source modes to target axes, found by filling one target axis after the other.

    The target axes are filled in the order of their sizes, not of their places, so that a budget cuts the search off
    at the same plans however the target is permuted.

    With `keep`, a target axis takes whole modes or one piece of one mode, so no axis is both cut and joined. With
    `views`, the modes a target axis joins must be proven to lie one after the other in memory: the ones between the
    ends of that chain are taken whole, the first gives its innermost piece and the last its outermost piece. A mode
    of stride 0 goes beside any other one of stride 0, in any pieces.
    """

    def __init__(self, modes: Sequence[Atom], refined: _Refined, sizes: _Sizes, *, keep: bool, views: bool) -> None:
        self.atoms, self.supply, self.demand = refined
        self.keep = keep
        self.views = views
        self.nodes = 0
        self.truncated = False
        self.left = list(self.supply)
        self.taken: dict[int, tuple[tuple[int, Counts], ...]] = {}
        self.outer: dict[int, int] = {}
        self.inner: dict[int, int] = {}
        self.still = {i for i, (_, stride) in enumerate(modes) if stride == 0}
        self.order = sorted(range(len(self.demand)), key=lambda j: [-count for count in self.demand[j]])
        self.links = {
            (u, v) for u, v in itertools.permutations(range(len(modes)), 2)
            if views and sizes.linked(modes[u][1], *modes[v])
        }

    def found(self, depth: int = 0) -> Iterator[_Plan]:
        """Yield each plan that fills the target axes from `order[depth]` on."""
        if depth == len(self.order):
            cells: list[list[tuple[int, Dim]]] = [[] for _ in self.supply]
            for j in range(len(self.order)):
                for i, part in self.taken[j]:
                    cells[i].append((j, prod(itertools.chain(*map(itertools.repeat, self.atoms, part)))))
            yield _Plan(tuple(map(tuple, cells)), dict(self.outer), dict(self.inner))
            return
        j = self.order[depth]
        for column in self._columns(0, self.demand[j], ()):
            ends = self._ends(column) if self.views and len(column) > 1 else (None, None)
            if ends is None:
                continue
            first, last = ends
            before = [self.left[i] for i, _ in column]
            for i, part in column:
                self.left[i] = _less(self.left[i], part)
            self.taken[j] = column
            if first is not None:
                self.inner[first] = j
            if last is not None:
                self.outer[last] = j
            yield from self.found(depth + 1)
            if first is not None:
                del self.inner[first]
            if last is not None:
                del self.outer[last]
            for (i, _), row in zip(column, before, strict=True):
                self.left[i] = row

    def _columns(
        self, i: int, need: Counts, column: tuple[tuple[int, Counts], ...]
    ) -> Iterator[tuple[tuple[int, Counts], ...]]:
        """Yield each way for the modes from `i` on to give `need`, the largest part of the first mode first."""
        self.nodes += 1
        if self.nodes > _MAX_PLAN_NODES:
            self.truncated = True
            return
        if not any(need):
            yield column
            return
        if any(count > sum(row[at] for row in self.left[i:]) for at, count in enumerate(need)):
            return
        for part in self._parts(i, need, column):
            yield from self._columns(i + 1, _less(need, part), (*column, (i, part)))
        yield from self._columns(i + 1, need, column)

    def _parts(self, i: int, need: Counts, column: tuple[tuple[int, Counts], ...]) -> Iterator[Counts]:
        """Yield the parts of mode `i` that may go to a target axis that still wants `need`."""
        row, whole = self.left[i], self.supply[i]
        whole_fits = row == whole and all(map(int.__le__, whole, need))
        cut = [k for k, part in column if part != self.supply[k] and k not in self.still]
        if self.keep:
            if whole_fits:
                yield whole
            elif not column and all(map(int.__le__, need, row)):
                yield need
            return
        if self.views and len(cut) == 2 and i not in self.still:
            if whole_fits:
                yield whole
            return
        for part in itertools.product(*(range(min(pair), -1, -1) for pair in zip(row, need, strict=True))):
            if any(part):
                yield part

    def _ends(self, column: Sequence[tuple[int, Counts]]) -> tuple[int | None, int | None] | None:
        """Find the order in memory of the modes one target axis joins, and give the cut ones at its two ends.

        None says that no order is proven to keep the buffer.
        """
        cut = {i for i, part in column if part != self.supply[i] and i not in self.still}
        after = {
            u: [
                v for v, _ in column
                if (u, v) in self.links and not (u in cut and u in self.inner) and not (v in cut and v in self.outer)
            ]
            for u, _ in column
        }
        path, path_cut = _hamiltonian_path([i for i, _ in column], after, cut)
        if path_cut:
            self.truncated = True
        if path is None:
            return None
        return (path[0] if path[0] in cut else None), (path[-1] if path[-1] in cut else None)


def _less(row: Counts, part: Counts) -> Counts:
    """Take one row of counts from another."""
    return tuple(map(int.__sub__, row, part))


def _chunk_orders(plan: _Plan) -> tuple[Iterator[tuple[tuple[tuple[int, Dim], ...], ...]], bool]:
    """Yield orders of the pieces of each source mode, the order of the target axes first, and whether capped.

    A piece the plan needs at an end of its mode stays there.
    """
    choices: list[list[tuple[tuple[int, Dim], ...]]] = []
    cut = False
    for i, row in enumerate(plan.rows):
        first = [piece for piece in row if piece[0] == plan.outer.get(i)]
        last = [piece for piece in row if piece[0] == plan.inner.get(i)]
        free = [piece for piece in row if piece not in first and piece not in last]
        if math.factorial(len(free)) > _MAX_CHUNK_ORDERS:
            cut = True
        orders = itertools.islice(itertools.permutations(free), _MAX_CHUNK_ORDERS)
        choices.append([(*first, *order, *last) for order in orders])
    total = math.prod(len(choice) for choice in choices)
    if total == 0:
        return iter(()), False
    if total > _MAX_CHUNK_ORDERS:
        cut = True
    return itertools.islice(itertools.product(*choices), _MAX_CHUNK_ORDERS), cut


def _kept_layout(layout: Layout, shape: Sizes, sizes: _Sizes) -> Layout | None:
    """Give the layout of the view that a reshape makes, where the join of every new axis is proven to keep the buffer.

    `layout.reshape` cannot prove it where a size may be 1 or not, since it matches the axes from the front by their
    products. A join is a view at every size when each axis is proven to continue the next one in memory. None says
    that this is not proven.
    """
    pieces: list[Piece] = [(i, (), size) for i, size in enumerate(layout.shape) if not sizes.equal(size, 1)]
    groups = _regroup(pieces, shape, sizes)
    if groups is None:
        return None
    # A piece at the start of a join is the innermost of its axis and one at the end the outermost: `_regroup` cuts so.
    for group in groups:
        for (u, _, _), (v, _, _) in itertools.pairwise(group):
            if not sizes.linked(layout.strides[u], layout.shape[v], layout.strides[v]):
                return None
    inner = list(layout.strides)
    strides: list[Stride] = []
    for group in reversed(groups):
        strides.append(inner[group[-1][0]] if group else 0)
        for axis, _, size in reversed(group):
            inner[axis] = mul(inner[axis], size)
    return Layout(shape, strides[::-1], layout.offset)


def _prim_sort_key(poly: PolyForm) -> tuple[int, str]:
    """Sort primitive polynomials by term count then canonical repr."""
    return (len(poly.terms), repr(poly))


def _hamiltonian_path(
    nodes: Sequence[int], after: Mapping[int, Sequence[int]], ends: Collection[int] = ()
) -> tuple[list[int] | None, bool]:
    """Find a path through all `nodes` along `after`, with the nodes of `ends` only at its two ends.

    Returns `(path, truncated)`. `path` is None when there is none, or when none
    was found within `_MAX_PATH_NODES` steps (`truncated` is True in that case).
    """
    entered = Counter(v for u in nodes for v in after[u])
    if sum(not entered[u] for u in nodes) > 1 or sum(not after[u] for u in nodes) > 1:
        # Only the first node can go without one before it, and only the last without one after it.
        return None, False
    budget = _MAX_PATH_NODES
    # Prefer starting from nodes that no other one leads to, then the natural order.
    stack = [[u] for _, u in sorted(((entered[u], u) for u in nodes), reverse=True)]
    while stack and budget:
        budget -= 1
        path = stack.pop()
        if len(path) == len(nodes):
            return path, False
        if len(path) == 1 or path[-1] not in ends:
            stack += [[*path, v] for v in reversed(after[path[-1]]) if v not in path]
    return None, bool(stack)


_UNIT = -1
"""The name of every unit axis among the names of the axes of an array: unit axes are interchangeable."""


def _axis_move(before: Sequence[int], after: Sequence[int], swaps: bool = True) -> Pipeline:
    """Give the simplest single step from one order of named axes to another, or none where they are the same.

    With `swaps` False, for a library without `swapaxes`, it is a `moveaxis` or a `transpose`.
    """
    moved = [at for at, (old, new) in enumerate(zip(before, after, strict=True)) if old != new]
    if not moved:
        return ()
    low, high = moved[0], moved[-1]
    if swaps and len(moved) == 2:
        return (AdapterStep(AdapterOp.SWAPAXES, (low, high)),)
    old, new = tuple(before[low:high + 1]), tuple(after[low:high + 1])
    if new == (old[-1], *old[:-1]):
        return (AdapterStep(AdapterOp.MOVEAXIS, (high, low)),)
    if new == (*old[1:], old[0]):
        return (AdapterStep(AdapterOp.MOVEAXIS, (low, high)),)
    # A unit axis with one at its index in both orders stays there.
    units = iter([at for at in moved if before[at] == _UNIT])
    places = {axis: at for at, axis in enumerate(before)}
    perm = tuple(
        at if before[at] == axis else next(units) if axis == _UNIT else places[axis] for at, axis in enumerate(after)
    )
    return (AdapterStep(AdapterOp.TRANSPOSE, (perm,)),)


def _one_move_away(axes: tuple[int, ...], order: Sequence[int], *, swaps: bool = True) -> Iterator[tuple[int, ...]]:
    """Yield the arrangements at most one `swapaxes` or `moveaxis` from `axes` with the kept axes in `order`.

    `axes` itself comes first, then the swaps and then the moves (or the
    moves before the swaps when `swaps` is False, so a library without
    `swapaxes` picks a `moveaxis` before a `transpose`).
    """
    kept = [axis for axis in axes if axis != _UNIT]
    if any(step.op is AdapterOp.TRANSPOSE for step in _axis_move(kept, order)):
        # Neither a swap nor a move, with a unit axis or without, puts the kept axes in this order.
        return
    exchanges = [
        (*axes[:i], axes[j], *axes[i + 1:j], axes[i], *axes[j + 1:])
        for i, j in itertools.combinations(range(len(axes)), 2)
    ]
    moves = [
        one
        for i, j in itertools.combinations(range(len(axes)), 2)
        for one in (
            (*axes[:i], *axes[i + 1:j + 1], axes[i], *axes[j + 1:]),
            (*axes[:i], axes[j], *axes[i:j], *axes[j + 1:]),
        )
    ]
    made = [axes, *(exchanges if swaps else ()), *moves, *(() if swaps else exchanges)]
    wanted = list(order)
    yield from (one for one in made if [axis for axis in one if axis != _UNIT] == wanted)


def _placed(axes: tuple[int, ...], order: Sequence[int], *, swaps: bool = True) -> tuple[int, ...]:
    """Put the kept axes of `axes` in `order` by the simplest move, wherever it leaves the unit axes."""
    if _UNIT not in axes:
        return tuple(order)
    rest = iter(order)
    in_place = tuple(axis if axis == _UNIT else next(rest) for axis in axes)
    if all(step.op is AdapterOp.SWAPAXES for step in _axis_move(axes, in_place, swaps)):
        return in_place
    return next(_one_move_away(axes, order, swaps=swaps), in_place)


def _left_out(part: Sequence[int], whole: Sequence[int]) -> tuple[int, ...] | None:
    """Give the places of `whole` that `part`, the same axes in the same order, leaves out; None where it is not so."""
    rest = iter(part)
    wanted = next(rest, None)
    out: list[int] = []
    for at, axis in enumerate(whole):
        if axis == wanted:
            wanted = next(rest, None)
        else:
            out.append(at)
    return tuple(out) if wanted is None else None


def _shapes_equal(a: Shape, b: Shape, facts: Facts | None) -> bool:
    """Return True when two same-rank shapes are proven equal on every axis."""
    if len(a) != len(b):
        return False
    return all(equal(cast(Any, x), cast(Any, y), facts) for x, y in zip(a, b, strict=True))


def _prove(
    steps: Pipeline,
    source: Sizes,
    target: Sizes,
    initial_layout: Layout,
    facts: Facts | None,
    dialect: Any | None,
    sizes: _Sizes,
    mixes_axes: bool,
    inversions: int = 0,
    held: _Scalar | _Unlaid | None = None,
    budget: LayoutBudget | None = None,
    prove_view: bool = True,
    copies: bool = False,
) -> Adapter | None:
    """Verify shape soundness (under `dialect`) and strided zero-copy status; `copies` says that a copy is proven."""
    if not _fits(steps, source, target, facts, dialect):
        return None
    if copies:
        return Adapter(steps, target, Known(False), FALSE, True, mixes_axes, _inversions=inversions)
    proof = _prove_buffer(steps, source, target, initial_layout, facts, dialect, sizes, held, budget, prove_view)
    if proof is None:
        return None
    guard, complete, doubt = proof
    view: Outcome[bool]
    if guard == TRUE:
        view = Known(True)
    elif guard == FALSE and complete:
        view = Known(False)
    else:
        view = doubt
    return Adapter(steps, target, view, guard, complete, mixes_axes, _inversions=inversions)


def _fits(steps: Pipeline, source: Sizes, target: Sizes, facts: Facts | None, dialect: Any | None) -> bool:
    """Say whether the shape rules (of `dialect`) prove that `steps` turn `source` into `target`."""
    shape: Shape = source
    for step in steps:
        rule = _shape_rule(step.op, dialect)
        try:
            # `repair_graph` adapts shapes that steps give, which may be past the gate's limits.
            with _allow_wide_shapes((id(shape),)):
                outcome = rule(shape, *step.args, facts=facts)
        except UnsupportedArgument:
            # The step itself writes out such a size, so no caller could ask about it.
            return False
        if not isinstance(outcome, Known):
            return False
        shape = outcome.value
    return _shapes_equal(shape, target, facts)


def _prove_buffer(
    steps: Pipeline,
    source: Sizes,
    target: Sizes,
    initial_layout: Layout,
    facts: Facts | None,
    dialect: Any | None,
    sizes: _Sizes,
    held: _Scalar | _Unlaid | None = None,
    budget: LayoutBudget | None = None,
    prove_view: bool = True,
) -> BufferProof | None:
    """Say when `steps` keep the buffer: `(guard, complete, doubt)`, or None where a layout rule refuses.

    `guard` is sufficient for a view, and exact where `complete` is True. It is `TRUE` or `FALSE` wherever the facts
    settle it, so `Adapter.view` follows from the two; `doubt` is the view where they settle nothing.
    """
    if not steps:
        return TRUE, True, Unknown("the identity has no step to copy")
    if not prove_view:
        return FALSE, False, Unknown("view proofs were skipped")
    if dialect is not None and dialect.name != "numpy":
        reason = f"zero-copy layout proofs are supported for numpy only, not {dialect.name}"
        return FALSE, False, Unknown(reason)
    if isinstance(held, _Scalar):
        if held.maybe:
            return FALSE, False, Unknown("the operand may be a NumPy scalar, which has no buffer to keep")
        return FALSE, True, Unknown("the operand is a NumPy scalar, which has no buffer to keep")

    current_layout: Any = initial_layout
    copies = False
    doubt: Unknown[bool] | None = None
    for step in steps:
        if step.op is AdapterOp.RESHAPE:
            # First, since it costs much less than `layout.reshape` and settles most of the views.
            kept = _kept_layout(current_layout, step.args[0], sizes)
            if kept is None and isinstance(held, _Unlaid):
                # `layout.reshape` proves no more here, and its cases would only tell of the unknown strides.
                if not any(sizes.equal(size, 0) for size in source):
                    return FALSE, False, Unknown(held.reason)
                kept = _layout.c_order(step.args[0])
            if kept is not None:
                current_layout = kept
                continue
        outcome = _layout_rule(step.op, current_layout, *step.args, facts=facts)
        if isinstance(outcome, Known):
            if isinstance(outcome.value, Reshaped):
                current_layout = outcome.value.layout
                copies = copies or not outcome.value.view
            else:
                current_layout = outcome.value
        elif isinstance(outcome, Unknown):
            likely: Known[bool] | None = None
            if isinstance(outcome.likely, Known) and isinstance(outcome.likely.value, Reshaped):
                likely = Known(outcome.likely.value.view)
            doubt = Unknown(outcome.reason, likely)
            break
        else:
            return None
    if copies:
        # A layout rule answers `Known` for a copy only where every size of the array is at least 1, so there is no
        # view at any size, whatever the other steps do.
        return FALSE, True, Unknown("a step copies")
    if doubt is None:
        return TRUE, True, Unknown("every step is a view")

    # With points, most of the questions of the walk are answered without Z3.
    if budget is not None and budget.exhausted():
        return FALSE, False, Unknown(_layout._RAN_OUT)
    sizes_of = (*source, *initial_layout.shape, *initial_layout.strides, initial_layout.offset)
    seen = seeing(
        Facts() if facts is None else facts,
        (name for size in sizes_of if isinstance(size, PolyForm) for name in forms.names(size)),
    )
    pre = _requires_impl(
        _adapter_chain(steps, source, initial_layout), seen, target, 256, None, no_copy=True, budget=budget
    )
    if pre.guard == TRUE:
        return TRUE, True, doubt
    if pre.guard == FALSE or not pre.paths:
        # No path keeps the buffer. That proves a copy only where no path was left open.
        return FALSE, pre.complete, Unknown(pre.open[0].reason) if pre.open else doubt
    if budget is not None:
        if budget.exhausted():
            return pre.guard, pre.complete, doubt
        token = LAYOUT_BUDGET.set(budget)
        try:
            left = _reduce(pre.guard, seen, rlimit=_LAYOUT_RLIMIT)
        except RanOut:
            return pre.guard, pre.complete, doubt
        finally:
            LAYOUT_BUDGET.reset(token)
    else:
        left = _reduce(pre.guard, seen, rlimit=_LAYOUT_RLIMIT)
    if left == TRUE:
        return TRUE, True, doubt
    if left == FALSE:
        # No path keeps the buffer. That proves a copy only where no path was left open.
        return FALSE, pre.complete, Unknown(pre.open[0].reason) if pre.open else doubt
    return pre.guard, pre.complete, doubt


def _adapter_chain(steps: Pipeline, source: Sizes, initial_layout: Layout) -> Chain:
    """Build a `Chain` for `steps` consuming input `"x"` with `initial_layout`."""
    chain_steps: list[Step] = []
    for index, step in enumerate(steps):
        previous: Ref = Ref("x") if index == 0 else Ref(index - 1)
        chain_steps.append(step.to_step(previous))
    return Chain({"x": source}, chain_steps, layouts={"x": initial_layout})


_SHAPE_RULES: dict[AdapterOp, Callable[..., Outcome[Shape]]] = {
    AdapterOp.TRANSPOSE: transpose,
    AdapterOp.SWAPAXES: swapaxes,
    AdapterOp.MOVEAXIS: moveaxis,
    AdapterOp.SQUEEZE: squeeze,
    AdapterOp.EXPAND_DIMS: expand_dims,
    AdapterOp.RESHAPE: reshape,
}

_LAYOUT_RULES: dict[AdapterOp, Callable[..., Outcome[Any]]] = {
    AdapterOp.TRANSPOSE: _layout.transpose,
    AdapterOp.SWAPAXES: _layout.swapaxes,
    AdapterOp.MOVEAXIS: _layout.moveaxis,
    AdapterOp.SQUEEZE: _layout.squeeze,
    AdapterOp.EXPAND_DIMS: _layout.expand_dims,
    AdapterOp.RESHAPE: _layout.reshape,
}


def _shape_rule(op: AdapterOp, dialect: Any | None) -> Callable[..., Outcome[Shape]]:
    """Return the shape rule for `op`, using `dialect` when provided."""
    if dialect is not None:
        return cast("Callable[..., Outcome[Shape]]", getattr(dialect, op.value))
    return _SHAPE_RULES[op]


def _layout_rule(op: AdapterOp, current: Any, *args: Any, facts: Facts | None) -> Outcome[Any]:
    """Apply `op` to `current` layout via `shaperules.layout`."""
    return _LAYOUT_RULES[op](current, *args, facts=facts)


def _dim_sort_key(value: Dim) -> tuple[int, str]:
    """Return a deterministic sort key for atomic dimensions."""
    if isinstance(value, int):
        return (0, f"{value:020d}")
    return (1, fmt_shape((value,)))


def _show_arg(arg: Any) -> str:
    """Format one argument for `AdapterStep.__str__`."""
    if (
        isinstance(arg, tuple)
        and (
            not arg
            or all(isinstance(dim, int) or hasattr(dim, "terms") or isinstance(dim, AnyDim) for dim in arg)
        )
    ):
        return fmt_shape(arg)
    return repr(arg)

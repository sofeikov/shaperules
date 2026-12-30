"""Preconditions of a chain of calls: the guard under which none of them raises.

A chain is a straight-line sequence of rule calls (`Step`) over named input
shapes (`Chain.inputs`), with `Ref` wherever an operand comes from an input or
an earlier step. `requires` walks the chain forward along each step's
`Unknown.cases`, drops refusals, carries pinned sizes by substitution, merges
paths whose remaining live shapes agree, and returns a `Precondition`:

    >>> import shaperules as sr
    >>> from shaperules.chains import Chain, Ref, Step
    >>> chain = Chain(
    ...     inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
    ...     steps=[
    ...         Step("matmul", Ref("x"), Ref("w")),
    ...         Step("broadcast", Ref(0), Ref("bias")),
    ...         Step("reduce_shape", "max", Ref(1), axis=-1),
    ...     ],
    ... )
    >>> pre = sr.requires(chain)
    >>> pre.complete
    True
    >>> print(pre.guard)
    (d == e and g >= 1 and h == 1) or (d == e and h >= 2 and (g == h or g == 1))

`guard` is a proof in one direction: wherever it holds, the chain runs without
raising. Where `complete` is True it is exact: it holds if and only if the
chain runs. `necessary` is `guard` joined by "or" with each open path's
condition: wherever `necessary` fails, the chain certainly raises.
"""
from __future__ import annotations

import functools
import inspect
import itertools
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from . import axes, elementwise, forms, functions, indexing, layout, products, reshaping
from ._context import _WALK_LAYOUT_BUDGET, LAYOUT_BUDGET, LayoutBudget
from ._gate import _allow_wide_shapes, gated, is_scalar_int, is_shape

if TYPE_CHECKING:
    from ._dialect import Dialect
from .cases import (
    FALSE,
    MAX_EXPANDED,
    TRUE,
    AllOf,
    AnyOf,
    Cases,
    Compare,
    Condition,
    Divides,
    _bound,
    _is_small,
    _placed,
    all_of,
    any_of,
    compare,
    negate,
)
from .dims import (
    AnyDim,
    Dim,
    Run,
    Shape,
    ShapeLike,
    Sizes,
    _difference,
    as_shape,
    at_least,
    equal,
    mul,
    names,
    never_negative,
    sub,
    substitute_shape,
    unequal,
)
from .facts import _CHECK_UNIQUE, Contradiction, Facts
from .forms import PolyForm
from .layout import Layout, Reshaped
from .outcome import Known, Outcome, Refused, Unknown, refused
from .rules import AdapterOp, Reduction, Rule


def _ravel_shape(shape: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """Shape of `numpy.ravel(a)`: the flattened shape, `reshape(shape, (-1,))`."""
    return reshaping.reshape(shape, (-1,), facts=facts)


_VIEW_RULES: frozenset[Rule] = frozenset({
    Rule.INDEX, Rule.TRANSPOSE, Rule.SWAPAXES, Rule.MOVEAXIS, Rule.EXPAND_DIMS, Rule.SQUEEZE, Rule.RESHAPE, Rule.RAVEL,
})
"""Rules whose NumPy result is (or may be) a view followed through `shaperules.layout` under `no_copy=True`."""

_SCALAR_RULES: frozenset[Rule] = frozenset({
    Rule.ARG_REDUCE, Rule.CLIP, Rule.DOT, Rule.INNER, Rule.MATMUL, Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.SEARCHSORTED,
    Rule.VECDOT,
})
"""Rules whose NumPy call gives a NumPy scalar, not an array, where the result has no axes: `x @ x` of 1-d `x`."""

_SCALAR_KEEPING: frozenset[Rule] = frozenset({
    Rule.DIFF, Rule.MOVEAXIS, Rule.SQUEEZE, Rule.SWAPAXES, Rule.TRANSPOSE,
})
"""Rules that give their operand back where it has no axes, a NumPy scalar for a NumPy scalar: `numpy.transpose(x @ x)`.

`numpy.diff` takes an operand with no axes for `n=0` only, and gives back
what it was given.
"""

_ARRAY_KEEPING: frozenset[Reduction] = frozenset({
    Reduction.MEDIAN, Reduction.NANMEDIAN, Reduction.NANPERCENTILE, Reduction.NANQUANTILE, Reduction.PERCENTILE,
    Reduction.QUANTILE,
})
"""Reductions that give an array, not a NumPy scalar, for `keepdims=True` of an operand with no axes (NumPy 2.5)."""

_C_ORDER_RULES: frozenset[Rule] = frozenset({
    Rule.ARG_REDUCE, Rule.ARGPARTITION, Rule.FLATNONZERO, Rule.OUTER, Rule.REPEAT, Rule.SEARCHSORTED, Rule.TENSORDOT,
})
"""Rules whose NumPy result is a new array in C order, whatever the layout of the operands.

The other rules that make a new array lay it out like their operands (the
ufuncs' `order="K"`, and the joins, pads and copies built on them): in C
order where every operand is C-contiguous, not always otherwise, so
`numpy.matmul(numpy.transpose(x), y)` need not be in C order (#230). `dot`
and `inner` are in C order unless an operand has no axes, where they multiply.
"""

_STRIDED_RULES: frozenset[Rule] = frozenset({
    Rule.ARGWHERE, Rule.BROADCAST_ARRAYS, Rule.BROADCAST_TO, Rule.NONZERO,
})
"""Rules whose NumPy result may not be in C order even from C-contiguous operands.

`broadcast_to` and `broadcast_arrays` give views with a stride of 0 on an
axis they stretch; `argwhere` gives an array in F order, and `nonzero`
views of a larger one.
"""


@dataclass(frozen=True)
class _Scalar:
    """A NumPy scalar a step gives in place of an array with no axes, under `no_copy=True`.

    A scalar has no buffer a later view could keep: `reshape` and `ravel`
    of one always copy. `maybe` marks the result of a call that may give a
    scalar or an array with no axes, so a `reshape` or `ravel` of it is left
    open. Three kinds of call do: `function_shape`, which takes any name;
    `broadcast`, which stands for a ufunc such as `x + y`, a scalar, and for
    the shape alone; and `median` or a quantile with `keepdims=True`, an
    array in NumPy 2.5, also where `reduce` stands for it.
    """

    maybe: bool = False
    shape: Shape = ()

    def _substitute(self, sizes: Mapping[str, int]) -> _Scalar:
        return self


_SCALAR = _Scalar()


@dataclass(frozen=True)
class _Unlaid:
    """A result whose layout `no_copy=True` does not know, where it may not be in C order (#230).

    A view of it is still a view, but a `reshape` that joins axes or a
    `ravel` of it may copy, so that is left open, with `reason`. It keeps the
    result's `shape`, which the paths are merged by in place of a layout's.
    Where `unless` holds, the result is in C order all the same.
    """

    reason: str
    shape: Shape
    unless: Condition = FALSE

    def _substitute(self, sizes: Mapping[str, int]) -> _Unlaid:
        return _Unlaid(self.reason, substitute_shape(self.shape, sizes), self.unless.substitute(sizes))


@dataclass(frozen=True)
class _Laid:
    """An array of a known layout, under `no_copy=True`.

    The layout says where the elements lie. An array with none has strides
    too, and `numpy.sum` over its empty axis lays out the result, which has
    elements, by them (#301). They are those of `layout`, with a size 0 read
    as 1 in each product of sizes, or all 0. `unsure` says that they may be
    others where the array has no elements: a `reshape` may have made new
    ones, in C order, where `layout` says another order, and a slice with a
    step that leaves nothing keeps the stride of its axis.
    """

    layout: Layout
    unsure: bool = False

    @property
    def shape(self) -> Shape:
        return self.layout.shape

    def _substitute(self, sizes: Mapping[str, int]) -> _Laid:
        made = self.layout._substitute(sizes)
        if 0 in made.shape and 0 not in self.shape and _c_laid(self, Facts()):
            # The strides are products with this size in them, which NumPy reads as 1.
            return _in_c_order(made.shape, made.offset)
        return _Laid(made, self.unsure)


_Held = _Laid | _Scalar | _Unlaid | None
"""What `no_copy=True` follows of a value: its layout, a NumPy scalar, a layout it does not know, or None where a run
of axes has none."""

_Source = Layout | _Scalar | _Unlaid | None
"""What an adapter reads: a `_Held`, with the layout alone, which settles every view of it."""

_RESHAPES: frozenset[Rule] = frozenset({Rule.EXPAND_DIMS, Rule.RAVEL, Rule.RESHAPE})
"""View rules that NumPy runs as a `reshape`, which may give an array with no elements new strides."""

_ORDER_KEEPING: frozenset[Rule] = frozenset({Rule.EXPAND_DIMS, Rule.RESHAPE, Rule.SQUEEZE})
"""View rules whose view of an array in C order is in C order too."""

_SHAPE_RULES: Mapping[Rule, Callable[..., Outcome[Any]]] = MappingProxyType({
    # Axes.
    Rule.ARG_REDUCE: axes.arg_reduce,
    Rule.CUMULATIVE: axes.cumulative,
    Rule.EXPAND_DIMS: axes.expand_dims,
    Rule.MOVEAXIS: axes.moveaxis,
    Rule.REDUCE: axes.reduce,
    Rule.REDUCE_SHAPE: axes.reduce_shape,
    Rule.SQUEEZE: axes.squeeze,
    Rule.SWAPAXES: axes.swapaxes,
    Rule.TRANSPOSE: axes.transpose,
    # Broadcasting and the matrix product.
    Rule.BROADCAST: elementwise.broadcast,
    Rule.BROADCAST_ARRAYS: elementwise.broadcast_arrays,
    Rule.BROADCAST_TO: elementwise.broadcast_to,
    Rule.CLIP: elementwise.clip,
    Rule.MATMUL: elementwise.matmul,
    Rule.WHERE: elementwise.where,
    # Other products.
    Rule.DOT: products.dot,
    Rule.INNER: products.inner,
    Rule.OUTER: products.outer,
    Rule.TENSORDOT: products.tensordot,
    Rule.VECDOT: products.vecdot,
    # Reshaping and joining.
    Rule.COLUMN_STACK: reshaping.column_stack,
    Rule.CONCATENATE: reshaping.concatenate,
    Rule.DSTACK: reshaping.dstack,
    Rule.HSTACK: reshaping.hstack,
    Rule.RAVEL: _ravel_shape,
    Rule.RESHAPE: reshaping.reshape,
    Rule.STACK: reshaping.stack,
    Rule.VSTACK: reshaping.vstack,
    # Other functions.
    Rule.ARGPARTITION: functions.argpartition,
    Rule.DIFF: functions.diff,
    Rule.FUNCTION_SHAPE: functions.function_shape,
    Rule.LIKE: functions.like,
    Rule.PAD: functions.pad,
    Rule.PARTITION: functions.partition,
    Rule.REPEAT: functions.repeat,
    Rule.SEARCHSORTED: functions.searchsorted,
    Rule.TILE: functions.tile,
    # Indexing.
    Rule.ARGWHERE: indexing.argwhere,
    Rule.FLATNONZERO: indexing.flatnonzero,
    Rule.INDEX: indexing.index,
    Rule.NONZERO: indexing.nonzero,
})
"""Every public rule whose `Known` answer is a shape."""


@dataclass(frozen=True, slots=True)
class Ref:
    """An operand of a step: an input by name, or an earlier step by its index.

    Attributes:
        to: The name of an input in `Chain.inputs`, or the 0-based index of an
            earlier step in `Chain.steps`.
    """

    to: str | int

    def __post_init__(self) -> None:
        if isinstance(self.to, bool) or not isinstance(self.to, (str, int)):
            raise TypeError(f"a Ref names an input (str) or a step (int), not {type(self.to).__name__}")
        if isinstance(self.to, int) and self.to < 0:
            raise ValueError(f"a step reference cannot be negative: {self.to}")


def _snapshot(value: Any) -> Any:
    """Defensively copy mutable containers so caller mutations cannot alter a `Step`."""
    kind = type(value)
    if kind is list:
        return [_snapshot(item) for item in value]
    if kind is tuple:
        return tuple(_snapshot(item) for item in value)
    if kind is dict or kind is MappingProxyType:
        return MappingProxyType({k: _snapshot(v) for k, v in value.items()})
    return value


def _thaw(value: Any) -> Any:
    """Undo `MappingProxyType` snapshots so `Step.__reduce__` stays picklable."""
    kind = type(value)
    if kind is MappingProxyType or kind is dict:
        return {k: _thaw(v) for k, v in value.items()}
    if kind is list:
        return [_thaw(item) for item in value]
    if kind is tuple:
        return tuple(_thaw(item) for item in value)
    return value


def _hash_value(value: Any) -> Any:
    """Map nested containers and `slice` (unhashable before Python 3.12) to hashable keys."""
    kind = type(value)
    if kind is MappingProxyType or kind is dict:
        return frozenset((_hash_value(k), _hash_value(v)) for k, v in value.items())
    if kind is tuple:
        return tuple(_hash_value(item) for item in value)
    if kind is list:
        return (list, tuple(_hash_value(item) for item in value))
    if kind is slice:
        return (slice, _hash_value(value.start), _hash_value(value.stop), _hash_value(value.step))
    return value


def _step(rule: Rule | str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Step:
    return Step(rule, *args, **kwargs)


@dataclass(frozen=True, init=False)
class Step:
    """One call in a chain: a rule's name and its arguments, with a `Ref` wherever a shape goes.

    Attributes:
        rule: The shape rule, stored as a `Rule` (such as `Rule.MATMUL` or `Rule.REDUCE_SHAPE`).
        args: Positional arguments for the rule, with `Ref` objects for operands.
        kwargs: Keyword arguments for the rule, read-only.
    """

    rule: Rule
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]

    def __init__(self, rule: Rule | AdapterOp | str, *args: Any, **kwargs: Any) -> None:
        if type(rule) is not str and not isinstance(rule, (Rule, AdapterOp)):
            raise TypeError(f"a step's rule is a Rule or str, not {type(rule).__name__}")
        try:
            normalized = Rule(rule)
        except ValueError as error:
            raise ValueError(f"unknown shape rule {rule!r}") from error
        if normalized not in _SHAPE_RULES:
            raise ValueError(f"unknown shape rule {rule!r}")
        if not args and "args" in kwargs and "kwargs" in kwargs:
            extra = set(kwargs) - {"args", "kwargs"}
            if extra:
                names_str = ", ".join(repr(name) for name in sorted(extra))
                raise TypeError(f"unexpected keyword argument(s) {names_str} alongside args and kwargs")
            raw_args = kwargs["args"]
            raw_kwargs = kwargs["kwargs"]
            if not isinstance(raw_args, tuple):
                raise TypeError(f"a step's args must be a tuple, not {type(raw_args).__name__}")
            if not isinstance(raw_kwargs, Mapping):
                raise TypeError(f"a step's kwargs must be a mapping, not {type(raw_kwargs).__name__}")
            args = raw_args
            kwargs = dict(raw_kwargs)
        elif "args" in kwargs or "kwargs" in kwargs:
            bad = "args" if "args" in kwargs else "kwargs"
            raise TypeError(
                f"Step() cannot take rule keyword {bad!r}; pass positional operands and rule keywords, "
                "or both args= and kwargs="
            )
        if "facts" in kwargs:
            raise ValueError("pass facts to requires, not to a Step")
        object.__setattr__(self, "rule", normalized)
        object.__setattr__(self, "args", _snapshot(args))
        object.__setattr__(self, "kwargs", MappingProxyType({k: _snapshot(v) for k, v in kwargs.items()}))

    def __hash__(self) -> int:
        return hash((self.rule, _hash_value(self.args), _hash_value(self.kwargs)))

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[Rule | str, tuple[Any, ...], dict[str, Any]], Step], tuple[Rule, tuple[Any, ...], dict[str, Any]]
    ]:
        return (_step, (self.rule, _thaw(self.args), _thaw(self.kwargs)))

    def _resolve_args(
        self, shapes: Mapping[str | int, Shape] | None
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Resolve all `Ref`s in `args` and `kwargs` from `shapes`, or to `()` when `shapes` is None."""
        args = tuple(_resolve(arg, shapes) for arg in self.args)
        kwargs = {key: _resolve(value, shapes) for key, value in self.kwargs.items()}
        return args, kwargs

    def _wide_ids(
        self, shapes: Mapping[str | int, Shape], taken: frozenset[str] = frozenset()
    ) -> tuple[int, ...]:
        """Object ids of the shapes in this step's arguments that may be wide (`_wide_ids`)."""
        return _wide_ids((self.args, *self.kwargs.values()), shapes, taken)

    def _call(
        self,
        dialect: Dialect | None,
        shapes: Mapping[str | int, Shape],
        facts: Facts | None = None,
        taken: frozenset[str] = frozenset(),
    ) -> Outcome[Any]:
        """Resolve `self` against `shapes` and call its rule on `dialect` (or NumPy), allowing wide `Ref` shapes."""
        args, kwargs = self._resolve_args(shapes)
        wide = self._wide_ids(shapes, taken)
        with _allow_wide_shapes(wide):
            if dialect is not None:
                return dialect._call_rule(self.rule, args, kwargs, facts=facts)
            return _SHAPE_RULES[self.rule](*args, **kwargs, facts=facts)


MAX_CHAIN_STEPS = 256
"""The most steps one `Chain` holds."""

MAX_PATHS = 1024
"""The largest `max_paths` value `requires` accepts."""


def _chain(inputs: dict[str, Shape], steps: tuple[Step, ...], layouts: dict[str, Layout]) -> Chain:
    """A chain made by `repair_graph` or read from a pickle, which adapters may take past `MAX_CHAIN_STEPS`."""
    chain = Chain(inputs, steps[:MAX_CHAIN_STEPS], layouts=layouts)
    object.__setattr__(chain, "steps", steps)
    return chain


@dataclass(frozen=True, init=False)
class Chain:
    """A straight-line sequence of calls over named input shapes.

    Attributes:
        inputs: Each input's shape by name, read-only.
        steps: The calls, in order.
        layouts: Optional per-input `Layout`s for `requires(..., no_copy=True)`,
            read-only. Any input omitted here is taken to be in C order.
    """

    inputs: Mapping[str, Shape]
    steps: tuple[Step, ...]
    layouts: Mapping[str, Layout]

    def __init__(
        self,
        inputs: Mapping[str, ShapeLike | str | Layout],
        steps: Sequence[Step],
        *,
        layouts: Mapping[str, Layout] | None = None,
    ) -> None:
        if not isinstance(inputs, Mapping):
            raise TypeError(f"inputs must be a mapping from names to shapes, not {type(inputs).__name__}")
        parsed_inputs: dict[str, Shape] = {}
        parsed_layouts: dict[str, Layout] = {}
        for name, raw in inputs.items():
            if type(name) is not str:
                raise TypeError(f"an input's name is a str, not {type(name).__name__}")
            if isinstance(raw, Layout):
                parsed_inputs[name] = raw.shape
                parsed_layouts[name] = raw
            else:
                parsed_inputs[name] = as_shape(raw)
        if layouts is not None:
            if not isinstance(layouts, Mapping):
                raise TypeError(f"layouts must be a mapping from input names to Layout, not {type(layouts).__name__}")
            for name, lay in layouts.items():
                if type(name) is not str or name not in parsed_inputs:
                    raise ValueError(f"layout for unknown input {name!r}")
                if not isinstance(lay, Layout):
                    raise TypeError(f"layout for {name!r} must be a Layout, not {type(lay).__name__}")
                if lay.shape != parsed_inputs[name]:
                    raise ValueError(
                        f"layout for {name!r} has shape {lay.shape}, expected {parsed_inputs[name]}"
                    )
                if name in parsed_layouts and parsed_layouts[name] != lay:
                    raise ValueError(f"conflicting layouts for input {name!r}")
                parsed_layouts[name] = lay
        if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
            raise TypeError(f"steps must be a sequence of Step objects, not {type(steps).__name__}")
        step_tuple = tuple(steps)
        if not step_tuple:
            raise ValueError("a chain must have at least one step")
        if len(step_tuple) > MAX_CHAIN_STEPS:
            raise ValueError(f"a chain holds at most {MAX_CHAIN_STEPS} steps, not {len(step_tuple)}")
        for i, step in enumerate(step_tuple):
            if not isinstance(step, Step):
                raise TypeError(f"step {i} must be a Step, not {type(step).__name__}")
            if step.rule not in _SHAPE_RULES:
                raise ValueError(f"step {i}: unknown shape rule {step.rule!r}")
            for ref in _refs(step.args):
                _check_ref(ref, i, parsed_inputs)
            for value in step.kwargs.values():
                for ref in _refs(value):
                    _check_ref(ref, i, parsed_inputs)
        object.__setattr__(self, "inputs", MappingProxyType(parsed_inputs))
        object.__setattr__(self, "steps", step_tuple)
        object.__setattr__(self, "layouts", MappingProxyType(parsed_layouts))

    def __hash__(self) -> int:
        return hash((frozenset(self.inputs.items()), self.steps, frozenset(self.layouts.items())))

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[dict[str, Shape], tuple[Step, ...], dict[str, Layout]], Chain],
        tuple[dict[str, Shape], tuple[Step, ...], dict[str, Layout]],
    ]:
        return (_chain, (dict(self.inputs), self.steps, dict(self.layouts)))


def _guard_parts(
    same: tuple[frozenset[str], ...],
    solved: dict[str, Dim],
    bounds: Facts,
    divides: tuple[Divides, ...],
    other: Condition,
) -> GuardParts:
    return GuardParts(same, MappingProxyType(solved), bounds, divides, other)


def _guard_parts_in_order(same: tuple[frozenset[str], ...], *rest: Any) -> GuardParts:
    """`_guard_parts`, for names that may sort in another order than when the classes were sorted."""
    return _guard_parts(tuple(sorted(same, key=sorted)), *rest)


@dataclass(frozen=True, slots=True)
class GuardParts:
    """The parts of a guard or path condition, for clients that write type annotations.

    `same` and `solved` are what a signature uses; `bounds`, `divides` and
    `other` are what an annotation cannot say, which a client reports or emits
    as a run-time guard.

    Attributes:
        same: Equivalence classes of names that must have one size, each a
            `frozenset` of two or more names (such as `x1 == w0 == k`), sorted
            by their least name.
        solved: Names written as an integer or formula of other names (such as
            `b -> 2*c` or `x1 -> 3`), read-only and acyclic.
        bounds: Bounds (`n >= 1`, `n <= 4`, `k <= n`) as `Facts`.
        divides: Positive divisibility checks (`a % 4 == 0`), in order.
        other: Everything else: `"or"`, `"!="`, negated divisibility, and
            comparisons of formulas that do not solve for one name. `TRUE`
            when nothing remains, `FALSE` when the condition never holds.
    """

    same: tuple[frozenset[str], ...]
    solved: Mapping[str, Dim]
    bounds: Facts
    divides: tuple[Divides, ...]
    other: Condition

    def __hash__(self) -> int:
        return hash((self.same, frozenset(self.solved.items()), self.bounds, self.divides, self.other))

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        args = (self.same, dict(self.solved), self.bounds, self.divides, self.other)
        return forms.pickled(_guard_parts, args, again=_guard_parts_in_order)


@dataclass(frozen=True, slots=True)
class Path:
    """One way a chain reaches its end: the condition it took and the last step's shape.

    Attributes:
        when: The condition under which this path is taken, with pins carried.
        shape: The last step's shape on this path.
    """

    when: Condition
    shape: Shape

    def parts(self, generic: bool = False) -> GuardParts:
        """The structured parts of this path's condition.

        Args:
            generic: When True, drops each part of an `"or"` that pins a name
                to 0 or 1 (the reading `Unknown.likely` takes), so
                `g == 1 or g == h` reads as `g == h`. That is a reading, not
                a proof: the rebuilt condition agrees with `when` wherever no
                name is 0 or 1.

        Returns:
            The `GuardParts` of `when`.
        """
        return _extract_parts(self.when, generic=generic)


@dataclass(frozen=True, slots=True)
class Open:
    """A path the forward pass could not finish.

    Attributes:
        step: The 0-based index of the step that left this path open.
        when: The path's condition when it stopped.
        reason: Why it stopped: the step's `Unknown.reason`, `"too many cases"`
            when the pass exceeded `max_paths`, `"too many comparisons"` when
            the conditions of its paths grew too long, `"too many layout cases"`
            when one view exceeded 256 steps or the walk spent its shared
            3,072-unit layout-case budget under `no_copy=True`, or a note about
            a fresh size.
    """

    step: int
    when: Condition
    reason: str


@dataclass(frozen=True, slots=True)
class Precondition:
    """The guard under which a chain of calls does not raise.

    Attributes:
        guard: The "or" of the paths that reach the end. Wherever it holds, the
            chain runs without raising; where `complete` is True it is exact.
        necessary: `guard` joined by "or" with each open path's condition.
            Wherever it fails, the chain certainly raises; where `complete` is
            True it equals `guard`.
        paths: The paths that reached the end, each with its condition and last shape.
        open: The paths that stopped early.
        complete: True when `open` is empty.
    """

    guard: Condition
    necessary: Condition
    paths: tuple[Path, ...]
    open: tuple[Open, ...]
    complete: bool

    def parts(self, generic: bool = False) -> GuardParts:
        """The parts every path of the guard holds.

        Factors out the conjuncts common to every clause of `guard` and
        leaves any remaining disjunction in `GuardParts.other`.

        Args:
            generic: When True, drops each part of an `"or"` that pins a name
                to 0 or 1 (the reading `Unknown.likely` takes). That is a
                reading, not a proof.

        Returns:
            The `GuardParts` of `guard`.
        """
        return _extract_parts(self.guard, generic=generic)


def _refs(value: Any) -> Iterator[Ref]:
    if isinstance(value, Ref):
        yield value
        return
    kind = type(value)
    if kind is list or kind is tuple:
        for item in value:
            yield from _refs(item)


def _check_ref(ref: Ref, step_index: int, inputs: Mapping[str, Shape]) -> None:
    if isinstance(ref.to, str):
        if ref.to not in inputs:
            raise ValueError(f"step {step_index}: unknown input {ref.to!r}")
    elif ref.to >= step_index:
        raise ValueError(f"step {step_index}: reference to step {ref.to} must name an earlier step")


def _resolve(value: Any, shapes: Mapping[str | int, Shape] | None) -> Any:
    if isinstance(value, Ref):
        return () if shapes is None else shapes[value.to]
    kind = type(value)
    if kind is list:
        return [_resolve(item, shapes) for item in value]
    if kind is tuple:
        return tuple(_resolve(item, shapes) for item in value)
    return value


def _wide_ids(
    value: Any, shapes: Mapping[str | int, Shape], taken: frozenset[str] = frozenset()
) -> tuple[int, ...]:
    """Object ids of the shapes inside `value` that a chain worked out: of earlier steps, and of the inputs `taken`."""
    return tuple(id(shapes[ref.to]) for ref in _refs(value) if isinstance(ref.to, int) or ref.to in taken)


def _taken(chain: Chain) -> frozenset[str]:
    """The inputs that the rules take as the chain gives them.

    A condition found on the way may put a size into such an input that is past what a caller may write: with
    `n == 2000`, `10**12*n` is `2*10**15`. The rules must take it then too.
    """
    return frozenset(name for name, shape in chain.inputs.items() if is_shape(shape))


def _live_after(steps: tuple[Step, ...]) -> tuple[tuple[str | int, ...], ...]:
    """For each step `s`, the keys (`str` inputs or `int` step indices) still read after step `s`."""
    count = len(steps)
    needed: set[str | int] = {count - 1}
    live: list[tuple[str | int, ...]] = [() for _ in range(count)]
    for s in range(count - 1, -1, -1):
        live[s] = tuple(sorted(needed, key=lambda key: (0, key) if isinstance(key, str) else (1, key)))
        step = steps[s]
        for ref in _refs(step.args):
            needed.add(ref.to)
        for value in step.kwargs.values():
            for ref in _refs(value):
                needed.add(ref.to)
        needed.discard(s)
    return tuple(live)


def _carry_pins(when: Condition) -> tuple[Condition, dict[str, int]]:
    """Substitute pinned names into `when` until a fixed point, keeping the pins in the condition."""
    if when == FALSE:
        return FALSE, {}
    pins: dict[str, int] = {}
    rest = when
    while found := rest.pins():
        for name, value in found.items():
            if name in pins and pins[name] != value:
                return FALSE, {}
        pins.update(found)
        rest = rest.substitute(found)
        if rest == FALSE:
            return FALSE, {}
    if not pins:
        return when, {}
    rebuilt = all_of(rest, *(compare(forms.atom(name), "==", value) for name, value in pins.items()))
    if rebuilt == FALSE:
        return FALSE, {}
    return rebuilt, pins


@dataclass(frozen=True, slots=True)
class _Joined:
    """What `_grown` reads of a condition that `_carry_pins` gave.

    Attributes:
        pins: The names it fixes to one integer, which no other part of it mentions.
        ranged: The names that a part of it compares with an integer.
        count: How many comparisons it joins, or more.
    """

    pins: dict[str, int]
    ranged: frozenset[str]
    count: int

    @classmethod
    def of(cls, when: Condition, pins: dict[str, int]) -> _Joined:
        bounds = map(_bound, _clause_parts(when))
        return cls(pins, frozenset(bound[0] for bound in bounds if bound is not None), _comparisons(when))


def _comparisons(condition: Condition) -> int:
    """How many comparisons a condition joins, a part that holds none counted as one."""
    stack, found = [condition], 0
    while stack:
        item = stack.pop()
        if isinstance(item, (AllOf, AnyOf)) and item.parts:
            stack.extend(item.parts)
        else:
            found += 1
    return found


def _grown(when: Condition, joined: _Joined, more: Condition) -> tuple[Condition, _Joined] | None:
    """`_carry_pins` of `when` and `more`, by putting the parts of `more` in their places among those of `when`.

    None where `more` fixes a name, or says something new of a name that `when` fixes or bounds: its parts may then
    change. A part that `when` states adds nothing, and one that it denies leaves no size.
    """
    held = _clause_parts(when)
    added: list[Condition] = []
    for part in _clause_parts(all_of(more)):
        if (bound := _bound(part)) is not None and bound[0] in joined.ranged:
            if part in held:
                continue
            if negate(part) in held:
                return FALSE, joined
        added.append(part)
    if not added:
        return when, joined
    names_in: set[str] = set()
    ranged: list[str] = []
    for part in added:
        part._collect(names_in)
        if (bound := _bound(part)) is not None:
            if bound[1] == "==" or bound[0] in joined.ranged:
                return None
            ranged.append(bound[0])
        elif isinstance(part, AnyOf) and len(part.parts) < 2:
            return None
    if not joined.pins.keys().isdisjoint(names_in):
        return None
    parts = _placed(held, added)
    if parts is None:
        return None
    return (AllOf(parts) if len(parts) > 1 else parts[0]), _Joined(
        joined.pins,
        joined.ranged.union(ranged) if ranged else joined.ranged,
        joined.count + sum(map(_comparisons, added)),
    )


def _with_pins(shape: Shape, pins: Mapping[str, int]) -> Shape:
    """`substitute_shape`, without a look at every pin for a shape that holds only integers and names not pinned."""
    if all(
        d not in pins if isinstance(d, str) else isinstance(d, (int, Run, AnyDim))
        for d in (forms.as_name(size) or size for size in shape)
    ):
        return shape
    return substitute_shape(shape, pins)


def _minted(chain: Chain) -> frozenset[str]:
    """The fresh names no caller knows before the chain runs: the lengths of the masks in its steps, `k#1`.

    Any other fresh name is the caller's own, as is a length that a shape of
    `inputs` holds: from an argument of a step, from `expect` or from a fact.
    `~Mask((p,))` has the length `p - k#1`, whose `p` is the caller's too.
    """
    lengths = {
        name
        for step in chain.steps
        for mask in _masks((step.args, *step.kwargs.values()))
        if mask._minted
        for name in set(names(mask.length)).difference(*map(names, mask.shape))
    }
    return frozenset(lengths.difference(*(names(shape) for shape in chain.inputs.values()))) if lengths else frozenset()


def _masks(value: Any) -> Iterator[indexing.Mask]:
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, indexing.Mask):
            yield item
        elif type(item) is list or type(item) is tuple:
            stack.extend(reversed(item))


def _told(minted: frozenset[str], facts: Facts) -> dict[str, int | PolyForm]:
    """What the facts say the names of `minted` are, for those they fix to a size that holds none of them."""
    if not minted or not facts._fixed:
        return {}
    allowed = {
        n
        for mapping in (facts._fixed, *(other for other, _ in facts._others))
        for k, v in mapping.items()
        for n in (k, *(forms.names(v) if isinstance(v, PolyForm) else ()))
        if n not in minted
    }
    told: dict[str, int | PolyForm] = {}
    for name in minted:
        value = facts.express_in(facts.simplify(forms.atom(name)), allowed, nonneg=True)
        if not isinstance(value, AnyDim) and minted.isdisjoint(names(value)):
            told[name] = value
    return told


def _fresh_in(condition: Condition, minted: frozenset[str]) -> tuple[str, ...]:
    """The names of `minted` (`_minted`) that `condition` mentions."""
    return tuple(name for name in condition.names() if name in minted) if minted else ()


@functools.lru_cache(maxsize=1 << 13)
def _opposite(condition: Condition) -> Condition:
    """The negation of `condition`, normalized so `n == 0` and `n >= 1` are each other's opposite."""
    neg = negate(condition)
    return all_of(neg) if isinstance(neg, Condition) and not isinstance(neg, (AllOf, AnyOf)) else neg


def _clause_parts(condition: Condition) -> list[Condition]:
    if condition == TRUE:
        return []
    if isinstance(condition, AllOf):
        return list(condition.parts)
    return [condition]


def _tidy_clauses(raw: list[Condition]) -> Condition:
    if all(isinstance(part, (Compare, Divides)) for part in raw):
        # A clause of one comparison is only ever dropped for an equal one, or meets its opposite.
        single = dict.fromkeys(raw)
        if any(_opposite(part) in single for part in single):
            return TRUE
        return any_of(*map(all_of, single))
    clauses: list[list[Condition]] = [_clause_parts(part) for part in raw]
    sets: list[set[Condition]] = [set(parts) for parts in clauses]

    changed = True
    while changed:
        changed = False
        # 1. Subsumption: `A or (A and B)` -> `A`.
        keep = [True] * len(clauses)
        for i in range(len(clauses)):
            if not keep[i]:
                continue
            if not sets[i]:
                return TRUE
            si = sets[i]
            for j in range(len(clauses)):
                if i == j or not keep[j]:
                    continue
                sj = sets[j]
                if si <= sj and (len(si) < len(sj) or i < j):
                    keep[j] = False
                    changed = True
        if changed:
            clauses = [c for c, ok in zip(clauses, keep, strict=True) if ok]
            sets = [s for s, ok in zip(sets, keep, strict=True) if ok]
            continue

        # 2. Drop redundant opposite: `(A and X) or (A and not X and B)` -> `(A and X) or (A and B)`.
        # Few parts have their opposite in another clause, so each is looked up among the clauses that state it.
        stating: dict[Condition, set[int]] = {}
        for j, sj in enumerate(sets):
            for part in sj:
                stating.setdefault(part, set()).add(j)
        for i in range(len(clauses)):
            si = sets[i]
            for lit in list(clauses[i]):
                opp = _opposite(lit)
                opp_parts = opp.parts if isinstance(opp, AllOf) else (opp,)
                if not opp_parts or not (others := stating.get(opp_parts[0])):
                    continue
                si_rest = si - {lit}
                # Drop only what `not X` adds to `A`: `not (a >= 3 or a == 0)` is `a <= 2 and a >= 1`,
                # and where `A` holds `a >= 1` too, dropping that leaves `B` alone, which is wider.
                drop = set(opp_parts) - si_rest
                if not drop:
                    continue
                for j in sorted(others):
                    if i == j:
                        continue
                    sj = sets[j]
                    if all(p in sj for p in opp_parts) and si_rest <= sj:
                        clauses[j] = [p for p in clauses[j] if p not in drop]
                        sets[j] = sj - drop
                        for p in drop:
                            stating[p].discard(j)
                        if not sets[j]:
                            return TRUE
                        changed = True

    rebuilt = [all_of(*parts) for parts in clauses]
    return any_of(*rebuilt)


def _tidy_guard(condition: Condition, kept: dict[Condition, Condition | None] | None = None) -> Condition:
    """Apply `(A & X) | (A & ~X & B) -> (A & X) | (A & B)` and `A | (A & B) -> A` until fixed point.

    `kept` holds what became of each part, None where it stays as it is, for a caller with many conditions that share
    their parts.
    """
    if not (isinstance(condition, AllOf) or (isinstance(condition, AnyOf) and len(condition.parts) > 1)):
        return condition
    stack: list[tuple[AllOf | AnyOf, int, list[Condition]]] = [(condition, 0, [])]
    result: Condition | None = None
    kept = {} if kept is None else kept
    while stack:
        node, idx, built = stack[-1]
        if result is not None:
            clean = result
            result = None
            kept[node.parts[idx - 1]] = None if clean is node.parts[idx - 1] else clean
            if isinstance(node, AnyOf) and clean == TRUE:
                stack.pop()
                result = TRUE
                continue
            built.append(clean)
        parts = node.parts
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            if isinstance(part, AllOf) or (isinstance(part, AnyOf) and len(part.parts) > 1):
                if part not in kept:
                    stack[-1] = (node, idx, built)
                    stack.append((part, 0, []))
                    break
                known = kept[part]
                part = part if known is None else known
            if isinstance(node, AnyOf) and part == TRUE:
                stack.pop()
                result = TRUE
                break
            built.append(part)
        else:
            stack.pop()
            if isinstance(node, AllOf):
                if all(new is old for new, old in zip(built, parts, strict=True)):
                    result = node
                else:
                    result = all_of(*built)
            else:
                raw: list[Condition] = []
                for clean in built:
                    if clean == FALSE:
                        continue
                    if isinstance(clean, AnyOf):
                        raw.extend(clean.parts)
                    else:
                        raw.append(clean)
                result = _tidy_clauses(raw) if raw else FALSE
    assert result is not None
    return result


def _generic(condition: Condition) -> Condition:
    """Drop each part of an `"or"` that pins a name to 0 or 1 (the reading `Unknown.likely` takes)."""
    if not isinstance(condition, (AllOf, AnyOf)):
        return condition
    stack: list[tuple[AllOf | AnyOf, int, list[Condition]]] = [(condition, 0, [])]
    result: Condition | None = None
    while stack:
        node, idx, built = stack[-1]
        if result is not None:
            built.append(result)
            result = None
        is_any = isinstance(node, AnyOf)
        parts = node.parts
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            if is_any and any(value in (0, 1) for value in part.pins().values()):
                continue
            if isinstance(part, (AllOf, AnyOf)):
                stack[-1] = (node, idx, built)
                stack.append((part, 0, []))
                break
            built.append(part)
        else:
            stack.pop()
            result = any_of(*built) if is_any else all_of(*built)
    assert result is not None
    return result


def _conjunct_key(condition: Condition) -> object:
    """Canonical key for a conjunct, treating symmetric `a == b` and `b == a` as one."""
    if isinstance(condition, Compare) and condition.op == "==":
        pair = _two_name_equal(condition.left, condition.right)
        if pair is not None:
            return ("same", min(pair), max(pair))
    return condition


def _factor_common(condition: Condition) -> list[Condition]:
    """Flatten a condition into top-level conjuncts, factoring out conjuncts shared by every clause of an `"or"`."""
    out: list[Condition] = []
    stack: list[Condition] = [condition]
    while stack:
        item = stack.pop()
        if item == TRUE:
            continue
        if isinstance(item, AllOf):
            stack.extend(reversed(item.parts))
        elif not isinstance(item, AnyOf) or len(item.parts) <= 1:
            out.append(item)
        else:
            common, rests = _split_common(item.parts)
            if not common:
                out.append(item)
            else:
                rest = _tidy_guard(any_of(*rests))
                out.extend(common)
                if rest != TRUE:
                    out.append(rest)
    return out


def _split_common(conditions: Sequence[Condition]) -> tuple[list[Condition], list[Condition]]:
    """The parts that every one of `conditions` states, and what each of them states besides."""
    clauses = [{_conjunct_key(part): part for part in _clause_parts(condition)} for condition in conditions]
    common = {key: part for key, part in clauses[0].items() if all(key in clause for clause in clauses[1:])}
    if not common:
        return [], list(conditions)
    rests = [all_of(*(part for key, part in clause.items() if key not in common)) for clause in clauses]
    return list(common.values()), rests


def _either(*conditions: Condition) -> Condition:
    """The conditions joined by "or", a long one with what they all state written once: `A and (B or C)`.

    Paths that meet share the steps before they split. As `(A and B) or (A and C)`, with `A` the condition of those
    steps, a guard would double at each step where paths split and meet again. A short one is written out, a clause for
    each path: it reads well, and `_tidy_guard` simplifies clauses beside each other.
    """
    if len(conditions) == 1:
        return conditions[0]
    if _is_small(AnyOf(conditions)):
        return any_of(*conditions)
    common, rests = _split_common(conditions)
    return all_of(*common, any_of(*rests))


def _ways(when: Condition, depth: int = 2, focus: frozenset[str] = frozenset()) -> tuple[Condition, ...]:
    """The conditions that `_either` joined, and those joined in them, `depth` levels down.

    Prefers the last `AnyOf` with a compound branch, else (when `focus` is set)
    the last `AnyOf` mentioning a name in `focus`, else the last `AnyOf`.
    """
    if not depth:
        return (when,)
    parts = _clause_parts(when) or [when]
    idx = next(
        (
            j
            for j in range(len(parts) - 1, -1, -1)
            if isinstance(parts[j], AnyOf)
            and any(isinstance(b, (AllOf, AnyOf)) for b in cast(AnyOf, parts[j]).parts)
        ),
        None,
    )
    if idx is None and focus:
        idx = next(
            (
                j
                for j in range(len(parts) - 1, -1, -1)
                if isinstance(parts[j], AnyOf) and not focus.isdisjoint(parts[j].names())
            ),
            None,
        )
    if idx is None:
        idx = next((j for j in range(len(parts) - 1, -1, -1) if isinstance(parts[j], AnyOf)), None)
    if idx is None:
        return (when,)
    chosen = parts[idx]
    assert isinstance(chosen, AnyOf)
    common = parts[:idx] + parts[idx + 1 :]
    return tuple(
        way
        for part in chosen.parts
        for way in _ways(all_of(*common, part), depth - 1, focus)
        if way != FALSE
    )


def _two_name_equal(left: Dim | int, right: Dim | int) -> tuple[str, str] | None:
    """`(a, b)` when `left == right` states `a == b` for two distinct names, else None."""
    diff = _difference(left, right)
    if not isinstance(diff, PolyForm) or len(diff.terms) != 2:
        return None
    (m1, c1), (m2, c2) = diff.terms
    if c1 == -c2 and len(m1) == 1 and len(m2) == 1 and isinstance(m1[0], str) and isinstance(m2[0], str):
        return m1[0], m2[0]
    return None


def _solvable_names(diff: PolyForm) -> list[tuple[str, int]]:
    """Names appearing only as a single linear term with coefficient +1 or -1 in `diff`."""
    linear: dict[str, int] = {}
    blocked: set[str] = set()
    for mono, coeff in diff.terms:
        if not mono:
            continue
        if len(mono) == 1 and isinstance(mono[0], str) and coeff in (1, -1):
            linear[mono[0]] = coeff
        else:
            for atom in mono:
                if isinstance(atom, str):
                    blocked.add(atom)
                else:
                    blocked.update(forms.names(atom.inner))
    return [(name, coeff) for name, coeff in linear.items() if name not in blocked]


def _creates_cycle(name: str, formula: Dim, solved: Mapping[str, Dim]) -> bool:
    """Whether adding `name -> formula` introduces a dependency cycle in `solved`."""
    if isinstance(formula, int):
        return False
    seen: set[str] = set()
    stack = list(names(formula))
    while stack:
        cur = stack.pop()
        if cur == name:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        nxt = solved.get(cur)
        if nxt is not None and not isinstance(nxt, int):
            stack.extend(names(nxt))
    return False


def _solve_equality(left: Dim | int, right: Dim | int, solved: Mapping[str, Dim]) -> tuple[str, Dim] | None:
    """Solve `left == right` for one un-solved name of coefficient +-1 as a `Dim`, or None."""
    diff = _difference(left, right)
    if not isinstance(diff, PolyForm):
        return None
    candidates = _solvable_names(diff)
    if not candidates:
        return None

    preferred = [n for n in (forms.as_name(left), forms.as_name(right)) if n is not None]
    options: list[tuple[tuple[int, int, str], str, Dim]] = []
    for name, coeff in candidates:
        if name in solved:
            continue
        rhs_form = forms.sub(forms.atom(name), diff) if coeff == 1 else forms.add(diff, forms.atom(name))
        const = forms.as_constant(rhs_form)
        if const is not None:
            if const < 0:
                continue
            rhs: Dim = const
            nonneg_rank = 0
        else:
            if len(rhs_form.terms) > forms.MAX_TERMS or not forms.within(rhs_form) or forms.never_size(rhs_form):
                continue
            rhs = rhs_form
            low = forms.lower_bound(rhs_form)
            nonneg_rank = 0 if low is not None and low >= 0 else 1
        if _creates_cycle(name, rhs, solved):
            continue
        pref_rank = preferred.index(name) if name in preferred else len(preferred)
        options.append(((pref_rank, nonneg_rank, name), name, rhs))
    if not options:
        return None
    options.sort(key=lambda item: item[0])
    _, chosen_name, chosen_rhs = options[0]
    return chosen_name, chosen_rhs


def _extract_parts(condition: Condition, *, generic: bool = False) -> GuardParts:
    """Decompose `condition` into `GuardParts`."""
    if generic:
        condition = _generic(condition)
        condition, _ = _carry_pins(condition)
        condition = _tidy_guard(condition)
    if condition == FALSE:
        return GuardParts((), MappingProxyType({}), Facts(), (), FALSE)
    if condition == TRUE:
        return GuardParts((), MappingProxyType({}), Facts(), (), TRUE)

    parts = _factor_common(condition)
    parent: dict[str, str] = {}

    def find(name: str) -> str:
        while parent.get(name, name) != name:
            parent[name] = parent.get(parent[name], parent[name])
            name = parent[name]
        return name

    def union(a: str, b: str) -> None:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    solved: dict[str, Dim] = {}
    bounds = Facts()
    divides_list: list[Divides] = []
    other_list: list[Condition] = []

    for part in parts:
        if part == TRUE:
            continue
        if part == FALSE:
            return GuardParts((), MappingProxyType({}), Facts(), (), FALSE)
        if isinstance(part, Divides):
            if not part.negated:
                divides_list.append(part)
            else:
                other_list.append(part)
            continue
        if isinstance(part, Compare):
            if part.op == "==":
                pair = _two_name_equal(part.left, part.right)
                if pair is not None:
                    union(pair[0], pair[1])
                    continue
                found = _solve_equality(part.left, part.right, solved)
                if found is not None:
                    solved[found[0]] = found[1]
                    continue
                other_list.append(part)
                continue
            if part.op in ("<=", ">="):
                try:
                    added = part.as_facts(bounds)
                except Contradiction:
                    return GuardParts((), MappingProxyType({}), Facts(), (), FALSE)
                if added is not None:
                    bounds = added
                    continue
            other_list.append(part)
            continue
        other_list.append(part)

    groups: dict[str, set[str]] = {}
    for name in parent:
        groups.setdefault(find(name), set()).add(name)
    same = tuple(frozenset(members) for _, members in sorted(groups.items()) if len(members) > 1)
    divides = tuple(dict.fromkeys(divides_list))
    other = _tidy_guard(all_of(*other_list))
    return GuardParts(same=same, solved=MappingProxyType(solved), bounds=bounds, divides=divides, other=other)


def _match_expect(
    shape: Shape,
    expected: Shape,
    when: Condition,
    known: _Known,
    minted: frozenset[str],
    told: Mapping[str, int | PolyForm],
    last_step: int,
) -> Path | Open | None:
    """Constrain a finished path so its last shape equals `expected`: Path, Open, or None (dropped).

    What the facts prove adds no condition.
    """
    has_run = any(isinstance(d, Run) for d in shape) or any(isinstance(d, Run) for d in expected)
    if has_run:
        if len(shape) != len(expected):
            return Open(last_step, when, "expected shape has a run of axes")
        pairs: list[tuple[Any, Any]] = []
        for a, b in zip(shape, expected, strict=True):
            if isinstance(a, Run) and isinstance(b, Run):
                if a.name is not None and a == b:
                    continue
                return Open(last_step, when, "expected shape has a run of axes")
            if isinstance(a, Run) or isinstance(b, Run):
                return Open(last_step, when, "expected shape has a run of axes")
            pairs.append((a, b))
    else:
        if len(shape) != len(expected):
            return None
        pairs = list(zip(shape, expected, strict=True))

    checks: list[Condition] = []
    for a, b in pairs:
        if isinstance(b, AnyDim):
            continue
        if isinstance(a, AnyDim):
            return Open(last_step, when, "output size is unknown")
        if known.equal(a, b):
            continue
        # A mask's length that the facts fix is written as its value, which a guard can hold.
        checks.append(compare(a, "==", b)._substitute(told) if told else compare(a, "==", b))

    if not checks:
        return Path(when, shape)

    new_when, pins = _carry_pins(all_of(when, *checks))
    if new_when == FALSE:
        return None
    if known.where(new_when) is None:
        return None
    if fresh := _fresh_in(new_when, minted):
        return Open(last_step, when, f"expected shape depends on fresh size {', '.join(fresh)}")
    if pins:
        try:
            shape = substitute_shape(shape, pins)
        except ValueError:
            return None
    return Path(new_when, shape)


_MAX_WAYS = 8
"""The most ways that `_by_way` splits one path into."""


_MAX_TRAILS = 8
"""The most ways to write the steps' shapes that one path of `_walk` keeps."""


_PATH_LENGTH = 256
"""`_walk` stops where its paths together hold more comparisons than this many for each of `max_paths`, at least 256."""


@dataclass(frozen=True, slots=True)
class _Trail:
    """The shape of each step up to here, right wherever `when` holds."""

    when: Condition
    shapes: tuple[Shape, ...]


@dataclass(frozen=True, slots=True)
class _Route:
    """One path to the end of a chain, with the trails that `_walk` kept for it."""

    path: Path
    trails: tuple[_Trail, ...]


@dataclass(slots=True)
class _State:
    """One live path during the forward pass."""

    when: Condition
    shapes: dict[str | int, Shape]
    facts: Facts
    layouts: dict[str | int, _Held] | None = None
    trails: tuple[_Trail, ...] = ()
    node_id: int = -1
    taken: frozenset[str] = frozenset()
    """The inputs that `_taken` gives for the chain."""
    way: bool = False
    """Whether `_by_way` made this path."""


def _in_c_order(shape: Shape, offset: Dim | int = 0) -> _Laid:
    """An array of `shape` in C order. NumPy reads a size 0 as 1 in the strides it makes."""
    sizes = cast(Sizes, shape)
    strides = layout._c_order_unchecked(tuple(1 if d == 0 else d for d in sizes)).strides
    return _Laid(Layout._from_parts(sizes, strides, offset))


def _new_array(shape: Shape) -> _Laid | None:
    """An array in C order, or None where a run of axes has no layout."""
    return None if any(isinstance(d, Run) for d in shape) else _in_c_order(shape)


def _given(chain: Chain) -> dict[str | int, _Held]:
    """How each input is laid out: as the chain says, or in C order.

    `c_order((3, 2, 0))` has the strides `(0, 0, 1)`, which would stay in
    order when the axes are swapped, so it is read as a new array.
    """
    return {
        name: _Laid(chain.layouts[name])
        if name in chain.layouts and chain.layouts[name] != layout._c_order_unchecked(cast(Sizes, shape))
        else _new_array(shape)
        for name, shape in chain.inputs.items()
    }


def _is_basic_index_key(key: Any) -> bool:
    items = key if isinstance(key, tuple) else (key,)
    return all(item is None or item is Ellipsis or isinstance(item, slice) or is_scalar_int(item) for item in items)


@dataclass(frozen=True, slots=True)
class _RuleSignature:
    """Cached parameter layout and defaults for one `Rule` (excluding `facts`)."""

    rule: Rule
    positional: tuple[str, ...]
    var_positional: str | None
    named: frozenset[str]
    parameter_order: tuple[str, ...]
    required: frozenset[str]
    defaults: Mapping[str, Any]

    def bind_args(
        self, args: Sequence[Any], kwargs: Mapping[str, Any], *, partial: bool = False
    ) -> _BoundStep | None:
        """Bind positional and keyword arguments against this rule's signature.

        Returns `None` when too many positional arguments are passed, an
        argument is passed both positionally and by keyword, an unknown keyword
        argument is passed, or (unless `partial=True`) a required parameter is
        omitted.
        """
        if self.var_positional is None and len(args) > len(self.positional):
            return None
        raw: dict[str, Any] = dict(zip(self.positional, args, strict=False))
        if self.var_positional is not None and len(args) > len(self.positional):
            raw[self.var_positional] = tuple(args[len(self.positional):])
        for name, value in kwargs.items():
            if name not in self.named or name in raw:
                return None
            raw[name] = value
        if not partial and not (self.required <= raw.keys()):
            return None
        explicit = {name: raw[name] for name in self.parameter_order if name in raw}
        effective: dict[str, Any] = {}
        for name in self.parameter_order:
            if name in raw:
                effective[name] = raw[name]
            elif name == self.var_positional:
                effective[name] = ()
            elif name in self.defaults:
                effective[name] = self.defaults[name]
        return _BoundStep(self, MappingProxyType(explicit), MappingProxyType(effective))

    def bind(self, step: Step, *, partial: bool = False) -> _BoundStep | None:
        """Bind `step`'s arguments against this rule's signature, or return `None` if invalid."""
        if step.rule is not self.rule:
            return None
        return self.bind_args(step.args, step.kwargs, partial=partial)


@dataclass(frozen=True, slots=True)
class _BoundStep:
    """A `Step` bound against its `_RuleSignature`.

    Attributes:
        signature: The `_RuleSignature` of the step's rule.
        explicit: Arguments passed by the caller, keyed by parameter name in
            signature order.
        effective: Arguments with signature defaults (and `()` for an omitted
            `*varargs` parameter) applied, in signature order.
    """

    signature: _RuleSignature
    explicit: Mapping[str, Any]
    effective: Mapping[str, Any]

    @property
    def defaults(self) -> Mapping[str, Any]:
        """The signature's parameter defaults, keyed by parameter name."""
        return self.signature.defaults

    @property
    def complete(self) -> bool:
        """Whether every required parameter of the rule was supplied."""
        return self.signature.required <= self.explicit.keys()


@functools.cache
def _rule_signature(rule: Rule) -> _RuleSignature:
    """Return the cached `_RuleSignature` of `rule`."""
    params = [param for param in inspect.signature(_SHAPE_RULES[rule]).parameters.values() if param.name != "facts"]
    positional = tuple(p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD)
    var_positional = next((p.name for p in params if p.kind is inspect.Parameter.VAR_POSITIONAL), None)
    named = frozenset(p.name for p in params if p.kind is not inspect.Parameter.VAR_POSITIONAL)
    parameter_order = tuple(p.name for p in params)
    required = frozenset(
        p.name for p in params
        if p.kind is not inspect.Parameter.VAR_POSITIONAL and p.default is inspect.Parameter.empty
    )
    defaults = MappingProxyType({
        p.name: p.default for p in params
        if p.kind is not inspect.Parameter.VAR_POSITIONAL and p.default is not inspect.Parameter.empty
    })
    return _RuleSignature(rule, positional, var_positional, named, parameter_order, required, defaults)


def _bind_step(step: Step, *, partial: bool = False) -> _BoundStep | None:
    """Bind `step`'s arguments against its rule's `_RuleSignature`, or return `None` if invalid."""
    return _rule_signature(step.rule).bind(step, partial=partial)


def _replace_fields(step: Step, *updates: tuple[str, Any]) -> Step:
    """Return a copy of `step` with `updates` preserving positional/keyword style."""
    args = list(step.args)
    kwargs = dict(step.kwargs)
    order = _rule_signature(step.rule).positional
    for name, value in updates:
        if name in kwargs:
            kwargs[name] = value
        elif name in order and order.index(name) < len(args):
            args[order.index(name)] = value
        else:
            kwargs[name] = value
    return Step(step.rule, *args, **kwargs)


def _argument(step: Step, name: str, default: Any = None) -> Any:
    """Read a step argument positionally or by keyword."""
    if name in step.kwargs:
        return step.kwargs[name]
    order = _rule_signature(step.rule).positional
    if name in order:
        idx = order.index(name)
        if idx < len(step.args):
            return step.args[idx]
    return default


def _viewed(step: Step, state: _State) -> _Held:
    """What the operand of a view step is, or None where it is a shape written out with a run of axes."""
    assert state.layouts is not None
    first = _argument(step, "shape", ())
    operand = state.layouts[first.to] if isinstance(first, Ref) else _new_array(as_shape(first))
    if isinstance(operand, _Unlaid) and step.rule in _RESHAPES and _empty(operand.shape, state.facts):
        # NumPy keeps the buffer of an array with no elements, whatever its strides.
        return _Laid(layout._c_order_unchecked(cast(Sizes, operand.shape)), unsure=True)
    return operand


def _empty(shape: Shape, facts: Facts) -> bool:
    """Whether an array of `shape`, with no run of axes, is proven to have no elements."""
    return not any(isinstance(d, Run) for d in shape) and any(equal(cast(Dim, d), 0, facts) for d in shape)


def _view_step(
    step: Step, state: _State
) -> tuple[bool, Outcome[Any] | None]:
    """Run a view step through `shaperules.layout` when `no_copy=True`.

    Returns `(handled, answer)`: `handled=False` when the step is not a layout
    view (e.g. advanced indexing, which copies and uses the shape rule);
    `answer=None` when the operand layout has a run of axes.
    """
    if step.rule not in _VIEW_RULES or not (step.args or "shape" in step.kwargs):
        return False, None
    if step.rule is Rule.INDEX and not _is_basic_index_key(_argument(step, "key")):
        return False, None
    operand = _viewed(step, state)
    if operand is None:
        return True, None
    if isinstance(operand, _Laid):
        raw_args = step.args[1:]
        raw_kwargs = {key: value for key, value in step.kwargs.items() if step.args or key != "shape"}
        args = tuple(_resolve(arg, state.shapes) for arg in raw_args)
        kwargs = {key: _resolve(value, state.shapes) for key, value in raw_kwargs.items()}
        wide = _wide_ids((raw_args, *raw_kwargs.values()), state.shapes, state.taken)
        with _allow_wide_shapes(wide):
            return True, getattr(layout, step.rule.value)(operand.layout, *args, **kwargs, facts=state.facts)
    if step.rule in (Rule.RESHAPE, Rule.RAVEL):
        if isinstance(operand, _Unlaid):
            if step.rule is Rule.RESHAPE and _any_order(step, state, operand.shape):
                # The shape rule answers, and `_unlaid` keeps what is known of the order.
                return False, None
            return True, Unknown(f"{step.rule} may copy: {operand.reason}")
        if operand.maybe:
            return True, Unknown(f"{step.rule} of a result that may be a NumPy scalar, which has no buffer to keep")
        return True, refused("reshape-copies", f"{step.rule} copies a NumPy scalar")
    # A view, or a scalar given back: the shape rule answers, and `_held` says what is known of the result.
    return False, None


def _any_order(step: Step, state: _State, shape: Shape) -> bool:
    """Whether a `reshape` of an array of `shape` is proven a view for every layout: it joins no two axes.

    So it is where each axis longer than 1 becomes axes of its own whose
    product is its size. `(b, t, k)` to `(b, 1, t, k)` and to
    `(b, t, k//2, 2)` do so at every size, also where `b` is 1.
    """
    raw_newshape = _argument(step, "newshape")
    wide = (id(shape), *_wide_ids(raw_newshape, state.shapes, state.taken))
    with _allow_wide_shapes(wide):
        answer = reshaping.reshape(shape, _resolve(raw_newshape, state.shapes), facts=state.facts)
    if isinstance(answer, Known):
        return _joins_none(shape, answer.value, state.facts)
    if not isinstance(answer, Unknown) or answer.cases is None or len(answer.cases.splits) > 1:
        return False
    # The rule may need a condition, as for the `-1` of `(b, -1)`: each shape it then gives must join none.
    for case in answer.cases.expanded():
        if isinstance(case.then, Unknown):
            return False
        if isinstance(case.then, Known):
            pins = _carry_pins(case.when)[1]
            try:
                known = case.when.facts_part(state.facts)
                old, new = substitute_shape(shape, pins), substitute_shape(case.then.value, pins)
            except ValueError:
                continue
            if not _joins_none(old, new, known):
                return False
    return True


def _joins_none(old: Shape, new: Shape, facts: Facts) -> bool:
    """Whether each axis of `old` is proven the product of axes of `new` of its own, in order, at every size."""
    if any(isinstance(size, (Run, AnyDim)) for size in (*old, *new)):
        return False
    left = [cast(Dim, size) for size in new if not equal(cast(Dim, size), 1, facts)]
    for size in (cast(Dim, size) for size in old if not equal(cast(Dim, size), 1, facts)):
        product: Dim = 1
        while not equal(product, size, facts):
            if not left:
                return False
            product = mul(product, left.pop(0))
    return not left


def _extract_layout_outcome(value: Any, step: Step, state: _State) -> _Held:
    """What a `Known` layout-rule value says of the result, or None if it copied.

    An index that takes every axis with an integer, with no `...`, gives a
    NumPy scalar: `x[0]` of 1-d `x`.
    """
    operand = _viewed(step, state)
    assert isinstance(operand, _Laid)
    if isinstance(value, Reshaped):
        if not value.view:
            return None
        value = value.layout
    assert isinstance(value, Layout)
    if step.rule in _RESHAPES:
        return _reshaped(step, operand, value, state.facts)
    if not value.shape and _gives_scalar(step, state):
        return _SCALAR
    return _Laid(value, operand.unsure or _steps_to_nothing(step, value.shape, state.facts))


def _steps_to_nothing(step: Step, shape: Shape, facts: Facts) -> bool:
    """Whether a slice of an index of result `shape` may cut an axis to nothing with a step.

    NumPy then leaves the stride of the axis as it is, where the layout has
    it times the step: `x[0:0][::2]` has the strides of `x`.
    """
    if step.rule is not Rule.INDEX:
        return False
    key = _argument(step, "key")
    steps = [item.step for item in (key if isinstance(key, tuple) else (key,)) if isinstance(item, slice)]
    return any(by not in (None, 1) for by in steps) and not all(at_least(cast(Dim, size), 1, facts) for size in shape)


def _reshaped(step: Step, operand: _Laid, made: Layout, facts: Facts) -> _Laid:
    """The result of a step of `_RESHAPES` that gives the layout `made`.

    NumPy gives an array with no elements new strides, in C order, unless
    the new shape is written out in full and is the one it has: the array
    then keeps its strides.
    """
    old = operand.layout
    asked = _argument(step, "newshape")
    pairs = list(zip(made.shape, old.shape, strict=False))
    may_keep = (
        step.rule is not Rule.RAVEL
        and len(made.shape) == len(old.shape)
        and -1 not in (asked if isinstance(asked, (tuple, list)) else (asked,))
        and not any(unequal(new, size, facts) for new, size in pairs)
    )
    if may_keep and all(equal(new, size, facts) for new, size in pairs):
        return _Laid(Layout._from_parts(made.shape, old.strides, made.offset), operand.unsure)
    renewed = _in_c_order(made.shape, made.offset)
    if _c_laid(operand, facts) and (not may_keep or old.strides == _in_c_order(old.shape).layout.strides):
        return renewed
    if all(at_least(size, 1, facts) for size in old.shape):
        return _Laid(made)
    if not may_keep and _empty(operand.shape, facts):
        return renewed
    return _Laid(made, unsure=True)


def _gives_scalar(step: Step, state: _State) -> bool:
    """Whether NumPy may give a NumPy scalar for this step where its result has no axes."""
    if step.rule in _SCALAR_RULES or step.rule in (Rule.BROADCAST, Rule.FUNCTION_SHAPE):
        return True
    if step.rule is Rule.INDEX:
        key = _argument(step, "key")
        return all(item is not Ellipsis for item in (key if isinstance(key, tuple) else (key,)))
    return step.rule in _SCALAR_KEEPING and isinstance(_viewed(step, state), _Scalar)


def _may_give_array(step: Step, state: _State) -> bool:
    """Whether a step that may give a NumPy scalar (`_gives_scalar`) may give an array with no axes too."""
    if step.rule in (Rule.BROADCAST, Rule.FUNCTION_SHAPE):
        return True
    if step.rule is Rule.REDUCE_SHAPE:
        return _argument(step, "name") in _ARRAY_KEEPING and bool(_argument(step, "keepdims"))
    if step.rule is Rule.REDUCE:
        # It stands for `numpy.median` too, but not where it needs elements, as `max` does.
        return bool(_argument(step, "keepdims")) and not step.kwargs.get("needs_elements")
    if step.rule in _SCALAR_KEEPING:
        operand = _viewed(step, state)
        return isinstance(operand, _Scalar) and operand.maybe
    return False


def _held(step: Step, state: _State, shape: Shape) -> _Held:
    """What `no_copy=True` follows of the result of a step the shape rule answered.

    C order, a NumPy scalar, or a layout it does not know where NumPy may
    give one not in C order.
    """
    if not shape:
        if _gives_scalar(step, state):
            return _Scalar(maybe=True) if _may_give_array(step, state) else _SCALAR
        return _new_array(shape)
    return _unlaid(step, state, shape) or _new_array(shape)


_LIKE_THE_INDEX = (
    "an advanced index that leaves no axis longer than 1 lays out its result like its index arrays, and one of them "
    "may not be in C order"
)


def _index_ordered(key: Any, shape: Shape, facts: Facts) -> Condition:
    """Where NumPy gives C order for an advanced index of result `shape` that `_unlaid` finds no fault with (#350).

    An `IntArray` does not say how the array is laid out: `x[ids.T]` of 1-d
    `x` has the order of `ids.T`. NumPy makes the result in C order whatever
    the index arrays are where the axes the key leaves hold a number of
    elements other than 1. Where they hold one, it lays the result out like
    the index arrays (`order="K"`). An array with one axis longer than 1 at
    most does not change the order then, and neither do a mask, an integer
    and a list written in the key.
    """
    items = [indexing._item(item) for item in (key if isinstance(key, tuple) else (key,))]
    # A list in the key has one axis.
    unknown = [item.shape for item in items if isinstance(item, indexing.IntArray) and len(item.shape) > 1]
    if not unknown:
        return TRUE
    # Only a `None` comes before the first advanced item here, since `_unlaid` faults the other keys. The axes of the
    # index arrays stand there, or in front where the advanced items are apart.
    rank = max(map(len, unknown))
    before = next(at for at, item in enumerate(items) if item is not None)
    after = items[before:]
    while after and (after[-1] is None or after[-1] is Ellipsis or isinstance(after[-1], slice)):
        after.pop()
    apart = any(item is None or item is Ellipsis or isinstance(item, slice) for item in after)
    left = shape[rank:] if apart else shape[before + rank:]
    if any(isinstance(size, (Run, AnyDim)) for sizes in (shape, *unknown) for size in sizes):
        return FALSE

    def is_one(size: Dim | Run) -> Condition:
        value = cast(Dim, size)
        return TRUE if equal(value, 1, facts) else FALSE if unequal(value, 1, facts) else compare(value, "==", 1)

    one_long = (
        any_of(*(all_of(*map(is_one, (*sizes[:at], *sizes[at + 1:]))) for at in range(len(sizes)))) for sizes in unknown
    )
    return any_of(*(negate(is_one(size)) for size in left), all_of(*one_long))


def _positive_constants(facts: Facts) -> Facts:
    """The facts that pin a name to a positive integer constant `k >= 1`."""
    pinned = [(who, value) for who, value in facts._fixed.items() if type(value) is int and value >= 1]
    if not pinned:
        return Facts()
    known = Facts()
    for who, value in pinned:
        known = known.equal(forms.atom(who), value)
    return known


def _c_laid(held: _Held, facts: Facts) -> bool:
    """Whether the strides of a value are known to be those of C order, or it is a NumPy scalar, which has none.

    `layout.c_contiguous` asks less: it holds for every array with no
    elements, but NumPy lays out a new array by the strides of such an
    operand too. `x[..., 0:0].sum(-1)` has elements, in the order of `x`.
    """
    if isinstance(held, _Scalar):
        return True
    if not isinstance(held, _Laid):
        return False
    axes = [
        (size, stride) for size, stride in zip(held.layout.shape, held.layout.strides, strict=True)
        if not equal(size, 1, facts)
    ]
    full = all(at_least(size, 1, facts) for size, _ in axes)
    if held.unsure and not full and len(axes) > 1:
        return False
    # Where a size may be 0, `b*c == c` may hold for `c == 0` alone, and the strides are then not these products.
    # A name pinned to a positive integer acts like a literal in the shape and cannot make a 0-only equality.
    known = facts if full else _positive_constants(facts)
    # Where a size is 0 the strides are still those of the array it was cut from: each at least the one after it.
    empty = any(size == 0 for size, _ in axes)
    step: Dim | int = 1
    least: Dim | int = 1
    for size, stride in reversed(axes):
        if not equal(stride, step, known) and not (
            empty and never_negative(sub(least, 1), facts) and never_negative(sub(stride, least), facts)
        ):
            return False
        step, least = stride if size == 0 else mul(stride, size), stride
    return True


def _is_new(step: Step) -> bool:
    """Whether the result of a step that is not of `_STRIDED_RULES` is a new array, not a view of its operand."""
    if step.rule is Rule.INDEX:
        # An `IntArray` with no axes may stand for a NumPy integer, which gives a view.
        key = _argument(step, "key")
        items = key if isinstance(key, tuple) else (key,)
        return not _is_basic_index_key(tuple(0 if item == indexing.IntArray(()) else item for item in items))
    # `numpy.diff` gives its operand back for `n=0`.
    return step.rule not in _VIEW_RULES and not (step.rule is Rule.DIFF and _argument(step, "n", 1) == 0)


def _one_long(shape: Shape, facts: Facts) -> bool:
    """Whether at most one axis of `shape` is not proven of size 1."""
    if any(isinstance(size, (Run, AnyDim)) for size in shape):
        return False
    return sum(not equal(cast(Dim, size), 1, facts) for size in shape) <= 1


def _unlaid(step: Step, state: _State, shape: Shape) -> _Unlaid | None:
    """The result of a step the shape rule answered where it may not be in C order, or None where it is."""
    assert state.layouts is not None
    held = state.layouts
    refs = list(_refs((step.args, *step.kwargs.values())))
    if step.rule in _C_ORDER_RULES:
        return None
    if step.rule in (Rule.DOT, Rule.INNER) and all(state.shapes[ref.to] for ref in refs):
        return None
    if step.rule in _STRIDED_RULES:
        return _Unlaid(f"{step.rule} may give an array not in C order", shape)
    if _is_new(step) and _one_long(shape, state.facts):
        # NumPy packs a new array, and one axis has no order to take from the operands.
        return None
    if step.rule in _VIEW_RULES:
        first = _viewed(step, state)
        if step.rule is Rule.INDEX and not isinstance(first, _Unlaid):
            # An advanced index: a new array. `x[:, [0, 1]]` puts the axes before the index first, so it may not be in
            # C order unless the first item that is not None is an index array or an integer.
            key = _argument(step, "key")
            items = [item for item in (key if isinstance(key, tuple) else (key,)) if item is not None]
            leading = not items or not (isinstance(items[0], slice) or items[0] is Ellipsis)
            if not leading or not _c_laid(first, state.facts):
                return _Unlaid("an advanced index may give an array not in C order", shape)
            ordered = _index_ordered(key, shape, state.facts)
            return None if ordered == TRUE else _Unlaid(_LIKE_THE_INDEX, shape, ordered)
        if not isinstance(first, _Unlaid):
            return None
        # These keep C order, and the others may not.
        return _Unlaid(first.reason, shape, first.unless if step.rule in _ORDER_KEEPING else FALSE)
    ordered = all_of(*(
        TRUE if _c_laid(lay, state.facts) else lay.unless if isinstance(lay, _Unlaid) else FALSE
        for lay in (held[ref.to] for ref in refs)
    ))
    if ordered == TRUE:
        return None
    return _Unlaid(
        f"{step.rule} lays out its result like its operands (NumPy's order \"K\"), and an operand may not be "
        "C-contiguous",
        shape,
        ordered,
    )


def _given_by(
    chain: Chain, index: int, facts: Facts | None, lookup: Callable[[Rule], Callable[..., Outcome[Any]]]
) -> _Source:
    """What NumPy gives for the step at `index` of a chain in which it, and every step it reads, is `Known`.

    It is followed as under `no_copy=True`, but here a `reshape` or `ravel`
    of the chain may copy: its result is then a new array in C order.
    """
    needed = {index}
    for at in range(index, -1, -1):
        if at in needed:
            step = chain.steps[at]
            needed.update(ref.to for ref in _refs((step.args, *step.kwargs.values())) if isinstance(ref.to, int))
    layouts = _given(chain)
    shapes: dict[str | int, Shape] = {name: shape for name, shape in chain.inputs.items()}
    state = _State(TRUE, shapes, Facts() if facts is None else facts, layouts)
    for at in sorted(needed):
        step = chain.steps[at]
        args, kwargs = step._resolve_args(state.shapes)
        with _allow_wide_shapes(step._wide_ids(state.shapes)):
            answer = lookup(step.rule)(*args, **kwargs, facts=state.facts)
        if not isinstance(answer, Known):
            return _Unlaid(f"the shape {step.rule} gives is not proven", ())
        state.shapes[at] = answer.value
        layouts[at] = _kept_or_copied(step, state, answer.value)
    held = layouts[index]
    return held.layout if isinstance(held, _Laid) else held


def _kept_or_copied(step: Step, state: _State, shape: Shape) -> _Held:
    """What NumPy gives for a step of result `shape`, where a `reshape` or `ravel` may copy."""
    new = _new_array(shape)
    if new is None:
        return None
    handled, answer = _view_step(step, state)
    if not handled:
        return _held(step, state, shape)
    if step.rule is Rule.RAVEL:
        # A view of stride 1 or a copy: C order either way.
        return new
    operand = _viewed(step, state)
    if isinstance(operand, _Scalar):
        # `reshape` to no axes gives a scalar back. Any other result has axes of size 1 alone.
        return new if shape else operand
    if isinstance(answer, Known):
        made = _extract_layout_outcome(answer.value, step, state)
        # None is a copy.
        return new if made is None else made
    if not shape:
        if step.rule is Rule.RESHAPE:
            return new
        return _SCALAR if _gives_scalar(step, state) else _Scalar(maybe=True)
    return _Unlaid(answer.reason if isinstance(answer, Unknown) else "layout does not support runs of axes", shape)


_Met: TypeAlias = tuple[Condition, tuple[Shape, ...], "tuple[_Held, ...] | None", tuple[_Trail, ...], int]
"""One of the paths that meet after a step, `(when, shapes, layouts, trails, parent_id)`."""


def _by_order(
    chain: Chain, index: int, state: _State, facts: Facts, minted: frozenset[str]
) -> list[_State]:
    """The path before the step at `index`, split where its operand is in C order on a part of it (`_Unlaid.unless`).

    A path is split only where a view reads such an array and a `reshape` or
    `ravel` comes then or later, so several of them joined into one split it
    once. A view that keeps C order, and is proven for every order, passes
    the condition on (`_ORDER_KEEPING`), so it splits nothing. Where only
    views follow, that part takes in the arrays with no elements too, whose
    strides do not matter to them (`_Laid.unsure`).
    """
    step, later = chain.steps[index], [step.rule for step in chain.steps[index:]]
    first = _argument(step, "shape")
    if step.rule not in _VIEW_RULES or state.layouts is None or not isinstance(first, Ref):
        return [state]
    held = state.layouts[first.to]
    if not isinstance(held, _Unlaid) or held.unless == FALSE or not {Rule.RESHAPE, Rule.RAVEL} & set(later):
        return [state]
    if step.rule in _ORDER_KEEPING and (step.rule is not Rule.RESHAPE or _any_order(step, state, held.shape)):
        return [state]
    if any(isinstance(size, (Run, AnyDim)) for size in held.shape) or _fresh_in(held.unless, minted):
        return [state]
    sizes = [cast(Dim, size) for size in held.shape if not at_least(cast(Dim, size), 1, state.facts)]
    ordered, laid = held.unless, _new_array(held.shape)
    if sizes and all(rule in _VIEW_RULES for rule in later):
        ordered = any_of(ordered, *(compare(size, "==", 0) for size in sizes))
        laid = _Laid(layout._c_order_unchecked(cast(Sizes, held.shape)), unsure=True)
    split: list[_State] = []
    for part, lay in ((ordered, laid), (_opposite(ordered), _Unlaid(held.reason, held.shape))):
        when = all_of(state.when, part)
        if when == FALSE:
            continue
        try:
            known = when.facts_part(facts)
        except Contradiction:
            continue
        layouts = {**state.layouts, first.to: lay}
        split.append(_State(when, state.shapes, known, layouts, state.trails, taken=state.taken))
    return split


def _ask(
    step: Step, dialect: Dialect | None, state: _State, no_copy: bool
) -> tuple[bool, Outcome[Any] | None]:
    """The answer to a step on one path, and whether `_view_step` gave it: None where it has none, for a run of axes."""
    if no_copy:
        handled, answer = _view_step(step, state)
        if handled:
            return True, answer
    return False, step._call(dialect, state.shapes, state.facts, state.taken)


def _cases_of(answer: Unknown[Any], budget: LayoutBudget | None) -> Cases | str:
    """The cases of an open answer, worked out within `budget` where one is given, or why it has none."""
    if budget is not None and callable(answer._cases):
        if budget.exhausted():
            return layout._RAN_OUT
        token = LAYOUT_BUDGET.set(budget)
        try:
            cases = answer.cases
        finally:
            LAYOUT_BUDGET.reset(token)
    else:
        cases = answer.cases
    if cases is not None:
        return cases
    return answer._cases if isinstance(answer._cases, str) else answer.reason


def _settles(answer: Outcome[Any] | None, budget: LayoutBudget | None) -> bool:
    """Whether a path can go on from an answer: it is no open one without cases."""
    if isinstance(answer, Unknown):
        return not isinstance(_cases_of(answer, budget), str)
    return answer is not None


def _by_way(state: _State, known: _Known) -> list[_State]:
    """A path whose condition holds an "or", split into the ways it joins, each with the sizes it pins put in.

    `n == 1 or 2*b == n` gives a rule no equality to use, so a `reshape` that each of the two answers is open on the
    whole path. Empty where there is one way only, or more than `_MAX_WAYS`.
    """
    ways = known.ways(state.when)
    if not 1 < len(ways) <= _MAX_WAYS:
        return []
    split: list[_State] = []
    for way in dict.fromkeys(ways):
        when, pins = _carry_pins(way)
        facts = None if when == FALSE else known.where(when)
        if facts is None:
            continue
        shapes, layouts = state.shapes, state.layouts
        trails = [_narrowed(trail, way, None, known) for trail in state.trails]
        if pins:
            try:
                shapes = {key: substitute_shape(shape, pins) for key, shape in shapes.items()}
                if layouts is not None:
                    layouts = {key: None if held is None else held._substitute(pins) for key, held in layouts.items()}
            except ValueError:
                # A size falls below 0 there, so no sizes take this way.
                continue
        kept = tuple(trail for trail in trails if trail is not None)
        split.append(_State(when, shapes, facts, layouts, kept, taken=state.taken, way=True))
    return split


class _Known:
    """The facts under each condition met: `facts` and what the condition adds, each worked out once.

    They depend on the condition and `facts` alone. The trails of a path are
    compared pair by pair, so the same condition comes back many times.
    """

    __slots__ = ("facts", "_equal", "_held", "_joined", "_light", "_ways")

    def __init__(self, facts: Facts) -> None:
        self.facts = facts
        self._equal: dict[tuple[Dim, Dim], bool] = {}
        self._held: dict[Condition, Facts | None] = {}
        self._joined: dict[Condition, _Joined] = {TRUE: _Joined({}, frozenset(), 1)}
        self._light: dict[Condition, Facts | None] = {}
        self._ways: dict[tuple[Condition, frozenset[str]], tuple[Condition, ...]] = {}

    def where(self, when: Condition) -> Facts | None:
        """The facts where `when` holds, or None where they contradict it."""
        if when not in self._held:
            try:
                self._held[when] = when.facts_part(self.facts)
            except Contradiction:
                self._held[when] = None
        return self._held[when]

    def narrowed(self, when: Condition, more: Condition) -> tuple[Condition, dict[str, int]]:
        """`_carry_pins` of `when` and `more`: the condition, and the names it fixes to one integer.

        The conditions of a path grow by one step after another, so where `when` is one of them only what `more`
        adds is worked out.
        """
        joined = self._joined.get(when)
        grown = None if joined is None else _grown(when, joined, more)
        if grown is None:
            out, pins = _carry_pins(all_of(when, more))
            if out != FALSE and out not in self._joined:
                self._joined[out] = _Joined.of(out, pins)
            return out, pins
        out, joined = grown
        if out == FALSE:
            return out, {}
        self._joined[out] = joined
        if when in self._held and all(isinstance(part, AnyOf) for part in _clause_parts(more)):
            # No part that is new becomes a fact.
            self._held.setdefault(out, self._held[when])
        return out, joined.pins

    def comparisons(self, when: Condition) -> int:
        """`_comparisons` of `when`."""
        joined = self._joined.get(when)
        return _comparisons(when) if joined is None else joined.count

    def where_light(self, when: Condition) -> Facts | None:
        """The facts where `when` holds without the Z3 unique-value search, or None where they contradict it."""
        if when in self._held:
            return self._held[when]
        if when not in self._light:
            token = _CHECK_UNIQUE.set(False)
            try:
                self._light[when] = when.facts_part(self.facts)
            except Contradiction:
                self._light[when] = None
            finally:
                _CHECK_UNIQUE.reset(token)
        return self._light[when]

    def equal(self, a: Dim, b: Dim) -> bool:
        """Whether the facts prove two sizes equal, with no condition added."""
        if (a, b) not in self._equal:
            self._equal[a, b] = equal(a, b, self.facts)
        return self._equal[a, b]

    def ways(self, when: Condition, focus: frozenset[str] = frozenset()) -> tuple[Condition, ...]:
        """The cases of `when` (`_ways`)."""
        key = (when, focus)
        if key not in self._ways:
            self._ways[key] = _ways(when, focus=focus)
        return self._ways[key]


def _writes(shapes: tuple[Shape, ...], trail: _Trail, known: _Known) -> bool:
    """Whether `shapes` are proven the shapes of `trail` too, wherever its condition holds."""
    pairs = dict.fromkeys(
        (ours, theirs)
        for one, two in zip(shapes, trail.shapes, strict=True) if one != two
        for ours, theirs in itertools.zip_longest(one, two) if ours != theirs
    )
    focus = frozenset(
        name
        for pair in pairs
        for side in pair
        if isinstance(side, PolyForm)
        for name in forms.names(side)
    )
    for way in known.ways(trail.when, focus) if pairs else ():
        facts = known.where(way)
        if facts is not None and not all(
            isinstance(ours, (int, PolyForm)) and isinstance(theirs, (int, PolyForm)) and equal(ours, theirs, facts)
            for ours, theirs in pairs
        ):
            return False
    return True


def _joined(paths: Sequence[tuple[_Trail, ...]], known: _Known) -> tuple[_Trail, ...]:
    """The trails of paths that became one: two trails are one where the shapes of either are right for both.

    So `(n, h)` where `h != 1` takes in `(n, 1)` where `h == 1`, and a chain does not split in two at each such step.
    """
    if len(paths) == 1:
        return paths[0]
    groups: list[list[_Trail]] = []
    for new in itertools.chain.from_iterable(paths):
        for group in groups:
            # Every trail of a group has the shapes that are right for all of it.
            if _writes(group[0].shapes, new, known):
                group.append(_Trail(new.when, group[0].shapes))
                break
            if all(_writes(new.shapes, old, known) for old in group):
                group[:] = [*(_Trail(old.when, new.shapes) for old in group), new]
                break
        else:
            if len(groups) < _MAX_TRAILS:
                groups.append([new])
    return tuple(_Trail(_either(*(trail.when for trail in group)), group[0].shapes) for group in groups)


def _narrowed(trail: _Trail, case: Condition, shape: Shape | None, known: _Known) -> _Trail | None:
    """A trail one step on, by a case that gives `shape` (None for no step), or None where the case is not met on it."""
    when, pins = known.narrowed(trail.when, case)
    if when == FALSE:
        return None
    try:
        if known.where(when) is None:
            return None
        shapes = trail.shapes if shape is None else (*trail.shapes, shape)
        return _Trail(when, tuple(_with_pins(one, pins) for one in shapes) if pins else shapes)
    except ValueError:
        # A size falls below 0 there.
        return None


def _past_limits(dialect: Dialect | None, step: Step, state: _State, shape: Shape, facts: Facts) -> bool:
    """Whether the limits of `dialect` refuse a step whose result has `shape`.

    Its rules hold only a `Known` answer to them, not the cases of an
    `Unknown`, and the functions of `shaperules.layout` know no limits (#306).
    """
    if dialect is None or dialect._limited is None:
        return False
    args, kwargs = step._resolve_args(state.shapes)
    return isinstance(dialect._apply_limit(step.rule, Known(shape), args, kwargs, facts), Refused)


def _walk(
    chain: Chain,
    facts: Facts | None,
    expect: ShapeLike | str | None,
    max_paths: int,
    dialect: Any | None,
    no_copy: bool = False,
    keep_shapes: bool = False,
    known: _Known | None = None,
    unknown: frozenset[str] | None = None,
    budget: LayoutBudget | None = None,
) -> tuple[list[_Route], list[Open]]:
    routes, opened, _ = _walk_with_guard(
        chain, facts, expect, max_paths, dialect, no_copy, keep_shapes, known, unknown, budget
    )
    return routes, opened


def _walk_with_guard(
    chain: Chain,
    facts: Facts | None,
    expect: ShapeLike | str | None,
    max_paths: int,
    dialect: Any | None,
    no_copy: bool = False,
    keep_shapes: bool = False,
    known: _Known | None = None,
    unknown: frozenset[str] | None = None,
    budget: LayoutBudget | None = None,
    by_way: bool = True,
) -> tuple[list[_Route], list[Open], Condition | None]:
    """Follow the chain forward: the paths that reach the end, and those left open.

    Paths are merged where the shapes still needed agree. With `keep_shapes`
    each path also carries its trails: the shapes of every step, those no
    later step reads among them, each under a condition of its own. Trails
    never split a path, so the paths are the same with and without them.
    Each step is asked through the rules of `dialect`, NumPy's for None, and
    a path ends where the limits of `dialect` refuse the shape it gives.
    `known` keeps what `facts` give under each condition, for several walks.
    `unknown` holds the lengths of masks (`_minted`) of the whole chain, where
    `chain` is the end of one and the shapes of its first steps are its inputs.
    With `by_way` a path left open is split where that helps (`_by_way`).
    Where the walk then runs out of room it is made again without, so a split
    never costs a path that was followed to the end.
    """
    if facts is None:
        base_facts = Facts()
    elif isinstance(facts, Facts):
        base_facts = facts
    else:
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if max_paths < 1 or max_paths > MAX_PATHS:
        raise ValueError(f"max_paths must be between 1 and {MAX_PATHS}, not {max_paths}")
    if known is None:
        known = _Known(base_facts)
    expected = None if expect is None else as_shape(expect)

    minted = _minted(chain)
    if unknown is None:
        unknown = minted
    minted &= unknown
    told = _told(unknown, base_facts)
    live_keys_by_step = _live_after(chain.steps)
    initial_shapes: dict[str | int, Shape] = {k: v for k, v in chain.inputs.items()}
    initial_layouts = _given(chain) if no_copy else None
    first_trails = (_Trail(TRUE, ()),) if keep_shapes else ()
    taken = _taken(chain)
    track_guards = expected is None
    node_when: list[Condition] = [TRUE]
    clean_edges: list[tuple[int, tuple[int, ...]]] = []
    incoming: dict[int, list[tuple[int, bool]]] = {0: []}
    paths: list[_State] = [
        _State(TRUE, initial_shapes, base_facts, initial_layouts, first_trails, 0 if track_guards else -1, taken)
    ]
    opened: list[Open] = []
    ways_tried = False
    walk_budget: LayoutBudget | None = (
        LayoutBudget(_WALK_LAYOUT_BUDGET, layout._RAN_OUT, parent=budget) if no_copy else None
    )
    longest = _PATH_LENGTH * max(256, max_paths)
    last_step = len(chain.steps) - 1

    for step_index, step in enumerate(chain.steps):
        if not paths:
            break
        live_keys = live_keys_by_step[step_index]
        merged: dict[tuple[Any, ...], list[_Met]] = {}
        bucket_ids: dict[tuple[Any, ...], int] = {}
        step_open: list[Open] = []
        overflow = False

        track_layouts = step_index < last_step
        if no_copy:
            expanded_paths: list[_State] = []
            for state in paths:
                parts = _by_order(chain, step_index, state, base_facts, minted)
                if not track_guards or (len(parts) == 1 and parts[0] is state):
                    expanded_paths.extend(parts)
                    continue
                part_ids: list[int] = []
                for part in parts:
                    pid = len(node_when)
                    node_when.append(part.when)
                    incoming[pid] = [(state.node_id, True)]
                    part.node_id = pid
                    part_ids.append(pid)
                    expanded_paths.append(part)
                if part_ids:
                    clean_edges.append((state.node_id, tuple(part_ids)))
            paths = expanded_paths

        def record(
            when: Condition,
            shapes_tuple: tuple[Shape, ...],
            layouts_tuple: tuple[_Held, ...] | None,
            trails: tuple[_Trail, ...],
            parent_id: int,
            *,
            _merged: dict[tuple[Any, ...], list[_Met]] = merged,
            _bucket_ids: dict[tuple[Any, ...], int] = bucket_ids,
            _track: bool = track_layouts,
            _track_guards: bool = track_guards,
        ) -> tuple[bool, int]:
            merge_key: tuple[Any, ...] = (
                tuple(
                    lay if lay is not None else sh
                    for sh, lay in zip(shapes_tuple, layouts_tuple, strict=True)
                )
                if layouts_tuple is not None and _track
                else shapes_tuple
            )
            if _track_guards:
                bid = _bucket_ids.get(merge_key)
                if bid is None:
                    bid = len(node_when)
                    node_when.append(when)
                    incoming[bid] = []
                    _bucket_ids[merge_key] = bid
            else:
                bid = -1
            _merged.setdefault(merge_key, []).append((when, shapes_tuple, layouts_tuple, trails, parent_id))
            return len(_merged) > max_paths, bid

        # A path split by `_by_way` was asked already, to see whether that settles it.
        asked: deque[tuple[_State, tuple[bool, Outcome[Any] | None] | None]] = deque((state, None) for state in paths)
        while asked:
            state, told_before = asked.popleft()
            handled_view, answer = told_before or _ask(step, dialect, state, no_copy)
            if answer is None:
                step_open.append(Open(step_index, state.when, "layout does not support runs of axes"))
                continue

            if isinstance(answer, Refused):
                continue
            if isinstance(answer, Known):
                pins = state.when.pins()
                if handled_view:
                    result_lay = _extract_layout_outcome(answer.value, step, state)
                    if result_lay is None:
                        continue
                    if pins:
                        try:
                            result_lay = result_lay._substitute(pins)
                        except ValueError:
                            continue
                    result_shape: Shape = result_lay.shape
                    if _past_limits(dialect, step, state, result_shape, state.facts):
                        continue
                else:
                    result_shape = answer.value
                    if pins:
                        try:
                            result_shape = _with_pins(result_shape, pins)
                        except ValueError:
                            continue
                    result_lay = _held(step, state, result_shape) if no_copy else None

                shapes_tuple = tuple(result_shape if k == step_index else state.shapes[k] for k in live_keys)
                layouts_tuple = (
                    tuple(
                        result_lay if k == step_index else state.layouts[k]
                        for k in live_keys
                    )
                    if state.layouts is not None
                    else None
                )
                trails = tuple(_Trail(trail.when, (*trail.shapes, result_shape)) for trail in state.trails)
                too_many, bid = record(state.when, shapes_tuple, layouts_tuple, trails, state.node_id)
                if track_guards:
                    clean_edges.append((state.node_id, (bid,)))
                    incoming[bid].append((state.node_id, True))
                if too_many:
                    overflow = True
                    break
                continue

            assert isinstance(answer, Unknown)
            cases = _cases_of(answer, walk_budget if handled_view else None)
            if isinstance(cases, str):
                # What a split spends of a caller's `budget`, a second walk would not have.
                ways = _by_way(state, known) if by_way and budget is None and not state.way else []
                ways_tried = ways_tried or bool(ways)
                answers = [_ask(step, dialect, way, no_copy) for way in ways]
                if not any(_settles(found, walk_budget if handled else None) for handled, found in answers):
                    step_open.append(Open(step_index, state.when, cases))
                    continue
                if track_guards:
                    way_ids = tuple(range(len(node_when), len(node_when) + len(ways)))
                    for pid, way in zip(way_ids, ways, strict=True):
                        node_when.append(way.when)
                        incoming[pid] = [(state.node_id, True)]
                        way.node_id = pid
                    clean_edges.append((state.node_id, way_ids))
                asked.extendleft(reversed(list(zip(ways, answers, strict=True))))
                continue

            expanded = cases._expanded_bounded(MAX_EXPANDED)
            if expanded is None:
                overflow = True
                break
            candidates: list[_Met] = []
            step_case_open: list[Open] = []
            has_fresh = False
            dropped_case = False
            for case in expanded:
                if isinstance(case.then, Unknown):
                    # `cases.valid` leaves an open region out, so the cases that follow still make it up.
                    case_when = case.when._substitute(told) if told else case.when
                    open_when, _ = known.narrowed(state.when, case_when)
                    if open_when != FALSE and known.where(open_when) is not None:
                        if _fresh_in(open_when, minted):
                            has_fresh = True
                            break
                        step_case_open.append(Open(step_index, open_when, case.then.reason))
                    continue
                if not isinstance(case.then, Known):
                    continue
                if handled_view:
                    case_lay = _extract_layout_outcome(case.then.value, step, state)
                    if case_lay is None:
                        dropped_case = True
                        continue
                    case_shape: Shape = case_lay.shape
                else:
                    case_shape = case.then.value
                    case_lay = _held(step, state, case_shape) if no_copy else None

                case_when = case.when._substitute(told) if told else case.when
                new_when, pins = known.narrowed(state.when, case_when)
                if new_when == FALSE:
                    continue
                if _fresh_in(new_when, minted):
                    has_fresh = True
                    break
                case_facts = known.where(new_when)
                if case_facts is None:
                    continue
                if _past_limits(dialect, step, state, case_shape, case_facts):
                    dropped_case = True
                    continue

                live_shapes_list: list[Shape] = []
                live_layouts_list: list[_Held] | None = [] if no_copy else None
                valid_shapes = True
                for k in live_keys:
                    if no_copy:
                        assert state.layouts is not None and live_layouts_list is not None
                        lay_k = case_lay if k == step_index else state.layouts[k]
                        if lay_k is not None:
                            if pins:
                                try:
                                    lay_k = lay_k._substitute(pins)
                                except ValueError:
                                    valid_shapes = False
                                    break
                            live_layouts_list.append(lay_k)
                            live_shapes_list.append(lay_k.shape)
                            continue
                        live_layouts_list.append(None)
                    sh: Shape = case_shape if k == step_index else state.shapes[k]
                    if pins:
                        try:
                            sh = _with_pins(sh, pins)
                        except ValueError:
                            valid_shapes = False
                            break
                    live_shapes_list.append(sh)
                if not valid_shapes:
                    dropped_case = True
                    continue
                candidates.append(
                    (
                        new_when,
                        tuple(live_shapes_list),
                        tuple(live_layouts_list) if live_layouts_list is not None else None,
                        tuple(
                            narrowed
                            for trail in state.trails
                            if (narrowed := _narrowed(trail, case_when, case_shape, known)) is not None
                        ),
                        state.node_id,
                    )
                )

            if has_fresh:
                step_open.append(Open(step_index, state.when, answer.reason))
                continue

            step_open.extend(step_case_open)
            child_ids: list[int] = []
            for candidate in candidates:
                too_many, bid = record(*candidate)
                if track_guards:
                    child_ids.append(bid)
                if too_many:
                    overflow = True
                    break
            if overflow:
                break
            if track_guards and child_ids:
                unique_children = tuple(dict.fromkeys(child_ids))
                valid_parent: int | None = None
                if not dropped_case:
                    valid_cond = cases.valid._substitute(told) if told else cases.valid
                    if valid_cond == TRUE:
                        valid_parent = state.node_id
                    elif len(unique_children) > 1 and valid_cond != FALSE and not _fresh_in(valid_cond, minted):
                        valid_parent = len(node_when)
                        node_when.append(all_of(state.when, valid_cond))
                        incoming[valid_parent] = [(state.node_id, False)]
                if valid_parent is not None:
                    clean_edges.append((valid_parent, unique_children))
                    for cid in unique_children:
                        incoming[cid].append((valid_parent, True))
                else:
                    for cid in unique_children:
                        incoming[cid].append((state.node_id, False))

        next_paths: list[_State] = []
        for merge_key, met in () if overflow else merged.items():
            _, shapes_tuple, layouts_tuple, _, _ = met[0]
            cond = _either(*(when for when, *_ in met))
            trails = _joined([more for _, _, _, more, _ in met], known)
            bid = bucket_ids[merge_key] if track_guards else -1
            if track_guards:
                node_when[bid] = cond
            path_facts = known.where(cond)
            if path_facts is None:
                continue
            shapes_map = dict(zip(live_keys, shapes_tuple, strict=True))
            layouts_map = dict(zip(live_keys, layouts_tuple, strict=True)) if layouts_tuple is not None else None
            next_paths.append(_State(cond, shapes_map, path_facts, layouts_map, trails, bid, taken))
        too_large = sum(known.comparisons(path.when) for path in next_paths) > longest and not _is_small(
            AnyOf(tuple(path.when for path in next_paths)), longest
        )
        if ways_tried and (overflow or too_large or (walk_budget is not None and walk_budget.exhausted())):
            return _walk_with_guard(
                chain, facts, expect, max_paths, dialect, no_copy, keep_shapes, known, unknown, budget, by_way=False
            )
        if overflow or too_large:
            reason = "too many cases" if overflow else "too many comparisons"
            opened.extend(Open(step_index, state.when, reason) for state in paths)
            paths = []
            break
        opened.extend(step_open)
        paths = next_paths

    finished: dict[Shape, tuple[Condition, tuple[_Trail, ...]]] = {}
    for state in paths:
        last_shape, when, trails = state.shapes[last_step], state.when, state.trails
        if expected is not None:
            matched = _match_expect(last_shape, expected, when, known, unknown, told, last_step)
            if matched is None:
                continue
            if isinstance(matched, Open):
                opened.append(matched)
                continue
            last_shape, when = matched.shape, matched.when
            trails = tuple(
                kept
                for trail in trails
                if (kept := _expected_trail(trail, expected, known, unknown, told, last_step)) is not None
            )
        if last_shape in finished:
            old_when, old_trails = finished[last_shape]
            when, trails = _either(old_when, when), _joined((old_trails, trails), known)
        finished[last_shape] = (when, trails)

    simplified_guard: Condition | None = None
    if track_guards and paths:
        leaf_ids = {state.node_id for state in paths}
        alive = set(leaf_ids)
        collapsed: set[int] = set()
        for parent_id, children in reversed(clean_edges):
            if all(cid in alive for cid in children):
                alive.add(parent_id)
                collapsed.add(parent_id)
        needed = [
            nid
            for nid in alive
            if not (incoming[nid] and all(is_clean and pid in collapsed for pid, is_clean in incoming[nid]))
        ]
        if not all(nid in leaf_ids for nid in needed):
            simplified_guard = _tidy_guard(any_of(*(node_when[nid] for nid in needed)))

    return (
        [_Route(Path(_tidy_guard(when), shape), trails) for shape, (when, trails) in finished.items()],
        [Open(o.step, _tidy_guard(o.when), o.reason) for o in opened],
        simplified_guard,
    )


def _expected_trail(
    trail: _Trail,
    expected: Shape,
    known: _Known,
    minted: frozenset[str],
    told: Mapping[str, int | PolyForm],
    last_step: int,
) -> _Trail | None:
    """A finished trail where its last shape equals `expected`, or None where it does not or that is not settled."""
    matched = _match_expect(trail.shapes[-1], expected, trail.when, known, minted, told, last_step)
    if not isinstance(matched, Path):
        return None
    pins = matched.when.pins()
    try:
        earlier = tuple(substitute_shape(shape, pins) for shape in trail.shapes[:-1]) if pins else trail.shapes[:-1]
    except ValueError:
        return None
    return _Trail(matched.when, (*earlier, matched.shape))


def _requires_impl(
    chain: Chain,
    facts: Facts | None,
    expect: ShapeLike | str | None,
    max_paths: int,
    dialect: Any | None,
    no_copy: bool = False,
    budget: LayoutBudget | None = None,
) -> Precondition:
    routes, opened, simplified_guard = _walk_with_guard(
        chain, facts, expect, max_paths, dialect, no_copy, budget=budget
    )
    out_paths = tuple(route.path for route in routes)
    out_open = tuple(opened)
    complete = not out_open
    guard = (
        simplified_guard
        if simplified_guard is not None
        else _tidy_guard(any_of(*(p.when for p in out_paths)))
    )
    necessary = guard if complete else _tidy_guard(any_of(guard, *(o.when for o in out_open)))
    return Precondition(guard=guard, necessary=necessary, paths=out_paths, open=out_open, complete=complete)


def _step_paths(
    dialect: Any | None,
    chain: Chain,
    facts: Facts | None = None,
    expect: ShapeLike | str | None = None,
    max_paths: int = 256,
    known: _Known | None = None,
    unknown: frozenset[str] | None = None,
) -> tuple[_Trail, ...]:
    """The paths of `requires`, each with the shape of every step, asked through `dialect`'s rules when provided.

    A path is given more than once only where no single shape is known to fit
    some step at every size the path takes in, and then at most
    `_MAX_TRAILS` times. The first trail of every path comes first.
    """
    routes, _ = _walk(chain, facts, expect, max_paths, dialect, keep_shapes=True, known=known, unknown=unknown)
    ordered = itertools.chain.from_iterable(itertools.zip_longest(*(route.trails for route in routes)))
    return tuple(_Trail(_tidy_guard(trail.when), trail.shapes) for trail in ordered if trail is not None)


def _step_lookup(dialect: Any | None) -> Callable[[Rule], Callable[..., Outcome[Any]]]:
    """How a step's rule is found by name: NumPy's rules, or those of `dialect` when provided."""
    if dialect is None:
        return _SHAPE_RULES.__getitem__

    def lookup(rule: Rule) -> Callable[..., Outcome[Any]]:
        def call(*args: Any, **kwargs: Any) -> Outcome[Any]:
            return cast(Outcome[Any], dialect._call_rule(rule, args, kwargs))

        return call

    return lookup


def _requires_bound(
    dialect: Any,
    chain: Chain,
    facts: Facts | None = None,
    expect: ShapeLike | str | None = None,
    max_paths: int = 256,
    *,
    no_copy: bool = False,
) -> Precondition:
    """`requires` asking each step through `dialect`'s own rules."""
    if no_copy and dialect.name != "numpy":
        raise ValueError(f"no_copy is supported for numpy only, not {dialect.name}")
    return _requires_impl(chain, facts, expect, max_paths, dialect, no_copy=bool(no_copy))


@gated
def requires(
    chain: Chain,
    facts: Facts | None = None,
    expect: ShapeLike | str | None = None,
    max_paths: int = 256,
    *,
    no_copy: bool = False,
) -> Precondition:
    """The guard under which none of a chain's calls raises (or copies, when `no_copy=True`).

    Walks `chain` forward along each step's `Unknown.cases`, drops refusals,
    carries pinned sizes by substitution, merges paths whose remaining live
    shapes (and layouts under `no_copy=True`) agree, and stops if more than
    `max_paths` live paths arise or their conditions grow too long.

    Args:
        chain: The `Chain` of inputs and steps to check.
        facts: Facts already known about the names. None states none.
        expect: A shape the last step's result must equal (`ANY` matches any
            size at that axis). None leaves the last shape unconstrained.
        max_paths: Maximum number of live paths followed at one step
            (1 to `MAX_PATHS`); above this the pass stops and marks the paths
            open with `"too many cases"`. It also stops, with `"too many
            comparisons"`, where the conditions of those paths together hold
            more than 256 comparisons for each of `max_paths`, which counts
            as 256 at least.
        no_copy: When True, also requires that every `reshape` and `ravel` in
            the chain keeps its buffer (no copy), carrying layouts through
            `shaperules.layout`. Each view stops after 256 search steps, and
            one walk shares a 3,072-unit budget across all its views (1 per
            step or expanded case and 4 per Z3 question). The memory order of
            an `IntArray` in an index is not known, so a guard holds for every
            order of it. NumPy only: raises `ValueError` on other libraries.

    Returns:
        A `Precondition` holding `guard`, `necessary`, `paths`, `open` and
        `complete`.

    Raises:
        UnsupportedArgument: When an argument is not of a supported form.
        TypeError: When `facts` is neither a `Facts` nor None.
        ValueError: When `max_paths` is outside `1..MAX_PATHS`, `expect` is
            not a shape, or `no_copy=True` is asked on a library other than
            NumPy.
    """
    return _requires_impl(chain, facts, expect, max_paths, None, no_copy=bool(no_copy))

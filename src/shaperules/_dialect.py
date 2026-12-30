"""The rules of one library, as one object: `sr.library(name)`.

The module functions answer for NumPy. `library("numpy")` and
`library("jax")` (JAX's 32-bit mode, its default; `x64=True` for its
64-bit mode) return a `Dialect`, an object whose attributes are the same rules under the same
names and signatures, each answering for the library it was made for: it
sets `_context.LIBRARY` to that library's profile for the length of the
call. A client that checks code for several libraries keeps one `Dialect`
for each and calls it as it calls the module.

A rule the library's profile does not hold answers `Unknown`, with a
reason that names the library, rather than raising `AttributeError`:
numty runs inside mypy, which an exception would stop. The rules that
return a plain value rather than an answer cannot answer `Unknown`, so a
profile must hold them.

See `docs/internals/other-libraries-design.md`, Part 4.
"""
from __future__ import annotations

import functools
import inspect
import operator
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any, ParamSpec, TypeVar, cast

from . import _slices, axes, elementwise, functions, indexing, products, reshaping
from . import dtypes as _dtypes
from ._context import ACTIVE, LIBRARY
from ._gate import gate_of
from ._libraries import NUMPY, Library
from ._libraries.array_api_strict import ARRAY_API_STRICT
from ._libraries.elements import Dtypes
from ._libraries.jax import JAX32, JAX64
from ._libraries.mlx import MLX
from ._libraries.torch import TORCH
from ._raises import relabel
from ._read import C_INT, INTP, default_int_bound, is_bool, is_numpy_scalar, is_scalar_int, outside_int32
from .adapters import _synthesize_adapter_bound as _synthesize_adapter_bound
from .adapters import synthesize_adapter as _synthesize_adapter
from .chains import _requires_bound as _requires_bound
from .chains import requires as _requires
from .dims import (
    AnyDim,
    Dim,
    Run,
    Shape,
    Sizes,
    as_shape,
    at_least,
    at_most,
    bounds,
    equal,
    fmt,
    fmt_shape,
    never_negative,
    normalize,
    prod,
)
from .dims import add as dims_add
from .dims import sub as dims_sub
from .facts import Facts
from .forms import PolyForm
from .graph import _repair_graph_bound as _repair_graph_bound
from .graph import repair_graph as _repair_graph
from .indexing import IntArray, Mask
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused
from .repairs import Repair
from .repairs import _rule_name as _repaired_rule
from .repairs import repairs as _repairs
from .rules import Reduction, Rule

P = ParamSpec("P")
R = TypeVar("R")

Call = Mapping[str, Any]
"""A call of a rule, bound once to the rule's signature: each parameter by its name, its default where not given.

A rule's `*operands` are one tuple under their name, as `inspect.BoundArguments.arguments` has them.
"""

Bug = Callable[[Call, Any], "str | None"]
"""What finds the calls of a rule where a library has a bug, from the call and the rule's answer: the reason, or None.

A library's bug gets no decision in its profile. The rule is held for
the library, and the narrow input the bug breaks answers `Unknown`. The
facade asks the rule first, so that a call it raises for raises under
every library, and then the finder, with the call bound once (`Call`)
and the rule's answer, before the limits and the library's exceptions
are put on it. Both are asked with the library set (`_context.LIBRARY`),
so that one finder serves both of JAX's modes where the bug depends on
the mode. A finder reads the answer for what the rule refuses, rather
than asking the rule again.
"""


_DTYPE_ATTRS = (
    "DTYPE_INFO",
    "DTYPES",
    "NAME_OF_KIND_SIZE",
    "WEAK_DEFAULT",
    "canonical",
    "kind_bits_name",
    "promote",
    "promote_all",
    "promote_weak",
)


class LibraryDtypes:
    """One library's element types under the names `shaperules.dtypes` gives NumPy's, read-only.

    `DTYPE_INFO`, `DTYPES`, `NAME_OF_KIND_SIZE` and `WEAK_DEFAULT` are as
    in `shaperules.dtypes`, and so are `canonical`, `kind_bits_name`,
    `promote`, `promote_all` and `promote_weak`, for this library. A
    promotion the library refuses (torch's `uint16` with `int8`) is None,
    as a type it does not have is. Nothing here can be set or changed:
    the rules read the same tables.
    """

    __slots__ = (*_DTYPE_ATTRS, "_dtypes", "_key")

    DTYPE_INFO: Mapping[str, tuple[str, int]]
    DTYPES: tuple[str, ...]
    NAME_OF_KIND_SIZE: Mapping[tuple[str, int], str]
    WEAK_DEFAULT: Mapping[type, str]
    canonical: Callable[[object], str | type | None]
    kind_bits_name: Callable[[str, int], str | None]
    promote: Callable[[str, str], str | None]
    promote_all: Callable[[Iterable[str]], str | None]
    promote_weak: Callable[[type, str], str | None]
    _dtypes: Dtypes
    _key: str | None

    def __init__(self, dtypes: Dtypes) -> None:
        for name in _DTYPE_ATTRS:
            object.__setattr__(self, name, getattr(dtypes, name))
        object.__setattr__(self, "_dtypes", dtypes)
        key = next((name for name, profile in _NAMED_PROFILES.items() if profile.dtypes is dtypes), None)
        object.__setattr__(self, "_key", key)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"the element types of a library cannot be changed: {name}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"the element types of a library cannot be changed: {name}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LibraryDtypes):
            return NotImplemented
        return self._dtypes == other._dtypes

    def __hash__(self) -> int:
        return hash(self._dtypes)

    def __copy__(self) -> LibraryDtypes:
        return self

    def __deepcopy__(self, memo: object) -> LibraryDtypes:
        return self

    def __reduce__(self) -> tuple[Callable[[str], LibraryDtypes], tuple[str]]:
        if self._key is None:
            raise TypeError("cannot pickle LibraryDtypes for an unnamed library")
        return (_library_dtypes, (self._key,))

    def __repr__(self) -> str:
        return f"<element types: {len(self.DTYPES)}>"


class Dialect:
    """Every public rule, answering for one library: get one with `shaperules.library`.

    Each rule is NumPy's, under NumPy's name and with NumPy's arguments:
    `concatenate`, not `cat`, and `axis=`, not `dim=`. The answer is the
    library's. Translating a library's own spelling to NumPy's is the
    caller's work.

    A rule not in `held` answers `Unknown`, with a reason that names the
    library and says why. A rule is held once its answers are checked
    against the library itself. A call where the library has a bug, which
    `bugs` finds, answers `Unknown` too, with a reason that names the
    library and the bug, in place of the rule's answer. Every rule that returns a plain value, such as
    `normalize_axis`, is held by every library. Each refusal names the
    exception the library raises, not NumPy's.

    The functions of `shaperules.dtypes` whose answer is the library's are
    here too: those exported at the top level, such as `result_type`, and
    `ufunc_names`, `ufunc_arity`, `ufunc_method_dtype`, `reduction_names`
    and `product_names`. The library's element types and their promotion
    are `dtypes`, which cannot be changed. The size helpers (`shape`,
    `sym`, `fmt` and the rest), the functions of `shaperules.layout` and
    the registry of ufuncs outside NumPy (`shaperules.dtypes.ufunc_table`,
    `register_ufunc`, `unregister_ufunc`), which is one for the process,
    are not here: read them from the module. On the class itself each attribute is NumPy's rule; an
    object made by `library` holds its own.

    Attributes:
        name: The library, as `library` was given it.
        held: The names of the rules that answer for this library.
        max_axes: The most axes a result may have, or None for no limit:
            a `Known` shape past it is refused, `too-many-axes`.
        max_size: The largest size of an axis and product of the sizes
            other than 0 a result may have, or None for no limit: a
            `Known` shape or size past it is refused, `size-too-large`.
        bugs: For each rule held where the library has a bug, what finds
            the calls it answers `Unknown` for: given the call, bound to
            the rule's signature, and the rule's answer, the bug in
            words, or None (`Bug`).
        dtypes: The library's element types under the names
            `shaperules.dtypes` gives NumPy's: `DTYPE_INFO`, `DTYPES`,
            `NAME_OF_KIND_SIZE`, `WEAK_DEFAULT`, `canonical`,
            `kind_bits_name`, `promote`, `promote_all` and `promote_weak`.
    """

    name: str
    held: frozenset[Rule]
    bugs: Mapping[Rule, Bug]
    dtypes: LibraryDtypes
    max_axes: int | None
    max_size: int | None
    _profile: Library

    # Axes.
    arg_reduce = staticmethod(axes.arg_reduce)
    cumulative = staticmethod(axes.cumulative)
    expand_dims = staticmethod(axes.expand_dims)
    moveaxis = staticmethod(axes.moveaxis)
    normalize_axes = staticmethod(axes.normalize_axes)
    normalize_axis = staticmethod(axes.normalize_axis)
    reduce = staticmethod(axes.reduce)
    reduce_shape = staticmethod(axes.reduce_shape)
    reduce_shape_names = staticmethod(axes.reduce_shape_names)
    squeeze = staticmethod(axes.squeeze)
    swapaxes = staticmethod(axes.swapaxes)
    transpose = staticmethod(axes.transpose)
    # Broadcasting and the matrix product.
    broadcast = staticmethod(elementwise.broadcast)
    broadcast_arrays = staticmethod(elementwise.broadcast_arrays)
    broadcast_pair = staticmethod(elementwise.broadcast_pair)
    broadcast_to = staticmethod(elementwise.broadcast_to)
    clip = staticmethod(elementwise.clip)
    match_pair = staticmethod(elementwise.match_pair)
    matmul = staticmethod(elementwise.matmul)
    where = staticmethod(elementwise.where)
    # Other products.
    dot = staticmethod(products.dot)
    inner = staticmethod(products.inner)
    outer = staticmethod(products.outer)
    tensordot = staticmethod(products.tensordot)
    vecdot = staticmethod(products.vecdot)
    # Reshaping and joining.
    column_stack = staticmethod(reshaping.column_stack)
    concatenate = staticmethod(reshaping.concatenate)
    dstack = staticmethod(reshaping.dstack)
    hstack = staticmethod(reshaping.hstack)
    reshape = staticmethod(reshaping.reshape)
    stack = staticmethod(reshaping.stack)
    vstack = staticmethod(reshaping.vstack)
    # Other functions.
    argpartition = staticmethod(functions.argpartition)
    diff = staticmethod(functions.diff)
    function_shape = staticmethod(functions.function_shape)
    like = staticmethod(functions.like)
    pad = staticmethod(functions.pad)
    partition = staticmethod(functions.partition)
    repeat = staticmethod(functions.repeat)
    searchsorted = staticmethod(functions.searchsorted)
    tile = staticmethod(functions.tile)
    # Indexing.
    argwhere = staticmethod(indexing.argwhere)
    flatnonzero = staticmethod(indexing.flatnonzero)
    index = staticmethod(indexing.index)
    nonzero = staticmethod(indexing.nonzero)
    slice_length = staticmethod(indexing.slice_length)
    # Repairs and chains.
    repairs = staticmethod(_repairs)
    repair_graph = staticmethod(_repair_graph)
    requires = staticmethod(_requires)
    synthesize_adapter = staticmethod(_synthesize_adapter)
    # Element types.
    can_cast = staticmethod(_dtypes.can_cast)
    product_dtype = staticmethod(_dtypes.product_dtype)
    reduce_dtype = staticmethod(_dtypes.reduce_dtype)
    result_type = staticmethod(_dtypes.result_type)
    ufunc_dtype = staticmethod(_dtypes.ufunc_dtype)
    ufunc_dtypes = staticmethod(_dtypes.ufunc_dtypes)
    ufunc_method_dtype = staticmethod(_dtypes.ufunc_method_dtype)
    ufunc_names = staticmethod(_dtypes.ufunc_names)
    ufunc_arity = staticmethod(_dtypes.ufunc_arity)
    reduction_names = staticmethod(_dtypes.reduction_names)
    product_names = staticmethod(_dtypes.product_names)

    def __init__(
        self,
        profile: Library,
        held: Iterable[Rule | str],
        bugs: Mapping[Rule, Bug] | Mapping[str, Bug] | None = None,
        *,
        why_not: Mapping[Rule, str] | Mapping[str, str] | None = None,
        settings: Mapping[str, Any] | None = None,
        max_axes: int | None = None,
        max_size: int | None = None,
    ) -> None:
        """Answer for `profile`, holding the rules named in `held`; `library` makes these.

        `bugs` names, for a rule held, what finds the calls where the
        library has a bug: those answer `Unknown`, with its reason.
        `why_not` says, for a rule not held, why it is not: its `Unknown`
        says so. `settings` are those `library` was given, for the repr,
        the limits apart. `max_axes` and `max_size` are the limits a
        `Known` result is held to, None for none: see `library`.
        """
        raw_held = frozenset(held)
        raw_bugs = dict(bugs or {})
        if unknown := raw_held - RULES:
            raise ValueError(f"{profile.name}: no rule named {', '.join(sorted(str(name) for name in unknown))}")
        if stray := set(raw_bugs) - (RULES - PLAIN):
            names_str = ", ".join(sorted(str(name) for name in stray))
            raise ValueError(f"{profile.name}: a bug is kept only from a rule that answers: {names_str}")
        kept = frozenset(Rule(name) for name in raw_held)
        if missing := PLAIN - kept:
            raise ValueError(
                f"{profile.name}: {', '.join(sorted(missing))} return a value, not an answer, so they must be held"
            )
        bugs_map: dict[Rule, Bug] = {Rule(name): bug for name, bug in raw_bugs.items()}
        self.name = profile.name
        self._profile = profile
        self.held = kept
        self.bugs = MappingProxyType(bugs_map)
        self.max_axes, self.max_size = _limit("max_axes", max_axes), _limit("max_size", max_size)
        limits = {"max_axes": self.max_axes, "max_size": self.max_size}
        self._settings = dict(settings or {}) | {key: value for key, value in limits.items() if value is not None}
        self._limited: Limited | None = (
            None if self.max_axes is None and self.max_size is None
            else functools.partial(_limited, profile, self.max_axes, self.max_size)
        )
        why_not_map: dict[Rule, str] = {Rule(name): why for name, why in (why_not or {}).items()}
        self.dtypes = LibraryDtypes(profile.dtypes)
        # An object's own attributes come before the class's static methods.
        self.__dict__.update(
            {
                rule.value: _dialect_bound(self, profile, *_BOUND_RULES[rule])
                if rule in _BOUND_RULES
                else _answering(rule, _RULE_FUNCTIONS[rule], profile, bugs_map.get(rule), self._limited)
                if rule in kept
                else _not_held(rule, _RULE_FUNCTIONS[rule], profile, why_not_map.get(rule))
                for rule in RULES
            }
        )

    def __repr__(self) -> str:
        settings = "".join(f", {key}={value!r}" for key, value in sorted(self._settings.items()))
        return f"shaperules.library({self.name!r}{settings})"

    def __reduce__(self) -> tuple[Callable[[str, dict[str, Any]], Dialect], tuple[str, dict[str, Any]]]:
        # Pickled as the call to `library` that gives it, which returns the same object.
        return (_library_of, (self.name, dict(self._settings)))


_RULE_FUNCTIONS: dict[Rule, Callable[..., Any]] = {
    Rule(name): value.__func__ for name, value in vars(Dialect).items() if isinstance(value, staticmethod)
}

RULES: frozenset[Rule] = frozenset(_RULE_FUNCTIONS)
"""The names of every rule a `Dialect` holds."""

PLAIN: frozenset[Rule] = frozenset({
    Rule.NORMALIZE_AXIS,
    Rule.NORMALIZE_AXES,
    Rule.REDUCE_SHAPE_NAMES,
    Rule.REPAIRS,
    Rule.REPAIR_GRAPH,
    Rule.REQUIRES,
    Rule.SYNTHESIZE_ADAPTER,
    Rule.UFUNC_NAMES,
    Rule.UFUNC_ARITY,
    Rule.REDUCTION_NAMES,
    Rule.PRODUCT_NAMES,
})
"""The rules that return a plain value, which cannot answer `Unknown`: every profile holds them."""


_RELABEL: Callable[[Outcome[Any], Library, str], Outcome[Any]] = relabel
"""What names each refusal's exception as a library raises it, by the rule's name: `_raises.relabel`.

It gives NumPy's answers back as they are, since the rules' names are
NumPy's own.
"""


def _relabel(answer: R, profile: Library, rule: Rule, args: tuple[Any, ...], kwargs: dict[str, Any]) -> R:
    """The answer of `rule` with each refusal naming the exception `profile`'s library raises.

    With the limits (`_within`), which come first, the one place a
    `Dialect` changes an answer after the rule returns. A `Known` names no
    exception, nor do the values of the rules in `PLAIN` that are not a
    `Refused`, so they pass as they are. A reduction is
    named by its own name, the call's first argument: `reduce_shape:sum`.
    """
    if not isinstance(answer, Refused | Unknown):
        return answer
    outcome: Outcome[Any] = answer
    label: str = rule.value
    if rule is Rule.REDUCE_SHAPE:
        label = f"{Rule.REDUCE_SHAPE}:{args[0] if args else kwargs['name']}"
    elif rule is Rule.PRODUCT_DTYPE and isinstance(outcome, Refused) and outcome.refusal.kind in _SCALAR_PRODUCTS:
        if outcome.refusal.measured:
            # Read from the library's own cell for an operand with no axes: the class is the one it raised.
            return answer
        # A value with no axes beside matmul or vecdot: the library raises what the product itself raises for it.
        label = _SCALAR_PRODUCTS[outcome.refusal.kind].value
    elif (
        isinstance(outcome, Refused)
        and outcome.refusal.kind == "too-many-axes"
        and rule in profile.operand_axes
        and outcome.refusal.raises == "RuntimeError"
    ):
        # `_operands_within` already names the `RuntimeError` past `Library.operand_axes`; `raises.py` has no entry.
        return answer
    elif (
        profile.name == "array-api-strict"
        and isinstance(outcome, Refused)
        and (rule, outcome.refusal.kind) in {(Rule.RESHAPE, "shape-not-a-tuple"), (Rule.REPEAT, "repeat-count-type")}
        and outcome.refusal.raises == "TypeError"
    ):
        # Not in `compare_libraries.py`'s grid, so `raises.py` has no entry; verified by `tools/check_profile.py`.
        return answer
    return cast(R, _RELABEL(outcome, profile, label))


_SCALAR_PRODUCTS: dict[str, Rule] = {"matmul-scalar": Rule.MATMUL, "vecdot-scalar": Rule.VECDOT}
"""The refusals of `product_dtype` named by the product's own entry in a library's map: a value with no axes."""


_BOUND_RULES: dict[Rule, tuple[Callable[..., Any], Callable[..., Any]]] = {
    Rule.REQUIRES: (_requires, _requires_bound),
    Rule.REPAIR_GRAPH: (_repair_graph, _repair_graph_bound),
    Rule.SYNTHESIZE_ADAPTER: (_synthesize_adapter, _synthesize_adapter_bound),
}
"""Rules whose `Dialect` wrapper delegates to a dialect-aware bound implementation."""


def _dialect_bound(
    dialect: Dialect, profile: Library, public: Callable[..., R], bound: Callable[..., R]
) -> Callable[..., R]:
    """`public`, calling `bound` with `dialect` and `profile` active for the call."""
    gate = gate_of(public)
    set_library, reset = LIBRARY.set, LIBRARY.reset

    @functools.wraps(public)
    def answer(*args: Any, **kwargs: Any) -> R:
        if gate is not None:
            gate(args, kwargs, profile)
        token = set_library(profile)
        try:
            return bound(dialect, *args, **kwargs)
        finally:
            reset(token)

    return answer


def _answering(
    name: Rule,
    rule: Callable[P, R],
    profile: Library,
    bug: Bug | None = None,
    limited: Limited | None = None,
) -> Callable[P, R]:
    """`rule`, answering for `profile`'s library: the library is set for the call alone.

    The cases of an `Unknown` are written after the call returns, with the
    library no longer set; each rule binds what it needs into them. A call
    `bug` finds answers `Unknown`, with the reason it gives, in place of
    the rule's answer: `bug` is asked after the rule, with the library
    set, as the rule is (`Bug`). `limited` holds the answer to the limits of
    the `Dialect` (`_limited`), None for no limit.
    """
    set_library, reset = LIBRARY.set, LIBRARY.reset
    if limited is not None and name is Rule.REPAIRS:

        @functools.wraps(rule)
        def repaired(*args: P.args, **kwargs: P.kwargs) -> R:
            token = set_library(profile)
            try:
                found = cast("tuple[Repair, ...]", rule(*args, **kwargs))
                # A repair is a call this `Dialect` proves: its result is held to the limits, as the rule's is,
                # and its operands to the library's limit on them.
                asked = _repaired_rule(cast(Any, args[0] if args else kwargs["rule"]))
                facts = {"facts": kwargs.get("facts")}
                kept = tuple(
                    repair for repair in found
                    if isinstance(limited(asked, Known(repair.result), repair.operands, facts), Known)
                )
            finally:
                reset(token)
            return cast(R, kept)

        return repaired

    held = limited if name in SHAPED or name in SIZED else None
    asked = None if bug is None else _bug_asker(rule, bug)

    @functools.wraps(rule)
    def answer(*args: P.args, **kwargs: P.kwargs) -> R:
        token = set_library(profile)
        try:
            got = rule(*args, **kwargs)
            if asked is not None:
                reason = asked(args, kwargs, got)
                if reason is not None:
                    return cast(R, Unknown(f"{profile.name} {reason}"))
            if held is not None:
                got = cast(R, held(name, got, args, kwargs))
        finally:
            reset(token)
        return _relabel(got, profile, name, args, kwargs)

    return answer


def _bug_asker(rule: Callable[..., Any], bug: Bug) -> Callable[[tuple[Any, ...], dict[str, Any], Any], str | None]:
    """What asks `bug` of one call of `rule` and its answer, binding the call once to the rule's signature."""
    signature = inspect.signature(rule)

    def asked(args: tuple[Any, ...], kwargs: dict[str, Any], answer: Any) -> str | None:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return bug(MappingProxyType(bound.arguments), answer)

    return asked


def kept(profile: Library, name: Rule | str, bug: Bug, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    """The reason `bug` keeps a call of rule `name` from it under `profile`'s library, or None.

    Asked as the facade asks it: the rule first, with the library set, then
    `bug` with the call bound and the answer. What the rule raises, it
    raises here. For the tools and the tests that count the calls a guard
    keeps.
    """
    rule = _RULE_FUNCTIONS[Rule(name)]
    token = LIBRARY.set(profile)
    try:
        return _bug_asker(rule, bug)(args, kwargs, rule(*args, **kwargs))
    finally:
        LIBRARY.reset(token)


SHAPED: frozenset[Rule] = frozenset({
    Rule.ARG_REDUCE, Rule.ARGPARTITION, Rule.ARGWHERE, Rule.BROADCAST, Rule.BROADCAST_ARRAYS, Rule.BROADCAST_TO,
    Rule.CLIP, Rule.COLUMN_STACK, Rule.CONCATENATE, Rule.CUMULATIVE, Rule.DIFF, Rule.DOT, Rule.DSTACK,
    Rule.EXPAND_DIMS, Rule.FLATNONZERO, Rule.HSTACK, Rule.INDEX, Rule.INNER, Rule.LIKE, Rule.MATMUL, Rule.MOVEAXIS,
    Rule.NONZERO, Rule.OUTER, Rule.PAD, Rule.PARTITION, Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.REPEAT, Rule.RESHAPE,
    Rule.SEARCHSORTED, Rule.SQUEEZE, Rule.STACK, Rule.SWAPAXES, Rule.TENSORDOT, Rule.TILE, Rule.TRANSPOSE, Rule.VECDOT,
    Rule.VSTACK, Rule.WHERE,
})
"""The rules whose `Known` answer is a shape: a `Dialect`'s `max_axes` and `max_size` hold it."""

SIZED: frozenset[Rule] = frozenset({Rule.BROADCAST_PAIR, Rule.MATCH_PAIR, Rule.SLICE_LENGTH})
"""The rules whose `Known` answer is one size: a `Dialect`'s `max_size` holds it."""

_INDEXING_AXES: frozenset[Rule] = frozenset({Rule.INDEX, Rule.STACK})
"""The rules for which NumPy raises `IndexError` for too many axes, as indexing does; the rest raise `ValueError`."""


Limited = Callable[[Rule, Any, tuple[Any, ...], dict[str, Any]], Any]
"""`_limited` for one library and its limits: given a rule's name, its answer and the call, the answer held to them."""


def _limited(
    profile: Library, max_axes: int | None, max_size: int | None,
    rule: Rule, answer: Any, args: tuple[Any, ...], kwargs: dict[str, Any],
) -> Any:
    """`answer`, or the refusal of a call whose result or operands are past the limits, None for no limit.

    `_walk` in `shaperules.chains` holds each case of an `Unknown` to the
    limits by this too. Asked with the library set.
    """
    if isinstance(answer, Known):
        facts = kwargs.get("facts")
        answer = _within(answer, rule, max_axes, max_size, facts if isinstance(facts, Facts) else None)
        if isinstance(answer, Refused):
            # A result past the limits is refused first, as NumPy makes the result before it iterates.
            return answer
    # The library's limit on the axes of an operand of this rule, held with the limit on a result's.
    most = None if max_axes is None else profile.operand_axes.get(rule)
    past = None if most is None else _operands_within(rule, answer, args, kwargs, most, max_axes)
    return answer if past is None else past


def _operands_within(
    rule: Rule, answer: object, args: tuple[Any, ...], kwargs: dict[str, Any], most: int, max_axes: int | None
) -> Refused | None:
    """The refusal of an operand with more axes than the library's `rule` takes, `most`, or None.

    NumPy's `dot`, `inner`, `broadcast_shapes` and `broadcast_arrays` take
    32 axes an operand (`Library.operand_axes`), and raise `RuntimeError`
    past them; `array-api-strict`'s `broadcast_shapes`, `broadcast_arrays`
    and `vecdot` delegate to `np.broadcast_arrays` and share that limit;
    torch's `vecdot` takes 64 axes an operand and raises `RuntimeError`
    past them. `dot` and `inner` compare the sizes they sum first, and
    multiply by an operand with no axes, so only a `Known` answer of
    operands that each have an axis is refused. `vecdot` under
    `array-api-strict` checks `axis` and the contracted sizes before
    calling `np.broadcast_arrays`, so a `Known` answer or a `vecdot-batch`
    refusal is refused, while other refusals and `Unknown` answers stay;
    under torch, `vecdot` broadcasts first so `vecdot-batch` stays as it
    is. `broadcast` counts the axes before it compares the sizes, so its
    `Known`, `Unknown` and `broadcast` refusal are all refused. A run of
    axes counts as none, and when `most < max_axes`, an operand with more
    axes than `max_axes` (which the library cannot make) is left to the
    rule. Asked with the library set.
    """
    if rule in (Rule.DOT, Rule.INNER):
        if not isinstance(answer, Known):
            return None
        written = [*args[:2], *(kwargs[key] for key in ("a", "b") if key in kwargs)]
        operands = [as_shape(shape) for shape in written]
        if any(not shape for shape in operands):
            return None
    elif rule is Rule.VECDOT:
        if not isinstance(answer, Known) and not (
            isinstance(answer, Refused)
            and answer.refusal.kind == "vecdot-batch"
            and not LIBRARY.get().products.vecdot_broadcasts_first
        ):
            return None
        written = [*args[:2], *(kwargs[key] for key in ("a", "b") if key in kwargs)]
        operands = [as_shape(shape) for shape in written]
    elif rule is Rule.CLIP:
        a = args[0] if len(args) > 0 else kwargs.get("a")
        a_min = args[1] if len(args) > 1 else kwargs.get("a_min")
        a_max = args[2] if len(args) > 2 else kwargs.get("a_max")
        if a_min is None and a_max is None:
            return None
        if isinstance(answer, Refused) and answer.refusal.kind != "broadcast":
            return None
        operands = [as_shape(shape) for shape in (a, a_min, a_max) if shape is not None]
    else:
        if isinstance(answer, Refused) and answer.refusal.kind != "broadcast":
            return None
        operands = [as_shape(elementwise._one_axis(shape)) for shape in args]  # type: ignore[arg-type]
    counts = [sum(1 for size in shape if not isinstance(size, Run)) for shape in operands]
    over = next((count for count in counts if count > most), None)
    if over is None or (max_axes is not None and most < max_axes and max(counts) > max_axes):
        return None
    message = f"{rule}: this function supports up to {most} dimensions an operand, but an operand has {over}"
    return refused("too-many-axes", message, "RuntimeError")


def _limit(setting: str, value: object) -> int | None:
    """A limit as `library` takes it: None, or an integer that is not negative and not a bool, as a Python int."""
    if value is None:
        return None
    try:
        if isinstance(value, bool):
            raise TypeError
        limit = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{setting} is an integer or None, not {value!r}") from None
    if limit < 0:
        raise ValueError(f"{setting} cannot be negative: {limit}")
    return limit


def _within(
    answer: Known[Any], rule: Rule, max_axes: int | None, max_size: int | None, facts: Facts | None = None
) -> Outcome[Any]:
    """`answer`, or the refusal of a result past the limits: too many axes, or a size or element count too large.

    The refusals name NumPy's exceptions, as every rule's do before the
    facade relabels them: `IndexError` for too many axes from `index` and
    `stack`, `ValueError` from the rest. A size that is a formula is held
    to `max_size` by its least value under `facts`, so `n + 11` passes 10
    at every `n`. The element count is the product of the sizes other than
    0, as NumPy counts it: a result with no element is refused too where
    the rest pass the limit. A size that may be 0 counts as 1 there, and a
    run of axes as none. A run of axes counts as no axis for `max_axes`
    either: a shape with one is refused only where its other axes are
    already too many, and is answered as if the run were short enough.
    """
    value = answer.value
    if rule in SIZED:
        if max_size is not None and _least(value, facts) > max_size:
            message = f"{rule}: the size {_written(value, facts)} is larger than the maximum, {max_size}"
            return refused("size-too-large", message)
        return answer
    sizes = [size for size in value if not isinstance(size, Run)]
    if max_axes is not None and len(sizes) > max_axes:
        found = f"at least {len(sizes)}" if len(sizes) < len(value) else f"{len(sizes)}"
        message = f"{rule}: maximum supported dimension for an ndarray is {max_axes}, found {found}"
        return refused("too-many-axes", message, "IndexError" if rule in _INDEXING_AXES else "ValueError")
    if max_size is None:
        return answer
    least = [_least(size, facts) for size in sizes]
    for size, low in zip(sizes, least, strict=True):
        if low > max_size:
            written = _written(size, facts)
            message = f"{rule}: array is too big: a size of {written} is larger than the maximum, {max_size}"
            return refused("size-too-large", message)
    count = 1
    for low in least:
        count *= max(low, 1)
    if count > max_size:
        if len(sizes) == len(value) and all(isinstance(size, int) and size > 0 for size in sizes):
            message = f"{rule}: array is too big: {count} elements are more than the maximum, {max_size}"
        else:
            message = (
                f"{rule}: array is too big: the sizes of {fmt_shape(value)} other than 0 multiply to "
                f"{'at least ' if any(not isinstance(size, int) for size in sizes) else ''}{count}, "
                f"more than the maximum, {max_size}"
            )
        return refused("size-too-large", message)
    return answer


def _least(size: object, facts: Facts | None) -> int:
    """The least value of a size of a result: itself, or a formula's least under `facts`; 0 where none is known."""
    if isinstance(size, int):
        return size
    if isinstance(size, AnyDim) or size is None:
        return 0
    low = bounds(cast(Dim, size), facts)[0]
    return 0 if low is None else max(low, 0)


def _written(size: object, facts: Facts | None) -> str:
    """A size of a result for a message: an integer as it is, a formula with its least value."""
    if isinstance(size, int):
        return str(size)
    return f"{fmt(cast(Dim, size))}, at least {_least(size, facts)},"


def _not_held(name: Rule, rule: Callable[P, Any], profile: Library, why: str | None = None) -> Callable[P, Any]:
    """`Unknown` for every call, naming the library: `rule` is not checked against it, or `why` it does not answer."""
    if why is None:
        reason = f"{name} is not checked against {profile.name} yet"
    else:
        reason = f"{name} does not answer for {profile.name}: {why}"
    gate = gate_of(rule)

    @functools.wraps(rule)
    def answer(*args: P.args, **kwargs: P.kwargs) -> Unknown[Any]:
        if gate is not None:
            # An argument of a form the library's rules do not take raises, held or not.
            gate(args, kwargs, profile)
        return Unknown(reason)

    return answer


def _boolean_scalar_key(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `index`: a key with a boolean scalar and `None`.

    JAX places the boolean's axis wrongly there: `x[None, False]` of `(2,)`
    is `(1, 0, 1)`, where NumPy gives `(1, 0, 2)`, and it refuses
    `x[None, True]` of an array with no axes. Beside integers and index
    arrays alone, a boolean scalar is answered: JAX's integers there are
    positions (`IntRole.POSITION`). A key the rule refuses for itself,
    wherever the boolean's axis goes (`_KEY_REFUSALS`), such as one with
    two `...`, a slice of step 0 or more indices than axes, is refused by
    JAX too, and is answered. A bool array with no axes is a boolean
    scalar too.
    """
    key = call["key"]
    # By identity: an item may be a NumPy array, whose == is elementwise.
    if not isinstance(key, tuple) or not any(item is None for item in key):
        return None
    if not any(type(item) is bool or (isinstance(item, Mask) and item.shape == ()) or is_bool(item) for item in key):
        return None
    if isinstance(answer, Refused) and answer.refusal.kind in _KEY_REFUSALS:
        # Refused for the key alone, wherever the boolean's axis goes.
        return None
    return "places a boolean scalar in a key with None wrongly"


_KEY_REFUSALS = frozenset({
    "index-ellipsis", "index-too-many", "slice-step-zero", "index-mask-shape", "index-broadcast", "index-float-list",
    "argument-overflow", "argument-type",
})
"""The refusals of `index` JAX makes wherever a boolean scalar's axis goes, beside `None` or not.

A boolean scalar takes no axis of the array and broadcasts with any
index array: a mask that does not fit its axes, index arrays that do not
broadcast, a list of empty lists, an integer past the default integer and
a `range` are refused before its place matters.
"""


_STATISTICS = frozenset({"maximum", "minimum", "mean", "median", "linear_ramp"})


def _pads_nothing(call: Call, answer: Outcome[Any], modes: frozenset[str]) -> bool:
    """Whether `pad` of the call is in one of `modes` and of an array that may hold no element, refused or not.

    Widths refused in every mode, such as a negative one, are refused before
    the array is read: the call is asked once more in mode `"constant"`, and
    where that is refused alike, the answer stands.
    """
    if call["mode"] not in modes:
        return False
    facts = call["facts"]
    sizes = as_shape(call["shape"])
    if all(not isinstance(size, Run) and at_least(size, 1, facts) for size in sizes):
        return False
    if isinstance(answer, Refused):
        anyway = functions.pad(sizes, call["pad_width"], "constant", facts=facts)
        if isinstance(anyway, Refused) and anyway.refusal.kind == answer.refusal.kind:
            # Refused for the widths, in every mode, before the array is read.
            return False
    return True


def _statistic_of_nothing(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `pad`: a mode that reads a statistic of the axis, on an array that may hold no element.

    JAX computes the statistic even where nothing is padded: `pad` of
    `(0, 3)` by 0 in mode `"maximum"` raises `ValueError`, where NumPy
    returns the array, and mode `"mean"` pads an empty axis with NaN, where
    NumPy refuses to extend it. Widths refused in every mode, such as a
    negative one, are refused before any statistic is read, and are
    answered: the call is asked once more in mode `"constant"`.
    """
    if not _pads_nothing(call, answer, _STATISTICS):
        return None
    return f"pads in mode {call['mode']!r} an array that may hold no element by a statistic of nothing"


def _negative_counts(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `repeat`: counts, one per element, with a negative one.

    JAX checks only their total: `repeat` of `(2,)` by `array([3, -1])`
    gives `(2,)`, whatever the axis, where NumPy refuses the negative
    count. One count alone is checked. JAX refuses a Python list of counts
    as such; the rules read a list as the counts, as for every library. A
    count that is a size, such as `k - 1`, may be the negative one. Every
    other refusal stands: the rule looks for a negative count last, so a
    refusal of another kind, an axis out of range, or as many counts as
    the axis has not elements, which JAX checks, is answered. Where the
    rule is not sure, the call is asked once more with the counts that may
    be negative made 0, and the guard fires where that is not refused.
    """
    if isinstance(answer, Known) or (isinstance(answer, Refused) and answer.refusal.kind != "negative-size"):
        return None
    repeats = call["repeats"]
    if functions._one_count(repeats):
        # One count (a size is a tuple, but one count).
        return None
    facts = call["facts"]
    token = ACTIVE.set(facts)
    try:
        counts = functions._counts(repeats)
        # Not negative under the facts, so that `k - 1` with `k >= 1` stated is not in doubt.
        kept = [count if isinstance(count, AnyDim) or never_negative(count) else 0 for count in counts]
    finally:
        ACTIVE.reset(token)
    if all(count is given for count, given in zip(kept, counts, strict=True)):
        return None
    if isinstance(answer, Unknown) and isinstance(
        functions.repeat(call["shape"], kept, call["axis"], facts=facts), Refused
    ):
        # Refused for the number of counts or the axis, whatever the counts are.
        return None
    return "checks only the total of several counts, not each one"


def _repeated_destination(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `moveaxis`: a destination that names one axis twice.

    JAX never looks for it: `moveaxis` of `(1, 2)` from `(0, 1)` to
    `(0, 0)` gives `(2, 1)`, and of `(2, 3, 4)` from `(0, 1)` to `(1, 1)`
    gives `(4, 3, 2)`, where NumPy refuses the axis named twice. The rule
    looks at the source before the destination, and refuses an axis named
    twice, `axis-repeated`, before it compares their numbers, which JAX
    compares first: the guard fires where the rule refuses an axis named
    twice, or is not sure, and the source moved onto itself is not
    refused for one, and the two name as many axes. Where the rank is not
    known, two axes of the destination may be one when they are of
    opposite signs.
    """
    if isinstance(answer, Known):
        # Moved at every rank: no axis of the destination is named twice.
        return None
    if isinstance(answer, Refused) and answer.refusal.kind != "axis-repeated":
        return None
    refusal = answer.refusal if isinstance(answer, Refused) else _likely_refusal(answer)
    source, destination = call["source"], call["destination"]
    if not isinstance(source, (tuple, list)) or not isinstance(destination, (tuple, list)):
        return None
    if len(source) != len(destination):
        return None
    if refusal is None or refusal.kind != "axis-repeated":
        # Not sure, at a rank the run leaves open: two axes of opposite signs may be one.
        places = [operator.index(axis) for axis in destination]
        if not any(axis < 0 for axis in places) or not any(axis >= 0 for axis in places):
            return None
    alone = axes.moveaxis(call["shape"], source, source, facts=call["facts"])
    if isinstance(alone, Refused) or _likely_refusal(alone) is not None:
        # The source is refused for itself, as JAX refuses it.
        return None
    return "does not look for an axis named twice in the destination"


def _likely_refusal(answer: Outcome[Any]) -> Refusal | None:
    """The refusal an `Unknown` is likely to be, or None."""
    if isinstance(answer, Unknown) and isinstance(answer.likely, Refused):
        return answer.likely.refusal
    return None


_CACHED = frozenset({"isfinite", "isinf"})


def _int_past_the_default(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `isfinite` and `isinf`: a Python int outside its default integer's range.

    Traced, and in a new process, `jnp.isfinite(2**40)` raises
    `OverflowError` in 32-bit mode, as every function of JAX does for an
    int outside its default integer. But JAX keeps the program it compiled
    for an int that fits, and where it has one, after `jnp.isfinite(5)`,
    the same call answers `bool`. So does `isinf`, in both modes, each
    outside its own default integer: `int32`, or `int64` in 64-bit mode.
    The tables hold the traced answer; the answer here is `Unknown`, so
    that none depends on what ran before. The mode is read from the
    library the facade set.
    """
    name, operands = call["name"], call["operands"]
    if name not in _CACHED or len(operands) != 1 or type(operands[0]) is not int:
        return None
    bound = default_int_bound()
    if -bound <= operands[0] < bound:
        return None
    return (f"answers {name} of a Python int outside its default integer by what ran before: "
            "OverflowError, or bool where it has compiled the call for an int that fits")


def _integer_exponent_with_no_axes(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's `power` with an exponent that is an integer array with no axes: the answer depends on tracing.

    Called eagerly, `jnp.power` reads such an exponent's value and raises
    the base to it by repeated multiplication (`lax.integer_pow`), keeping
    the base's type: `jnp.power(uint8_array, jnp.int8(2))` is `uint8`, and
    a `bool` base gives the default integer. Traced under `jit`, the
    exponent has no value to read, and the two promote as arrays: `int16`.
    The operator `**` is the same call. The tables hold the traced answer;
    the answer here is `Unknown`, so that none depends on whether the call
    is traced. An exponent of `bool` or of a float is promoted as an array
    either way.
    """
    name, operands = call["name"], call["operands"]
    if name not in _dtypes._POWER_OPERATOR or len(operands) != 2 or not isinstance(operands[1], _dtypes.ZeroD):
        return None
    dtypes = LIBRARY.get().dtypes
    found = dtypes.canonical(operands[1].dtype)
    if not isinstance(found, str) or dtypes.DTYPE_INFO[found][0] not in "iu":
        return None
    return (f"answers {name} with an integer exponent that has no axes by whether the call is traced: "
            "the base's own type where the exponent's value is read, the promoted type under jit")


def _ufunc_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bugs in the ufuncs: each of the two finders in turn."""
    return _int_past_the_default(call, answer) or _integer_exponent_with_no_axes(call, answer)


def _sequence_axis_count(item: list[Any] | tuple[Any, ...]) -> int | None:
    """Axes consumed by a list/tuple in a raw key: rank if all leaves are bools, else 1; None if ragged."""
    shape: list[int] = []
    level: Any = item
    while isinstance(level, (list, tuple)):
        shape.append(len(level))
        level = level[0] if level else None
    all_bool = bool(shape) and shape[-1] > 0

    def walk(value: Any, depth: int) -> bool:
        nonlocal all_bool
        if depth == len(shape):
            if not is_bool(value):
                all_bool = False
            return True
        if not isinstance(value, (list, tuple)) or len(value) != shape[depth]:
            return False
        return all(walk(one, depth + 1) for one in value)

    if not walk(item, 0):
        return None
    return len(shape) if all_bool else 1


def _key_axis_count(item: object) -> int | None:
    """How many operand axes a raw key item consumes: `bool`, `None`, and `...` consume none; `Mask` its rank."""
    if type(item) is bool or item is None or item is Ellipsis:
        return 0
    if isinstance(item, Mask):
        return len(item.shape)
    if isinstance(item, (list, tuple)):
        return _sequence_axis_count(item)
    return 1


def _align_items(items: tuple[Any, ...], operand: Shape) -> list[tuple[Any, Dim | None]] | None:
    """Pair each item in `items` with the operand axis size it indexes, or None when ambiguous under a `Run`.

    Returns `None` when the key has multiple ellipses, a ragged nested
    sequence, or consumes more axes than a run-free operand has.
    """
    if sum(1 for item in items if item is Ellipsis) > 1:
        return None
    counts: list[int] = []
    for item in items:
        count = _key_axis_count(item)
        if count is None:
            return None
        counts.append(count)
    if not any(isinstance(size, Run) for size in operand):
        walk = _slices.placed(items, len(operand), _raw_count_from(items, counts))
        if walk is None:
            return None
        return [
            (item, cast(Dim, operand[axis]) if count == 1 and axis < len(operand) else None)
            for item, axis, count in walk
        ]
    aligned: list[tuple[Any, Dim | None]] = []
    ellipsis_at: int | None = None
    left = 0
    for idx, (item, count) in enumerate(zip(items, counts, strict=True)):
        if item is Ellipsis:
            ellipsis_at = idx
            break
        if left >= 0 and left + count <= len(operand) and not any(
            isinstance(operand[axis], Run) for axis in range(left, left + count)
        ):
            axis_size: Dim | None = cast(Dim, operand[left]) if count == 1 else None
            left += count
        else:
            left = -1
            axis_size = None
        aligned.append((item, axis_size))
    if ellipsis_at is not None:
        right = len(operand) - 1
        for idx in range(len(items) - 1, ellipsis_at, -1):
            item, count = items[idx], counts[idx]
            if right >= 0 and right - count + 1 >= 0 and not any(
                isinstance(operand[axis], Run) for axis in range(right - count + 1, right + 1)
            ):
                axis_size = cast(Dim, operand[right]) if count == 1 else None
                right -= count
            else:
                right = -1
                axis_size = None
            aligned.append((item, axis_size))
    return aligned


def _raw_count_from(items: tuple[Any, ...], counts: list[int]) -> Callable[[Any], int]:
    """Lookup axis counts by identity for `_slices.placed`."""
    by_id = {id(item): count for item, count in zip(items, counts, strict=True)}
    return lambda item: by_id[id(item)]


def _align_slices(items: tuple[Any, ...], operand: Shape) -> list[tuple[slice, Dim | None]]:
    """Pair each `slice` in `items` with the operand axis size it indexes, or None when ambiguous under a `Run`."""
    aligned = _align_items(items, operand)
    if aligned is None:
        return []
    return [(item, axis_size) for item, axis_size in aligned if type(item) is slice]


def _pinned_int(value: object, facts: Facts | None) -> int | None:
    """An integer value directly, a NumPy integer scalar, or a size pinned to one integer by `facts`."""
    if type(value) is int:
        return value
    if is_scalar_int(value):
        return int(cast(Any, value))
    if isinstance(value, PolyForm):
        d = normalize(value)
        if isinstance(d, int):
            return d
        if facts is not None:
            low, high = bounds(d, facts)
            if low is not None and low == high:
                return low
    return None


def _min_slice_span(
    item: slice,
    axis_size: Dim | None,
    size: int | None,
    start: int | None,
    stop: int | None,
    facts: Facts | None,
    step: int,
) -> int | None:
    """Lower bound on the slice span (`s_stop - s_start` for `step > 0`, `s_start - s_stop` for `step < 0`)."""
    if axis_size is None or isinstance(axis_size, AnyDim):
        return None
    if size is not None:
        size_low: int | None = size
        size_high: int | None = size
    else:
        size_low, size_high = bounds(axis_size, facts)
    if size_low is None or size_low <= 0:
        return None
    if step > 0:
        if item.start is None:
            start_high: int | None = 0
        elif start is not None:
            if start >= 0:
                start_high = start
            elif size_high is not None:
                start_high = max(size_high + start, 0)
            else:
                start_high = None
        else:
            start_high = None
        if item.stop is None:
            stop_low: int | None = size_low
        elif stop is not None:
            stop_low = min(stop, size_low) if stop >= 0 else max(size_low + stop, 0)
        elif isinstance(item.stop, PolyForm):
            sl = bounds(item.stop, facts)[0]
            stop_low = min(sl, size_low) if sl is not None and sl >= 0 else None
        else:
            stop_low = None
        if start_high is not None and stop_low is not None and stop_low > start_high:
            return stop_low - start_high
        return None
    if item.start is None:
        start_low: int | None = size_low - 1
    elif start is not None:
        start_low = min(start, size_low - 1) if start >= 0 else max(size_low + start, -1)
    elif isinstance(item.start, PolyForm):
        sl = bounds(item.start, facts)[0]
        start_low = min(sl, size_low - 1) if sl is not None and sl >= 0 else None
    else:
        start_low = None
    if item.stop is None:
        stop_high: int | None = -1
    elif stop is not None:
        if stop >= 0:
            stop_high = stop
        elif size_high is not None:
            stop_high = max(size_high + stop, -1)
        else:
            stop_high = None
    else:
        stop_high = None
    if start_low is not None and stop_high is not None and start_low > stop_high:
        return start_low - stop_high
    return None


def _slice_step_overflow(
    call: Call,
    answer: Outcome[Any],
    *,
    bound: int = INTP,
    negative_intp: bool = False,
    negative_overflow: bool = False,
) -> str | None:
    """Signed integer slice-step overflow bug shared by JAX, torch, and MLX in `index`.

    With a positive step whose `(stop - start) + step - 1` reaches `bound`,
    torch returns `(0,)` or raises `RuntimeError`, JAX raises `RuntimeError`
    eagerly while `eval_shape` returns `(1,)`, and MLX (`bound=2**31`,
    `negative_overflow=True`) silently returns shape `(0,)` or `(-1,)` for
    both positive and negative steps. With `negative_intp=True`, JAX also
    raises `TypeError` eagerly on step `-2**63` even on axes of size 0 or 1
    while tracing succeeds.
    """
    if isinstance(answer, Refused):
        return None
    key = call["key"]
    items = key if isinstance(key, tuple) else (key,)
    if not any(type(item) is slice and item.step is not None for item in items):
        return None
    facts: Facts | None = call["facts"]
    operand = as_shape(call["shape"])
    bits = bound.bit_length()
    for item, axis_size in _align_slices(items, operand):
        step = _pinned_int(item.step, facts)
        if step is None or step == 0:
            continue
        if step < 0:
            if negative_intp and step == -INTP:
                return f"fails eagerly on a slice with step {-INTP} while tracing succeeds"
            if not negative_overflow or step == -1:
                continue
            start = None if item.start is None else _pinned_int(item.start, facts)
            stop = None if item.stop is None else _pinned_int(item.stop, facts)
            size = None if axis_size is None else _pinned_int(axis_size, facts)
            if size is not None and size < 0:
                continue
            start_known = item.start is None or start is not None
            stop_known = item.stop is None or stop is not None
            if size is not None and start_known and stop_known:
                s_start, s_stop, s_step = slice(start, stop, step).indices(size)
                if s_start > s_stop and (s_start - s_stop) + (-s_step) - 1 >= bound:
                    return (
                        f"overflows signed {bits}-bit arithmetic in slice length for step {step} "
                        f"over {s_start - s_stop} elements"
                    )
            elif (
                (min_span := _min_slice_span(item, axis_size, size, start, stop, facts, step)) is not None
                and min_span + (-step) - 1 >= bound
            ):
                return (
                    f"overflows signed {bits}-bit arithmetic in slice length for step {step} "
                    f"over at least {min_span} elements"
                )
            elif -step >= bound // 2:
                if size is not None and (size == 0 or (size == 1 and -step < bound)):
                    continue
                if (
                    axis_size is not None
                    and not isinstance(axis_size, AnyDim)
                    and at_most(axis_size, bound - (-step), facts)
                ):
                    continue
                if start_known and stop_known and start is not None and stop is not None:
                    if start >= 0 and stop >= 0 and start <= stop:
                        continue
                    if start < 0 and stop < 0 and start <= stop:
                        continue
                return (
                    f"may overflow signed {bits}-bit arithmetic in slice length for step {step} "
                    f"on an axis whose size is not proven at most {bound - (-step)}"
                )
            continue
        if step == 1:
            continue
        start = None if item.start is None else _pinned_int(item.start, facts)
        stop = None if item.stop is None else _pinned_int(item.stop, facts)
        size = None if axis_size is None else _pinned_int(axis_size, facts)
        if size is not None and size < 0:
            continue
        start_known = item.start is None or start is not None
        stop_known = item.stop is None or stop is not None
        if size is not None and start_known and stop_known:
            s_start, s_stop, s_step = slice(start, stop, step).indices(size)
            if s_stop > s_start and (s_stop - s_start) + s_step - 1 >= bound:
                return (
                    f"overflows signed {bits}-bit arithmetic in slice length for step {step} "
                    f"over {s_stop - s_start} elements"
                )
        elif (
            (min_span := _min_slice_span(item, axis_size, size, start, stop, facts, step)) is not None
            and min_span + step - 1 >= bound
        ):
            return (
                f"overflows signed {bits}-bit arithmetic in slice length for step {step} "
                f"over at least {min_span} elements"
            )
        elif step >= bound // 2:
            if size is not None and (size == 0 or (size == 1 and step < bound)):
                continue
            if axis_size is not None and not isinstance(axis_size, AnyDim) and at_most(axis_size, bound - step, facts):
                continue
            if start_known and stop_known and start is not None and stop is not None:
                if start >= 0 and stop >= 0 and stop <= start:
                    continue
                if start < 0 and stop < 0 and stop <= start:
                    continue
            return (
                f"may overflow signed {bits}-bit arithmetic in slice length for step {step} "
                f"on an axis whose size is not proven at most {bound - step}"
            )
    return None


def _has_overflowing_sequence_int(value: object, bound: int) -> bool:
    """Whether a nested list or tuple contains a non-bool Python int outside `[-bound, bound - 1]`."""
    if isinstance(value, int) and not isinstance(value, bool):
        return not (-bound <= value < bound)
    if isinstance(value, (list, tuple)):
        return any(_has_overflowing_sequence_int(item, bound) for item in value)
    return False


def _triggers_jax_gather(item: object) -> bool:
    """Whether `item` puts JAX indexing on the gather or mask path that adds `axis_size` before int conversion."""
    if is_bool(item) or isinstance(item, (Mask, list, tuple)):
        return True
    return isinstance(item, IntArray) and len(item.shape) > 0


def _negative_int_beside_advanced(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `index`: a negative Python int below `-bound` beside an index array or mask.

    On its gather and boolean-mask paths, JAX adds `axis_size` to a bare
    negative Python `int` before converting it to the mode's default signed
    integer (`int32` in `jax32`, `int64` in `jax64`). Thus `v < -bound`
    succeeds whenever `v + axis_size >= -bound` (for example `(1, 2)` with
    `(IntArray((1,)), -2**31 - 1)` in 32-bit mode), whereas basic indexing,
    values with `v + axis_size < -bound`, positive values `>= bound`, and
    overflowing ints inside a list or tuple still raise `OverflowError`.
    """
    if not isinstance(answer, Refused) or answer.refusal.kind != "argument-overflow":
        return None
    key = call["key"]
    if not isinstance(key, tuple) or not any(_triggers_jax_gather(item) for item in key):
        return None
    bound = default_int_bound()
    if any(_has_overflowing_sequence_int(item, bound) for item in key if isinstance(item, (list, tuple))):
        return None
    has_neg_overflow = False
    for item in key:
        if isinstance(item, int) and not isinstance(item, bool):
            if item >= bound:
                return None
            if item < -bound:
                has_neg_overflow = True
    if not has_neg_overflow:
        return None
    aligned = _align_items(key, as_shape(call["shape"]))
    if aligned is None:
        return None
    facts: Facts | None = call["facts"]
    has_none_bool_scalar = any(item is None for item in key) and any(
        is_bool(item) or (isinstance(item, Mask) and not item.shape) for item in key
    )
    for item, axis_size in aligned:
        if isinstance(item, int) and not isinstance(item, bool) and item < -bound:
            # With both `None` and a boolean scalar, JAX's axis misplacement can align `-bound - 1`
            # against an inserted axis of size 1 so `-bound - 1 + 1 == -bound` succeeds even on size 0.
            if has_none_bool_scalar and item == -bound - 1:
                continue
            if axis_size is not None and not isinstance(axis_size, AnyDim):
                if at_most(axis_size, -bound - item - 1, facts):
                    return None
    return (
        "adds axis size to a negative int beside an index array or mask before converting to the default integer, "
        f"so a value below {-bound} may succeed instead of raising OverflowError"
    )


def _is_int_item(item: object) -> bool:
    """Whether a raw index item is a non-bool integer or symbolic size."""
    return (type(item) is int) or is_scalar_int(item) or isinstance(item, (PolyForm, AnyDim))


def _in_axis_bounds(item: object, axis_size: Dim | None, facts: Facts | None) -> bool:
    """Whether an integer index item is proven within `[-axis_size, axis_size - 1]`."""
    if axis_size is None or isinstance(axis_size, AnyDim) or isinstance(item, AnyDim):
        return False
    value: Dim = int(cast(Any, item)) if is_scalar_int(item) else cast(Dim, item)
    lo_sum = bounds(dims_add(axis_size, value), facts)[0]
    lo_diff = bounds(dims_sub(axis_size, value), facts)[0]
    return lo_sum is not None and lo_sum >= 0 and lo_diff is not None and lo_diff >= 1


def _slice_step_past_int32_beside_advanced(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `index`: a slice step outside signed `int32` beside an index array, mask, or out-of-range int.

    In JAX 0.12.1 (both 32-bit and 64-bit modes, including under `eval_shape`),
    indexing with an advanced index or an integer outside its axis bounds and a
    slice whose step leaves signed 32-bit integers fails with `OverflowError`.
    """
    if isinstance(answer, Refused):
        return None
    key = call["key"]
    if not isinstance(key, tuple):
        return None
    facts: Facts | None = call["facts"]
    has_step_past_int32 = False
    for item in key:
        if type(item) is not slice or item.step is None:
            continue
        step = _pinned_int(item.step, facts)
        if step is not None and not -C_INT <= step < C_INT:
            has_step_past_int32 = True
            break
        if isinstance(item.step, PolyForm) and (
            at_least(item.step, C_INT, facts) or at_most(item.step, -C_INT - 1, facts)
        ):
            has_step_past_int32 = True
            break
    if not has_step_past_int32:
        return None
    if any(is_bool(item) or isinstance(item, (IntArray, Mask, list, tuple)) for item in key):
        return "refuses a slice step outside signed 32-bit int beside an index array or mask"
    if not any(_is_int_item(item) for item in key):
        return None
    aligned = _align_items(key, as_shape(call["shape"]))
    if aligned is None or any(
        _is_int_item(item) and not _in_axis_bounds(item, axis_size, facts) for item, axis_size in aligned
    ):
        return "refuses a slice step outside signed 32-bit int beside an integer that may be out of range"
    return None


def _narrow_numpy_int_overflow(
    call: Call,
    answer: Outcome[Any],
    arg_name: str,
    *,
    flattens_without_axis: bool = False,
    check_unsigned_mode: bool = False,
) -> str | None:
    """JAX computes `repeat`/`pad` result sizes in the dtype of a narrow NumPy integer argument, which may overflow."""
    if isinstance(answer, Refused):
        return None
    narrow = [
        dt
        for raw in functions._leaves(call[arg_name])[0]
        if is_numpy_scalar(raw)
        and (dt := getattr(raw, "dtype", None)) is not None
        and dt.kind in ("i", "u")
        and dt.itemsize < 8
    ]
    if not narrow:
        return None
    if check_unsigned_mode:
        mode = call.get("mode")
        if mode is not None and mode != "constant" and any(dt.kind == "u" for dt in narrow):
            return (
                f"negates a narrow NumPy integer pad width in mode {mode!r}, "
                "which may wrap or raise TypeError for unsigned types"
            )
    reason = "computes result sizes in the dtype of a narrow NumPy integer argument, which may overflow"
    max_val = min(
        (1 << (dt.itemsize * 8 - 1)) - 1 if dt.kind == "i" else (1 << (dt.itemsize * 8)) - 1
        for dt in narrow
    )
    operand = as_shape(call["shape"])
    if any(isinstance(d, (Run, AnyDim)) for d in operand):
        return reason
    sizes: list[Dim] = list(cast(Sizes, operand))
    if flattens_without_axis and call.get("axis") is None and operand:
        sizes.append(prod(cast(Sizes, operand)))
    out_shape: Shape = (
        answer.value
        if isinstance(answer, Known)
        else answer.likely.value
        if isinstance(answer, Unknown) and isinstance(answer.likely, Known)
        else ()
    )
    if any(isinstance(d, (Run, AnyDim)) for d in out_shape):
        return reason
    sizes.extend(cast(Sizes, out_shape))
    facts: Facts | None = call["facts"]
    if all(not isinstance(d, AnyDim) and at_most(d, max_val, facts) for d in sizes):
        return None
    return reason


def _jax_index_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's `index` bugs: boolean scalar with `None`, negative int, slice-step overflow, and `int32` step."""
    return (
        _boolean_scalar_key(call, answer)
        or _negative_int_beside_advanced(call, answer)
        or _slice_step_overflow(call, answer, negative_intp=True)
        or _slice_step_past_int32_beside_advanced(call, answer)
    )


def _repeat_total_overflow(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `repeat`: a sequence of counts whose total passes the mode's default signed integer range."""
    if isinstance(answer, Refused):
        return None
    repeats = call["repeats"]
    if functions._one_count(repeats):
        return None
    bound = default_int_bound()
    facts: Facts | None = call["facts"]
    counts = functions._counts(repeats)
    total: Dim = 0
    for count in counts:
        if isinstance(count, AnyDim):
            return None
        total = dims_add(total, count)
    if at_least(total, bound, facts):
        return f"overflows signed {bound.bit_length()}-bit integer total of repeat counts"
    return None


def _jax_pad_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's `pad` bugs: statistic of an empty axis, and narrow NumPy integer width overflow/negation."""
    return _statistic_of_nothing(call, answer) or _narrow_numpy_int_overflow(
        call, answer, "pad_width", check_unsigned_mode=True
    )


def _jax_repeat_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's `repeat` bugs: negative counts in a sequence, narrow NumPy integer count overflow, and total overflow."""
    return (
        _negative_counts(call, answer)
        or _narrow_numpy_int_overflow(call, answer, "repeats", flattens_without_axis=True)
        or _repeat_total_overflow(call, answer)
    )


def _jax_tile_intp_neg(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `tile`: repetition `-2**63` triggers an internal `AssertionError` instead of `MLIRError`.

    In JAX 0.12.1 (both 32-bit and 64-bit modes), `jnp.tile(x, -2**63)` and
    `jnp.tile(x, (-2**63,))` hit an internal `AssertionError`, whereas
    `-2**63 + 1` and `-1` raise `MLIRError`.
    """
    if not isinstance(answer, Refused) or answer.refusal.kind != "negative-size":
        return None
    facts: Facts | None = call["facts"]
    for raw in functions._leaves(call["reps"])[0]:
        count = functions._count(raw)
        if not isinstance(count, AnyDim) and equal(count, -INTP, facts):
            return f"hits an internal AssertionError in tile for repetition {-INTP} instead of MLIRError"
    return None


JAX_BUGS: dict[Rule, Bug] = {
    Rule.INDEX: _jax_index_bugs,
    Rule.MOVEAXIS: _repeated_destination,
    Rule.PAD: _jax_pad_bugs,
    Rule.REPEAT: _jax_repeat_bugs,
    Rule.TILE: _jax_tile_intp_neg,
    Rule.UFUNC_DTYPE: _ufunc_bugs,
    Rule.UFUNC_DTYPES: _ufunc_bugs,
}
"""The calls where JAX has a bug: they answer `Unknown` under JAX, in both modes."""

JAX_HELD: frozenset[Rule] = PLAIN | frozenset({
    # Their property tests pass with JAX as the oracle, in both modes.
    Rule.ARG_REDUCE, Rule.ARGWHERE, Rule.BROADCAST, Rule.BROADCAST_ARRAYS, Rule.BROADCAST_TO, Rule.CLIP,
    Rule.COLUMN_STACK, Rule.CONCATENATE, Rule.CUMULATIVE, Rule.DIFF, Rule.DOT, Rule.DSTACK, Rule.EXPAND_DIMS,
    Rule.FLATNONZERO, Rule.HSTACK, Rule.INDEX, Rule.INNER, Rule.LIKE, Rule.MATMUL, Rule.MOVEAXIS, Rule.NONZERO,
    Rule.OUTER, Rule.PAD, Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.REPEAT, Rule.RESHAPE, Rule.SEARCHSORTED, Rule.SQUEEZE,
    Rule.STACK, Rule.SWAPAXES, Rule.TENSORDOT, Rule.TILE, Rule.TRANSPOSE, Rule.VECDOT, Rule.VSTACK, Rule.WHERE,
    # JAX's generated tables, asked of JAX again in CI (`tools/generate_tables.py --check`).
    Rule.CAN_CAST, Rule.PRODUCT_DTYPE, Rule.REDUCE_DTYPE, Rule.RESULT_TYPE, Rule.UFUNC_DTYPE, Rule.UFUNC_DTYPES,
    Rule.UFUNC_METHOD_DTYPE,
})
"""The rules that answer for JAX, in both modes: `sr.library("jax")` and `sr.library("jax", x64=True)`.

The plain helpers, those whose property tests pass with JAX as the oracle,
and the element types. Not `partition` and `argpartition`, which JAX reads
otherwise (`kth` must be one integer and `axis` not `None`), nor the rules
no property test checks against JAX: `broadcast_pair`, `match_pair`,
`slice_length` and `function_shape`.
"""

def _is_bf16(operand: object, dtypes: Dtypes) -> bool:
    """Whether `operand` is a `bfloat16` array type or `ZeroD('bfloat16')`."""
    inner = operand.dtype if isinstance(operand, _dtypes.ZeroD) else operand
    return dtypes.canonical(inner) == "bfloat16"


def _torch_ufunc_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """torch's bug in `power`: `bfloat16` with `0j` or `1+0j` works on one element only.

    torch gives `bcomplex32` for `()` and `(1,)`, and raises
    `NotImplementedError: "fill_cpu" not implemented for 'BComplex32'`
    for `(3,)` and `(0,)`. The table asks a Python number at `(1,)` only,
    so the answer here is `Unknown`.
    """
    name, operands = call["name"], call["operands"]
    if name not in _dtypes._POWER_OPERATOR or len(operands) != 2 or not isinstance(answer, Known):
        return None
    dtypes = LIBRARY.get().dtypes
    a, b = operands
    if (
        (_is_bf16(a, dtypes) and isinstance(b, complex) and b in (0, 1))
        or (isinstance(a, complex) and a in (0, 1) and _is_bf16(b, dtypes))
    ):
        return (
            f"answers {name} of bfloat16 and 0j or 1+0j on one element only, "
            "and raises NotImplementedError for 0 or 3 elements"
        )
    return None


_SYMINT_MIN = -(INTP // 2)
"""The smallest concrete integer stored inline in torch's `SymIntArrayRef` (`-2**62`)."""


def _torch_index_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """torch's bug in `index`: signed `int64` slice-step overflow."""
    return _slice_step_overflow(call, answer, negative_intp=False)


def _torch_repeat_stride_overflow(call: Call, answer: Outcome[Any]) -> str | None:
    """torch's bug in `repeat`: large count on an empty tensor overflows internal stride/numel arithmetic.

    With `axis` given on an empty tensor, torch can raise `RuntimeError`
    (`Stride calculation overflowed`, `numel: integer multiplication
    overflow`, or `SymIntArrayRef` heap-allocated `SymInt`) even when the
    output shape is empty: e.g. `repeat((0, 2), 2**62, axis=0)` overflows
    `2**62 * 2 >= 2**63`, while `repeat((0, 2), 2**62 - 1, axis=0)` and
    `repeat((0, 1), 2**63 - 1, axis=0)` succeed. It also overflows on
    non-zero repeated axes of empty tensors such as
    `repeat((0, 2), 2**62, axis=1)` and `repeat((2, 3, 0), 2**62 - 1, axis=2)`.
    """
    if not isinstance(answer, Known) or call["axis"] is None:
        return None
    facts: Facts | None = call["facts"]
    counts = functions._counts(call["repeats"])
    if len(counts) != 1:
        return None
    count = counts[0]
    count_int = _pinned_int(count, facts)
    if count_int is None:
        if isinstance(count, AnyDim):
            return None
        low, high = bounds(count, facts)
        if low is not None and (low == high or low >= 1):
            count_int = low
        else:
            return None
    if count_int <= 0:
        return None
    operand = as_shape(call["shape"])
    if not operand:
        return None
    has_zero = False
    has_unbounded = False
    known_prod = 1
    for d in operand:
        if isinstance(d, Run):
            has_zero = True
            has_unbounded = True
            continue
        size_int = _pinned_int(d, facts)
        if size_int is not None:
            if size_int == 0:
                has_zero = True
            else:
                known_prod *= size_int
        elif isinstance(d, AnyDim):
            has_zero = True
            has_unbounded = True
        else:
            low, high = bounds(d, facts)
            if low is None or low == 0:
                has_zero = True
            if high is None:
                has_unbounded = True
            elif high >= 1:
                known_prod *= high
    if has_zero and (count_int * known_prod >= INTP or (has_unbounded and count_int >= INTP // 2)):
        return "overflows internal stride calculation when repeating an empty axis by a large count"
    return None


def _torch_tile_symint_overflow(call: Call, answer: Outcome[Any]) -> str | None:
    """torch's bug in `tile`: a repetition below `-2**62` fails `SymIntArrayRef` even on an empty array.

    `torch.tile(torch.empty((0,)), (-2**62,))` returns `(0,)`, while
    `(-2**62 - 1,)` and `(-2**63,)` raise `RuntimeError` because the
    non-owning `IntArrayRef` conversion rejects heap-allocated `SymInt`
    values outside the inline range.
    """
    if not isinstance(answer, Known):
        return None
    facts: Facts | None = call["facts"]
    for count in functions._counts(call["reps"]):
        value = _pinned_int(count, facts)
        if value is not None:
            if value < _SYMINT_MIN:
                return f"refuses a negative repetition below {_SYMINT_MIN} in SymIntArrayRef even on an empty array"
        elif not isinstance(count, AnyDim):
            low, high = bounds(count, facts)
            if (low is not None and low < _SYMINT_MIN) or (high is not None and high < _SYMINT_MIN):
                return f"refuses a negative repetition below {_SYMINT_MIN} in SymIntArrayRef even on an empty array"
    return None


TORCH_BUGS: dict[Rule, Bug] = {
    Rule.INDEX: _torch_index_bugs,
    Rule.REPEAT: _torch_repeat_stride_overflow,
    Rule.TILE: _torch_tile_symint_overflow,
    Rule.UFUNC_DTYPE: _torch_ufunc_bugs,
    Rule.UFUNC_DTYPES: _torch_ufunc_bugs,
}
"""The calls where torch has a bug: they answer `Unknown` under torch."""

TORCH_HELD: frozenset[Rule] = PLAIN | frozenset({
    # Their property tests pass with torch as the oracle.
    Rule.ARG_REDUCE, Rule.ARGWHERE, Rule.BROADCAST, Rule.BROADCAST_ARRAYS, Rule.BROADCAST_TO, Rule.CLIP,
    Rule.COLUMN_STACK, Rule.CONCATENATE, Rule.CUMULATIVE, Rule.DIFF, Rule.DOT, Rule.DSTACK, Rule.EXPAND_DIMS,
    Rule.HSTACK, Rule.INDEX, Rule.INNER, Rule.LIKE, Rule.MATMUL, Rule.MOVEAXIS, Rule.OUTER, Rule.PAD, Rule.REDUCE,
    Rule.REDUCE_SHAPE, Rule.REPEAT, Rule.RESHAPE, Rule.SEARCHSORTED, Rule.SQUEEZE, Rule.STACK, Rule.SWAPAXES,
    Rule.TENSORDOT, Rule.TILE, Rule.TRANSPOSE, Rule.VECDOT, Rule.VSTACK, Rule.WHERE,
    # torch's generated tables, asked of torch again in CI (`tools/generate_tables.py --check`).
    Rule.CAN_CAST, Rule.PRODUCT_DTYPE, Rule.REDUCE_DTYPE, Rule.RESULT_TYPE, Rule.UFUNC_DTYPE, Rule.UFUNC_DTYPES,
    Rule.UFUNC_METHOD_DTYPE,
})
"""The rules that answer for torch: `sr.library("torch")`.

The plain helpers, those whose property tests pass with torch as the
oracle, and the element types. Not the rules of functions torch does not
have (`partition`, `argpartition`, `flatnonzero`, and `nonzero`, whose
torch function is NumPy's `argwhere`), nor the rules no property test
checks against torch: `broadcast_pair`, `match_pair`, `slice_length` and
`function_shape`.
"""

TORCH_NOT_HELD: dict[Rule, str] = {
    Rule.PARTITION: "torch has no partition",
    Rule.ARGPARTITION: "torch has no argpartition",
    Rule.FLATNONZERO: "torch has no flatnonzero",
    Rule.NONZERO: "torch's nonzero is NumPy's argwhere, and its nonzero(as_tuple=True) takes an array with no axes",
}
"""Why torch does not answer for a rule it does not hold, where there is more to say than that it is not checked."""

def _ranks_apart(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `vecdot`: operands of different ranks.

    MLX does not move the axis to the end of each operand. It brings a
    negative axis into range by the larger rank, needs it in range of both,
    compares the two sizes at that place counted from the front of each,
    and then broadcasts the operands as they are and sums over the axis:
    `vecdot(a(0,), a(0, 1), axis=0)` is `(0,)` where NumPy gives `(1,)`, and
    `vecdot(a(0,), a(0, 0), axis=-1)` is refused where NumPy gives `(0,)`.
    With the ranks equal it answers as NumPy. A call the rule refuses for
    the operands or the axis alone, an operand with no axes or an axis
    that is not one integer, MLX refuses too, and is answered. A run of
    axes leaves the ranks open.
    """
    if isinstance(answer, Refused) and answer.refusal.kind in ("vecdot-scalar", "axis-not-integer"):
        return None
    a, b = as_shape(call["a"]), as_shape(call["b"])
    if not any(isinstance(size, Run) for size in (*a, *b)) and len(a) == len(b):
        return None
    return "reads the axis of operands of different ranks from the front of each, then broadcasts them as they are"


def _lone_operand(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `concatenate`: one operand, which it returns as it is.

    `concatenate([a()], axis=0)` is `()` and `concatenate([a(2,)], axis=3)`
    is `(2,)`, where NumPy, and MLX itself beside a second operand, refuse
    the array with no axes and the axis out of range. Where the rule
    answers, the result is the operand, as MLX's is; `axis=None` flattens
    it, as NumPy does.
    """
    if len(call["shapes"]) != 1 or call["axis"] is None or isinstance(answer, Known):
        return None
    return "returns one operand as it is, reading neither the axis nor the operand's axes"


def _edge_of_nothing(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `pad`: mode `"edge"` of an axis that may hold no element, padded on either side.

    MLX pads an empty axis by its edge, which is not there, where both sides
    are padded, and refuses it where one side alone is: `(0,)` padded by 1
    is `(2,)` and by `(0, 1)` refused, `ValueError`, where NumPy refuses
    both. An empty axis left unpadded `(0, 0)` is returned unchanged, even
    when other axes are padded. Widths refused in every mode are answered.
    """
    if not _pads_nothing(call, answer, frozenset({"edge"})):
        return None
    facts = call["facts"]
    sizes = as_shape(call["shape"])
    pad_width = call["pad_width"]
    if any(isinstance(size, Run) for size in sizes):
        read = functions._pad_pairs(pad_width, 1, False, False)
        if not isinstance(read, Refused):
            pairs, _ = read
            if len(pairs) == 1 and equal(pairs[0][0], 0, facts) and equal(pairs[0][1], 0, facts):
                return None
    else:
        read = functions._pad_pairs(pad_width, len(sizes), False, False)
        if not isinstance(read, Refused):
            pairs, _ = read
            if all(
                (not isinstance(size, Run) and at_least(size, 1, facts))
                or (equal(before, 0, facts) and equal(after, 0, facts))
                for size, (before, after) in zip(sizes, pairs, strict=True)
            ):
                return None
    return "pads in mode 'edge' an axis that may hold no element, by an edge it does not have"


def _median_of_no_axes(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `median`: `axis=()` on an array with axes.

    MLX flattens the axes given to one before it takes the median, and
    refuses to flatten none, `ValueError`: `median(a(2, 3), axis=())` is
    refused where NumPy gives `(2, 3)`. An array with no axes is answered.
    """
    axis = call["axis"]
    if (
        call["name"] != Reduction.MEDIAN
        or not isinstance(axis, (tuple, list))
        or len(axis)
        or not as_shape(call["shape"])
    ):
        return None
    return "refuses median over no axes, axis=(), of an array with axes"


def _broadcast_int32_overflow(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `broadcast_shapes`: an axis size outside signed 32-bit int aborts the process.

    `mx.broadcast_shapes((0,), (2**31,))` terminates with `SIGABRT` in MLX
    0.32.5; single-operand `(2**31,)` raises `OverflowError`.
    """
    facts = call["facts"]
    token = ACTIVE.set(facts)
    try:
        sizes = [
            size
            for shape in call["shapes"]
            for size in as_shape(elementwise._one_axis(shape))  # type: ignore[arg-type]
            if not isinstance(size, Run)
        ]
        if outside_int32(sizes) is not None:
            return "aborts on broadcast_shapes with a dimension outside signed 32-bit int"
    finally:
        ACTIVE.reset(token)
    return None


def _mlx_like_numpy_scalar(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `like`: a bare NumPy integer scalar as `shape` raises `RuntimeError: std::bad_cast`.

    `mx.zeros(2, dtype=mx.float32)` and `mx.zeros((np.int64(2),), ...)`
    succeed, while `mx.zeros(np.int64(2), ...)` (and `int32`, `int8`,
    `uint8`, including negative or out-of-range values) raises
    `RuntimeError: std::bad_cast` before shape checks.
    """
    if is_numpy_scalar(call["new_shape"]):
        return "raises RuntimeError (std::bad_cast) in mx.zeros when shape is a bare NumPy integer scalar"
    return None


def _mlx_index_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `index`: signed `int32` slice-step overflow silently gives size 0 or negative."""
    return _slice_step_overflow(call, answer, bound=C_INT, negative_overflow=True)


MLX_BUGS: dict[Rule, Bug] = {
    Rule.BROADCAST: _broadcast_int32_overflow,
    Rule.CONCATENATE: _lone_operand,
    Rule.INDEX: _mlx_index_bugs,
    Rule.LIKE: _mlx_like_numpy_scalar,
    Rule.PAD: _edge_of_nothing,
    Rule.REDUCE_SHAPE: _median_of_no_axes,
    Rule.VECDOT: _ranks_apart,
}
"""The calls where MLX has a bug: they answer `Unknown` under MLX."""

MLX_HELD: frozenset[Rule] = PLAIN | frozenset({
    # Their property tests pass with MLX as the oracle.
    Rule.ARG_REDUCE, Rule.BROADCAST, Rule.BROADCAST_ARRAYS, Rule.BROADCAST_TO, Rule.CLIP, Rule.CONCATENATE,
    Rule.CUMULATIVE, Rule.DIFF, Rule.EXPAND_DIMS, Rule.INDEX, Rule.INNER, Rule.LIKE, Rule.MATMUL, Rule.MOVEAXIS,
    Rule.OUTER, Rule.PAD, Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.REPEAT, Rule.RESHAPE, Rule.SEARCHSORTED, Rule.SQUEEZE,
    Rule.STACK, Rule.SWAPAXES, Rule.TENSORDOT, Rule.TILE, Rule.TRANSPOSE, Rule.VECDOT, Rule.WHERE,
    # MLX's generated tables, asked of MLX again in CI (`tools/generate_tables.py --check`).
    Rule.CAN_CAST, Rule.PRODUCT_DTYPE, Rule.REDUCE_DTYPE, Rule.RESULT_TYPE, Rule.UFUNC_DTYPE, Rule.UFUNC_DTYPES,
    Rule.UFUNC_METHOD_DTYPE,
})
"""The rules that answer for MLX.

The plain helpers, those whose property tests pass with MLX as the
oracle, and the element types. Not the rules of functions MLX does not
have (`dot`, `hstack`, `vstack`, `dstack`, `column_stack`, `argwhere`,
`nonzero` and `flatnonzero`), nor `partition` and `argpartition`, whose
`kth` MLX reads otherwise (`MLX_NOT_HELD`), nor the four rules no property
test checks against any library: `broadcast_pair`, `match_pair`, `slice_length`
and `function_shape`.
"""

MLX_NOT_HELD: dict[Rule, str] = {
    Rule.DOT: "MLX has no dot",
    Rule.HSTACK: "MLX has no hstack",
    Rule.VSTACK: "MLX has no vstack",
    Rule.DSTACK: "MLX has no dstack",
    Rule.COLUMN_STACK: "MLX has no column_stack",
    Rule.ARGWHERE: "MLX has no argwhere: a result whose shape is read from the values is not in MLX",
    Rule.NONZERO: "MLX has no nonzero: a result whose shape is read from the values is not in MLX",
    Rule.FLATNONZERO: "MLX has no flatnonzero: a result whose shape is read from the values is not in MLX",
    Rule.PARTITION: "MLX's partition takes one kth only, and checks it against the axis even of an empty array",
    Rule.ARGPARTITION: "MLX's argpartition takes one kth only, and checks it against the axis even of an empty array",
}
"""Why MLX does not answer for a rule it does not hold, where there is more to say than that it is not checked."""

ARRAY_API_STRICT_BUGS: dict[Rule, Bug] = {}
"""The calls where array-api-strict has a bug: they answer `Unknown` under it."""

ARRAY_API_STRICT_HELD: frozenset[Rule] = PLAIN | frozenset({
    # Their property tests pass with array-api-strict as the oracle.
    Rule.ARG_REDUCE, Rule.BROADCAST, Rule.BROADCAST_ARRAYS, Rule.BROADCAST_TO, Rule.CLIP, Rule.CONCATENATE,
    Rule.CUMULATIVE, Rule.DIFF, Rule.EXPAND_DIMS, Rule.INDEX, Rule.LIKE, Rule.MATMUL, Rule.MOVEAXIS, Rule.OUTER,
    Rule.REDUCE, Rule.REDUCE_SHAPE, Rule.REPEAT, Rule.RESHAPE, Rule.SEARCHSORTED, Rule.SQUEEZE, Rule.STACK,
    Rule.TENSORDOT, Rule.TILE, Rule.TRANSPOSE, Rule.VECDOT, Rule.WHERE,
    # array-api-strict's generated tables, asked of it again in CI (`tools/generate_tables.py --check`).
    Rule.CAN_CAST, Rule.PRODUCT_DTYPE, Rule.REDUCE_DTYPE, Rule.RESULT_TYPE, Rule.UFUNC_DTYPE, Rule.UFUNC_DTYPES,
    Rule.UFUNC_METHOD_DTYPE,
})
"""The rules that answer for array-api-strict, the Array API standard and nothing more.

The plain helpers, those whose property tests pass with array-api-strict
as the oracle, and the element types. Not the rules of functions the
standard does not have (`ARRAY_API_STRICT_NOT_HELD`), nor the four rules no
property test checks against any library: `broadcast_pair`, `match_pair`,
`slice_length` and `function_shape`, nor `nonzero`, which no property test
checks against array-api-strict.
"""

ARRAY_API_STRICT_NOT_HELD: dict[Rule, str] = {
    name: f"the Array API has no {name}"
    for name in (
        Rule.DOT, Rule.INNER, Rule.SWAPAXES, Rule.HSTACK, Rule.VSTACK, Rule.DSTACK, Rule.COLUMN_STACK, Rule.PAD,
        Rule.PARTITION, Rule.ARGPARTITION, Rule.ARGWHERE, Rule.FLATNONZERO,
    )
}
"""Why array-api-strict does not answer for a rule it does not hold: the standard has no such function."""

UNKNOWN_BY_DESIGN: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "torch": (
        # torch takes several `...`, and which axes each stands for is not modelled.
        "an index with several '...' is taken",
        # torch's reductions differ over a tuple of axes, `axis=()` and keepdims: `reduce` has no name.
        "the reductions of torch differ",
        # torch's broadcast_to makes a tensor of a negative size where the target holds a 0.
        "broadcast_to: torch makes a tensor of a negative size",
        # torch.cat has no dim=None and torch.count_nonzero no keepdim: no call stands for them (#162).
        "torch's concatenate takes no axis=None",
        "torch's count_nonzero takes no keepdims",
        # torch refuses some wraps longer than the rest of a cropped axis, by where the copies overlap in memory (#354).
        "pad: mode 'wrap' may crop and pad at once",
    ),
    # JAX's quantile family keeps an axis for keepdims=True on an array with no axes: `reduce` has no name.
    "jax": ("the reductions of jax differ",),
    "mlx": (
        # MLX's reductions differ over empty arrays: `argmax` refuses any, `median` one whose axes reduced are empty.
        "the reductions of mlx differ",
        "the arg reductions of mlx differ",
        # MLX's pad has the modes constant and edge only: the rules answer no other.
        "pad: mlx's pad has no mode",
        # MLX's gather from an empty axis reads some slices of the key before it and others after.
        "index: mlx takes positions",
        # MLX's slice divides by its step: a step of 0 is `(0,)` on Apple silicon and ends the process on x86-64.
        "index: mlx's slice divides by its step",
        # MLX brings a negative integer of a tuple into range twice: the rules answer an axis that may be so.
        "index: mlx brings a negative integer of a tuple into range twice",
    ),
    "array-api-strict": (
        # The Array API's zeros_like takes no shape=: no call stands for it.
        "zeros_like takes no shape=",
        # cumulative_sum accepts 0-d arrays with axis=0/-1 while cumulative_prod raises ValueError (#473).
        "the cumulative functions of array-api-strict differ",
    ),
})
"""Phrases in the reasons a library's rules give `Unknown` for known sizes by its decisions, not for want of a rule."""

MEASURED: dict[str, tuple[Library, Mapping[Rule, Bug], frozenset[Rule]]] = {
    "jax32": (JAX32, JAX_BUGS, JAX_HELD),
    "jax64": (JAX64, JAX_BUGS, JAX_HELD),
    "torch": (TORCH, TORCH_BUGS, TORCH_HELD),
    "mlx": (MLX, MLX_BUGS, MLX_HELD),
    "array-api-strict": (ARRAY_API_STRICT, ARRAY_API_STRICT_BUGS, ARRAY_API_STRICT_HELD),
}
"""Each profile, its bugs and its rules held, by the name the measurement gives the library (`tools/libraries.py`)."""

_NAMED_PROFILES: dict[str, Library] = {
    "numpy": NUMPY,
    **{name: profile for name, (profile, _, _) in MEASURED.items()},
}
"""Each built-in library profile by the key `LibraryDtypes` pickles under."""


def _library_dtypes(key: str) -> LibraryDtypes:
    """`LibraryDtypes` for a built-in library profile key, as a pickle reads it back."""
    if key == "jax32":
        return library("jax").dtypes
    if key == "jax64":
        return library("jax", x64=True).dtypes
    return library(key).dtypes


_LIBRARY_CACHE_SIZE = 64
"""Most limited `Dialect` objects (`max_axes` or `max_size` set) kept in the process cache."""

_LIBRARY_LOCK = threading.Lock()
_DEFAULT_DIALECTS: dict[tuple[Any, ...], Dialect] = {}
_LIMITED_DIALECTS: OrderedDict[tuple[Any, ...], Dialect] = OrderedDict()


def _reset_library_lock() -> None:
    # The parent may have forked while another thread held this lock.
    global _LIBRARY_LOCK
    _LIBRARY_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_library_lock)


def _cached(
    build: Callable[..., Dialect],
    max_axes: int | None,
    max_size: int | None,
    *settings: Any,
) -> Dialect:
    """Look up or build a cached `Dialect` under `_LIBRARY_LOCK`.

    Unlimited dialects (`max_axes` and `max_size` both None) are kept for
    the life of the process; limited dialects are held in a bounded LRU
    cache of `_LIBRARY_CACHE_SIZE` entries.
    """
    axes_limit, size_limit = _limit("max_axes", max_axes), _limit("max_size", max_size)
    key = (build, *settings, axes_limit, size_limit)
    with _LIBRARY_LOCK:
        if axes_limit is None and size_limit is None:
            cached = _DEFAULT_DIALECTS.get(key)
            if cached is None:
                cached = build(*settings, None, None)
                _DEFAULT_DIALECTS[key] = cached
            return cached
        cached = _LIMITED_DIALECTS.get(key)
        if cached is not None:
            _LIMITED_DIALECTS.move_to_end(key)
            return cached
        built = build(*settings, axes_limit, size_limit)
        _LIMITED_DIALECTS[key] = built
        while len(_LIMITED_DIALECTS) > _LIBRARY_CACHE_SIZE:
            _LIMITED_DIALECTS.popitem(last=False)
        return built


def _numpy_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(NUMPY, RULES, max_axes=max_axes, max_size=max_size)


def _numpy(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """NumPy's rules, with the limits a result is held to: none by default."""
    return _cached(_numpy_limited, max_axes, max_size)


JAX_NOT_HELD: dict[Rule, str] = {
    Rule.PARTITION: "JAX's kth must be one integer and its axis not None, which NumPy's rule does not ask",
    Rule.ARGPARTITION: "JAX's kth must be one integer and its axis not None, which NumPy's rule does not ask",
}
"""Why JAX does not answer for a rule it does not hold, where there is more to say than that it is not checked."""


def _jax_mode(x64: bool, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    profile = JAX64 if x64 else JAX32
    return Dialect(
        profile,
        JAX_HELD,
        JAX_BUGS,
        why_not=JAX_NOT_HELD,
        settings={"x64": True} if x64 else None,
        max_axes=max_axes,
        max_size=max_size,
    )


def _jax(*, x64: bool = False, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """JAX's rules: its 32-bit mode, JAX's default, or with `x64=True` its 64-bit mode (`jax_enable_x64`)."""
    if type(x64) is not bool:
        raise TypeError(f"library('jax') takes x64=True or x64=False, not {x64!r}")
    return _cached(_jax_mode, max_axes, max_size, x64)


def _torch_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(TORCH, TORCH_HELD, TORCH_BUGS, why_not=TORCH_NOT_HELD, max_axes=max_axes, max_size=max_size)


def _torch(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """torch's rules. torch takes no setting of its own the rules read, only the limits."""
    return _cached(_torch_limited, max_axes, max_size)


def _mlx_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(MLX, MLX_HELD, MLX_BUGS, why_not=MLX_NOT_HELD, max_axes=max_axes, max_size=max_size)


def _mlx(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """MLX's rules, on its CPU device, where it was measured: no setting of its own, only the limits."""
    return _cached(_mlx_limited, max_axes, max_size)


def _array_api_strict_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(
        ARRAY_API_STRICT,
        ARRAY_API_STRICT_HELD,
        ARRAY_API_STRICT_BUGS,
        why_not=ARRAY_API_STRICT_NOT_HELD,
        max_axes=max_axes,
        max_size=max_size,
    )


def _array_api_strict(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """array-api-strict's rules, at the standard's version it was measured on, 2025.12: only the limits."""
    return _cached(_array_api_strict_limited, max_axes, max_size)


_PROFILES: dict[str, Callable[..., Dialect]] = {
    "numpy": _numpy, "jax": _jax, "torch": _torch, "mlx": _mlx, "array-api-strict": _array_api_strict,
}
"""What makes each library's `Dialect`, by name, from its settings as keywords.

A library is added here once its profile and its `held` set are checked
against it: JAX in both modes (#55), torch (#56), MLX (#244),
array-api-strict (#243). Tests add their own.
"""


def _library_of(name: str, settings: dict[str, Any]) -> Dialect:
    """`library(name, **settings)`, as a pickled `Dialect` is read back."""
    return library(name, **settings)


def library(name: str, **settings: Any) -> Dialect:
    """The rules answering for library `name`, under NumPy's names and signatures.

    Each call with the same name and default settings returns the same
    object, and limited dialects (`max_axes` or `max_size` set) are held in
    a bounded cache, so a client can keep one per library or ask again. `"numpy"` takes no
    setting of its own; with no limits its rules give exactly the module
    functions' answers. `"jax"` answers for JAX's 32-bit mode, its
    default, and `x64=True` for its 64-bit mode, where JAX runs with
    `jax_enable_x64`. `"torch"` takes no setting of its own, and `"mlx"`
    none either: it answers for MLX on its CPU device, where it was
    measured. `"array-api-strict"` answers for array-api-strict, the
    Array API standard and nothing more, at the standard's version it was
    measured on, 2025.12, and takes no setting of its own either. No
    library need be installed: the rules read what was measured of it.

    Every library takes two limits, off by default: by default a result
    past the library's limits is answered, as the rules prove it.
    `max_axes` is the most axes a result may have, and `max_size` the
    largest size of an axis and the largest product of the sizes other
    than 0, as NumPy counts the elements. A rule held to them that
    answers `Known` with more is refused instead: `too-many-axes` or
    `size-too-large`, each a `ValueError` (from `index` and `stack`, too
    many axes is an `IndexError`), named under torch, JAX, MLX and
    array-api-strict as `Exception`, which they were not measured for. A size that is a
    formula is held by its least value, and an `Unknown`'s likely reading
    is not held; `repairs` returns only the repairs whose result passes.
    NumPy's own limits are `max_axes=64` and, on a 64-bit platform,
    `max_size=2**63 - 1`; an array it allocates is held to its bytes too,
    the product times the item size, which the rules do not see.

        >>> import shaperules as sr
        >>> np_rules = sr.library("numpy")
        >>> np_rules.matmul((32, "n", 64), (64, 10)) == sr.matmul((32, "n", 64), (64, 10))
        True
        >>> "index" in np_rules.held
        True
        >>> sr.library("jax").result_type("int64", "float64")
        Known(value='float32')
        >>> sr.library("jax", x64=True).result_type("int64", "float64")
        Known(value='float64')
        >>> sr.library("torch").index((2, 3), (slice(None, None, -1),)).refusal.kind
        'index-negative-step'
        >>> sr.library("mlx").index((2,), sr.Mask((2,))).refusal.kind
        'index-boolean'
        >>> sr.library("array-api-strict").index((2, 3), (0,)).refusal.kind
        'index-every-axis'
        >>> sr.library("numpy", max_axes=64).expand_dims((1,) * 64, 0).refusal.kind
        'too-many-axes'

    Args:
        name: The library, as its module is imported: `"numpy"`, `"jax"`,
            `"torch"`, `"mlx"`, or `"array-api-strict"` as it is installed.
        **settings: The library's settings. Every library takes
            `max_axes` and `max_size`, each a non-negative integer or None,
            the default, for no limit. JAX has `x64` too, False by
            default, as `jax_enable_x64` is.

    Raises:
        ValueError: `name` is not a library the rules answer for, or a
            limit is negative.
        TypeError: a setting the library does not take, or a limit that
            is not an integer or None.
    """
    try:
        make = _PROFILES[name]
    except KeyError:
        known = ", ".join(repr(n) for n in sorted(_PROFILES))
        raise ValueError(f"the rules do not answer for {name!r}; they answer for {known}") from None
    try:
        inspect.signature(make).bind(**settings)
    except TypeError:
        raise TypeError(f"library({name!r}) does not take the settings given: {', '.join(sorted(settings))}") from None
    return make(**settings)

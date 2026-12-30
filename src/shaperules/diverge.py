"""Cross-library semantic divergence finder and concrete witness synthesizer.

Compares any two `Dialect` profiles (`sr.library(...)`) on a single symbolic
rule call or a multi-step `Chain`, intersecting their `Unknown.cases` splits
under the caller's `Facts`, classifying every satisfiable cell, and
synthesizing minimal concrete assignments (`dict[str, int]`) via Z3 for every
disagreeing or bug-risk regime.

    >>> import shaperules as sr
    >>> report = sr.diverge("numpy", "jax", "index", ("n", 4), 5)
    >>> for r in report.regimes:
    ...     print(r.when, r.kind, r.witness)
    n >= 6 agree None
    n >= 1 and n <= 5 crash {'n': 1}
    n == 0 unproven None
    >>> print(report.agree_guard)
    n >= 6

No second table of backend quirks lives here: every difference comes from the
two `Dialect` profiles, their `bugs`, `UNKNOWN_BY_DESIGN`, and `Unknown.cases`.
"""
from __future__ import annotations

import builtins
import inspect
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, TypeAlias, cast

from . import _dialect, _gate, _points, _smt, forms
from ._dialect import Dialect, library
from ._libraries.raises import WIDENED
from ._raises import UNMEASURED
from .cases import (
    FALSE,
    TRUE,
    AnyOf,
    Case,
    Cases,
    Condition,
    _condition_nodes,
    _is_small,
    _reduce,
    all_of,
    any_of,
    compare,
    negate,
)
from .chains import (
    _PATH_LENGTH,
    MAX_PATHS,
    Chain,
    _carry_pins,
    _either,
    _fresh_in,
    _live_after,
    _minted,
    _taken,
    _tidy_guard,
    _told,
)
from .dims import AnyDim, Dim, Run, Shape, as_shape, dim, dim_or_int, listed, prod, sub, substitute_shape
from .facts import Contradiction, Facts, _with_points
from .forms import PolyForm
from .indexing import IntArray, Mask
from .outcome import Known, Outcome, Refusal, Refused, Unknown
from .rules import AdapterOp, Rule

__all__ = [
    "DivergenceKind",
    "DivergenceReport",
    "Regime",
    "diverge",
    "diverge_chain",
]

_MAX_CASES = 256
_MAX_ASKED = 256
"""The most calls of a rule that split one call at the sizes its bug guard reads (`_guard_split`)."""

_MAX_WITNESSES = 4
"""How many assignments of a bug-risk regime are tried for one at which the library has the bug."""

_MOST_WORK = 40_000_000
"""How many comparisons the cells of one chain may state in all, each cell taken for `_CELL_WORK` more.

The paths still open then end as `UNPROVEN`, after the same cell on every machine. The facts of each path and the
questions to Z3 are not counted, so a chain of few cells that are hard to settle can take minutes within it.
"""
_CELL_WORK = 500
_LAST_RLIMIT = 10 * _smt.DEFAULT_RLIMIT
"""The limit of the last question about a cell that Z3 left open.

Near the usual limit the answer turned on the version of Python, which decides when Z3 may forget a term.
"""
_POINTS = 256
"""How many of the points drawn at first are kept."""
_ON_PATH = 24
"""How many points of each path go on to the next step."""
_MOST_POINTS = 2048
"""How many points one step tries a condition at."""
_CLOSE = 2
"""Beside how many points of a path that has fewer than `_ON_PATH` others are tried."""

_NO_FACTS_RULES: frozenset[Rule] = _dialect._DTYPE_RULES
_NOT_SHAPED_SIZED: frozenset[Rule] = _dialect.SIZED
_SIGNED_KINDS = frozenset({_gate.COUNTS.name, _gate.PAD_WIDTH.name})
_FREE_NAME_KINDS = _SIGNED_KINDS | {_gate.NEW_SHAPE.name, _gate.NEW_SHAPE_OR_NONE.name, _gate.SLICE.name}
"""The kinds whose sizes may be negative: a call's witness names what they hold, and nothing keeps them from it."""

_OWN_BASES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"AxisError": ("ValueError", "IndexError"), "MLIRError": ("Exception",)}
)
"""The bases of the classes that refusals name and Python does not have: NumPy's `AxisError`, JAX's `MLIRError`."""


class DivergenceKind(StrEnum):
    """Classification of how two libraries behave on a satisfiable regime."""

    AGREE = "agree"
    """Both libraries are proven to produce identical outcomes."""

    CRASH = "crash"
    """One library succeeds and the other refuses (raises)."""

    SILENT_SHAPE = "silent-shape"
    """Both libraries succeed with different shapes or sizes."""

    SILENT_DTYPE = "silent-dtype"
    """Both libraries succeed with different dtypes or element-type results."""

    EXCEPTION = "exception"
    """Both libraries refuse with different exception classes, neither derived from the other."""

    LIBRARY_BUG_RISK = "library-bug"
    """At least one library hits a known bug guard or `UNKNOWN_BY_DESIGN` entry."""

    UNPROVEN = "unproven"
    """Equivalence could not be proven.

    An unmodelled op, an `Unknown` without cases, `ANY`, a budget limit, or
    two refusals whose exceptions may be one class or two: `Refusal.raises`
    is the narrowest class that all the measured ones derive from, so a
    class beside one it derives from, or beside itself where it stands for
    several, says neither."""


@dataclass(frozen=True, slots=True)
class Regime:
    """One symbolic cell comparing two libraries under a shared guard.

    Attributes:
        when: Symbolic guard defining this cell (simplified under `facts`).
        kind: Classification of the disagreement or agreement.
        left: First library's `Outcome` in this regime.
        right: Second library's `Outcome` in this regime.
        witness: Minimal non-negative concrete assignment reproducing a
            diverging or bug-risk regime, read-only, with a size for every
            name of the call. The count that a `Mask` makes up is among them
            where the regime depends on it. `None` for `AGREE` and
            `UNPROVEN`, and for a `LIBRARY_BUG_RISK` regime where no
            assignment tried has the bug.
        step: Zero-based index of the first diverging step for `diverge_chain`,
            or `None` for single calls and agreeing chain paths.
    """

    when: Condition
    kind: DivergenceKind
    left: Outcome[Any]
    right: Outcome[Any]
    witness: Mapping[str, int] | None = None
    step: int | None = None

    def __post_init__(self) -> None:
        if self.witness is not None:
            object.__setattr__(self, "witness", MappingProxyType(dict(self.witness)))

    def __hash__(self) -> int:
        witness = None if self.witness is None else frozenset(self.witness.items())
        return hash((self.when, self.kind, self.left, self.right, witness, self.step))

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        return forms.pickled(
            Regime,
            (
                self.when,
                self.kind,
                self.left,
                self.right,
                None if self.witness is None else dict(self.witness),
                self.step,
            ),
        )


@dataclass(frozen=True, slots=True)
class DivergenceReport:
    """Result of comparing two libraries on a rule call or `Chain`.

    Attributes:
        regimes: All satisfiable regimes covering the call's domain.
        complete: `True` when every regime was decided: none is `UNPROVEN`,
            and in each `LIBRARY_BUG_RISK` regime the bug was found at its
            witness, was not found missing at larger sizes, and is not
            beside a plain `Unknown` of the other library.
    """

    regimes: tuple[Regime, ...]
    complete: bool

    @property
    def agrees(self) -> bool:
        """Whether the two libraries are proven identical everywhere allowed by `facts`."""
        return self.complete and all(r.kind is DivergenceKind.AGREE for r in self.regimes)

    @property
    def agree_guard(self) -> Condition:
        """Symbolic guard covering every regime proven to agree (`FALSE` if none)."""
        matching = [r.when for r in self.regimes if r.kind is DivergenceKind.AGREE]
        if not matching:
            return FALSE
        return _tidy_guard(any_of(*matching))

    @property
    def divergences(self) -> tuple[Regime, ...]:
        """All regimes whose `kind` is not `DivergenceKind.AGREE`."""
        return tuple(r for r in self.regimes if r.kind is not DivergenceKind.AGREE)


def _resolve_dialect(lib: str | Dialect) -> Dialect:
    if isinstance(lib, Dialect):
        return lib
    if isinstance(lib, str):
        return library(lib)
    raise TypeError(f"library must be a str or Dialect, not {type(lib).__name__}")


def _resolve_rule(rule: Rule | AdapterOp | str | Callable[..., Outcome[Any]]) -> Rule:
    if isinstance(rule, (Rule, AdapterOp)) or type(rule) is str:
        try:
            resolved = Rule(rule)
        except ValueError as error:
            raise ValueError(f"unknown rule {rule!r}") from error
    elif callable(rule):
        resolved = _rule_of(rule)
    else:
        raise TypeError(f"rule must be a Rule, str, or rule function, not {type(rule).__name__}")
    if resolved in _dialect.PLAIN:
        raise ValueError(f"{resolved.value!r} returns a plain value, not an Outcome")
    if resolved is not Rule.RAVEL and resolved not in _dialect.RULES:
        raise ValueError(f"unknown rule {resolved.value!r}")
    return resolved


def _rule_of(function: Callable[..., Any]) -> Rule:
    """The rule that `function` is: the module's own function, or a `Dialect`'s, which wraps it."""
    rules = {id(own): name for name, own in _dialect._RULE_FUNCTIONS.items()}
    found: Any = function
    while id(found) not in rules and hasattr(found, "__wrapped__"):
        found = found.__wrapped__
    if id(found) not in rules:
        raise ValueError(f"{function!r} is not a rule of shaperules")
    return rules[id(found)]


def _check_facts(facts: Facts | None) -> Facts:
    if facts is None:
        return Facts()
    if isinstance(facts, Facts):
        return facts
    raise TypeError(f"facts must be a Facts object or None, not {type(facts).__name__}")


def _add_dim_nonneg(value: Any, call_names: set[str], nonneg: list[Dim]) -> None:
    if isinstance(value, PolyForm):
        call_names.update(forms.names(value))
        nonneg.append(value)


def _add_shape_nonneg(raw: Any, call_names: set[str], nonneg: list[Dim]) -> None:
    try:
        parsed = as_shape(raw)
    except (TypeError, ValueError):
        return
    for size in parsed:
        if isinstance(size, PolyForm):
            call_names.update(forms.names(size))
            nonneg.append(size)


def _free_forms(value: Any) -> Iterator[PolyForm]:
    """The formulas in a value whose sizes may be negative: alone, as text, in a slice or in a sequence."""
    if isinstance(value, PolyForm):
        yield value
    elif isinstance(value, str):
        try:
            items = listed(value)
        except ValueError:
            return
        for item in items:
            try:
                parsed = dim_or_int(item)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, PolyForm):
                yield parsed
    elif isinstance(value, slice):
        for part in (value.start, value.stop, value.step):
            yield from _free_forms(part)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _free_forms(item)


def _add_free_names(value: Any, call_names: set[str]) -> None:
    for form in _free_forms(value):
        call_names.update(forms.names(form))


def _add_index_key(key: Any, call_names: set[str], nonneg: list[Dim]) -> None:
    items = key if isinstance(key, tuple) else (key,)
    for item in items:
        if isinstance(item, IntArray):
            _add_shape_nonneg(item.shape, call_names, nonneg)
        elif isinstance(item, Mask):
            _add_mask(item, call_names, nonneg)
        elif isinstance(item, slice):
            _add_free_names(item, call_names)


def _add_mask(value: Any, call_names: set[str], nonneg: list[Dim]) -> None:
    if isinstance(value, Mask):
        _add_shape_nonneg(value.shape, call_names, nonneg)
        if not value._minted and isinstance(value.length, PolyForm):
            _add_dim_nonneg(value.length, call_names, nonneg)
        # A mask selects no more elements than it has, whoever named the count.
        rest = sub(prod(value.shape), value.length)
        if not isinstance(rest, AnyDim) and rest != 0:
            nonneg.append(rest)


def _collect_call_domain(
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[set[str], list[Dim]]:
    """Collect variable names and operand sizes that must stay non-negative."""
    eff_rule, eff_args, eff_kwargs = _dialect._effective_call(rule, args, kwargs)
    call_names: set[str] = set()
    nonneg: list[Dim] = []
    if eff_rule in _NO_FACTS_RULES:
        return call_names, nonneg

    sig = inspect.signature(_dialect._RULE_FUNCTIONS[eff_rule])
    try:
        bound = sig.bind(*eff_args, **eff_kwargs)
    except TypeError:
        return call_names, nonneg
    bound.apply_defaults()
    table = _gate.TABLE[eff_rule]
    for param_name, value in bound.arguments.items():
        if value is None or param_name == "facts":
            continue
        kind = table.get(param_name)
        if kind is None:
            continue
        kind_name = kind.name
        if kind_name == "shape" or kind_name == "shape or None":
            _add_shape_nonneg(value, call_names, nonneg)
        elif kind_name == "shapes":
            if isinstance(value, (tuple, list)):
                for item in value:
                    _add_shape_nonneg(item, call_names, nonneg)
        elif kind_name == "operand":
            if isinstance(value, (tuple, list)):
                for item in value:
                    if not isinstance(item, int):
                        _add_shape_nonneg(item, call_names, nonneg)
        elif kind_name == "size":
            try:
                d = dim(value)
            except (TypeError, ValueError):
                continue
            _add_dim_nonneg(d, call_names, nonneg)
        elif kind_name == "mask":
            _add_mask(value, call_names, nonneg)
        elif kind_name == "index key":
            _add_index_key(value, call_names, nonneg)
        elif kind_name == "operand or size":
            for item in value:
                if isinstance(item, (tuple, list)):
                    _add_shape_nonneg(item, call_names, nonneg)
                else:
                    _add_free_names(item, call_names)
        elif kind_name in _FREE_NAME_KINDS:
            _add_free_names(value, call_names)
    return call_names, nonneg


def _collect_chain_domain(chain: Chain) -> tuple[set[str], list[Dim]]:
    call_names: set[str] = set()
    nonneg: list[Dim] = []
    for input_shape in chain.inputs.values():
        for size in input_shape:
            if isinstance(size, PolyForm):
                call_names.update(forms.names(size))
                nonneg.append(size)
    for step in chain.steps:
        dummy_args, dummy_kwargs = step._resolve_args(None)
        step_names, step_nonneg = _collect_call_domain(step.rule, dummy_args, dummy_kwargs)
        call_names.update(step_names)
        nonneg.extend(step_nonneg)
    return call_names, nonneg


def _is_bug_risk(
    dialect: Dialect,
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    answer: Outcome[Any],
    facts: Facts,
) -> bool:
    """Whether `answer` is an unsplit `Unknown` caused by a library bug guard or `UNKNOWN_BY_DESIGN`."""
    if not isinstance(answer, Unknown) or answer.cases is not None:
        return False
    eff_rule, eff_args, eff_kwargs = _dialect._effective_call(rule, args, kwargs)
    if eff_rule in dialect.bugs:
        bug_kwargs = eff_kwargs if eff_rule in _NO_FACTS_RULES else {**eff_kwargs, "facts": facts}
        try:
            if _dialect.kept(dialect._profile, eff_rule, dialect.bugs[eff_rule], eff_args, bug_kwargs) is not None:
                return True
        except Exception:  # noqa: BLE001 - guard inspection must not mask the rule outcome
            pass
    phrases = _dialect.UNKNOWN_BY_DESIGN.get(dialect.name, ())
    return any(phrase in answer.reason for phrase in phrases)


def _sizes_are(sizes: Mapping[str, int]) -> Condition:
    return all_of(*(compare(forms.atom(name), "==", size) for name, size in sizes.items()))


def _larger(
    rule: Rule, args: tuple[Any, ...], kwargs: dict[str, Any], when: Condition, facts: Facts
) -> list[Condition]:
    """That no size of the call is 0, for the sizes that `when` leaves free to be more."""
    try:
        told = when.facts_part(facts)
    except Contradiction:
        return []
    found = (compare(size, ">=", 1) for size in _collect_call_domain(rule, args, kwargs)[1])
    return [one for one in found if one.under(told) is None]


def _has_bug_at(
    dialect: Dialect,
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    sizes: Mapping[str, int],
    facts: Facts,
) -> bool:
    """Whether the call is still kept from `dialect` for a bug where its names have these sizes."""
    try:
        told = _sizes_are(sizes).facts_part(facts)
    except Contradiction:
        return False
    return _is_bug_risk(dialect, rule, args, kwargs, dialect._call_rule(rule, args, kwargs, facts=told), told)


def _apply_limits(
    dialect: Dialect,
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    cell_when: Condition,
    then: Outcome[Any],
    facts: Facts,
) -> Outcome[Any] | None:
    """Apply `dialect`'s `max_axes`/`max_size` limits to an expanded `Known` case."""
    if dialect._limited is None or not isinstance(then, Known):
        return then
    try:
        cell_facts = cell_when.facts_part(facts)
    except Contradiction:
        return None
    return dialect._apply_limit(rule, then, args, kwargs, cell_facts)


def _expand_outcome(
    dialect: Dialect,
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    answer: Outcome[Any],
    facts: Facts,
    max_cases: int,
) -> tuple[tuple[Case[Any], ...] | None, bool]:
    """Expand `answer` into `(cases, hit_budget)`.

    Returns `(None, False)` when `answer` is an `Unknown` without `cases`, and
    `(None, True)` when expanding its `cases` exceeded `max_cases`.
    """
    if isinstance(answer, (Known, Refused)):
        return (Case(TRUE, answer),), False
    cases: Cases | None = answer.cases
    if cases is None:
        return None, False
    expanded = cases._expanded_bounded(max_cases)
    if expanded is None:
        return None, True
    if dialect._limited is None:
        return expanded, False
    out: list[Case[Any]] = []
    for case in expanded:
        checked = _apply_limits(dialect, rule, args, kwargs, case.when, case.then, facts)
        if checked is not None:
            out.append(Case(case.when, checked))
    return tuple(out), False


def _dedupe_nonneg(sizes: Sequence[Dim]) -> tuple[Dim, ...]:
    return tuple(dict.fromkeys(sizes))


def _never_negative(size: Dim) -> bool:
    low = forms.lower_bound(size) if isinstance(size, PolyForm) else size if isinstance(size, int) else 0
    return low is not None and low >= 0


class _Asked:
    """What one call has found out about the conditions of its cells, under the facts it was given.

    Each size found where a cell holds is kept, and is a point (`_points`) for the questions after it: a cell or a
    path that holds at one is possible, and a claim that fails at one has no proof. The points change the work and
    never a verdict, and they live as long as the call.
    """

    __slots__ = ("facts", "names", "nonneg", "points", "reduced", "tidied", "work", "_begun", "_every", "_met", "_new")

    def __init__(self, facts: Facts, names: set[str], nonneg: tuple[Dim, ...]) -> None:
        self.facts = facts
        self.names = tuple(sorted(names))
        self.nonneg = nonneg
        self._every = tuple(sorted(names.union(*(
            (who, *(forms.names(bound) if isinstance(bound, PolyForm) else ())) for who, _, bound in facts._stated
        ))))
        # What `_reduce` and `_tidy_guard` made of each part: the cells of a path share all but a few.
        self.reduced: dict[Condition, Condition | None] = {}
        self.tidied: dict[Condition, Condition | None] = {}
        self.points: _points.Points | None = None
        self.work = 0
        self._begun = False
        self._met: list[dict[str, int]] = []
        self._new: list[dict[str, int]] = []

    def ran_out(self, condition: Condition) -> bool:
        """Count one more cell, and say whether the work of the call is past `_MOST_WORK`."""
        self.work += _CELL_WORK + _condition_nodes(condition, _MOST_WORK)
        return self.work > _MOST_WORK

    def begin(self) -> None:
        """Draw the first points, which the facts and the names alone decide.

        Not before some cell holds at some sizes only: a chain whose shapes match by name has no use for them.
        """
        if self._begun:
            return
        self._begun = True
        drawn = _points.drawn(self.facts, self._every)
        if drawn is not None:
            self._take(drawn.rows(drawn.all, _POINTS))

    def _take(self, rows: Sequence[Mapping[str, int]]) -> None:
        points = _points.of(rows, self._every, gather=True)
        try:
            allowed = points.allowed(self.facts._stated, points.all)
            for size in self.nonneg:
                allowed &= points.compared(size, ">=", 0)
        except KeyError:
            self.points = None
            return
        if not allowed:
            self.points = None
            return
        if allowed != points.all:
            points = _points.of(points.rows(allowed, len(rows)), self._every, gather=True)
        self.points = points

    def at(self, condition: Condition) -> int:
        """The points where a condition holds."""
        if self.points is None:
            return 0
        try:
            return self.points.where(condition)
        except KeyError:
            return 0

    def seen(self) -> Facts:
        """The facts with the points."""
        return self.facts if self.points is None else _with_points(self.facts, (self.points, self.points.all))

    def carry(self, paths: Sequence[Condition]) -> None:
        """Points for the next step: some of those on each path, one of each cell so far, and others close to them."""
        if not self._begun:
            return
        rows: dict[tuple[int, ...], dict[str, int]] = {}

        def add(row: dict[str, int]) -> None:
            rows.setdefault(tuple(row[name] for name in self._every), row)

        close = self._new
        for path in paths:
            on_path = [] if self.points is None else self.points.rows(self.at(path), _ON_PATH)
            for row in on_path:
                add(row)
            if len(on_path) < _ON_PATH:
                close.extend(on_path[:_CLOSE])
        if self.points is not None and self.points.found is not None:
            self._met.extend({name: sizes.get(name, 0) for name in self._every} for sizes in self.points.found)
        for row in self._met:
            add(row)
        for row in _points.close(close):
            add(row)
        self._new = []
        if rows:
            self._take(list(rows.values())[:_MOST_POINTS])

    def possible(self, condition: Condition, names: tuple[str, ...]) -> _smt.TriResult:
        """Whether some sizes keep to the facts and the condition."""
        if condition == TRUE and not self.facts._stated and all(map(_never_negative, self.nonneg)):
            return "sat"
        if (points := self.points) is not None and (holds := self.at(condition)):
            self._met.extend(points.rows(holds, 1))
            return "sat"
        verdict, sizes = _smt.find_minimal_model(
            self.facts._stated, condition, names, nonneg=self.nonneg, least=False
        )
        if sizes is not None:
            row = {name: sizes.get(name, 0) for name in self._every}
            self._new.append(row)
            (self._met if self.points is None or self.points.found is None else self.points.found).append(row)
        return verdict

    def least(self, condition: Condition, names: tuple[str, ...]) -> tuple[_smt.TriResult, dict[str, int] | None]:
        """Whether some sizes keep to the facts and the condition, and the least of them."""
        return _smt.find_minimal_model(self.facts._stated, condition, names, nonneg=self.nonneg)

    def shown(self, condition: Condition) -> Condition:
        """The condition as a regime states it: without what the facts settle."""
        return _tidy_guard(_reduce(condition, self.seen(), kept=self.reduced), self.tidied)


def _rank_interval(shape: Shape, facts: Facts) -> tuple[int, int | None]:
    fixed = 0
    low = 0
    has_run = False
    for size in shape:
        if isinstance(size, Run):
            has_run = True
            if size.name is not None:
                low += facts.rank_low(size)
        else:
            fixed += 1
    return (fixed + low, None if has_run else fixed)


def _aligned_runs(shape_a: Shape, shape_b: Shape) -> bool:
    if len(shape_a) != len(shape_b):
        return False
    for da, db in zip(shape_a, shape_b, strict=True):
        if isinstance(da, Run) or isinstance(db, Run):
            if not (isinstance(da, Run) and isinstance(db, Run) and da.name is not None and da == db):
                return False
    return True


def _left_open(
    asked: _Asked, when: Condition, left: Outcome[Any], right: Outcome[Any], step: int | None
) -> tuple[list[Regime], bool]:
    """The regime of a cell that Z3 left open, or none where the shorter condition it is shown with never holds."""
    shown = asked.shown(when)
    if shown == FALSE or _smt.prove_condition(asked.facts._stated, shown, rlimit=_LAST_RLIMIT) is False:
        return [], True
    return [Regime(shown, DivergenceKind.UNPROVEN, left, right, None, step)], False


def _compare_known_shapes(
    shape_a: Shape,
    shape_b: Shape,
    cell_when: Condition,
    left: Known[Any],
    right: Known[Any],
    asked: _Asked,
    witness_names: tuple[str, ...],
    step: int | None,
) -> tuple[list[Regime], bool]:
    """Compare two `Known` shapes/sizes under `cell_when`."""
    has_any_or_anon_run = any(
        isinstance(d, AnyDim) or (isinstance(d, Run) and d.name is None)
        for d in (*shape_a, *shape_b)
    )
    if shape_a == shape_b and not has_any_or_anon_run:
        verdict = asked.possible(cell_when, witness_names)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return _left_open(asked, cell_when, left, right, step)
        return [Regime(asked.shown(cell_when), DivergenceKind.AGREE, left, right, None, step)], True

    has_run = any(isinstance(d, Run) for d in (*shape_a, *shape_b))
    if has_run and not _aligned_runs(shape_a, shape_b):
        min_a, max_a = _rank_interval(shape_a, asked.facts)
        min_b, max_b = _rank_interval(shape_b, asked.facts)
        verdict, witness = asked.least(cell_when, witness_names)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return _left_open(asked, cell_when, left, right, step)
        disjoint = (max_a is not None and max_a < min_b) or (max_b is not None and max_b < min_a)
        if disjoint:
            return [Regime(asked.shown(cell_when), DivergenceKind.SILENT_SHAPE, left, right, witness, step)], True
        return [Regime(asked.shown(cell_when), DivergenceKind.UNPROVEN, left, right, None, step)], False

    if len(shape_a) != len(shape_b):
        verdict, witness = asked.least(cell_when, witness_names)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return _left_open(asked, cell_when, left, right, step)
        return [Regime(asked.shown(cell_when), DivergenceKind.SILENT_SHAPE, left, right, witness, step)], True

    has_any = False
    eq_parts: list[Condition] = []
    for da, db in zip(shape_a, shape_b, strict=True):
        if isinstance(da, Run) and isinstance(db, Run):
            continue
        if isinstance(da, AnyDim) or isinstance(db, AnyDim):
            has_any = True
            continue
        eq_parts.append(compare(cast(Dim, da), "==", cast(Dim, db)))

    known_eq = all_of(*eq_parts) if eq_parts else TRUE
    out: list[Regime] = []
    complete = True

    diff_when = all_of(cell_when, ~known_eq)
    if diff_when != FALSE:
        diff_names = tuple(sorted(set(witness_names) | set(diff_when.names())))
        verdict, witness = asked.least(diff_when, diff_names)
        if verdict == "sat":
            out.append(
                Regime(
                    asked.shown(diff_when),
                    DivergenceKind.SILENT_SHAPE,
                    left,
                    right,
                    witness,
                    step,
                )
            )
        elif verdict == "unknown":
            open_regimes, impossible = _left_open(asked, diff_when, left, right, step)
            out.extend(open_regimes)
            complete = complete and impossible

    same_when = all_of(cell_when, known_eq)
    if same_when != FALSE:
        same_names = tuple(sorted(set(witness_names) | set(same_when.names())))
        verdict = asked.possible(same_when, same_names)
        if verdict == "sat":
            same_shown = asked.shown(same_when)
            if has_any:
                out.append(Regime(same_shown, DivergenceKind.UNPROVEN, left, right, None, step))
                complete = False
            else:
                out.append(Regime(same_shown, DivergenceKind.AGREE, left, right, None, step))
        elif verdict == "unknown":
            open_regimes, impossible = _left_open(asked, same_when, left, right, step)
            out.extend(open_regimes)
            complete = complete and impossible

    return out, complete


def _bases(name: str) -> tuple[str, ...] | None:
    """The classes the exception called `name` derives from, itself first, or None for a class not known here."""
    if name in _OWN_BASES:
        return (name, *(base for direct in _OWN_BASES[name] for base in _bases(direct) or ()))
    found = getattr(builtins, name, None)
    if not (isinstance(found, type) and issubclass(found, BaseException)):
        return None
    return tuple(base.__name__ for base in found.__mro__)


def _stands_for_several(
    dialect: Dialect, rule: Rule, args: tuple[Any, ...], kwargs: dict[str, Any], refusal: Refusal
) -> bool:
    """Whether `refusal.raises` is only the class that several measured ones derive from, or that of any exception."""
    if refusal.raises == UNMEASURED:
        return True
    eff_rule, eff_args, eff_kwargs = _dialect._effective_call(rule, args, kwargs)
    label: str = eff_rule.value
    if eff_rule is Rule.REDUCE_SHAPE:
        label = f"{label}:{eff_args[0] if eff_args else eff_kwargs['name']}"
    return (label, refusal.kind) in WIDENED.get(dialect.name, ())


def _same_exception(
    left: Refusal, right: Refusal, left_several: bool, right_several: bool
) -> bool | None:
    """Whether two libraries raise one class, or None where the names given do not decide it.

    `raises` bounds the class from above. Two names decide it where neither
    stands for several classes and neither derives from the other, but for
    one name given twice.
    """
    if left.raises == right.raises:
        return None if left_several or right_several else True
    if left_several and right_several:
        return None
    ours, theirs = _bases(left.raises), _bases(right.raises)
    if ours is None or theirs is None or left.raises in theirs or right.raises in ours:
        return None
    return False


def _classify_cell(
    dialect_a: Dialect,
    dialect_b: Dialect,
    rule: Rule,
    args_a: tuple[Any, ...],
    kwargs_a: dict[str, Any],
    args_b: tuple[Any, ...],
    kwargs_b: dict[str, Any],
    cell_when: Condition,
    left: Outcome[Any],
    right: Outcome[Any],
    asked: _Asked,
    step: int | None,
    *,
    left_bug: bool | None = None,
    right_bug: bool | None = None,
) -> tuple[list[Regime], bool]:
    """Classify one intersected cell `(cell_when, left, right)`."""
    witness_names = tuple(sorted({*asked.names, *cell_when.names()}))

    if isinstance(left, Unknown) or isinstance(right, Unknown):
        verdict, witness = asked.least(cell_when, witness_names)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return _left_open(asked, cell_when, left, right, step)
        is_bug_a = (
            left_bug
            if left_bug is not None
            else _is_bug_risk(dialect_a, rule, args_a, kwargs_a, left, asked.facts)
        )
        is_bug_b = (
            right_bug
            if right_bug is not None
            else _is_bug_risk(dialect_b, rule, args_b, kwargs_b, right, asked.facts)
        )
        if is_bug_a or is_bug_b:
            # Beside the bug, a plain `Unknown` still leaves the other library's answer open.
            decided = (is_bug_a or not _is_open(left)) and (is_bug_b or not _is_open(right))

            def has_bug(sizes: Mapping[str, int]) -> bool:
                return (is_bug_a and _has_bug_at(dialect_a, rule, args_a, kwargs_a, sizes, asked.facts)) or (
                    is_bug_b and _has_bug_at(dialect_b, rule, args_b, kwargs_b, sizes, asked.facts)
                )

            def solved(when: Condition) -> dict[str, int] | None:
                return asked.least(when, witness_names)[1]

            tried = cell_when
            for _ in range(_MAX_WITNESSES):
                if witness is None or has_bug(witness):
                    break
                tried = all_of(tried, negate(_sizes_are(witness)))
                witness = solved(tried)
            else:
                witness = None
            if decided and witness is not None:
                # A guard read at sizes that no fact states, such as `a + b >= 1`, keeps calls that have no bug too.
                larger = solved(all_of(cell_when, *_larger(rule, args_a, kwargs_a, cell_when, asked.facts)))
                decided = larger is None or has_bug(larger)
            else:
                decided = False
            shown_when = asked.shown(cell_when)
            return [Regime(shown_when, DivergenceKind.LIBRARY_BUG_RISK, left, right, witness, step)], decided
        return [Regime(asked.shown(cell_when), DivergenceKind.UNPROVEN, left, right, None, step)], False

    if isinstance(left, Known) and isinstance(right, Refused) or isinstance(left, Refused) and isinstance(right, Known):
        verdict, witness = asked.least(cell_when, witness_names)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return _left_open(asked, cell_when, left, right, step)
        return [Regime(asked.shown(cell_when), DivergenceKind.CRASH, left, right, witness, step)], True

    if isinstance(left, Refused) and isinstance(right, Refused):
        same_exc = dialect_a is dialect_b or _same_exception(
            left.refusal,
            right.refusal,
            _stands_for_several(dialect_a, rule, args_a, kwargs_a, left.refusal),
            _stands_for_several(dialect_b, rule, args_b, kwargs_b, right.refusal),
        )
        verdict, witness = (
            asked.least(cell_when, witness_names)
            if same_exc is False
            else (asked.possible(cell_when, witness_names), None)
        )
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return _left_open(asked, cell_when, left, right, step)
        if same_exc is None:
            return [Regime(asked.shown(cell_when), DivergenceKind.UNPROVEN, left, right, None, step)], False
        if not same_exc:
            return [Regime(asked.shown(cell_when), DivergenceKind.EXCEPTION, left, right, witness, step)], True
        return [Regime(asked.shown(cell_when), DivergenceKind.AGREE, left, right, None, step)], True

    assert isinstance(left, Known) and isinstance(right, Known)
    if rule in _NO_FACTS_RULES:
        equal_val = left.value == right.value and type(left.value) is type(right.value)
        verdict, witness = (
            (asked.possible(cell_when, witness_names), None) if equal_val else asked.least(cell_when, witness_names)
        )
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return _left_open(asked, cell_when, left, right, step)
        if equal_val:
            return [Regime(asked.shown(cell_when), DivergenceKind.AGREE, left, right, None, step)], True
        return [Regime(asked.shown(cell_when), DivergenceKind.SILENT_DTYPE, left, right, witness, step)], True

    if rule in _NOT_SHAPED_SIZED:
        shape_a: Shape = (left.value,)
        shape_b: Shape = (right.value,)
    else:
        shape_a = cast(Shape, left.value)
        shape_b = cast(Shape, right.value)

    return _compare_known_shapes(
        shape_a,
        shape_b,
        cell_when,
        left,
        right,
        asked,
        witness_names,
        step,
    )


def _witness_key(witness: Mapping[str, int]) -> tuple[int, list[tuple[str, int]]]:
    return (sum(witness.values()), sorted(witness.items()))


def _merge_regimes(regimes: Sequence[Regime], asked: _Asked) -> tuple[Regime, ...]:
    """Merge regimes sharing identical `(kind, left, right, step)`, keeping the least of their witnesses.

    The witness kept names every name of the joined condition and of the
    others' witnesses: where it lacks one, its own regime is solved again
    for them all.
    """
    groups: dict[tuple[DivergenceKind, Any, Any, int | None], list[Regime]] = {}
    for regime in regimes:
        groups.setdefault((regime.kind, regime.left, regime.right, regime.step), []).append(regime)
    merged: list[Regime] = []
    for (kind, left, right, step), group in groups.items():
        if len(group) == 1:
            merged.append(group[0])
            continue
        when = group[0].when
        for regime in group[1:]:
            when = _tidy_guard(any_of(when, regime.when), asked.tidied)
        names = set(when.names()).union(*(regime.witness or () for regime in group))
        found = [
            _with_names(regime.when, regime.witness, names, asked)
            for regime in group
            if regime.witness is not None
        ]
        merged.append(Regime(when, kind, left, right, min(found, key=_witness_key, default=None), step))
    return tuple(merged)


def _with_names(
    when: Condition, witness: Mapping[str, int], names: set[str], asked: _Asked
) -> Mapping[str, int]:
    """A witness of `when` with a size for every one of `names`: `witness` where it has them all."""
    if names <= witness.keys():
        return witness
    _, fuller = asked.least(when, tuple(sorted(names | witness.keys())))
    return witness if fuller is None else fuller


_Piece: TypeAlias = tuple[Condition, Outcome[Any], bool]
"""Where one library gives an answer that is not split further, the answer, and whether it is a bug of the library."""


def _guard_conditions(rule: Rule, args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Condition]:
    """What may decide a bug guard: whether each size is 0, and whether each count and pad width is negative or 0.

    The stronger of two stands first, so that `_guard_split` leaves it out first.
    """
    eff_rule, eff_args, eff_kwargs = _dialect._effective_call(rule, args, kwargs)
    _, sizes = _collect_call_domain(rule, args, kwargs)
    found = [compare(size, ">=", 1) for size in sizes]
    bound = inspect.signature(_dialect._RULE_FUNCTIONS[eff_rule]).bind(*eff_args, **eff_kwargs)
    for name, value in bound.arguments.items():
        kind = _gate.TABLE[eff_rule].get(name)
        if kind is not None and kind.name in _SIGNED_KINDS:
            found.extend(compare(form, ">=", least) for form in _free_forms(value) for least in (1, 0))
    return list(dict.fromkeys(found))


_Part: TypeAlias = tuple[Condition, Outcome[Any], Facts]
"""A part of a call, what the library answers there, and the facts it was asked under."""


def _guard_split(
    dialect: Dialect, rule: Rule, args: tuple[Any, ...], kwargs: dict[str, Any], facts: Facts
) -> list[_Part] | None:
    """The call that a bug guard keeps, split at the sizes the guard reads, or None where no split frees a part.

    A guard gives no condition, so the call is asked again under facts, at
    most `_MAX_ASKED` times. The fewest of `_guard_conditions` that free the
    call together make the first part, each part after it is where one of
    them fails and those before it hold, and a part that the guard still
    keeps is split again. Every part has the answer given under its own
    facts, so a split that is not the guard's own is not wrong, only longer.
    """
    asked = 0

    def ask(when: Condition) -> _Part | None:
        nonlocal asked
        asked += 1
        try:
            told = when.facts_part(facts)
        except Contradiction:
            return None
        return when, dialect._call_rule(rule, args, kwargs, facts=told), told

    def frees(when: Condition) -> bool:
        part = ask(when) if when != FALSE and asked < _MAX_ASKED else None
        return part is not None and not _is_open(part[1])

    def freeing_together(when: Condition, conditions: list[Condition]) -> list[Condition] | None:
        if not conditions or not frees(all_of(when, *conditions)):
            return None
        needed = conditions
        for condition in conditions:
            fewer = [other for other in needed if other != condition]
            if fewer and frees(all_of(when, *fewer)):
                needed = fewer
        return needed

    def freeing_alone(when: Condition, conditions: list[Condition]) -> list[Condition] | None:
        return next(([neg] for one in conditions if frees(all_of(when, neg := negate(one)))), None)

    def freeing_small() -> list[Condition] | None:
        # A guard against sizes too large for an integer type: the most that every size may be for all to be free.
        sizes = _collect_call_domain(rule, args, kwargs)[1]

        def small(most: int) -> list[Condition]:
            found = dict.fromkeys(compare(size, "<=", most) for size in sizes)
            return [one for one in found if one.under(facts) is None]

        low, high = 1, 2**32
        if not small(low) or not frees(all_of(*small(low))):
            return None
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if frees(all_of(*small(middle))) else (low, middle)
        return small(low)

    def split(when: Condition, needed: list[Condition], conditions: list[Condition]) -> list[_Part]:
        parts = [part] if (part := ask(all_of(when, *needed))) is not None else []
        for place, condition in enumerate(needed):
            fails = all_of(when, *needed[:place], negate(condition))
            if fails == FALSE or (part := ask(fails)) is None:
                continue
            if _is_open(part[1]):
                used = {side for one in needed[: place + 1] for side in (one, negate(one))}
                rest = [one for one in conditions if one not in used and one.under(part[2]) is None]
                further = freeing_together(fails, rest) or freeing_alone(fails, rest)
                if further is not None:
                    parts.extend(split(fails, further, rest))
                    continue
            parts.append(part)
        return parts

    conditions = [one for one in _guard_conditions(rule, args, kwargs) if one.under(facts) is None]
    needed = freeing_together(TRUE, conditions) or freeing_small() or freeing_alone(TRUE, conditions)
    return split(TRUE, needed, conditions) if needed else None


def _is_open(answer: Outcome[Any]) -> bool:
    return isinstance(answer, Unknown) and answer.cases is None


def _pieces(
    dialect: Dialect,
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    answer: Outcome[Any],
    facts: Facts,
    max_cases: int,
) -> tuple[list[_Piece] | None, bool]:
    """One library's answer by its cases, or by where its bug guard holds, as `(pieces, hit_budget)`.

    The pieces are None for an `Unknown` that neither splits.
    """
    expanded, budget = _expand_outcome(dialect, rule, args, kwargs, answer, facts, max_cases)
    if budget:
        return None, True
    if expanded is not None:
        return [(case.when, case.then, False) for case in expanded], False
    eff_rule, _, _ = _dialect._effective_call(rule, args, kwargs)
    if eff_rule in _NO_FACTS_RULES or not _is_bug_risk(dialect, rule, args, kwargs, answer, facts):
        return None, False
    parts = _guard_split(dialect, rule, args, kwargs, facts)
    if parts is None:
        return None, False
    pieces: list[_Piece] = []
    for when, part, told in parts:
        cases, budget = _expand_outcome(dialect, rule, args, kwargs, part, told, max_cases)
        if budget:
            return None, True
        if cases is None:
            pieces.append((when, part, _is_bug_risk(dialect, rule, args, kwargs, part, told)))
            continue
        pieces.extend(
            (both, case.then, False) for case in cases if (both := all_of(when, case.when)) != FALSE
        )
    return pieces, False


def _intersect_outcomes(
    dialect_a: Dialect,
    dialect_b: Dialect,
    rule: Rule,
    args_a: tuple[Any, ...],
    kwargs_a: dict[str, Any],
    args_b: tuple[Any, ...],
    kwargs_b: dict[str, Any],
    ans_a: Outcome[Any],
    ans_b: Outcome[Any],
    base_facts: Facts,
    max_cases: int,
) -> tuple[list[tuple[Condition, Outcome[Any], Outcome[Any], bool | None, bool | None]], bool]:
    """Intersect two outcomes into `(cell_when, left, right, left_bug, right_bug)` tuples.

    Returns `(cells, hit_budget)`. An answer that a bug guard keeps is split
    at the sizes the guard reads (`_guard_split`). When one side has cases
    and the other is an unsplit `Unknown` on a held rule, re-evaluates the
    unsplit side under each case's `facts_part` to turn partial bug/design
    guards into exact splits.
    """
    whole: list[tuple[Condition, Outcome[Any], Outcome[Any], bool | None, bool | None]] = [
        (TRUE, ans_a, ans_b, None, None)
    ]
    pieces_a, budget_a = _pieces(dialect_a, rule, args_a, kwargs_a, ans_a, base_facts, max_cases)
    pieces_b, budget_b = _pieces(dialect_b, rule, args_b, kwargs_b, ans_b, base_facts, max_cases)
    if budget_a or budget_b:
        return whole, True

    cells: list[tuple[Condition, Outcome[Any], Outcome[Any], bool | None, bool | None]] = []

    def add(ours: _Piece, theirs: _Piece, *, ours_is_left: bool) -> None:
        pinned, _ = _carry_pins(all_of(ours[0], theirs[0]))
        if pinned != FALSE:
            left, right = (ours, theirs) if ours_is_left else (theirs, ours)
            cells.append((pinned, left[1], right[1], left[2], right[2]))

    # Both sides split cleanly.
    if pieces_a is not None and pieces_b is not None:
        # One piece of an answer holds at any sizes: where both answers split at one condition, the piece under it
        # on one side meets no other piece on the other side.
        whens_a, whens_b = {piece[0] for piece in pieces_a}, {piece[0] for piece in pieces_b}
        for piece_a in pieces_a:
            for piece_b in pieces_b:
                if piece_a[0] != piece_b[0] and (piece_a[0] in whens_b or piece_b[0] in whens_a):
                    continue
                add(piece_a, piece_b, ours_is_left=True)
                if len(cells) > max_cases:
                    return whole, True
        return cells, False

    # Exactly one side split; try cross-refining the unsplit Unknown side.
    if pieces_a is not None:
        known, unsplit_ans, unsplit_dialect = pieces_a, ans_b, dialect_b
        unsplit_args, unsplit_kwargs = args_b, kwargs_b
        known_is_left = True
    elif pieces_b is not None:
        known, unsplit_ans, unsplit_dialect = pieces_b, ans_a, dialect_a
        unsplit_args, unsplit_kwargs = args_a, kwargs_a
        known_is_left = False
    else:
        # Neither side split (both unsplit Unknown).
        return whole, False
    if len(known) <= 1:
        return whole, False

    base_bug = _is_bug_risk(unsplit_dialect, rule, unsplit_args, unsplit_kwargs, unsplit_ans, base_facts)
    # Where the other side has a bug at some sizes only, the split stands whatever this one answers.
    improved = any(bug for _, _, bug in known)
    eff_rule, _, _ = _dialect._effective_call(rule, unsplit_args, unsplit_kwargs)
    if eff_rule not in unsplit_dialect.held or eff_rule in _NO_FACTS_RULES:
        if improved:
            for piece in known:
                add(piece, (TRUE, unsplit_ans, base_bug), ours_is_left=known_is_left)
            return cells, False
        return whole, False

    for piece in known:
        try:
            sub_facts = piece[0].facts_part(base_facts)
        except Contradiction:
            continue
        if sub_facts == base_facts:
            sub_ans, sub_bug = unsplit_ans, base_bug
        else:
            sub_ans = unsplit_dialect._call_rule(rule, unsplit_args, unsplit_kwargs, facts=sub_facts)
            sub_bug = _is_bug_risk(unsplit_dialect, rule, unsplit_args, unsplit_kwargs, sub_ans, sub_facts)
        if not isinstance(sub_ans, Unknown) or sub_ans.cases is not None or sub_bug != base_bug:
            improved = True
        sub_pieces, sub_budget = _pieces(
            unsplit_dialect, rule, unsplit_args, unsplit_kwargs, sub_ans, sub_facts, max_cases
        )
        if sub_budget:
            return whole, True
        for sub_piece in sub_pieces if sub_pieces is not None else [(TRUE, sub_ans, sub_bug)]:
            add(piece, sub_piece, ours_is_left=known_is_left)
        if len(cells) > max_cases:
            return whole, True

    return (cells if improved else whole), False


def diverge(
    lib_a: str | Dialect,
    lib_b: str | Dialect,
    rule: Rule | AdapterOp | str | Callable[..., Outcome[Any]],
    *args: Any,
    facts: Facts | None = None,
    **kwargs: Any,
) -> DivergenceReport:
    """Compare two libraries on one symbolic rule call.

    Evaluates `rule` with `*args` and `**kwargs` under both libraries,
    intersects their `Unknown.cases` splits under `facts`, classifies every
    satisfiable cell, and synthesizes a minimal concrete witness for each
    disagreeing or bug-risk regime.

    Args:
        lib_a: First library name (such as `"numpy"` or `"torch"`) or `Dialect`.
        lib_b: Second library name or `Dialect`.
        rule: Rule name (`Rule`, `AdapterOp`, `str`) or the rule itself, the
            module's function or a `Dialect`'s.
        *args: Positional arguments forwarded to the rule.
        facts: Facts restricting the domain of symbolic sizes.
        **kwargs: Keyword arguments forwarded to the rule.

    Returns:
        A `DivergenceReport` covering every satisfiable regime.

    Raises:
        TypeError: When a library, rule, or `facts` argument has an invalid type.
        ValueError: When a library or rule name is unknown, a callable is not
            a rule of shaperules, or the rule returns a plain value rather
            than an `Outcome`.
        UnsupportedArgument: When the call arguments are rejected by either
            library's input gate.
    """
    dialect_a = _resolve_dialect(lib_a)
    dialect_b = _resolve_dialect(lib_b)
    resolved_rule = _resolve_rule(rule)
    base_facts = _check_facts(facts)

    call_names, nonneg_list = _collect_call_domain(resolved_rule, args, kwargs)
    asked = _Asked(base_facts, call_names, _dedupe_nonneg(nonneg_list))

    ans_a = dialect_a._call_rule(resolved_rule, args, kwargs, facts=base_facts)
    ans_b = dialect_b._call_rule(resolved_rule, args, kwargs, facts=base_facts)

    cells, hit_budget = _intersect_outcomes(
        dialect_a, dialect_b, resolved_rule, args, kwargs, args, kwargs, ans_a, ans_b, base_facts, _MAX_CASES
    )
    if hit_budget:
        if asked.possible(TRUE, asked.names) == "unsat":
            return DivergenceReport((), True)
        return DivergenceReport((Regime(TRUE, DivergenceKind.UNPROVEN, ans_a, ans_b, None, None),), False)

    regimes: list[Regime] = []
    complete = True
    for cell_when, left, right, left_bug, right_bug in cells:
        cell_regimes, cell_complete = _classify_cell(
            dialect_a,
            dialect_b,
            resolved_rule,
            args,
            kwargs,
            args,
            kwargs,
            cell_when,
            left,
            right,
            asked,
            None,
            left_bug=left_bug,
            right_bug=right_bug,
        )
        regimes.extend(cell_regimes)
        if not cell_complete:
            complete = False

    return DivergenceReport(_merge_regimes(regimes, asked), complete)


@dataclass(slots=True)
class _ChainState:
    when: Condition
    shapes_a: dict[str | int, Shape]
    shapes_b: dict[str | int, Shape]
    facts: Facts


def diverge_chain(
    lib_a: str | Dialect,
    lib_b: str | Dialect,
    chain: Chain,
    *,
    facts: Facts | None = None,
    max_paths: int = 256,
) -> DivergenceReport:
    """Compare two libraries step by step along a symbolic `Chain`.

    Walks `chain` in lock step under both libraries. Only agreeing `Known`
    paths advance to later steps, so earlier steps prune unreachable regimes
    and every diverging regime records the exact zero-based index of the first
    diverging step alongside a minimal concrete witness that passes all
    earlier steps on both libraries.

    Args:
        lib_a: First library name or `Dialect`.
        lib_b: Second library name or `Dialect`.
        chain: The `Chain` of inputs and steps to compare.
        facts: Facts restricting the domain of symbolic sizes.
        max_paths: Maximum number of agreeing live paths retained after a step.

    Returns:
        A `DivergenceReport` whose non-`AGREE` regimes carry `step` indices.

    Raises:
        TypeError: When a library, `chain`, `facts`, or `max_paths` argument has
            an invalid type.
        ValueError: When a library name is unknown or `max_paths < 1`.
        UnsupportedArgument: When a step's arguments are rejected by either
            library's input gate.
    """
    dialect_a = _resolve_dialect(lib_a)
    dialect_b = _resolve_dialect(lib_b)
    if not isinstance(chain, Chain):
        raise TypeError(f"chain must be a Chain, not {type(chain).__name__}")
    base_facts = _check_facts(facts)
    if isinstance(max_paths, bool) or not isinstance(max_paths, int):
        raise TypeError(f"max_paths must be an int, not {type(max_paths).__name__}")
    if max_paths < 1 or max_paths > MAX_PATHS:
        raise ValueError(f"max_paths must be between 1 and {MAX_PATHS}, not {max_paths}")

    call_names, nonneg_list = _collect_chain_domain(chain)
    asked = _Asked(base_facts, call_names, _dedupe_nonneg(nonneg_list))
    if asked.possible(TRUE, asked.names) == "unsat":
        return DivergenceReport((), True)

    minted = _minted(chain)
    told = _told(minted, base_facts)
    live_keys_by_step = _live_after(chain.steps)
    last_step = len(chain.steps) - 1
    longest = _PATH_LENGTH * max(256, max_paths)

    initial_shapes: dict[str | int, Shape] = {k: v for k, v in chain.inputs.items()}
    taken = _taken(chain)
    states: list[_ChainState] = [_ChainState(TRUE, dict(initial_shapes), dict(initial_shapes), asked.seen())]
    regimes: list[Regime] = []
    complete = True

    for step_index, step in enumerate(chain.steps):
        if not states:
            break
        live_keys = live_keys_by_step[step_index]
        merged: dict[tuple[tuple[Shape, ...], tuple[Shape, ...]], list[Condition]] = {}
        overflow: str | None = None

        for state in states:
            args_a, kwargs_a = step._resolve_args(state.shapes_a)
            args_b, kwargs_b = step._resolve_args(state.shapes_b)
            wide = (*step._wide_ids(state.shapes_a, taken), *step._wide_ids(state.shapes_b, taken))
            with _gate._allow_wide_shapes(wide):
                ans_a = dialect_a._call_rule(step.rule, args_a, kwargs_a, facts=state.facts)
                ans_b = dialect_b._call_rule(step.rule, args_b, kwargs_b, facts=state.facts)
                cells, hit_budget = _intersect_outcomes(
                    dialect_a,
                    dialect_b,
                    step.rule,
                    args_a,
                    kwargs_a,
                    args_b,
                    kwargs_b,
                    ans_a,
                    ans_b,
                    state.facts,
                    max_paths,
                )
                if hit_budget:
                    shown = asked.shown(state.when)
                    regimes.append(Regime(shown, DivergenceKind.UNPROVEN, ans_a, ans_b, None, step_index))
                    complete = False
                    continue

                for local_when, left, right, left_bug, right_bug in cells:
                    subst_when = local_when._substitute(told) if told else local_when
                    full_when, pins = _carry_pins(all_of(state.when, subst_when))
                    if full_when == FALSE:
                        continue
                    if full_when != TRUE:
                        asked.begin()
                    if asked.ran_out(full_when):
                        overflow = "too many comparisons"
                        break
                    if _fresh_in(full_when, minted):
                        if asked.least(full_when, ())[0] == "unsat":
                            continue
                        shown = asked.shown(state.when)
                        regimes.append(Regime(shown, DivergenceKind.UNPROVEN, ans_a, ans_b, None, step_index))
                        complete = False
                        continue

                    cell_regimes, cell_complete = _classify_cell(
                        dialect_a,
                        dialect_b,
                        step.rule,
                        args_a,
                        kwargs_a,
                        args_b,
                        kwargs_b,
                        full_when,
                        left,
                        right,
                        asked,
                        step_index,
                        left_bug=left_bug,
                        right_bug=right_bug,
                    )
                    if not cell_complete:
                        complete = False

                    for reg in cell_regimes:
                        if reg.kind is not DivergenceKind.AGREE:
                            regimes.append(reg)
                            continue
                        if isinstance(left, Refused):
                            regimes.append(Regime(reg.when, DivergenceKind.AGREE, left, right, None, None))
                            continue
                        if step_index == last_step:
                            regimes.append(Regime(reg.when, DivergenceKind.AGREE, left, right, None, None))
                            continue
                        assert isinstance(left, Known) and isinstance(right, Known)
                        shape_a = cast(Shape, left.value)
                        shape_b = cast(Shape, right.value)
                        adv_when, adv_pins = _carry_pins(all_of(full_when, reg.when))
                        if adv_when == FALSE:
                            continue
                        all_pins = {**pins, **adv_pins}
                        try:
                            live_a = tuple(
                                substitute_shape(shape_a if k == step_index else state.shapes_a[k], all_pins)
                                if all_pins
                                else (shape_a if k == step_index else state.shapes_a[k])
                                for k in live_keys
                            )
                            live_b = tuple(
                                substitute_shape(shape_b if k == step_index else state.shapes_b[k], all_pins)
                                if all_pins
                                else (shape_b if k == step_index else state.shapes_b[k])
                                for k in live_keys
                            )
                        except ValueError:
                            continue
                        merged.setdefault((live_a, live_b), []).append(adv_when)
                        if len(merged) > max_paths:
                            overflow = "too many cases"
                            break
                    if overflow:
                        break
            if overflow:
                break

        if overflow:
            for state in states:
                shown = asked.shown(state.when)
                regimes.append(
                    Regime(
                        shown,
                        DivergenceKind.UNPROVEN,
                        Unknown(overflow),
                        Unknown(overflow),
                        None,
                        step_index,
                    )
                )
            complete = False
            break

        next_states: list[_ChainState] = []
        paths = [(live, _tidy_guard(_either(*whens), asked.tidied)) for live, whens in merged.items()]
        asked.carry([cond for _, cond in paths])
        for (live_a, live_b), cond in paths:
            try:
                path_facts = cond.facts_part(asked.seen())
            except Contradiction:
                continue
            next_states.append(
                _ChainState(
                    cond,
                    dict(zip(live_keys, live_a, strict=True)),
                    dict(zip(live_keys, live_b, strict=True)),
                    path_facts,
                )
            )
        if next_states and not _is_small(AnyOf(tuple(s.when for s in next_states)), longest):
            for state in states:
                shown = asked.shown(state.when)
                regimes.append(
                    Regime(
                        shown,
                        DivergenceKind.UNPROVEN,
                        Unknown("too many comparisons"),
                        Unknown("too many comparisons"),
                        None,
                        step_index,
                    )
                )
            complete = False
            break
        states = next_states

    return DivergenceReport(_merge_regimes(regimes, asked), complete)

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
    n == 0 exception {'n': 0}
    >>> print(report.agree_guard)
    n >= 6

No second table of backend quirks lives here: every difference comes from the
two `Dialect` profiles, their `bugs`, `UNKNOWN_BY_DESIGN`, and `Unknown.cases`.
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

from . import _dialect, _gate, _smt, forms
from ._context import LIBRARY
from ._dialect import Dialect, library
from .cases import FALSE, TRUE, AnyOf, Case, Cases, Condition, _is_small, _reduce, all_of, any_of, compare
from .chains import (
    _PATH_LENGTH,
    MAX_PATHS,
    Chain,
    Ref,
    _carry_pins,
    _either,
    _fresh_in,
    _Known,
    _live_after,
    _minted,
    _resolve,
    _tidy_guard,
    _told,
    _wide_ids,
)
from .dims import AnyDim, Dim, Run, Shape, as_shape, dim, dim_or_int, substitute_shape
from .facts import Contradiction, Facts
from .forms import PolyForm
from .indexing import IntArray, Mask
from .outcome import Known, Outcome, Refused, Unknown
from .rules import AdapterOp, Rule

__all__ = [
    "DivergenceKind",
    "DivergenceReport",
    "Regime",
    "diverge",
    "diverge_chain",
]

_MAX_CASES = 256
_NO_FACTS_RULES: frozenset[Rule] = frozenset({
    Rule.CAN_CAST,
    Rule.PRODUCT_DTYPE,
    Rule.REDUCE_DTYPE,
    Rule.RESULT_TYPE,
    Rule.UFUNC_DTYPE,
    Rule.UFUNC_DTYPES,
    Rule.UFUNC_METHOD_DTYPE,
})
_NOT_SHAPED_SIZED: frozenset[Rule] = _dialect.SIZED
_FREE_NAME_KINDS = frozenset({"newshape", "newshape or None", "counts", "pad widths", "slice"})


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
    """Both libraries refuse with different exception classes."""

    LIBRARY_BUG_RISK = "library-bug"
    """At least one library hits a known bug guard or `UNKNOWN_BY_DESIGN` entry."""

    UNPROVEN = "unproven"
    """Equivalence could not be proven (unmodelled op, `Unknown` without cases, `ANY`, or budget limit)."""


@dataclass(frozen=True, slots=True)
class Regime:
    """One symbolic cell comparing two libraries under a shared guard.

    Attributes:
        when: Symbolic guard defining this cell (simplified under `facts`).
        kind: Classification of the disagreement or agreement.
        left: First library's `Outcome` in this regime.
        right: Second library's `Outcome` in this regime.
        witness: Minimal non-negative concrete assignment reproducing a
            diverging or bug-risk regime; `None` for `AGREE` and `UNPROVEN`.
        step: Zero-based index of the first diverging step for `diverge_chain`,
            or `None` for single calls and agreeing chain paths.
    """

    when: Condition
    kind: DivergenceKind
    left: Outcome[Any]
    right: Outcome[Any]
    witness: dict[str, int] | None = None
    step: int | None = None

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
        complete: `True` when every regime was decided without hitting
            `UNPROVEN` (an unsplit `Unknown`, `ANY`, or solver/path budget).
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
        name = getattr(rule, "__name__", None)
        if not isinstance(name, str):
            raise TypeError(f"rule must be a Rule, str, or rule function, not {type(rule).__name__}")
        try:
            resolved = Rule(name)
        except ValueError as error:
            raise ValueError(f"unknown rule {name!r}") from error
        if resolved not in _dialect.RULES:
            raise ValueError(f"unknown rule {resolved.value!r}")
    else:
        raise TypeError(f"rule must be a Rule, str, or rule function, not {type(rule).__name__}")
    if resolved in _dialect.PLAIN:
        raise ValueError(f"{resolved.value!r} returns a plain value, not an Outcome")
    if resolved is not Rule.RAVEL and resolved not in _dialect.RULES:
        raise ValueError(f"unknown rule {resolved.value!r}")
    return resolved


def _check_facts(facts: Facts | None) -> Facts:
    if facts is None:
        return Facts()
    if isinstance(facts, Facts):
        return facts
    raise TypeError(f"facts must be a Facts object or None, not {type(facts).__name__}")


def _effective_call(
    rule: Rule, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Rule, tuple[Any, ...], dict[str, Any]]:
    """Map `Rule.RAVEL` onto `Rule.RESHAPE` with `newshape=(-1,)`, leaving other rules unchanged."""
    if rule is not Rule.RAVEL:
        return rule, args, kwargs
    if args:
        return Rule.RESHAPE, (args[0], (-1,)), {k: v for k, v in kwargs.items() if k != "shape"}
    if "shape" in kwargs:
        rest = {k: v for k, v in kwargs.items() if k != "shape"}
        return Rule.RESHAPE, (kwargs["shape"], (-1,)), rest
    return Rule.RESHAPE, args, kwargs


def _call_dialect(
    dialect: Dialect,
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    facts: Facts,
) -> Outcome[Any]:
    if rule is Rule.RAVEL:
        if args:
            return dialect.reshape(args[0], (-1,), facts=facts)
        return dialect.reshape(kwargs["shape"], (-1,), facts=facts)
    fn = cast(Callable[..., Outcome[Any]], getattr(dialect, rule.value))
    if rule in _NO_FACTS_RULES:
        return fn(*args, **kwargs)
    return fn(*args, **kwargs, facts=facts)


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


def _add_free_names(value: Any, call_names: set[str]) -> None:
    if isinstance(value, PolyForm):
        call_names.update(forms.names(value))
    elif isinstance(value, str):
        try:
            parsed = dim_or_int(value)
        except (TypeError, ValueError):
            return
        if isinstance(parsed, PolyForm):
            call_names.update(forms.names(parsed))
    elif isinstance(value, slice):
        for part in (value.start, value.stop, value.step):
            _add_free_names(part, call_names)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _add_free_names(item, call_names)


def _add_index_key(key: Any, call_names: set[str], nonneg: list[Dim]) -> None:
    items = key if isinstance(key, tuple) else (key,)
    for item in items:
        if isinstance(item, IntArray):
            _add_shape_nonneg(item.shape, call_names, nonneg)
        elif isinstance(item, Mask):
            _add_shape_nonneg(item.shape, call_names, nonneg)
            if not item._minted and isinstance(item.length, PolyForm):
                _add_dim_nonneg(item.length, call_names, nonneg)
        elif isinstance(item, slice):
            for part in (item.start, item.stop, item.step):
                _add_free_names(part, call_names)


def _add_mask(value: Any, call_names: set[str], nonneg: list[Dim]) -> None:
    if isinstance(value, Mask):
        _add_shape_nonneg(value.shape, call_names, nonneg)
        if not value._minted and isinstance(value.length, PolyForm):
            _add_dim_nonneg(value.length, call_names, nonneg)


def _collect_call_domain(
    rule: Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[set[str], list[Dim]]:
    """Collect variable names and operand sizes that must stay non-negative."""
    eff_rule, eff_args, eff_kwargs = _effective_call(rule, args, kwargs)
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
        elif kind_name in _FREE_NAME_KINDS:
            _add_free_names(value, call_names)
    return call_names, nonneg


def _replace_refs(value: Any) -> Any:
    if isinstance(value, Ref):
        return ()
    if type(value) is list:
        return [_replace_refs(item) for item in value]
    if type(value) is tuple:
        return tuple(_replace_refs(item) for item in value)
    return value


def _collect_chain_domain(chain: Chain) -> tuple[set[str], list[Dim]]:
    call_names: set[str] = set()
    nonneg: list[Dim] = []
    for input_shape in chain.inputs.values():
        for size in input_shape:
            if isinstance(size, PolyForm):
                call_names.update(forms.names(size))
                nonneg.append(size)
    for step in chain.steps:
        dummy_args = tuple(_replace_refs(arg) for arg in step.args)
        dummy_kwargs = {k: _replace_refs(v) for k, v in step.kwargs.items()}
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
    eff_rule, eff_args, eff_kwargs = _effective_call(rule, args, kwargs)
    if eff_rule in dialect.bugs:
        bug_kwargs = eff_kwargs if eff_rule in _NO_FACTS_RULES else {**eff_kwargs, "facts": facts}
        try:
            if _dialect.kept(dialect._profile, eff_rule, dialect.bugs[eff_rule], eff_args, bug_kwargs) is not None:
                return True
        except Exception:  # noqa: BLE001 - guard inspection must not mask the rule outcome
            pass
    phrases = _dialect.UNKNOWN_BY_DESIGN.get(dialect.name, ())
    return any(phrase in answer.reason for phrase in phrases)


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
    eff_rule, eff_args, eff_kwargs = _effective_call(rule, args, kwargs)
    token = LIBRARY.set(dialect._profile)
    try:
        limited = dialect._limited(eff_rule, then, eff_args, {**eff_kwargs, "facts": cell_facts})
    finally:
        LIBRARY.reset(token)
    if isinstance(limited, Refused):
        label_kwargs = eff_kwargs
        return _dialect._relabel(limited, dialect._profile, eff_rule, eff_args, label_kwargs)
    return then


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


def _check_sat_or_minimal(
    stated: _smt.Stated,
    cond: Condition,
    names: tuple[str, ...],
    nonneg: tuple[Dim, ...],
    *,
    need_witness: bool,
) -> tuple[_smt.TriResult, dict[str, int] | None]:
    if not need_witness:
        if cond == TRUE and not stated and not any(
            (low := forms.lower_bound(s)) is not None and low < 0 for s in nonneg if isinstance(s, PolyForm)
        ):
            return "sat", None
    return _smt.find_minimal_model(stated, cond, names, nonneg=nonneg)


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


def _compare_known_shapes(
    shape_a: Shape,
    shape_b: Shape,
    cell_when: Condition,
    shown_when: Condition,
    left: Known[Any],
    right: Known[Any],
    base_facts: Facts,
    witness_names: tuple[str, ...],
    nonneg: tuple[Dim, ...],
    step: int | None,
) -> tuple[list[Regime], bool]:
    """Compare two `Known` shapes/sizes under `cell_when`."""
    has_any_or_anon_run = any(
        isinstance(d, AnyDim) or (isinstance(d, Run) and d.name is None)
        for d in (*shape_a, *shape_b)
    )
    if shape_a == shape_b and not has_any_or_anon_run:
        verdict, _ = _check_sat_or_minimal(
            base_facts._stated, cell_when, witness_names, nonneg, need_witness=False
        )
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        return [Regime(shown_when, DivergenceKind.AGREE, left, right, None, step)], True

    has_run = any(isinstance(d, Run) for d in (*shape_a, *shape_b))
    if has_run and not _aligned_runs(shape_a, shape_b):
        min_a, max_a = _rank_interval(shape_a, base_facts)
        min_b, max_b = _rank_interval(shape_b, base_facts)
        verdict, witness = _smt.find_minimal_model(base_facts._stated, cell_when, witness_names, nonneg=nonneg)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        disjoint = (max_a is not None and max_a < min_b) or (max_b is not None and max_b < min_a)
        if disjoint:
            return [Regime(shown_when, DivergenceKind.SILENT_SHAPE, left, right, witness, step)], True
        return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False

    if len(shape_a) != len(shape_b):
        verdict, witness = _smt.find_minimal_model(base_facts._stated, cell_when, witness_names, nonneg=nonneg)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        return [Regime(shown_when, DivergenceKind.SILENT_SHAPE, left, right, witness, step)], True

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
        verdict, witness = _smt.find_minimal_model(base_facts._stated, diff_when, diff_names, nonneg=nonneg)
        if verdict == "sat":
            out.append(
                Regime(
                    _tidy_guard(_reduce(diff_when, base_facts)),
                    DivergenceKind.SILENT_SHAPE,
                    left,
                    right,
                    witness,
                    step,
                )
            )
        elif verdict == "unknown":
            out.append(
                Regime(
                    _tidy_guard(_reduce(diff_when, base_facts)),
                    DivergenceKind.UNPROVEN,
                    left,
                    right,
                    None,
                    step,
                )
            )
            complete = False

    same_when = all_of(cell_when, known_eq)
    if same_when != FALSE:
        same_names = tuple(sorted(set(witness_names) | set(same_when.names())))
        verdict, _ = _check_sat_or_minimal(
            base_facts._stated, same_when, same_names, nonneg, need_witness=False
        )
        if verdict == "sat":
            same_shown = _tidy_guard(_reduce(same_when, base_facts))
            if has_any:
                out.append(Regime(same_shown, DivergenceKind.UNPROVEN, left, right, None, step))
                complete = False
            else:
                out.append(Regime(same_shown, DivergenceKind.AGREE, left, right, None, step))
        elif verdict == "unknown":
            out.append(
                Regime(
                    _tidy_guard(_reduce(same_when, base_facts)),
                    DivergenceKind.UNPROVEN,
                    left,
                    right,
                    None,
                    step,
                )
            )
            complete = False

    return out, complete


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
    base_facts: Facts,
    call_names: set[str],
    nonneg: tuple[Dim, ...],
    step: int | None,
    *,
    left_bug: bool | None = None,
    right_bug: bool | None = None,
) -> tuple[list[Regime], bool]:
    """Classify one intersected cell `(cell_when, left, right)`."""
    witness_names = tuple(sorted(call_names | set(cell_when.names())))
    shown_when = _tidy_guard(_reduce(cell_when, base_facts))

    if isinstance(left, Unknown) or isinstance(right, Unknown):
        verdict, witness = _smt.find_minimal_model(base_facts._stated, cell_when, witness_names, nonneg=nonneg)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        is_bug_a = (
            left_bug
            if left_bug is not None
            else _is_bug_risk(dialect_a, rule, args_a, kwargs_a, left, base_facts)
        )
        is_bug_b = (
            right_bug
            if right_bug is not None
            else _is_bug_risk(dialect_b, rule, args_b, kwargs_b, right, base_facts)
        )
        if is_bug_a or is_bug_b:
            return [Regime(shown_when, DivergenceKind.LIBRARY_BUG_RISK, left, right, witness, step)], True
        return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False

    if isinstance(left, Known) and isinstance(right, Refused) or isinstance(left, Refused) and isinstance(right, Known):
        verdict, witness = _smt.find_minimal_model(base_facts._stated, cell_when, witness_names, nonneg=nonneg)
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        return [Regime(shown_when, DivergenceKind.CRASH, left, right, witness, step)], True

    if isinstance(left, Refused) and isinstance(right, Refused):
        same_exc = left.refusal.raises == right.refusal.raises
        verdict, witness = _check_sat_or_minimal(
            base_facts._stated, cell_when, witness_names, nonneg, need_witness=not same_exc
        )
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        if not same_exc:
            return [Regime(shown_when, DivergenceKind.EXCEPTION, left, right, witness, step)], True
        if left.refusal.raises == "Exception" and dialect_a is not dialect_b:
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        return [Regime(shown_when, DivergenceKind.AGREE, left, right, None, step)], True

    assert isinstance(left, Known) and isinstance(right, Known)
    if rule in _NO_FACTS_RULES:
        equal_val = left.value == right.value and type(left.value) is type(right.value)
        verdict, witness = _check_sat_or_minimal(
            base_facts._stated, cell_when, witness_names, nonneg, need_witness=not equal_val
        )
        if verdict == "unsat":
            return [], True
        if verdict == "unknown":
            return [Regime(shown_when, DivergenceKind.UNPROVEN, left, right, None, step)], False
        if equal_val:
            return [Regime(shown_when, DivergenceKind.AGREE, left, right, None, step)], True
        return [Regime(shown_when, DivergenceKind.SILENT_DTYPE, left, right, witness, step)], True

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
        shown_when,
        left,
        right,
        base_facts,
        witness_names,
        nonneg,
        step,
    )


def _witness_key(witness: dict[str, int]) -> tuple[int, list[tuple[str, int]]]:
    return (sum(witness.values()), sorted(witness.items()))


def _merge_regimes(regimes: Sequence[Regime]) -> tuple[Regime, ...]:
    """Merge regimes sharing identical `(kind, left, right, step)`."""
    merged: list[Regime] = []
    index_by_key: dict[tuple[DivergenceKind, Any, Any, int | None], int] = {}
    for regime in regimes:
        key = (regime.kind, regime.left, regime.right, regime.step)
        pos = index_by_key.get(key)
        if pos is None:
            index_by_key[key] = len(merged)
            merged.append(regime)
            continue
        existing = merged[pos]
        when = _tidy_guard(any_of(existing.when, regime.when))
        if existing.witness is None:
            witness = regime.witness
        elif regime.witness is None:
            witness = existing.witness
        else:
            witness = (
                existing.witness
                if _witness_key(existing.witness) <= _witness_key(regime.witness)
                else regime.witness
            )
        merged[pos] = Regime(when, regime.kind, regime.left, regime.right, witness, regime.step)
    return tuple(merged)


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

    Returns `(cells, hit_budget)`. When one side has cases and the other is an
    unsplit `Unknown` on a held rule, re-evaluates the unsplit side under each
    case's `facts_part` to turn partial bug/design guards into exact splits.
    """
    exp_a, budget_a = _expand_outcome(dialect_a, rule, args_a, kwargs_a, ans_a, base_facts, max_cases)
    exp_b, budget_b = _expand_outcome(dialect_b, rule, args_b, kwargs_b, ans_b, base_facts, max_cases)
    if budget_a or budget_b:
        return [(TRUE, ans_a, ans_b, None, None)], True

    # Both sides expanded cleanly.
    if exp_a is not None and exp_b is not None:
        cells: list[tuple[Condition, Outcome[Any], Outcome[Any], bool | None, bool | None]] = []
        for ca in exp_a:
            for cb in exp_b:
                cell_when = all_of(ca.when, cb.when)
                if cell_when == FALSE:
                    continue
                pinned, _ = _carry_pins(cell_when)
                if pinned == FALSE:
                    continue
                cells.append((pinned, ca.then, cb.then, False, False))
                if len(cells) > max_cases:
                    return [(TRUE, ans_a, ans_b, None, None)], True
        return cells, False

    # Neither side expanded (both unsplit Unknown).
    if exp_a is None and exp_b is None:
        return [(TRUE, ans_a, ans_b, None, None)], False

    # Exactly one side expanded; try cross-refining the unsplit Unknown side.
    if exp_a is not None:
        assert exp_b is None
        known_cases, unsplit_ans, unsplit_dialect = exp_a, ans_b, dialect_b
        unsplit_args, unsplit_kwargs = args_b, kwargs_b
        unsplit_is_right = True
    else:
        assert exp_b is not None
        known_cases, unsplit_ans, unsplit_dialect = exp_b, ans_a, dialect_a
        unsplit_args, unsplit_kwargs = args_a, kwargs_a
        unsplit_is_right = False

    eff_rule, _, _ = _effective_call(rule, unsplit_args, unsplit_kwargs)
    if eff_rule not in unsplit_dialect.held or eff_rule in _NO_FACTS_RULES or len(known_cases) <= 1:
        return [(TRUE, ans_a, ans_b, None, None)], False

    base_bug = _is_bug_risk(unsplit_dialect, rule, unsplit_args, unsplit_kwargs, unsplit_ans, base_facts)
    refined: list[tuple[Condition, Outcome[Any], Outcome[Any], bool | None, bool | None]] = []
    any_improved = False
    for case in known_cases:
        try:
            sub_facts = case.when.facts_part(base_facts)
        except Contradiction:
            continue
        if sub_facts == base_facts:
            sub_ans = unsplit_ans
            sub_bug: bool | None = base_bug
        else:
            sub_ans = _call_dialect(unsplit_dialect, rule, unsplit_args, unsplit_kwargs, sub_facts)
            sub_bug = _is_bug_risk(unsplit_dialect, rule, unsplit_args, unsplit_kwargs, sub_ans, sub_facts)
        if not isinstance(sub_ans, Unknown) or sub_ans.cases is not None or sub_bug != base_bug:
            any_improved = True
        sub_exp, sub_budget = _expand_outcome(
            unsplit_dialect, rule, unsplit_args, unsplit_kwargs, sub_ans, sub_facts, max_cases
        )
        if sub_budget:
            return [(TRUE, ans_a, ans_b, None, None)], True
        if sub_exp is None:
            pinned, _ = _carry_pins(case.when)
            if pinned == FALSE:
                continue
            if unsplit_is_right:
                refined.append((pinned, case.then, sub_ans, False, sub_bug))
            else:
                refined.append((pinned, sub_ans, case.then, sub_bug, False))
        else:
            for sc in sub_exp:
                cell_when = all_of(case.when, sc.when)
                if cell_when == FALSE:
                    continue
                pinned, _ = _carry_pins(cell_when)
                if pinned == FALSE:
                    continue
                if unsplit_is_right:
                    refined.append((pinned, case.then, sc.then, False, False))
                else:
                    refined.append((pinned, sc.then, case.then, False, False))
        if len(refined) > max_cases:
            return [(TRUE, ans_a, ans_b, None, None)], True

    if not any_improved:
        return [(TRUE, ans_a, ans_b, None, None)], False
    return refined, False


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
        rule: Rule name (`Rule`, `AdapterOp`, `str`) or rule callable.
        *args: Positional arguments forwarded to the rule.
        facts: Facts restricting the domain of symbolic sizes.
        **kwargs: Keyword arguments forwarded to the rule.

    Returns:
        A `DivergenceReport` covering every satisfiable regime.

    Raises:
        TypeError: When a library, rule, or `facts` argument has an invalid type.
        ValueError: When a library or rule name is unknown, or the rule returns
            a plain value rather than an `Outcome`.
        UnsupportedArgument: When the call arguments are rejected by either
            library's input gate.
    """
    dialect_a = _resolve_dialect(lib_a)
    dialect_b = _resolve_dialect(lib_b)
    resolved_rule = _resolve_rule(rule)
    base_facts = _check_facts(facts)

    call_names, nonneg_list = _collect_call_domain(resolved_rule, args, kwargs)
    nonneg = _dedupe_nonneg(nonneg_list)

    ans_a = _call_dialect(dialect_a, resolved_rule, args, kwargs, base_facts)
    ans_b = _call_dialect(dialect_b, resolved_rule, args, kwargs, base_facts)

    cells, hit_budget = _intersect_outcomes(
        dialect_a, dialect_b, resolved_rule, args, kwargs, args, kwargs, ans_a, ans_b, base_facts, _MAX_CASES
    )
    if hit_budget:
        witness_names = tuple(sorted(call_names))
        verdict, _ = _check_sat_or_minimal(base_facts._stated, TRUE, witness_names, nonneg, need_witness=False)
        if verdict == "unsat":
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
            base_facts,
            call_names,
            nonneg,
            None,
            left_bug=left_bug,
            right_bug=right_bug,
        )
        regimes.extend(cell_regimes)
        if not cell_complete:
            complete = False

    return DivergenceReport(_merge_regimes(regimes), complete)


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
    nonneg = _dedupe_nonneg(nonneg_list)
    initial_names = tuple(sorted(call_names))
    init_verdict, _ = _check_sat_or_minimal(base_facts._stated, TRUE, initial_names, nonneg, need_witness=False)
    if init_verdict == "unsat":
        return DivergenceReport((), True)

    known = _Known(base_facts)
    minted = _minted(chain)
    told = _told(minted, base_facts)
    live_keys_by_step = _live_after(chain.steps)
    last_step = len(chain.steps) - 1
    longest = _PATH_LENGTH * max(256, max_paths)

    initial_shapes: dict[str | int, Shape] = {k: v for k, v in chain.inputs.items()}
    states: list[_ChainState] = [_ChainState(TRUE, dict(initial_shapes), dict(initial_shapes), base_facts)]
    regimes: list[Regime] = []
    complete = True

    for step_index, step in enumerate(chain.steps):
        if not states:
            break
        live_keys = live_keys_by_step[step_index]
        merged: dict[tuple[tuple[Shape, ...], tuple[Shape, ...]], list[Condition]] = {}
        overflow = False

        for state in states:
            args_a = tuple(_resolve(arg, state.shapes_a) for arg in step.args)
            kwargs_a = {k: _resolve(v, state.shapes_a) for k, v in step.kwargs.items()}
            args_b = tuple(_resolve(arg, state.shapes_b) for arg in step.args)
            kwargs_b = {k: _resolve(v, state.shapes_b) for k, v in step.kwargs.items()}
            wide = (
                *_wide_ids((step.args, *step.kwargs.values()), state.shapes_a),
                *_wide_ids((step.args, *step.kwargs.values()), state.shapes_b),
            )
            with _gate._allow_wide_shapes(wide):
                ans_a = _call_dialect(dialect_a, step.rule, args_a, kwargs_a, state.facts)
                ans_b = _call_dialect(dialect_b, step.rule, args_b, kwargs_b, state.facts)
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
                    shown = _tidy_guard(_reduce(state.when, base_facts))
                    regimes.append(Regime(shown, DivergenceKind.UNPROVEN, ans_a, ans_b, None, step_index))
                    complete = False
                    continue

                for local_when, left, right, left_bug, right_bug in cells:
                    subst_when = local_when._substitute(told) if told else local_when
                    full_when, pins = _carry_pins(all_of(state.when, subst_when))
                    if full_when == FALSE:
                        continue
                    if _fresh_in(full_when, minted):
                        shown = _tidy_guard(_reduce(state.when, base_facts))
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
                        base_facts,
                        call_names,
                        nonneg,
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
                            overflow = True
                            break
                    if overflow:
                        break
            if overflow:
                break

        if overflow:
            for state in states:
                shown = _tidy_guard(_reduce(state.when, base_facts))
                regimes.append(
                    Regime(
                        shown,
                        DivergenceKind.UNPROVEN,
                        Unknown("too many cases"),
                        Unknown("too many cases"),
                        None,
                        step_index,
                    )
                )
            complete = False
            break

        next_states: list[_ChainState] = []
        for (live_a, live_b), whens in merged.items():
            cond = _tidy_guard(_either(*whens))
            path_facts = known.where(cond)
            if path_facts is None:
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
                shown = _tidy_guard(_reduce(state.when, base_facts))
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

    return DivergenceReport(_merge_regimes(regimes), complete)

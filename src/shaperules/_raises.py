"""Relabel an answer's refusals with the exceptions a library raises.

Inside the rules a refusal names the exception NumPy raises: the rules
that branch on `Refusal.raises` (`reshaping.py`, `dtypes.product_dtype`)
read NumPy's names, and every place that builds a refusal writes one. A
library raises others, so the facade calls `relabel` on the answer at the
boundary, once the rule has returned. It renames each refusal in the
answer by the library's map, `Library.raises`, keyed by the rule and the
refusal's kind: a `Refused`, the likely reading of an `Unknown`, the
likely reading of each doubt, and every refusal among the cases. The
cases are not written for that: the relabelled answer writes them, and
relabels them, the first time they are read.

A refusal stays a refusal whatever the library raises: where the map
holds no class for a pair, which was never measured, it names
`Exception`, which every class the library raises derives from.

Where the map holds `AS_MEASURED` for a pair, the library raised
different classes for different element types, and the rule read the
class from the library's measured cell for these very types
(`Refusal.measured`): the refusal keeps it. A refusal of that pair the
rule gave another way, not read from a cell, names `Exception`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, TypeVar

from ._libraries import Library
from ._libraries.raises import AS_MEASURED
from .cases import Case, Cases, Split
from .outcome import Doubt, Known, Outcome, Refused, Unknown

T = TypeVar("T")

UNMEASURED = "Exception"
"""The class named for a (rule, kind) a library's map does not hold."""

Names = Mapping[tuple[str, str], str]


def relabel(answer: Outcome[T], library: Library, rule: str) -> Outcome[T]:
    """The answer with each refusal naming the exception `library` raises.

    The map is keyed by the rule as the caller names it, and the caller
    builds that key:

    - every rule but `reduce_shape` by its public name: `"concatenate"`,
      `"arg_reduce"`, `"reduce"`, `"hstack"` (not the rule it calls);
    - `reduce_shape` by `"reduce_shape:"` and the reduction's name, the
      call's first argument, given by position or as `name=`:
      `reduce_shape("sum", s, 0)` is keyed `"reduce_shape:sum"`. Bare
      `"reduce_shape"` is in no map, so its refusals would name
      `Exception`.

    A key the map lacks names `Exception`, never a wrong class.

    Args:
        answer: What `rule` answered with `library` current.
        library: The library answered for.
        rule: The key of the rule, built as above.

    Returns:
        The answer, with the same refusals, each naming the library's
        exception. A `Known`, and a `Refused` whose name stays, are given
        back as they are, and every answer under NumPy, whose names the
        rules already give.
    """
    names = library.raises
    if names is None or isinstance(answer, Known):
        return answer
    if isinstance(answer, Refused):
        return _refused(answer, names, rule)
    return _unknown(answer, names, rule)


def _exception_class(answer: Refused, names: Names | None, rule: str) -> str:
    """The exception class `relabel` would name for `answer` under `names`."""
    refusal = answer.refusal
    if names is None:
        return refusal.raises
    if refusal.measured and refusal.raises == UNMEASURED:
        return UNMEASURED
    name = names.get((rule, refusal.kind), UNMEASURED)
    if name == AS_MEASURED:
        return refusal.raises if refusal.measured else UNMEASURED
    return name


def collapse_refusals(rule: str, refusals: Sequence[Refused], library: Library) -> Refused:
    """Collapse several guaranteed-refusal branches of `rule` into one `Refused`.

    When every branch maps to the same exception class under `library`,
    returns the first refusal unchanged. When branches map to distinct
    classes (whether one is `UNMEASURED` or two distinct measured classes),
    widens to `UNMEASURED` (`"Exception"`), preferring an `UNMEASURED`
    branch when one exists so its kind and message carry through. The
    widened refusal keeps `measured=True` so `relabel` preserves `"Exception"`
    at the dialect boundary rather than narrowing back to one branch's class.
    """
    assert refusals
    names = library.raises
    by_class: dict[str, Refused] = {}
    for item in refusals:
        by_class.setdefault(_exception_class(item, names, rule), item)
    if len(by_class) == 1:
        return refusals[0]
    chosen = by_class.get(UNMEASURED, refusals[0])
    if chosen.refusal.raises == UNMEASURED and chosen.refusal.measured:
        return chosen
    return Refused(replace(chosen.refusal, raises=UNMEASURED, measured=True))


def _refused(answer: Refused, names: Names, rule: str) -> Refused:
    refusal = answer.refusal
    if refusal.measured and refusal.raises == UNMEASURED:
        return answer
    name = names.get((rule, refusal.kind), UNMEASURED)
    if name == AS_MEASURED:
        if refusal.measured:
            return answer
        name = UNMEASURED
    return answer if name == refusal.raises else Refused(replace(refusal, raises=name, measured=False))


def _doubt(doubt: Doubt, names: Names, rule: str) -> Doubt:
    if not isinstance(doubt.likely, Refused):
        return doubt
    return replace(doubt, likely=_refused(doubt.likely, names, rule))


def _unknown(answer: Unknown[T], names: Names, rule: str) -> Unknown[T]:
    likely = answer.likely
    if isinstance(likely, Refused):
        likely = _refused(likely, names, rule)
    # A doubt in `partial` is one of `doubts`: each is relabelled once and stays the same object in both.
    doubts = {id(doubt): _doubt(doubt, names, rule) for doubt in answer.doubts}
    partial_shape = answer.partial
    if partial_shape is not None:
        partial_shape = tuple(_part(part, doubts, names, rule) for part in partial_shape)
    out = Unknown(answer.reason, likely, tuple(doubts[id(d)] for d in answer.doubts), partial_shape)
    if answer._cases is None:
        return out
    # The cases may not be written yet: read them, and relabel them, when they are first read.
    object.__setattr__(out, "_cases", partial(_cases_relabelled, answer, names, rule))
    return out


def _part(part: Any, doubts: dict[int, Doubt], names: Names, rule: str) -> Any:
    if not isinstance(part, Doubt):
        return part
    return doubts[id(part)] if id(part) in doubts else _doubt(part, names, rule)


def _cases_relabelled(answer: Unknown[Any], names: Names, rule: str) -> Cases | None:
    cases = answer.cases
    if cases is None:
        return None
    return Cases(tuple(_split(part, names, rule) if isinstance(part, Split) else part for part in cases.parts))


def _split(split: Split, names: Names, rule: str) -> Split:
    return Split(tuple(
        Case(case.when, _refused(case.then, names, rule))
        if isinstance(case.then, Refused)
        else Case(case.when, _unknown(case.then, names, rule))
        if isinstance(case.then, Unknown)
        else case
        for case in split.cases
    ))

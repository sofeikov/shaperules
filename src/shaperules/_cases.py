"""What the rules use to write the cases of an `Unknown`: see `shaperules.cases`."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any, TypeVar, cast

from ._context import ACTIVE
from ._context import RanOut as RanOut
from .cases import TRUE, Case, Cases, Condition, Split, _tidy
from .dims import Dim, Run, Shape, Sizes
from .outcome import Known, Outcome, Refused, Unknown

T = TypeVar("T")


def _build_split(cases: Iterable[Case[Sizes]]) -> Split | Outcome[Sizes]:
    cases = tuple(cases)
    left = _tidy(cases)
    if not left:
        if cases:
            return cases[0].then
        raise ValueError("a split needs at least one case")
    if len(left) == 1:
        return left[0].then
    return Split(tuple(left))


def split(cases: Iterable[Case[Sizes]]) -> Split | Known[Sizes] | Refused:
    """One place from its cases: a `Split`, or its one answer when only one case is left.

    Args:
        cases: The cases of the place, which between them cover every
            assignment.

    Returns:
        The place.
    """
    out = _build_split(cases)
    if isinstance(out, Unknown):
        raise TypeError("use split_open for a split that may collapse to Unknown")
    return out


def split_open(cases: Iterable[Case[Sizes]]) -> Split | Outcome[Sizes]:
    """Like `split`, allowing a single surviving `Unknown` case."""
    return _build_split(cases)


def either(
    when: Condition, then: Known[Sizes] | Refused, otherwise: Known[Sizes] | Refused
) -> Split | Known[Sizes] | Refused:
    """One place with two cases: `then` where `when` holds, `otherwise` where it does not."""
    return split([Case(when, then), Case(~when, otherwise)])


Piece = Dim | Run | Outcome[Any] | Split | None
"""A part of a rule's result as `join` reads it; None where the rule writes no cases."""

Later = Piece | Callable[[], Piece]
"""A piece, or a function that writes it, called only when the cases are read."""


def join(pieces: Sequence[Later]) -> Cases | Outcome[Sizes] | None:
    """The cases of a result from its parts, in axis order.

    Args:
        pieces: A size, an answer about one size or several, a `Split`, or
            None where the cases cannot be written; or a function that
            returns one of these.

    Returns:
        The cases; the answer itself when no part depends on the names;
        None when a part has no cases.
    """
    parts: list[Dim | Split] = []
    for part in pieces:
        piece = part() if callable(part) else part
        if piece is None or isinstance(piece, Run):
            return None
        if isinstance(piece, Unknown):
            if any(
                isinstance(case.then, (Refused, Unknown))
                for earlier in parts if isinstance(earlier, Split) for case in earlier.cases
            ):
                parts.append(Split((Case(TRUE, piece),)))
                break
            return piece
        if isinstance(piece, Refused):
            if any(
                isinstance(case.then, Unknown)
                or (isinstance(case.then, Refused) and case.then.refusal.kind != piece.refusal.kind)
                for earlier in parts if isinstance(earlier, Split) for case in earlier.cases
            ):
                parts.append(Split((Case(TRUE, piece),)))
                break
            return piece
        if isinstance(piece, Split):
            if (
                len(piece.cases) == 1
                and piece.cases[0].when == TRUE
                and isinstance(piece.cases[0].then, Unknown)
            ):
                if any(
                    isinstance(case.then, (Refused, Unknown))
                    for earlier in parts if isinstance(earlier, Split) for case in earlier.cases
                ):
                    parts.append(piece)
                    break
                return None
            parts.append(piece)
        elif isinstance(piece, Known):
            value = piece.value
            if isinstance(value, tuple) and not hasattr(value, "_fields"):
                if any(isinstance(d, Run) for d in value):
                    return None
                parts.extend(value)
            else:
                parts.append(value)
        else:
            parts.append(piece)
    if not any(isinstance(part, Split) for part in parts):
        return Known(cast(Sizes, tuple(parts)))
    if (
        len(parts) == 1
        and isinstance(parts[0], Split)
        and len(parts[0].cases) == 1
        and parts[0].cases[0].when == TRUE
        and isinstance(parts[0].cases[0].then, Unknown)
    ):
        return None
    return Cases(tuple(parts))


def with_cases(answer: Outcome[Shape], pieces: Sequence[Later]) -> Outcome[Shape]:
    """A rule's answer with its cases, narrowed by the facts the rule was given.

    An `Unknown` gets the cases `join` makes of the pieces. A rule given
    facts that leave one case answers with it. Without facts the answer
    stays what the rule found, even where its cases have one answer: a
    caller that reads no cases is told what it was told before. The cases
    are then written only when they are read.

    Args:
        answer: The rule's answer.
        pieces: The parts of its result, as `join` takes them.

    Returns:
        The answer.
    """
    if not isinstance(answer, Unknown):
        return answer
    facts = ACTIVE.get()
    if facts is None:
        return later(answer, pieces)
    cases = join(pieces)
    if cases is None:
        return answer
    decided = cases.under(facts) if isinstance(cases, Cases) else cases
    if not isinstance(decided, Cases):
        return decided
    return holding(answer, decided)


def later(answer: Outcome[T], pieces: Sequence[Later]) -> Outcome[T]:
    """An `Unknown` whose cases `join` writes from the pieces when they are first read.

    Args:
        answer: The rule's answer.
        pieces: The parts of its result, as `join` takes them.

    Returns:
        The answer.
    """
    if not isinstance(answer, Unknown):
        return answer
    return holding(answer, partial(_written, tuple(pieces)))


def holding(answer: Unknown[T], cases: Cases | str | Callable[[], Cases | str | None]) -> Unknown[T]:
    """The answer with these cases, or with the function that writes them when they are first read."""
    # Not `dataclasses.replace`, which costs more than many a rule.
    out: Unknown[T] = Unknown(answer.reason, answer.likely, answer.doubts, answer.partial)
    object.__setattr__(out, "_cases", cases)
    return out


def _written(pieces: Sequence[Later]) -> Cases | str | None:
    # Read later, perhaps inside another rule: the cases are written as
    # the rule would have written them, with no facts set.
    token = ACTIVE.set(None)
    try:
        cases = join(pieces)
    except RanOut as why:
        return str(why)
    finally:
        ACTIVE.reset(token)
    if cases is None or isinstance(cases, Unknown):
        return None
    return cases if isinstance(cases, Cases) else always(cases)


def always(answer: Outcome[Sizes]) -> Cases:
    """The cases of an answer that holds at every assignment: one case, `TRUE`."""
    if isinstance(answer, Known):
        return Cases(tuple(answer.value))
    return Cases((Split((Case(TRUE, answer),)),))

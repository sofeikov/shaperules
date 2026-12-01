"""Putting per-axis answers together into the answer for a whole shape."""
from __future__ import annotations

from collections.abc import Sequence

from .dims import ANY, AnyDim, Dim, Shape, can_be, equal, fmt, unequal
from .outcome import Known, Outcome, Refusal, Refused, Unknown


def assemble(parts: Sequence[Dim | Outcome[Dim] | Outcome[Shape]]) -> Outcome[Shape]:
    """Join sizes and answers, in order, into one answer for the shape.

    A plain size stands for itself. An answer about one size gives one
    axis, an answer about a shape gives its axes. One refusal refuses the
    whole; one doubt makes the whole an `Unknown`, whose likely reading
    joins the likely readings of its parts when each has one.

    Args:
        parts: The sizes and answers, in axis order.

    Returns:
        The answer for the shape.
    """
    dims: list[Dim] = []
    reasons: list[str] = []
    likely_refusal: Refused | None = None
    no_likely = False
    for part in parts:
        if isinstance(part, Refused):
            return part
        if isinstance(part, Unknown):
            reasons.append(part.reason)
            if isinstance(part.likely, Refused):
                likely_refusal = likely_refusal or part.likely
            elif part.likely is None:
                no_likely = True
            else:
                _extend(dims, part.likely.value)
        elif isinstance(part, Known):
            _extend(dims, part.value)
        else:
            dims.append(part)
    if not reasons:
        return Known(tuple(dims))
    reason = "; ".join(dict.fromkeys(reasons))
    if likely_refusal is not None:
        return Unknown(reason, likely_refusal)
    if no_likely:
        return Unknown(reason, None)
    return Unknown(reason, Known(tuple(dims)))


def _extend(dims: list[Dim], value: object) -> None:
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        dims.extend(value)
    else:
        dims.append(value)  # type: ignore[arg-type]


def check_only(answer: Outcome[Dim]) -> Outcome[Shape]:
    """Keep an answer's verdict and drop its size.

    For a check whose size does not appear in the result, such as the
    inner sizes of a matrix product.

    Args:
        answer: The answer about one size.

    Returns:
        The same verdict about the empty shape.
    """
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Known):
        return Known(())
    likely = answer.likely
    if isinstance(likely, Known):
        return Unknown(answer.reason, Known(()))
    return Unknown(answer.reason, likely)


def meet(dims: Sequence[Dim], refusal: Refusal, what: str) -> Outcome[Dim]:
    """The one size several sizes must all equal.

    Args:
        dims: The sizes that must agree, at least one.
        refusal: The refusal to answer with when two of them never agree.
        what: What the sizes are, for the reason of an `Unknown`.

    Returns:
        `Known` when they are provably one size, `Refused` when two of
        them provably differ, else `Unknown`. The likely size is the
        integer among them, else the one formula, else `ANY`; with two
        different formulas there is none.
    """
    distinct = _distinct(dims)
    if len(distinct) == 1:
        return Known(distinct[0])
    for i, a in enumerate(distinct):
        for b in distinct[i + 1:]:
            if unequal(a, b):
                return Refused(refusal)
    return Unknown(f"{what} must be equal: {_listing(distinct)}", _likely_one(distinct))


def stretch(dims: Sequence[Dim], refusal: Refusal, what: str) -> Outcome[Dim]:
    """The size several sizes broadcast to.

    NumPy's rule for one axis: the sizes that are not 1 must all be equal,
    and that size is the result; all 1 gives 1.

    Args:
        dims: The sizes of one axis across the operands, at least one.
        refusal: The refusal to answer with when they never broadcast.
        what: What the sizes are, for the reason of an `Unknown`.

    Returns:
        `Known` when the result is the same for every assignment,
        `Refused` when no assignment broadcasts, else `Unknown`.
    """
    rest = [d for d in dims if not (isinstance(d, int) and d == 1)]
    if not rest:
        return Known(1)
    distinct = _distinct(rest)
    if len(distinct) == 1:
        return Known(distinct[0])
    differ = False
    for i, a in enumerate(distinct):
        for b in distinct[i + 1:]:
            if not unequal(a, b):
                continue
            differ = True
            # Two sizes that are never equal broadcast only when one is 1.
            if not can_be(a, 1) and not can_be(b, 1):
                return Refused(refusal)
    reason = f"{what} must be equal or 1: {_listing(distinct)}"
    if differ:
        return Unknown(reason, Refused(refusal))
    return Unknown(reason, _likely_one(distinct))


def _distinct(dims: Sequence[Dim]) -> list[Dim]:
    out: list[Dim] = []
    for d in dims:
        if not any(equal(d, seen) for seen in out):
            out.append(d)
    return out


def _likely_one(distinct: Sequence[Dim]) -> Known[Dim] | None:
    ints = [d for d in distinct if isinstance(d, int)]
    if ints:
        return Known(ints[0])
    named = [d for d in distinct if not isinstance(d, AnyDim)]
    if len(named) == 1:
        return Known(named[0])
    if not named:
        return Known(ANY)
    return None


def _listing(dims: Sequence[Dim]) -> str:
    return " and ".join(fmt(d) for d in dims)

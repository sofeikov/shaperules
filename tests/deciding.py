"""Deciding sets: finitely many assignments on which agreeing with NumPy is agreeing everywhere.

`check` in `tests/oracle.py` tries the sizes 0 to 3. That is evidence, and
it misses what happens only at larger sizes. For a rule whose NumPy call
compares sizes in a known way, this module computes a finite set of
assignments that decides the question: if a `Known` or `Refused` answer
holds at every one of them, it holds at every assignment. The argument is
written out on *From tested to proven* (`docs/internals/deciding.md`); the
names below follow it.

What is trusted is a `Compares` per call: the comparisons NumPy makes on the
sizes of the operands. Each one is a line beside the rule's test, in
`tests/test_deciding.py`, and is tested there on its own, at large sizes.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import shaperules as sr
from shaperules import ANY, Known, Refused
from shaperules.forms import Floor, PolyForm

from .oracle import at, call, matches, refused_as

Axis = tuple[int, int]
"""An axis of an operand: (operand, axis), both counted from 0."""

LIMIT = 20_000
"""The most assignments a question may need before it is reported as tested and not decided."""


@dataclass(frozen=True)
class Compares:
    """What a NumPy call compares, as the deciding set needs it: the assumption.

    A piece is a set of operand sizes on which every comparison below comes
    out the same. The assumption is that on one piece NumPy either raises
    one class of exception throughout, or returns a shape of one rank whose
    every axis is a fixed polynomial expression (`PolyAxisExpr`) over
    operand sizes (constants, single-axis affine-floor `(a*s + b) // q` with
    `q` that axis's divisor, sums, and products), whose degree in any name
    is bounded by `output_degree` (or the maximum single-axis operand degree
    when `output_degree` is None).

    Attributes:
        below: For an axis, the constants `c` for which NumPy may ask
            `s < c` of its size `s`. Asking `s == c` is asking `s < c` and
            `s < c + 1`. An axis not here is compared with no constant.
        divisor: For an axis, the `q` of the formulas, a slice's step. 1
            where not given.
        equal: Pairs of axes whose sizes NumPy compares with each other.
        output_degree: Optional callback `(sizes, name) -> int` giving an
            upper bound on the degree in `name` of every output axis
            expression (needed when an op multiplies operand sizes, such as
            `outer`, `tile`, `repeat`, or `axis=None` flattening). None
            means every output axis has degree at most the maximum degree of
            the operand sizes (covering single-axis ops and linear sums).
    """

    below: Mapping[Axis, tuple[int, ...]] = field(default_factory=dict)
    divisor: Mapping[Axis, int] = field(default_factory=dict)
    equal: tuple[tuple[Axis, Axis], ...] = ()
    output_degree: Callable[[Mapping[Axis, PolyForm], str], int] | None = None


@dataclass(frozen=True)
class Decided:
    """The deciding set of a question.

    Attributes:
        points: The assignments, each a size for every name of the question.
        grids: The sides of each grid the set is made of: for the question
            and for each equality solved, the values each name takes.
    """

    points: tuple[dict[str, int], ...]
    grids: tuple[dict[str, int], ...]


@dataclass(frozen=True)
class NotDecided:
    """A question outside the argument, or over the cost limit: it stays tested only.

    Attributes:
        kind: Why, in a few words: "a negative term", "an equality not solved",
            "over the limit", "a run", or "no claim".
        reason: Why, with the size or the equality at fault.
    """

    kind: str
    reason: str


# The forms, as the argument reads them.


def as_form(value: object) -> PolyForm:
    """A size as a form; an integer is a constant."""
    if isinstance(value, PolyForm):
        return value
    if isinstance(value, int):
        return sr.forms.const(value)
    raise TypeError(f"not a size: {value!r}")


def period(form: PolyForm) -> int:
    """`Q(f)`: the least common multiple, over the divisions, of the divisor times the period of the dividend."""
    out = 1
    for mono, _ in form.terms:
        for a in mono:
            if isinstance(a, Floor):
                out = math.lcm(out, a.div * period(a.inner))
    return out


def degree(form: PolyForm, name: str) -> int:
    """The degree of a form in one name, a division counted with the degree of its dividend."""
    best = 0
    for mono, _ in form.terms:
        d = 0
        for a in mono:
            d += (a == name) if isinstance(a, str) else degree(a.inner, name)
        best = max(best, d)
    return best


def increasing(form: PolyForm) -> bool:
    """Whether every term but the constant has a positive coefficient, inside divisions too.

    Such a form does not decrease when a name grows, and the threshold
    lemma holds for it. Canonical divisions already have this.
    """
    return all(c > 0 for mono, c in form.terms if mono)


def names_of(form: PolyForm) -> tuple[str, ...]:
    return sr.forms.names(form)


def mentions(mono: sr.forms.Monomial, name: str) -> bool:
    """Whether a product of atoms mentions a name, inside a division too."""
    return any(a == name if isinstance(a, str) else name in names_of(a.inner) for a in mono)


def threshold(form: PolyForm, c: int) -> int:
    """`T`: from this value of any one name on, whether `form < c` no longer changes as that name grows.

    For an increasing form `f` with constant `c0`, each name `x` either
    leaves `f` unchanged on its whole line or makes `f - c0` at least
    `x // Q(f)`. So `x >= Q(f) * (c - c0)` gives `f >= c`.
    """
    return period(form) * max(0, c - sr.forms.constant(form))


def solve(difference: PolyForm) -> tuple[str, PolyForm] | None:
    """A name the equation `difference == 0` gives as a form of the others, and that form.

    The name must appear in the difference only as itself, once, with the
    coefficient 1 or -1: then `difference == 0` is `name == h` exactly.
    `h` must be increasing, so the sizes it is put into stay increasing.
    """
    for name in names_of(difference):
        alone = [c for mono, c in difference.terms if mono == (name,)]
        elsewhere = any(mentions(mono, name) for mono, _ in difference.terms if mono != (name,))
        if len(alone) != 1 or abs(alone[0]) != 1 or elsewhere:
            continue
        rest = sr.forms.sub(difference, sr.forms.scale(sr.forms.atom(name), alone[0]))
        h = sr.forms.neg(rest) if alone[0] == 1 else rest
        if increasing(h):
            return name, h
    return None


def never_equal(difference: PolyForm) -> bool:
    """Whether a difference over names alone is never 0: its constant is not a multiple of its other coefficients."""
    if any(isinstance(a, Floor) for mono, _ in difference.terms for a in mono):
        return False
    step = 0
    for mono, c in difference.terms:
        if mono:
            step = math.gcd(step, c)
    return step != 0 and sr.forms.constant(difference) % step != 0


# The deciding set.


@dataclass(frozen=True)
class _Question:
    names: tuple[str, ...]
    sizes: Mapping[Axis, PolyForm]
    claim: tuple[PolyForm, ...] | None
    domain: tuple[PolyForm, ...]
    bound: Mapping[str, PolyForm]


def deciding_set(
    inputs: Sequence[Sequence[str | int]],
    answer: sr.Outcome[sr.Shape] | None,
    compares: Compares,
    limit: int = LIMIT,
) -> Decided | NotDecided:
    """The assignments that decide a question, or why there are none.

    Args:
        inputs: The shapes drawn, as formulas; a hidden name is a name.
        answer: The rule's `Known` or `Refused`. None asks for a set that
            enters every piece and decides nothing else, as for the report
            of pieces.
        compares: What the NumPy call compares.
        limit: The most assignments allowed.

    Returns:
        `Decided`, or `NotDecided` with the reason.
    """
    sizes = {(i, j): as_form(sr.dim(d)) for i, shape in enumerate(inputs) for j, d in enumerate(shape)}
    claim: tuple[PolyForm, ...] | None
    if isinstance(answer, Known):
        if any(d is not ANY and not isinstance(d, (int, PolyForm)) for d in answer.value):
            return NotDecided("a run", "the answer holds a run")
        claim = tuple(as_form(d) for d in answer.value if d is not ANY)
    elif isinstance(answer, Refused) or answer is None:
        claim = None
    else:
        return NotDecided("no claim", "only Known and Refused claim anything")
    every = sorted({n for form in sizes.values() for n in names_of(form)})
    question = _Question(tuple(every), sizes, claim, tuple(sizes.values()), {})
    points: dict[tuple[tuple[str, int], ...], dict[str, int]] = {}
    grids: list[dict[str, int]] = []
    found = _collect(question, compares, points, grids, limit, set())
    if isinstance(found, NotDecided):
        return found
    return Decided(tuple(points.values()), tuple(grids))


def _collect(
    question: _Question,
    compares: Compares,
    points: dict[tuple[tuple[str, int], ...], dict[str, int]],
    grids: list[dict[str, int]],
    limit: int,
    done: set[object],
) -> NotDecided | None:
    key = (question.names, tuple(sorted(question.bound.items())), tuple(sorted(question.sizes.items())))
    if key in done:
        return None
    done.add(key)
    for form in (*question.sizes.values(), *question.domain):
        if not increasing(form):
            return NotDecided("a negative term", f"the size {sr.forms.format_form(form)} has a negative term")
    solved: list[tuple[str, PolyForm]] = []
    zeros: dict[str, int] = dict.fromkeys(question.names, 0)
    for a, b in compares.equal:
        difference = sr.forms.sub(question.sizes[a], question.sizes[b])
        if sr.forms.as_constant(difference) is not None or never_equal(difference):
            continue
        solution = solve(difference)
        if solution is None:
            text = sr.forms.format_form(difference)
            return NotDecided("an equality not solved", f"the equality {text} == 0 is not solved for a name")
        solved.append(solution)
        for name in names_of(difference):
            zeros[name] += degree(difference, name)
    side: dict[str, int] = {}
    for name in question.names:
        side[name] = _side(question, compares, name, zeros[name])
    count = math.prod(side.values())
    if count + len(points) > limit:
        return NotDecided("over the limit", f"the set needs more than {limit} assignments")
    grids.append(side)
    for values in itertools.product(*(range(side[n]) for n in question.names)):
        here = dict(zip(question.names, values, strict=True))
        if any(sr.forms.evaluate(form, here) < 0 for form in question.domain):
            continue
        full = {**here, **{n: sr.forms.evaluate(f, here) for n, f in question.bound.items()}}
        points[tuple(sorted(full.items()))] = full
    for name, h in solved:
        put = {name: h}
        smaller = _Question(
            tuple(n for n in question.names if n != name),
            {axis: sr.forms.substitute(f, put) for axis, f in question.sizes.items()},
            None if question.claim is None else tuple(sr.forms.substitute(f, put) for f in question.claim),
            (*(sr.forms.substitute(f, put) for f in question.domain), h),
            {**{n: sr.forms.substitute(f, put) for n, f in question.bound.items()}, name: h},
        )
        found = _collect(smaller, compares, points, grids, limit, done)
        if found is not None:
            return found
    return None


def _side(question: _Question, compares: Compares, name: str, zeros: int) -> int:
    """`T + M * (d + 1 + E)` for one name: the values `0` to this, less one, decide along its lines."""
    m = 1
    t = 0
    d = 0
    if question.claim is not None and compares.output_degree is not None:
        d = compares.output_degree(question.sizes, name)
    for axis, form in question.sizes.items():
        if name not in names_of(form):
            continue
        m = math.lcm(m, period(form) * compares.divisor.get(axis, 1))
        for c in compares.below.get(axis, ()):
            t = max(t, threshold(form, c))
        if question.claim is not None:
            d = max(d, degree(form, name))
    for form in question.domain:
        if name in names_of(form):
            t = max(t, threshold(form, 0))
    for form in question.claim or ():
        if name in names_of(form):
            m = math.lcm(m, period(form))
            d = max(d, degree(form, name))
    return t + m * (d + 1 + zeros)


# Holding an answer to NumPy on the set.


def view(shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """An array of a shape that costs nothing to build: every element is one, by zero strides."""
    return np.broadcast_to(np.zeros((), dtype=np.int8), shape)


def check_decided(
    answer: sr.Outcome[sr.Shape],
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    compares: Compares,
    limit: int = LIMIT,
) -> Decided | NotDecided:
    """Hold a `Known` or `Refused` answer against NumPy at every assignment of its deciding set.

    Returns:
        The set checked, or why the question is not decided. An answer
        that is wrong at a point of the set fails an assertion.
    """
    found = deciding_set(inputs, answer, compares, limit)
    if isinstance(found, Decided):
        hold(answer, inputs, numpy_call, found.points)
    return found


def hold(
    answer: sr.Outcome[sr.Shape],
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    points: Sequence[Mapping[str, int]],
) -> None:
    """Hold an answer against NumPy at the given assignments."""
    for sizes in points:
        actual = [at(shape, dict(sizes), limit=10**9) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        real = call(lambda actual=actual: numpy_call(actual))  # type: ignore[misc]
        where = f"at {dict(sizes)}, shapes {actual}: numpy gave {real!r}, rule said {answer}"
        if isinstance(answer, Known):
            assert not isinstance(real, BaseException), where
            assert matches(answer.value, dict(sizes), real), where
        elif isinstance(answer, Refused):
            assert refused_as(real, answer.refusal.raises), where


def hold_cases(
    cases: sr.Cases,
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    points: Sequence[Mapping[str, int]],
) -> None:
    """Hold the cases of an `Unknown` against NumPy at the given assignments.

    The cases are a claim at every assignment, as `Known` is, but their
    conditions are comparisons NumPy does not make, so the set of pieces does
    not decide them. Held at a point in every piece, they are tested past
    the sizes 0 to 3.
    """
    for sizes in points:
        actual = [at(shape, dict(sizes), limit=10**9) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        claimed = cases.at(sizes)
        real = call(lambda actual=actual: numpy_call(actual))  # type: ignore[misc]
        where = f"at {dict(sizes)}, shapes {actual}: numpy gave {real!r}, the cases said {claimed}"
        if isinstance(claimed, Known):
            assert not isinstance(real, BaseException), where
            assert matches(claimed.value, dict(sizes), real), where
        elif isinstance(claimed, sr.Unknown):
            continue
        else:
            assert refused_as(real, claimed.refusal.raises), where


# Pieces, for the report and for testing the assumption.


Piece = tuple[tuple[int, ...], tuple[bool, ...]]
"""How the comparisons come out: per axis, how many of its constants the size reaches; per pair, equal or not."""


def piece(sizes: Mapping[Axis, int], compares: Compares) -> Piece:
    """The piece operand sizes are in."""
    reached = tuple(sum(sizes[axis] >= c for c in compares.below.get(axis, ())) for axis in sorted(sizes))
    equal = tuple(sizes[a] == sizes[b] for a, b in compares.equal)
    return reached, equal


def axis_sizes(shapes: Sequence[tuple[int, ...]]) -> dict[Axis, int]:
    return {(i, j): s for i, shape in enumerate(shapes) for j, s in enumerate(shape)}


def pieces_at(
    inputs: Sequence[Sequence[str | int]], points: Iterator[Mapping[str, int]] | Sequence[Mapping[str, int]],
    compares: Compares, limit: int = 10**9,
) -> set[Piece]:
    """The pieces the given assignments enter, leaving out those where a size is negative or over `limit`."""
    found: set[Piece] = set()
    for sizes in points:
        actual = [at(shape, dict(sizes), limit=limit) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        found.add(piece(axis_sizes(actual), compares))  # type: ignore[arg-type]
    return found

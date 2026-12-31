"""Repairs: the small edits after which a call the rules cannot prove is proven to work.

A `Refused` or an `Unknown` says what does not fit. `repairs` says what
would: it edits the operands of the call in small ways, asks the rule
again, and keeps the edits after which the answer is `Known`.

    >>> import shaperules as sr
    >>> sr.broadcast(("n",), ("n", "k")).reason
    'sizes at axis -1 must be equal or 1: n and k'
    >>> for repair in sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", "k")):
    ...     print(repair)
    operand 0: add an axis of size 1 at -1

Each repair is a proof, as a `Known` is: the edited call succeeds in NumPy,
with the stated shape, for every assignment of the names.
"""
from __future__ import annotations

import functools
import itertools
import operator
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

from . import _rows
from ._context import LIBRARY
from ._gate import MAX_AXES, gated
from ._read import _AxisInt
from .dims import AnyDim, Dim, Run, Shape, ShapeLike, as_shape, equal, names, run_at, run_names
from .elementwise import broadcast, matmul
from .facts import Facts
from .outcome import Known, Outcome
from .reshaping import concatenate, stack
from .rules import AdapterOp, Rule

_RULES: dict[Rule, Callable[..., Any]] = {
    Rule.BROADCAST: broadcast,
    Rule.MATMUL: matmul,
    Rule.CONCATENATE: concatenate,
    Rule.STACK: stack,
}

ADD_AXIS = "add-axis"
SWAP_AXES = "swap-axes"
MOVE_AXIS = "move-axis"
DROP_AXIS = "drop-axis"
EXCHANGE = "exchange"

_MAX_CANDIDATES_EXAMINED = 50_000
"""The most edited calls `repairs` examines before stopping, those that a point of `_rows` breaks among them."""


@dataclass(frozen=True, slots=True)
class Edit:
    """One small change to a call: to one operand, or to the order of the two.

    Axes are counted on the operand the edit applies to, as the NumPy
    function of the edit counts them. An axis is counted from the back,
    -1 being the last, as broadcasting aligns shapes; one that lies before
    the operand's run of axes is counted from the front, since only the
    front settles it.

    Attributes:
        kind: Which edit, one of:

            - `"add-axis"`: add an axis of size 1. `axes` is its place in
              the edited operand, as `numpy.expand_dims(x, axis)` takes it:
              -1 is `x[..., None]`.
            - `"swap-axes"`: `numpy.swapaxes(x, *axes)`.
            - `"move-axis"`: `numpy.moveaxis(x, *axes)`. The source is
              counted on the operand as written, the destination on the
              edited one.
            - `"drop-axis"`: drop an axis of size 1, `numpy.squeeze(x, axis)`.
            - `"exchange"`: the two operands change places, `matmul(b, a)`.
              Only `matmul` is asked about it: the other rules give one
              shape for every order of their operands.
        operand: The index of the operand edited, among the operands as
            written. None for `"exchange"`, which is an edit to the call.
        axes: The axes of the edit, as above. Empty for `"exchange"`.
    """

    kind: str
    operand: int | None
    axes: tuple[int, ...] = ()

    def __str__(self) -> str:
        where = f"operand {self.operand}: "
        if self.kind == ADD_AXIS:
            return f"{where}add an axis of size 1 at {self.axes[0]}"
        if self.kind == SWAP_AXES:
            return f"{where}swap axes {self.axes[0]} and {self.axes[1]}"
        if self.kind == MOVE_AXIS:
            return f"{where}move axis {self.axes[0]} to {self.axes[1]}"
        if self.kind == DROP_AXIS:
            return f"{where}drop axis {self.axes[0]}, of size 1"
        return "exchange the two operands"


@dataclass(frozen=True, slots=True)
class Repair:
    """Edits of a call after which the rule answers `Known`, and that answer.

    Attributes:
        edits: The edits, at most one to each operand and at most two in
            all. The edits to operands come first, each made to the
            operand as written; an `"exchange"` comes last. Empty when the
            call as written is proven.
        operands: The operands after the edits, in the order the call takes
            them.
        result: The shape of the edited call, proven for every assignment
            of the names.
    """

    edits: tuple[Edit, ...]
    operands: tuple[Shape, ...]
    result: Shape

    def __str__(self) -> str:
        return "; ".join(str(edit) for edit in self.edits) or "no edit"


@gated
def repairs(
    rule: Rule | AdapterOp | str | Callable[..., Outcome[Shape]],
    operands: Sequence[ShapeLike | str],
    expect: ShapeLike | str | None = None,
    *,
    axis: _AxisInt | None = 0,
    facts: Facts | None = None,
) -> tuple[Repair, ...]:
    """The small edits of a call's operands after which the rule answers `Known`.

    Each operand is given at most one of these edits, and a repair holds
    at most two: add an axis of size 1 anywhere, swap two axes, move an
    axis, drop an axis of size 1, and for `matmul` exchange the two
    operands. An edit never changes the number of elements other than by
    an axis of size 1, so it never makes a wrong program run by dropping
    or inventing data. On a run of axes only the axes settled for every
    length of the run are edited.

    Every repair returned is a proof: the edited call succeeds in NumPy
    with `result` for every assignment of the names the facts allow. A
    repair none of whose edits is needed for its result is left out: when
    fewer of its edits give the same `result`, only those are returned.
    Shapes are compared under `facts`: `(n,)` is `(m,)` where `n == m`.

    Several repairs can be valid and mean different things: `a[..., None]`
    and `b.swapaxes(-1, -2)` both make `(n,)` and `(n, k)` broadcast, to
    different shapes. A client that knows the shape it wants, such as a
    declared return, passes it as `expect`.

    The repairs are ordered by the number of edits, then those whose
    result keeps every name of the operands first, then those whose result
    has no more axes of size 1 than an operand had. Past that the order
    is the order of the search, which is not a fact about the call.

    The search asks the rule only about the edited calls that work at a
    few sizes the facts allow, a few dozen questions for operands of up to
    four axes. It looks at 50,000 edited calls at most, those with the
    fewest edits first. It runs only when asked.

    Args:
        rule: The rule of the call: `broadcast`, `matmul`, `concatenate`
            or `stack`, as the function, the module's or a library's
            (`sr.library("torch").matmul`), or as its name.
        operands: The shapes of the operands, as the rule takes them.
        expect: The shape the call should have. Only the repairs whose
            result is that shape are returned. An `ANY` in it is any size,
            and `ANY_RUN` any run. None returns every repair.
        axis: The `axis` of `concatenate` and `stack`, which stays as
            written. The other two rules take none. `stack` takes None only
            under MLX, which reads it as 0.
        facts: Facts about the names, which the proofs use.

    Returns:
        The repairs, fewest edits first. The call as written, when it is
        proven (and has the shape expected), is the first, with no edits.
        Empty when no repair is found.

    Raises:
        ValueError: For a rule other than the four, two operands not given
            to `matmul`, an `axis` given to a rule that takes none, or None
            given to `stack` under a library that does not take it.

    Example:
        >>> import shaperules as sr
        >>> found = sr.repairs(sr.matmul, [("n", "k"), ("n", "k")], expect=("n", "n"))
        >>> print(found[0])
        operand 1: swap axes -2 and -1
        >>> sr.fmt_shape(found[0].result)
        '(n, n)'
        >>> print(sr.repairs("matmul", [("n", "k"), ("m", "n")], expect=("m", "k"))[0])
        exchange the two operands
    """
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    name = _rule_name(rule)
    original = tuple(as_shape(s) for s in operands)
    if name is Rule.MATMUL and len(original) != 2:
        raise ValueError(f"matmul takes two operands, not {len(original)}")
    if name in (Rule.BROADCAST, Rule.MATMUL) and axis != 0:
        raise ValueError(f"{name} takes no axis")
    if name is Rule.STACK and axis is None:
        if not LIBRARY.get().joins.stack_none_is_zero:
            raise ValueError("stack takes an integer axis, not None")
        axis = 0
    same = _one_spelling(facts)
    wanted = None if expect is None else same(as_shape(expect))

    @functools.cache
    def ask(shapes: tuple[Shape, ...]) -> Shape | None:
        if name is Rule.BROADCAST:
            answer = broadcast(*shapes, facts=facts)
        elif name is Rule.MATMUL:
            answer = matmul(shapes[0], shapes[1], facts=facts)
        elif name is Rule.CONCATENATE:
            answer = concatenate(shapes, axis, facts=facts)
        else:
            assert axis is not None
            answer = stack(shapes, axis, facts=facts)
        return answer.value if isinstance(answer, Known) else None

    try:
        at: int | None = None if axis is None else operator.index(axis)
    except TypeError:
        # The rule refuses such an axis or raises, and no edit of an operand mends it.
        ask(original)
        return ()
    if name is Rule.CONCATENATE and axis is None:
        # Every edit preserves element counts under `facts`, so if flattening already succeeds, no edit is new.
        direct = ask(original)
        if direct is not None:
            gives = same(direct)
            if wanted is None or _matches(gives, wanted, facts, open_run=False):
                return (Repair((), original, direct),)
            return ()

    points = _rows.Points(original, facts)

    def column_known(stretches: bool, column: tuple[Dim, ...]) -> bool:
        each = [(size,) for size in column]
        return isinstance(broadcast(*each, facts=facts) if stretches else stack(each, facts=facts), Known)

    proven_column = _rows.proven_columns(column_known)
    seen: set[tuple[Shape, ...]] = set()
    given: dict[tuple[Shape, ...], Shape] = {}
    proven: dict[frozenset[Edit], Shape] = {}
    found: list[Repair] = []
    for edits, shapes in _candidates(name, original, at, points, facts):
        equals = shapes
        if not points.apart:
            # The few sizes that no point tells apart meet in few ways, and many calls hold each of these.
            if not all(itertools.starmap(proven_column, _rows.columns(name, shapes, at))):
                continue
            # Calls that the facts make equal give one shape: the rule is asked again only for how this one writes it.
            equals = tuple(map(same, shapes))
        first = shapes not in seen
        seen.add(shapes)
        if equals not in given:
            result = ask(shapes)
            if result is None:
                continue
            given[equals] = same(result)
        gives = proven[frozenset(edits)] = given[equals]
        if not first or (wanted is not None and not _matches(gives, wanted, facts, open_run=False)):
            continue
        # An edit that is not needed: fewer of these edits give the same result.
        fewer = (frozenset(part) for n in range(len(edits)) for part in itertools.combinations(edits, n))
        if any(proven.get(part) == gives for part in fewer):
            continue
        result = ask(shapes)
        if result is not None:
            found.append(Repair(edits, shapes, result))
    # Operands the facts make equal are given once, by the first of the repairs that leave them so.
    once: dict[tuple[Shape, ...], Repair] = {}
    for repair in sorted(found, key=lambda r: _order(r, original)):
        once.setdefault(tuple(map(same, repair.operands)), repair)
    return tuple(once.values())


def _rule_name(rule: Rule | AdapterOp | str | Callable[..., Outcome[Shape]]) -> Rule:
    if isinstance(rule, (Rule, AdapterOp)) or isinstance(rule, str):
        try:
            normalized = Rule(rule)
        except ValueError:
            pass
        else:
            if normalized in _RULES:
                return normalized
    else:
        # A library's rule, `sr.library("torch").matmul`, wraps the module's: the repairs ask the library set.
        functions = {id(function): name for name, function in _RULES.items()}
        found: Any = rule
        while id(found) not in functions and hasattr(found, "__wrapped__"):
            found = found.__wrapped__
        if id(found) in functions:
            return functions[id(found)]
    raise ValueError(f"repairs answers for broadcast, matmul, concatenate and stack, not {rule!r}")


_Call = tuple[tuple[Edit, ...], tuple[Shape, ...]]
"""Edits, and the operands they give."""


def _candidates(
    rule: Rule, original: tuple[Shape, ...], axis: int | None, points: _rows.Points, facts: Facts | None
) -> Iterator[_Call]:
    """The calls with at most two edits, at most one to each operand, that no point breaks, fewest edits first.

    They are among the first `_MAX_CANDIDATES_EXAMINED` of the calls that `_rows.Calls` counts. So the calls that a
    point breaks count too: the more of them, the less there is left to ask the rule.
    """
    listed = {s: _edits(s, facts) for s in dict.fromkeys(original)}
    given = {s: [shape for _, _, shape in edits] for s, edits in listed.items()}

    def seated(exchanged: bool = False) -> _rows.Calls:
        return _rows.Calls(rule, axis, points, original, [given[s] for s in original], exchanged=exchanged)

    def edited(*places: _rows.Edited, exchanged: bool = False) -> _Call:
        shapes, edits = list(original), []
        for operand, place in places:
            kind, axes, shapes[operand] = listed[original[operand]][place]
            edits.append(Edit(kind, operand, axes))
        return ((*edits, Edit(EXCHANGE, None)), (shapes[1], shapes[0])) if exchanged else (tuple(edits), tuple(shapes))

    calls = seated()
    left = _MAX_CANDIDATES_EXAMINED
    if calls.none():
        yield edited()
        left -= 1
    for one in calls.one(left):
        yield edited(one)
    left -= calls.singles
    exchanged = seated(exchanged=True) if rule is Rule.MATMUL else None
    if exchanged is not None and exchanged.none():
        yield edited(exchanged=True)
        left -= 1
    for two in calls.two(max(left, 0)):
        yield edited(*two)
    left -= calls.pairs
    for one in exchanged.one(max(left, 0)) if exchanged is not None else ():
        yield edited(one, exchanged=True)


def _edits(shape: Shape, facts: Facts | None) -> list[tuple[str, tuple[int, ...], Shape]]:
    """The edits that change an operand, each a kind, its axes and the shape it gives, one edit per shape.

    An operand of as many axes as a rule takes gets no other one: no rule could be asked about it.
    """
    at = run_at(shape)
    sizes = [i for i in range(len(shape)) if i != at]
    out: list[tuple[str, tuple[int, ...], Shape]] = []
    for j in range(len(shape), -1, -1) if len(sizes) < MAX_AXES else ():
        edited = (*shape[:j], 1, *shape[j:])
        out.append((ADD_AXIS, (_axis(edited, j),), edited))
    for second in reversed(sizes):
        for first in reversed([i for i in sizes if i < second]):
            swapped = list(shape)
            swapped[first], swapped[second] = swapped[second], swapped[first]
            out.append((SWAP_AXES, (_axis(shape, first), _axis(shape, second)), tuple(swapped)))
    for source in reversed(sizes):
        rest = (*shape[:source], *shape[source + 1:])
        for j in range(len(rest), -1, -1):
            moved = (*rest[:j], shape[source], *rest[j:])
            out.append((MOVE_AXIS, (_axis(shape, source), _axis(moved, j)), moved))
    for i in reversed(sizes):
        size = shape[i]
        assert not isinstance(size, Run)
        if equal(size, 1, facts):
            out.append((DROP_AXIS, (_axis(shape, i),), (*shape[:i], *shape[i + 1:])))
    kept: list[tuple[str, tuple[int, ...], Shape]] = []
    shapes = {shape}
    for kind, axes, edited in out:
        if edited not in shapes:
            shapes.add(edited)
            kept.append((kind, axes, edited))
    return kept


def _axis(shape: Shape, index: int) -> int:
    """How an edit names the axis at an index: from the back, or from the front before a run."""
    at = run_at(shape)
    return index if at is not None and index < at else index - len(shape)


def _one_spelling(facts: Facts | None) -> Callable[[Shape], Shape]:
    """A function that writes two shapes alike where they are proven equal: each size as the first one equal to it.

    A run and an `ANY` stay as they are.
    """
    spelled: dict[Dim, Dim] = {}

    def first(size: Dim | Run) -> Dim | Run:
        if isinstance(size, Run):
            return size
        if size not in spelled:
            spelled[size] = next((one for one in dict.fromkeys(spelled.values()) if equal(size, one, facts)), size)
        return spelled[size]

    return lambda shape: tuple(map(first, shape))


def _open_run(wanted: Shape) -> int | None:
    """Where `wanted` holds a run of any length: one with a name is an axis like the others."""
    at = run_at(wanted)
    return at if at is not None and cast(Run, wanted[at]).name is None else None


def _fits(
    result: Shape, wanted: Shape, alike: Callable[[Dim, Dim], bool], *, open_run: bool = True
) -> bool:
    """Compare two shapes axis by axis.

    With `open_run=True`, an unnamed run in `wanted` takes any stretch of
    `result`, an empty one too. With `open_run=False`, it matches any single
    `Run` axis.
    """
    if open_run:
        at = _open_run(wanted)
        if at is not None:
            before, after = wanted[:at], wanted[at + 1:]
            rest = len(result) - len(after)
            return (
                at <= rest
                and _fits(result[:at], before, alike, open_run=True)
                and _fits(result[rest:], after, alike, open_run=True)
            )
    if len(result) != len(wanted):
        return False
    for got, want in zip(result, wanted, strict=True):
        if isinstance(want, Run):
            if not isinstance(got, Run) or (want.name is not None and got != want):
                return False
        elif isinstance(got, Run) or (
            not isinstance(want, AnyDim) and (isinstance(got, AnyDim) or not alike(got, want))
        ):
            return False
    return True


def _matches(
    result: Shape, wanted: Shape, facts: Facts | None = None, *, open_run: bool = True
) -> bool:
    """Return True when `result` is proven to match `wanted`, allowing `ANY` and `ANY_RUN`."""
    return _fits(result, wanted, lambda got, want: equal(got, want, facts), open_run=open_run)


def _order(repair: Repair, original: tuple[Shape, ...]) -> tuple[int, bool, bool]:
    """Fewer edits; then a result that keeps every name; then one with no new axis of size 1."""
    every = {n for s in original for n in (*names(s), *run_names(s))}
    kept = every <= {*names(repair.result), *run_names(repair.result)}
    ones = max((_ones(s) for s in original), default=0)
    return len(repair.edits), not kept, _ones(repair.result) > ones


def _ones(shape: Shape) -> int:
    """Count literal size-1 axes in `shape`."""
    return sum(1 for d in shape if isinstance(d, int) and d == 1)


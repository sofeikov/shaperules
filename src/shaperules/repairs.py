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

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from . import forms
from ._gate import gated
from ._read import _AxisInt
from .dims import AnyDim, Dim, Run, Shape, ShapeLike, as_shape, equal, names, run_at, run_names
from .elementwise import broadcast, matmul
from .facts import Facts
from .outcome import Known, Outcome
from .reshaping import concatenate, stack

_RULES: dict[str, Callable[..., Any]] = {
    "broadcast": broadcast,
    "matmul": matmul,
    "concatenate": concatenate,
    "stack": stack,
}

ADD_AXIS = "add-axis"
SWAP_AXES = "swap-axes"
MOVE_AXIS = "move-axis"
DROP_AXIS = "drop-axis"
EXCHANGE = "exchange"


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
    rule: str | Callable[..., Outcome[Shape]],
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

    The search asks the rule a few dozen questions for two operands of up
    to three axes, and some hundreds for two of four axes or for three
    operands. It runs only when asked.

    Args:
        rule: The rule of the call: `broadcast`, `matmul`, `concatenate`
            or `stack`, as the function, the module's or a library's
            (`sr.library("torch").matmul`), or as its name.
        operands: The shapes of the operands, as the rule takes them.
        expect: The shape the call should have. Only the repairs whose
            result is that shape are returned. An `ANY` in it is any size,
            and `ANY_RUN` any run. None returns every repair.
        axis: The `axis` of `concatenate` and `stack`, which stays as
            written. The other two rules take none.
        facts: Facts about the names, which the proofs use.

    Returns:
        The repairs, fewest edits first. The call as written, when it is
        proven (and has the shape expected), is the first, with no edits.
        Empty when no repair is found.

    Raises:
        ValueError: For a rule other than the four, two operands not given
            to `matmul`, or an `axis` given to a rule that takes none.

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
    if name == "matmul" and len(original) != 2:
        raise ValueError(f"matmul takes two operands, not {len(original)}")
    if name in ("broadcast", "matmul") and axis != 0:
        raise ValueError(f"{name} takes no axis")
    if name == "stack" and axis is None:
        raise ValueError("stack takes an integer axis, not None")
    same = _one_spelling(facts)
    wanted = None if expect is None else same(as_shape(expect))

    bound = _bound_names(facts)

    def ask(shapes: tuple[Shape, ...]) -> Shape | None:
        if _never_known(name, shapes, bound):
            return None
        if name == "broadcast":
            answer = broadcast(*shapes, facts=facts)
        elif name == "matmul":
            answer = matmul(shapes[0], shapes[1], facts=facts)
        elif name == "concatenate":
            answer = concatenate(shapes, axis, facts=facts)
        else:
            assert axis is not None
            answer = stack(shapes, axis, facts=facts)
        return answer.value if isinstance(answer, Known) else None

    options = [_edits(i, s, facts) for i, s in enumerate(original)]
    asked: dict[tuple[Shape, ...], Shape | None] = {}
    proven: dict[frozenset[Edit], Shape] = {}
    found: list[Repair] = []
    for edits, shapes in _candidates(original, options, exchange=name == "matmul"):
        first = shapes not in asked
        if first:
            asked[shapes] = ask(shapes)
        result = asked[shapes]
        if result is None:
            continue
        gives = proven[frozenset(edits)] = same(result)
        if not first or (wanted is not None and not _matches(gives, wanted, facts, open_run=False)):
            continue
        # An edit that is not needed: fewer of these edits give the same result.
        fewer = (frozenset(part) for n in range(len(edits)) for part in itertools.combinations(edits, n))
        if any(proven.get(part) == gives for part in fewer):
            continue
        found.append(Repair(edits, shapes, result))
    # Operands the facts make equal are given once, by the first of the repairs that leave them so.
    once: dict[tuple[Shape, ...], Repair] = {}
    for repair in sorted(found, key=lambda r: _order(r, original)):
        once.setdefault(tuple(map(same, repair.operands)), repair)
    return tuple(once.values())


def _bound_names(facts: Facts | None) -> frozenset[str]:
    """The names the facts say something about: those `_never_known` cannot read as any size."""
    if facts is None:
        return frozenset()
    found: set[str] = set()
    for who, _, bound in facts._stated:
        found.add(who)
        found.update(forms.names(bound))
    return frozenset(found)


def _never_known(rule: str, shapes: tuple[Shape, ...], bound: frozenset[str]) -> bool:
    """Whether the rule surely does not answer `Known` for these operands: a check far cheaper than the rule.

    Most of the calls a search tries put two sizes at one place that need
    not fit: two integers that differ, or an integer and a name, or two
    names, each of which can be any size. The rule cannot prove such a
    call, and is not asked. A name the facts mention may be bound to
    another, so it is left to the rule, as is every formula and `ANY`.
    False when the check cannot tell.
    """
    if rule not in ("broadcast", "matmul") or any(run_at(s) is not None for s in shapes):
        return False

    def free(size: object) -> bool:
        if type(size) is int:
            return True
        name = forms.as_name(size)
        return name is not None and name not in bound

    def clash(column: Sequence[object], one_fits: bool) -> bool:
        # Two different sizes, each of which can be any size: some assignment does not fit.
        seen = [d for d in dict.fromkeys(column) if free(d) and not (one_fits and d == 1)]
        return len(seen) > 1

    def stretched(operands: Sequence[Shape]) -> bool:
        rank = max((len(s) for s in operands), default=0)
        return any(
            clash([s[len(s) - back] for s in operands if len(s) >= back], one_fits=True) for back in range(1, rank + 1)
        )

    if rule == "broadcast":
        return stretched(shapes)
    left, right = shapes
    if not left or not right:
        return False
    rows = (1, *left) if len(left) == 1 else left
    columns = (*right, 1) if len(right) == 1 else right
    return clash([rows[-1], columns[-2]], one_fits=False) or stretched([rows[:-2], columns[:-2]])


def _rule_name(rule: str | Callable[..., Outcome[Shape]]) -> str:
    if isinstance(rule, str):
        if rule in _RULES:
            return rule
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


def _candidates(original: tuple[Shape, ...], options: list[list[tuple[Edit, Shape]]], exchange: bool) -> list[_Call]:
    """Every call with at most two edits, at most one to each operand, fewest edits first."""
    swap = Edit(EXCHANGE, None)

    def edited(changes: Sequence[tuple[int, Edit, Shape]], exchanged: bool = False) -> _Call:
        shapes = list(original)
        for i, _, s in changes:
            shapes[i] = s
        edits = tuple(edit for _, edit, _ in changes)
        if exchanged:
            return (*edits, swap), (shapes[1], shapes[0])
        return edits, tuple(shapes)

    out = [edited([])]
    singles = [(i, edit, s) for i, listing in enumerate(options) for edit, s in listing]
    out.extend(edited([one]) for one in singles)
    if exchange:
        out.append(edited([], exchanged=True))
    for first in range(len(singles)):
        for second in range(first + 1, len(singles)):
            if singles[first][0] != singles[second][0]:
                out.append(edited([singles[first], singles[second]]))
    if exchange:
        out.extend(edited([one], exchanged=True) for one in singles)
    return out


def _edits(operand: int, shape: Shape, facts: Facts | None) -> list[tuple[Edit, Shape]]:
    """The edits of one operand that change it, each with the shape it gives, one edit per shape."""
    at = run_at(shape)
    sizes = [i for i in range(len(shape)) if i != at]
    out: list[tuple[Edit, Shape]] = []
    for j in range(len(shape), -1, -1):
        edited = (*shape[:j], 1, *shape[j:])
        out.append((Edit(ADD_AXIS, operand, (_axis(edited, j),)), edited))
    for second in reversed(sizes):
        for first in reversed([i for i in sizes if i < second]):
            swapped = list(shape)
            swapped[first], swapped[second] = swapped[second], swapped[first]
            out.append((Edit(SWAP_AXES, operand, (_axis(shape, first), _axis(shape, second))), tuple(swapped)))
    for source in reversed(sizes):
        rest = (*shape[:source], *shape[source + 1:])
        for j in range(len(rest), -1, -1):
            moved = (*rest[:j], shape[source], *rest[j:])
            out.append((Edit(MOVE_AXIS, operand, (_axis(shape, source), _axis(moved, j))), moved))
    for i in reversed(sizes):
        size = shape[i]
        assert not isinstance(size, Run)
        if equal(size, 1, facts):
            out.append((Edit(DROP_AXIS, operand, (_axis(shape, i),)), (*shape[:i], *shape[i + 1:])))
    kept: list[tuple[Edit, Shape]] = []
    shapes = {shape}
    for edit, edited_shape in out:
        if edited_shape not in shapes:
            shapes.add(edited_shape)
            kept.append((edit, edited_shape))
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


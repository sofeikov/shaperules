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
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

from . import forms
from ._context import LIBRARY
from ._gate import MAX_AXES, gated
from ._libraries.records import EmptyOperand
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
"""The most edited candidate calls `repairs` examines before stopping."""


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

    bound = _bound_names(facts)

    def ask(shapes: tuple[Shape, ...]) -> Shape | None:
        if _never_known(name, shapes, bound, axis):
            return None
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

    if name is Rule.CONCATENATE and axis is None:
        # Every edit preserves element counts under `facts`, so if flattening already succeeds, no edit is new.
        direct = ask(original)
        if direct is not None:
            gives = same(direct)
            if wanted is None or _matches(gives, wanted, facts, open_run=False):
                return (Repair((), original, direct),)
            return ()

    options = [_edits(i, s, facts) for i, s in enumerate(original)]
    plans = _plans(name, original, bound, axis)
    asked: dict[tuple[Shape, ...], Shape | None] = {}
    proven: dict[frozenset[Edit], Shape] = {}
    found: list[Repair] = []
    for edits, shapes in itertools.islice(
        _candidates(original, options, exchange=name is Rule.MATMUL, plans=plans), _MAX_CANDIDATES_EXAMINED
    ):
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
    """The names the facts may upper-bound or equate: those `_never_known` cannot read as unbounded."""
    if facts is None:
        return frozenset()
    found: set[str] = set()
    for who, relation, bound in facts._stated:
        # Lower bounds (`>=`), exclusions (`!=`), divisibility (`%`) and run ranks leave a name
        # infinitely many distinct values above 1 and every other size, so it still clashes freely.
        if relation in ("<=", "=="):
            found.add(who)
            found.update(forms.names(bound))
    return frozenset(found)


def _is_free(size: object, bound: frozenset[str]) -> bool:
    """Whether `size` is a literal int or a name that `facts` leave unbounded above and unrelated by equality."""
    if type(size) is int:
        return True
    name = forms.as_name(size)
    return name is not None and name not in bound


def _maybe_dropped_1d(shape: Shape, bound: frozenset[str]) -> bool:
    """Whether a library that drops `(0,)` operands might drop `shape` unconditionally."""
    return len(shape) == 1 and ((type(shape[0]) is int and shape[0] == 0) or not _is_free(shape[0], bound))


def _never_known(
    rule: Rule, shapes: tuple[Shape, ...], bound: frozenset[str], axis: _AxisInt | None = 0
) -> bool:
    """Whether the rule surely does not answer `Known` for these operands: a check far cheaper than the rule.

    Most of the calls a search tries put two sizes at one place that need
    not fit: two integers that differ, or an integer and a name, or two
    names, each of which can be any size. The rule cannot prove such a
    call, and is not asked. A name the facts upper-bound or equate may be
    bound to another or to 1, so it is left to the rule, as is every
    formula and `ANY`. False when the check cannot tell.
    """
    if not shapes or any(run_at(s) is not None for s in shapes):
        return False

    def clash(column: Sequence[object], one_fits: bool) -> bool:
        # Two different sizes, each of which can be any size: some assignment does not fit.
        seen = [d for d in dict.fromkeys(column) if _is_free(d, bound) and not (one_fits and d == 1)]
        return len(seen) > 1

    def stretched(operands: Sequence[Shape]) -> bool:
        rank = max((len(s) for s in operands), default=0)
        return any(
            clash([s[len(s) - back] for s in operands if len(s) >= back], one_fits=True) for back in range(1, rank + 1)
        )

    if rule is Rule.BROADCAST:
        return stretched(shapes)
    if rule is Rule.MATMUL:
        left, right = shapes
        if not left or not right:
            return False
        rows = (1, *left) if len(left) == 1 else left
        columns = (*right, 1) if len(right) == 1 else right
        return clash([rows[-1], columns[-2]], one_fits=False) or stretched([rows[:-2], columns[:-2]])
    if type(axis) is not int:
        return False
    if rule is Rule.STACK:
        rank = len(shapes[0])
        if any(len(s) != rank for s in shapes) or not -rank - 1 <= axis <= rank:
            return True
        return any(clash([s[i] for s in shapes], one_fits=False) for i in range(rank))
    active: Sequence[Shape] = shapes
    if LIBRARY.get().joins.empty_1d_operand is EmptyOperand.DROPPED:
        active = [s for s in shapes if not _maybe_dropped_1d(s, bound)]
        if not active:
            return False
    rank = len(active[0])
    if rank == 0 or any(len(s) != rank for s in active) or not -rank <= axis < rank:
        return True
    fixed = axis if axis >= 0 else axis + rank
    return any(clash([s[i] for s in active], one_fits=False) for i in range(rank) if i != fixed)


_Plan = tuple[frozenset[int], Callable[[Shape], bool]]
"""Operands that must be edited, and a filter each edited shape must satisfy, for one viable target layout."""


def _plans(
    rule: Rule, original: tuple[Shape, ...], bound: frozenset[str], axis: _AxisInt | None
) -> list[_Plan] | None:
    """Viable `(must_edit, fits)` plans for at most two edits, or None when no pruning applies.

    With 3 or more operands and at most 2 edited, any free size appearing at an
    axis in 3 or more operands remains on at least one untouched operand, so no
    edit can clash with it and every original operand that clashes must be
    edited. Returns an empty list when no 2-edit combination can survive.
    """
    if rule is Rule.MATMUL or len(original) < 3 or any(run_at(s) is not None for s in original):
        return None
    if rule is Rule.BROADCAST:
        max_rank = max((len(s) for s in original), default=0)
        forced_back: dict[int, object] = {}
        for back in range(1, max_rank + 1):
            counts = Counter(
                d for s in original if len(s) >= back and _is_free(d := s[-back], bound) and d != 1
            )
            if not counts:
                continue
            top_val, top_count = counts.most_common(1)[0]
            if sum(counts.values()) - top_count > 2:
                return []
            if top_count >= 3:
                forced_back[back] = top_val
        must_edit = frozenset(
            i
            for i, s in enumerate(original)
            if any(
                len(s) >= back and _is_free(s[-back], bound) and s[-back] != 1 and s[-back] != val
                for back, val in forced_back.items()
            )
        )
        if len(must_edit) > 2:
            return []
        if not forced_back:
            return None
        forced_items = tuple(forced_back.items())

        def fits_bcast(shape: Shape, items: tuple[tuple[int, object], ...] = forced_items) -> bool:
            return all(
                len(shape) < back or not (_is_free(shape[-back], bound) and shape[-back] != 1 and shape[-back] != val)
                for back, val in items
            )

        return [(must_edit, fits_bcast)]

    if type(axis) is not int:
        return None
    dropping = rule is Rule.CONCATENATE and LIBRARY.get().joins.empty_1d_operand is EmptyOperand.DROPPED
    kept = [i for i, s in enumerate(original) if not (dropping and _maybe_dropped_1d(s, bound))]
    if len(kept) < 3:
        return None
    rank_counts = Counter(len(original[i]) for i in kept)
    plans: list[_Plan] = []
    for rank, r_count in rank_counts.items():
        if len(kept) - r_count > 2:
            continue
        if rule is Rule.STACK:
            if not -rank - 1 <= axis <= rank:
                continue
            skip_axis = -1
        else:
            if rank == 0 or not -rank <= axis < rank:
                continue
            skip_axis = axis if axis >= 0 else axis + rank
        wrong_rank = [i for i in kept if len(original[i]) != rank]
        same_rank = [i for i in kept if len(original[i]) == rank]
        forced: dict[int, object] = {}
        impossible = False
        for a in range(rank):
            if a == skip_axis:
                continue
            counts = Counter(d for i in same_rank if _is_free(d := original[i][a], bound))
            if not counts:
                continue
            top_val, top_count = counts.most_common(1)[0]
            if len(wrong_rank) + sum(counts.values()) - top_count > 2:
                impossible = True
                break
            if top_count >= 3:
                forced[a] = top_val
        if impossible:
            continue
        forced_axes = tuple(forced.items())
        must_set = set(wrong_rank)
        for i in same_rank:
            s = original[i]
            if any(_is_free(s[a], bound) and s[a] != val for a, val in forced_axes):
                must_set.add(i)
        if len(must_set) > 2:
            continue

        def fits_join(
            shape: Shape,
            target_rank: int = rank,
            items: tuple[tuple[int, object], ...] = forced_axes,
            allow_drop: bool = dropping,
        ) -> bool:
            if allow_drop and _maybe_dropped_1d(shape, bound):
                return True
            return len(shape) == target_rank and all(
                not (_is_free(shape[a], bound) and shape[a] != val) for a, val in items
            )

        plans.append((frozenset(must_set), fits_join))
    return plans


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
    original: tuple[Shape, ...],
    options: list[list[tuple[Edit, Shape]]],
    exchange: bool,
    plans: list[_Plan] | None = None,
) -> Iterator[_Call]:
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

    if plans is None:
        yield edited([])
        singles = [(i, edit, s) for i, listing in enumerate(options) for edit, s in listing]
        for one in singles:
            yield edited([one])
        if exchange:
            yield edited([], exchanged=True)
        for first in range(len(singles)):
            for second in range(first + 1, len(singles)):
                if singles[first][0] != singles[second][0]:
                    yield edited([singles[first], singles[second]])
        if exchange:
            for one in singles:
                yield edited([one], exchanged=True)
        return

    if not plans:
        return
    if any(not must for must, _ in plans):
        yield edited([])
    viable = [
        (i, edit, s, ok)
        for i, listing in enumerate(options)
        for edit, s in listing
        if (ok := frozenset(p for p, (_, fits) in enumerate(plans) if fits(s)))
    ]
    for i, edit, s, ok in viable:
        if any(plans[p][0] <= {i} for p in ok):
            yield edited([(i, edit, s)])
    if len(plans) == 1 and plans[0][0]:
        must = plans[0][0]
        if len(must) == 2:
            m1, m2 = sorted(must)
            for i1, e1, s1, _ in viable:
                if i1 == m1:
                    for i2, e2, s2, _ in viable:
                        if i2 == m2:
                            yield edited([(i1, e1, s1), (i2, e2, s2)])
        else:
            (m,) = must
            at_m = [(i, edit, s) for i, edit, s, _ in viable if i == m]
            for i, e, s, _ in viable:
                if i < m:
                    for two in at_m:
                        yield edited([(i, e, s), two])
            for one in at_m:
                for i, e, s, _ in viable:
                    if i > m:
                        yield edited([one, (i, e, s)])
        return
    for first in range(len(viable)):
        i1, e1, s1, ok1 = viable[first]
        for second in range(first + 1, len(viable)):
            i2, e2, s2, ok2 = viable[second]
            if i1 != i2 and any(plans[p][0] <= {i1, i2} for p in ok1 & ok2):
                yield edited([(i1, e1, s1), (i2, e2, s2)])


def _edits(operand: int, shape: Shape, facts: Facts | None) -> list[tuple[Edit, Shape]]:
    """The edits of one operand that change it, each with the shape it gives, one edit per shape.

    An operand of as many axes as a rule takes gets no other one: no rule could be asked about it.
    """
    at = run_at(shape)
    sizes = [i for i in range(len(shape)) if i != at]
    out: list[tuple[Edit, Shape]] = []
    for j in range(len(shape), -1, -1) if len(sizes) < MAX_AXES else ():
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


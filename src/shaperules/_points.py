"""Sizes that facts allow, tried before Z3: one that breaks a claim shows that no proof of it exists.

Most questions of a long proof ask whether a claim holds at every size, and
the answer is no: Z3 then looks for sizes that break the claim, at the cost
of a context and a search. A few hundred sizes that the facts allow, drawn
once, break nearly all of these claims in a few microseconds each.

The points only ever say that a claim is not proven. A claim that Z3 proves
holds at every size, so at every point: which points are drawn changes the
work and never an answer. A claim that holds at all of them goes to Z3.
"""
from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
from random import Random
from typing import TYPE_CHECKING, Any, TypeAlias

from . import _order, _smt, _witness, forms
from ._context import _LAYOUT_Z3_COST, charge_layout
from .forms import PolyForm

if TYPE_CHECKING:
    from .cases import Condition
    from .dims import Dim
    from .facts import Facts

_MOST = 512
"""How many points are kept. A claim is tried at all of them at once, in about 0.1 ms."""

_DRAWN = 8 * _MOST
"""How many points are drawn to find those that the facts allow."""

_ENOUGH = _MOST // 4
"""Fewer points than this, left of those of weaker facts, are drawn again."""

_MOST_KEPT = 4096
"""How many sets one `Points` keeps before it forgets them all."""

_RECENT = 32
"""How many of the sizes found since the points were drawn a claim is tried at, one by one."""

MANY_FACTS = 8
"""From this many facts on, few of the sizes `drawn` keep to all of them, and `around` finds more."""

_SPREAD = 4
"""Around how many of the first points `around` looks for more."""

_VALUES = (0, *[1] * 5, *[2] * 5, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 8, 9, 12, 16, 24, 36)
"""The sizes drawn, small ones the most often: cases differ at 0 and 1, and where two products are equal."""

Seen: TypeAlias = "tuple[Points, int] | None"
"""What a `Facts` holds of the sizes it allows: the points, and the set of those among them where it holds."""


class Points:
    """Points, each a size for every name, and what holds at each of them.

    A set of points is an integer with one byte for each point, 1 where the point is in the set and 0 elsewhere:
    `bytes` makes one from a list of `bool`s, and `&` and `|` join two of them at once.
    """

    __slots__ = ("all", "names", "found", "_columns", "_products", "_where")

    def __init__(self, columns: Mapping[str, list[int]], size: int, found: list[dict[str, int]] | None = None) -> None:
        self.all = int.from_bytes(b"\1" * size, "little")
        self.names = frozenset(columns)
        # Where a caller draws points again after these, the sizes at which Z3 broke a claim that no point broke.
        self.found = found
        self._columns = columns
        self._products: dict[forms.Monomial, list[int]] = {(): [1] * size}
        self._where: dict[object, int] = {}

    def rows(self, among: int, most: int) -> list[dict[str, int]]:
        """The sizes at the first `most` points `among` those given."""
        out: list[dict[str, int]] = []
        while among and len(out) < most:
            at = ((among & -among).bit_length() - 1) // 8
            out.append({name: column[at] for name, column in self._columns.items()})
            among &= among - 1
        return out

    def _keep(self, key: object, found: int) -> None:
        # Points without facts serve every rule for as long as the process runs.
        if len(self._where) >= _MOST_KEPT:
            self._where.clear()
            self._products = {(): self._products[()]}
        self._where[key] = found

    def _atom(self, atom: forms.Atom) -> list[int]:
        if isinstance(atom, str):
            return self._columns[atom]
        return [value // atom.div for value in self.values(atom.inner)]

    def _product(self, mono: forms.Monomial) -> list[int]:
        found = self._products.get(mono)
        if found is None:
            found = self._atom(mono[0])
            for atom in mono[1:]:
                found = list(map(operator.mul, found, self._atom(atom)))
            self._products[mono] = found
        return found

    def values(self, size: PolyForm | int) -> list[int]:
        """The value of a size at each point. Raises `KeyError` for a name that the points give no size."""
        ones = self._products[()]
        if isinstance(size, int):
            return [size] * len(ones)
        total: list[int] | None = None
        for mono, coeff in size.terms:
            term = self._product(mono)
            if coeff != 1:
                term = [coeff * value for value in term]
            total = term if total is None else list(map(operator.add, total, term))
        return [0] * len(ones) if total is None else total

    def compared(self, left: Dim | int, op: str, right: Dim | int) -> int:
        """The points where `left op right` holds."""
        key = left, op, right
        found = self._where.get(key)
        if found is None:
            if not isinstance(left, (int, PolyForm)) or not isinstance(right, (int, PolyForm)):
                raise KeyError("ANY")
            found = _set(map(_witness.OPERATORS[op], self.values(left), self.values(right)))
            self._keep(key, found)
        return found

    def divided(self, size: Dim | int, divisor: int) -> int:
        """The points where `divisor` divides `size`."""
        key = size, "%", divisor
        found = self._where.get(key)
        if found is None:
            if not isinstance(size, (int, PolyForm)):
                raise KeyError("ANY")
            found = _set(value % divisor == 0 for value in self.values(size))
            self._keep(key, found)
        return found

    def allowed(self, facts: Iterable[tuple[str, str, Dim]], among: int) -> int:
        """The points `among` those given at which stated facts hold. Those about the rank of a run say nothing."""
        for who, relation, bound in facts:
            if relation == _smt._DIVIDES:
                assert isinstance(bound, int)
                among &= self.divided(forms.atom(who), bound)
            elif relation != _smt._RANK:
                among &= self.compared(forms.atom(who), relation, bound)
        return among

    def where(self, condition: Condition) -> int:
        """The points where a condition holds."""
        from .cases import AllOf, AnyOf, Compare, Divides

        if isinstance(condition, Compare):
            return self.compared(condition.left, condition.op, condition.right)
        cached = self._where.get(condition)
        if cached is not None:
            return cached
        if isinstance(condition, Divides):
            found = self.divided(condition.size, condition.divisor)
            if condition.negated:
                found ^= self.all
            self._keep(condition, found)
            return found

        assert isinstance(condition, (AllOf, AnyOf))
        stack: list[tuple[AllOf | AnyOf, int, int]] = [
            (condition, 0, self.all if isinstance(condition, AllOf) else 0)
        ]
        while True:
            node, idx, acc = stack[-1]
            is_all = isinstance(node, AllOf)
            parts = node.parts
            while idx < len(parts):
                part = parts[idx]
                idx += 1
                if isinstance(part, Compare):
                    bit = self.compared(part.left, part.op, part.right)
                else:
                    found_part = self._where.get(part)
                    if found_part is not None:
                        bit = found_part
                    elif isinstance(part, Divides):
                        bit = self.divided(part.size, part.divisor)
                        if part.negated:
                            bit ^= self.all
                        self._keep(part, bit)
                    else:
                        assert isinstance(part, (AllOf, AnyOf))
                        stack[-1] = (node, idx, acc)
                        stack.append((part, 0, self.all if isinstance(part, AllOf) else 0))
                        break
                acc = acc & bit if is_all else acc | bit
            else:
                self._keep(node, acc)
                stack.pop()
                if not stack:
                    return acc
                parent, pidx, pacc = stack[-1]
                stack[-1] = (parent, pidx, pacc & acc if isinstance(parent, AllOf) else pacc | acc)


def _set(holds: Any) -> int:
    return int.from_bytes(bytes(holds), "little")


@lru_cache(maxsize=32)
def _column(at: int) -> tuple[int, ...]:
    """The sizes drawn for the name at place `at`: the same in each process."""
    draw = Random(at).random
    return tuple(_VALUES[int(draw() * len(_VALUES))] for _ in range(_DRAWN))


@lru_cache(maxsize=64)
def drawn(facts: Facts, names: tuple[str, ...], *, alone: bool = False) -> Points | None:
    """Points that `facts` allow, with a size for each of `names` and each name of the facts; None where none is found.

    They depend on the facts and the names only: each call draws the same. `alone` leaves out the facts about other
    names, which no fact may tie to these but by saying that two sizes differ.
    """
    known = [fact for fact in facts._stated if fact[1] != _smt._RANK]
    fixed, within = facts._fixed, _in_order(facts)
    if alone:
        known = [fact for fact in known if _smt.stated_names((fact,)).issubset(names)]
        fixed = {who: value for who, value in fixed.items() if who in names}
        within = [fact for fact in within if fact[0] in names]
    every = set(names).union(who for who, _, _ in known)
    for *_, bound in known:
        if isinstance(bound, PolyForm):
            every.update(forms.names(bound))
    for value in fixed.values():
        if isinstance(value, PolyForm):
            every.update(forms.names(value))
    free = sorted(every.difference(fixed))
    if not known:
        return _drawn(facts, known, fixed, within, free, _MOST)
    if within:
        # Most draws keep to such facts, since `_drawn` takes the sizes within them: a few draws do.
        points = _drawn(facts, known, fixed, within, free, _MOST)
        if points is not None and points.all.bit_count() >= _ENOUGH:
            return points
    return _drawn(facts, known, fixed, within, free, _DRAWN)


def _drawn(
    facts: Facts,
    known: list[tuple[str, str, Dim]],
    fixed: Mapping[str, int | PolyForm],
    within: list[tuple[str, PolyForm]],
    free: list[str],
    size: int,
) -> Points | None:
    """`drawn`, of `size` draws, with the `known` facts about sizes, those `within` others in the order they are taken
    in, and the names `free` that none of them makes `fixed`."""
    columns: dict[str, list[int]] = {}
    for at, who in enumerate(free):
        low, high, step = facts._low.get(who, 0), facts._high.get(who), facts._divisors.get(who, 1)
        column = list(_column(at)[:size])
        if low or step > 1:
            column = [(low + value * step) // step * step for value in column]
        if high is not None:
            column = [value if value <= high else low + value % (high - low + 1) for value in column]
        columns[who] = column
    # Some points have a name that is a product of others, which a draw of each by itself seldom gives.
    for at in range(0, size if len(free) > 1 else 0, 4):
        turn, left_out = divmod(at // 4, len(free))
        product = 1
        for place, other in enumerate(free):
            if place != left_out and not turn >> place & 1:
                product *= columns[other][at]
        columns[free[left_out]][at] = product
    if not known:
        return Points(columns, size)
    try:
        for who, bound in within:
            # Names drawn one by one seldom keep to many facts like `e <= n-s`: each size is taken within its bound.
            low, step = facts._low.get(who, 0), facts._divisors.get(who, 1)
            most = Points(columns, size).values(bound)
            columns[who] = [
                value if value <= top or top < low else low + (value - low) % (top - low + 1) // step * step
                for value, top in zip(columns[who], most, strict=True)
            ]
        tried = Points(columns, size)
        allowed = tried.all
        for who, value in fixed.items():
            columns[who] = [value] * size if isinstance(value, int) else tried.values(value)
            allowed &= tried.compared(forms.atom(who), ">=", 0)
        allowed = tried.allowed(known, allowed)
    except KeyError:
        return None  # A fact about `ANY`, or a name fixed to a size of another fixed name.
    kept = [at for at, holds in enumerate(allowed.to_bytes(size, "little")) if holds][:_MOST]
    if not kept:
        return None
    return Points({who: [column[at] for at in kept] for who, column in columns.items()}, len(kept))


def _in_order(facts: Facts) -> list[tuple[str, PolyForm]]:
    """The facts `name <= size` over names, each after those about the names of its size where no cycle prevents it."""
    waiting = [(who, bound) for who, bound in facts._within if isinstance(bound, PolyForm) and who not in facts._fixed]
    waiting = [fact for fact in waiting if facts._fixed.keys().isdisjoint(forms.names(fact[1]))]
    out: list[tuple[str, PolyForm]] = []
    while waiting:
        bounded = {who for who, _ in waiting}
        ready = [fact for fact in waiting if bounded.isdisjoint(forms.names(fact[1]))] or waiting[:1]
        out.extend(ready)
        waiting = [fact for fact in waiting if fact not in ready]
    return out


def of(models: Iterable[Mapping[str, int]], names: Sequence[str], *, gather: bool = False) -> Points:
    """Points at the sizes of `models`, each of which gives a size to every one of `names`. They may gather `found`."""
    rows = [[model[name] for name in names] for model in models]
    return Points({name: [row[at] for row in rows] for at, name in enumerate(names)}, len(rows), [] if gather else None)


def seeing(facts: Facts, names: Iterable[str]) -> Facts:
    """The same facts with points for `names`, which the checks try before Z3. As they are where none is found."""
    from .facts import _with_points

    wanted = tuple(sorted(set(names)))
    if facts._seen is not None and facts._seen[1].bit_count() >= _ENOUGH and facts._seen[0].names.issuperset(wanted):
        return facts
    points = drawn(facts, wanted)
    return facts if points is None else _with_points(facts, (points, points.all))


def close(rows: Iterable[Mapping[str, int]]) -> list[dict[str, int]]:
    """Other sizes near those of each row, many of which keep to what the row keeps to."""
    out: list[dict[str, int]] = []
    for row in rows:
        out.extend({name: size * times for name, size in row.items()} for times in (2, 3))
        for name, size in row.items():
            out.extend({**row, name: size + more} for more in ((1, 3, -1) if size else (1, 3)))
    return out


def around(facts: Facts, names: Iterable[str]) -> Facts:
    """The same facts with points for `names` near one that Z3 finds, for facts that few of the sizes drawn keep to.

    As they are where none is found.
    """
    from .facts import _with_points

    points = _around(facts, tuple(sorted(set(names))))
    return facts if points is None else _with_points(facts, (points, points.all))


@lru_cache(maxsize=64)
def _around(facts: Facts, names: tuple[str, ...]) -> Points | None:
    from .cases import TRUE

    stated = _smt._canonical(facts._stated)
    every = tuple(sorted({*names, *_smt.stated_names(stated)}))
    model = next(_smt._tried(stated, [forms.atom(name) for name in every]), None)
    if model is None:
        model = _smt.find_minimal_model(stated, TRUE, every, least=False)[1]
    if model is None:
        return None
    near: dict[tuple[int, ...], dict[str, int]] = {}
    fresh = [model]
    for _ in range(2):
        for row in (*fresh, *close(fresh)):
            near.setdefault(tuple(row[name] for name in every), row)
        points = of(near.values(), every)
        try:
            allowed = points.allowed(stated, points.all)
        except KeyError:
            return None
        rows = points.rows(allowed, _MOST)
        near = {tuple(row[name] for name in every): row for row in rows}
        # Around those furthest from the first the sizes differ the most.
        fresh = sorted(rows, key=lambda row: -sum(row.values()))[:_SPREAD]
    return of(near.values(), every) if near else None


def narrowed(seen: Seen, facts: Iterable[tuple[str, str, Dim]]) -> Seen:
    """The points at which more facts hold too, None where there are none."""
    if seen is None:
        return None
    points, among = seen
    try:
        among = points.allowed(facts, among)
    except KeyError:
        return None
    return (points, among) if among else None


def pins_none(seen: Seen, names: Iterable[str]) -> bool:
    """Whether the points show that the facts allow more than one size of each of `names`."""
    if seen is None:
        return False
    points, among = seen
    first = (among.bit_length() - 1) // 8
    try:
        return all(
            points.compared(forms.atom(name), "==", points.values(forms.atom(name))[first]) & among != among
            for name in names
        )
    except KeyError:
        return False


def _broken(facts: Facts | None, holds: Callable[[Points], int]) -> tuple[bool, bool]:
    """Whether a claim fails at a point of the facts, and whether it holds at one. Neither where there are no points."""
    seen = None if facts is None else facts._seen
    if seen is None:
        return False, False
    points, among = seen
    try:
        found = holds(points) & among
    except KeyError:
        return False, False
    return found != among, found != 0


def prove_poly(facts: Facts | None, expr: Dim | int, op: str, rhs: Dim | int = 0) -> bool | None:
    """`_smt.prove_poly` under `facts`, answered without Z3 where a point of the facts breaks the claim."""
    if _broken(facts, lambda points: points.compared(expr, op, rhs))[0]:
        return False
    return _smt.prove_poly(facts._stated if facts is not None else (), expr, op, rhs)


def prove_divides(facts: Facts, expr: Dim | int, divisor: int) -> bool | None:
    """`_smt.prove_divides` under `facts`, answered without Z3 where the points show that it depends on the sizes."""
    if _broken(facts, lambda points: points.divided(expr, divisor)) == (True, True):
        return None
    return _smt.prove_divides(facts._stated, expr, divisor)


def prove_condition(facts: Facts, condition: Condition, rlimit: int = _smt.DEFAULT_RLIMIT) -> bool | None:
    """`_smt.prove_condition` under `facts`, with only the questions that the points leave open.

    That it holds at every size and that it holds at none are two questions, and any point settles one of them.
    """
    fails, holds = _broken(facts, lambda points: points.where(condition))
    if fails and holds:
        return None
    if fails or holds:
        if _found_since(facts, condition, not holds):
            return None
        charge_layout(_LAYOUT_Z3_COST)
        verdict, sizes = _all_alike(_smt._canonical(facts._stated), condition, holds, rlimit)
        assert facts._seen is not None
        if sizes and facts._seen[0].found is not None:
            facts._seen[0].found.append(dict(sizes))
        return verdict
    return _smt.prove_condition(facts._stated, condition, rlimit=rlimit)


def _found_since(facts: Facts, condition: Condition, holds: bool) -> bool:
    """Whether the condition is `holds` at one of the last sizes found since the points were drawn."""
    found = None if facts._seen is None else facts._seen[0].found
    for sizes in found[: -_RECENT - 1 : -1] if found else ():
        try:
            if condition._holds(sizes) is holds and all(
                fact[1] == _smt._RANK or _witness.keeps(fact, sizes) for fact in facts._stated
            ):
                return True
        except KeyError:
            continue  # A name that this one gives no size.
    return False


@lru_cache(maxsize=2048)
@_smt._or_undecided((None, ()))
def _all_alike(
    stated: _smt.Stated, condition: Condition, holds: bool, rlimit: int
) -> tuple[bool | None, tuple[tuple[str, int], ...]]:
    """`holds` where the condition holds at every size, or at none for False. None where that is not proven.

    With None come sizes at which it is not so, where Z3 finds some.
    """
    claim = _order.read_condition(condition)
    if claim is not None:
        # The sizes of the points keep to the facts, so these do not contradict each other.
        other_way = _order.order(stated).allows((_order.opposite(claim) if holds else claim,))
        if other_way is not None:
            return (None if other_way else holds), ()

    def other(env: _smt._Env, asked: Any) -> list[Any]:
        return [env.z3.Not(asked) if holds else asked]

    question = _smt._Question(stated, lambda env: _smt.condition_to_z3(condition, env))
    found = question.decide(other, rlimit)
    if found == "unsat":
        return holds, ()
    if found == "sat":
        return None, tuple((name, question.size(name)) for name in question.names)
    return _all_alike((), condition, holds, rlimit) if stated else (None, ())


def holds_somewhere(facts: Facts, condition: Condition) -> bool:
    """Whether a condition holds at a point of the facts. False says nothing: there may be no points."""
    return _broken(facts, lambda points: points.where(condition))[1]

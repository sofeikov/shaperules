"""Comparisons of two sizes that differ by an integer, decided exactly in Python.

Most questions about facts and cases hold only comparisons such as `n <= 4`,
`a == b` and `a <= b - 1`, joined by "and" and "or". Each of them says that
one size is at most another one plus an integer, `x - y <= c`, or is made of
such parts. Sizes that keep to a set of these exist unless they go round in a
circle to less than they start from, so no search by Z3 is needed.

A solution is kept while parts are added, and each new part lowers only the
sizes it reaches. An "or" that the solution of the moment already meets needs
no choice. Where a choice fails, the parts to blame say which earlier choice
to change. The work is counted, not timed: past `_MAX_WORK` the question is
left open, for Z3.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache
from heapq import heappop, heappush
from typing import TYPE_CHECKING, Literal, TypeAlias

from . import _witness, forms
from .forms import PolyForm

if TYPE_CHECKING:
    from .cases import Condition
    from .dims import Dim

ZERO = ""
"""The name that stands for 0. No name of a user is empty."""

_MAX_WORK = 20_000
"""How many sizes and choices one question may go through before it is left open."""

_MAX_NESTED = 32
"""How deep "and" and "or" may nest in a condition that is read."""

_MAX_BITS = 512
"""A comparison with a longer integer is not read, as `_smt` gives Z3 none."""

_MAX_LEVEL = 128
"""How many choices one question may have open at once."""


class AtMost(tuple[str, str, int]):
    """`x - y <= c`, as `(x, y, c)`."""

    __slots__ = ()


class Every(tuple["Claim", ...]):
    """Claims joined by "and". With none it always holds."""

    __slots__ = ()


class Some(tuple["Claim", ...]):
    """Claims joined by "or". With none it never holds."""

    __slots__ = ()


Claim: TypeAlias = AtMost | Every | Some
"""What a question or a fact says of the sizes."""

ALWAYS, NEVER = Every(), Some()

Open: TypeAlias = Literal["open"]
OPEN: Open = "open"
"""The answer of a question that is not decided, where None says that it depends on the sizes."""

Verdict: TypeAlias = "bool | Open | None"


class _Spent(Exception):
    """The question takes more work than `_MAX_WORK`."""


class _Clash(Exception):
    """No sizes keep to what is claimed: `levels` are the choices to blame."""

    def __init__(self, levels: frozenset[int]) -> None:
        self.levels = levels


@lru_cache(maxsize=8192)
def read(left: Dim | int, op: str, right: Dim | int) -> Claim | None:
    """`left op right` as a claim, None where it says more than how two names differ."""
    a = forms.const(left) if isinstance(left, int) else left
    if not isinstance(a, PolyForm):
        return None
    up = down = ZERO
    times = rest = 0
    if isinstance(right, int):
        # Most questions compare with an integer: there is no difference to build.
        apart, rest = a, -right
    elif not isinstance(right, PolyForm) or len(a.terms) + len(right.terms) > 6:
        return None
    else:
        apart = forms.sub(a, right)
    for mono, coeff in apart.terms:
        if not mono:
            rest += coeff
            continue
        if len(mono) > 1 or not isinstance(mono[0], str) or (times and abs(coeff) != times):
            return None
        if coeff > 0 and not up:
            up = mono[0]
        elif coeff < 0 and not down:
            down = mono[0]
        else:
            return None
        times = abs(coeff)
    if rest.bit_length() > _MAX_BITS or times.bit_length() > _MAX_BITS:
        return None
    if op in ("==", "!="):
        if not times:
            return ALWAYS if (rest == 0) == (op == "==") else NEVER
        if rest % times:
            return NEVER if op == "==" else ALWAYS
        most = -rest // times
        if op == "==":
            return Every((AtMost((up, down, most)), AtMost((down, up, -most))))
        return Some((AtMost((up, down, most - 1)), AtMost((down, up, -most - 1))))
    if op in (">=", ">"):
        up, down, rest = down, up, -rest
    if op in ("<", ">"):
        rest += 1
    # `times*(up - down) + rest <= 0`
    if not times:
        return ALWAYS if rest <= 0 else NEVER
    return AtMost((up, down, -rest // times))


def opposite(claim: Claim) -> Claim:
    """What holds where `claim` does not."""
    if isinstance(claim, AtMost):
        up, down, most = claim
        return AtMost((down, up, -most - 1))
    turned = map(opposite, claim)
    return Some(turned) if isinstance(claim, Every) else Every(turned)


@lru_cache(maxsize=4096)
def read_condition(condition: Condition) -> Claim | None:
    """A condition as a claim, None where a part of it is none, or it nests too deep."""
    return _read_condition(condition, _MAX_NESTED)


def _read_condition(condition: Condition, deep: int) -> Claim | None:
    cls = condition.__class__.__name__
    if cls == "Compare":
        return read(condition.left, condition.op, condition.right)  # type: ignore[attr-defined]
    if cls not in ("AllOf", "AnyOf") or not deep:
        return None
    parts: list[Claim] = []
    for part in condition.parts:  # type: ignore[attr-defined]
        claim = _read_condition(part, deep - 1)
        if claim is None:
            return None
        parts.append(claim)
    return Every(parts) if cls == "AllOf" else Some(parts)


_Edge: TypeAlias = tuple[str, int, int]
"""`(x, c, level)`, kept at `y`, for `x - y <= c`, and the choice that claims it, 0 for none."""


class Order:
    """Facts that compare two names, with sizes that keep to them.

    Attributes:
        holds: False where no sizes keep to the facts, None where that is not decided.
        exact: Whether every fact is held. Otherwise what is proven is, and sizes found count only where they keep to
            the other facts too.
    """

    __slots__ = ("holds", "exact", "_edges", "_sizes", "_open", "_others")

    def __init__(self, stated: Iterable[tuple[str, str, Dim]]) -> None:
        self.exact = True
        self._edges: dict[str, list[_Edge]] = {ZERO: []}
        self._sizes = {ZERO: 0}
        self._open: tuple[tuple[Some, int], ...] = ()
        self._others: list[tuple[str, str, Dim]] = []
        claims: list[Claim] = []
        search = _Search(self)
        for who, relation, bound in stated:
            claim = None
            if isinstance(bound, (int, PolyForm)):
                claim = None if relation == "%" else read(forms.atom(who), relation, bound)
            elif relation in ("<=", "=="):
                continue  # A bound by `ANY` says nothing.
            if claim is None:
                self.exact = False
                self._others.append((who, relation, bound))
                continue
            claims.append(claim)
            for name in (who, *(forms.names(bound) if isinstance(bound, PolyForm) else ())):
                search.name(name)
        self.holds: bool | None
        try:
            for claim in claims:
                search.claim(claim, 0)
            self._open = tuple(search.open)
            for who, edges in search.edges.items():
                self._edges.setdefault(who, []).extend(edges)
            self.holds = search.solve()
        except _Clash:
            self.holds = False
        except _Spent:
            self.holds, self.exact = None, False
        self._sizes = search.sizes

    def allows(self, claims: Iterable[Claim]) -> bool | None:
        """Whether some sizes keep to the facts and to `claims`. None where that is not decided."""
        try:
            search = self._search(claims)
        except _Spent:
            return None
        if search is None:
            return False
        return True if self.exact or self._keeps(search) else None

    def _keeps(self, search: _Search) -> bool:
        """Whether the sizes that a search found keep to the facts that are not held."""
        if self.holds is None:
            return False
        sizes: dict[str, int] = {}
        for who, _, bound in self._others:
            if not isinstance(bound, (int, PolyForm)):
                return False
            for name in (who, *(forms.names(bound) if isinstance(bound, PolyForm) else ())):
                sizes[name] = search.size(name)
        return all(_witness.keeps(fact, sizes) for fact in self._others)

    def verdict(self, claim: Claim) -> Verdict:
        """Whether `claim` holds at all sizes that keep to the facts (True), at none (False), or at some (None)."""
        here = self.holds is True and (self.exact or self._keeps(_Search(self)))
        met = _met(claim, self._sizes)
        # The sizes that are known settle one of the two questions.
        fails = True if here and not met else self.allows((opposite(claim),))
        if fails is False:
            return True
        holds = True if here and met else self.allows((claim,))
        if holds is False:
            return False
        return None if fails and holds else OPEN

    def fixed(self, names: Iterable[str], claims: Sequence[Claim] = ()) -> dict[str, int] | None:
        """Those of `names` that the facts and `claims` leave one size, with it.

        None where that is not decided, or where no sizes keep to them.
        """
        try:
            search = self._search(claims) if self.exact else None
            if search is None:
                return None
            left = {name: search.size(name) for name in names}
            out: dict[str, int] = {}
            while left:
                name = next(iter(left))
                size = left.pop(name)
                other = Some((AtMost((name, ZERO, size - 1)), AtMost((ZERO, name, -size - 1))))
                search = self._search((*claims, other))
                if search is None:
                    out[name] = size
                else:
                    left = {name: size for name, size in left.items() if search.size(name) == size}
            return out
        except _Spent:
            return None

    def _search(self, claims: Iterable[Claim]) -> _Search | None:
        """A search that holds sizes for the facts and `claims`, None where there are none."""
        if self.holds is False:
            return None
        search = _Search(self)
        try:
            for claim in claims:
                search.claim(claim, 0)
            return search if search.solve() else None
        except _Clash:
            return None


def _met(claim: Claim, sizes: dict[str, int]) -> bool:
    """Whether `claim` holds at `sizes`. A name without one is 0."""
    if isinstance(claim, AtMost):
        up, down, most = claim
        zero = sizes[ZERO]
        return sizes.get(up, zero) - sizes.get(down, zero) <= most
    if isinstance(claim, Every):
        return all(_met(part, sizes) for part in claim)
    return any(_met(part, sizes) for part in claim)


class _Search:
    """One question to an `Order`: sizes that keep to all that is claimed so far, and what is claimed besides."""

    __slots__ = ("base", "sizes", "edges", "open", "work")

    def __init__(self, base: Order) -> None:
        self.base = base._edges
        self.sizes = dict(base._sizes)
        self.edges: dict[str, list[_Edge]] = {}
        self.open: list[tuple[Some, int]] = list(base._open)
        self.work = 0

    def name(self, name: str) -> None:
        """Give a new name the size 0."""
        if name not in self.sizes:
            self.sizes[name] = self.sizes[ZERO]
            self.edges.setdefault(name, []).append((ZERO, 0, 0))

    def size(self, name: str) -> int:
        """What the sizes of the moment give a name."""
        zero = self.sizes[ZERO]
        return self.sizes.get(name, zero) - zero

    def claim(self, claim: Claim, level: int) -> None:
        """Take in a claim made by the choice `level`. Raises `_Clash` where no sizes keep to it too."""
        if isinstance(claim, AtMost):
            self._at_most(*claim, level)
        elif isinstance(claim, Every):
            for part in claim:
                self.claim(part, level)
        elif len(claim) == 1:
            self.claim(claim[0], level)
        elif not claim:
            raise _Clash(frozenset((level,)))
        else:
            self.open.append((claim, level))

    def _at_most(self, up: str, down: str, most: int, level: int) -> None:
        """Take in `up - down <= most`: lower `up` where it is over, then what is over because of it."""
        self.name(up)
        self.name(down)
        sizes, edges, base = self.sizes, self.edges, self.base
        if up == down:
            if most < 0:
                raise _Clash(frozenset((level,)))
            return
        over = sizes[down] + most - sizes[up]
        if over < 0:
            # Those with the most to go down come first, so that each size changes once.
            queue = [(over, up)]
            least = {up: over}
            cause: dict[str, tuple[str, int]] = {}
            lowered: dict[str, int] = {}
            while queue:
                by, who = heappop(queue)
                if who in lowered or least[who] != by:
                    continue
                if who == down:
                    raise _Clash(self._blamed(down, up, cause, level))
                self.work += 1
                size = lowered[who] = sizes[who] + by
                for near in (base.get(who, ()), edges.get(who, ())):
                    for other, apart, why in near:
                        if other not in lowered:
                            by = size + apart - sizes[other]
                            if by < 0 and by < least.get(other, 0):
                                least[other] = by
                                cause[other] = who, why
                                heappush(queue, (by, other))
            if self.work > _MAX_WORK:
                raise _Spent
            sizes.update(lowered)
        edges.setdefault(down, []).append((up, most, level))

    @staticmethod
    def _blamed(who: str, first: str, cause: dict[str, tuple[str, int]], level: int) -> frozenset[int]:
        """The choices that claim the parts of the circle that leads back to `who`."""
        levels = {level}
        while who != first:
            who, why = cause[who]
            levels.add(why)
        return frozenset(levels)

    def solve(self) -> bool:
        """Whether some sizes keep to all that is claimed. `sizes` are then such sizes."""
        try:
            self._choose(1)
        except _Clash:
            return False
        return True

    def _choose(self, level: int) -> None:
        """Meet each open claim, by the first of its parts that leaves sizes for the rest."""
        self.work += len(self.open)
        if self.work > _MAX_WORK or level > _MAX_LEVEL:
            raise _Spent
        at = next((at for at, (claim, _) in enumerate(self.open) if not _met(claim, self.sizes)), None)
        if at is None:
            return
        opened = self.open
        claim, claimed_by = opened[at]
        blamed = {claimed_by}
        for part in claim:
            sizes, kept = dict(self.sizes), {who: len(edges) for who, edges in self.edges.items()}
            self.open = opened[:at] + opened[at + 1:]
            try:
                self.claim(part, level)
                self._choose(level + 1)
                return
            except _Clash as clash:
                if level not in clash.levels:
                    raise
                blamed.update(clash.levels)
            self.sizes = sizes
            for who in list(self.edges):
                if who in kept:
                    del self.edges[who][kept[who]:]
                else:
                    del self.edges[who]
        self.open = opened
        raise _Clash(frozenset(blamed - {level}))


@lru_cache(maxsize=1024)
def order(stated: tuple[tuple[str, str, Dim], ...]) -> Order:
    """The `Order` of facts that are sorted."""
    return Order(stated)

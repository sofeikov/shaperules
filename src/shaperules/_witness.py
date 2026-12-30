"""Sizes to try before Z3 is asked: one assignment that breaks a claim shows that it has no proof.

Most questions of a search over a chain have none: whether `b*c == b*g`
always holds, or whether two shapes never broadcast. A few small sizes
show that at once, where Z3 takes a new context and some milliseconds. An
assignment counts only where it keeps to every fact as stated, so what it
shows is exact. Which ones are tried depends on the question alone. Where
none of them settles the question, it goes to Z3.
"""
from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

from . import forms
from .forms import PolyForm

if TYPE_CHECKING:
    from .dims import Dim

Sizes: TypeAlias = dict[str, int]
"""A size for each name of a question."""

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
"""Small distinct primes for pre-Z3 assignments so products rarely collide by chance."""

_PRIMES = PRIMES[:12]

OPERATORS: Mapping[str, Callable[[Any, Any], Any]] = {
    "==": operator.eq, "!=": operator.ne, "<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt,
}
"""Comparison operators shared across witness checks, vectorized points, cases, facts, and Z3 expressions."""

_MAX_NAMES = 1024
"""A question over more free names is not tried: each point costs a step for every name of every term."""

_MAX_ONLY = 24
"""Maximum number of single-name perturbations tried per witness search."""

_MAX_SIZE = 2**64
"""Facts with a longer integer are not tried, so that no size gets long."""

_MAX_VALUE_BITS = 512
"""Evaluated witness values wider than this abort the sample, guarding repeated-squaring chains."""

_STEPS: tuple[Callable[[int], int], ...] = (
    lambda i: _PRIMES[i % len(_PRIMES)] + i // len(_PRIMES),
    lambda i: 1,
    lambda i: 0,
    lambda i: 2,
    lambda i: i % 2,
    lambda i: 1 - i % 2,
    lambda i: _PRIMES[-1 - i % len(_PRIMES)],
    lambda i: i,
    lambda i: 3 * (i % 3),
    lambda i: 7,
)
"""How far above its least size each point puts the name at place `i`: those that settle most questions come first."""


def _evaluation_order(
    put: Mapping[str, PolyForm], facts: tuple[tuple[str, str, Dim], ...]
) -> tuple[tuple[str, int | PolyForm], ...]:
    """Topological `(name, expr)` evaluation order combining `put` with acyclic raw equalities in `facts`."""
    defs: dict[str, int | PolyForm] = dict(put)
    put_deps = {name for form in put.values() for name in forms.names(form)}
    plain_le: set[tuple[str, str]] = set()
    for who, relation, bound in facts:
        if relation == "==" and who not in defs and who not in put_deps:
            if isinstance(bound, int):
                defs[who] = bound
            elif isinstance(bound, PolyForm) and who not in forms.names(bound):
                defs[who] = bound
        elif relation == "<=" and isinstance(bound, PolyForm):
            other = forms.as_name(bound)
            if other is not None and other != who:
                plain_le.add((who, other))
    if plain_le:
        parent: dict[str, str] = {}

        def root(name: str) -> str:
            while parent.get(name, name) != name:
                parent[name] = parent.get(parent[name], parent[name])
                name = parent[name]
            return name

        def prefer(a: str, b: str) -> tuple[str, str]:
            a_keep = a in put_deps or a in defs
            b_keep = b in put_deps or b in defs
            if a_keep != b_keep:
                return (a, b) if a_keep else (b, a)
            return (a, b) if a < b else (b, a)

        for a, b in sorted(plain_le):
            if a < b and (b, a) in plain_le:
                ra, rb = root(a), root(b)
                if ra != rb:
                    keep, drop = prefer(ra, rb)
                    parent[drop] = keep
        for who in sorted(parent):
            rep = root(who)
            if rep != who and who not in defs and who not in put_deps:
                defs[who] = forms.atom(rep)
    if not defs:
        return ()
    if len(defs) == len(put):
        return tuple(defs.items())
    deps: dict[str, set[str]] = {}
    dependents: dict[str, list[str]] = {}
    for name, expr in defs.items():
        needed = {n for n in forms.names(expr) if n in defs} if isinstance(expr, PolyForm) else set()
        deps[name] = needed
        for dep in needed:
            dependents.setdefault(dep, []).append(name)
    indegree = {name: len(needed) for name, needed in deps.items()}
    ready = sorted(name for name, deg in indegree.items() if deg == 0)
    order: list[tuple[str, int | PolyForm]] = []
    idx = 0
    while idx < len(ready):
        cur = ready[idx]
        idx += 1
        order.append((cur, defs[cur]))
        for nxt in dependents.get(cur, ()):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    return tuple(order)


def points(
    put: Mapping[str, PolyForm], stated: Iterable[tuple[str, str, Dim]], asked: Iterable[str]
) -> Iterator[Sizes]:
    """Assignments of the names of `stated` and `asked` that keep to `stated`, the same ones each time.

    `put` holds the formula of each name that the others settle (`_smt._rewritten`). Acyclic raw
    equalities in `stated` are also evaluated topologically so deep chains need not hit `_rewritten`
    limits. There are none for a question over too many names or with a fact that holds `ANY` or a
    long integer.
    """
    facts = tuple(stated)
    every = set(asked)
    for who, _, bound in facts:
        every.add(who)
        if isinstance(bound, PolyForm):
            every.update(forms.names(bound))
        elif not isinstance(bound, int) or abs(bound) > _MAX_SIZE:
            return
    for form in put.values():
        every.update(forms.names(form))
    order = _evaluation_order(put, facts)
    defined = {name for name, _ in order}
    free = sorted(every - defined)
    if len(free) > _MAX_NAMES or len(every) > 4 * _MAX_NAMES:
        return
    low = dict.fromkeys(free, 0)
    high: Sizes = {}
    for who, relation, bound in facts:
        if who in low and isinstance(bound, int):
            if relation in (">=", "=="):
                low[who] = max(low[who], bound)
            if relation in ("<=", "=="):
                high[who] = min(high.get(who, bound), bound)
    if high and any(most < low[name] for name, most in high.items()):
        return
    seen: set[tuple[int, ...]] = set()
    for step in (*_STEPS, *(_only(at) for at in range(min(len(free), _MAX_ONLY)))):
        sizes = {name: low[name] + step(place) for place, name in enumerate(free)}
        if high:
            sizes.update({name: most for name, most in high.items() if sizes[name] > most})
        key = tuple(sizes.values())
        if key in seen:
            continue
        seen.add(key)
        valid = True
        for name, expr in order:
            val = expr if isinstance(expr, int) else forms.evaluate(expr, sizes)
            if val < 0 or val.bit_length() > _MAX_VALUE_BITS:
                valid = False
                break
            sizes[name] = val
        if valid and all(keeps(fact, sizes) for fact in facts):
            yield sizes


def _only(at: int) -> Callable[[int], int]:
    """The step that puts one name above its least size, and leaves the others there."""
    return lambda i: int(i == at)


def keeps(fact: tuple[str, str, Dim], sizes: Mapping[str, int]) -> bool:
    """Whether `sizes` keep to one fact."""
    who, relation, bound = fact
    size = sizes[who]
    limit = value(bound, sizes)
    if relation == "%":
        return size % limit == 0
    return compared(size, relation, limit)


def value(size: Dim | int, sizes: Mapping[str, int]) -> int:
    """What a formula is at `sizes`."""
    if isinstance(size, int):
        return size
    assert isinstance(size, PolyForm)
    return forms.evaluate(size, sizes)


def compared(left: int, op: str, right: int) -> bool:
    """`left op right`."""
    return bool(OPERATORS[op](left, right))


def names_of(sizes: Sequence[Dim | int]) -> set[str] | None:
    """The names in `sizes`, None where one of them is `ANY`."""
    found: set[str] = set()
    for size in sizes:
        if isinstance(size, PolyForm):
            found.update(forms.names(size))
        elif not isinstance(size, int):
            return None
    return found

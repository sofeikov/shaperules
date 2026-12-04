"""Facts about names: bounds a client states once and every rule uses.

A name stands for any size, 0 included, so `a[0]` on an axis of size `n`
is not a proof. A client often knows more: an axis is never empty, a batch
has at most 64 rows, a mask selects at most the elements of its axis.
`Facts` holds that knowledge, and a rule given `facts=` proves its answer
for every assignment the facts allow:

    >>> import shaperules as sr
    >>> f = sr.Facts().at_least("n", 1)
    >>> sr.index(("n", 4), 0)
    Unknown(reason='index 0 needs n to be at least 1', likely=Known(value=(4,)))
    >>> sr.index(("n", 4), 0, facts=f)
    Known(value=(4,))

Without facts every rule answers as before. With them a `Known` or a
`Refused` holds only where the facts do: an assignment that breaks them is
not the rule's concern.
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping
from typing import ParamSpec, TypeVar

from . import forms
from ._context import ACTIVE
from .dims import AnyDim, Dim, DimLike, dim, fmt, names, sym
from .forms import Floor, PolyForm

# How many times the derived bounds are tightened before the facts are
# judged to contradict each other. A consistent set settles in about as
# many rounds as it has names.
_ROUNDS = 200
_OPERATORS = frozenset("+-*/() ")

P = ParamSpec("P")
R = TypeVar("R")


class Facts:
    """Facts about names, which every rule given them uses. Immutable.

    Build one by chaining; each method returns a new object:

        >>> import shaperules as sr
        >>> sr.Facts().at_least("n", 1).at_most("k", "n")
        Facts(n >= 1, k <= n)

    Three kinds of fact are kept:

    - `name >= c`, for an integer `c`;
    - `name <= c`, for an integer `c`;
    - `name <= size`, for a size over other names, such as the number of
      elements a mask selects from an axis.

    The bounds the facts imply are worked out when they are stated:
    `k >= 3` and `k <= n` give `n >= 3`. Facts that contradict each other
    raise `ValueError` then, so a rule is never given an empty set of
    assignments to prove things about.

    A name with no fact may be any size, as without facts.
    """

    __slots__ = ("_stated", "_low", "_high", "_within")

    _stated: tuple[tuple[str, str, Dim], ...]
    _low: dict[str, int]
    _high: dict[str, int]
    _within: tuple[tuple[str, Dim], ...]

    def __init__(self) -> None:
        self._set(())

    def _set(self, stated: tuple[tuple[str, str, Dim], ...]) -> None:
        low, high, within = _derive(stated)
        object.__setattr__(self, "_stated", stated)
        object.__setattr__(self, "_low", low)
        object.__setattr__(self, "_high", high)
        object.__setattr__(self, "_within", within)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Facts are immutable: at_least and at_most return a new object")

    def _with(self, fact: tuple[str, str, Dim]) -> Facts:
        out = object.__new__(Facts)
        out._set((*self._stated, fact))
        return out

    def at_least(self, name: DimLike, bound: int) -> Facts:
        """These facts and `name >= bound`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            bound: An integer.

        Returns:
            A new `Facts`.

        Raises:
            ValueError: When `name` is not one name, or the facts contradict
                each other.
        """
        if isinstance(bound, bool) or not isinstance(bound, int):
            raise TypeError(f"a lower bound is an integer, not {bound!r}")
        return self._with((_name(name), ">=", bound))

    def at_most(self, name: DimLike, bound: DimLike) -> Facts:
        """These facts and `name <= bound`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            bound: An integer, or a size over other names: `"n"`, `"2*n"`,
                the length of another mask.

        Returns:
            A new `Facts`.

        Raises:
            ValueError: When `name` is not one name, when `bound` mentions
                `name` or `ANY`, or when the facts contradict each other.
        """
        who = _name(name)
        size = dim(bound) if not isinstance(bound, int) or isinstance(bound, bool) else bound
        if isinstance(size, AnyDim):
            raise ValueError("a bound cannot be ANY")
        if isinstance(size, PolyForm) and who in names(size):
            raise ValueError(f"a fact cannot bound {who} by itself: {who} <= {fmt(size)}")
        return self._with((who, "<=", size))

    def low(self, name: DimLike) -> int:
        """The least size the facts allow a name.

        Args:
            name: A name.

        Returns:
            The bound, 0 for a name with no fact.
        """
        return self._low.get(_name(name), 0)

    def high(self, name: DimLike) -> int | None:
        """The greatest size the facts allow a name.

        Args:
            name: A name.

        Returns:
            The bound, or None when the facts give none.
        """
        return self._high.get(_name(name))

    def bounds(self, size: DimLike) -> tuple[int | None, int | None]:
        """The least and greatest value a size takes under the facts.

        `size` may also be a difference of sizes, such as `n - k`, which
        can be negative.

        Args:
            size: A size or a formula.

        Returns:
            `(least, greatest)`, either None where the facts give no bound.
            A bound holds for every assignment the facts allow; it need not
            be reached.
        """
        value = dim(size) if not isinstance(size, int) or isinstance(size, bool) else size
        low, high = _interval(value, self._low, self._high)
        if isinstance(value, PolyForm) and self._within:
            for swapped in _swaps(value, self._within, lower=True):
                found, _ = _interval(swapped, self._low, self._high)
                if found is not None and (low is None or found > low):
                    low = found
            for swapped in _swaps(value, self._within, lower=False):
                _, found = _interval(swapped, self._low, self._high)
                if found is not None and (high is None or found < high):
                    high = found
        return low, high

    def holds(self, sizes: Mapping[str, int]) -> bool:
        """Whether an assignment of sizes satisfies the facts.

        Each name given must keep to the bounds the facts imply for it, and
        each fact whose names are all given must hold. A fact about a name
        the assignment leaves out is not checked.

        Args:
            sizes: A size for each name.

        Returns:
            True when no fact is broken.
        """
        for who, value in sizes.items():
            high = self._high.get(who)
            if value < self._low.get(who, 0) or (high is not None and value > high):
                return False
        for who, relation, bound in self._stated:
            if who not in sizes:
                continue
            if isinstance(bound, int):
                value = bound
            elif isinstance(bound, AnyDim) or any(n not in sizes for n in names(bound)):
                continue
            else:
                value = forms.evaluate(bound, sizes)
            if (relation == ">=" and sizes[who] < value) or (relation == "<=" and sizes[who] > value):
                return False
        return True

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Facts) and set(self._stated) == set(other._stated)

    def __hash__(self) -> int:
        return hash(frozenset(self._stated))

    def __repr__(self) -> str:
        listing = ", ".join(f"{who} {relation} {fmt(bound)}" for who, relation, bound in self._stated)
        return f"Facts({listing})"


def uses_facts(function: Callable[P, R]) -> Callable[P, R]:
    """Make a rule's `facts=` keyword the facts its size checks read, for the call.

    For a client that writes a rule of its own on the checks of
    `shaperules.dims`: give the function a keyword `facts: Facts | None =
    None` and decorate it. Rules it calls get the same facts.
    """

    @functools.wraps(function)
    def rule(*args: P.args, **kwargs: P.kwargs) -> R:
        facts = kwargs.get("facts")
        if facts is None:
            return function(*args, **kwargs)
        if not isinstance(facts, Facts):
            raise TypeError(f"facts must be a Facts object, not {facts!r}")
        token = ACTIVE.set(facts)
        try:
            return function(*args, **kwargs)
        finally:
            ACTIVE.reset(token)

    return rule


def _given(facts: Facts | None, function: Callable[..., R], *args: object) -> R:
    """Call a function with the facts set, for a rule that is not decorated."""
    if facts is None:
        return function(*args)
    if not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    token = ACTIVE.set(facts)
    try:
        return function(*args)
    finally:
        ACTIVE.reset(token)


def _name(value: DimLike) -> str:
    """The one name a fact is about."""
    if isinstance(value, str) and not _OPERATORS & set(value):
        found = sym(value.strip())
    elif isinstance(value, (str, PolyForm)):
        found = dim(value)
    else:
        found = value
    single = forms.as_name(found) if isinstance(found, PolyForm) else None
    if single is not None:
        return single
    raise ValueError(f"a fact is about one name, not {value!r}")


def _derive(
    stated: tuple[tuple[str, str, Dim], ...],
) -> tuple[dict[str, int], dict[str, int], tuple[tuple[str, Dim], ...]]:
    """The least and greatest size of each name, and the facts `name <= size`."""
    low: dict[str, int] = {}
    high: dict[str, int] = {}
    within: list[tuple[str, Dim]] = []
    for who, relation, bound in stated:
        if relation == ">=":
            assert isinstance(bound, int)
            low[who] = max(low.get(who, 0), bound)
        elif isinstance(bound, int):
            high[who] = min(high.get(who, bound), bound)
        else:
            within.append((who, bound))
    _check(low, high)
    for _ in range(_ROUNDS):
        changed = False
        for who, bound in within:
            _, most = _interval(bound, low, high)
            if most is not None and (who not in high or most < high[who]):
                high[who] = most
                changed = True
            single = _single(bound)
            if single is not None:
                # who <= a * other + c, so other >= (who - c) / a, rounded up.
                other, a, c = single
                need = -((c - low.get(who, 0)) // a)
                if need > low.get(other, 0):
                    low[other] = need
                    changed = True
        _check(low, high)
        if not changed:
            break
    else:
        raise ValueError("the facts contradict each other: the bounds they imply never settle")
    return low, high, tuple(within)


def _check(low: Mapping[str, int], high: Mapping[str, int]) -> None:
    for who, most in high.items():
        least = low.get(who, 0)
        if most < least:
            raise ValueError(f"the facts contradict each other: {who} would be at least {least} and at most {most}")


def _single(bound: Dim) -> tuple[str, int, int] | None:
    """`(name, a, c)` for a bound `a * name + c` with `a > 0`."""
    if not isinstance(bound, PolyForm):
        return None
    terms = [(m, c) for m, c in bound.terms if m]
    if len(terms) == 1:
        (mono, a), = terms
        if a > 0 and len(mono) == 1 and isinstance(mono[0], str):
            return mono[0], a, forms.constant(bound)
    return None


def _interval(value: Dim, low: Mapping[str, int], high: Mapping[str, int]) -> tuple[int | None, int | None]:
    """The least and greatest value of a formula when each name keeps to its bounds.

    Every atom is at least 0, so a product of atoms runs from the product
    of their least values to the product of their greatest.
    """
    if isinstance(value, int):
        return value, value
    if isinstance(value, AnyDim):
        return None, None
    least: int | None = 0
    most: int | None = 0
    for mono, c in value.terms:
        small: int = 1
        large: int | None = 1
        for atom in mono:
            a, b = _atom_interval(atom, low, high)
            small *= a
            large = 0 if b == 0 or large == 0 else None if large is None or b is None else large * b
        if c > 0:
            least = None if least is None else least + c * small
            most = None if most is None or large is None else most + c * large
        else:
            least = None if least is None or large is None else least + c * large
            most = None if most is None else most + c * small
    return least, most


def _atom_interval(atom: str | Floor, low: Mapping[str, int], high: Mapping[str, int]) -> tuple[int, int | None]:
    if isinstance(atom, str):
        return low.get(atom, 0), high.get(atom)
    least, most = _interval(atom.inner, low, high)
    return (
        0 if least is None else max(0, least // atom.div),
        None if most is None else most // atom.div,
    )


def _swaps(value: PolyForm, within: tuple[tuple[str, Dim], ...], lower: bool, depth: int = 2) -> Iterator[PolyForm]:
    """The formula with a name replaced by a size it is at most, where that gives a bound.

    For a lower bound a name whose terms all have a negative coefficient is
    replaced, for an upper bound one whose terms all have a positive one:
    `n - k` with `k <= n` is at least `n - n`, which is 0. Every other
    atom of such a term is at least 0, so the term only moves one way as
    the name grows. A name inside a division is left alone.
    """
    if depth == 0:
        return
    for who, bound in within:
        if isinstance(bound, AnyDim):
            continue
        signs = {c < 0 for mono, c in value.terms if who in mono}
        if signs != {lower} or _inside_floor(value, who):
            continue
        swapped = forms.substitute(value, {who: bound})
        yield swapped
        yield from _swaps(swapped, within, lower, depth - 1)


def _inside_floor(value: PolyForm, who: str) -> bool:
    return any(isinstance(a, Floor) and who in forms.names(a.inner) for mono, _ in value.terms for a in mono)

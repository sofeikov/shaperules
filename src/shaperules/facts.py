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

A run of axes can be empty as a name can be 0, and a fact says it is not:

    >>> sr.broadcast(("*B",), (1,)).likely
    Known(value=(Run('B'),))
    >>> sr.broadcast(("*B",), (1,), facts=sr.Facts().rank_at_least("B", 1))
    Known(value=(Run('B'),))
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextvars import ContextVar
from math import gcd, lcm
from typing import Any, NoReturn, ParamSpec, TypeVar, cast

from . import _points, _smt, _witness, forms
from ._context import ACTIVE
from ._read import _AxisInt, as_integer
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Run,
    RunNotModelled,
    _integers,
    _run_sizes,
    dim,
    dim_or_int,
    exact_div,
    floordiv,
    fmt,
    fmt_shape,
    names,
    never_negative,
    normalize,
    sym,
)
from .forms import Floor, PolyForm
from .outcome import Unknown

MAX_FACTS = 128
"""The most stated facts one `Facts` object holds."""

_MAX_OTHERS = 8
"""The most alternate substitution maps kept for multi-equation equivalences."""

# How many times the derived bounds are tightened, beside one round for each
# bound: a chain of `n` facts settles in at most `n` rounds. Each round gives
# bounds that are true, so facts that need more keep the bounds they have.
_ROUNDS = 200
_EXCLUDED_CAP = 64
_MOST_STEPS = 8
"""`Facts._between_multiples` tries the common divisor of every two terms where their divisors are no more than this."""

_MOST_MET = 512
"""How many forms one `Facts` keeps the bounds of before it forgets them all."""

_SWAP_WORK = 2**18
"""The most terms `_Swaps` reads for one `Facts`, or for one question to it.

Past it the bounds left out are true but not found, so an answer is weaker and never wrong. The
facts are read in sorted order, so what is left out depends on the facts and on nothing else.
"""
# How many terms read a term of a size built counts for: building one costs about this much more.
_BUILT_COST = 4
_OPERATORS = frozenset("+-*/() ")
_CHECK_UNIQUE: ContextVar[bool] = ContextVar("_CHECK_UNIQUE", default=True)

P = ParamSpec("P")
R = TypeVar("R")


class Contradiction(ValueError):
    """Facts that contradict each other: no assignment of the names keeps to them all.

    A `ValueError`, as `Facts` documents it, of its own kind so that a
    caller who asks whether facts can hold together tells it from an
    argument the facts refuse.
    """


class Facts:
    """Facts about names, which every rule given them uses. Immutable.

    Build one by chaining; each method returns a new object:

        >>> import shaperules as sr
        >>> sr.Facts().at_least("n", 1).at_most("k", "n")
        Facts(n >= 1, k <= n)

    Seven kinds of fact are kept:

    - `name >= c`, for an integer `c`;
    - `name <= c`, for an integer `c`;
    - `name <= size`, for a size over other names, such as the number of
      elements a mask selects from an axis;
    - `name != value`, for an integer or another name;
    - `c` divides `name` (`name % c == 0`), for a positive integer `c`;
    - `name == size`, for an integer, another name, or a formula over other
      names, such as `b == 2*c`;
    - a run has at least `c` axes, for an integer `c`.

    A name whose least and greatest size meet is fixed to that value, two
    names each at most the other are fixed to one another, and a name equal
    to a formula over other names is fixed to that formula; `equal` states
    any of the three. The proofs write a fixed name as its value, as
    `simplify` does, so with `n == 1` the size `n*m` is `m`, and with
    `b == 2*c` the size `b` is `2*c`.

    The bounds the facts imply are worked out when they are stated:
    `k >= 3` and `k <= n` give `n >= 3`, `n != 0` gives `n >= 1`, and
    `n >= 1` with `4` dividing `n` gives `n >= 4`. Facts that contradict
    each other raise `ValueError` then, so a rule is never given an empty
    set of assignments to prove things about.

    A name with no fact may be any size, as without facts.
    """

    __slots__ = (
        "_stated",
        "_low",
        "_high",
        "_within",
        "_raw_within",
        "_rank",
        "_fixed",
        "_others",
        "_aliases",
        "_excluded",
        "_neq",
        "_divisors",
        "_complex_names",
        "_eq_complex_names",
        "_seen",
        "_met",
        "_swaps",
    )

    _stated: tuple[tuple[str, str, Dim], ...]
    _low: dict[str, int]
    _high: dict[str, int]
    _within: tuple[tuple[str, Dim], ...]
    _raw_within: tuple[tuple[str, Dim], ...]
    _rank: dict[str, int]
    _fixed: dict[str, int | PolyForm]
    _others: tuple[tuple[dict[str, int | PolyForm], tuple[tuple[str, Dim], ...]], ...]
    _aliases: dict[str, tuple[str, ...]]
    _excluded: dict[str, frozenset[int]]
    _neq: frozenset[tuple[str, str]]
    _divisors: dict[str, int]
    _complex_names: frozenset[str]
    _eq_complex_names: frozenset[str]
    _seen: _points.Seen
    _met: dict[PolyForm, tuple[int | None, int | None]]
    _swaps: dict[tuple[tuple[str, Dim], ...], _Swaps]

    def __init__(self) -> None:
        self._set(())

    def _set(
        self,
        stated: tuple[tuple[str, str, Dim], ...],
        seen: _points.Seen = None,
        *,
        check_unique: bool | None = None,
    ) -> None:
        stated = tuple(dict.fromkeys(stated))
        if len(stated) > MAX_FACTS:
            raise ValueError(f"a Facts object holds at most {MAX_FACTS} stated facts")
        use_unique = _CHECK_UNIQUE.get() if check_unique is None else check_unique
        # Sorted, each once: equal facts imply the same, whatever the order they were stated in.
        sizes = _smt._canonical(stated)
        low, high, within, excluded, divisors, equations, neq_pairs, complete = _derive(
            sizes, seen, check_unique=use_unique
        )
        dropped: set[tuple[str, PolyForm]] = set()
        fixed = _fixed(low, high, within, equations, excluded, divisors, dropped=dropped)
        if equations or neq_pairs:
            # Two equations can pin a name that neither pinned alone, e.g. `a == b + 1` and `a == 2*b`.
            # Re-derive with any newly pinned integer bounds so bounds, exclusions, pairs and divisors stay in sync.
            extra: list[tuple[str, str, Dim]] = []
            for who, val in fixed.items():
                if isinstance(val, int) and (low.get(who, 0) != val or high.get(who) != val):
                    extra.append((who, ">=", val))
                    extra.append((who, "<=", val))
            if extra:
                low, high, within, excluded, divisors, equations, neq_pairs, complete = _derive(
                    (*sizes, *extra), seen, check_unique=use_unique
                )
                dropped = set()
                fixed = _fixed(low, high, within, equations, excluded, divisors, dropped=dropped)
        raw_within = within
        others: list[tuple[dict[str, int | PolyForm], tuple[tuple[str, Dim], ...]]] = []
        if fixed:
            _check_fixed(within, fixed, low, high, excluded, divisors, neq_pairs)
            for other in _other_values(fixed, _equations(sizes), low, high, within, excluded, divisors, dropped):
                others.append((other, _rewritten(within, other)))
            within = _rewritten(within, fixed)
            if within == raw_within:
                raw_within = within
        pruned_neq: set[tuple[str, str]] = set()
        for a, b in neq_pairs:
            sa = fixed.get(a, forms.atom(a))
            sb = fixed.get(b, forms.atom(b))
            if isinstance(sa, int) and (nb := forms.as_name(sb)) is not None:
                excluded.setdefault(nb, set()).add(sa)
            elif isinstance(sb, int) and (na := forms.as_name(sa)) is not None:
                excluded.setdefault(na, set()).add(sb)
            elif (na := forms.as_name(sa)) is not None and (nb := forms.as_name(sb)) is not None:
                if na == nb:
                    raise Contradiction(f"the facts contradict each other: {a} cannot differ from {b}")
                high_a, high_b = high.get(na), high.get(nb)
                if not (
                    (high_a is not None and high_a < low.get(nb, 0))
                    or (high_b is not None and high_b < low.get(na, 0))
                ):
                    pruned_neq.add((na, nb) if na < nb else (nb, na))
        pruned_excluded: dict[str, frozenset[int]] = {}
        if excluded:
            for who, out in excluded.items():
                lower = low.get(who, 0)
                upper = high.get(who)
                d = divisors.get(who, 1)
                kept = frozenset(v for v in out if lower < v and (upper is None or v < upper) and v % d == 0)
                if kept:
                    pruned_excluded[who] = kept
        pruned_divisors = {who: d for who, d in divisors.items() if d > 1}
        complex_names, eq_complex_names = _complex_names(
            sizes, within, equations, pruned_excluded, pruned_divisors, pruned_neq
        )
        if not complete or dropped:
            eq_complex_names = complex_names
        aliases = _plain_aliases(fixed, others)
        rank: dict[str, int] = {}
        for who, relation, bound in stated:
            if relation == _RANK:
                assert isinstance(bound, int)
                rank[who] = max(rank.get(who, 0), bound)
        object.__setattr__(self, "_stated", stated)
        object.__setattr__(self, "_low", low)
        object.__setattr__(self, "_high", high)
        object.__setattr__(self, "_within", within)
        object.__setattr__(self, "_raw_within", raw_within)
        object.__setattr__(self, "_rank", rank)
        object.__setattr__(self, "_fixed", fixed)
        object.__setattr__(self, "_others", tuple(others))
        object.__setattr__(self, "_aliases", aliases)
        object.__setattr__(self, "_excluded", pruned_excluded)
        object.__setattr__(self, "_neq", frozenset(pruned_neq))
        object.__setattr__(self, "_divisors", pruned_divisors)
        object.__setattr__(self, "_complex_names", complex_names)
        object.__setattr__(self, "_eq_complex_names", eq_complex_names)
        object.__setattr__(self, "_seen", seen)
        object.__setattr__(self, "_met", {})
        # Filled as `bounds` is asked: the `_Swaps` of `_within`, `_raw_within` and each of `_others`.
        object.__setattr__(self, "_swaps", {})
        for who in dict.fromkeys(who for who, _ in within) if fixed else ():
            # `_derive` found each name's bounds as the rules read them, but over the facts as stated:
            # once the fixed names are written as their values, a bound may cancel further.
            # Asked as a size, not as its text, which `parse` refuses for `k#1`.
            least, most = self.bounds(forms.atom(who))
            if least is not None and most is not None and most < least:
                raise Contradiction(
                    f"the facts contradict each other: {who} would be at least {least} and at most {most}"
                )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Facts are immutable: at_least and at_most return a new object")

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        # Pickled as the facts stated; what they imply is worked out again.
        return forms.pickled(_stated, (self._stated,), again=_restated)

    def __copy__(self) -> Facts:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> Facts:
        return self

    def _with(self, *facts: tuple[str, str, Dim]) -> Facts:
        added = tuple(dict.fromkeys(fact for fact in facts if fact not in self._stated))
        if not added:
            return self
        out = object.__new__(Facts)
        out._set((*self._stated, *added), _points.narrowed(self._seen, added))
        return out

    def at_least(self, name: DimLike, bound: _AxisInt) -> Facts:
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
        bound = as_integer(bound)  # type: ignore[assignment]
        if type(bound) is not int:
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
        bound = as_integer(bound)  # type: ignore[assignment]
        size = _size(bound) if type(bound) is not int else bound
        if isinstance(size, AnyDim):
            raise ValueError("a bound cannot be ANY")
        if isinstance(size, PolyForm) and who in names(size):
            raise ValueError(f"a fact cannot bound {who} by itself: {who} <= {fmt(size)}")
        return self._with((who, "<=", size))

    def equal(self, name: DimLike, value: DimLike) -> Facts:
        """These facts and `name == value`.

        A name fixed to an integer is `at_least` and `at_most` it, a name
        fixed to another name is `at_most` it both ways, and a name fixed
        to a formula over other names is written as that formula in every
        proof, as `simplify` writes it: with `n == 1`, `n*m` is `m`, with
        `n == m`, `n - m` is 0, and with `b == 2*c`, `b` is `2*c`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            value: An integer, another name, or a formula over other names.

        Returns:
            A new `Facts`.

        Raises:
            TypeError: When `value` is not an integer or a formula, a bool
                among them.
            ValueError: When `name` is not one name, when `value` is `ANY`
                or mentions `name` inside a formula, or when the facts
                contradict each other.
        """
        who = _name(name)
        value = as_integer(value)  # type: ignore[assignment]
        if type(value) is str or type(value) is PolyForm:
            # Text is read as `dim` reads it: `"3"` is the integer 3, not a name.
            value = _size(value)
        if isinstance(value, AnyDim):
            raise ValueError("a fact cannot fix a name to ANY")
        if type(value) is int:
            return self._with((who, ">=", value), (who, "<=", value))
        if type(value) is not PolyForm:
            raise TypeError(f"a size is an integer or a formula, not {type(value).__name__}")
        other = forms.as_name(value)
        if other is not None:
            if who == other:
                return self
            # Each name passed on as a size, not as its text, which `parse` refuses for `k#1` or `if`.
            mine, theirs = forms.atom(who), forms.atom(other)
            return self._with((who, "<=", theirs), (other, "<=", mine))
        if who in forms.names(value):
            raise ValueError(f"a fact cannot fix {who} in terms of itself: {who} == {fmt(value)}")
        return self._with((who, "==", value))

    def not_equal(self, name: DimLike, value: DimLike) -> Facts:
        """These facts and `name != value`.

        For an integer `value`, `name != 0` is stored as the bound
        `name >= 1`, since a name is never negative, and a negative `value`
        changes nothing. With bounds that meet an excluded value, the bound
        tightens past it: `n >= 1` and `n != 1` give `n >= 2`.

        For another name, the pair is stored in alphabetical order so
        `not_equal("n", "m")` and `not_equal("m", "n")` are equal.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            value: An integer or another name.

        Returns:
            A new `Facts`.

        Raises:
            TypeError: When `value` is not an integer or a name, a bool
                among them.
            ValueError: When `name` is not one name, when `value` is `ANY`
                or a compound formula, or when the facts contradict each
                other (`n != n` raises `Contradiction`).
        """
        who = _name(name)
        value = as_integer(value)  # type: ignore[assignment]
        if type(value) is str or type(value) is PolyForm:
            value = _size(value)
        if isinstance(value, AnyDim):
            raise ValueError("a fact cannot compare a name with ANY")
        if type(value) is int:
            if value < 0:
                return self
            if value == 0:
                return self._with((who, ">=", 1))
            return self._with((who, "!=", value))
        if type(value) is not PolyForm:
            raise TypeError(f"an excluded value is an integer or one name, not {value!r}")
        other = forms.as_name(value)
        if other is None:
            raise ValueError(f"not_equal takes an integer or one name, not {fmt(value)}")
        if who == other:
            raise Contradiction(f"the facts contradict each other: {who} cannot differ from itself")
        a, b = (who, other) if who < other else (other, who)
        return self._with((a, "!=", forms.atom(b)))

    def multiple_of(self, name: DimLike, divisor: _AxisInt) -> Facts:
        """These facts and "`divisor` divides `name`", `name % divisor == 0`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            divisor: A positive integer.

        Returns:
            A new `Facts`.

        Raises:
            TypeError: When `divisor` is not an integer, a bool among them.
            ValueError: When `name` is not one name, `divisor` is not
                positive, or the facts contradict each other.
        """
        who = _name(name)
        divisor = as_integer(divisor)  # type: ignore[assignment]
        if type(divisor) is not int:
            raise TypeError(f"a divisor is an integer, not {divisor!r}")
        if divisor <= 0:
            raise ValueError(f"the divisor must be positive: {divisor}")
        if divisor == 1:
            return self
        return self._with((who, _DIVIDES, divisor))

    def simplify(self, size: DimLike) -> Dim:
        """A size with each name the facts fix written as its value.

        A name is fixed to an integer when its least and greatest size are
        that integer, `at_least(n, 1).at_most(n, 1)`, and to another name
        when each is at most the other. Names fixed to one another are all
        written as the first of them in alphabetical order.

            >>> import shaperules as sr
            >>> sr.fmt(sr.Facts().equal("n", 1).simplify("n*m + n"))
            'm+1'
            >>> sr.fmt(sr.Facts().equal("n", "m").simplify("n - m + k"))
            'k'

        Args:
            size: A size or a formula.

        Returns:
            The size, an integer once no name is left.
        """
        value = dim(size) if not isinstance(size, int) or isinstance(size, bool) else size
        return self._written((value,), self._fixed)[0]

    def _written(self, sizes: tuple[Dim, ...], values: Mapping[str, int | PolyForm]) -> tuple[Dim, ...]:
        """The sizes with each name written as its value."""
        if not values:
            return sizes
        return tuple(
            (ANY if (out := forms.substitute_bounded(d, values)) is None else normalize(out))
            if isinstance(d, PolyForm)
            else d
            for d in sizes
        )

    def _ways(self, *sizes: Dim) -> tuple[tuple[Dim, ...], ...]:
        """The sizes as `simplify` writes them, and as each other value of a name two equations fix writes them."""
        if not self._fixed:
            return (sizes,)
        ways = [self._written(sizes, values) for values in (self._fixed, *(other for other, _ in self._others))]
        return tuple(dict.fromkeys(ways))

    def _prefer_aliases(self, value: PolyForm, allowed: Collection[str]) -> Dim:
        """Rewrite foreign plain-name aliases in `value` to the first equivalent name in `allowed`."""
        if not self._aliases:
            return value
        repl: dict[str, int | PolyForm] = {}
        for name in forms.names(value):
            if name in allowed:
                continue
            group = self._aliases.get(name)
            if group is None:
                continue
            for cand in group:
                if cand in allowed:
                    repl[name] = forms.atom(cand)
                    break
        if not repl:
            return value
        out = forms.substitute_bounded(value, repl)
        return value if out is None else normalize(out)

    def express_in(
        self,
        value: DimLike,
        allowed: Collection[str],
        *,
        nonneg: bool = False,
        allow_floor: bool = False,
    ) -> Dim:
        """Rewrite `value` into names from `allowed` using equalities in these facts.

        Applies cached plain-name alias groups first, then tries direct
        equation matching and linear inversion over the equality maps in
        these facts. Returns `value` (with any plain-name aliases replaced)
        when no expression in `allowed` is found.

        Args:
            value: A size or formula to project.
            allowed: Names permitted in the rewritten result.
            nonneg: When True, accept only results proven non-negative under
                these facts.
            allow_floor: When True, allow floor-division inversions such as
                `k -> m // 2` from `m == 2*k` when no floor-free rewrite is
                found.

        Returns:
            An equivalent size in `allowed` when found, otherwise `value`
            with any plain-name aliases resolved.
        """
        cur: Dim = (
            value
            if type(value) is int or type(value) is PolyForm or type(value) is AnyDim
            else dim_or_int(value)
        )
        if not self._fixed or isinstance(cur, (int, AnyDim)):
            return cur
        allowed_set = allowed if isinstance(allowed, (set, frozenset)) else frozenset(allowed)
        if set(forms.names(cur)) <= allowed_set:
            return cur
        aliased = self._prefer_aliases(cur, allowed_set)
        if isinstance(aliased, (int, AnyDim)) or set(forms.names(aliased)) <= allowed_set:
            return aliased

        def _valid(cand: Dim) -> bool:
            if isinstance(cand, AnyDim):
                return False
            if isinstance(cand, int):
                return not nonneg or cand >= 0
            if not (set(forms.names(cand)) <= allowed_set and forms.within(cand)):
                return False
            return not nonneg or never_negative(cand, self)

        maps = (self._fixed, *(other for other, _ in self._others))
        best_floor: Dim | None = None
        for mapping in maps:
            if not mapping:
                continue
            items = sorted(mapping.items())
            cur_map: Dim = aliased
            max_steps = sum(1 for n in forms.names(cur_map) if n not in allowed_set)
            for _ in range(max_steps):
                if isinstance(cur_map, (int, AnyDim)):
                    break
                cur_missing = {n for n in forms.names(cur_map) if n not in allowed_set}
                if not cur_missing:
                    break
                n_missing = len(cur_missing)
                exact_step: Dim | None = None
                floor_step: Dim | None = None
                for who, expr in items:
                    if not isinstance(expr, PolyForm):
                        continue
                    rewritten = self._prefer_aliases(expr, allowed_set)
                    if not isinstance(rewritten, PolyForm):
                        continue
                    if who not in allowed_set:
                        if who in cur_missing:
                            subbed = forms.substitute_bounded(cur_map, {who: rewritten})
                            if subbed is not None:
                                cand = normalize(subbed)
                                if _valid(cand):
                                    return cand
                                if (
                                    exact_step is None
                                    and not isinstance(cand, (int, AnyDim))
                                    and sum(1 for n in forms.names(cand) if n not in allowed_set) < n_missing
                                ):
                                    exact_step = cand
                        continue
                    if cur_map == rewritten:
                        cand = forms.atom(who)
                        if _valid(cand):
                            return cand
                    q = exact_div(cur_map, rewritten)
                    if q is not None and not isinstance(q, AnyDim) and set(forms.names(q)) <= allowed_set:
                        q_poly = forms.const(q) if isinstance(q, int) else q
                        prod_cand = forms._mul_bounded(forms.atom(who), q_poly, forms.MAX_TERMS)
                        if prod_cand is not None:
                            cand = normalize(prod_cand)
                            if _valid(cand):
                                return cand
                    diff_poly = forms.sub(cur_map, rewritten)
                    if forms.within(diff_poly) and set(forms.names(diff_poly)) <= allowed_set:
                        cand = normalize(forms.add(forms.atom(who), diff_poly))
                        if _valid(cand):
                            return cand
                    if allow_floor and best_floor is None:
                        q_rev = exact_div(rewritten, cur_map)
                        if isinstance(q_rev, int) and q_rev > 1:
                            cand = floordiv(forms.atom(who), q_rev)
                            if _valid(cand):
                                best_floor = cand
                    linear = _linear_in_one(rewritten, allowed_set)
                    if linear is None:
                        continue
                    x, a, b = linear
                    if x not in cur_missing:
                        continue
                    a_pos = a if a > 0 else -a
                    rhs_poly = forms.sub(forms.atom(who), b) if a > 0 else forms.sub(b, forms.atom(who))
                    rhs_dim = normalize(rhs_poly)
                    if isinstance(rhs_dim, AnyDim):
                        continue
                    if a_pos == 1:
                        subbed = forms.substitute_bounded(cur_map, {x: rhs_dim})
                        if subbed is not None:
                            cand = normalize(subbed)
                            if _valid(cand):
                                return cand
                            if (
                                exact_step is None
                                and not isinstance(cand, (int, AnyDim))
                                and sum(1 for n in forms.names(cand) if n not in allowed_set) < n_missing
                            ):
                                exact_step = cand
                    else:
                        if cur_map._depth == 0:
                            scaled_cand = _invert_linear_exact(cur_map, x, a_pos, rhs_poly)
                            if scaled_cand is not None:
                                if _valid(scaled_cand):
                                    return scaled_cand
                                if (
                                    exact_step is None
                                    and not isinstance(scaled_cand, (int, AnyDim))
                                    and sum(1 for n in forms.names(scaled_cand) if n not in allowed_set) < n_missing
                                ):
                                    exact_step = scaled_cand
                        if allow_floor:
                            q_dim = floordiv(rhs_dim, a_pos)
                            if not isinstance(q_dim, AnyDim):
                                subbed = forms.substitute_bounded(cur_map, {x: q_dim})
                                if subbed is not None:
                                    cand = normalize(subbed)
                                    if _valid(cand):
                                        if best_floor is None:
                                            best_floor = cand
                                    elif (
                                        floor_step is None
                                        and not isinstance(cand, (int, AnyDim))
                                        and sum(1 for n in forms.names(cand) if n not in allowed_set) < n_missing
                                    ):
                                        floor_step = cand
                if exact_step is not None:
                    cur_map = exact_step
                elif floor_step is not None:
                    cur_map = floor_step
                else:
                    break
        return best_floor if best_floor is not None else aliased

    def rank_at_least(self, run: str | Run, bound: _AxisInt) -> Facts:
        """These facts and "the run has at least `bound` axes".

        A run can be empty, as a name can be 0, so `broadcast(("*B",),
        (1,))` is `(*B,)` only when `B` has an axis. This fact makes it a
        proof.

        Args:
            run: The run: its name, `"B"` or `"*B"`, or a named `Run`.
            bound: A non-negative integer.

        Returns:
            A new `Facts`.

        Raises:
            ValueError: When `run` is not one named run, or `bound` is negative.
        """
        bound = as_integer(bound)  # type: ignore[assignment]
        if type(bound) is not int:
            raise TypeError(f"a rank is an integer, not {bound!r}")
        if bound < 0:
            raise ValueError(f"a rank is not negative: {bound}")
        return self._with((_run_name(run), _RANK, bound))

    def rank_low(self, run: str | Run) -> int:
        """The fewest axes the facts allow a run.

        Args:
            run: The run, as `rank_at_least` takes it.

        Returns:
            The bound, 0 for a run with no fact.
        """
        return self._rank.get(_run_name(run), 0)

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
        can be negative. A form is read as it is, however many terms it
        holds: the difference of two sizes may hold more than
        `forms.MAX_TERMS`, past which a size is `ANY`.

        Args:
            size: A size or a formula.

        Returns:
            `(least, greatest)`, either None where the facts give no bound.
            A bound holds for every assignment the facts allow; it need not
            be reached.
        """
        if type(size) is PolyForm or (isinstance(size, int) and not isinstance(size, bool)):
            value: Dim | int = size
        else:
            value = dim(size)
        if not self._within or not isinstance(value, PolyForm):
            return self._bounded(value)
        # Facts such as `n <= m-k` are put into a form in many ways, and a rule asks about one form again and again.
        found = self._met.get(value)
        if found is None:
            found = self._bounded(value)
            if len(self._met) >= _MOST_MET:
                self._met.clear()
            self._met[value] = found
        return found

    def _bounded(self, value: Dim) -> tuple[int | None, int | None]:
        """`bounds`, worked out."""
        if not self._fixed:
            return self._bounds(value, {}, self._within)
        low, high = self._bounds(value, self._fixed, self._within)
        for fixed, within in self._others:
            # With `d == 64*g` and `d == h*w`, only `h*w` in place of `d` shows that `b*d - b*h*w` is 0.
            other_low, other_high = self._bounds(value, fixed, within)
            if other_low is not None and (low is None or other_low > low):
                low = other_low
            if other_high is not None and (high is None or other_high < high):
                high = other_high
        if (
            isinstance(value, PolyForm)
            and (low is None or high is None or low < high)
            and (
                bool(self._others)
                or self._raw_within is not self._within
                or any(n in self._fixed for n in forms.names(value))
            )
        ):
            # Also bound the original form before substitution so a formula substitution
            # (such as `n == m - 1`, `n == a*b`, or `k == 2*a` with `k <= n`) never weakens
            # an interval, quadratic, swap, or division bound on the original names (#224, #461).
            orig_low, orig_high = self._bounds(value, {}, self._raw_within)
            if orig_low is not None and (low is None or orig_low > low):
                low = orig_low
            if orig_high is not None and (high is None or orig_high < high):
                high = orig_high
        return low, high

    def _bounds(
        self,
        value: Dim,
        fixed: Mapping[str, int | PolyForm],
        within: tuple[tuple[str, Dim], ...],
        *,
        want_low: bool = True,
        want_high: bool = True,
    ) -> tuple[int | None, int | None]:
        """`bounds`, with the names written as `fixed` has them and `within` the facts `name <= size` over the rest."""
        if fixed and isinstance(value, PolyForm):
            # The names the facts fix are written as their values first:
            # with n == 1 an interval cannot see that n*m - m is 0.
            sub = forms.substitute_bounded(value, fixed, max_terms=max(forms.MAX_TERMS, len(value.terms)))
            if sub is not None:
                value = sub
                fixed = {}
        low, high, divided = _interval(value, self._low, self._high)
        if isinstance(value, PolyForm) and value._depth == 0:
            quad = forms._univariate_quadratic(value)
            if quad is not None:
                q_low, q_high = forms._quadratic_bounds(
                    quad[1], quad[2], quad[3], self._low.get(quad[0], 0), self._high.get(quad[0])
                )
                if q_low is not None and (low is None or q_low > low):
                    low = q_low
                if q_high is not None and (high is None or q_high < high):
                    high = q_high
            else:
                max_deg = 0
                has_pos = has_neg = has_pos_sq = has_neg_sq = False
                for m, c in value.terms:
                    deg = len(m)
                    if deg > 2:
                        max_deg = deg
                        break
                    if deg:
                        if deg > max_deg:
                            max_deg = deg
                        if c > 0:
                            has_pos = True
                            if deg == 2 and m[0] == m[1]:
                                has_pos_sq = True
                        else:
                            has_neg = True
                            if deg == 2 and m[0] == m[1]:
                                has_neg_sq = True
                if max_deg == 2:
                    if want_low and has_neg and has_pos_sq:
                        q_low = forms._quadratic_lower_bound(value)
                        if q_low is not None and (low is None or q_low > low):
                            low = q_low
                    if want_high and has_pos and has_neg_sq:
                        neg_low = forms._quadratic_lower_bound(forms.neg(value))
                        if neg_low is not None and (high is None or -neg_low < high):
                            high = -neg_low
        if isinstance(value, PolyForm) and within:
            swaps = self._swaps.get(within)
            if swaps is None:
                swaps = self._swaps[within] = _Swaps(within, self._low, self._high)
            if swaps.reads(value):
                if want_low:
                    found = swaps.asked(forms.neg(value))
                    if found is not None and (low is None or -found > low):
                        low = -found
                if want_high:
                    found = swaps.asked(value)
                    if found is not None and (high is None or found < high):
                        high = found
        if divided and isinstance(value, PolyForm) and _mixed(value, within):
            # The interval bounds a division by itself, and gives a weak or missing bound
            # for `n - n//2`, where `n` and `n//2` each grow: with the division relaxed to
            # its range it is at least `(2*n - n)/2` and at most `(2*n - n + 1)/2`.
            if want_low and (relaxed := forms.relaxed(value, upper=False)) is not None:
                looser, times = relaxed
                least = self._bounds(looser, fixed, within, want_high=False)[0]
                if least is not None:
                    r_low = -(-least // times)
                    if low is None or r_low > low:
                        low = r_low
            if want_high and (relaxed := forms.relaxed(value, upper=True)) is not None:
                looser, times = relaxed
                most = self._bounds(looser, fixed, within, want_low=False)[1]
                if most is not None:
                    r_high = most // times
                    if high is None or r_high < high:
                        high = r_high
        return low, high

    def holds(
        self, sizes: Mapping[str, int] | Mapping[DimLike, int], runs: Mapping[str, Sequence[object]] | None = None
    ) -> bool:
        """Whether an assignment of sizes satisfies the facts.

        Each name given must keep to the bounds the facts imply for it, and
        each fact whose names are all given must hold. A fact about a name
        the assignment leaves out is not checked.

        Args:
            sizes: A size for each name, as `shaperules.dims.substitute`
                takes them: an integer, not negative.
            runs: The sizes of each run, by name, whose number of axes is
                checked against the facts about it. None checks none.

        Returns:
            True when no fact is broken.

        Raises:
            TypeError: When `sizes` or `runs` is not a mapping, a run's
                sizes are not a sequence (a text or bytes among them), or a
                size is not an integer, a bool among them.
            ValueError: When a size is negative, a name given is a formula,
                a run's name is not one (the run `*B` is named `"B"`), or two
                spellings of one run name are given two sizes.
        """
        sizes = _integers(sizes)
        if runs is not None and not isinstance(runs, Mapping):
            raise TypeError(f"runs is a mapping from names to sizes, not {type(runs).__name__}")
        for who, axes in _run_sizes(runs or {}).items():
            if len(axes) < self._rank.get(who, 0):
                return False
        for who, value in sizes.items():
            high = self._high.get(who)
            if value < self._low.get(who, 0) or (high is not None and value > high):
                return False
            if self._excluded and value in self._excluded.get(who, ()):
                return False
            if self._divisors and value % self._divisors.get(who, 1) != 0:
                return False
        if self._neq:
            rep_vals: dict[str, int] = {}
            for who, value in sizes.items():
                mapped = self._fixed.get(who)
                if mapped is None:
                    rep: str | None = who
                elif isinstance(mapped, PolyForm):
                    rep = forms.as_name(mapped)
                else:
                    rep = None
                if rep is not None:
                    if rep in rep_vals and rep_vals[rep] != value:
                        return False
                    rep_vals[rep] = value
            for a, b in self._neq:
                if a in rep_vals and b in rep_vals and rep_vals[a] == rep_vals[b]:
                    return False
        for who, relation, bound in self._stated:
            if relation == _RANK or who not in sizes:
                continue
            if relation == _DIVIDES:
                assert isinstance(bound, int)
                if sizes[who] % bound != 0:
                    return False
                continue
            if relation == "!=":
                if isinstance(bound, int):
                    if sizes[who] == bound:
                        return False
                else:
                    other = forms.as_name(bound)
                    if other is not None and other in sizes and sizes[who] == sizes[other]:
                        return False
                continue
            if isinstance(bound, int):
                value = bound
            elif isinstance(bound, AnyDim) or any(n not in sizes for n in names(bound)):
                continue
            else:
                value = forms.evaluate(bound, sizes)
            if not _witness.compared(sizes[who], relation, value):
                return False
        return True

    def consistent_with(self, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> bool:
        """Whether a partial assignment of sizes is consistent with these facts under bound propagation.

        Checks `holds(sizes)` and propagates the fixed values through
        remaining `<=`, `==`, `!=`, divisor, and excluded-value facts without
        running SMT. Returns False when propagation finds a contradiction, and
        True when no contradiction is found.

        Args:
            sizes: A non-negative integer size for each assigned name.

        Returns:
            True when no propagation conflict is found, False otherwise.

        Raises:
            TypeError: When `sizes` is not a mapping or a size is not an integer.
            ValueError: When a size is negative or a name is invalid.
        """
        partial = _integers(sizes)
        if not partial:
            return True
        extended = dict(partial)
        if self._fixed:
            for who, val in self._fixed.items():
                if isinstance(val, int):
                    if who in extended:
                        if extended[who] != val:
                            return False
                    else:
                        extended[who] = val
                elif all(n in extended for n in forms.names(val)):
                    v = forms.evaluate(val, extended)
                    if v < 0:
                        return False
                    if who in extended:
                        if extended[who] != v:
                            return False
                    else:
                        extended[who] = v
        if not self.holds(extended):
            return False
        for who, bound in self._raw_within:
            if who not in extended:
                continue
            if isinstance(bound, int):
                if extended[who] > bound:
                    return False
            elif isinstance(bound, PolyForm) and all(n in extended for n in forms.names(bound)):
                if extended[who] > forms.evaluate(bound, extended):
                    return False
        if not self._stated:
            return True
        rel_within: list[tuple[str, Dim]] = []
        rel_eqs: list[tuple[str, PolyForm]] = []
        rel_neq: list[tuple[str, str]] = []
        seen_within: set[tuple[str, Dim]] = set()
        for who, rel, bound in self._stated:
            if rel == "<=":
                b_names = forms.names(bound) if isinstance(bound, PolyForm) else ()
                if who not in extended or any(n not in extended for n in b_names):
                    if (who, bound) not in seen_within:
                        seen_within.add((who, bound))
                        rel_within.append((who, bound))
            elif rel == "==" and isinstance(bound, PolyForm):
                b_names = forms.names(bound)
                if who not in extended or any(n not in extended for n in b_names):
                    rel_eqs.append((who, bound))
                    if (who, bound) not in seen_within:
                        seen_within.add((who, bound))
                        rel_within.append((who, bound))
            elif rel == "!=" and isinstance(bound, PolyForm):
                other = forms.as_name(bound)
                if other is not None and (who not in extended or other not in extended):
                    rel_neq.append((who, other) if who < other else (other, who))
        for who, bound in self._raw_within:
            if isinstance(bound, AnyDim):
                continue
            b_names = forms.names(bound) if isinstance(bound, PolyForm) else ()
            if (who not in extended or any(n not in extended for n in b_names)) and (who, bound) not in seen_within:
                seen_within.add((who, bound))
                rel_within.append((who, bound))
        if not rel_within and not rel_eqs and not rel_neq:
            return True
        reached = set(extended)
        while True:
            added = False
            for who, bound in rel_within:
                b_names = forms.names(bound) if isinstance(bound, PolyForm) else ()
                if who in reached or any(n in reached for n in b_names):
                    if who not in reached:
                        reached.add(who)
                        added = True
                    for n in b_names:
                        if n not in reached:
                            reached.add(n)
                            added = True
            for a, b in rel_neq:
                if a in reached or b in reached:
                    if a not in reached:
                        reached.add(a)
                        added = True
                    if b not in reached:
                        reached.add(b)
                        added = True
            if not added:
                break
        active_within = [
            (who, bound)
            for who, bound in rel_within
            if who in reached and (not isinstance(bound, PolyForm) or all(n in reached for n in forms.names(bound)))
        ]
        active_eqs = [
            (who, expr)
            for who, expr in rel_eqs
            if who in reached and all(n in reached for n in forms.names(expr))
        ]
        active_neq = [(a, b) for a, b in rel_neq if a in reached and b in reached]
        if not active_within and not active_eqs and not active_neq:
            return True
        lo: dict[str, int] = {n: extended[n] if n in extended else self._low.get(n, 0) for n in reached}
        hi: dict[str, int] = {n: extended[n] for n in extended}
        for n in reached:
            if n not in hi and n in self._high:
                hi[n] = self._high[n]
        excluded: dict[str, set[int]] = {n: set(self._excluded[n]) for n in reached if n in self._excluded}
        divisors: dict[str, int] = {n: self._divisors[n] for n in reached if n in self._divisors}
        plain = {(who, target) for who, bound in active_within if (target := forms.as_name(bound)) is not None}
        plain_eq = tuple(sorted((a, b) for a, b in plain if a < b and (b, a) in plain))
        max_bits = max((v.bit_length() for v in extended.values()), default=64)
        low_cap = max(64, max_bits) + 256
        div_cap = max((d.bit_length() for d in divisors.values()), default=0) + 128
        excl_cap = sum(len(s) for s in excluded.values()) + len(active_neq) + _EXCLUDED_CAP
        try:
            _propagate_bounds(
                active_within,
                active_eqs,
                active_neq,
                plain,
                plain_eq,
                lo,
                hi,
                excluded,
                divisors,
                rounds=len(active_within) + len(active_neq) + 2,
                low_cap=low_cap,
                div_cap=div_cap,
                excl_cap=excl_cap,
                substitute_pinned=True,
            )
        except Contradiction:
            return False
        return True

    def _name_domain(self, name: str) -> tuple[int, int | None, int, frozenset[int]]:
        """The derived `(low, high, divisor, excluded)` domain for one raw atom name."""
        return (
            self._low.get(name, 0),
            self._high.get(name),
            self._divisors.get(name, 1),
            self._excluded.get(name, frozenset()),
        )

    def _congruence(self, size: Dim) -> tuple[int, int]:
        """Return `(mod, rem)` such that `size ≡ rem (mod mod)` holds under these facts."""
        if not isinstance(size, PolyForm):
            return 1, 0
        candidates: list[PolyForm] = [size]
        if self._fixed:
            simplified = self.simplify(size)
            if isinstance(simplified, PolyForm) and simplified != size:
                candidates.append(simplified)
        m, r = 1, 0
        for form in candidates:
            step = _form_divisor(form, self._divisors)
            if step > 1:
                m, r = _combine_congruence(m, r, step, forms.constant(form) % step)
        return m, r

    def _capped_forms(self, names_in: Collection[str]) -> list[tuple[PolyForm, int]]:
        """Fixed formulas over `names_in` paired with the derived upper bound of their LHS name."""
        if not self._fixed or not self._high:
            return []
        allowed = names_in if isinstance(names_in, (set, frozenset)) else frozenset(names_in)
        out: list[tuple[PolyForm, int]] = []
        for who, val in self._fixed.items():
            who_high = self._high.get(who)
            if who_high is not None and isinstance(val, PolyForm):
                v_names = set(forms.names(val))
                if v_names and v_names <= allowed:
                    out.append((val, who_high))
        return out

    def _step(self, form: PolyForm) -> int:
        """The gcd of the guaranteed multiples of `form`'s non-constant terms under `_divisors`."""
        return _form_divisor(form, self._divisors)

    def _excludes_name(self, name: str, value: int) -> bool:
        """Whether `_excluded` or `_divisors` alone proves `name != value`."""
        return (bool(self._excluded) and value in self._excluded.get(name, ())) or (
            bool(self._divisors) and value % self._divisors.get(name, 1) != 0
        )

    def _excludes_zero(self, diff: PolyForm) -> bool:
        """Whether `_divisors`, `_excluded` or the bounds between two multiples prove `diff != 0`."""
        if self._divisors:
            step = _form_divisor(diff, self._divisors)
            if step > 1 and forms.constant(diff) % step != 0:
                return True
        if self._excluded:
            linear = forms.as_linear(diff)
            if linear is not None:
                name, coeff, const = linear
                if const % coeff == 0 and -const // coeff in self._excluded.get(name, ()):
                    return True
        return self._between_multiples(diff)

    def _between_multiples(self, diff: PolyForm) -> bool:
        """Whether an integer divides some terms of `diff` and no value within the bounds of the others.

        `k - 8*g` is not 0 for `2 <= k <= 7`: no multiple of 8 lies there. The constant counts with the others.
        """
        if not self._high and not self._within:
            return False
        steps = [_form_divisor(PolyForm((term,)), self._divisors) for term in diff.terms]
        tried = set(steps)
        if len(tried) <= _MOST_STEPS:
            tried |= {gcd(a, b) for a in tried for b in tried}
        # A constant has the step 0, which every integer divides: it is put with the others by hand.
        for step in sorted(tried - {0, 1}, reverse=True):
            others = [term for term, own in zip(diff.terms, steps, strict=True) if own % step]
            if not others or len(others) == len(steps):
                continue
            if not self._within and None in _interval(PolyForm(tuple(others)), self._low, self._high)[:2]:
                continue
            others.extend(term for term in diff.terms if not term[0])
            low, high = self.bounds(PolyForm(tuple(others)))
            if low is not None and high is not None and high // step * step < low:
                return True
        return False

    def _divisor_subs(self, polys: Sequence[PolyForm], *, minimal: bool) -> dict[str, PolyForm]:
        """Build `name -> step * (name // step)` substitutions implied by `_divisors` for `Floor` names."""
        if not self._divisors:
            return {}
        found: dict[str, set[int]] = {}
        seen_floors: set[Floor] = set()
        stack: list[PolyForm] = list(polys)
        while stack:
            poly = stack.pop()
            if poly._depth == 0:
                continue
            for mono, _ in poly.terms:
                for atom in mono:
                    if isinstance(atom, Floor) and atom not in seen_floors:
                        seen_floors.add(atom)
                        for name in forms.names(atom.inner):
                            if self._divisors.get(name, 1) > 1:
                                found.setdefault(name, set()).add(atom.div)
                        stack.append(atom.inner)
        subs: dict[str, PolyForm] = {}
        for name, seen_divs in found.items():
            fact_div = self._divisors[name]
            if minimal:
                matching = [div for div in seen_divs if fact_div % div == 0]
                if not matching:
                    continue
                step = lcm(*matching)
            else:
                step = fact_div
            subs[name] = forms.scale(forms.floor_div(forms.atom(name), step), step)
        return subs

    def _divisor_subs_for(self, polys: Sequence[PolyForm], *, divisor: int | None = None) -> dict[str, PolyForm]:
        """Build `name -> step * (name // step)` substitutions for `_divisors` names in `polys`."""
        if not self._divisors:
            return {}
        subs: dict[str, PolyForm] = {}
        for poly in polys:
            for name in forms.names(poly):
                if name in subs:
                    continue
                fact_div = self._divisors.get(name, 1)
                if divisor is not None:
                    if fact_div % divisor == 0:
                        subs[name] = forms.scale(forms.floor_div(forms.atom(name), divisor), divisor)
                elif fact_div > 1:
                    subs[name] = forms.scale(forms.floor_div(forms.atom(name), fact_div), fact_div)
        return subs

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Facts) and set(self._stated) == set(other._stated)

    def __hash__(self) -> int:
        return hash(frozenset(self._stated))

    def __repr__(self) -> str:
        listing = ", ".join(
            f"len(*{who}) >= {fmt(bound)}"
            if relation == _RANK
            else f"{who} % {bound} == 0"
            if relation == _DIVIDES
            else f"{who} {relation} {fmt(bound)}"
            for who, relation, bound in self._stated
        )
        return f"Facts({listing})"


def _stated(
    stated: tuple[tuple[str, str, Dim], ...],
    seen: _points.Seen = None,
    *,
    check_unique: bool | None = None,
) -> Facts:
    """The facts that state these, as a pickled `Facts` is read back. `seen` are points at which they hold."""
    out = object.__new__(Facts)
    out._set(stated, seen, check_unique=check_unique)
    return out


def _restated(stated: tuple[tuple[str, str, Dim], ...]) -> Facts:
    """`_stated`, for names that may sort in another order than when the facts were stated: see `not_equal`."""
    return _stated(tuple(
        (other, relation, forms.atom(who))
        if relation == "!=" and (other := forms.as_name(bound)) is not None and other < who
        else (who, relation, bound)
        for who, relation, bound in stated
    ))


def _with_points(facts: Facts, seen: _points.Seen) -> Facts:
    """The same facts with points at which they hold: the checks try these before Z3."""
    out = object.__new__(Facts)
    for slot in Facts.__slots__:
        object.__setattr__(out, slot, getattr(facts, slot))
    object.__setattr__(out, "_seen", seen)
    return out


def uses_facts(function: Callable[P, R]) -> Callable[P, R]:
    """Make a rule's `facts=` keyword the facts its size checks read, for the call.

    For a client that writes a rule of its own on the checks of
    `shaperules.dims`: give the function a keyword `facts: Facts | None =
    None` and decorate it. Rules it calls get the same facts.

    A rule that reads its shapes with `dims.ranked` answers `Unknown` for a
    shape with a run of axes, in place of the `RunNotModelled` raised.
    """

    @functools.wraps(function)
    def rule(*args: P.args, **kwargs: P.kwargs) -> R:
        facts = kwargs.get("facts")
        try:
            if facts is None:
                return function(*args, **kwargs)
            if not isinstance(facts, Facts):
                raise TypeError(f"facts must be a Facts object, not {facts!r}")
            token = ACTIVE.set(facts)
            try:
                return function(*args, **kwargs)
            finally:
                ACTIVE.reset(token)
        except RunNotModelled as met:
            return cast(R, _not_yet(function.__name__, met))

    return rule


def _given(facts: Facts | None, function: Callable[..., R], *args: object) -> R:
    """Call a function with the facts set, for a rule that is not decorated."""
    try:
        if facts is None:
            return function(*args)
        if not isinstance(facts, Facts):
            raise TypeError(f"facts must be a Facts object, not {facts!r}")
        token = ACTIVE.set(facts)
        try:
            return function(*args)
        finally:
            ACTIVE.reset(token)
    except RunNotModelled as met:
        return cast(R, _not_yet(function.__name__.removeprefix("general_"), met))


def _not_yet(rule: str, met: RunNotModelled) -> Unknown[object]:
    """The answer of a rule that has not learned runs, for a shape with one."""
    return Unknown(f"{rule} does not take a run of axes yet: {fmt_shape(met.shape)}")


_RANK = "rank>="
_DIVIDES = "%"


def _run_name(value: str | Run) -> str:
    """The one named run a fact is about."""
    if isinstance(value, Run):
        if value.name is None:
            raise ValueError("a fact is about a named run, not ANY_RUN")
        return value.name
    if isinstance(value, str):
        text = value.strip().removeprefix("*").strip()
        if text and text != "?" and not any(ch.isspace() for ch in text):
            # In NFKC form, as `Run` reads a name: `µ` is `μ`.
            return cast(str, Run(text).name)
    raise ValueError(f"a fact is about one named run, not {value!r}")


def _size(value: DimLike) -> Dim:
    """A size as a fact reads it: as `dim` does, and the text of a fresh name, `k#1` or `k#1.<tag>`, as that name."""
    if type(value) is str:
        try:
            return dim(value)
        except ValueError:
            text = value.strip()
            if "#" in text:
                prefix, suffix = text.split("#", 1)
                if (suffix.isdigit() or forms.FRESH.fullmatch(text)) and sym(prefix):
                    return forms.atom(forms.imported(f"{forms.as_name(sym(prefix))}#{suffix}"))
            raise
    return dim(value)


def _name(value: DimLike) -> str:
    """The one name a fact is about."""
    found = _size(value) if isinstance(value, (str, PolyForm)) else value
    single = forms.as_name(found)
    if single is not None:
        return single
    raise ValueError(f"a fact is about one name, not {value!r}")


def _derive(
    stated: tuple[tuple[str, str, Dim], ...],
    seen: _points.Seen,
    *,
    check_unique: bool = True,
) -> tuple[
    dict[str, int],
    dict[str, int],
    tuple[tuple[str, Dim], ...],
    dict[str, set[int]],
    dict[str, int],
    tuple[tuple[str, PolyForm], ...],
    list[tuple[str, str]],
    bool,
]:
    """The least and greatest size of each name, `name <= size`, exclusions, divisors, equations and `!=` pairs.

    `seen` are points at which the facts hold, if any are known: they may show that Z3 would find nothing.
    """
    low: dict[str, int] = {}
    high: dict[str, int] = {}
    within: list[tuple[str, Dim]] = []
    excluded: dict[str, set[int]] = {}
    neq_pairs: list[tuple[str, str]] = []
    divisors: dict[str, int] = {}
    raw_equations = _equations(stated)
    max_bits = 64
    for who, relation, bound in stated:
        if isinstance(bound, int):
            max_bits = max(max_bits, bound.bit_length())
        if relation == ">=":
            assert isinstance(bound, int)
            low[who] = max(low.get(who, 0), bound)
        elif relation == "!=":
            if isinstance(bound, int):
                if bound >= 0:
                    excluded.setdefault(who, set()).add(bound)
            else:
                other = forms.as_name(bound)
                assert other is not None
                if who == other:
                    raise Contradiction(f"the facts contradict each other: {who} cannot differ from itself")
                neq_pairs.append((who, other) if who < other else (other, who))
        elif relation == _DIVIDES:
            assert isinstance(bound, int)
            divisors[who] = lcm(divisors.get(who, 1), bound)
        elif relation == "==":
            continue  # In `raw_equations`.
        elif isinstance(bound, int):
            high[who] = min(high.get(who, bound), bound)
        else:
            within.append((who, bound))
    plain = {(who, target) for who, bound in within if (target := forms.as_name(bound)) is not None}
    plain_eq = tuple(sorted((a, b) for a, b in plain if a < b and (b, a) in plain))
    equations: list[tuple[str, PolyForm]] = []
    unsolved: list[PolyForm] = []
    if raw_equations:
        # Resolve formula equalities into an idempotent (acyclic) substitution first so cyclic
        # systems such as `k == 2*m, m == 2*k` or `k == n+1, m == n+1, n == k*m` settle at once.
        sub, unsolved = _reduce_equations(raw_equations, plain_eq)
        for who, val in sub.items():
            if isinstance(val, int):
                low[who] = max(low.get(who, 0), val)
                high[who] = min(high.get(who, val), val)
            elif forms.as_name(val) is not None:
                mine, theirs = forms.atom(who), val
                other = forms.as_name(val)
                assert other is not None
                if (who, theirs) not in within:
                    within.append((who, theirs))
                if (other, mine) not in within:
                    within.append((other, mine))
            else:
                equations.append((who, val))
                if (who, val) not in within:
                    within.append((who, val))
                for other, rest in _negated_linear_bounds(val):
                    if isinstance(rest, int):
                        high[other] = min(high.get(other, rest), rest)
                    elif (other, rest) not in within:
                        within.append((other, rest))
        plain = {(who, target) for who, bound in within if (target := forms.as_name(bound)) is not None}
        plain_eq = tuple(sorted((a, b) for a, b in plain if a < b and (b, a) in plain))
    if excluded or divisors:
        _tighten_discrete(low, high, excluded, divisors)
    _check(low, high)
    # Caps guard against divergent non-linear or cyclic equations growing unboundedly during propagation.
    low_cap = max_bits + 256
    div_cap = max((d.bit_length() for d in divisors.values()), default=0) + 128
    excl_cap = sum(len(s) for s in excluded.values()) + len(neq_pairs) + _EXCLUDED_CAP
    swaps, swapped = _swapped(within, low, high)
    # An equation reduced away still bounds its names: `b == a + c` gives `a <= b` where `a` is written as `b*b`.
    as_stated = [equation for equation in raw_equations if equation not in equations]
    equations += as_stated
    tried = [*within, *as_stated]
    converged = _propagate_bounds(
        tried,
        equations,
        neq_pairs,
        plain,
        plain_eq,
        low,
        high,
        excluded,
        divisors,
        rounds=_ROUNDS + len(tried),
        low_cap=low_cap,
        div_cap=div_cap,
        excl_cap=excl_cap,
        swaps=swaps,
        swapped=swapped,
    )
    for diff in unsolved:
        _check_zero(diff, low, high, divisors)
    non_eq_within = [
        (who, b)
        for who, b in within
        if not (isinstance(b, PolyForm) and (target := forms.as_name(b)) is not None and (target, who) in plain)
    ]
    has_non_int_within = any(isinstance(b, PolyForm) for _, b in non_eq_within)
    unsynced_divisors = bool(divisors) and any(divisors.get(a, 1) != divisors.get(b, 1) for a, b in plain_eq)
    needs_smt_check = (
        not converged
        or unsynced_divisors
        or bool(unsolved)
        or len(equations) >= 2
        or (
            bool(equations)
            and (
                bool(divisors)
                or bool(excluded)
                or any(forms.as_name(b) is None for _, b in within if isinstance(b, PolyForm))
            )
        )
        or (
            has_non_int_within
            and (
                len(within) >= 3
                or bool(excluded)
                or bool(divisors)
                or any(forms.has_floor(b) for _, b in non_eq_within if isinstance(b, PolyForm))
            )
        )
        or (
            bool(raw_equations)
            and any(forms.has_floor(b) or any(len(m) > 1 for m, _ in b.terms) for _, b in raw_equations)
        )
        or (bool(neq_pairs) and (bool(high) or bool(equations) or bool(within)))
    )
    if needs_smt_check and check_unique:
        candidates: set[str] = set()
        for diff in unsolved:
            candidates.update(forms.names(diff))
        for who, expr in equations:
            candidates.add(who)
            candidates.update(forms.names(expr))
        if has_non_int_within and (len(within) >= 3 or bool(excluded) or bool(divisors)):
            for who, bound in within:
                if isinstance(bound, PolyForm):
                    candidates.add(who)
                    candidates.update(forms.names(bound))
        if neq_pairs:
            for left_name, right_name in neq_pairs:
                candidates.add(left_name)
                candidates.add(right_name)
        open_candidates = [n for n in candidates if low.get(n, 0) != high.get(n)]
        if _points.pins_none(seen, open_candidates):
            pass  # The facts hold at some sizes, and at two or more of each candidate.
        elif open_candidates:
            verdict, pinned = _smt.unique_from_stated(stated, open_candidates)
            if verdict == "unsat":
                raise Contradiction("the facts contradict each other")
            if pinned:
                for who, val in pinned.items():
                    low[who] = max(low.get(who, 0), val)
                    high[who] = min(high.get(who, val), val)
                if neq_pairs:
                    _propagate_neq(neq_pairs, plain, low, high, excluded, low_cap)
                if excluded or divisors:
                    _tighten_discrete(low, high, excluded, divisors)
                _check(low, high)
        elif _smt.check_stated_sat(stated) is False:
            raise Contradiction("the facts contradict each other")
    if swaps is not None and swaps.cut:
        converged = False
    complete = converged and not unsynced_divisors and (check_unique or not needs_smt_check)
    return low, high, tuple(within), excluded, divisors, tuple(equations), neq_pairs, complete


def _propagate_bounds(
    tried: Sequence[tuple[str, Dim]],
    equations: Sequence[tuple[str, PolyForm]],
    neq_pairs: Sequence[tuple[str, str]],
    plain: set[tuple[str, str]],
    plain_eq: Sequence[tuple[str, str]],
    low: dict[str, int],
    high: dict[str, int],
    excluded: dict[str, set[int]],
    divisors: dict[str, int],
    *,
    rounds: int,
    low_cap: int,
    div_cap: int,
    excl_cap: int,
    substitute_pinned: bool = False,
    swaps: _Swaps | None = None,
    swapped: Collection[int] = (),
) -> bool:
    """Run pure-Python interval, equation, `!=`, divisor, and exclusion propagation.

    `swapped` are the places in `tried` of the bounds read with their names replaced too, as `swaps` reads them.

    Returns True when a fixed point is reached within `rounds`, False otherwise.
    Raises `Contradiction` when any constraint is violated.
    """
    for _ in range(rounds):
        changed = False
        fixed_now: dict[str, int] | None = (
            {n: high[n] for n in high if low.get(n, 0) == high[n]} if substitute_pinned else None
        )
        for i, (who, bound) in enumerate(tried):
            most = _interval(bound, low, high)[1]
            if i in swapped and swaps is not None and isinstance(bound, PolyForm):
                swaps.follow(low, high)
                found = swaps.most(who, bound)
                if found is not None and (most is None or found < most):
                    most = found
            if most is not None and (who not in high or most < high[who]):
                high[who] = most
                changed = True
            if isinstance(bound, PolyForm):
                sub_b = forms.substitute_bounded(bound, fixed_now) if fixed_now else bound
                if isinstance(sub_b, PolyForm):
                    single = forms.as_linear(sub_b)
                    target_lo = low.get(who, 0)
                    if (
                        single is None
                        and substitute_pinned
                        and (relaxed := forms.relaxed(sub_b, upper=True)) is not None
                    ):
                        looser, times = relaxed
                        if isinstance(looser, PolyForm):
                            single = forms.as_linear(looser)
                            target_lo = target_lo * times
                    if single is not None:
                        other, a, c = single
                        if a > 0:
                            # who <= a * other + c, so other >= (who - c) / a, rounded up.
                            need = -((c - target_lo) // a)
                            if need > low.get(other, 0) and (other in high or need.bit_length() <= low_cap):
                                low[other] = need
                                changed = True
                        else:
                            # who <= a * other + c with a < 0, so (-a) * other <= c - who.
                            other_most = (c - target_lo) // -a
                            if other not in high or other_most < high[other]:
                                high[other] = other_most
                                changed = True
        if equations:
            eff_equations: Sequence[tuple[str, PolyForm]] = equations
            if fixed_now:
                sub_eqs: list[tuple[str, PolyForm]] = []
                for who, expr in equations:
                    subbed = forms.substitute_bounded(expr, fixed_now)
                    sub_eqs.append((who, subbed if isinstance(subbed, PolyForm) else expr))
                eff_equations = sub_eqs
            if _propagate_equations(eff_equations, low, high, excluded, divisors, low_cap, div_cap, excl_cap):
                changed = True
        if neq_pairs and _propagate_neq(neq_pairs, plain, low, high, excluded, low_cap):
            changed = True
        if (excluded or divisors) and plain_eq and _sync_plain_eq(plain_eq, excluded, divisors, div_cap):
            changed = True
        if (excluded or divisors) and _tighten_discrete(low, high, excluded, divisors):
            changed = True
        _check(low, high)
        if not changed:
            return True
    return False


def _plain_aliases(
    fixed: Mapping[str, int | PolyForm],
    others: Sequence[tuple[Mapping[str, int | PolyForm], tuple[tuple[str, Dim], ...]]],
) -> dict[str, tuple[str, ...]]:
    """Sorted plain-name equivalence classes implied by `fixed` and `others`."""
    if not fixed:
        return {}
    parent: dict[str, str] = {}

    def root(who: str) -> str:
        while parent.get(who, who) != who:
            who = parent[who]
        return who

    for values in (fixed, *(other for other, _ in others)):
        for who, mapped in values.items():
            target = forms.as_name(mapped)
            if target is not None:
                a, b = root(who), root(target)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    if not parent:
        return {}
    groups: dict[str, list[str]] = {}
    for who in parent:
        r = root(who)
        groups.setdefault(r, [r]).append(who)
    out: dict[str, tuple[str, ...]] = {}
    for members in groups.values():
        ordered = tuple(sorted(set(members)))
        for who in ordered:
            out[who] = ordered
    return out


def _linear_in_one(expr: PolyForm, allowed: Collection[str]) -> tuple[str, int, PolyForm] | None:
    """When floor-free `expr` is `a*x + b` for one non-`allowed` name `x` and `b` in `allowed`, return `(x, a, b)`."""
    if expr._depth > 0:
        return None
    missing = [n for n in forms.names(expr) if n not in allowed]
    if len(missing) != 1:
        return None
    x = missing[0]
    a: int | None = None
    rest: list[tuple[forms.Monomial, int]] = []
    for mono, coeff in expr.terms:
        if x in mono:
            if mono != (x,):
                return None
            a = coeff
        else:
            rest.append((mono, coeff))
    if a is None:
        return None
    return x, a, PolyForm(tuple(rest))


def _invert_linear_exact(hole: PolyForm, x: str, a_pos: int, rhs: PolyForm) -> Dim | None:
    """Rewrite floor-free `hole` using `a_pos * x == rhs` (`a_pos > 1`) when `a_pos**deg` divides the scaled form."""
    deg = max((mono.count(x) for mono, _ in hole.terms), default=0)
    if deg == 0 or deg > forms.MAX_DEGREE or (a_pos.bit_length() - 1) * deg > forms.MAX_COEFF_BITS:
        return None
    a_pow = a_pos**deg
    if a_pow.bit_length() > forms.MAX_COEFF_BITS:
        return None
    rhs_pows: list[PolyForm] = [forms.const(1)]
    for _ in range(deg):
        nxt = forms._mul_bounded(rhs_pows[-1], rhs, forms.MAX_TERMS)
        if nxt is None:
            return None
        rhs_pows.append(nxt)
    out: dict[forms.Monomial, int] = {}
    for mono, coeff in hole.terms:
        d = mono.count(x)
        scaled_coeff = coeff * (a_pos ** (deg - d))
        if scaled_coeff.bit_length() > forms.MAX_COEFF_BITS:
            return None
        rest = tuple(atom for atom in mono if atom != x)
        term_base = PolyForm(((rest, scaled_coeff),))
        term: PolyForm | None = term_base if d == 0 else forms._mul_bounded(term_base, rhs_pows[d], forms.MAX_TERMS)
        if term is None:
            return None
        for tm, tc in term.terms:
            total = out.get(tm, 0) + tc
            if total == 0:
                out.pop(tm, None)
            else:
                if tm not in out and len(out) >= forms.MAX_TERMS:
                    return None
                out[tm] = total
    scaled = forms._build(out)
    if not scaled.terms:
        return 0
    if not forms.within(scaled):
        return None
    return exact_div(scaled, a_pow)


def _combine_congruence(m1: int, r1: int, m2: int, r2: int) -> tuple[int, int]:
    """Combine `x ≡ r1 (mod m1)` and `x ≡ r2 (mod m2)` via the Chinese remainder theorem."""
    if m1 <= 1:
        return m2, r2
    if m2 <= 1:
        return m1, r1
    g = gcd(m1, m2)
    if (r2 - r1) % g != 0:
        return (m1, r1) if m1 >= m2 else (m2, r2)
    m = (m1 // g) * m2
    t = (((r2 - r1) // g) * pow(m1 // g, -1, m2 // g)) % (m2 // g)
    return m, (r1 + m1 * t) % m


def _equations(stated: tuple[tuple[str, str, Dim], ...]) -> list[tuple[str, PolyForm]]:
    """The facts `name == formula`."""
    return [(who, bound) for who, relation, bound in stated if relation == "==" and isinstance(bound, PolyForm)]


def _propagate_neq(
    neq_pairs: Sequence[tuple[str, str]],
    plain: set[tuple[str, str]],
    low: dict[str, int],
    high: dict[str, int],
    excluded: dict[str, set[int]],
    low_cap: int,
) -> bool:
    """Propagate pinned exclusions and strict-inequality bounds across pairwise `a != b` facts."""
    changed = False
    for a, b in neq_pairs:
        if (a, b) in plain and (b, a) in plain:
            raise Contradiction(f"the facts contradict each other: {a} cannot equal and differ from {b}")
        if a in high and low.get(a, 0) == high[a]:
            val = high[a]
            if val not in excluded.get(b, ()):
                excluded.setdefault(b, set()).add(val)
                changed = True
        if b in high and low.get(b, 0) == high[b]:
            val = high[b]
            if val not in excluded.get(a, ()):
                excluded.setdefault(a, set()).add(val)
                changed = True
        if (a, b) in plain:
            need = low.get(a, 0) + 1
            if need > low.get(b, 0) and (b in high or need.bit_length() <= low_cap):
                low[b] = need
                changed = True
            if b in high:
                most = high[b] - 1
                if a not in high or most < high[a]:
                    high[a] = most
                    changed = True
        if (b, a) in plain:
            need = low.get(b, 0) + 1
            if need > low.get(a, 0) and (a in high or need.bit_length() <= low_cap):
                low[a] = need
                changed = True
            if a in high:
                most = high[a] - 1
                if b not in high or most < high[b]:
                    high[b] = most
                    changed = True
    return changed


def _complex_names(
    sizes: tuple[tuple[str, str, Dim], ...],
    within: tuple[tuple[str, Dim], ...],
    equations: tuple[tuple[str, PolyForm], ...],
    excluded: Mapping[str, frozenset[int]],
    divisors: Mapping[str, int],
    neq_pairs: set[tuple[str, str]],
) -> tuple[frozenset[str], frozenset[str]]:
    """Names coupled through equations, non-int inequalities, `!=` pairs, exclusions or divisors.

    The second set leaves out those coupled only through exclusions, divisors and the inequalities as stated.
    """
    groups: list[tuple[str, ...]] = list(neq_pairs)
    groups += [(who, *forms.names(expr)) for who, expr in equations]
    groups += [(who, *forms.names(bound)) for who, bound in within if isinstance(bound, PolyForm)]
    ordered: list[tuple[str, ...]] = []
    for who, relation, bound in sizes:
        if isinstance(bound, PolyForm) and (relation == "==" or relation == "<="):
            (groups if relation == "==" else ordered).append((who, *forms.names(bound)))
    seeds = {name for group in groups for name in group}
    discrete = seeds.union(excluded, divisors, *ordered)

    # A group of `groups` is in `seeds` as a whole, so only one of `ordered` can add a name.
    apart = [group for group in ordered if not seeds.issuperset(group)]
    while apart:
        still = [group for group in apart if seeds.isdisjoint(group)]
        for group in apart:
            if not seeds.isdisjoint(group):
                seeds.update(group)
        if len(still) == len(apart):
            break
        apart = still
    return frozenset(discrete), frozenset(seeds)


def _reduce_equations(
    raw_equations: Sequence[tuple[str, PolyForm]], plain_eq: Sequence[tuple[str, str]]
) -> tuple[dict[str, int | PolyForm], list[PolyForm]]:
    """Reduce formula equalities into an idempotent substitution map plus any unsolved zero-differences."""
    sub: dict[str, int | PolyForm] = {}
    parent: dict[str, str] = {}

    def root(who: str) -> str:
        while parent.get(who, who) != who:
            who = parent[who]
        return who

    for a, b in plain_eq:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for who in list(parent):
        first = root(who)
        if first != who:
            sub[who] = forms.atom(first)
    unsolved: list[PolyForm] = []
    for who, expr in raw_equations:
        left = forms.substitute_bounded(forms.atom(who), sub)
        right = forms.substitute_bounded(expr, sub)
        if left is None or right is None:
            continue
        diff = forms.sub(left, right)
        if not diff.terms:
            continue
        if forms.as_constant(diff) is not None or forms.provably_ne(left, right):
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        linear = forms.as_linear(diff)
        if linear is not None:
            name, coeff, const = linear
            if const % coeff != 0 or -const // coeff < 0:
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
            _add_fixed(sub, name, -const // coeff)
            continue
        left_name = forms.as_name(left)
        if left_name is not None and left_name not in sub and left_name not in forms.names(right):
            _add_fixed(sub, left_name, right)
            continue
        solved = _solve_unit(diff)
        if solved is not None:
            _add_fixed(sub, solved[0], solved[1])
            continue
        unsolved.append(diff)
    return sub, unsolved


def _check_zero(
    diff: PolyForm, low: Mapping[str, int], high: Mapping[str, int], divisors: Mapping[str, int]
) -> None:
    """Raise `Contradiction` when an unsolved equation `diff == 0` can never hold under the derived bounds."""
    d_low, d_high, _ = _interval(diff, low, high)
    if (d_low is not None and d_low > 0) or (d_high is not None and d_high < 0):
        raise Contradiction(f"the facts contradict each other: {fmt(diff)} cannot be 0")
    if divisors:
        step = _form_divisor(diff, divisors)
        if step > 1 and forms.constant(diff) % step != 0:
            raise Contradiction(f"the facts contradict each other: {fmt(diff)} cannot be 0")
    shifts = {x: least for x in forms.names(diff) if (least := low.get(x, 0)) > 0}
    if shifts and not forms.has_floor(diff):
        moved = forms.shifted(diff, shifts)
        if moved is not None:
            m_low, m_high = forms.lower_bound(moved), forms.upper_bound(moved)
            if (m_low is not None and m_low > 0) or (m_high is not None and m_high < 0):
                raise Contradiction(f"the facts contradict each other: {fmt(diff)} cannot be 0")


def _negated_linear_bounds(expr: PolyForm) -> list[tuple[str, Dim | int]]:
    """Bounds `other <= rest` implied by `expr >= 0` when `expr` has `-other + rest` with `other` alone."""
    out: list[tuple[str, Dim | int]] = []
    for mono, c in expr.terms:
        if c != -1 or len(mono) != 1 or not isinstance(mono[0], str):
            continue
        other = mono[0]
        if sum(1 for m, _ in expr.terms if other in m) != 1 or _inside_floor(expr, other):
            continue
        rest = PolyForm(tuple(term for term in expr.terms if term[0] != (other,)))
        const = forms.as_constant(rest)
        out.append((other, rest if const is None else const))
    return out


def _propagate_equations(
    equations: Sequence[tuple[str, PolyForm]],
    low: dict[str, int],
    high: dict[str, int],
    excluded: dict[str, set[int]],
    divisors: dict[str, int],
    low_cap: int,
    div_cap: int,
    excl_cap: int,
) -> bool:
    """Propagate bounds, exclusions and divisors across `who == expr` equalities."""
    changed = False
    for who, expr in equations:
        least = _interval(expr, low, high)[0]
        if least is not None and least > low.get(who, 0) and (who in high or least.bit_length() <= low_cap):
            low[who] = least
            changed = True
        if forms.constant(expr) == 0:
            step = _form_divisor(expr, divisors)
            if step > 1:
                new_d = lcm(divisors.get(who, 1), step)
                if new_d != divisors.get(who, 1) and new_d.bit_length() <= div_cap:
                    divisors[who] = new_d
                    changed = True
        single = forms.as_linear(expr)
        if single is not None:
            other, a, c = single
            if who in high:
                if a > 0:
                    most = (high[who] - c) // a
                    if other not in high or most < high[other]:
                        high[other] = most
                        changed = True
                else:
                    need = -((high[who] - c) // -a)
                    if need > low.get(other, 0) and (other in high or need.bit_length() <= low_cap):
                        low[other] = need
                        changed = True
            if who in excluded and (src_who := excluded[who]):
                low_o = low.get(other, 0)
                high_o = high.get(other)
                dst_other = excluded.get(other)
                for v in tuple(src_who):
                    if (v - c) % a == 0:
                        ov = (v - c) // a
                        if (
                            low_o <= ov
                            and (high_o is None or ov <= high_o)
                            and (high_o is not None or ov.bit_length() <= low_cap)
                            and (dst_other is None or ov not in dst_other)
                        ):
                            if dst_other is None:
                                dst_other = excluded[other] = set()
                            elif len(dst_other) >= excl_cap and ov != low_o and ov != high_o:
                                continue
                            dst_other.add(ov)
                            changed = True
            if other in excluded and (src_other := excluded[other]):
                low_w = low.get(who, 0)
                high_w = high.get(who)
                dst_who = excluded.get(who)
                for ov in tuple(src_other):
                    v = a * ov + c
                    if (
                        low_w <= v
                        and (high_w is None or v <= high_w)
                        and (high_w is not None or v.bit_length() <= low_cap)
                        and (dst_who is None or v not in dst_who)
                    ):
                        if dst_who is None:
                            dst_who = excluded[who] = set()
                        elif len(dst_who) >= excl_cap and v != low_w and v != high_w:
                            continue
                        dst_who.add(v)
                        changed = True
            d = divisors.get(who, 1)
            if d > 1:
                g = gcd(abs(a), d)
                if c % g != 0:
                    raise Contradiction(
                        f"the facts contradict each other: {who} is {fmt(expr)}, which is never a multiple of {d}"
                    )
                if c % d == 0:
                    need_d = d // g
                    if need_d > 1:
                        new_d = lcm(divisors.get(other, 1), need_d)
                        if new_d != divisors.get(other, 1) and new_d.bit_length() <= div_cap:
                            divisors[other] = new_d
                            changed = True
        elif (
            who in high
            and len(expr.terms) > 1
            and all(c > 0 for m, c in expr.terms if m)
            and not forms.has_floor(expr)
        ):
            expr_low = _interval(expr, low, high)[0]
            if expr_low is not None:
                for m, c in expr.terms:
                    if len(m) == 1 and isinstance(m[0], str):
                        other = m[0]
                        other_most = (high[who] - (expr_low - c * low.get(other, 0))) // c
                        if other not in high or other_most < high[other]:
                            high[other] = other_most
                            changed = True
    return changed


def _sync_plain_eq(
    plain_eq: Sequence[tuple[str, str]], excluded: dict[str, set[int]], divisors: dict[str, int], div_cap: int
) -> bool:
    """Share exclusions and divisors across pairs of names fixed equal to one another."""
    changed = False
    for a, b in plain_eq:
        if a in excluded or b in excluded:
            ea, eb = excluded.get(a, set()), excluded.get(b, set())
            if ea != eb:
                joined = ea | eb
                excluded[a] = set(joined)
                excluded[b] = set(joined)
                changed = True
        if a in divisors or b in divisors:
            da, db = divisors.get(a, 1), divisors.get(b, 1)
            if da != db:
                d = lcm(da, db)
                if d.bit_length() <= div_cap:
                    divisors[a] = d
                    divisors[b] = d
                    changed = True
    return changed


def _tighten_discrete(
    low: dict[str, int], high: dict[str, int], excluded: Mapping[str, set[int]], divisors: Mapping[str, int]
) -> bool:
    """Tighten `low` and `high` past excluded integers and onto multiples of each name's divisor."""
    changed = False
    for who, out in excluded.items():
        if not out:
            continue
        least = low.get(who, 0)
        if least in out:
            while least in out:
                least += 1
            low[who] = least
            changed = True
        most = high.get(who)
        if most is not None and most in out:
            while most in out:
                most -= 1
            high[who] = most
            changed = True
        dead = [v for v in out if v < least or (most is not None and v > most)]
        if dead:
            out.difference_update(dead)
    for who, d in divisors.items():
        if d <= 1:
            continue
        least = low.get(who, 0)
        upper = high.get(who)
        if upper is not None and upper == least and least % d != 0:
            raise Contradiction(
                f"the facts contradict each other: {who} would be {least}, which is not a multiple of {d}"
            )
        if least % d != 0:
            low[who] = least + (d - least % d)
            changed = True
        if upper is not None and upper % d != 0:
            high[who] = upper - (upper % d)
            changed = True
    return changed


def _form_divisor(
    form: PolyForm,
    divisors: Mapping[str, int],
    *,
    include_constant: bool = False,
) -> int:
    """The gcd of every term's guaranteed factor under `divisors`, 0 when no term qualifies."""
    step = 0
    for m, c in form.terms:
        if not m:
            if include_constant:
                step = gcd(step, c)
            continue
        factor = abs(c)
        for a in m:
            if isinstance(a, str):
                factor *= divisors.get(a, 1)
            else:
                inner = _form_divisor(a.inner, divisors, include_constant=True)
                if inner and inner % a.div == 0:
                    factor *= inner // a.div
        step = gcd(step, factor)
    return step


def _swapped(
    within: Sequence[tuple[str, Dim]], low: Mapping[str, int], high: Mapping[str, int]
) -> tuple[_Swaps | None, frozenset[int]]:
    """The reader of the bounds `within` with their names replaced, and the places of those worth reading so.

    None is where neither the bound nor the bounds of its names, and of
    theirs, has a negative coefficient: there each swap gives no less than
    the bounds of the names give already.
    """
    falls = [_falls(bound) for _, bound in within]
    if not any(falls):
        return None, frozenset()
    falling = {who for (who, _), fall in zip(within, falls, strict=True) if fall}
    near = falling | {who for who, bound in within if not falling.isdisjoint(names(bound))}
    bounded = {who for who, _ in within}
    places = frozenset(
        i for i, (_, bound) in enumerate(within) if not (bounded if falls[i] else near).isdisjoint(names(bound))
    )
    return (_Swaps(within, low, high) if places else None), places


def _falls(bound: Dim) -> bool:
    """Whether a size has a negative coefficient or constant, so that a swap in it may cancel or come back to a name."""
    return isinstance(bound, PolyForm) and any(c < 0 for _, c in bound.terms)


class _Row:
    """A size `name` is at most, or a size asked about, as `_Swaps` reads it.

    Attributes:
        key: The monomial of the name bounded.
        form: The size.
        terms: The coefficient of each monomial.
        neg: The monomials with a negative coefficient, the constant left out.
        cancels: The monomials with a positive coefficient that some fact holds with a negative one.
        tangled: The names in a product or inside a division.
        open: How many terms have no greatest value.
        top: The sum of the greatest values of the other terms.
    """

    __slots__ = ("key", "form", "terms", "neg", "cancels", "tangled", "open", "top")

    def __init__(self, name: str | None, form: PolyForm) -> None:
        self.key: forms.Monomial = () if name is None else (name,)
        self.form = form
        self.terms = dict(form.terms)
        self.neg = [m for m, c in form.terms if c < 0 and m]
        self.cancels: list[forms.Monomial] = []
        self.tangled: frozenset[str] = frozenset()
        if form._degree > 1 or form._depth:
            self.tangled = frozenset(
                n
                for m in self.terms
                if len(m) > 1 or (m and not isinstance(m[0], str))
                for a in m
                for n in ((a,) if isinstance(a, str) else forms.names(a.inner))
            )
        self.open = 0
        self.top = 0


class _Swaps:
    """The bounds made of a size with one name, or two in turn, replaced by a size it is at most.

    `n <= m - k` and `m <= k` give `n <= k - k`, which is 0. The size left
    by a swap is not built: where the name stands alone in one term, what
    a swap changes in the greatest value is read from the few monomials
    the two sizes hold with opposite signs. A second swap is read only
    where it can give less than the first: where its size holds such a
    monomial, or the name bounded, or is less than the greatest size of
    its name known so far. A name in a product takes the general way,
    which builds the sizes.

    Args:
        within: The facts `name <= size`.
        low: The least size of each name.
        high: The greatest size of each name.
    """

    __slots__ = (
        "cut", "_work", "_low", "_high", "_rows", "_by_form", "_of", "_adds", "_takes", "_ranges", "_holding",
        "_loose", "_plain", "_removed", "_made",
    )  # fmt: skip

    def __init__(self, within: Iterable[tuple[str, Dim]], low: Mapping[str, int], high: Mapping[str, int]) -> None:
        self.cut = False
        """Whether the work ran out, so that a lesser bound may have been left out."""
        self._work = [_SWAP_WORK]
        self._low, self._high = dict(low), dict(high)
        self._rows: list[_Row] = []
        self._made: dict[tuple[PolyForm, str, PolyForm], PolyForm | None] = {}
        self._by_form: dict[PolyForm, _Row] = {}
        # By monomial: the rows that bound it, that add it, and that take it away.
        self._of: dict[forms.Monomial, list[int]] = {}
        self._adds: dict[forms.Monomial, list[int]] = {}
        self._takes: dict[forms.Monomial, list[int]] = {}
        self._ranges: dict[forms.Monomial, tuple[int, int | None]] = {}
        self._holding: dict[str, list[forms.Monomial]] = {}
        for who, bound in within:
            if isinstance(bound, AnyDim):
                continue
            row = _Row(who, bound if isinstance(bound, PolyForm) else forms.const(bound))
            i = len(self._rows)
            self._rows.append(row)
            self._by_form.setdefault(row.form, row)
            self._of.setdefault(row.key, []).append(i)
            for m, c in row.form.terms:
                if m:
                    (self._adds if c > 0 else self._takes).setdefault(m, []).append(i)
                    if m not in self._ranges:
                        self._ranges[m] = self._read(m)
                        for a in dict.fromkeys(m):
                            for name in (a,) if isinstance(a, str) else forms.names(a.inner):
                                self._holding.setdefault(name, []).append(m)
        for row in self._rows:
            self._fill(row)
        # Whether no fact holds a name some fact bounds in a product or a division: each swap then removes one term.
        self._plain = all(self._unbound(row.tangled) for row in self._rows)
        # Where no term holds two names some fact bounds: how many terms two swaps remove or cancel at most, for each
        # term that holds the name. A swap cancels no more terms than it adds below 0, and the first may add the second
        # name to as many terms as hold the first, times those that hold it in the fact.
        self._removed: int | None = None
        if not self._plain:
            held = [self._most_held(row.form) for row in self._rows]
            if None not in held:
                negative = max(len(row.neg) for row in self._rows)
                self._removed = (2 + negative) * (2 + max(n for n in held if n is not None))
        self._loose = self._found_loose()

    def _range(self, mono: forms.Monomial) -> tuple[int, int | None]:
        """The least and greatest value of a product of atoms."""
        known = self._ranges.get(mono)
        return self._read(mono) if known is None else known

    def _read(self, mono: forms.Monomial) -> tuple[int, int | None]:
        least: int = 1
        most: int | None = 1
        for atom in mono:
            a, b = _atom_interval(atom, self._low, self._high)
            least *= a
            most = 0 if b == 0 or most == 0 else None if most is None or b is None else most * b
        return least, most

    def _unbound(self, some: Iterable[str]) -> bool:
        """Whether no fact bounds any of the names."""
        for n in some:
            if (n,) in self._of:
                return False
        return True

    def _fill(self, row: _Row) -> None:
        """Set what a row keeps of the bounds of the names and of the other facts."""
        row.open = row.top = 0
        row.cancels = []
        for m, c in row.form.terms:
            if not m:
                row.top += c
                continue
            least, most = self._ranges.get(m) or self._read(m)
            if c < 0:
                row.top += c * least
                continue
            if most is None:
                row.open += 1
            else:
                row.top += c * most
            if m in self._takes:
                row.cancels.append(m)

    def _found_loose(self) -> list[int]:
        """The facts that give less than the greatest size of the name known so far: a swap by one always counts."""
        return [
            i
            for i, row in enumerate(self._rows)
            if not row.open and ((most := self._range(row.key)[1]) is None or row.top < most)
        ]

    def follow(self, low: Mapping[str, int], high: Mapping[str, int]) -> None:
        """Read the bounds of the names again where they are not those known so far."""
        if low == self._low and high == self._high:
            return
        changed = [
            n
            for n in low.keys() | high.keys()
            if low.get(n, 0) != self._low.get(n, 0) or high.get(n) != self._high.get(n)
        ]
        self._low, self._high = dict(low), dict(high)
        for m in {m for n in changed for m in self._holding.get(n, ())}:
            (least, most), self._ranges[m] = self._ranges[m], self._read(m)
            new_least, new_most = self._ranges[m]
            for i in self._takes.get(m, ()):
                row = self._rows[i]
                row.top += row.terms[m] * (new_least - least)
            if new_most == most:
                continue
            for i in self._adds.get(m, ()):
                row = self._rows[i]
                if most is None:
                    row.open -= 1
                else:
                    row.top -= row.terms[m] * most
                if new_most is None:
                    row.open += 1
                else:
                    row.top += row.terms[m] * new_most
        self._loose = self._found_loose()

    def reads(self, value: PolyForm) -> bool:
        """Whether a fact bounds a name of the size, so that a swap in it is possible."""
        return not self._unbound(forms.names(value))

    def asked(self, value: PolyForm) -> int | None:
        """`most` of a size asked about, with work of its own, so that no question depends on another."""
        return self.most(None, value, [_SWAP_WORK])

    def most(self, who: str | None, value: PolyForm, work: list[int] | None = None) -> int | None:
        """The least of the greatest values the swaps of a size give.

        Args:
            who: The name the size bounds, as `_greatest` takes it, or None for the value of the size itself.
            value: The size, which does not hold `who`.
            work: How many terms may still be read, counted down in place. That of all the facts if not given.

        Returns:
            The greatest value, or None where no swap gives one.

        Raises:
            Contradiction: When a bound comes back to `who` and leaves it no size.
        """
        work = self._work if work is None else work
        if value._degree > 1 or value._depth:
            firsts = self._firsts(value)
        else:
            firsts = self._in_order(m for m, c in value.terms if c > 0)
        if not firsts:
            return None
        row = self._by_form.get(value)
        if row is None:
            row = _Row(None, value)
            self._fill(row)
        plain = self._unbound(row.tangled)
        if plain and self._plain and row.open - len(row.cancels) > 2:
            return None  # Two swaps leave a term with no greatest value.
        if self._removed is not None and row.open > self._removed:
            held = self._most_held(value)
            if held is not None and row.open > held * self._removed:
                return None
        found: int | None = None
        for i in firsts:
            if work[0] <= 0:
                self.cut = True
                break
            first = self._rows[i]
            if plain and self._unbound(first.tangled) and who not in first.tangled:
                most = self._swap(who, row, first, work)
            else:
                most = self._built(who, value, first, 2, work)
            if most is not None and (found is None or most < found):
                found = most
        return found

    def _in_order(self, monomials: Iterable[forms.Monomial]) -> list[int]:
        """The facts that bound a name among the monomials, in the order they were given."""
        found: list[int] = []
        for m in monomials:
            if m in self._of:
                found += self._of[m]
        found.sort()
        return found

    def _most_held(self, value: PolyForm) -> int | None:
        """The most terms that hold one name some fact bounds, or None where a term holds two, or a power of one."""
        held: dict[forms.Atom, int] = {}
        for m, _ in value.terms:
            bounded = [a for a in m if (a,) in self._of]
            if len(bounded) > 1:
                return None
            for a in bounded:
                held[a] = held.get(a, 0) + 1
        return max(held.values(), default=0)

    def _firsts(self, value: PolyForm) -> list[int]:
        """The facts to swap a name of a size by, in the order they were given.

        A name is replaced where each term that holds it has a positive
        coefficient: every other atom of such a term is at least 0, so the
        size only grows with the name. A name inside a division is left alone.
        """
        up: set[str] = set()
        out: set[str] = set()
        for m, c in value.terms:
            for a in m:
                if not isinstance(a, str):
                    out.update(forms.names(a.inner))
                elif c > 0:
                    up.add(a)
                else:
                    out.add(a)
        return self._in_order((n,) for n in up - out)

    def _built(self, who: str | None, value: PolyForm, fact: _Row, depth: int, work: list[int]) -> int | None:
        """What a swap and those after it give, with each size built: the general way."""
        name = fact.key[0]
        assert isinstance(name, str)
        made = (value, name, fact.form)
        if made in self._made:
            swapped = self._made[made]
        else:
            swapped = forms.substitute_bounded(value, {name: fact.form})
            if who is not None:
                self._made[made] = swapped  # Asked again as the bounds of the names tighten.
        work[0] -= _BUILT_COST * (len(value.terms) + len(fact.terms))
        if swapped is None:
            return None
        if who is None:
            found = _interval(swapped, self._low, self._high)[1]
        else:
            found = _greatest(who, swapped, self._low, self._high)
        if depth < 2:
            return found
        # The terms with no greatest value, and how many terms hold each name, one with a power counted as many.
        unlimited = sum(c > 0 and m not in ((), (who,)) and self._range(m)[1] is None for m, c in swapped.terms)
        held: dict[forms.Atom, int] = {}
        for m, _ in swapped.terms if unlimited else ():
            for a in m:
                held[a] = held.get(a, 0) + (1 if m.count(a) == 1 else len(swapped.terms))
        for i in self._firsts(swapped):
            if work[0] <= 0:
                self.cut = True
                break
            fact = self._rows[i]
            work[0] -= 1
            # The swap removes the terms that hold the name, and cancels no more than the terms it adds below 0.
            if unlimited > held.get(fact.key[0], 0) * (2 + len(fact.neg)):
                continue
            most = self._built(who, swapped, fact, depth - 1, work)
            if most is not None and (found is None or most < found):
                found = most
        return found

    def _shared(self, plus: int, minus: int, mono: forms.Monomial) -> tuple[int, int]:
        """What `plus` and `minus` of one monomial in one term change in `open` and `top`, beside two terms."""
        least, most = self._range(mono)
        if most is not None:
            return 0, -min(plus, -minus) * (most - least)
        return (0, -minus * least) if plus + minus > 0 else (-1, plus * least)

    def _limit(self, who: str, own: int, open_: int, top: int) -> int | None:
        """The greatest size `who <= own*who + rest` allows `who`; `rest` has the `open_` and `top` given."""
        if open_:
            return None
        most = self._high.get(who)
        if own < 1:
            return top // (1 - own)
        return most if own == 1 or most is None else top + own * most

    def _swap(self, who: str | None, row: _Row, first: _Row, work: list[int]) -> int | None:
        """What a swap by `first`, and each swap after it, gives, with no size built."""
        terms, more = row.terms, first.terms
        x = first.key
        me: forms.Monomial = () if who is None else (who,)
        times = terms[x]
        work[0] -= 2 + len(row.neg) + len(first.neg) + len(row.cancels) + len(first.cancels)
        open_, top = row.open + first.open, row.top + times * first.top
        most = self._range(x)[1]
        if most is None:
            open_ -= 1
        else:
            top -= times * most
        own = 0
        added = first.open  # Those of the terms added with no greatest value that stay.
        if who is not None and me in more:
            own = times * more[me]
            added -= own > 0 and self._range(me)[1] is None
            open_, top = self._without(me, own, open_, top)
        # The monomials taken away once swapped, and what the two sizes share with opposite signs.
        taken: list[tuple[forms.Monomial, int]] = []
        for m in row.neg:
            c = terms[m]
            if m in more:
                if (plus := times * more[m]) > 0:
                    d_open, d_top = self._shared(plus, c, m)
                    open_, top, added = open_ + d_open, top + d_top, added + d_open
                c += plus
            if c < 0:
                taken.append((m, c))
        for m in first.neg:
            if m == me:
                continue
            c = times * more[m]
            if m in terms:
                if (plus := terms[m]) < 0:
                    continue  # Read above.
                d_open, d_top = self._shared(plus, c, m)
                open_, top = open_ + d_open, top + d_top
                c += plus
            if c < 0:
                taken.append((m, c))
        if who is None:
            found = None if open_ else top
        else:
            if own == 1 and not open_ and top < 0:
                self._contradicts(who, row, first)
            found = self._limit(who, own, open_, top)
        # `open_` counts a monomial that both sizes add twice, so at least this many have no greatest value.
        still = max(row.open - (most is None), added) - len(row.cancels) - len(first.cancels)
        if self._plain and still > 1:
            return found  # One more swap leaves a term with no greatest value.
        seconds = set(self._loose)
        for m, _ in taken:
            seconds.update(self._adds.get(m, ()))
        for m in (*row.cancels, *first.cancels):
            if (0 if m == x else terms.get(m, 0)) + times * more.get(m, 0) > 0:
                seconds.update(self._takes[m])
        if who is not None:
            seconds.update(self._takes.get(me, ()))
            if own < 1:
                seconds.update(self._adds.get(me, ()))
        for i in sorted(seconds):
            second = self._rows[i]
            y = second.key
            if y == x:
                continue
            by = own if y == me else terms.get(y, 0) + times * more.get(y, 0)
            if by <= 0:
                continue
            if work[0] <= 0:
                self.cut = True
                break
            work[0] -= 1 + len(second.neg) + len(taken)
            open2, top2 = open_ + second.open, top + by * second.top
            own2 = 0 if y == me else own
            if y != me:
                largest = self._range(y)[1]
                if largest is None:
                    open2 -= (terms.get(y, 0) > 0) + (more.get(y, 0) > 0)
                else:
                    top2 -= by * largest
            last = second.terms
            spread = who is not None and who in second.tangled
            if who is not None and me in last:
                own2 += by * last[me]
                open2, top2 = self._without(me, by * last[me], open2, top2)
            for m in second.neg:
                if m != me and m != x:
                    here, there = terms.get(m, 0), more.get(m, 0)
                    if here + times * there > 0:
                        d_open, d_top = self._shared(here + times * there, by * last[m], m)
                        open2, top2 = open2 + d_open * ((here > 0) + (there > 0)), top2 + d_top
            for m, c in taken:
                if (plus := last.get(m, 0)) > 0:
                    d_open, d_top = self._shared(by * plus, c, m)
                    open2, top2 = open2 + d_open, top2 + d_top
            if open2:
                continue
            if who is None:
                limit: int | None = top2
            elif spread:
                least, largest = self._range(me)
                limit = None if own2 > 0 and largest is None else top2 + own2 * (least if own2 < 0 else largest or 0)
            else:
                if own2 == 1 and top2 < 0:
                    self._contradicts(who, row, first, second)
                limit = self._limit(who, own2, open2, top2)
            if limit is not None and (found is None or limit < found):
                found = limit
        return found

    def _without(self, mono: forms.Monomial, c: int, open_: int, top: int) -> tuple[int, int]:
        """`open` and `top` without the term `c*mono`."""
        least, most = self._range(mono)
        if c < 0:
            return open_, top - c * least
        return (open_ - 1, top) if most is None else (open_, top - c * most)

    def _contradicts(self, who: str, row: _Row, *facts: _Row) -> NoReturn:
        """Refuse facts whose bound on a name comes back to it and leaves it no size."""
        form = row.form
        for fact in facts:
            name = fact.key[0]
            assert isinstance(name, str)
            form = forms.substitute(form, {name: fact.form})
        raise Contradiction(f"the facts contradict each other: {who} would be at most {fmt(form)}")


def _greatest(who: str, form: PolyForm, low: Mapping[str, int], high: Mapping[str, int]) -> int | None:
    """The greatest size `who <= form` allows `who`, where `form` may hold `who` itself.

    `who <= a*who + rest` is `(1 - a)*who <= rest`: for `a` below 1 a bound
    on `who`, and for `a` of 1 a contradiction when `rest` is always negative.
    """
    own = [(mono, c) for mono, c in form.terms if who in mono]
    if len(own) != 1 or own[0][0] != (who,) or _inside_floor(form, who):
        return _interval(form, low, high)[1]
    a = own[0][1]
    _, top, _ = _interval(PolyForm(tuple(term for term in form.terms if term[0] != (who,))), low, high)
    if top is None or a > 1:
        return _interval(form, low, high)[1]
    if a == 1:
        if top < 0:
            raise Contradiction(f"the facts contradict each other: {who} would be at most {fmt(form)}")
        return high.get(who)
    return top // (1 - a)


def _fixed(
    low: Mapping[str, int],
    high: Mapping[str, int],
    within: tuple[tuple[str, Dim], ...],
    equations: tuple[tuple[str, PolyForm], ...],
    excluded: Mapping[str, set[int]],
    divisors: Mapping[str, int],
    *,
    dropped: set[tuple[str, PolyForm]] | None = None,
) -> dict[str, int | PolyForm]:
    """The value of each name the facts fix: an integer, another name, or a formula over other names.

    A name is fixed to an integer when its bounds meet, to another name
    when each is at most the other (`n <= m` and `m <= n`), and to a
    formula when `equal` sets `name == formula`. The map is kept
    idempotent: no key appears in any value.
    """
    fixed: dict[str, int | PolyForm] = {who: least for who, least in low.items() if high.get(who) == least}
    for who, most in high.items():
        if most == 0:
            fixed[who] = 0
    plain = {(who, target) for who, bound in within if (target := forms.as_name(bound)) is not None}
    parent: dict[str, str] = {}

    def root(who: str) -> str:
        while parent.get(who, who) != who:
            who = parent[who]
        return who

    for who, other in sorted(plain):
        if (other, who) in plain and who not in fixed and other not in fixed:
            a, b = root(who), root(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
    for who in list(parent):
        first = root(who)
        if first != who:
            fixed[who] = forms.atom(first)
    for who, expr in equations:
        left = forms.substitute_bounded(forms.atom(who), fixed)
        right = forms.substitute_bounded(expr, fixed)
        if left is None or right is None:
            if dropped is not None:
                dropped.add((who, expr))
            continue
        diff = forms.sub(left, right)
        if not diff.terms:
            continue
        const_val = forms.as_constant(diff)
        if const_val is not None:
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        if forms.provably_ne(left, right):
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        d_low, d_high, _ = _interval(diff, low, high)
        if (d_low is not None and d_low > 0) or (d_high is not None and d_high < 0):
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        if divisors:
            step = _form_divisor(diff, divisors)
            if step > 1 and forms.constant(diff) % step != 0:
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        linear = forms.as_linear(diff)
        if linear is not None:
            name, coeff, const = linear
            if const % coeff != 0 or -const // coeff < 0:
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
            val = -const // coeff
            if (
                val < low.get(name, 0)
                or (name in high and val > high[name])
                or val in excluded.get(name, ())
                or val % divisors.get(name, 1) != 0
            ):
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
            if not _add_fixed(fixed, name, val) and dropped is not None:
                dropped.add((who, expr))
            continue
        left_name = forms.as_name(left)
        if left_name is not None and left_name not in fixed and left_name not in forms.names(right):
            if not _add_fixed(fixed, left_name, right) and dropped is not None:
                dropped.add((who, expr))
            continue
        solved = _solve_unit(diff)
        if solved is not None:
            if not _add_fixed(fixed, solved[0], solved[1]) and dropped is not None:
                dropped.add((who, expr))
    return fixed


def _other_values(
    fixed: Mapping[str, int | PolyForm],
    stated: Sequence[tuple[str, PolyForm]],
    low: Mapping[str, int],
    high: Mapping[str, int],
    within: tuple[tuple[str, Dim], ...],
    excluded: Mapping[str, set[int]],
    divisors: Mapping[str, int],
    dropped: set[tuple[str, PolyForm]] | None = None,
) -> list[dict[str, int | PolyForm]]:
    """What `_fixed` gives when an equation it left open goes first, until each equation holds by one of the maps.

    `d == 64*g` and `d == h*w` give `d` two values, and a map holds one:
    `h*w - 64*g` is 0, and gives no name a value. Equations dropped by
    `_add_fixed` for exceeding `MAX_TERMS` or `MAX_ATOMS` are skipped so
    they do not rebuild oversized maps.

    Args:
        fixed: The value of each name.
        stated: The equations as stated.
        low: The least size of each name.
        high: The greatest size of each name.
        within: The facts `name <= size`.
        excluded: The sizes a name never has.
        divisors: What divides each name.
        dropped: Equations skipped by `_add_fixed` due to size limits.

    Returns:
        The other maps, none where `fixed` shows every equation.
    """
    skip = dropped or set()

    def left_open(
        values: Mapping[str, int | PolyForm], among: Sequence[tuple[str, PolyForm]]
    ) -> list[tuple[str, PolyForm]]:
        out: list[tuple[str, PolyForm]] = []
        for who, expr in among:
            if (who, expr) in skip:
                continue
            left = forms.substitute_bounded(forms.atom(who), values)
            right = forms.substitute_bounded(expr, values)
            if left is not None and right is not None and left != right:
                out.append((who, expr))
        return out

    out: list[dict[str, int | PolyForm]] = []
    waiting = left_open(fixed, stated)
    while waiting and len(out) < _MAX_OTHERS:
        first = tuple(dict.fromkeys((*waiting, *stated)))
        other = _fixed(low, high, within, first, excluded, divisors)
        out.append(other)
        # The first is not tried again, also where no name could take its value.
        waiting = left_open(other, waiting[1:])
    return out


def _add_fixed(fixed: dict[str, int | PolyForm], name: str, value: int | PolyForm) -> bool:
    """Record `name -> value` in `fixed` and substitute it into existing values, keeping the map idempotent.

    Returns:
        True when recorded, False when dropped because the value or an
        updated entry would exceed `MAX_TERMS` or `MAX_ATOMS`.
    """
    if isinstance(value, PolyForm):
        const = forms.as_constant(value)
        if const is not None:
            value = const
        elif len(value.terms) > forms.MAX_TERMS or not forms.within(value):
            return False
    updates: dict[str, int | PolyForm] = {}
    repl: dict[str, int | PolyForm] = {name: value}
    for k, existing in fixed.items():
        if isinstance(existing, PolyForm) and name in forms.names(existing):
            updated = forms.substitute_bounded(existing, repl)
            if updated is None:
                return False
            const = forms.as_constant(updated)
            updates[k] = updated if const is None else const
    fixed.update(updates)
    fixed[name] = value
    return True


def _solve_unit(diff: PolyForm) -> tuple[str, PolyForm] | None:
    """Solve `diff == 0` for a name whose reduced coefficient is 1 or -1 and that appears nowhere else in `diff`."""
    g = gcd(*(c for _, c in diff.terms))
    if g > 1:
        diff = PolyForm(tuple((m, c // g) for m, c in diff.terms))
    candidates: list[tuple[str, int]] = []
    for mono, c in diff.terms:
        if abs(c) != 1 or len(mono) != 1 or not isinstance(mono[0], str):
            continue
        name = mono[0]
        if sum(1 for m, _ in diff.terms if name in m) == 1 and not _inside_floor(diff, name):
            candidates.append((name, c))
    if not candidates:
        return None
    name, coeff = max(candidates, key=lambda pair: pair[0])
    rest = PolyForm(tuple(term for term in diff.terms if term[0] != (name,)))
    return name, forms.neg(rest) if coeff == 1 else rest


def _solve_upper(diff: PolyForm) -> tuple[str, int | PolyForm] | None:
    """Solve `diff <= 0` for a name whose reduced coefficient is 1 and that appears nowhere else in `diff`."""
    if len(diff.terms) > forms.MAX_TERMS + 1:
        return None
    g = gcd(*(abs(c) for _, c in diff.terms))
    if g > 1:
        diff = PolyForm(tuple((m, c // g) for m, c in diff.terms))
    candidates: list[str] = []
    for mono, c in diff.terms:
        if c != 1 or len(mono) != 1 or not isinstance(mono[0], str):
            continue
        name = mono[0]
        if sum(1 for m, _ in diff.terms if name in m) == 1 and not _inside_floor(diff, name):
            candidates.append(name)
    if not candidates:
        return None
    name = max(candidates)
    rest = PolyForm(tuple(term for term in diff.terms if term[0] != (name,)))
    bound = forms.neg(rest)
    const = forms.as_constant(bound)
    return name, bound if const is None else const


def _check_fixed(
    within: tuple[tuple[str, Dim], ...],
    fixed: Mapping[str, int | PolyForm],
    low: Mapping[str, int],
    high: Mapping[str, int],
    excluded: Mapping[str, set[int]],
    divisors: Mapping[str, int],
    neq_pairs: Sequence[tuple[str, str]],
) -> None:
    """Check inequalities, exclusions, `!=` pairs and divisors once fixed names are written as their values."""
    for a, b in neq_pairs:
        sa = forms.substitute(forms.atom(a), fixed)
        sb = forms.substitute(forms.atom(b), fixed)
        if sa == sb:
            raise Contradiction(f"the facts contradict each other: {a} cannot differ from {b}")
    for who, bound in within:
        if isinstance(bound, AnyDim):
            continue
        sub_who = forms.substitute_bounded(forms.atom(who), fixed)
        sub_bound = forms.const(bound) if isinstance(bound, int) else forms.substitute_bounded(bound, fixed)
        if sub_who is None or sub_bound is None:
            continue
        diff = forms.sub(sub_bound, sub_who)
        _, top, _ = _interval(diff, low, high)
        if top is not None and top < 0:
            raise Contradiction(f"the facts contradict each other: {who} cannot be at most {fmt(bound)}")
    for who, val in fixed.items():
        if isinstance(val, int):
            if val in excluded.get(who, ()):
                raise Contradiction(f"the facts contradict each other: {who} cannot be {val}")
            d = divisors.get(who, 1)
            if d > 1 and val % d != 0:
                raise Contradiction(
                    f"the facts contradict each other: {who} would be {val}, which is not a multiple of {d}"
                )
        else:
            d = divisors.get(who, 1)
            if d > 1:
                step = _form_divisor(val, divisors)
                shared = gcd(step, d)
                if shared > 1 and forms.constant(val) % shared != 0:
                    raise Contradiction(
                        f"the facts contradict each other: {who} is {fmt(val)}, which is never a multiple of {d}"
                    )


def _rewritten(
    within: tuple[tuple[str, Dim], ...], fixed: Mapping[str, int | PolyForm]
) -> tuple[tuple[str, Dim], ...]:
    """The facts `name <= size` over the names left once the fixed ones are written as their values."""
    out: list[tuple[str, Dim]] = []
    for who, bound in within:
        value = fixed.get(who)
        if isinstance(value, int):
            continue
        offset = 0
        if value is not None:
            single = forms.as_name(value)
            if single is not None:
                who = single
            else:
                linear = forms.as_linear(value)
                if linear is None or linear[1] != 1 or isinstance(bound, AnyDim):
                    continue
                who = linear[0]
                offset = linear[2]
        if isinstance(bound, PolyForm):
            sub_bound = forms.substitute_bounded(bound, fixed)
            if sub_bound is None:
                continue
            bound = sub_bound
        if offset:
            if isinstance(bound, AnyDim):
                continue
            bound = (
                bound - offset
                if isinstance(bound, int)
                else forms.sub(bound, forms.const(offset))
            )
        if isinstance(bound, PolyForm):
            const = forms.as_constant(bound)
            if const is not None:
                bound = const
            elif who in forms.names(bound):
                continue
        if (who, bound) not in out:
            out.append((who, bound))
    return tuple(out)


def _check(low: Mapping[str, int], high: Mapping[str, int]) -> None:
    for who, most in high.items():
        least = low.get(who, 0)
        if most < least:
            raise Contradiction(f"the facts contradict each other: {who} would be at least {least} and at most {most}")


def _interval(
    value: Dim,
    low: Mapping[str, int],
    high: Mapping[str, int],
) -> tuple[int | None, int | None, bool]:
    """The least and greatest value of a formula when each name keeps to its bounds, and whether it holds a division.

    Every atom is at least 0, so a product of atoms runs from the product
    of their least values to the product of their greatest. A division is
    bounded by itself, which `Facts.bounds` relaxes where that finds no
    bound; it is told here, where every atom is read anyway.
    """
    if isinstance(value, int):
        return value, value, False
    if isinstance(value, AnyDim):
        return None, None, False
    least: int | None = 0
    most: int | None = 0
    divided = False
    for mono, c in value.terms:
        small: int = 1
        large: int | None = 1
        for atom in mono:
            if isinstance(atom, str):
                a, b = low.get(atom, 0), high.get(atom)
            else:
                divided = True
                a, b = _atom_interval(atom, low, high)
            small *= a
            large = 0 if b == 0 or large == 0 else None if large is None or b is None else large * b
        if c > 0:
            least = None if least is None else least + c * small
            most = None if most is None or large is None else most + c * large
        else:
            least = None if least is None or large is None else least + c * large
            most = None if most is None else most + c * small
    return least, most, divided


def _mixed(value: PolyForm, within: tuple[tuple[str, Dim], ...]) -> bool:
    """Whether relaxing the divisions of a form may bound it where its interval did not.

    A relaxed term keeps its sign, so a form whose terms over names all
    have one sign stays unbounded on the side its interval was: the
    unbounded name is still in a term of that sign. A fact `name <= size`
    is tried in place of a name, which may be inside a division only
    before it is relaxed, so with such facts the relaxation is tried.
    """
    if within:
        return True
    signs = {c > 0 for m, c in value.terms if m}
    return len(signs) == 2


def _atom_interval(
    atom: str | Floor,
    low: Mapping[str, int],
    high: Mapping[str, int],
) -> tuple[int, int | None]:
    if isinstance(atom, str):
        return low.get(atom, 0), high.get(atom)
    least, most, _ = _interval(atom.inner, low, high)
    return (
        0 if least is None else max(0, least // atom.div),
        None if most is None else most // atom.div,
    )


def _inside_floor(value: PolyForm, who: str) -> bool:
    return any(isinstance(a, Floor) and who in forms.names(a.inner) for mono, _ in value.terms for a in mono)

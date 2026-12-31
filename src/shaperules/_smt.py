"""Isolated Z3-backed SMT proof layer for integer size constraints.

All `import z3` calls live here, loaded lazily on first use. An answer
depends only on the question:

- A question is asked about the facts that its names reach (`_views`). Facts
  about other names do not change its answer where they hold at some sizes.
- Where it only compares names that differ by an integer, it is decided in
  Python (`_order`).
- A few small sizes are tried next (`_witness`). One that breaks a claim
  shows that it has no proof, and Z3 is not asked.
- Every query gets a `z3.Context` of its own. In a shared one, earlier
  queries number the terms, and the numbers steer the search.
- `Facts` reach Z3 sorted, since equal `Facts` can be stated in any order.
- `z3.SimpleSolver` runs the SMT core alone. `z3.Solver` first tries
  tactics with wall-clock timeouts, so its answers depend on the load.
- The steps that decide real polynomial systems exactly (`nra`) are off:
  `rlimit` does not count their work, and two variables can take minutes.
- `_BASE`, `_PASSES`, `_LARGEST`, `_MAX_BITS`, `_FULL_BITS` and `_MAX_SPLITS`
  keep the rest of the work that `rlimit` does not count small: long integers,
  and long products.
- A question that the short passes leave open is asked again with the facts put
  into it (`_rewritten`), exactly and in Python. A step for equalities is in no
  pass: in Z3 it is one of the tactics above.

Every solver sets an explicit `rlimit`, and `z3.unknown` is inconclusive
(`None` or `False` for proofs).

Every symbolic variable is a non-negative integer (`>= 0`). Every
`Floor(inner, div)` atom translates to Z3 integer division `/`, which
is Euclidean division for positive `div > 0` and matches Python `//`
for all integers (positive, zero, and negative). Every `AnyDim`
allocates a fresh non-negative integer variable so two `ANY` values
never alias.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cached_property, lru_cache, reduce, wraps
from itertools import islice
from math import gcd, isqrt, lcm
from operator import mul
from typing import TYPE_CHECKING, Any, Generic, Literal, ParamSpec, TypeVar

from . import _order, _witness, forms
from ._context import _LAYOUT_Z3_COST, charge_layout
from .forms import Floor, PolyForm

if TYPE_CHECKING:
    from .cases import Condition
    from .dims import Dim
    from .facts import Facts
    from .layout import Layout

DEFAULT_RLIMIT = 100_000
"""Default Z3 resource limit of the first pass of a query."""

_BASE: Mapping[str, bool | int] = {
    "ctrl_c": False,
    "smt.arith.nl.nra": False,
    "smt.arith.nl.nra_check_assignment": False,
    "smt.arith.nl.grobner_max_simplified": 50,
}
_NO_BRANCHING, _NO_GROBNER = {"smt.arith.nl.branching": False}, {"smt.arith.nl.grobner": False}
_NO_BOUNDS = {"smt.arith.nl.optimize_bounds": False}
_PASSES: tuple[tuple[Mapping[str, bool], float, bool], ...] = (
    ({}, 0.05, False),
    (_NO_BRANCHING, 0.05, False),
    (_NO_GROBNER, 0.05, False),
    (_NO_BOUNDS, 1, True),
    ({**_NO_BOUNDS, **_NO_BRANCHING}, 3, True),
    ({**_NO_BOUNDS, **_NO_GROBNER}, 3, True),
)
"""What each pass changes, how many times `rlimit` it gets, and whether it assumes that no size is over `_LARGEST`.

A long query gets less (`_FULL_BITS`). The next pass runs where the last says `unknown`. In the few steps of the
short ones, no integer gets long."""

_LARGEST = 2**256
"""Without a bound, integers can double in length again and again in the search, and `rlimit` does not count that."""

_MAX_BITS = 512
"""The longest integer Z3 is given: with longer ones, even a short pass can take 10 s."""

_FULL_BITS = 2048
"""How long the integers of a query may be in all, in bits, before a pass gets fewer steps.

A step takes longer on longer integers, and `rlimit` does not count that. A rewritten question over it is not asked."""

_MAX_SPLITS = 2**13
"""How many splits in two the products of one formula may have in all: a product of `k` factors has about `2**k`."""

_MAX_ATOMS = 256
"""How many atoms a formula may hold once the facts are put into it: `b == a*a`, `c == b*b` and so on double them."""

_MAX_REMAINDERS = 64
"""The largest divisor of a floored division in a quadratic equation that `_sizes` solves."""

_MAX_WAYS = 4
"""How many parts of a condition joined by "or" are tried one by one before Z3 is asked."""

_MAX_OPEN_PINS = 3
"""`_solve_unique_impl` stops looking for pinned names after this many it cannot decide."""

_MAX_MINIMIZE_STEPS = 32
"""The most binary-search Z3 queries `find_minimal_model` makes for the sum or for one variable."""

OPEN = _order.OPEN

_RANK = "rank>="
_DIVIDES = "%"

_NEGATED = {"==": "!=", "!=": "==", "<=": ">", ">=": "<", "<": ">=", ">": "<="}

TriResult = Literal["sat", "unsat", "unknown"]
Stated = tuple[tuple[str, str, "Dim"], ...]
Rewritten = tuple[tuple["str | PolyForm", str, "Dim"], ...]
Equation = tuple["Dim | int", "Dim | int"]
Constraint = tuple[str, "Dim | int", "Dim | int"]

_P = ParamSpec("_P")
_R = TypeVar("_R")
_T = TypeVar("_T")


class _TooLong(Exception):
    """An integer is too long for Z3, which leaves the question undecided."""


def _or_undecided(answer: Any) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Answer `answer` where an integer is too long for Z3."""

    def wrap(query: Callable[_P, _R]) -> Callable[_P, _R]:
        undecided: _R = answer

        @wraps(query)
        def asked(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                return query(*args, **kwargs)
            except _TooLong:
                return undecided

        return asked

    return wrap


def _z3() -> tuple[Any, Any]:
    """Return `(z3_module, new_context)`, loading `z3` lazily."""
    import z3

    return z3, z3.Context()


@lru_cache(maxsize=1)
def _known_params() -> frozenset[str]:
    """The names of the SMT core's parameters in the installed Z3: older versions lack some."""
    z3, ctx = _z3()
    found = z3.SimpleSolver(ctx=ctx).param_descrs()
    return frozenset(found.get_name(i).removeprefix("smt.") for i in range(found.size()))


def _fact_key(fact: tuple[str, str, Dim]) -> tuple[object, ...]:
    who, relation, bound = fact
    if isinstance(bound, int):
        return (who, relation, 0, bound)
    if isinstance(bound, PolyForm):
        return (who, relation, 1, forms._poly_key(bound))
    return (who, relation, 2)


@lru_cache(maxsize=2048)
def _canonical(stated: Stated) -> Stated:
    """The facts Z3 reads, each once and sorted: equal `Facts` ask the same question."""
    return tuple(sorted({fact for fact in stated if fact[1] != _RANK}, key=_fact_key))


class _Groups:
    """Facts in groups: two facts are in one where they share a name, or others link them."""

    __slots__ = ("stated", "_group", "_facts", "_linked", "_held", "_seen", "_compared")

    def __init__(self, stated: Stated) -> None:
        self.stated = stated
        first: dict[str, str] = {}
        linked: list[str] = []

        def root(name: str) -> str:
            while (up := first.setdefault(name, name)) != name:
                first[name] = name = first[up]
            return name

        for who, _, bound in stated:
            at = root(who)
            if isinstance(bound, PolyForm):
                linked.append(who)
                for name in forms.names(bound):
                    first[root(name)] = at
        self._group = {name: root(name) for name in tuple(first)}
        self._linked = {self._group[name] for name in linked}
        facts: dict[str, list[tuple[str, str, Dim]]] = {}
        for fact in stated:
            facts.setdefault(self._group[fact[0]], []).append(fact)
        self._facts = {group: tuple(some) for group, some in facts.items()}
        self._held: dict[str, bool] = {}
        self._seen: dict[frozenset[str], tuple[Stated, ...]] = {}
        self._compared: dict[tuple[object, ...], Any] = {}

    def _holds(self, group: str) -> bool:
        """Whether some sizes are known to keep to the facts of `group`."""
        held = self._held.get(group)
        if held is None:
            held = self._held[group] = _check_stated_sat_cached(self._facts[group], DEFAULT_RLIMIT) is True
        return held

    def views(self, names: Iterable[str]) -> tuple[Stated, ...]:
        """The facts that `names` reach, then all of them. All of them alone where the others may contradict."""
        if len(self._facts) < 2:
            if self._facts and self._group.keys().isdisjoint(names) and self._holds(next(iter(self._facts))):
                return (), self.stated
            return (self.stated,)
        reached = frozenset(self._group[name] for name in names if name in self._group)
        found = self._seen.get(reached)
        if found is None:
            if len(reached) == len(self._facts) or not all(
                self._holds(group) for group in self._facts if group not in reached
            ):
                found = (self.stated,)
            elif len(reached) == 1:
                found = self._facts[next(iter(reached))], self.stated
            else:
                found = tuple(fact for fact in self.stated if self._group[fact[0]] in reached), self.stated
            if len(self._seen) >= _MOST_VIEWS:
                self._seen.clear()
            self._seen[reached] = found
        return found

    def compared(self, left: Dim | int, op: str, right: Dim | int) -> _order.Verdict:
        """`compared`, kept."""
        if op == "!=":
            equal = self.compared(left, "==", right)
            return not equal if isinstance(equal, bool) else equal
        key = left, op, right
        found: _order.Verdict = self._compared.get(key, _MISSING)
        if found is not _MISSING:
            return found
        if len(self._compared) >= _MOST_COMPARED:
            self._compared.clear()
        self._compared[key] = found = self._compare(left, op, right)
        return found

    def _compare(self, left: Dim | int, op: str, right: Dim | int) -> _order.Verdict:
        claim = _order.read(left, op, right)
        if claim is None:
            return OPEN
        names: set[str] = set()
        _collect_names(left, names)
        _collect_names(right, names)
        group = self._group.get(next(iter(names))) if len(names) == 1 else None
        # A name that no fact ties to another needs only its own facts, not whether the others hold.
        facts = self._facts[group] if group is not None and group not in self._linked else self.views(names)[0]
        order = _order.order(facts)
        if order.holds is not True:
            return OPEN
        return order.verdict(claim)


_MISSING = object()

_MOST_COMPARED = 4096
"""How many comparisons are kept with the facts they were asked under."""

_MOST_VIEWS = 1024
"""How many sets of groups are kept with the facts that they hold."""


@lru_cache(maxsize=1024)
def _groups(stated: Stated) -> _Groups:
    return _Groups(_canonical(stated))


_last_groups: tuple[Stated, _Groups] | None = None


def _groups_of(stated: Stated) -> _Groups:
    """`_groups`, without a look at the facts where they are the object asked about last."""
    global _last_groups
    last = _last_groups
    if last is None or last[0] is not stated:
        _last_groups = last = stated, _groups(stated)
    return last[1]


def compared(stated: Stated, left: Dim | int, op: str, right: Dim | int) -> _order.Verdict:
    """Whether `left op right` holds at every size the facts allow (True), at none (False), or at some only (None).

    `OPEN` where the comparison or a fact that it reaches says more than how two names differ, so that `_order`
    does not decide it.
    """
    return _groups_of(stated).compared(left, op, right)


def was_compared(stated: Stated, left: Dim | int, op: str, right: Dim | int) -> bool:
    """Whether the answer of `compared` is kept."""
    return (left, op, right) in _groups_of(stated)._compared


def _views(stated: Stated, sizes: Iterable[Dim | int]) -> tuple[Stated, ...]:
    """The facts to ask a question over `sizes` about: those its names reach, then all where these leave it open.

    A solution of the question under the facts it reaches and one of the other facts make one of both, as they share
    no name. So the answer is the same, and the short question comes back where the long one never does.
    """
    if not stated:
        return ((),)
    names: set[str] = set()
    for size in sizes:
        _collect_names(size, names)
    return _groups_of(stated).views(names)


def _put(form: PolyForm, put: Mapping[str, PolyForm]) -> PolyForm:
    """`forms.substitute`, or `_TooLong` where the formula would get larger than a size may be."""
    seen: dict[Floor, PolyForm] = {}

    def _walk(part: PolyForm) -> PolyForm:
        if not any(name in put for name in forms.names(part)):
            return part
        out = forms.ZERO
        for mono, coeff in part.terms:
            term = forms.const(coeff)
            for atom in mono:
                if isinstance(atom, str):
                    factor = put.get(atom) or forms.atom(atom)
                else:
                    cached = seen.get(atom)
                    if cached is None:
                        cached = forms.floor_div(_walk(atom.inner), atom.div)
                        seen[atom] = cached
                    factor = cached
                term = _short(forms.mul(term, factor))
            out = _short(forms.add(out, term))
        return out

    return _walk(form)


def _short(form: PolyForm) -> PolyForm:
    if len(form.terms) > forms.MAX_TERMS or any(coeff.bit_length() > _MAX_BITS for _, coeff in form.terms):
        raise _TooLong
    if not forms.within(form, atoms=_MAX_ATOMS):
        raise _TooLong
    return form


def _shared(form: PolyForm) -> tuple[forms.Monomial, PolyForm]:
    """The atoms that every term of `form` holds, and `form` without them and without the integer all terms share."""
    if not form.terms:
        return (), form
    first = form.terms[0][0]
    shared = tuple(
        atom for atom in dict.fromkeys(first) for _ in range(min(mono.count(atom) for mono, _ in form.terms))
    )
    rest = forms.exact_div(form, PolyForm(((shared, gcd(*(coeff for _, coeff in form.terms))),)))
    assert rest is not None
    return shared, rest


def _solved(zero: PolyForm) -> tuple[str, PolyForm] | None:
    """A name and the formula that it is equal to where `zero` is 0: of several, one whose formula is never negative."""
    found = None
    for mono, coeff in zero.terms:
        if len(mono) == 1 and isinstance(mono[0], str) and abs(coeff) == 1:
            rest = forms.sub(zero, PolyForm(((mono, coeff),)))
            if mono[0] not in forms.names(rest):
                step = mono[0], forms.scale(rest, -coeff)
                if _never_below_0(step[1]):
                    return step
                found = found or step
    if found is None and (sizes := _sizes(zero)) is not None and len(sizes) < 2:
        # Where no size fits, a negative one: `_rewritten` then states that it is not, which no size keeps to.
        return forms.names(zero)[0], forms.const(sizes.pop() if sizes else -1)
    return found


def _sizes(zero: PolyForm) -> set[int] | None:
    """Every size at which `zero` is 0, for a quadratic in one name that may hold one floored division, else None."""
    if len(forms.names(zero)) != 1:
        return None
    (name,) = forms.names(zero)
    divisions = {atom for mono, _ in zero.terms for atom in mono if isinstance(atom, Floor)}
    dividends = [zero]
    if divisions:
        floor = divisions.pop()
        times = dict(zero.terms).get((floor,), 0)
        rest = forms.sub(zero, forms.scale(forms.atom(floor), times))
        if divisions or floor.div > _MAX_REMAINDERS:
            return None
        # `x // d` is `(x - r) / d` for a remainder `r`. A product that holds the division stays, and is refused below.
        whole = forms.add(forms.scale(rest, floor.div), forms.scale(floor.inner, times))
        dividends = [forms.sub(whole, forms.const(times * r)) for r in range(floor.div)]
    found: set[int] = set()
    for form in dividends:
        terms = dict(form.terms)
        a, b, c = terms.pop((name, name), 0), terms.pop((name,), 0), terms.pop((), 0)
        if terms or not (a or b):
            return _monotone_sizes(zero, name) if not forms.has_floor(zero) else None
        if not a:
            found.update([-c // b] if c % b == 0 else [])
        elif (square := b * b - 4 * a * c) >= 0 and isqrt(square) ** 2 == square:
            found.update(top // (2 * a) for top in (-b - isqrt(square), -b + isqrt(square)) if top % (2 * a) == 0)
    return {size for size in found if size >= 0 and forms.evaluate(zero, {name: size}) == 0}


def _monotone_sizes(zero: PolyForm, name: str) -> set[int] | None:
    """Every non-negative integer solution of a strictly monotone floor-free univariate polynomial `zero == 0`."""
    non_const = [(mono, coeff) for mono, coeff in zero.terms if mono]
    if not non_const:
        return None
    if all(coeff < 0 for _, coeff in non_const):
        zero = forms.neg(zero)
        non_const = [(mono, -coeff) for mono, coeff in non_const]
    elif not all(coeff > 0 for _, coeff in non_const):
        return None
    target = -forms.constant(zero)
    if target < 0:
        return set()
    if target == 0:
        return {0}
    if target.bit_length() > _MAX_BITS:
        return None
    min_deg = min(len(mono) for mono, _ in non_const)
    max_deg = max(len(mono) for mono, _ in non_const)
    if max_deg > 64:
        return None
    poly = forms.add(zero, forms.const(target))
    lo, hi = 0, 1 << (target.bit_length() // min_deg + 1)
    while lo < hi:
        mid = (lo + hi) // 2
        if forms.evaluate(poly, {name: mid}) < target:
            lo = mid + 1
        else:
            hi = mid
    return {lo} if forms.evaluate(poly, {name: lo}) == target else set()


def _next_step(zeros: list[PolyForm], divided: list[tuple[PolyForm, int]]) -> tuple[str, PolyForm] | None:
    """A name that `_rewritten` can leave out, and the formula for it."""
    fallback: tuple[str, PolyForm] | None = None
    for zero in zeros:
        step = _solved(zero)
        if step is not None:
            if _never_below_0(step[1]):
                return step
            fallback = fallback or step
    if fallback is not None:
        return fallback
    for size, divisor in divided:
        linear = forms.as_linear(size)
        if linear is not None and linear[2] == 0:
            # The factor and the divisor share nothing, so `divisor` divides the name. No name of a user has a space.
            return linear[0], forms.scale(forms.atom(f"{linear[0]} /{divisor}"), divisor)
    return None


def _never_below_0(form: PolyForm) -> bool:
    low = forms.lower_bound(form)
    return low is not None and low >= 0


@lru_cache(maxsize=2048)
def _rewritten(stated: Stated, equations: tuple[Equation, ...] = ()) -> tuple[Mapping[str, PolyForm], Rewritten]:
    """`stated` and `equations` in fewer names, and the formula for each name that is left out.

    A name that a fact makes equal to a formula becomes that formula, and one
    that a quadratic equation gives one size becomes that size. A name that
    `d` divides becomes `d` times a new name: where 8 divides `n`, both `n`
    and `8*(n//8)` become `8*k`. A formula that may be negative is stated not
    to be, as no size is. Each step takes away a name or a divisor, so the
    steps end.
    """
    stated_set = frozenset(stated)
    zeros = [diff for left, right in equations if (diff := _difference(left, right)) is not None]
    divided: list[tuple[PolyForm, int]] = []
    others: list[tuple[PolyForm, str, Dim]] = []
    for who, relation, bound in stated:
        size = forms.atom(who)
        diff = _difference(size, bound)
        if relation == _DIVIDES:
            assert isinstance(bound, int)
            divided.append((size, bound))
        elif diff is not None and (relation == "==" or _mirrored(who, relation, bound) in stated_set):
            zeros.append(diff)
        else:
            others.append((size, relation, bound))
    steps: list[tuple[str, PolyForm]] = []
    try:
        zeros = list(dict.fromkeys(_reduced(zero, 0)[0] for zero in zeros if zero.terms))
        divided = [part for size, divisor in divided if (part := _reduced(size, divisor))[1] > 1]
        while True:
            step = _next_step(zeros, divided)
            if step is None:
                break
            steps.append(step)
            var, repl = step
            if not _never_below_0(repl):
                others.append((repl, ">=", 0))
            now = {var: repl}
            zeros = list(dict.fromkeys(
                _reduced(z, 0)[0]
                for zero in zeros
                if (z := _put(zero, now) if var in forms.names(zero) else zero).terms
            ))
            if divided:
                divided = [
                    part
                    for size, divisor in divided
                    if (
                        part := _reduced(_put(size, now), divisor) if var in forms.names(size) else (size, divisor)
                    )[1] > 1
                ]
        put: dict[str, PolyForm] = {}
        for name, form in reversed(steps):
            put[name] = _put(form, put)
        facts = [(_put(size, put), op, _put(bound, put) if isinstance(bound, PolyForm) else bound)
                 for size, op, bound in others]
    except _TooLong:
        return ({}, stated) if not equations else _rewritten(stated)
    return put, (*((zero, "==", 0) for zero in zeros), *((size, _DIVIDES, by) for size, by in divided), *facts)


def _mirrored(who: str, relation: str, bound: Dim) -> tuple[str, str, Dim] | None:
    """The fact that, beside `who relation bound`, makes the two equal."""
    if isinstance(bound, int):
        return (who, {"<=": ">=", ">=": "<="}.get(relation, relation), bound) if relation in ("<=", ">=") else None
    other = forms.as_name(bound)
    return (other, "<=", forms.atom(who)) if other is not None and relation == "<=" else None


def _reduced(size: PolyForm, divisor: int) -> tuple[PolyForm, int]:
    """`divisor` divides `size`, without the integer factor that they share: `4 | 6*n` is `2 | 3*n`."""
    common = gcd(divisor, *(coeff for _, coeff in size.terms))
    if common <= 1:
        return size, divisor
    return PolyForm(tuple((mono, coeff // common) for mono, coeff in size.terms)), divisor // common


def _tried(stated: Stated, sizes: Sequence[Dim | int], *equations: Equation) -> Iterator[_witness.Sizes]:
    """The assignments that a question over `sizes` is tried at, first those at which `equations` hold.

    None where one of `sizes` is `ANY`.
    """
    asked = _witness.names_of(sizes)
    if asked is None:
        return
    put = _rewritten(stated)[0]
    solved = _rewritten(stated, equations)[0] if equations else put
    if solved != put:
        yield from _witness.points(solved, stated, asked)
    yield from _witness.points(put, stated, asked)


def stated_names(stated: Stated) -> set[str]:
    """Every name that the facts mention."""
    found = {who for who, *_ in stated}
    for *_, bound in stated:
        _collect_names(bound, found)
    return found


def _is_any(value: object) -> bool:
    """Whether `value` is an `AnyDim` without importing `dims` at module load."""
    return not isinstance(value, (int, PolyForm))


class _Env:
    """Maps named size variables and fresh `ANY` slots to Z3 integer expressions.

    With `put`, the formulas of `_rewritten`, a question is translated in its rewritten form.
    """

    __slots__ = ("z3", "ctx", "put", "changed", "vars", "anys", "products", "bits", "dropped", "conditions")

    def __init__(self, z3: Any, ctx: Any, put: Mapping[str, PolyForm] | None = None) -> None:
        self.z3 = z3
        self.ctx = ctx
        self.put = put
        self.changed = bool(put)
        self.vars: dict[str, Any] = {}
        self.anys: list[Any] = []
        self.products: dict[int, tuple[Any, Any]] = {}
        self.bits = 0
        self.dropped = False
        self.conditions: dict[Condition, tuple[Any, int]] = {}

    def split(self, factors: list[Any], most: int) -> list[Any]:
        """At most `most` factors with the product of `factors`: a new variable stands for each group."""
        while len(factors) > most:
            groups = [factors[i:i + most] for i in range(0, len(factors), most)]
            factors = [self.named(reduce(mul, group)) if len(group) > 1 else group[0] for group in groups]
        return factors

    def named(self, product: Any) -> Any:
        """The variable that `domain` makes equal to `product`."""
        new = self.z3.Int(f"p:{len(self.products)}", ctx=self.ctx)
        return self.products.setdefault(product.get_id(), (new, product))[0]

    def int(self, value: int) -> Any:
        if value.bit_length() > _MAX_BITS:
            raise _TooLong
        self.bits += value.bit_length()
        return self.z3.IntVal(value, ctx=self.ctx)

    def var(self, name: str) -> Any:
        expr = self.vars.get(name)
        if expr is None:
            # Prefix named variables so they can never collide with fresh ANY slots (`a:0`, ...).
            expr = self.z3.Int(f"v:{name}", ctx=self.ctx)
            self.vars[name] = expr
        return expr

    def fresh_any(self) -> Any:
        expr = self.z3.Int(f"a:{len(self.anys)}", ctx=self.ctx)
        self.anys.append(expr)
        return expr

    def domain(self) -> list[Any]:
        """What holds for the variables: sizes are not negative, and a new one is equal to its product."""
        out = [expr >= 0 for expr in self.vars.values()]
        out.extend(expr >= 0 for expr in self.anys)
        out.extend(name == product for name, product in self.products.values())
        return out


def _new_solver(z3: Any, ctx: Any, rlimit: int, params: Mapping[str, bool | int] = _BASE) -> Any:
    solver = z3.SimpleSolver(ctx=ctx)
    solver.set("rlimit", rlimit)
    for name, value in params.items():
        if name.removeprefix("smt.") in _known_params():
            solver.set(name, value)
    return solver


class _Question(Generic[_T]):
    """`stated` and what `build` translates beside it: as written, and rewritten where that leaves it open."""

    def __init__(
        self,
        stated: Stated,
        build: Callable[[_Env], _T],
        names: Sequence[str] = (),
        equations: tuple[Equation, ...] = (),
    ) -> None:
        self._stated, self._build, self._equations, self._pinning = stated, build, equations, bool(names)
        env = _Env(*_z3())
        for name in names:
            env.var(name)
        self._written = env, stated_to_z3(stated, env), build(env)
        self._model: tuple[_Env, Any] = env, None
        self.names, self.built = tuple(sorted(env.vars)), self._written[-1]

    @cached_property
    def _in_fewer_names(self) -> tuple[_Env, list[Any], _T] | None:
        """The question under `_rewritten`, None where that is the question as written or its integers are long in all.

        Formulas with long integers put into each other give longer ones in higher products: there even a short pass
        can take 15 s, where the question as written takes 0.1 s.
        """
        put, facts = _rewritten(self._stated, self._equations)
        env = _Env(*_z3(), put)
        try:
            out = env, stated_to_z3(facts, env), self._build(env)
        except _TooLong:
            return None
        return out if env.changed and env.bits <= _FULL_BITS else None

    def decide(self, ask: Callable[[_Env, _T], Sequence[Any]], rlimit: int) -> TriResult:
        """Whether what `ask` gives has a solution beside the facts. `size` then reads the one found."""
        nothing: tuple[_Env, TriResult, Any] = self._written[0], "unknown", None
        env, verdict, model = next((found for found in self._answers(ask, rlimit) if found[1] != "unknown"), nothing)
        self._model = env, model
        return verdict

    def _answers(
        self, ask: Callable[[_Env, _T], Sequence[Any]], rlimit: int
    ) -> Iterator[tuple[_Env, TriResult, Any]]:
        env, facts, built = self._written
        short = sum(not bounded for *_, bounded in _PASSES)
        written = _decide(env, [*facts, *ask(env, built)], rlimit)
        # Which names are found pinned depends on the solutions, so with `names` those of the question as written count.
        yield from written if self._pinning else islice(written, short)
        if self._in_fewer_names is not None:
            env, facts, built = self._in_fewer_names
            yield from islice(_decide(env, [*facts, *ask(env, built)], rlimit), short + 1)
        yield from written

    def size(self, name: str) -> int:
        """The size of `name` in the solution that `decide` found last."""
        env, model = self._model
        return _eval_int(model, to_z3(forms.atom(name), env))


def _decide(env: _Env, asserted: Sequence[Any], rlimit: int) -> Iterator[tuple[_Env, TriResult, Any]]:
    """Pass by pass, whether `asserted` has a solution, and a model of one, over the non-negative `env` variables."""
    most = _FULL_BITS / max(1, env.bits)
    for changed, times, bounded in _PASSES:
        # A Groebner basis would put a named product back into the long ones. A few steps of it are cheap, but not
        # where formulas are put into each other: there one short pass took 8 s.
        base = {**_BASE, **_NO_GROBNER} if env.products and (bounded or env.put is not None) else _BASE
        solver = _new_solver(env.z3, env.ctx, max(1, int(rlimit * min(times, most))), {**base, **changed})
        solver.add(env.domain())
        solver.add(asserted)
        sizes = (*env.vars.values(), *env.anys) if bounded else ()
        verdict = _check(solver, env.z3, [size <= _LARGEST for size in sizes])
        if verdict == "sat":
            # A fact left out could still refuse the model.
            yield (env, "unknown", None) if env.dropped else (env, "sat", solver.model())
            return
        yield env, verdict, None


def _and(z3: Any, ctx: Any, parts: Sequence[Any]) -> Any:
    if not parts:
        return z3.BoolVal(True, ctx=ctx)
    if len(parts) == 1:
        return parts[0]
    return z3.And(*parts)


def _or(z3: Any, ctx: Any, parts: Sequence[Any]) -> Any:
    if not parts:
        return z3.BoolVal(False, ctx=ctx)
    if len(parts) == 1:
        return parts[0]
    return z3.Or(*parts)


def to_z3(expr: Dim | int, env: _Env) -> Any:
    """Translate a `Dim` or `int` into a Z3 `ArithRef`."""
    if isinstance(expr, int):
        return env.int(expr)
    if _is_any(expr):
        return env.fresh_any()
    assert isinstance(expr, PolyForm)
    if env.put:
        expr = _put(expr, env.put)
    if not expr.terms:
        return env.z3.IntVal(0, ctx=env.ctx)
    summands: list[Any] = []
    most = max(2, (_MAX_SPLITS // len(expr.terms)).bit_length() - 1)
    for mono, coeff in expr.terms:
        if not mono:
            summands.append(env.int(coeff))
            continue
        factors: list[Any] = []
        for atom in mono:
            if isinstance(atom, str):
                factors.append(env.var(atom))
            else:
                assert isinstance(atom, Floor)
                factors.append(to_z3(atom.inner, env) / env.int(atom.div))
        factors = env.split(factors, most)
        if coeff != 1:
            factors.insert(0, env.int(coeff))
        summands.append(reduce(mul, factors))
    if len(summands) == 1:
        return summands[0]
    total = summands[0]
    for summand in summands[1:]:
        total = total + summand
    return total


def compare_to_z3(left: Dim | int, op: str, right: Dim | int, env: _Env) -> Any:
    """Translate `left op right`.

    Rewritten, both sides lose the factor that they share. No atom is
    negative, so `b*x <= b*y` holds where `b == 0` or `x <= y`, and
    `b*x != b*y` where `b != 0` and `x != y`.
    """
    diff = _difference(left, right) if env.put is not None else None
    if diff is None:
        return _witness.OPERATORS[op](to_z3(left, env), to_z3(right, env))
    shared, rest = _shared(_put(diff, env.put or {}))
    holds = _witness.OPERATORS[op](to_z3(rest, env), env.int(0))
    if not shared:
        return holds
    env.changed = True
    factors = [to_z3(forms.atom(atom), env) for atom in dict.fromkeys(shared)]
    if op in ("==", "<=", ">="):
        return _or(env.z3, env.ctx, [*(factor == 0 for factor in factors), holds])
    return _and(env.z3, env.ctx, [*(factor != 0 for factor in factors), holds])


def stated_to_z3(stated: Stated | Rewritten, env: _Env) -> list[Any]:
    """Translate `Facts._stated` entries into Z3 constraints, skipping `rank>=`.

    A fact with an integer too long for Z3 is left out: what the others prove still holds.
    """
    out: list[Any] = []
    for fact in stated:
        try:
            out.extend(_fact_to_z3(fact, env))
        except _TooLong:
            env.dropped = True
    return out


def _fact_to_z3(fact: tuple[str | PolyForm, str, Dim], env: _Env) -> list[Any]:
    who, relation, bound = fact
    if relation == _RANK or (_is_any(bound) and relation in ("<=", "==")):
        return []
    size = forms.atom(who) if isinstance(who, str) else who
    if relation == _DIVIDES:
        return [to_z3(size, env) % to_z3(bound, env) == 0]
    return [compare_to_z3(size, relation, bound, env)]


def condition_to_z3(cond: Condition, env: _Env) -> Any:
    """Translate a `shaperules.cases.Condition` into a Z3 `BoolRef`, without recursion.

    A part that comes again is the same term of the context, so it is looked up, and only its integers are counted
    again. One that needs new variables is translated each time.
    """
    if cond.__class__.__name__ not in ("AllOf", "AnyOf"):
        return _leaf_to_z3(cond, env)
    kept = env.conditions
    # Each open part with where its parts are up to, the terms made of them, and the bits and new variables before it.
    stack: list[tuple[Condition, int, list[Any], int, int]] = [(cond, 0, [], env.bits, _new_variables(env))]
    result: Any = None
    while stack:
        node, idx, built, bits, new = stack[-1]
        if result is not None:
            built.append(result)
            result = None
        parts: tuple[Condition, ...] = node.parts  # type: ignore[attr-defined]
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            known = kept.get(part)
            if known is not None:
                built.append(known[0])
                env.bits += known[1]
            elif part.__class__.__name__ in ("AllOf", "AnyOf"):
                stack[-1] = (node, idx, built, bits, new)
                stack.append((part, 0, [], env.bits, _new_variables(env)))
                break
            else:
                before = env.bits, _new_variables(env)
                built.append(_leaf_to_z3(part, env))
                if _new_variables(env) == before[1]:
                    kept[part] = built[-1], env.bits - before[0]
        else:
            stack.pop()
            join = _and if node.__class__.__name__ == "AllOf" else _or
            result = join(env.z3, env.ctx, built)
            if _new_variables(env) == new:
                kept[node] = result, env.bits - bits
    return result


def _new_variables(env: _Env) -> int:
    """How many variables of `env` stand for no name: a part that adds one is not the same term twice."""
    return len(env.anys) + len(env.products)


def _leaf_to_z3(cond: Condition, env: _Env) -> Any:
    cls = cond.__class__.__name__
    if cls == "Compare":
        return compare_to_z3(cond.left, cond.op, cond.right, env)  # type: ignore[attr-defined]
    if cls != "Divides":
        raise TypeError(f"unsupported condition: {cond!r}")
    size = to_z3(cond.size, env)  # type: ignore[attr-defined]
    rest = size % env.int(cond.divisor)  # type: ignore[attr-defined]
    return (rest != 0) if cond.negated else (rest == 0)  # type: ignore[attr-defined]


def is_nonlinear(form: PolyForm) -> bool:
    """Whether `form` contains a monomial of degree >= 2."""
    return any(len(mono) > 1 for mono, _ in form.terms)


def needs_smt(
    expr: Dim | int, known: Facts | None, *, check_frobenius: bool = False, equality: bool = False
) -> bool:
    """Whether `expr` under `known` requires the SMT proof layer."""
    if not isinstance(expr, PolyForm):
        return False
    if is_nonlinear(expr) or forms.has_floor(expr):
        return True
    if known is not None:
        coupled = known._eq_complex_names if equality else known._complex_names
        if coupled and any(n in coupled for n in forms.names(expr)):
            return True
    return check_frobenius and frobenius_candidate(expr)


def frobenius_candidate(form: PolyForm) -> bool:
    """Whether `form == 0` has non-unit same-sign variable coefficients and an opposite-sign constant."""
    const = forms.constant(form)
    if const == 0:
        return False
    sign = 0
    for mono, coeff in form.terms:
        if not mono:
            continue
        if abs(coeff) <= 1:
            return False
        term_sign = 1 if coeff > 0 else -1
        if sign == 0:
            sign = term_sign
        elif term_sign != sign:
            return False
    return sign != 0 and ((const < 0) == (sign > 0))


def _check(solver: Any, z3: Any, assumed: Sequence[Any] = ()) -> TriResult:
    verdict = solver.check(*assumed)
    if verdict == z3.sat:
        return "sat"
    # A contradiction that needs one of `assumed` says nothing about the question without it.
    if verdict == z3.unsat and not solver.unsat_core():
        return "unsat"
    return "unknown"


def _eval_int(model: Any, expr: Any) -> int:
    try:
        return int(model.eval(expr, model_completion=True).as_long())
    except ValueError:
        raise _TooLong from None


def _collect_names(value: Dim | int, out: set[str]) -> None:
    if isinstance(value, PolyForm):
        out.update(forms.names(value))


@lru_cache(maxsize=2048)
def _check_stated_sat_cached(stated: Stated, rlimit: int) -> bool | None:
    if (held := _order.order(stated).allows(())) is not None:
        return held
    if next(_tried(stated, ()), None) is not None:
        return True
    verdict = _Question(stated, lambda env: None).decide(lambda env, _: (), rlimit)
    return None if verdict == "unknown" else verdict == "sat"


def check_stated_sat(stated: Stated, *, rlimit: int = DEFAULT_RLIMIT) -> bool | None:
    """Return True if `stated` is satisfiable, False if unsatisfiable, None if unknown."""
    charge_layout(_LAYOUT_Z3_COST)
    return _check_stated_sat_cached(_canonical(stated), rlimit)


class _PassCache:
    """Reuses one `SimpleSolver` per pass for a fixed `(env, base)` and tries the last winning pass first."""

    __slots__ = ("env", "base", "_solvers", "_preferred")

    def __init__(self, env: _Env, base: Sequence[Any]) -> None:
        self.env = env
        self.base = list(base)
        self._solvers: dict[int, tuple[Any, list[Any]]] = {}
        self._preferred: int | None = None

    def _order(self) -> list[int]:
        indices = list(range(len(_PASSES)))
        if self._preferred is not None and self._preferred < len(_PASSES):
            indices.remove(self._preferred)
            indices.insert(0, self._preferred)
        return indices

    def _solver(self, idx: int, rlimit: int) -> tuple[Any, list[Any]]:
        found = self._solvers.get(idx)
        if found is not None:
            return found
        env = self.env
        changed, times, bounded = _PASSES[idx]
        most = _FULL_BITS / max(1, env.bits)
        # A Groebner basis would put a named product back into the long ones. A few steps of it are cheap, but not
        # where formulas are put into each other: there one short pass took 8 s.
        base = {**_BASE, **_NO_GROBNER} if env.products and (bounded or env.put is not None) else _BASE
        solver = _new_solver(env.z3, env.ctx, max(1, int(rlimit * min(times, most))), {**base, **changed})
        solver.add(env.domain())
        solver.add(self.base)
        sizes = (*env.vars.values(), *env.anys) if bounded else ()
        entry = (solver, [size <= _LARGEST for size in sizes])
        self._solvers[idx] = entry
        return entry

    def check(self, extra: Sequence[Any], rlimit: int) -> tuple[TriResult, Any]:
        env = self.env
        for idx in self._order():
            solver, assumed = self._solver(idx, rlimit)
            if extra:
                solver.push()
                solver.add(extra)
                try:
                    verdict = _check(solver, env.z3, assumed)
                    model = solver.model() if verdict == "sat" and not env.dropped else None
                finally:
                    solver.pop()
            else:
                verdict = _check(solver, env.z3, assumed)
                model = solver.model() if verdict == "sat" and not env.dropped else None
            if verdict == "sat":
                self._preferred = idx
                return ("unknown", None) if env.dropped else ("sat", model)
            if verdict == "unsat":
                self._preferred = idx
                return "unsat", None
        return "unknown", None


@_or_undecided(("unknown", ()))
def _solve_unique_impl(
    stated: Stated,
    equations: tuple[Equation, ...],
    names: tuple[str, ...],
    rlimit: int,
) -> tuple[TriResult, tuple[tuple[str, int], ...]]:
    question = _Question(
        stated, lambda env: [compare_to_z3(lhs, "==", rhs, env) for lhs, rhs in equations], names, equations
    )
    w_env, w_facts, w_equal = question._written
    written_cache = _PassCache(w_env, [*w_facts, *w_equal])
    rewritten_cache: _PassCache | None = None
    rewritten_loaded = False

    def _decide_cached(name: str | None) -> tuple[_Env, TriResult, Any]:
        extra = [to_z3(forms.atom(name), w_env) != w_env.int(first[name])] if name is not None else ()
        verdict, model = written_cache.check(extra, rlimit)
        if verdict != "unknown":
            return w_env, verdict, model
        nonlocal rewritten_cache, rewritten_loaded
        if not rewritten_loaded:
            rewritten_loaded = True
            rewritten = question._in_fewer_names
            if rewritten is not None:
                r_env, r_facts, r_equal = rewritten
                rewritten_cache = _PassCache(r_env, [*r_facts, *r_equal])
        if rewritten_cache is not None:
            r_env = rewritten_cache.env
            r_extra = [to_z3(forms.atom(name), r_env) != r_env.int(first[name])] if name is not None else ()
            r_verdict, r_model = rewritten_cache.check(r_extra, rlimit)
            if r_verdict != "unknown":
                return r_env, r_verdict, r_model
        return w_env, "unknown", None

    model_env, verdict, model = _decide_cached(None)
    if verdict == "unknown" and stated and equations:
        if _solve_unique_cached(equations, (), (), rlimit)[0] == "unsat":
            return "unsat", ()
    if verdict != "sat":
        return verdict, ()
    first = {name: _eval_int(model, to_z3(forms.atom(name), model_env)) for name in names}
    remaining = list(names)
    pinned: list[tuple[str, int]] = []
    undecided = 0
    while remaining and undecided < _MAX_OPEN_PINS:
        name = remaining.pop(0)
        model_env, other, model = _decide_cached(name)
        if other == "unsat":
            pinned.append((name, first[name]))
        elif other == "sat":
            remaining = [
                n for n in remaining if _eval_int(model, to_z3(forms.atom(n), model_env)) == first[n]
            ]
        else:
            undecided += 1
    return "sat", tuple(pinned)


def _fixed_by_order(
    stated: Stated, claims: Sequence[_order.Claim], names: tuple[str, ...]
) -> tuple[TriResult, tuple[tuple[str, int], ...]] | None:
    """The answer of `_solve_unique_impl` where `_order` decides it, else None."""
    order = _order.order(stated)
    if order.allows(claims) is False:
        return "unsat", ()
    fixed = order.fixed(names, claims)
    return None if fixed is None else ("sat", tuple((name, fixed[name]) for name in names if name in fixed))


@lru_cache(maxsize=2048)
def _unique_from_stated_cached(
    stated: Stated, names: tuple[str, ...], rlimit: int
) -> tuple[TriResult, tuple[tuple[str, int], ...]]:
    seen: dict[str, int] = {}
    left = set(names)
    for sizes in _tried(stated, [forms.atom(name) for name in names]):
        left -= {name for name in left if seen.setdefault(name, sizes[name]) != sizes[name]}
        if not left:
            # Each name has two sizes, so none is pinned.
            return "sat", ()
    return _fixed_by_order(stated, (), names) or _solve_unique_impl(stated, (), names, rlimit)


def unique_from_stated(
    stated: Stated, names: Iterable[str], *, rlimit: int = DEFAULT_RLIMIT
) -> tuple[TriResult, dict[str, int]]:
    """Check satisfiability of `stated` and find candidate names pinned to one unique integer."""
    sorted_names = tuple(sorted(set(names)))
    charge_layout(_LAYOUT_Z3_COST)
    verdict, pairs = _unique_from_stated_cached(_canonical(stated), sorted_names, rlimit)
    return verdict, dict(pairs)


def _difference(left: Dim | int, right: Dim | int) -> PolyForm | None:
    """`left - right`, None where a side is `ANY`."""
    a = forms.const(left) if isinstance(left, int) else left
    b = forms.const(right) if isinstance(right, int) else right
    return forms.sub(a, b) if isinstance(a, PolyForm) and isinstance(b, PolyForm) else None


def _never_negative_quadratic(form: PolyForm) -> bool:
    """Whether a floor-free quadratic is a sum of squares, so never negative: `n*n + m*m - 2*n*m`."""
    return forms.is_sos_quadratic(form)


def _proved_by_squares(left: Dim | int, op: str, right: Dim | int) -> bool:
    """Whether a sum of squares proves `left op right`: Z3 leaves many of these open."""
    diff = _difference(left, right)
    if diff is None or not is_nonlinear(diff):
        return False
    below = forms.neg(diff)
    one = forms.const(1)
    if op == ">=":
        return _never_negative_quadratic(diff)
    if op == "<=":
        return _never_negative_quadratic(below)
    return (op in (">", "!=") and _never_negative_quadratic(forms.sub(diff, one))) or (
        op in ("<", "!=") and _never_negative_quadratic(forms.sub(below, one))
    )


def _unequal_by_factor(stated: Stated, left: Dim | int, right: Dim | int, rlimit: int) -> bool:
    """Whether a stated `a != b` proves `left != right`: `n*n - m*m` is `(n - m)*(n + m)`, not 0 where `n != m`."""
    diff = _difference(left, right)
    if diff is None or not is_nonlinear(diff):
        return False
    for who, relation, bound in stated:
        if relation == "!=":
            apart = _difference(forms.atom(who), bound)
            # Without a name, as in `x != x + 1`, the fact says nothing, and `rest` would have the degree of `diff`.
            rest = forms.exact_div(diff, apart) if apart is not None and forms.names(apart) else None
            if rest is not None and _prove_poly_cached(stated, rest, "!=", 0, rlimit) is True:
                return True
    return False


def _dominated_nonneg(form: PolyForm) -> bool:
    """Whether every negative term in a floor-free polynomial is dominated by positive terms on the same variables.

    For non-negative integers and monomials `m`, `M` with `m | M` and `set(M) == set(m)`,
    `M >= m` holds everywhere (both are 0 if any variable in `m` is 0; else `M/m >= 1`).
    """
    if not form.terms:
        return True
    if forms.has_floor(form):
        return False
    groups: dict[frozenset[forms.Atom], tuple[list[list[Any]], list[tuple[forms.Monomial, int]]]] = {}
    for mono, coeff in form.terms:
        pos, neg = groups.setdefault(frozenset(mono), ([], []))
        if coeff > 0:
            pos.append([mono, coeff])
        else:
            neg.append((mono, coeff))
    for varset, (pos, neg) in groups.items():
        if not neg:
            continue
        if not varset or not pos:
            return False
        for nm, nc in sorted(neg, key=lambda item: -len(item[0])):
            need = -nc
            for entry in pos:
                if entry[1] > 0 and forms._remove(entry[0], nm) is not None:
                    take = min(entry[1], need)
                    entry[1] -= take
                    need -= take
                    if need == 0:
                        break
            if need > 0:
                return False
    return True


def _is_proven_nonneg(form: PolyForm) -> bool:
    """Fast exact non-negativity check over all non-negative integer assignments."""
    return _never_below_0(form) or _dominated_nonneg(form)


def _exact_floor_cleared(stated: Stated, form: PolyForm, rlimit: int) -> PolyForm | None:
    """Clear `Floor(inner, d)` atoms where `d | inner` is proven, scaling by the positive `lcm` of denominators."""
    if not forms.has_floor(form) or len(form.terms) > forms.MAX_TERMS:
        return None
    div_checked = 0

    def is_divisible(inner: PolyForm, div: int) -> bool:
        nonlocal div_checked
        if _poly_divides_residues(inner, div) is True:
            return True
        if stated and div_checked < 4 and not forms.has_floor(inner):
            div_checked += 1
            return _prove_divides_cached(stated, inner, div, rlimit) is True
        return False

    cleared = forms.clear_exact_floors(form, is_divisible, max_scale_bits=_MAX_BITS)
    if cleared is None:
        return None
    out, _ = cleared
    if out.terms:
        common = gcd(*(abs(coeff) for _, coeff in out.terms))
        if common > 1:
            out = PolyForm(tuple((mono, coeff // common) for mono, coeff in out.terms))
    try:
        return _short(out)
    except _TooLong:
        return None


def _replace_var_floor(form: PolyForm, name: str, div: int, q: PolyForm, r: PolyForm) -> PolyForm:
    """Substitute `name = div*q + r` and `Floor(name, div) = q` (exact for non-negative `name`, `0 <= r < div`)."""
    if name not in forms.names(form):
        return form
    target_inner = forms.atom(name)
    replacement = _short(forms.add(forms.scale(q, div), r))
    out = forms.ZERO
    for mono, coeff in form.terms:
        term = _short(forms.const(coeff))
        for atom in mono:
            if isinstance(atom, str):
                factor = replacement if atom == name else forms.atom(atom)
            elif atom.div == div and atom.inner == target_inner:
                factor = q
            else:
                factor = forms.floor_div(_replace_var_floor(atom.inner, name, div, q, r), atom.div)
            term = _short(forms.mul(term, factor))
        out = _short(forms.add(out, term))
    return out


def _collect_var_floors(form: PolyForm, out: list[tuple[str, int]]) -> None:
    for mono, _ in form.terms:
        for atom in mono:
            if isinstance(atom, Floor):
                name = forms.as_name(atom.inner)
                if name is not None:
                    pair = (name, atom.div)
                    if pair not in out:
                        out.append(pair)
                _collect_var_floors(atom.inner, out)


def _replace_ceiling_floors(form: PolyForm, fresh: Callable[[], PolyForm]) -> PolyForm | None:
    """Replace ceiling floors `Floor(A + d - 1, d)` via `d * Floor(A + d - 1, d) = A + s` with `s >= 0`."""
    slacks: dict[Floor, PolyForm] = {}
    for mono, _ in form.terms:
        for atom in mono:
            if isinstance(atom, Floor) and atom.div > 1 and forms.constant(atom.inner) == atom.div - 1:
                slacks.setdefault(atom, fresh())
    if not slacks:
        return None
    term_info: list[tuple[forms.Monomial, int, int]] = []
    for mono, coeff in form.terms:
        k = 1
        for atom in mono:
            if isinstance(atom, Floor) and atom in slacks:
                k *= atom.div
        term_info.append((mono, coeff, k))
    scale = lcm(*(k // gcd(abs(coeff), k) for _, coeff, k in term_info))
    if scale.bit_length() > _MAX_BITS:
        return None
    out = forms.ZERO
    for mono, coeff, k in term_info:
        term = _short(forms.const((coeff * scale) // k))
        for atom in mono:
            if isinstance(atom, Floor) and atom in slacks:
                base = forms.sub(atom.inner, forms.const(atom.div - 1))
                factor = _short(forms.add(base, slacks[atom]))
            else:
                factor = forms.atom(atom)
            term = _short(forms.mul(term, factor))
        out = _short(forms.add(out, term))
    if out.terms:
        common = gcd(*(abs(coeff) for _, coeff in out.terms))
        if common > 1:
            out = PolyForm(tuple((mono, coeff // common) for mono, coeff in out.terms))
    return out


def _prove_nonneg_by_slack(stated: Stated, expr: Dim | int, op: str, rhs: Dim | int) -> bool:
    """Prove an inequality `expr op rhs` by expanding floors and stated bounds into non-negative slack variables."""
    if op not in ("<=", ">=", "<", ">"):
        return False
    diff = _difference(expr, rhs)
    if diff is None or len(diff.terms) > forms.MAX_TERMS:
        return False
    if op == ">=":
        target = diff
    elif op == "<=":
        target = forms.neg(diff)
    elif op == ">":
        target = forms.sub(diff, forms.const(1))
    else:
        target = forms.sub(forms.neg(diff), forms.const(1))
    if _is_proven_nonneg(target):
        return True
    counter = itertools.count()

    def fresh() -> PolyForm:
        return forms.atom(f" s{next(counter)}")

    try:
        put, rest = _rewritten(stated)
        if put:
            target = _put(target, put)
            if _is_proven_nonneg(target):
                return True
        ineqs: list[tuple[PolyForm, PolyForm]] = []
        for who, relation, bound in rest:
            if relation not in ("<=", ">=", "<", ">"):
                continue
            left = forms.atom(who) if isinstance(who, str) else who
            right = forms.const(bound) if isinstance(bound, int) else bound
            if not isinstance(right, PolyForm):
                continue
            if relation == "<=":
                lo, hi = left, right
            elif relation == ">=":
                lo, hi = right, left
            elif relation == "<":
                lo, hi = _short(forms.add(left, forms.const(1))), right
            else:
                lo, hi = _short(forms.add(right, forms.const(1))), left
            linear_hi = forms.as_linear(hi)
            if linear_hi is not None and linear_hi[1] == 1 and linear_hi[2] < 0:
                lo = _short(forms.add(lo, forms.const(-linear_hi[2])))
                hi = forms.atom(linear_hi[0])
            if lo.terms:
                ineqs.append((lo, hi))
        # Phase A: for `Floor(x, d)` on a name `x` occurring in `target`, substitute `x = d*q + r` with `q, r >= 0`.
        target_names = set(forms.names(target))
        var_floors: list[tuple[str, int]] = []
        _collect_var_floors(target, var_floors)
        for lo, hi in ineqs:
            _collect_var_floors(lo, var_floors)
            _collect_var_floors(hi, var_floors)
        expanded_vars: set[str] = set()
        for name, div in var_floors:
            if name not in target_names or name in expanded_vars:
                continue
            expanded_vars.add(name)
            q, r = fresh(), fresh()
            target = _replace_var_floor(target, name, div, q, r)
            updated_ineqs: list[tuple[PolyForm, PolyForm]] = []
            for lo, hi in ineqs:
                try:
                    new_lo = _replace_var_floor(lo, name, div, q, r)
                    new_hi = _replace_var_floor(hi, name, div, q, r)
                except _TooLong:
                    continue
                if new_lo.terms:
                    updated_ineqs.append((new_lo, new_hi))
            ineqs = updated_ineqs
            target_names = set(forms.names(target))
            if _is_proven_nonneg(target):
                return True
        # Phase B: replace ceiling floors `d * Floor(A + d - 1, d) = A + s` (`s >= 0`).
        ceiling = _replace_ceiling_floors(target, fresh)
        if ceiling is not None:
            if _is_proven_nonneg(ceiling):
                return True
            target = ceiling
        # Phase C: substitute stated bounds `lo <= var` as `var = lo + s` (`s >= 0`).
        for _ in range(len(ineqs)):
            target_names = set(forms.names(target))
            best: tuple[int, int, str, PolyForm] | None = None
            for idx, (lo, hi) in enumerate(ineqs):
                var = forms.as_name(hi)
                if var is None or var not in target_names or not lo.terms:
                    continue
                lo_names = forms.names(lo)
                if var in lo_names or not _never_below_0(lo):
                    continue
                priority = 0 if set(lo_names) <= target_names else 1
                candidate = (priority, idx, var, lo)
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
            if best is None:
                break
            _, used_idx, var, lo = best
            sub = {var: _short(forms.add(lo, fresh()))}
            target = _put(target, sub)
            if _is_proven_nonneg(target):
                return True
            next_ineqs: list[tuple[PolyForm, PolyForm]] = []
            for idx, (lo_i, hi_i) in enumerate(ineqs):
                if idx == used_idx:
                    continue
                try:
                    new_lo = _put(lo_i, sub)
                    new_hi = _put(hi_i, sub)
                except _TooLong:
                    continue
                if new_lo.terms:
                    next_ineqs.append((new_lo, new_hi))
            ineqs = next_ineqs
    except _TooLong:
        return False
    return False


def _canonical_eq_sign(expr: Dim | int, op: str, rhs: Dim | int) -> Dim | int:
    """For `expr == 0` / `expr != 0`, normalize the leading coefficient positive so `a - b` and `b - a` match."""
    if op in ("==", "!=") and rhs == 0 and isinstance(expr, PolyForm) and expr.terms and expr.terms[0][1] < 0:
        return forms.neg(expr)
    return expr


def _broken_somewhere(stated: Stated, expr: Dim | int, op: str, rhs: Dim | int, rlimit: int) -> TriResult:
    """Whether Z3 finds sizes that keep to `stated` and break `expr op rhs`."""

    def _build(env: _Env) -> tuple[Any, ...]:
        if env.put is not None:
            return (compare_to_z3(expr, _NEGATED[op], rhs, env),)
        # The sides are kept too: Z3 simplifies a term in another way once nothing else holds it, and loses some proofs.
        left, right = to_z3(expr, env), to_z3(rhs, env)
        return _witness.OPERATORS[_NEGATED[op]](left, right), left, right

    return _Question(stated, _build).decide(lambda env, built: built[:1], rlimit)


@lru_cache(maxsize=4096)
@_or_undecided(None)
def _prove_poly_cached(
    stated: Stated, expr: Dim | int, op: str, rhs: Dim | int, rlimit: int
) -> bool | None:
    if op not in _NEGATED:
        raise ValueError(f"unsupported operator: {op!r}")
    expr = _canonical_eq_sign(expr, op, rhs)
    claim = _order.read(expr, op, rhs)
    if claim is not None and (fails := _order.order(stated).allows((_order.opposite(claim),))) is not None:
        return not fails
    if _proved_by_squares(expr, op, rhs):
        return True
    for sizes in _tried(stated, (expr, rhs), *(((expr, rhs),) if op == "!=" else ())):
        if not _witness.compared(_witness.value(expr, sizes), op, _witness.value(rhs, sizes)):
            return False

    verdict = _broken_somewhere(stated, expr, op, rhs, rlimit)
    if verdict == "unknown":
        if stated and _prove_poly_cached((), expr, op, rhs, rlimit) is True:
            return True
        if op == "!=" and _unequal_by_factor(stated, expr, rhs, rlimit):
            return True
        diff = _difference(expr, rhs)
        if diff is not None:
            cleared = _exact_floor_cleared(stated, diff, rlimit)
            if cleared is not None:
                cleared_result = _prove_poly_cached(stated, cleared, op, 0, rlimit)
                if cleared_result is not None:
                    return cleared_result
        if _prove_nonneg_by_slack(stated, expr, op, rhs):
            return True
        return None
    return verdict == "unsat"


@lru_cache(maxsize=2048)
@_or_undecided(None)
def _prove_other_sign_cached(stated: Stated, expr: PolyForm, op: str, rlimit: int) -> bool | None:
    """`_prove_poly_cached(stated, -expr, op, 0)` where it left `expr op 0` open: what Z3 alone finds in that sign.

    The search depends on the sign, and finds some proofs in one of the two only. The canonical sign is always tried
    first, so `a - b` and `b - a` have one answer, whichever was asked before.
    """
    verdict = _broken_somewhere(stated, forms.neg(expr), op, 0, rlimit)
    if verdict != "unknown":
        return verdict == "unsat"
    # Facts can hide a proof that needs none of them. What breaks the claim without them may not keep to them.
    return True if stated and _prove_other_sign_cached((), expr, op, rlimit) is True else None


def prove_poly(
    stated: Stated, expr: Dim | int, op: str, rhs: Dim | int = 0, *, rlimit: int = DEFAULT_RLIMIT
) -> bool | None:
    """Prove `expr op rhs` under `stated`.

    Returns True when it holds for all assignments, False when a
    counterexample exists, and None when none is found and Z3 returns
    `unknown`.
    """
    charge_layout(_LAYOUT_Z3_COST)
    expr = _canonical_eq_sign(expr, op, rhs)
    views = _views(stated, (expr, rhs))
    for facts in views:
        found = _prove_poly_cached(facts, expr, op, rhs, rlimit)
        if found is not None:
            return found
    if op in ("==", "!=") and rhs == 0 and isinstance(expr, PolyForm):
        for facts in views:
            found = _prove_other_sign_cached(facts, expr, op, rlimit)
            if found is not None:
                return found
    return None


def _poly_divides_residues(form: PolyForm, divisor: int) -> bool | None:
    """Exact, platform-independent divisibility check for a floor-free polynomial over all non-negative ints."""
    return forms.poly_divides_residues(form, divisor)


@lru_cache(maxsize=2048)
@_or_undecided(OPEN)
def _prove_divides_cached(
    stated: Stated, expr: Dim | int, divisor: int, rlimit: int
) -> _order.Verdict:
    if _is_any(expr):
        return None
    if isinstance(expr, int):
        return expr % divisor == 0
    if divisor == 1:
        return True
    assert isinstance(expr, PolyForm)
    # Reduce by any factor shared across all coefficients and the divisor (e.g. `2*n*n + 2*n` mod 4 -> `n*n + n` mod 2).
    common = gcd(divisor, *(abs(coeff) for _, coeff in expr.terms))
    if common > 1:
        divisor //= common
        if divisor == 1:
            return True
        expr = PolyForm(tuple((mono, coeff // common) for mono, coeff in expr.terms))
    # Unconditional residue check is exact, fast, and deterministic across Z3 platform builds.
    unconditional = _poly_divides_residues(expr, divisor)
    if unconditional is not None:
        return unconditional
    if len({forms.evaluate(expr, sizes) % divisor == 0 for sizes in _tried(stated, (expr,))}) == 2:
        return None
    question = _Question(stated, lambda env: to_z3(expr, env) % env.int(divisor))
    never_fails = question.decide(lambda env, rest: [rest != 0], rlimit)
    if never_fails == "unsat":
        return True
    never_holds = question.decide(lambda env, rest: [rest == 0], rlimit)
    if never_holds == "unsat":
        return False
    if "unknown" in (never_fails, never_holds):
        return _prove_divides_cached((), expr, divisor, rlimit) if stated else OPEN
    return None


def prove_divides(
    stated: Stated, expr: Dim | int, divisor: int, *, rlimit: int = DEFAULT_RLIMIT
) -> bool | None:
    """Return True if `divisor` always divides `expr`, False if never, None otherwise."""
    charge_layout(_LAYOUT_Z3_COST)
    for facts in _views(stated, (expr,)):
        found = _prove_divides_cached(facts, expr, divisor, rlimit)
        if found != OPEN:
            return found
    return None


def _at_sizes(stated: Stated, cond: Condition) -> set[bool]:
    """Whether `cond` holds at each of the sizes tried, up to the first two that differ."""
    asked = [side for left, _, right in _sides(cond) for side in (left, right)]
    found: set[bool] = set()
    for way in _parts(cond, "AnyOf")[:_MAX_WAYS]:
        for sizes in _tried(stated, asked, *_paired(way, "==")):
            found.add(cond._holds(sizes))
            if len(found) == 2:
                return found
    return found


def _parts(cond: Condition, joined: str) -> tuple[Condition, ...]:
    """The parts of a condition of the class `joined`, `AllOf` or `AnyOf`, and any other condition as its one part."""
    return cond.parts if cond.__class__.__name__ == joined else (cond,)  # type: ignore[attr-defined]


def _paired(cond: Condition, op: str) -> list[Equation]:
    """The sides of each comparison by `op` among the parts that `cond` joins by "and"."""
    compared = [part for part in _parts(cond, "AllOf") if part.__class__.__name__ == "Compare"]
    return [(part.left, part.right) for part in compared if part.op == op]  # type: ignore[attr-defined]


def _clashes(cond: Condition) -> bool:
    """Whether `cond` states `a == b` beside `a != b`, in each of its parts where it joins them by "or"."""
    return all(
        not {frozenset(pair) for pair in _paired(way, "==")}.isdisjoint(map(frozenset, _paired(way, "!=")))
        for way in _parts(cond, "AnyOf")
    )


def _sides(cond: Condition) -> list[tuple[Dim | int, str, Dim | int]]:
    """Each comparison and each divisibility check in `cond`, with its two sides."""
    out: list[tuple[Dim | int, str, Dim | int]] = []
    stack: list[Condition] = [cond]
    while stack:
        item = stack.pop()
        cls = item.__class__.__name__
        if cls == "Compare":
            out.append((item.left, item.op, item.right))  # type: ignore[attr-defined]
        elif cls == "Divides":
            out.append((item.size, "%", item.divisor))  # type: ignore[attr-defined]
        else:
            stack.extend(reversed(item.parts))  # type: ignore[attr-defined]
    return out


@lru_cache(maxsize=2048)
@_or_undecided(OPEN)
def _prove_condition_cached(stated: Stated, cond: Condition, rlimit: int) -> _order.Verdict:
    claim = _order.read_condition(cond)
    if claim is not None:
        verdict = _order.order(stated).verdict(claim)
        if verdict != OPEN:
            return verdict
    found = _at_sizes(stated, cond)
    if len(found) == 2:
        return None
    if found and _clashes(cond):
        # Some sizes keep to the facts, so the condition does not hold for want of any.
        return False
    question = _Question(stated, lambda env: condition_to_z3(cond, env))
    fails = question.decide(lambda env, holds: [env.z3.Not(holds)], rlimit)
    if fails == "unsat":
        return True
    never = question.decide(lambda env, holds: [holds], rlimit)
    if never == "unsat":
        return False
    if "unknown" in (fails, never):
        return _prove_condition_cached((), cond, rlimit) if stated else OPEN
    return None


def prove_condition(stated: Stated, cond: Condition, *, rlimit: int = DEFAULT_RLIMIT) -> bool | None:
    """Return True if `cond` always holds under `stated`, False if never, None otherwise."""
    charge_layout(_LAYOUT_Z3_COST)
    for facts in _views(stated, map(forms.atom, cond.names())):
        found = _prove_condition_cached(facts, cond, rlimit)
        if found != OPEN:
            return found
    return None


@lru_cache(maxsize=2048)
def _solve_unique_cached(
    equations: tuple[Equation, ...],
    names: tuple[str, ...],
    stated: Stated,
    rlimit: int,
) -> tuple[TriResult, tuple[tuple[str, int], ...]]:
    claims = [claim for left, right in equations if (claim := _order.read(left, "==", right)) is not None]
    if len(claims) == len(equations) and (found := _fixed_by_order(stated, claims, names)) is not None:
        return found
    return _solve_unique_impl(stated, equations, names, rlimit)


def solve_unique(
    equations: Sequence[Equation],
    names: Iterable[str],
    *,
    stated: Stated = (),
    rlimit: int = DEFAULT_RLIMIT,
) -> tuple[TriResult, dict[str, int]]:
    """Solve `equations` under `stated` and return names pinned to one unique integer."""
    sorted_names = tuple(sorted(set(names)))
    verdict, pairs = _solve_unique_cached(tuple(equations), sorted_names, _canonical(stated), rlimit)
    return verdict, dict(pairs)


@lru_cache(maxsize=4096)
@_or_undecided(OPEN)
def _joint_unsat_cached(
    constraints: tuple[Constraint, ...],
    sizes: tuple[Dim | int, ...],
    stated: Stated,
    assume_large: bool,
    fixed_low_names: frozenset[str],
    rlimit: int,
) -> bool | _order.Open:
    if not constraints:
        return False
    free_names: set[str] = set()
    if assume_large:
        for _, a, b in constraints:
            _collect_names(a, free_names)
            _collect_names(b, free_names)
        for size in sizes:
            _collect_names(size, free_names)

    def _can_skip_one(side: Dim | int) -> bool:
        if isinstance(side, int):
            return side != 1
        if isinstance(side, PolyForm):
            name = forms.as_name(side)
            return name is not None and name not in fixed_low_names
        return False

    def _build(env: _Env) -> tuple[list[Any], list[Any]]:
        """What the sizes and `assume_large` add to the facts, and `constraints`."""
        z3 = env.z3
        size_exprs = [to_z3(size, env) >= 0 for size in sizes if not _is_any(size)]
        constraint_exprs: list[Any] = []
        for kind, a, b in constraints:
            if kind == "meet":
                constraint_exprs.append(compare_to_z3(a, "==", b, env))
            elif kind == "broadcast":
                if assume_large and (a == 1 or b == 1):
                    continue
                za, zb = to_z3(a, env), to_z3(b, env)
                if assume_large and _can_skip_one(a) and _can_skip_one(b):
                    constraint_exprs.append(za == zb)
                else:
                    constraint_exprs.append(z3.Or(za == zb, za == 1, zb == 1))
            elif kind == "broadcast_to":
                if assume_large and a == 1:
                    continue
                za, zb = to_z3(a, env), to_z3(b, env)
                if assume_large and _can_skip_one(a):
                    constraint_exprs.append(za == zb)
                else:
                    constraint_exprs.append(z3.Or(za == zb, za == 1))
            else:
                raise ValueError(f"unsupported constraint kind: {kind!r}")
        return [*size_exprs, *(to_z3(forms.atom(name), env) >= 2 for name in large)], constraint_exprs

    large = [name for name in sorted(free_names) if name not in fixed_low_names]
    claims = _joint_claims(constraints, sizes, large, _can_skip_one if assume_large else None)
    if claims is not None:
        added, asked = claims
        order = _order.order(stated)
        some = order.allows(added) if large else True
        if some is False or not asked:
            return False
        if some and (fit := order.allows((*added, *asked))) is not None:
            return not fit
    if _fits_at_sizes(stated, constraints, sizes, large):
        return False
    question = _Question(stated, _build)
    if assume_large and not question.built[1]:
        return False
    # Ensure the `>= 2` heuristic itself agrees with `stated` and `sizes` before rejecting `likely`.
    if large and (agrees := question.decide(lambda env, built: built[0], rlimit)) != "sat":
        return False if agrees == "unsat" else OPEN
    verdict = question.decide(lambda env, built: [*built[0], *built[1]], rlimit)
    if verdict == "unknown":
        return _joint_unsat_cached(constraints, sizes, (), assume_large, fixed_low_names, rlimit) if stated else OPEN
    return verdict == "unsat"


_STRETCHES = {"meet": 0, "broadcast_to": 1, "broadcast": 2}
"""How many of the two sides of a constraint may be 1 and stretch, the first ones."""


def _joint_claims(
    constraints: tuple[Constraint, ...],
    sizes: tuple[Dim | int, ...],
    large: Sequence[str],
    not_one: Callable[[Dim | int], bool] | None,
) -> tuple[list[_order.Claim], list[_order.Claim]] | None:
    """What `_joint_unsat_cached` adds to the facts, and `constraints`. None where `_order` cannot read all of it.

    `not_one` tells the sides that are taken not to be 1, where sizes are assumed to be large.
    """
    added = [_order.read(size, ">=", 0) for size in sizes if not _is_any(size)]
    added += [_order.read(forms.atom(name), ">=", 2) for name in large]
    asked: list[_order.Claim | None] = []
    for kind, *sides in constraints:
        ones = sides[:_STRETCHES.get(kind, 0)]
        if kind not in _STRETCHES:
            return None
        if not_one is not None and 1 in ones:
            continue
        ways = [_order.read(sides[0], "==", sides[1])]
        if not_one is None or not all(map(not_one, ones)):
            ways += [_order.read(side, "==", 1) for side in ones]
        some = [way for way in ways if way is not None]
        asked.append(_order.Some(some) if len(some) == len(ways) else None)
    read = [claim for claim in added if claim is not None], [claim for claim in asked if claim is not None]
    return read if len(read[0]) == len(added) and len(read[1]) == len(asked) else None


def _fits_at_sizes(
    stated: Stated, constraints: tuple[Constraint, ...], sizes: tuple[Dim | int, ...], large: Sequence[str]
) -> bool:
    """Whether `constraints` hold at some of the sizes tried, with each name of `large` 2 or more."""
    sides = [side for _, a, b in constraints for side in (a, b)]
    least: Stated = tuple((name, ">=", 2) for name in large)
    equal = [(a, b) for kind, a, b in constraints if kind == "meet" or (large and a != 1 and b != 1)]
    return any(
        all(_witness.value(size, at) >= 0 for size in sizes)
        and all(_fits(kind, _witness.value(a, at), _witness.value(b, at)) for kind, a, b in constraints)
        for at in _tried(_canonical((*stated, *least)), [*sides, *sizes], *equal)
    )


def _fits(kind: str, a: int, b: int) -> bool:
    """Whether two sizes fit as `kind` asks."""
    return a == b or (kind != "meet" and a == 1) or (kind == "broadcast" and b == 1)


def joint_unsat(
    constraints: tuple[Constraint, ...],
    *,
    sizes: tuple[Dim | int, ...] = (),
    stated: Stated = (),
    assume_large: bool = False,
    fixed_low_names: frozenset[str] = frozenset(),
    rlimit: int = DEFAULT_RLIMIT,
) -> bool:
    """Whether `constraints` (under `sizes >= 0` and `stated`) have no solution.

    Each constraint is `(kind, a, b)` where `kind` is `"meet"` (`a == b`),
    `"broadcast"` (`a == b or a == 1 or b == 1`), or `"broadcast_to"`
    (`a == b or a == 1`). When `assume_large` is True, free names not in
    `fixed_low_names` are assumed `>= 2` and non-literal-1 broadcast
    disjunctions collapse to equality (for sharpening `Unknown.likely`).
    """
    sizes = tuple(dict.fromkeys(sizes))
    sides = [side for _, a, b in constraints for side in (a, b)]
    for facts in _views(stated, (*sides, *sizes)):
        found = _joint_unsat_cached(constraints, sizes, facts, assume_large, fixed_low_names, rlimit)
        if found != OPEN:
            return found is True
    return False


@_or_undecided(None)
def find_model(
    stated: Stated,
    extra_eq: Sequence[Equation] = (),
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> dict[str, int] | None:
    """Return one satisfying assignment for `stated` and `extra_eq`, or None."""
    question = _Question(
        _canonical(stated),
        lambda env: [compare_to_z3(lhs, "==", rhs, env) for lhs, rhs in extra_eq],
        equations=tuple(extra_eq),
    )
    verdict = question.decide(lambda env, equal: equal, rlimit)
    if verdict != "sat":
        return None
    return {name: question.size(name) for name in question.names}


def _extract_model(model: Any, env: _Env, sorted_names: tuple[str, ...]) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in sorted_names:
        if name not in env.vars and (not env.put or name not in env.put):
            out[name] = 0
        else:
            out[name] = max(0, _eval_int(model, to_z3(forms.atom(name), env)))
    return out


def _model_satisfies(
    canonical: Stated, cond: Condition, nonneg: Sequence[Dim | int], values: Mapping[str, int]
) -> bool:
    try:
        return (
            all(_witness.keeps(fact, values) for fact in canonical)
            and all(_witness.value(size, values) >= 0 for size in nonneg)
            and cond._holds(values)
        )
    except (KeyError, ValueError, ZeroDivisionError):
        return False


@_or_undecided(("unknown", None))
def find_minimal_model(
    stated: Stated,
    cond: Condition,
    names: Iterable[str],
    *,
    nonneg: Sequence[Dim | int] = (),
    rlimit: int = DEFAULT_RLIMIT,
    least: bool = True,
) -> tuple[TriResult, dict[str, int] | None]:
    """Find a satisfying assignment for `(stated, cond, nonneg >= 0)` minimizing sum then lexicographically.

    Without `least`, the first assignment found is the answer: enough where only the verdict is read.

    Returns `("sat", model)` with values for every name in `names`,
    `("unsat", None)` when proven unsatisfiable, or `("unknown", None)` when
    the solver cannot decide.
    """
    if cond.__class__.__name__ == "AnyOf" and not cond.parts:  # type: ignore[attr-defined]
        return "unsat", None

    sorted_names = tuple(sorted(set(names)))
    canonical = _canonical(stated)

    all_vars: set[str] = set(sorted_names)
    has_any = False
    for who, relation, bound in canonical:
        if relation == _RANK:
            continue
        all_vars.add(who)
        if _is_any(bound):
            has_any = True
        else:
            _collect_names(bound, all_vars)
    all_vars.update(cond.names())
    for size in nonneg:
        if _is_any(size):
            has_any = True
        else:
            _collect_names(size, all_vars)

    if not all_vars and not has_any:
        return ("sat", {}) if _model_satisfies(canonical, cond, nonneg, {}) else ("unsat", None)

    if all_vars == set(sorted_names) and not has_any:
        zeros = dict.fromkeys(sorted_names, 0)
        if _model_satisfies(canonical, cond, nonneg, zeros):
            return "sat", zeros

    def _build(env: _Env) -> list[Any]:
        out = [condition_to_z3(cond, env)]
        out.extend(to_z3(size, env) >= 0 for size in nonneg if not _is_any(size))
        return out

    question = _Question(canonical, _build, names=sorted_names)
    w_env, w_facts, w_extra = question._written
    written_cache = _PassCache(w_env, [*w_facts, *w_extra])
    verdict, model = written_cache.check((), rlimit)
    active_env = w_env
    active_cache = written_cache
    if verdict == "unknown":
        rewritten = question._in_fewer_names
        if rewritten is not None:
            r_env, r_facts, r_extra = rewritten
            rewritten_cache = _PassCache(r_env, [*r_facts, *r_extra])
            verdict, model = rewritten_cache.check((), rlimit)
            if verdict != "unknown":
                active_env = r_env
                active_cache = rewritten_cache
    if verdict == "unsat":
        return "unsat", None
    if verdict != "sat":
        return "unknown", None

    best = _extract_model(model, active_env, sorted_names)
    if not least or not sorted_names or sum(best.values()) == 0:
        return "sat", best

    min_rlimit = min(rlimit, 20_000)
    var_exprs = [to_z3(forms.atom(name), active_env) for name in sorted_names]
    domain_guard = [e >= 0 for e in var_exprs] if active_env is not w_env else []
    total_expr = sum(var_exprs[1:], var_exprs[0])

    current_sum = sum(best.values())
    if current_sum > 16:
        probe_v, probe_m = active_cache.check([*domain_guard, total_expr <= active_env.int(16)], min_rlimit)
        if probe_v == "sat" and probe_m is not None:
            best = _extract_model(probe_m, active_env, sorted_names)
            current_sum = sum(best.values())

    lo, hi = 0, current_sum
    steps = 0
    while lo < hi and steps < _MAX_MINIMIZE_STEPS:
        steps += 1
        mid = (lo + hi) // 2
        check_v, check_m = active_cache.check([*domain_guard, total_expr <= active_env.int(mid)], min_rlimit)
        if check_v == "sat" and check_m is not None:
            best = _extract_model(check_m, active_env, sorted_names)
            hi = sum(best.values())
        elif check_v == "unsat":
            lo = mid + 1
        else:
            break

    if len(sorted_names) > 1 and sum(best.values()) > 0 and len(sorted_names) <= 12:
        prefix: list[Any] = [*domain_guard, total_expr == active_env.int(sum(best.values()))]
        for idx, name in enumerate(sorted_names[:-1]):
            if best[name] > 0:
                lo, hi = 0, best[name]
                lex_steps = 0
                while lo < hi and lex_steps < _MAX_MINIMIZE_STEPS:
                    lex_steps += 1
                    mid = (lo + hi) // 2
                    check_v, check_m = active_cache.check(
                        [*prefix, var_exprs[idx] <= active_env.int(mid)], min_rlimit
                    )
                    if check_v == "sat" and check_m is not None:
                        best = _extract_model(check_m, active_env, sorted_names)
                        hi = best[name]
                    elif check_v == "unsat":
                        lo = mid + 1
                    else:
                        break
            prefix.append(var_exprs[idx] == active_env.int(best[name]))

    return "sat", best


# Layout proofs (disjointness and in-place safety).

_LayoutKey = tuple[tuple["Dim", ...], tuple["Dim | int", ...], "Dim | int"]


def _layout_has_any(layout: Layout) -> bool:
    """Whether any dimension, stride, or offset of `layout` is `ANY`."""
    return (
        _is_any(layout.offset)
        or any(_is_any(d) for d in layout.shape)
        or any(_is_any(s) for s in layout.strides)
    )


def _layout_key(layout: Layout) -> _LayoutKey:
    """Hashable cache key for an `ANY`-free `Layout`."""
    return (layout.shape, layout.strides, layout.offset)


def _encode_layout_index(
    key: _LayoutKey, prefix: str, env: _Env, *, drop_zero_stride: bool = False
) -> tuple[list[Any], list[Any], Any]:
    """Encode an index in `B(shape)` and its affine address `offset + sum_k idx_k * stride_k`.

    Uses space-prefixed variable names so index variables never collide with
    user dimension names, `ANY` slots (`a:`), or split-product names (`p:`),
    while automatically inheriting `>= 0` in `env.domain()` and `<= _LARGEST`
    in bounded passes. Axes of length 1 are fixed to 0 and omitted.
    """
    shape, strides, offset = key
    bounds: list[Any] = []
    indices: list[Any] = []
    addr = to_z3(offset, env)
    for k, (dim, stride) in enumerate(zip(shape, strides, strict=True)):
        if dim == 1:
            continue
        size = to_z3(dim, env)
        if drop_zero_stride and stride == 0:
            bounds.append(size >= 1)
            continue
        idx = env.var(f" {prefix}:{k}")
        bounds.append(idx < size)
        if not drop_zero_stride:
            indices.append(idx)
        if stride != 0:
            addr = addr + idx * to_z3(stride, env)
    return bounds, indices, addr


def _lex_lt(z3: Any, ctx: Any, left: Sequence[Any], right: Sequence[Any]) -> Any:
    """Return the Z3 formula for lexicographic order `left <lex right`."""
    parts: list[Any] = []
    for k in range(len(left)):
        prefix = [left[p] == right[p] for p in range(k)]
        parts.append(_and(z3, ctx, [*prefix, left[k] < right[k]]))
    return _or(z3, ctx, parts)


@lru_cache(maxsize=2048)
@_or_undecided(None)
def _prove_layouts_disjoint_cached(
    a_key: _LayoutKey,
    b_key: _LayoutKey,
    stated: Stated,
    rlimit: int,
) -> bool | None:
    if any(d == 0 for d in a_key[0]) or any(d == 0 for d in b_key[0]):
        return True

    def _build(env: _Env) -> list[Any]:
        bounds_a, _, addr_a = _encode_layout_index(a_key, "i", env, drop_zero_stride=True)
        bounds_b, _, addr_b = _encode_layout_index(b_key, "j", env, drop_zero_stride=True)
        return [*bounds_a, *bounds_b, addr_a == addr_b]

    verdict = _Question(stated, _build).decide(lambda env, built: built, rlimit)
    if verdict == "unknown":
        if stated and _prove_layouts_disjoint_cached(a_key, b_key, (), rlimit) is True:
            return True
        return None
    return verdict == "unsat"


def prove_layouts_disjoint(
    a: Layout,
    b: Layout,
    stated: Stated = (),
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """Prove that two layouts over one buffer share no element under `stated`.

    Checks unsatisfiability of
    `exists n in Omega_F, i in B(S_A), j in B(S_B): phi_A(i) == phi_B(j)`.
    Returns True when disjoint for all assignments, False when an overlap
    witness exists, and None on `ANY`, overflow, or Z3 `unknown`.
    """
    if _layout_has_any(a) or _layout_has_any(b):
        return None
    return _prove_layouts_disjoint_cached(_layout_key(a), _layout_key(b), _canonical(stated), rlimit)


@lru_cache(maxsize=2048)
@_or_undecided(None)
def _prove_in_place_safe_cached(
    target_key: _LayoutKey,
    reader_key: _LayoutKey,
    stated: Stated,
    check_double_write: bool,
    rlimit: int,
) -> bool | None:
    shape, t_strides, t_offset = target_key
    _, r_strides, r_offset = reader_key
    if any(d == 0 for d in shape) or all(d == 1 for d in shape):
        return True

    def _build(env: _Env) -> tuple[list[Any], list[Any]]:
        bounds: list[Any] = []
        left: list[Any] = []
        right: list[Any] = []
        t_i = to_z3(t_offset, env)
        r_j = to_z3(r_offset, env)
        t_j = to_z3(t_offset, env) if check_double_write else None
        r_i = to_z3(r_offset, env) if check_double_write else None
        for k, (dim, ts, rs) in enumerate(zip(shape, t_strides, r_strides, strict=True)):
            if dim == 1:
                continue
            size = to_z3(dim, env)
            ik = env.var(f" i:{k}")
            jk = env.var(f" j:{k}")
            bounds.append(ik < size)
            bounds.append(jk < size)
            left.append(ik)
            right.append(jk)
            if ts != 0:
                t_stride = to_z3(ts, env)
                t_i = t_i + ik * t_stride
                if t_j is not None:
                    t_j = t_j + jk * t_stride
            if rs != 0:
                r_stride = to_z3(rs, env)
                r_j = r_j + jk * r_stride
                if r_i is not None:
                    r_i = r_i + ik * r_stride
        lex = _lex_lt(env.z3, env.ctx, left, right)
        raw = [*bounds, lex, t_i == r_j]
        double_write = [*bounds, lex, t_i == t_j, r_i != r_j] if t_j is not None and r_i is not None else []
        return raw, double_write

    question = _Question(stated, _build)
    raw_verdict = question.decide(lambda env, built: built[0], rlimit)
    if raw_verdict == "sat":
        return False
    if raw_verdict == "unknown":
        if stated and _prove_in_place_safe_cached(target_key, reader_key, (), check_double_write, rlimit) is True:
            return True
        return None
    if not check_double_write:
        return True
    dw_verdict = question.decide(lambda env, built: built[1], rlimit)
    if dw_verdict == "sat":
        return False
    if dw_verdict == "unknown":
        if stated and _prove_in_place_safe_cached(target_key, reader_key, (), True, rlimit) is True:
            return True
        return None
    return True


def prove_in_place_safe(
    target: Layout,
    reader: Layout,
    stated: Stated = (),
    *,
    check_double_write: bool = True,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """Prove that writing `target` while reading `reader` in C order is safe under `stated`.

    `reader` must already be broadcast to `target.shape`. Proves both:
    (1) no RAW hazard: `not exists n in Omega_F, i <lex j in B(S_T): phi_T(i) == phi_R(j)`
    (2) when `check_double_write` is True, no conflicting double-write:
        `not exists n in Omega_F, i <lex j in B(S_T): phi_T(i) == phi_T(j) and phi_R(i) != phi_R(j)`.
    Returns True when safe for all assignments, False when a hazard witness
    exists, and None on `ANY`, mismatched shapes, overflow, or Z3 `unknown`.
    """
    if _layout_has_any(target) or _layout_has_any(reader) or target.shape != reader.shape:
        return None
    return _prove_in_place_safe_cached(
        _layout_key(target), _layout_key(reader), _canonical(stated), check_double_write, rlimit
    )


def _addr_expr(offset: Dim | int, strides: tuple[int, ...], indices: Sequence[Any], env: _Env) -> Any:
    """Build the Z3 expression `offset + sum(s * idx)`."""
    total = to_z3(offset, env)
    for s, idx in zip(strides, indices, strict=True):
        if s == 0:
            continue
        term = idx if s == 1 else -idx if s == -1 else s * idx
        total = total + term
    return total


def _eval_concrete_addr(offset: Dim | int, strides: tuple[int, ...], values: Sequence[int]) -> Dim | int:
    """Compute `offset + sum(s * v)` as `int` or `PolyForm` without importing `dims`."""
    shift = sum(s * v for s, v in zip(strides, values, strict=True))
    if isinstance(offset, int):
        return offset + shift
    assert isinstance(offset, PolyForm)
    if shift == 0:
        return offset
    out = forms.add(offset, forms.const(shift))
    const = forms.as_constant(out)
    return out if const is None else const


def _verify_bounds_universal(stated: Stated, shape: tuple[Dim | int, ...], indices: Sequence[int], rlimit: int) -> bool:
    for d, idx in zip(shape, indices, strict=True):
        if idx < 0:
            return False
        if isinstance(d, int):
            if idx >= d:
                return False
        elif prove_poly(stated, d, ">", idx, rlimit=rlimit) is not True:
            return False
    return True


def _overlap_witness_universal(
    shape_a: tuple[Dim | int, ...],
    strides_a: tuple[int, ...],
    offset_a: Dim | int,
    shape_b: tuple[Dim | int, ...],
    strides_b: tuple[int, ...],
    offset_b: Dim | int,
    stated: Stated,
    lows_a: tuple[int, ...],
    lows_b: tuple[int, ...],
    rlimit: int,
) -> bool:
    if not all(lo >= 1 for lo in lows_a) or not all(lo >= 1 for lo in lows_b):
        return False
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    ia = [z3.Int(f"wi:{k}", ctx=ctx) for k in range(len(shape_a))]
    ib = [z3.Int(f"wj:{k}", ctx=ctx) for k in range(len(shape_b))]
    stated_exprs = stated_to_z3(stated, env)
    addr_a = _addr_expr(offset_a, strides_a, ia, env)
    addr_b = _addr_expr(offset_b, strides_b, ib, env)
    solver.add(env.domain())
    solver.add(stated_exprs)
    for var, lo in zip(ia, lows_a, strict=True):
        solver.add(var >= 0, var < lo)
    for var, lo in zip(ib, lows_b, strict=True):
        solver.add(var >= 0, var < lo)
    solver.add(addr_a == addr_b)
    if _check(solver, z3) != "sat":
        return False
    model = solver.model()
    vals_a = [_eval_int(model, var) for var in ia]
    vals_b = [_eval_int(model, var) for var in ib]
    if not _verify_bounds_universal(stated, shape_a, vals_a, rlimit):
        return False
    if not _verify_bounds_universal(stated, shape_b, vals_b, rlimit):
        return False
    lhs = _eval_concrete_addr(offset_a, strides_a, vals_a)
    rhs = _eval_concrete_addr(offset_b, strides_b, vals_b)
    return prove_poly(stated, lhs, "==", rhs, rlimit=rlimit) is True


@lru_cache(maxsize=2048)
@_or_undecided(None)
def _layout_overlap_smt_cached(
    shape_a: tuple[Dim | int, ...],
    strides_a: tuple[int, ...],
    offset_a: Dim | int,
    shape_b: tuple[Dim | int, ...],
    strides_b: tuple[int, ...],
    offset_b: Dim | int,
    stated: Stated,
    lows_a: tuple[int, ...],
    lows_b: tuple[int, ...],
    all_dropped_nonempty: bool,
    rlimit: int,
) -> bool | None:
    if len(shape_a) + len(shape_b) > 8:
        return None
    if _is_any(offset_a) or _is_any(offset_b):
        return None
    if any(_is_any(d) for d in shape_a) or any(_is_any(d) for d in shape_b):
        return None
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    ia = [z3.Int(f"i:{k}", ctx=ctx) for k in range(len(shape_a))]
    ib = [z3.Int(f"j:{k}", ctx=ctx) for k in range(len(shape_b))]
    stated_exprs = stated_to_z3(stated, env)
    bounds_a = [z3.And(var >= 0, var < to_z3(d, env)) for var, d in zip(ia, shape_a, strict=True)]
    bounds_b = [z3.And(var >= 0, var < to_z3(d, env)) for var, d in zip(ib, shape_b, strict=True)]
    addr_a = _addr_expr(offset_a, strides_a, ia, env)
    addr_b = _addr_expr(offset_b, strides_b, ib, env)
    solver.add(env.domain())
    solver.add(stated_exprs)
    solver.add(bounds_a)
    solver.add(bounds_b)
    solver.add(addr_a == addr_b)
    verdict = _check(solver, z3)
    if verdict == "unsat":
        return False
    if verdict != "sat":
        return None
    has_sym = any(isinstance(v, PolyForm) for v in (*shape_a, *shape_b, offset_a, offset_b))
    if not has_sym:
        return True if all_dropped_nonempty else None
    if all_dropped_nonempty and _overlap_witness_universal(
        shape_a, strides_a, offset_a, shape_b, strides_b, offset_b, stated, lows_a, lows_b, rlimit
    ):
        return True
    return None


def layout_overlap_smt(
    shape_a: tuple[Dim | int, ...],
    strides_a: tuple[int, ...],
    offset_a: Dim | int,
    shape_b: tuple[Dim | int, ...],
    strides_b: tuple[int, ...],
    offset_b: Dim | int,
    stated: Stated,
    lows_a: tuple[int, ...],
    lows_b: tuple[int, ...],
    all_dropped_nonempty: bool,
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """Decide overlap for small-rank integer-stride layouts via QF_LIA.

    Returns `False` when no valid collision exists, `True` when a collision is
    guaranteed for every valid assignment, or `None` when undecided.
    """
    return _layout_overlap_smt_cached(
        shape_a,
        strides_a,
        offset_a,
        shape_b,
        strides_b,
        offset_b,
        _canonical(stated),
        lows_a,
        lows_b,
        all_dropped_nonempty,
        rlimit,
    )


def _in_place_witness_universal(
    shape: tuple[Dim | int, ...],
    strides_t: tuple[int, ...],
    offset_t: Dim | int,
    strides_r: tuple[int, ...],
    offset_r: Dim | int,
    stated: Stated,
    lows: tuple[int, ...],
    hazard: Literal["raw", "waw"],
    rlimit: int,
) -> bool:
    if not all(lo >= 1 for lo in lows):
        return False
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    rank = len(shape)
    ix = [z3.Int(f"wi:{k}", ctx=ctx) for k in range(rank)]
    jx = [z3.Int(f"wj:{k}", ctx=ctx) for k in range(rank)]
    stated_exprs = stated_to_z3(stated, env)
    solver.add(env.domain())
    solver.add(stated_exprs)
    for vi, vj, lo in zip(ix, jx, lows, strict=True):
        solver.add(vi >= 0, vi < lo, vj >= 0, vj < lo)
    solver.add(_lex_lt(z3, ctx, ix, jx))
    ti = _addr_expr(offset_t, strides_t, ix, env)
    if hazard == "raw":
        rj = _addr_expr(offset_r, strides_r, jx, env)
        solver.add(ti == rj)
    else:
        tj = _addr_expr(offset_t, strides_t, jx, env)
        ri = _addr_expr(offset_r, strides_r, ix, env)
        rj = _addr_expr(offset_r, strides_r, jx, env)
        solver.add(ti == tj, ri != rj)
    if _check(solver, z3) != "sat":
        return False
    model = solver.model()
    vals_i = [_eval_int(model, var) for var in ix]
    vals_j = [_eval_int(model, var) for var in jx]
    if not _verify_bounds_universal(stated, shape, vals_i, rlimit):
        return False
    if not _verify_bounds_universal(stated, shape, vals_j, rlimit):
        return False
    lhs_t = _eval_concrete_addr(offset_t, strides_t, vals_i)
    if hazard == "raw":
        rhs_r = _eval_concrete_addr(offset_r, strides_r, vals_j)
        return prove_poly(stated, lhs_t, "==", rhs_r, rlimit=rlimit) is True
    rhs_t = _eval_concrete_addr(offset_t, strides_t, vals_j)
    lhs_r = _eval_concrete_addr(offset_r, strides_r, vals_i)
    rhs_r = _eval_concrete_addr(offset_r, strides_r, vals_j)
    return (
        prove_poly(stated, lhs_t, "==", rhs_t, rlimit=rlimit) is True
        and prove_poly(stated, lhs_r, "!=", rhs_r, rlimit=rlimit) is True
    )


@lru_cache(maxsize=2048)
@_or_undecided(None)
def _layout_in_place_smt_cached(
    shape: tuple[Dim | int, ...],
    strides_t: tuple[int, ...],
    offset_t: Dim | int,
    strides_r: tuple[int, ...],
    offset_r: Dim | int,
    stated: Stated,
    lows: tuple[int, ...],
    all_dropped_nonempty: bool,
    check_waw: bool,
    rlimit: int,
) -> bool | None:
    rank = len(shape)
    if rank == 0 or rank > 4:
        return None
    if _is_any(offset_t) or _is_any(offset_r) or any(_is_any(d) for d in shape):
        return None
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    ix = [z3.Int(f"i:{k}", ctx=ctx) for k in range(rank)]
    jx = [z3.Int(f"j:{k}", ctx=ctx) for k in range(rank)]
    stated_exprs = stated_to_z3(stated, env)
    box = [
        z3.And(vi >= 0, vi < to_z3(d, env), vj >= 0, vj < to_z3(d, env))
        for vi, vj, d in zip(ix, jx, shape, strict=True)
    ]
    order = _lex_lt(z3, ctx, ix, jx)
    ti = _addr_expr(offset_t, strides_t, ix, env)
    rj = _addr_expr(offset_r, strides_r, jx, env)
    has_sym = any(isinstance(v, PolyForm) for v in (*shape, offset_t, offset_r))

    raw_solver = _new_solver(z3, ctx, rlimit)
    raw_solver.add(env.domain())
    raw_solver.add(stated_exprs)
    raw_solver.add(box)
    raw_solver.add(order)
    raw_solver.add(ti == rj)
    raw_verdict = _check(raw_solver, z3)
    if raw_verdict == "sat":
        if not has_sym:
            return False if all_dropped_nonempty else None
        if all_dropped_nonempty and _in_place_witness_universal(
            shape, strides_t, offset_t, strides_r, offset_r, stated, lows, "raw", rlimit
        ):
            return False

    waw_verdict: TriResult = "unsat"
    if check_waw:
        tj = _addr_expr(offset_t, strides_t, jx, env)
        ri = _addr_expr(offset_r, strides_r, ix, env)
        waw_solver = _new_solver(z3, ctx, rlimit)
        waw_solver.add(env.domain())
        waw_solver.add(stated_exprs)
        waw_solver.add(box)
        waw_solver.add(order)
        waw_solver.add(ti == tj, ri != rj)
        waw_verdict = _check(waw_solver, z3)
        if waw_verdict == "sat":
            if not has_sym:
                return False if all_dropped_nonempty else None
            if all_dropped_nonempty and _in_place_witness_universal(
                shape, strides_t, offset_t, strides_r, offset_r, stated, lows, "waw", rlimit
            ):
                return False

    if raw_verdict == "unsat" and waw_verdict == "unsat":
        return True
    return None


def layout_in_place_smt(
    shape: tuple[Dim | int, ...],
    strides_t: tuple[int, ...],
    offset_t: Dim | int,
    strides_r: tuple[int, ...],
    offset_r: Dim | int,
    stated: Stated,
    lows: tuple[int, ...],
    all_dropped_nonempty: bool,
    check_waw: bool,
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """Decide C-order `in_place` safety for small-rank integer-stride layouts via QF_LIA.

    Returns `True` when no RAW (or WAW, if `check_waw`) hazard exists,
    `False` when a hazard holds for every valid assignment, or `None` when
    undecided.
    """
    return _layout_in_place_smt_cached(
        shape,
        strides_t,
        offset_t,
        strides_r,
        offset_r,
        _canonical(stated),
        lows,
        all_dropped_nonempty,
        check_waw,
        rlimit,
    )

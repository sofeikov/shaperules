"""Hilbert bases and minimal solutions of the prime-exponent systems of `QF_MDO`.

Implements the integer part of Tiers 2 and 3 of `experimental/tensor_nia/qf-mdo-spec.md`, in pure Python apart from
one feasibility fallback:

- `hilbert_basis`: the generators `G` of `ker_N(A) = {v in N^n : A v = 0}`.
- `minimal_solutions`: the base set `H_p` of a system `S_p`, minimal in the *recession* order of Lemma 3.1.
- `is_feasible`: one element of `S_p`, or a proof that `S_p` is empty.

For example, `a + b == c + d` has the Hilbert basis `{a + c, a + d, b + c, b + d}`. With `a <= 1` added, `H_p` is
`{0, a + c, a + d}`: the solution `a + c` is not componentwise minimal, but it is the least one with `a = 1`.

**One monoid instead of slices.** Homogenize `S_p = {v in N^n : A v = b, L v >= l, U v <= u}` with one more
coordinate `t`: `M = {(v, t) in N^(n+1) : A v = b t, L v >= l t, U v <= u t}`. Its elements with `t = 0` are
`rec_N(S_p) = {w in ker_N(A) : U w = 0}`, because `L, U >= 0`. An element `(v, 1)` splits in `M` only as
`(w, 0) + (v - w, 1)`, so it is irreducible iff no non-zero `w` in `rec_N(S_p)` leaves `v - w` in `S_p`: this is
exactly the recession order. Hence `H_p` is the set of irreducible elements of `M` with `t = 1`, and no slice is
enumerated. `S_p` is `H_p` plus the monoid of the elements with `t = 0`, and nothing with `t >= 2` is ever built.

**One row at a time.** The rows cut `N^(n+1)` one after another. Let `M` be the monoid cut so far, with the
irreducible elements `G` (`t = 0`) and `T` (`t = 1`), and let `f` be the linear form of the next row.

- *Equality, `t = 0`.* `_split_by_form` finds the Hilbert bases of `{f >= 0}` and of `{f <= 0}` (Pottier's completion;
  the proof is there). Their elements with `f = 0` are the Hilbert basis of the face `{f = 0}`.
- *Inequality, `t = 0`.* The rows of `L` and `U` have one sign, so a lower row keeps all of `G`, and an upper row keeps
  the generators with `U w = 0`.
- *Any row, `t = 1`.* An element of the cut is `g + w` with `g` in `T` and `w` in `M` with `t = 0`, and `w` is a sum of
  generators on one side of `f`. If the element is irreducible, that side is opposite to the sign of `f(g)`, or `w` is
  0. The row then bounds how many generators there can be, so `_cut_module` lists all the sums.

For one equality `x_1 + ... + x_p == y_1 + ... + y_q` this gives the `p * q` sums `x_i + y_j` of the spec in `p * q`
steps, so that case needs no code of its own.

An equality with one variable alone on its side and coefficient 1 is substituted first (`_presolve`). This is a
bijection that keeps the recession order. It is also what makes long chains such as `w_k = w_{k+1} + w_{k+2}` cheap:
the entries of their Hilbert basis grow like Fibonacci numbers, and a search by unit steps would walk all of them.
"""
from __future__ import annotations

import bisect
import heapq
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from operator import add, le
from typing import NamedTuple

import z3

from experimental.tensor_nia.log_lp import BudgetExceeded, StepBudget

# A reducibility scan over this many generators costs about as much as building one candidate vector.
_SCAN_PER_STEP: int = 16
# Weight of a pair of generators against one multiset in `_choose_row`: new generators make all later rows dearer. The
# value is a compromise on random systems, and any value gives the same results.
_PAIR_WEIGHT: int = 10
# Completion steps `is_feasible` tries before it pays for a Z3 context (about 3 ms).
_FEASIBILITY_STEPS: int = 200
# Z3 counts roughly 1.5 million resource units a second, and a step of this module takes at most about 10 microseconds.
_RLIMIT_PER_STEP: int = 10
_MAX_RLIMIT: int = 2**32 - 1


class _Relation(StrEnum):
    """Relation of an affine form to zero in a presolved row."""

    EQ = "=="
    GE = ">="


class _Combination(StrEnum):
    """Which multisets of positive sizes `_combinations` lists for a target."""

    EXACT = "exact"  # the sizes add up to the target
    COVER = "cover"  # the sizes reach the target, and miss it without the last one
    WITHIN = "within"  # the sizes do not pass the target


@dataclass(frozen=True)
class PrimeLocalSystem:
    """The system `S_p` of the exponents of one prime: `A v = b`, `L v >= l`, `U v <= u` over `v in N^num_vars`.

    Attributes:
        num_vars: Number of variables `n`.
        equalities: Pairs `(row, rhs)` with integer entries of any sign.
        lower: Pairs `(row, bound)` with `row >= 0` entrywise, meaning `row . v >= bound`.
        upper: Pairs `(row, bound)` with `row >= 0` entrywise, meaning `row . v <= bound`.
    """

    num_vars: int
    equalities: tuple[tuple[tuple[int, ...], int], ...] = ()
    lower: tuple[tuple[tuple[int, ...], int], ...] = ()
    upper: tuple[tuple[tuple[int, ...], int], ...] = ()

    def __post_init__(self) -> None:
        """Validate the shapes and the signs that the recession order relies on.

        Raises:
            ValueError: If `num_vars` is negative, a row has the wrong length, or a bound row has a negative entry.
        """
        if self.num_vars < 0:
            raise ValueError(f"PrimeLocalSystem requires num_vars >= 0, got {self.num_vars}")
        for row, _ in (*self.equalities, *self.lower, *self.upper):
            if len(row) != self.num_vars:
                raise ValueError(f"PrimeLocalSystem row {row} has length {len(row)}, expected {self.num_vars}")
        for row, _ in (*self.lower, *self.upper):
            if any(a < 0 for a in row):
                raise ValueError(f"PrimeLocalSystem bound row must be non-negative, got {row}")

    def bounded_coordinates(self) -> frozenset[int]:
        """Return `F_p`, the coordinates that some upper row bounds.

        Returns:
            Indices `i` with a positive entry in at least one row of `U`.
        """
        return frozenset(i for row, _ in self.upper for i, a in enumerate(row) if a > 0)

    def contains(self, point: Sequence[int]) -> bool:
        """Check exactly whether `point` is a solution.

        Args:
            point: Candidate exponent vector.

        Returns:
            `True` iff `point` has `num_vars` non-negative entries and satisfies every row.
        """
        return (
            len(point) == self.num_vars
            and all(v >= 0 for v in point)
            and all(_dot(row, point) == rhs for row, rhs in self.equalities)
            and all(_dot(row, point) >= bound for row, bound in self.lower)
            and all(_dot(row, point) <= bound for row, bound in self.upper)
        )


@dataclass(frozen=True)
class _Affine:
    """An affine form `coeffs . v + constant` over the original variables.

    Attributes:
        coeffs: One coefficient per variable.
        constant: Constant term.
    """

    coeffs: tuple[int, ...]
    constant: int

    def substitute(self, index: int, value: _Affine) -> _Affine:
        """Replace one variable by an affine form that does not contain it.

        Args:
            index: Variable to replace.
            value: Form to put in its place.

        Returns:
            The form after the substitution.
        """
        factor = self.coeffs[index]
        if factor == 0:
            return self
        coeffs = tuple(
            factor * b if i == index else a + factor * b
            for i, (a, b) in enumerate(zip(self.coeffs, value.coeffs, strict=True))
        )
        return _Affine(coeffs, self.constant + factor * value.constant)

    def negated(self) -> _Affine:
        """Return the form with the opposite sign.

        Returns:
            `-coeffs . v - constant`.
        """
        return _Affine(tuple(-a for a in self.coeffs), -self.constant)


@dataclass(frozen=True)
class _Row:
    """One presolved constraint `form == 0` or `form >= 0`.

    The coefficients of a `GE` row all have the same sign: this holds for the rows of `L` and `U`, and
    `_presolve` substitutes only forms with coefficients `>= 0`.

    Attributes:
        form: Affine form over the original variables.
        relation: Relation of the form to zero.
    """

    form: _Affine
    relation: _Relation


@dataclass(frozen=True)
class _Presolved:
    """A system after substitution, in bijection with the original one.

    Attributes:
        free: Original indices of the variables that remain, increasing.
        rows: Constraints on the free variables; substituted variables have coefficient 0.
        values: For each original variable, its value as a form over the free variables.
    """

    free: tuple[int, ...]
    rows: tuple[_Row, ...]
    values: tuple[_Affine, ...]

    def expand(self, points: Sequence[Sequence[int]]) -> list[tuple[int, ...]]:
        """Return the original vectors that vectors over the free variables stand for.

        Args:
            points: Vectors with one value per free variable.

        Returns:
            One vector per point, in the same order, with one value per original variable.
        """
        recipes = [
            (form.constant, [(k, form.coeffs[i]) for k, i in enumerate(self.free) if form.coeffs[i]])
            for form in self.values
        ]
        return [tuple(sum((c * point[k] for k, c in terms), base) for base, terms in recipes) for point in points]


class _Element(NamedTuple):
    """An element of the monoid cut so far.

    Attributes:
        key: Values that must stay non-negative: the free variables, then the forms of the `GE` rows already cut. The
            difference of two elements is in the monoid iff the difference of the keys is non-negative.
        pending: Values of the forms of the rows not cut yet.
    """

    key: tuple[int, ...]
    pending: tuple[int, ...]


class _Side:
    """The elements on which the form being cut has one sign, in increasing order of degree.

    Attributes:
        degrees: Degree `sum(key)` of each element.
        keys: Absolute form value and then the key of each element: what must stay non-negative on this side.
        elements: The elements.
    """

    def __init__(self) -> None:
        """Start with no element."""
        self.degrees: list[int] = []
        self.keys: list[tuple[int, ...]] = []
        self.elements: list[_Element] = []

    def append(self, degree: int, value: int, element: _Element) -> None:
        """Add an element whose degree is at least the largest one so far.

        Args:
            degree: Degree of the element.
            value: Value of the form on the element.
            element: Element to add.
        """
        self.degrees.append(degree)
        self.keys.append((abs(value), *element.key))
        self.elements.append(element)

    def keys_below(self, degree: int) -> list[tuple[int, ...]]:
        """Return the keys of the elements of smaller degree: only these can reduce an element of the given degree.

        Args:
            degree: Degree to stay below.

        Returns:
            Keys of the elements with degree `< degree`.
        """
        return self.keys[: bisect.bisect_left(self.degrees, degree)]


def _dot(row: Sequence[int], point: Sequence[int]) -> int:
    """Return the inner product of two integer vectors of the same length.

    Args:
        row: First vector.
        point: Second vector.

    Returns:
        `sum_i row[i] * point[i]`.
    """
    return sum(a * v for a, v in zip(row, point, strict=True) if a)


def _normalize(row: _Row) -> _Row | bool:
    """Divide a row by the gcd of its coefficients and decide it when it is trivial.

    Args:
        row: Constraint to normalize.

    Returns:
        `True` if every `v >= 0` satisfies the row, `False` if none does, otherwise an equivalent row with coprime
        coefficients, whose first non-zero coefficient is positive if it is an equality.
    """
    coeffs, constant = row.form.coeffs, row.form.constant
    divisor = math.gcd(*coeffs)
    if row.relation is _Relation.GE:
        if constant >= 0 and all(a >= 0 for a in coeffs):
            return True
        if constant < 0 and all(a <= 0 for a in coeffs):
            return False
        # The form without its constant is a multiple of the divisor, so rounding down loses no integer point.
        return _Row(_Affine(tuple(a // divisor for a in coeffs), constant // divisor), row.relation)
    if divisor == 0:
        return constant == 0
    if constant % divisor:
        return False
    if next(a for a in coeffs if a) < 0:
        divisor = -divisor
    coeffs, constant = tuple(a // divisor for a in coeffs), constant // divisor
    if constant > 0 and all(a >= 0 for a in coeffs):
        return False
    return _Row(_Affine(coeffs, constant), row.relation)


def _forced_zeros(row: _Row) -> list[int]:
    """List the variables that a normalized row alone forces to 0.

    Args:
        row: Normalized row.

    Returns:
        Variables whose coefficient is larger than the bound of a row of the shape `sum_j c_j v_j <= bound` or
        `sum_j c_j v_j == bound` with all `c_j >= 0`.
    """
    form = row.form if row.relation is _Relation.EQ else row.form.negated()
    if any(a < 0 for a in form.coeffs):
        return []
    return [i for i, a in enumerate(form.coeffs) if a > -form.constant]


def _definition(row: _Row) -> tuple[int, _Affine] | None:
    """Read a normalized equality as `v_k == sum_j c_j v_j + constant` with all `c_j >= 0`.

    Args:
        row: Normalized row.

    Returns:
        The variable and the form that defines it, or `None` if the row has no such reading.
    """
    if row.relation is not _Relation.EQ:
        return None
    for form in (row.form, row.form.negated()):
        positive = [i for i, a in enumerate(form.coeffs) if a > 0]
        if len(positive) == 1 and form.coeffs[positive[0]] == 1:
            index = positive[0]
            coeffs = tuple(0 if i == index else -a for i, a in enumerate(form.coeffs))
            return index, _Affine(coeffs, -form.constant)
    return None


def _presolve(system: PrimeLocalSystem) -> _Presolved | None:
    """Substitute forced and explicitly defined variables until none is left.

    Every step is a bijection between the two solution sets that also maps one recession monoid onto the other: a
    variable forced to 0 is 0 in both, and in the recession monoid `w_k = sum_j c_j w_j` with `c_j >= 0` is
    non-negative by itself. So minimal solutions correspond to minimal solutions.

    Args:
        system: Original system.

    Returns:
        The presolved system, or `None` if a single row already has no solution.
    """
    size = system.num_vars
    values = [_Affine(tuple(int(i == k) for i in range(size)), 0) for k in range(size)]
    free = set(range(size))
    rows = [_Row(_Affine(row, -rhs), _Relation.EQ) for row, rhs in system.equalities]
    rows += [_Row(_Affine(row, -bound), _Relation.GE) for row, bound in system.lower]
    rows += [_Row(_Affine(row, -bound).negated(), _Relation.GE) for row, bound in system.upper]

    while True:
        normalized: dict[_Row, None] = {}
        for row in rows:
            outcome = _normalize(row)
            if outcome is False:
                return None
            if isinstance(outcome, _Row):
                normalized[outcome] = None
        rows = list(normalized)

        zero = _Affine((0,) * size, 0)
        definition = next(((i, zero) for row in rows for i in _forced_zeros(row)), None)
        definition = definition or next((found for row in rows if (found := _definition(row)) is not None), None)
        if definition is None:
            return _Presolved(tuple(sorted(free)), tuple(rows), tuple(values))
        index, value = definition
        free.remove(index)
        rows = [_Row(row.form.substitute(index, value), row.relation) for row in rows]
        values = [form.substitute(index, value) for form in values]
        if value.constant < 0:
            rows.append(_Row(value, _Relation.GE))


def _reduces(generator_keys: Sequence[tuple[int, ...]], key: tuple[int, ...], budget: StepBudget) -> bool:
    """Check whether some generator can be taken off an element without leaving the monoid.

    Args:
        generator_keys: Keys of the non-zero elements to try.
        key: Key of the element.
        budget: Step counter.

    Returns:
        `True` iff at least one generator key is `<= key` componentwise.

    Raises:
        BudgetExceeded: If the budget runs out.
    """
    budget.spend(len(generator_keys) // _SCAN_PER_STEP)
    return any(all(map(le, generator_key, key)) for generator_key in generator_keys)


def _split_by_form(
    generators: Sequence[_Element], index: int, budget: StepBudget
) -> tuple[list[_Element], list[_Element], list[_Element]]:
    """Generate the two halves `{f >= 0}` and `{f <= 0}` of a monoid of elements with `t = 0`.

    Start with the given generators and add sums `x + y` of elements found so far with `f(x) > 0 > f(y)`, unless the sum
    reduces, that is, splits into two non-zero elements on its own side of `f`.

    The result generates both halves. Write `z` with `f(z) >= 0` as a sum of elements found, with the least total
    `|f|` over the terms. Suppose it has terms `f(x) > 0 > f(y)`. By induction on the degree, `x + y` is a sum of
    elements found on its own side: it was added, or it splits into two parts of lower degree on that side. All these
    terms have the sign of `f(x + y)`, so their total `|f|` is `|f(x + y)| < |f(x)| + |f(y)|`, a contradiction. So no
    term has `f < 0`.

    The degree is `sum(key)`, which is additive and positive on non-zero elements, and sums are tried in its order. So
    all irreducible elements of lower degree are known when a sum is tested, and an element once added stays.

    Args:
        generators: Hilbert basis of the monoid.
        index: Position in `pending` of the form `f`.
        budget: Step counter; each sum costs one step.

    Returns:
        Lists `(zero, positive, negative)` by the sign of `f`: `zero + positive` is the Hilbert basis of `{f >= 0}`,
        and `zero + negative` is the one of `{f <= 0}`.

    Raises:
        BudgetExceeded: If the budget runs out.
    """
    zero, positive, negative = _Side(), _Side(), _Side()
    for generator in sorted(generators, key=lambda g: sum(g.key)):
        value = generator.pending[index]
        side = zero if value == 0 else positive if value > 0 else negative
        side.append(sum(generator.key), value, generator)
    budget.spend(len(positive.elements) * len(negative.elements))
    queue = [(d + e, i, j) for i, d in enumerate(positive.degrees) for j, e in enumerate(negative.degrees)]
    heapq.heapify(queue)
    seen: set[tuple[int, ...]] = set()
    while queue:
        degree, i, j = heapq.heappop(queue)
        first, second = positive.elements[i], negative.elements[j]
        element = _Element(tuple(map(add, first.key, second.key)), tuple(map(add, first.pending, second.pending)))
        if element.key in seen:
            continue
        seen.add(element.key)
        value = element.pending[index]
        key = (abs(value), *element.key)
        if _reduces(zero.keys_below(degree), key, budget):
            continue
        if value == 0:
            zero.append(degree, value, element)
            continue
        side, other = (positive, negative) if value > 0 else (negative, positive)
        if _reduces(side.keys_below(degree), key, budget):
            continue
        budget.spend(len(other.elements))
        fresh = len(side.elements)
        for k, other_degree in enumerate(other.degrees):
            heapq.heappush(queue, (degree + other_degree, *((fresh, k) if value > 0 else (k, fresh))))
        side.append(degree, value, element)
    return zero.elements, positive.elements, negative.elements


def _combinations(
    start: _Element,
    parts: Sequence[tuple[_Element, int]],
    target: int,
    mode: _Combination,
    zero: Sequence[_Element],
    budget: StepBudget,
) -> Iterator[_Element]:
    """List `start` plus every multiset of `parts` whose total size fits `target`.

    A partial sum that a generator of `zero` reduces is dropped with all its extensions: such a generator has form
    value 0, so it reduces each of them as well.

    Args:
        start: Element to add to.
        parts: Pairs of an element with `t = 0` and its size, the positive amount it contributes.
        target: Amount to reach or to stay within (`>= 0`).
        mode: How the total size must compare with the target.
        zero: Generators whose form value is 0.
        budget: Step counter; each partial sum costs one step.

    Yields:
        The sums, `start` itself included when the empty multiset fits. Different multisets may give equal sums.

    Raises:
        BudgetExceeded: If the budget runs out.
    """
    zero_keys = [generator.key for generator in zero]
    divisors = [0] * (len(parts) + 1)
    for i in range(len(parts) - 1, -1, -1):
        divisors[i] = math.gcd(parts[i][1], divisors[i + 1])
    stack = [(0, start, target)]
    seen: set[tuple[int, tuple[int, ...]]] = set()
    while stack:
        position, element, remaining = stack.pop()
        if (position, element.key) in seen:
            continue
        seen.add((position, element.key))
        if _reduces(zero_keys, element.key, budget):
            continue
        if remaining <= 0:
            yield element
            continue
        if position == len(parts):
            if mode is _Combination.WITHIN:
                yield element
            continue
        part, size = parts[position]
        last = position + 1 == len(parts)
        if mode is _Combination.EXACT and remaining % divisors[position]:
            continue
        most = -(-remaining // size) if mode is _Combination.COVER else remaining // size
        # The last part must close the gap alone, so only its largest count is of use.
        least = most if last and mode is not _Combination.WITHIN else 0
        for count in range(least, most + 1):
            budget.spend()
            grown = element if count == 0 else _Element(
                tuple(a + count * b for a, b in zip(element.key, part.key, strict=True)),
                tuple(a + count * b for a, b in zip(element.pending, part.pending, strict=True)),
            )
            stack.append((position + 1, grown, remaining - count * size))


def _cut_module(
    module: Sequence[_Element],
    index: int,
    relation: _Relation,
    halves: tuple[list[_Element], list[_Element], list[_Element]],
    budget: StepBudget,
) -> list[_Element]:
    """List the elements with `t = 1` that may be irreducible after one more row.

    Args:
        module: Irreducible elements with `t = 1` before the cut.
        index: Position in `pending` of the form `f` of the row.
        relation: Relation of the row.
        halves: `(zero, positive, negative)` generators with `t = 0`, by the sign of `f`.
        budget: Step counter.

    Returns:
        Elements that satisfy the row, without repetitions, among them every irreducible one.

    Raises:
        BudgetExceeded: If the budget runs out.
    """
    zero, positive, negative = halves
    # `_combinations` computes the count of the last part, so the smallest size, which allows the most counts, is last.
    raising = sorted(((g, g.pending[index]) for g in positive), key=lambda pair: -pair[1])
    lowering = sorted(((g, -g.pending[index]) for g in negative), key=lambda pair: -pair[1])
    found: dict[tuple[int, ...], _Element] = {}
    for element in module:
        value = element.pending[index]
        if relation is _Relation.EQ:
            parts, mode = (raising if value < 0 else lowering), _Combination.EXACT
        elif value < 0:
            parts, mode = raising, _Combination.COVER
        else:
            parts, mode = lowering, _Combination.WITHIN
        for grown in _combinations(element, parts, abs(value), mode, zero, budget):
            found[grown.key] = grown
    return list(found.values())


def _choose_row(generators: Sequence[_Element], module: Sequence[_Element], relations: Sequence[_Relation]) -> int:
    """Choose the row to cut next: the one with the least estimated work.

    The order does not change the result. It changes the size of the intermediate bases by orders of magnitude. The
    work of an equality counts the pairs of generators to add and the size of the values to cancel. The work of any row
    bounds the multisets that `_cut_module` may have to list.

    Args:
        generators: Current generators with `t = 0`.
        module: Current generators with `t = 1`.
        relations: Relations of the pending rows (at least one).

    Returns:
        Position of the chosen row.
    """
    costs = []
    for index, relation in enumerate(relations):
        positive = sorted((g.pending[index] for g in generators if g.pending[index] > 0), reverse=True)
        negative = sorted((-g.pending[index] for g in generators if g.pending[index] < 0), reverse=True)
        cost = 0
        if positive and negative:
            cost = _PAIR_WEIGHT * len(positive) * len(negative) * max(positive[0], negative[0])
        for value, repeats in Counter(element.pending[index] for element in module).items():
            sizes = positive if value < 0 else negative
            if relation is _Relation.EQ or value < 0:
                # The last part is computed, not searched for.
                sizes = sizes[:-1]
            cost += repeats * math.prod(abs(value) // size + 1 for size in sizes)
        costs.append((cost, index))
    return min(costs)[1]


def _irreducibles(
    presolved: _Presolved, with_module: bool, budget: StepBudget
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Compute the irreducible elements with `t = 0` and `t = 1` of the homogenized monoid.

    Args:
        presolved: Presolved system.
        with_module: Whether to compute the elements with `t = 1` too.
        budget: Step counter.

    Returns:
        Pair `(generators, module)` of vectors over the free variables. If `with_module` is set and the system has no
        solution, both are empty.

    Raises:
        BudgetExceeded: If the budget runs out.
        AssertionError: If a `GE` row has mixed signs, which would be a bug in `_presolve`.
    """
    size = len(presolved.free)
    relations = [row.relation for row in presolved.rows]
    generators = [
        _Element(tuple(int(i == k) for i in range(size)), tuple(row.form.coeffs[index] for row in presolved.rows))
        for k, index in enumerate(presolved.free)
    ]
    module = [_Element((0,) * size, tuple(row.form.constant for row in presolved.rows))] if with_module else []

    while relations:
        index = _choose_row(generators, module, relations)
        relation = relations.pop(index)
        if relation is _Relation.EQ:
            zero, positive, negative = _split_by_form(generators, index, budget)
            generators = zero
        else:
            zero = [g for g in generators if g.pending[index] == 0]
            positive = [g for g in generators if g.pending[index] > 0]
            negative = [g for g in generators if g.pending[index] < 0]
            if positive and negative:
                raise AssertionError("a bound row has both signs on the recession monoid")
            generators = zero + positive
        if with_module:
            module = _cut_module(module, index, relation, (zero, positive, negative), budget)
        generators = [_drop_row(g, index, relation) for g in generators]
        module = [_drop_row(element, index, relation) for element in module]
        if with_module:
            keys = [g.key for g in generators]
            module = [element for element in module if not _reduces(keys, element.key, budget)]
            if not module:
                return [], []
    return [g.key[:size] for g in generators], [element.key[:size] for element in module]


def _drop_row(element: _Element, index: int, relation: _Relation) -> _Element:
    """Take the form of a row just cut out of `pending`, and keep it in the key if it must stay non-negative.

    Args:
        element: Element that satisfies the row.
        index: Position of the row in `pending`.
        relation: Relation of the row.

    Returns:
        The same element for the next cut.
    """
    pending = element.pending[:index] + element.pending[index + 1 :]
    if relation is _Relation.EQ:
        return _Element(element.key, pending)
    return _Element((*element.key, element.pending[index]), pending)


def hilbert_basis(matrix: Sequence[Sequence[int]], num_vars: int, budget: StepBudget) -> tuple[tuple[int, ...], ...]:
    """Compute the Hilbert basis of `ker_N(A) = {v in N^num_vars : A v = 0}`.

    Args:
        matrix: Rows of the integer matrix `A`, each of length `num_vars`.
        num_vars: Number of variables.
        budget: Step counter, shared with the caller.

    Returns:
        The componentwise minimal non-zero solutions, sorted. Every solution is a sum of them.

    Raises:
        ValueError: If a row has the wrong length.
        BudgetExceeded: If the budget runs out.
        AssertionError: If a computed vector fails the exact check, which would be a bug.
    """
    system = PrimeLocalSystem(num_vars, equalities=tuple((tuple(row), 0) for row in matrix))
    presolved = _presolve(system)
    if presolved is None:
        raise AssertionError("a homogeneous system has the solution 0")
    generators, _ = _irreducibles(presolved, False, budget)
    basis = sorted(presolved.expand(generators))
    for vector in basis:
        if not (any(vector) and system.contains(vector)):
            raise AssertionError(f"Hilbert basis element {vector} is not a non-zero solution")
    return tuple(basis)


def minimal_solutions(system: PrimeLocalSystem, budget: StepBudget) -> tuple[tuple[int, ...], ...]:
    """Compute `H_p`, the solutions of `S_p` that are minimal in the recession order.

    A solution `h` is below `v` iff `v - h` is in `rec_N(S_p) = {w in ker_N(A) : w_i = 0 for i in F_p}`. This is the
    same as the componentwise minimal solutions of every slice with fixed values on `F_p`, the coordinates that upper
    rows bound. Without upper rows it is plain componentwise minimality.

    Args:
        system: The system `S_p`.
        budget: Step counter, shared with the caller.

    Returns:
        The minimal solutions, sorted. The tuple is empty iff the system has no solution.

    Raises:
        BudgetExceeded: If the budget runs out.
        AssertionError: If a computed vector fails the exact check, which would be a bug.
    """
    presolved = _presolve(system)
    if presolved is None:
        return ()
    _, module = _irreducibles(presolved, True, budget)
    solutions = sorted(presolved.expand(module))
    for solution in solutions:
        if not system.contains(solution):
            raise AssertionError(f"Minimal solution {solution} fails the system")
    return tuple(solutions)


def _z3_point(presolved: _Presolved, budget: StepBudget) -> tuple[int, ...] | None:
    """Ask Z3's `QF_LIA` solver for one solution of a presolved system.

    Args:
        presolved: Presolved system.
        budget: Step counter; its remaining steps set Z3's resource limit, and Z3's use is charged to it.

    Returns:
        Values of the free variables, or `None` if Z3 proves that there are none.

    Raises:
        BudgetExceeded: If Z3 answers `unknown` or the budget runs out.
    """
    allowance = budget.limit - budget.spent
    if allowance <= 0:
        # An `rlimit` of 0 would mean no limit.
        raise BudgetExceeded(f"step budget of {budget.limit} exceeded")
    # A private context makes the answer independent of whatever else the process did with Z3.
    context = z3.Context()
    solver = z3.SolverFor("QF_LIA", ctx=context)
    solver.set("rlimit", min(allowance * _RLIMIT_PER_STEP, _MAX_RLIMIT))
    names = [z3.Int(f"v{i}", context) for i in presolved.free]
    for name in names:
        solver.add(name >= 0)
    for row in presolved.rows:
        terms = [row.form.coeffs[i] * name for i, name in zip(presolved.free, names, strict=True) if row.form.coeffs[i]]
        form = z3.Sum(terms) + row.form.constant
        solver.add(form == 0 if row.relation is _Relation.EQ else form >= 0)
    verdict = solver.check()
    statistics = solver.statistics()
    used = statistics.get_key_value("rlimit count") if "rlimit count" in statistics.keys() else 0
    if verdict == z3.unknown:
        raise BudgetExceeded(f"Z3 QF_LIA answered unknown: {solver.reason_unknown()}")
    budget.spend(min(allowance, 1 + used // _RLIMIT_PER_STEP))
    if verdict == z3.unsat:
        return None
    model = solver.model()
    return tuple(model.eval(name, model_completion=True).as_long() for name in names)


def is_feasible(system: PrimeLocalSystem, budget: StepBudget) -> tuple[int, ...] | None:
    """Find one solution of `S_p`, or prove that there is none.

    Small systems are settled by the completion of `minimal_solutions`, larger ones by Z3.

    Args:
        system: The system `S_p`.
        budget: Step counter, shared with the caller.

    Returns:
        A solution, or `None` if the system is proved empty.

    Raises:
        BudgetExceeded: If the budget runs out or Z3 answers `unknown`. This says nothing about the system.
        AssertionError: If the solution fails the exact check, which would be a bug.
    """
    presolved = _presolve(system)
    if presolved is None:
        return None
    trial = StepBudget(_FEASIBILITY_STEPS)
    try:
        found = _irreducibles(presolved, True, trial)[1]
    except BudgetExceeded:
        budget.spend(trial.limit)
        point = _z3_point(presolved, budget)
        found = [] if point is None else [point]
    else:
        budget.spend(trial.spent)
    if not found:
        return None
    # The smallest exponents give the smallest model.
    solution = min(presolved.expand(found), key=lambda v: (sum(v), v))
    if not system.contains(solution):
        raise AssertionError(f"Solution {solution} fails the system")
    return solution

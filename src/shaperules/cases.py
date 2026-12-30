"""The cases of an `Unknown`: conditions on the sizes, and the answer under each.

An `Unknown` says in words what its answer depends on. Its `cases` say it
as data: at each place in the result that depends on the sizes, a list of
cases, each a `Condition` on the names and the answer where it holds.
Exactly one case of each place holds at every assignment of the names.

    >>> import shaperules as sr
    >>> answer = sr.broadcast(("n",), (3,))
    >>> for case in answer.cases.expanded():
    ...     print(case.when, "->", case.then)
    n == 1 or n == 3 -> Known(value=(3,))
    n != 1 and n != 3 -> Refused(refusal=Refusal(kind='broadcast', ...))
    >>> print(answer.cases.valid)
    n == 1 or n == 3

A condition prints as a Python expression over the names, so a client can
put it in a guard, and evaluates itself at an assignment with `holds`:

    >>> guard = answer.cases.valid
    >>> [n for n in range(5) if guard.holds({"n": n})]
    [1, 3]
    >>> [n for n in range(5) if eval(str(guard), {}, {"n": n})]
    [1, 3]

The places are joined by "and" and not multiplied out: a broadcast with
five axes in doubt has five places of two or three cases each.
`Cases.expanded` multiplies them out for a caller that wants one list.

`broadcast` (and `where`, `clip` and `broadcast_arrays`), `broadcast_to`,
`matmul`, `dot`, `inner`, `vecdot`, `tensordot`, `concatenate`, `stack`,
`hstack`, `vstack`, `column_stack`, `dstack`, the reductions that need an
element (`reduce`, `arg_reduce`, `reduce_shape`, including `average`, whose
result must hold one), `diff`, `tile`, `repeat`, `pad`, `index` (integers,
slices, index arrays and masks), `squeeze`, `reshape`, `partition` and
`argpartition` write them. Every other rule leaves `cases` as None, and
these do too where a size is `ANY`, a run of axes is involved, or a rule
hits a case limit or an unmodelled check (such as an unproved symbolic
slice step).
"""
from __future__ import annotations

import itertools
import os
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cmp_to_key, lru_cache
from math import gcd
from typing import Any, Generic, TypeVar, cast

from . import _points, _smt, _witness, forms
from ._context import metered_cache
from ._read import _AxisInt, integer
from .dims import (
    AnyDim,
    Dim,
    DimLike,
    Sizes,
    _difference,
    _integers,
    _prove_compare,
    _readable,
    dim_or_int,
    equal,
    fmt,
    names,
    substitute,
)
from .facts import _CHECK_UNIQUE, MAX_FACTS, Contradiction, Facts, _solve_unit, _solve_upper, _stated
from .forms import PolyForm
from .outcome import Known, Outcome, Refused, Unknown

T_co = TypeVar("T_co", covariant=True)
_T = TypeVar("_T")

_NO_FACTS = Facts()
_OPS = ("==", "!=", "<=", ">=")
_OP_ORDER = {"==": 0, ">=": 1, "<=": 2, "!=": 3}

MAX_EXPANDED = 4096
"""The most combinations `Cases.expanded()` multiplies out before raising `ValueError`."""

_VALID_STR_NODES = 64
"""Node-count ceiling below which `Split.valid` breaks ties by `len(str(...))`."""


class Condition:
    """A condition on the sizes: comparisons and divisibility, joined by "and" and "or".

    The kinds are `Compare`, `Divides`, `AllOf` ("and") and `AnyOf`
    ("or"). `TRUE` and `FALSE` are the empty `AllOf` and `AnyOf`.
    Conditions combine with `&`, `|` and `~`, which keep them simplified.
    """

    __slots__ = ()

    def holds(self, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> bool:
        """Whether the condition holds at an assignment.

        Args:
            sizes: A size for every name the condition mentions, as
                `shaperules.dims.substitute` takes them: an integer, not
                negative.

        Returns:
            True when it holds.

        Raises:
            KeyError: When a name has no size.
            TypeError: When a size is not an integer, a bool among them.
            ValueError: When a size is negative.
        """
        return self._holds(_integers(sizes))

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        raise NotImplementedError

    def under(self, facts: Facts | None = None) -> bool | None:
        """Whether facts settle the condition.

        Args:
            facts: The facts. None states none: the condition is then
                settled only when it holds, or fails, for every assignment.

        Returns:
            True when it holds at every assignment the facts allow, False
            when it holds at none, None when the facts do not say.

        Raises:
            TypeError: When `facts` is neither a `Facts` nor None.
        """
        raise NotImplementedError

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        """The condition as facts, for the branch of code it guards.

        A condition becomes facts when it is a bound (`n >= 1`, `n <= 4`,
        `k <= n`), an equality of a name with an integer, another name or a
        formula (`n == 3`, `n == m`, `b == 2*c`), a name unequal to an
        integer or another name (`n != 1`, `n != m`), divisibility of a
        name (`a % 4 == 0`), or several of those joined by "and".

        Args:
            facts: Facts to add the condition to. None starts from none.

        Returns:
            The facts and the condition, or None when facts cannot express
            it: `n == 1 or n == 3`, `n % 2 != 0`, `n + 1 != 2*m`.

        Raises:
            ValueError: When the condition contradicts the facts given.
            TypeError: When `facts` is neither a `Facts` nor None.
        """
        raise NotImplementedError

    def facts_part(self, facts: Facts | None = None) -> Facts:
        """The facts of the parts of the condition that `as_facts` understands, the rest left out.

        Where `as_facts` returns None for the whole condition when one part
        of an "and" cannot become a fact (such as an "or" or `% c != 0`),
        this adds every part that can and leaves the rest out.

        Args:
            facts: Facts to add those parts to. None starts from none.

        Returns:
            The facts and each part of the condition that can become one.

        Raises:
            ValueError: When those parts contradict each other or the facts
                given.
            TypeError: When `facts` is neither a `Facts` nor None.
        """
        return self._facts_part(_given(facts))

    def _facts_part(self, facts: Facts) -> Facts:
        if len(facts._stated) >= MAX_FACTS:
            return facts
        try:
            found = self.as_facts(facts)
        except Contradiction:
            raise
        except ValueError:
            return facts
        return facts if found is None else found

    def pins(self) -> dict[str, int]:
        """The names the condition fixes to one integer: `n == 3`, or one among parts joined by "and".

        Returns:
            Each pinned name and its integer value.
        """
        out: dict[str, int] = {}
        self._pins(out)
        return out

    def _pins(self, out: dict[str, int]) -> None:
        pass

    def substitute(self, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> Condition:
        """The condition with integers put in for some or all of its names, simplified.

        Each comparison and divisibility check is rebuilt after putting the
        integers in, so `k == n - 1` with `n` 2 is `k == 1` and `b == 2*c`
        with `b` 1 is `FALSE`. Unlike `shaperules.dims.substitute`, a side
        that falls below 0 is allowed, as `n//2 - 1` is at `n` 0.

        Args:
            sizes: A size for some or all of the names, as
                `shaperules.dims.substitute` takes them: an integer, not
                negative.

        Returns:
            The simplified condition: `TRUE` or `FALSE` once every name it
            mentions has a value.

        Raises:
            TypeError: When `sizes` is not a mapping, a size is not an
                integer (a bool among them), or a name is not text or a
                name's size.
            ValueError: When a size is negative, a name's size is not one
                name, or two spellings of one name are given two sizes.
        """
        values = _integers(sizes)
        if not values:
            return self
        return self._substitute(values)

    def _substitute(self, sizes: Mapping[str, int | PolyForm]) -> Condition:
        raise NotImplementedError

    def names(self) -> tuple[str, ...]:
        """The names the condition mentions, each once, sorted.

        Returns:
            The names.
        """
        found: set[str] = set()
        self._collect(found)
        return tuple(sorted(found))

    def _collect(self, found: set[str]) -> None:
        raise NotImplementedError

    def text(self, display: Callable[[str], str] | None = None) -> str:
        """The condition as a Python expression: `n == 1 or n == 3`, `n % 2 == 0`.

        Args:
            display: Maps a name to the text shown for it. None shows
                names as they are.

        Returns:
            The text. Evaluated as Python with a value for each name, it
            gives `holds`. A name Python does not read as one, such as a
            name `fresh` made, a keyword or `__debug__`, which Python
            reads as a constant, is written between backticks,
            `` `k#1` == 3 ``, which Python refuses rather than misreads:
            `#` would begin a comment.
        """
        raise NotImplementedError

    def __str__(self) -> str:
        return self.text()

    def __and__(self, other: Condition) -> Condition:
        return all_of(self, other)

    def __or__(self, other: Condition) -> Condition:
        return any_of(self, other)

    def __invert__(self) -> Condition:
        return negate(self)


@dataclass(frozen=True, slots=True)
class Compare(Condition):
    """Two sizes compared: `left op right`.

    Attributes:
        left: A size, or a formula over the names.
        op: One of `"=="`, `"!="`, `"<="`, `">="`.
        right: A size, or a formula over the names.
    """

    left: Dim | int
    op: str
    right: Dim | int

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        return _witness.compared(_value(self.left, sizes), self.op, _value(self.right, sizes))

    def under(self, facts: Facts | None = None) -> bool | None:
        return _prove_compare(self.left, self.op, self.right, _given(facts))

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        out = _given(facts)
        left, right = forms.as_name(self.left), forms.as_name(self.right)
        if self.op == "!=":
            if left is not None and isinstance(self.right, int):
                return out.not_equal(self.left, self.right)
            if right is not None and isinstance(self.left, int):
                return out.not_equal(self.right, self.left)
            if left is not None and right is not None:
                return out.not_equal(self.left, self.right)
            return None
        # The facts are given the sizes, not the text of their names, which `parse` refuses for `k#1` or `if`.
        if left is not None and isinstance(self.right, int):
            if self.op in ("==", ">="):
                out = out.at_least(self.left, self.right)
            if self.op in ("==", "<="):
                out = out.at_most(self.left, self.right)
            return out
        if right is not None and isinstance(self.left, int):
            if self.op in ("==", "<="):
                out = out.at_least(self.right, self.left)
            if self.op in ("==", ">="):
                out = out.at_most(self.right, self.left)
            return out
        if self.op == "==":
            if left is not None and right is not None:
                return out.equal(self.left, self.right)
            if left is not None and not isinstance(self.right, AnyDim) and left not in names(self.right):
                if not isinstance(self.right, PolyForm) or (
                    len(self.right.terms) <= forms.MAX_TERMS and forms.within(self.right)
                ):
                    return out.equal(self.left, self.right)
            if right is not None and not isinstance(self.left, AnyDim) and right not in names(self.left):
                if not isinstance(self.left, PolyForm) or (
                    len(self.left.terms) <= forms.MAX_TERMS and forms.within(self.left)
                ):
                    return out.equal(self.right, self.left)
            if not isinstance(self.left, AnyDim) and not isinstance(self.right, AnyDim):
                diff = _difference(self.left, self.right)
                if isinstance(diff, PolyForm):
                    solved = _solve_unit(diff)
                    if (
                        solved is not None
                        and len(solved[1].terms) <= forms.MAX_TERMS
                        and forms.within(solved[1])
                    ):
                        return out.equal(forms.atom(solved[0]), solved[1])
            return None
        small, large = (self.left, self.right) if self.op == "<=" else (self.right, self.left)
        name = forms.as_name(small)
        if (
            name is not None
            and not isinstance(large, AnyDim)
            and not (isinstance(large, PolyForm) and (len(large.terms) > forms.MAX_TERMS or not forms.within(large)))
            and name not in names(large)
        ):
            return out.at_most(small, large)
        if not isinstance(small, AnyDim) and not isinstance(large, AnyDim):
            diff = _difference(small, large)
            if isinstance(diff, PolyForm):
                solved_upper = _solve_upper(diff)
                if solved_upper is not None:
                    who, bound = solved_upper
                    if isinstance(bound, int) or (
                        len(bound.terms) <= forms.MAX_TERMS and forms.within(bound)
                    ):
                        return out.at_most(forms.atom(who), bound)
        return None

    def _pins(self, out: dict[str, int]) -> None:
        bound = _bound(self)
        if bound is not None and bound[1] == "==":
            out[bound[0]] = bound[2]

    def _substitute(self, sizes: Mapping[str, int | PolyForm]) -> Condition:
        left, right = _sub_dim(self.left, sizes), _sub_dim(self.right, sizes)
        if left is self.left and right is self.right:
            return self
        return _compare(left, self.op, right)

    def _collect(self, found: set[str]) -> None:
        for side in (self.left, self.right):
            if isinstance(side, PolyForm):
                found.update(forms.names(side))

    def text(self, display: Callable[[str], str] | None = None) -> str:
        show = display or _python_name
        return f"{fmt(self.left, show)} {self.op} {fmt(self.right, show)}"


@dataclass(frozen=True, slots=True)
class Divides(Condition):
    """An integer divides a size: `size % divisor == 0`, or `!= 0` when negated.

    Attributes:
        divisor: An integer above 1.
        size: A size, or a formula over the names.
        negated: True for "does not divide".
    """

    divisor: int
    size: Dim | int
    negated: bool = False

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        return (_value(self.size, sizes) % self.divisor == 0) != self.negated

    def under(self, facts: Facts | None = None) -> bool | None:
        verdict = _divides(self.size, self.divisor, _given(facts))
        return verdict if verdict is None else verdict != self.negated

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        out = _given(facts)
        if self.negated:
            return None
        if forms.as_name(self.size) is not None:
            return out.multiple_of(self.size, self.divisor)
        linear = forms.as_linear(self.size)
        if linear is not None and linear[2] == 0:
            who, a, _ = linear
            need = self.divisor // gcd(abs(a), self.divisor)
            return out.multiple_of(forms.atom(who), need) if need > 1 else out
        return None

    def _substitute(self, sizes: Mapping[str, int | PolyForm]) -> Condition:
        size = _sub_dim(self.size, sizes)
        if size is self.size:
            return self
        return _divides_condition(size, self.divisor, self.negated)

    def _collect(self, found: set[str]) -> None:
        if isinstance(self.size, PolyForm):
            found.update(forms.names(self.size))

    def text(self, display: Callable[[str], str] | None = None) -> str:
        shown = fmt(self.size, display or _python_name)
        if not (isinstance(self.size, int) or forms.as_name(self.size) is not None):
            shown = f"({shown})"
        return f"{shown} % {self.divisor} {'!=' if self.negated else '=='} 0"


@dataclass(frozen=True, slots=True)
class AllOf(Condition):
    """Every part holds: the parts joined by "and". With no parts it is `TRUE`.

    Attributes:
        parts: The conditions.
    """

    parts: tuple[Condition, ...]
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.parts,)))

    def __hash__(self) -> int:
        # Made once, from the parts' own: a condition nested thousands deep hashes without recursion.
        return self._hash

    def __eq__(self, other: object) -> bool:
        return _same(self, other) if other.__class__ is self.__class__ else NotImplemented

    def __reduce__(self) -> tuple[Callable[[tuple[Condition, ...]], AllOf], tuple[tuple[Condition, ...]]]:
        # Re-sort parts on unpickle: fresh names may sort differently across processes, and hashes differ.
        return (_rebuild_all_of, (self.parts,))

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        return _holds_iter(self, sizes)

    def under(self, facts: Facts | None = None) -> bool | None:
        return _settled(self, _given(facts))

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        return _as_facts_iter(self, facts)

    def _facts_part(self, facts: Facts) -> Facts:
        return _facts_part_iter(self, facts)

    def _pins(self, out: dict[str, int]) -> None:
        _pins_iter(self, out)

    def _substitute(self, sizes: Mapping[str, int | PolyForm]) -> Condition:
        return _substitute_iter(self, sizes)

    def _collect(self, found: set[str]) -> None:
        _collect_iter(self, found)

    def text(self, display: Callable[[str], str] | None = None) -> str:
        return _text(self, display or _python_name)


@dataclass(frozen=True, slots=True)
class AnyOf(Condition):
    """Some part holds: the parts joined by "or". With no parts it is `FALSE`.

    Attributes:
        parts: The conditions.
    """

    parts: tuple[Condition, ...]
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.parts,)))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return _same(self, other) if other.__class__ is self.__class__ else NotImplemented

    def __reduce__(self) -> tuple[Callable[[tuple[Condition, ...]], AnyOf], tuple[tuple[Condition, ...]]]:
        # Re-sort parts on unpickle: fresh names may sort differently across processes, and hashes differ.
        return (_rebuild_any_of, (self.parts,))

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        return _holds_iter(self, sizes)

    def under(self, facts: Facts | None = None) -> bool | None:
        return _settled(self, _given(facts))

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        return _as_facts_iter(self, facts)

    def _facts_part(self, facts: Facts) -> Facts:
        return _facts_part_iter(self, facts)

    def _pins(self, out: dict[str, int]) -> None:
        _pins_iter(self, out)

    def _substitute(self, sizes: Mapping[str, int | PolyForm]) -> Condition:
        return _substitute_iter(self, sizes)

    def _collect(self, found: set[str]) -> None:
        _collect_iter(self, found)

    def text(self, display: Callable[[str], str] | None = None) -> str:
        return _text(self, display or _python_name)


@metered_cache(maxsize=1 << 12)
def _stated_with_cached(
    part: Condition, facts: Facts, check_unique: bool
) -> tuple[tuple[str, str, Dim], ...]:
    """The facts and those of one part of a condition, keyed by `_CHECK_UNIQUE` mode."""
    del check_unique
    return part._facts_part(facts)._stated


def _stated_with(part: Condition, facts: Facts) -> tuple[tuple[str, str, Dim], ...]:
    """The facts, and those of one part of a condition. Kept: a longer condition is most often a kept one and a part."""
    return _stated_with_cached(part, facts, _CHECK_UNIQUE.get())


def _conjuncts(condition: AllOf | AnyOf) -> Iterator[Condition]:
    """Yield non-`AllOf`, non-singleton-`AnyOf` parts in left-to-right order, without recursion."""
    stack: list[Condition] = [condition]
    while stack:
        item = stack.pop()
        if isinstance(item, AllOf):
            stack.extend(reversed(item.parts))
        elif isinstance(item, AnyOf) and len(item.parts) == 1:
            stack.append(item.parts[0])
        else:
            yield item


def _as_facts_iter(condition: AllOf | AnyOf, facts: Facts | None) -> Facts | None:
    """Convert a condition joined by "and" (or singleton "or" wrappers) into facts, without recursion."""
    out: Facts | None = _given(facts)
    for part in _conjuncts(condition):
        if isinstance(part, AnyOf):
            return None
        out = part.as_facts(out)
        if out is None:
            return None
    return out


def _facts_part_iter(condition: AllOf | AnyOf, facts: Facts) -> Facts:
    """Add every fact-convertible leaf part of a conjunction without recursing into `_stated_with`."""
    # Each leaf is read by itself, and what the facts imply together is then worked out once, not once a part.
    given = set(facts._stated)
    found: list[tuple[str, str, Dim]] = []
    for part in _conjuncts(condition):
        if not isinstance(part, AnyOf):
            found.extend(_stated_with(part, facts))
    new = dict.fromkeys(fact for fact in found if fact not in given)
    if not new:
        return facts
    room = MAX_FACTS - len(facts._stated)
    if room <= 0:
        return facts
    if len(new) > room:
        new = dict.fromkeys(itertools.islice(new, room))
    return _stated((*facts._stated, *new), _points.narrowed(facts._seen, new))


def _pins_iter(condition: AllOf | AnyOf, out: dict[str, int]) -> None:
    """Collect pinned integer values from a conjunction in left-to-right order, without recursion."""
    for part in _conjuncts(condition):
        if not isinstance(part, AnyOf):
            part._pins(out)


def _holds_iter(condition: AllOf | AnyOf, sizes: Mapping[str, int]) -> bool:
    """Whether a condition joined by "and" or "or" holds, with short-circuiting and without recursion."""
    stack: list[tuple[AllOf | AnyOf, int]] = [(condition, 0)]
    returning = False
    has_result = False
    while stack:
        node, idx = stack[-1]
        short = isinstance(node, AnyOf)
        if has_result:
            has_result = False
            if returning is short:
                stack.pop()
                has_result = True
                continue
        parts = node.parts
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            if isinstance(part, (AllOf, AnyOf)):
                stack[-1] = (node, idx)
                stack.append((part, 0))
                break
            if part._holds(sizes) is short:
                returning = short
                has_result = True
                stack.pop()
                break
        else:
            returning = not short
            has_result = True
            stack.pop()
    return returning


def _collect_iter(condition: AllOf | AnyOf, found: set[str]) -> None:
    """Collect the names a condition joined by "and" or "or" mentions, without recursion."""
    stack: list[Condition] = [condition]
    while stack:
        item = stack.pop()
        if isinstance(item, (AllOf, AnyOf)):
            stack.extend(item.parts)
        else:
            item._collect(found)


def _substitute_iter(condition: AllOf | AnyOf, sizes: Mapping[str, int | PolyForm]) -> Condition:
    """Substitute sizes into a condition joined by "and" or "or", without recursion."""
    stack: list[tuple[AllOf | AnyOf, int, list[Condition], bool]] = [(condition, 0, [], False)]
    result: Condition | None = None
    while stack:
        node, idx, built, changed = stack[-1]
        absorbing = TRUE if isinstance(node, AnyOf) else FALSE
        if result is not None:
            new = result
            result = None
            if new == absorbing:
                stack.pop()
                result = absorbing
                continue
            if new is not node.parts[idx - 1]:
                changed = True
            built.append(new)
        parts = node.parts
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            if isinstance(part, (AllOf, AnyOf)):
                stack[-1] = (node, idx, built, changed)
                stack.append((part, 0, [], False))
                break
            new = part._substitute(sizes)
            if new == absorbing:
                stack.pop()
                result = absorbing
                break
            if new is not part:
                changed = True
            built.append(new)
        else:
            stack.pop()
            result = (any_of(*built) if isinstance(node, AnyOf) else all_of(*built)) if changed else node
    assert result is not None
    return result


def _same(a: AllOf | AnyOf, b: object) -> bool:
    """Whether two conditions joined by "and" or "or" are equal, part by part in a loop: they nest thousands deep."""
    stack: list[tuple[object, object]] = [(a, b)]
    while stack:
        x, y = stack.pop()
        if x is y:
            continue
        if x.__class__ is not y.__class__:
            return False
        if isinstance(x, (AllOf, AnyOf)):
            assert isinstance(y, (AllOf, AnyOf))
            if x._hash != y._hash or len(x.parts) != len(y.parts):
                return False
            stack.extend(zip(x.parts, y.parts, strict=True))
        elif x != y:
            return False
    return True


TRUE = AllOf(())
"""The condition that always holds."""

FALSE = AnyOf(())
"""The condition that never holds."""


@dataclass(frozen=True, slots=True)
class Case(Generic[T_co]):
    """One case: a condition on the sizes, and the answer where it holds.

    Attributes:
        when: The condition.
        then: The answer under it: a `Known`, a `Refused` or an `Unknown`.
    """

    when: Condition
    then: Outcome[T_co]


def _condition_nodes(condition: Condition, limit: int) -> int:
    """Count nodes in `condition` iteratively, stopping once `limit` is exceeded."""
    count = 0
    stack: list[Condition] = [condition]
    while stack:
        node = stack.pop()
        count += 1
        if count > limit:
            return count
        if isinstance(node, (AllOf, AnyOf)):
            stack.extend(node.parts)
    return count


@dataclass(frozen=True, slots=True)
class Split:
    """A place in a result whose sizes depend on the names, and its cases.

    Exactly one case holds at every assignment of the names. The answer of
    a case is the sizes at this place, as a shape: none (`a[0]` removes
    its axis), one, or several. Or it is a refusal, when NumPy raises
    under that case whatever the rest of the result is.

    Attributes:
        cases: The cases.
    """

    cases: tuple[Case[Any], ...]

    @property
    def valid(self) -> Condition:
        """Where this place gives sizes and neither a refusal nor an open region."""
        non_known = [case.when for case in self.cases if not isinstance(case.then, Known)]
        if not non_known:
            return TRUE
        answers = [case.when for case in self.cases if isinstance(case.then, Known)]
        one, other = negate(any_of(*non_known)), any_of(*answers)
        n_one = _condition_nodes(one, _VALID_STR_NODES)
        n_other = _condition_nodes(other, _VALID_STR_NODES)
        if n_one <= _VALID_STR_NODES and n_other <= _VALID_STR_NODES:
            return one if len(str(one)) < len(str(other)) else other
        return one if n_one < n_other else other


@dataclass(frozen=True, slots=True)
class Cases:
    """The cases of an `Unknown` shape: its sizes, with a `Split` where they depend on the names.

    The answer at an assignment is the shape `parts` spell once each
    `Split` is replaced by the sizes of its case that holds. When that
    case is a refusal, NumPy raises: the answer is the refusal of the
    first such place.

    Attributes:
        parts: In axis order, a size for each axis that does not depend on
            the names, and a `Split` for each place that does.
    """

    parts: tuple[Dim | Split, ...]

    @property
    def splits(self) -> tuple[Split, ...]:
        """The places that depend on the names, in axis order."""
        return tuple(part for part in self.parts if isinstance(part, Split))

    @property
    def valid(self) -> Condition:
        """Where NumPy gives a result and does not raise: every place valid, joined by "and"."""
        return all_of(*(split.valid for split in self.splits))

    def at(self, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> Outcome[Any]:
        """The answer at one assignment.

        Args:
            sizes: A size for every name, as `shaperules.dims.substitute`
                takes them.

        Returns:
            The answer, with the sizes put in, the refusal, or the open
            `Unknown`.

        Raises:
            ValueError: When not exactly one case of a place holds, which
                happens only where a size of the operands is negative, or
                a size given is negative.
            TypeError: When a size given is not an integer.
        """
        sizes = _integers(sizes)
        if _is_value_cases(self.parts):
            split = self.parts[0]
            assert isinstance(split, Split)
            holding = [case for case in split.cases if case.when._holds(sizes)]
            if len(holding) != 1:
                raise ValueError(f"{len(holding)} cases hold at {dict(sizes)}, not one")
            then = holding[0].then
            return then if isinstance(then, (Refused, Unknown)) else Known(_substitute_value(then.value, sizes))
        shape: list[Dim] = []
        not_known: Refused | Unknown[Any] | None = None
        for part in self.parts:
            if not isinstance(part, Split):
                shape.append(substitute(part, sizes))
                continue
            holding = [case for case in part.cases if case.when._holds(sizes)]
            if len(holding) != 1:
                raise ValueError(f"{len(holding)} cases hold at {dict(sizes)}, not one")
            then = holding[0].then
            if isinstance(then, (Refused, Unknown)):
                not_known = not_known or then
            else:
                shape.extend(substitute(d, sizes) for d in then.value)
        return not_known if not_known is not None else Known(tuple(shape))

    def under(self, facts: Facts) -> Outcome[Any] | Cases:
        """The cases left once the facts are known.

        A case whose condition the facts rule out is dropped, and what the
        facts settle in a condition is taken out of it. A place with one
        case left is that case.

        Args:
            facts: The facts.

        Returns:
            The answer, when the facts leave one case at every place or a
            refusal or open region at one, else the cases left.

        Raises:
            TypeError: When `facts` is not a `Facts`.
        """
        if not isinstance(facts, Facts):
            raise TypeError(f"facts must be a Facts object, not {facts!r}")
        if _is_value_cases(self.parts):
            split = self.parts[0]
            assert isinstance(split, Split)
            values = _values_under(split, facts)
            return values[0].then if len(values) == 1 else Cases((Split(values),))
        parts: list[Dim | Split] = []
        if facts._within:
            # Z3 is asked about every comparison of names with a fact such as `e <= n-s`. Most are open, which a point
            # shows for far less. Other facts seldom leave a question to Z3, and drawing would cost more than it saves.
            asked = {name for part in self.splits for case in part.cases for name in case.when.names()}
            if not facts._complex_names.isdisjoint(asked):
                facts = _points.seeing(facts, asked)
        for part in self.parts:
            if not isinstance(part, Split):
                parts.append(part)
                continue
            left = [Case(when, case.then) for case in part.cases if (when := _reduce(case.when, facts)) != FALSE]
            if not left:
                # The facts allow no assignment here; nothing is decided.
                left = list(part.cases)
            if not left:
                parts.append(part)
                continue
            common = _common(left, facts) if len(left) > 1 else left[0].then
            piece: Outcome[Any] | Split = Split(tuple(left)) if common is None else common
            outcome = _append_part(parts, piece)
            if isinstance(outcome, _Stop):
                break
            if outcome is not None:
                return outcome
        return _finish_parts(parts)

    def expanded(self) -> tuple[Case[Any], ...]:
        """Every case of the whole answer: the places multiplied out.

        A case is a choice of one answer at each place, its condition the
        conditions of those answers joined by "and". The refusal or open
        region of a place is one case, under the condition that the places
        before it are valid. Cases with the same answer are joined by "or".
        Exactly one case holds at every assignment.

        Returns:
            The cases, those with a `Known` answer first. There are as many
            as the product of the number of shapes at each place, and a few
            more.

        Raises:
            ValueError: When multiplying out the places would exceed
                `MAX_EXPANDED` combinations.
        """
        out = self._expand(MAX_EXPANDED, count_other=False)
        if out is None:
            raise ValueError(
                f"expanding cases would produce more than {MAX_EXPANDED} combinations; "
                "inspect .splits or narrow with .under(facts)"
            )
        return out

    def _expanded_bounded(self, limit: int) -> tuple[Case[Any], ...] | None:
        """`expanded`, multiplying out one `Split` at a time and returning None once more than `limit` cases remain."""
        return self._expand(limit, count_other=True)

    def _expand(self, limit: int, *, count_other: bool) -> tuple[Case[Any], ...] | None:
        """Multiply out `self` one `Split` at a time, preserving per-branch `FALSE` pruning before merging."""
        if _is_value_cases(self.parts):
            split = self.parts[0]
            assert isinstance(split, Split)
            known = [case for case in split.cases if isinstance(case.then, Known)]
            other = [case for case in split.cases if not isinstance(case.then, Known)]
            tidied = _tidy([*known, *other])
            return None if count_other and len(tidied) > limit else tuple(tidied)
        unmerged_limit = max(limit, MAX_EXPANDED) if count_other else limit
        partial: list[tuple[Condition, Sizes]] = [(TRUE, ())]
        for part in self.parts:
            if not partial:
                break
            if not isinstance(part, Split):
                if isinstance(part, PolyForm):
                    next_dim: list[tuple[Condition, Sizes]] = []
                    seen_dim: set[Sizes] = set()
                    for when, cur_shape in partial:
                        dim: Dim = part
                        fixed = when.pins()
                        if fixed:
                            try:
                                dim = substitute(dim, fixed)
                            except ValueError:
                                continue
                        shape = (*cur_shape, dim)
                        if (shape not in seen_dim and len(seen_dim) >= limit) or len(next_dim) >= unmerged_limit:
                            return None
                        seen_dim.add(shape)
                        next_dim.append((when, shape))
                    partial = next_dim
                else:
                    partial = [(when, (*shape, part)) for when, shape in partial]
                continue
            known_cases = [case for case in part.cases if isinstance(case.then, Known)]
            if not known_cases:
                partial = []
                break
            next_partial: list[tuple[Condition, Sizes]] = []
            seen_shapes: set[Sizes] = set()
            for cur_when, cur_shape in partial:
                for case in known_cases:
                    when = all_of(cur_when, case.when)
                    if when == FALSE:
                        continue
                    then = case.then
                    assert isinstance(then, Known)
                    shape = (*cur_shape, *then.value)
                    fixed = when.pins()
                    if fixed:
                        try:
                            shape = tuple(substitute(d, fixed) for d in shape)
                        except ValueError:
                            continue
                    if (
                        (shape not in seen_shapes and len(seen_shapes) >= limit)
                        or len(next_partial) >= unmerged_limit
                    ):
                        return None
                    seen_shapes.add(shape)
                    next_partial.append((when, shape))
            partial = next_partial
        known_whens: dict[Sizes, list[Condition]] = {}
        for when, shape in partial:
            known_whens.setdefault(shape, []).append(when)
        out: list[Case[Any]] = [
            Case(conds[0] if len(conds) == 1 else any_of(*conds), Known(shape))
            for shape, conds in known_whens.items()
        ]
        if count_other and len(out) > limit:
            return None
        splits = self.splits
        other_whens: dict[Refused | Unknown[Any], list[Condition]] = {}
        for i, split in enumerate(splits):
            before = [earlier.valid for earlier in splits[:i]]
            for case in split.cases:
                if not isinstance(case.then, Known):
                    when = all_of(*before, case.when)
                    if when == FALSE:
                        continue
                    if count_other and case.then not in other_whens and len(out) + len(other_whens) >= limit:
                        return None
                    other_whens.setdefault(case.then, []).append(when)
        out.extend(
            Case(conds[0] if len(conds) == 1 else any_of(*conds), outcome)
            for outcome, conds in other_whens.items()
        )
        return tuple(out)


class _Stop:
    """Sentinel returned by `_append_part` when a terminal `Refused`/`Unknown` split ends the sequence."""


_STOP = _Stop()


def _has_earlier_outcome(parts: Sequence[Dim | Split], refused_kind: str | None = None) -> bool:
    """Whether an earlier `Split` in `parts` has an `Unknown` or (optionally different-kind) `Refused` case."""
    for earlier in parts:
        if not isinstance(earlier, Split):
            continue
        for case in earlier.cases:
            if isinstance(case.then, Unknown):
                return True
            if isinstance(case.then, Refused) and (
                refused_kind is None or case.then.refusal.kind != refused_kind
            ):
                return True
    return False


def _is_open_sentinel(part: Dim | Split) -> bool:
    """Whether `part` is a single unconditional `Unknown` split `Split((Case(TRUE, Unknown),))`."""
    return (
        isinstance(part, Split)
        and len(part.cases) == 1
        and part.cases[0].when == TRUE
        and isinstance(part.cases[0].then, Unknown)
    )


def _append_part(
    parts: list[Dim | Split],
    piece: Dim | Outcome[Any] | Split,
) -> Outcome[Any] | _Stop | None:
    """Append `piece` to `parts`, preserving sequential `Refused`/`Unknown` precedence."""
    if isinstance(piece, Unknown):
        if _has_earlier_outcome(parts):
            parts.append(Split((Case(TRUE, piece),)))
            return _STOP
        return piece
    if isinstance(piece, Refused):
        if _has_earlier_outcome(parts, piece.refusal.kind):
            parts.append(Split((Case(TRUE, piece),)))
            return _STOP
        return piece
    if isinstance(piece, Split):
        parts.append(piece)
        return None
    if isinstance(piece, Known):
        value = piece.value
        if isinstance(value, tuple) and not hasattr(value, "_fields"):
            parts.extend(value)
        else:
            parts.append(value)
        return None
    parts.append(piece)
    return None


def _finish_parts(parts: Sequence[Dim | Split]) -> Cases | Known[Sizes]:
    """Turn accumulated `parts` into a `Known` shape when no `Split` remains, else `Cases`."""
    if not any(isinstance(part, Split) for part in parts):
        return Known(cast(Sizes, tuple(parts)))
    return Cases(tuple(parts))


def _given(facts: Facts | None) -> Facts:
    """The facts a condition is read under: those given, or none."""
    if facts is None:
        return _NO_FACTS
    if not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    return facts


def _python_name(name: str) -> str:
    """A name as a condition prints it: as it is where Python reads it as one, else between backticks.

    Besides the keywords, Python reads `__debug__` as a constant, whatever
    value is given for it: `__debug__ == 1` would be True at every size.
    It is the one such name among Python's builtins; the others, `True`,
    `False` and `None`, are keywords.
    """
    return name if _readable(name) and name.split(".", 1)[0] != "__debug__" else f"`{name}`"


def _text(condition: AllOf | AnyOf, display: Callable[[str], str]) -> str:
    """The text of parts joined by "and" or "or", each part of the other kind of more than one part in parentheses.

    Built in a loop over a stack, not by recursion: conditions joined by
    `&` and `|` in turn nest as deep as they were joined.
    """
    out: list[str] = []
    stack: list[Condition | str] = [condition]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, (AllOf, AnyOf)):
            if not item.parts:
                out.append("True" if isinstance(item, AllOf) else "False")
                continue
            joiner, other = (" and ", AnyOf) if isinstance(item, AllOf) else (" or ", AllOf)
            pieces: list[Condition | str] = []
            for i, part in enumerate(item.parts):
                if i:
                    pieces.append(joiner)
                if isinstance(part, other) and len(part.parts) > 1:
                    pieces.extend(("(", part, ")"))
                else:
                    pieces.append(part)
            stack.extend(reversed(pieces))
        else:
            out.append(item.text(display))
    return "".join(out)


def _value(value: Dim | int, sizes: Mapping[str, int]) -> int:
    if isinstance(value, AnyDim):
        raise ValueError("ANY has no value")
    return _witness.value(value, sizes)


def _sub_dim(value: Dim | int, sizes: Mapping[str, int | PolyForm]) -> Dim | int:
    """Replace names by integers in one side of a condition, a negative result allowed."""
    if isinstance(value, (int, AnyDim)):
        return value
    out = forms.substitute(value, sizes)
    if out is value:
        return value
    const = forms.as_constant(out)
    return out if const is None else const


def _against(bounds: tuple[int | None, int | None], op: str, c: int) -> bool | None:
    """Whether a value within the bounds is `op c` for every value (True), for none (False), or neither."""
    low, high = bounds
    if op in ("==", "!="):
        if low is not None and low == high:
            same: bool | None = low == c
        elif (low is not None and c < low) or (high is not None and c > high):
            same = False
        else:
            same = None
        return same if same is None or op == "==" else not same
    if op == "<=":
        low, high, c = -high if high is not None else None, -low if low is not None else None, -c
    # value >= c
    if low is not None and low >= c:
        return True
    if high is not None and high < c:
        return False
    return None


def _divides(size: Dim | int, divisor: int, facts: Facts) -> bool | None:
    """Whether `divisor` divides `size` at every assignment (True), at none (False), or neither."""
    ways = [way for (way,) in facts._ways(size)]
    for way in ways:
        if isinstance(way, int):
            return way % divisor == 0
        if isinstance(way, AnyDim):
            continue
        step = facts._step(way) if facts._divisors else _plain_step(way)
        const = forms.constant(way)
        if step % divisor == 0:
            return const % divisor == 0
        shared = gcd(step, divisor)
        if shared > 1 and const % shared != 0:
            return False
        if way._depth == 0 and any(len(m) > 1 for m, _ in way.terms):
            verdict = forms.poly_divides_residues(way, divisor, facts._divisors or None)
            if verdict is not None:
                return verdict
    size = ways[0]
    low, high = facts.bounds(size)
    if low is not None and high is not None:
        if low == high:
            return low % divisor == 0
        # No multiple of `divisor` lies in `[low, high]` when the smallest one >= `low` exceeds `high`.
        if low + (-low) % divisor > high:
            return False
    if _smt.needs_smt(size, facts):
        return _points.prove_divides(facts, size, divisor)
    return None


_SMALL = 32
"""A part of a condition is put to Z3 by itself up to this many comparisons; the whole condition always is."""


_LAYOUT_RLIMIT = 2_000
"""Z3's resource limit for the whole condition of a case of a layout, a long "and" of products.

What rules one out is nearly always found within it, and 50 times as much work is spent in vain on the others.
"""


def _is_small(condition: Condition, most: int = _SMALL) -> bool:
    """Whether `condition` joins at most `most` comparisons, counted no further than that."""
    stack, found = [condition], 0
    while stack:
        item = stack.pop()
        if isinstance(item, (AllOf, AnyOf)):
            stack.extend(item.parts)
        else:
            found += 1
        if found + len(stack) > most:
            return False
    return True


def _settled(condition: Condition, facts: Facts, inner: bool = False) -> bool | None:
    """`Condition.under`, for one joined by "and" or "or": from its parts, then for the whole of it."""
    if not isinstance(condition, (AllOf, AnyOf)):
        return condition.under(facts)
    # One verdict of a part settles the whole: False for "and", True for "or".
    stack: list[tuple[AllOf | AnyOf, bool, int, bool]] = [(condition, inner, 0, False)]
    has_result = False
    result: bool | None = None
    while stack:
        node, node_inner, idx, saw_none = stack[-1]
        settles = isinstance(node, AnyOf)
        if has_result:
            has_result = False
            if result is settles:
                stack.pop()
                has_result = True
                continue
            if result is None:
                saw_none = True
        parts = node.parts
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            if isinstance(part, (AllOf, AnyOf)):
                stack[-1] = (node, node_inner, idx, saw_none)
                stack.append((part, True, 0, False))
                break
            verdict = part.under(facts)
            if verdict is settles:
                result = settles
                has_result = True
                stack.pop()
                break
            if verdict is None:
                saw_none = True
        else:
            stack.pop()
            if not saw_none:
                result = not settles
            elif len(parts) < 2:
                result = None
            elif facts._high and _range_empty(
                tuple(negate(part) for part in parts) if settles else parts, facts
            ):
                result = settles
            # Asked at every level of a deep condition, the whole subtree each time, the work would be quadratic.
            elif (not node_inner or _is_small(node)) and _cond_needs_smt(node, facts):
                result = _points.prove_condition(facts, node)
            else:
                result = None
            has_result = True
    return result


def _cond_needs_smt(condition: Condition, facts: Facts) -> bool:
    stack: list[Condition] = [condition]
    joined = bool(facts._stated) or isinstance(condition, (AllOf, AnyOf))
    seen_vars: set[str] = set()
    shared = False
    while stack:
        item = stack.pop()
        if isinstance(item, (AllOf, AnyOf)):
            stack.extend(item.parts)
        elif isinstance(item, Divides):
            if _smt.needs_smt(item.size, facts):
                return True
            if isinstance(item.size, PolyForm):
                for n in forms.names(item.size):
                    if n in seen_vars:
                        shared = True
                    seen_vars.add(n)
        elif isinstance(item, Compare):
            if _smt.needs_smt(item.left, facts) or _smt.needs_smt(item.right, facts):
                return True
            part_vars: set[str] = set()
            for side in (item.left, item.right):
                if isinstance(side, PolyForm):
                    part_vars.update(forms.names(side))
            if seen_vars & part_vars:
                shared = True
            seen_vars.update(part_vars)
        if shared and joined:
            return True
    return False


def _plain_step(size: PolyForm) -> int:
    """The gcd of the coefficients of `size`'s non-constant terms."""
    step = 0
    for m, c in size.terms:
        if m:
            step = gcd(step, c)
    return step


# Building conditions. Each builder returns a simplified condition: what is
# decided for every assignment is TRUE or FALSE, and a comparison of one
# name with an integer is spelled `n op c`.


def compare(left: DimLike | int, op: str, right: DimLike | int) -> Condition:
    """The comparison `left op right`, simplified.

    `2*n + 1 >= 3` is `n >= 1`, `n <= 0` is `n == 0`, `n + 1 == 0` is
    `FALSE`: a name is never negative.

    Args:
        left: A size or a formula.
        op: One of `"=="`, `"!="`, `"<="`, `">="`.
        right: A size or a formula.

    Returns:
        The condition.

    Raises:
        ValueError: When either side is `ANY`, or `op` is not a comparison.
    """
    if op not in _OPS:
        raise ValueError(f"not a comparison: {op!r}")
    left, right = dim_or_int(left), dim_or_int(right)
    if isinstance(left, AnyDim) or isinstance(right, AnyDim):
        raise ValueError("a condition cannot mention ANY")
    return _compare(left, op, right)


_FLIP_OP = {"==": "==", "!=": "!=", "<=": ">=", ">=": "<="}


def _side_key(side: Dim | int) -> tuple[object, ...]:
    """A total ordering key for the sides of a `Compare`, ignoring a polynomial's constant term.

    `PolyForm` values sort before `int`, keeping `name op int` in that order.
    Ignoring the constant keeps the order unchanged when `negate` shifts the
    right-hand constant by 1.
    """
    if isinstance(side, int):
        return (1, side)
    assert isinstance(side, PolyForm)
    terms = side.terms[:-1] if side.terms and not side.terms[-1][0] else side.terms
    if not terms:
        return (1, forms.constant(side))
    return (0, tuple((forms._mono_key(m), c) for m, c in terms))


def _compare(left: Dim | int, op: str, right: Dim | int) -> Condition:
    """`compare` of two sides already read, neither `ANY`: a side may hold more than `forms.MAX_TERMS` terms.

    The negation of `n <= x0 + ... + x63` is `n >= x0 + ... + x63 + 1`,
    whose right side `compare` would read as `ANY`, as `dim` reads any
    size of 65 terms. A condition holds it whole.
    """
    if isinstance(right, int):
        name = forms.as_name(left)
        if name is not None:
            return _on_one_name(name, 1, -right, op)
    elif left != right and (ln := forms.as_name(left)) is not None and (rn := forms.as_name(right)) is not None:
        # Two names: nothing about either decides it. The cases of a broadcast hold many.
        if ln > rn:
            return Compare(right, _FLIP_OP[op], left)
        return Compare(left, op, right)
    difference = _difference(left, right)
    if isinstance(difference, int):
        return TRUE if Compare(difference, op, 0)._holds({}) else FALSE
    linear = forms.as_linear(difference)
    if linear is not None:
        return _on_one_name(*linear, op)
    if op in ("<=", ">="):
        # `n*m <= 0` is `n*m == 0`, since `n*m` is never below 0.
        low = forms.lower_bound(difference if op == "<=" else forms.neg(difference))
        if low == 0:
            op = "=="
    if _side_key(left) > _side_key(right):
        left, right, op = right, left, _FLIP_OP[op]
    if isinstance(left, PolyForm) and (c := forms.constant(left)):
        left = _plus(left, -c)
        right = _plus(right, -c)
    out = Compare(left, op, right)
    # Only a claim that would go to Z3 is worth the points.
    known = (
        _points.seeing(_NO_FACTS, out.names()) if _smt.needs_smt(difference, None, check_frobenius=True) else _NO_FACTS
    )
    verdict = out.under(known)
    return out if verdict is None else TRUE if verdict else FALSE


def divides(size: DimLike | int, divisor: _AxisInt) -> Condition:
    """The condition that `divisor` divides `size`, simplified.

    Args:
        size: A size or a formula.
        divisor: A positive integer.

    Returns:
        The condition.

    Raises:
        ValueError: When the divisor is not positive, or the size is `ANY`.
        TypeError: When the divisor is not an integer, or the size not a size.
    """
    divisor = integer(divisor, "the divisor")
    if divisor <= 0:
        raise ValueError(f"the divisor must be positive: {divisor}")
    size = dim_or_int(size)
    if isinstance(size, AnyDim):
        raise ValueError("a condition cannot mention ANY")
    return _divides_condition(size, divisor)


def _divides_condition(size: Dim | int, divisor: int, negated: bool = False) -> Condition:
    verdict = _divides(size, divisor, _NO_FACTS)
    if verdict is not None:
        return TRUE if verdict != negated else FALSE
    return Divides(divisor, size, negated)


def negate(condition: Condition) -> Condition:
    """The opposite of a condition: "or" and "and" swapped, each comparison turned.

    Args:
        condition: The condition.

    Returns:
        A condition that holds exactly where this one does not.
    """
    return _negated(condition)


_NEGATED_CACHE_SIZE = 1 << 14
_negated_cache: dict[Condition, Condition] = {}
_negated_lock = threading.Lock()


def _reset_negated_lock() -> None:
    # The parent may have forked while another thread held this lock.
    global _negated_lock
    _negated_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_negated_lock)


def _load_negated(condition: Condition) -> Condition | None:
    with _negated_lock:
        return _negated_cache.get(condition)


def _store_negated(condition: Condition, opposite: Condition) -> None:
    with _negated_lock:
        if len(_negated_cache) >= _NEGATED_CACHE_SIZE and condition not in _negated_cache:
            _negated_cache.pop(next(iter(_negated_cache)), None)
        _negated_cache[condition] = opposite


def _negated_leaf(condition: Compare | Divides) -> Condition:
    if isinstance(condition, Compare):
        left, right = condition.left, condition.right
        if condition.op == "==":
            return _compare(left, "!=", right)
        if condition.op == "!=":
            return _compare(left, "==", right)
        if condition.op == "<=":
            return _compare(left, ">=", _plus(right, 1))
        return _compare(left, "<=", _plus(right, -1))
    return replace(condition, negated=not condition.negated)


def _negated(condition: Condition) -> Condition:
    # Kept: `any_of` turns every part it is given, and the parts of the
    # cases of one call recur across their conditions.
    if not isinstance(condition, (Compare, Divides, AllOf, AnyOf)):
        raise TypeError(f"not a condition: {condition!r}")
    cached = _load_negated(condition)
    if cached is not None:
        return cached
    if not isinstance(condition, (AllOf, AnyOf)):
        out = _negated_leaf(condition)
        _store_negated(condition, out)
        return out
    stack: list[tuple[AllOf | AnyOf, int, list[Condition]]] = [(condition, 0, [])]
    result: Condition | None = None
    while stack:
        node, idx, built = stack[-1]
        if result is not None:
            built.append(result)
            result = None
        parts = node.parts
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            if not isinstance(part, (Compare, Divides, AllOf, AnyOf)):
                raise TypeError(f"not a condition: {part!r}")
            known = _load_negated(part)
            if known is not None:
                built.append(known)
                continue
            if isinstance(part, (AllOf, AnyOf)):
                stack[-1] = (node, idx, built)
                stack.append((part, 0, []))
                break
            neg_leaf = _negated_leaf(part)
            _store_negated(part, neg_leaf)
            built.append(neg_leaf)
        else:
            stack.pop()
            if isinstance(node, AllOf):
                # Each part is the opposite of its negation: `any_of` is told, so that it does not negate the negation
                # again, which for parts joined by "and" and "or" in turn goes as deep as they nest.
                opposites = dict(zip(built, node.parts, strict=True))
                result = _any_of(tuple(opposites), opposites)
            else:
                result = all_of(*built)
            _store_negated(node, result)
    assert result is not None
    return result


def _cond_side_key(side: Dim | int) -> tuple[object, ...]:
    """Total ordering key for a side of a `Compare` or `Divides`, including every term."""
    if isinstance(side, PolyForm):
        return (0, forms._poly_key(side))
    if isinstance(side, int):
        return (1, side)
    return (2,)


def _cmp_values(a: Any, b: Any) -> int:
    if a == b:
        return 0
    return -1 if a < b else 1


def _cmp_condition(a: Condition, b: Condition) -> int:
    """Deterministic total ordering on conditions, without recursion."""
    stack: list[tuple[Condition, Condition] | int] = [(a, b)]
    while stack:
        item = stack.pop()
        if isinstance(item, int):
            return item
        x, y = item
        if x is y:
            continue
        tx, ty = _COND_TAG[x.__class__], _COND_TAG[y.__class__]
        if tx != ty:
            return -1 if tx < ty else 1
        if isinstance(x, Compare):
            assert isinstance(y, Compare)
            res = _cmp_values(_cond_side_key(x.left), _cond_side_key(y.left))
            if res:
                return res
            ox, oy = _OP_ORDER[x.op], _OP_ORDER[y.op]
            if ox != oy:
                return -1 if ox < oy else 1
            res = _cmp_values(_cond_side_key(x.right), _cond_side_key(y.right))
            if res:
                return res
        elif isinstance(x, Divides):
            assert isinstance(y, Divides)
            res = _cmp_values(_cond_side_key(x.size), _cond_side_key(y.size))
            if res:
                return res
            if x.divisor != y.divisor:
                return -1 if x.divisor < y.divisor else 1
            if x.negated != y.negated:
                return -1 if not x.negated else 1
        else:
            assert isinstance(x, (AllOf, AnyOf)) and isinstance(y, (AllOf, AnyOf))
            xp, yp = x.parts, y.parts
            nx, ny = len(xp), len(yp)
            if nx != ny:
                stack.append(-1 if nx < ny else 1)
            for i in range(min(nx, ny) - 1, -1, -1):
                stack.append((xp[i], yp[i]))
    return 0


_COND_TAG: dict[type[Condition], int] = {Compare: 0, Divides: 1, AllOf: 2, AnyOf: 3}
_CONDITION_KEY = cmp_to_key(_cmp_condition)

_KEYED = 3
"""How deep a condition may nest to be sorted by `_key`, which compares by recursion."""


@lru_cache(maxsize=1 << 14)
def _key(condition: Condition, deep: int = _KEYED) -> tuple[object, ...] | None:
    """A tuple that sorts as `_cmp_condition` does, None for a condition that nests deeper than `deep`."""
    if isinstance(condition, Compare):
        return 0, _cond_side_key(condition.left), _OP_ORDER[condition.op], _cond_side_key(condition.right)
    if isinstance(condition, Divides):
        return 1, _cond_side_key(condition.size), condition.divisor, condition.negated
    assert isinstance(condition, (AllOf, AnyOf))
    keys = [_key(part, deep - 1) for part in condition.parts] if deep else [None]
    return None if None in keys else (_COND_TAG[condition.__class__], tuple(keys))


def _in_order(parts: Iterable[Condition]) -> tuple[Condition, ...]:
    """The conditions sorted by `_cmp_condition`."""
    parts = tuple(parts)
    if len(parts) < 2:
        return parts
    keys = [_key(part) for part in parts]
    if None in keys:
        return tuple(sorted(parts, key=_CONDITION_KEY))
    return tuple(parts[at] for at in sorted(range(len(parts)), key=cast("list[tuple[Any, ...]]", keys).__getitem__))


def _placed(parts: Sequence[Condition], added: Iterable[Condition]) -> tuple[Condition, ...] | None:
    """Sorted conditions with some more, each once, in their places. None where one nests too deep for `_key`."""
    out = list(parts)
    for one in added:
        low, high, key = 0, len(out), cast("tuple[Any, ...] | None", _key(one))
        while low < high:
            middle = (low + high) // 2
            other = cast("tuple[Any, ...] | None", _key(out[middle]))
            if key is None or other is None:
                return None
            if other < key:
                low = middle + 1
            else:
                high = middle
        if low == len(out) or out[low] != one:
            out.insert(low, one)
    return tuple(out)


def _rebuild_all_of(parts: tuple[Condition, ...]) -> AllOf:
    return AllOf(_in_order(parts))


def _rebuild_any_of(parts: tuple[Condition, ...]) -> AnyOf:
    return AnyOf(_in_order(parts))


def all_of(*conditions: Condition) -> Condition:
    """The conditions joined by "and", simplified.

    Comparisons of one name with integers are merged into the fewest that
    say the same: `n != 0 and n != 1` is `n >= 2`.

    Args:
        *conditions: The conditions.

    Returns:
        The condition: `TRUE` for none.

    Raises:
        TypeError: When a value given is not a `Condition`.
    """
    # A dict keeps the first of equal parts, in order, and finds one in constant time.
    flat: dict[Condition, None] = {}
    for condition in conditions:
        if not isinstance(condition, Condition):
            raise TypeError(f"not a condition: {condition!r}")
        for part in condition.parts if isinstance(condition, AllOf) else (condition,):
            if part == FALSE:
                return FALSE
            flat[part] = None
    # A name's comparisons are merged, and spelled where the first of them stood.
    out: list[Condition | str] = []
    ranges: dict[str, _Range] = {}
    for part in flat:
        bound = _bound(part)
        if bound is None:
            out.append(part)
            continue
        name, op, value = bound
        if name not in ranges:
            ranges[name] = _Range()
            out.append(name)
        if not ranges[name].add(op, value):
            return FALSE
    merged: list[Condition] = []
    for item in out:
        if isinstance(item, str):
            merged.extend(part for part in ranges[item].spelled(item) if part != TRUE)
        else:
            merged.append(item)
    if not merged:
        return TRUE
    if len(merged) == 1:
        return merged[0]
    return AllOf(_in_order(merged))


def any_of(*conditions: Condition) -> Condition:
    """The conditions joined by "or", simplified.

    Args:
        *conditions: The conditions.

    Returns:
        The condition: `FALSE` for none, `TRUE` when a condition and its
        opposite are both among them.

    Raises:
        TypeError: When a value given is not a `Condition`.
    """
    return _any_of(conditions, {})


def _any_of(conditions: Sequence[Condition], opposites: Mapping[Condition, Condition]) -> Condition:
    """`any_of`, told the opposite of some of the conditions, which it then need not make."""
    flat: dict[Condition, None] = {}
    for condition in conditions:
        if not isinstance(condition, Condition):
            raise TypeError(f"not a condition: {condition!r}")
        for part in condition.parts if isinstance(condition, AnyOf) else (condition,):
            if part == TRUE:
                return TRUE
            flat[part] = None
    if any(
        _in_disjunction(negate(part) if (known := opposites.get(part)) is None else known, flat)
        for part in flat
    ):
        return TRUE
    parts = tuple(flat)
    if not parts:
        return FALSE
    if len(parts) == 1:
        return parts[0]
    return AnyOf(_in_order(parts))


def _in_disjunction(condition: Condition, flat: Mapping[Condition, None]) -> bool:
    """Whether `condition` is in `flat`, directly or via all branches of a flattened `AnyOf`."""
    if condition in flat:
        return True
    return isinstance(condition, AnyOf) and bool(condition.parts) and all(part in flat for part in condition.parts)


def _plus(value: Dim | int, c: int) -> Dim | int:
    return value + c if isinstance(value, int) else _difference(value, -c)


def _on_one_name(name: str, a: int, c: int, op: str) -> Condition:
    """`a*name + c op 0` as a comparison of the name with an integer."""
    n = forms.atom(name)
    if op in ("==", "!="):
        if c % a == 0 and -c // a >= 0:
            return Compare(n, op, -c // a)
        return FALSE if op == "==" else TRUE
    if op == "<=":
        a, c = -a, -c
    # a*n + c >= 0
    if a > 0:
        least = -(c // a)
        return TRUE if least <= 0 else Compare(n, ">=", least)
    most = c // -a
    if most < 0:
        return FALSE
    return Compare(n, "==", 0) if most == 0 else Compare(n, "<=", most)


def _bound(condition: Condition) -> tuple[str, str, int] | None:
    """`(name, op, value)` for a comparison of one name with an integer."""
    if isinstance(condition, Compare) and isinstance(condition.right, int):
        name = forms.as_name(condition.left)
        if name is not None:
            return name, condition.op, condition.right
    return None


class _Range:
    """The values one name may take: an interval of integers less some of them."""

    def __init__(self) -> None:
        self.low = 0
        self.high: int | None = None
        self.out: set[int] = set()

    def add(self, op: str, value: int) -> bool:
        if op in ("==", ">="):
            self.low = max(self.low, value)
        if op in ("==", "<="):
            self.high = value if self.high is None else min(self.high, value)
        if op == "!=":
            self.out.add(value)
        while self.low in self.out:
            self.low += 1
        while self.high is not None and self.high in self.out:
            self.high -= 1
        return self.high is None or self.low <= self.high

    def spelled(self, name: str) -> list[Condition]:
        n = forms.atom(name)
        if self.high is not None and self.low == self.high:
            return [Compare(n, "==", self.low)]
        out: list[Condition] = []
        if self.low > 0:
            out.append(Compare(n, ">=", self.low))
        if self.high is not None:
            out.append(Compare(n, "==", 0) if self.high == 0 else Compare(n, "<=", self.high))
        out.extend(
            Compare(n, "!=", v) for v in sorted(self.out) if self.low < v and (self.high is None or v < self.high)
        )
        return out or [TRUE]


def _regions(condition: Condition, facts: Facts, limit: int = 16) -> Iterator[Facts | None]:
    """The regions a condition splits `facts` into, one by one, and None once facts cannot express it."""
    waiting = [condition]
    while waiting:
        part = waiting.pop()
        try:
            region = part.as_facts(facts)
        except Contradiction:
            continue
        except ValueError:
            region = None
        if region is None and isinstance(part, AnyOf):
            waiting.extend(reversed(part.parts))
            continue
        limit -= 1
        yield None if limit < 0 else region
        if region is None or limit < 0:
            return


def _common(cases: Sequence[Case[Sizes]], facts: Facts) -> Known[Sizes] | None:
    """One answer for all the cases left, when each case's own facts make its answer equal to it.

    `a[3:]` on an axis of size `m + 2` is `m - 1` where `m >= 1` and 0
    where `m == 0`. With the fact `m <= 1`, neither case is ruled out, and
    each gives 0 where it holds.
    """
    if not all(isinstance(case.then, Known) for case in cases):
        return None
    if _shown_apart(cases, facts):
        return None
    # Most places have no such answer, and each region costs a `Facts`: the regions are made one by one, and the first
    # that leaves no answer right in all of them ends it.
    left = list(dict.fromkeys(cast("Known[Sizes]", case.then).value for case in cases))
    met: set[Sizes] = set()
    for case in cases:
        shape = cast("Known[Sizes]", case.then).value
        for region in _regions(case.when, facts):
            if region is None:
                return None
            met.add(shape)
            left = [
                candidate
                for candidate in left
                if len(shape) == len(candidate)
                and all(equal(a, b, region) for a, b in zip(candidate, shape, strict=True))
            ]
            if not left:
                return None
    return next((Known(candidate) for candidate in left if candidate in met), None)


def _shown_apart(cases: Sequence[Case[Sizes]], facts: Facts) -> bool:
    """Whether points of the facts show that no answer of the cases is right in all of them.

    Each region costs `_common` a `Facts` of its own, with the bounds and the search that come with one, and most
    places have two answers that differ: a point where a case holds and another's answer is not its own says so.
    """
    seen = facts._seen or _points.seeing(facts, frozenset().union(*(case.when.names() for case in cases)))._seen
    if seen is None:
        return False
    points, among = seen
    try:
        held = [(points.where(case.when) & among, cast("Known[Sizes]", case.then).value) for case in cases]
        return all(
            any(
                here
                and (
                    len(shape) != len(candidate)
                    or any(points.compared(a, "==", b) & here != here for a, b in zip(candidate, shape, strict=True))
                )
                for here, shape in held
            )
            for _, candidate in held
        )
    except KeyError:
        # A name without a size there, or `ANY`.
        return False


def _reduce(
    condition: Condition,
    facts: Facts,
    inner: bool = False,
    rlimit: int | None = None,
    kept: dict[Condition, Condition | None] | None = None,
) -> Condition:
    """The condition with what the facts settle taken out, asking Z3 about joined parts within `rlimit`, if given.

    `kept` holds what became of each part under the same facts and `rlimit`, None where it stays as it is, for a
    caller that reduces many conditions with the same parts.
    """
    # From the parts up, so that each comparison is asked once: "and" is
    # decided where its parts are, as `AllOf.under` decides it, and "or" too.
    # A condition the facts leave as it was is kept, not built again.
    if not isinstance(condition, (AllOf, AnyOf)):
        verdict = condition.under(facts)
        return (TRUE if verdict else FALSE) if verdict is not None else condition
    stack: list[tuple[AllOf | AnyOf, bool, int, list[Condition], bool]] = [(condition, inner, 0, [], True)]
    result: Condition | None = None
    kept = {} if kept is None else kept
    while stack:
        node, node_inner, idx, built, same = stack[-1]
        absorbing = TRUE if isinstance(node, AnyOf) else FALSE
        if result is not None:
            kept[node.parts[idx - 1]] = None if result is node.parts[idx - 1] else result
            new = result
            result = None
            if new == absorbing:
                stack.pop()
                result = absorbing
                continue
            if new is not node.parts[idx - 1]:
                same = False
            built.append(new)
        parts = node.parts
        while idx < len(parts):
            part = parts[idx]
            idx += 1
            if part in kept:
                known = kept[part]
                new = part if known is None else known
            elif isinstance(part, (AllOf, AnyOf)):
                stack[-1] = (node, node_inner, idx, built, same)
                stack.append((part, True, 0, [], True))
                break
            else:
                verdict = part.under(facts)
                new = (TRUE if verdict else FALSE) if verdict is not None else part
                kept[part] = None if verdict is None else new
            if new == absorbing:
                stack.pop()
                result = absorbing
                break
            if new is not part:
                same = False
            built.append(new)
        else:
            stack.pop()
            reduced: Condition = node if same else (all_of(*built) if isinstance(node, AllOf) else any_of(*built))
            if facts._high:
                if isinstance(reduced, AllOf) and len(reduced.parts) > 1 and _range_empty(reduced.parts, facts):
                    result = FALSE
                    continue
                if (
                    isinstance(reduced, AnyOf)
                    and len(reduced.parts) > 1
                    and _range_empty(tuple(negate(p) for p in reduced.parts), facts)
                ):
                    result = TRUE
                    continue
            if (
                isinstance(reduced, (AllOf, AnyOf))
                and len(reduced.parts) > 1
                and (not node_inner or _is_small(reduced))
                and _cond_needs_smt(reduced, facts)
            ):
                verdict = _points.prove_condition(facts, reduced, rlimit or _smt.DEFAULT_RLIMIT)
                if verdict is not None:
                    result = TRUE if verdict else FALSE
                    continue
            result = reduced
    assert result is not None
    return result


def _range_empty(parts: Sequence[Condition], facts: Facts) -> bool:
    """Whether single-name comparisons among `parts` exhaust some bounded name's allowed values under `facts`."""
    grouped: dict[str, list[tuple[str, int]]] = {}
    for part in parts:
        bound = _bound(part)
        if bound is not None and bound[0] in facts._high:
            grouped.setdefault(bound[0], []).append((bound[1], bound[2]))
    for name, checks in grouped.items():
        span = _Range()
        span.low = facts._low.get(name, 0)
        span.high = facts._high[name]
        if facts._excluded and name in facts._excluded:
            span.out.update(facts._excluded[name])
        d = facts._divisors.get(name, 1) if facts._divisors else 1
        for op, value in checks:
            if not span.add(op, value):
                return True
        if d > 1:
            assert span.high is not None
            if span.low % d != 0:
                span.low += d - (span.low % d)
            while span.low <= span.high and span.low in span.out:
                span.low += d
            if span.low > span.high:
                return True
    return False


def _is_value_cases(parts: tuple[Dim | Split, ...]) -> bool:
    """Whether `Cases.parts` holds a single `Split` of non-shape answers (`Layout`, `Reshaped`, `bool`)."""
    return (
        len(parts) == 1
        and isinstance(parts[0], Split)
        and any(isinstance(c.then, Known) and not isinstance(c.then.value, tuple) for c in parts[0].cases)
    )


def _values_under(split: Split, facts: Facts) -> tuple[Case[Any], ...]:
    """The cases of non-shape answers left once the facts are known: `Cases.under` of such a place."""
    left = [
        Case(when, case.then)
        for case in split.cases
        if (when := _reduce(case.when, facts, rlimit=_LAYOUT_RLIMIT)) != FALSE
    ]
    return tuple(_tidy(left or split.cases))


def _substitute_value(value: Any, sizes: Mapping[str, int]) -> Any:
    """Substitute integer sizes into a case answer (`Sizes`, `bool`, `Layout`, `Reshaped`)."""
    if isinstance(value, tuple):
        return tuple(substitute(d, sizes) for d in value)
    if hasattr(value, "_substitute"):
        return value._substitute(sizes)
    return value


def _tidy(cases: Iterable[Case[_T]]) -> list[Case[_T]]:
    """Cases in their simplest spelling.

    A name the condition fixes is put into the answer (`n == 3` makes `n`
    the size 3), cases that never hold are dropped, and cases with the
    same answer are joined by "or".
    """
    # The conditions of each answer, in the order the answers first come;
    # each answer's are joined once, at the end, so the join is linear.
    whens: dict[Outcome[_T], list[Condition]] = {}
    for case in cases:
        if case.when == FALSE:
            continue
        then = case.then
        fixed = case.when.pins()
        if fixed and isinstance(then, Known):
            try:
                then = Known(_substitute_value(then.value, fixed))
            except ValueError:
                # A size below 0: the case holds only where the operands are not sizes.
                continue
        whens.setdefault(then, []).append(case.when)
    return [
        Case(conditions[0] if len(conditions) == 1 else any_of(*conditions), then)
        for then, conditions in whens.items()
    ]

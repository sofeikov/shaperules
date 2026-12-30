"""Canonical forms for symbolic sizes: polynomials over atoms, and their arithmetic.

A size that is not a plain integer is a `PolyForm`: a polynomial with
integer coefficients over atoms. An atom is a name (`n`) or a floored
division of a polynomial by an integer above 1 (a `Floor`, written
`(n+1)//2`). So `2*n + m - 1`, `h*w + 2*h + 2*w + 4`, `(n+1)//2 + 3` and
`m*(n//2)` are all one kind of value.

Every function here returns a form in its one spelling: like terms
collected, terms sorted, no zero coefficient, divisions reduced. For `+`,
`-` and `*` over names that spelling is complete. Two polynomials take the
same value for every assignment of their names exactly when they are the
same polynomial, so equal sizes compare equal with `==`: `(n + k)*m` and
`m*n + k*m` are one form. A floored division is an atom, and the algebra
sees into it only as far as `floor_div` reduces it. `n//2 + (n+1)//2` is
`n` for every `n` and is not spelled `n`. That costs proofs, never
correctness.

Every atom is a non-negative integer for every assignment of non-negative
names, and 0 when every name is 0. A name is a size, and a division's
dividend is kept with positive coefficients and a constant below the
divisor. The bounds below rest on that.

This module is the low-level layer. It has no notion of an unknown size and
does no coercion; `shaperules.dims` builds the friendlier `Dim` on top of it.
"""
from __future__ import annotations

import ast
import itertools
import os
import re
import secrets
import weakref
from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from functools import lru_cache
from math import gcd, inf, isqrt, lcm
from typing import Any, NoReturn, TypeAlias

MAX_TERMS = 64
"""The most terms a size keeps. `shaperules.dims` reads a larger one as `ANY`."""

MAX_DEPTH = 64
"""The most floored divisions a size nests one inside another. `shaperules.dims` reads a deeper one as `ANY`."""

MAX_ATOMS = MAX_TERMS * MAX_TERMS
"""The most atoms a size with a division holds written out, those inside its divisions too.

A division can hold another twice, as `(3*n + 3*(n//2))//2`, which is
`n + n//2 + (n + n//2)//2`, holds `n//2`, and so the text of nested
divisions can double with each: `shaperules.dims` reads a size of more
atoms as `ANY`.
"""


_FLOOR_CACHE: weakref.WeakValueDictionary[tuple[PolyForm, int], Floor] = weakref.WeakValueDictionary()
_POLY_CACHE: weakref.WeakValueDictionary[tuple[tuple[Monomial, int], ...], PolyForm] = weakref.WeakValueDictionary()


class Floor:
    """An atom: a polynomial divided by an integer above 1, rounded down.

    Build one with `floor_div`, which keeps it in one spelling: the
    dividend's coefficients are between 1 and `div - 1`, its constant is
    between 0 and `div - 1`, no factor is shared by all its coefficients
    and `div`, and it is not itself one floored division.

    Attributes:
        inner: The dividend.
        div: The divisor, an integer above 1.
    """

    __slots__ = ("inner", "div", "_hash", "_atoms", "_depth", "_key", "__weakref__")

    inner: PolyForm
    div: int
    _hash: int
    _atoms: int
    _depth: int
    _key: tuple[object, ...] | None

    def __new__(cls, inner: PolyForm, div: int) -> Floor:
        if cls is Floor:
            key = (inner, div)
            cached = _FLOOR_CACHE.get(key)
            if cached is not None:
                return cached
        self = super().__new__(cls)
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "div", div)
        object.__setattr__(self, "_hash", hash((inner._hash, div)))
        object.__setattr__(self, "_atoms", 1 + inner._atoms)
        object.__setattr__(self, "_depth", 1 + inner._depth)
        object.__setattr__(self, "_key", None)
        if cls is Floor:
            # No lock here so `fork()` cannot deadlock; `__eq__` still verifies contents on races.
            return _FLOOR_CACHE.setdefault(key, self)
        return self

    def __setattr__(self, name: str, value: object) -> NoReturn:
        raise AttributeError("Floor is immutable")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError("Floor is immutable")

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not Floor:
            return False
        return self._hash == other._hash and self.div == other.div and self.inner == other.inner

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"Floor(inner={self.inner!r}, div={self.div!r})"

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        return (Floor, (self.inner, self.div))

    def __copy__(self) -> Floor:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> Floor:
        return self

    def __add__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __radd__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __mul__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __rmul__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __lt__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)

    def __le__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)

    def __gt__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)

    def __ge__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)


Atom: TypeAlias = str | Floor
"""A name, or a floored division."""

Monomial: TypeAlias = tuple[Atom, ...]
"""A product of atoms, sorted, a repeated atom once per power. `()` is 1."""


class PolyForm:
    """A size as a polynomial over atoms: `sum(coeff * prod(monomial))`.

    Attributes:
        terms: `(monomial, coefficient)` pairs, no coefficient 0. Sorted
            as they print: highest degree first, then by their atoms
            (names before divisions), the constant last.
    """

    __slots__ = ("terms", "_hash", "_atoms", "_depth", "_names", "_key", "__weakref__")

    terms: tuple[tuple[Monomial, int], ...]
    _hash: int
    _atoms: int
    _depth: int
    _names: tuple[str, ...] | None
    _key: tuple[object, ...] | None

    def __new__(cls, terms: tuple[tuple[Monomial, int], ...]) -> PolyForm:
        if cls is PolyForm:
            cached = _POLY_CACHE.get(terms)
            if cached is not None:
                return cached
        atoms = 0
        depth = 0
        for m, _ in terms:
            if not m:
                continue
            if type(m[-1]) is str:
                atoms += len(m)
            else:
                for a in m:
                    if isinstance(a, str):
                        atoms += 1
                    else:
                        atoms += a._atoms
                        if a._depth > depth:
                            depth = a._depth
        self = super().__new__(cls)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "_hash", hash(terms))
        object.__setattr__(self, "_atoms", atoms)
        object.__setattr__(self, "_depth", depth)
        object.__setattr__(self, "_names", None)
        object.__setattr__(self, "_key", None)
        if cls is PolyForm:
            # No lock here so `fork()` cannot deadlock; `__eq__` still verifies contents on races.
            return _POLY_CACHE.setdefault(terms, self)
        return self

    def __setattr__(self, name: str, value: object) -> NoReturn:
        raise AttributeError("PolyForm is immutable")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError("PolyForm is immutable")

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not PolyForm:
            return False
        return self._hash == other._hash and self.terms == other.terms

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"PolyForm(terms={self.terms!r})"

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        return pickled(PolyForm, (self.terms,), again=_in_order)

    def __copy__(self) -> PolyForm:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> PolyForm:
        return self

    def __add__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __radd__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __mul__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __rmul__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ARITHMETIC)

    def __lt__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)

    def __le__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)

    def __gt__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)

    def __ge__(self, other: object) -> NoReturn:
        raise TypeError(_NO_ORDER)


# Beside a NumPy integer or array, NumPy would read a form as a nested
# sequence and raise `ValueError`, for `n == np.int64(3)` too. With no
# `__array_ufunc__` NumPy leaves the operator to the form: `==` compares, and
# the rest raise `TypeError` as they do beside an int.
PolyForm.__array_ufunc__ = None  # type: ignore[attr-defined]
Floor.__array_ufunc__ = None  # type: ignore[attr-defined]

_NO_ARITHMETIC = (
    "a size has no operators: its arithmetic is shaperules.dims.add, sub, mul, floordiv and prod, "
    "or a formula as text, as dim('2*n + 1')"
)
_NO_ORDER = (
    "sizes are not ordered by <: shaperules.dims.at_least, at_most and bounds compare a size "
    "with an integer, and dims.equal and unequal two sizes"
)


Form: TypeAlias = PolyForm
"""The canonical form of a size that is not an integer."""

ZERO = PolyForm(())


def _atom_key(atom: Atom) -> tuple[object, ...]:
    if isinstance(atom, str):
        return (0, atom)
    cached = atom._key
    if cached is not None:
        return cached
    key: tuple[object, ...] = (1, _poly_key(atom.inner), atom.div)
    object.__setattr__(atom, "_key", key)
    return key


def _poly_key(form: PolyForm) -> tuple[object, ...]:
    cached = form._key
    if cached is not None:
        return cached
    key = tuple((_mono_key(m), c) for m, c in form.terms)
    object.__setattr__(form, "_key", key)
    return key


@lru_cache(maxsize=4096)
def _mono_key(mono: Monomial) -> tuple[object, ...]:
    if not mono or type(mono[-1]) is str:
        return (-len(mono), tuple((0, a) for a in mono))
    return (-len(mono), tuple(_atom_key(a) for a in mono))


def _sorted_atoms(atoms: Iterable[Atom]) -> Monomial:
    items = tuple(atoms)
    if all(isinstance(a, str) for a in items):
        return tuple(sorted(items))
    return tuple(sorted(items, key=_atom_key))


def _build(terms: Mapping[Monomial, int]) -> PolyForm:
    """The canonical form of a mapping from monomials to coefficients."""
    items = [(m, c) for m, c in terms.items() if c != 0]
    if len(items) > 1:
        items.sort(key=lambda term: _mono_key(term[0]))
    return PolyForm(tuple(items))


def const(value: int) -> PolyForm:
    """The form of an integer.

    Args:
        value: The integer.

    Returns:
        A form with one constant term, or no term for 0.
    """
    return PolyForm((((), value),)) if value else ZERO


def atom(value: Atom) -> PolyForm:
    """The form of one atom: a name, or a `Floor`.

    Args:
        value: The atom.

    Returns:
        The form `value`.
    """
    return PolyForm((((value,), 1),))


def monomial(atoms: Iterable[Atom]) -> PolyForm:
    """The form of a product of atoms.

    Args:
        atoms: The atoms to multiply together.

    Returns:
        The canonical monomial form, or `const(1)` when empty.
    """
    return PolyForm(((_sorted_atoms(atoms), 1),))


def add(a: PolyForm, b: PolyForm) -> PolyForm:
    """The sum of two forms.

    Args:
        a: The first form.
        b: The second form.

    Returns:
        The canonical sum.
    """
    if not b.terms:
        return a
    if not a.terms:
        return b
    out = dict(a.terms)
    for m, c in b.terms:
        out[m] = out.get(m, 0) + c
    return _build(out)


def scale(form: PolyForm, factor: int) -> PolyForm:
    """A form times an integer.

    Args:
        form: The form.
        factor: The integer.

    Returns:
        The canonical product.
    """
    if factor == 0:
        return ZERO
    return PolyForm(tuple((m, c * factor) for m, c in form.terms))


def neg(form: PolyForm) -> PolyForm:
    """The negation of a form.

    Args:
        form: The form.

    Returns:
        `-form`.
    """
    return scale(form, -1)


def sub(a: PolyForm, b: PolyForm) -> PolyForm:
    """The difference of two forms.

    Args:
        a: The form to subtract from.
        b: The form to subtract.

    Returns:
        The canonical difference.
    """
    return add(a, neg(b))


def mul(a: PolyForm, b: PolyForm) -> PolyForm:
    """The product of two forms, expanded.

    Args:
        a: The first form.
        b: The second form.

    Returns:
        The canonical product. It can have as many terms as the two
        operands' counts multiplied.
    """
    out: dict[Monomial, int] = {}
    for ma, ca in a.terms:
        for mb, cb in b.terms:
            m = ma if not mb else mb if not ma else _sorted_atoms(ma + mb)
            out[m] = out.get(m, 0) + ca * cb
    return _build(out)


def constant(form: PolyForm) -> int:
    """The constant term of a form.

    Args:
        form: The form.

    Returns:
        The term with no atom, 0 when there is none.
    """
    if form.terms and not form.terms[-1][0]:
        return form.terms[-1][1]
    return 0


def as_constant(form: PolyForm) -> int | None:
    """A form read as an integer.

    Args:
        form: The form.

    Returns:
        The integer, or None when the form has an atom.
    """
    if not form.terms:
        return 0
    if len(form.terms) == 1 and not form.terms[0][0]:
        return form.terms[0][1]
    return None


def as_name(value: object) -> str | None:
    """A size read as one name.

    Args:
        value: Any value: a form, an integer, `ANY`.

    Returns:
        The name when the value is a form of exactly one name, else None:
        `2*n`, `n + 1` and an integer are not one name.
    """
    if isinstance(value, PolyForm) and len(value.terms) == 1:
        mono, c = value.terms[0]
        if c == 1 and len(mono) == 1 and isinstance(mono[0], str):
            return mono[0]
    return None


def as_linear(value: object) -> tuple[str, int, int] | None:
    """A size read as `a*name + c`: one name, times an integer, plus an integer.

    Args:
        value: Any value: a form, an integer, `ANY`.

    Returns:
        `(name, a, c)`, with `a` never 0: `2*n - 3` is `("n", 2, -3)` and
        `n` is `("n", 1, 0)`. None for an integer, a product of names, a
        division, a form of two names, or anything that is not a form.
    """
    if not isinstance(value, PolyForm):
        return None
    named = [(mono, a) for mono, a in value.terms if mono]
    if len(named) != 1:
        return None
    ((mono, a),) = named
    if len(mono) != 1 or not isinstance(mono[0], str):
        return None
    return mono[0], a, constant(value)


def _in_order(terms: tuple[tuple[Monomial, int], ...]) -> PolyForm:
    """The form of terms whose names may have changed: its atoms and terms sorted anew. Its divisions are in order."""
    out: dict[Monomial, int] = {}
    for m, c in terms:
        mono = _sorted_atoms(m)
        out[mono] = out.get(mono, 0) + c
    return _build(out)


FRESH = re.compile(r"[^#]+#([0-9]{1,18})(?:\.([0-9a-f]{16}))?")
"""A name `shaperules.dims.fresh` made: `label#number`, and the tag of the process that made it where that is another.

The dot sorts before the digits, so the names of one process sort alike with
their tags and without.
"""


class _Process:
    """Where the fresh names of this process come from.

    A name is a number that counts within the process, and its text is the
    same in every process. So a pickle holds it with a tag, drawn at random
    for each process. The child of a fork has the names its parent made
    before, and they stay the parent's: `lineage` holds `(last number, tag)`
    for each process this one was forked from, up to the fork, then its own.

    No lock is needed, which a fork could leave locked: nothing here changes
    but `numbers`, by one `next`, and `heirs`, by one `setdefault`.
    """

    def __init__(self, before: tuple[tuple[float, str], ...] = (), first: int = 1) -> None:
        self.pid = os.getpid()
        self.lineage = (*before, (inf, secrets.token_hex(8)))
        self.numbers = itertools.count(first)
        self.heirs: dict[int, _Process] = {}

    def heir(self) -> _Process:
        """The state of the child of a fork, asked for there. The numbers go on."""
        first = next(self.numbers)
        *before, (_, tag) = self.lineage
        return _Process((*before, (first - 1, tag)), first)

    def tag(self, number: int) -> str:
        """The tag of the process that made the name of a number."""
        return next(tag for last, tag in self.lineage if number <= last)


_process = _Process()
_forking = _process


def _here() -> _Process:
    """The state of this process, made anew where the process is the child of a fork.

    The hooks below may not have run yet: another hook can ask before them,
    and C code can fork without them. Two threads that ask at once get one
    state.
    """
    global _process
    here, pid = _process, os.getpid()
    if here.pid != pid:
        here = _process = here.heirs.setdefault(pid, here.heir())
    return here


def _before_fork() -> None:
    global _forking
    _forking = _here()


def _after_fork() -> None:
    # In a PID namespace of its own a child can have the process id of its parent, which `_here` takes for the parent.
    global _process
    if _process is _forking:
        _process = _process.heir()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_child=_after_fork)


def fresh_name(label: str) -> str:
    """A name no other call returns in this process: `label#1`, `label#2`, and so on.

    Args:
        label: The text it starts with.

    Returns:
        The name.
    """
    return f"{label}#{next(_here().numbers)}"


def exported(name: str) -> str:
    """A name as a pickle holds it: a fresh name with the tag of the process that made it.

    Args:
        name: The name, as this process has it.

    Returns:
        `k#1.` and 16 hex digits for the fresh name `k#1` of this process,
        or of one it was forked from. Any other name as it is, a fresh name
        of another process among them, which has its tag.
    """
    found = FRESH.fullmatch(name) if "#" in name else None
    return name if found is None or found[2] else f"{name}.{_here().tag(int(found[1]))}"


def imported(name: str) -> str:
    """A name read from a pickle, as this process has it: the inverse of `exported`.

    Args:
        name: The name, as `exported` gives it.

    Returns:
        `k#1` where the tag says that this process made the name, or one it
        was forked from before the fork. Any other name as it is, so a fresh
        name of another process keeps its tag and is no name of this one.
    """
    found = FRESH.fullmatch(name) if "#" in name else None
    return name[:-17] if found is not None and found[2] == _here().tag(int(found[1])) else name


def pickled(
    build: Callable[..., Any], args: tuple[Any, ...], again: Callable[..., Any] | None = None
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """What `__reduce__` returns for an object that `build(*args)` makes, so that its fresh names keep their origin.

    Every class that holds a name as text, not in a form, must pickle this
    way.

    Args:
        build: Makes the object. A function or a class of a module.
        args: What it is given. The names among them, in tuples and
            frozensets and as the keys of dicts, are written by `exported`
            and read by `imported`. Other objects pickle in their own way.
        again: Called in place of `build` where there is a fresh name: the
            names read back may sort in another order than those written.

    Returns:
        `(build, args)` where there is no fresh name, else the call that
        reads the names first.
    """
    if not _has_fresh(args):
        return build, args
    return _unpickled, (again or build, _renamed(args, exported))


def _unpickled(build: Callable[..., Any], args: tuple[Any, ...]) -> Any:
    return build(*_renamed(args, imported))


def _has_fresh(value: object) -> bool:
    if isinstance(value, str):
        return "#" in value
    if isinstance(value, PolyForm):
        return any("#" in n for n in _form_names(value))
    if isinstance(value, Floor):
        return any("#" in n for n in _form_names(value.inner))
    return isinstance(value, (tuple, frozenset, dict)) and any(map(_has_fresh, value))


def _renamed(value: Any, rename: Callable[[str], str]) -> Any:
    """A value with each name in it renamed. The names inside a form are left: it pickles by itself."""
    kind = type(value)
    if kind is str:
        return rename(value)
    if kind is tuple or kind is frozenset:
        return kind(_renamed(item, rename) for item in value)
    if kind is dict:
        return {rename(name): item for name, item in value.items()}
    return value


def floor_div(form: PolyForm, div: int) -> PolyForm:
    """A form divided by a positive integer, rounded down.

    The quotient keeps what divides exactly outside the division: for
    integers `q` and `r`, `(div*q + r) // div` is `q + r // div`. A factor
    shared by the divisor and every coefficient that is left cancels, and
    a division of a division is one division:
    `(n//2 + 1) // 3` is `(n + 2) // 6`. A division beside a multiple of
    its own dividend is folded where the quotient is one formula at every
    size: `(n + n//2) // 3` is `n//2`.

    Args:
        form: The dividend.
        div: The divisor.

    Returns:
        The canonical quotient: a form with no division where every
        coefficient divides (`(4*n + 2) // 2` is `2*n + 1`), else one with
        a `Floor` atom (`(n - 1) // 2` is `(n+1)//2 - 1`).

    Raises:
        ValueError: When the divisor is not positive.
    """
    if div <= 0:
        raise ValueError(f"the divisor must be positive: {div}")
    if div == 1:
        return form
    whole: dict[Monomial, int] = {}
    rest: dict[Monomial, int] = {}
    for m, c in form.terms:
        q, r = divmod(c, div)
        if q:
            whole[m] = q
        if r:
            rest[m] = r
    left = _build(whole)
    rest_const = rest.pop((), 0)
    if not rest:
        # 0 <= rest_const < div, so its quotient is 0.
        return left
    shared = div
    for c in rest.values():
        shared = gcd(shared, c)
    if shared > 1:
        # (g*x + r) // (g*d) == (x + r // g) // d for an integer x.
        rest = {m: c // shared for m, c in rest.items()}
        rest_const //= shared
        div //= shared
    if len(rest) == 1:
        ((mono, c),) = rest.items()
        if c == 1 and len(mono) == 1 and isinstance(mono[0], Floor):
            # (x // p + r) // d == (x + r*p) // (p*d).
            inner = mono[0]
            return add(left, floor_div(add(inner.inner, const(rest_const * inner.div)), inner.div * div))
    folded = _fold_beside(rest, rest_const, div)
    if folded is not None:
        return add(left, folded)
    if rest_const:
        rest[()] = rest_const
    return add(left, atom(Floor(_build(rest), div)))


def _fold_beside(rest: Mapping[Monomial, int], rest_const: int, div: int) -> PolyForm | None:
    """A division of a dividend that holds one division beside a multiple of that division's dividend, as no division.

    With `f = x // p` and `x = p*f + s` for an `s` from 0 to `p - 1`,
    `(a*x + b*f + c) // d` is `((a*p + b)*f + a*s + c) // d`. Where `d`
    divides `a*p + b` and `(a*s + c) // d` is one integer `q` for every
    such `s`, that is `(a*p + b) // d * f + q`: `(n + n//2) // 3` is
    `n//2`.

    Args:
        rest: The terms of the dividend with a name, each coefficient below `div`.
        rest_const: The constant of the dividend.
        div: The divisor.

    Returns:
        The quotient, or None where the dividend is not of that kind.
    """
    floors = [(mono[0], b) for mono, b in rest.items() if len(mono) == 1 and isinstance(mono[0], Floor)]
    if len(floors) != 1 or len(rest) < 2:
        return None
    ((inner, b),) = floors
    others = {mono: c for mono, c in rest.items() if mono != (inner,)}
    named = {mono: c for mono, c in inner.inner.terms if mono}
    if others.keys() != named.keys():
        return None
    first, c0 = next(iter(others.items()))
    a, left_over = divmod(c0, named[first])
    if left_over or a <= 0 or any(c != a * named[mono] for mono, c in others.items()):
        return None
    c = rest_const - a * constant(inner.inner)
    p = inner.div
    whole, left_over = divmod(a * p + b, div)
    # a*s + c grows with s, so its quotient is one integer when the ends agree.
    if left_over or c // div != (a * (p - 1) + c) // div:
        return None
    return add(scale(atom(inner), whole), const(c // div))


def _remove(mono: Monomial, part: Monomial) -> Monomial | None:
    """`mono` without the atoms of `part`, or None when it lacks one."""
    if not part:
        return mono
    rest = list(mono)
    for a in part:
        try:
            rest.remove(a)
        except ValueError:
            return None
    return tuple(rest)


def exact_div(numer: PolyForm, denom: PolyForm) -> PolyForm | None:
    """Divide one form by another when the quotient is a form.

    Covers an integer divisor (`2*n / 2`), cancelled atoms (`b*c*h*w / b`),
    and a polynomial divisor that divides exactly
    (`(n*m + n + m + 1) / (n + 1)` is `m + 1`).

    Args:
        numer: The dividend.
        denom: The divisor.

    Returns:
        The canonical quotient `q`, with `q * denom == numer` as forms, or
        None when the divisor is 0 or no such form was found.
    """
    if not denom.terms:
        return None
    if len(denom.terms) == 1:
        ((dm, dc),) = denom.terms
        out: dict[Monomial, int] = {}
        for m, c in numer.terms:
            rest = _remove(m, dm)
            if c % dc or rest is None:
                return None
            out[rest] = c // dc
        return _build(out)
    # Division by the leading term. The order of terms is graded and
    # multiplies through, so the leading term of a product is the product
    # of the leading terms: a divisor that divides exactly leaves no
    # remainder.
    lead_mono, lead_coeff = denom.terms[0]
    remainder = numer
    quotient: dict[Monomial, int] = {}
    for _ in range(4 * MAX_TERMS):
        if not remainder.terms:
            return _build(quotient)
        mono, c = remainder.terms[0]
        rest = _remove(mono, lead_mono)
        if c % lead_coeff or rest is None:
            return None
        q = c // lead_coeff
        quotient[rest] = quotient.get(rest, 0) + q
        remainder = sub(remainder, mul(PolyForm(((rest, q),)), denom))
    return None


def _form_names(form: PolyForm) -> tuple[str, ...]:
    cached = form._names
    if cached is not None:
        return cached
    found: set[str] = set()
    for m, _ in form.terms:
        if not m:
            continue
        if type(m[-1]) is str:
            found.update(m)  # type: ignore[arg-type]
        else:
            for a in m:
                if isinstance(a, str):
                    found.add(a)
                else:
                    found.update(_form_names(a.inner))
    result = tuple(sorted(found))
    object.__setattr__(form, "_names", result)
    return result


def names(form: object) -> tuple[str, ...]:
    """The names a form mentions, inside divisions too, each once, sorted.

    Args:
        form: A canonical form. Anything else has no names.

    Returns:
        The names.
    """
    if not isinstance(form, PolyForm):
        return ()
    return _form_names(form)


def within(form: PolyForm, depth: int = MAX_DEPTH, atoms: int = MAX_ATOMS) -> bool:
    """Whether a form nests its divisions at most `depth` deep and holds at most `atoms` atoms written out.

    The depth and unfolded atom count are computed once on construction,
    so this check is O(1).

    Args:
        form: A canonical form.
        depth: The most divisions nested one inside another: 0 for none,
            1 for `(n+1)//2 + m`, 2 for `((n+1)//2 + m)//3`.
        atoms: The most atoms, names and divisions, as the form prints:
            `n//2 + (n + n//2)//2` holds 6.

    Returns:
        True when the form keeps to both.
    """
    return form._depth <= depth and form._atoms <= atoms


def _names_only(form: PolyForm) -> bool:
    return form._depth == 0


def has_floor(form: PolyForm) -> bool:
    """Whether a form contains any `Floor` atom.

    Args:
        form: A canonical form.

    Returns:
        True when any term contains a `Floor` atom.
    """
    return form._depth > 0


def _univariate_quadratic(form: PolyForm) -> tuple[str, int, int, int] | None:
    """Return `(name, a, b, c)` for floor-free `a*name^2 + b*name + c` with `a != 0`, else None."""
    if form._depth > 0 or not form.terms:
        return None
    name: str | None = None
    a = b = c = 0
    for m, coeff in form.terms:
        deg = len(m)
        if deg == 0:
            c = coeff
        elif deg <= 2:
            atom = m[0]
            if not isinstance(atom, str):
                return None
            if name is None:
                name = atom
            elif atom != name:
                return None
            if deg == 2:
                if m[1] != name:
                    return None
                a = coeff
            else:
                b = coeff
        else:
            return None
    return None if name is None or a == 0 else (name, a, b, c)


def _quadratic_bounds(
    a: int, b: int, c: int, low: int = 0, high: int | None = None
) -> tuple[int | None, int | None]:
    """Exact `(least, greatest)` of `a*x^2 + b*x + c` over integers `low <= x <= high` (`+inf` when `high` is None)."""
    if high is not None and low > high:
        return None, None
    if a < 0:
        neg_low, neg_high = _quadratic_bounds(-a, -b, -c, low, high)
        return (None if neg_high is None else -neg_high), (None if neg_low is None else -neg_low)
    x0 = (-b) // (2 * a)
    candidates = [low]
    if high is not None:
        candidates.append(high)
    for x in (x0, x0 + 1):
        if x >= low and (high is None or x <= high):
            candidates.append(x)
    least = min((a * x + b) * x + c for x in candidates)
    if high is None:
        return least, None
    most = max((a * low + b) * low + c, (a * high + b) * high + c)
    return least, most


def _sos_residual(form: PolyForm) -> Fraction | None:
    """Return rational `r` when floor-free quadratic `form` equals a sum of squares plus `r`, else None."""
    if form._depth > 0 or any(len(m) > 2 for m, _ in form.terms):
        return None
    form_names = _form_names(form)
    if len(form_names) > 8:
        return None
    index: dict[object, int] = {None: 0, **{name: i for i, name in enumerate(form_names, 1)}}
    size = len(index)
    rows = [[Fraction(0)] * size for _ in range(size)]
    for mono, coeff in form.terms:
        i, j = (index[a] for a in (*mono, None, None)[:2])
        rows[i][j] += Fraction(coeff, 2)
        rows[j][i] += Fraction(coeff, 2)
    # Names first, the constant last: a linear term alone then fails at its zero pivot.
    while len(rows) > 1:
        *rows, last = rows
        pivot = last[-1]
        if pivot < 0 or (pivot == 0 and any(last)):
            return None
        if pivot:
            rows = [
                [x - row[-1] * y / pivot for x, y in zip(row[:-1], last[:-1], strict=True)]
                for row in rows
            ]
    return rows[0][0]


def is_sos_quadratic(form: PolyForm) -> bool:
    """Whether a floor-free quadratic is a sum of squares, so never negative: `n*n + m*m - 2*n*m`."""
    if form._depth > 0 or any(len(m) > 2 for m, _ in form.terms):
        return False
    rem = _sos_residual(form)
    return rem is not None and rem >= 0


def _quadratic_lower_bound(form: PolyForm) -> int | None:
    """Exact or SOS-based lower bound for a floor-free degree-2 polynomial over non-negative names."""
    if form._depth > 0:
        return None
    has_quad = False
    for m, _ in form.terms:
        deg = len(m)
        if deg > 2:
            return None
        if deg == 2:
            has_quad = True
    if not has_quad:
        return None
    quad = _univariate_quadratic(form)
    if quad is not None:
        return _quadratic_bounds(quad[1], quad[2], quad[3])[0]
    non_const = [(m, c) for m, c in form.terms if m]
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for m, _ in non_const:
        first = m[0]
        assert isinstance(first, str)
        parent.setdefault(first, first)
        if len(m) == 2:
            second = m[1]
            assert isinstance(second, str)
            parent.setdefault(second, second)
            rx, ry = find(first), find(second)
            if rx != ry:
                parent[rx] = ry
    comps: dict[str, list[tuple[Monomial, int]]] = {}
    for m, c in non_const:
        first = m[0]
        assert isinstance(first, str)
        comps.setdefault(find(first), []).append((m, c))
    total = constant(form)
    for comp_terms in comps.values():
        if all(c > 0 for _, c in comp_terms):
            continue
        comp_vars = {a for m, _ in comp_terms for a in m if isinstance(a, str)}
        if len(comp_vars) == 1:
            a = b = 0
            for m, c in comp_terms:
                if len(m) == 2:
                    a = c
                else:
                    b = c
            if a <= 0:
                return None
            low, _ = _quadratic_bounds(a, b, 0)
            assert low is not None
            total += low
            continue
        if len(comp_vars) > 8:
            return None
        comp_form = _build(dict(comp_terms))
        rem = _sos_residual(comp_form)
        if rem is None:
            # Positive linear terms are >= 0 over non-negative names and can be dropped for a lower bound.
            trimmed = [(m, c) for m, c in comp_terms if not (len(m) == 1 and c > 0)]
            if len(trimmed) < len(comp_terms):
                rem = _sos_residual(_build(dict(trimmed)))
        if rem is None:
            return None
        total += -((-rem.numerator) // rem.denominator)
    return total


def poly_divides_residues(
    form: PolyForm,
    divisor: int,
    var_divisors: Mapping[str, int] | None = None,
    *,
    limit: int = 64,
) -> bool | None:
    """Exact divisibility check for a floor-free polynomial via prime-power (CRT) residue checks.

    Returns True when `divisor` divides `form` for every non-negative integer
    assignment (respecting any `var_divisors` multiples), False when it never
    divides `form`, and None when inconclusive within `limit` residue points
    per prime-power factor.
    """
    if divisor == 1:
        return True
    if divisor <= 0 or form._depth > 0:
        return None
    form_names = _form_names(form)
    if not form_names:
        return constant(form) % divisor == 0
    if var_divisors and any(var_divisors.get(n, 1) > 1 for n in form_names):
        terms: list[tuple[Monomial, int]] = []
        for m, c in form.terms:
            scaled = c
            for a in m:
                assert isinstance(a, str)
                d = var_divisors.get(a, 1)
                if d > 1:
                    scaled *= d
            terms.append((m, scaled))
    else:
        terms = list(form.terms)
    common = gcd(divisor, *(abs(c) for _, c in terms))
    if common > 1:
        divisor //= common
        if divisor == 1:
            return True
        terms = [(m, c // common) for m, c in terms]
    factors: list[tuple[int, bool]] = []
    rem = divisor
    all_small = True
    p = 2
    while p <= limit and p * p <= rem:
        if rem % p == 0:
            q = 1
            while rem % p == 0:
                rem //= p
                q *= p
            if q <= limit:
                factors.append((q, True))
            else:
                all_small = False
                cap = p
                while cap * p <= limit:
                    cap *= p
                factors.append((cap, False))
        p = 3 if p == 2 else p + 2
    if rem > 1:
        if rem <= limit:
            factors.append((rem, True))
        else:
            all_small = False
    all_always = True
    for q, full_factor in factors:
        reduced_terms: list[tuple[Monomial, int]] = []
        const_mod = 0
        active_set: set[str] = set()
        for m, c in terms:
            r = c % q
            if r == 0:
                continue
            if not m:
                const_mod = r
            else:
                reduced_terms.append((m, r))
                active_set.update(m)  # type: ignore[arg-type]
        if not active_set:
            if const_mod != 0:
                return False
            continue
        active = sorted(active_set)
        if q ** len(active) > limit:
            all_always = False
            if full_factor:
                all_small = False
            continue
        idx_map = {name: i for i, name in enumerate(active)}
        eval_terms = [(tuple(idx_map[a] for a in m), r) for m, r in reduced_terms]  # type: ignore[index]
        saw_zero = False
        saw_nonzero = False
        for values in itertools.product(range(q), repeat=len(active)):
            total = const_mod
            for idxs, r in eval_terms:
                prod_val = r
                for i in idxs:
                    prod_val = (prod_val * values[i]) % q
                total += prod_val
            if total % q == 0:
                saw_zero = True
            else:
                saw_nonzero = True
            if saw_zero and saw_nonzero:
                break
        if not saw_zero:
            return False
        if saw_nonzero or not full_factor:
            all_always = False
    return True if all_small and all_always else None


def lower_bound(form: PolyForm) -> int | None:
    """The least value a form takes over non-negative names, when it is proven.

    Every atom is at least 0, and all are 0 when every name is. So a form
    whose terms have no negative coefficient is least where every name is
    0, at its constant. A form with terms of both signs and a floored
    division falls back to `relaxed`: `n - n//2` is at least
    `(2*n - n)/2`, so 0. A floor-free degree-2 form falls back to exact
    univariate quadratic bounds or separable sums of squares.

    Args:
        form: A canonical form.

    Returns:
        The bound, or None. Without a fallback the assignment of every
        name 0 reaches it; with one, it need not be reached.
    """
    against = along = divided = False
    for m, c in form.terms:
        if m:
            if c < 0:
                against = True
            else:
                along = True
            if type(m[-1]) is Floor:
                divided = True
    if not against:
        return constant(form)
    if not along:
        return None
    # Relaxed, a term keeps its sign: only a positive term can take away a negative one.
    if divided:
        return _relaxed_bound(form, upper=False)
    return _quadratic_lower_bound(form)


def upper_bound(form: PolyForm) -> int | None:
    """The greatest value a form takes over non-negative names, when it is proven.

    A form whose terms have no positive coefficient is greatest where
    every name is 0. A form with terms of both signs and a floored division
    falls back to `relaxed`: `n//2 - n` is at most `(n - 2*n)/2`, so 0.
    A floor-free degree-2 form falls back to exact univariate quadratic
    bounds or separable sums of squares.

    Args:
        form: A canonical form.

    Returns:
        The bound, or None. Without a fallback the assignment of every
        name 0 reaches it; with one, it need not be reached.
    """
    against = along = divided = False
    for m, c in form.terms:
        if m:
            if c > 0:
                against = True
            else:
                along = True
            if type(m[-1]) is Floor:
                divided = True
    if not against:
        return constant(form)
    if not along:
        return None
    if divided:
        return _relaxed_bound(form, upper=True)
    bound = _quadratic_lower_bound(neg(form))
    return None if bound is None else -bound


def _relaxed_bound(form: PolyForm, upper: bool) -> int | None:
    """`lower_bound` or `upper_bound` of a form with its divisions relaxed."""
    found = relaxed(form, upper)
    if found is None:
        return None
    looser, times = found
    bound = upper_bound(looser) if upper else lower_bound(looser)
    if bound is None:
        return None
    # `times` times the form is at least (at most) the looser form, and the form is an integer.
    return bound // times if upper else -(-bound // times)


def relaxed(form: PolyForm, upper: bool) -> tuple[PolyForm, int] | None:
    """A looser form `g` and an integer `d` of 1 or more, with `d*form >= g`, or `d*form <= g` for `upper`.

    `x//q` lies between `(x - q + 1)/q` and `x/q`, whatever `x` is. Each
    term that holds one division, beside names, is replaced by the end of
    that range on the side its sign needs, and the whole is scaled by the
    divisors' least common multiple, so that it stays a polynomial with
    integer coefficients: `n - n//2` is at least `(2*n - n)/2`. A term of
    two divisions is kept as it is. The dividend may hold divisions of its
    own, which `lower_bound` and `upper_bound` relax in turn.

    It is the fallback of `lower_bound` and `upper_bound`, for a form whose
    coefficients are not all of one sign, and of `Facts.bounds`: the cost
    lands on forms that hold a division.

    Args:
        form: A canonical form.
        upper: Bound the form from above rather than from below.

    Returns:
        `(g, d)`, or None where no term holds exactly one division, or
        where `g` would hold more than `MAX_TERMS` terms.
    """
    # A monomial sorts its names before its divisions: one division is last, with no division before it.
    divisors = [
        m[-1].div for m, _ in form.terms if m and type(m[-1]) is Floor and (len(m) == 1 or type(m[-2]) is not Floor)
    ]
    if not divisors:
        return None
    times = lcm(*divisors)
    terms: dict[Monomial, int] = {}
    for m, c in form.terms:
        division = m[-1] if m else None
        if type(division) is not Floor or (len(m) > 1 and type(m[-2]) is Floor):
            terms[m] = terms.get(m, 0) + c * times
            continue
        beside = m[:-1]
        each = c * (times // division.div)
        for inner, coefficient in division.inner.terms:
            mono = _sorted_atoms((*beside, *inner)) if beside else inner
            terms[mono] = terms.get(mono, 0) + each * coefficient
        if (c > 0) != upper:
            # The quotient at its least, `(x - q + 1)/q`: below for a term that adds, above for one that subtracts.
            terms[beside] = terms.get(beside, 0) - each * (division.div - 1)
    looser = _build(terms)
    return None if len(looser.terms) > MAX_TERMS else (looser, times)


def never_size(form: PolyForm) -> bool:
    """Whether a form is below 0 whatever its names are.

    `-n - 1`, `-n*m - 3` and `(-n-1)//2` qualify; `-n` (0 on an empty
    axis), `n - 1` and `(1-n)//2` do not.

    Args:
        form: A canonical form.

    Returns:
        True when no array can have this size.
    """
    high = upper_bound(form)
    return high is not None and high < 0


def can_equal(form: PolyForm, value: int) -> bool:
    """Whether some assignment of non-negative names may give a form a value.

    The answer errs on the side of True: False is a proof that no
    assignment works, True is the absence of one.

    Args:
        form: A canonical form.
        value: The integer to reach.

    Returns:
        False when the form provably never has this value: it is out of
        the form's bounds, the form less its constant is a multiple of an
        integer that `value` less the constant is not, or it is one power,
        as `b*b` is, of which that is no multiple: `b*b` is never 5.
    """
    low = lower_bound(form)
    if low is not None and value < low:
        return False
    high = upper_bound(form)
    if high is not None and value > high:
        return False
    step = 0
    for m, c in form.terms:
        if m:
            step = gcd(step, c)
    rest = value - constant(form)
    if step == 0 or rest % step != 0:
        return rest == 0
    named = [(m, c) for m, c in form.terms if m]
    if len(named) == 1:
        ((mono, c),) = named
        power = 0
        for a in set(mono):
            power = gcd(power, mono.count(a))
        # `c * x**power` for an integer `x` of 0 or more: `rest / c` must be a power of one.
        return power < 2 or is_power(rest // c, power)
    quad = _univariate_quadratic(form)
    if quad is not None:
        _, qa, qb, qc = quad
        disc = qb * qb - 4 * qa * (qc - value)
        if disc < 0:
            return False
        root = isqrt(disc)
        if root * root != disc:
            return False
        denom = 2 * qa
        return any(top % denom == 0 and top // denom >= 0 for top in (-qb - root, -qb + root))
    return True


def is_power(value: int, power: int) -> bool:
    """Whether a non-negative integer is some integer to the given power."""
    if value < 0:
        return False
    low, high = 0, 1 << (value.bit_length() // power + 1)
    while low < high:
        # The least root whose power is not below the value.
        mid = (low + high) // 2
        if pow(mid, power) < value:
            low = mid + 1
        else:
            high = mid
    return bool(pow(low, power) == value)


def provably_ne(
    fa: object,
    fb: object,
    nonzero: bool = False,
    *,
    is_wild: Callable[[str], bool] | None = None,
) -> bool:
    """Whether two sizes differ for every assignment of their names.

    The test is on the difference: it is never 0 when its bounds exclude
    0, or when its terms over names are all multiples of an integer that
    its constant is not. `n + 1` against `n` differ by 1, `(h + 2)*(w + 2)`
    against `h*w` by `2*h + 2*w + 4`, which is at least 4, and `2*n`
    against `2*m + 1` by `2*n - 2*m - 1`, which is odd.

    A difference in coefficients alone is another matter: `2*n` and `n` are
    equal exactly when `n` is 0, and an empty axis is a legal size. Under
    `nonzero=True`, for a caller that has already ruled a zero factor out,
    every name is taken to be at least 1. Then a difference over names
    whose terms all have one sign is never 0. A division can still be 0
    there, so a difference with one is not counted.

    Args:
        fa: The first size: a form or an integer. Anything else proves nothing.
        fb: The second size.
        nonzero: Also count pairs that are equal only when a name is 0.
        is_wild: Says whether a name can stand for several sizes at once
            (an unknown minted once and met in a loop, say). Nothing is
            proven from a size that mentions one. None means no name is wild.

    Returns:
        True when no assignment makes the two equal. False means
        "not proven", never "equal".
    """
    pa, pb = _as_form(fa), _as_form(fb)
    if pa is None or pb is None or pa == pb:
        return False
    if is_wild is not None and any(is_wild(n) for n in (*names(pa), *names(pb))):
        return False
    difference = sub(pa, pb)
    if not can_equal(difference, 0):
        # Its bounds exclude 0, with each division relaxed to its range
        # (`n + 2` against `(n + 2)//2`), or its terms over names are
        # multiples of an integer its constant is not: `2*n` against `2*m + 1`.
        return True
    if nonzero and _names_only(difference):
        signs = {c > 0 for _, c in difference.terms}
        if len(signs) == 1:
            return True
        quad = _univariate_quadratic(difference)
        if quad is not None:
            _, a, b, c = quad
            disc = b * b - 4 * a * c
            if disc < 0:
                return True
            root = isqrt(disc)
            if root * root != disc:
                return True
            denom = 2 * a
            if not any(top % denom == 0 and top // denom >= 1 for top in (-b - root, -b + root)):
                return True
    return False


def _as_form(value: object) -> PolyForm | None:
    if isinstance(value, PolyForm):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return const(value)
    return None


def _evaluate_dag(form: PolyForm, sizes: Mapping[str, int], memo: dict[PolyForm, int]) -> int:
    cached = memo.get(form)
    if cached is not None:
        return cached
    total = 0
    for m, c in form.terms:
        value = c
        for a in m:
            if isinstance(a, str):
                value *= sizes[a]
            else:
                value *= _evaluate_dag(a.inner, sizes, memo) // a.div
        total += value
    memo[form] = total
    return total


def evaluate(form: PolyForm, sizes: Mapping[str, int]) -> int:
    """The value of a form under an assignment of its names.

    Args:
        form: A canonical form.
        sizes: A size for every name the form mentions.

    Returns:
        The integer the form stands for. It can be negative: `n - 1` at
        `n = 0` is -1, which is not a size.

    Raises:
        KeyError: When a name has no size.
    """
    if form._depth > 1:
        return _evaluate_dag(form, sizes, {})
    total = 0
    for m, c in form.terms:
        value = c
        for a in m:
            value *= sizes[a] if isinstance(a, str) else evaluate(a.inner, sizes) // a.div
        total += value
    return total


def _mono_atoms(mono: Monomial) -> int:
    if not mono:
        return 0
    if type(mono[-1]) is str:
        return len(mono)
    return sum(1 if isinstance(a, str) else a._atoms for a in mono)


def _mono_within(mono: Monomial, depth: int) -> bool:
    if not mono:
        return True
    if type(mono[-1]) is str:
        return len(mono) <= MAX_ATOMS
    atoms = 0
    for a in mono:
        if isinstance(a, str):
            atoms += 1
        else:
            if a._depth > depth:
                return False
            atoms += a._atoms
        if atoms > MAX_ATOMS:
            return False
    return True


def _mul_bounded(a: PolyForm, b: PolyForm, max_terms: int) -> PolyForm | None:
    """The product of two forms, returning None as soon as accumulated terms exceed `max_terms` or fail `within`."""
    if not a.terms or not b.terms:
        return ZERO
    if len(a.terms) > max_terms or len(b.terms) > max_terms:
        return None
    plain = all(not m or type(m[-1]) is str for m, _ in a.terms) and all(
        not m or type(m[-1]) is str for m, _ in b.terms
    )
    out: dict[Monomial, int] = {}
    for ma, ca in a.terms:
        for mb, cb in b.terms:
            if not mb:
                m = ma
            elif not ma:
                m = mb
            elif plain:
                m = tuple(sorted(ma + mb))
            else:
                m = _sorted_atoms(ma + mb)
            total = out.get(m, 0) + ca * cb
            if total == 0:
                out.pop(m, None)
            else:
                if m not in out and len(out) >= max_terms:
                    return None
                out[m] = total
    result = _build(out)
    if len(result.terms) > max_terms or not within(result):
        return None
    return result


def _pow(base: PolyForm, exp: int) -> PolyForm:
    """`base` raised to a positive integer exponent, by repeated squaring."""
    acc: PolyForm | None = None
    cur = base
    while exp:
        if exp & 1:
            acc = cur if acc is None else mul(acc, cur)
        exp >>= 1
        if exp:
            cur = mul(cur, cur)
    assert acc is not None
    return acc


def _pow_bounded(
    base: PolyForm,
    exp: int,
    max_terms: int,
    cache: dict[tuple[PolyForm, int], PolyForm | None],
) -> PolyForm | None:
    """`base` raised to a positive integer exponent within `max_terms` and `within`, caching powers."""
    if exp == 1:
        return base
    key = (base, exp)
    if key in cache:
        return cache[key]
    acc: PolyForm | None = None
    cur: PolyForm | None = base
    bit = 1
    rem = exp
    while rem:
        if rem & 1:
            assert cur is not None
            acc = cur if acc is None else _mul_bounded(acc, cur, max_terms)
            if acc is None:
                cache[key] = None
                return None
        rem >>= 1
        if rem:
            sq_key = (base, bit << 1)
            if sq_key in cache:
                cur = cache[sq_key]
            else:
                assert cur is not None
                cur = _mul_bounded(cur, cur, max_terms)
                cache[sq_key] = cur
            if cur is None:
                cache[key] = None
                return None
            bit <<= 1
    cache[key] = acc
    return acc


def substitute(form: PolyForm, values: Mapping[str, int | PolyForm]) -> PolyForm:
    """Replace names by integers or by forms, and bring the result to its spelling.

    Args:
        form: A canonical form.
        values: An integer or a form for some of the names.

    Returns:
        The canonical form with those names replaced, inside divisions too.
    """
    floor_cache: dict[Floor, PolyForm] = {}

    def _sub(part: PolyForm) -> PolyForm:
        if not any(n in values for n in _form_names(part)):
            return part
        out: dict[Monomial, int] = {}
        for m, c in part.terms:
            coeff = c
            single: list[Atom] = []
            rest: list[tuple[PolyForm, int]] = []
            counts: dict[Atom, int] = {}
            for a in m:
                counts[a] = counts.get(a, 0) + 1
            for a, k in counts.items():
                if isinstance(a, str):
                    given = values.get(a)
                    if given is None:
                        single.extend((a,) * k)
                        continue
                    if isinstance(given, int):
                        if given == 0:
                            coeff = 0
                            break
                        if given != 1:
                            coeff *= given**k
                        continue
                    factor = given
                else:
                    cached = floor_cache.get(a)
                    if cached is None:
                        inner = _sub(a.inner)
                        cached = atom(a) if inner is a.inner else floor_div(inner, a.div)
                        floor_cache[a] = cached
                    factor = cached
                if not factor.terms:
                    coeff = 0
                    break
                if len(factor.terms) == 1:
                    fm, fc = factor.terms[0]
                    if fc != 1:
                        coeff *= fc**k
                    single.extend(fm * k)
                else:
                    rest.append((factor, k))
            if coeff == 0:
                continue
            if not rest:
                mono = _sorted_atoms(single) if single else ()
                out[mono] = out.get(mono, 0) + coeff
            elif not single and len(rest) == 1 and rest[0][1] == 1:
                for fm, fc in rest[0][0].terms:
                    out[fm] = out.get(fm, 0) + fc * coeff
            else:
                if single:
                    term = PolyForm(((_sorted_atoms(single), coeff),))
                    scale_by = 1
                    items = rest
                else:
                    f0, k0 = rest[0]
                    term = f0 if k0 == 1 else _pow(f0, k0)
                    scale_by = coeff
                    items = rest[1:]
                for factor, k in items:
                    power = factor if k == 1 else _pow(factor, k)
                    term = mul(term, power)
                for tm, tc in term.terms:
                    out[tm] = out.get(tm, 0) + tc * scale_by
        return _build(out)

    return _sub(form)


def substitute_bounded(
    form: PolyForm,
    values: Mapping[str, int | PolyForm],
    *,
    max_terms: int = MAX_TERMS,
    _floor_cache: dict[Floor, PolyForm] | None = None,
) -> PolyForm | None:
    """Replace names by integers or by forms within `max_terms` terms and `within` limits.

    Expands term by term and factor by factor (using binary exponentiation
    with cached powers for repeated atoms), returning None as soon as a
    substituted division, an intermediate product, or the running sum
    exceeds `max_terms` terms or fails `within` (past `MAX_DEPTH` or
    `MAX_ATOMS` atoms).

    Args:
        form: A canonical form.
        values: An integer or a form for some of the names.
        max_terms: The most terms allowed in any intermediate or final form.

    Returns:
        The canonical form, or None past `max_terms` terms or `MAX_ATOMS`
        atoms (or `MAX_DEPTH`).
    """
    pow_cache: dict[tuple[PolyForm, int], PolyForm | None] = {}
    floor_cache: dict[Floor, PolyForm] = {} if _floor_cache is None else _floor_cache

    def _sub(part: PolyForm, room: int) -> PolyForm | None:
        if not any(n in values for n in _form_names(part)):
            return part
        out: dict[Monomial, int] = {}
        out_atoms = 0
        for m, c in part.terms:
            coeff = c
            single: list[Atom] = []
            rest: list[tuple[PolyForm, int]] = []
            counts: dict[Atom, int] = {}
            for a in m:
                counts[a] = counts.get(a, 0) + 1
            for a, k in counts.items():
                if isinstance(a, str):
                    given = values.get(a)
                    if given is None:
                        if len(single) + k > MAX_ATOMS:
                            return None
                        single.extend((a,) * k)
                        continue
                    if isinstance(given, int):
                        if given == 0:
                            coeff = 0
                            break
                        if given != 1:
                            coeff *= given**k
                        continue
                    factor = given
                    if len(factor.terms) > max_terms or not within(factor, depth=room):
                        return None
                else:
                    if room == 0:
                        return None
                    cached = floor_cache.get(a)
                    if cached is not None:
                        factor = cached
                        if len(factor.terms) > max_terms or not within(factor, depth=room):
                            return None
                    else:
                        inner = _sub(a.inner, room - 1)
                        if inner is None:
                            return None
                        factor = atom(a) if inner is a.inner else floor_div(inner, a.div)
                        if len(factor.terms) > max_terms or not within(factor, depth=room):
                            return None
                        floor_cache[a] = factor
                if not factor.terms:
                    coeff = 0
                    break
                if len(factor.terms) == 1:
                    fm, fc = factor.terms[0]
                    if len(single) + len(fm) * k > MAX_ATOMS:
                        return None
                    if fc != 1:
                        coeff *= fc**k
                    single.extend(fm * k)
                else:
                    rest.append((factor, k))
            if coeff == 0:
                continue
            if not rest:
                mono = _sorted_atoms(single) if single else ()
                if not _mono_within(mono, room):
                    return None
                prev = out.get(mono)
                if prev is None:
                    out[mono] = coeff
                    out_atoms += _mono_atoms(mono)
                else:
                    total = prev + coeff
                    if total == 0:
                        del out[mono]
                        out_atoms -= _mono_atoms(mono)
                    else:
                        out[mono] = total
            elif not single and len(rest) == 1 and rest[0][1] == 1:
                for fm, fc in rest[0][0].terms:
                    add_c = fc * coeff
                    prev = out.get(fm)
                    if prev is None:
                        out[fm] = add_c
                        out_atoms += _mono_atoms(fm)
                    else:
                        total = prev + add_c
                        if total == 0:
                            del out[fm]
                            out_atoms -= _mono_atoms(fm)
                        else:
                            out[fm] = total
            else:
                if single:
                    term: PolyForm | None = PolyForm(((_sorted_atoms(single), coeff),))
                    assert term is not None
                    if not within(term, depth=room):
                        return None
                    scale_by = 1
                    items = rest
                else:
                    f0, k0 = rest[0]
                    term = _pow_bounded(f0, k0, max_terms, pow_cache)
                    if term is None:
                        return None
                    scale_by = coeff
                    items = rest[1:]
                for factor, k in items:
                    power = _pow_bounded(factor, k, max_terms, pow_cache)
                    if power is None:
                        return None
                    term = _mul_bounded(term, power, max_terms)
                    if term is None:
                        return None
                if not within(term, depth=room):
                    return None
                for tm, tc in term.terms:
                    add_c = tc * scale_by
                    prev = out.get(tm)
                    if prev is None:
                        out[tm] = add_c
                        out_atoms += _mono_atoms(tm)
                    else:
                        total = prev + add_c
                        if total == 0:
                            del out[tm]
                            out_atoms -= _mono_atoms(tm)
                        else:
                            out[tm] = total
            if len(out) > max_terms or out_atoms > MAX_ATOMS:
                return None
        return _build(out)

    return _sub(form, MAX_DEPTH)


def shifted(form: PolyForm, by: Mapping[str, int]) -> PolyForm | None:
    """The form with each name `x` of `by` written as `x + by[x]`, within `MAX_TERMS` terms and `MAX_ATOMS` atoms.

    A term of `d` names so written becomes `2**d` terms: `n*m` by 2 each
    is `m*n + 2*m + 2*n + 4`. A nested division can also multiply its
    atoms at each level even when the outer form keeps few terms. Written
    out, such a shift would take a time that grows exponentially, only to
    be read as `ANY` by `shaperules.dims`. So the form is written term by
    term, and each term factor by factor, and this gives up as soon as a
    shifted division, a term, or the sum so far holds more than
    `MAX_TERMS` terms or fails `within` (past `MAX_DEPTH` or `MAX_ATOMS`
    atoms).

    Shifted by integers above 0, every factor of a term has positive
    coefficients, and a term never loses a term as it is written: one past
    the limit stays past it. The sum so far loses terms only where terms of
    opposite signs cancel, and there this may give None for a form that
    would have come back under the limit.

    Args:
        form: A canonical form.
        by: An integer for some of the names, added to each, inside
            divisions too.

    Returns:
        The canonical form, or None past `MAX_TERMS` terms or `MAX_ATOMS`
        atoms (or `MAX_DEPTH`).
    """
    if not any(n in by for n in names(form)):
        return form
    out = ZERO
    for m, c in form.terms:
        term = const(c)
        for a in m:
            if isinstance(a, str):
                step = by.get(a)
                factor = add(atom(a), const(step)) if step else atom(a)
            else:
                inner = shifted(a.inner, by)
                if inner is None or not within(inner):
                    return None
                factor = atom(a) if inner is a.inner else floor_div(inner, a.div)
                if not within(factor):
                    return None
            term = mul(term, factor)
            if len(term.terms) > MAX_TERMS or not within(term):
                return None
        out = add(out, term)
        if len(out.terms) > MAX_TERMS or not within(out):
            return None
    return out


def format_form(form: PolyForm, display: Callable[[str], str] | None = None) -> str:
    """A readable formula: `2*n+3`, `n-1`, `h*w+2*h+2*w+4`, `(n+1)//2`, `m*(n//2)`.

    Args:
        form: A canonical form.
        display: Maps a name to the text shown for it. None shows names as
            they are.

    Returns:
        The formula. `shaperules.dims.parse` reads it back to the same size
        when `display` is None and every name is Python identifiers that
        are not keywords, joined by dots.
    """
    show = display if display is not None else (lambda name: name)
    parts: list[str] = []
    for m, c in form.terms:
        if not m:
            parts.append(str(c))
            continue
        bare = len(m) == 1 and c == 1
        body = "*".join(_format_atom(a, show, bare) for a in m)
        parts.append(body if c == 1 else f"-{body}" if c == -1 else f"{c}*{body}")
    if not parts:
        return "0"
    out = parts[0]
    for part in parts[1:]:
        out += part if part.startswith("-") else f"+{part}"
    return out


def _format_atom(atom: Atom, show: Callable[[str], str], bare: bool) -> str:
    if isinstance(atom, str):
        return show(atom)
    inner = format_form(atom.inner, show)
    if len(atom.inner.terms) > 1:
        inner = f"({inner})"
    text = f"{inner}//{atom.div}"
    # In a product, or after a minus sign, `//` would bind the wrong way.
    return text if bare else f"({text})"


_LEGACY = {"LinForm", "MonoForm", "DivForm"}


def from_repr(text: str | ast.AST) -> PolyForm:
    """Rebuild a form from its `repr`.

    A form's `repr` is a stable text a caller can store (in a name, a cache
    key, a file) and read back. Only `PolyForm` and `Floor` over integers,
    strings and tuples are accepted, so the text is never evaluated as
    code. The spellings of the forms before 0.6.0 (`LinForm`, `MonoForm`
    and `DivForm`) are read too, and give the same size.

    A name `shaperules.dims.fresh` made is `k#1` in the `repr`, with no
    word of the process that made it: read in another process, it is that
    process's `k#1`. A pickle keeps the two apart.

    Args:
        text: The `repr` of a form, or its parsed expression.

    Returns:
        The form, in its one spelling.

    Raises:
        ValueError: When the text is not the `repr` of a form, or a
            product in it multiplies out to more than `MAX_TERMS` terms.
    """
    if isinstance(text, str):
        return _eval_repr(_parse_repr_text(text))
    return _read(text)


def _num(node: ast.AST) -> int:
    if type(node) is ast.Constant and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _num(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError("not an int")


def _str(node: ast.AST) -> str:
    if type(node) is ast.Constant and type(node.value) is str:
        return node.value
    raise ValueError("not a str")


def _items(node: ast.AST) -> list[ast.expr]:
    if not isinstance(node, ast.Tuple):
        raise ValueError("not a tuple")
    return node.elts


def _call(node: ast.AST) -> tuple[str, dict[str, ast.expr]]:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError("not a form")
    if node.args:
        raise ValueError("positional args")
    if any(k.arg is None for k in node.keywords):
        raise ValueError("star kwargs")
    return node.func.id, {k.arg: k.value for k in node.keywords if k.arg is not None}


def _read(node: ast.AST) -> PolyForm:
    kind, kw = _call(node)
    if kind == "PolyForm" and set(kw) == {"terms"}:
        out = ZERO
        for term in _items(kw["terms"]):
            pair = _items(term)
            if len(pair) != 2:
                raise ValueError("not a term")
            value = const(_num(pair[1]))
            for element in _items(pair[0]):
                value = mul(value, _read_atom(element))
                if len(value.terms) > MAX_TERMS:
                    # An atom that is not in its spelling can be a sum, and a product
                    # of sums multiplies out: stop before it does.
                    raise ValueError(f"a form of more than {MAX_TERMS} terms")
            out = add(out, value)
        return out
    if kind in _LEGACY:
        return _read_legacy(kind, kw)
    raise ValueError("unknown form")


def _read_atom(node: ast.AST) -> PolyForm:
    if type(node) is ast.Constant:
        return atom(imported(_str(node)))
    kind, kw = _call(node)
    if kind != "Floor" or set(kw) != {"inner", "div"}:
        raise ValueError("not an atom")
    div = _num(kw["div"])
    if div <= 0:
        raise ValueError("not a divisor")
    return floor_div(_read(kw["inner"]), div)


def _read_legacy(kind: str, kw: dict[str, ast.expr]) -> PolyForm:
    if kind == "LinForm" and set(kw) == {"coeffs", "const"}:
        out = const(_num(kw["const"]))
        for pair in _items(kw["coeffs"]):
            items = _items(pair)
            if len(items) != 2:
                raise ValueError("not a pair")
            out = add(out, scale(atom(_str(items[0])), _num(items[1])))
        return out
    if kind == "MonoForm" and set(kw) == {"coeff", "vars"}:
        out = const(_num(kw["coeff"]))
        for name in _items(kw["vars"]):
            out = mul(out, atom(_str(name)))
        return out
    if kind == "DivForm" and set(kw) == {"inner", "div", "plus"}:
        inner_kind, inner_kw = _call(kw["inner"])
        if inner_kind != "LinForm":
            raise ValueError("not a linear dividend")
        div = _num(kw["div"])
        if div <= 0:
            raise ValueError("not a divisor")
        return add(floor_div(_read_legacy(inner_kind, inner_kw), div), const(_num(kw["plus"])))
    raise ValueError("unknown form")


# Iterative repr parser: avoids CPython's ~200-level parenthesis limit in `ast.parse`
# for deeply nested `Floor(inner=PolyForm(...), div=...)` forms (up to `MAX_DEPTH` and beyond).

_ReprNode = tuple[Any, ...]


_TOK_NAME = 0
_TOK_NUM = 1
_TOK_STR = 2
_TOK_OP = 3


def _tokenize_repr(text: str) -> list[tuple[int, str]]:
    """Tokenize a form `repr` string without CPython's ~200-level paren limit."""
    tokens: list[tuple[int, str]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "(),=+-":
            tokens.append((_TOK_OP, ch))
            i += 1
        elif ch == "'" or ch == '"':
            quote = ch
            j = i + 1
            while j < n:
                c = text[j]
                if c == "\\":
                    j += 2
                elif c == quote:
                    j += 1
                    break
                else:
                    j += 1
            else:
                raise ValueError("not a form")
            tokens.append((_TOK_STR, text[i:j]))
            i = j
        elif ch.isdigit():
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "._"):
                j += 1
            tokens.append((_TOK_NUM, text[i:j]))
            i = j
        elif ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append((_TOK_NAME, text[i:j]))
            i = j
        else:
            raise ValueError("not a form")
    return tokens


def _parse_repr_text(text: str) -> _ReprNode:
    """Parse a form `repr` string iteratively into a tiny tagged tree."""
    tokens = _tokenize_repr(text)
    if not tokens:
        raise ValueError("not a form")

    pos = 0
    count = len(tokens)

    def _expect_op(op: str) -> None:
        nonlocal pos
        if pos >= count or tokens[pos] != (_TOK_OP, op):
            raise ValueError("not a form")
        pos += 1

    # Frame kinds:
    #   ["call", name, kwargs_dict, pending_key]
    #   ["tuple", items_list]
    stack: list[list[Any]] = []
    expect_value = True
    result: _ReprNode | None = None

    while True:
        if expect_value:
            if pos >= count:
                raise ValueError("not a form")
            kind, value = tokens[pos]
            if kind == _TOK_NAME:
                pos += 1
                _expect_op("(")
                if pos < count and tokens[pos] == (_TOK_OP, ")"):
                    pos += 1
                    result = ("call", value, {})
                    expect_value = False
                else:
                    if pos >= count or tokens[pos][0] != _TOK_NAME:
                        raise ValueError("positional args")
                    kw = tokens[pos][1]
                    pos += 1
                    if pos >= count or tokens[pos] != (_TOK_OP, "="):
                        raise ValueError("positional args")
                    pos += 1
                    stack.append(["call", value, {}, kw])
                    expect_value = True
            elif kind == _TOK_OP and value == "(":
                pos += 1
                if pos < count and tokens[pos] == (_TOK_OP, ")"):
                    pos += 1
                    result = ("tuple", [])
                    expect_value = False
                else:
                    stack.append(["tuple", []])
                    expect_value = True
            elif kind == _TOK_OP and value in ("+", "-"):
                sign = 1
                while pos < count and tokens[pos][0] == _TOK_OP and tokens[pos][1] in ("+", "-"):
                    if tokens[pos][1] == "-":
                        sign = -sign
                    pos += 1
                if pos >= count or tokens[pos][0] != _TOK_NUM:
                    raise ValueError("not an int")
                num_text = tokens[pos][1]
                pos += 1
                try:
                    parsed = ast.literal_eval(num_text)
                except (SyntaxError, ValueError) as error:
                    raise ValueError("not an int") from error
                if type(parsed) is not int:
                    raise ValueError("not an int")
                result = ("int", parsed if sign > 0 else -parsed)
                expect_value = False
            elif kind == _TOK_NUM:
                pos += 1
                try:
                    parsed = ast.literal_eval(value)
                except (SyntaxError, ValueError) as error:
                    raise ValueError("not an int") from error
                if type(parsed) is not int:
                    raise ValueError("not an int")
                result = ("int", parsed)
                expect_value = False
            elif kind == _TOK_STR:
                pos += 1
                try:
                    parsed = ast.literal_eval(value)
                except (SyntaxError, ValueError) as error:
                    raise ValueError("not a str") from error
                if type(parsed) is not str:
                    raise ValueError("not a str")
                result = ("str", parsed)
                expect_value = False
            else:
                raise ValueError("not a form")
        else:
            assert result is not None
            if not stack:
                if pos != count:
                    raise ValueError("not a form")
                return result
            frame = stack[-1]
            if frame[0] == "call":
                _, call_name, kwargs, kw = frame
                if kw in kwargs:
                    raise ValueError("duplicate keyword argument")
                kwargs[kw] = result
                if pos >= count or tokens[pos][0] != _TOK_OP:
                    raise ValueError("not a form")
                sep = tokens[pos][1]
                if sep == ")":
                    pos += 1
                    stack.pop()
                    result = ("call", call_name, kwargs)
                    expect_value = False
                elif sep == ",":
                    pos += 1
                    if pos < count and tokens[pos] == (_TOK_OP, ")"):
                        pos += 1
                        stack.pop()
                        result = ("call", call_name, kwargs)
                        expect_value = False
                    else:
                        if pos >= count or tokens[pos][0] != _TOK_NAME:
                            raise ValueError("positional args")
                        next_kw = tokens[pos][1]
                        pos += 1
                        if pos >= count or tokens[pos] != (_TOK_OP, "="):
                            raise ValueError("positional args")
                        pos += 1
                        frame[3] = next_kw
                        expect_value = True
                else:
                    raise ValueError("not a form")
            else:
                assert frame[0] == "tuple"
                items: list[_ReprNode] = frame[1]
                items.append(result)
                if pos >= count or tokens[pos][0] != _TOK_OP:
                    raise ValueError("not a form")
                sep = tokens[pos][1]
                if sep == ")":
                    pos += 1
                    if len(items) == 1:
                        # `(x)` without a trailing comma is not a tuple.
                        raise ValueError("not a tuple")
                    stack.pop()
                    result = ("tuple", items)
                    expect_value = False
                elif sep == ",":
                    pos += 1
                    if pos < count and tokens[pos] == (_TOK_OP, ")"):
                        pos += 1
                        stack.pop()
                        result = ("tuple", items)
                        expect_value = False
                    else:
                        expect_value = True
                else:
                    raise ValueError("not a form")


def _node_int(node: _ReprNode) -> int:
    if node[0] != "int":
        raise ValueError("not an int")
    return int(node[1])


def _node_str(node: _ReprNode) -> str:
    if node[0] != "str":
        raise ValueError("not a str")
    return str(node[1])


def _node_tuple(node: _ReprNode) -> list[_ReprNode]:
    if node[0] != "tuple":
        raise ValueError("not a tuple")
    return list(node[1])


def _eval_repr(root: _ReprNode) -> PolyForm:
    """Evaluate a parsed form tree iteratively into a canonical `PolyForm`."""

    def _enter_poly(node: _ReprNode) -> PolyForm | None:
        if node[0] != "call":
            raise ValueError("not a form")
        kind: str = node[1]
        kw: dict[str, _ReprNode] = node[2]
        if kind == "PolyForm" and set(kw) == {"terms"}:
            term_specs: list[tuple[list[_ReprNode], int]] = []
            for term in _node_tuple(kw["terms"]):
                pair = _node_tuple(term)
                if len(pair) != 2:
                    raise ValueError("not a term")
                term_specs.append((_node_tuple(pair[0]), _node_int(pair[1])))
            if not term_specs:
                return ZERO
            built_terms: list[tuple[list[PolyForm], int]] = [([], coeff) for _, coeff in term_specs]
            todo: list[tuple[int, int, _ReprNode, int]] = []
            for ti, (elems, _) in enumerate(term_specs):
                for elem in elems:
                    if elem[0] == "str":
                        built_terms[ti][0].append(atom(imported(_node_str(elem))))
                    elif elem[0] == "call" and elem[1] == "Floor" and set(elem[2]) == {"inner", "div"}:
                        div = _node_int(elem[2]["div"])
                        if div <= 0:
                            raise ValueError("not a divisor")
                        slot = len(built_terms[ti][0])
                        built_terms[ti][0].append(ZERO)
                        todo.append((ti, slot, elem[2]["inner"], div))
                    else:
                        raise ValueError("not an atom")
            if not todo:
                return _finish_poly(built_terms)
            work.append((built_terms, todo, 0))
            return None
        if kind in _LEGACY:
            return _eval_legacy(kind, kw)
        raise ValueError("unknown form")

    def _finish_poly(built_terms: list[tuple[list[PolyForm], int]]) -> PolyForm:
        out = ZERO
        for atoms_list, coeff in built_terms:
            value = const(coeff)
            for factor in atoms_list:
                value = mul(value, factor)
                if len(value.terms) > MAX_TERMS:
                    raise ValueError(f"a form of more than {MAX_TERMS} terms")
            out = add(out, value)
        return out

    def _eval_legacy(kind: str, kw: dict[str, _ReprNode]) -> PolyForm:
        if kind == "LinForm" and set(kw) == {"coeffs", "const"}:
            out = const(_node_int(kw["const"]))
            for pair in _node_tuple(kw["coeffs"]):
                items = _node_tuple(pair)
                if len(items) != 2:
                    raise ValueError("not a pair")
                out = add(out, scale(atom(_node_str(items[0])), _node_int(items[1])))
            return out
        if kind == "MonoForm" and set(kw) == {"coeff", "vars"}:
            out = const(_node_int(kw["coeff"]))
            for name in _node_tuple(kw["vars"]):
                out = mul(out, atom(_node_str(name)))
            return out
        if kind == "DivForm" and set(kw) == {"inner", "div", "plus"}:
            inner = kw["inner"]
            if inner[0] != "call" or inner[1] != "LinForm":
                raise ValueError("not a linear dividend")
            div = _node_int(kw["div"])
            if div <= 0:
                raise ValueError("not a divisor")
            return add(floor_div(_eval_legacy("LinForm", inner[2]), div), const(_node_int(kw["plus"])))
        raise ValueError("unknown form")

    work: list[tuple[list[tuple[list[PolyForm], int]], list[tuple[int, int, _ReprNode, int]], int]] = []
    top = _enter_poly(root)
    if top is not None:
        return top

    while work:
        built_terms, todo, idx = work[-1]
        if idx >= len(todo):
            finished = _finish_poly(built_terms)
            work.pop()
            if not work:
                return finished
            p_terms, p_todo, p_idx = work[-1]
            p_ti, p_slot, _, p_div = p_todo[p_idx]
            p_terms[p_ti][0][p_slot] = floor_div(finished, p_div)
            work[-1] = (p_terms, p_todo, p_idx + 1)
            continue
        ti, slot, inner_node, div = todo[idx]
        child = _enter_poly(inner_node)
        if child is not None:
            built_terms[ti][0][slot] = floor_div(child, div)
            work[-1] = (built_terms, todo, idx + 1)

    raise AssertionError("unreachable")

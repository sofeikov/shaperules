"""Rules for single functions: `pad`, `diff`, `tile`, `repeat`, `searchsorted`, the `*_like` functions, and found rules.

A found rule is one `find_rule` finds by calling a function on small
shapes and fitting a formula to each axis of the result. It is data, as an
`UfuncTable` is. `register` makes `function_shape` answer from it, and the
package ships rules found for a few NumPy functions that have no
hand-written rule (`function_names`).
"""
from __future__ import annotations

import functools
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from . import forms
from ._assemble import assemble
from .axes import normalize_axis
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Shape,
    ShapeLike,
    Sizes,
    add,
    at_least,
    at_most,
    can_be,
    dim,
    equal,
    fmt,
    fmt_shape,
    mul,
    normalize,
    parse,
    prod,
    ranked,
    sub,
    substitute,
    unequal,
)
from .dims import names as dim_names
from .facts import Facts, uses_facts
from .forms import PolyForm
from .outcome import Known, Outcome, Refused, Unknown, refused
from .reshaping import _concatenate

PadWidth = int | Sequence[int] | Sequence[Sequence[int]]
"""The `pad_width` argument of `pad`: one width, one pair, or one pair per axis."""

PAD_MODES = (
    "constant", "edge", "linear_ramp", "maximum", "mean", "median", "minimum", "reflect", "symmetric", "wrap", "empty",
)
"""The modes of `numpy.pad`."""


@uses_facts
def like(
    shape: ShapeLike | str, new_shape: ShapeLike | str | int | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.zeros_like`, `ones_like`, `empty_like` and `full_like`.

    The operand's shape, or `new_shape` when it is given. The element type
    is the operand's, or `dtype=` when it is given.

    Args:
        shape: The shape of the operand.
        new_shape: The `shape=` argument. An integer is a shape of one axis.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. `Refused`, raising `ValueError`, for a negative size.
    """
    if new_shape is None:
        return Known(ranked(shape))
    wanted = (new_shape,) if isinstance(new_shape, int) else new_shape
    if not isinstance(wanted, str) and any(isinstance(d, int) and d < 0 for d in wanted):
        return refused("negative-size", f"the shape {tuple(wanted)} has a negative size")
    return Known(ranked(wanted))


@uses_facts
def pad(
    shape: ShapeLike | str, pad_width: PadWidth, mode: str = "constant", *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.pad`.

    Each axis grows by the widths before and after it. `pad_width` is read
    as NumPy reads it: one integer for every side, one pair `(before,
    after)` for every axis, or one pair per axis; a sequence of one-element
    sequences gives each axis one width on both sides.

    Every mode but `"constant"` and `"empty"` reads the array, so it
    refuses to pad an axis that holds no element.

    Args:
        shape: The shape of the array.
        pad_width: The widths, non-negative integers.
        mode: The `mode=` argument.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The padded shape. NumPy raises `ValueError` where this answers
        `Refused`: a negative width, widths that do not fit the number of
        axes, or an empty axis padded in a mode that reads the array.

    Example:
        >>> from shaperules import fmt_shape, pad
        >>> fmt_shape(pad(("b", "h", "w"), ((0, 0), (1, 1), (2, 2))).value)
        '(b, h+2, w+4)'
    """
    operand = ranked(shape)
    if mode not in PAD_MODES:
        return Unknown(f"pad: mode {mode!r} is not covered")
    pairs = _pad_pairs(pad_width, len(operand))
    if isinstance(pairs, Refused):
        return pairs
    parts: list[Dim | Outcome[Dim]] = []
    doubt: str | None = None
    for axis, (size, (before, after)) in enumerate(zip(operand, pairs, strict=True)):
        parts.append(add(add(size, before), after))
        if mode in ("constant", "empty") or not (before or after) or not can_be(size, 0):
            continue
        refusal = refused(
            "pad-empty-axis",
            f"pad: axis {axis} of {fmt_shape(operand)} holds no element, and mode {mode!r} reads the array",
            axis=axis,
        )
        if isinstance(size, int):
            return refusal
        doubt = doubt or f"pad: mode {mode!r} refuses to extend axis {axis}, of size {fmt(size)}, when it is 0"
    answer = assemble(parts)
    if doubt is not None and isinstance(answer, Known):
        return Unknown(doubt, answer)
    return answer


@uses_facts
def diff(
    shape: ShapeLike | str,
    n: int = 1,
    axis: int = -1,
    prepend: ShapeLike | str | None = None,
    append: ShapeLike | str | None = None,
    *, facts: Facts | None = None,
) -> Outcome[Shape]:
    """The shape of `numpy.diff`.

    `prepend` and `append` are joined to the array along `axis` first; one
    with no axes counts as one element there. Each of the `n` differences
    then makes that axis one shorter, down to 0.

    Args:
        shape: The shape of the array.
        n: How many times the difference is taken.
        axis: The axis it is taken along.
        prepend: The shape of the `prepend=` values, or None.
        append: The shape of the `append=` values, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. NumPy raises `ValueError` for a negative `n`, an array
        with no axes, or values to join that do not fit, and `AxisError`
        for an axis out of range. With `n` 0 the array comes back as it is.

    Example:
        >>> from shaperules import diff, fmt_shape
        >>> fmt_shape(diff(("m", "n + 2"), n=2).value)
        '(m, n)'
    """
    operand = ranked(shape)
    if n == 0:
        return Known(operand)
    if n < 0:
        return refused("diff-order", f"diff: the order must be non-negative, not {n}")
    if not operand:
        return refused("diff-scalar", "diff: the array has no axes")
    fixed = normalize_axis(axis, len(operand))
    if isinstance(fixed, Refused):
        return fixed
    joined: Outcome[Shape] = Known(operand)
    if prepend is not None or append is not None:
        edge = operand[:fixed] + (1,) + operand[fixed + 1:]
        operands: list[Sizes] = []
        if prepend is not None:
            operands.append(ranked(prepend) or edge)
        operands.append(operand)
        if append is not None:
            operands.append(ranked(append) or edge)
        # torch's diff refuses a `(0,)` it would be given, so the join here is NumPy's whatever the library.
        joined = _concatenate(list(operands), fixed)
    if isinstance(joined, Refused):
        return joined
    if isinstance(joined, Unknown):
        likely = joined.likely
        if isinstance(likely, Known):
            shortened = _shorten(cast(Sizes, likely.value), fixed, n)
            likely = shortened if isinstance(shortened, Known) else shortened.likely  # type: ignore[union-attr]
        return Unknown(joined.reason, likely)
    return _shorten(cast(Sizes, joined.value), fixed, n)


@uses_facts
def tile(shape: ShapeLike | str, reps: int | Sequence[int], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.tile`.

    The array and `reps` are brought to one length by putting 1s in front
    of the shorter, and each size is multiplied by its repetition.

    Args:
        shape: The shape of the array.
        reps: One repetition, or one per axis, counted from the last.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. `Refused`, raising `ValueError`, for a negative
        repetition of an array that holds elements.

    Example:
        >>> from shaperules import fmt_shape, tile
        >>> fmt_shape(tile(("n", 3), (2, 1, 2)).value)
        '(2, n, 6)'
    """
    operand = ranked(shape)
    counts = [operator.index(r) for r in ((reps,) if isinstance(reps, int) else reps)]
    rank = max(len(operand), len(counts))
    operand = (1,) * (rank - len(operand)) + operand
    counts = [1] * (rank - len(counts)) + counts
    out = tuple(mul(size, count) for size, count in zip(operand, counts, strict=True))
    if all(count >= 0 for count in counts):
        return Known(out)
    message = f"tile: a negative repetition in {tuple(counts)}"
    total = prod(operand)
    if at_least(total, 1):
        return refused("negative-size", message)
    # An empty array is only reshaped to the sizes times the repetitions,
    # which is refused where one of them is negative: a negative
    # repetition of a size that is not 0.
    sizes = [size for size, count in zip(operand, counts, strict=True) if count < 0]
    if any(at_least(size, 1) for size in sizes):
        return refused("negative-size", message)
    if all(isinstance(size, int) and size == 0 for size in sizes):
        return Known(out)
    return Unknown(f"{message}: refused unless the array is empty", refused("negative-size", message))


@uses_facts
def repeat(
    shape: ShapeLike | str, repeats: int | Sequence[int], axis: int | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.repeat`.

    With no axis the array is flattened first. An array with no axes counts
    as one of one element. `repeats` is one count for every element, or
    one count per element along the axis, whose sum is the new size.

    Args:
        shape: The shape of the array.
        repeats: One count, or a sequence of counts.
        axis: The axis repeated along, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. NumPy raises `ValueError` for a negative count and for
        a sequence whose length is neither 1 nor the size of the axis, and
        `AxisError` for an axis out of range.

    Example:
        >>> from shaperules import fmt_shape, repeat
        >>> fmt_shape(repeat(("n", 3), 2, axis=0).value)
        '(2*n, 3)'
        >>> fmt_shape(repeat(("n", 3), [1, 2, 3], axis=1).value)
        '(n, 6)'
    """
    operand = ranked(shape)
    if axis is None:
        operand, fixed = (prod(operand),), 0
    else:
        operand = operand or (1,)
        found = normalize_axis(axis, len(operand))
        if isinstance(found, Refused):
            return found
        fixed = found
    counts = [operator.index(r) for r in ((repeats,) if isinstance(repeats, int) else repeats)]
    size = operand[fixed]
    before, after = operand[:fixed], operand[fixed + 1:]
    negative = refused("negative-size", f"repeat: a negative count in {repeats!r}")
    if len(counts) == 1:
        if counts[0] >= 0 or (isinstance(size, int) and size == 0):
            # A count is read once for each element repeated: none for an empty axis.
            return Known(before + (mul(size, counts[0]),) + after)
        if at_least(size, 1):
            return negative
        return Unknown(f"repeat: a negative count, refused unless axis {fixed} is empty", negative)
    if any(count < 0 for count in counts):
        # Refused either way: the counts do not fit the axis, or one is negative.
        return negative
    total = sum(counts)
    if equal(size, len(counts)):
        return Known(before + (total,) + after)
    message = f"repeat: {len(counts)} counts for an axis of size {fmt(size)}"
    if unequal(size, len(counts)):
        return refused("repeat-count", message, sizes=(size, len(counts)))
    return Unknown(message, Known(before + (total,) + after))


@uses_facts
def searchsorted(a: ShapeLike | str, v: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.searchsorted(a, v)`: that of `v`.

    The element type is the index type, `int64`.

    Args:
        a: The shape of the sorted array, which must have one axis.
        v: The shape of the values looked for.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of `v`. `Refused`, raising `ValueError`, when `a` does
        not have exactly one axis.
    """
    sorted_ = ranked(a)
    if len(sorted_) != 1:
        return refused("searchsorted-rank", f"searchsorted: the sorted array {fmt_shape(sorted_)} must have one axis")
    return Known(ranked(v))


def _shorten(shape: Sizes, axis: int, n: int) -> Outcome[Shape]:
    """The shape with one axis `n` shorter, down to 0."""
    size = shape[axis]
    if at_most(size, n):
        length: Dim | Outcome[Dim] = 0
    elif at_least(size, n):
        length = sub(size, n)
    else:
        reason = f"diff: axis {axis}, of size {fmt(size)}, is {fmt(sub(size, n))} long only when it is at least {n}"
        length = Unknown(reason, Known(sub(size, n)))
    return assemble([*shape[:axis], length, *shape[axis + 1:]])


def _pad_pairs(pad_width: PadWidth, rank: int) -> list[tuple[int, int]] | Refused:
    """The widths before and after each axis, read the way NumPy's `pad` reads them."""
    negative = refused("pad-width", f"pad: a negative width in {pad_width!r}")
    if isinstance(pad_width, int):
        rows: list[list[int]] = [[operator.index(pad_width)]]
        shape: tuple[int, ...] = ()
    else:
        items = list(pad_width)
        if not items:
            return refused("pad-width", "pad: pad_width is empty", "TypeError")
        if all(isinstance(item, int) for item in items):
            rows = [[operator.index(item) for item in items]]  # type: ignore[arg-type]
            shape = (len(items),)
        else:
            rows = [[operator.index(x) for x in item] for item in items]  # type: ignore[attr-defined]
            if len({len(row) for row in rows}) != 1:
                return refused("pad-width", f"pad: pad_width {pad_width!r} is not rectangular")
            shape = (len(rows), len(rows[0]))
    flat = [x for row in rows for x in row]
    if any(x < 0 for x in flat):
        return negative
    if len(flat) == 1:
        return [(flat[0], flat[0])] * rank
    if len(flat) == 2 and shape != (2, 1):
        return [(flat[0], flat[1])] * rank
    if len(shape) == 1:
        shape, rows = (1, shape[0]), rows
    count, width = shape
    if count not in (1, rank) or width not in (1, 2):
        return refused("pad-width", f"pad: pad_width {pad_width!r} does not fit an array of {rank} dimensions")
    out = []
    for axis in range(rank):
        row = rows[0 if count == 1 else axis]
        out.append((row[0], row[-1]))
    return out



# Rules found by asking the function.

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_CLASSES = "012+*"


@dataclass(frozen=True)
class FoundRule:
    """A shape rule found by calling a function on small shapes, as `find_rule` finds one.

    It holds only strings, integers and the settings, so a client can store
    its `repr` and build it again without NumPy. Its sizes are named by
    position: the first operand's axes are `a0`, `a1`, ..., the second's
    `b0`, `b1`, ..., and an operand that is an integer and not an array is
    one size, `a`, `b`, ... (`names`).

    A found rule is evidence and not a proof. `function_shape` answers
    from it with `Unknown`, the formula as the likely result.

    Attributes:
        ranks: The number of axes of each operand, or None for an operand
            that is an integer argument, such as the `n` of
            `numpy.triu_indices(n)`.
        results: The shape of each result, a formula per axis over the
            names: `(("a0*b0", "a1*b1"),)` for `numpy.kron`.
        many: Whether the function returns a tuple of arrays, as
            `numpy.meshgrid` does, rather than one.
        settings: The other arguments, held fixed while the rule was
            found, as `(keyword, value)` pairs sorted by keyword.
        same: Sizes that must be equal: `(name, other, exception)`, where
            `name` must equal `other` and the function raises `exception`
            when it does not.
        raises: Where the function raises: `(pattern, exception)`. A
            pattern holds one character per name, in the order of `names`:
            `0` for a size of 0, `1` for 1, `2` for 2 or more, `+` for 1
            or more and `*` for any size. `("0*+", "IndexError")` is: the
            first name 0 and the third at least 1.
    """

    ranks: tuple[int | None, ...]
    results: tuple[tuple[str, ...], ...]
    many: bool = False
    settings: tuple[tuple[str, Any], ...] = ()
    same: tuple[tuple[str, str, str], ...] = ()
    raises: tuple[tuple[str, str], ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the sizes, in order: `a0`, `a1` for an operand of two axes, `a` for an integer."""
        return _rule_names(self.ranks)

    def check(self) -> None:
        """Raise unless the rule is one `function_shape` can answer from.

        Raises:
            ValueError: When a formula is not one, names a size the operands
                do not have, or a pattern does not fit the names.
        """
        names = self.names
        if len(self.ranks) > len(_LETTERS) or any(r is not None and r < 0 for r in self.ranks):
            raise ValueError(f"not the ranks of operands: {self.ranks!r}")
        if not self.many and len(self.results) != 1:
            raise ValueError("a rule of one result has one shape in results")
        for result in self.results:
            for formula in result:
                stray = set(dim_names(parse(formula))) - set(names)
                if stray:
                    raise ValueError(f"the formula {formula!r} names {sorted(stray)}, which are not among {names}")
        for name, other, _ in self.same:
            if name not in names or other not in names or name == other:
                raise ValueError(f"not two of the names {names}: {name!r}, {other!r}")
        for pattern, _ in self.raises:
            if len(pattern) != len(names) or any(ch not in _CLASSES for ch in pattern):
                raise ValueError(f"the pattern {pattern!r} is not one of {_CLASSES!r} per name of {names}")
        dict(self.settings)

    def _at(self, sizes: Sequence[int]) -> tuple[str | None, tuple[tuple[int, ...], ...]]:
        """What the rule says at integer sizes, one per name: the exception, or the shapes."""
        named = dict(zip(self.names, sizes, strict=True))
        for name, other, exception in self.same:
            if named[name] != named[other]:
                return exception, ()
        for pattern, exception in self.raises:
            if all(_in_class(ch, size) for ch, size in zip(pattern, sizes, strict=True)):
                return exception, ()
        return None, tuple(
            tuple(cast(int, substitute(parse(formula), named)) for formula in result) for result in self.results
        )


class RuleNotFound(ValueError):
    """`find_rule` found no rule: no formula fits, or one that fits fails on sizes it was not fitted to."""


def find_rule(
    function: Callable[..., Any],
    ranks: Sequence[int | None],
    *,
    settings: Mapping[str, Any] | None = None,
    dtypes: Sequence[str] | None = None,
) -> FoundRule:
    """Find a shape rule by calling a function on small shapes.

    This needs NumPy, and the function's library: it calls the function on
    arrays of zeros. The search is this:

    1. Every mix of the sizes 0 to 3. Two sizes that are equal wherever the
       function returns must be equal, as the inner sizes of a matrix
       product.
    2. Every mix of the sizes 0 to 11, or a sample of them when there are
       more than four sizes left. Where the function raises is described
       by which sizes are 0, 1, or 2 and more. Each axis of each result is
       fitted with a polynomial of degree 2 at most in the sizes, with
       rational coefficients, plus floored divisions of one size by 2 or 3.
    3. The rule is held to the function at 48 mixes of sizes up to 20, each
       with a size above 11, which the fit never saw.

    Nothing else is in the search: the larger or the smaller of two sizes
    is not, and a function that needs it has no rule found.

    Args:
        function: The function. It is called with one argument per operand,
            positionally, and the settings as keywords.
        ranks: The number of axes of each operand, or None for an operand
            that is a non-negative integer and not an array.
        settings: The other arguments, held fixed: `{"axis": 0}`. The
            values must be hashable, a tuple and not a list, since the
            registry looks rules up by them.
        dtypes: The element type of each array operand, `"float64"` when
            None. An operand of positions, as for `numpy.take`, wants an
            integer type: the arrays hold zeros.

    Returns:
        The rule, for `register`.

    Raises:
        RuleNotFound: When the function raises for every size probed, its
            results change in number or rank with the sizes, where it
            raises is not described by which sizes are 0, 1 or more, no
            formula fits an axis, or the rule fails on the sizes it was
            held to.
        ValueError: When there are more than six sizes.

    Example:
        >>> import numpy as np
        >>> from shaperules import functions
        >>> functions.find_rule(np.kron, (2, 2)).results
        (('a0*b0', 'a1*b1'),)
    """
    from . import _find

    fixed = dict(settings or {})
    kinds = tuple(dtypes) if dtypes is not None else tuple("float64" for r in ranks if r is not None)
    if len(kinds) != sum(r is not None for r in ranks):
        raise ValueError(f"{len(kinds)} element types for {sum(r is not None for r in ranks)} array operands")
    return _find.find(function, tuple(ranks), fixed, kinds)


def register(name: str, rule: FoundRule, replace: bool = False) -> None:
    """Make `function_shape` answer for a function, from a found rule.

    The registry is one for the process. A name holds one rule for each
    mix of ranks and settings. A name is dotted, as
    `"scipy.signal.fftconvolve"`, as the names of `register_ufunc` are.

    Args:
        name: The name to answer under, with at least one dot.
        rule: The rule, from `find_rule` or built again from its `repr`.
        replace: Whether to replace a rule registered under the name for
            the same ranks and settings.

    Raises:
        ValueError: When the name has no dot, a rule is registered for the
            same ranks and settings and `replace` is false, or the rule is
            not one (`FoundRule.check`).

    Example:
        >>> from shaperules import FoundRule, fmt_shape, function_shape, functions
        >>> rule = FoundRule(ranks=(1, 1), results=(("a0+b0-1",),), raises=(("0*", "ValueError"), ("*0", "ValueError")))
        >>> functions.register("mylib.convolve", rule)
        >>> fmt_shape(function_shape("mylib.convolve", ("n",), ("m",)).likely.value)
        '(m+n-1,)'
        >>> functions.unregister("mylib.convolve")
    """
    if "." not in name.strip("."):
        raise ValueError(f"a registered function has a dotted name, such as 'scipy.signal.fftconvolve': {name!r}")
    rule.check()
    held = _REGISTERED.setdefault(name, {})
    key = (rule.ranks, rule.settings)
    if key in held and not replace:
        raise ValueError(f"a rule for {name!r} at these ranks and settings is registered already; pass replace=True")
    held[key] = rule


def unregister(name: str) -> None:
    """Forget every rule registered under a name with `register`.

    Args:
        name: The name.

    Raises:
        KeyError: When no rule is registered under it.
    """
    del _REGISTERED[name]


def function_names() -> tuple[str, ...]:
    """The names `function_shape` answers for: those with a rule shipped, and those registered."""
    return tuple(sorted(set(_shipped()) | set(_REGISTERED)))


def found_rules(name: str) -> tuple[FoundRule, ...]:
    """The rules `function_shape` answers from for a name: shipped, or registered, which win.

    Args:
        name: The name.

    Returns:
        One rule for each mix of ranks and settings, none for a name with no rule.
    """
    rules = {(r.ranks, r.settings): r for r in _shipped().get(name, ())}
    rules.update(_REGISTERED.get(name, {}))
    return tuple(rules.values())


@uses_facts
def function_shape(
    name: str,
    *operands: ShapeLike | str | DimLike,
    settings: Mapping[str, Any] | None = None,
    facts: Facts | None = None,
) -> Outcome[Any]:
    """The shape of a call to a function that has a found rule.

    The rule is the one for the operands' ranks and the settings. Its answer
    is never `Known`: a rule found by calling the function is evidence on
    the sizes it was found and held to, not a proof. It is `Unknown`, with
    as its likely reading the shape the formula gives, or a `Refused` (of
    kind `found`) where the sizes are among those the function raised
    for.

    Args:
        name: The name the rule is shipped or registered under, such as
            `"numpy.kron"`.
        *operands: The shape of each array operand, and a size for an
            operand that is an integer.
        settings: The other arguments of the call. They must be those the
            rule was found with.
        facts: Facts about the names, which the comparisons use.

    Returns:
        `Unknown`, likely the shape of the result, or a tuple of shapes for
        a function that returns several arrays. `Unknown` with no likely
        reading where no rule is found for the name, the ranks or the
        settings.

    Example:
        >>> import shaperules as sr
        >>> sr.fmt_shape(sr.function_shape("numpy.kron", ("n", "m"), (2, 3)).likely.value)
        '(2*n, 3*m)'
        >>> sr.function_shape("numpy.convolve", (0,), (5,)).likely.refusal.raises
        'ValueError'
    """
    wanted = tuple(sorted((settings or {}).items()))
    rules = [rule for rule in found_rules(name) if rule.settings == wanted]
    if not rules:
        if not found_rules(name):
            return Unknown(f"{name} has no rule")
        return Unknown(f"{name} has no rule found for the settings {dict(wanted)!r}")
    for rule in rules:
        sizes = _read_operands(rule.ranks, operands)
        if sizes is not None:
            return _answer(name, rule, sizes)
    return Unknown(f"{name} has no rule found for {len(operands)} operands of these ranks")


def _rule_names(ranks: Sequence[int | None]) -> tuple[str, ...]:
    out: list[str] = []
    for letter, rank in zip(_LETTERS, ranks, strict=False):
        out.extend([letter] if rank is None else [f"{letter}{axis}" for axis in range(rank)])
    return tuple(out)


def _read_operands(ranks: tuple[int | None, ...], operands: Sequence[object]) -> list[Dim] | None:
    """The sizes of the operands, one per name, or None when they do not fit the ranks."""
    if len(operands) != len(ranks):
        return None
    sizes: list[Dim] = []
    for rank, operand in zip(ranks, operands, strict=True):
        if rank is None:
            if isinstance(operand, (tuple, list)):
                return None
            sizes.append(dim(cast(DimLike, operand)))
            continue
        shape = ranked(cast(ShapeLike, operand))
        if len(shape) != rank:
            return None
        sizes.extend(shape)
    return sizes


def _answer(name: str, rule: FoundRule, sizes: list[Dim]) -> Outcome[Any]:
    names = rule.names
    named = dict(zip(names, sizes, strict=True))
    reason = f"{name}: a rule found by calling the function on small sizes, not a proof"
    doubts: list[str] = []
    for first, other, exception in rule.same:
        a, b = named[first], named[other]
        message = f"{name}: {fmt(a)} and {fmt(b)} must be equal"
        if unequal(a, b):
            return Unknown(reason, refused("found", message, exception, sizes=(a, b)))
        if not equal(a, b):
            doubts.append(f"raises {exception} unless {fmt(a)} == {fmt(b)}")
    for pattern, exception in rule.raises:
        held = [_maybe_in_class(ch, size) for ch, size in zip(pattern, sizes, strict=True)]
        if False in held:
            continue
        if all(held):
            where = " and ".join(_class_text(ch, n) for ch, n in zip(pattern, names, strict=True) if ch != "*")
            at = ", ".join(f"{n}={fmt(s)}" for ch, n, s in zip(pattern, names, sizes, strict=True) if ch != "*")
            message = f"{name}: the function raised {exception} where {where}, as at {at}"
            return Unknown(reason, refused("found", message, exception))
        where = " and ".join(_class_text(ch, fmt(s)) for ch, s in zip(pattern, sizes, strict=True) if ch != "*")
        doubts.append(f"raises {exception} where {where}")
    values = {n: s for n, s in named.items() if not isinstance(s, AnyDim)}
    shapes: list[Shape] = []
    for result in rule.results:
        out: list[Dim] = []
        for formula in result:
            form = parse(formula)
            if isinstance(form, int):
                out.append(form)
                continue
            if isinstance(form, AnyDim) or any(n not in values for n in dim_names(form)):
                out.append(ANY)
                continue
            size = normalize(forms.substitute(form, cast(Mapping[str, int | PolyForm], values)))
            if isinstance(size, int) and size < 0:
                return Unknown(f"{reason}; its formula {formula} is negative here")
            out.append(size)
        shapes.append(tuple(out))
    if doubts:
        reason += "; it " + "; it ".join(doubts)
    return Unknown(reason, Known(tuple(shapes) if rule.many else shapes[0]))


def _in_class(ch: str, size: int) -> bool:
    return ch == "*" or (ch == "0" and size == 0) or (ch == "1" and size == 1) or (
        ch == "2" and size >= 2) or (ch == "+" and size >= 1)


def _maybe_in_class(ch: str, size: Dim) -> bool | None:
    """Whether a size is in a class for every assignment (True), for none (False), or for some (None)."""
    if ch == "*":
        return True
    if isinstance(size, int):
        return _in_class(ch, size)
    if isinstance(size, AnyDim):
        return None
    low, high = {"0": (0, 0), "1": (1, 1), "2": (2, None), "+": (1, None)}[ch]
    if at_least(size, low) and (high is None or at_most(size, high)):
        return True
    if (high is not None and at_least(size, high + 1)) or (low > 0 and at_most(size, low - 1)):
        return False
    return None


def _class_text(ch: str, size: str) -> str:
    return size + {"0": " == 0", "1": " == 1", "2": " >= 2", "+": " >= 1"}[ch]


@functools.cache
def _shipped() -> dict[str, tuple[FoundRule, ...]]:
    from . import _found

    return _found.RULES


_REGISTERED: dict[str, dict[tuple[tuple[int | None, ...], tuple[tuple[str, Any], ...]], FoundRule]] = {}

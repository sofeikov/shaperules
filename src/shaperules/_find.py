"""Finding a shape rule by calling the function: the code behind `functions.find_rule`.

The package needs nothing installed. This module imports NumPy only when
it is called, and it is called only by a client that has a function to
ask about, and so has NumPy.

The search, for each axis of each result, is a linear system over a fixed
list of terms: 1, each size, each product of two sizes, and `(x + r)//q`
for each size `x`, `q` in 2 and 3 and `0 <= r < q`. It is solved exactly,
in fractions, with the terms in that order, so that a term further down is
used only where the ones before it do not fit: `m//2 + 1` and not
`m - (m+1)//2 + 1`. Fractions are kept: `(n*n + n)//2` is `n*n/2 + n/2`.
"""
from __future__ import annotations

import itertools
import random
import warnings
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from math import lcm
from typing import Any

from .dims import parse
from .functions import FoundRule, RuleNotFound, _held, _rule_names

MAX_SIZES = 6
"""The most sizes a function's operands may have."""
SMALL = range(4)
"""The sizes every mix of which is probed first."""
FIT_TOP = 11
"""The fit is on sizes 0 to this."""
HOLD_TOP = 20
"""The rule is held to the function on sizes up to this, with at least one above `FIT_TOP`."""
HOLD_POINTS = 48
BUDGET = 4096
"""The most probes of the fit, past which they are a sample."""
DIVISORS = (2, 3)

Answer = tuple[str | None, tuple[tuple[int, ...], ...], bool]
"""What one call gave: the exception's name or None, the shapes of the results, and whether they are a tuple."""


def find(
    function: Callable[..., Any], ranks: tuple[int | None, ...], settings: dict[str, Any], dtypes: tuple[str, ...]
) -> FoundRule:
    names = _rule_names(ranks)
    count = len(names)
    if count > MAX_SIZES:
        raise ValueError(f"the operands have {count} sizes; a rule is found for {MAX_SIZES} at most")
    call = _caller(function, ranks, settings, dtypes)

    # 1. Every mix of small sizes: which sizes must be equal.
    small = {point: call(point) for point in itertools.product(SMALL, repeat=count)}
    returned = [point for point, answer in small.items() if answer[0] is None]
    if not returned:
        example = next(iter(small.items()))
        raise RuleNotFound(f"the function raised for every size probed, {example[1][0]} at {_show(names, example[0])}")
    rep = list(range(count))
    for j in range(count):
        for i in range(j):
            if rep[i] == i and all(p[i] == p[j] for p in returned) and len({p[j] for p in returned}) > 1:
                rep[j] = i
                break
    same: list[tuple[str, str, str]] = []
    for j in range(count):
        if rep[j] == j:
            continue
        others = [(k, rep[k]) for k in range(count) if rep[k] != k and k != j]
        raised = {
            answer[0]
            for point, answer in small.items()
            if point[j] != point[rep[j]] and all(point[k] == point[r] for k, r in others)
        }
        if len(raised) != 1 or None in raised:
            raise RuleNotFound(f"{names[j]} unequal to {names[rep[j]]} raises {sorted(map(str, raised))}")
        same.append((names[j], names[rep[j]], raised.pop() or ""))
    free = [i for i in range(count) if rep[i] == i]
    width = len(free)

    def expand(values: Sequence[int]) -> tuple[int, ...]:
        return tuple(values[free.index(rep[i])] for i in range(count))

    # 2. The fit.
    if (FIT_TOP + 1) ** width <= BUDGET:
        grid: Iterable[tuple[int, ...]] = itertools.product(range(FIT_TOP + 1), repeat=width)
    else:
        draw = random.Random(0)
        grid = sorted(
            set(itertools.product(range(3), repeat=width))
            | {tuple(draw.randint(0, FIT_TOP) for _ in range(width)) for _ in range(BUDGET)}
        )
    fit = {values: call(expand(values)) for values in grid}
    for point, answer in small.items():
        if all(point[i] == point[rep[i]] for i in range(count)):
            fit.setdefault(tuple(point[i] for i in free), answer)
    ok = {values: answer for values, answer in fit.items() if answer[0] is None}
    if not ok:
        raise RuleNotFound("the function raised for every size probed where the sizes that must be equal are")
    forms = {(len(answer[1]), tuple(map(len, answer[1])), answer[2]) for answer in ok.values()}
    if len(forms) != 1:
        raise RuleNotFound(f"the number of results, or their ranks, change with the sizes: {sorted(forms)}")
    _, ranks_out, many = forms.pop()
    raises = _raising(fit, width, [names[i] for i in free])
    patterns = tuple(
        ("".join(pattern[free.index(i)] if i in free else "*" for i in range(count)), exception)
        for pattern, exception in raises
    )
    terms = _terms(width)
    points = list(ok)
    columns = [[value(p) for value, _ in terms] for p in points]
    results: list[tuple[str, ...]] = []
    for index, rank in enumerate(ranks_out):
        axes: list[str] = []
        for axis in range(rank):
            ys = [ok[p][1][index][axis] for p in points]
            coefficients = _solve(columns, ys)
            if coefficients is None:
                raise RuleNotFound(
                    f"no formula fits axis {axis} of result {index}: none of degree 2 at most, "
                    "with floored divisions by 2 and 3"
                )
            _fewest(coefficients, width)
            axes.append(_formula(coefficients, [text([names[i] for i in free]) for _, text in terms]))
        results.append(tuple(axes))
    rule = FoundRule(
        ranks=ranks,
        results=tuple(results),
        many=many,
        settings=tuple(sorted((keyword, _held(value)) for keyword, value in settings.items())),
        same=tuple(same),
        raises=patterns,
    )
    rule.check()
    for values, answer in fit.items():
        _hold(rule, expand(values), answer, "fitted to")
    for point, answer in small.items():
        _hold(rule, point, answer, "fitted to")

    # 3. Sizes the fit never saw.
    draw = random.Random(1)
    for _ in range(HOLD_POINTS if width else 0):
        drawn = [draw.randint(0, HOLD_TOP) for _ in range(width)]
        if max(drawn) <= FIT_TOP:
            drawn[draw.randrange(width)] = draw.randint(FIT_TOP + 1, HOLD_TOP)
        point = expand(drawn)
        _hold(rule, point, call(point), "held to")
    if same:
        for _ in range(HOLD_POINTS // 4):
            point = tuple(draw.randint(0, HOLD_TOP) for _ in range(count))
            _hold(rule, point, call(point), "held to")
    return rule


def _caller(
    function: Callable[..., Any], ranks: tuple[int | None, ...], settings: dict[str, Any], dtypes: tuple[str, ...]
) -> Callable[[tuple[int, ...]], Answer]:
    import numpy as np

    def call(point: tuple[int, ...]) -> Answer:
        operands: list[object] = []
        at = 0
        kinds = iter(dtypes)
        for rank in ranks:
            if rank is None:
                operands.append(point[at])
                at += 1
            else:
                operands.append(np.zeros(point[at:at + rank], dtype=next(kinds)))
                at += rank
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = function(*operands, **settings)
        except Exception as error:
            return type(error).__name__, (), False
        if isinstance(out, (tuple, list)):
            return None, tuple(tuple(int(s) for s in np.shape(x)) for x in out), True
        return None, (tuple(int(s) for s in np.shape(out)),), False

    return call


def _hold(rule: FoundRule, point: tuple[int, ...], answer: Answer, how: str) -> None:
    """Raise `RuleNotFound` unless the rule says at the sizes what the function did."""
    try:
        exception, shapes = rule._at(point)
    except ValueError:
        exception, shapes = "a negative size", ()
    if answer[0] is not None and exception is not None:
        if answer[0] == exception or sum(point[rule.names.index(a)] != point[rule.names.index(b)]
                                         for a, b, _ in rule.same) > 1:
            return
    elif answer[0] is None and exception is None and shapes == answer[1]:
        return
    said = f"raises {exception}" if exception is not None else _shapes(shapes, rule.many)
    did = f"raises {answer[0]}" if answer[0] is not None else _shapes(answer[1], answer[2])
    raise RuleNotFound(
        f"the rule found, {_shapes_text(rule)}, fails at sizes it was {how}: "
        f"at {_show(rule.names, point)} it says the call {said}, and the call {did}"
    )


def _raising(fit: dict[tuple[int, ...], Answer], width: int, names: list[str]) -> list[tuple[str, str]]:
    """Where the function raises, as patterns over the sizes by class: 0, 1, or 2 and more."""
    classes: dict[str, set[str | None]] = {}
    examples: dict[tuple[str, str | None], tuple[int, ...]] = {}
    for values, answer in fit.items():
        key = "".join(_class(v) for v in values)
        classes.setdefault(key, set()).add(answer[0])
        examples.setdefault((key, answer[0]), values)
    for key, seen in classes.items():
        if len(seen) > 1:
            a, b = sorted(seen, key=str)[:2]
            raise RuleNotFound(
                "where the function raises is not told by which sizes are 0, 1, or 2 and more: "
                f"{_describe(a)} at {_show(names, examples[key, a])} "
                f"and {_describe(b)} at {_show(names, examples[key, b])}"
            )
    raising = {key: seen.pop() for key, seen in classes.items() if None not in seen}
    out: list[tuple[str, str]] = []
    for exception in sorted({e for e in raising.values() if e is not None}):
        cells = {key for key, e in raising.items() if e == exception}
        valid = [
            pattern
            for pattern in map("".join, itertools.product("012+*", repeat=width))
            if all(cell in cells for cell in _cells(pattern))
        ]
        prime = [p for p in valid if not any(q != p and _covers(q, p) for q in valid)]
        left = set(cells)
        while left:
            best = max(prime, key=lambda p: (len(left & set(_cells(p))), p.count("*"), p.count("+")))
            out.append((best, exception))
            left -= set(_cells(best))
    return sorted(out)


def _class(size: int) -> str:
    return "0" if size == 0 else "1" if size == 1 else "2"


def _cells(pattern: str) -> Iterable[str]:
    options = {"0": "0", "1": "1", "2": "2", "+": "12", "*": "012"}
    return map("".join, itertools.product(*(options[ch] for ch in pattern)))


def _covers(wide: str, narrow: str) -> bool:
    return set(_cells(narrow)) <= set(_cells(wide))


Term = tuple[Callable[[tuple[int, ...]], int], Callable[[list[str]], str]]


def _terms(width: int) -> list[Term]:
    """The terms a formula is a sum of, in the order they are preferred."""
    terms: list[Term] = [(lambda p: 1, lambda n: "1")]
    for i in range(width):
        terms.append((lambda p, i=i: p[i], lambda n, i=i: n[i]))  # type: ignore[misc]
    for i, j in itertools.combinations_with_replacement(range(width), 2):
        terms.append((lambda p, i=i, j=j: p[i] * p[j], lambda n, i=i, j=j: f"{n[i]}*{n[j]}"))  # type: ignore[misc]
    for q in DIVISORS:
        for i in range(width):
            for r in range(q):
                terms.append((
                    lambda p, i=i, q=q, r=r: (p[i] + r) // q,  # type: ignore[misc]
                    lambda n, i=i, q=q, r=r: f"({n[i]}+{r})//{q}" if r else f"{n[i]}//{q}",  # type: ignore[misc]
                ))
    return terms


def _fewest(coefficients: list[Fraction], width: int) -> None:
    """Spell a sum with as few terms as it can take, in place.

    For each size `x` and divisor `q` the terms `(x + r)//q` add up to `x`,
    so any multiple of their sum less `x` can be added. The elimination
    leaves the last of them out: `(n+2)//3` comes out as `n - n//3 -
    (n+1)//3`, and is spelled back here.
    """
    start = 1 + width + width * (width + 1) // 2
    for q in DIVISORS:
        for i in range(width):
            floors = list(range(start, start + q))
            start += q
            group = [1 + i, *floors]
            signs = [-1] + [1] * q

            def count(t: Fraction, group: list[int] = group, signs: list[int] = signs) -> int:
                return sum(1 for k, sign in zip(group, signs, strict=True) if coefficients[k] + sign * t)

            options = [Fraction(0)] + [-coefficients[k] * sign for k, sign in zip(group, signs, strict=True)]
            best = min(options, key=count)
            if count(best) < count(Fraction(0)):
                for k, sign in zip(group, signs, strict=True):
                    coefficients[k] += sign * best


def _solve(columns: list[list[int]], ys: list[int]) -> list[Fraction] | None:
    """The coefficients of the terms that give every `ys`, the earlier terms preferred, or None."""
    order = list(range(len(ys)))
    random.Random(2).shuffle(order)
    take = order[: 2 * len(columns[0]) + 16]
    for _ in range(12):
        coefficients = _reduce([columns[k] for k in take], [ys[k] for k in take])
        if coefficients is None:
            return None
        wrong = [k for k in order if sum(c * x for c, x in zip(coefficients, columns[k], strict=True) if c) != ys[k]]
        if not wrong:
            return coefficients
        take += wrong[:16]
    return None


def _reduce(rows: list[list[int]], ys: list[int]) -> list[Fraction] | None:
    """Gauss-Jordan elimination in fractions, the leftmost columns as pivots, the free ones 0."""
    width = len(rows[0])
    matrix = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(rows, ys, strict=True)]
    pivots: list[int] = []
    top = 0
    for column in range(width):
        found = next((i for i in range(top, len(matrix)) if matrix[i][column]), None)
        if found is None:
            continue
        matrix[top], matrix[found] = matrix[found], matrix[top]
        lead = matrix[top][column]
        matrix[top] = [x / lead for x in matrix[top]]
        for i, row in enumerate(matrix):
            if i != top and row[column]:
                factor = row[column]
                matrix[i] = [a - factor * b for a, b in zip(row, matrix[top], strict=True)]
        pivots.append(column)
        top += 1
        if top == len(matrix):
            break
    if any(row[width] for row in matrix[top:]):
        return None
    out = [Fraction(0)] * width
    for at, column in enumerate(pivots):
        out[column] = matrix[at][width]
    return out


def _formula(coefficients: list[Fraction], texts: list[str]) -> str:
    """The formula of a sum of terms, in its one spelling."""
    scale = lcm(*(c.denominator for c in coefficients))
    parts = []
    for c, text in zip(coefficients, texts, strict=True):
        whole = int(c * scale)
        if whole:
            # A floored division is a term of its own: 3*((n+1)//2), not 3*(n+1)//2, which is (3*(n+1))//2.
            parts.append(str(whole) if text == "1" else f"{whole}*({text})" if "//" in text else f"{whole}*{text}")
    body = "+".join(parts).replace("+-", "-") or "0"
    from .dims import fmt

    return fmt(parse(body if scale == 1 else f"({body})//{scale}"))


def _show(names: Sequence[str], values: Sequence[int]) -> str:
    return ", ".join(f"{n}={v}" for n, v in zip(names, values, strict=True)) or "no sizes"


def _describe(exception: str | None) -> str:
    return "returns" if exception is None else f"raises {exception}"


def _shapes(shapes: tuple[tuple[int, ...], ...], many: bool) -> str:
    text = ", ".join(str(s) for s in shapes)
    return f"returns ({text})" if many else f"returns {text}"


def _shapes_text(rule: FoundRule) -> str:
    shapes = ["(" + ", ".join(r) + ("," if len(r) == 1 else "") + ")" for r in rule.results]
    return ", ".join(shapes)

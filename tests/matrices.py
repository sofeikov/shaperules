"""What the two matrices share: the spellings of an argument and the comparison of a rule's answer with NumPy's.

`tests/test_argument_matrix.py` gives every argument slot of the NumPy rules each spelling of `spellings`, and
`tests/test_fault_pairs.py` builds calls with two faults. Both hold the rule's answer to the real NumPy call with
`compare`, and both keep the cases that fail today in a table of known failures, each with its issue: a family of
cases is one pattern, `fnmatch`-style, over the case's name. A pattern that matches no failure under the NumPy it
applies to fails the test, so a fix must remove its line.
"""
from __future__ import annotations

import enum
import fnmatch
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np

import shaperules as sr

VERSION = tuple(int(part) for part in np.__version__.split(".")[:2])
"""The NumPy under test, as (major, minor)."""
NEWEST = VERSION >= (2, 5)
"""The rules answer as the newest NumPy: an `Unknown`'s likely reading is held only against it."""

BIG = 2**16
"""A size from here makes NumPy allocate a large array where the result has elements: such a spelling is given
only where the result is empty or a view, or NumPy refuses the value before it allocates."""


class OnlyIndex:
    """An integer only through `__index__`: NumPy's C code reads it, and its Python code cannot compute with it."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value

    def __repr__(self) -> str:
        return f"OnlyIndex({self.value})"


class MyInt(int):
    """A subclass of `int`, which NumPy reads by its value."""

    def __repr__(self) -> str:
        return f"MyInt({int(self)})"


class OnlyInt:
    """A number only through `__int__`, which NumPy's `int()` conversions read and `operator.index` does not."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __int__(self) -> int:
        return self.value

    def __repr__(self) -> str:
        return f"OnlyInt({self.value})"


class Small(enum.IntEnum):
    """`IntEnum` members, which are ints."""

    MINUS_TWO = -2
    MINUS_ONE = -1
    ZERO = 0
    ONE = 1
    TWO = 2
    THREE = 3
    SIX = 6


@dataclass(frozen=True)
class Spelling:
    """One way to write an argument: `make` builds a fresh value, `big` marks a size NumPy may allocate for."""

    name: str
    make: Callable[[], Any]
    big: bool = False


INT_TYPES = (np.int8, np.int16, np.int32, np.int64, np.intp, np.uint8, np.uint16, np.uint32, np.uint64)


def _fits(kind: type[np.integer[Any]], value: int) -> bool:
    info = np.iinfo(kind)
    return int(info.min) <= value <= int(info.max)


def _of(value: int) -> Iterator[Spelling]:
    """The spellings of one small integer `value`."""
    v = value
    yield Spelling(f"int {v}", lambda: v)
    for kind in INT_TYPES:
        if _fits(kind, v):
            yield Spelling(f"np.{kind.__name__}({v})", lambda kind=kind: kind(v))
    yield Spelling(f"MyInt({v})", lambda: MyInt(v))
    if v in Small._value2member_map_:
        yield Spelling(f"IntEnum {v}", lambda: Small(v))
    yield Spelling(f"OnlyIndex({v})", lambda: OnlyIndex(v))
    yield Spelling(f"OnlyInt({v})", lambda: OnlyInt(v))
    if v in (0, 1):
        yield Spelling(f"{bool(v)}", lambda: bool(v))
        yield Spelling(f"np.{bool(v)}_", lambda: np.bool_(v))
        yield Spelling(f"np.array({bool(v)})", lambda: np.array(bool(v)))
        yield Spelling(f"np.array([{bool(v)}])", lambda: np.array([bool(v)]))
    yield Spelling(f"np.array({v})", lambda: np.array(v))
    yield Spelling(f"np.array([{v}])", lambda: np.array([v]))
    yield Spelling(f"np.array([[{v}]])", lambda: np.array([[v]]))
    yield Spelling(f"np.array({v}, object)", lambda: np.array(v, object))
    yield Spelling(f"np.array([{v}], object)", lambda: np.array([v], object))
    yield Spelling(f"np.array({v}.0)", lambda: np.array(float(v)))
    yield Spelling(f"np.array([{v}.0])", lambda: np.array([float(v)]))
    if v >= 0:
        yield Spelling(f"np.array({v}, uint64)", lambda: np.array(v, np.uint64))
        yield Spelling(f"np.array([{v}], uint64)", lambda: np.array([v], np.uint64))
    yield Spelling(f"float {v}.0", lambda: float(v))
    yield Spelling(f"float {v}.5", lambda: v + 0.5)
    yield Spelling(f"np.float64({v})", lambda: np.float64(v))
    yield Spelling(f"np.float32({v})", lambda: np.float32(v))
    yield Spelling(f"complex {v}", lambda: complex(v))
    yield Spelling(f"Fraction({v})", lambda: Fraction(v))
    yield Spelling(f"Decimal({v})", lambda: Decimal(v))
    yield Spelling(f"str {v!r}", lambda: str(v))
    yield Spelling(f"bytes {str(v).encode()!r}", lambda: str(v).encode())
    yield Spelling(f"bytearray {str(v).encode()!r}", lambda: bytearray(str(v).encode()))
    if 0 <= v < 256:
        yield Spelling(f"bytes([{v}])", lambda: bytes([v]))
    yield Spelling(f"({v},)", lambda: (v,))
    yield Spelling(f"[{v}]", lambda: [v])
    yield Spelling(f"range({v}, {v + 1})", lambda: range(v, v + 1))
    yield Spelling(f"{{{v}}}", lambda: {v})
    yield Spelling(f"frozenset({{{v}}})", lambda: frozenset({v}))
    yield Spelling(f"{{{v}: None}}.keys()", lambda: {v: None}.keys())
    yield Spelling(f"({v}, np.int64({v}))", lambda: (v, np.int64(v)))
    yield Spelling(f"[np.uint64({v})]", lambda: [np.uint64(v)] if v >= 0 else [np.int64(v)])
    yield Spelling(f"(OnlyIndex({v}),)", lambda: (OnlyIndex(v),))
    if v in (0, 1):
        yield Spelling(f"(np.{bool(v)}_,)", lambda: (np.bool_(v),))


LIMITS = (
    2**31 - 1, 2**31, 2**32, 2**63 - 1, 2**63, 2**64 - 1, 2**64, 2**70,
    -(2**31), -(2**31) - 1, -(2**63), -(2**63) - 1, -(2**64),
)
"""The edges of a C int, an intp and a uint64, and past them."""


def _limit(value: int) -> Iterator[Spelling]:
    v = value
    big = abs(v) >= BIG
    yield Spelling(f"int {v}", lambda: v, big)
    for kind in (np.int32, np.uint32, np.int64, np.uint64):
        if _fits(kind, v):
            yield Spelling(f"np.{kind.__name__}({v})", lambda kind=kind: kind(v), big)
    yield Spelling(f"MyInt({v})", lambda: MyInt(v), big)
    yield Spelling(f"OnlyIndex({v})", lambda: OnlyIndex(v), big)
    yield Spelling(f"np.array({v})", lambda: np.array(v), big)
    yield Spelling(f"np.array([{v}])", lambda: np.array([v]), big)
    yield Spelling(f"float {v}", lambda: float(v), big)
    yield Spelling(f"({v},)", lambda: (v,), big)
    yield Spelling(f"[{v}]", lambda: [v], big)


FIXED: tuple[Spelling, ...] = (
    Spelling("None", lambda: None),
    Spelling("str ''", lambda: ""),
    Spelling("str 'a'", lambda: "a"),
    Spelling("bytes b''", lambda: b""),
    Spelling("bytes b'x'", lambda: b"x"),
    Spelling("[]", lambda: []),
    Spelling("()", lambda: ()),
    Spelling("range(0)", lambda: range(0)),
    Spelling("set()", lambda: set()),
    Spelling("{}.keys()", lambda: {}.keys()),
    Spelling("np.array([])", lambda: np.array([])),
    Spelling("np.array([], int)", lambda: np.array([], np.int64)),
    Spelling("np.array([], uint64)", lambda: np.array([], np.uint64)),
    Spelling("np.array([], bool)", lambda: np.array([], bool)),
    Spelling("object()", lambda: object()),
    Spelling("nan", lambda: float("nan")),
    Spelling("inf", lambda: float("inf"), True),
    Spelling("-inf", lambda: float("-inf")),
    Spelling("1e300", lambda: 1e300, True),
    Spelling("[[]]", lambda: [[]]),
    Spelling("[None]", lambda: [None]),
    Spelling("(1.5,)", lambda: (1.5,)),
    Spelling("('1',)", lambda: ("1",)),
    Spelling("[b'1']", lambda: [b"1"]),
    Spelling("[[1]]", lambda: [[1]]),
    Spelling("[True, False]", lambda: [True, False]),
    Spelling("np.array([True, False])", lambda: np.array([True, False])),
)


def spellings(values: Iterable[int], limits: bool = True) -> tuple[Spelling, ...]:
    """The spellings of each small value in `values`, then the limits and the spellings of no integer."""
    out: dict[str, Spelling] = {}
    for value in values:
        for spelling in _of(value):
            out.setdefault(spelling.name, spelling)
    if limits:
        for value in LIMITS:
            for spelling in _limit(value):
                out.setdefault(spelling.name, spelling)
    for spelling in FIXED:
        out.setdefault(spelling.name, spelling)
    return tuple(out.values())


def shaped(sizes: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """An array of shape `sizes`, a view of one element: NumPy allocates nothing for it."""
    return np.broadcast_to(np.zeros(()), sizes)


def as_shape(answer: object) -> object:
    """Axes as the shape `axis + 1` for each, to hold `normalize_axis` and `normalize_axes` as shapes."""
    if isinstance(answer, int):
        return sr.Known((answer + 1,))
    if isinstance(answer, tuple):
        return sr.Known(tuple(axis + 1 for axis in answer))
    return answer


def numpy_answer(call: Callable[[], Any]) -> tuple[int, ...] | BaseException:
    """The shape NumPy gives, or the exception it raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return tuple(int(size) for size in np.shape(call()))
        except Exception as error:  # noqa: BLE001 - every class NumPy raises is an answer
            return error


def _names(error: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(error).__mro__}


def shown(answer: object) -> str:
    if isinstance(answer, BaseException):
        return f"{type(answer).__name__}({str(answer)[:90]!r})"
    if isinstance(answer, sr.Refused):
        return f"Refused({answer.refusal.kind}, {answer.refusal.raises})"
    if isinstance(answer, sr.Unknown):
        return f"Unknown(likely={shown(answer.likely)})"
    return repr(answer)


def rule_answer(rule: Callable[[], Any]) -> Any:
    """The rule's answer, or the exception it raised from inside."""
    with warnings.catch_warnings():
        # NumPy's warnings for what a rule does with an argument, such as the truth of an empty array.
        warnings.simplefilter("ignore")
        try:
            return rule()
        except Exception as error:  # noqa: BLE001 - a rule that raises is held to NumPy too
            return error


def unsupported(answer: Any) -> str | None:
    """Why the rule's answer to a form it does not support is not `UnsupportedArgument`, or None where it is (#186)."""
    if isinstance(answer, sr.UnsupportedArgument):
        return None
    return f"a form the rules do not support, answered {shown(answer)} rather than refused with UnsupportedArgument"


def compare(answer: Any, real: tuple[int, ...] | BaseException) -> str | None:
    """Why the rule's answer is not NumPy's, or None where it is.

    `Known` must be NumPy's shape and `Refused` NumPy's class. An `Unknown` claims nothing, except through its likely
    reading, held against the newest NumPy only. A rule raises `TypeError` or `ValueError` itself where the question
    is malformed (docs/guide/answers.md): a size that is negative, an axis that is not an integer, an index item that
    is not an index. That is allowed where NumPy raises too. A rule that raises where NumPy answers, or raises any
    other class, fails.
    """
    if isinstance(answer, sr.UnsupportedArgument):
        return f"a form the rules support refused: {shown(answer)}; NumPy {shown(real)}"
    if isinstance(answer, BaseException):
        if isinstance(real, BaseException) and type(answer) in (TypeError, ValueError):
            return None
        return f"the rule raises {shown(answer)}; NumPy {shown(real)}"
    claimed = answer
    if isinstance(answer, sr.Unknown):
        if answer.likely is None or not NEWEST:
            return None
        claimed = answer.likely
    if isinstance(claimed, sr.Known):
        if isinstance(real, ValueError) and str(real).startswith(("array is too big", "iterator is too large")):
            # NumPy's limit on the size of an array, which the module functions leave to `max_size` by design.
            return None
        if isinstance(real, BaseException):
            return f"{shown(answer)}; NumPy raises {shown(real)}"
        if claimed.value != real:
            return f"{shown(answer)}; NumPy gives {real}"
        return None
    if isinstance(claimed, sr.Refused):
        if not isinstance(real, BaseException):
            return f"{shown(answer)}; NumPy gives {real}"
        if claimed.refusal.raises not in _names(real):
            return f"{shown(answer)}; NumPy raises {shown(real)}"
        return None
    return f"the rule returns {answer!r}"


@dataclass(frozen=True)
class Known_:
    """A family of failing cases: `rule` exactly, `pattern` over the rest of the case's name, and its issue.

    `numpy` is the NumPy versions it fails under: "all", or a range of minor versions such as "2.1-2.3", "-2.2" (up
    to 2.2) or "2.5-" (from 2.5), each end included. Under those versions a strict family must match a failure, so a
    fix that removes the family fails the test until the line goes.
    """

    rule: str
    pattern: str
    issue: str
    numpy: str = "all"
    strict: bool = True
    why: str = "*"
    """A pattern over the reason the case fails, for a family named by what the rule does rather than the case."""
    """Whether the family must match a failure; not for a documented difference written for many rules at once."""

    def applies(self) -> bool:
        if self.numpy == "all":
            return True
        low, high = (tuple(int(part) for part in end.split(".")) if end else None for end in self.numpy.split("-"))
        return (low is None or VERSION >= low) and (high is None or VERSION <= high)

    def matches(self, rule: str, case: str, why: str = "") -> bool:
        return (
            rule == self.rule and self.applies() and fnmatch.fnmatchcase(case, self.pattern)
            and fnmatch.fnmatchcase(why, self.why)
        )


def held(rule: str, failures: dict[str, str], known: Iterable[Known_]) -> None:
    """Fail on a case no known family covers, and on a family of `rule` that covers no failure."""
    families = [family for family in known if family.rule == rule and family.applies()]
    unexplained = {
        case: why for case, why in failures.items() if not any(f.matches(rule, case, why) for f in families)
    }
    stale = [f for f in families if f.strict and not any(f.matches(rule, *failure) for failure in failures.items())]
    lines = [f"{case}: {why}" for case, why in sorted(unexplained.items())]
    lines += [f"no longer fails, remove it: {f.pattern!r} ({f.issue})" for f in stale]
    assert not lines, f"{rule}: {len(unexplained)} cases fail, {len(stale)} known families pass\n" + "\n".join(lines)

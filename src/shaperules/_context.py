"""What a rule reads that is not in its arguments: the facts it was given, and the library it answers for.

A rule given `facts=` sets them here for the length of the call, and
`dims.at_least`, `at_most`, `can_be`, `equal`, `unequal` and `bounds` read
them. The answer still depends only on the rule's arguments: nothing is
left set once the rule returns.

`LIBRARY` is the library the rules answer for, NumPy unless a caller sets
another. A rule reads it once, at its top, with `current()`, and passes
what it needs to its helpers. The cases of an `Unknown` are written after
the rule has returned, so what writes them is given the library's
decisions when the rule makes it and never reads `LIBRARY` itself.
"""
from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Generic, ParamSpec, TypeVar

from ._libraries import NUMPY, Library

if TYPE_CHECKING:
    from .facts import Facts

_P = ParamSpec("_P")
_R = TypeVar("_R")

ACTIVE: ContextVar[Facts | None] = ContextVar("shaperules_facts", default=None)

LIBRARY: ContextVar[Library] = ContextVar("shaperules_library", default=NUMPY)

_LAYOUT_Z3_COST = 4
"""Work units charged per Z3 query attempted during layout case expansion (before cache lookup)."""

_WALK_LAYOUT_BUDGET = 3072
"""Total layout-case work units shared across all view steps of one `requires(..., no_copy=True)` walk."""

_ADAPTER_LAYOUT_BUDGET = 4096
"""Total layout-case work units shared across all view proofs of one `synthesize_adapter` call."""


class RanOut(Exception):
    """Raised by what writes a piece when its cases or work exceed the budget: the message is the reason."""


class LayoutBudget:
    """Deterministic work budget shared across layout case expansions in a walk or adapter search."""

    __slots__ = ("left", "parent", "reason")

    def __init__(self, limit: int, reason: str, parent: LayoutBudget | None = None) -> None:
        self.left = limit
        self.parent = parent
        self.reason = reason

    def exhausted(self) -> bool:
        return self.left < 0 or (self.parent is not None and self.parent.exhausted())

    def take(self, cost: int = 1) -> None:
        if self.parent is not None:
            self.parent.take(cost)
        self.left -= cost
        if self.left < 0:
            raise RanOut(self.reason)


class BudgetMeter(LayoutBudget):
    """Measures layout budget units spent by a call while still enforcing any active parent budget."""

    __slots__ = ("spent",)

    def __init__(self, parent: LayoutBudget | None = None) -> None:
        super().__init__(0, "", parent=parent)
        self.spent = 0

    def exhausted(self) -> bool:
        return self.parent is not None and self.parent.exhausted()

    def take(self, cost: int = 1) -> None:
        if self.parent is not None:
            self.parent.take(cost)
        self.spent += cost


class _MeteredCache(Generic[_P, _R]):
    """LRU cache that enforces any active `LAYOUT_BUDGET` on misses and replays recorded cost on hits."""

    __slots__ = ("_cached", "_clear", "_info", "_state", "__wrapped__")

    def __init__(self, fn: Callable[_P, _R], maxsize: int | None) -> None:
        state = threading.local()
        self._state = state
        self.__wrapped__ = fn

        @functools.lru_cache(maxsize=maxsize)
        def cached(*args: _P.args, **kwargs: _P.kwargs) -> tuple[_R, int]:
            state.missed = True
            meter = BudgetMeter(LAYOUT_BUDGET.get())
            token = LAYOUT_BUDGET.set(meter)
            try:
                out = fn(*args, **kwargs)
            finally:
                LAYOUT_BUDGET.reset(token)
            return out, meter.spent

        self._cached: Callable[..., tuple[_R, int]] = cached
        self._clear = cached.cache_clear
        self._info = cached.cache_info

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        state = self._state
        prev = getattr(state, "missed", False)
        state.missed = False
        try:
            out, cost = self._cached(*args, **kwargs)
            missed = state.missed
        finally:
            state.missed = prev
        if not missed and cost:
            charge_layout(cost)
        return out

    def cache_clear(self) -> None:
        self._clear()

    def cache_info(self) -> functools._CacheInfo:
        return self._info()


def metered_cache(maxsize: int | None = 128) -> Callable[[Callable[_P, _R]], _MeteredCache[_P, _R]]:
    """Memoize `fn` while enforcing `LAYOUT_BUDGET` on cold misses and replaying its cost on warm hits."""

    def decorator(fn: Callable[_P, _R]) -> _MeteredCache[_P, _R]:
        return _MeteredCache(fn, maxsize)

    return decorator


LAYOUT_BUDGET: ContextVar[LayoutBudget | None] = ContextVar("shaperules_layout_budget", default=None)


def charge_layout(cost: int = 1) -> None:
    """Debit the active layout-case budget, if one is set, raising `RanOut` when it is spent."""
    budget = LAYOUT_BUDGET.get()
    if budget is not None:
        budget.take(cost)


def current() -> Library:
    """The library the rules answer for: NumPy unless a caller set another."""
    return LIBRARY.get()

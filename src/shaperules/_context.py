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

from contextvars import ContextVar
from typing import TYPE_CHECKING

from ._libraries import NUMPY, Library

if TYPE_CHECKING:
    from .facts import Facts

ACTIVE: ContextVar[Facts | None] = ContextVar("shaperules_facts", default=None)

LIBRARY: ContextVar[Library] = ContextVar("shaperules_library", default=NUMPY)


def current() -> Library:
    """The library the rules answer for: NumPy unless a caller set another."""
    return LIBRARY.get()

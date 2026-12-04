"""The facts a rule was given, for the size checks it calls to read.

A rule given `facts=` sets them here for the length of the call, and
`dims.at_least`, `at_most`, `can_be`, `equal`, `unequal` and `bounds` read
them. The answer still depends only on the rule's arguments: nothing is
left set once the rule returns.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .facts import Facts

ACTIVE: ContextVar[Facts | None] = ContextVar("shaperules_facts", default=None)

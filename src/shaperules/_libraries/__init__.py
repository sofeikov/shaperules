"""The libraries the rules answer for, each as one frozen profile of decisions.

`records` is the contract, `numpy` the first profile. The rules reach the
current library through `_context.LIBRARY`. See
`docs/internals/other-libraries-design.md`, Part 2.
"""
from __future__ import annotations

from .numpy import NUMPY
from .records import Library

__all__ = ["NUMPY", "Library"]

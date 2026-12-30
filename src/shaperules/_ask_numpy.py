"""Asking an installed NumPy what a ufunc returns: the code behind `dtypes.ufunc_table`.

The package needs nothing installed. This module imports NumPy only when
it is called, and it is called only by a client that has a ufunc to ask
about, and so has NumPy. The cells are those `tools/generate_tables.py`
writes for NumPy's own ufuncs; a test holds the two to each other.
"""
from __future__ import annotations

import itertools
import warnings
from typing import Any

from . import _tables

REFUSED = "!"
OTHER = "#"
_WEAK = {"py:int": 1, "py:float": 1.0, "py:complex": 1j}


def operand(name: str) -> object:
    """The value that stands for an input: a one-element array, or a Python number."""
    import numpy as np

    if name in _WEAK:
        return _WEAK[name]
    return np.ones(1, dtype=name)


def cell(function: Any, args: tuple[object, ...], nout: int) -> str:
    """The result types of one call, one character per output, whatever the caller's `np.errstate` is."""
    import numpy as np

    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            result = function(*args)
    except TypeError:
        return REFUSED * nout
    except Exception:
        return OTHER * nout
    outputs = result if isinstance(result, tuple) else (result,)
    if not all(isinstance(out, (np.generic, np.ndarray)) for out in outputs):
        # An object loop, as `np.frompyfunc` makes, gives back plain Python objects for Python numbers
        # alone, whose type follows the value: `np.asarray` would read one call's as the type of all.
        return OTHER * nout
    return "".join(_tables.CODES.get(np.asarray(out).dtype.name, OTHER) for out in outputs)


def call_cells(ufunc: Any) -> str:
    """The cells of every mix of the inputs, the first input varying slowest."""
    operands = {name: operand(name) for name in _tables.INPUTS}
    return "".join(
        cell(ufunc, tuple(operands[name] for name in names), ufunc.nout)
        for names in itertools.product(_tables.INPUTS, repeat=ufunc.nin)
    )


def method_cells(ufunc: Any) -> str:
    """The result type of `reduce`, `accumulate` and `reduceat`, by the array's element type.

    Where the three do not agree the cell is `#`, so that nothing is
    claimed for all of them.
    """
    import numpy as np

    out = []
    for dtype in _tables.CODES:
        array = np.ones(2, dtype=dtype)
        found = {
            cell(ufunc.reduce, (array,), 1),
            cell(ufunc.accumulate, (array,), 1),
            cell(ufunc.reduceat, (array, [0]), 1),
        }
        out.append(found.pop() if len(found) == 1 else OTHER)
    return "".join(out)

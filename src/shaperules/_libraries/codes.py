"""One character per element type, for every library: the registry the tables are written in.

It is only ever appended to. A code once given is never changed or
reused, so a table generated for one library and read by another version
of this package still means what it said. NumPy's fourteen types keep
NumPy's own characters, with the 64-bit integers written `q` and `Q` on
every platform, so NumPy's `_tables.py` reads the same as it always has.

A cell of a table holds one of these codes per output, or one of the
characters below for a call the library does not answer with an array.
"""
from __future__ import annotations

CODES: dict[str, str] = {
    # NumPy's fourteen, in NumPy's order.
    "bool": "?", "int8": "b", "int16": "h", "int32": "i", "int64": "q",
    "uint8": "B", "uint16": "H", "uint32": "I", "uint64": "Q",
    "float16": "e", "float32": "f", "float64": "d",
    "complex64": "F", "complex128": "D",
    # The types other libraries add: torch's and JAX's, with `ml_dtypes`' float8 types.
    "bfloat16": "E", "complex32": "c", "bcomplex32": "C",
    "float8_e4m3fn": "1", "float8_e5m2": "2", "float8_e4m3fnuz": "3", "float8_e5m2fnuz": "4",
    "float8_e4m3b11fnuz": "5", "float8_e3m4": "6", "float8_e4m3": "7", "float8_e5m3fnu": "8",
    "float8_e8m0fnu": "9",
}
"""Each element type's code, in the order the types were registered."""

NAMES: dict[str, str] = {code: name for name, code in CODES.items()}
"""Each code's element type."""

REFUSED = "!"
"""The call raises `TypeError`: for NumPy, no loop for these element types."""
ERRORS: dict[str, str] = {
    "TypeError": REFUSED, "OverflowError": "O", "ValueError": "V", "IndexError": "X",
    "RuntimeError": "R", "NotImplementedError": "N",
}
"""The exceptions a library's cell names, by class; a subclass is named by the first of these it derives from."""
OTHER_ERROR = "x"
"""Any other exception."""
OTHER = "#"
"""A result that is not an array of a registered type."""
NONE = "-"
"""The library has no counterpart for the call, or for one of its arguments."""
VARIES = "~"
"""The library refuses the table's call and answers another with the same element types: its tables asked a
second shape, an array reduced over an axis and two matrices. The element types do not decide the answer."""

REFUSALS = frozenset(ERRORS.values()) | {OTHER_ERROR}
"""The characters of a cell whose call raises."""

CASTINGS: dict[str, str] = {"no": "n", "equiv": "e", "safe": "s", "same_kind": "k", "unsafe": "u"}
"""NumPy's casting rules, from the strictest, each with the character a cell of `can_cast` writes it by.

Each rule allows every cast the stricter ones do. A cell holds the
strictest rule the library casts under, or `NONE` where it casts under
none of the rules it takes.
"""

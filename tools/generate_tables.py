"""Write `src/shaperules/_tables.py`: NumPy's result types, asked of NumPy itself.

Which loop a ufunc picks for its operands, and so the element type of its
result, is a table inside NumPy. This script asks the installed NumPy for
every ufunc and every combination of the element types this library
covers, and writes the answers down. `tests/test_tables.py` asks again on
whatever NumPy the tests run with and fails on any difference, so a table
that has drifted from NumPy cannot be released.

Run it with `uv run python tools/generate_tables.py`.

The askers below (`operand`, `cell`, `method_cell`, `product_cells`,
`int_profile`, `tables`) take a library, an adapter of `tools/libraries.py`,
that defaults to NumPy asked as this file always has. `tools/compare_libraries.py`
asks torch, JAX and array-api-strict the same questions through them, over
each library's own element types. `render()` stays NumPy's.
"""
from __future__ import annotations

import itertools
import warnings
from pathlib import Path
from typing import Any

import numpy as np

# One character per element type: NumPy's own type characters, with the
# 64-bit integers written `q` and `Q` on every platform.
CODES = {
    "bool": "?", "int8": "b", "int16": "h", "int32": "i", "int64": "q",
    "uint8": "B", "uint16": "H", "uint32": "I", "uint64": "Q",
    "float16": "e", "float32": "f", "float64": "d",
    "complex64": "F", "complex128": "D",
}
DTYPES = tuple(CODES)
# Python numbers as operands. Under NEP 50 they are "weak": they take the
# element type of the array they meet, within their kind.
WEAK = {"py:int": 1, "py:float": 1.0, "py:complex": 1j}
INPUTS = DTYPES + tuple(WEAK)
REFUSED = "!"  # NumPy raises TypeError: no loop for these element types.
OTHER = "#"  # Anything else: an element type this library does not cover, or another error.

# Asked of another library, a cell names every exception by its class, and
# an element type NumPy does not have by a code of its own. NumPy's fourteen
# keep NumPy's characters. Codes are only ever added, never changed.
MORE_CODES = {
    "bfloat16": "E", "complex32": "c", "bcomplex32": "C",
    "float8_e4m3fn": "1", "float8_e5m2": "2", "float8_e4m3fnuz": "3", "float8_e5m2fnuz": "4",
    "float8_e4m3b11fnuz": "5", "float8_e3m4": "6", "float8_e4m3": "7", "float8_e5m3fnu": "8",
    "float8_e8m0fnu": "9",
}
ALL_CODES = {**CODES, **MORE_CODES}
ERRORS = {
    "TypeError": REFUSED, "OverflowError": "O", "ValueError": "V", "IndexError": "X",
    "RuntimeError": "R", "NotImplementedError": "N",
}
OTHER_ERROR = "x"  # Any other exception, asked of a library.
NONE = "-"  # The library has no counterpart for the call, or for one of its arguments.

# Python integers by value. NumPy raises for a Python int that does not fit
# the type it is converted to, and a lone one sets its own type. Each ufunc
# is asked at these values, which hold every edge of every integer type and
# the largest integer a float64 takes, from both sides.
_FLOAT_EDGE = 2**1024 - 2**970
INT_PROBES = tuple(
    sorted(
        {0, 1, -1, 2, -2, _FLOAT_EDGE - 1, _FLOAT_EDGE, -_FLOAT_EDGE, -(_FLOAT_EDGE - 1)}
        | {
            edge
            for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
            for low, high in [(int(np.iinfo(name).min), int(np.iinfo(name).max))]
            for edge in (low - 1, low, high, high + 1)
        }
    )
)
OVERFLOW = "O"  # NumPy raises OverflowError: the Python int does not fit.
NEGATIVE_POWER = "V"  # NumPy raises ValueError: an integer to a negative integer power.
# The characters that name a profile in INT_CELLS.
PROFILE_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

REDUCTIONS = (
    "sum", "prod", "cumsum", "cumprod", "mean", "std", "var", "max", "min", "ptp",
    "any", "all", "argmax", "argmin", "median", "count_nonzero",
)


def operand(name: str, library: Any = None, shape: tuple[int, ...] = (1,)) -> object:
    """The value that stands for an input: a one-element array, or a Python number."""
    if name in WEAK:
        return WEAK[name]
    if library is not None:
        return library.ones(shape, name)
    return np.ones(1, dtype=name)


def inputs(library: Any = None) -> tuple[str, ...]:
    """The inputs of the tables: NumPy's, or a library's own element types and the Python numbers."""
    return INPUTS if library is None else tuple(library.types) + tuple(WEAK)


def error_code(error: BaseException, library: Any) -> str:
    """The character for an exception a library raises: by its class."""
    if type(error).__name__ == "NoCounterpart":
        return NONE
    for name, code in ERRORS.items():
        if any(base.__name__ == name for base in type(error).__mro__):
            return code
    return OTHER_ERROR


def result_code(out: object, library: Any) -> str:
    """The character for one output of a library's call: its element type, or `#`."""
    name = library.dtype_name(out)
    return ALL_CODES.get(name, OTHER) if name is not None else OTHER


def cell(function: object, args: tuple[object, ...], nout: int, by_value: bool = False, library: Any = None) -> str:
    """The result types of one call, one character per output.

    `by_value` is for a Python int probed by its value: it names the errors
    it raises (an OverflowError, a ValueError), and an object result is not
    covered. Elsewhere those errors are not covered either. Asked of a
    library, every exception is named (`ERRORS`).
    """
    if library is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = function(*args)  # type: ignore[operator]
        except Exception as error:  # noqa: BLE001 - the exception is the answer
            return error_code(error, library) * nout
        outputs = result if isinstance(result, tuple) else (result,)
        if len(outputs) != nout:
            return OTHER * nout
        return "".join(result_code(out, library) for out in outputs)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function(*args)  # type: ignore[operator]
    except TypeError:
        return REFUSED * nout
    except OverflowError:
        return (OVERFLOW if by_value else OTHER) * nout
    except ValueError:
        return (NEGATIVE_POWER if by_value else OTHER) * nout
    except Exception:
        return OTHER * nout
    outputs = result if isinstance(result, tuple) else (result,)
    if by_value and not all(isinstance(out, (np.generic, np.ndarray)) for out in outputs):
        # An object loop, for an int no NumPy integer holds, gives back
        # plain Python objects, which `np.asarray` would read as a type.
        return OTHER * nout
    return "".join(CODES.get(np.asarray(out).dtype.name, OTHER) for out in outputs)


def ufunc_names() -> list[str]:
    """The ufuncs tabulated: element-by-element ones, of one or two inputs, under every public name."""
    names = []
    for name in sorted(dir(np)):
        function = getattr(np, name)
        if isinstance(function, np.ufunc) and function.signature is None and function.nin in (1, 2):
            names.append(name)
    return names


def method_cell(ufunc: np.ufunc, dtype: str, library: Any = None) -> str:
    """The result type of `ufunc.reduce` over an array of one element type.

    `accumulate` and `reduceat` are asked too: where the three do not
    agree the cell is `#`, so that nothing is claimed for all of them.
    """
    if library is not None:
        array = library.ones((2,), dtype)
        name = ufunc.__name__
        indices = library.native(np.array([0]))
        asked = [(f"{name}.reduce", (array,)), (f"{name}.accumulate", (array,)), (f"{name}.reduceat", (array, indices))]
        cells = {cell(library.call(method), args, 1, library=library) for method, args in asked}
    else:
        array = np.ones(2, dtype=dtype)
        cells = {
            cell(ufunc.reduce, (array,), 1),
            cell(ufunc.accumulate, (array,), 1),
            cell(ufunc.reduceat, (array, [0]), 1),
        }
    return cells.pop() if len(cells) == 1 else OTHER


# The products, by name: the operand that stands for an array of each type.
# A generalized ufunc needs its core axes; the others take any array.
# `tensordot` is asked with `axes=0`, which takes a Python number too.
PRODUCTS = {
    "dot": (1, 1), "inner": (1, 1), "matmul": (1, 1), "outer": (1, 1), "tensordot": (1, 1), "vecdot": (1,),
}


def product_operand(name: str, shape: tuple[int, ...]) -> object:
    """The value that stands for an input of a product: an array of the shape, or a Python number."""
    return WEAK[name] if name in WEAK else np.ones(shape, dtype=name)


def product_cells(name: str, library: Any = None, function: Any = None) -> str:
    """The result types of one product, for every pair of inputs.

    Asked of a library, `function` is the library's call for the product,
    and every operand has one axis: torch's `dot`, `inner` and `outer` take
    no other, and the element type does not depend on it.
    """
    shape = PRODUCTS[name]
    if library is not None:
        shape = (1,)
        call = function
        if name == "tensordot":
            def call(a: object, b: object) -> object:
                return function(a, b, 0)
        return "".join(
            cell(call, (operand(a, library, shape), operand(b, library, shape)), 1, library=library)
            for a, b in itertools.product(inputs(library), repeat=2)
        )
    function = getattr(np, name)
    if name == "tensordot":
        def function(a: object, b: object) -> object:
            return np.tensordot(a, b, 0)
    return "".join(
        cell(function, (product_operand(a, shape), product_operand(b, shape)), 1)
        for a, b in itertools.product(INPUTS, INPUTS)
    )


Tables = tuple[
    dict[str, tuple[int, str]],
    dict[str, tuple[int, str]],
    dict[str, str],
    dict[str, str],
    dict[str, str],
    tuple[str, ...],
    dict[str, str],
]


def int_profile(
    ufunc: np.ufunc, names: tuple[str, ...], position: int, library: Any = None, function: Any = None
) -> str:
    """The cells of a ufunc at each of `INT_PROBES` for the Python int at `position`.

    Another Python int among the operands is 2; every other operand is as
    in the tables. Asked of a library, `function` is the library's call.
    """
    call = ufunc if function is None else function
    out = []
    for value in INT_PROBES:
        args = tuple(
            value if i == position else (2 if name == "py:int" else operand(name, library))
            for i, name in enumerate(names)
        )
        out.append(cell(call, args, ufunc.nout, by_value=True, library=library))
    return "".join(out)


def profile_char(index: int) -> str:
    """The character naming a profile: past `PROFILE_CHARS`, which a library may need, from U+0100 on."""
    return PROFILE_CHARS[index] if index < len(PROFILE_CHARS) else chr(0x100 + index)


def int_tables(names: list[str], library: Any = None) -> tuple[tuple[str, ...], dict[str, str]]:
    """The distinct profiles, and for each ufunc one character per Python int operand.

    The characters follow the combinations of `INPUTS` in the order of the
    tables, and within one the operands from the first. A name the library
    has no call for is left out.
    """
    profiles: dict[str, int] = {}
    cells: dict[str, str] = {}
    for name in names:
        ufunc = getattr(np, name)
        function = None
        if library is not None:
            if not library.calls(name):
                continue
            function = library.call(name)
        chars = []
        for combination in itertools.product(inputs(library), repeat=ufunc.nin):
            for position, input_name in enumerate(combination):
                if input_name == "py:int":
                    profile = int_profile(ufunc, combination, position, library, function)
                    index = profiles.setdefault(profile, len(profiles))
                    chars.append(profile_char(index))
        cells[name] = "".join(chars)
    return tuple(profiles), cells


def _rows(name: str, library: Any) -> list[tuple[str, Any]]:
    """The rows of one NumPy name: the library's calls, the first under the name, the others beside it."""
    calls = library.calls(name)
    if not calls:
        return [(name, library.call(name))]
    return [(name if i == 0 else f"{name} ({call.label})", call.function) for i, call in enumerate(calls)]


def tables(library: Any = None) -> Tables:
    """Ask NumPy, or a library, for every table.

    Asked of a library, the cells are over its own element types
    (`inputs(library)`); a NumPy name with two calls in the library has a
    row for each, and one with none a row of `-`.
    """
    unary: dict[str, tuple[int, str]] = {}
    binary: dict[str, tuple[int, str]] = {}
    if library is not None:
        names = inputs(library)
        ufuncs = ufunc_names()
        for name in ufuncs:
            ufunc = getattr(np, name)
            for row, function in _rows(name, library):
                if ufunc.nin == 1:
                    cells = "".join(cell(function, (operand(a, library),), ufunc.nout, library=library) for a in names)
                    unary[row] = (ufunc.nout, cells)
                else:
                    cells = "".join(
                        cell(function, (operand(a, library), operand(b, library)), ufunc.nout, library=library)
                        for a, b in itertools.product(names, repeat=2)
                    )
                    binary[row] = (ufunc.nout, cells)
        reductions = {
            row: "".join(cell(function, (library.ones((2,), a),), 1, library=library) for a in library.types)
            for name in REDUCTIONS
            for row, function in _rows(name, library)
        }
        methods = {
            name: "".join(method_cell(getattr(np, name), a, library) for a in library.types)
            for name, (nout, _) in binary.items()
            if nout == 1 and name in ufuncs
        }
        products = {
            row: product_cells(name, library, function) for name in PRODUCTS for row, function in _rows(name, library)
        }
        int_profiles, int_cells = int_tables(ufuncs, library)
        return unary, binary, reductions, methods, products, int_profiles, int_cells
    for name in ufunc_names():
        function = getattr(np, name)
        if function.nin == 1:
            cells = "".join(cell(function, (operand(a),), function.nout) for a in INPUTS)
            unary[name] = (function.nout, cells)
        else:
            cells = "".join(
                cell(function, (operand(a), operand(b)), function.nout)
                for a, b in itertools.product(INPUTS, INPUTS)
            )
            binary[name] = (function.nout, cells)
    reductions = {
        name: "".join(cell(getattr(np, name), (np.ones(2, dtype=a),), 1) for a in DTYPES)
        for name in REDUCTIONS
    }
    methods = {
        name: "".join(method_cell(getattr(np, name), a) for a in DTYPES)
        for name, (nout, _) in binary.items()
        if nout == 1
    }
    products = {name: product_cells(name) for name in PRODUCTS}
    int_profiles, int_cells = int_tables([*unary, *binary])
    return unary, binary, reductions, methods, products, int_profiles, int_cells


def render() -> str:
    """The text of `_tables.py`."""
    unary, binary, reductions, methods, products, int_profiles, int_cells = tables()
    lines = [
        '"""NumPy\'s result types, as tables. Generated by `tools/generate_tables.py`: do not edit.',
        "",
        "One character stands for an element type (`CODES`). A ufunc's cells are",
        "in the order of `INPUTS`, for two inputs with the first one varying",
        "slowest, and each cell holds one character per output. `!` is a call",
        "NumPy refuses with `TypeError`; `#` is a result this library does not cover.",
        '"""',
        "from __future__ import annotations",
        "",
        f"NUMPY_VERSION = {np.__version__!r}",
        "",
        f"CODES: dict[str, str] = {CODES!r}",
        "",
        f"INPUTS: tuple[str, ...] = {INPUTS!r}",
        "",
        "UNARY: dict[str, tuple[int, str]] = {",
    ]
    for name, (nout, cells) in unary.items():
        lines.append(f"    {name!r}: ({nout}, {cells!r}),")
    lines += ["}", "", "BINARY: dict[str, tuple[int, str]] = {"]
    for name, (nout, cells) in binary.items():
        lines.append(f"    {name!r}: ({nout},")
        row = len(INPUTS) * nout
        for start in range(0, len(cells), row):
            lines.append(f"        {cells[start:start + row]!r}")
        lines.append("    ),")
    lines += ["}", "", "REDUCTIONS: dict[str, str] = {"]
    for name, cells in reductions.items():
        lines.append(f"    {name!r}: {cells!r},")
    lines += [
        "}",
        "",
        "# `ufunc.reduce`, `.accumulate` and `.reduceat` of a two-input ufunc, by the",
        "# element type of the array, in the order of the fourteen types.",
        "UFUNC_METHODS: dict[str, str] = {",
    ]
    for name, cells in methods.items():
        lines.append(f"    {name!r}: {cells!r},")
    lines += [
        "}",
        "",
        "# The products that are not element-wise: `matmul`, `dot` and the others, for",
        "# two inputs, laid out as `BINARY` is, one output.",
        "PRODUCTS: dict[str, str] = {",
    ]
    for name, cells in products.items():
        lines.append(f"    {name!r}: (")
        row = len(INPUTS)
        for start in range(0, len(cells), row):
            lines.append(f"        {cells[start:start + row]!r}")
        lines.append("    ),")
    lines += [
        "}",
        "",
        "# Python integers by value. A ufunc is asked at each of `INT_PROBES` for each",
        "# operand that is a Python int (another Python int is 2). A profile holds the",
        "# cells found, one after another: `O` is an OverflowError, the int does not",
        "# fit; `V` a ValueError, an integer to a negative integer power. Between two",
        "# probes the answer is that of both, where they agree.",
        "INT_PROBES: tuple[int, ...] = (",
    ]
    for value in INT_PROBES:
        lines.append(f"    {_spell(value)},")
    lines += [")", "", "INT_PROFILES: tuple[str, ...] = ("]
    for profile in int_profiles:
        lines.append(f"    {profile!r},")
    lines += [
        ")",
        "",
        "# For each ufunc, one character per Python int operand, naming its profile by",
        "# its place in `PROFILE_CHARS`: the combinations of `INPUTS` in the order of",
        "# the tables, and within one the operands from the first.",
        f"PROFILE_CHARS = {PROFILE_CHARS!r}",
        "",
        "INT_CELLS: dict[str, str] = {",
    ]
    for name, chars in int_cells.items():
        lines.append(f"    {name!r}: {chars!r},")
    lines += ["}", ""]
    return "\n".join(lines)


def _spell(value: int) -> str:
    """An integer as Python source, the float edge as the sum that makes it."""
    for text, edge in (("2**1024 - 2**970", _FLOAT_EDGE), ("2**1024 - 2**970 - 1", _FLOAT_EDGE - 1)):
        if value == edge:
            return text
        if value == -edge:
            return f"-({text})"
    return repr(value)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "src" / "shaperules" / "_tables.py"
    target.write_text(render())
    print(f"wrote {target}")

"""Write `src/shaperules/_tables.py`: NumPy's result types, asked of NumPy itself.

Which loop a ufunc picks for its operands, and so the element type of its
result, is a table inside NumPy. This script asks the installed NumPy for
every ufunc and every combination of the element types this library
covers, and writes the answers down. `tests/test_tables.py` asks again on
whatever NumPy the tests run with and fails on any difference, so a table
that has drifted from NumPy cannot be released.

Run it with `uv run python tools/generate_tables.py`.
"""
from __future__ import annotations

import itertools
import warnings
from pathlib import Path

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


def operand(name: str) -> object:
    """The value that stands for an input: a one-element array, or a Python number."""
    if name in WEAK:
        return WEAK[name]
    return np.ones(1, dtype=name)


def cell(function: object, args: tuple[object, ...], nout: int, by_value: bool = False) -> str:
    """The result types of one call, one character per output.

    `by_value` is for a Python int probed by its value: it names the errors
    it raises (an OverflowError, a ValueError), and an object result is not
    covered. Elsewhere those errors are not covered either.
    """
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


def method_cell(ufunc: np.ufunc, dtype: str) -> str:
    """The result type of `ufunc.reduce` over an array of one element type.

    `accumulate` and `reduceat` are asked too: where the three do not
    agree the cell is `#`, so that nothing is claimed for all of them.
    """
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


def product_cells(name: str) -> str:
    """The result types of one product, for every pair of inputs."""
    function = getattr(np, name)
    if name == "tensordot":
        def function(a: object, b: object) -> object:
            return np.tensordot(a, b, 0)
    shape = PRODUCTS[name]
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


def int_profile(ufunc: np.ufunc, names: tuple[str, ...], position: int) -> str:
    """The cells of a ufunc at each of `INT_PROBES` for the Python int at `position`.

    Another Python int among the operands is 2; every other operand is as
    in the tables.
    """
    out = []
    for value in INT_PROBES:
        args = tuple(
            value if i == position else (2 if name == "py:int" else operand(name)) for i, name in enumerate(names)
        )
        out.append(cell(ufunc, args, ufunc.nout, by_value=True))
    return "".join(out)


def int_tables(names: list[str]) -> tuple[tuple[str, ...], dict[str, str]]:
    """The distinct profiles, and for each ufunc one character per Python int operand.

    The characters follow the combinations of `INPUTS` in the order of the
    tables, and within one the operands from the first.
    """
    profiles: dict[str, int] = {}
    cells: dict[str, str] = {}
    for name in names:
        ufunc = getattr(np, name)
        chars = []
        for combination in itertools.product(INPUTS, repeat=ufunc.nin):
            for position, input_name in enumerate(combination):
                if input_name == "py:int":
                    profile = int_profile(ufunc, combination, position)
                    index = profiles.setdefault(profile, len(profiles))
                    chars.append(PROFILE_CHARS[index])
        cells[name] = "".join(chars)
    return tuple(profiles), cells


def tables() -> Tables:
    """Ask NumPy for every table."""
    unary: dict[str, tuple[int, str]] = {}
    binary: dict[str, tuple[int, str]] = {}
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

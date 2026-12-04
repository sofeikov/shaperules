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

REDUCTIONS = (
    "sum", "prod", "cumsum", "cumprod", "mean", "std", "var", "max", "min", "ptp",
    "any", "all", "argmax", "argmin", "median", "count_nonzero",
)


def operand(name: str) -> object:
    """The value that stands for an input: a one-element array, or a Python number."""
    if name in WEAK:
        return WEAK[name]
    return np.ones(1, dtype=name)


def cell(function: object, args: tuple[object, ...], nout: int) -> str:
    """The result types of one call, one character per output."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function(*args)  # type: ignore[operator]
    except TypeError:
        return REFUSED * nout
    except Exception:
        return OTHER * nout
    outputs = result if isinstance(result, tuple) else (result,)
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
    dict[str, tuple[int, str]], dict[str, tuple[int, str]], dict[str, str], dict[str, str], dict[str, str]
]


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
    return unary, binary, reductions, methods, products


def render() -> str:
    """The text of `_tables.py`."""
    unary, binary, reductions, methods, products = tables()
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
    lines += ["}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "src" / "shaperules" / "_tables.py"
    target.write_text(render())
    print(f"wrote {target}")

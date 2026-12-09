"""Write `src/shaperules/_libraries/raises.py`: the exception each library raises, by rule and refusal kind.

Inside the rules a refusal names the exception NumPy raises. torch and JAX
raise others: neither has `AxisError`, torch raises `RuntimeError` for most
of what NumPy calls `ValueError`, and one refusal kind raises different
classes in different rules. `tools/compare_libraries.py` made each call of
its grid on NumPy and on each library, and kept in `tools/comparison.json`
the classes a library raised where both refused, by the rule and by the
kind shaperules gives NumPy's refusal, or for a library with a profile the
kind its profile gives, the kind its rules look up; for such a library
also where it refused alone and its profile refuses too, as torch's
refusal of a negative step. This script reads them and writes,
per library, one class for each (rule, kind): the class itself where one
was raised, and the narrowest class every one raised derives from where
several were, down to `Exception`.

`arg_reduce` and `reduce` were measured through `reduce_shape`'s grid, so
their entries are made from the reductions each stands for: `arg_reduce`
from `argmax` and `argmin`, and `reduce`, the reduction with no name,
from every other one the library has, for the kinds `reduce` refuses
with. Each names the narrowest class all the classes raised by those
reductions derive from.

The element-type rules were measured apart, as the cells of each
library's tables in `src/shaperules/_libraries/<library>_types.py`. A
promotion the library refuses (`result_type`, kind `no-promotion`) is
named by the narrowest class its refused cells derive from. A table rule's
refusal (`ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype`,
`ufunc_method_dtype`, kind `no-loop`) is named `AS_MEASURED`: the rule reads the class from the
cell itself, since the classes differ from one cell to the next.

Run it with `uv run python tools/generate_raises.py`, after
`tools/comparison.json` or a library's tables were made again; `--check` compares without
writing. It needs neither torch nor JAX: the classes they raise that are
not Python's are named in `OWN_CLASSES` with their bases, and the script
fails on a class it does not know. `tools/check_raises.py` checks the maps
against the libraries themselves.
"""
from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from shaperules._libraries import codes, generated  # noqa: E402

COMPARISON = ROOT / "tools" / "comparison.json"
TARGET = ROOT / "src" / "shaperules" / "_libraries" / "raises.py"

# The libraries mapped, as (constant in the module, key in comparison.json).
LIBRARIES = (("TORCH", "torch"), ("JAX64", "jax64"), ("JAX32", "jax32"))

# The classes a library raises that are neither Python's nor NumPy's, with
# their bases as the library defines them, checked by `tools/check_raises.py`.
OWN_CLASSES: dict[str, tuple[str, ...]] = {
    "MLIRError": ("MLIRError", "Exception"),  # jaxlib.mlir._mlir_libs._mlir.ir.MLIRError
}

# Where NumPy refuses and shaperules does not, the comparison keeps the kind
# `unclassified`. No refusal has that kind, so no entry is written for it.
UNCLASSIFIED = "unclassified"

# The rules measured through `reduce_shape`'s grid, each with the reductions it
# stands for (None: every one but the searches) and the kinds it refuses with.
SEARCHES = ("argmax", "argmin", "nanargmax", "nanargmin")
STANDS_FOR: dict[str, tuple[tuple[str, ...] | None, tuple[str, ...]]] = {
    "arg_reduce": (("argmax", "argmin"), ("axis-not-integer", "axis-out-of-range", "reduce-empty")),
    "reduce": (None, ("axis-out-of-range", "axis-repeated", "reduce-empty")),
}
REDUCTION = "reduce_shape:"

AS_MEASURED = "as measured"
"""The entry of a (rule, kind) whose class the rule reads from the library's measured cell."""

# The element-type rules that read a library's tables, with the tables each reads.
TABLE_RULES: dict[str, tuple[str, ...]] = {
    "ufunc_dtype": ("unary", "binary"),
    "ufunc_dtypes": ("unary", "binary"),
    "reduce_dtype": ("reductions",),
    "product_dtype": ("products",),
    "ufunc_method_dtype": ("methods",),
}
# The class each error character of a cell names (`codes.ERRORS`); any other class is `Exception`.
CLASS_OF = {code: name for name, code in codes.ERRORS.items()} | {codes.OTHER_ERROR: "Exception"}


def ancestry(name: str) -> tuple[str, ...]:
    """The class and the classes it derives from, narrowest first, down to `Exception`."""
    if name in OWN_CLASSES:
        return OWN_CLASSES[name]
    found = getattr(builtins, name, None) or getattr(np.exceptions, name, None)
    if not (isinstance(found, type) and issubclass(found, Exception)):
        raise SystemExit(f"unknown exception class {name!r}: add it to OWN_CLASSES")
    mro = found.__mro__
    return tuple(c.__name__ for c in mro[: mro.index(Exception) + 1])


def common_base(names: list[str]) -> str:
    """The narrowest class every one of `names` derives from: the first, in the first's order, they all share."""
    lines = [ancestry(name) for name in names]
    return next(name for name in lines[0] if all(name in line for line in lines[1:]))


def stood_for(raised: dict[str, list[str]]) -> dict[str, list[str]]:
    """The classes raised by the reductions `arg_reduce` and `reduce` stand for, by `rule|kind`."""
    out: dict[str, set[str]] = {}
    for key, names in raised.items():
        rule, kind = key.split("|")
        if not rule.startswith(REDUCTION):
            continue
        name = rule.removeprefix(REDUCTION)
        for derived, (members, kinds) in STANDS_FOR.items():
            if kind in kinds and (name in members if members is not None else name not in SEARCHES):
                out.setdefault(f"{derived}|{kind}", set()).update(names)
    return {key: sorted(names) for key, names in out.items()}


def mapping(raised: dict[str, list[str]]) -> dict[tuple[str, str], str]:
    """One library's map, from the classes it raised by `rule|kind`."""
    out = {}
    for key, names in sorted({**raised, **stood_for(raised)}.items()):
        rule, kind = key.split("|")
        if kind != UNCLASSIFIED:
            out[(rule, kind)] = common_base(names)
    return out


def _refusing(cells: str) -> set[str]:
    return {code for code in cells if code in codes.REFUSALS}


def type_entries(key: str) -> dict[tuple[str, str], str]:
    """The element-type rules' entries of one library's map, from its generated tables."""
    types = generated.load(key)
    out: dict[tuple[str, str], str] = {}
    promotion = _refusing(types.promotion).union(*(_refusing(cells) for cells in types.weak.values()))
    if promotion:
        out[("result_type", "no-promotion")] = common_base(sorted(CLASS_OF[code] for code in promotion))
    for rule, names in TABLE_RULES.items():
        rows = [row for name in names for row in getattr(types, name).values()]
        if any(_refusing(row[1] if isinstance(row, tuple) else row) for row in rows):
            out[(rule, "no-loop")] = AS_MEASURED
    return out


def render(data: dict[str, Any]) -> str:
    entries = data["libraries"]
    lines = [
        '"""The exception each library raises, by the rule and the kind of the refusal: generated, do not edit.',
        "",
        "Written by `tools/generate_raises.py` from `tools/comparison.json`, where",
        "each library and NumPy refused the same call. A rule's name is its public",
        "name, and a reduction's is `reduce_shape:` and its name. Where one rule",
        "and kind raised several classes, the class named is the narrowest they all",
        "derive from, down to `Exception`. `arg_reduce` stands for `argmax` and",
        "`argmin`, and `reduce` for every other reduction the library has.",
        "`Library.raises` holds one of these maps; NumPy's holds none, since the",
        "rules' names are its own. The element-type rules' entries are made from",
        "the library's tables, `<library>_types.py`: `AS_MEASURED` where the",
        "class differs from one cell to the next and the rule reads it there.",
        '"""',
        "from __future__ import annotations",
        "",
        "from types import MappingProxyType",
        "",
        f"AS_MEASURED = {AS_MEASURED!r}".replace("'", '"'),
        '"""For a (rule, kind): the class the library raised for the element types, read from the cell."""',
    ]
    for constant, key in LIBRARIES:
        entry = entries[key]
        found = dict(sorted({**mapping(entry["raises"]), **type_entries(key)}.items()))
        lines += [
            "",
            f"# {entry['title']}, version {entry['version']}: {len(found)} (rule, kind) pairs.",
            f"{constant} = MappingProxyType({{",
        ]
        lines += [f"    ({rule!r}, {kind!r}): {name!r},".replace("'", '"') for (rule, kind), name in found.items()]
        lines.append("})")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    text = render(json.loads(COMPARISON.read_text()))
    if "--check" in argv:
        if TARGET.read_text() != text:
            print(f"{TARGET.relative_to(ROOT)} differs from tools/comparison.json: run tools/generate_raises.py")
            return 1
        return 0
    TARGET.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

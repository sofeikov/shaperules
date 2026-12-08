"""Write `src/shaperules/_libraries/raises.py`: the exception each library raises, by rule and refusal kind.

Inside the rules a refusal names the exception NumPy raises. torch and JAX
raise others: neither has `AxisError`, torch raises `RuntimeError` for most
of what NumPy calls `ValueError`, and one refusal kind raises different
classes in different rules. `tools/compare_libraries.py` made each call of
its grid on NumPy and on each library, and kept in `tools/comparison.json`
the classes a library raised where both refused, by the rule and by the
kind shaperules gives NumPy's refusal. This script reads them and writes,
per library, one class for each (rule, kind): the class itself where one
was raised, and the narrowest class every one raised derives from where
several were, down to `Exception`.

`arg_reduce` and `reduce` were measured through `reduce_shape`'s grid, so
their entries are made from the reductions each stands for: `arg_reduce`
from `argmax` and `argmin`, and `reduce`, the reduction with no name,
from every other one the library has, for the kinds `reduce` refuses
with. Each names the narrowest class all the classes raised by those
reductions derive from.

Run it with `uv run python tools/generate_raises.py`, after
`tools/comparison.json` was made again; `--check` compares without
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
        "rules' names are its own.",
        '"""',
        "from __future__ import annotations",
        "",
        "from types import MappingProxyType",
    ]
    for constant, key in LIBRARIES:
        entry = entries[key]
        found = mapping(entry["raises"])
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

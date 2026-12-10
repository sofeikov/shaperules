"""The tables shipped are what the NumPy under test answers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from shaperules import _tables

GENERATOR = Path(__file__).resolve().parent.parent / "tools" / "generate_tables.py"


def load_generator() -> object:
    spec = importlib.util.spec_from_file_location("generate_tables", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tables_match_this_numpy() -> None:
    generator = load_generator()
    unary, binary, reductions, methods, products, int_profiles, int_cells = generator.tables()  # type: ignore[attr-defined]
    assert generator.INPUTS == _tables.INPUTS  # type: ignore[attr-defined]
    assert generator.CODES == _tables.CODES  # type: ignore[attr-defined]
    # A ufunc this NumPy does not have yet, or one newer than the tables,
    # is skipped; every ufunc both know must agree cell for cell.
    pairs = (
        (_tables.UNARY, unary), (_tables.BINARY, binary), (_tables.REDUCTIONS, reductions),
        (_tables.UFUNC_METHODS, methods), (_tables.PRODUCTS, products),
    )
    for shipped, fresh in pairs:
        common = set(shipped) & set(fresh)
        assert len(common) >= len(_tables.PRODUCTS)
        different = sorted(name for name in common if shipped[name] != fresh[name])
        assert not different, f"tables differ from NumPy {np.__version__} for {different}"
    assert generator.INT_PROBES == _tables.INT_PROBES  # type: ignore[attr-defined]

    def place(char: str) -> int:
        # Past `PROFILE_CHARS` a profile is named from U+0100 on, as `generator.profile_char` names it.
        index = _tables.PROFILE_CHARS.find(char)
        return index if index >= 0 else ord(char) - 0x100

    def expanded(profiles: tuple[str, ...], chars: str) -> list[str]:
        return [profiles[place(c)] for c in chars]

    common = set(_tables.INT_CELLS) & set(int_cells)
    different = sorted(
        name for name in common
        if expanded(_tables.INT_PROFILES, _tables.INT_CELLS[name]) != expanded(int_profiles, int_cells[name])
    )
    assert not different, f"Python int tables differ from NumPy {np.__version__} for {different}"
    # The operators: each one's row, and its row by the value of a Python int.
    names = sorted((set(unary) | set(binary)) & set(_tables.OPERATORS))
    assert len(names) >= 22
    rows = generator.operator_tables(names)  # type: ignore[attr-defined]
    different = sorted(name for name in names if rows[name] != _tables.OPERATORS[name])
    assert not different, f"operators differ from NumPy {np.__version__} for {different}"
    profiles, cells = generator.value_tables(names, operator=True)  # type: ignore[attr-defined]
    different = sorted(
        name for name in names
        if expanded(_tables.INT_PROFILES, _tables.INT_OPERATORS[name]) != expanded(profiles, cells[name])
    )
    assert not different, f"operators of a Python int differ from NumPy {np.__version__} for {different}"


def test_tables_cover_the_ufuncs_of_the_numpy_that_made_them() -> None:
    if np.__version__ != _tables.NUMPY_VERSION:
        return
    generator = load_generator()
    assert set(generator.ufunc_names()) == set(_tables.UNARY) | set(_tables.BINARY)  # type: ignore[attr-defined]

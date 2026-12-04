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

    def expanded(profiles: tuple[str, ...], chars: str) -> list[str]:
        return [profiles[_tables.PROFILE_CHARS.index(c)] for c in chars]

    common = set(_tables.INT_CELLS) & set(int_cells)
    different = sorted(
        name for name in common
        if expanded(_tables.INT_PROFILES, _tables.INT_CELLS[name]) != expanded(int_profiles, int_cells[name])
    )
    assert not different, f"Python int tables differ from NumPy {np.__version__} for {different}"


def test_tables_cover_the_ufuncs_of_the_numpy_that_made_them() -> None:
    if np.__version__ != _tables.NUMPY_VERSION:
        return
    generator = load_generator()
    assert set(generator.ufunc_names()) == set(_tables.UNARY) | set(_tables.BINARY)  # type: ignore[attr-defined]

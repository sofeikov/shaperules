"""Differential checks between `tests/deciding.py` and the Lean 4 `shaperules_bounds` binary.

The pure-Python tests run everywhere (including machines without Lean).
The differential tests run whenever `SHAPERULES_PROOFS_BIN` is set,
`proofs/.lake/build/bin/shaperules_bounds` exists, or `shaperules_bounds`
is on `PATH`, and skip cleanly otherwise.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, Known, Refused
from shaperules.forms import Floor, PolyForm

from .deciding import (
    Compares,
    _Question,
    _side,
    as_form,
    deciding_set,
    degree,
    names_of,
    never_equal,
    period,
    threshold,
)

ROOT = Path(__file__).resolve().parent.parent
PROOFS_DIR = ROOT / "proofs"
FORBIDDEN_TOKEN = re.compile(r"\b(sorry|admit|axiom)\b")


def _find_lean_bin() -> Path | None:
    env = os.environ.get("SHAPERULES_PROOFS_BIN")
    if env:
        candidate = Path(env)
        return candidate if candidate.is_file() else None
    built = PROOFS_DIR / ".lake" / "build" / "bin" / "shaperules_bounds"
    if built.is_file():
        return built
    found = shutil.which("shaperules_bounds")
    return Path(found) if found else None


LEAN_BIN = _find_lean_bin()


def _encode_atom(atom: str | Floor, var_map: dict[str, int]) -> str:
    if isinstance(atom, str):
        return f"V {var_map[atom]}"
    return f"F {atom.div} {_encode_form(atom.inner, var_map)}"


def _encode_mono(mono: tuple[str | Floor, ...], var_map: dict[str, int]) -> str:
    if not mono:
        return "O"
    return f"C {_encode_atom(mono[0], var_map)} {_encode_mono(mono[1:], var_map)}"


def _encode_form(form: PolyForm, var_map: dict[str, int]) -> str:
    out = "Z"
    for mono, coeff in reversed(form.terms):
        out = f"T {coeff} {_encode_mono(mono, var_map)} {out}"
    return out


def _var_map(*forms: PolyForm) -> dict[str, int]:
    names = sorted({n for f in forms for n in names_of(f)})
    return {name: idx for idx, name in enumerate(names)}


def _run_lean_commands(commands: Sequence[str]) -> list[str]:
    assert LEAN_BIN is not None
    proc = subprocess.run(
        [str(LEAN_BIN)],
        input="\n".join(commands) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _encode_side_cmd(
    sizes: Sequence[PolyForm],
    domain: Sequence[PolyForm],
    claim: Sequence[PolyForm] | None,
    compares: Compares,
    var_idx: int,
    var_map: Mapping[str, int],
    zeros: int,
) -> str:
    is_known = 1 if claim is not None else 0
    vm = dict(var_map)
    below_pairs = [(axis_idx, c) for axis_idx in range(len(sizes)) for c in compares.below.get((0, axis_idx), ())]
    div_pairs = [
        (axis_idx, compares.divisor[(0, axis_idx)])
        for axis_idx in range(len(sizes))
        if (0, axis_idx) in compares.divisor
    ]
    parts = [
        "side",
        str(var_idx),
        str(zeros),
        str(is_known),
        str(len(sizes)),
        *(_encode_form(f, vm) for f in sizes),
        str(len(domain)),
        *(_encode_form(f, vm) for f in domain),
        str(0 if claim is None else len(claim)),
        *([] if claim is None else [_encode_form(f, vm) for f in claim]),
        str(len(below_pairs)),
        *(str(v) for pair in below_pairs for v in pair),
        str(len(div_pairs)),
        *(str(v) for pair in div_pairs for v in pair),
    ]
    return " ".join(parts)


# Pure-Python checks (always run, with or without Lean installed).


def test_proof_files_exist_and_have_no_sorry_or_custom_axioms() -> None:
    expected = [
        PROOFS_DIR / "lean-toolchain",
        PROOFS_DIR / "lakefile.lean",
        PROOFS_DIR / "ShaperulesProofs.lean",
        PROOFS_DIR / "ShaperulesProofs" / "Deciding.lean",
        PROOFS_DIR / "ShaperulesProofs" / "RieszRefinement.lean",
        PROOFS_DIR / "ShaperulesProofs" / "ViewFactorization.lean",
        PROOFS_DIR / "Main.lean",
        PROOFS_DIR / "CheckAxioms.lean",
        PROOFS_DIR / "README.md",
    ]
    for path in expected:
        assert path.is_file(), f"missing proof file: {path}"
    for lean_file in [*(PROOFS_DIR / "ShaperulesProofs").glob("*.lean"), PROOFS_DIR / "Main.lean"]:
        text = lean_file.read_text()
        # Strip line comments and block comments before checking keywords.
        stripped = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        stripped = re.sub(r"--[^\n]*", "", stripped)
        hits = FORBIDDEN_TOKEN.findall(stripped)
        assert not hits, f"forbidden token(s) {hits} in {lean_file}"


def test_encode_form_round_trips_nested_floor_and_negative_constant() -> None:
    form = as_form(sr.dim("((n+1)//2 + m)//3 + 2*n - 5"))
    vm = _var_map(form)
    encoded = _encode_form(form, vm)
    assert encoded.startswith("T ")
    assert "F 3 " in encoded
    assert "F 2 " in encoded
    assert " -5 " in encoded
    assert encoded.endswith(" Z")


# Differential cross-checks against the compiled Lean 4 binary.


SAMPLE_FORMULAS = [
    "0",
    "7",
    "n",
    "2*n + 1",
    "n - 3",
    "n*m + n",
    "(n + 1)//2",
    "m*(n//2)",
    "((n + 1)//2 + m)//3",
    "(n*n + 1)//2",
    "2*n - 2*m + 1",
    "3*n + 6*m - 4",
]


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean binary shaperules_bounds not available")
def test_differential_form_functions_hand_crafted() -> None:
    cmds: list[str] = []
    expected: list[str] = []
    for text in SAMPLE_FORMULAS:
        form = as_form(sr.dim(text))
        vm = _var_map(form)
        enc = _encode_form(form, vm)
        cmds.append(f"period {enc}")
        expected.append(str(period(form)))
        cmds.append(f"constant {enc}")
        expected.append(str(sr.forms.constant(form)))
        cmds.append(f"never_equal {enc}")
        expected.append("true" if never_equal(form) else "false")
        for name, idx in vm.items():
            cmds.append(f"degree {idx} {enc}")
            expected.append(str(degree(form, name)))
        for c in (-2, 0, 1, 5):
            cmds.append(f"threshold {c} {enc}")
            expected.append(str(threshold(form, c)))
    got = _run_lean_commands(cmds)
    assert got == expected


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean binary shaperules_bounds not available")
def test_differential_deciding_doc_examples() -> None:
    cases: list[tuple[list[list[str | int]], sr.Outcome[sr.Shape], Compares, int]] = [
        # np.sum over axis 0 of (n, 2*m+1), Known (2*m+1,)
        ([["n", "2*m+1"]], Known((sr.dim("2*m+1"),)), Compares(), 0),
        # a[-6::2] of (n+6,), Known (3,)
        ([["n+6"]], Known((3,)), Compares(below={(0, 0): (6, 7)}, divisor={(0, 0): 2}), 0),
        # broadcast((n,), (1,)) with E = 1
        ([["n"]], Known((sr.dim("n"),)), Compares(below={(0, 0): (1, 2)}), 1),
        # Refused answer with nested floor and divisor
        (
            [["(n+1)//2", "m - 2"]],
            Refused(sr.Refusal(ValueError, "bad")),
            Compares(below={(0, 0): (1, 4), (0, 1): (2,)}, divisor={(0, 0): 3}),
            2,
        ),
        # Known answer with ANY (ignored in claimForms)
        (
            [["n", "m*(k//2)"]],
            Known((ANY, sr.dim("((n+1)//2 + m)//3"))),
            Compares(below={(0, 0): (3, 5)}, divisor={(0, 1): 2}),
            1,
        ),
    ]
    cmds: list[str] = []
    expected: list[str] = []
    for inputs, answer, cmp, zeros in cases:
        sizes = {(0, j): as_form(sr.dim(d)) for j, d in enumerate(inputs[0])}
        claim = tuple(as_form(d) for d in answer.value if d is not ANY) if isinstance(answer, Known) else None
        all_forms = [*sizes.values(), *(claim or ())]
        vm = _var_map(*all_forms)
        q = _Question(tuple(vm.keys()), sizes, claim, tuple(sizes.values()), {})
        for name, idx in vm.items():
            expected.append(str(_side(q, cmp, name, zeros)))
            cmds.append(_encode_side_cmd(list(sizes.values()), list(sizes.values()), claim, cmp, idx, vm, zeros))
    got = _run_lean_commands(cmds)
    assert got == expected

    # Cross-check full deciding_set grid sides for the three docs/internals/deciding.md examples.
    doc_sum = deciding_set([["n", "2*m+1"]], Known((sr.dim("2*m+1"),)), Compares())
    assert hasattr(doc_sum, "grids")
    assert doc_sum.grids[0] == {"m": 2, "n": 2}
    doc_slice = deciding_set([["n+6"]], Known((3,)), Compares(below={(0, 0): (6, 7)}, divisor={(0, 0): 2}))
    assert hasattr(doc_slice, "grids")
    assert doc_slice.grids[0] == {"n": 5}


def _form_strategy(names: tuple[str, ...] = ("a", "b", "c"), max_depth: int = 2) -> st.SearchStrategy[PolyForm]:
    atom_base = st.sampled_from(names).map(sr.forms.atom)
    if max_depth <= 0:
        return st.builds(
            lambda c, terms: _sum_forms([sr.forms.const(c), *terms]),
            st.integers(-4, 6),
            st.lists(st.builds(lambda k, f: sr.forms.scale(f, k), st.integers(1, 3), atom_base), max_size=3),
        )
    inner = _form_strategy(names, max_depth - 1)
    floor_atom = st.builds(
        lambda d, f: sr.forms.floor_div(f, d),
        st.integers(2, 4),
        st.builds(
            lambda c, a: sr.forms.add(sr.forms.const(c), a),
            st.integers(0, 3),
            atom_base,
        ),
    )
    any_atom = st.one_of(atom_base, floor_atom)
    return st.builds(
        lambda c, terms: _sum_forms([sr.forms.const(c), *terms]),
        st.integers(-4, 6),
        st.lists(
            st.one_of(
                st.builds(lambda k, f: sr.forms.scale(f, k), st.integers(1, 3), any_atom),
                st.builds(lambda f1, f2: sr.forms.mul(f1, f2), any_atom, atom_base),
                inner.filter(lambda f: len(f.terms) <= 2),
            ),
            max_size=3,
        ),
    )


def _sum_forms(forms: list[PolyForm]) -> PolyForm:
    out = sr.forms.const(0)
    for f in forms:
        out = sr.forms.add(out, f)
    return out


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean binary shaperules_bounds not available")
@settings(max_examples=40, deadline=None)
@given(
    size0=_form_strategy(max_depth=2),
    size1=_form_strategy(max_depth=1),
    claim0=_form_strategy(max_depth=1),
    below0=st.lists(st.integers(0, 8), max_size=3).map(tuple),
    div0=st.integers(1, 4),
    zeros=st.integers(0, 3),
    known=st.booleans(),
)
def test_differential_random_side_bounds(
    size0: PolyForm,
    size1: PolyForm,
    claim0: PolyForm,
    below0: tuple[int, ...],
    div0: int,
    zeros: int,
    known: bool,
) -> None:
    sizes = {(0, 0): size0, (0, 1): size1}
    claim = (claim0,) if known else None
    cmp = Compares(below={(0, 0): below0} if below0 else {}, divisor={(0, 0): div0} if div0 > 1 else {})
    vm = _var_map(size0, size1, *(claim or ()))
    if not vm:
        return
    q = _Question(tuple(vm.keys()), sizes, claim, (size0, size1), {})
    cmds = [_encode_side_cmd([size0, size1], [size0, size1], claim, cmp, idx, vm, zeros) for idx in vm.values()]
    expected = [str(_side(q, cmp, name, zeros)) for name in vm]
    assert _run_lean_commands(cmds) == expected

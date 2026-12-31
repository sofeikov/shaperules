"""Differential checks between `tests/deciding.py` and the Lean 4 `shaperules_bounds` CLI.

The pure-Python tests run everywhere (including machines without Lean).
The differential tests run whenever a working `shaperules_bounds` binary is
available (`SHAPERULES_PROOFS_BIN`, `proofs/.lake/build/bin/shaperules_bounds`,
or on `PATH`), or when `lake` + compiled `.olean`s are present locally and
`lean --run Main.lean` can execute the CLI directly; otherwise they skip cleanly.
"""
from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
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


class LeanRunnerMode(StrEnum):
    """Execution mode for invoking the Lean 4 `shaperules_bounds` CLI.

    Attributes:
        BINARY: Execute the compiled native `shaperules_bounds` binary.
        INTERPRETER: Execute `lean --run Main.lean` with `LEAN_PATH` from `lake env`.
    """

    BINARY = "binary"
    INTERPRETER = "interpreter"


class PolyAxisTag(StrEnum):
    """Wire tags for encoding `PolyAxisExpr` AST nodes sent to `Main.lean`.

    Attributes:
        CONST: Integer constant node (`K <c>`).
        AXIS_FLOOR: Single-axis affine-floor node (`A <axis> <a> <b>`).
        ADD: Sum of two expressions (`P <e1> <e2>`).
        MUL: Product of two expressions (`M <e1> <e2>`).
    """

    CONST = "K"
    AXIS_FLOOR = "A"
    ADD = "P"
    MUL = "M"


@dataclass(frozen=True)
class _LeanRunnerSpec:
    """Configuration needed to launch a Lean 4 `shaperules_bounds` process.

    Attributes:
        mode: Whether to invoke the compiled binary or the Lean interpreter.
        argv: Command vector passed to `subprocess.Popen`.
        cwd: Working directory for the subprocess.
        env: Process environment mapping for the subprocess.
    """

    mode: LeanRunnerMode
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]


class _PersistentLeanSession:
    """Persistent stdin/stdout session against `shaperules_bounds` or `lean --run Main.lean`.

    Attributes:
        spec: Launch specification for the underlying Lean process.
    """

    def __init__(self, spec: _LeanRunnerSpec) -> None:
        """Initialize a lazy persistent session without starting the subprocess yet.

        Args:
            spec: Launch specification for the Lean CLI process.
        """
        self.spec = spec
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        """Start the subprocess if it is not running and return it.

        Returns:
            The active `subprocess.Popen[str]` instance.
        """
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                list(self.spec.argv),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(self.spec.cwd),
                env=self.spec.env,
            )
        return self._proc

    def run(self, commands: Sequence[str]) -> list[str]:
        """Send a batch of CLI commands and read one non-empty reply line per command.

        Args:
            commands: CLI command lines to send to `Main.lean`.

        Returns:
            Stripped output lines corresponding one-to-one with `commands`.

        Raises:
            RuntimeError: If the Lean process exits prematurely or returns EOF.
        """
        if not commands:
            return []
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write("\n".join(commands) + "\n")
        proc.stdin.flush()
        outputs: list[str] = []
        for _ in commands:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr is not None else ""
                self.close()
                raise RuntimeError(f"Lean CLI terminated unexpectedly: {err.strip()}")
            outputs.append(line.strip())
        return outputs

    def close(self) -> None:
        """Terminate and reap the persistent subprocess if active."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()
            proc.wait()


def _find_lean_bin() -> Path | None:
    """Locate a compiled `shaperules_bounds` binary if present.

    Returns:
        Path to the binary, or None when none is found.
    """
    env = os.environ.get("SHAPERULES_PROOFS_BIN")
    if env:
        candidate = Path(env)
        return candidate if candidate.is_file() else None
    built = PROOFS_DIR / ".lake" / "build" / "bin" / "shaperules_bounds"
    if built.is_file():
        return built
    found = shutil.which("shaperules_bounds")
    return Path(found) if found else None


def _probe_binary(binary: Path) -> bool:
    """Check whether `binary` executes cleanly on the current host.

    Args:
        binary: Path to a candidate `shaperules_bounds` executable.

    Returns:
        True if the binary responds `"1"` to `"period Z"`, False otherwise.
    """
    try:
        proc = subprocess.run(
            [str(binary)],
            input="period Z\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except OSError:
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def _find_tool(name: str) -> str | None:
    """Find a Lean toolchain executable on `PATH` or under `~/.elan/bin`.

    Args:
        name: Executable name such as `"lake"` or `"lean"`.

    Returns:
        Absolute executable path, or None if unavailable.
    """
    found = shutil.which(name)
    if found:
        return found
    elan = Path.home() / ".elan" / "bin" / name
    return str(elan) if elan.is_file() else None


def _discover_runner() -> _PersistentLeanSession | None:
    """Discover a working Lean CLI runner, preferring the native binary.

    Returns:
        A `_PersistentLeanSession` backed by either the compiled binary or
        `lean --run Main.lean`, or None when Lean is not available.
    """
    binary = _find_lean_bin()
    if binary is not None and _probe_binary(binary):
        return _PersistentLeanSession(
            _LeanRunnerSpec(
                mode=LeanRunnerMode.BINARY,
                argv=(str(binary),),
                cwd=ROOT,
                env=dict(os.environ),
            )
        )
    olean = PROOFS_DIR / ".lake" / "build" / "lib" / "ShaperulesProofs" / "Deciding.olean"
    lake = _find_tool("lake")
    lean = _find_tool("lean")
    if lake is None or lean is None or not olean.is_file():
        return None
    env = dict(os.environ)
    elan_bin = str(Path(lake).parent)
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    try:
        proc = subprocess.run(
            [lake, "env", "printenv", "LEAN_PATH"],
            cwd=str(PROOFS_DIR),
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    env["LEAN_PATH"] = proc.stdout.strip()
    return _PersistentLeanSession(
        _LeanRunnerSpec(
            mode=LeanRunnerMode.INTERPRETER,
            argv=(lean, "--run", "Main.lean"),
            cwd=PROOFS_DIR,
            env=env,
        )
    )


LEAN_BIN = _find_lean_bin()
_LEAN_SESSION = _discover_runner()
if _LEAN_SESSION is not None:
    atexit.register(_LEAN_SESSION.close)


def _encode_atom(atom: str | Floor, var_map: dict[str, int]) -> str:
    """Serialize one `PolyForm` atom into the prefix notation parsed by `Main.lean`.

    Args:
        atom: Variable name or `Floor` atom.
        var_map: Mapping from variable names to natural indices.

    Returns:
        Space-delimited prefix encoding of `atom`.
    """
    if isinstance(atom, str):
        return f"V {var_map[atom]}"
    return f"F {atom.div} {_encode_form(atom.inner, var_map)}"


def _encode_mono(mono: tuple[str | Floor, ...], var_map: dict[str, int]) -> str:
    """Serialize one monomial into prefix notation for `Main.lean`.

    Args:
        mono: Tuple of atoms forming a monomial.
        var_map: Mapping from variable names to natural indices.

    Returns:
        Space-delimited prefix encoding of `mono`.
    """
    if not mono:
        return "O"
    return f"C {_encode_atom(mono[0], var_map)} {_encode_mono(mono[1:], var_map)}"


def _encode_form(form: PolyForm, var_map: dict[str, int]) -> str:
    """Serialize a `PolyForm` into prefix notation for `Main.lean`.

    Args:
        form: Symbolic size polynomial form.
        var_map: Mapping from variable names to natural indices.

    Returns:
        Space-delimited prefix encoding of `form`.
    """
    out = "Z"
    for mono, coeff in reversed(form.terms):
        out = f"T {coeff} {_encode_mono(mono, var_map)} {out}"
    return out


def _var_map(*forms: PolyForm) -> dict[str, int]:
    """Assign sorted zero-based variable indices to every name occurring in `forms`.

    Args:
        *forms: `PolyForm` instances whose names are indexed.

    Returns:
        Dictionary mapping each variable name to its integer index.
    """
    names = sorted({n for f in forms for n in names_of(f)})
    return {name: idx for idx, name in enumerate(names)}


def _run_lean_commands(commands: Sequence[str]) -> list[str]:
    """Execute CLI commands against the discovered Lean runner.

    Args:
        commands: Sequence of command strings for `Main.lean`.

    Returns:
        Output line per command.
    """
    assert _LEAN_SESSION is not None
    return _LEAN_SESSION.run(commands)


def _encode_side_payload(
    sizes: Sequence[PolyForm],
    domain: Sequence[PolyForm],
    claim: Sequence[PolyForm] | None,
    compares: Compares,
    var_map: Mapping[str, int],
) -> list[str]:
    """Serialize the shared `sizes`/`domain`/`claim`/`below`/`divisor` payload for `side` commands.

    Args:
        sizes: Operand size forms ordered by axis index.
        domain: Non-negativity domain forms.
        claim: Claimed output axis forms, or None for `Refused`.
        compares: Comparison specification carrying `below` and `divisor`.
        var_map: Mapping from variable names to natural indices.

    Returns:
        Token list for the shared payload.
    """
    vm = dict(var_map)
    below_pairs = [(axis_idx, c) for axis_idx in range(len(sizes)) for c in compares.below.get((0, axis_idx), ())]
    div_pairs = [
        (axis_idx, compares.divisor[(0, axis_idx)])
        for axis_idx in range(len(sizes))
        if (0, axis_idx) in compares.divisor
    ]
    return [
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


def _encode_side_cmd(
    sizes: Sequence[PolyForm],
    domain: Sequence[PolyForm],
    claim: Sequence[PolyForm] | None,
    compares: Compares,
    var_idx: int,
    var_map: Mapping[str, int],
    zeros: int,
) -> str:
    """Encode a legacy `side` command for `Main.lean`.

    Args:
        sizes: Operand size forms.
        domain: Domain non-negativity forms.
        claim: Claimed output forms, or None for `Refused`.
        compares: Comparison specification.
        var_idx: Variable index being bounded.
        var_map: Mapping from variable names to natural indices.
        zeros: Unsettled pair degree sum `E`.

    Returns:
        Full `side` CLI command line.
    """
    is_known = 1 if claim is not None else 0
    payload = _encode_side_payload(sizes, domain, claim, compares, var_map)
    return " ".join(["side", str(var_idx), str(zeros), str(is_known), *payload])


def _encode_side_poly_cmd(
    sizes: Sequence[PolyForm],
    domain: Sequence[PolyForm],
    claim: Sequence[PolyForm] | None,
    compares: Compares,
    var_idx: int,
    var_map: Mapping[str, int],
    zeros: int,
    out_deg: int,
) -> str:
    """Encode a generalized `side_poly` command for `Main.lean`.

    Args:
        sizes: Operand size forms.
        domain: Domain non-negativity forms.
        claim: Claimed output forms, or None for `Refused`.
        compares: Comparison specification.
        var_idx: Variable index being bounded.
        var_map: Mapping from variable names to natural indices.
        zeros: Unsettled pair degree sum `E`.
        out_deg: Explicit multi-axis output degree bound `outDeg`.

    Returns:
        Full `side_poly` CLI command line.
    """
    is_known = 1 if claim is not None else 0
    payload = _encode_side_payload(sizes, domain, claim, compares, var_map)
    return " ".join(["side_poly", str(var_idx), str(zeros), str(is_known), str(out_deg), *payload])


def _encode_poly_axis_deg_cmd(
    var_idx: int,
    sizes: Sequence[PolyForm],
    var_map: Mapping[str, int],
    expr_tokens: str,
) -> str:
    """Encode a `poly_axis_deg` command for `Main.lean`.

    Args:
        var_idx: Variable index whose degree is queried.
        sizes: Operand size forms.
        var_map: Mapping from variable names to natural indices.
        expr_tokens: Prefix encoding of a `PolyAxisExpr`.

    Returns:
        Full `poly_axis_deg` CLI command line.
    """
    vm = dict(var_map)
    return " ".join(
        ["poly_axis_deg", str(var_idx), str(len(sizes)), *(_encode_form(f, vm) for f in sizes), expr_tokens]
    )


# Pure-Python checks (always run, with or without Lean installed).


def test_proof_files_exist_and_have_no_sorry_or_custom_axioms() -> None:
    """Verify all expected Lean proof files exist and contain no `sorry`, `admit`, or custom `axiom`."""
    expected = [
        PROOFS_DIR / "lean-toolchain",
        PROOFS_DIR / "lakefile.lean",
        PROOFS_DIR / "ShaperulesProofs.lean",
        PROOFS_DIR / "ShaperulesProofs" / "Deciding.lean",
        PROOFS_DIR / "ShaperulesProofs" / "RieszRefinement.lean",
        PROOFS_DIR / "ShaperulesProofs" / "RieszExtensions.lean",
        PROOFS_DIR / "ShaperulesProofs" / "ReshapeDivisibility.lean",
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
    """Verify `_encode_form` preserves nested `Floor` atoms and negative constants."""
    form = as_form(sr.dim("((n+1)//2 + m)//3 + 2*n - 5"))
    vm = _var_map(form)
    encoded = _encode_form(form, vm)
    assert encoded.startswith("T ")
    assert "F 3 " in encoded
    assert "F 2 " in encoded
    assert " -5 " in encoded
    assert encoded.endswith(" Z")


# Differential cross-checks against the Lean 4 CLI.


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


@pytest.mark.skipif(_LEAN_SESSION is None, reason="Lean runner not available")
def test_differential_form_functions_hand_crafted() -> None:
    """Cross-check `period`, `constant`, `never_equal`, `degree`, and `threshold` against Lean."""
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


@pytest.mark.skipif(_LEAN_SESSION is None, reason="Lean runner not available")
def test_differential_deciding_doc_examples() -> None:
    """Cross-check `computeSide` in Lean against `tests/deciding.py:_side` on documented examples."""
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


@pytest.mark.skipif(_LEAN_SESSION is None, reason="Lean runner not available")
def test_differential_poly_axis_degree() -> None:
    """Cross-check Lean `polyAxisDegree` on constants, single-axis, sums, and products."""
    k, a, p, m = PolyAxisTag.CONST, PolyAxisTag.AXIS_FLOOR, PolyAxisTag.ADD, PolyAxisTag.MUL
    size_forms = [as_form(sr.dim(s)) for s in ("n", "2*n+1", "m*n", "(m+1)//2")]
    vm = _var_map(*size_forms)
    cases: list[tuple[str, dict[str, int]]] = [
        (f"{k} 5", {"m": 0, "n": 0}),
        (f"{a} 0 1 0", {"m": 0, "n": 1}),
        (f"{a} 2 1 0", {"m": 1, "n": 1}),
        # concatenate sum: s[0] + s[1] + s[3]
        (f"{p} {p} {a} 0 1 0 {a} 1 1 0 {a} 3 1 0", {"m": 1, "n": 1}),
        # outer product: s[0] * s[1] * s[2] -> deg_n = 1 + 1 + 1 = 3, deg_m = 0 + 0 + 1 = 1
        (f"{m} {m} {a} 0 1 0 {a} 1 1 0 {a} 2 1 0", {"m": 1, "n": 3}),
        # concatenate(axis=None): (s[0] * s[1]) + (s[2] * s[3]) -> deg_n = max(2, 1) = 2, deg_m = max(0, 2) = 2
        (f"{p} {m} {a} 0 1 0 {a} 1 1 0 {m} {a} 2 1 0 {a} 3 1 0", {"m": 2, "n": 2}),
    ]
    cmds: list[str] = []
    expected: list[str] = []
    for expr_tokens, want_by_name in cases:
        for name, idx in vm.items():
            cmds.append(_encode_poly_axis_deg_cmd(idx, size_forms, vm, expr_tokens))
            expected.append(str(want_by_name[name]))
    assert _run_lean_commands(cmds) == expected


@pytest.mark.skipif(_LEAN_SESSION is None, reason="Lean runner not available")
def test_differential_side_poly_multi_axis_examples() -> None:
    """Cross-check Lean `computeSidePoly` against `tests/deciding.py:_side` on multi-axis ops."""
    cases: list[tuple[list[str], sr.Outcome[sr.Shape], Compares, int]] = [
        # outer(("n", "n"), (1,)) with underestimated claim ("n", 1): outDeg = 2 forces side 3.
        (
            ["n", "n", "1"],
            Known((sr.dim("n"), 1)),
            Compares(output_degree=lambda s, name: degree(s[(0, 0)], name) + degree(s[(0, 1)], name)),
            0,
        ),
        # tile(("n", "(m+1)//2"), ("n", "m")): product degree 2 in both n and m, period 2 in m.
        (
            ["n", "(m+1)//2", "n", "m"],
            Known((sr.dim("n*n"), sr.dim("m*((m+1)//2)"))),
            Compares(
                output_degree=lambda s, name: max(
                    degree(s[(0, 0)], name) + degree(s[(0, 2)], name),
                    degree(s[(0, 1)], name) + degree(s[(0, 3)], name),
                )
            ),
            0,
        ),
        # concatenate([("n", "n"), ("m", "m")], axis=None): sum of products, outDeg = 2.
        (
            ["n", "n", "m", "m"],
            Known((sr.dim("n*n + m*m"),)),
            Compares(
                output_degree=lambda s, name: max(
                    degree(s[(0, 0)], name) + degree(s[(0, 1)], name),
                    degree(s[(0, 2)], name) + degree(s[(0, 3)], name),
                )
            ),
            0,
        ),
        # Refused ignores outDeg (keeps d = 0) in both Lean and Python.
        (
            ["(n+1)//2", "n"],
            Refused(sr.Refusal(ValueError, "bad")),
            Compares(
                below={(0, 0): (1, 3)},
                output_degree=lambda _s, _name: 4,
            ),
            1,
        ),
    ]
    cmds: list[str] = []
    expected: list[str] = []
    for raw_sizes, answer, cmp, zeros in cases:
        sizes = {(0, j): as_form(sr.dim(d)) for j, d in enumerate(raw_sizes)}
        claim = tuple(as_form(d) for d in answer.value if d is not ANY) if isinstance(answer, Known) else None
        all_forms = [*sizes.values(), *(claim or ())]
        vm = _var_map(*all_forms)
        q = _Question(tuple(vm.keys()), sizes, claim, tuple(sizes.values()), {})
        for name, idx in vm.items():
            out_deg = 0 if cmp.output_degree is None else cmp.output_degree(sizes, name)
            expected.append(str(_side(q, cmp, name, zeros)))
            cmds.append(
                _encode_side_poly_cmd(list(sizes.values()), list(sizes.values()), claim, cmp, idx, vm, zeros, out_deg)
            )
    assert _run_lean_commands(cmds) == expected


def _form_strategy(names: tuple[str, ...] = ("a", "b", "c"), max_depth: int = 2) -> st.SearchStrategy[PolyForm]:
    """Build a Hypothesis strategy generating well-formed `PolyForm` instances.

    Args:
        names: Allowed variable names.
        max_depth: Maximum nesting depth of `Floor` atoms.

    Returns:
        Hypothesis strategy yielding `PolyForm` values.
    """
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
    """Sum a list of `PolyForm`s starting from constant 0.

    Args:
        forms: Forms to add.

    Returns:
        The summed `PolyForm`.
    """
    out = sr.forms.const(0)
    for f in forms:
        out = sr.forms.add(out, f)
    return out


@pytest.mark.skipif(_LEAN_SESSION is None, reason="Lean runner not available")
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
    """Cross-check Lean `computeSide` against Python `_side` across random forms and comparisons."""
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


@pytest.mark.skipif(_LEAN_SESSION is None, reason="Lean runner not available")
@settings(max_examples=40, deadline=None)
@given(
    size0=_form_strategy(max_depth=2),
    size1=_form_strategy(max_depth=1),
    claim0=_form_strategy(max_depth=1),
    below0=st.lists(st.integers(0, 8), max_size=3).map(tuple),
    div0=st.integers(1, 4),
    zeros=st.integers(0, 3),
    out_deg=st.integers(0, 5),
    known=st.booleans(),
)
def test_differential_random_side_poly_bounds(
    size0: PolyForm,
    size1: PolyForm,
    claim0: PolyForm,
    below0: tuple[int, ...],
    div0: int,
    zeros: int,
    out_deg: int,
    known: bool,
) -> None:
    """Cross-check Lean `computeSidePoly` against Python `_side` with explicit `output_degree`."""
    sizes = {(0, 0): size0, (0, 1): size1}
    claim = (claim0,) if known else None
    cmp = Compares(
        below={(0, 0): below0} if below0 else {},
        divisor={(0, 0): div0} if div0 > 1 else {},
        output_degree=lambda _s, _n: out_deg,
    )
    vm = _var_map(size0, size1, *(claim or ()))
    if not vm:
        return
    q = _Question(tuple(vm.keys()), sizes, claim, (size0, size1), {})
    cmds = [
        _encode_side_poly_cmd([size0, size1], [size0, size1], claim, cmp, idx, vm, zeros, out_deg)
        for idx in vm.values()
    ]
    expected = [str(_side(q, cmp, name, zeros)) for name in vm]
    assert _run_lean_commands(cmds) == expected
    if out_deg == 0:
        legacy_cmds = [
            _encode_side_cmd([size0, size1], [size0, size1], claim, cmp, idx, vm, zeros) for idx in vm.values()
        ]
        assert _run_lean_commands(legacy_cmds) == expected

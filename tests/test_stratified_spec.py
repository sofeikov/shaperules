"""Unit, property, and benchmark-corpus tests for the Artifact 2F `Stratified_LIA_MDO` specification."""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import z3
from experimental.tensor_nia.qf_mdo_ir import LogRational, LoweringStatus, lower_to_mdo_ir, verify_log_inequality
from experimental.tensor_nia.smt_classifier import Fragment, Subtag, classify_assertions
from experimental.tensor_nia.stratified_ir import (
    CongruenceKind,
    PrimePinConstraint,
    PrimePinKind,
    StratifiedStatus,
    UnaryCongruence,
    UnitGroupConstraint,
    UnitGroupStatus,
    compute_congruence_rounding_witness,
    compute_generator_moduli,
    extract_stratified_components,
    merge_unary_congruences,
    solve_unit_group_residues,
    verify_unit_group_residues,
)
from hypothesis import given, settings
from hypothesis import strategies as st

_ROOT = Path(__file__).resolve().parent.parent
_QUERIES_DIR = _ROOT / "experimental" / "tensor_nia" / "benchmarks" / "queries"
_REP_DIR = _QUERIES_DIR / "representative"
_STRATIFIED_FILES: tuple[str, ...] = (
    "16_stratified_lia_mdo_b721835a50.smt2",
    "17_stratified_lia_mdo_81cfcec4c5.smt2",
    "18_stratified_lia_mdo_571ffbd1f4.smt2",
    "19_stratified_lia_mdo_70fcc20f0a.smt2",
)


def _vars(*names: str) -> tuple[z3.Context, list[z3.ArithRef]]:
    """Create a fresh Z3 context and integer variables for the given names.

    Args:
        *names: Raw Z3 symbol names to declare.

    Returns:
        A pair `(ctx, vars_list)` owning the newly declared Z3 `Int` symbols.
    """
    ctx = z3.Context()
    return ctx, [z3.Int(name, ctx=ctx) for name in names]


def _parse_smt2_file(path: Path) -> list[Any]:
    """Parse a committed `.smt2` benchmark file into a list of Z3 assertion ASTs.

    Args:
        path: Path to an `.smt2` file under `experimental/tensor_nia/benchmarks/queries/`.

    Returns:
        List of Z3 boolean assertion expressions parsed into a fresh `z3.Context`.
    """
    clean = "\n".join(
        ln
        for ln in path.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith(("(set-logic", "(set-info", "(check-sat"))
    )
    return list(z3.parse_smt2_string(clean, ctx=z3.Context()))


def test_unary_congruence_crt_decomposition_unit_cases() -> None:
    """CRT decomposition separates zero-residue lower bounds from exact pins plus unit groups."""
    # Trivial modulus `m = 1`: tautology, no pins or unit constraints.
    triv = UnaryCongruence("x", 0, 1, 0)
    assert triv.kind is CongruenceKind.TRIVIAL
    triv_dec = triv.decompose()
    assert triv_dec.kind is CongruenceKind.TRIVIAL
    assert triv_dec.requires_positive is False
    assert triv_dec.prime_pins == ()
    assert triv_dec.unit_constraints == ()
    assert triv.eval({"x": 0}) is True

    # Pure zero-residue `x == 0 (mod 12)` (`12 = 2^2 * 3`): pure lower bounds only.
    zero12 = UnaryCongruence("x", 0, 12, 0)
    assert zero12.kind is CongruenceKind.ZERO_RESIDUE
    z_dec = zero12.decompose()
    assert z_dec.requires_positive is False
    assert z_dec.unit_constraints == ()
    assert z_dec.prime_pins == (
        PrimePinConstraint("x", 2, PrimePinKind.LOWER_BOUND, 2),
        PrimePinConstraint("x", 3, PrimePinKind.LOWER_BOUND, 1),
    )

    # Mixed prime-power `x == 18 (mod 72)` (`72 = 2^3 * 3^2`):
    # p=2: 18 % 8 == 2 -> v_2(x) == 1 and (x/2) == 1 (mod 4)
    # p=3: 18 % 9 == 0 -> v_3(x) >= 2
    mixed = UnaryCongruence("x", 18, 72, 10)
    assert mixed.kind is CongruenceKind.NONZERO_RESIDUE
    m_dec = mixed.decompose()
    assert m_dec.requires_positive is True
    assert m_dec.prime_pins == (
        PrimePinConstraint("x", 2, PrimePinKind.EXACT_PIN, 1),
        PrimePinConstraint("x", 3, PrimePinKind.LOWER_BOUND, 2),
    )
    assert m_dec.unit_constraints == (
        UnitGroupConstraint("x", 2, 2, 1, pin_exponent=1),
    )
    assert m_dec.unit_constraints[0].modulus == 4
    assert mixed.eval({"x": 18}) is True and m_dec.eval_positive({"x": 18}) is True
    assert mixed.eval({"x": 54}) is False and m_dec.eval_positive({"x": 54}) is False
    assert mixed.eval({"x": 90}) is True and m_dec.eval_positive({"x": 90}) is True

    # Negative residue normalization: `-1 mod 8 == 7`.
    neg_res = UnaryCongruence("x", -1, 8, 0)
    assert neg_res.residue == 7
    assert neg_res.decompose().unit_constraints == (UnitGroupConstraint("x", 2, 3, 7, pin_exponent=0),)

    # Validation errors on invalid moduli, bounds, primes, and non-units.
    with pytest.raises(ValueError):
        UnaryCongruence("x", 0, 0, 0)
    with pytest.raises(ValueError):
        UnaryCongruence("x", 0, 4, -1)
    with pytest.raises(ValueError):
        PrimePinConstraint("x", 4, PrimePinKind.EXACT_PIN, 1)
    with pytest.raises(ValueError):
        PrimePinConstraint("x", 2, PrimePinKind.LOWER_BOUND, 0)
    with pytest.raises(ValueError):
        UnitGroupConstraint("x", 2, 2, 2)
    with pytest.raises(ValueError):
        UnitGroupConstraint("x", 9, 1, 2)


@given(
    modulus=st.integers(min_value=1, max_value=180),
    raw_residue=st.integers(min_value=-50, max_value=200),
    lower_bound=st.integers(min_value=0, max_value=25),
    x=st.integers(min_value=1, max_value=240),
)
@settings(max_examples=150, deadline=None)
def test_unary_congruence_crt_decomposition_equivalence_property(
    modulus: int,
    raw_residue: int,
    lower_bound: int,
    x: int,
) -> None:
    """CRT decomposition matches `UnaryCongruence.eval` on every positive integer `x`.

    Args:
        modulus: Positive congruence modulus `m >= 1`.
        raw_residue: Arbitrary integer residue (normalized modulo `modulus`).
        lower_bound: Non-negative progression threshold `L >= 0`.
        x: Strictly positive candidate integer `x >= 1`.
    """
    cong = UnaryCongruence("x", raw_residue, modulus, lower_bound)
    dec = cong.decompose()
    env = {"x": x}
    assert dec.eval_positive(env) == cong.eval(env)
    if cong.eval({"x": 0}):
        assert not dec.requires_positive
    else:
        assert dec.requires_positive


def test_merge_unary_congruences_compatible_and_incompatible() -> None:
    """`merge_unary_congruences` merges compatible systems via CRT and rejects conflicts."""
    c1 = UnaryCongruence("a", 2, 4, 2)
    c2 = UnaryCongruence("a", 1, 3, 5)
    merged = merge_unary_congruences([c1, c2])
    assert merged == UnaryCongruence("a", 10, 12, 5)
    for x in range(0, 60):
        assert merged.eval({"a": x}) == (c1.eval({"a": x}) and c2.eval({"a": x}))

    # Incompatible: `a == 2 (mod 4)` vs `a == 0 (mod 4)` (benchmarks 16, 17, 19).
    assert merge_unary_congruences([UnaryCongruence("a", 2, 4, 2), UnaryCongruence("a", 0, 4, 0)]) is None
    assert merge_unary_congruences([UnaryCongruence("a", 3, 4, 3), UnaryCongruence("a", 0, 4, 0)]) is None

    with pytest.raises(ValueError):
        merge_unary_congruences([])
    with pytest.raises(ValueError):
        merge_unary_congruences([UnaryCongruence("a", 1, 2), UnaryCongruence("b", 1, 2)])


def test_extract_stratified_components_all_four_committed_benchmarks() -> None:
    """All four committed `Stratified_LIA_MDO` `.smt2` benchmarks extract as single-interface stratified."""
    for filename in _STRATIFIED_FILES:
        path = _REP_DIR / filename
        assert path.exists(), f"Missing benchmark file {path}"
        assertions = _parse_smt2_file(path)
        decomp = extract_stratified_components(assertions, z3=z3)
        assert decomp.status is StratifiedStatus.STRATIFIED_SINGLE_INTERFACE, filename
        assert len(decomp.lia_components) == 1, filename
        comp = decomp.lia_components[0]
        assert comp.interface_var == "v:a", filename
        assert comp.is_single_interface is True
        assert comp.private_vars == ()
        if filename.startswith("18_"):
            assert decomp.has_disjunction is True
            assert decomp.mdo_core is None
            assert set(decomp.mdo_vars) == {"v:a", "v:b", "v:c", "v:d"}
        else:
            assert decomp.has_disjunction is False
            assert decomp.mdo_core is not None
            assert set(decomp.mdo_vars) == {"v:a", "v:b", "v:c"}
            assert len(decomp.mdo_core.divisibilities) == 1
            assert decomp.mdo_core.divisibilities[0].modulus == 4


def test_extract_stratified_components_topologies_and_private_bound_coupling() -> None:
    """`extract_stratified_components` classifies stratified, decoupled, pure, cyclic, and mixed queries."""
    # Single-interface stratified with two independent floor components and private bounds.
    ctx, (b, h, w, h1, w1, l_var) = _vars("v:b", "v:h", "v:w", "v:h1", "v:w1", "v:L")
    strat_assertions = [
        b >= 1,
        h >= 4,
        w >= 2,
        h1 >= 0,
        w1 >= 0,
        l_var >= 0,
        h1 == (h + 1) / 2,
        w1 == (w + 1) / 2,
        b * h1 * w1 == b * l_var,
        h1 < w1,
    ]
    dec = extract_stratified_components(strat_assertions, z3=z3)
    assert dec.status is StratifiedStatus.STRATIFIED_SINGLE_INTERFACE
    assert dec.mdo_core is not None
    assert len(dec.lia_components) == 2
    assert {c.interface_var for c in dec.lia_components} == {"v:h1", "v:w1"}
    by_iface = {c.interface_var: c for c in dec.lia_components}
    assert by_iface["v:h1"].private_vars == ("v:h",)
    assert by_iface["v:w1"].private_vars == ("v:w",)

    # Adding `h < w` couples private variables across the two components -> `NON_STRATIFIED_CYCLIC`.
    cyc_private = extract_stratified_components([*strat_assertions, h < w], z3=z3)
    assert cyc_private.status is StratifiedStatus.NON_STRATIFIED_CYCLIC
    assert len(cyc_private.lia_components) == 1
    assert cyc_private.lia_components[0].interface_vars == ("v:h1", "v:w1")

    # Decoupled additive component (0 interface variables).
    ctx2, (x, y, z, u, v) = _vars("v:x", "v:y", "v:z", "v:u", "v:v")
    decoupled = extract_stratified_components([x >= 1, y >= 1, z >= 1, x * y == z, u + v == 5], z3=z3)
    assert decoupled.status is StratifiedStatus.STRATIFIED_DECOUPLED
    assert len(decoupled.lia_components) == 1
    assert decoupled.lia_components[0].interface_var is None
    assert decoupled.lia_components[0].interface_vars == ()
    assert decoupled.lia_components[0].private_vars == ("v:u", "v:v")

    # Pure `QF_MDO`, pure `QF_LIA`, and mixed nonlinear rejection.
    pure_mdo = extract_stratified_components([x >= 1, y >= 1, z >= 1, x * y == z], z3=z3)
    assert pure_mdo.status is StratifiedStatus.PURE_MDO
    assert pure_mdo.mdo_core is not None
    pure_lia = extract_stratified_components([x >= 0, y >= 0, x + y == 7], z3=z3)
    assert pure_lia.status is StratifiedStatus.PURE_LIA
    outside = extract_stratified_components([x >= 0, y >= 0, z >= 0, x * y + z == 5], z3=z3)
    assert outside.status is StratifiedStatus.OUTSIDE_FRAGMENT

    # Two additive definitions sharing the same single interface variable stay single-interface.
    ctx3, (h, k, h1, b, c, p0) = _vars("v:h", "v:k", "v:h1", "v:b", "v:c", "p:0")
    shared_iface = extract_stratified_components(
        [
            h >= 0,
            k >= 0,
            h1 >= 0,
            b >= 1,
            c >= 1,
            p0 == b * h1,
            p0 == c,
            h1 == (h + 1) / 2,
            h1 == 2 * k + 1,
        ],
        z3=z3,
    )
    assert shared_iface.status is StratifiedStatus.STRATIFIED_SINGLE_INTERFACE
    assert len(shared_iface.lia_components) == 1
    assert shared_iface.lia_components[0].interface_var == "v:h1"
    assert shared_iface.lia_components[0].private_vars == ("v:h", "v:k")

    # Explicit `BoolVal(False)` contradiction is preserved in `mdo_core`.
    contra = extract_stratified_components([b >= 1, c >= 1, b * c == 4, z3.BoolVal(False, ctx=ctx3)], z3=z3)
    assert contra.status is StratifiedStatus.PURE_MDO
    assert contra.mdo_core is not None
    assert contra.mdo_core.propagate_signs().consistent is False

    # Empty `Or([])` and `Not(And([]))` are contradictions (`False`) rather than dropped tautologies.
    ctx4, (a4, b4) = _vars("v:a", "v:b")
    for empty_contra in (z3.Or([], ctx4), z3.Not(z3.And([], ctx4))):
        res = extract_stratified_components([a4 >= 0, b4 >= 0, a4 * b4 == 2, empty_contra], z3=z3)
        assert res.status is StratifiedStatus.PURE_MDO
        assert res.mdo_core is not None
        assert res.mdo_core.propagate_signs().consistent is False
        assert res.mdo_core.eval({"v:a": 1, "v:b": 2}) is False

    # Empty `And([])` and `Not(Or([]))` remain tautologies accepting `a=1, b=2`.
    for empty_taut in (z3.And([], ctx4), z3.Not(z3.Or([], ctx4))):
        res = extract_stratified_components([a4 >= 0, b4 >= 0, a4 * b4 == 2, empty_taut], z3=z3)
        assert res.status is StratifiedStatus.PURE_MDO
        assert res.mdo_core is not None
        assert res.mdo_core.propagate_signs().consistent is True
        assert res.mdo_core.eval({"v:a": 1, "v:b": 2}) is True


def test_extract_stratified_components_rejects_unbounded_negative_mdo_vars() -> None:
    """`extract_stratified_components` rejects MDO variables lacking an explicit `>= 0` lower bound."""
    ctx, (a, b, c, d) = _vars("v:a", "v:b", "v:c", "v:d")
    neg_strat = [a < 0, b >= 1, c >= 0, d >= 0, a * b <= c, c == d + 2]

    # Confirm the formula is genuinely SAT in Z3 (e.g. a=-1, b=1, c=2, d=0).
    solver = z3.Solver(ctx=ctx)
    solver.add(*neg_strat)
    assert solver.check() == z3.sat

    decomp = extract_stratified_components(neg_strat, z3=z3)
    assert decomp.status is StratifiedStatus.OUTSIDE_FRAGMENT
    assert decomp.mdo_core is None
    assert "v:a" in decomp.reason

    # Same check applies on pure-MDO queries without an explicit `>= 0` lower bound.
    neg_pure = extract_stratified_components([a < 0, b >= 1, a * b <= 0], z3=z3)
    assert neg_pure.status is StratifiedStatus.OUTSIDE_FRAGMENT
    assert neg_pure.mdo_core is None
    assert "v:a" in neg_pure.reason

    # `Not(a <= -1)` proves `a >= 0` over integers and lowers cleanly.
    nonneg_strat = extract_stratified_components(
        [z3.Not(a <= -1), b >= 1, c >= 0, d >= 0, a * b <= c, c == d + 2],
        z3=z3,
    )
    assert nonneg_strat.status is StratifiedStatus.STRATIFIED_SINGLE_INTERFACE
    assert nonneg_strat.mdo_core is not None
    assert nonneg_strat.mdo_core.propagate_signs().consistent is True


def test_extract_stratified_components_drops_trivial_nonneg_atoms_and_lowers_all_qf_mdo_corpus() -> None:
    """`extract_stratified_components` drops trivial non-negative guards and lowers every conjunctive `QF_MDO` query."""
    ctx, (a, b, c, d, h) = _vars("v:a", "v:b", "v:c", "v:d", "v:h")
    trivial_mdo = [a >= 0, b >= 0, c >= 0, d >= 0, a * b == c * d, a * b + c >= 0]
    assert classify_assertions(trivial_mdo, z3=z3).bucket is Fragment.QF_MDO
    decomp = extract_stratified_components(trivial_mdo, z3=z3)
    assert decomp.status is StratifiedStatus.PURE_MDO
    assert decomp.mdo_core is not None
    assert decomp.mdo_core.eval({"v:a": 2, "v:b": 3, "v:c": 1, "v:d": 6}) is True
    assert decomp.mdo_core.eval({"v:a": 2, "v:b": 3, "v:c": 1, "v:d": 5}) is False

    # Stratified query with a trivial nonlinear guard also stays single-interface stratified.
    trivial_strat = [a >= 0, b >= 0, c >= 0, d >= 0, h >= 0, a == (h + 1) / 2, a * b == c * d, a * b + c >= 0]
    assert classify_assertions(trivial_strat, z3=z3).bucket is Fragment.STRATIFIED_LIA_MDO
    strat_dec = extract_stratified_components(trivial_strat, z3=z3)
    assert strat_dec.status is StratifiedStatus.STRATIFIED_SINGLE_INTERFACE
    assert strat_dec.mdo_core is not None

    # Every committed conjunctive `QF_MDO` benchmark lowers cleanly through `extract_stratified_components`.
    qf_mdo_count = 0
    for path in sorted(_QUERIES_DIR.rglob("*.smt2")):
        assertions = _parse_smt2_file(path)
        cls = classify_assertions(assertions, z3=z3)
        if cls.bucket is not Fragment.QF_MDO:
            continue
        qf_mdo_count += 1
        res = extract_stratified_components(assertions, z3=z3)
        assert res.status is StratifiedStatus.PURE_MDO, f"{path}: {res.status} ({res.reason})"
        if Subtag.HAS_DISJUNCTION in cls.subtags:
            assert res.has_disjunction is True
            assert res.mdo_core is None
        else:
            assert res.has_disjunction is False
            assert res.mdo_core is not None, f"{path}: expected lowered mdo_core"
    assert qf_mdo_count >= 14


def test_solve_unit_group_residues_quadratic_nonresidue_unsat() -> None:
    """`x^2 == y, x == 1 (mod 2), y == 3 (mod 4)` is UNSAT in `(Z/4Z)*` despite feasible `S_2`."""
    # Generator for `x^2 == y`: `(x, y) = (m_1, m_1^2)` -> `g_1 = (1, 2)`.
    uc_x = UnaryCongruence("x", 1, 2).decompose().unit_constraints
    uc_y = UnaryCongruence("y", 3, 4).decompose().unit_constraints
    sol = solve_unit_group_residues(
        variables=("x", "y"),
        generators=((1, 2),),
        base_x0={"x": 1, "y": 1},
        unit_constraints=(*uc_x, *uc_y),
        forbidden_moduli=(2,),
    )
    assert sol.status is UnitGroupStatus.UNSAT
    assert sol.generator_moduli == (4,)
    assert sol.residues is None
    assert sol.all_solutions == ()


def test_solve_unit_group_residues_riesz_2x2_sat_and_unsat() -> None:
    """2x2 Riesz reshape `a*h1 == c*w1` solves multi-prime unit congruences and rejects mismatches."""
    # Variables: `(a, h1, c, w1)`.
    # Riesz basis: a = m1*m2, h1 = m3*m4, c = m1*m3, w1 = m2*m4.
    variables = ("a", "h1", "c", "w1")
    generators = (
        (1, 0, 1, 0),  # m1
        (1, 0, 0, 1),  # m2
        (0, 1, 1, 0),  # m3
        (0, 1, 0, 1),  # m4
    )
    # Congruences from Spec Section 4 Trace 5 plus an odd prime mod 5:
    # a == 7 (mod 8), h1 == 1 (mod 2) & h1 == 2 (mod 5), c == 5 (mod 8), w1 == 3 (mod 4) & w1 == 3 (mod 5).
    congs = (
        UnaryCongruence("a", 7, 8),
        UnaryCongruence("h1", 7, 10),  # == 1 (mod 2) and == 2 (mod 5)
        UnaryCongruence("c", 5, 8),
        UnaryCongruence("w1", 3, 20),  # == 3 (mod 4) and == 3 (mod 5)
    )
    unit_constraints = tuple(uc for cong in congs for uc in cong.decompose().unit_constraints)
    sol = solve_unit_group_residues(
        variables=variables,
        generators=generators,
        base_x0={"a": 1, "h1": 1, "c": 1, "w1": 1},
        unit_constraints=unit_constraints,
        max_solutions=4,
    )
    assert sol.status is UnitGroupStatus.SAT
    assert sol.residues is not None
    assert sol.generator_moduli == (8, 40, 40, 20)
    assert len(sol.all_solutions) == 4
    for cand in sol.all_solutions:
        assert verify_unit_group_residues(
            variables, generators, {"a": 1, "h1": 1, "c": 1, "w1": 1}, unit_constraints, sol.generator_moduli, cand
        )
        # Plugging m_j = rho_j directly satisfies all congruences and a*h1 == c*w1!
        vals = {
            name: math.prod(cand[j] ** generators[j][idx] for j in range(4))
            for idx, name in enumerate(variables)
        }
        assert vals["a"] * vals["h1"] == vals["c"] * vals["w1"]
        assert all(cong.eval(vals) for cong in congs)

    # Incompatible product residue mod 8: a==7, h1==1, c==5, w1==1 gives a*h1 == 7 != 5 == c*w1 (mod 8).
    bad_congs = (
        UnaryCongruence("a", 7, 8),
        UnaryCongruence("h1", 1, 8),
        UnaryCongruence("c", 5, 8),
        UnaryCongruence("w1", 1, 8),
    )
    bad_ucs = tuple(uc for cong in bad_congs for uc in cong.decompose().unit_constraints)
    bad_sol = solve_unit_group_residues(
        variables=variables,
        generators=generators,
        base_x0={"a": 1, "h1": 1, "c": 1, "w1": 1},
        unit_constraints=bad_ucs,
    )
    assert bad_sol.status is UnitGroupStatus.UNSAT


def test_solve_unit_group_residues_nonzero_base_and_edge_cases() -> None:
    """`solve_unit_group_residues` handles nontrivial `x0`, pinned valuations, `s == 0`, and validation."""
    # `x == 18 (mod 72)` has pin `v_2(x) == 1` and `(x / 2) == 1 (mod 4)`, `v_3(x) >= 2`.
    # Base `x0 = 18 = 2^1 * 3^2`, generator `x = 18 * m_1` with forbidden modulus `2`.
    dec = UnaryCongruence("x", 18, 72).decompose()
    sol = solve_unit_group_residues(
        variables=("x",),
        generators=((1,),),
        base_x0={"x": 18},
        unit_constraints=dec.unit_constraints,
        forbidden_moduli=(2,),
        max_solutions=None,
    )
    assert sol.status is UnitGroupStatus.SAT
    assert sol.generator_moduli == (4,)
    assert sol.all_solutions == ((1,),)

    # Wrong base valuation `v_2(x0) == 2 != 1` returns UNSAT immediately.
    bad_pin = solve_unit_group_residues(
        variables=("x",),
        generators=((1,),),
        base_x0={"x": 36},
        unit_constraints=dec.unit_constraints,
    )
    assert bad_pin.status is UnitGroupStatus.UNSAT

    # Zero generators (`s == 0`) evaluates directly on `base_x0`.
    s0_sat = solve_unit_group_residues(("x",), (), {"x": 18}, dec.unit_constraints)
    assert s0_sat.status is UnitGroupStatus.SAT and s0_sat.residues == ()
    s0_unsat = solve_unit_group_residues(("x",), (), {"x": 54}, dec.unit_constraints)
    assert s0_unsat.status is UnitGroupStatus.UNSAT

    # Generator not touching constrained variable: modulus stays `1` (`M_j == 1` edge case).
    no_touch = solve_unit_group_residues(
        variables=("x", "y"),
        generators=((0, 1),),
        base_x0={"x": 18, "y": 1},
        unit_constraints=dec.unit_constraints,
    )
    assert no_touch.status is UnitGroupStatus.SAT
    assert no_touch.generator_moduli == (1,)
    assert no_touch.residues == (1,)

    # Regression for slice-minimal H_p correction (qf-mdo-spec.md Lemma 3.1 / stratified-spec.md Lemma 2F.1):
    # Pure QF_MDO example: `a*b == c*d /\ 4 !| a /\ 3 !| a /\ 8 <= a <= 10` has unique `a = 10`
    # (witness `(10, 1, 10, 1)`). Verify it lowers cleanly as pure `QF_MDO`.
    ctx_hp, (za, zb, zc, zd) = _vars("v:a", "v:b", "v:c", "v:d")
    hp_lower = lower_to_mdo_ir(
        [
            za >= 1,
            zb >= 1,
            zc >= 1,
            zd >= 1,
            za * zb == zc * zd,
            z3.Not(za % 4 == 0),
            z3.Not(za % 3 == 0),
            za >= 8,
            za <= 10,
        ],
        z3=z3,
    )
    assert hp_lower.status is LoweringStatus.LOWERED and hp_lower.system is not None
    assert hp_lower.system.eval({"v:a": 10, "v:b": 1, "v:c": 10, "v:d": 1}) is True

    # With the buggy componentwise-minimal base `h_2 = h_3 = (0, 0, 0, 0)` (`x0 = (1, 1, 1, 1)`),
    # `a in F_2 cap F_3` gives `M_1 = M_2 = 6`, forcing `gcd(a, 6) == 1`, empty in `[8, 10]`.
    # With the slice-minimal base `h_2 = (1, 0, 1, 0), h_3 = (0, 0, 0, 0)` (`x0 = (2, 1, 2, 1)`),
    # `(m1, m2, m3, m4) = (5, 1, 1, 1)` (coprime to `(6, 6, 1, 1)`) gives `(10, 1, 10, 1)`!
    riesz_vars = ("a", "b", "c", "d")
    riesz_gens = ((1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1))
    forbid_2_3 = (6, 6, 1, 1)
    assert compute_generator_moduli(riesz_vars, riesz_gens, (), forbidden_moduli=forbid_2_3) == forbid_2_3

    odd_base = {"a": 1, "b": 1, "c": 1, "d": 1}
    odd_a_in_range = [
        odd_base["a"] * m1 * m2
        for m1 in range(1, 11)
        for m2 in range(1, 11)
        if 8 <= odd_base["a"] * m1 * m2 <= 10
        and math.gcd(m1, 6) == 1
        and math.gcd(m2, 6) == 1
    ]
    assert odd_a_in_range == []

    slice_base = {"a": 2, "b": 1, "c": 2, "d": 1}
    m1, m2, m3, m4 = (5, 1, 1, 1)
    assert math.gcd(m1, 6) == 1 and math.gcd(m2, 6) == 1
    witness_10 = {
        "a": slice_base["a"] * m1 * m2,
        "b": slice_base["b"] * m3 * m4,
        "c": slice_base["c"] * m1 * m3,
        "d": slice_base["d"] * m2 * m4,
    }
    assert witness_10 == {"a": 10, "b": 1, "c": 10, "d": 1}
    assert hp_lower.system.eval(
        {"v:a": witness_10["a"], "v:b": witness_10["b"], "v:c": witness_10["c"], "v:d": witness_10["d"]}
    ) is True

    # Full enumeration (`max_solutions=None`) with an inactive generator carrying a forbidden prime:
    # `x = 18 * m_1`, `y = m_2`, `M = (4, 6)` -> `rho_1 == 1 (mod 4)` and `rho_2 in (Z/6Z)* = {1, 5}`.
    enum_inactive = solve_unit_group_residues(
        variables=("x", "y"),
        generators=((1, 0), (0, 1)),
        base_x0={"x": 18, "y": 1},
        unit_constraints=dec.unit_constraints,
        forbidden_moduli=(2, 6),
        max_solutions=None,
    )
    assert enum_inactive.status is UnitGroupStatus.SAT
    assert enum_inactive.generator_moduli == (4, 6)
    assert set(enum_inactive.all_solutions) == {(1, 1), (1, 5)}

    with pytest.raises(ValueError):
        compute_generator_moduli(("x", "x"), ((1, 0),), ())
    with pytest.raises(ValueError):
        compute_generator_moduli(("x",), ((-1,),), ())
    with pytest.raises(ValueError):
        solve_unit_group_residues(("x",), ((1,),), {"x": 0}, ())


def test_end_to_end_stratified_riesz_witness_trace5() -> None:
    """End-to-end Trace 5: 4 components and all 5 inequality rows with interior `(log 3, log 3, log 4, log 2)`."""
    # Verify component extraction on the Trace 5 formula finds all four single-interface components.
    ctx, (za, zh1, zc, zw1, zk, zw) = _vars("v:a", "v:h1", "v:c", "v:w1", "v:k", "v:w")
    trace5_decomp = extract_stratified_components(
        [
            za >= 0,
            zh1 >= 0,
            zc >= 0,
            zw1 >= 0,
            zk >= 1,
            zw >= 0,
            zh1 == 2 * zk + 1,
            zw1 == (zw + 1) / 2,
            zw % 8 == 5,
            za * zh1 == zc * zw1,
            zc % 8 == 5,
            za % 8 == 7,
            za < zc,
            zw1 < zh1,
        ],
        z3=z3,
    )
    assert trace5_decomp.status is StratifiedStatus.STRATIFIED_SINGLE_INTERFACE
    assert {c.interface_var for c in trace5_decomp.lia_components} == {"v:a", "v:c", "v:h1", "v:w1"}

    variables = ("a", "h1", "c", "w1")
    generators = (
        (1, 0, 1, 0),  # m1
        (1, 0, 0, 1),  # m2
        (0, 1, 1, 0),  # m3
        (0, 1, 0, 1),  # m4
    )
    congs = (
        UnaryCongruence("a", 7, 8, 7),
        UnaryCongruence("h1", 1, 2, 3),
        UnaryCongruence("c", 5, 8, 5),
        UnaryCongruence("w1", 3, 4, 3),
    )
    unit_constraints = tuple(uc for cong in congs for uc in cong.decompose().unit_constraints)
    base_x0 = {"a": 1, "h1": 1, "c": 1, "w1": 1}
    ug = solve_unit_group_residues(variables, generators, base_x0, unit_constraints, forbidden_moduli=(2, 2, 2, 2))
    assert ug.status is UnitGroupStatus.SAT and ug.residues is not None

    # All five inequalities in log(m) built by Section 3.1:
    #   a < c    <=> lam_2 - lam_3 < 0
    #   h1 >= 3  <=> -lam_3 - lam_4 < -log(3)
    #   w1 >= 3  <=> -lam_2 - lam_4 < -log(3)
    #   a >= 7   <=> -lam_1 - lam_2 < -log(7)
    #   c >= 5   <=> -lam_1 - lam_3 < -log(5)
    alpha = (
        (0, 1, -1, 0),
        (0, 0, -1, -1),
        (0, -1, 0, -1),
        (-1, -1, 0, 0),
        (-1, 0, -1, 0),
    )
    log_rhs = (
        LogRational.zero(),
        -LogRational.from_int(3),
        -LogRational.from_int(3),
        -LogRational.from_int(7),
        -LogRational.from_int(5),
    )
    interior = (
        LogRational.from_int(3),
        LogRational.from_int(3),
        LogRational.from_int(4),
        LogRational.from_int(2),
    )
    ray = (1, 1, 2, 1)
    witness = compute_congruence_rounding_witness(
        alpha=alpha,
        log_rhs=log_rhs,
        interior=interior,
        ray=ray,
        moduli=ug.generator_moduli,
        target_residues=ug.residues,
    )
    m1, m2, m3, m4 = witness.m_values
    vals = {"a": m1 * m2, "h1": m3 * m4, "c": m1 * m3, "w1": m2 * m4}
    assert vals["a"] * vals["h1"] == vals["c"] * vals["w1"]
    assert vals["a"] < vals["c"]
    assert vals["w1"] < vals["h1"]
    assert vals["a"] >= 7 and vals["c"] >= 5 and vals["h1"] >= 3 and vals["w1"] >= 3
    assert all(cong.eval(vals) for cong in congs)
    # Lift back into the original private LIA variables `k` and `w`!
    assert (vals["h1"] - 1) % 2 == 0
    k_val = (vals["h1"] - 1) // 2
    w_val = 2 * vals["w1"] - 1
    assert k_val >= 1 and vals["h1"] == 2 * k_val + 1
    assert w_val % 8 == 5 and vals["w1"] == (w_val + 1) // 2


def test_congruence_rounding_witness_validation_and_zero_rows() -> None:
    """`compute_congruence_rounding_witness` handles 0 rows, `M_j == 1`, negative targets, and tight cones."""
    lam = (LogRational.from_int(2), LogRational.from_int(3))
    w_empty = compute_congruence_rounding_witness((), (), lam, (1, 1), (1, 8), (0, -3))
    assert w_empty.k_shift == 1
    assert w_empty.m_values[0] >= 2 and w_empty.m_values[1] >= 2
    assert w_empty.m_values[1] % 8 == 5
    assert w_empty.target_residues == (1, 5)

    # Tight irrational-log cone with nonzero coprime residues `(5 mod 6, 17 mod 30)`.
    alpha_tight = ((2, -3), (-1, 1))
    rhs_tight = (
        LogRational.from_fraction(Fraction(9, 8)).scale(Fraction(1, 6)),
        LogRational.from_int(2).scale(Fraction(1, 3)),
    )
    interior_tight = (
        LogRational.from_int(2).scale(Fraction(3, 2)),
        LogRational.from_int(2),
    )
    w_tight = compute_congruence_rounding_witness(
        alpha_tight, rhs_tight, interior_tight, (3, 2), (6, 30), (5, 17)
    )
    assert w_tight.m_values[0] % 6 == 5 and w_tight.m_values[1] % 30 == 17
    for row, rhs in zip(alpha_tight, rhs_tight, strict=True):
        assert verify_log_inequality(row, w_tight.m_values, rhs)

    # Non-coprime target residue `gcd(2, 4) == 2 != 1` must raise `ValueError`.
    with pytest.raises(ValueError):
        compute_congruence_rounding_witness((), (), lam, (1, 1), (4, 8), (2, 5))
    # Length mismatch and bad recession ray must raise `ValueError`.
    with pytest.raises(ValueError):
        compute_congruence_rounding_witness((), (), lam, (1,), (1, 1), (1, 1))
    with pytest.raises(ValueError):
        compute_congruence_rounding_witness(((1, 0),), (LogRational.from_int(8),), lam, (1, 1), (1, 1), (1, 1))


@given(
    r0=st.integers(min_value=1, max_value=3),
    r1=st.integers(min_value=1, max_value=3),
    lam0_num=st.integers(min_value=2, max_value=8),
    lam1_num=st.integers(min_value=2, max_value=8),
    denom0=st.integers(min_value=1, max_value=3),
    denom1=st.integers(min_value=1, max_value=3),
    slack_n=st.integers(min_value=2, max_value=6),
    m0=st.integers(min_value=1, max_value=24),
    m1=st.integers(min_value=1, max_value=24),
    rho0_seed=st.integers(min_value=0, max_value=23),
    rho1_seed=st.integers(min_value=0, max_value=23),
)
@settings(max_examples=100, deadline=None)
def test_congruence_rounding_witness_random_cones_and_residues_property(
    r0: int,
    r1: int,
    lam0_num: int,
    lam1_num: int,
    denom0: int,
    denom1: int,
    slack_n: int,
    m0: int,
    m1: int,
    rho0_seed: int,
    rho1_seed: int,
) -> None:
    """Lemma 2F.2 constructs verified witnesses across random cones, moduli, and coprime residues.

    Args:
        r0: First coordinate of positive recession ray.
        r1: Second coordinate of positive recession ray.
        lam0_num: Integer > 1 for `interior[0] = (1/denom0)*log(lam0_num)`.
        lam1_num: Integer > 1 for `interior[1] = (1/denom1)*log(lam1_num)`.
        denom0: Denominator of `interior[0]`.
        denom1: Denominator of `interior[1]`.
        slack_n: Integer numerator giving positive slack `log(slack_n / (slack_n - 1))`.
        m0: First generator modulus `M_0 >= 1`.
        m1: Second generator modulus `M_1 >= 1`.
        rho0_seed: Seed selecting a coprime unit target residue in `(Z / M_0 Z)*`.
        rho1_seed: Seed selecting a coprime unit target residue in `(Z / M_1 Z)*`.
    """
    units0 = [u for u in range(1, m0 + 1) if math.gcd(u, m0) == 1]
    units1 = [u for u in range(1, m1 + 1) if math.gcd(u, m1) == 1]
    rho0 = units0[rho0_seed % len(units0)]
    rho1 = units1[rho1_seed % len(units1)]

    alpha = ((r1, -r0), (-r1, r0 - 1))
    interior = (
        LogRational.from_int(lam0_num).scale(Fraction(1, denom0)),
        LogRational.from_int(lam1_num).scale(Fraction(1, denom1)),
    )
    slack = LogRational.from_fraction(Fraction(slack_n, slack_n - 1))
    log_rhs = tuple(
        interior[0].scale(row[0]) + interior[1].scale(row[1]) + slack
        for row in alpha
    )
    witness = compute_congruence_rounding_witness(
        alpha=alpha,
        log_rhs=log_rhs,
        interior=interior,
        ray=(r0, r1),
        moduli=(m0, m1),
        target_residues=(rho0, rho1),
    )
    for val, mod, rho in zip(witness.m_values, (m0, m1), (rho0, rho1), strict=True):
        assert val >= 2
        assert math.gcd(val, mod) == 1
        assert val % mod == rho % mod
    for row, rhs in zip(alpha, log_rhs, strict=True):
        assert verify_log_inequality(row, witness.m_values, rhs)


@given(
    m_mod=st.sampled_from((4, 8, 9, 12, 15, 20, 24)),
    a_val=st.integers(min_value=1, max_value=120),
    b_val=st.integers(min_value=1, max_value=120),
)
@settings(max_examples=80, deadline=None)
def test_solve_unit_group_residues_completeness_on_product_property(
    m_mod: int,
    a_val: int,
    b_val: int,
) -> None:
    """`solve_unit_group_residues` always finds a valid residue tuple whenever a concrete model exists.

    Tests `x * y == z` (generators `(1, 0, 1)` and `(0, 1, 1)`) seeded from any concrete
    positive solution `(a_val, b_val, a_val * b_val)` with moduli `m_mod`.

    Args:
        m_mod: Composite or prime-power congruence modulus.
        a_val: Concrete positive value for `x`.
        b_val: Concrete positive value for `y`.
    """
    z_val = a_val * b_val
    congs = (
        UnaryCongruence("x", a_val % m_mod, m_mod),
        UnaryCongruence("y", b_val % m_mod, m_mod),
        UnaryCongruence("z", z_val % m_mod, m_mod),
    )
    decs = tuple(c.decompose() for c in congs)
    unit_constraints = tuple(uc for dec in decs for uc in dec.unit_constraints)

    # Extract the exact prime-power base `x0` on primes dividing `m_mod` from `(a_val, b_val, z_val)`.
    primes = {uc.prime for uc in unit_constraints}
    base_x0: dict[str, int] = {}
    for name, val in (("x", a_val), ("y", b_val), ("z", z_val)):
        part = 1
        for p in primes:
            tmp = val
            while tmp % p == 0:
                part *= p
                tmp //= p
        base_x0[name] = part

    sol = solve_unit_group_residues(
        variables=("x", "y", "z"),
        generators=((1, 0, 1), (0, 1, 1)),
        base_x0=base_x0,
        unit_constraints=unit_constraints,
        max_solutions=1,
    )
    assert sol.status is UnitGroupStatus.SAT
    assert sol.residues is not None
    assert verify_unit_group_residues(
        ("x", "y", "z"),
        ((1, 0, 1), (0, 1, 1)),
        base_x0,
        unit_constraints,
        sol.generator_moduli,
        sol.residues,
    )
    # Constructed `x = x0_x * rho_1, y = x0_y * rho_2, z = x0_z * rho_1 * rho_2` satisfies all unit constraints!
    r1, r2 = sol.residues
    env = {"x": base_x0["x"] * r1, "y": base_x0["y"] * r2, "z": base_x0["z"] * r1 * r2}
    assert env["x"] * env["y"] == env["z"]
    assert all(uc.eval_positive(env) for uc in unit_constraints)

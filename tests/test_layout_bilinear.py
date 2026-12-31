"""Unit, Hypothesis differential-soundness, and corpus tests for `Layout_Bilinear` solving."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import z3
from experimental.tensor_nia.layout_bilinear_solver import (
    LayoutRule,
    LayoutVerdict,
    QueryKind,
    _extract_lex_order,
    _poly_divmod_monic_linear,
    _poly_divmod_monomial,
    _poly_shift_nonneg,
    _univariate_linear_factors,
    _verify_full_model,
    solve_layout_bilinear,
)
from experimental.tensor_nia.smt_classifier import (
    Fragment,
    Poly,
    VarAtom,
    VarKind,
    _atom_sort_key,
    _extract_product_splits,
    _poly_add,
    _poly_mul,
    _PolyBuilder,
    classify_assertions,
    classify_var_kind,
)
from hypothesis import example, given, settings
from hypothesis import strategies as st

_ROOT = Path(__file__).resolve().parent.parent
_EXP_DIR = _ROOT / "experimental" / "tensor_nia"
_QUERIES_DIR = _EXP_DIR / "benchmarks" / "queries"
_SUMMARY_PATH = _EXP_DIR / "benchmarks" / "summary.json"


def _vars(*names: str) -> tuple[z3.Context, list[z3.ArithRef]]:
    """Create a fresh Z3 context and integer variables for the given names.

    Args:
        *names: Raw Z3 symbol names to declare.

    Returns:
        Pair `(ctx, var_list)` owning the newly declared Z3 `Int` variables.
    """
    ctx = z3.Context()
    return ctx, [z3.Int(name, ctx=ctx) for name in names]


def _lex_lt_z3(left: list[z3.ArithRef], right: list[z3.ArithRef]) -> Any:
    """Build the strict lexicographic ordering formula `left <lex right` in Z3.

    Args:
        left: Sequence of left-hand index variables `[i_0, ..., i_{d-1}]`.
        right: Sequence of right-hand index variables `[j_0, ..., j_{d-1}]`.

    Returns:
        Z3 boolean expression equivalent to `left <lex right`.
    """
    if len(left) == 1:
        return left[0] < right[0]
    parts: list[Any] = []
    for k in range(len(left)):
        prefix = [left[m] == right[m] for m in range(k)]
        parts.append(z3.And(*prefix, left[k] < right[k]) if prefix else left[k] < right[k])
    return z3.Or(*parts)


def _parse_smt2_file(path: Path) -> list[Any]:
    """Parse a committed `.smt2` benchmark file into a list of Z3 assertions.

    Args:
        path: Path to an `.smt2` benchmark file.

    Returns:
        List of Z3 boolean assertion expressions parsed into a fresh `z3.Context`.
    """
    clean = "\n".join(
        ln
        for ln in path.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith(("(set-logic", "(set-info", "(check-sat"))
    )
    return list(z3.parse_smt2_string(clean, ctx=z3.Context()))


def _check_concrete_fiber_sat(
    assertions: list[Any],
    dim_values: dict[str, int],
) -> Any:
    """Substitute concrete dimension values into `assertions` and check the `QF_LIA` fiber.

    Args:
        assertions: Original Z3 assertions.
        dim_values: Concrete integer assignment for dimension variables.

    Returns:
        Z3 check result (`z3.sat`, `z3.unsat`, or `z3.unknown`).
    """
    ctx = assertions[0].ctx
    var_map: dict[str, Any] = {}
    stack = list(assertions)
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            var_map[node.decl().name()] = node
        else:
            stack.extend(node.children())
    subs = [(var_map[k], z3.IntVal(v, ctx=ctx)) for k, v in dim_values.items() if k in var_map]
    solver = z3.SimpleSolver(ctx=ctx)
    solver.set("rlimit", 100_000)
    for a in assertions:
        solver.add(z3.simplify(z3.substitute(a, *subs)))
    return solver.check()


def test_poly_divmod_monic_linear_and_monomial() -> None:
    """Exact polynomial division satisfies `B * Q + R == P` for monic linear and monomial bases."""
    m = VarAtom("v:m", VarKind.DIM)
    i0 = VarAtom("v: i:0", VarKind.LAYOUT_IDX)
    j0 = VarAtom("v: j:0", VarKind.LAYOUT_IDX)

    # `P = m^3 + m^2 - m - 1 + i0 - j0` divided by `B = m + 1` -> `Q = m^2 - 1`, `R = i0 - j0`.
    poly: Poly = {
        (m, m, m): 1,
        (m, m): 1,
        (m,): -1,
        (): -1,
        (i0,): 1,
        (j0,): -1,
    }
    base_pos: Poly = {(m,): 1, (): 1}
    res_pos = _poly_divmod_monic_linear(poly, base_pos)
    assert res_pos is not None
    q_pos, r_pos = res_pos
    assert q_pos == {(m, m): 1, (): -1}
    assert r_pos == {(i0,): 1, (j0,): -1}

    # Negated monic base `-m - 1` produces negated quotient and identical remainder.
    base_neg: Poly = {(m,): -1, (): -1}
    res_neg = _poly_divmod_monic_linear(poly, base_neg)
    assert res_neg is not None
    q_neg, r_neg = res_neg
    assert q_neg == {(m, m): -1, (): 1}
    assert r_neg == {(i0,): 1, (j0,): -1}

    # Monomial division by `m * n`.
    n = VarAtom("v:n", VarKind.DIM)
    mpoly: Poly = {(m, n, i0): 3, (m, n): -2, (i0,): 1}
    qm, rm = _poly_divmod_monomial(mpoly, (m, n))
    assert qm == {(i0,): 3, (): -2}
    assert rm == {(i0,): 1}


def test_poly_shift_nonneg_and_univariate_factors() -> None:
    """Shifted positive-cone certification and univariate linear factor extraction behave accurately."""
    m = VarAtom("v:m", VarKind.DIM)
    # `(m - 3) >= 0` holds for `m >= 3`, fails for `m >= 2`.
    p_shift: Poly = {(m,): 1, (): -3}
    assert _poly_shift_nonneg(p_shift, {m: 3}) is True
    assert _poly_shift_nonneg(p_shift, {m: 2}) is False

    # `(m + 1)^2 = m^2 + 2m + 1` extracts monic linear factor `m + 1`.
    sq: Poly = {(m, m): 1, (m,): 2, (): 1}
    factors = _univariate_linear_factors(sq)
    assert {(m,): 1, (): 1} in factors


def test_extract_lex_order_rank1_and_rank3() -> None:
    """Lexicographic ordering parser recognizes rank-1 and rank-3 `_lex_lt` formulas cleanly."""
    ctx, (i0, i1, i2, j0, j1, j2) = _vars("v: i:0", "v: i:1", "v: i:2", "v: j:0", "v: j:1", "v: j:2")
    lex1 = _lex_lt_z3([i0], [j0])
    lex3 = _lex_lt_z3([i0, i1, i2], [j0, j1, j2])
    builder = _PolyBuilder(z3, {})
    pairs1 = _extract_lex_order(lex1, builder, z3)
    pairs3 = _extract_lex_order(lex3, builder, z3)
    assert pairs1 is not None and len(pairs1) == 1
    assert pairs1[0][0].name == "v: i:0" and pairs1[0][1].name == "v: j:0"
    assert pairs3 is not None and len(pairs3) == 3
    assert [p[0].name for p in pairs3] == ["v: i:0", "v: i:1", "v: i:2"]
    assert [p[1].name for p in pairs3] == ["v: j:0", "v: j:1", "v: j:2"]
    assert _extract_lex_order(z3.Or(i0 < j0, i1 < j1), builder, z3) is None


def test_direct_qf_lia_and_empty_assertions() -> None:
    """Empty and pure-linear layout queries resolve directly via `LayoutRule.DIRECT_QF_LIA`."""
    res_empty = solve_layout_bilinear([], z3=z3)
    assert res_empty.verdict is LayoutVerdict.SAT
    assert res_empty.rule is LayoutRule.DIRECT_QF_LIA
    assert res_empty.model == {}

    ctx, (n, i0, j0) = _vars("v:n", "v: i:0", "v: j:0")
    lin_unsat = [n >= 1, i0 >= 0, i0 < n, j0 >= 0, j0 < n, 2 * i0 == 2 * j0 + 1]
    res_u = solve_layout_bilinear(lin_unsat, z3=z3)
    assert res_u.verdict is LayoutVerdict.UNSAT
    assert res_u.rule is LayoutRule.DIRECT_QF_LIA

    lin_sat = [n >= 2, i0 >= 0, i0 < n, j0 >= 0, j0 < n, i0 < j0, 2 * i0 + 2 == 2 * j0]
    res_s = solve_layout_bilinear(lin_sat, z3=z3)
    assert res_s.verdict is LayoutVerdict.SAT
    assert res_s.rule is LayoutRule.DIRECT_QF_LIA
    assert res_s.model is not None and _verify_full_model(lin_sat, res_s.model, z3)


def test_linear_contradiction_empty_box() -> None:
    """Empty index box (`n == 0` with `0 <= i0 < n`) resolves via `LINEAR_CONTRADICTION`."""
    ctx, (n, m, i0, j0) = _vars("v:n", "v:m", "v: i:0", "v: j:0")
    assertions = [n == 0, m >= 1, i0 >= 0, i0 < n, j0 >= 0, j0 < m, i0 * m == j0 * n]
    res = solve_layout_bilinear(assertions, z3=z3)
    assert res.verdict is LayoutVerdict.UNSAT
    assert res.rule is LayoutRule.LINEAR_CONTRADICTION


def test_rule_l2_constant_gcd_obstruction() -> None:
    """Even symbolic strides with odd offset difference resolve via `CONSTANT_GCD_OBSTRUCTION`."""
    ctx, (n, m, k, i0, i1, j0, j1) = _vars("v:n", "v:m", "v:k", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    assertions = [
        n >= 1,
        m >= 1,
        i0 >= 0,
        i0 < n,
        i1 >= 0,
        i1 < m,
        j0 >= 0,
        j0 < n,
        j1 >= 0,
        j1 < m,
        i0 * (2 * m) + i1 * 2 == j0 * (2 * m) + j1 * 2 + 1,
    ]
    res = solve_layout_bilinear(assertions, z3=z3)
    assert res.verdict is LayoutVerdict.UNSAT
    assert res.rule is LayoutRule.CONSTANT_GCD_OBSTRUCTION

    # Linear offset `2*k + 1` with `k >= 0` is also impossible mod 2.
    assertions_lin_off = [
        n >= 1,
        m >= 1,
        k >= 0,
        i0 >= 0,
        i0 < n,
        j0 >= 0,
        j0 < n,
        i0 * (2 * m) == j0 * (2 * m) + 2 * k + 1,
    ]
    res2 = solve_layout_bilinear(assertions_lin_off, z3=z3)
    assert res2.verdict is LayoutVerdict.UNSAT
    assert res2.rule is LayoutRule.CONSTANT_GCD_OBSTRUCTION


def test_rule_l2_symbolic_factor_divisibility() -> None:
    """Symbolic common stride factor `n >= 6` bounds remainder `0 < |R| < n` -> `UNSAT`, while `n >= 1` is `SAT`."""
    ctx, (k, m, n, i0, j0) = _vars("v:k", "v:m", "v:n", "v: i:0", "v: j:0")
    unsat_q = [k >= 6, m >= 0, n >= 6, i0 >= 0, i0 < k, j0 >= 0, j0 < k, i0 < j0, i0 * m * n + n - j0 * n == 5]
    res_u = solve_layout_bilinear(unsat_q, z3=z3)
    assert res_u.verdict is LayoutVerdict.UNSAT
    assert res_u.rule is LayoutRule.SYMBOLIC_FACTOR_DIVISIBILITY

    # Positive remainder `0 < 3 < n` with `n >= 4`.
    ctx2, (m2, n2, i2, j2) = _vars("v:m", "v:n", "v: i:0", "v: j:0")
    pos_rem_q = [m2 >= 1, n2 >= 4, i2 >= 0, i2 < m2, j2 >= 0, j2 < m2, i2 * n2 + 3 == j2 * n2]
    res_pos = solve_layout_bilinear(pos_rem_q, z3=z3)
    assert res_pos.verdict is LayoutVerdict.UNSAT
    assert res_pos.rule is LayoutRule.SYMBOLIC_FACTOR_DIVISIBILITY

    # Allowing `n == 1` makes `n | 5` satisfiable (`SAT` via Rule L1!).
    ctx3, (k3, m3, n3, i3, j3) = _vars("v:k", "v:m", "v:n", "v: i:0", "v: j:0")
    sat_q = [k3 >= 6, m3 >= 0, n3 >= 1, i3 >= 0, i3 < k3, j3 >= 0, j3 < k3, i3 < j3, i3 * m3 * n3 + n3 - j3 * n3 == 5]
    res_s = solve_layout_bilinear(sat_q, z3=z3)
    assert res_s.verdict is LayoutVerdict.SAT
    assert res_s.rule is LayoutRule.SMALL_DIM_QF_LIA_PROBE
    assert res_s.model is not None and _verify_full_model(sat_q, res_s.model, z3)


def test_rule_l3_box_interval_disjoint_high_rank_telescoping() -> None:
    """Disjoint rank-8 C-order halves telescope algebraically to `BOX_INTERVAL_DISJOINT` `UNSAT`."""
    rank = 8
    names = [
        *(f"v:x{k}" for k in range(rank)),
        *(f"v: i:{k}" for k in range(rank)),
        *(f"v: j:{k}" for k in range(rank)),
    ]
    ctx, all_v = _vars(*names)
    xs = all_v[:rank]
    is_ = all_v[rank : 2 * rank]
    js = all_v[2 * rank :]
    # Build C-order strides `S_k = prod_{m > k} x_m` and offset `S_0 * x_0 = prod_m x_m`.
    strides: list[Any] = [z3.IntVal(1, ctx=ctx) for _ in range(rank)]
    for k in range(rank - 2, -1, -1):
        strides[k] = xs[k + 1] * strides[k + 1]
    total_elems = xs[0] * strides[0]
    addr_a = z3.Sum(*[is_[k] * strides[k] for k in range(rank)])
    addr_b = total_elems + z3.Sum(*[js[k] * strides[k] for k in range(rank)])
    assertions: list[Any] = [
        *(x >= 1 for x in xs),
        *(ik >= 0 for ik in is_),
        *(ik < xk for ik, xk in zip(is_, xs, strict=True)),
        *(jk >= 0 for jk in js),
        *(jk < xk for jk, xk in zip(js, xs, strict=True)),
        addr_a == addr_b,
    ]
    res = solve_layout_bilinear(assertions, z3=z3)
    assert res.verdict is LayoutVerdict.UNSAT
    assert res.rule is LayoutRule.BOX_INTERVAL_DISJOINT


def test_rule_l3_monotone_in_place_safe_and_unsafe_counterparts() -> None:
    """Rule L3c certifies safe C-order, read-ahead, faster-reader, reversed, and F-order `in_place` queries."""
    # 1. Identical C-order 3-D in-place (`phi_T == phi_R`).
    ctx1, (d0, d1, d2, i0, i1, i2, j0, j1, j2) = _vars(
        "v:d0", "v:d1", "v:d2", "v: i:0", "v: i:1", "v: i:2", "v: j:0", "v: j:1", "v: j:2"
    )
    q_same = [
        d0 >= 1,
        d1 >= 1,
        d2 >= 1,
        i0 >= 0,
        i0 < d0,
        i1 >= 0,
        i1 < d1,
        i2 >= 0,
        i2 < d2,
        j0 >= 0,
        j0 < d0,
        j1 >= 0,
        j1 < d1,
        j2 >= 0,
        j2 < d2,
        _lex_lt_z3([i0, i1, i2], [j0, j1, j2]),
        i0 * d1 * d2 + i1 * d2 + i2 == j0 * d1 * d2 + j1 * d2 + j2,
    ]
    r_same = solve_layout_bilinear(q_same, z3=z3)
    assert r_same.verdict is LayoutVerdict.UNSAT
    assert r_same.rule is LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE
    assert r_same.query_kind is QueryKind.IN_PLACE_RAW

    # 2. Safe read-ahead `x[:-1] = x[1:]` (`off_R = d1 * d2, off_T = 0`).
    ctx2, (a0, a1, ai0, ai1, aj0, aj1) = _vars("v:a0", "v:a1", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_read_ahead = [
        a0 >= 2,
        a1 >= 1,
        ai0 >= 0,
        ai0 < a0 - 1,
        ai1 >= 0,
        ai1 < a1,
        aj0 >= 0,
        aj0 < a0 - 1,
        aj1 >= 0,
        aj1 < a1,
        _lex_lt_z3([ai0, ai1], [aj0, aj1]),
        ai0 * a1 + ai1 == a1 + aj0 * a1 + aj1,
    ]
    r_ahead = solve_layout_bilinear(q_read_ahead, z3=z3)
    assert r_ahead.verdict is LayoutVerdict.UNSAT
    assert r_ahead.rule is LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE

    # 3. Safe faster reader (`s_R = (2*m, 2) >= s_T = (m, 1)`).
    ctx3, (n3, m3, bi0, bi1, bj0, bj1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_fast_read = [
        n3 >= 1,
        m3 >= 1,
        bi0 >= 0,
        bi0 < n3,
        bi1 >= 0,
        bi1 < m3,
        bj0 >= 0,
        bj0 < n3,
        bj1 >= 0,
        bj1 < m3,
        _lex_lt_z3([bi0, bi1], [bj0, bj1]),
        bi0 * m3 + bi1 == bj0 * (2 * m3) + bj1 * 2,
    ]
    r_fast_read = solve_layout_bilinear(q_fast_read, z3=z3)
    assert r_fast_read.verdict is LayoutVerdict.UNSAT
    assert r_fast_read.rule is LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE

    # 4. Safe reversed-stride identical layout (`s_T = s_R = (-m, -1)`).
    ctx4, (n4, m4, ci0, ci1, cj0, cj1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_rev = [
        n4 >= 1,
        m4 >= 1,
        ci0 >= 0,
        ci0 < n4,
        ci1 >= 0,
        ci1 < m4,
        cj0 >= 0,
        cj0 < n4,
        cj1 >= 0,
        cj1 < m4,
        _lex_lt_z3([ci0, ci1], [cj0, cj1]),
        n4 * m4 - 1 - ci0 * m4 - ci1 == n4 * m4 - 1 - cj0 * m4 - cj1,
    ]
    r_rev = solve_layout_bilinear(q_rev, z3=z3)
    assert r_rev.verdict is LayoutVerdict.UNSAT
    assert r_rev.rule is LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE

    # 5. Safe F-order identical layout (`strides = (1, n)`, arbitrary-permutation mixed-radix injection).
    ctx5, (n5, m5, fi0, fi1, fj0, fj1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_forder = [
        n5 >= 1,
        m5 >= 1,
        fi0 >= 0,
        fi0 < n5,
        fi1 >= 0,
        fi1 < m5,
        fj0 >= 0,
        fj0 < n5,
        fj1 >= 0,
        fj1 < m5,
        _lex_lt_z3([fi0, fi1], [fj0, fj1]),
        fi0 + fi1 * n5 == fj0 + fj1 * n5,
    ]
    r_forder = solve_layout_bilinear(q_forder, z3=z3)
    assert r_forder.verdict is LayoutVerdict.UNSAT
    assert r_forder.rule is LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE

    # 6. Unsafe faster writer (`s_T = (2*m, 2), s_R = (m, 1)`) MUST be `SAT` (RAW hazard!).
    ctx6, (n6, m6, ui0, ui1, uj0, uj1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_unsafe_write = [
        n6 >= 1,
        m6 >= 1,
        ui0 >= 0,
        ui0 < n6,
        ui1 >= 0,
        ui1 < m6,
        uj0 >= 0,
        uj0 < n6,
        uj1 >= 0,
        uj1 < m6,
        _lex_lt_z3([ui0, ui1], [uj0, uj1]),
        ui0 * (2 * m6) + ui1 * 2 == uj0 * m6 + uj1,
    ]
    r_unsafe = solve_layout_bilinear(q_unsafe_write, z3=z3)
    assert r_unsafe.verdict is LayoutVerdict.SAT
    assert r_unsafe.model is not None and _verify_full_model(q_unsafe_write, r_unsafe.model, z3)

    # 7. Safe WAW check (`phi_T(i) == phi_T(j)` AND `phi_R(i) != phi_R(j)` with injective C-order `T`).
    ctx7, (n7, m7, wi0, wi1, wj0, wj1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_waw = [
        n7 >= 1,
        m7 >= 1,
        wi0 >= 0,
        wi0 < n7,
        wi1 >= 0,
        wi1 < m7,
        wj0 >= 0,
        wj0 < n7,
        wj1 >= 0,
        wj1 < m7,
        _lex_lt_z3([wi0, wi1], [wj0, wj1]),
        wi0 * m7 + wi1 == wj0 * m7 + wj1,
        wi1 != wj1,
    ]
    r_waw = solve_layout_bilinear(q_waw, z3=z3)
    assert r_waw.verdict is LayoutVerdict.UNSAT
    assert r_waw.rule is LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE
    assert r_waw.query_kind is QueryKind.IN_PLACE_WAW


def test_rule_l3_peel_with_carry_branching_and_coupled_dim_l1() -> None:
    """Bounded carry-branch peeling proves multi-carry `UNSAT`, and coupled dims resolve `SAT`."""
    # Carry-branch UNSAT: `0 <= i1 < j1 < m` and `i1 - j1 + 1 + (2*i0 - 2*j0)*m == 0` with `i0 < j0`.
    # Here `-m < i1 - j1 + 1 <= 0`, allowing `k = 0` (`2*(i0 - j0) == 0` contradicts `i0 < j0`).
    # Now drop `i1 < j1` so `-(m-2) <= i1 - j1 + 1 <= m`, spanning `k in {0, 1}`:
    # `k = 0` -> `2*(i0 - j0) == 0` (contradicts `i0 < j0`);
    # `k = 1` -> `2*(i0 - j0) + 1 == 0` (odd vs even, UNSAT)!
    ctx, (n, m, i0, i1, j0, j1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    carry_unsat = [
        n >= 2,
        m >= 2,
        i0 >= 0,
        i0 < n,
        j0 >= 0,
        j0 < n,
        i1 >= 0,
        i1 < m,
        j1 >= 0,
        j1 < m,
        i0 < j0,
        (i1 - j1 + 1) + (2 * i0 - 2 * j0) * m == 0,
    ]
    r_carry = solve_layout_bilinear(carry_unsat, z3=z3)
    assert r_carry.verdict is LayoutVerdict.UNSAT
    assert r_carry.rule is LayoutRule.MODULAR_AND_MIXED_RADIX_PEEL

    # Coupled linear dim constraints (`n == 2*m + 3, m >= 5`) resolved by Rule L1.
    ctx2, (n2, m2, a0, b0) = _vars("v:n", "v:m", "v: i:0", "v: j:0")
    coupled_sat = [
        m2 >= 5,
        n2 == 2 * m2 + 3,
        a0 >= 0,
        a0 < m2,
        b0 >= 0,
        b0 < n2,
        a0 * n2 + 1 == b0 * m2,
    ]
    r_coupled = solve_layout_bilinear(coupled_sat, z3=z3)
    assert r_coupled.verdict is LayoutVerdict.SAT
    assert r_coupled.rule is LayoutRule.SMALL_DIM_QF_LIA_PROBE
    assert r_coupled.model is not None and _verify_full_model(coupled_sat, r_coupled.model, z3)


def test_soundness_without_nonneg_index_assumption() -> None:
    """When `idx >= 0` is NOT asserted, solver never falsely claims `UNSAT` on negative-index solutions."""
    ctx, (m, i0, j0) = _vars("v:m", "v: i:0", "v: j:0")
    # Without `i0 >= 0`, `i0 = -1, j0 = 0, m = 2` satisfies `i0 * m + m == j0 * m` (`0 == 0`).
    assertions = [m >= 2, i0 < m, j0 >= 0, j0 < m, i0 * m + m == j0 * m]
    res = solve_layout_bilinear(assertions, z3=z3)
    assert res.verdict is LayoutVerdict.SAT
    assert res.model is not None and _verify_full_model(assertions, res.model, z3)


def test_hilbert_tenth_reduction_gadget_soundness() -> None:
    """Undecidability gadget `(j0 - i0)*(P(n)^2 + 1) == P(n)^2` solves `SAT` root and stays sound on no-root."""
    # With `P(n) = n - 2`, root `n = 2` yields verified `SAT` (`i0 = j0 = 0`).
    ctx1, (n1, i1, j1) = _vars("v:n", "v: i:0", "v: j:0")
    p1 = n1 - 2
    q_sat = [n1 >= 0, i1 >= 0, i1 < 2, j1 >= 0, j1 < 2, (j1 - i1) * (p1 * p1 + 1) == p1 * p1]
    res_sat = solve_layout_bilinear(q_sat, z3=z3)
    assert res_sat.verdict is LayoutVerdict.SAT
    assert res_sat.model is not None and _verify_full_model(q_sat, res_sat.model, z3)
    assert res_sat.model["v:n"] == 2

    # With `P(n) = n^2 + 1` (never 0), `solve_layout_bilinear` must NEVER return `SAT`.
    ctx2, (n2, i2, j2) = _vars("v:n", "v: i:0", "v: j:0")
    p2 = n2 * n2 + 1
    q_unsat = [n2 >= 0, i2 >= 0, i2 < 2, j2 >= 0, j2 < 2, (j2 - i2) * (p2 * p2 + 1) == p2 * p2]
    res_unsat = solve_layout_bilinear(q_unsat, z3=z3)
    assert res_unsat.verdict is not LayoutVerdict.SAT


@settings(max_examples=60, deadline=None)
@given(
    lb_n=st.integers(min_value=1, max_value=6),
    lb_m=st.integers(min_value=1, max_value=6),
    sa0_m=st.integers(min_value=-3, max_value=4),
    sa0_c=st.integers(min_value=-2, max_value=4),
    sa1=st.integers(min_value=-3, max_value=4),
    sb0_m=st.integers(min_value=-3, max_value=4),
    sb0_c=st.integers(min_value=-2, max_value=4),
    sb1=st.integers(min_value=-3, max_value=4),
    off_m=st.integers(min_value=-3, max_value=3),
    off_c=st.integers(min_value=-5, max_value=5),
)
def test_hypothesis_overlap_differential_soundness(
    lb_n: int,
    lb_m: int,
    sa0_m: int,
    sa0_c: int,
    sa1: int,
    sb0_m: int,
    sb0_c: int,
    sb1: int,
    off_m: int,
    off_c: int,
) -> None:
    """Differential soundness check of `solve_layout_bilinear` on random 2-D overlap queries.

    Every `SAT` model is verified identically on the original assertions, and every `UNSAT`
    verdict is cross-checked against concrete `QF_LIA` dimension fibers.

    Args:
        lb_n: Lower bound for outer dimension `n`.
        lb_m: Lower bound for inner dimension `m`.
        sa0_m: Coefficient of `m` in layout-A outer stride.
        sa0_c: Constant term in layout-A outer stride.
        sa1: Constant layout-A inner stride.
        sb0_m: Coefficient of `m` in layout-B outer stride.
        sb0_c: Constant term in layout-B outer stride.
        sb1: Constant layout-B inner stride.
        off_m: Coefficient of `m` in offset difference.
        off_c: Constant term in offset difference.
    """
    ctx, (n, m, i0, i1, j0, j1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    addr_a = i0 * (sa0_m * m + sa0_c) + i1 * sa1 + (off_m * m + off_c)
    addr_b = j0 * (sb0_m * m + sb0_c) + j1 * sb1
    assertions = [
        n >= lb_n,
        m >= lb_m,
        i0 >= 0,
        i0 < n,
        i1 >= 0,
        i1 < m,
        j0 >= 0,
        j0 < n,
        j1 >= 0,
        j1 < m,
        addr_a == addr_b,
    ]
    res = solve_layout_bilinear(assertions, z3=z3)
    if res.verdict is LayoutVerdict.SAT:
        assert res.model is not None
        assert _verify_full_model(assertions, res.model, z3)
    elif res.verdict is LayoutVerdict.UNSAT:
        for dn in range(4):
            for dm in range(4):
                fiber = _check_concrete_fiber_sat(assertions, {"v:n": lb_n + dn, "v:m": lb_m + dm})
                assert fiber is not z3.sat, f"False UNSAT at n={lb_n + dn}, m={lb_m + dm} ({res.rule})"


@settings(max_examples=50, deadline=None)
@given(
    lb_n=st.integers(min_value=1, max_value=5),
    lb_m=st.integers(min_value=1, max_value=5),
    st0_m=st.integers(min_value=-2, max_value=3),
    st1=st.integers(min_value=-2, max_value=3),
    sr0_m=st.integers(min_value=-2, max_value=3),
    sr1=st.integers(min_value=-2, max_value=3),
    off_m=st.integers(min_value=-2, max_value=2),
    off_c=st.integers(min_value=-3, max_value=3),
)
def test_hypothesis_in_place_differential_soundness(
    lb_n: int,
    lb_m: int,
    st0_m: int,
    st1: int,
    sr0_m: int,
    sr1: int,
    off_m: int,
    off_c: int,
) -> None:
    """Differential soundness check of `solve_layout_bilinear` on random 2-D `in_place` queries.

    Args:
        lb_n: Lower bound for outer dimension `n`.
        lb_m: Lower bound for inner dimension `m`.
        st0_m: Coefficient of `m` in target outer stride.
        st1: Constant target inner stride.
        sr0_m: Coefficient of `m` in reader outer stride.
        sr1: Constant reader inner stride.
        off_m: Coefficient of `m` in target-minus-reader offset difference.
        off_c: Constant term in offset difference.
    """
    ctx, (n, m, i0, i1, j0, j1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    addr_t = i0 * (st0_m * m) + i1 * st1 + (off_m * m + off_c)
    addr_r = j0 * (sr0_m * m) + j1 * sr1
    assertions = [
        n >= lb_n,
        m >= lb_m,
        i0 >= 0,
        i0 < n,
        i1 >= 0,
        i1 < m,
        j0 >= 0,
        j0 < n,
        j1 >= 0,
        j1 < m,
        _lex_lt_z3([i0, i1], [j0, j1]),
        addr_t == addr_r,
    ]
    res = solve_layout_bilinear(assertions, z3=z3)
    if res.verdict is LayoutVerdict.SAT:
        assert res.model is not None
        assert _verify_full_model(assertions, res.model, z3)
    elif res.verdict is LayoutVerdict.UNSAT:
        for dn in range(4):
            for dm in range(4):
                fiber = _check_concrete_fiber_sat(assertions, {"v:n": lb_n + dn, "v:m": lb_m + dm})
                assert fiber is not z3.sat, f"False UNSAT at n={lb_n + dn}, m={lb_m + dm} ({res.rule})"


@settings(max_examples=50, deadline=None)
@example(c3=0, c2=0, c1=0, c0=0, ci=1, shift=0, sign=1)
@given(
    c3=st.integers(min_value=-4, max_value=4),
    c2=st.integers(min_value=-4, max_value=4),
    c1=st.integers(min_value=-4, max_value=4),
    c0=st.integers(min_value=-4, max_value=4),
    ci=st.integers(min_value=-3, max_value=3),
    shift=st.integers(min_value=-4, max_value=4),
    sign=st.sampled_from((1, -1)),
)
def test_hypothesis_poly_divmod_identity(
    c3: int,
    c2: int,
    c1: int,
    c0: int,
    ci: int,
    shift: int,
    sign: int,
) -> None:
    """Exact polynomial division satisfies `B * Q + R == P` and eliminates the pivot from `R`.

    Args:
        c3: Cubic coefficient in `m`.
        c2: Quadratic coefficient in `m`.
        c1: Linear coefficient in `m`.
        c0: Constant term.
        ci: Linear index coefficient `ci * m * i0`.
        shift: Constant shift in monic linear divisor `sign * (m + shift)`.
        sign: Leading sign `+1` or `-1` of divisor `B`.
    """
    m = VarAtom("v:m", VarKind.DIM)
    i0 = VarAtom("v: i:0", VarKind.LAYOUT_IDX)
    mi_mono = tuple(sorted((m, i0), key=_atom_sort_key))
    raw: dict[tuple[VarAtom, ...], int] = {
        (m, m, m): c3,
        (m, m): c2,
        (m,): c1,
        (): c0,
        mi_mono: ci,
    }
    poly: Poly = {mono: coeff for mono, coeff in raw.items() if coeff != 0}
    base: Poly = {(m,): sign}
    if shift != 0:
        base[()] = sign * shift
    res = _poly_divmod_monic_linear(poly, base)
    assert res is not None
    q_poly, r_poly = res
    prod = _poly_mul(base, q_poly)
    assert prod is not None
    rebuilt = _poly_add(prod, r_poly, 1)
    assert rebuilt == poly
    assert all(m not in mono for mono in r_poly)


def test_committed_layout_bilinear_corpus_all_21_resolved_soundly() -> None:
    """All 21 committed `Layout_Bilinear` `.smt2` benchmarks resolve cleanly with 0 conflicts."""
    summary = json.loads(_SUMMARY_PATH.read_text(encoding="utf-8"))
    per_file: dict[str, dict[str, Any]] = summary["tactic_benchmark"]["per_file"]

    rep_files = sorted((_QUERIES_DIR / "representative").glob("*layout_bilinear*.smt2"))
    to_files = sorted((_QUERIES_DIR / "z3_timeouts").glob("*layout_bilinear*.smt2"))
    assert len(rep_files) == 4
    assert len(to_files) == 17

    all_files = [*rep_files, *to_files]
    sat_count = 0
    unsat_count = 0
    to_resolved = 0

    for path in all_files:
        text = path.read_text(encoding="utf-8")
        orig_rel: str | None = None
        for ln in text.splitlines():
            if ln.startswith("; file:"):
                orig_rel = ln.split(":", 1)[1].strip()
                break
        assertions = _parse_smt2_file(path)
        cls = classify_assertions(assertions, z3=z3)
        assert cls.bucket is Fragment.LAYOUT_BILINEAR, path.name

        res = solve_layout_bilinear(assertions, z3=z3)
        assert res.verdict in (LayoutVerdict.SAT, LayoutVerdict.UNSAT), f"Unresolved: {path.name}"

        if path.parent.name == "z3_timeouts":
            to_resolved += 1

        # Cross-check against every decisive baseline verdict in `benchmarks/summary.json`.
        if orig_rel is not None and orig_rel in per_file:
            for tactic_name, tactic_rec in per_file[orig_rel].items():
                if not isinstance(tactic_rec, dict):
                    continue
                base_v = tactic_rec.get("verdict")
                if base_v in (LayoutVerdict.SAT, LayoutVerdict.UNSAT):
                    assert str(res.verdict) == base_v, (
                        f"Soundness conflict on {path.name} vs {tactic_name}: "
                        f"got {res.verdict}, baseline {base_v}"
                    )

        if res.verdict is LayoutVerdict.SAT:
            sat_count += 1
            assert res.model is not None
            assert _verify_full_model(assertions, res.model, z3), f"Unverified SAT model on {path.name}"
        else:
            unsat_count += 1
            # Spot-check concrete feasible dimensions in `QF_LIA` for every `UNSAT` file.
            splits, _ = _extract_product_splits(assertions, z3)
            assert not splits  # None of the 10 UNSAT benchmarks use product splits.
            for probe_val in (6, 7, 8):
                dim_vals: dict[str, int] = {}
                stack = list(assertions)
                seen: set[int] = set()
                while stack:
                    nd = stack.pop()
                    nid = nd.get_id()
                    if nid in seen:
                        continue
                    seen.add(nid)
                    if z3.is_const(nd) and nd.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                        nm = nd.decl().name()
                        if classify_var_kind(nm) is not VarKind.LAYOUT_IDX:
                            dim_vals[nm] = probe_val
                    else:
                        stack.extend(nd.children())
                assert _check_concrete_fiber_sat(assertions, dim_vals) is not z3.sat, (
                    f"Concrete fiber SAT contradicted UNSAT verdict on {path.name} at {dim_vals}"
                )

    assert sat_count == 11
    assert unsat_count == 10
    assert to_resolved == 17


@pytest.mark.parametrize(
    ("filename", "expected_verdict", "expected_rule"),
    [
        ("12_layout_bilinear_8fe6a5a63b.smt2", LayoutVerdict.SAT, LayoutRule.SMALL_DIM_QF_LIA_PROBE),
        ("13_layout_bilinear_418830130c.smt2", LayoutVerdict.SAT, LayoutRule.SMALL_DIM_QF_LIA_PROBE),
        ("14_layout_bilinear_f81171941d.smt2", LayoutVerdict.SAT, LayoutRule.SMALL_DIM_QF_LIA_PROBE),
        ("15_layout_bilinear_c28e7cf3e5.smt2", LayoutVerdict.SAT, LayoutRule.SMALL_DIM_QF_LIA_PROBE),
    ],
)
def test_representative_layout_bilinear_files(
    filename: str,
    expected_verdict: LayoutVerdict,
    expected_rule: LayoutRule,
) -> None:
    """Each committed representative `Layout_Bilinear` query produces its expected verdict and rule.

    Args:
        filename: Filename under `benchmarks/queries/representative/`.
        expected_verdict: Expected certified `LayoutVerdict`.
        expected_rule: Expected winning `LayoutRule`.
    """
    assertions = _parse_smt2_file(_QUERIES_DIR / "representative" / filename)
    res = solve_layout_bilinear(assertions, z3=z3)
    assert res.verdict is expected_verdict
    assert res.rule is expected_rule
    if expected_verdict is LayoutVerdict.SAT:
        assert res.model is not None and _verify_full_model(assertions, res.model, z3)

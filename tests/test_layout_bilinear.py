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
    _check_linear_subset,
    _compute_certified_dim_lower_bounds,
    _extract_lex_order,
    _parse_layout_query,
    _poly_divmod_linear,
    _poly_divmod_monic_linear,
    _poly_divmod_monomial,
    _poly_shift_nonneg,
    _try_rule_l2_constant_gcd,
    _try_rule_l2_symbolic_factor,
    _try_rule_l3_box_disjoint,
    _try_rule_l3_monotone_in_place,
    _try_rule_l3_peel,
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


def test_fresh_peel_var_no_name_collision_and_real_rejected() -> None:
    """Internal peel variables never collide with user symbols, and `Real`/non-`Int` inputs return `UNKNOWN`."""
    # Regression for #538 review comment 5107989973: input var named `__peel_k_0_2` (or `__peel_k!0`).
    for k_name in ("__peel_k_0_2", "__peel_k!0"):
        ctx, (n, k_var, i0, j0) = _vars("v:n", k_name, "v: i:0", "v: j:0")
        assertions = [n >= 0, k_var == 7, 0 <= i0, i0 <= 3, 0 <= j0, j0 <= 3, 2 * n * i0 + j0 == 200]
        # Verify the query is genuinely SAT at `n = 100, i0 = 1, j0 = 0, K = 7`.
        assert _verify_full_model(assertions, {"v:n": 100, k_name: 7, "v: i:0": 1, "v: j:0": 0}, z3)
        res = solve_layout_bilinear(assertions, z3=z3)
        assert res.verdict is not LayoutVerdict.UNSAT, f"False UNSAT when K named {k_name!r}"
        if res.verdict is LayoutVerdict.SAT:
            assert res.model is not None and _verify_full_model(assertions, res.model, z3)

        # Also test direct Rule L3a call when `j0 in {0, 1}` forces unique `k` in constant-mod peeling.
        ctx_u, (nu, ku, iu, ju) = _vars("v:n", k_name, "v: i:0", "v: j:0")
        assertions_u = [nu >= 0, ku == 7, 0 <= iu, iu <= 3, 0 <= ju, ju <= 1, 2 * nu * iu + ju == 200]
        parsed_u = _parse_layout_query(assertions_u, z3)
        _, base_u = _check_linear_subset(parsed_u, z3)
        lbs_u = _compute_certified_dim_lower_bounds(parsed_u, base_u, z3)
        peel_u, _ = _try_rule_l3_peel(parsed_u, lbs_u, z3)
        assert peel_u is None or peel_u.verdict is LayoutVerdict.SAT, f"Rule L3a falsely fired UNSAT for {k_name!r}"

    # Real variables: `2*x == 2*y + 1` is SAT over Reals (`x = 0.5, y = 0`), must NEVER be UNSAT.
    ctx_r = z3.Context()
    rx = z3.Real("v: i:0", ctx=ctx_r)
    ry = z3.Real("v: j:0", ctx=ctx_r)
    rn = z3.Int("v:n", ctx=ctx_r)
    res_real = solve_layout_bilinear([rn >= 1, rx >= 0, ry >= 0, 2 * rx == 2 * ry + 1], z3=z3)
    assert res_real.verdict is LayoutVerdict.UNKNOWN
    assert res_real.rule is LayoutRule.INCONCLUSIVE

    # Non-Int uninterpreted Bool variable is also rejected conservatively.
    ctx_b = z3.Context()
    flag = z3.Bool("flag", ctx=ctx_b)
    bi = z3.Int("v: i:0", ctx=ctx_b)
    res_bool = solve_layout_bilinear([flag, bi >= 0], z3=z3)
    assert res_bool.verdict is LayoutVerdict.UNKNOWN


def test_large_dim_lower_bound_not_capped_at_64() -> None:
    """Certified dimension lower bounds are exact above 64 and continue past Z3 `unknown` steps."""
    # Regression for #538 review comment 5107989979.
    ctx, (n, k, i0) = _vars("v:n", "v:k", "v: i:0")
    assertions = [n >= 100, k >= 1, 0 <= i0, i0 < k, i0 * n + n * n * k == 80 * n]
    parsed = _parse_layout_query(assertions, z3)
    _, base_model = _check_linear_subset(parsed, z3)
    lbs = _compute_certified_dim_lower_bounds(parsed, base_model, z3)
    assert lbs[VarAtom("v:n", VarKind.DIM)] == 100
    assert lbs[VarAtom("v:k", VarKind.DIM)] == 1
    res = solve_layout_bilinear(assertions, z3=z3)
    assert res.verdict is LayoutVerdict.UNSAT
    assert res.rule is LayoutRule.BOX_INTERVAL_DISJOINT

    # Regression for #538 review comment 5108606652: binary search narrows on `unknown` instead of stopping.
    ctx2, (n2, m2, k2, i2, j2) = _vars("v:n", "v:m", "v:k", "v: i:0", "v: j:0")
    q_unknown_lb = [
        n2 >= 1,
        n2 % z3.IntVal(64, ctx=ctx2) == 0,
        m2 >= 6,
        k2 >= 2,
        k2 % z3.IntVal(224, ctx=ctx2) == 0,
        m2 == 12 * n2 - k2 - 1,
        0 <= i2,
        i2 < n2,
        0 <= j2,
        j2 < n2,
        i2 * m2 * m2 + m2 * m2 * n2 == 5 * m2 * n2 + j2,
    ]
    res2 = solve_layout_bilinear(q_unknown_lb, z3=z3)
    assert res2.verdict is LayoutVerdict.UNSAT


def test_pr_body_example_and_peel_satisfiable_leaf() -> None:
    """PR body example with `v: i:0`/`v: j:0`/`v:n`/`v:s` is `UNSAT`, and `x[5:]` vs `x[:-5]` returns verified `SAT`."""
    # PR #538 body example (comment 5107989966).
    ctx1, (i0, j0, n1, s1) = _vars("v: i:0", "v: j:0", "v:n", "v:s")
    r_pr = solve_layout_bilinear([0 <= i0, i0 < n1, 0 <= j0, j0 < n1, i0 < j0, s1 >= 1, s1 * i0 == s1 * j0], z3=z3)
    assert r_pr.verdict is LayoutVerdict.UNSAT

    # `x[5:]` vs `x[:-5]` and `x[50:]` vs `x[:-50]` peel to satisfiable linear leaves (comment 5107989893).
    for shift in (5, 50):
        ctx, (n, m, ai0, ai1, aj0, aj1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
        assertions = [
            n >= shift + 1,
            m >= 1,
            0 <= ai0,
            ai0 < n - shift,
            0 <= ai1,
            ai1 < m,
            0 <= aj0,
            aj0 < n - shift,
            0 <= aj1,
            aj1 < m,
            (ai0 + shift) * m + ai1 == aj0 * m + aj1,
        ]
        res = solve_layout_bilinear(assertions, z3=z3)
        assert res.verdict is LayoutVerdict.SAT
        assert res.rule is LayoutRule.MODULAR_AND_MIXED_RADIX_PEEL
        assert res.model is not None and _verify_full_model(assertions, res.model, z3)


def test_dim_floor_lifting_and_scaled_linear_base() -> None:
    """Dimension-only floor/mod lifting and non-monic linear base peeling cover split/interleaved layouts."""
    # 1. `x[:, :m//2]` vs `x[:, m//2:]` on an `(n, m)` buffer -> UNSAT (comment 5107989910).
    ctx1, (n1, m1, i10, i11, j10, j11) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    half1 = m1 / z3.IntVal(2, ctx=ctx1)
    q_halves = [
        n1 >= 1,
        m1 >= 2,
        0 <= i10,
        i10 < n1,
        0 <= i11,
        i11 < half1,
        0 <= j10,
        j10 < n1,
        0 <= j11,
        j11 < m1 - half1,
        i10 * m1 + i11 == j10 * m1 + half1 + j11,
    ]
    r_halves = solve_layout_bilinear(q_halves, z3=z3)
    assert r_halves.verdict is LayoutVerdict.UNSAT
    assert r_halves.rule is LayoutRule.MODULAR_AND_MIXED_RADIX_PEEL

    # 2. Even vs odd rows of an `(n, 3*m)` buffer -> UNSAT (comment 5107989910).
    ctx2, (n2, m2, i20, i21, j20, j21) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_3m = [
        n2 >= 2,
        m2 >= 1,
        0 <= i20,
        i20 < (n2 + 1) / z3.IntVal(2, ctx=ctx2),
        0 <= i21,
        i21 < 3 * m2,
        0 <= j20,
        j20 < n2 / z3.IntVal(2, ctx=ctx2),
        0 <= j21,
        j21 < 3 * m2,
        (2 * i20) * (3 * m2) + i21 == (2 * j20 + 1) * (3 * m2) + j21,
    ]
    r_3m = solve_layout_bilinear(q_3m, z3=z3)
    assert r_3m.verdict is LayoutVerdict.UNSAT
    assert r_3m.rule is LayoutRule.MODULAR_AND_MIXED_RADIX_PEEL

    # 3. Overlapping floor slices `x[:, :m//2 + 1]` vs `x[:, m//2:]` -> verified SAT with no leaked synthetic vars.
    ctx3, (n3, m3, i30, i31, j30, j31) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    half3 = m3 / z3.IntVal(2, ctx=ctx3)
    q_overlap_floor = [
        n3 >= 1,
        m3 >= 2,
        0 <= i30,
        i30 < n3,
        0 <= i31,
        i31 < half3 + 1,
        0 <= j30,
        j30 < n3,
        0 <= j31,
        j31 < m3 - half3,
        i30 * m3 + i31 == j30 * m3 + half3 + j31,
    ]
    r_ov = solve_layout_bilinear(q_overlap_floor, z3=z3)
    assert r_ov.verdict is LayoutVerdict.SAT
    assert r_ov.model is not None
    assert set(r_ov.model.keys()) == {"v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1"}
    assert _verify_full_model(q_overlap_floor, r_ov.model, z3)

    # 4. Direct test of non-monic linear division `_poly_divmod_linear` by `3 * m`.
    vm = VarAtom("v:m", VarKind.DIM)
    vi = VarAtom("v: i:0", VarKind.LAYOUT_IDX)
    poly_3m: Poly = {tuple(sorted((vm, vi), key=_atom_sort_key)): 6, (vm,): -3, (vi,): 1}
    dm = _poly_divmod_linear(poly_3m, {(vm,): 3})
    assert dm is not None
    q_lin, r_lin = dm
    assert q_lin == {(vi,): 2, (): -1}
    assert r_lin == {(vi,): 1}

    # 5. Regression for #538 review comment 5108606656: floor inside a `p:0` split definition.
    # Even vs odd rows of an `(n, k, m // 2)` buffer with `p:0 == k * (m / 2)` must return UNSAT.
    ctx5, (n5, k5, m5, p0, i50, i51, i52, j50, j51, j52) = _vars(
        "v:n", "v:k", "v:m", "p:0", "v: i:0", "v: i:1", "v: i:2", "v: j:0", "v: j:1", "v: j:2"
    )
    half_m5 = m5 / z3.IntVal(2, ctx=ctx5)
    q_split_floor = [
        n5 >= 2,
        k5 >= 1,
        m5 >= 2,
        p0 == k5 * half_m5,
        0 <= i50,
        i50 < (n5 + 1) / z3.IntVal(2, ctx=ctx5),
        0 <= i51,
        i51 < k5,
        0 <= i52,
        i52 < half_m5,
        0 <= j50,
        j50 < n5 / z3.IntVal(2, ctx=ctx5),
        0 <= j51,
        j51 < k5,
        0 <= j52,
        j52 < half_m5,
        (2 * i50) * p0 + i51 * half_m5 + i52 == (2 * j50 + 1) * p0 + j51 * half_m5 + j52,
    ]
    r_split_floor = solve_layout_bilinear(q_split_floor, z3=z3)
    assert r_split_floor.verdict is LayoutVerdict.UNSAT
    assert r_split_floor.rule is LayoutRule.MODULAR_AND_MIXED_RADIX_PEEL


def test_direct_unsat_rules_do_not_fire_on_boundary_sat_queries() -> None:
    """Every individual UNSAT rule (`L2a`, `L2b`, `L3a`, `L3b`, `L3c`) stays silent on tight SAT boundaries."""

    def _assert_not_false_unsat(
        assertions: list[Any],
        rule_name: str,
        *,
        require_sat: bool = True,
    ) -> None:
        """Verify no individual UNSAT rule fires and `solve_layout_bilinear` never returns UNSAT.

        Args:
            assertions: Tight boundary or soundness-mutant SAT query assertions.
            rule_name: Short identifier of the rule or mutant under direct verification.
            require_sat: When `True`, also require `solve_layout_bilinear` to return `SAT`.
        """
        parsed = _parse_layout_query(assertions, z3)
        verdict_lin, base_model = _check_linear_subset(parsed, z3)
        assert verdict_lin is LayoutVerdict.SAT, f"{rule_name}: linear subset unexpectedly UNSAT"
        dim_lbs = _compute_certified_dim_lower_bounds(parsed, base_model, z3)

        assert _try_rule_l2_constant_gcd(parsed, z3) is None, f"{rule_name}: L2a falsely fired UNSAT"
        assert _try_rule_l2_symbolic_factor(parsed, dim_lbs, z3) is None, f"{rule_name}: L2b falsely fired UNSAT"
        assert _try_rule_l3_box_disjoint(parsed, dim_lbs, z3) is None, f"{rule_name}: L3b falsely fired UNSAT"
        assert _try_rule_l3_monotone_in_place(parsed, dim_lbs, z3) is None, f"{rule_name}: L3c falsely fired UNSAT"
        peel_res, _ = _try_rule_l3_peel(parsed, dim_lbs, z3)
        assert peel_res is None or peel_res.verdict is LayoutVerdict.SAT, f"{rule_name}: L3a falsely fired UNSAT"
        if peel_res is not None and peel_res.model is not None:
            assert _verify_full_model(assertions, peel_res.model, z3)

        full = solve_layout_bilinear(assertions, z3=z3)
        assert full.verdict is not LayoutVerdict.UNSAT, f"{rule_name}: falsely returned UNSAT ({full.rule})"
        if require_sat:
            assert full.verdict is LayoutVerdict.SAT, f"{rule_name}: expected SAT, got {full.verdict} ({full.rule})"
        if full.verdict is LayoutVerdict.SAT:
            assert full.model is not None and _verify_full_model(assertions, full.model, z3)

    # L2a boundary: stride GCD is 2 and offset is 2 (divisible) or `k >= 1` (can be even).
    ctx1, (n1, m1, i1, j1) = _vars("v:n", "v:m", "v: i:0", "v: j:0")
    _assert_not_false_unsat(
        [n1 >= 2, m1 >= 1, 0 <= i1, i1 < n1, 0 <= j1, j1 < n1, 2 * m1 * i1 == 2 * m1 * j1 + 2],
        "L2a_divisible",
    )

    # L2b boundary: `|R| == F` at `n == 5` (must require strict `|R| < F`, never `<=`).
    ctx2, (m2, n2, i2, j2) = _vars("v:m", "v:n", "v: i:0", "v: j:0")
    _assert_not_false_unsat(
        [m2 >= 2, n2 >= 5, 0 <= i2, i2 < m2, 0 <= j2, j2 < m2, i2 * n2 + 5 == j2 * n2],
        "L2b_pos_eq_F",
    )
    ctx2b, (m2b, n2b, i2b, j2b) = _vars("v:m", "v:n", "v: i:0", "v: j:0")
    _assert_not_false_unsat(
        [m2b >= 2, n2b >= 5, 0 <= i2b, i2b < m2b, 0 <= j2b, j2b < m2b, i2b * n2b - 5 == j2b * n2b],
        "L2b_neg_eq_F",
    )

    # L3b boundaries: `E_max == 0` and `E_min == 0` (catches gap accepted at 0 AND index upper bound one too small).
    ctx3, (n3, m3, i30, i31, j30, j31) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    _assert_not_false_unsat(
        [
            n3 >= 1,
            m3 >= 1,
            0 <= i30,
            i30 < n3,
            0 <= i31,
            i31 < m3,
            0 <= j30,
            j30 < n3,
            0 <= j31,
            j31 < m3,
            i30 * m3 + i31 == (n3 * m3 - 1) + j30 * m3 + j31,
        ],
        "L3b_E_max_zero",
    )
    ctx3b, (n3b, m3b, i3b, j3b) = _vars("v:n", "v:m", "v: i:0", "v: j:0")
    _assert_not_false_unsat(
        [n3b >= 2, m3b >= 1, 0 <= i3b, i3b < n3b, 0 <= j3b, j3b < n3b, (i3b - j3b) * m3b + (n3b - 1) * m3b == 0],
        "L3b_E_min_zero",
    )

    # L3c boundaries: gap == 0 (stride `m - 1`, SAT at `(0, m-1) <lex (1, 0)`) and reversed gap == 0.
    ctx4, (n4, m4, i40, i41, j40, j41) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    _assert_not_false_unsat(
        [
            n4 >= 2,
            m4 >= 2,
            0 <= i40,
            i40 < n4,
            0 <= i41,
            i41 < m4,
            0 <= j40,
            j40 < n4,
            0 <= j41,
            j41 < m4,
            _lex_lt_z3([i40, i41], [j40, j41]),
            i40 * (m4 - 1) + i41 == j40 * (m4 - 1) + j41,
        ],
        "L3c_gap_zero",
    )
    ctx4b, (n4b, m4b, i4b0, i4b1, j4b0, j4b1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    _assert_not_false_unsat(
        [
            n4b >= 2,
            m4b >= 2,
            0 <= i4b0,
            i4b0 < n4b,
            0 <= i4b1,
            i4b1 < m4b,
            0 <= j4b0,
            j4b0 < n4b,
            0 <= j4b1,
            j4b1 < m4b,
            _lex_lt_z3([i4b0, i4b1], [j4b0, j4b1]),
            -i4b0 * (m4b - 1) - i4b1 == -j4b0 * (m4b - 1) - j4b1,
        ],
        "L3c_rev_gap_zero",
    )

    # L3a boundaries: only carry `k = +1` is SAT (`k = 0` is UNSAT); only carry `k = -1` is SAT; `i1 == m - 1` carry.
    ctx5, (n5, m5, i50, i51, j50, j51) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    _assert_not_false_unsat(
        [
            n5 >= 2,
            m5 >= 2,
            0 <= i50,
            i50 < n5,
            0 <= j50,
            j50 < n5,
            0 <= i51,
            i51 < m5,
            0 <= j51,
            j51 < m5,
            i50 < j50,
            (i51 - j51 + 1) + (i50 - j50) * m5 == 0,
        ],
        "L3a_carry_plus_one",
    )
    ctx5b, (n5b, m5b, i5b0, i5b1, j5b0, j5b1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    _assert_not_false_unsat(
        [
            n5b >= 2,
            m5b >= 2,
            0 <= i5b0,
            i5b0 < n5b,
            0 <= j5b0,
            j5b0 < n5b,
            0 <= i5b1,
            i5b1 < m5b,
            0 <= j5b1,
            j5b1 < m5b,
            i5b0 > j5b0,
            (i5b1 - j5b1 - 1) + (i5b0 - j5b0) * m5b == 0,
        ],
        "L3a_carry_minus_one",
    )
    ctx5c, (n5c, m5c, i5c0, i5c1, j5c0) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0")
    _assert_not_false_unsat(
        [
            n5c >= 2,
            m5c >= 1,
            0 <= i5c0,
            i5c0 < n5c,
            0 <= j5c0,
            j5c0 < n5c,
            0 <= i5c1,
            i5c1 < m5c,
            (i5c1 + 1) + (i5c0 - j5c0 - 1) * m5c == 0,
        ],
        "L3a_upper_bound_exact_carry",
    )

    # Regression for #538 review comment 5108606646: six satisfiable soundness-mutant queries.
    # 1. Unproven dim assumed >= 1: `0 <= i < 3, i*m + 1 == 0`, `m` free (SAT at `i=1, m=-1`).
    ctx_m1, (m_m1, i_m1) = _vars("v:m", "v: i:0")
    q_m1 = [0 <= i_m1, i_m1 < 3, i_m1 * m_m1 + 1 == 0]
    assert _verify_full_model(q_m1, {"v:m": -1, "v: i:0": 1}, z3)
    _assert_not_false_unsat(q_m1, "mutant_unproven_dim_ge_1", require_sat=False)

    # 2. Non-unique constant quotient: `m >= 3, 1 <= i <= n, 0 <= j <= 6, 2*i*m == j` (SAT at `m=3, n=1, i=1, j=6`).
    ctx_m2, (m_m2, n_m2, i_m2, j_m2) = _vars("v:m", "v:n", "v: i:0", "v: j:0")
    q_m2 = [m_m2 >= 3, 1 <= i_m2, i_m2 <= n_m2, 0 <= j_m2, j_m2 <= 6, 2 * i_m2 * m_m2 == j_m2]
    assert _verify_full_model(q_m2, {"v:m": 3, "v:n": 1, "v: i:0": 1, "v: j:0": 6}, z3)
    _assert_not_false_unsat(q_m2, "mutant_non_unique_const_quotient", require_sat=False)

    # 3. L3c lower bound: `i1, j1 in [-5, m)`, `i <lex j`, `i0*m + i1 == j0*m + j1`
    #    (SAT at `n=2, m=2, i=(0,1), j=(1,-1)`).
    ctx_m3, (n_m3, m_m3, i0_m3, i1_m3, j0_m3, j1_m3) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_m3 = [
        n_m3 >= 2,
        m_m3 >= 2,
        0 <= i0_m3,
        i0_m3 < n_m3,
        0 <= j0_m3,
        j0_m3 < n_m3,
        -5 <= i1_m3,
        i1_m3 < m_m3,
        -5 <= j1_m3,
        j1_m3 < m_m3,
        _lex_lt_z3([i0_m3, i1_m3], [j0_m3, j1_m3]),
        i0_m3 * m_m3 + i1_m3 == j0_m3 * m_m3 + j1_m3,
    ]
    assert _verify_full_model(
        q_m3, {"v:n": 2, "v:m": 2, "v: i:0": 0, "v: i:1": 1, "v: j:0": 1, "v: j:1": -1}, z3
    )
    _assert_not_false_unsat(q_m3, "mutant_l3c_lower_bound", require_sat=False)

    # 4. L3c equal upper bounds: `i1 in [0, m)`, `j1 in [0, 2*m)`, `i <lex j`, `i0*m - i1 == j0*m - j1`
    #    (SAT at `n=2, m=2, i=(0,0), j=(1,2)`).
    ctx_m4, (n_m4, m_m4, i0_m4, i1_m4, j0_m4, j1_m4) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_m4 = [
        n_m4 >= 2,
        m_m4 >= 2,
        0 <= i0_m4,
        i0_m4 < n_m4,
        0 <= j0_m4,
        j0_m4 < n_m4,
        0 <= i1_m4,
        i1_m4 < m_m4,
        0 <= j1_m4,
        j1_m4 < 2 * m_m4,
        _lex_lt_z3([i0_m4, i1_m4], [j0_m4, j1_m4]),
        i0_m4 * m_m4 - i1_m4 == j0_m4 * m_m4 - j1_m4,
    ]
    assert _verify_full_model(
        q_m4, {"v:n": 2, "v:m": 2, "v: i:0": 0, "v: i:1": 0, "v: j:0": 1, "v: j:1": 2}, z3
    )
    _assert_not_false_unsat(q_m4, "mutant_l3c_equal_upper_bounds", require_sat=False)

    # 5. `<=` taken as `<`: `Or(i0 < j0, And(i0 == j0, i1 <= j1))` with equal boxes from 0 (SAT at `i=j=(0,0)`).
    ctx_m5, (n_m5, m_m5, i0_m5, i1_m5, j0_m5, j1_m5) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    q_m5 = [
        n_m5 >= 2,
        m_m5 >= 2,
        0 <= i0_m5,
        i0_m5 < n_m5,
        0 <= j0_m5,
        j0_m5 < n_m5,
        0 <= i1_m5,
        i1_m5 < m_m5,
        0 <= j1_m5,
        j1_m5 < m_m5,
        z3.Or(i0_m5 < j0_m5, z3.And(i0_m5 == j0_m5, i1_m5 <= j1_m5)),
        i0_m5 * m_m5 + i1_m5 == j0_m5 * m_m5 + j1_m5,
    ]
    assert _verify_full_model(
        q_m5, {"v:n": 2, "v:m": 2, "v: i:0": 0, "v: i:1": 0, "v: j:0": 0, "v: j:1": 0}, z3
    )
    _assert_not_false_unsat(q_m5, "mutant_le_taken_as_lt", require_sat=False)

    # 6. `mod` lifting: `n == 5, n % 3 == 2, m >= 1, 0 <= i, j < n, i*m == j*m` (SAT at `n=5, m=1, i=j=0`).
    ctx_m6, (n_m6, m_m6, i_m6, j_m6) = _vars("v:n", "v:m", "v: i:0", "v: j:0")
    q_m6 = [
        n_m6 == 5,
        n_m6 % z3.IntVal(3, ctx=ctx_m6) == 2,
        m_m6 >= 1,
        0 <= i_m6,
        i_m6 < n_m6,
        0 <= j_m6,
        j_m6 < n_m6,
        i_m6 * m_m6 == j_m6 * m_m6,
    ]
    assert _verify_full_model(q_m6, {"v:n": 5, "v:m": 1, "v: i:0": 0, "v: j:0": 0}, z3)
    _assert_not_false_unsat(q_m6, "mutant_mod_lifting", require_sat=False)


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

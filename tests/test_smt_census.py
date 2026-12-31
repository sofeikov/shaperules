"""Unit tests for the SMT syntactic fragment classifier and non-invasive census hook."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import z3
from experimental.tensor_nia.smt_census import CaptureSource, Verdict, _export_corpus, capture_queries
from experimental.tensor_nia.smt_classifier import (
    Fragment,
    SmtLogic,
    SmtStatus,
    Subtag,
    VarAtom,
    _extract_product_splits,
    _poly_add,
    _PolyBuilder,
    assertions_to_smt2,
    classify_assertions,
    smt_logic_for_assertions,
    smt_logic_for_smt2,
)

import shaperules as sr
from shaperules import Facts, Layout, cases, dims

_ROOT = Path(__file__).resolve().parent.parent
_EXP_DIR = _ROOT / "experimental" / "tensor_nia"


def _vars(*names: str) -> tuple[z3.Context, list[z3.ArithRef]]:
    """Create a fresh Z3 context and integer variables for the given symbol names.

    Args:
        *names: Raw Z3 variable names to declare.

    Returns:
        A pair `(ctx, vars_list)` owning the newly declared Z3 `Int` constants.
    """
    ctx = z3.Context()
    return ctx, [z3.Int(name, ctx=ctx) for name in names]


def test_qf_lia_linear_and_floor_mod() -> None:
    """Linear arithmetic with constant floor and mod classifies as `Fragment.QF_LIA`."""
    ctx, (n, m, k) = _vars("v:n", "v:m", "v:k")
    cls = classify_assertions([n >= 0, m >= 0, k >= 0, n / 2 + (n + 1) / 2 != n, (2 * m + k) % 4 == 0], z3=z3)
    assert cls.bucket is Fragment.QF_LIA
    assert cls.has_floor is True
    assert cls.has_mod is True
    assert cls.nonlinear_in_floor is False
    assert cls.nonlinear_in_mod is False
    assert cls.num_nl_atoms == 0


def test_qf_mdo_bipartite_products_and_strict_pm1_offset() -> None:
    """Bipartite products, monomial divisibility, and `±1` strict offsets classify as `Fragment.QF_MDO`."""
    ctx, (a, b, c, d) = _vars("v:a", "v:b", "v:c", "v:d")
    cls = classify_assertions(
        [
            a >= 1,
            b >= 1,
            c >= 1,
            d >= 1,
            a * b - c * d == 0,
            a * b - 2 * c * d + 1 <= 0,
            (a * b) % 4 == 0,
            c != 1,
        ],
        z3=z3,
    )
    assert cls.bucket is Fragment.QF_MDO
    assert cls.has_strict_offset_pm1 is True
    assert Subtag.STRICT_OFFSET_PM1 in cls.subtags
    assert cls.num_mdo_nl_atoms == 3
    assert cls.num_additive_lia_atoms == 0
    assert cls.num_mixed_nl_atoms == 0
    assert cls.has_power_gt1 is False


def test_qf_mdo_inlines_product_splits() -> None:
    """Product-splitting variables `p:k == prod` are inlined before computing degree and bucket."""
    ctx, (a, b, c, d, p0) = _vars("v:a", "v:b", "v:c", "v:d", "p:0")
    cls = classify_assertions(
        [a >= 1, b >= 1, c >= 1, d >= 1, p0 == a * b, p0 * c == d],
        z3=z3,
    )
    assert cls.bucket is Fragment.QF_MDO
    assert Subtag.HAS_PRODUCT_SPLIT in cls.subtags
    assert cls.num_product_splits == 1
    assert cls.max_degree == 3
    assert cls.num_vars == 4


def test_product_plus_one_equality_is_not_mdo() -> None:
    """An equality `a*b - c*d == 1` introduces additive coupling and leaves `QF_MDO`."""
    ctx, (a, b, c, d) = _vars("v:a", "v:b", "v:c", "v:d")
    cls = classify_assertions([a >= 0, b >= 0, c >= 0, d >= 0, a * b - c * d == 1], z3=z3)
    assert cls.bucket is Fragment.MIXED_POLY_SINGLE_NL
    assert cls.num_mixed_nl_atoms == 1


def test_product_plus_one_non_strict_le_is_not_mdo() -> None:
    """Non-strict `a*b <= c*d + 1` is not a pure multiplicative inequality."""
    ctx, (a, b, c, d) = _vars("v:a", "v:b", "v:c", "v:d")
    cls = classify_assertions([a >= 0, b >= 0, c >= 0, d >= 0, a * b - c * d - 1 <= 0], z3=z3)
    assert cls.bucket is Fragment.MIXED_POLY_SINGLE_NL


def test_stratified_lia_mdo_single_var_interface() -> None:
    """Floor definitions feeding one variable each into MDO classify as `Fragment.STRATIFIED_LIA_MDO`."""
    ctx, (b, h, w, h1, w1, l_var) = _vars("v:b", "v:h", "v:w", "v:h1", "v:w1", "v:L")
    cls = classify_assertions(
        [
            b >= 1,
            h >= 0,
            w >= 0,
            h1 >= 0,
            w1 >= 0,
            l_var >= 0,
            h1 == (h + 1) / 2,
            w1 == (w + 1) / 2,
            b * h1 * w1 == b * l_var,
            h1 < w1,
        ],
        z3=z3,
    )
    assert cls.bucket is Fragment.STRATIFIED_LIA_MDO
    assert Subtag.SINGLE_VAR_INTERFACE in cls.subtags


def test_stratified_lia_mdo_rejects_private_var_comparison_bridge() -> None:
    """Two-variable comparisons outside the MDO closure merge LIA components (Theorem 2 fix)."""
    # Exact counterexample from PR #522 review: z1 == z2 links x1 == z1 + 2 and x2 == z2 + 1.
    ctx, (x1, x2, u, w, z1, z2) = _vars("v:x1", "v:x2", "v:u", "v:w", "v:z1", "v:z2")
    cls_single = classify_assertions(
        [
            x1 >= 0,
            x2 >= 0,
            u >= 0,
            w >= 0,
            z1 >= 0,
            z2 >= 0,
            x1 * u == w,
            x1 == z1 + 2,
            x2 == z2 + 1,
            z1 == z2,
            x1 == x2,
        ],
        z3=z3,
    )
    assert cls_single.bucket is not Fragment.STRATIFIED_LIA_MDO
    assert cls_single.bucket is Fragment.MIXED_POLY_SINGLE_NL
    assert Subtag.SINGLE_MDO_WITH_LIA_COUPLING in cls_single.subtags

    # Adding a second MDO atom escalates the same private-variable bridge to `Cyclic_NIA`.
    ctx2, (x1b, x2b, u2, w2, v2, t2, z1b, z2b) = _vars(
        "v:x1", "v:x2", "v:u", "v:w", "v:v", "v:t", "v:z1", "v:z2"
    )
    cls_cyclic = classify_assertions(
        [
            x1b >= 0,
            x2b >= 0,
            u2 >= 0,
            w2 >= 0,
            v2 >= 0,
            t2 >= 0,
            z1b >= 0,
            z2b >= 0,
            x1b * u2 == w2,
            x2b * v2 == t2,
            x1b == z1b + 2,
            x2b == z2b + 1,
            z1b == z2b,
        ],
        z3=z3,
    )
    assert cls_cyclic.bucket is Fragment.CYCLIC_NIA
    assert Subtag.LIA_MDO_CYCLE in cls_cyclic.subtags

    # A strict inequality `h < w` between private variables likewise merges components.
    ctx3, (b, h, w, h1, w1, l_var) = _vars("v:b", "v:h", "v:w", "v:h1", "v:w1", "v:L")
    cls_ineq = classify_assertions(
        [
            b >= 1,
            h >= 0,
            w >= 0,
            h1 >= 0,
            w1 >= 0,
            l_var >= 0,
            h1 == (h + 1) / 2,
            w1 == (w + 1) / 2,
            b * h1 * w1 == b * l_var,
            h < w,
        ],
        z3=z3,
    )
    assert cls_ineq.bucket is not Fragment.STRATIFIED_LIA_MDO
    assert Subtag.SINGLE_MDO_WITH_LIA_COUPLING in cls_ineq.subtags


def test_product_splits_occurs_check_and_order_independence() -> None:
    """Self-referential or cyclic `p:k` equalities are not dropped and lower order-independently."""
    ctx1, (a1, b1, p1) = _vars("v:a", "v:b", "p:0")
    order1 = [a1 >= 2, b1 >= 1, p1 == p1 * a1, p1 == a1 * b1]
    defs1, rem1 = _extract_product_splits(order1, z3)
    cls1 = classify_assertions(order1, z3=z3)

    ctx2, (a2, b2, p2) = _vars("v:a", "v:b", "p:0")
    order2 = [a2 >= 2, b2 >= 1, p2 == a2 * b2, p2 == p2 * a2]
    defs2, rem2 = _extract_product_splits(order2, z3)
    cls2 = classify_assertions(order2, z3=z3)

    assert cls1 == cls2
    assert cls1.bucket is Fragment.QF_MDO
    assert cls1.num_product_splits == 1
    assert set(defs1) == {"p:0"}
    assert set(defs2) == {"p:0"}
    assert len(rem1) == 3
    assert len(rem2) == 3

    # Both orders lower the remaining equality to `a*b - a^2*b == 0` (rejecting a=8, b=4).
    for defs, rem in ((defs1, rem1), (defs2, rem2)):
        builder = _PolyBuilder(z3, defs)
        eq = [r for r in rem if r.decl().kind() == z3.Z3_OP_EQ][0]
        lhs, rhs = eq.children()
        diff = _poly_add(builder.build(lhs), builder.build(rhs), -1)
        assert diff is not None
        assert len(diff) == 2
        assert all(any(isinstance(atom, VarAtom) and atom.name == "v:a" for atom in mono) for mono in diff)
        assert not any(isinstance(atom, VarAtom) and atom.name == "p:0" for mono in diff for atom in mono)

    # Mutual 2-cycle keeps the cycle-closing equation in `remaining`.
    ctx3, (a3, b3, p0_3, p1_3) = _vars("v:a", "v:b", "p:0", "p:1")
    defs3, rem3 = _extract_product_splits([a3 >= 2, b3 >= 2, p0_3 == p1_3 * a3, p1_3 == p0_3 * b3], z3)
    assert set(defs3) == {"p:0"}
    assert len(rem3) == 3


def test_trivial_nonnegative_nonlinear_atoms_are_skipped() -> None:
    """Trivial non-negative inequalities such as `m*m >= 0` and `n*n >= -1` do not count as nonlinear."""
    ctx1, (m1, k1) = _vars("v:m", "v:k")
    with_sq = classify_assertions([m1 >= 0, k1 >= 0, m1 * m1 >= 0, 3 * m1 == k1 * k1 - 2], z3=z3)
    ctx2, (m2, k2) = _vars("v:m", "v:k")
    without_sq = classify_assertions([m2 >= 0, k2 >= 0, 3 * m2 == k2 * k2 - 2], z3=z3)
    assert with_sq == without_sq
    assert with_sq.bucket is Fragment.MIXED_POLY_SINGLE_NL
    assert with_sq.num_nl_atoms == 1

    # `n*n >= -1` (`n*n + 1 >= 0`) is likewise trivially satisfied over all integers.
    ctx3, (n3, k3) = _vars("v:n", "v:k")
    cls3 = classify_assertions([n3 >= 0, k3 >= 0, n3 * n3 >= -1, n3 * n3 == k3 - 1], z3=z3)
    assert cls3.bucket is Fragment.MIXED_POLY_SINGLE_NL
    assert cls3.num_nl_atoms == 1

    # `a*b >= 0` is trivial when `a >= 0, b >= 0`, but non-trivial without non-negativity bounds or with `>= 1`.
    ctx4, (a4, b4) = _vars("v:a", "v:b")
    assert classify_assertions([a4 >= 0, b4 >= 0, a4 * b4 >= 0], z3=z3).bucket is Fragment.QF_LIA
    assert classify_assertions([a4 * b4 >= 0], z3=z3).bucket is Fragment.QF_MDO
    assert classify_assertions([a4 >= 0, b4 >= 0, a4 * b4 >= 1], z3=z3).bucket is Fragment.QF_MDO


def test_cyclic_nia_julia_robinson_detected() -> None:
    """Julia Robinson's `* -> +1 -> *` addition encoding classifies as `Fragment.CYCLIC_NIA`."""
    ctx, (a, b, c, p, p1, q, q1, r, r1, s, t, t1) = _vars(
        "v:a", "v:b", "v:c", "v:p", "v:p1", "v:q", "v:q1", "v:r", "v:r1", "v:s", "v:t", "v:t1"
    )
    cls = classify_assertions(
        [
            a >= 0,
            b >= 0,
            c >= 1,
            p == a * c,
            p1 == p + 1,
            q == b * c,
            q1 == q + 1,
            r == a * b,
            r1 == r + 1,
            s == c * c,
            t == s * r1,
            t1 == t + 1,
            p1 * q1 == t1,
        ],
        z3=z3,
    )
    assert cls.bucket is Fragment.CYCLIC_NIA
    assert Subtag.LIA_MDO_CYCLE in cls.subtags
    assert cls.has_power_gt1 is True


def test_layout_bilinear_detection() -> None:
    """Symbolic-stride overlap linear in bounded layout indices classifies as `Fragment.LAYOUT_BILINEAR`."""
    ctx, (n, m, i0, i1, j0, j1) = _vars("v:n", "v:m", "v: i:0", "v: i:1", "v: j:0", "v: j:1")
    cls = classify_assertions(
        [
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
        ],
        z3=z3,
    )
    assert cls.bucket is Fragment.LAYOUT_BILINEAR
    assert cls.num_idx_vars == 4
    assert cls.num_dim_vars == 2


def test_finite_domain_upper_bound_propagation() -> None:
    """Top-level monomial bounds propagate finite upper bounds across positive factors."""
    ctx, (p, h, t) = _vars("v:P", "v:H", "v:T")
    cls = classify_assertions([p >= 0, h >= 1, t >= 1, p == h * t, p <= 6], z3=z3)
    assert cls.bucket is Fragment.QF_MDO
    assert cls.all_vars_upper_bounded is True
    assert cls.max_inferred_upper_bound == 6
    assert Subtag.FINITE_DOMAIN_NL in cls.subtags


def test_nested_floor_with_var_and_floor_atoms_sorts_cleanly() -> None:
    """Nested floors mixing `VarAtom` and `FloorAtom` sort deterministically without `TypeError`."""
    ctx, (n, m) = _vars("v:n", "v:m")
    nested = (n + n / 2) / 3
    cls = classify_assertions([n >= 0, m >= 0, nested == m, (nested + m) / 2 >= 0], z3=z3)
    assert cls.bucket is Fragment.QF_LIA
    assert cls.has_floor is True
    assert cls.nonlinear_in_floor is False


def test_disguised_factored_product_detected() -> None:
    """Expanded `B*C*(qH - 1)*(qW - 1) >= 1` is tagged `Subtag.DISGUISED_FACTORED_PRODUCT`."""
    ctx, (b, c, h, w) = _vars("v:B", "v:C", "v:H", "v:W")
    qh = (h + 1) / 2
    qw = (w + 1) / 2
    expanded = b * c + b * c * qh * qw - b * c * qh - b * c * qw
    cls = classify_assertions([b >= 2, c >= 2, h >= 4, w >= 4, z3.Not(expanded >= 1)], z3=z3)
    assert cls.bucket is Fragment.MIXED_POLY_SINGLE_NL
    assert Subtag.DISGUISED_FACTORED_PRODUCT in cls.subtags


def test_smt2_round_trip_and_dedup_digest() -> None:
    """Canonical SMT-LIB2 body hashes match regardless of comments/status and parse back cleanly."""
    ctx1, (x1, y1) = _vars("v:n", "v: i:0")
    smt1, d1 = assertions_to_smt2([x1 >= 0, y1 >= 0, x1 * y1 == 12], ctx=ctx1, status=SmtStatus.SAT, z3=z3)
    ctx2, (x2, y2) = _vars("v:n", "v: i:0")
    smt2, d2 = assertions_to_smt2(
        [x2 >= 0, y2 >= 0, x2 * y2 == 12],
        ctx=ctx2,
        status=SmtStatus.UNKNOWN,
        comments=["note"],
        z3=z3,
    )
    assert d1 == d2
    assert "(set-logic QF_NIA)" in smt1
    clean = "\n".join(
        ln
        for ln in smt2.splitlines()
        if not ln.lstrip().startswith(("(set-logic", "(set-info", "(check-sat"))
    )
    parsed = z3.parse_smt2_string(clean, ctx=z3.Context())
    assert len(parsed) == 3


def test_capture_hook_records_queries_without_breaking_shaperules(tmp_path: Path) -> None:
    """Non-invasive `capture_queries` hook logs Z3 calls across `_smt` without altering verdicts.

    Args:
        tmp_path: Pytest temporary directory for the captured JSONL log.
    """
    out = tmp_path / "captured.jsonl"
    with capture_queries(out, source=CaptureSource.UNIT) as rec:
        rec.set_scenario("unit_smoke")
        assert dims.equal("n//2 + (n+1)//2", "n") is True
        assert (
            cases.all_of(cases.compare("x*x", "==", "2*y*y"), cases.compare("y", ">=", 1)).under()
            is None
        )
        res = sr.layout.overlap(
            Layout(("n", "m"), ("2*m", 3), 0),
            Layout(("n", "m"), ("2*m", 3), 1),
            facts=Facts().at_least("n", 1).at_least("m", 1),
        )
        assert isinstance(res, (sr.Known, sr.Unknown))

    lines = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 2
    assert all("error" not in r for r in lines)
    buckets = {r["classification"]["bucket"] for r in lines if "classification" in r}
    assert Fragment.QF_MDO in buckets


def test_qf_lia_bucket_with_skipped_nonlinear_atom_emits_qf_nia_logic(tmp_path: Path) -> None:
    """Queries classified as `QF_LIA` whose raw text retains a skipped product export `(set-logic QF_NIA)`.

    Args:
        tmp_path: Pytest temporary directory for the exported `.smt2` corpus.
    """
    ctx, (k, m) = _vars("v:k", "v:m")
    assertions = [k >= 0, m >= 0, k * m >= -2, k + m <= 10]
    cls = classify_assertions(assertions, z3=z3)
    assert cls.bucket is Fragment.QF_LIA
    assert smt_logic_for_assertions(assertions, z3=z3) is SmtLogic.QF_NIA

    smt2_body, digest = assertions_to_smt2(assertions, ctx=ctx, logic=SmtLogic.QF_NIA, z3=z3)
    assert smt_logic_for_smt2(smt2_body, z3=z3) is SmtLogic.QF_NIA

    entry = {
        "digest": digest,
        "smt2_body": smt2_body,
        "classification": cls.to_dict(),
        "primary_verdict": Verdict.SAT,
        "verdicts": {"sat": 1},
        "max_duration_ms": 1.0,
        "any_unknown": False,
        "any_hit_largest_unsat_core": False,
        "entry_points": ["unit"],
        "caller_modules": ["unit"],
        "workloads": ["unit"],
        "rlimits": [0],
    }
    manifest = _export_corpus({digest: entry}, tmp_path)
    assert len(manifest) == 1
    exported_text = (tmp_path / manifest[0]["rel_path"]).read_text(encoding="utf-8")
    assert "; bucket: QF_LIA" in exported_text
    assert "(set-logic QF_NIA)" in exported_text
    assert "(set-logic QF_LIA)" not in exported_text

    # Purely linear queries without skipped products still emit `(set-logic QF_LIA)`.
    ctx_lin, (x, y) = _vars("v:x", "v:y")
    lin_assertions = [x >= 0, y >= 0, 2 * x - 3 * y <= 5, (x + 1) / 2 == y]
    assert smt_logic_for_assertions(lin_assertions, z3=z3) is SmtLogic.QF_LIA
    lin_smt2, lin_digest = assertions_to_smt2(lin_assertions, ctx=ctx_lin, logic=SmtLogic.QF_LIA, z3=z3)
    assert smt_logic_for_smt2(lin_smt2, z3=z3) is SmtLogic.QF_LIA
    lin_entry = {
        **entry,
        "digest": lin_digest,
        "smt2_body": lin_smt2,
        "classification": classify_assertions(lin_assertions, z3=z3).to_dict(),
    }
    lin_manifest = _export_corpus({lin_digest: lin_entry}, tmp_path / "lin")
    lin_exported = (tmp_path / "lin" / lin_manifest[0]["rel_path"]).read_text(encoding="utf-8")
    assert "(set-logic QF_LIA)" in lin_exported


def test_committed_smt2_benchmarks_parse_in_z3() -> None:
    """Every committed `.smt2` showcase file parses in Z3 and matches its header metadata."""
    queries_dir = _EXP_DIR / "benchmarks" / "queries"
    smt2_files = sorted(queries_dir.rglob("*.smt2"))
    assert len(smt2_files) == 96
    for path in smt2_files:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        header_buckets = [ln.split(": ", 1)[1] for ln in lines if ln.startswith("; bucket: ")]
        assert len(header_buckets) == 1, path
        header_dims = [ln for ln in lines if ln.startswith("; dims: ")]
        assert len(header_dims) == 1, path
        clean = "\n".join(
            ln
            for ln in lines
            if not ln.lstrip().startswith(("(set-logic", "(set-info", "(check-sat"))
        )
        parsed = list(z3.parse_smt2_string(clean, ctx=z3.Context()))
        assert len(parsed) >= 1, path
        cls = classify_assertions(parsed, z3=z3)
        assert str(cls.bucket) == header_buckets[0], (
            f"{path.relative_to(_ROOT)}: header={header_buckets[0]} vs classifier={cls.bucket}"
        )
        expected_dims = (
            f"; dims: vars={cls.num_vars} (dim={cls.num_dim_vars}, idx={cls.num_idx_vars}, "
            f"any={cls.num_any_vars}) atoms={cls.num_atoms} nl_atoms={cls.num_nl_atoms} "
            f"max_deg={cls.max_degree}"
        )
        assert header_dims[0] == expected_dims, (
            f"{path.relative_to(_ROOT)}: header={header_dims[0]} vs classifier={expected_dims}"
        )
        expected_logic = smt_logic_for_assertions(parsed, z3=z3)
        assert f"(set-logic {expected_logic})" in lines, (
            f"{path.relative_to(_ROOT)}: expected (set-logic {expected_logic})"
        )
        assert f"_{str(cls.bucket).lower()}_" in path.name, path.name


def test_experimental_markdown_files_have_no_wrapped_lines() -> None:
    """Every Markdown file under `experimental/tensor_nia/` keeps each paragraph and bullet on one line."""
    spec = importlib.util.spec_from_file_location("markdown_lines", _ROOT / "tools" / "markdown_lines.py")
    assert spec is not None and spec.loader is not None
    ml = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ml)
    md_files = sorted(_EXP_DIR.rglob("*.md"))
    assert len(md_files) >= 4
    for path in md_files:
        wrapped = ml.wrapped_lines(path.read_text(encoding="utf-8"))
        assert not wrapped, f"{path.relative_to(_ROOT)} has wrapped lines: {wrapped}"

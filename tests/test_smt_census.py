"""Unit tests for the SMT syntactic fragment classifier and non-invasive census hook."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import z3
from experimental.tensor_nia.smt_census import CaptureSource, capture_queries
from experimental.tensor_nia.smt_classifier import (
    Fragment,
    SmtStatus,
    Subtag,
    assertions_to_smt2,
    classify_assertions,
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


def test_committed_smt2_benchmarks_parse_in_z3() -> None:
    """Every committed `.smt2` showcase file under `experimental/tensor_nia/benchmarks/` parses in Z3."""
    queries_dir = _EXP_DIR / "benchmarks" / "queries"
    smt2_files = sorted(queries_dir.rglob("*.smt2"))
    assert len(smt2_files) >= 90
    for path in smt2_files:
        clean = "\n".join(
            ln
            for ln in path.read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith(("(set-logic", "(set-info", "(check-sat"))
        )
        parsed = z3.parse_smt2_string(clean, ctx=z3.Context())
        assert len(parsed) >= 1, path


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

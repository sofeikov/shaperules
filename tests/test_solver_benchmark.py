"""Tests of the command that measures the exact solvers on saved queries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("z3")

from experimental.tensor_nia import solver_benchmark as bench

_QUERIES = Path(__file__).parents[1] / "experimental" / "tensor_nia" / "benchmarks" / "queries"
_PRODUCT = "(declare-fun a () Int)(declare-fun b () Int)(assert (>= a 1))(assert (>= b 1))(assert (= (* a b) 6))"
_LINEAR = "(declare-fun a () Int)(assert (>= a 1))"


def test_a_query_is_read_once_from_files_and_captures(tmp_path: Path) -> None:
    """Copies that differ in comments and in the recorded status are one query."""
    (tmp_path / "one.smt2").write_text(f"; a comment\n(set-info :status sat)\n{_PRODUCT}\n", encoding="utf-8")
    rows = [{"smt2_body": f"(set-info :status unknown)\n{_PRODUCT}\n"}, {"smt2_body": _LINEAR}, {"verdict": "sat"}]
    (tmp_path / "two.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    (tmp_path / "three.txt").write_text(_PRODUCT, encoding="utf-8")
    assert [name for name, _ in bench.read_queries([tmp_path])] == ["one.smt2", "two.jsonl:2"]


def test_each_query_goes_to_its_solver(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The table has a row for each solver, and a linear query is left out."""
    (tmp_path / "linear.smt2").write_text(_LINEAR, encoding="utf-8")
    factored = next((_QUERIES / "representative").glob("09_cyclic_nia_*.smt2"))
    product = next((_QUERIES / "representative").glob("03_qf_mdo_*.smt2"))
    assert bench.main([str(tmp_path), str(factored), str(product)]) == 0
    printed = capsys.readouterr().out
    assert "| QF_MDO | exact | 1 | 0 | 1 | 0 |" in printed
    assert "| factored product | exact | 1 | 0 | 1 | 0 |" in printed
    assert "Left out, because they are for neither solver: 1." in printed
    assert "CONFLICT" not in printed


def test_a_contradiction_is_reported() -> None:
    """`sat` against `unsat` is a conflict, and an open query is not."""
    wrong = bench.Run("q", bench.Procedure.QF_MDO, "sat", "tier1", 1.0, "unsat", 2.0)
    left_open = bench.Run("r", bench.Procedure.FACTORED, "unknown", "open", 1.0, "unsat", 2.0)
    assert wrong.conflict
    assert not left_open.conflict
    text = bench.summary([wrong, left_open], 0)
    assert "CONFLICT: q: sat, stock Z3: unsat." in text
    assert "Open: r (stock Z3: unsat)." in text

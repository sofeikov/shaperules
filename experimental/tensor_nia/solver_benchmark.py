"""Runs the exact solvers on saved queries and compares them with stock Z3.

A query is an `.smt2` file, or a line of a `.jsonl` capture of `experimental.tensor_nia.smt_census`. Queries in the
class `QF_MDO` go to `solve_qf_mdo`, and queries with the tag `disguised_factored_product` go to `solve_factored`. The
other queries are counted and left out.

Usage:
    uv run python -m experimental.tensor_nia.solver_benchmark experimental/tensor_nia/benchmarks/queries
    uv run python -m experimental.tensor_nia.solver_benchmark /tmp/smt_census_full/queries/hard --fallback-ms 1000
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from experimental.tensor_nia.factored_product_solver import solve_factored, stock_z3
from experimental.tensor_nia.qf_mdo_solver import solve_qf_mdo
from experimental.tensor_nia.smt_classifier import Fragment, Subtag, classify_assertions

_OPEN = "unknown"


class Procedure(StrEnum):
    """Solver that a query goes to."""

    QF_MDO = "QF_MDO"
    FACTORED = "factored product"


@dataclass(frozen=True)
class Run:
    """Answers to one query.

    Attributes:
        name: File of the query, with the line number for a capture.
        procedure: Solver that ran.
        verdict: Its answer: `sat`, `unsat` or `unknown`. A `sat` has a model that the solver checked on the query.
        stage: Part of the solver that settled the query.
        ms: Its time in milliseconds.
        z3_verdict: Answer of stock Z3.
        z3_ms: Time of stock Z3 in milliseconds.
    """

    name: str
    procedure: Procedure
    verdict: str
    stage: str
    ms: float
    z3_verdict: str
    z3_ms: float

    @property
    def conflict(self) -> bool:
        """Whether one of the two says `sat` and the other `unsat`."""
        return _OPEN not in (self.verdict, self.z3_verdict) and self.verdict != self.z3_verdict


def read_queries(paths: Iterable[Path]) -> Iterator[tuple[str, str]]:
    """Read saved queries, each text once.

    Args:
        paths: `.smt2` files, `.jsonl` captures, or directories that hold them at any depth.

    Yields:
        Name and SMT-LIB2 text of each query, in the order of the sorted paths.
    """
    seen: set[str] = set()
    for path in paths:
        files = sorted(file for file in path.rglob("*") if file.is_file()) if path.is_dir() else [path]
        for file in files:
            if file.suffix == ".smt2":
                texts = [(file.name, file.read_text(encoding="utf-8"))]
            elif file.suffix == ".jsonl":
                lines = enumerate(file.read_text(encoding="utf-8").splitlines(), start=1)
                bodies = ((number, json.loads(line).get("smt2_body")) for number, line in lines)
                texts = [(f"{file.name}:{number}", body) for number, body in bodies if body]
            else:
                continue
            for name, text in texts:
                # Comments and the recorded status differ between copies of one query.
                key = "\n".join(line for line in text.splitlines() if not line.startswith((";", "(set-info")))
                if key not in seen:
                    seen.add(key)
                    yield name, text


def choose_procedure(assertions: Sequence[Any]) -> Procedure | None:
    """Choose the solver for a query.

    Args:
        assertions: Z3 Boolean expressions, read as a conjunction.

    Returns:
        The solver, or `None` when the query is for neither.
    """
    found = classify_assertions(assertions)
    if found.bucket is Fragment.QF_MDO:
        return Procedure.QF_MDO
    return Procedure.FACTORED if Subtag.DISGUISED_FACTORED_PRODUCT in found.subtags else None


def run_query(name: str, text: str, z3_ms: int, fallback_ms: int | None = None) -> Run | None:
    """Give one query to its solver and to stock Z3.

    Args:
        name: Name of the query.
        text: SMT-LIB2 text.
        z3_ms: Time limit of stock Z3 in milliseconds.
        fallback_ms: Time limit of the Z3 fallback of `solve_factored`, or `None` for no fallback.

    Returns:
        The answers, or `None` when the query is for neither solver.
    """
    import z3

    assertions = list(z3.parse_smt2_string(text, ctx=z3.Context()))
    procedure = choose_procedure(assertions)
    if procedure is None:
        return None
    start = time.perf_counter()
    if procedure is Procedure.QF_MDO:
        exact = solve_qf_mdo(assertions)
        verdict, stage = str(exact.verdict), str(exact.stage)
    else:
        fallback = None if fallback_ms is None else stock_z3(timeout_ms=fallback_ms)
        factored = solve_factored(assertions, fallback=fallback)
        verdict, stage = str(factored.verdict), str(factored.stage)
    middle = time.perf_counter()
    other = stock_z3(timeout_ms=z3_ms)(assertions)
    end = time.perf_counter()
    return Run(name, procedure, verdict, stage, (middle - start) * 1e3, str(other.verdict), (end - middle) * 1e3)


def summary(runs: Sequence[Run], left_out: int) -> str:
    """Write the results as Markdown.

    Args:
        runs: Answers to each query.
        left_out: Number of queries that are for neither solver.

    Returns:
        A table, the open queries and the conflicts.
    """
    lines = [
        "| Queries | Solver | Number | `sat` | `unsat` | Open | Median ms | p95 ms | Max ms | Total s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for procedure in Procedure:
        chosen = [run for run in runs if run.procedure is procedure]
        if not chosen:
            continue
        for solver, verdicts, times in (
            ("exact", [run.verdict for run in chosen], sorted(run.ms for run in chosen)),
            ("stock Z3", [run.z3_verdict for run in chosen], sorted(run.z3_ms for run in chosen)),
        ):
            count = Counter(verdicts)
            p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
            lines.append(
                f"| {procedure} | {solver} | {len(chosen)} | {count['sat']} | {count['unsat']} | {count[_OPEN]} "
                f"| {statistics.median(times):.1f} | {p95:.1f} | {times[-1]:.1f} | {sum(times) / 1e3:.2f} |"
            )
    lines += ["", f"Left out, because they are for neither solver: {left_out}."]
    lines += [f"Open: {run.name} (stock Z3: {run.z3_verdict})." for run in runs if run.verdict == _OPEN]
    lines += [f"CONFLICT: {run.name}: {run.verdict}, stock Z3: {run.z3_verdict}." for run in runs if run.conflict]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the solvers on saved queries and print the results.

    Args:
        argv: Arguments of the command line, `sys.argv[1:]` when omitted.

    Returns:
        1 when a solver and stock Z3 contradict each other, else 0.
    """
    parser = argparse.ArgumentParser(description="Run the exact solvers on saved queries and compare them with Z3.")
    parser.add_argument("paths", nargs="+", type=Path, help=".smt2 files, .jsonl captures, or directories of them")
    parser.add_argument("--z3-ms", type=int, default=1000, help="time limit of stock Z3 per query")
    parser.add_argument("--fallback-ms", type=int, default=None, help="let solve_factored ask Z3 for this long")
    args = parser.parse_args(argv)
    runs: list[Run] = []
    left_out = 0
    for name, text in read_queries(args.paths):
        run = run_query(name, text, args.z3_ms, args.fallback_ms)
        if run is None:
            left_out += 1
        else:
            runs.append(run)
    print(summary(runs, left_out))
    return int(any(run.conflict for run in runs))


if __name__ == "__main__":
    raise SystemExit(main())

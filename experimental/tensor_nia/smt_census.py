"""Non-invasive Z3 query census, stress suite, SMT-LIB2 exporter, and tactic benchmarker.

Instruments `shaperules._smt` at runtime without modifying `src/shaperules/` to
record every logical Z3 query, classify its syntactic fragment via
`experimental.tensor_nia.smt_classifier`, export canonical `.smt2` benchmarks,
and measure stock Z3 tactics (`SimpleSolver`, `default`, `qfnia`, `nla2bv`)
head-to-head.

Usage:
    uv run python -m experimental.tensor_nia.smt_census all --out /tmp/smt_census_out
    SHAPERULES_SMT_CENSUS_OUT=/tmp/dir uv run pytest -p experimental.tensor_nia.smt_census tests/test_smt.py
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import inspect
import json
import multiprocessing
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from experimental.tensor_nia.smt_classifier import (
    ALL_FRAGMENTS,
    Fragment,
    SmtStatus,
    Subtag,
    assertions_to_smt2,
    classify_assertions,
    smt_logic_for_assertions,
    smt_logic_for_smt2,
)

# ---------------------------------------------------------------------------
# String enums and runtime constants
# ---------------------------------------------------------------------------

_CENSUS_ENV_VAR = "SHAPERULES_SMT_CENSUS_OUT"
_CENSUS_SOURCE_ENV_VAR = "SHAPERULES_SMT_CENSUS_SOURCE"


class Verdict(StrEnum):
    """Solver outcome recorded for a Z3 query or tactic benchmark run."""

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"
    ERROR = "error"
    MIXED = "mixed"


class TacticName(StrEnum):
    """Z3 solver configuration evaluated in the 4-tactic baseline benchmark."""

    SHAPERULES_SIMPLE = "shaperules_simple"
    Z3_DEFAULT = "z3_default"
    Z3_QFNIA = "z3_qfnia"
    Z3_NLA2BV_16 = "z3_nla2bv_16"


ALL_TACTICS: tuple[TacticName, ...] = tuple(TacticName)


class CaptureSource(StrEnum):
    """Workload source tag identifying where a captured Z3 query originated."""

    PYTEST = "pytest"
    STRESS = "stress"
    CUSTOM = "custom"
    UNIT = "unit"
    UNKNOWN = "unknown"


class SubsetName(StrEnum):
    """Named export subset inside the SMT-LIB2 benchmark directory."""

    HARD = "hard"


class CliCommand(StrEnum):
    """Top-level CLI subcommand accepted by `smt_census.main`."""

    ALL = "all"
    AGGREGATE = "aggregate"
    STRESS = "stress"


_SMT_ENTRY_POINTS: frozenset[str] = frozenset({
    "check_stated_sat",
    "unique_from_stated",
    "solve_unique",
    "prove_poly",
    "prove_divides",
    "prove_condition",
    "joint_unsat",
    "find_model",
    "find_minimal_model",
    "prove_layouts_disjoint",
    "prove_in_place_safe",
    "layout_overlap_smt",
    "layout_in_place_smt",
    "_all_alike",
    "_overlap_witness_universal",
    "_in_place_witness_universal",
    "_solve_unique_impl",
})

_ORCHESTRATION_MODULES: frozenset[str] = frozenset({
    "chains",
    "adapters",
    "graph",
    "diverge",
    "layout",
    "matching",
    "repairs",
})

_DIRECT_SMT_CALLER = "direct_smt"

# ---------------------------------------------------------------------------
# Non-invasive runtime capture hook over `shaperules._smt`
# ---------------------------------------------------------------------------


@dataclass
class _QueryStats:
    """Mutable per-logical-query pass telemetry collected during `_smt._check` calls.

    Attributes:
        num_passes: Total number of Z3 `solver.check()` passes executed for this query.
        z3_check_ms: Cumulative milliseconds spent inside `solver.check()`.
        hit_largest_unsat_core: Whether a bounded pass returned `unsat` with a non-empty
            `unsat_core()` (forcing `_smt` to discard the `unsat` as `unknown`).
        last_pass_bounded: Whether the most recent pass passed `size <= _LARGEST` assumptions.
        won_on_bounded_pass: Whether a bounded pass produced a definite `sat`/`unsat` verdict.
        used_rewritten: Whether `_smt._Question` evaluated its `_in_fewer_names` rewrite.
        won_on_rewritten: Whether a definite verdict came from the rewritten query.
        rewritten_buckets: Fragment buckets observed on rewritten versions of this query.
    """

    num_passes: int = 0
    z3_check_ms: float = 0.0
    hit_largest_unsat_core: bool = False
    last_pass_bounded: bool = False
    won_on_bounded_pass: bool = False
    used_rewritten: bool = False
    won_on_rewritten: bool = False
    rewritten_buckets: set[Fragment] = field(default_factory=set)


class _CensusRecorder:
    """Thread-safe, per-process JSONL recorder for logical `shaperules._smt` queries.

    Attributes:
        out_path: Path to the JSONL log file written by this process.
        source: `CaptureSource` label attached to every emitted record.
    """

    def __init__(self, out_path: Path, *, source: CaptureSource | str = CaptureSource.UNKNOWN) -> None:
        """Open the JSONL output file and prepare thread-local capture state.

        Args:
            out_path: Destination JSONL path (parent directories are created automatically).
            source: Workload source tag attached to every recorded query.
        """
        self.out_path = out_path
        self.source = str(source)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self.out_path.open("a", encoding="utf-8")
        self._seen_digests: set[str] = set()
        self._scenario: str = ""
        self._local = threading.local()
        self._installed = False
        self._originals: dict[str, Any] = {}

    def set_scenario(self, name: str) -> None:
        """Set the active scenario label recorded in each query's `workload` field.

        Args:
            name: Scenario identifier (or empty string to fall back to `PYTEST_CURRENT_TEST`).
        """
        self._scenario = name

    def _current_workload(self) -> str:
        """Resolve the current workload identifier from the scenario label or pytest env var.

        Returns:
            Active scenario name, current pytest node ID, or `self.source` fallback.
        """
        if self._scenario:
            return self._scenario
        pytest_test = os.environ.get("PYTEST_CURRENT_TEST", "")
        if pytest_test:
            return pytest_test.split(" ", 1)[0]
        return self.source

    def _detect_provenance(self) -> tuple[str, str]:
        """Walk the Python call stack to identify `(entry_point, caller_module)`.

        Returns:
            A pair `(entry_point, caller_module)` naming the `_smt`/`_points` entry
            function and the highest-level `shaperules` caller module (or `"direct_smt"`).
        """
        frame = inspect.currentframe()
        entry_point = str(Verdict.UNKNOWN)
        caller_module = _DIRECT_SMT_CALLER
        try:
            cur = frame.f_back if frame is not None else None
            while cur is not None:
                mod = str(cur.f_globals.get("__name__", ""))
                fn = cur.f_code.co_name
                if mod in ("shaperules._smt", "shaperules._points"):
                    if not fn.startswith(("wrapped_", "_check", "_decide", "_answers", "_solver", "_decide_cached")):
                        if fn in _SMT_ENTRY_POINTS:
                            if entry_point == Verdict.UNKNOWN:
                                entry_point = fn
                            elif entry_point == "_solve_unique_impl" and fn in ("unique_from_stated", "solve_unique"):
                                entry_point = fn
                elif mod.startswith("shaperules."):
                    short = mod.removeprefix("shaperules.")
                    if caller_module == _DIRECT_SMT_CALLER or short in _ORCHESTRATION_MODULES:
                        caller_module = short
                cur = cur.f_back
        finally:
            del frame
        return entry_point, caller_module

    def _write_record(
        self,
        *,
        assertions: Sequence[Any],
        ctx: Any,
        z3: Any,
        verdict: Verdict | str,
        rlimit: int,
        duration_ms: float,
        stats: _QueryStats,
        entry_point: str,
        caller_module: str,
        was_rewritten_only: bool = False,
    ) -> None:
        """Classify a completed Z3 query and append its JSONL telemetry record.

        Args:
            assertions: Z3 boolean assertions submitted to the solver.
            ctx: Z3 `Context` owning `assertions`.
            z3: Loaded `z3` module.
            verdict: Final solver outcome (`Verdict.SAT`, `UNSAT`, or `UNKNOWN`).
            rlimit: Resource limit supplied to `_smt` (0 for standalone direct calls).
            duration_ms: Total wall-clock duration of the logical query in milliseconds.
            stats: Per-pass telemetry accumulated during `_smt._check` calls.
            entry_point: Name of the `_smt`/`_points` entry function.
            caller_module: High-level `shaperules` caller module name.
            was_rewritten_only: Whether `assertions` already came from `_in_fewer_names`.
        """
        verdict_str = str(verdict)
        try:
            cls = classify_assertions(assertions, z3=z3)
            logic = smt_logic_for_assertions(assertions, z3=z3)
            smt_status = (
                SmtStatus.SAT
                if verdict_str == Verdict.SAT
                else SmtStatus.UNSAT
                if verdict_str == Verdict.UNSAT
                else SmtStatus.UNKNOWN
            )
            smt2_text, digest = assertions_to_smt2(
                assertions,
                ctx=ctx,
                logic=logic,
                status=smt_status,
                z3=z3,
            )
        except Exception as exc:  # pragma: no cover - defensive telemetry guard
            error_rec = {
                "error": repr(exc),
                "source": self.source,
                "workload": self._current_workload(),
                "entry_point": entry_point,
                "caller_module": caller_module,
                "verdict": verdict_str,
            }
            with self._lock:
                self._fh.write(json.dumps(error_rec) + "\n")
            return

        with self._lock:
            is_new = digest not in self._seen_digests
            self._seen_digests.add(digest)
            entry_rec: dict[str, Any] = {
                "digest": digest,
                "source": self.source,
                "workload": self._current_workload(),
                "entry_point": entry_point,
                "caller_module": caller_module,
                "rlimit": rlimit,
                "verdict": verdict_str,
                "duration_ms": round(duration_ms, 4),
                "z3_check_ms": round(stats.z3_check_ms, 4),
                "num_passes": stats.num_passes,
                "used_rewritten": stats.used_rewritten or was_rewritten_only,
                "won_on_rewritten": stats.won_on_rewritten or (was_rewritten_only and verdict_str != Verdict.UNKNOWN),
                "won_on_bounded_pass": stats.won_on_bounded_pass,
                "hit_largest_unsat_core": stats.hit_largest_unsat_core,
                "rewritten_buckets": sorted(str(b) for b in stats.rewritten_buckets),
            }
            if is_new:
                entry_rec["classification"] = cls.to_dict()
                entry_rec["smt2_body"] = smt2_text
            self._fh.write(json.dumps(entry_rec) + "\n")

    def install(self) -> None:
        """Monkey-patch `shaperules._smt` entry hooks in memory without modifying source files."""
        if self._installed:
            return
        from shaperules import _smt

        recorder = self
        orig_check = _smt._check
        orig_decide = _smt._decide
        orig_q_decide = _smt._Question.decide
        orig_pc_check = _smt._PassCache.check

        self._originals = {
            "_check": orig_check,
            "_decide": orig_decide,
            "Question.decide": orig_q_decide,
            "PassCache.check": orig_pc_check,
        }

        def wrapped_check(solver: Any, z3: Any, assumed: Sequence[Any] = ()) -> Any:
            """Intercept `_smt._check` to capture pass timing, `unsat_core` hits, and direct calls.

            Args:
                solver: Z3 solver instance.
                z3: Loaded `z3` module.
                assumed: Optional temporary assumption literals (e.g. `size <= _LARGEST`).

            Returns:
                Tri-state verdict string (`"sat"`, `"unsat"`, or `"unknown"`).
            """
            depth = getattr(recorder._local, "depth", 0)
            stats: _QueryStats | None = getattr(recorder._local, "stats", None)
            t0 = time.perf_counter()
            raw_verdict = solver.check(*assumed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hit_core = False
            if raw_verdict == z3.sat:
                verdict = Verdict.SAT
            elif raw_verdict == z3.unsat:
                if not assumed or not solver.unsat_core():
                    verdict = Verdict.UNSAT
                else:
                    verdict = Verdict.UNKNOWN
                    hit_core = True
            else:
                verdict = Verdict.UNKNOWN

            if depth > 0 and stats is not None:
                stats.num_passes += 1
                stats.z3_check_ms += elapsed_ms
                stats.last_pass_bounded = bool(assumed)
                if hit_core:
                    stats.hit_largest_unsat_core = True
                if verdict != Verdict.UNKNOWN and assumed:
                    stats.won_on_bounded_pass = True
            elif depth == 0:
                # Standalone solver call (`layout_overlap_smt`, `layout_in_place_smt`, witness checks).
                entry_point, caller_module = recorder._detect_provenance()
                s_stats = _QueryStats(
                    num_passes=1,
                    z3_check_ms=elapsed_ms,
                    hit_largest_unsat_core=hit_core,
                    last_pass_bounded=bool(assumed),
                    won_on_bounded_pass=(verdict != Verdict.UNKNOWN and bool(assumed)),
                )
                recorder._write_record(
                    assertions=list(solver.assertions()),
                    ctx=solver.ctx,
                    z3=z3,
                    verdict=verdict,
                    rlimit=0,
                    duration_ms=elapsed_ms,
                    stats=s_stats,
                    entry_point=entry_point,
                    caller_module=caller_module,
                )
            return str(verdict)

        def wrapped_decide(
            env: Any, asserted: Sequence[Any], rlimit: int
        ) -> Iterator[tuple[Any, Any, Any]]:
            """Intercept `_smt._decide` to track rewritten-query usage and bucket transitions.

            Args:
                env: `_smt._Env` instance owning the Z3 variables and domain.
                asserted: Assertions passed to `_smt._decide`.
                rlimit: Z3 resource limit for the pass sequence.

            Yields:
                `(env, verdict, model)` tuples forwarded unchanged from `_smt._decide`.
            """
            stats: _QueryStats | None = getattr(recorder._local, "stats", None)
            if stats is not None and env.put is not None:
                stats.used_rewritten = True
                try:
                    r_cls = classify_assertions([*env.domain(), *asserted], z3=env.z3)
                    stats.rewritten_buckets.add(r_cls.bucket)
                except Exception:
                    pass
            for item in orig_decide(env, asserted, rlimit):
                if stats is not None and env.put is not None and Verdict(item[1]) != Verdict.UNKNOWN:
                    stats.won_on_rewritten = True
                yield item

        def wrapped_q_decide(q_self: Any, ask: Callable[[Any, Any], Sequence[Any]], rlimit: int) -> Any:
            """Intercept `_smt._Question.decide` to log the logical query and aggregate pass stats.

            Args:
                q_self: `_smt._Question` instance.
                ask: Callback producing query-specific Z3 assertions for `(env, built)`.
                rlimit: Z3 resource limit.

            Returns:
                Tri-state verdict returned by the original `_Question.decide`.
            """
            prev_depth = getattr(recorder._local, "depth", 0)
            prev_stats = getattr(recorder._local, "stats", None)
            stats = _QueryStats()
            recorder._local.depth = prev_depth + 1
            recorder._local.stats = stats
            entry_point, caller_module = recorder._detect_provenance()
            w_env, w_facts, w_built = q_self._written
            written_assertions = [*w_env.domain(), *w_facts, *ask(w_env, w_built)]
            t0 = time.perf_counter()
            try:
                verdict = orig_q_decide(q_self, ask, rlimit)
            finally:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                recorder._local.depth = prev_depth
                recorder._local.stats = prev_stats
            recorder._write_record(
                assertions=written_assertions,
                ctx=w_env.ctx,
                z3=w_env.z3,
                verdict=str(verdict),
                rlimit=rlimit,
                duration_ms=duration_ms,
                stats=stats,
                entry_point=entry_point,
                caller_module=caller_module,
            )
            return verdict

        def wrapped_pc_check(pc_self: Any, extra: Sequence[Any], rlimit: int) -> Any:
            """Intercept `_smt._PassCache.check` for `solve_unique` and `find_minimal_model`.

            Args:
                pc_self: `_smt._PassCache` instance.
                extra: Additional assertions pushed for this incremental check.
                rlimit: Z3 resource limit.

            Returns:
                `(verdict, model)` pair returned by the original `_PassCache.check`.
            """
            prev_depth = getattr(recorder._local, "depth", 0)
            prev_stats = getattr(recorder._local, "stats", None)
            stats = _QueryStats()
            recorder._local.depth = prev_depth + 1
            recorder._local.stats = stats
            entry_point, caller_module = recorder._detect_provenance()
            if extra and entry_point == "find_minimal_model":
                entry_point = "find_minimal_model_step"
            elif extra and entry_point in ("solve_unique", "unique_from_stated", "_solve_unique_impl"):
                entry_point = f"{entry_point}_pin"
            env = pc_self.env
            assertions = [*env.domain(), *pc_self.base, *extra]
            t0 = time.perf_counter()
            try:
                verdict, model = orig_pc_check(pc_self, extra, rlimit)
            finally:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                recorder._local.depth = prev_depth
                recorder._local.stats = prev_stats
            recorder._write_record(
                assertions=assertions,
                ctx=env.ctx,
                z3=env.z3,
                verdict=str(verdict),
                rlimit=rlimit,
                duration_ms=duration_ms,
                stats=stats,
                entry_point=entry_point,
                caller_module=caller_module,
                was_rewritten_only=(env.put is not None),
            )
            return verdict, model

        smt_mod: Any = _smt
        smt_mod._check = wrapped_check
        smt_mod._decide = wrapped_decide
        smt_mod._Question.decide = wrapped_q_decide
        smt_mod._PassCache.check = wrapped_pc_check
        self._installed = True

    def uninstall(self) -> None:
        """Restore the original `shaperules._smt` functions and methods."""
        if not self._installed:
            return
        from shaperules import _smt

        smt_mod: Any = _smt
        smt_mod._check = self._originals["_check"]
        smt_mod._decide = self._originals["_decide"]
        smt_mod._Question.decide = self._originals["Question.decide"]
        smt_mod._PassCache.check = self._originals["PassCache.check"]
        self._installed = False

    def close(self) -> None:
        """Uninstall hooks and flush/close the underlying JSONL file handle."""
        self.uninstall()
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()
                self._fh.close()


@contextlib.contextmanager
def capture_queries(
    out_path: Path, *, source: CaptureSource | str = CaptureSource.CUSTOM
) -> Iterator[_CensusRecorder]:
    """Context manager installing the non-invasive `_smt` census hook.

    Args:
        out_path: Destination JSONL file path for captured query records.
        source: `CaptureSource` label written into every captured record.

    Yields:
        Active `_CensusRecorder` instance (call `.set_scenario(...)` to tag workloads).
    """
    rec = _CensusRecorder(out_path, source=source)
    rec.install()
    try:
        yield rec
    finally:
        rec.close()


# Pytest plugin integration (activated via `-p experimental.tensor_nia.smt_census`).
_PYTEST_RECORDER: _CensusRecorder | None = None


def pytest_configure(config: Any) -> None:  # noqa: ARG001
    """Pytest hook installing a per-PID `_CensusRecorder` when `SHAPERULES_SMT_CENSUS_OUT` is set.

    Args:
        config: Pytest `Config` object passed by the plugin manager.
    """
    global _PYTEST_RECORDER
    out_dir = os.environ.get(_CENSUS_ENV_VAR)
    if not out_dir:
        return
    source = os.environ.get(_CENSUS_SOURCE_ENV_VAR, str(CaptureSource.PYTEST))
    out_path = Path(out_dir) / f"pid_{os.getpid()}.jsonl"
    rec = _CensusRecorder(out_path, source=source)
    rec.install()
    _PYTEST_RECORDER = rec
    atexit.register(rec.close)


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:  # noqa: ARG001
    """Pytest hook flushing and closing the active per-PID `_CensusRecorder` on exit.

    Args:
        session: Pytest `Session` object.
        exitstatus: Process exit code produced by pytest.
    """
    global _PYTEST_RECORDER
    if _PYTEST_RECORDER is not None:
        _PYTEST_RECORDER.close()
        _PYTEST_RECORDER = None


def _clear_smt_caches() -> None:
    """Clear all `@lru_cache` tables inside `shaperules._smt` and `shaperules._points`."""
    from shaperules import _points, _smt

    for obj in (*vars(_smt).values(), *vars(_points).values()):
        cache_clear = getattr(obj, "cache_clear", None)
        if callable(cache_clear):
            cache_clear()


# ---------------------------------------------------------------------------
# Targeted Stress / Adversarial Workload Suite
# ---------------------------------------------------------------------------


def _run_scenario(rec: _CensusRecorder, name: str, fn: Callable[[], object]) -> dict[str, Any]:
    """Execute one stress scenario with cleared SMT caches and record its wall time.

    Args:
        rec: Active `_CensusRecorder` receiving emitted Z3 queries.
        name: Short scenario name prefixed with `"stress::"` in captured logs.
        fn: Zero-argument callable executing the `shaperules` workload.

    Returns:
        Summary dictionary containing `scenario`, `elapsed_ms`, and `summary`.
    """
    _clear_smt_caches()
    rec.set_scenario(f"{CaptureSource.STRESS}::{name}")
    t0 = time.perf_counter()
    outcome_summary = "ok"
    try:
        res = fn()
        outcome_summary = type(res).__name__
        if hasattr(res, "complete"):
            outcome_summary += f"(complete={res.complete})"
    except Exception as exc:
        outcome_summary = f"exc:{type(exc).__name__}"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"scenario": name, "elapsed_ms": round(elapsed_ms, 2), "summary": outcome_summary}


def run_stress_suite(out_path: Path) -> list[dict[str, Any]]:
    """Run the 67-scenario deterministic stress suite of nonlinear `shaperules` workloads.

    Exercises multi-step `Chain` + `requires(..., no_copy=True)` pipelines, symbolic-stride
    `layout` checks (`reshape`, `overlap`, `in_place`), `synthesize_adapter`, `repair_graph`,
    `diverge`/`diverge_chain`, `match_shapes`, `Facts`, `dims`, and `cases`.

    Args:
        out_path: Destination JSONL path for captured Z3 queries.

    Returns:
        List of per-scenario result dictionaries (`scenario`, `elapsed_ms`, `summary`).
    """
    import shaperules as sr
    from shaperules import Facts, Layout, cases, dims, layout
    from shaperules.chains import Chain, Ref, Step
    from shaperules.diverge import diverge, diverge_chain

    scenarios: list[tuple[str, Callable[[], object]]] = []

    # --- Group A: Multi-step Chains & `requires(..., no_copy=True)` ---
    scenarios.extend([
        (
            "chain_mha_nocopy_no_facts",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("B", "T", "D")},
                    steps=(
                        Step("reshape", Ref("x"), ("B", "T", "H", "K")),
                        Step("transpose", Ref(0), (0, 2, 1, 3)),
                        Step("transpose", Ref(1), (0, 2, 1, 3)),
                        Step("reshape", Ref(2), ("B", "T", "D")),
                    ),
                ),
                no_copy=True,
            ),
        ),
        (
            "chain_mha_nocopy_with_eq_fact",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("B", "T", "D")},
                    steps=(
                        Step("reshape", Ref("x"), ("B", "T", "H", "K")),
                        Step("transpose", Ref(0), (0, 2, 1, 3)),
                        Step("reshape", Ref(1), ("B*H", "T", "K")),
                    ),
                ),
                facts=Facts().equal("D", "H*K").at_least("B", 1).at_least("H", 1),
                no_copy=True,
            ),
        ),
        (
            "chain_gqa_split_merge_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"q": ("B", "T", "D"), "k": ("B", "T", "KV", "K")},
                    steps=(
                        Step("reshape", Ref("q"), ("B", "T", "KV", "G", "K")),
                        Step("transpose", Ref(0), (0, 2, 3, 1, 4)),
                        Step("expand_dims", Ref("k"), 3),
                        Step("transpose", Ref(2), (0, 2, 3, 1, 4)),
                        Step("broadcast", Ref(1), Ref(3)),
                        Step("reshape", Ref(4), ("B", "H", "T", "K")),
                    ),
                ),
                facts=Facts().equal("D", "H*K").equal("H", "KV*G"),
                no_copy=True,
            ),
        ),
        (
            "chain_vit_patchify_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"img": ("B", "C", "H", "W")},
                    steps=(
                        Step("reshape", Ref("img"), ("B", "C", "H//4", 4, "W//4", 4)),
                        Step("transpose", Ref(0), (0, 2, 4, 1, 3, 5)),
                        Step("reshape", Ref(1), ("B", "(H//4)*(W//4)", "C*16")),
                    ),
                ),
                facts=Facts().multiple_of("H", 4).multiple_of("W", 4),
                no_copy=True,
            ),
        ),
        (
            "chain_vit_symbolic_patch_size",
            lambda: sr.requires(
                Chain(
                    inputs={"img": ("B", "C", "H", "W")},
                    steps=(
                        Step("reshape", Ref("img"), ("B", "C", "Gh", "P", "Gw", "P")),
                        Step("transpose", Ref(0), (0, 2, 4, 1, 3, 5)),
                        Step("reshape", Ref(1), ("B", "Gh*Gw", "C*P*P")),
                    ),
                ),
                facts=Facts().equal("H", "Gh*P").equal("W", "Gw*P"),
                no_copy=True,
            ),
        ),
        (
            "chain_conv_pool_flatten_linear",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("B", "C", "H", "W"), "w": ("F", "O")},
                    steps=(
                        Step("index", Ref("x"), (slice(None), slice(None), slice(1, -1, 2), slice(1, -1, 2))),
                        Step("reshape", Ref(0), ("B", -1)),
                        Step("matmul", Ref(1), Ref("w")),
                    ),
                ),
                facts=Facts().at_least("B", 1).at_least("H", 4).at_least("W", 4),
                no_copy=True,
            ),
        ),
        (
            "chain_interleaved_4d_transpose_reshape_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("a", "b", "c", "d")},
                    steps=(
                        Step("transpose", Ref("x"), (0, 2, 1, 3)),
                        Step("reshape", Ref(0), ("a*c", "b*d")),
                    ),
                ),
                no_copy=True,
            ),
        ),
        (
            "chain_interleaved_5d_transpose_reshape_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("a", "b", "c", "d", "e")},
                    steps=(
                        Step("transpose", Ref("x"), (0, 2, 4, 1, 3)),
                        Step("reshape", Ref(0), (-1, 2)),
                    ),
                ),
                no_copy=True,
            ),
        ),
        (
            "chain_double_reshape_product_tree_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("a", "b", "c")},
                    steps=(
                        Step("transpose", Ref("x"), (2, 0, 1)),
                        Step("reshape", Ref(0), ("d", "e")),
                        Step("reshape", Ref(1), ("f", "g")),
                    ),
                ),
                facts=Facts()
                .equal("P", "a*b*c")
                .equal("P", "d*e")
                .equal("P", "f*g")
                .at_least("a", 1)
                .at_least("b", 1)
                .at_least("c", 1),
                no_copy=True,
            ),
        ),
        (
            "chain_nchw_nhwc_double_reshape_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("b", "c", "h", "w")},
                    steps=(
                        Step("transpose", Ref("x"), (0, 2, 3, 1)),
                        Step("reshape", Ref(0), ("b", "h*w", "c")),
                        Step("reshape", Ref(1), ("b*h", "w*c")),
                    ),
                ),
                no_copy=True,
            ),
        ),
        (
            "chain_slice_concat_reshape_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("b", "n", "d"), "y": ("b", "m", "d")},
                    steps=(
                        Step("index", Ref("x"), (slice(None), slice(1, None), slice(None))),
                        Step("concatenate", [Ref(0), Ref("y")], axis=1),
                        Step("reshape", Ref(1), ("b", -1, 4)),
                    ),
                ),
                facts=Facts().multiple_of("d", 4).at_least("n", 2),
                no_copy=True,
            ),
        ),
        (
            "chain_pad_slice_reshape_matmul",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("b", "h", "w"), "u": ("k", "o")},
                    steps=(
                        Step("pad", Ref("x"), ((0, 0), (1, 1), (2, 2))),
                        Step("index", Ref(0), (slice(None), slice(None, None, 2), slice(None, None, 2))),
                        Step("reshape", Ref(1), ("b", -1)),
                        Step("matmul", Ref(2), Ref("u")),
                    ),
                ),
                facts=Facts().at_least("b", 1),
            ),
        ),
        (
            "chain_tile_repeat_reshape",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("b", "n")},
                    steps=(
                        Step("tile", Ref("x"), (2, "r")),
                        Step("repeat", Ref(0), 3, axis=1),
                        Step("reshape", Ref(1), ("b", -1, 6)),
                    ),
                ),
                facts=Facts().at_least("b", 1).at_least("r", 1),
            ),
        ),
        (
            "chain_transpose_reshape_bipartite_4x4",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("a", "b", "c", "d")},
                    steps=(
                        Step("transpose", Ref("x"), (1, 0, 3, 2)),
                        Step("reshape", Ref(0), ("p", "q", "r")),
                    ),
                ),
                no_copy=True,
            ),
        ),
        (
            "chain_strided_slice_reshape_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("b", "h", "w", "c")},
                    steps=(
                        Step("index", Ref("x"), (slice(None), slice(None, None, 2), slice(None), slice(None))),
                        Step("reshape", Ref(0), ("b", -1, "c")),
                    ),
                ),
                facts=Facts().at_least("b", 1).at_least("c", 1),
                no_copy=True,
            ),
        ),
        (
            "chain_squeeze_transpose_reshape_nocopy",
            lambda: sr.requires(
                Chain(
                    inputs={"x": ("a", "b", "c", "d")},
                    steps=(
                        Step("squeeze", Ref("x")),
                        Step("transpose", Ref(0)),
                        Step("reshape", Ref(1), ("p", "q")),
                    ),
                ),
                no_copy=True,
            ),
        ),
    ])

    def _expand_if_unknown(outcome: Any) -> Any:
        """Materialize and expand `outcome.cases` when `outcome` is an `Unknown` with cases.

        Args:
            outcome: Outcome returned by a `shaperules.layout` rule.

        Returns:
            Expanded case tuple if `outcome` is `Unknown` with non-None `cases`, else `outcome`.
        """
        if isinstance(outcome, sr.Unknown) and outcome.cases is not None:
            return outcome.cases.expanded()
        return outcome

    # --- Group B: Layout `reshape`, `c_contiguous`, `overlap`, `in_place` ---
    scenarios.extend([
        (
            "layout_reshape_cases_3d_transposed",
            lambda: _expand_if_unknown(
                layout.reshape(
                    layout.transpose(layout.c_order(("a", "b", "c")), (2, 0, 1)).unwrap(),
                    ("d", "e"),
                )
            ),
        ),
        (
            "layout_reshape_cases_4d_transposed_with_facts",
            lambda: layout.reshape(
                layout.transpose(layout.c_order(("a", "b", "c", "d")), (0, 2, 1, 3)).unwrap(),
                ("p", "q", "r"),
                facts=Facts().at_least("a", 2).at_least("d", 2),
            ),
        ),
        (
            "layout_reshape_cases_5d_f_order",
            lambda: layout.reshape(
                layout.f_order(("a", "b", "c", "d")),
                ("p", "q"),
            ),
        ),
        (
            "layout_reshape_cases_strided_sliced",
            lambda: layout.reshape(
                Layout(("a", "b", "c"), ("2*b*c", "c", 1), 0),
                ("p", "q"),
                facts=Facts().at_least("a", 1).at_least("b", 1).at_least("c", 1),
            ),
        ),
        (
            "layout_overlap_symbolic_2d_transposed_slices",
            lambda: layout.overlap(
                Layout(("n", "m"), ("2*m", 3), 0),
                Layout(("n", "m"), ("2*m", 3), 1),
                facts=Facts().at_least("n", 1).at_least("m", 1),
            ),
        ),
        (
            "layout_overlap_symbolic_2d_coprime_strides",
            lambda: layout.overlap(
                Layout(("n", "m"), ("m+1", 2), 0),
                Layout(("n", "m"), ("m+1", 3), 1),
                facts=Facts().at_least("n", 2).at_least("m", 4),
            ),
        ),
        (
            "layout_overlap_symbolic_3d_stencils",
            lambda: layout.overlap(
                Layout(("a", "b", "c"), ("b*c", "c", 1), 0),
                Layout(("a", "b", "c"), ("b*c", "c", 1), "a*b*c"),
                facts=Facts().at_least("a", 1).at_least("b", 1).at_least("c", 1),
            ),
        ),
        (
            "layout_overlap_symbolic_3d_shifted_windows",
            lambda: layout.overlap(
                Layout(("a", "b", "c"), ("2*b*c", "2*c", 2), 0),
                Layout(("a", "b", "c"), ("2*b*c", "2*c", 2), "c + 1"),
                facts=Facts().at_least("a", 2).at_least("b", 2).at_least("c", 2),
            ),
        ),
        (
            "layout_overlap_symbolic_3d_mixed_signs",
            lambda: layout.overlap(
                Layout(("a", "b", "c"), ("-b*c", "c", 1), "a*b*c"),
                Layout(("a", "b", "c"), ("b*c", "-c", 1), "c"),
                facts=Facts().at_least("a", 2).at_least("b", 2).at_least("c", 2),
            ),
        ),
        (
            "layout_overlap_symbolic_diagonal_as_strided",
            lambda: layout.overlap(
                Layout(("n",), ("n+1",), 0),
                Layout(("n",), ("n+1",), 1),
                facts=Facts().at_least("n", 2),
            ),
        ),
        (
            "layout_overlap_symbolic_window_2d",
            lambda: layout.overlap(
                Layout(("h", "w"), ("s", 1), 0),
                Layout(("h", "w"), ("s", 1), "h*s"),
                facts=Facts().at_most("w", "s").at_least("h", 1).at_least("w", 1),
            ),
        ),
        (
            "layout_overlap_symbolic_window_2d_tight_gap",
            lambda: layout.overlap(
                Layout(("h", "w"), ("s", 1), 0),
                Layout(("h", "w"), ("s", 1), "w"),
                facts=Facts().equal("s", "2*w + g").at_least("h", 1).at_least("w", 1),
            ),
        ),
        (
            "layout_overlap_symbolic_4d_blocks",
            lambda: layout.overlap(
                Layout(("a", "b", "c", "d"), ("2*b*c*d", "c*d", "d", 1), 0),
                Layout(("a", "b", "c", "d"), ("2*b*c*d", "c*d", "d", 1), "b*c*d"),
                facts=Facts().at_least("a", 1).at_least("b", 1).at_least("c", 1).at_least("d", 1),
            ),
        ),
        (
            "layout_in_place_symbolic_transpose_self",
            lambda: layout.in_place(
                Layout(("n", "n"), ("n", 1), 0),
                Layout(("n", "n"), (1, "n"), 0),
                facts=Facts().at_least("n", 2),
            ),
        ),
        (
            "layout_in_place_symbolic_2d_shift_forward",
            lambda: layout.in_place(
                Layout(("n", "m"), ("m", 1), 0),
                Layout(("n", "m"), ("m", 1), "m + 1"),
                facts=Facts().at_least("n", 2).at_least("m", 2),
            ),
        ),
        (
            "layout_in_place_symbolic_2d_shift_backward",
            lambda: layout.in_place(
                Layout(("n", "m"), ("m", 1), "m + 1"),
                Layout(("n", "m"), ("m", 1), 0),
                facts=Facts().at_least("n", 2).at_least("m", 2),
            ),
        ),
        (
            "layout_in_place_symbolic_3d_reverse_inner",
            lambda: layout.in_place(
                Layout(("a", "b", "c"), ("b*c", "c", 1), 0),
                Layout(("a", "b", "c"), ("b*c", "c", -1), "c - 1"),
                facts=Facts().at_least("a", 1).at_least("b", 1).at_least("c", 2),
            ),
        ),
        (
            "layout_in_place_symbolic_2d_noninjective_stride",
            lambda: layout.in_place(
                Layout(("n", "m"), ("s", 1), 0),
                Layout(("n", "m"), ("s", 1), "n*s"),
                facts=Facts().at_least("n", 2).at_least("m", 2).at_least("s", 1),
            ),
        ),
        (
            "layout_in_place_symbolic_2d_strided_step2",
            lambda: layout.in_place(
                Layout(("n", "m"), ("2*m", 2), 0),
                Layout(("n", "m"), ("2*m", 2), 1),
                facts=Facts().at_least("n", 2).at_least("m", 2),
            ),
        ),
    ])

    # --- Group C: `synthesize_adapter` and `repair_graph` ---
    scenarios.extend([
        (
            "adapter_mha_merge_heads",
            lambda: sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D")),
        ),
        (
            "adapter_mha_split_heads_with_fact",
            lambda: sr.synthesize_adapter(
                ("B", "T", "E"),
                expect=("B", "H", "T", "D"),
                facts=Facts().equal("E", "H*D"),
            ),
        ),
        (
            "adapter_4d_interleaved_zerocopy",
            lambda: sr.synthesize_adapter(("a", "b", "c", "d"), expect=("a*c", "b*d"), zero_copy=True),
        ),
        (
            "adapter_nchw_to_nhwc_flat",
            lambda: sr.synthesize_adapter(("B", "C", "H", "W"), expect=("B", "H*W", "C")),
        ),
        (
            "adapter_non_c_order_4d",
            lambda: sr.synthesize_adapter(
                ("B", "H", "W", "C"),
                expect=("B", "C", "H*W"),
                layout=Layout(("B", "H", "W", "C"), ("C*H*W", "W", 1, "H*W")),
            ),
        ),
        (
            "adapter_bounded_product_fact",
            lambda: sr.synthesize_adapter(
                ("H", "T", "D"),
                expect=("T", "H*D"),
                facts=Facts().equal("P", "H*T").at_most("P", 6),
            ),
        ),
        (
            "repair_graph_mha_wrong_matmul",
            lambda: sr.repair_graph(
                Chain(
                    inputs={"q": ("B", "T", "D"), "k": ("B", "T", "D")},
                    steps=(
                        Step("reshape", Ref("q"), ("B", "T", "H", "K")),
                        Step("reshape", Ref("k"), ("B", "T", "H", "K")),
                        Step("matmul", Ref(0), Ref(1)),
                    ),
                ),
                facts=Facts().equal("D", "H*K").at_least("B", 1).at_least("T", 1),
                allow_guarded=True,
            ),
        ),
        (
            "repair_graph_conv_flat_linear_nocopy",
            lambda: sr.repair_graph(
                Chain(
                    inputs={"x": ("B", "C", "H", "W"), "w": ("C*H*W", "O")},
                    steps=(
                        Step("transpose", Ref("x"), (0, 2, 3, 1)),
                        Step("reshape", Ref(0), ("B", "C*H*W")),
                        Step("matmul", Ref(1), Ref("w")),
                    ),
                ),
                facts=Facts().at_least("B", 1).at_least("C", 1).at_least("H", 1).at_least("W", 1),
                allow_guarded=True,
            ),
        ),
    ])

    # --- Group D: `diverge` / `diverge_chain` (`find_minimal_model`) ---
    scenarios.extend([
        (
            "diverge_reshape_product_torch",
            lambda: diverge("numpy", "torch", "reshape", ("a", "b"), ("c", -1)),
        ),
        (
            "diverge_repeat_product_jax",
            lambda: diverge("numpy", "jax", "repeat", ("a*b", "c"), "k", axis=0),
        ),
        (
            "diverge_tile_product_torch",
            lambda: diverge("numpy", "torch", "tile", ("a", "b"), ("c", "d")),
        ),
        (
            "diverge_broadcast_products_mlx",
            lambda: diverge("numpy", "mlx", "broadcast", ("a*b", "c"), ("d*e", 1)),
        ),
        (
            "diverge_chain_reshape_reduce",
            lambda: diverge_chain(
                "numpy",
                "torch",
                Chain(
                    inputs={"x": ("a", "b", "c")},
                    steps=(
                        Step("reshape", Ref("x"), ("a*b", "c")),
                        Step("reduce_shape", "max", Ref(0), axis=0),
                    ),
                ),
            ),
        ),
    ])

    # --- Group E: `Facts`, `dims`, `cases`, `matching` Nonlinear Algebraic Edge Cases ---
    scenarios.extend([
        (
            "facts_mdo_bipartite_unsat",
            lambda: cases.all_of(
                cases.compare("a*b", "==", "c*d"),
                cases.compare("a", "<=", "c - 1"),
                cases.compare("c", "<=", "b - 1"),
                cases.compare("d", "<=", "a - 1"),
            ).under(Facts().at_least("a", 1).at_least("b", 1).at_least("c", 1).at_least("d", 1)),
        ),
        (
            "facts_mdo_sqrt2_unsat",
            lambda: cases.all_of(
                cases.compare("x*x", "==", "2*y*y"),
                cases.compare("y", ">=", 1),
            ).under(),
        ),
        (
            "facts_mdo_cube2_unsat",
            lambda: cases.all_of(
                cases.compare("x*x*x", "==", "2*y*y*y"),
                cases.compare("y", ">=", 1),
            ).under(),
        ),
        (
            "facts_mdo_3way_product_chain_unsat",
            lambda: cases.all_of(
                cases.compare("a*b*c", "==", "d*e*f"),
                cases.compare("a", "<=", "d - 1"),
                cases.compare("b", "<=", "e - 1"),
                cases.compare("c", "<=", "f"),
            ).under(
                Facts()
                .at_least("a", 1)
                .at_least("b", 1)
                .at_least("c", 1)
                .at_least("d", 1)
                .at_least("e", 1)
                .at_least("f", 1)
            ),
        ),
        (
            "facts_mdo_divisibility_product_unsat",
            lambda: cases.all_of(
                cases.compare("a*b", "==", "c*d"),
                cases.divides("a", 4),
                cases.divides("b", 4),
                ~cases.divides("c", 4),
                ~cases.divides("d", 8),
                cases.compare("c", ">=", 1),
                cases.compare("d", ">=", 1),
            ).under(),
        ),
        (
            "facts_mdo_prime_parity_3var",
            lambda: cases.all_of(
                cases.compare("a*b", "==", "2*c*c"),
                cases.compare("a", "==", "b"),
                cases.compare("c", ">=", 1),
            ).under(),
        ),
        (
            "facts_mdo_4var_order_transitivity",
            lambda: cases.all_of(
                cases.compare("a*b", "==", "c*d"),
                cases.compare("c*e", "==", "a*f"),
                cases.compare("b*f", ">=", "d*e + 1"),
            ).under(
                Facts()
                .at_least("a", 1)
                .at_least("b", 1)
                .at_least("c", 1)
                .at_least("d", 1)
                .at_least("e", 1)
                .at_least("f", 1)
            ),
        ),
        (
            "facts_mdo_reshape_5d_split_tree",
            lambda: cases.all_of(
                cases.compare("a*b*c*d", "==", "p*q*r"),
                cases.compare("a", "<=", "p - 1"),
                cases.compare("a*b", ">=", "p + 1"),
                cases.compare("a*b", "<=", "p*q - 1"),
                cases.compare("a*b*c", ">=", "p*q + 1"),
                cases.compare("d", ">=", "r + 1"),
            ).under(
                Facts()
                .at_least("a", 2)
                .at_least("b", 2)
                .at_least("c", 2)
                .at_least("d", 2)
                .at_least("p", 2)
                .at_least("q", 2)
                .at_least("r", 2)
            ),
        ),
        (
            "facts_stratified_floor_into_product",
            lambda: cases.all_of(
                cases.compare("b*h1*w1", "==", "b*l_out"),
                cases.compare("h1", "==", "(h + 1) // 2"),
                cases.compare("w1", "==", "(w + 1) // 2"),
                cases.compare("h", ">=", 4),
                cases.compare("w", ">=", 4),
                cases.compare("b", ">=", 1),
                cases.compare("l_out", "<=", 3),
            ).under(),
        ),
        (
            "facts_nonlinear_in_floor_div",
            lambda: dims.equal(
                "(h * w) // 16",
                "(h // 4) * (w // 4)",
                facts=Facts().multiple_of("h", 4).multiple_of("w", 4),
            ),
        ),
        (
            "facts_nonlinear_in_floor_unproven",
            lambda: dims.never_negative(
                "(a * b) // 4 - (a // 2) * (b // 2)",
            ),
        ),
        (
            "dims_mixed_poly_am_gm",
            lambda: dims.never_negative("a*a + b*b - 2*a*b"),
        ),
        (
            "dims_mixed_poly_cubic_ineq",
            lambda: dims.never_negative("a*a*a + b*b*b - a*a*b - a*b*b"),
        ),
        (
            "dims_mixed_poly_fermat_n3",
            lambda: cases.all_of(
                cases.compare("a*a*a + b*b*b", "==", "c*c*c"),
                cases.compare("a", ">=", 1),
                cases.compare("b", ">=", 1),
            ).under(),
        ),
        (
            "dims_cyclic_julia_robinson_add",
            lambda: cases.all_of(
                cases.compare("p", "==", "a*c"),
                cases.compare("p1", "==", "p + 1"),
                cases.compare("q", "==", "b*c"),
                cases.compare("q1", "==", "q + 1"),
                cases.compare("r", "==", "a*b"),
                cases.compare("r1", "==", "r + 1"),
                cases.compare("s", "==", "c*c"),
                cases.compare("t", "==", "s*r1"),
                cases.compare("t1", "==", "t + 1"),
                cases.compare("p1*q1", "==", "t1"),
                cases.compare("c", ">=", 1),
                cases.compare("a + b", "!=", "c"),
            ).under(),
        ),
        (
            "matching_nonlinear_product_system",
            lambda: sr.match_shapes(
                {"x": ("a*b", "b*c", "a*c")},
                {"x": (6, 15, 10)},
            ),
        ),
        (
            "matching_nonlinear_cubic_system",
            lambda: sr.match_shapes(
                {"x": ("n*n*n + n",)},
                {"x": (1010,)},
            ),
        ),
        (
            "matching_nonlinear_bipartite_underdetermined",
            lambda: sr.match_shapes(
                {"x": ("a*b", "c*d")},
                {"x": (12, 12)},
                facts=Facts().at_least("a", 2).at_least("b", 2).at_least("c", 2).at_least("d", 2),
            ),
        ),
        (
            "facts_product_sum_ineq_bounded",
            lambda: cases.all_of(
                cases.compare("a*b + c*d", "==", 17),
                cases.compare("a", ">=", 2),
                cases.compare("b", ">=", 2),
                cases.compare("c", ">=", 2),
                cases.compare("d", ">=", 2),
                cases.compare("a*c", "==", "b*d"),
            ).under(),
        ),
    ])

    results: list[dict[str, Any]] = []
    with capture_queries(out_path, source=CaptureSource.STRESS) as rec:
        for name, fn in scenarios:
            results.append(_run_scenario(rec, name, fn))
    return results


# ---------------------------------------------------------------------------
# Aggregation, Deduplication, SMT-LIB2 Corpus Export, and Z3 Benchmarking
# ---------------------------------------------------------------------------


def _aggregate_jsonl(paths: Sequence[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Merge per-PID JSONL capture logs into deduplicated query entries keyed by canonical SHA-256.

    Args:
        paths: Sequence of JSONL log paths emitted by `_CensusRecorder`.

    Returns:
        A pair `(entries, meta_counts)` mapping each canonical SMT-LIB2 body digest
        to its merged telemetry record alongside total call and capture-error counts.
    """
    entries: dict[str, dict[str, Any]] = {}
    meta_counts: Counter[str] = Counter()

    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "error" in rec:
                    meta_counts["capture_errors"] += 1
                    continue
                meta_counts["total_calls"] += 1
                digest = rec["digest"]
                entry = entries.get(digest)
                if entry is None:
                    entry = {
                        "digest": digest,
                        "classification": rec.get("classification"),
                        "smt2_body": rec.get("smt2_body"),
                        "total_calls": 0,
                        "calls_by_source": Counter(),
                        "entry_points": Counter(),
                        "caller_modules": Counter(),
                        "workloads": [],
                        "_workload_set": set(),
                        "verdicts": Counter(),
                        "rlimits": Counter(),
                        "durations_ms": [],
                        "z3_check_ms": [],
                        "max_passes": 0,
                        "any_unknown": False,
                        "any_used_rewritten": False,
                        "any_won_on_rewritten": False,
                        "any_won_on_bounded_pass": False,
                        "any_hit_largest_unsat_core": False,
                        "rewritten_buckets": set(),
                    }
                    entries[digest] = entry
                if entry["classification"] is None and "classification" in rec:
                    entry["classification"] = rec["classification"]
                if entry["smt2_body"] is None and "smt2_body" in rec:
                    entry["smt2_body"] = rec["smt2_body"]

                entry["total_calls"] += 1
                entry["calls_by_source"][rec["source"]] += 1
                entry["entry_points"][rec["entry_point"]] += 1
                entry["caller_modules"][rec["caller_module"]] += 1
                w = rec["workload"]
                if w not in entry["_workload_set"] and len(entry["workloads"]) < 8:
                    entry["_workload_set"].add(w)
                    entry["workloads"].append(w)
                v = rec["verdict"]
                entry["verdicts"][v] += 1
                entry["rlimits"][str(rec["rlimit"])] += 1
                entry["durations_ms"].append(float(rec["duration_ms"]))
                entry["z3_check_ms"].append(float(rec["z3_check_ms"]))
                entry["max_passes"] = max(entry["max_passes"], int(rec["num_passes"]))
                if v == Verdict.UNKNOWN:
                    entry["any_unknown"] = True
                if rec.get("used_rewritten"):
                    entry["any_used_rewritten"] = True
                if rec.get("won_on_rewritten"):
                    entry["any_won_on_rewritten"] = True
                if rec.get("won_on_bounded_pass"):
                    entry["any_won_on_bounded_pass"] = True
                if rec.get("hit_largest_unsat_core"):
                    entry["any_hit_largest_unsat_core"] = True
                entry["rewritten_buckets"].update(rec.get("rewritten_buckets", ()))

    # Finalize sets/counters into JSON-serializable fields.
    for entry in entries.values():
        entry.pop("_workload_set", None)
        entry["calls_by_source"] = dict(entry["calls_by_source"])
        entry["entry_points"] = dict(entry["entry_points"])
        entry["caller_modules"] = dict(entry["caller_modules"])
        entry["verdicts"] = dict(entry["verdicts"])
        entry["rlimits"] = dict(entry["rlimits"])
        entry["rewritten_buckets"] = sorted(entry["rewritten_buckets"])
        durs = entry.pop("durations_ms")
        z3_durs = entry.pop("z3_check_ms")
        entry["max_duration_ms"] = round(max(durs), 3) if durs else 0.0
        entry["median_duration_ms"] = round(statistics.median(durs), 3) if durs else 0.0
        entry["total_duration_ms"] = round(sum(durs), 3)
        entry["max_z3_check_ms"] = round(max(z3_durs), 3) if z3_durs else 0.0
        entry["total_z3_check_ms"] = round(sum(z3_durs), 3)
        # Primary verdict: prefer sat/unsat if decided at standard rlimit, else unknown.
        if entry["verdicts"].get(Verdict.SAT, 0) > 0 and entry["verdicts"].get(Verdict.UNSAT, 0) == 0:
            entry["primary_verdict"] = str(Verdict.SAT)
        elif entry["verdicts"].get(Verdict.UNSAT, 0) > 0 and entry["verdicts"].get(Verdict.SAT, 0) == 0:
            entry["primary_verdict"] = str(Verdict.UNSAT)
        elif entry["verdicts"].get(Verdict.UNKNOWN, 0) > 0:
            entry["primary_verdict"] = str(Verdict.UNKNOWN)
        else:
            entry["primary_verdict"] = str(Verdict.MIXED)

    return entries, dict(meta_counts)


def _only_low_rlimit_unknown(entry: Mapping[str, Any]) -> bool:
    """Check whether every call for `entry` used a synthetic tiny `rlimit` (< 1000).

    Args:
        entry: Aggregated query dictionary from `_aggregate_jsonl`.

    Returns:
        `True` if all recorded nonzero `rlimit` values for `entry` are strictly below 1000.
    """
    rlimits = [int(k) for k in entry["rlimits"] if k.isdigit() and int(k) > 0]
    return bool(rlimits) and all(r < 1000 for r in rlimits)


def _is_hard_query(entry: Mapping[str, Any], *, slow_ms: float = 50.0) -> bool:
    """Determine whether an aggregated query belongs in the curated `hard/` subset.

    Args:
        entry: Aggregated query dictionary from `_aggregate_jsonl`.
        slow_ms: Wall-clock threshold (in milliseconds) for marking nonlinear queries as slow.

    Returns:
        `True` if the query hit `_LARGEST`'s `unsat_core()`, returned `unknown` at a
        standard `rlimit`, or is nonlinear and took at least `slow_ms` milliseconds.
    """
    cls = entry["classification"]
    if cls is None:
        return False
    if entry["any_hit_largest_unsat_core"]:
        return True
    if entry["any_unknown"] and not _only_low_rlimit_unknown(entry):
        return True
    return bool(cls["bucket"] != Fragment.QF_LIA and entry["max_duration_ms"] >= slow_ms)


def _export_corpus(
    entries: Mapping[str, dict[str, Any]],
    out_dir: Path,
    *,
    max_per_nl_bucket: int = 120,
    max_lia_sample: int = 40,
    slow_ms: float = 50.0,
) -> list[dict[str, Any]]:
    """Export standalone `.smt2` files organized under `queries/hard/` and per-bucket folders.

    Args:
        entries: Deduplicated query mapping produced by `_aggregate_jsonl`.
        out_dir: Output directory under which `queries/` is populated.
        max_per_nl_bucket: Maximum non-hard queries exported per nonlinear `Fragment`.
        max_lia_sample: Maximum non-hard `QF_LIA` queries exported as a linear baseline sample.
        slow_ms: Latency threshold (ms) used to classify slow nonlinear queries into `hard/`.

    Returns:
        Manifest list containing metadata dictionaries for every exported `.smt2` file.
    """
    queries_dir = out_dir / "queries"
    if queries_dir.exists():
        for p in sorted(queries_dir.rglob("*.smt2")):
            p.unlink()
    queries_dir.mkdir(parents=True, exist_ok=True)

    def hardness_rank(e: dict[str, Any]) -> tuple[int, int, int, float, int, int]:
        """Compute descending sort key prioritizing unknown, largest-core, slow, and complex queries.

        Args:
            e: Aggregated query dictionary.

        Returns:
            Tuple ranking hardness from highest to lowest.
        """
        cls = e["classification"]
        return (
            1 if e["any_unknown"] else 0,
            1 if e["any_hit_largest_unsat_core"] else 0,
            1 if e["max_duration_ms"] >= slow_ms else 0,
            float(e["max_duration_ms"]),
            int(cls["num_nl_atoms"]),
            int(cls["max_degree"]) * 100 + int(cls["num_vars"]),
        )

    def format_smt2(e: dict[str, Any], rel_path: str) -> str:
        """Render one aggregated query entry as a self-contained `.smt2` file with metadata comments.

        Args:
            e: Aggregated query dictionary containing `smt2_body` and `classification`.
            rel_path: Relative path under `out_dir` recorded in the file header comment.

        Returns:
            Formatted SMT-LIB2 document string ready to write to disk.
        """
        cls = e["classification"]
        raw = str(e["smt2_body"])
        body_lines = [
            ln
            for ln in raw.splitlines()
            if not ln.startswith(("; ", "(set-logic", "(set-info :status"))
        ]
        body_text = "\n".join(body_lines).strip()
        logic = smt_logic_for_smt2(body_text)
        status = (
            SmtStatus.SAT
            if e["primary_verdict"] == Verdict.SAT
            else SmtStatus.UNSAT
            if e["primary_verdict"] == Verdict.UNSAT
            else SmtStatus.UNKNOWN
        )
        dims_comment = (
            f"; dims: vars={cls['num_vars']} (dim={cls['num_dim_vars']}, idx={cls['num_idx_vars']}, "
            f"any={cls['num_any_vars']}) atoms={cls['num_atoms']} nl_atoms={cls['num_nl_atoms']} "
            f"max_deg={cls['max_degree']}"
        )
        verdicts_comment = (
            f"; sr_verdicts: {json.dumps(e['verdicts'], sort_keys=True)} "
            f"max_ms={e['max_duration_ms']} hit_largest_core={e['any_hit_largest_unsat_core']}"
        )
        header = [
            f"; file: {rel_path}",
            f"; sha256: {e['digest']}",
            f"; bucket: {cls['bucket']}",
            f"; subtags: {', '.join(cls['subtags']) or 'none'}",
            dims_comment,
            f"; entry_points: {', '.join(sorted(e['entry_points']))}",
            f"; caller_modules: {', '.join(sorted(e['caller_modules']))}",
            f"; workloads: {', '.join(e['workloads'][:3])}",
            verdicts_comment,
            f"(set-logic {logic})",
            f"(set-info :status {status})",
        ]
        return "\n".join(header) + "\n" + body_text + "\n"

    manifest: list[dict[str, Any]] = []
    exported_digests: set[str] = set()

    # 1. Export EVERY hard query (unknown, largest-core rejected, or slow >= slow_ms).
    hard_entries = sorted(
        (e for e in entries.values() if e["classification"] is not None and _is_hard_query(e, slow_ms=slow_ms)),
        key=hardness_rank,
        reverse=True,
    )
    hard_dir = queries_dir / str(SubsetName.HARD)
    hard_dir.mkdir(parents=True, exist_ok=True)
    for idx, e in enumerate(hard_entries, 1):
        bucket_slug = e["classification"]["bucket"].lower()
        fname = f"{idx:03d}_{bucket_slug}_{e['digest'][:10]}.smt2"
        rel = f"queries/{SubsetName.HARD}/{fname}"
        (hard_dir / fname).write_text(format_smt2(e, rel), encoding="utf-8")
        exported_digests.add(e["digest"])
        manifest.append({
            "rel_path": rel,
            "subset": str(SubsetName.HARD),
            "digest": e["digest"],
            "bucket": e["classification"]["bucket"],
            "subtags": e["classification"]["subtags"],
            "sr_verdicts": e["verdicts"],
            "sr_max_ms": e["max_duration_ms"],
            "any_unknown": e["any_unknown"],
            "any_hit_largest_unsat_core": e["any_hit_largest_unsat_core"],
            "entry_points": e["entry_points"],
            "caller_modules": e["caller_modules"],
            "workloads": e["workloads"][:3],
            "num_vars": e["classification"]["num_vars"],
            "num_nl_atoms": e["classification"]["num_nl_atoms"],
            "max_degree": e["classification"]["max_degree"],
            "all_vars_upper_bounded": e["classification"]["all_vars_upper_bounded"],
            "max_inferred_upper_bound": e["classification"]["max_inferred_upper_bound"],
        })

    # 2. Export per-bucket corpus (remaining unique nonlinear queries up to cap, plus LIA sample).
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries.values():
        if e["classification"] is None:
            continue
        by_bucket[e["classification"]["bucket"]].append(e)

    for bucket in ALL_FRAGMENTS:
        cap = max_lia_sample if bucket == Fragment.QF_LIA else max_per_nl_bucket
        b_dir = queries_dir / bucket.lower()
        b_dir.mkdir(parents=True, exist_ok=True)
        candidates = sorted(
            (e for e in by_bucket.get(bucket, ()) if e["digest"] not in exported_digests),
            key=hardness_rank,
            reverse=True,
        )
        for idx, e in enumerate(candidates[:cap], 1):
            fname = f"{idx:03d}_{e['digest'][:10]}.smt2"
            rel = f"queries/{bucket.lower()}/{fname}"
            (b_dir / fname).write_text(format_smt2(e, rel), encoding="utf-8")
            exported_digests.add(e["digest"])
            manifest.append({
                "rel_path": rel,
                "subset": bucket.lower(),
                "digest": e["digest"],
                "bucket": str(bucket),
                "subtags": e["classification"]["subtags"],
                "sr_verdicts": e["verdicts"],
                "sr_max_ms": e["max_duration_ms"],
                "any_unknown": e["any_unknown"],
                "any_hit_largest_unsat_core": e["any_hit_largest_unsat_core"],
                "entry_points": e["entry_points"],
                "caller_modules": e["caller_modules"],
                "workloads": e["workloads"][:3],
                "num_vars": e["classification"]["num_vars"],
                "num_nl_atoms": e["classification"]["num_nl_atoms"],
                "max_degree": e["classification"]["max_degree"],
                "all_vars_upper_bounded": e["classification"]["all_vars_upper_bounded"],
                "max_inferred_upper_bound": e["classification"]["max_inferred_upper_bound"],
            })

    return manifest


def _z3_tactic_worker_loop(conn: Any) -> None:
    """Persistent child-process loop executing one `(smt2, tactic, timeout_ms, rlimit)` per request.

    Args:
        conn: Multiprocessing pipe endpoint receiving task tuples and sending result dicts.
    """
    import z3

    makers: Mapping[TacticName, Callable[[Any, int, int], Any]] = {
        TacticName.SHAPERULES_SIMPLE: lambda ctx, rl, tms: _mk_sr_simple(z3, ctx, rl, tms),
        TacticName.Z3_DEFAULT: lambda ctx, _rl, tms: _mk_default(z3, ctx, tms),
        TacticName.Z3_QFNIA: lambda ctx, _rl, tms: _mk_qfnia(z3, ctx, tms),
        TacticName.Z3_NLA2BV_16: lambda ctx, _rl, tms: _mk_nla2bv(z3, ctx, 16, tms),
    }

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        clean_smt2, tactic_name, timeout_ms, sr_rlimit = msg
        ctx = z3.Context()
        timer = threading.Timer(timeout_ms / 1000.0 + 0.1, ctx.interrupt)
        timer.daemon = True
        timer.start()
        try:
            assertions = z3.parse_smt2_string(clean_smt2, ctx=ctx)
            solver = makers[TacticName(tactic_name)](ctx, sr_rlimit, timeout_ms)
            solver.add(*assertions)
            t0 = time.perf_counter()
            raw = solver.check()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            verdict = (
                Verdict.SAT
                if raw == z3.sat
                else Verdict.UNSAT
                if raw == z3.unsat
                else Verdict.UNKNOWN
            )
            if verdict == Verdict.UNKNOWN and elapsed_ms >= timeout_ms * 0.95:
                verdict = Verdict.TIMEOUT
            conn.send({"verdict": str(verdict), "ms": round(elapsed_ms, 3)})
        except Exception as exc:
            conn.send({"verdict": str(Verdict.ERROR), "ms": 0.0, "error": repr(exc)})
        finally:
            timer.cancel()


class _KillableZ3Runner:
    """Manages one persistent Z3 worker process with hard OS-level SIGKILL on hung `nlsat` calls."""

    def __init__(self, mp_ctx: Any) -> None:
        """Spawn the persistent child worker process.

        Args:
            mp_ctx: Multiprocessing context (for example `multiprocessing.get_context("spawn")`).
        """
        self._mp_ctx = mp_ctx
        self._proc: Any = None
        self._conn: Any = None
        self._start()

    def _start(self) -> None:
        """Create a pipe and start a fresh child process running `_z3_tactic_worker_loop`."""
        parent_conn, child_conn = self._mp_ctx.Pipe()
        proc = self._mp_ctx.Process(target=_z3_tactic_worker_loop, args=(child_conn,), daemon=True)
        proc.start()
        child_conn.close()
        self._proc = proc
        self._conn = parent_conn

    def _restart(self) -> None:
        """Kill any existing child worker and spawn a replacement process."""
        self.close()
        self._start()

    def run(
        self,
        clean_smt2: str,
        tactic_name: TacticName,
        timeout_ms: int,
        sr_rlimit: int,
    ) -> dict[str, Any]:
        """Run one SMT-LIB2 formula under `tactic_name` with a hard wall-clock kill deadline.

        Args:
            clean_smt2: SMT-LIB2 declarations and assertions (without `set-logic`/`check-sat`).
            tactic_name: Target `TacticName` solver configuration.
            timeout_ms: Soft Z3 timeout in milliseconds (hard SIGKILL fires 600 ms later).
            sr_rlimit: Z3 `rlimit` applied when `tactic_name == TacticName.SHAPERULES_SIMPLE`.

        Returns:
            Dictionary with `"verdict"` (`Verdict` value), `"ms"` latency, and optional
            `"killed": True` if the worker had to be SIGKILLed.
        """
        hard_limit_s = timeout_ms / 1000.0 + 0.6
        t0 = time.perf_counter()
        try:
            self._conn.send((clean_smt2, str(tactic_name), timeout_ms, sr_rlimit))
            if self._conn.poll(hard_limit_s):
                res: dict[str, Any] = self._conn.recv()
                return res
        except (EOFError, BrokenPipeError):
            self._restart()
            return {"verdict": str(Verdict.ERROR), "ms": round((time.perf_counter() - t0) * 1000.0, 3)}
        # Worker ignored Z3 timeout and `ctx.interrupt()` (e.g. stuck in `nlsat` / big-int C++).
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._restart()
        return {"verdict": str(Verdict.TIMEOUT), "ms": round(elapsed_ms, 3), "killed": True}

    def close(self) -> None:
        """Shut down the child worker cleanly, falling back to `SIGKILL` if still alive."""
        if self._conn is not None:
            try:
                self._conn.send(None)
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.kill()
            self._proc.join(timeout=1.0)
            self._proc = None


def _mk_sr_simple(z3: Any, ctx: Any, rlimit: int, timeout_ms: int) -> Any:
    """Create a `z3.SimpleSolver` configured to match `shaperules._smt._BASE` pass 0.

    Args:
        z3: Loaded `z3` module.
        ctx: Z3 `Context`.
        rlimit: Deterministic resource limit.
        timeout_ms: Wall-clock timeout in milliseconds.

    Returns:
        Configured `z3.SimpleSolver` instance.
    """
    s = z3.SimpleSolver(ctx=ctx)
    s.set("rlimit", rlimit)
    s.set("timeout", timeout_ms)
    s.set("ctrl_c", False)
    s.set("smt.arith.nl.nra", False)
    s.set("smt.arith.nl.nra_check_assignment", False)
    s.set("smt.arith.nl.grobner_max_simplified", 50)
    return s


def _mk_default(z3: Any, ctx: Any, timeout_ms: int) -> Any:
    """Create a stock `z3.Solver` using Z3's default tactic portfolio.

    Args:
        z3: Loaded `z3` module.
        ctx: Z3 `Context`.
        timeout_ms: Wall-clock timeout in milliseconds.

    Returns:
        Configured `z3.Solver` instance.
    """
    s = z3.Solver(ctx=ctx)
    s.set("timeout", timeout_ms)
    return s


def _mk_qfnia(z3: Any, ctx: Any, timeout_ms: int) -> Any:
    """Create a solver backed by Z3's built-in `qfnia` tactic.

    Args:
        z3: Loaded `z3` module.
        ctx: Z3 `Context`.
        timeout_ms: Wall-clock timeout in milliseconds.

    Returns:
        Configured Z3 solver for the `qfnia` tactic.
    """
    s = z3.Tactic("qfnia", ctx=ctx).solver()
    s.set("timeout", timeout_ms)
    return s


def _mk_nla2bv(z3: Any, ctx: Any, bits: int, timeout_ms: int) -> Any:
    """Create a solver running `simplify -> nla2bv(bits) -> smt` bit-blasting.

    Args:
        z3: Loaded `z3` module.
        ctx: Z3 `Context`.
        bits: Bit-vector width passed to `nla2bv_bv_size`.
        timeout_ms: Wall-clock timeout in milliseconds.

    Returns:
        Configured Z3 solver using bounded bit-vector reduction.
    """
    t = z3.Then(
        z3.Tactic("simplify", ctx=ctx),
        z3.With(z3.Tactic("nla2bv", ctx=ctx), nla2bv_bv_size=bits),
        z3.Tactic("smt", ctx=ctx),
        ctx=ctx,
    )
    s = t.solver()
    s.set("timeout", timeout_ms)
    return s


def benchmark_corpus(
    out_dir: Path,
    manifest: Sequence[dict[str, Any]],
    *,
    timeout_ms: int = 1000,
    sr_rlimit: int = 100_000,
    workers: int | None = None,
    max_non_hard_per_bucket: int = 50,
) -> dict[str, Any]:
    """Benchmark all `hard/` queries plus a stratified sample of non-hard nonlinear queries.

    Evaluates every target query across all four `TacticName` configurations using
    kill-safe worker processes and verifies zero `sat`/`unsat` disagreements.

    Args:
        out_dir: Root directory containing the exported `.smt2` files listed in `manifest`.
        manifest: Export manifest returned by `_export_corpus`.
        timeout_ms: Soft per-query per-tactic Z3 timeout in milliseconds.
        sr_rlimit: Resource limit applied to `TacticName.SHAPERULES_SIMPLE`.
        workers: Number of parallel killable Z3 worker processes (defaults to `min(6, cpus)`).
        max_non_hard_per_bucket: Maximum non-hard queries sampled per nonlinear fragment.

    Returns:
        Nested benchmark report dictionary containing overall, `hard_subset`, per-bucket,
        and per-file tactic verdicts and latency statistics plus `soundness_conflicts`.
    """
    hard_targets = [m for m in manifest if m["subset"] == SubsetName.HARD]
    non_hard_by_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in manifest:
        if m["subset"] != SubsetName.HARD and m["bucket"] != Fragment.QF_LIA:
            non_hard_by_b[m["bucket"]].append(m)
    targets = list(hard_targets)
    for b in ALL_FRAGMENTS:
        targets.extend(non_hard_by_b.get(b, ())[:max_non_hard_per_bucket])

    # Load cleaned SMT-LIB2 bodies once in parent.
    work_items: list[tuple[str, str]] = []
    for m in targets:
        text = (out_dir / m["rel_path"]).read_text(encoding="utf-8")
        clean = "\n".join(
            ln
            for ln in text.splitlines()
            if not ln.lstrip().startswith(("(set-logic", "(set-info", "(check-sat"))
        )
        work_items.append((m["rel_path"], clean))

    by_rel: dict[str, dict[str, Any]] = {}
    conflicts: list[str] = []
    lock = threading.Lock()
    next_idx = 0
    done_count = 0
    mp_ctx = multiprocessing.get_context("spawn")
    num_workers = workers or max(1, min(6, (os.cpu_count() or 2)))

    def worker_thread() -> None:
        """Pull queued `.smt2` items and evaluate all `ALL_TACTICS` on one `_KillableZ3Runner`."""
        nonlocal next_idx, done_count
        runner = _KillableZ3Runner(mp_ctx)
        try:
            while True:
                with lock:
                    if next_idx >= len(work_items):
                        return
                    rel_path, clean_smt2 = work_items[next_idx]
                    next_idx += 1
                file_res: dict[str, Any] = {}
                definite: set[str] = set()
                for tac in ALL_TACTICS:
                    r = runner.run(clean_smt2, tac, timeout_ms, sr_rlimit)
                    file_res[str(tac)] = r
                    if r["verdict"] in (Verdict.SAT, Verdict.UNSAT):
                        definite.add(r["verdict"])
                with lock:
                    by_rel[rel_path] = file_res
                    if len(definite) > 1:
                        conflicts.append(rel_path)
                    done_count += 1
                    if done_count % 100 == 0 or done_count == len(work_items):
                        print(f"    benchmarked {done_count}/{len(work_items)} queries...", flush=True)
        finally:
            runner.close()

    threads = [threading.Thread(target=worker_thread, daemon=True) for _ in range(num_workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    def summarize(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate per-tactic verdict counts and latency percentiles over `items`.

        Args:
            items: Manifest entries included in this slice.

        Returns:
            Dictionary keyed by `"count"` and each `TacticName` string value.
        """
        summary: dict[str, Any] = {"count": len(items)}
        for tac in ALL_TACTICS:
            vc: Counter[str] = Counter()
            killed = 0
            times: list[float] = []
            for it in items:
                r = by_rel[it["rel_path"]][str(tac)]
                vc[r["verdict"]] += 1
                if r.get("killed"):
                    killed += 1
                times.append(float(r["ms"]))
            times.sort()
            p95 = times[int(0.95 * (len(times) - 1))] if times else 0.0
            summary[str(tac)] = {
                "sat": vc[Verdict.SAT],
                "unsat": vc[Verdict.UNSAT],
                "unknown": vc[Verdict.UNKNOWN],
                "timeout": vc[Verdict.TIMEOUT],
                "killed_hung": killed,
                "median_ms": round(statistics.median(times), 2) if times else 0.0,
                "p95_ms": round(p95, 2),
                "max_ms": round(max(times), 2) if times else 0.0,
                "total_ms": round(sum(times), 1),
            }
        return summary

    by_bucket: dict[str, Any] = {}
    for b in ALL_FRAGMENTS:
        b_items = [m for m in targets if m["bucket"] == b]
        if b_items:
            by_bucket[str(b)] = summarize(b_items)

    by_bucket_hard: dict[str, Any] = {}
    for b in ALL_FRAGMENTS:
        b_items = [m for m in hard_targets if m["bucket"] == b]
        if b_items:
            by_bucket_hard[str(b)] = summarize(b_items)

    return {
        "timeout_ms": timeout_ms,
        "sr_rlimit": sr_rlimit,
        "total_benchmarked": len(targets),
        "hard_benchmarked": len(hard_targets),
        "soundness_conflicts": conflicts,
        "overall": summarize(targets),
        "hard_subset": summarize(hard_targets),
        "by_bucket": by_bucket,
        "by_bucket_hard": by_bucket_hard,
        "per_file": by_rel,
    }


def _build_summary(
    entries: Mapping[str, dict[str, Any]],
    meta_counts: Mapping[str, int],
    manifest: Sequence[dict[str, Any]],
    bench: Mapping[str, Any] | None,
    stress_results: Sequence[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Assemble the complete machine-readable census summary written to `summary.json`.

    Args:
        entries: Deduplicated query dictionary from `_aggregate_jsonl`.
        meta_counts: Aggregate call and capture-error counts from `_aggregate_jsonl`.
        manifest: Export manifest from `_export_corpus`.
        bench: Optional 4-tactic benchmark report from `benchmark_corpus`.
        stress_results: Optional list of stress scenario timings from `run_stress_suite`.

    Returns:
        JSON-serializable summary dictionary containing overall, organic-API, caller,
        entry-point, subtag, rewrite-transition, manifest, and benchmark tables.
    """

    def _bucket_table(subset_entries: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Compute per-fragment aggregate counters over `subset_entries`.

        Args:
            subset_entries: Subset of deduplicated query entries to tabulate.

        Returns:
            Dictionary keyed by `Fragment` value mapping to per-bucket statistics.
        """
        table: dict[str, dict[str, Any]] = {}
        for b in ALL_FRAGMENTS:
            b_entries = [e for e in subset_entries if e["classification"] and e["classification"]["bucket"] == b]
            total_calls = sum(e["total_calls"] for e in b_entries)
            unknown_unique = sum(1 for e in b_entries if e["any_unknown"] and not _only_low_rlimit_unknown(e))
            unknown_calls = sum(
                e["verdicts"].get(Verdict.UNKNOWN, 0) for e in b_entries if not _only_low_rlimit_unknown(e)
            )
            largest_core = sum(1 for e in b_entries if e["any_hit_largest_unsat_core"])
            won_rewritten = sum(1 for e in b_entries if e["any_won_on_rewritten"])
            won_bounded = sum(1 for e in b_entries if e["any_won_on_bounded_pass"])
            bounded_vars = sum(1 for e in b_entries if e["classification"]["all_vars_upper_bounded"])
            power_gt1 = sum(1 for e in b_entries if e["classification"]["has_power_gt1"])
            nl_in_floor = sum(1 for e in b_entries if e["classification"]["nonlinear_in_floor"])
            nl_in_mod = sum(1 for e in b_entries if e["classification"]["nonlinear_in_mod"])
            disguised = sum(
                1 for e in b_entries if Subtag.DISGUISED_FACTORED_PRODUCT in e["classification"]["subtags"]
            )
            durs = [e["max_duration_ms"] for e in b_entries]
            table[str(b)] = {
                "unique_queries": len(b_entries),
                "total_calls": total_calls,
                "unique_from_tests": sum(1 for e in b_entries if e["calls_by_source"].get(CaptureSource.PYTEST, 0) > 0),
                "unique_from_stress": sum(
                    1 for e in b_entries if e["calls_by_source"].get(CaptureSource.STRESS, 0) > 0
                ),
                "unknown_unique": unknown_unique,
                "unknown_calls": unknown_calls,
                "hit_largest_unsat_core": largest_core,
                "won_on_rewritten": won_rewritten,
                "won_on_bounded_pass": won_bounded,
                "all_vars_upper_bounded": bounded_vars,
                "has_power_gt1": power_gt1,
                "nonlinear_in_floor": nl_in_floor,
                "nonlinear_in_mod": nl_in_mod,
                "disguised_factored_product": disguised,
                "max_duration_ms": round(max(durs), 2) if durs else 0.0,
                "total_duration_ms": round(sum(e["total_duration_ms"] for e in b_entries), 1),
            }
        return table

    all_entries = list(entries.values())
    organic_entries = [
        e for e in all_entries if any(cm != _DIRECT_SMT_CALLER for cm in e["caller_modules"])
    ]
    bucket_stats = _bucket_table(all_entries)
    organic_bucket_stats = _bucket_table(organic_entries)

    # Cross-tabulate caller_module x bucket (unique queries) and entry_point x bucket.
    by_caller: dict[str, Counter[str]] = defaultdict(Counter)
    by_entry: dict[str, Counter[str]] = defaultdict(Counter)
    subtag_counts_nl: Counter[str] = Counter()
    rewritten_transitions: Counter[str] = Counter()

    for e in entries.values():
        cls = e["classification"]
        if cls is None:
            continue
        b = cls["bucket"]
        for cm in e["caller_modules"]:
            by_caller[cm][b] += 1
        for ep in e["entry_points"]:
            by_entry[ep][b] += 1
        if b != Fragment.QF_LIA:
            for st in cls["subtags"]:
                subtag_counts_nl[st] += 1
        for rb in e["rewritten_buckets"]:
            if rb != b:
                rewritten_transitions[f"{b} -> {rb}"] += 1

    import z3

    return {
        "z3_version": z3.get_version_string(),
        "total_calls": meta_counts.get("total_calls", 0),
        "capture_errors": meta_counts.get("capture_errors", 0),
        "unique_queries": len(entries),
        "unique_nonlinear_queries": sum(
            bucket_stats[str(b)]["unique_queries"] for b in ALL_FRAGMENTS if b != Fragment.QF_LIA
        ),
        "organic_unique_queries": len(organic_entries),
        "organic_unique_nonlinear_queries": sum(
            organic_bucket_stats[str(b)]["unique_queries"] for b in ALL_FRAGMENTS if b != Fragment.QF_LIA
        ),
        "synthetic_low_rlimit_unknowns": sum(
            1 for e in all_entries if e["any_unknown"] and _only_low_rlimit_unknown(e)
        ),
        "by_bucket": bucket_stats,
        "by_bucket_organic": organic_bucket_stats,
        "by_caller_module": {k: dict(v) for k, v in sorted(by_caller.items())},
        "by_entry_point": {k: dict(v) for k, v in sorted(by_entry.items())},
        "nonlinear_subtags": dict(subtag_counts_nl.most_common()),
        "rewritten_bucket_transitions": dict(rewritten_transitions.most_common()),
        "exported_count": len(manifest),
        "exported_hard_count": sum(1 for m in manifest if m["subset"] == SubsetName.HARD),
        "manifest": list(manifest),
        "stress_scenarios": list(stress_results) if stress_results is not None else [],
        "tactic_benchmark": bench,
    }


def _print_console_summary(summary: Mapping[str, Any]) -> None:
    """Print Markdown-formatted bucket and tactic benchmark summary tables to stdout.

    Args:
        summary: Census summary dictionary produced by `_build_summary`.
    """
    print(f"Z3 version: {summary['z3_version']}")
    print(
        f"Total Z3 calls: {summary['total_calls']} | Unique queries: {summary['unique_queries']} "
        f"| Unique nonlinear: {summary['unique_nonlinear_queries']} | Exported .smt2: {summary['exported_count']} "
        f"(hard: {summary['exported_hard_count']})"
    )
    print()
    print("| Bucket | Unique | Calls | Unknown (uniq) | LargestCore | FiniteDom | Power>1 | Max ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for b in ALL_FRAGMENTS:
        s = summary["by_bucket"][str(b)]
        print(
            f"| {b} | {s['unique_queries']} | {s['total_calls']} | {s['unknown_unique']} | "
            f"{s['hit_largest_unsat_core']} | {s['all_vars_upper_bounded']} | {s['has_power_gt1']} | "
            f"{s['max_duration_ms']} |"
        )
    bench = summary.get("tactic_benchmark")
    if bench:
        print()
        print(f"Tactic benchmark ({bench['total_benchmarked']} queries, timeout={bench['timeout_ms']}ms):")
        print("| Tactic | sat | unsat | unknown | timeout (killed) | median ms | p95 ms | total ms |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for tac in ALL_TACTICS:
            r = bench["overall"][str(tac)]
            print(
                f"| {tac} | {r['sat']} | {r['unsat']} | {r['unknown']} | "
                f"{r['timeout']} ({r['killed_hung']}) | {r['median_ms']} | {r['p95_ms']} | {r['total_ms']} |"
            )


def _run_pytest_harvest(work_dir: Path, test_targets: Sequence[str]) -> None:
    """Run pytest with the census plugin enabled against the NumPy-only test suite.

    Args:
        work_dir: Working directory where per-PID raw JSONL files are stored under `pytest_raw/`.
        test_targets: Pytest file paths passed on the command line.

    Raises:
        RuntimeError: If the pytest subprocess exits with a non-zero status code.
    """
    pytest_dir = work_dir / "pytest_raw"
    pytest_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env[_CENSUS_ENV_VAR] = str(pytest_dir)
    env[_CENSUS_SOURCE_ENV_VAR] = str(CaptureSource.PYTEST)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "experimental.tensor_nia.smt_census",
        "-o",
        "addopts=-n auto --dist worksteal",
        "-q",
        *test_targets,
    ]
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pytest harvest exited with code {proc.returncode}")


# Test files that exercise the SMT layer (NumPy-only, fast, complete coverage of _smt callers).
DEFAULT_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/test_smt.py",
    "tests/test_layout.py",
    "tests/test_overlap.py",
    "tests/test_in_place.py",
    "tests/test_diophantine.py",
    "tests/test_formal_layout.py",
    "tests/test_requires.py",
    "tests/test_adapters.py",
    "tests/test_graph_repairs.py",
    "tests/test_diverge.py",
    "tests/test_matching.py",
    "tests/test_cases.py",
    "tests/test_facts.py",
    "tests/test_dims.py",
    "tests/test_forms.py",
    "tests/test_points.py",
    "tests/test_repairs.py",
    "tests/test_demand.py",
    "tests/test_formal_demand.py",
    "tests/test_formal_tier1.py",
    "tests/test_step_edits.py",
    "tests/test_slices.py",
    "tests/test_issue464_part1.py",
    "tests/test_issue464_part2.py",
    "tests/test_issue464_part3.py",
    "tests/test_issue470_forms_smt_layout.py",
    "tests/test_issue470_rules_matching.py",
    "tests/test_issue470_slices_indexing.py",
)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for harvesting, aggregating, exporting, and benchmarking Z3 queries.

    Args:
        argv: Optional sequence of command-line arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status code (`0` on success).

    Raises:
        RuntimeError: If pytest harvesting fails or Z3 tactics disagree on `sat` vs `unsat`.
    """
    parser = argparse.ArgumentParser(description="Capture, classify, export, and benchmark shaperules Z3 queries.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_all = sub.add_parser(str(CliCommand.ALL), help="Run pytest harvest + stress suite + export + Z3 benchmark.")
    p_all.add_argument("--out", type=Path, default=Path("experimental/tensor_nia/benchmarks"))
    p_all.add_argument("--work-dir", type=Path, default=None)
    p_all.add_argument("--timeout-ms", type=int, default=1000)
    p_all.add_argument("--slow-ms", type=float, default=50.0)
    p_all.add_argument("--max-per-bucket", type=int, default=120)
    p_all.add_argument("--skip-tests", action="store_true")
    p_all.add_argument("--skip-benchmark", action="store_true")
    p_all.add_argument("--tests", nargs="*", default=None)

    p_agg = sub.add_parser(
        str(CliCommand.AGGREGATE),
        help="Aggregate existing JSONL work-dir, export .smt2, and optionally benchmark.",
    )
    p_agg.add_argument("--work-dir", type=Path, required=True)
    p_agg.add_argument("--out", type=Path, default=Path("experimental/tensor_nia/benchmarks"))
    p_agg.add_argument("--timeout-ms", type=int, default=1000)
    p_agg.add_argument("--slow-ms", type=float, default=50.0)
    p_agg.add_argument("--max-per-bucket", type=int, default=120)
    p_agg.add_argument("--skip-benchmark", action="store_true")

    p_stress = sub.add_parser(str(CliCommand.STRESS), help="Run only the stress suite and write raw JSONL.")
    p_stress.add_argument("--out-jsonl", type=Path, required=True)

    args = parser.parse_args(argv)
    cmd = CliCommand(args.cmd)

    if cmd == CliCommand.STRESS:
        res = run_stress_suite(args.out_jsonl)
        print(json.dumps(res, indent=2))
        return 0

    if cmd == CliCommand.AGGREGATE:
        agg_out_dir: Path = args.out
        agg_out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_files = sorted(args.work_dir.rglob("*.jsonl"))
        print(f"Aggregating {len(jsonl_files)} JSONL capture file(s) from {args.work_dir}...", flush=True)
        entries, meta_counts = _aggregate_jsonl(jsonl_files)
        manifest = _export_corpus(
            entries,
            agg_out_dir,
            max_per_nl_bucket=args.max_per_bucket,
            slow_ms=args.slow_ms,
        )
        agg_bench: dict[str, Any] | None = None
        if not args.skip_benchmark:
            agg_bench = benchmark_corpus(agg_out_dir, manifest, timeout_ms=args.timeout_ms)
            if agg_bench["soundness_conflicts"]:
                raise RuntimeError(f"Soundness conflict detected: {agg_bench['soundness_conflicts']}")
        summary = _build_summary(entries, meta_counts, manifest, agg_bench, None)
        (agg_out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _print_console_summary(summary)
        return 0

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ctx = (
        contextlib.nullcontext(args.work_dir)
        if args.work_dir is not None
        else tempfile.TemporaryDirectory(prefix="smt_census_")
    )
    with tmp_ctx as work_raw:
        work_dir = Path(work_raw)
        work_dir.mkdir(parents=True, exist_ok=True)

        if not args.skip_tests:
            targets = tuple(args.tests) if args.tests else DEFAULT_PYTEST_TARGETS
            print(f"[1/4] Harvesting Z3 queries from {len(targets)} pytest files...", flush=True)
            _run_pytest_harvest(work_dir, targets)

        print("[2/4] Running targeted nonlinear stress suite...", flush=True)
        stress_jsonl = work_dir / "stress_raw.jsonl"
        stress_results = run_stress_suite(stress_jsonl)

        jsonl_files = sorted(work_dir.rglob("*.jsonl"))
        print(f"[3/4] Aggregating {len(jsonl_files)} JSONL capture file(s)...", flush=True)
        entries, meta_counts = _aggregate_jsonl(jsonl_files)
        manifest = _export_corpus(
            entries,
            out_dir,
            max_per_nl_bucket=args.max_per_bucket,
            slow_ms=args.slow_ms,
        )

        bench: dict[str, Any] | None = None
        if not args.skip_benchmark:
            n_bench = sum(1 for m in manifest if m["subset"] == SubsetName.HARD or m["bucket"] != Fragment.QF_LIA)
            print(
                f"[4/4] Benchmarking {n_bench} exported .smt2 queries across {len(ALL_TACTICS)} Z3 tactics...",
                flush=True,
            )
            bench = benchmark_corpus(out_dir, manifest, timeout_ms=args.timeout_ms)
            if bench["soundness_conflicts"]:
                raise RuntimeError(f"Soundness conflict detected: {bench['soundness_conflicts']}")

        summary = _build_summary(entries, meta_counts, manifest, bench, stress_results)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _print_console_summary(summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

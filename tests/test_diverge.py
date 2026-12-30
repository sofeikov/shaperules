"""Tests for cross-library semantic divergence finding and witness synthesis (#240)."""
from __future__ import annotations

import itertools
import os
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import (
    ANY,
    ANY_RUN,
    DivergenceKind,
    DivergenceReport,
    Facts,
    Known,
    Refused,
    Regime,
    Rule,
    Unknown,
    UnsupportedArgument,
    diverge,
    diverge_chain,
)
from shaperules._smt import find_minimal_model
from shaperules.cases import FALSE, TRUE, all_of, compare
from shaperules.chains import Chain, Ref, Step

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "80")), deadline=None)
LIBRARIES = ("numpy", "torch", "jax", "mlx", "array-api-strict")


def _sub_arg(value: Any, sizes: dict[str, int]) -> Any:
    """Substitute concrete integer sizes into a rule argument."""
    if isinstance(value, sr.PolyForm):
        return sr.forms.evaluate(value, sizes)
    if isinstance(value, str):
        try:
            parsed = sr.dims.dim_or_int(value)
        except (TypeError, ValueError):
            return value
        if isinstance(parsed, sr.PolyForm) and all(n in sizes for n in sr.forms.names(parsed)):
            return sr.forms.evaluate(parsed, sizes)
        return value
    if isinstance(value, slice):
        return slice(
            _sub_arg(value.start, sizes),
            _sub_arg(value.stop, sizes),
            _sub_arg(value.step, sizes),
        )
    if isinstance(value, sr.IntArray):
        return sr.IntArray(tuple(_sub_arg(d, sizes) for d in value.shape))
    if isinstance(value, sr.Mask):
        length = value.length if value._minted else _sub_arg(value.length, sizes)
        return sr.Mask(tuple(_sub_arg(d, sizes) for d in value.shape), length)
    if type(value) is tuple:
        return tuple(_sub_arg(item, sizes) for item in value)
    if type(value) is list:
        return [_sub_arg(item, sizes) for item in value]
    return value


def _classify_concrete_pair(
    left: sr.Outcome[Any],
    right: sr.Outcome[Any],
    *,
    is_dtype: bool = False,
) -> DivergenceKind:
    if isinstance(left, Unknown) or isinstance(right, Unknown):
        return DivergenceKind.UNPROVEN
    if isinstance(left, Known) and isinstance(right, Refused):
        return DivergenceKind.CRASH
    if isinstance(left, Refused) and isinstance(right, Known):
        return DivergenceKind.CRASH
    if isinstance(left, Refused) and isinstance(right, Refused):
        if left.refusal.raises != right.refusal.raises:
            return DivergenceKind.EXCEPTION
        return DivergenceKind.AGREE
    assert isinstance(left, Known) and isinstance(right, Known)
    if left.value == right.value and type(left.value) is type(right.value):
        return DivergenceKind.AGREE
    return DivergenceKind.SILENT_DTYPE if is_dtype else DivergenceKind.SILENT_SHAPE


def _assert_witness_reproduces(
    lib_a: str | sr.Dialect,
    lib_b: str | sr.Dialect,
    rule: str | Rule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    regime: Regime,
    *,
    is_dtype: bool = False,
) -> None:
    assert regime.witness is not None
    assert regime.when.holds(regime.witness)
    da = lib_a if isinstance(lib_a, sr.Dialect) else sr.library(lib_a)
    db = lib_b if isinstance(lib_b, sr.Dialect) else sr.library(lib_b)
    eff_rule = Rule(rule)
    c_args = tuple(_sub_arg(a, regime.witness) for a in args)
    c_kwargs = {k: _sub_arg(v, regime.witness) for k, v in kwargs.items()}
    la = getattr(da, eff_rule.value)(*c_args, **c_kwargs)
    lb = getattr(db, eff_rule.value)(*c_args, **c_kwargs)
    got = _classify_concrete_pair(la, lb, is_dtype=is_dtype)
    assert got is regime.kind, f"witness {regime.witness}: expected {regime.kind}, got {got} ({la!r} vs {lb!r})"


def _eval_chain_concrete(
    dialect: sr.Dialect,
    chain: Chain,
    sizes: dict[str, int],
) -> tuple[int | None, sr.Outcome[Any]]:
    """Run concrete `chain` on `dialect`; return `(stopped_step, outcome)`."""
    env: dict[str | int, Any] = {
        name: tuple(_sub_arg(d, sizes) for d in shape) for name, shape in chain.inputs.items()
    }
    last: sr.Outcome[Any] = Known(())
    for idx, step in enumerate(chain.steps):
        args = tuple(sr.chains._resolve(_sub_arg(a, sizes), env) for a in step.args)
        kwargs = {k: sr.chains._resolve(_sub_arg(v, sizes), env) for k, v in step.kwargs.items()}
        if step.rule is Rule.RAVEL:
            ans = dialect.reshape(args[0], (-1,))
        else:
            ans = getattr(dialect, step.rule.value)(*args, **kwargs)
        last = ans
        if not isinstance(ans, Known):
            return idx, ans
        env[idx] = ans.value
    return None, last


# --- Issue #240 examples -----------------------------------------------------------------------------------


def test_example_1_index_numpy_vs_jax() -> None:
    report = diverge("numpy", "jax", "index", ("n", 4), 5)
    assert report.complete
    assert not report.agrees
    assert report.agree_guard == compare("n", ">=", 6)
    by_kind = {r.kind: r for r in report.regimes}
    assert set(by_kind) == {DivergenceKind.AGREE, DivergenceKind.CRASH, DivergenceKind.EXCEPTION}
    assert by_kind[DivergenceKind.AGREE].witness is None
    assert by_kind[DivergenceKind.CRASH].witness == {"n": 1}
    assert by_kind[DivergenceKind.EXCEPTION].witness == {"n": 0}
    assert by_kind[DivergenceKind.EXCEPTION].left.refusal.raises == "IndexError"  # type: ignore[union-attr]
    assert by_kind[DivergenceKind.EXCEPTION].right.refusal.raises == "Exception"  # type: ignore[union-attr]
    for reg in report.divergences:
        _assert_witness_reproduces("numpy", "jax", "index", (("n", 4), 5), {}, reg)
    assert np.zeros((1, 4))[5:].shape == (0, 4)
    with pytest.raises(IndexError):
        _ = np.zeros((1, 4))[5]


def test_example_2_facts_prune_false_positives() -> None:
    index_report = diverge("numpy", "jax", "index", ("n", 4), 5, facts=Facts().at_least("n", 6))
    assert index_report.agrees and index_report.complete
    assert index_report.agree_guard == TRUE
    assert index_report.divergences == ()

    squeeze_open = diverge("numpy", "torch", "squeeze", ("B", 3), 0)
    assert squeeze_open.complete
    assert not squeeze_open.agrees
    assert squeeze_open.agree_guard == compare("B", "==", 1)
    by_kind = {r.kind: r for r in squeeze_open.regimes}
    assert by_kind[DivergenceKind.CRASH].witness == {"B": 0}
    _assert_witness_reproduces("numpy", "torch", "squeeze", (("B", 3), 0), {}, by_kind[DivergenceKind.CRASH])

    squeeze_eq1 = diverge("numpy", "torch", "squeeze", ("B", 3), 0, facts=Facts().equal("B", 1))
    assert squeeze_eq1.agrees and squeeze_eq1.complete


def test_example_3_silent_shape_and_dtype() -> None:
    shape_report = diverge("numpy", "torch", "reduce_shape", "sum", ("B", "T"), axis=())
    assert shape_report.complete
    assert not shape_report.agrees
    assert shape_report.agree_guard == FALSE
    (reg,) = shape_report.regimes
    assert reg.kind is DivergenceKind.SILENT_SHAPE
    assert reg.left == Known(sr.shape("B", "T"))
    assert reg.right == Known(())
    assert reg.witness == {"B": 0, "T": 0}
    _assert_witness_reproduces("numpy", "torch", "reduce_shape", ("sum", ("B", "T")), {"axis": ()}, reg)

    dtype_report = diverge("numpy", "jax", "ufunc_dtype", "true_divide", "int32", "int32")
    assert dtype_report.complete
    assert not dtype_report.agrees
    (dreg,) = dtype_report.regimes
    assert dreg.kind is DivergenceKind.SILENT_DTYPE
    assert dreg.left == Known("float64")
    assert dreg.right == Known("float32")
    assert dreg.witness == {}
    _assert_witness_reproduces(
        "numpy", "jax", "ufunc_dtype", ("true_divide", "int32", "int32"), {}, dreg, is_dtype=True
    )


def test_example_4_chain_divergence_and_portability() -> None:
    chain = Chain(
        inputs={"x": ("B", "T", "D"), "w": ("D", "K")},
        steps=[
            Step("reshape", Ref("x"), ("B*T", -1)),
            Step("matmul", Ref(0), Ref("w")),
            Step("reduce_shape", "sum", Ref(1), axis=()),
        ],
    )
    report = diverge_chain("numpy", "torch", chain)
    assert report.complete and not report.agrees
    by_step = {r.step: r for r in report.regimes}
    assert set(by_step) == {0, 2}

    step0 = by_step[0]
    assert step0.kind is DivergenceKind.EXCEPTION
    assert step0.witness == {"B": 0, "D": 0, "K": 0, "T": 0}

    step2 = by_step[2]
    assert step2.kind is DivergenceKind.SILENT_SHAPE
    assert step2.witness == {"B": 1, "D": 0, "K": 0, "T": 1}
    assert "sum" not in step2.witness

    # Verify witness passes steps 0 and 1 on both dialects and diverges at step 2.
    sa, out_a = _eval_chain_concrete(sr.library("numpy"), chain, step2.witness)
    sb, out_b = _eval_chain_concrete(sr.library("torch"), chain, step2.witness)
    assert sa is None and sb is None
    assert out_a == Known((1, 0)) and out_b == Known(())

    strict_report = diverge_chain("numpy", "array-api-strict", chain)
    assert strict_report.agrees and strict_report.complete


# --- Every DivergenceKind ----------------------------------------------------------------------------------


def test_agree_kinds_and_formula_identity() -> None:
    # Same dialect always agrees.
    for lib in LIBRARIES:
        rep = diverge(lib, lib, "broadcast", ("n", 1), (1, "m"))
        assert rep.agrees and rep.complete
    # Formula identity.
    rep_id = diverge("numpy", "jax", "reshape", ("n//2 + (n + 1)//2",), ("n",))
    assert rep_id.agrees and rep_id.complete
    # Matching dtype.
    rep_dt = diverge("numpy", "jax", "ufunc_dtype", "add", "float32", "float32")
    assert rep_dt.agrees and rep_dt.complete
    # Matching refusal class.
    rep_ref = diverge("numpy", "array-api-strict", "broadcast", (3,), (4,))
    assert rep_ref.agrees and rep_ref.complete
    # JAX64 matches NumPy on int64 + float64 (unlike jax32).
    rep_j64 = diverge("numpy", sr.library("jax", x64=True), "result_type", "int64", "float64")
    assert rep_j64.agrees and rep_j64.complete


def test_crash_kinds_and_dialect_limits() -> None:
    rep_step = diverge("numpy", "torch", "index", ("n", 4), (slice(None, None, -1),))
    assert rep_step.complete and len(rep_step.regimes) == 1
    assert rep_step.regimes[0].kind is DivergenceKind.CRASH
    assert rep_step.regimes[0].witness == {"n": 0}
    _assert_witness_reproduces(
        "numpy", "torch", "index", (("n", 4), (slice(None, None, -1),)), {}, rep_step.regimes[0]
    )

    rep_mask = diverge("numpy", "mlx", "index", (2,), sr.Mask((2,)))
    assert rep_mask.complete and rep_mask.regimes[0].kind is DivergenceKind.CRASH

    lim_np = sr.library("numpy", max_axes=4)
    unl_np = sr.library("numpy")
    rep_lim = diverge(lim_np, unl_np, "expand_dims", (1, 1, 1, 1), 0)
    assert rep_lim.complete and rep_lim.regimes[0].kind is DivergenceKind.CRASH

    rep_size = diverge(sr.library("numpy", max_size=2), unl_np, "broadcast", ("n",), (3,))
    assert rep_size.complete
    assert any(r.kind is DivergenceKind.CRASH for r in rep_size.regimes)
    for r in rep_size.divergences:
        _assert_witness_reproduces(
            sr.library("numpy", max_size=2), unl_np, "broadcast", (("n",), (3,)), {}, r
        )


def test_silent_shape_split_and_runs() -> None:
    # bool + None: numpy (0, 1, 4) vs torch (1, 0, 4) when n >= 6.
    rep = diverge("numpy", "torch", "index", ("n", 4), (5, None, False))
    assert rep.complete
    by_kind = {r.kind: r for r in rep.regimes}
    assert DivergenceKind.SILENT_SHAPE in by_kind
    assert by_kind[DivergenceKind.SILENT_SHAPE].witness == {"n": 6}
    _assert_witness_reproduces(
        "numpy", "torch", "index", (("n", 4), (5, None, False)), {}, by_kind[DivergenceKind.SILENT_SHAPE]
    )

    # Run shape that agrees across libraries.
    rep_run = diverge("numpy", "torch", "broadcast", ("*B", 3), (3,))
    assert rep_run.complete and rep_run.agrees

    # Disjoint ranks on anonymous run vs concrete shape inside _compare_known_shapes.
    from shaperules.diverge import _compare_known_shapes

    regs, ok = _compare_known_shapes(
        ("*B", 1, 2, 3),
        (1, 2),
        TRUE,
        TRUE,
        Known(("*B", 1, 2, 3)),
        Known((1, 2)),
        Facts(),
        (),
        (),
        None,
    )
    assert ok and regs[0].kind is DivergenceKind.SILENT_SHAPE


def test_silent_dtype_across_dtype_rules() -> None:
    jax32 = sr.library("jax")
    jax64 = sr.library("jax", x64=True)
    for rule, args in [
        ("ufunc_dtype", ("add", "int64", "float64")),
        ("result_type", ("int64", "float64")),
        ("reduce_dtype", ("sum", "int8")),
        ("product_dtype", ("matmul", "int32", "float64")),
    ]:
        rep = diverge(jax64, jax32, rule, *args)
        assert rep.complete
        assert rep.regimes[0].kind is DivergenceKind.SILENT_DTYPE, (rule, args, rep)
        _assert_witness_reproduces(jax64, jax32, rule, args, {}, rep.regimes[0], is_dtype=True)


def test_exception_kind() -> None:
    rep_bc = diverge("numpy", "torch", "broadcast", (3,), (4,))
    assert rep_bc.complete and len(rep_bc.regimes) == 1
    assert rep_bc.regimes[0].kind is DivergenceKind.EXCEPTION
    assert rep_bc.regimes[0].left.refusal.raises == "ValueError"  # type: ignore[union-attr]
    assert rep_bc.regimes[0].right.refusal.raises == "RuntimeError"  # type: ignore[union-attr]

    rep_idx = diverge("numpy", "mlx", "index", (0,), 5)
    assert rep_idx.complete and rep_idx.regimes[0].kind is DivergenceKind.EXCEPTION
    assert rep_idx.regimes[0].left.refusal.raises == "IndexError"  # type: ignore[union-attr]
    assert rep_idx.regimes[0].right.refusal.raises == "ValueError"  # type: ignore[union-attr]


def test_library_bug_risk_guards_and_unknown_by_design() -> None:
    # JAX_BUGS: boolean scalar beside None.
    rep_jax = diverge("numpy", "jax", "index", ("n", 4), (5, None, False))
    assert rep_jax.complete
    assert all(r.kind is DivergenceKind.LIBRARY_BUG_RISK for r in rep_jax.regimes)
    assert rep_jax.regimes[0].witness == {"n": 0}

    # JAX_BUGS refined by cross-refinement: pad mode='mean'.
    rep_pad_jax = diverge("numpy", "jax", "pad", ("n",), 1, mode="mean")
    assert rep_pad_jax.complete
    by_kind = {r.kind: r for r in rep_pad_jax.regimes}
    assert by_kind[DivergenceKind.AGREE].when == compare("n", ">=", 1)
    assert by_kind[DivergenceKind.LIBRARY_BUG_RISK].when == compare("n", "==", 0)
    assert by_kind[DivergenceKind.LIBRARY_BUG_RISK].witness == {"n": 0}

    # MLX_BUGS refined: pad mode='edge'.
    rep_pad_mlx = diverge("numpy", "mlx", "pad", ("n",), 1, mode="edge")
    assert rep_pad_mlx.complete
    by_kind_mlx = {r.kind: r for r in rep_pad_mlx.regimes}
    assert by_kind_mlx[DivergenceKind.AGREE].when == compare("n", ">=", 1)
    assert by_kind_mlx[DivergenceKind.LIBRARY_BUG_RISK].witness == {"n": 0}

    # MLX_BUGS: vecdot with different ranks.
    rep_vec = diverge("numpy", "mlx", "vecdot", ("n",), ("n", "m"), axis=0)
    assert rep_vec.complete and rep_vec.regimes[0].kind is DivergenceKind.LIBRARY_BUG_RISK

    # TORCH_BUGS: power bfloat16 0j.
    rep_pow = diverge("torch", "jax", "ufunc_dtype", "power", "bfloat16", 0j)
    assert rep_pow.complete and rep_pow.regimes[0].kind is DivergenceKind.LIBRARY_BUG_RISK

    # UNKNOWN_BY_DESIGN: torch reduce axis=().
    rep_t_red = diverge("numpy", "torch", "reduce", (2, 3), axis=())
    assert rep_t_red.complete and rep_t_red.regimes[0].kind is DivergenceKind.LIBRARY_BUG_RISK

    # UNKNOWN_BY_DESIGN: torch broadcast_to negative size beside 0.
    rep_t_bt = diverge("numpy", "torch", "broadcast_to", (0,), (-2, -1))
    assert rep_t_bt.complete and rep_t_bt.regimes[0].kind is DivergenceKind.LIBRARY_BUG_RISK

    # UNKNOWN_BY_DESIGN: mlx slice step 0.
    rep_m_s0 = diverge("numpy", "mlx", "index", (3,), slice(None, None, 0))
    assert rep_m_s0.complete and rep_m_s0.regimes[0].kind is DivergenceKind.LIBRARY_BUG_RISK

    # UNKNOWN_BY_DESIGN: array-api-strict like with new_shape.
    rep_aa_like = diverge("numpy", "array-api-strict", "like", (2, 3), (4,))
    assert rep_aa_like.complete and rep_aa_like.regimes[0].kind is DivergenceKind.LIBRARY_BUG_RISK


def test_unproven_cases() -> None:
    # Rule not held by torch.
    rep_nh = diverge("numpy", "torch", "partition", ("n",), 0)
    assert not rep_nh.complete and not rep_nh.agrees
    assert rep_nh.regimes[0].kind is DivergenceKind.UNPROVEN
    assert rep_nh.regimes[0].witness is None

    # ANY operand.
    rep_any = diverge("numpy", "torch", "squeeze", (ANY, 3), 0)
    assert not rep_any.complete
    assert any(r.kind is DivergenceKind.UNPROVEN for r in rep_any.regimes)

    # ANY_RUN operand.
    rep_any_run = diverge("numpy", "torch", "squeeze", (ANY_RUN, 3), 0)
    assert not rep_any_run.complete
    assert rep_any_run.regimes[0].kind is DivergenceKind.UNPROVEN

    # Both sides refuse with unmeasured "Exception" on two distinct dialects.
    rep_exc = diverge("jax", "torch", "tensordot", (2,), (2,), ([5], [0]))
    assert not rep_exc.complete
    assert rep_exc.regimes[0].kind is DivergenceKind.UNPROVEN

    # Chain max_paths overflow.
    chain = Chain(
        inputs={"a": ("x", "y", "z"), "b": ("p", "q", "r")},
        steps=[
            Step("broadcast", Ref("a"), Ref("b")),
            Step("squeeze", Ref(0)),
        ],
    )
    rep_ov = diverge_chain("numpy", "torch", chain, max_paths=1)
    assert not rep_ov.complete
    assert any(r.kind is DivergenceKind.UNPROVEN for r in rep_ov.regimes)


# --- Witness minimality & non-negative operand expressions -------------------------------------------------


def test_witness_minimality_and_nonneg_operand_sizes() -> None:
    # Operand dim `n - 2` forces n >= 2.
    rep = diverge("numpy", "jax", "index", ("n - 2", 4), 5)
    assert rep.complete
    by_kind = {r.kind: r for r in rep.regimes}
    assert by_kind[DivergenceKind.EXCEPTION].witness == {"n": 2}
    assert by_kind[DivergenceKind.CRASH].witness == {"n": 3}
    for reg in rep.divergences:
        _assert_witness_reproduces("numpy", "jax", "index", (("n - 2", 4), 5), {}, reg)

    # Direct minimal model test: sum minimization + lexicographic tie-breaking.
    verdict, model = find_minimal_model((), all_of(compare("a + b", ">=", 3), compare("a", ">=", 1)), ("a", "b"))
    assert verdict == "sat" and model == {"a": 1, "b": 2}

    verdict2, model2 = find_minimal_model((), compare("n", ">=", 0), ("n",))
    assert verdict2 == "sat" and model2 == {"n": 0}

    verdict3, model3 = find_minimal_model((), FALSE, ("n",))
    assert verdict3 == "unsat" and model3 is None

    # Unsatisfiable domain (operand dim `n - 5` conflicts with `n <= 2`) returns empty regimes and agrees=True.
    rep_empty = diverge("numpy", "torch", "broadcast", ("n - 5",), (3,), facts=Facts().at_most("n", 2))
    assert rep_empty.complete and rep_empty.regimes == () and rep_empty.agrees


# --- Chain edge cases --------------------------------------------------------------------------------------


def test_chain_upstream_pruning_and_ravel_and_lists() -> None:
    # Step 0 requires n >= 6 (via numpy/jax index), or n == 0 diverges at step 0;
    # here step 0 forces d == 1 via squeeze(x, 0) on numpy/numpy -> downstream step 1 has d pinned to 1.
    chain = Chain(
        inputs={"x": ("d", 3)},
        steps=[
            Step("squeeze", Ref("x"), 0),
            Step("reduce_shape", "sum", Ref(0), axis=()),
        ],
    )
    rep = diverge_chain("numpy", "torch", chain)
    assert rep.complete and not rep.agrees
    by_step = {r.step: r for r in rep.regimes}
    assert set(by_step) == {0, 1}
    assert by_step[0].kind is DivergenceKind.CRASH
    assert by_step[0].witness == {"d": 0}
    assert by_step[1].kind is DivergenceKind.SILENT_SHAPE
    assert by_step[1].witness == {"d": 1}

    # Upstream pruning with facts: d == 1 removes step 0 crash, leaving only step 1.
    rep_f = diverge_chain("numpy", "torch", chain, facts=Facts().equal("d", 1))
    assert rep_f.complete and len(rep_f.regimes) == 1
    assert rep_f.regimes[0].step == 1
    assert rep_f.regimes[0].kind is DivergenceKind.SILENT_SHAPE

    # Step("ravel", ...) and Ref inside list.
    chain_ravel = Chain(
        inputs={"a": ("n", "m"), "b": ("k",)},
        steps=[
            Step("ravel", Ref("a")),
            Step("concatenate", [Ref(0), Ref("b")], axis=0),
        ],
    )
    rep_ravel = diverge_chain("numpy", "array-api-strict", chain_ravel)
    assert rep_ravel.complete and rep_ravel.agrees

    # Mutual refusal at an early step terminates both paths as AGREE.
    chain_ref = Chain(
        inputs={"a": (2, 3), "b": (4, 5)},
        steps=[
            Step("broadcast", Ref("a"), Ref("b")),
            Step("reduce_shape", "sum", Ref(0), axis=()),
        ],
    )
    rep_ref = diverge_chain("numpy", "array-api-strict", chain_ref)
    assert rep_ref.complete and rep_ref.agrees


# --- API validation ----------------------------------------------------------------------------------------


def test_api_validation_and_rule_spellings() -> None:
    # Rule enum, AdapterOp, str, and callable all accepted.
    r_str = diverge("numpy", "torch", "squeeze", ("B", 3), 0)
    r_enum = diverge("numpy", "torch", Rule.SQUEEZE, ("B", 3), 0)
    r_op = diverge("numpy", "torch", sr.AdapterOp.SQUEEZE, ("B", 3), 0)
    r_fn = diverge("numpy", "torch", sr.squeeze, ("B", 3), 0)
    r_method = diverge("numpy", "torch", sr.library("numpy").squeeze, ("B", 3), 0)
    assert r_str == r_enum == r_op == r_fn == r_method

    # Plain rules rejected.
    with pytest.raises(ValueError, match="plain value"):
        diverge("numpy", "torch", "normalize_axis", 0, 2)

    with pytest.raises(ValueError, match="unknown rule"):
        diverge("numpy", "torch", "no_such_rule", (2,))

    with pytest.raises(TypeError, match="library must be"):
        diverge(123, "torch", "broadcast", (2,))  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        diverge("unknown_lib", "torch", "broadcast", (2,))

    with pytest.raises(TypeError, match="facts must be"):
        diverge("numpy", "torch", "broadcast", (2,), facts="nope")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="rule must be"):
        diverge("numpy", "torch", 42, (2,))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="chain must be"):
        diverge_chain("numpy", "torch", "not a chain")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="max_paths must be"):
        chain = Chain({"x": (2,)}, [Step("transpose", Ref("x"))])
        diverge_chain("numpy", "torch", chain, max_paths=True)

    with pytest.raises(ValueError, match="between 1 and 1024"):
        chain = Chain({"x": (2,)}, [Step("transpose", Ref("x"))])
        diverge_chain("numpy", "torch", chain, max_paths=0)

    with pytest.raises(ValueError, match="between 1 and 1024"):
        chain = Chain({"x": (2,)}, [Step("transpose", Ref("x"))])
        diverge_chain("numpy", "torch", chain, max_paths=1025)

    # UnsupportedArgument propagates from dialect gates.
    with pytest.raises(UnsupportedArgument):
        diverge("numpy", "torch", "transpose", (3,), 0)


# --- Hypothesis property tests -----------------------------------------------------------------------------


_PAIR_STRATEGY = st.sampled_from(
    [(a, b) for a, b in itertools.combinations(LIBRARIES, 2)]
)
_DIM_STRATEGY = st.sampled_from([0, 1, 2, 3, "a", "b"])
_SHAPE_STRATEGY = st.lists(_DIM_STRATEGY, min_size=1, max_size=2).map(tuple)


@st.composite
def _symbolic_call(
    draw: st.DrawFn,
) -> tuple[str, tuple[Any, ...], dict[str, Any]]:
    kind = draw(st.sampled_from(["broadcast", "index", "squeeze", "reshape", "reduce_shape", "matmul"]))
    if kind == "broadcast":
        s1 = draw(_SHAPE_STRATEGY)
        s2 = draw(_SHAPE_STRATEGY)
        return "broadcast", (s1, s2), {}
    if kind == "index":
        s = draw(_SHAPE_STRATEGY)
        idx = draw(st.sampled_from([0, 1, 2, -1, slice(None, None, -1), slice(1, 3)]))
        return "index", (s, (idx,)), {}
    if kind == "squeeze":
        s = draw(_SHAPE_STRATEGY)
        axis = draw(st.sampled_from([None, 0, -1]))
        return "squeeze", (s, axis), {}
    if kind == "reshape":
        s = draw(_SHAPE_STRATEGY)
        target = draw(st.sampled_from([(-1,), (1, -1), (2, -1)]))
        return "reshape", (s, target), {}
    if kind == "reduce_shape":
        s = draw(_SHAPE_STRATEGY)
        name = draw(st.sampled_from(["sum", "max", "mean"]))
        axis = draw(st.sampled_from([None, (), 0]))
        return "reduce_shape", (name, s), {"axis": axis}
    s1 = draw(_SHAPE_STRATEGY)
    s2 = draw(_SHAPE_STRATEGY)
    return "matmul", (s1, s2), {}


@RUNS
@given(_PAIR_STRATEGY, _symbolic_call())
def test_property_agree_guard_and_witnesses(
    pair: tuple[str, str],
    call: tuple[str, tuple[Any, ...], dict[str, Any]],
) -> None:
    lib_a, lib_b = pair
    rule, args, kwargs = call
    report = diverge(lib_a, lib_b, rule, *args, **kwargs)
    assert isinstance(report, DivergenceReport)

    da, db = sr.library(lib_a), sr.library(lib_b)
    guard = report.agree_guard
    names = sorted(set(guard.names()) | set().union(*(r.when.names() for r in report.regimes)))

    # 1. Soundness of agree_guard across small concrete assignments.
    if guard != FALSE:
        for vals in itertools.islice(itertools.product((0, 1, 2, 3), repeat=len(names)), 16):
            sizes = dict(zip(names, vals, strict=True))
            if not guard.holds(sizes):
                continue
            c_args = tuple(_sub_arg(a, sizes) for a in args)
            c_kwargs = {k: _sub_arg(v, sizes) for k, v in kwargs.items()}
            oa = getattr(da, rule)(*c_args, **c_kwargs)
            ob = getattr(db, rule)(*c_args, **c_kwargs)
            assert _classify_concrete_pair(oa, ob) is DivergenceKind.AGREE, (
                lib_a, lib_b, rule, args, kwargs, sizes, oa, ob
            )

    # 2. Witness reproduction for every CRASH / SILENT_SHAPE / EXCEPTION regime.
    for reg in report.regimes:
        if reg.kind in (DivergenceKind.CRASH, DivergenceKind.SILENT_SHAPE, DivergenceKind.EXCEPTION):
            _assert_witness_reproduces(da, db, rule, args, kwargs, reg)

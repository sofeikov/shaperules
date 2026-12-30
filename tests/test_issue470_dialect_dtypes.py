"""Regression tests for issue #470 dialect, bug-guard, and element-type fixes."""
from __future__ import annotations

import numpy as np
import pytest

import shaperules as sr


@pytest.mark.parametrize("x64", [False, True])
def test_jax_pad_unsigned_narrow_int_non_constant_mode_is_unknown(x64: bool) -> None:
    """Item 2: JAX negates unsigned narrow NumPy integer pad widths in non-constant modes."""
    jax = sr.library("jax", x64=x64)
    for mode in ("reflect", "symmetric", "wrap", "edge"):
        for width in (np.uint8(3), np.uint16(3), np.uint32(3)):
            ans = jax.pad((224, 224), width, mode)
            assert isinstance(ans, sr.Unknown) and "narrow NumPy integer" in ans.reason, (x64, mode, width, ans)
    # Constant mode still answers when result sizes fit the narrow dtype.
    assert jax.pad((224, 224), np.uint8(3), "constant") == sr.Known((230, 230))
    # Negative widths are refused before mode-specific negation.
    refused = jax.pad((224, 224), np.int8(-1), "reflect")
    assert isinstance(refused, sr.Refused) and refused.refusal.kind == "pad-width"


def test_jax_repeat_total_overflow() -> None:
    """jax-3: JAX sums a sequence of repeat counts in the mode's default signed integer dtype."""
    jax32 = sr.library("jax")
    jax64 = sr.library("jax", x64=True)

    # 3 * 10**9 overflows int32 in jax32 but fits int64 in jax64.
    ans32 = jax32.repeat((3,), [10**9] * 3, 0)
    assert isinstance(ans32, sr.Unknown) and "32-bit" in ans32.reason
    assert jax64.repeat((3,), [10**9] * 3, 0) == sr.Known((3_000_000_000,))

    # Exact int32 and int64 boundaries.
    assert jax32.repeat((2,), [2**31 - 1, 0], 0) == sr.Known((2**31 - 1,))
    assert isinstance(jax32.repeat((2,), [2**30, 2**30], 0), sr.Unknown)
    assert isinstance(jax64.repeat((2,), [2**62, 2**62], 0), sr.Unknown)

    # Facts-bounded symbolic total past the default integer bound.
    k = sr.sym("k")
    bounded = jax32.repeat((2,), [k, "k+1"], 0, facts=sr.Facts().at_least("k", 2**30))
    assert isinstance(bounded, sr.Unknown) and "32-bit" in bounded.reason
    # Unbounded symbolic total stays Known.
    assert jax32.repeat((2,), [k, "k+1"], 0) == sr.Known((sr.dim("2*k+1"),))

    # Wrong count length or axis out of range stays Refused.
    assert isinstance(jax32.repeat((2,), [10**9] * 3, 0), sr.Refused)
    assert isinstance(jax32.repeat((3,), [10**9] * 3, 5), sr.Refused)


@pytest.mark.parametrize("x64", [False, True])
def test_jax_slice_step_past_int32_beside_out_of_range_int(x64: bool) -> None:
    """jax-2: JAX refuses a slice step outside signed int32 beside an integer outside its axis bounds."""
    jax = sr.library("jax", x64=x64)
    step = 2**31
    for shape, key, facts in (
        ((3, 4), (9, slice(None, None, step)), None),
        ((3, 4), (-4, slice(None, None, step)), None),
        (("n", 4), (0, slice(None, None, step)), None),
        ((3, 4), (9, slice(None, None, -step - 1)), None),
        ((3, 4), (np.int64(3), slice(None, None, step)), None),
        ((3, 4), (np.int8(-4), slice(None, None, step)), None),
    ):
        ans = jax.index(shape, key, facts=facts)
        assert isinstance(ans, sr.Unknown) and "32-bit" in ans.reason, (x64, shape, key, facts, ans)

    # In-range integers and steps within int32 stay Known.
    assert jax.index((3, 4), (2, slice(None, None, step))) == sr.Known((1,))
    assert jax.index((3, 4), (-3, slice(None, None, step))) == sr.Known((1,))
    assert jax.index(("n", 4), (0, slice(None, None, step)), facts=sr.Facts().at_least("n", 1)) == sr.Known((1,))
    assert jax.index((3, 4), (9, slice(None, None, step - 1))) == sr.Known((1,))

    # 2**31 in jax32 overflows argument check (Refused); in jax64 it is out of range of axis 3 (Unknown).
    if x64:
        ans_big = jax.index((3, 4), (step, slice(None, None, step)))
        assert isinstance(ans_big, sr.Unknown) and "32-bit" in ans_big.reason
    else:
        ans_big = jax.index((3, 4), (step, slice(None, None, step)))
        assert isinstance(ans_big, sr.Refused) and ans_big.refusal.kind == "argument-overflow"


def test_mlx_small_step_near_int32_axis() -> None:
    """mlxstrict-4: MLX small slice steps overflow signed 32-bit length arithmetic on axes near 2**31."""
    mlx = sr.library("mlx")
    b = 2**31
    for shape, key, facts in (
        ((b - 1,), slice(None, None, 2), None),
        ((b - 1,), slice(None, None, -2), None),
        (("n",), slice(None, None, 2), sr.Facts().at_least("n", b - 1)),
        (("n",), slice(None, None, -2), sr.Facts().at_least("n", b - 1)),
        ((b - 1,), slice(None, sr.sym("n"), 2), sr.Facts().at_least("n", b - 1)),
        (("n",), slice(None, -1, 2), sr.Facts().at_least("n", b)),
        (("n",), slice(1, None, 2), sr.Facts().at_least("n", b)),
        (("n",), slice(0, sr.sym("k"), 2), sr.Facts().at_least("n", b - 1).at_least("k", b - 1)),
    ):
        ans = mlx.index(shape, key, facts=facts)
        assert isinstance(ans, sr.Unknown) and "32-bit" in ans.reason, (shape, key, facts, ans)

    # Just below the overflow boundary stays Known.
    assert mlx.index((b - 2,), slice(None, None, 2)) == sr.Known(((b - 2) // 2,))
    assert mlx.index(("n",), slice(1, None, 2), facts=sr.Facts().at_least("n", b - 1)) == sr.Known(
        (sr.dim("n//2"),)
    )
    # Unbounded symbolic axis stays Known.
    assert isinstance(mlx.index(("n",), slice(None, None, 2)), sr.Known)


@pytest.mark.parametrize("name", ["torch", "jax", "mlx"])
@pytest.mark.parametrize("step", [2, -2])
def test_indexing_3_negative_facts_pinned_axis_does_not_raise(name: str, step: int) -> None:
    """indexing-3: a stepped slice of an axis pinned negative by facts must not raise inside _slice_step_overflow."""
    rules = sr.library(name)
    ans = rules.index(("n-1",), slice(None, None, step), facts=sr.Facts().equal("n", 0))
    if name == "torch" and step < 0:
        assert isinstance(ans, sr.Refused) and ans.refusal.kind == "index-negative-step"
    else:
        assert isinstance(ans, (sr.Known, sr.Refused, sr.Unknown))


def test_torch_power_bfloat16_one_complex_is_unknown() -> None:
    """dtypes-1: torch answers `(1+0j) ** bfloat16` and `bfloat16 ** (1+0j)` on one element only."""
    torch = sr.library("torch")
    for op in ("power", "pow"):
        for operator in (False, True):
            for base in ("bfloat16", sr.dtypes.ZeroD("bfloat16")):
                for value in (0j, 1 + 0j):
                    one = torch.ufunc_dtype(op, base, value, operator=operator)
                    many = torch.ufunc_dtypes(op, base, value, operator=operator)
                    assert isinstance(one, sr.Unknown) and "bfloat16" in one.reason
                    assert isinstance(many, sr.Unknown) and "bfloat16" in many.reason
                # (1+0j) ** bfloat16 succeeds at (1,) (bcomplex32) and fails at (0,)/(3,).
                rev = torch.ufunc_dtype(op, 1 + 0j, base, operator=operator)
                rev_many = torch.ufunc_dtypes(op, 1 + 0j, base, operator=operator)
                assert isinstance(rev, sr.Unknown) and "bfloat16" in rev.reason
                assert isinstance(rev_many, sr.Unknown) and "bfloat16" in rev_many.reason
                # 0j ** bfloat16 is already Refused (no-loop).
                rev_zero = torch.ufunc_dtype(op, 0j, base, operator=operator)
                assert isinstance(rev_zero, sr.Refused) and rev_zero.refusal.kind == "no-loop"
    assert torch.ufunc_dtype("power", "bfloat16", 1j).refusal.kind == "no-loop"  # type: ignore[union-attr]


def test_torch_power_likely_refused_when_small_value_is_shortcut() -> None:
    """dtypes-2/3/6: torch `power` likely is Refused when only 0/1 (or 0.0/1.0) succeed."""
    torch = sr.library("torch")
    for dtype in ("uint16", "uint32", "uint64", "complex32", "float8_e4m3fn"):
        for operator in (False, True):
            for args in ((dtype, int), (int, dtype), (sr.dtypes.ZeroD(dtype), int), (int, sr.dtypes.ZeroD(dtype))):
                ans = torch.ufunc_dtype("power", *args, operator=operator)
                assert isinstance(ans, sr.Unknown) and isinstance(ans.likely, sr.Refused), (args, operator, ans)
                assert ans.likely.refusal.kind == "int-value"
    for dtype in ("complex32", "float8_e4m3fn", "float8_e5m2"):
        for operator in (False, True):
            for args in ((dtype, float), (float, dtype)):
                ans = torch.ufunc_dtype("power", *args, operator=operator)
                assert isinstance(ans, sr.Unknown) and isinstance(ans.likely, sr.Refused), (args, operator, ans)
                assert ans.likely.refusal.kind == "int-value"

    # Concrete shortcut values and normal dtypes keep their expected answers.
    assert torch.ufunc_dtype("power", "uint16", 1, operator=True) == sr.Known("uint16")
    assert torch.ufunc_dtype("power", "uint16", 0, operator=True) == sr.Known("uint16")
    assert isinstance(torch.ufunc_dtype("power", "uint16", 2, operator=True), sr.Refused)
    int8_ans = torch.ufunc_dtype("power", "int8", int, operator=True)
    assert isinstance(int8_ans, sr.Unknown) and int8_ans.likely == sr.Known("int8")
    f16_ans = torch.ufunc_dtype("power", "float16", float, operator=True)
    assert isinstance(f16_ans, sr.Unknown) and f16_ans.likely == sr.Known("float16")

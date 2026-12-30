"""Regression tests for issue #470 items in `_slices.py` and `indexing.py`."""
from __future__ import annotations

import numpy as np

import shaperules as sr
from shaperules import Facts, IntArray, Known, Refused, Unknown


def test_torch_symbolic_step_on_empty_axis_and_nonpositive_step() -> None:
    """Issue #470 item 1: torch refuses non-positive steps, even on empty axes."""
    torch = sr.library("torch")

    # Possibly negative step on an empty axis is Unknown under torch (was Known((0,))).
    empty_ambig = torch.index((0,), slice(None, None, sr.dim("2*k-1")))
    assert isinstance(empty_ambig, Unknown)
    assert isinstance(empty_ambig.likely, Known)
    # Also in a tuple key alongside another axis.
    empty_tuple = torch.index((0, 3), (slice(None, None, sr.dim("2*k-1")), slice(None)))
    assert isinstance(empty_tuple, Unknown)
    # NumPy and JAX still prove (0,) when step != 0 on an empty axis.
    assert sr.index((0,), slice(None, None, sr.dim("2*k-1"))) == Known((0,))
    assert sr.library("jax").index((0,), slice(None, None, sr.dim("2*k-1"))) == Known((0,))
    # Proven positive step on an empty axis remains Known((0,)) under torch.
    assert torch.index((0,), slice(None, None, sr.dim("2*k-1")), facts=Facts().at_least("k", 1)) == Known((0,))
    assert torch.index((0,), slice(None, None, sr.dim("k+1"))) == Known((0,))

    # Step proven <= 0 (e.g. `-k`) is Unknown (0 gives slice-step-zero, >=1 gives index-negative-step),
    # and its likely reading is a refusal under torch.
    for shape, key, facts in (
        (("n",), slice(None, None, sr.dim("-k")), None),
        (("n",), (slice(None, None, sr.dim("-k")),), None),
        ((0,), slice(None, None, sr.dim("-k")), None),
        (("n",), slice(None, None, sr.dim("-k")), Facts().at_most("k", 1)),
        (("n",), slice(None, None, sr.dim("1-k")), None),
        (("n", 3), (0, slice(None, None, sr.dim("-k"))), None),
        ((2, 3), (IntArray((2,)), slice(None, None, sr.dim("-k"))), None),
        (("n", "m"), (slice(None, None, sr.dim("2*k-1")), slice(None, None, sr.dim("-p"))), None),
    ):
        ans = torch.index(shape, key, facts=facts)
        assert isinstance(ans, Unknown), (shape, key, facts, ans)
        assert isinstance(ans.likely, Refused), (shape, key, facts, ans)
        assert ans.likely.refusal.kind == "index-negative-step", ans
        assert ans.likely.refusal.raises == "ValueError", ans

    # Pinned values still refuse with the exact kind.
    zero_step = torch.index(("n",), slice(None, None, sr.dim("-k")), facts=Facts().equal("k", 0))
    assert isinstance(zero_step, Refused) and zero_step.refusal.kind == "slice-step-zero"
    neg_step = torch.index(("n",), slice(None, None, sr.dim("-k")), facts=Facts().at_least("k", 1))
    assert isinstance(neg_step, Refused) and neg_step.refusal.kind == "index-negative-step"

    # A step that is positive for large k stays likely Known, not refused.
    pos_large = torch.index(("n",), slice(None, None, sr.dim("2*k-1")))
    assert isinstance(pos_large, Unknown) and isinstance(pos_large.likely, Known)
    k_step = torch.index(("n",), slice(None, None, sr.dim("k")))
    assert isinstance(k_step, Unknown) and isinstance(k_step.likely, Known)

    # An earlier definite refusal still wins over a later `-k` step.
    earlier = torch.index((0, 3), (0, slice(None, None, sr.dim("-k"))))
    assert isinstance(earlier, Refused) and earlier.refusal.kind == "index-out-of-bounds"
    # A `-k` step before a later definite refusal keeps `-k`'s likely refusal.
    before_oob = torch.index((2, 3), (slice(None, None, sr.dim("-k")), 5))
    assert isinstance(before_oob, Unknown) and isinstance(before_oob.likely, Refused)
    assert before_oob.likely.refusal.kind == "index-negative-step"

    # Cases stay accurate under torch (never evaluated against NumPy's negative_step=None).
    assert empty_ambig.cases is not None
    at_zero = empty_ambig.cases.at({"k": 0})
    assert isinstance(at_zero, Refused) and at_zero.refusal.kind == "index-negative-step"
    assert empty_ambig.cases.at({"k": 1}) == Known((0,))
    assert empty_tuple.cases is not None
    at_zero_tuple = empty_tuple.cases.at({"k": 0})
    assert isinstance(at_zero_tuple, Refused) and at_zero_tuple.refusal.kind == "index-negative-step"
    assert empty_tuple.cases.at({"k": 1}) == Known((0, 3))

    for shape, key, pt in (
        (("n",), slice(None, None, sr.dim("-k")), {"n": 3}),
        ((2, 3), (slice(None, None, sr.dim("-k")), slice(None)), {}),
        ((0,), slice(None, None, sr.dim("-k")), {}),
    ):
        ans = torch.index(shape, key)
        assert isinstance(ans, Unknown) and ans.cases is not None, (shape, key, ans)
        c0 = ans.cases.at({**pt, "k": 0})
        c1 = ans.cases.at({**pt, "k": 1})
        assert isinstance(c0, Refused) and c0.refusal.kind == "slice-step-zero", (shape, key, c0)
        assert isinstance(c1, Refused) and c1.refusal.kind == "index-negative-step", (shape, key, c1)

    with_int = torch.index(("n", 3), (0, slice(None, None, sr.dim("-k"))))
    assert isinstance(with_int, Unknown) and with_int.cases is not None
    assert isinstance(with_int.cases.at({"n": 0, "k": 1}), Refused)
    assert with_int.cases.at({"n": 0, "k": 1}).refusal.kind == "index-out-of-bounds"  # type: ignore[union-attr]
    assert with_int.cases.at({"n": 2, "k": 0}).refusal.kind == "slice-step-zero"  # type: ignore[union-attr]
    assert with_int.cases.at({"n": 2, "k": 1}).refusal.kind == "index-negative-step"  # type: ignore[union-attr]

    # Empty axis with `1-k` yields (0,) at k=0, slice-step-zero at k=1, index-negative-step at k>=2.
    one_minus_k = torch.index((0,), slice(None, None, sr.dim("1-k")))
    assert isinstance(one_minus_k, Unknown) and one_minus_k.cases is not None
    assert one_minus_k.cases.at({"k": 0}) == Known((0,))
    assert one_minus_k.cases.at({"k": 1}).refusal.kind == "slice-step-zero"  # type: ignore[union-attr]
    assert one_minus_k.cases.at({"k": 2}).refusal.kind == "index-negative-step"  # type: ignore[union-attr]

    # Non-empty axis with possibly positive step `2*k-1` has no formula, so cases stay None.
    assert pos_large.cases is None


def test_symbolic_step_proof_independent_of_name_order() -> None:
    """Issue #470 slices-2: `ceil(span / step)` does not depend on how names sort alphabetically."""
    for a, b in (("n", "pad"), ("pad", "n"), ("n", "a"), ("n", "z"), ("a", "z"), ("z", "a")):
        f_a = Facts().at_least(a, 1)
        step = sr.dim(f"{a} + {b}")
        assert sr.slice_length(f"2*{a} + {b}", slice(None, None, step), facts=f_a) == Known(2), (a, b)
        assert sr.slice_length(f"3*{a} + 2*{b}", slice(None, None, step), facts=f_a) == Known(3), (a, b)
        assert sr.slice_length(f"{a} + 2*{b} + 1", slice(None, None, step), facts=f_a) == Known(2), (a, b)
        # Non-constant cases remain Unknown for both orderings.
        assert isinstance(
            sr.slice_length(f"2*{a} + 3*{b}", slice(None, None, step), facts=f_a), Unknown
        ), (a, b)

        step_2 = sr.dim(f"{a} + 2*{b}")
        assert sr.slice_length(f"2*{a} + 3*{b}", slice(None, None, step_2), facts=f_a) == Known(2), (a, b)

    # Spot-check against NumPy.
    for n in (1, 2, 5):
        for pad in (0, 1, 3):
            step = n + pad
            assert np.empty(2 * n + pad)[::step].shape == (2,)
            assert np.empty(3 * n + 2 * pad)[::step].shape == (3,)
            assert np.empty(n + 2 * pad + 1)[::step].shape == (2,)
            assert np.empty(2 * n + 3 * pad)[:: n + 2 * pad].shape == (2,)


def test_index_arrays_apart_when_large_have_no_first_size_likely() -> None:
    """Issue #470 indexing-2: `IntArray((n-k,))` and `IntArray((n,))` are not likely the first size."""
    for first, second in (("n-k", "n"), ("n", "n-k"), ("n-k", "2*n"), ("2*n", "n-k")):
        ans = sr.index(("a", "b"), (IntArray((first,)), IntArray((second,))))
        assert isinstance(ans, Unknown), (first, second, ans)
        assert ans.likely is None, (first, second, ans)
        assert ans.doubts[0].kind == "index-broadcast"
        assert ans.doubts[0].likely is None

    # Adding a third unrelated array still leaves likely as None.
    three = sr.index(("a", "b", "c"), (IntArray(("n-k",)), IntArray(("n",)), IntArray(("m",))))
    assert isinstance(three, Unknown) and three.likely is None

    # Two unrelated names still take the first size as before.
    unrelated = sr.index(("a", "b"), (IntArray(("k",)), IntArray(("p",))))
    assert isinstance(unrelated, Unknown) and unrelated.likely == Known((sr.sym("k"),))

    # When facts allow k <= 1, `n-k` and `n` are not treated as apart when large.
    small_k = sr.index(("a", "b"), (IntArray(("n-k",)), IntArray(("n",))), facts=Facts().at_most("k", 1))
    assert isinstance(small_k, Unknown) and small_k.likely == Known((sr.dim("n-k"),))

    # When facts force k >= 1, they remain likely Refused.
    pos_k = sr.index(("a", "b"), (IntArray(("n-k",)), IntArray(("n",))), facts=Facts().at_least("k", 1))
    assert isinstance(pos_k, Unknown) and isinstance(pos_k.likely, Refused)
    assert pos_k.likely.refusal.kind == "index-broadcast"


def test_array_api_strict_slice_bounds_likely_and_reason() -> None:
    """Issue #470 mlxstrict-1 and mlxstrict-2: likely refusal when out of bounds and negated lower bound."""
    strict = sr.library("array-api-strict")

    # Unbounded symbolic bound against fixed or capped axis is likely Refused.
    for shape, sl, facts in (
        ((4,), slice(None, sr.dim("n")), None),
        ((4,), slice(None, sr.dim("n+1")), None),
        ((4,), slice(None, sr.dim("n+4")), None),
        ((4,), slice(sr.dim("n"), None), None),
        ((4,), slice(sr.dim("-n"), None), None),
        ((0,), slice(None, sr.dim("n")), None),
        (("n",), slice(None, sr.dim("2*n")), None),
        (("n",), slice(None, sr.dim("n+k")), None),
        (("n",), slice(None, sr.dim("k")), Facts().at_most("n", 4)),
    ):
        ans = strict.index(shape, sl, facts=facts)
        assert isinstance(ans, Unknown), (shape, sl, facts, ans)
        assert isinstance(ans.likely, Refused), (shape, sl, facts, ans)
        assert ans.likely.refusal.kind == "index-slice-bounds", ans
        assert ans.likely.refusal.raises == "IndexError", ans

    # If the first slice bound is undecided (m on n) and a later one is likely refused (k on 4),
    # the likely refusal still wins.
    mixed = strict.index(("n", 4), (slice(None, sr.dim("m")), slice(None, sr.dim("k"))))
    assert isinstance(mixed, Unknown) and isinstance(mixed.likely, Refused)
    assert mixed.likely.refusal.kind == "index-slice-bounds"

    # Negated lower bound is formatted accurately (never `-n+1` for `-(n+1)`, never `-0` for `0`).
    sym_ans = strict.index(("n+1",), slice(None, sr.dim("m")))
    assert isinstance(sym_ans, Unknown)
    assert "-n-1 to n+1" in sym_ans.reason, sym_ans.reason
    assert "-n+1" not in sym_ans.reason, sym_ans.reason
    assert sym_ans.likely == Known((sr.sym("m"),))

    const_ans = strict.index(("n+1",), slice(None, 5))
    assert isinstance(const_ans, Unknown)
    assert "-n-1 to n+1" in const_ans.reason, const_ans.reason
    assert const_ans.likely == Known((5,))

    zero_ans = strict.index((0,), slice(None, sr.dim("n")))
    assert isinstance(zero_ans, Unknown)
    assert "0 to 0" in zero_ans.reason and "-0 to 0" not in zero_ans.reason, zero_ans.reason

    # Bound within a finite range stays Unknown without falsely claiming refusal.
    bounded = strict.index((4,), slice(None, sr.dim("n")), facts=Facts().at_most("n", 10))
    assert isinstance(bounded, Unknown) and bounded.likely is None
    fits = strict.index((4,), slice(None, sr.dim("n")), facts=Facts().at_most("n", 4))
    assert fits == Known((sr.sym("n"),))

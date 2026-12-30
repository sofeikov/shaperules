"""Regression tests for slice likely readings, reasons, and equality-fact proofs (issue #461)."""
from __future__ import annotations

import numpy as np
import pytest

import shaperules as sr
from shaperules import Facts, Known, Unknown


def _likely_shape(
    size: int | str,
    start: int | str | None,
    stop: int | str | None,
    step: int | None = None,
    *,
    facts: Facts | None = None,
) -> str | None:
    s = slice(
        None if start is None else (start if isinstance(start, int) else sr.dim(start)),
        None if stop is None else (stop if isinstance(stop, int) else sr.dim(stop)),
        step,
    )
    answer = sr.index((size,), s, facts=facts)
    if isinstance(answer, Known):
        return sr.fmt_shape(answer.value)
    assert isinstance(answer, Unknown), answer
    return sr.fmt_shape(answer.likely.value) if isinstance(answer.likely, Known) else None


def test_likely_length_concrete_and_capped_axes_461() -> None:
    """Issue #461 Part 1: concrete and capped axes do not probe named bounds past the axis."""
    # Exact repro cases from issue #461.
    assert _likely_shape(512, "p", "p+t") == "(t,)"
    assert _likely_shape("n", "b", "b+4") == "(4,)"
    assert _likely_shape("n", "b", "b+4", facts=Facts().at_most("n", 4096)) == "(4,)"
    assert _likely_shape("n", None, "b", facts=Facts().equal("n", "h*w")) == "(b,)"

    # Downstream broadcast with likely shape succeeds for positional embedding slicing `x + pe[p:p+t]`.
    pe_slice = sr.index((512, "d"), (slice(sr.dim("p"), sr.dim("p+t")), slice(None)))
    assert isinstance(pe_slice, Unknown) and isinstance(pe_slice.likely, Known)
    assert sr.broadcast(("b", "t", "d"), pe_slice.likely.value) == Known((sr.dim("b"), sr.dim("t"), sr.dim("d")))

    # Concrete axis variants: open ends, negative bounds, strided and backward slices, products.
    assert _likely_shape(768, "k", None) == "(-k+768,)"
    assert _likely_shape(512, None, "k") == "(k,)"
    assert _likely_shape(512, "-p", None) == "(p,)"
    assert _likely_shape(512, None, "-p") == "(-p+512,)"
    assert _likely_shape(512, "-p-t", "-p") == "(t,)"
    assert _likely_shape(512, "-p", "-p-t", -1) == "(t,)"
    assert _likely_shape(512, "p+t", "p", -1) == "(t,)"
    assert _likely_shape(512, "p", "p+t", 2) == "((t+1)//2,)"
    assert _likely_shape(512, "p+t", "p", -2) == "((t+1)//2,)"
    assert _likely_shape(512, "k", None, -1) == "(k+1,)"
    assert _likely_shape(512, None, "k", -1) == "(-k+511,)"
    assert _likely_shape(512, "i*b", "(i+1)*b") == "(b,)"
    assert _likely_shape(512, 5, "k") == "(k-5,)"
    assert _likely_shape(512, "k", 5) == "(0,)"
    assert _likely_shape(512, 30, "k") == "(k-30,)"
    assert _likely_shape(512, "k", 30) == "(0,)"
    assert _likely_shape(512, "k-30", None) == "(-k+542,)"

    # Capped symbolic axis variants, including moderate constants, equality-rewritten, and multi-name axes.
    f_cap = Facts().at_most("n", 4096)
    assert _likely_shape("n", "p", "p+t", facts=f_cap) == "(t,)"
    assert _likely_shape("n", "k", None, facts=f_cap) == "(-k+n,)"
    assert _likely_shape("n", None, "-k", facts=f_cap) == "(-k+n,)"
    assert _likely_shape("n", "b+4", "b", -1, facts=f_cap) == "(4,)"
    assert _likely_shape("n", "m", "k", facts=f_cap.at_most("m", "k")) == "(k-m,)"
    assert _likely_shape("n", 100, "k", facts=f_cap) == "(k-100,)"
    assert _likely_shape("n", "k", 100, facts=f_cap) == "(0,)"
    assert _likely_shape("n", "k-100", None, facts=f_cap) == "(-k+n+100,)"
    assert _likely_shape("n", "b", "b+4", facts=Facts().equal("n", "h*w").at_most("h", 64).at_most("w", 64)) == "(4,)"
    assert _likely_shape("n", None, "b", facts=Facts().equal("n", "h*w").at_most("h", 32)) == "(b,)"
    assert _likely_shape("n", "p", "p+t", facts=Facts().equal("n", "h*w").at_most("n", 512)) == "(t,)"
    assert _likely_shape("n", "b", "b+4", facts=Facts().equal("n", "h*w").at_most("n", 4096)) == "(4,)"
    assert _likely_shape("n", None, "b", facts=Facts().equal("n", "h*w").at_most("n", 4096)) == "(b,)"
    assert _likely_shape("n", "p", "p+t", facts=Facts().equal("n", "h*w").at_least("n", 64).at_most("n", 512)) == "(t,)"
    assert (
        _likely_shape("n - n//2", "p", "p+t", facts=Facts().equal("n", "h*w").at_least("n", 64).at_most("n", 512))
        == "(t,)"
    )
    assert _likely_shape("n", "p", "p+t", facts=Facts().equal("n", "a+b").at_most("n", 512)) == "(t,)"
    assert _likely_shape("n+m", "b", "b+4", facts=Facts().at_most("n", 1000).at_most("m", 1000)) == "(4,)"
    assert _likely_shape("n", "p", "p+t", facts=Facts().equal("n", 512)) == "(t,)"

    # Verify against NumPy at concrete in-bounds sizes.
    for p, t in ((0, 16), (32, 64), (100, 128)):
        assert np.empty(512)[p : p + t].shape == (t,)
        assert np.empty(512)[p + t : p : -1].shape == (t,)
        assert np.empty(512)[-p - t : -p if p > 0 else None].shape == (t,) if p > 0 else True


def test_likely_length_undecided_and_tiny_axes_461() -> None:
    """Incomparable bounds stay None even on concrete or capped axes, and tiny axes still clamp."""
    for size, start, stop, step, facts in [
        (512, "m", "k", None, None),
        (512, "2*m", "k", None, None),
        (512, "m", "k", -1, None),
        (512, "k-m", None, None, None),
        (512, None, "k-m", None, None),
        (512, "m", "k", None, Facts().at_most("m", 500).at_most("k", 500)),
        (512, "k", 200, None, None),
        (512, 200, "k", None, None),
        (512, "p", "p+300", None, None),
        (512, "p", "p+t", None, Facts().at_least("p", 400)),
        (512, "p", "p+t", None, Facts().at_most("p", 300)),
        (512, "p", "q", None, Facts().at_least("p", 400)),
        ("n", "m", "k", None, Facts().at_most("n", 4096)),
        ("n", "a", "b", None, Facts().equal("n", "a+b").at_most("n", 512)),
        ("n+m", "n", "m", None, Facts().at_most("n", 1000).at_most("m", 1000)),
    ]:
        assert _likely_shape(size, start, stop, step, facts=facts) is None, (size, start, stop, step, facts)

    # Tiny axes where no non-0/1 name fits inside still clamp cleanly.
    assert _likely_shape(1, "a", "b") == "(0,)"
    assert _likely_shape(2, "a", "b") == "(0,)"
    assert _likely_shape(2, None, "m") == "(2,)"


def test_likely_length_floor_div_and_mod_bounds_461() -> None:
    """Issue #461 Part 1: floor-div/mod expressions are not probed only at multiples of powers of two."""
    # Repro: x[-(n%8):] must not predict a length longer than the axis `n`.
    ans = sr.index(("n",), slice(sr.dim("8*(n//8)-n"), None))
    assert isinstance(ans, Unknown) and ans.likely == Known((sr.dim("n - 8*(n//8)"),))
    for n in (9, 10, 13, 15, 100, 101):
        assert np.empty(n)[8 * (n // 8) - n :].shape == (n - 8 * (n // 8),)
        assert n - 8 * (n // 8) <= n

    # Same under a power-of-two cap `n <= 4096`, and for [:-(n%8)] and other divisors.
    assert _likely_shape("n", "8*(n//8)-n", None, facts=Facts().at_most("n", 4096)) == "(n-8*(n//8),)"
    assert _likely_shape("n", None, "8*(n//8)-n") == "(8*(n//8),)"
    assert _likely_shape("n", "3*(n//3)-n", None) == "(n-3*(n//3),)"
    assert _likely_shape("n", "8*(n//8)-n", None, facts=Facts().multiple_of("n", 2)) == "(n-8*(n//8),)"

    # 50/50 parity split or sign-crossing shift across residues is undecided (None).
    assert _likely_shape("n", "2*(n//2)-n", None) is None
    assert _likely_shape("n", "8*(n//8)-n+3", None) is None
    assert _likely_shape("n", "8*(n//8)-n", None, facts=Facts().multiple_of("n", 4)) is None

    # When `n % 8 == 0` is proven, `8*(n//8) - n == 0` so the slice is the whole axis `n`.
    assert sr.index(("n",), slice(sr.dim("8*(n//8)-n"), None), facts=Facts().multiple_of("n", 8)) == Known(
        (sr.dim("n"),)
    )


def test_likely_length_multi_hop_facts_461() -> None:
    """Issue #461 Part 1: facts through intermediate names are respected when probing."""
    assert _likely_shape("n", "p", "q", facts=Facts().at_most("p", "m").at_most("m", "q//2+1")) == "(-p+q,)"
    assert _likely_shape("n", "p", "q", facts=Facts().at_most("p", "m+1").at_most("m", "q//2")) == "(-p+q,)"
    assert _likely_shape("n", "p", "q", facts=Facts().at_most("p", "m//2").at_most("m", "q")) == "(-p+q,)"
    assert _likely_shape("n", "p", None, facts=Facts().at_most("n", "m").at_most("m", "p+1")) is None
    assert _likely_shape("n", "p", "q", facts=Facts().equal("k", "p+1").at_most("q", "k")) == "(0,)"
    assert _likely_shape("n", None, "b", facts=Facts().equal("n", "h*w").at_most("n", "b+1")) is None


def test_slice_reasons_are_accurate_461() -> None:
    """Issue #461 Part 1: reasons never claim 0 elements requires a long axis."""
    ans768 = sr.index((768,), slice(sr.dim("k"), None))
    assert isinstance(ans768, Unknown) and ans768.likely == Known((sr.dim("768 - k"),))
    assert "selects 0" not in ans768.reason
    assert "-k+768" in ans768.reason and "is long enough" in ans768.reason

    for shape, item, facts in [
        ((1,), slice(sr.dim("a"), sr.dim("b")), None),
        (("n",), slice(sr.dim("k"), 5), None),
        ((4,), slice(sr.dim("n"), sr.dim("k")), Facts().at_most("k", 1)),
    ]:
        ans = sr.index(shape, item, facts=facts)
        assert isinstance(ans, Unknown) and ans.likely == Known((0,)), (shape, item, ans)
        assert "is long enough" not in ans.reason, ans.reason
        assert "selects 0" in ans.reason, ans.reason

    mod_ans = sr.index(("n",), slice(sr.dim("8*(n//8)-n"), None))
    assert isinstance(mod_ans, Unknown)
    assert "is long enough" not in mod_ans.reason, mod_ans.reason


def test_equality_facts_preserve_exact_slice_lengths_and_proofs_461() -> None:
    """Issue #461 Part 2: equality facts do not break cancellation between axis size and slice bounds."""
    minus_n = sr.dims.neg(sr.dim("n"))
    facts = Facts().equal("n", "h*w").at_least("n", 1)

    # Repro 1 & 2: x[:, :-n] on (b, n+k, d) with n == h*w, n >= 1 stays (b, k, d) and broadcasts with (b, k, d).
    got = sr.index(("b", "n+k", "d"), (slice(None), slice(None, minus_n)), facts=facts)
    assert got == Known((sr.dim("b"), sr.dim("k"), sr.dim("d")))
    assert sr.fmt_shape(got.unwrap()) == "(b, k, d)"
    assert sr.broadcast(got.unwrap(), ("b", "k", "d")) == Known((sr.dim("b"), sr.dim("k"), sr.dim("d")))

    # Repro 3: x[:-n] on (n+k,) with n == h*w and k <= n remains Known((k,)).
    got_le = sr.index(("n+k",), slice(None, minus_n), facts=Facts().equal("n", "h*w").at_most("k", "n"))
    assert got_le == Known((sr.dim("k"),))

    # Repro 4: slice_length("n", slice(n, k), facts=n == m) remains Known(0).
    assert sr.slice_length("n", slice(sr.dim("n"), sr.dim("k")), facts=Facts().equal("n", "m")) == Known(0)

    # Symmetric cases where the size and bound use opposite sides of the equality.
    assert sr.slice_length("n", slice(sr.dim("m"), sr.dim("k")), facts=Facts().equal("n", "m")) == Known(0)
    assert sr.slice_length("h*w", slice(None, minus_n), facts=facts) == Known(0)
    got_sym = sr.index(("b", "h*w+k", "d"), (slice(None), slice(None, minus_n)), facts=facts)
    assert got_sym == Known((sr.dim("b"), sr.dim("k"), sr.dim("d")))
    got_sym_le = sr.index(("h*w+k",), slice(None, minus_n), facts=Facts().equal("n", "h*w").at_most("k", "n"))
    assert got_sym_le == Known((sr.dim("k"),))
    assert sr.slice_length("n", slice(sr.dim("a - c"), sr.dim("b - c")), facts=Facts().equal("a", "b")) == Known(0)

    # Layout indexing also preserves the simplified shape and offset.
    lay = sr.layout.c_order(("b", "n+k", "d"))
    lay_got = sr.layout.index(lay, (slice(None), slice(None, minus_n)), facts=facts)
    assert isinstance(lay_got, Known)
    assert lay_got.value.shape == (sr.dim("b"), sr.dim("k"), sr.dim("d"))

    # Facts-pinned steps from #454 continue to work alongside non-int equalities.
    assert sr.index(("n",), slice(None, None, sr.dim("k")), facts=Facts().equal("k", 2).equal("n", "h*w")) == Known(
        (sr.dim("(n + 1)//2"),)
    )
    assert sr.index(
        ("n",), slice(None, None, sr.dims.sub("a", "b")), facts=Facts().equal("a", sr.dims.add("b", 2))
    ) == Known((sr.dim("(n + 1)//2"),))
    with pytest.raises(ValueError, match="slice step cannot be zero"):
        sr.slice_length("n", slice(None, None, sr.dim("k")), facts=Facts().equal("k", 0))

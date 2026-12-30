"""Regression tests for GitHub issue #470 (forms, dims, SMT, layout, and metamorphic budget)."""
from __future__ import annotations

import subprocess
import sys

import pytest

import shaperules as sr
from shaperules import _points, _smt, cases, dims, forms, layout
from shaperules._context import _LAYOUT_Z3_COST, LAYOUT_BUDGET, LayoutBudget, RanOut

# --- smt-3 ----------------------------------------------------------------------------------------------------


def test_smt_disables_z3_ctrl_c_handler() -> None:
    """Z3 must not swallow SIGINT and cache the canceled search as undecided."""
    assert _smt._BASE.get("ctrl_c") is False
    if "ctrl_c" in _smt._known_params():
        z3, ctx = _smt._z3()
        solver = _smt._new_solver(z3, ctx, _smt.DEFAULT_RLIMIT)
        # No error and handler remains Python's default int handler.
        assert solver is not None


def test_smt_sigint_raises_keyboard_interrupt_in_subprocess() -> None:
    """A SIGINT delivered while Z3 runs must raise KeyboardInterrupt rather than returning None."""
    script = (
        "import os, signal, threading, time\n"
        "from shaperules import _smt\n"
        "z3, ctx = _smt._z3()\n"
        "solver = _smt._new_solver(z3, ctx, 5_000_000)\n"
        "a, b, c, d = z3.Ints('a b c d', ctx=ctx)\n"
        "solver.add(a >= 2, b >= 2, c >= 2, d >= 2, "
        "a*b + c*d == 1234567, a*c + b*d == 2345678, a*d + b*c == 3456789)\n"
        "def send():\n"
        "    time.sleep(0.05)\n"
        "    os.kill(os.getpid(), signal.SIGINT)\n"
        "threading.Thread(target=send, daemon=True).start()\n"
        "try:\n"
        "    verdict = _smt._check(solver, z3)\n"
        "except KeyboardInterrupt:\n"
        "    print('KEYBOARD_INTERRUPT')\n"
        "else:\n"
        "    print('SWALLOWED', verdict)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    assert "KEYBOARD_INTERRUPT" in proc.stdout


def test_smt_keyboard_interrupt_not_cached() -> None:
    """If KeyboardInterrupt interrupts a query, subsequent calls must re-run instead of reading a cached miss."""
    _smt._prove_poly_cached.cache_clear()
    expr = forms.sub(forms.add(forms.scale(forms.atom("a"), 2), forms.scale(forms.atom("b"), 3)), forms.const(1))
    orig_check = _smt._check
    calls = 0

    def interrupt_once(solver: object, z3: object, assumed: object = ()) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt
        return orig_check(solver, z3, assumed)  # type: ignore[arg-type]

    _smt._check = interrupt_once  # type: ignore[assignment]
    try:
        with pytest.raises(KeyboardInterrupt):
            _smt.prove_poly((), expr, "!=", 0)
        assert _smt.prove_poly((), expr, "!=", 0) is True
        assert calls >= 2
    finally:
        _smt._check = orig_check
        _smt._prove_poly_cached.cache_clear()


# --- forms-4 --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "+" * 10_000 + "n",
        "-" * 10_000 + "n",
        "(" * 1_000 + "n" + ")" * 1_000,
    ],
)
def test_dim_many_signs_raises_value_error(text: str) -> None:
    """Parser stack overflows in `ast.parse` must raise ValueError, not MemoryError."""
    with pytest.raises(ValueError):
        dims.dim(text)


# --- forms-5 --------------------------------------------------------------------------------------------------


def test_prove_poly_canonicalizes_eq_sign() -> None:
    """`a - b == 0` / `!= 0` and `b - a == 0` / `!= 0` share one canonical sign and cache entry."""
    _smt._prove_poly_cached.cache_clear()
    a = dims.dim("2*x + 3*y")
    b = forms.const(1)
    assert isinstance(a, forms.PolyForm)
    diff_ab = forms.sub(a, b)
    diff_ba = forms.sub(b, a)
    assert _smt._canonical_eq_sign(diff_ab, "!=", 0) == _smt._canonical_eq_sign(diff_ba, "!=", 0)
    assert _smt._canonical_eq_sign(diff_ab, "==", 0) == _smt._canonical_eq_sign(diff_ba, "==", 0)
    assert _smt.prove_poly((), diff_ab, "!=", 0) is True
    hits_before = _smt._prove_poly_cached.cache_info().hits
    assert _smt.prove_poly((), diff_ba, "!=", 0) is True
    assert _smt._prove_poly_cached.cache_info().hits == hits_before + 1
    assert dims.unequal(a, b) is True
    assert dims.unequal(b, a) is True


# --- forms-2 --------------------------------------------------------------------------------------------------


def test_unequal_matches_for_facts_none_and_empty_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    """`dims.unequal(a, b, None)` and `dims.unequal(a, b, Facts())` agree even when `a - b` exceeds MAX_TERMS."""
    monkeypatch.setattr(_smt, "_MAX_BITS", 100)
    c = 2**150
    a = forms.add(
        forms.const(1),
        forms.scale(forms.sub(forms.scale(forms.floor_div(forms.atom("x"), 2), 3), forms.scale(forms.atom("x"), 2)), c),
    )
    b = forms.add(
        forms.const(2),
        forms.scale(forms.sub(forms.scale(forms.atom("y"), 2), forms.scale(forms.floor_div(forms.atom("y"), 2), 3)), c),
    )
    for i in range(18):
        xi, zi = forms.atom(f"x{i}"), forms.atom(f"z{i}")
        yi, wi = forms.atom(f"y{i}"), forms.atom(f"w{i}")
        a = forms.add(
            a, forms.sub(forms.scale(forms.floor_div(forms.add(xi, zi), 2), 3), forms.scale(forms.add(xi, zi), 2))
        )
        b = forms.add(
            b, forms.sub(forms.scale(forms.add(yi, wi), 2), forms.scale(forms.floor_div(forms.add(yi, wi), 2), 3))
        )
    assert len(a.terms) <= forms.MAX_TERMS and len(b.terms) <= forms.MAX_TERMS
    assert forms.upper_bound(a) == 1 and forms.lower_bound(b) == 2
    assert dims.unequal(a, b, None) is True
    assert dims.unequal(a, b, sr.Facts()) is True
    assert dims.unequal(b, a, None) is True
    assert dims.unequal(b, a, sr.Facts()) is True


# --- layout-1 -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "strides", "facts"),
    [
        (("n", 3), (1, 1), sr.Facts().at_most("n", 1)),
        (("n", "m"), (10, 1), sr.Facts().at_most("n", 1)),
        ((3, "n"), (1, 1), sr.Facts().at_most("n", 1)),
        ((3, "n"), (1, "s"), sr.Facts().at_most("n", 1)),
        (("n", "n"), (10, 1), sr.Facts().at_most("n", 1)),
    ],
)
def test_c_contiguous_axis_at_most_one(
    shape: tuple[object, ...], strides: tuple[object, ...], facts: sr.Facts
) -> None:
    """An axis proven at most 1 is either empty (C-contiguous) or singleton (ignored)."""
    lay = sr.Layout(shape, strides)  # type: ignore[arg-type]
    assert layout.c_contiguous(lay, facts=facts) == sr.Known(True)
    assert layout.f_contiguous(sr.Layout(shape[::-1], strides[::-1]), facts=facts) == sr.Known(True)  # type: ignore[arg-type]
    assert sr.facts._given(facts, layout._in_c_order, lay.shape, lay.strides) is True


def test_c_contiguous_axis_at_most_one_with_broken_other_axis() -> None:
    """When another axis breaks contiguity, `n <= 1` stays Unknown with likely=False (true only at n=0)."""
    lay = sr.Layout((4, "n"), (10, 1))
    ans = layout.c_contiguous(lay, facts=sr.Facts().at_most("n", 1))
    assert isinstance(ans, sr.Unknown)
    assert ans.likely == sr.Known(False)


# --- metamorphic-1 --------------------------------------------------------------------------------------------


def test_stated_with_charges_same_layout_budget_cold_and_warm() -> None:
    """`cases._stated_with` must debit `LAYOUT_BUDGET` identically on a cache miss and a cache hit."""
    for mod in (_smt, _points, cases):
        for name in dir(mod):
            obj = getattr(mod, name)
            if hasattr(obj, "cache_clear"):
                obj.cache_clear()
    cond = cases.compare("a*b", "==", "c")
    empty = sr.Facts()

    cold = LayoutBudget(100, "ran out")
    tok = LAYOUT_BUDGET.set(cold)
    try:
        r_cold = cases._stated_with(cond, empty)
    finally:
        LAYOUT_BUDGET.reset(tok)

    warm = LayoutBudget(100, "ran out")
    tok = LAYOUT_BUDGET.set(warm)
    try:
        r_warm = cases._stated_with(cond, empty)
    finally:
        LAYOUT_BUDGET.reset(tok)

    assert r_cold == r_warm
    assert 100 - cold.left == _LAYOUT_Z3_COST
    assert 100 - warm.left == _LAYOUT_Z3_COST

    # With budget smaller than `_LAYOUT_Z3_COST`, warm hit must raise `RanOut` just like a cold miss.
    tight = LayoutBudget(_LAYOUT_Z3_COST - 1, "ran out")
    tok = LAYOUT_BUDGET.set(tight)
    try:
        with pytest.raises(RanOut, match="ran out"):
            cases._stated_with(cond, empty)
    finally:
        LAYOUT_BUDGET.reset(tok)


def test_stated_with_cold_miss_respects_tight_parent_budget_without_running_z3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cold `_stated_with` miss must stop on an exhausted or tight parent `LayoutBudget` before running Z3."""
    for mod in (_smt, _points, cases):
        for name in dir(mod):
            obj = getattr(mod, name)
            if hasattr(obj, "cache_clear"):
                obj.cache_clear()
    cond = cases.compare("a*b", "==", "c")
    empty = sr.Facts()

    orig_unique = _smt._unique_from_stated_cached
    z3_calls = 0

    def spy_unique(*args: object) -> object:
        nonlocal z3_calls
        z3_calls += 1
        return orig_unique(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(_smt, "_unique_from_stated_cached", spy_unique)

    # Tight parent budget stops immediately before Z3 runs and does not poison the cache.
    tight = LayoutBudget(_LAYOUT_Z3_COST - 1, "ran out")
    tok = LAYOUT_BUDGET.set(tight)
    try:
        with pytest.raises(RanOut, match="ran out"):
            cases._stated_with(cond, empty)
    finally:
        LAYOUT_BUDGET.reset(tok)
    assert z3_calls == 0

    # Exhausted parent budget also stops before Z3 runs.
    exhausted = LayoutBudget(0, "already spent")
    with pytest.raises(RanOut, match="already spent"):
        exhausted.take(1)
    assert exhausted.exhausted()
    tok = LAYOUT_BUDGET.set(exhausted)
    try:
        with pytest.raises(RanOut, match="already spent"):
            cases._stated_with(cond, empty)
    finally:
        LAYOUT_BUDGET.reset(tok)
    assert z3_calls == 0

    # A subsequent cold miss with room runs Z3 once and charges `_LAYOUT_Z3_COST` without double-charging.
    roomy = LayoutBudget(100, "ran out")
    tok = LAYOUT_BUDGET.set(roomy)
    try:
        res_cold = cases._stated_with(cond, empty)
    finally:
        LAYOUT_BUDGET.reset(tok)
    assert z3_calls >= 1
    assert 100 - roomy.left == _LAYOUT_Z3_COST

    # Light mode (`_CHECK_UNIQUE=False`) uses its own cache entry and charges nothing.
    calls_before = z3_calls
    light_budget = LayoutBudget(100, "ran out")
    tok_b = LAYOUT_BUDGET.set(light_budget)
    tok_u = sr.facts._CHECK_UNIQUE.set(False)
    try:
        res_light = cases._stated_with(cond, empty)
    finally:
        sr.facts._CHECK_UNIQUE.reset(tok_u)
        LAYOUT_BUDGET.reset(tok_b)
    assert res_light == res_cold
    assert z3_calls == calls_before
    assert light_budget.left == 100


def test_stated_with_warmed_without_budget_still_charges_under_budget() -> None:
    """Warming `_stated_with` when no `LAYOUT_BUDGET` is active must still record and replay its Z3 cost."""
    for mod in (_smt, _points, cases):
        for name in dir(mod):
            obj = getattr(mod, name)
            if hasattr(obj, "cache_clear"):
                obj.cache_clear()
    cond = cases.compare("a*b", "==", "c")
    empty = sr.Facts()

    assert LAYOUT_BUDGET.get() is None
    cases._stated_with(cond, empty)

    budget = LayoutBudget(100, "ran out")
    tok = LAYOUT_BUDGET.set(budget)
    try:
        cases._stated_with(cond, empty)
    finally:
        LAYOUT_BUDGET.reset(tok)
    assert 100 - budget.left == _LAYOUT_Z3_COST

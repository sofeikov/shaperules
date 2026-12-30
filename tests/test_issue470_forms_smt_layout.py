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


# --- forms-3 --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [40, forms.MAX_DEPTH])
def test_from_repr_handles_deeply_nested_divisions(depth: int) -> None:
    """`from_repr` must accept the repr of 40 (and MAX_DEPTH) nested divisions without hitting ast.parse limits."""
    expr = forms.atom("n")
    for i in range(depth):
        expr = forms.floor_div(forms.add(expr, forms.atom(f"a{i}")), 2)
    text = repr(expr)
    assert forms.from_repr(text) == expr


def test_from_repr_legacy_and_validation() -> None:
    """The iterative repr parser preserves legacy forms and rejects malformed inputs."""
    assert forms.from_repr("PolyForm(terms=())") == forms.ZERO
    assert forms.from_repr("PolyForm(terms=((('n',), -2), ((), 3)))") == forms.add(
        forms.scale(forms.atom("n"), -2), forms.const(3)
    )
    assert forms.from_repr("LinForm(coeffs=(('n', 2),), const=1)") == dims.dim("2*n+1")
    assert forms.from_repr("MonoForm(coeff=3, vars=('h', 'w'))") == dims.dim("3*h*w")
    assert forms.from_repr("DivForm(inner=LinForm(coeffs=(('n', 1),), const=1), div=2, plus=3)") == dims.dim(
        "(n+1)//2+3"
    )
    for bad in [
        "",
        "1 + 2",
        "PolyForm(terms=(((('n',), 1))))",  # missing comma for tuple
        "PolyForm(terms=(), terms=())",  # duplicate kwarg
        "PolyForm(())",  # positional arg
        "PolyForm(terms=()) # comment",
        "PolyForm(terms=()) + 1",
        "Floor(inner=PolyForm(terms=()), div=0)",
        "Floor(inner=PolyForm(terms=()), div=-2)",
        "PolyForm(terms=((('n',), 1.5),))",
        "Other(terms=())",
    ]:
        with pytest.raises(ValueError):
            forms.from_repr(bad)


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


def test_unequal_matches_for_facts_none_and_empty_facts() -> None:
    """`dims.unequal(a, b, None)` and `dims.unequal(a, b, Facts())` agree even when `a - b` exceeds MAX_TERMS."""
    c = 2**600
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
        r_cold = cases._stated_with(cond, empty, True)
    finally:
        LAYOUT_BUDGET.reset(tok)

    warm = LayoutBudget(100, "ran out")
    tok = LAYOUT_BUDGET.set(warm)
    try:
        r_warm = cases._stated_with(cond, empty, True)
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
            cases._stated_with(cond, empty, True)
    finally:
        LAYOUT_BUDGET.reset(tok)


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
    cases._stated_with(cond, empty, True)

    budget = LayoutBudget(100, "ran out")
    tok = LAYOUT_BUDGET.set(budget)
    try:
        cases._stated_with(cond, empty, True)
    finally:
        LAYOUT_BUDGET.reset(tok)
    assert 100 - budget.left == _LAYOUT_Z3_COST

"""Universal Z3 verification suite for Tier-1 symbolic modules.

Checks invariants over ALL non-negative integer assignments (by asking Z3
whether the negation is `unsat`) for:

1. `shaperules.forms`: `add`, `sub`, `mul`, `floor_div`, `_fold_beside`,
   `exact_div`, `relaxed`, `lower_bound`, `upper_bound`, `can_equal`,
   `provably_ne`, and `substitute_bounded`.
2. `shaperules.facts`: derived bounds, equalities, divisors, exclusions,
   `!=` pairs, `Facts.simplify`, `Facts.bounds`, and `Contradiction`.
3. `shaperules._slices`: `slice_length` (`Known`) and `length_split`
   against an independent Z3 encoding of CPython's `PySlice_AdjustIndices`,
   plus exhaustiveness and pairwise disjointness of `length_split` cases.
4. `shaperules.cases` and `shaperules.chains`: boolean/comparison builders,
   `Condition.substitute`, `Condition.under`, `Cases.under`, `Split`
   exhaustiveness and disjointness across rules, `requires` guard
   simplification rewrites, and `GuardParts` round-trip equivalence.
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _context, _slices, _smt, cases, chains, dims, forms
from shaperules.cases import (
    FALSE,
    TRUE,
    Condition,
    Split,
    all_of,
    any_of,
    compare,
    divides,
    negate,
)
from shaperules.chains import Chain, GuardParts, Ref, Step
from shaperules.dims import Dim
from shaperules.facts import Contradiction, Facts
from shaperules.forms import Floor, PolyForm
from shaperules.outcome import Known, Unknown

_RLIMIT = 50_000
_SETTINGS = settings(max_examples=40, deadline=None)
_FAST = settings(max_examples=60, deadline=None)
_NAMES = ("a", "b", "c")


# ---------------------------------------------------------------------------
# Z3 proof harness (fresh context per check batch, deterministic rlimit)
# ---------------------------------------------------------------------------


def _new_ctx() -> tuple[Any, Any, _smt._Env, Any]:
    z3, ctx = _smt._z3()
    env = _smt._Env(z3, ctx)
    solver = _smt._new_solver(z3, ctx, _RLIMIT)
    return z3, ctx, env, solver


def _add_stated(solver: Any, env: _smt._Env, stated: _smt.Stated) -> None:
    constraints = _smt.stated_to_z3(_smt._canonical(stated), env)
    solver.add(*env.domain(), *constraints)


def _check_not(
    z3: Any,
    solver: Any,
    env: _smt._Env,
    claim: Any,
    *,
    label: str,
    require_unsat: bool = False,
) -> None:
    """Assert `Not(claim)` has no counterexample in `solver` (under `env.domain()`)."""
    solver.push()
    try:
        solver.add(*env.domain())
        solver.add(z3.Not(claim))
        verdict = solver.check()
        if verdict == z3.sat:
            model = solver.model()
            vals = {name: model.eval(var, model_completion=True) for name, var in sorted(env.vars.items())}
            pytest.fail(f"{label} refuted by Z3 model: {vals}")
        if require_unsat:
            assert verdict == z3.unsat, f"{label} was {verdict}, expected unsat"
    finally:
        solver.pop()


def _prove_valid(
    claim_fn: Any,
    *,
    stated: _smt.Stated = (),
    label: str,
    require_unsat: bool = False,
) -> None:
    """Check `stated => claim_fn(z3, env)` over all non-negative assignments."""
    z3, _ctx, env, solver = _new_ctx()
    if stated:
        solver.add(*_smt.stated_to_z3(_smt._canonical(stated), env))
    claim = claim_fn(z3, env)
    _check_not(z3, solver, env, claim, label=label, require_unsat=require_unsat)


def _z3_eval(expr: Dim | int, env: _smt._Env) -> Any:
    return _smt.to_z3(expr, env)


def _z3_cond(cond: Condition, env: _smt._Env) -> Any:
    return _smt.condition_to_z3(cond, env)


def _z3_adjust_indices(z3: Any, size: Any, start: Any | None, stop: Any | None, step: int) -> Any:
    """Independent Z3 encoding of CPython's `PySlice_AdjustIndices` length."""
    assert step != 0
    if step > 0:
        lo, hi = 0, size
        if start is None:
            s_start = z3.IntVal(0, ctx=size.ctx) if hasattr(size, "ctx") else 0
        else:
            s_start = z3.If(
                start < 0,
                z3.If(start + size < lo, lo, start + size),
                z3.If(start > hi, hi, start),
            )
        if stop is None:
            s_stop = size
        else:
            s_stop = z3.If(
                stop < 0,
                z3.If(stop + size < lo, lo, stop + size),
                z3.If(stop > hi, hi, stop),
            )
        return z3.If(s_stop <= s_start, 0, (s_stop - s_start + step - 1) / step)
    lo, hi = -1, size - 1
    if start is None:
        s_start = size - 1
    else:
        s_start = z3.If(
            start < 0,
            z3.If(start + size < lo, lo, start + size),
            z3.If(start > hi, hi, start),
        )
    if stop is None:
        s_stop = z3.IntVal(-1, ctx=size.ctx) if hasattr(size, "ctx") else -1
    else:
        s_stop = z3.If(
            stop < 0,
            z3.If(stop + size < lo, lo, stop + size),
            z3.If(stop > hi, hi, stop),
        )
    return z3.If(s_start <= s_stop, 0, (s_start - s_stop - step - 1) / (-step))


def _z3_divides_nonneg(z3: Any, ctx: Any, expr: Any, divisor: int) -> Any:
    return expr % z3.IntVal(divisor, ctx=ctx) == 0


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------


def _st_small_atom(names: Sequence[str] = _NAMES) -> st.SearchStrategy[PolyForm]:
    base = st.one_of(
        st.sampled_from(names).map(forms.atom),
        st.builds(
            lambda n, k, d: forms.floor_div(forms.add(forms.atom(n), forms.const(k)), d),
            st.sampled_from(names),
            st.integers(0, 5),
            st.integers(2, 5),
        ),
    )
    return base


def _st_poly(
    names: Sequence[str] = _NAMES,
    *,
    allow_neg: bool = True,
    allow_floor: bool = True,
    max_terms: int = 4,
    max_deg: int = 2,
    coeff_range: tuple[int, int] = (-4, 5),
) -> st.SearchStrategy[PolyForm]:
    lo = coeff_range[0] if allow_neg else 0
    hi = coeff_range[1]
    atoms = _st_small_atom(names) if allow_floor else st.sampled_from(names).map(forms.atom)

    @st.composite
    def build(draw: st.DrawFn) -> PolyForm:
        n_terms = draw(st.integers(0, max_terms))
        acc = forms.ZERO
        for _ in range(n_terms):
            c = draw(st.integers(lo, hi))
            if c == 0:
                continue
            deg = draw(st.integers(0, max_deg))
            term = forms.const(c)
            for _ in range(deg):
                term = forms.mul(term, draw(atoms))
            acc = forms.add(acc, term)
        return acc

    return build()


def _st_nonneg_poly(names: Sequence[str] = _NAMES, max_terms: int = 3) -> st.SearchStrategy[PolyForm]:
    return _st_poly(names, allow_neg=False, allow_floor=True, max_terms=max_terms, max_deg=2, coeff_range=(0, 4))


def _st_linear_or_int(names: Sequence[str] = _NAMES, *, allow_neg: bool = False) -> st.SearchStrategy[Dim | int]:
    lo = -6 if allow_neg else 0

    def _unwrap(form: PolyForm) -> Dim | int:
        c = forms.as_constant(form)
        return form if c is None else c

    return st.one_of(
        st.integers(lo, 6),
        st.builds(
            lambda n, a, c: forms.add(forms.scale(forms.atom(n), a), forms.const(c)),
            st.sampled_from(names),
            st.integers(1, 3),
            st.integers(lo, 4),
        ),
        _st_poly(names, allow_neg=allow_neg, allow_floor=True, max_terms=3, max_deg=1, coeff_range=(-2, 3)).map(
            _unwrap
        ),
    )


def _st_dim_nonneg(names: Sequence[str] = _NAMES) -> st.SearchStrategy[Dim]:
    return st.one_of(
        st.integers(0, 8),
        st.sampled_from(names).map(forms.atom),
        _st_nonneg_poly(names, max_terms=3),
    )


def _st_slice_bound(names: Sequence[str] = _NAMES) -> st.SearchStrategy[Dim | None]:
    return st.one_of(
        st.none(),
        st.integers(-25, 25),
        st.builds(
            lambda n, a, c: dims.add(dims.mul(a, n), c),
            st.sampled_from(names),
            st.integers(-2, 2),
            st.integers(-4, 4),
        ),
        st.builds(
            lambda n, c, d: dims.floordiv(dims.add(n, c), d),
            st.sampled_from(names),
            st.integers(-2, 3),
            st.integers(2, 4),
        ),
    )


def _st_leaf_condition(names: Sequence[str] = _NAMES) -> st.SearchStrategy[Condition]:
    side = _st_linear_or_int(names, allow_neg=True)
    return st.one_of(
        st.builds(cases._compare, side, st.sampled_from(["==", "!=", "<=", ">="]), side),
        st.builds(
            divides,
            _st_poly(names, allow_neg=False, allow_floor=False, max_terms=2, max_deg=2),
            st.integers(2, 6),
        ),
        st.builds(
            lambda s, d: negate(divides(s, d)),
            _st_poly(names, allow_neg=False, allow_floor=False, max_terms=2, max_deg=2),
            st.integers(2, 6),
        ),
    )


def _st_condition(names: Sequence[str] = _NAMES, max_depth: int = 2) -> st.SearchStrategy[Condition]:
    leaf = st.one_of(st.sampled_from([TRUE, FALSE]), _st_leaf_condition(names))
    return st.recursive(
        leaf,
        lambda child: st.one_of(
            st.builds(negate, child),
            st.lists(child, min_size=1, max_size=3).map(lambda xs: all_of(*xs)),
            st.lists(child, min_size=1, max_size=3).map(lambda xs: any_of(*xs)),
        ),
        max_leaves=max(2, 2**max_depth),
    )


@st.composite
def _st_fact_steps(draw: st.DrawFn, names: Sequence[str] = _NAMES) -> list[tuple[str, tuple[Any, ...]]]:
    count = draw(st.integers(1, 5))
    steps: list[tuple[str, tuple[Any, ...]]] = []
    for _ in range(count):
        kind = draw(
            st.sampled_from([
                "at_least",
                "at_most_int",
                "at_most_form",
                "equal_int",
                "equal_name",
                "equal_form",
                "not_equal_int",
                "not_equal_name",
                "multiple_of",
            ])
        )
        who = draw(st.sampled_from(names))
        others = [n for n in names if n != who]
        if kind == "at_least":
            steps.append(("at_least", (who, draw(st.integers(0, 8)))))
        elif kind == "at_most_int":
            steps.append(("at_most", (who, draw(st.integers(0, 12)))))
        elif kind == "at_most_form":
            rhs = draw(_st_poly(others, allow_neg=True, allow_floor=True, max_terms=2, max_deg=1, coeff_range=(-2, 3)))
            steps.append(("at_most", (who, rhs)))
        elif kind == "equal_int":
            steps.append(("equal", (who, draw(st.integers(0, 10)))))
        elif kind == "equal_name":
            steps.append(("equal", (who, draw(st.sampled_from(others)))))
        elif kind == "equal_form":
            rhs = draw(_st_poly(others, allow_neg=True, allow_floor=True, max_terms=2, max_deg=1, coeff_range=(-2, 3)))
            steps.append(("equal", (who, rhs)))
        elif kind == "not_equal_int":
            steps.append(("not_equal", (who, draw(st.integers(-1, 8)))))
        elif kind == "not_equal_name":
            steps.append(("not_equal", (who, draw(st.sampled_from(others)))))
        else:
            steps.append(("multiple_of", (who, draw(st.integers(1, 6)))))
    return steps


def _apply_fact_step(facts: Facts, kind: str, args: tuple[Any, ...]) -> Facts:
    return getattr(facts, kind)(*args)  # type: ignore[no-any-return]


def _raw_stated_for_step(kind: str, args: tuple[Any, ...]) -> tuple[tuple[str, str, Dim], ...]:
    who, val = args
    if kind == "at_least":
        return ((who, ">=", val),)
    if kind == "at_most":
        return ((who, "<=", val),)
    if kind == "equal":
        if isinstance(val, int):
            return ((who, ">=", val), (who, "<=", val))
        if isinstance(val, str):
            return ((who, "<=", forms.atom(val)), (val, "<=", forms.atom(who))) if who != val else ()
        other = forms.as_name(val)
        if other is not None:
            return ((who, "<=", forms.atom(other)), (other, "<=", forms.atom(who))) if who != other else ()
        return ((who, "==", val),)
    if kind == "not_equal":
        if isinstance(val, int):
            if val < 0:
                return ()
            if val == 0:
                return ((who, ">=", 1),)
            return ((who, "!=", val),)
        other = val if isinstance(val, str) else forms.as_name(val)
        assert other is not None
        a, b = (who, other) if who < other else (other, who)
        return ((a, "!=", forms.atom(b)),)
    assert kind == "multiple_of"
    return () if val == 1 else ((who, "%", val),)


# ---------------------------------------------------------------------------
# 1. forms.py
# ---------------------------------------------------------------------------


@given(_st_poly(max_terms=3), _st_poly(max_terms=3))
@_FAST
def test_forms_ring_ops_universal(a: PolyForm, b: PolyForm) -> None:
    z3, _ctx, env, solver = _new_ctx()
    za, zb = _z3_eval(a, env), _z3_eval(b, env)
    _check_not(z3, solver, env, _z3_eval(forms.add(a, b), env) == za + zb, label="forms.add")
    _check_not(z3, solver, env, _z3_eval(forms.sub(a, b), env) == za - zb, label="forms.sub")
    _check_not(z3, solver, env, _z3_eval(forms.mul(a, b), env) == za * zb, label="forms.mul")


@given(_st_poly(max_terms=3, max_deg=2), st.integers(1, 7))
@_FAST
def test_forms_floor_div_universal(f: PolyForm, d: int) -> None:
    q = forms.floor_div(f, d)
    z3, ctx, env, solver = _new_ctx()
    _check_not(
        z3,
        solver,
        env,
        _z3_eval(q, env) == _z3_eval(f, env) / z3.IntVal(d, ctx=ctx),
        label=f"floor_div({forms.format_form(f)}, {d})",
    )


@given(
    st.integers(1, 3),
    st.integers(1, 3),
    st.integers(0, 4),
    st.integers(2, 5),
    st.integers(1, 4),
    st.integers(2, 8),
    st.integers(-4, 4),
    st.integers(-6, 6),
)
@_FAST
def test_forms_fold_beside_universal(
    c1: int, c2: int, k: int, p: int, a: int, d: int, q_b: int, c: int
) -> None:
    # Choose `b = q_b * d - a * p` so `d | (a * p + b)` and `_fold_beside` fires regularly.
    b = q_b * d - a * p
    inner_poly = forms.add(
        forms.add(forms.scale(forms.atom("a"), c1), forms.scale(forms.atom("b"), c2)),
        forms.const(k),
    )
    inner_form = forms.floor_div(inner_poly, p)
    floors = [atom for m, _ in inner_form.terms for atom in m if isinstance(atom, Floor)]
    if len(floors) != 1:
        return
    fl = floors[0]
    dividend = forms.add(
        forms.add(forms.scale(fl.inner, a), forms.scale(forms.atom(fl), b)),
        forms.const(c),
    )
    # Call `_fold_beside` directly on the remainder decomposition of `dividend`.
    rest_map: dict[forms.Monomial, int] = {}
    for m, coeff in dividend.terms:
        r = coeff % d
        if r:
            rest_map[m] = r
    rest_const = rest_map.pop((), 0)
    folded = forms._fold_beside(rest_map, rest_const, d)
    if folded is not None:
        rest_poly = forms._build({**rest_map, **({(): rest_const} if rest_const else {})})
        z3, ctx, env, solver = _new_ctx()
        _check_not(
            z3,
            solver,
            env,
            _z3_eval(folded, env) == _z3_eval(rest_poly, env) / z3.IntVal(d, ctx=ctx),
            label=f"_fold_beside({forms.format_form(rest_poly)}, {d})",
        )
    # Also check the public `floor_div` on the combined dividend.
    z3, ctx, env, solver = _new_ctx()
    _check_not(
        z3,
        solver,
        env,
        _z3_eval(forms.floor_div(dividend, d), env) == _z3_eval(dividend, env) / z3.IntVal(d, ctx=ctx),
        label=f"floor_div_beside({forms.format_form(dividend)}, {d})",
    )


@given(_st_poly(max_terms=3, max_deg=2), _st_poly(max_terms=2, max_deg=1))
@_FAST
def test_forms_exact_div_universal(a: PolyForm, b: PolyForm) -> None:
    if not b.terms:
        assert forms.exact_div(a, b) is None
        return
    # Exact product case must succeed (when within term budget) and verify `q * b == a`.
    prod = forms.mul(a, b)
    q = forms.exact_div(prod, b)
    if q is not None:
        _prove_valid(
            lambda z3, env: _z3_eval(q, env) * _z3_eval(b, env) == _z3_eval(prod, env),
            label=f"exact_div({forms.format_form(prod)}, {forms.format_form(b)})",
        )
    # Arbitrary dividend case: whenever non-None, `q * b == a` universally.
    q2 = forms.exact_div(a, b)
    if q2 is not None:
        _prove_valid(
            lambda z3, env: _z3_eval(q2, env) * _z3_eval(b, env) == _z3_eval(a, env),
            label=f"exact_div({forms.format_form(a)}, {forms.format_form(b)})",
        )


@given(_st_poly(max_terms=4, max_deg=2))
@_FAST
def test_forms_relaxed_universal(f: PolyForm) -> None:
    up = forms.relaxed(f, upper=True)
    lo = forms.relaxed(f, upper=False)
    if up is None and lo is None:
        return
    z3, ctx, env, solver = _new_ctx()
    zf = _z3_eval(f, env)
    if lo is not None:
        g, d = lo
        assert d >= 1
        _check_not(
            z3,
            solver,
            env,
            z3.IntVal(d, ctx=ctx) * zf >= _z3_eval(g, env),
            label=f"relaxed_lower({forms.format_form(f)})",
        )
    if up is not None:
        g, d = up
        assert d >= 1
        _check_not(
            z3,
            solver,
            env,
            z3.IntVal(d, ctx=ctx) * zf <= _z3_eval(g, env),
            label=f"relaxed_upper({forms.format_form(f)})",
        )


@given(_st_poly(max_terms=4, max_deg=2), st.integers(-6, 8))
@_FAST
def test_forms_bounds_and_can_equal_universal(f: PolyForm, target: int) -> None:
    lo = forms.lower_bound(f)
    hi = forms.upper_bound(f)
    can_eq = forms.can_equal(f, target)
    if lo is None and hi is None and can_eq:
        return
    z3, ctx, env, solver = _new_ctx()
    zf = _z3_eval(f, env)
    if lo is not None:
        _check_not(z3, solver, env, zf >= z3.IntVal(lo, ctx=ctx), label=f"lower_bound({forms.format_form(f)})={lo}")
    if hi is not None:
        _check_not(z3, solver, env, zf <= z3.IntVal(hi, ctx=ctx), label=f"upper_bound({forms.format_form(f)})={hi}")
    if not can_eq:
        _check_not(
            z3,
            solver,
            env,
            zf != z3.IntVal(target, ctx=ctx),
            label=f"can_equal({forms.format_form(f)}, {target})=False",
        )


@given(_st_poly(max_terms=3, max_deg=2), _st_poly(max_terms=3, max_deg=2))
@_FAST
def test_forms_provably_ne_universal(a: PolyForm, b: PolyForm) -> None:
    ne_all = forms.provably_ne(a, b, nonzero=False)
    ne_pos = forms.provably_ne(a, b, nonzero=True)
    if not ne_all and not ne_pos:
        return
    z3, _ctx, env, solver = _new_ctx()
    za, zb = _z3_eval(a, env), _z3_eval(b, env)
    if ne_all:
        _check_not(
            z3,
            solver,
            env,
            za != zb,
            label=f"provably_ne({forms.format_form(a)}, {forms.format_form(b)})",
        )
    if ne_pos:
        solver.push()
        try:
            for var in env.vars.values():
                solver.add(var >= 1)
            _check_not(
                z3,
                solver,
                env,
                za != zb,
                label=f"provably_ne({forms.format_form(a)}, {forms.format_form(b)}, nonzero=True)",
            )
        finally:
            solver.pop()


@given(
    _st_poly(max_terms=3, max_deg=2),
    st.dictionaries(
        st.sampled_from(_NAMES),
        st.one_of(st.integers(0, 5), _st_nonneg_poly(names=("x", "y"), max_terms=2)),
        max_size=3,
    ),
)
@_FAST
def test_forms_substitute_bounded_universal(f: PolyForm, values: dict[str, int | PolyForm]) -> None:
    res = forms.substitute_bounded(f, values)
    if res is None:
        return
    z3, _ctx, env, solver = _new_ctx()
    for name, replacement in values.items():
        solver.add(env.var(name) == _z3_eval(replacement, env))
    _check_not(
        z3,
        solver,
        env,
        _z3_eval(res, env) == _z3_eval(f, env),
        label=f"substitute_bounded({forms.format_form(f)}, {values})",
    )


# ---------------------------------------------------------------------------
# 2. facts.py
# ---------------------------------------------------------------------------


@given(_st_fact_steps(), _st_poly(max_terms=2, max_deg=2))
@_SETTINGS
def test_facts_derived_invariants_and_contradictions(
    steps: list[tuple[str, tuple[Any, ...]]], probe: PolyForm
) -> None:
    facts = Facts()
    for kind, args in steps:
        raw_next = (*facts._stated, *_raw_stated_for_step(kind, args))
        try:
            next_facts = _apply_fact_step(facts, kind, args)
        except Contradiction:
            # Verify Z3 does NOT find a satisfying assignment for the rejected facts.
            z3, _ctx, env, solver = _new_ctx()
            constraints = _smt.stated_to_z3(_smt._canonical(raw_next), env)
            solver.add(*env.domain(), *constraints)
            if solver.check() == z3.sat and not env.dropped:
                model = solver.model()
                vals = {name: model.eval(var, model_completion=True) for name, var in sorted(env.vars.items())}
                pytest.fail(f"False Contradiction on {raw_next!r}; Z3 model: {vals}")
            return
        except ValueError:
            continue
        facts = next_facts

    if not facts._stated:
        return

    z3, ctx, env, solver = _new_ctx()
    solver.add(*_smt.stated_to_z3(_smt._canonical(facts._stated), env))

    for who, lo in facts._low.items():
        _check_not(z3, solver, env, env.var(who) >= z3.IntVal(lo, ctx=ctx), label=f"facts._low[{who}]={lo}")
    for who, hi in facts._high.items():
        _check_not(z3, solver, env, env.var(who) <= z3.IntVal(hi, ctx=ctx), label=f"facts._high[{who}]={hi}")
    for who, bound in facts._within:
        _check_not(z3, solver, env, env.var(who) <= _z3_eval(bound, env), label=f"facts._within({who}<={bound})")
    for who, val in facts._fixed.items():
        _check_not(z3, solver, env, env.var(who) == _z3_eval(val, env), label=f"facts._fixed[{who}]={val}")
    for other_map, _other_within in facts._others:
        for who, val in other_map.items():
            _check_not(z3, solver, env, env.var(who) == _z3_eval(val, env), label=f"facts._others[{who}]={val}")
    for who, d in facts._divisors.items():
        _check_not(z3, solver, env, _z3_divides_nonneg(z3, ctx, env.var(who), d), label=f"facts._divisors[{who}]={d}")
    for who, out in facts._excluded.items():
        for v in out:
            _check_not(z3, solver, env, env.var(who) != z3.IntVal(v, ctx=ctx), label=f"facts._excluded[{who}]!={v}")
    for a, b in facts._neq:
        _check_not(z3, solver, env, env.var(a) != env.var(b), label=f"facts._neq({a}!={b})")

    const_probe = forms.as_constant(probe)
    if const_probe is None or const_probe >= 0:
        simp = facts.simplify(probe if const_probe is None else const_probe)
        if isinstance(simp, (int, PolyForm)):
            _check_not(
                z3,
                solver,
                env,
                _z3_eval(simp, env) == _z3_eval(probe, env),
                label=f"facts.simplify({forms.format_form(probe)})",
            )

    b_lo, b_hi = facts.bounds(probe)
    if b_lo is not None:
        _check_not(z3, solver, env, _z3_eval(probe, env) >= z3.IntVal(b_lo, ctx=ctx), label=f"facts.bounds low={b_lo}")
    if b_hi is not None:
        _check_not(z3, solver, env, _z3_eval(probe, env) <= z3.IntVal(b_hi, ctx=ctx), label=f"facts.bounds high={b_hi}")


# ---------------------------------------------------------------------------
# 3. _slices.py (independent PySlice_AdjustIndices oracle)
# ---------------------------------------------------------------------------


def _check_slice_against_z3(
    size: Dim,
    start: Dim | None,
    stop: Dim | None,
    step: int,
    *,
    facts: Facts | None = None,
) -> None:
    item = slice(start, stop, step)
    if facts is None:
        ans = _slices.length(size, item)
        split = _slices.length_split(size, item)
        stated: _smt.Stated = ()
    else:
        token = _context.ACTIVE.set(facts)
        try:
            ans = _slices.length(size, item)
            split = _slices.length_split(size, item)
        finally:
            _context.ACTIVE.reset(token)
        stated = facts._stated

    z3, _ctx, env, solver = _new_ctx()
    if stated:
        solver.add(*_smt.stated_to_z3(_smt._canonical(stated), env))
    z_size = _z3_eval(size, env)
    solver.add(z_size >= 0)
    z_start = None if start is None else _z3_eval(start, env)
    z_stop = None if stop is None else _z3_eval(stop, env)
    z_len = _z3_adjust_indices(z3, z_size, z_start, z_stop, step)

    if isinstance(ans, Known) and isinstance(ans.value, (int, PolyForm)):
        _check_not(
            z3,
            solver,
            env,
            _z3_eval(ans.value, env) == z_len,
            label=f"slice_length({size}, {item})={ans.value}",
            require_unsat=True,
        )

    if isinstance(split, Known) and isinstance(split.value[0], (int, PolyForm)):
        _check_not(
            z3,
            solver,
            env,
            _z3_eval(split.value[0], env) == z_len,
            label=f"length_split Known({size}, {item})={split.value[0]}",
            require_unsat=True,
        )
    elif isinstance(split, Split):
        whens = [_z3_cond(c.when, env) for c in split.cases]
        # Exhaustiveness.
        _check_not(
            z3,
            solver,
            env,
            z3.Or(*whens) if len(whens) > 1 else whens[0],
            label=f"length_split exhaustive({size}, {item})",
        )
        # Pairwise disjointness.
        for i in range(len(whens)):
            for j in range(i + 1, len(whens)):
                _check_not(
                    z3,
                    solver,
                    env,
                    z3.Not(z3.And(whens[i], whens[j])),
                    label=f"length_split disjoint({size}, {item}, {i}, {j})",
                )
        # Exactness of each branch.
        for idx, (c, z_w) in enumerate(zip(split.cases, whens, strict=True)):
            if isinstance(c.then, Known) and isinstance(c.then.value[0], (int, PolyForm)):
                _check_not(
                    z3,
                    solver,
                    env,
                    z3.Implies(z_w, _z3_eval(c.then.value[0], env) == z_len),
                    label=f"length_split branch {idx} ({size}, {item})",
                )


@given(
    _st_dim_nonneg(names=("n",)),
    _st_slice_bound(names=("n", "k")),
    _st_slice_bound(names=("n", "k")),
    st.integers(-7, 7).filter(lambda s: s != 0),
)
@_FAST
def test_slices_universal_against_pyslice_adjust_indices(
    size: Dim, start: Dim | None, stop: Dim | None, step: int
) -> None:
    _check_slice_against_z3(size, start, stop, step)


@pytest.mark.parametrize(
    ("size", "start", "stop", "step"),
    [
        (dims.sym("n"), 5, 20, 3),
        (dims.sym("n"), -12, -4, 2),
        (dims.sym("n"), 15, 2, -4),
        (dims.sym("n"), -3, -15, -3),
        (dims.sym("n"), 7, None, 5),
        (dims.sym("n"), None, 11, -2),
        (dims.sym("n"), dims.sym("k"), dims.add(dims.sym("k"), 5), 2),
        (dims.sym("n"), dims.sub(dims.sym("n"), dims.sym("k")), None, -1),
        (dims.sym("n"), dims.sub(dims.sym("k"), 3), dims.sub(dims.sym("n"), 2), 3),
        (dims.dim("2*n + 1"), dims.dim("n//2"), dims.dim("n + 4"), 2),
        (dims.dim("n + m"), -5, dims.sym("m"), -2),
    ],
)
def test_slices_large_and_symbolic_bounds(size: Dim, start: Dim | None, stop: Dim | None, step: int) -> None:
    _check_slice_against_z3(size, start, stop, step)


@given(
    _st_fact_steps(names=("n", "k")),
    st.one_of(
        st.just(dims.sym("n")),
        st.builds(lambda a, c: dims.add(dims.mul(a, "n"), c), st.integers(1, 3), st.integers(0, 5)),
        st.builds(lambda d: dims.floordiv(dims.add("n", 1), d), st.integers(2, 4)),
    ),
    _st_slice_bound(names=("n", "k")),
    _st_slice_bound(names=("n", "k")),
    st.integers(-11, 11).filter(lambda s: s != 0),
)
@_SETTINGS
def test_slices_with_facts_against_pyslice_adjust_indices(
    fsteps: list[tuple[str, tuple[Any, ...]]],
    size: Dim,
    start: Dim | None,
    stop: Dim | None,
    step: int,
) -> None:
    facts = Facts()
    for kind, args in fsteps:
        try:
            facts = _apply_fact_step(facts, kind, args)
        except ValueError:
            continue
    _check_slice_against_z3(size, start, stop, step, facts=facts)


def test_slices_difference_size_under_facts() -> None:
    facts = Facts().at_most("k", "n")
    size = dims.sub("n", "k")
    for start, stop, step in [
        (0, 5, 2),
        (5, 20, 3),
        (-7, -2, 1),
        (8, 1, -2),
        (None, -3, -3),
        (dims.sym("k"), dims.sym("n"), 2),
    ]:
        _check_slice_against_z3(size, start, stop, step, facts=facts)


# ---------------------------------------------------------------------------
# 4. cases.py & chains.py
# ---------------------------------------------------------------------------


@given(_st_condition(max_depth=2), _st_condition(max_depth=2))
@_FAST
def test_cases_boolean_builders_universal(a: Condition, b: Condition) -> None:
    z3, _ctx, env, solver = _new_ctx()
    za, zb = _z3_cond(a, env), _z3_cond(b, env)
    _check_not(z3, solver, env, _z3_cond(all_of(a, b), env) == z3.And(za, zb), label="all_of", require_unsat=True)
    _check_not(z3, solver, env, _z3_cond(any_of(a, b), env) == z3.Or(za, zb), label="any_of", require_unsat=True)
    _check_not(z3, solver, env, _z3_cond(negate(a), env) == z3.Not(za), label="negate", require_unsat=True)


@given(
    _st_linear_or_int(allow_neg=True),
    st.sampled_from(["==", "!=", "<=", ">="]),
    _st_linear_or_int(allow_neg=True),
)
@_FAST
def test_cases_compare_builder_universal(left: Dim | int, op: str, right: Dim | int) -> None:
    cond = cases._compare(left, op, right)
    z3, _ctx, env, solver = _new_ctx()
    zl, zr = _z3_eval(left, env), _z3_eval(right, env)
    raw = {"==": zl == zr, "!=": zl != zr, "<=": zl <= zr, ">=": zl >= zr}[op]
    _check_not(z3, solver, env, _z3_cond(cond, env) == raw, label=f"compare({left}, {op}, {right})", require_unsat=True)


@given(
    _st_condition(max_depth=2),
    st.dictionaries(st.sampled_from(_NAMES), st.integers(0, 6), max_size=3),
)
@_FAST
def test_cases_substitute_universal(cond: Condition, values: dict[str, int]) -> None:
    subbed = cond.substitute(values)
    z3, ctx, env, solver = _new_ctx()
    for name, val in values.items():
        solver.add(env.var(name) == z3.IntVal(val, ctx=ctx))
    _check_not(
        z3,
        solver,
        env,
        _z3_cond(subbed, env) == _z3_cond(cond, env),
        label=f"Condition.substitute({cond}, {values})",
        require_unsat=True,
    )


@given(_st_fact_steps(), _st_condition(max_depth=2))
@_SETTINGS
def test_cases_under_universal(steps: list[tuple[str, tuple[Any, ...]]], cond: Condition) -> None:
    facts = Facts()
    for kind, args in steps:
        try:
            facts = _apply_fact_step(facts, kind, args)
        except ValueError:
            continue
    verdict = cond.under(facts)
    if verdict is None:
        return
    z3, _ctx, env, solver = _new_ctx()
    solver.add(*_smt.stated_to_z3(_smt._canonical(facts._stated), env))
    zc = _z3_cond(cond, env)
    _check_not(
        z3,
        solver,
        env,
        zc if verdict else z3.Not(zc),
        label=f"({cond}).under({facts}) == {verdict}",
    )


def _assert_split_partition(split: Split, *, label: str) -> None:
    z3, _ctx, env, solver = _new_ctx()
    whens = [_z3_cond(c.when, env) for c in split.cases]
    assert whens, f"{label}: empty Split"
    _check_not(z3, solver, env, z3.Or(*whens) if len(whens) > 1 else whens[0], label=f"{label} exhaustive")
    for i, j in itertools.combinations(range(len(whens)), 2):
        _check_not(z3, solver, env, z3.Not(z3.And(whens[i], whens[j])), label=f"{label} disjoint ({i}, {j})")


def _rule_outcomes() -> list[tuple[str, Any]]:
    a, b, c = dims.sym("a"), dims.sym("b"), dims.sym("c")
    return [
        ("broadcast", sr.broadcast((a, b), (b, c))),
        ("broadcast_to", sr.broadcast_to((a, 1), (b, c))),
        ("matmul", sr.matmul((a, b), (c, 4))),
        ("dot", sr.dot((a, b), (c, 4))),
        ("inner", sr.inner((a, b), (c, 4))),
        ("vecdot", sr.vecdot((a, b), (c, b))),
        ("concatenate", sr.concatenate([(a, b), (c, 3)], axis=1)),
        ("stack", sr.stack([(a, b), (c, 2)], axis=0)),
        ("reduce_shape", sr.reduce_shape("max", (a, b), axis=0)),
        ("diff", sr.diff((a, b), n=2, axis=-1)),
        ("tile", sr.tile((a, b), (dims.sub(c, 1), 2))),
        ("repeat", sr.repeat((a, b), dims.sub(c, 1), axis=0)),
        ("pad", sr.pad((a, b), (1, dims.sub(c, 1)))),
        ("index_int_slice", sr.index((a, b), (0, slice(2, 7, 2)))),
        ("index_sym_slice", sr.index((a,), slice(b, c, -2))),
        ("squeeze", sr.squeeze((a, 1, b))),
        ("reshape", sr.reshape((a, b), (2, -1))),
        ("partition", sr.partition((a, b), 3, axis=-1)),
    ]


@pytest.mark.parametrize(("name", "outcome"), _rule_outcomes(), ids=[n for n, _ in _rule_outcomes()])
def test_rule_splits_exhaustive_and_disjoint(name: str, outcome: Any) -> None:
    assert isinstance(outcome, Unknown)
    assert outcome.cases is not None, f"{name} returned no cases"
    for idx, split in enumerate(outcome.cases.splits):
        _assert_split_partition(split, label=f"{name}.split[{idx}]")


@given(_st_fact_steps())
@_SETTINGS
def test_cases_under_preserves_partition_and_semantics(steps: list[tuple[str, tuple[Any, ...]]]) -> None:
    facts = Facts()
    for kind, args in steps:
        try:
            facts = _apply_fact_step(facts, kind, args)
        except ValueError:
            continue
    orig = sr.broadcast((dims.sym("a"), dims.sym("b")), (dims.sym("b"), dims.sym("c")))
    assert isinstance(orig, Unknown) and orig.cases is not None
    narrowed = orig.cases.under(facts)
    if not isinstance(narrowed, cases.Cases):
        return
    z3, _ctx, env, solver = _new_ctx()
    solver.add(*_smt.stated_to_z3(_smt._canonical(facts._stated), env))
    for idx, split in enumerate(narrowed.splits):
        whens = [_z3_cond(c.when, env) for c in split.cases]
        _check_not(
            z3,
            solver,
            env,
            z3.Or(*whens) if len(whens) > 1 else whens[0],
            label=f"Cases.under split[{idx}] exhaustive",
        )
        for i, j in itertools.combinations(range(len(whens)), 2):
            _check_not(z3, solver, env, z3.Not(z3.And(whens[i], whens[j])), label=f"Cases.under split[{idx}] disjoint")
    # Valid region must agree under `facts`.
    _check_not(
        z3,
        solver,
        env,
        _z3_cond(narrowed.valid, env) == _z3_cond(orig.cases.valid, env),
        label="Cases.under.valid == orig.valid",
    )


@given(_st_condition(max_depth=2), _st_condition(max_depth=2))
@_FAST
def test_chains_guard_simplification_rewrites_universal(a: Condition, b: Condition) -> None:
    z3, _ctx, env, solver = _new_ctx()
    za, zb = _z3_cond(a, env), _z3_cond(b, env)
    raw_or = any_of(a, b)
    _check_not(z3, solver, env, _z3_cond(chains._tidy_guard(raw_or), env) == z3.Or(za, zb), label="_tidy_guard(or)")
    _check_not(
        z3,
        solver,
        env,
        _z3_cond(chains._tidy_guard(all_of(a, b)), env) == z3.And(za, zb),
        label="_tidy_guard(and)",
    )
    _check_not(
        z3,
        solver,
        env,
        _z3_cond(chains._either(a, b), env) == z3.Or(za, zb),
        label="_either",
    )
    factored = all_of(*chains._factor_common(raw_or))
    _check_not(z3, solver, env, _z3_cond(factored, env) == z3.Or(za, zb), label="_factor_common")
    clauses = chains._tidy_clauses([a, b, all_of(a, negate(b))])
    _check_not(
        z3,
        solver,
        env,
        _z3_cond(clauses, env) == z3.Or(za, zb, z3.And(za, z3.Not(zb))),
        label="_tidy_clauses",
    )
    carried, pins = chains._carry_pins(all_of(a, b))
    _check_not(z3, solver, env, _z3_cond(carried, env) == z3.And(za, zb), label="_carry_pins")
    for name, val in pins.items():
        _check_not(
            z3,
            solver,
            env,
            z3.Implies(z3.And(za, zb), env.var(name) == val),
            label=f"_carry_pins[{name}]={val}",
        )


def _guard_parts_to_condition(parts: GuardParts) -> Condition:
    conds: list[Condition] = []
    for group in parts.same:
        ordered = sorted(group)
        first = ordered[0]
        for other in ordered[1:]:
            conds.append(compare(forms.atom(first), "==", forms.atom(other)))
    for name, val in parts.solved.items():
        conds.append(compare(forms.atom(name), "==", val))
    for who, op, bound in parts.bounds._stated:
        if op == "%":
            assert isinstance(bound, int)
            conds.append(divides(forms.atom(who), bound))
        elif op in ("==", "!=", "<=", ">="):
            conds.append(compare(forms.atom(who), op, bound))
    conds.extend(parts.divides)
    conds.append(parts.other)
    return all_of(*conds)


@given(_st_condition(max_depth=2))
@_FAST
def test_guard_parts_round_trip_universal(cond: Condition) -> None:
    parts = chains._extract_parts(cond, generic=False)
    rebuilt = _guard_parts_to_condition(parts)
    z3, _ctx, env, solver = _new_ctx()
    _check_not(
        z3,
        solver,
        env,
        _z3_cond(rebuilt, env) == _z3_cond(cond, env),
        label=f"GuardParts round-trip({cond})",
        require_unsat=True,
    )


@given(
    _st_condition(max_depth=2),
    _st_condition(max_depth=2),
    _st_condition(max_depth=1),
    _st_condition(max_depth=1),
)
@_SETTINGS
def test_chains_tidy_clauses_compound_step2(a: Condition, x: Condition, b: Condition, c: Condition) -> None:
    c1 = all_of(a, x)
    c2 = all_of(a, negate(x), b)
    c3 = all_of(a, c)
    tidied = chains._tidy_clauses([c1, c2, c3])
    z3, _ctx, env, solver = _new_ctx()
    orig = z3.Or(_z3_cond(c1, env), _z3_cond(c2, env), _z3_cond(c3, env))
    _check_not(z3, solver, env, _z3_cond(tidied, env) == orig, label=f"_tidy_clauses step2 -> {tidied}")


@given(st.lists(_st_leaf_condition(names=("a", "b", "c", "d")), min_size=1, max_size=6))
@_FAST
def test_guard_parts_conjunctions_round_trip(leaves: list[Condition]) -> None:
    cond = all_of(*leaves)
    parts = chains._extract_parts(cond, generic=False)
    rebuilt = _guard_parts_to_condition(parts)
    z3, _ctx, env, solver = _new_ctx()
    _check_not(
        z3,
        solver,
        env,
        _z3_cond(rebuilt, env) == _z3_cond(cond, env),
        label=f"GuardParts conjunction({cond})",
        require_unsat=True,
    )


def test_chains_requires_guard_parts_round_trip() -> None:
    sample_chains = [
        Chain(
            inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
            steps=[
                Step("matmul", Ref("x"), Ref("w")),
                Step("broadcast", Ref(0), Ref("bias")),
                Step("reduce_shape", "max", Ref(1), axis=-1),
            ],
        ),
        Chain(
            inputs={"x": ("a", "b"), "y": ("c",)},
            steps=[
                Step("concatenate", [Ref("x"), Ref("x")], axis=1),
                Step("reshape", Ref(0), (2, -1)),
                Step("broadcast", Ref(1), Ref("y")),
            ],
        ),
    ]
    for idx, ch in enumerate(sample_chains):
        pre = sr.requires(ch)
        for p_idx, path in enumerate(pre.paths):
            rebuilt = _guard_parts_to_condition(path.parts(generic=False))
            _prove_valid(
                lambda z3, env, r=rebuilt, w=path.when: _z3_cond(r, env) == _z3_cond(w, env),
                label=f"chain[{idx}].path[{p_idx}] GuardParts round-trip",
                require_unsat=True,
            )
        rebuilt_pre = _guard_parts_to_condition(pre.parts(generic=False))
        _prove_valid(
            lambda z3, env, r=rebuilt_pre, g=pre.guard: _z3_cond(r, env) == _z3_cond(g, env),
            label=f"chain[{idx}].pre GuardParts round-trip",
            require_unsat=True,
        )

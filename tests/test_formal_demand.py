"""Formal Z3 + Hypothesis verification of `shaperules._demand` lattice laws and Galois soundness.

Every check encodes concretization `γ` directly in Z3 over all non-negative
integer assignments (`shaperules._smt`) and proves validity via `unsat` of the
negation (with an explicit `rlimit` for determinism).
"""
from __future__ import annotations

import functools
import operator
import os
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known
from shaperules._demand import (
    BOT_DEMAND,
    BOT_SLOT,
    TOP_DEMAND,
    TOP_SLOT,
    PatternKind,
    ShapeDemand,
    SlotDemand,
    _covers,
    _cross_tighten,
    _options,
    _slot_covers,
    at_least_slot,
    at_most_slot,
    backward_demands,
    bcast_slot,
    demand_accepts,
    demand_proven,
    exact_slot,
    fixed_demand,
    join_demand,
    meet_demand,
    meet_slot,
    numel_demand,
    slot_accepts,
    slot_proven,
    suffix_demand,
)
from shaperules._smt import _Env, _z3, stated_to_z3, to_z3
from shaperules.chains import _SHAPE_RULES, Ref, Step, _resolve
from shaperules.dims import Dim, Run, Shape, run_at
from shaperules.facts import Facts

RLIMIT = 100_000
MAX_EXAMPLES = max(25, int(os.environ.get("SHAPERULES_EXAMPLES", "100")))
SETTINGS = settings(
    max_examples=MAX_EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_BASE_DIMS: tuple[Dim, ...] = (
    0,
    1,
    2,
    3,
    4,
    sr.dim("n"),
    sr.dim("m"),
    sr.dim("k"),
    sr.dim("n+1"),
    sr.dim("n+2"),
    sr.dim("m+1"),
    sr.dim("2*n"),
    sr.dim("2*n+1"),
)
_VOL_DIMS: tuple[Dim, ...] = (
    0,
    1,
    2,
    4,
    6,
    sr.dim("n"),
    sr.dim("m"),
    sr.dim("n+1"),
    sr.dim("2*n"),
    sr.dim("2*m"),
    sr.dim("2*n+1"),
    sr.dim("n*m"),
)


def _new_env(facts: Facts | None = None) -> tuple[_Env, list[Any]]:
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    base = stated_to_z3(facts._stated, env) if facts is not None else []
    return env, base


def _assert_unsat(env: _Env, base: Sequence[Any], goal: Any, msg: str, *, allow_unknown: bool = False) -> None:
    solver = env.z3.SimpleSolver(ctx=env.ctx)
    solver.set("rlimit", RLIMIT)
    solver.add(env.domain())
    solver.add(base)
    solver.add(goal)
    verdict = solver.check()
    if verdict == env.z3.sat:
        raise AssertionError(f"{msg}\nCounterexample model: {solver.model()}")
    if verdict == env.z3.unknown and not allow_unknown:
        raise AssertionError(f"{msg}\nZ3 returned unknown")


def _dim_to_z3(expr: Dim, env: _Env) -> Any:
    """Translate a `Dim` (parsing bare strings with `sr.dim`) into Z3."""
    if isinstance(expr, str):
        expr = sr.dim(expr)
    return to_z3(expr, env)


def _slot_in_z3(slot: SlotDemand, x: Any, env: _Env) -> Any:
    """Encode `x ∈ γ(slot)` as a Z3 boolean formula."""
    z3, ctx = env.z3, env.ctx
    if slot.bot:
        return z3.BoolVal(False, ctx=ctx)
    parts: list[Any] = []
    if slot.lo > 0:
        parts.append(x >= slot.lo)
    if slot.hi is not None:
        parts.append(x <= slot.hi)
    for d in slot.exact:
        parts.append(x == _dim_to_z3(d, env))
    for d in slot.bcast:
        parts.append(z3.Or(x == 1, x == _dim_to_z3(d, env)))
    if not parts:
        return z3.BoolVal(True, ctx=ctx)
    return parts[0] if len(parts) == 1 else z3.And(*parts)


def _prod_z3(items: Sequence[Any], env: _Env) -> Any:
    if not items:
        return env.z3.IntVal(1, ctx=env.ctx)
    return functools.reduce(operator.mul, items)


def _shape_in_z3(demand: ShapeDemand, shape_vars: Sequence[Any], env: _Env) -> Any:
    """Encode `shape_vars ∈ γ(demand)` for a concrete rank `len(shape_vars)`."""
    z3, ctx = env.z3, env.ctx
    if demand.is_bot():
        return z3.BoolVal(False, ctx=ctx)
    if demand.kind is PatternKind.ANY_OF:
        return z3.Or(*(_shape_in_z3(opt, shape_vars, env) for opt in demand.options))
    rank = len(shape_vars)
    if rank < demand.min_rank:
        return z3.BoolVal(False, ctx=ctx)
    parts: list[Any] = [_dim_to_z3(u, env) == 1 for u in demand.unit_dims]
    if demand.kind is PatternKind.FIXED:
        if rank != len(demand.slots):
            return z3.BoolVal(False, ctx=ctx)
        parts.extend(_slot_in_z3(s, shape_vars[i], env) for i, s in enumerate(demand.slots))
    elif demand.kind is PatternKind.SUFFIX:
        k = len(demand.slots)
        for j in range(k):
            si = rank - k + j
            val = shape_vars[si] if si >= 0 else z3.IntVal(1, ctx=ctx)
            parts.append(_slot_in_z3(demand.slots[j], val, env))
    if demand.numels:
        vol = _prod_z3(shape_vars, env)
        parts.extend(vol == _dim_to_z3(target, env) for target in demand.numels)
    if not parts:
        return z3.BoolVal(True, ctx=ctx)
    return parts[0] if len(parts) == 1 else z3.And(*parts)


def _spelled(demand: ShapeDemand) -> set[str]:
    """Option texts of `demand` ignoring join order."""
    return {str(opt) for opt in _options(demand)}


def _demand_key(demand: ShapeDemand) -> tuple[bool, frozenset[str]]:
    return (demand.is_bot(), frozenset(_spelled(demand)))


# --- Strategies ----------------------------------------------------------------------


@st.composite
def _slot_st(draw: st.DrawFn) -> SlotDemand:
    kind = draw(st.sampled_from(["top", "bot", "at_least", "at_most", "range", "bcast", "exact", "compound"]))
    if kind == "top":
        return TOP_SLOT
    if kind == "bot":
        return BOT_SLOT
    if kind == "at_least":
        return at_least_slot(draw(st.integers(0, 6)))
    if kind == "at_most":
        return at_most_slot(draw(st.integers(-1, 6)))
    if kind == "range":
        lo = draw(st.integers(0, 5))
        hi = draw(st.integers(0, 5))
        return meet_slot(at_least_slot(lo), at_most_slot(hi))
    if kind == "bcast":
        return bcast_slot(draw(st.sampled_from(_BASE_DIMS)))
    if kind == "exact":
        return exact_slot(draw(st.sampled_from(_BASE_DIMS)))
    # Build a compound slot by meeting two random atomic slots.
    a = draw(st.one_of(
        st.integers(0, 5).map(at_least_slot),
        st.integers(0, 5).map(at_most_slot),
        st.sampled_from(_BASE_DIMS).map(bcast_slot),
        st.sampled_from(_BASE_DIMS).map(exact_slot),
    ))
    b = draw(st.one_of(
        st.sampled_from(_BASE_DIMS).map(bcast_slot),
        st.sampled_from(_BASE_DIMS).map(exact_slot),
    ))
    return meet_slot(a, b)


@st.composite
def _facts_st(draw: st.DrawFn) -> Facts | None:
    if draw(st.booleans()):
        return None
    choice = draw(st.sampled_from([
        Facts(),
        Facts().at_least("n", 1),
        Facts().at_least("n", 2),
        Facts().at_most("n", 3),
        Facts().at_least("n", 1).at_most("n", 4),
        Facts().equal("n", "m"),
        Facts().not_equal("n", "m"),
        Facts().equal("n", 1),
        Facts().equal("n", 0),
        Facts().at_least("n", 1).at_least("m", 1),
        Facts().at_least("n", 2).not_equal("n", "m"),
        Facts().equal("m", sr.dim("n+1")),
    ]))
    return choice


@st.composite
def _non_join_demand_st(draw: st.DrawFn, *, include_numel: bool = True) -> ShapeDemand:
    choices = ["top", "bot", "fixed", "suffix", "numel"] if include_numel else ["top", "bot", "fixed", "suffix"]
    kind = draw(st.sampled_from(choices))
    if kind == "top":
        return TOP_DEMAND
    if kind == "bot":
        return BOT_DEMAND
    if kind == "numel":
        return numel_demand(
            draw(st.sampled_from(_VOL_DIMS)),
            min_rank=draw(st.integers(0, 2)),
        )
    slots = draw(st.lists(_slot_st(), min_size=0, max_size=3))
    numel = (
        draw(st.one_of(st.none(), st.sampled_from(_VOL_DIMS)))
        if include_numel and draw(st.integers(0, 2)) == 0
        else None
    )
    if kind == "fixed":
        return fixed_demand(slots, numel=numel)
    return suffix_demand(slots, numel=numel, min_rank=draw(st.integers(0, 2)))


@st.composite
def _demand_st(draw: st.DrawFn) -> ShapeDemand:
    if draw(st.integers(0, 4)) == 0:
        return join_demand(*(draw(_non_join_demand_st()) for _ in range(draw(st.integers(2, 3)))))
    return draw(_non_join_demand_st())


@st.composite
def _sym_shape_st(draw: st.DrawFn, *, min_size: int = 0, max_size: int = 3) -> Shape:
    atom = st.sampled_from([0, 1, 2, 3, sr.dim("n"), sr.dim("m"), sr.dim("n+1"), sr.dim("2*n")])
    return tuple(draw(st.lists(atom, min_size=min_size, max_size=max_size)))


# --- A. SlotDemand semilattice axioms + Z3 soundness ---------------------------------


def _norm_demand(d: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """Normalize a non-join `ShapeDemand` under `facts`."""
    if facts is None or d.is_bot() or d.is_top():
        return d
    slots = tuple(meet_slot(s, s, facts) for s in d.slots)
    if d.kind is PatternKind.FIXED:
        return fixed_demand(slots, min_rank=d.min_rank, facts=facts, numels=d.numels, unit_dims=d.unit_dims)
    if d.kind is PatternKind.SUFFIX:
        return suffix_demand(slots, min_rank=d.min_rank, facts=facts, numels=d.numels, unit_dims=d.unit_dims)
    if d.kind is PatternKind.TOP:
        norm_n = frozenset() if not d.numels else d.numels
        # Reuse meet_demand via _norm_slot-backed fixed/suffix helpers.
        return suffix_demand((), min_rank=d.min_rank, facts=facts, numels=norm_n, unit_dims=d.unit_dims)
    return d


@SETTINGS
@given(_slot_st(), _slot_st(), _slot_st(), _facts_st())
# Regression pins for the three non-associativity bugs found before the fix:
@example(exact_slot("n"), exact_slot("n+1"), exact_slot("m"), None)
@example(bcast_slot("n"), bcast_slot("n+1"), bcast_slot("m"), None)
@example(at_most_slot(5), at_least_slot(3), at_most_slot(2), None)
@example(at_most_slot(5), at_least_slot(3), exact_slot("n"), Facts().at_most("n", 2))
@example(bcast_slot("n"), bcast_slot("m"), exact_slot("n+1"), None)
def test_slot_semilattice_axioms(
    a: SlotDemand,
    b: SlotDemand,
    c: SlotDemand,
    facts: Facts | None,
) -> None:
    if facts is not None:
        a = meet_slot(a, a, facts)
        b = meet_slot(b, b, facts)
        c = meet_slot(c, c, facts)
    # Identity and absorption.
    assert meet_slot(a, TOP_SLOT, facts) == a
    assert meet_slot(TOP_SLOT, a, facts) == a
    assert meet_slot(a, BOT_SLOT, facts) == BOT_SLOT
    assert meet_slot(BOT_SLOT, a, facts) == BOT_SLOT
    # Commutativity.
    ab = meet_slot(a, b, facts)
    ba = meet_slot(b, a, facts)
    assert ab == ba, f"not commutative under {facts}: {a} ⊓ {b} = {ab} vs {ba}"
    # Idempotence on normalized results.
    assert meet_slot(ab, ab, facts) == ab, f"not idempotent under {facts}: {ab}"
    # Associativity.
    lhs = meet_slot(meet_slot(a, b, facts), c, facts)
    rhs = meet_slot(a, meet_slot(b, c, facts), facts)
    assert lhs == rhs, f"not associative under {facts}: ({a} ⊓ {b}) ⊓ {c} = {lhs} vs {a} ⊓ ({b} ⊓ {c}) = {rhs}"


@SETTINGS
@given(_slot_st(), _slot_st(), _facts_st())
@example(exact_slot("n"), exact_slot("n+1"), None)
@example(bcast_slot("n"), bcast_slot("n+1"), None)
@example(at_most_slot(5), at_least_slot(3), None)
@example(bcast_slot("n"), at_least_slot(2), Facts().at_most("n", 1))
def test_slot_meet_sound_z3(a: SlotDemand, b: SlotDemand, facts: Facts | None) -> None:
    env, base = _new_env(facts)
    x = env.z3.Int("axis", ctx=env.ctx)
    met = meet_slot(a, b, facts)
    neg = env.z3.And(
        x >= 0,
        _slot_in_z3(a, x, env),
        _slot_in_z3(b, x, env),
        env.z3.Not(_slot_in_z3(met, x, env)),
    )
    _assert_unsat(env, base, neg, f"meet_slot unsound under {facts}: {a} ⊓ {b} = {met}")


@SETTINGS
@given(_slot_st(), st.sampled_from(_BASE_DIMS), _facts_st())
def test_slot_predicates_sound_z3(slot: SlotDemand, size: Dim, facts: Facts | None) -> None:
    env, base = _new_env(facts)
    size_z = _dim_to_z3(size, env)
    in_slot = _slot_in_z3(slot, size_z, env)
    if not slot_accepts(slot, size, facts):
        _assert_unsat(
            env,
            base,
            in_slot,
            f"slot_accepts falsely rejected {size} for {slot} under {facts}",
        )
    if slot_proven(slot, size, facts):
        _assert_unsat(
            env,
            base,
            env.z3.Not(in_slot),
            f"slot_proven falsely accepted {size} for {slot} under {facts}",
        )


@SETTINGS
@given(_slot_st(), _slot_st())
def test_slot_covers_sound_z3(wide: SlotDemand, narrow: SlotDemand) -> None:
    if not _slot_covers(wide, narrow):
        return
    env, base = _new_env()
    x = env.z3.Int("axis", ctx=env.ctx)
    neg = env.z3.And(
        x >= 0,
        _slot_in_z3(narrow, x, env),
        env.z3.Not(_slot_in_z3(wide, x, env)),
    )
    _assert_unsat(env, base, neg, f"_slot_covers unsound: {wide} does not cover {narrow}")


# --- B. ShapeDemand semilattice axioms + Z3 soundness --------------------------------


@SETTINGS
@given(_non_join_demand_st(), _non_join_demand_st(), _non_join_demand_st(), _facts_st())
# Regression pins for shape-level non-associativity:
@example(numel_demand("n"), numel_demand("n+1"), numel_demand("m"), None)
@example(
    fixed_demand((TOP_SLOT,)),
    suffix_demand((exact_slot("n"), TOP_SLOT)),
    suffix_demand((exact_slot("n+1"), TOP_SLOT)),
    None,
)
@example(
    fixed_demand((exact_slot(2), TOP_SLOT)),
    numel_demand("2*n"),
    numel_demand("2*m"),
    None,
)
@example(
    fixed_demand((exact_slot(2), at_most_slot(5))),
    fixed_demand((exact_slot(2), at_least_slot(2))),
    numel_demand(6),
    None,
)
def test_shape_semilattice_axioms(
    a: ShapeDemand,
    b: ShapeDemand,
    c: ShapeDemand,
    facts: Facts | None,
) -> None:
    if facts is not None:
        a = _norm_demand(a, facts)
        b = _norm_demand(b, facts)
        c = _norm_demand(c, facts)
    # Identity and absorption.
    assert meet_demand(a, TOP_DEMAND, facts) == a
    assert meet_demand(TOP_DEMAND, a, facts) == a
    assert meet_demand(a, BOT_DEMAND, facts) == BOT_DEMAND
    assert meet_demand(BOT_DEMAND, a, facts) == BOT_DEMAND
    # Commutativity.
    ab = meet_demand(a, b, facts)
    ba = meet_demand(b, a, facts)
    assert ab == ba, f"not commutative under {facts}: {a} ⊓ {b} = {ab} vs {ba}"
    # Idempotence.
    assert meet_demand(ab, ab, facts) == ab, f"not idempotent under {facts}: {ab}"
    # Associativity.
    lhs = meet_demand(meet_demand(a, b, facts), c, facts)
    rhs = meet_demand(a, meet_demand(b, c, facts), facts)
    assert lhs == rhs, f"not associative under {facts}: ({a} ⊓ {b}) ⊓ {c} = {lhs} vs {a} ⊓ ({b} ⊓ {c}) = {rhs}"


@SETTINGS
@given(_demand_st(), _demand_st(), _facts_st())
def test_shape_meet_with_joins_commutative_and_idempotent(
    a: ShapeDemand,
    b: ShapeDemand,
    facts: Facts | None,
) -> None:
    assert _demand_key(meet_demand(a, b, facts)) == _demand_key(meet_demand(b, a, facts))
    assert _demand_key(meet_demand(a, a, facts)) == _demand_key(a)
    assert meet_demand(a, TOP_DEMAND, facts) == a
    assert meet_demand(a, BOT_DEMAND, facts) == BOT_DEMAND


@SETTINGS
@given(_demand_st(), _demand_st(), _facts_st())
@example(
    fixed_demand((TOP_SLOT,)),
    suffix_demand((exact_slot("n"), TOP_SLOT)),
    None,
)
@example(
    fixed_demand((exact_slot("n"), TOP_SLOT)),
    numel_demand("2*n"),
    Facts().at_least("n", 1),
)
@example(
    fixed_demand((exact_slot(2), bcast_slot(3))),
    numel_demand(4),
    None,
)
def test_shape_meet_sound_z3(a: ShapeDemand, b: ShapeDemand, facts: Facts | None) -> None:
    met = meet_demand(a, b, facts)
    for rank in range(4):
        env, base = _new_env(facts)
        s = [env.z3.Int(f"s:{i}", ctx=env.ctx) for i in range(rank)]
        neg = env.z3.And(
            *(d >= 0 for d in s),
            _shape_in_z3(a, s, env),
            _shape_in_z3(b, s, env),
            env.z3.Not(_shape_in_z3(met, s, env)),
        )
        _assert_unsat(
            env,
            base,
            neg,
            f"meet_demand unsound at rank {rank} under {facts}: {a} ⊓ {b} = {met}",
            allow_unknown=True,
        )


@SETTINGS
@given(_non_join_demand_st(), _facts_st())
def test_cross_tighten_sound_z3(demand: ShapeDemand, facts: Facts | None) -> None:
    tightened = _cross_tighten(demand, facts)
    if tightened == demand:
        return
    for rank in range(4):
        env, base = _new_env(facts)
        s = [env.z3.Int(f"s:{i}", ctx=env.ctx) for i in range(rank)]
        neg = env.z3.And(
            *(d >= 0 for d in s),
            _shape_in_z3(demand, s, env),
            env.z3.Not(_shape_in_z3(tightened, s, env)),
        )
        _assert_unsat(
            env,
            base,
            neg,
            f"_cross_tighten unsound at rank {rank} under {facts}: {demand} -> {tightened}",
            allow_unknown=True,
        )


@SETTINGS
@given(_demand_st(), _sym_shape_st(), _facts_st())
def test_demand_predicates_sound_z3(demand: ShapeDemand, shape: Shape, facts: Facts | None) -> None:
    env, base = _new_env(facts)
    s_z3 = [_dim_to_z3(d, env) for d in shape if not isinstance(d, Run)]
    in_d = _shape_in_z3(demand, s_z3, env)
    if not demand_accepts(demand, shape, facts):
        _assert_unsat(
            env,
            base,
            in_d,
            f"demand_accepts falsely rejected {shape} for {demand} under {facts}",
            allow_unknown=True,
        )
    if demand_proven(demand, shape, facts):
        _assert_unsat(
            env,
            base,
            env.z3.Not(in_d),
            f"demand_proven falsely accepted {shape} for {demand} under {facts}",
            allow_unknown=True,
        )


@SETTINGS
@given(_demand_st(), _demand_st())
def test_join_and_covers_sound_z3(a: ShapeDemand, b: ShapeDemand) -> None:
    joined = join_demand(a, b)
    for rank in range(4):
        env, base = _new_env()
        s = [env.z3.Int(f"s:{i}", ctx=env.ctx) for i in range(rank)]
        neg = env.z3.And(
            *(d >= 0 for d in s),
            env.z3.Or(_shape_in_z3(a, s, env), _shape_in_z3(b, s, env)),
            env.z3.Not(_shape_in_z3(joined, s, env)),
        )
        _assert_unsat(
            env,
            base,
            neg,
            f"join_demand unsound at rank {rank}: {a} ⊔ {b} = {joined}",
            allow_unknown=True,
        )
    if a.kind is not PatternKind.ANY_OF and b.kind is not PatternKind.ANY_OF and _covers(a, b):
        for rank in range(4):
            env, base = _new_env()
            s = [env.z3.Int(f"s:{i}", ctx=env.ctx) for i in range(rank)]
            neg = env.z3.And(
                *(d >= 0 for d in s),
                _shape_in_z3(b, s, env),
                env.z3.Not(_shape_in_z3(a, s, env)),
            )
            _assert_unsat(
                env,
                base,
                neg,
                f"_covers unsound at rank {rank}: {a} does not cover {b}",
                allow_unknown=True,
            )


# --- C. Galois soundness of backward adjoints (symbolic, verified with Z3) -----------


def _check_galois_z3(
    step: Step,
    shapes: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None = None,
) -> None:
    """Prove `R ∈ γ(out_demand) => S_j ∈ γ(in_demand_j)` universally over all assignments."""
    rule = _SHAPE_RULES[step.rule]
    args = tuple(_resolve(a, shapes) for a in step.args)
    kwargs = {k: _resolve(v, shapes) for k, v in step.kwargs.items()}
    outcome = rule(*args, **kwargs, facts=facts)
    if not isinstance(outcome, Known) or run_at(outcome.value) is not None:
        return
    edges = backward_demands(step, out_demand, shapes, facts=facts)
    for loc, ref, in_demand in edges:
        actual_in = shapes[ref.to]
        env, base = _new_env(facts)
        out_z3 = [_dim_to_z3(d, env) for d in outcome.value if not isinstance(d, Run)]
        in_z3 = [_dim_to_z3(d, env) for d in actual_in if not isinstance(d, Run)]
        neg = env.z3.And(
            _shape_in_z3(out_demand, out_z3, env),
            env.z3.Not(_shape_in_z3(in_demand, in_z3, env)),
        )
        _assert_unsat(
            env,
            base,
            neg,
            f"Galois violation on {step} (loc={loc}, ref={ref.to}={actual_in}) under {facts}: "
            f"out={outcome.value} in {out_demand}, but in_demand={in_demand}",
            allow_unknown=True,
        )


def _out_demand_for(shape: Shape, draw: st.DrawFn) -> ShapeDemand:
    kind = draw(st.sampled_from(["exact", "suffix", "loose", "numel", "any"]))
    if kind == "any":
        return draw(_demand_st())
    if kind == "exact":
        return fixed_demand([exact_slot(d) for d in shape if not isinstance(d, Run)])
    if kind == "numel":
        vol = sr.dims.prod(tuple(d for d in shape if not isinstance(d, Run)))
        return numel_demand(vol, min_rank=draw(st.integers(0, len(shape))))
    slots = [
        draw(st.sampled_from([exact_slot(d), bcast_slot(d), TOP_SLOT]))
        if not isinstance(d, int)
        else draw(st.sampled_from([exact_slot(d), bcast_slot(d), at_least_slot(d), at_most_slot(d), TOP_SLOT]))
        for d in shape
        if not isinstance(d, Run)
    ]
    if kind == "loose":
        return fixed_demand(slots)
    return suffix_demand(slots[draw(st.integers(0, len(slots))):], min_rank=draw(st.integers(0, len(slots))))


@SETTINGS
@given(_sym_shape_st(max_size=3), _sym_shape_st(max_size=3), st.data(), _facts_st())
def test_galois_z3_broadcast_and_products(
    a: Shape,
    b: Shape,
    data: st.DataObject,
    facts: Facts | None,
) -> None:
    env: dict[str | int, Shape] = {"a": a, "b": b}
    ops = [
        Step("broadcast", Ref("a"), Ref("b")),
        Step("broadcast_arrays", Ref("a"), Ref("b")),
        Step("where", (1,), Ref("a"), Ref("b")),
        Step("clip", Ref("a"), Ref("b"), None),
        Step("broadcast_to", Ref("a"), b),
        Step("matmul", Ref("a"), Ref("b")),
        Step("dot", Ref("a"), Ref("b")),
        Step("inner", Ref("a"), Ref("b")),
        Step("outer", Ref("a"), Ref("b")),
        Step("vecdot", Ref("a"), Ref("b")),
    ]
    step = data.draw(st.sampled_from(ops))
    rule = _SHAPE_RULES[step.rule]
    args = tuple(_resolve(x, env) for x in step.args)
    try:
        outcome = rule(*args, facts=facts)
    except (TypeError, ValueError):
        return
    if not isinstance(outcome, Known) or run_at(outcome.value) is not None:
        return
    d_out = _out_demand_for(outcome.value, data.draw)
    _check_galois_z3(step, env, d_out, facts)


@SETTINGS
@given(_sym_shape_st(min_size=1, max_size=3), st.data(), _facts_st())
def test_galois_z3_axiswise_and_reshape(
    shape: Shape,
    data: st.DataObject,
    facts: Facts | None,
) -> None:
    env: dict[str | int, Shape] = {"x": shape}
    rank = len(shape)
    axis = data.draw(st.integers(min_value=-rank, max_value=rank - 1))
    keepdims = data.draw(st.booleans())
    ops = [
        Step("reduce", Ref("x"), axis=axis, keepdims=keepdims),
        Step("squeeze", Ref("x"), axis=axis),
        Step("expand_dims", Ref("x"), axis=axis),
        Step("diff", Ref("x"), data.draw(st.integers(0, 2)), axis=axis),
        Step("pad", Ref("x"), data.draw(st.integers(0, 2))),
        Step("tile", Ref("x"), data.draw(st.integers(1, 3))),
        Step("repeat", Ref("x"), data.draw(st.integers(1, 3)), axis=axis),
        Step("cumulative", Ref("x"), axis=axis),
        Step("partition", Ref("x"), 0, axis=axis),
        Step("argpartition", Ref("x"), 0, axis=axis),
        Step("reshape", Ref("x"), (-1,)),
        Step("ravel", Ref("x")),
        Step("transpose", Ref("x"), tuple(reversed(range(rank)))),
        Step("swapaxes", Ref("x"), axis, data.draw(st.integers(0, rank - 1))),
        Step("moveaxis", Ref("x"), axis, data.draw(st.integers(0, rank - 1))),
    ]
    step = data.draw(st.sampled_from(ops))
    rule = _SHAPE_RULES[step.rule]
    args = tuple(_resolve(x, env) for x in step.args)
    try:
        outcome = rule(*args, **step.kwargs, facts=facts)
    except (TypeError, ValueError):
        return
    if not isinstance(outcome, Known) or run_at(outcome.value) is not None:
        return
    d_out = _out_demand_for(outcome.value, data.draw)
    _check_galois_z3(step, env, d_out, facts)


@pytest.mark.parametrize("shape", [(0,), (1,), (2,), ("n",), (0, 1), ("n", 0), (0, "n+1"), (1, 2, 0)])
def test_galois_z3_of_diff(shape: tuple[int | str, ...]) -> None:
    """Cases that `test_galois_z3_axiswise_and_reshape` found (#512): `st.data()` takes no `@example`."""
    env: dict[str | int, Shape] = {"x": sr.as_shape(shape)}
    for axis in range(-len(shape), len(shape)):
        for n in (1, 2):
            step = Step("diff", Ref("x"), n, axis=axis)
            outcome = _SHAPE_RULES[step.rule](env["x"], n, axis=axis)
            if isinstance(outcome, Known):
                _check_galois_z3(step, env, fixed_demand([exact_slot(d) for d in outcome.value]))


@SETTINGS
@given(_sym_shape_st(max_size=3), _sym_shape_st(max_size=3), st.data(), _facts_st())
def test_galois_z3_joins(
    a: Shape,
    b: Shape,
    data: st.DataObject,
    facts: Facts | None,
) -> None:
    env: dict[str | int, Shape] = {"a": a, "b": b}
    axis = data.draw(st.integers(min_value=0, max_value=max(len(a), len(b))))
    step = data.draw(st.sampled_from([
        Step("concatenate", [Ref("a"), Ref("b")], axis=axis),
        Step("stack", [Ref("a"), Ref("b")], axis=axis),
    ]))
    rule = _SHAPE_RULES[step.rule]
    args = tuple(_resolve(x, env) for x in step.args)
    try:
        outcome = rule(*args, **step.kwargs, facts=facts)
    except (TypeError, ValueError):
        return
    if not isinstance(outcome, Known) or run_at(outcome.value) is not None:
        return
    d_out = _out_demand_for(outcome.value, data.draw)
    _check_galois_z3(step, env, d_out, facts)


@pytest.mark.parametrize(
    ("step", "shapes", "d_out", "facts"),
    [
        (
            Step("broadcast", Ref("a"), Ref("b")),
            {"a": (1, sr.dim("n")), "b": (sr.dim("m"), 1)},
            suffix_demand((bcast_slot("n"),)),
            None,
        ),
        (
            Step("matmul", Ref("a"), Ref("b")),
            {"a": (sr.dim("m"), sr.dim("k")), "b": (sr.dim("k"), sr.dim("n"))},
            fixed_demand((exact_slot("m"), exact_slot("n"))),
            None,
        ),
        (
            Step("concatenate", [Ref("a"), Ref("b")], axis=0),
            {"a": (sr.dim("n"), 3), "b": (sr.dim("m"), 3)},
            fixed_demand((exact_slot("n+m"), exact_slot(3))),
            None,
        ),
        (
            Step("stack", [Ref("a"), Ref("b")], axis=1),
            {"a": (sr.dim("n"), 3), "b": (sr.dim("n"), 3)},
            fixed_demand((exact_slot("n"), exact_slot(2), exact_slot(3))),
            None,
        ),
        (
            Step("transpose", Ref("x"), (1, 0)),
            {"x": (sr.dim("n"), sr.dim("m"))},
            fixed_demand((exact_slot("m"), exact_slot("n"))),
            None,
        ),
        (Step("pad", Ref("x"), 2), {"x": (sr.dim("n"),)}, fixed_demand((exact_slot("n+4"),)), None),
        (Step("diff", Ref("x"), 1, axis=0), {"x": (sr.dim("n+1"),)}, fixed_demand((exact_slot("n"),)), None),
        (Step("tile", Ref("x"), 2), {"x": (sr.dim("n"),)}, fixed_demand((exact_slot("2*n"),)), None),
        (Step("repeat", Ref("x"), 2, axis=0), {"x": (sr.dim("n"),)}, fixed_demand((exact_slot("2*n"),)), None),
        (Step("reshape", Ref("x"), (-1,)), {"x": (sr.dim("n"), sr.dim("m"))}, numel_demand("n*m"), None),
        (
            Step("reduce", Ref("x"), axis=0, keepdims=True),
            {"x": (sr.dim("n"), sr.dim("m"))},
            fixed_demand((exact_slot(1), exact_slot("m"))),
            None,
        ),
        (Step("squeeze", Ref("x"), axis=0), {"x": (1, sr.dim("n"))}, fixed_demand((exact_slot("n"),)), None),
        (
            Step("expand_dims", Ref("x"), axis=1),
            {"x": (sr.dim("n"),)},
            fixed_demand((exact_slot("n"), exact_slot(1))),
            None,
        ),
    ],
)
def test_galois_z3_targeted_symbolic_ops(
    step: Step,
    shapes: Mapping[str | int, Shape],
    d_out: ShapeDemand,
    facts: Facts | None,
) -> None:
    _check_galois_z3(step, shapes, d_out, facts)

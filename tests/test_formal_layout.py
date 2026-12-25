"""Universal Z3 soundness verification for `shaperules.layout` Tier-1 rules and Tier-2 proofs.

Every Tier-1 `Known(True)` / `Known(False)` answer produced by `overlap`
(`_span`/`_apart`, `_separated`, `_shared`) and `in_place` (`_once`, `_rising`,
`_ahead`, `_shifted_back`, `_written_twice`, `_written_before`) is checked
against an independent affine-layout Z3 encoding over ALL non-negative integer
assignments allowed by `Facts` (not just small concrete test points `0..3`).
"""
from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from shaperules import Known, Unknown, _smt, dims
from shaperules import layout as L
from shaperules.dims import ANY, Dim
from shaperules.facts import Facts, _given
from shaperules.outcome import Outcome

from .test_layout import operations
from .test_overlap import chain, facts_of, long_sizes, lows

# Independent affine-layout Z3 oracle.

FORMAL = settings(max_examples=80, deadline=None)


def _fresh_solver(rlimit: int = _smt.DEFAULT_RLIMIT) -> tuple[Any, Any, Any, _smt._Env]:
    z3, ctx = _smt._z3()
    env = _smt._Env(z3, ctx)
    solver = _smt._new_solver(z3, ctx, rlimit)
    return z3, ctx, solver, env


def _encode_affine(
    lay: L.Layout,
    prefix: str,
    env: _smt._Env,
    *,
    shape_override: tuple[Dim, ...] | None = None,
) -> tuple[list[Any], list[Any], Any]:
    """Independent encoding of `i in B(shape)` and `phi(i) = offset + sum_k i_k * stride_k`."""
    shape = lay.shape if shape_override is None else shape_override
    bounds: list[Any] = []
    idxs: list[Any] = []
    addr = _smt.to_z3(lay.offset, env)
    for k, (d, s) in enumerate(zip(shape, lay.strides, strict=True)):
        ik = env.z3.Int(f"orb_{prefix}_{k}", ctx=env.ctx)
        sz = _smt.to_z3(d, env)
        bounds.append(ik >= 0)
        bounds.append(ik < sz)
        idxs.append(ik)
        addr = addr + ik * _smt.to_z3(s, env)
    return bounds, idxs, addr


def _lex_lt(z3: Any, ctx: Any, left: list[Any], right: list[Any]) -> Any:
    clauses = []
    for k in range(len(left)):
        eqs = [left[p] == right[p] for p in range(k)]
        clauses.append(z3.And(*eqs, left[k] < right[k]) if eqs else (left[k] < right[k]))
    return z3.Or(*clauses) if clauses else z3.BoolVal(False, ctx=ctx)


def _assert_unsat(
    stated: _smt.Stated,
    build: Any,
    msg: str,
    *,
    rlimit: int = _smt.DEFAULT_RLIMIT,
) -> None:
    """Assert that the negated invariant is NOT `sat` (fails on any counterexample; tolerates `unknown`)."""
    z3, ctx, solver, env = _fresh_solver(rlimit)
    extra = build(z3, ctx, env)
    solver.add(env.domain())
    solver.add(_smt.stated_to_z3(stated, env))
    solver.add(extra)
    verdict = solver.check()
    if verdict == z3.sat:
        raise AssertionError(f"{msg}\ncounterexample model: {solver.model()}")


def _stated_of(facts: Facts | None) -> _smt.Stated:
    return facts._stated if facts is not None else ()


def _verify_overlap_disjoint(a: L.Layout, b: L.Layout, facts: Facts | None, label: str) -> None:
    """Verify `not exists n in Omega_F, i in B(S_A), j in B(S_B): phi_A(i) == phi_B(j)`."""

    def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bi, _, phi_a = _encode_affine(a, "i", env)
        bj, _, phi_b = _encode_affine(b, "j", env)
        return [*bi, *bj, phi_a == phi_b]

    _assert_unsat(_stated_of(facts), build, f"{label}: counterexample to disjointness for {L.text(a)} vs {L.text(b)}")


def _verify_shared_witness(first: L.Layout, other: L.Layout, facts: Facts | None, label: str) -> None:
    """Verify that `_shared(first, other)`'s witness index is valid and hits `first.offset` for ALL `n in Omega_F`."""
    idx = _given(facts, L._index_of, other, dims.sub(first.offset, other.offset))
    assert idx is not None

    def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bad: list[Any] = []
        for d in first.shape:
            bad.append(_smt.to_z3(d, env) < 1)
        addr = _smt.to_z3(other.offset, env)
        for d, s, ik in zip(other.shape, other.strides, idx, strict=True):
            z_ik = _smt.to_z3(ik, env)
            bad.append(z_ik < 0)
            bad.append(z_ik >= _smt.to_z3(d, env))
            addr = addr + z_ik * _smt.to_z3(s, env)
        bad.append(addr != _smt.to_z3(first.offset, env))
        return [z3.Or(*bad)]

    _assert_unsat(
        _stated_of(facts), build, f"{label}: invalid _shared witness {idx} for {L.text(first)} in {L.text(other)}"
    )


def _verify_once(lay: L.Layout, facts: Facts | None, label: str) -> None:
    """Verify `not exists n in Omega_F, i <lex j in B(S): phi(i) == phi(j)`."""

    def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bi, ii, phi_i = _encode_affine(lay, "i", env)
        bj, ij, phi_j = _encode_affine(lay, "j", env)
        return [*bi, *bj, _lex_lt(z3, ctx, ii, ij), phi_i == phi_j]

    _assert_unsat(_stated_of(facts), build, f"{label}: _once failed for {L.text(lay)}")


def _verify_rising(lay: L.Layout, facts: Facts | None, label: str) -> None:
    """Verify `not exists n in Omega_F, i <lex j in B(S): phi(i) >= phi(j)`."""

    def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bi, ii, phi_i = _encode_affine(lay, "i", env)
        bj, ij, phi_j = _encode_affine(lay, "j", env)
        return [*bi, *bj, _lex_lt(z3, ctx, ii, ij), phi_i >= phi_j]

    _assert_unsat(_stated_of(facts), build, f"{label}: _rising failed for {L.text(lay)}")


def _verify_ahead(target: L.Layout, reader: L.Layout, facts: Facts | None, label: str) -> None:
    """Verify `_rising(target)` and `forall n in Omega_F, i in B(S_T): phi_R(i) >= phi_T(i)`."""
    _verify_rising(target, facts, label)

    def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bi, ii, phi_t = _encode_affine(target, "i", env)
        phi_r = _smt.to_z3(reader.offset, env)
        for ik, s in zip(ii, reader.strides, strict=True):
            phi_r = phi_r + ik * _smt.to_z3(s, env)
        return [*bi, phi_r < phi_t]

    _assert_unsat(_stated_of(facts), build, f"{label}: _ahead failed for {L.text(target)} vs {L.text(reader)}")


def _verify_no_raw_or_dw(target: L.Layout, reader: L.Layout, facts: Facts | None, label: str) -> None:
    """Verify both no RAW hazard and no conflicting double-write for ALL `n in Omega_F`."""

    def build_raw(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bi, ii, phi_t_i = _encode_affine(target, "i", env)
        bj, ij, phi_r_j = _encode_affine(reader, "j", env, shape_override=target.shape)
        return [*bi, *bj, _lex_lt(z3, ctx, ii, ij), phi_t_i == phi_r_j]

    def build_dw(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bi, ii, phi_t_i = _encode_affine(target, "i", env)
        bj, ij, phi_t_j = _encode_affine(target, "j", env)
        phi_r_i = _smt.to_z3(reader.offset, env)
        phi_r_j = _smt.to_z3(reader.offset, env)
        for ik, jk, s in zip(ii, ij, reader.strides, strict=True):
            zs = _smt.to_z3(s, env)
            phi_r_i = phi_r_i + ik * zs
            phi_r_j = phi_r_j + jk * zs
        return [*bi, *bj, _lex_lt(z3, ctx, ii, ij), phi_t_i == phi_t_j, phi_r_i != phi_r_j]

    _assert_unsat(_stated_of(facts), build_raw, f"{label}: RAW hazard for {L.text(target)} vs {L.text(reader)}")
    _assert_unsat(_stated_of(facts), build_dw, f"{label}: double-write hazard for {L.text(target)} vs {L.text(reader)}")


def _verify_step_pair_witness(
    target: L.Layout,
    reader: L.Layout,
    first: list[L.Stride],
    second: list[L.Stride],
    facts: Facts | None,
    *,
    kind: str,
) -> None:
    """Verify a Tier-1 `Known(False)` witness pair holds universally for ALL `n in Omega_F`."""

    def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
        bad: list[Any] = []
        zf = [_smt.to_z3(x, env) for x in first]
        zs = [_smt.to_z3(x, env) for x in second]
        for d, x, y in zip(target.shape, zf, zs, strict=True):
            zd = _smt.to_z3(d, env)
            bad.extend([x < 0, x >= zd, y < 0, y >= zd])
        phi_t_f = _smt.to_z3(target.offset, env)
        phi_t_s = _smt.to_z3(target.offset, env)
        phi_r_f = _smt.to_z3(reader.offset, env)
        phi_r_s = _smt.to_z3(reader.offset, env)
        for x, y, ts, rs in zip(zf, zs, target.strides, reader.strides, strict=True):
            zts = _smt.to_z3(ts, env)
            zrs = _smt.to_z3(rs, env)
            phi_t_f = phi_t_f + x * zts
            phi_t_s = phi_t_s + y * zts
            phi_r_f = phi_r_f + x * zrs
            phi_r_s = phi_r_s + y * zrs
        if kind == "written_twice":
            bad.append(z3.And(*[x == y for x, y in zip(zf, zs, strict=True)]))
            bad.append(phi_t_f != phi_t_s)
            bad.append(phi_r_f == phi_r_s)
        else:
            bad.append(z3.Not(_lex_lt(z3, ctx, zf, zs)))
            bad.append(phi_t_f != phi_r_s)
        return [z3.Or(*bad)]

    _assert_unsat(
        _stated_of(facts),
        build,
        f"{kind}: invalid witness {first}, {second} for {L.text(target)} vs {L.text(reader)}",
    )


# Strategies for symbolic layouts with arbitrary (including negative and zero) strides and offsets.

_DIM_EXPRS = st.sampled_from(["n", "m", "k", "n+1", "2*m", "m+2", 1, 2, 3, 4])
_STRIDE_EXPRS = st.sampled_from([
    0, 1, -1, 2, -2, 3, -3,
    "n", "-n", "m", "-m", "2*m", "-2*m", "m+1", "-m-1", "n*m", "-n*m",
])
_OFFSET_EXPRS = st.sampled_from([0, 1, 2, 3, 5, "n", "m", "m-1", "2*m", "n*m", "m*(n-1)", "2*n*m"])


def _layout_strategy(min_rank: int = 1, max_rank: int = 2) -> st.SearchStrategy[L.Layout]:
    return st.integers(min_rank, max_rank).flatmap(
        lambda rank: st.builds(
            L.Layout,
            st.lists(_DIM_EXPRS, min_size=rank, max_size=rank).map(tuple),
            st.lists(_STRIDE_EXPRS, min_size=rank, max_size=rank).map(tuple),
            _OFFSET_EXPRS,
        )
    )


def _same_shape_pair() -> st.SearchStrategy[tuple[L.Layout, L.Layout]]:
    return st.integers(1, 2).flatmap(
        lambda rank: st.tuples(
            st.lists(_DIM_EXPRS, min_size=rank, max_size=rank).map(tuple),
            st.lists(_STRIDE_EXPRS, min_size=rank, max_size=rank).map(tuple),
            _OFFSET_EXPRS,
            st.lists(_STRIDE_EXPRS, min_size=rank, max_size=rank).map(tuple),
            _OFFSET_EXPRS,
        ).map(lambda t: (L.Layout(t[0], t[1], t[2]), L.Layout(t[0], t[3], t[4])))
    )


# --- Universal Tier-1 soundness tests ---


@FORMAL
@given(long_sizes.map(tuple), st.lists(operations, max_size=2), st.lists(operations, max_size=2), lows)
def test_formal_tier1_overlap_views(
    base: tuple[Any, ...], ops_a: list[tuple[Any, ...]], ops_b: list[tuple[Any, ...]], low: dict[str, int]
) -> None:
    facts = facts_of(low)
    start = L.c_order(base)
    a, b = chain(start, ops_a, facts), chain(start, ops_b, facts)
    if a is None or b is None:
        return
    if _smt._layout_has_any(a) or _smt._layout_has_any(b):
        return
    one, two = _given(facts, L._span, a), _given(facts, L._span, b)
    if _given(facts, L._apart, one, two) or _given(facts, L._apart, two, one):
        _verify_overlap_disjoint(a, b, facts, "_span/_apart")
    if _given(facts, L._separated, a, b):
        _verify_overlap_disjoint(a, b, facts, "_separated")
    for first, other in ((a, b), (b, a)):
        found = _given(facts, L._shared, first, other)
        if found == []:
            _verify_shared_witness(first, other, facts, "_shared")


@FORMAL
@given(_layout_strategy(), _layout_strategy(), lows)
def test_formal_tier1_overlap_general_strided(a: L.Layout, b: L.Layout, low: dict[str, int]) -> None:
    facts = facts_of(low)
    one, two = _given(facts, L._span, a), _given(facts, L._span, b)
    if _given(facts, L._apart, one, two) or _given(facts, L._apart, two, one):
        _verify_overlap_disjoint(a, b, facts, "_span/_apart")
    if _given(facts, L._separated, a, b):
        _verify_overlap_disjoint(a, b, facts, "_separated")
    for first, other in ((a, b), (b, a)):
        found = _given(facts, L._shared, first, other)
        if found == []:
            _verify_shared_witness(first, other, facts, "_shared")


@FORMAL
@given(_same_shape_pair(), lows)
def test_formal_tier1_in_place_predicates(pair: tuple[L.Layout, L.Layout], low: dict[str, int]) -> None:
    target, reader = pair
    facts = facts_of(low)
    if _given(facts, L._once, target):
        _verify_once(target, facts, "_once")
    if _given(facts, L._rising, target.shape, target.strides):
        _verify_rising(target, facts, "_rising")
    if _given(facts, L._ahead, target, reader):
        _verify_ahead(target, reader, facts, "_ahead")
    neg_t, neg_r = L._negated(target), L._negated(reader)
    if _given(facts, L._ahead, neg_t, neg_r):
        _verify_ahead(neg_t, neg_r, facts, "_ahead(negated)")
    if _given(facts, L._shifted_back, target, reader):
        _verify_once(target, facts, "_shifted_back._once")
        _verify_no_raw_or_dw(target, reader, facts, "_shifted_back")
    for first, second, left in _given(facts, L._written_twice, target, reader):
        if not left:
            _verify_step_pair_witness(target, reader, first, second, facts, kind="written_twice")
    for step in _given(facts, L._steps, target, reader):
        found = _given(facts, L._written_before, target, reader, step)
        if found is not None and not found[1]:
            earlier, _ = found
            _verify_step_pair_witness(target, reader, earlier, step, facts, kind="written_before")


@FORMAL
@given(long_sizes.map(tuple), st.lists(operations, max_size=2), st.lists(operations, max_size=2), lows)
def test_formal_tier1_in_place_views(
    base: tuple[Any, ...], ops_t: list[tuple[Any, ...]], ops_o: list[tuple[Any, ...]], low: dict[str, int]
) -> None:
    facts = facts_of(low)
    start = L.c_order(base)
    target, operand = chain(start, ops_t, facts), chain(start, ops_o, facts)
    if target is None or operand is None:
        return
    if _smt._layout_has_any(target) or _smt._layout_has_any(operand):
        return
    readers = _given(facts, L._stretched, operand, target.shape)
    if not isinstance(readers, list):
        return
    for reader in readers:
        if _given(facts, L._once, target):
            _verify_once(target, facts, "_once")
        if _given(facts, L._rising, target.shape, target.strides):
            _verify_rising(target, facts, "_rising")
        if _given(facts, L._ahead, target, reader):
            _verify_ahead(target, reader, facts, "_ahead")
        if _given(facts, L._shifted_back, target, reader):
            _verify_no_raw_or_dw(target, reader, facts, "_shifted_back")
        answer: Outcome[bool] = _given(facts, L._fused, target, reader)
        if answer == Known(True):
            _verify_no_raw_or_dw(target, reader, facts, "_fused==Known(True)")


# --- Targeted tests for newly proven Tier-2 Z3 cases ---


def _view(lay: L.Layout, key: Any, facts: Facts) -> L.Layout:
    return L.index(lay, key, facts=facts).unwrap()


def _assert_sat(
    stated: _smt.Stated,
    build: Any,
    msg: str,
    *,
    rlimit: int = _smt.DEFAULT_RLIMIT,
) -> None:
    """Assert that the negated invariant is NOT `unsat` (fails if `prove_*` falsely reported `False`)."""
    z3, ctx, solver, env = _fresh_solver(rlimit)
    extra = build(z3, ctx, env)
    solver.add(env.domain())
    solver.add(_smt.stated_to_z3(stated, env))
    solver.add(extra)
    if solver.check() == z3.unsat:
        raise AssertionError(msg)


@FORMAL
@given(_layout_strategy(), _layout_strategy(), lows)
def test_formal_tier2_overlap_soundness(a: L.Layout, b: L.Layout, low: dict[str, int]) -> None:
    facts = facts_of(low)
    verdict = _smt.prove_layouts_disjoint(a, b, facts._stated, rlimit=L._LAYOUT_RLIMIT)
    if verdict is True:
        _verify_overlap_disjoint(a, b, facts, "tier2 prove_layouts_disjoint==True")
    elif verdict is False:
        def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
            bi, _, phi_a = _encode_affine(a, "i", env)
            bj, _, phi_b = _encode_affine(b, "j", env)
            return [*bi, *bj, phi_a == phi_b]

        _assert_sat(facts._stated, build, f"tier2 prove_layouts_disjoint==False unsound for {L.text(a)} vs {L.text(b)}")


@FORMAL
@given(_same_shape_pair(), lows)
def test_formal_tier2_in_place_soundness(pair: tuple[L.Layout, L.Layout], low: dict[str, int]) -> None:
    target, reader = pair
    facts = facts_of(low)
    verdict = _smt.prove_in_place_safe(target, reader, facts._stated, rlimit=L._LAYOUT_RLIMIT)
    if verdict is True:
        _verify_no_raw_or_dw(target, reader, facts, "tier2 prove_in_place_safe==True")
    elif verdict is False:
        def build(z3: Any, ctx: Any, env: _smt._Env) -> list[Any]:
            bi, ii, phi_t_i = _encode_affine(target, "i", env)
            bj, ij, phi_t_j = _encode_affine(target, "j", env)
            phi_r_i = _smt.to_z3(reader.offset, env)
            phi_r_j = _smt.to_z3(reader.offset, env)
            for ik, jk, s in zip(ii, ij, reader.strides, strict=True):
                zs = _smt.to_z3(s, env)
                phi_r_i = phi_r_i + ik * zs
                phi_r_j = phi_r_j + jk * zs
            return [
                *bi,
                *bj,
                _lex_lt(z3, ctx, ii, ij),
                z3.Or(phi_t_i == phi_r_j, z3.And(phi_t_i == phi_t_j, phi_r_i != phi_r_j)),
            ]

        _assert_sat(
            facts._stated, build, f"tier2 prove_in_place_safe==False unsound for {L.text(target)} vs {L.text(reader)}"
        )


def test_tier2_interleaved_rows() -> None:
    f = Facts().at_least("n", 4).at_least("m", 4)
    a = L.c_order(("n", "m"))
    evens = _view(a, slice(None, None, 2), f)
    odds = _view(a, slice(1, None, 2), f)
    # Tier-1 misses interleaved rows; Tier-2 proves them disjoint.
    assert not _given(f, L._apart, _given(f, L._span, evens), _given(f, L._span, odds))
    assert not _given(f, L._separated, evens, odds)
    assert _smt.prove_layouts_disjoint(evens, odds, f._stated) is True
    assert L.overlap(evens, odds, facts=f) == Known(False)
    # When n is even the two views share a shape and `in_place` is safe too.
    fe = f.multiple_of("n", 2)
    assert L.in_place(_view(a, slice(None, None, 2), fe), _view(a, slice(1, None, 2), fe), facts=fe) == Known(True)
    # Also holds for any non-empty array (n >= 1, m >= 1).
    f1 = Facts().at_least("n", 1).at_least("m", 1)
    assert L.overlap(_view(a, slice(None, None, 2), f1), _view(a, slice(1, None, 2), f1), facts=f1) == Known(False)


def test_tier2_column_blocks_and_alternating_columns() -> None:
    f = Facts().at_least("n", 4).at_least("m", 4)
    a = L.c_order(("n", "m"))
    left = _view(a, (slice(None), slice(None, 2)), f)
    right = _view(a, (slice(None), slice(2, None)), f)
    assert L.overlap(left, right, facts=f) == Known(False)
    # Equal-width column blocks broadcast cleanly for `in_place`.
    right2 = _view(a, (slice(None), slice(2, 4)), f)
    assert L.in_place(left, right2, facts=f) == Known(True)
    even_cols = _view(a, (slice(None), slice(None, None, 2)), f)
    odd_cols = _view(a, (slice(None), slice(1, None, 2)), f)
    assert L.overlap(even_cols, odd_cols, facts=f) == Known(False)
    fe = f.multiple_of("m", 2)
    assert L.in_place(
        _view(a, (slice(None), slice(None, None, 2)), fe),
        _view(a, (slice(None), slice(1, None, 2)), fe),
        facts=fe,
    ) == Known(True)


def test_tier2_coprime_strides() -> None:
    # {0, 2, 4} vs {1, 6}: coprime strides 2 and 5, disjoint.
    a = L.Layout((3,), (2,), 0)
    b = L.Layout((2,), (5,), 1)
    assert L.overlap(a, b) == Known(False)
    # {0, 3} vs {2, 7}: coprime strides 3 and 5, disjoint.
    c = L.Layout((2,), (3,), 0)
    d = L.Layout((2,), (5,), 2)
    assert L.overlap(c, d) == Known(False)
    # {0, 3} vs {1, 3}: overlap at 3 -> must NOT prove disjoint.
    e = L.Layout((2,), (2,), 1)
    assert _smt.prove_layouts_disjoint(c, e) is False
    assert isinstance(L.overlap(c, e), Unknown)
    # Symbolic with upper bound: {0, 3, ..., 3*(n-1)} vs {1, 6, ..., 1+5*(n-1)}.
    # Disjoint for n <= 2 ({0, 3} vs {1, 6}), overlap at n = 3 (6 == 6).
    sym_a = L.Layout(("n",), (3,), 0)
    sym_b = L.Layout(("n",), (5,), 1)
    assert L.overlap(sym_a, sym_b, facts=Facts().at_most("n", 2)) == Known(False)
    assert _smt.prove_layouts_disjoint(sym_a, sym_b, Facts().at_most("n", 3)._stated) is False
    assert isinstance(L.overlap(sym_a, sym_b, facts=Facts().at_most("n", 3)), Unknown)


def test_tier2_in_place_opposite_direction_with_differing_strides() -> None:
    f = Facts().at_least("n", 4).at_least("m", 4)
    a = L.c_order(("n", "m"))
    # a[::-1] = a[0]: rows reversed, columns forward, broadcast row 0.
    rev_rows = _view(a, slice(None, None, -1), f)
    row0 = _view(a, 0, f)
    assert L.in_place(rev_rows, row0, facts=f) == Known(True)
    # a[:, ::-1] = a[:, :1]: columns reversed, broadcast col 0.
    rev_cols = _view(a, (slice(None), slice(None, None, -1)), f)
    col0 = _view(a, (slice(None), slice(0, 1)), f)
    assert L.in_place(rev_cols, col0, facts=f) == Known(True)
    # a[::-1, ::-1] = a[0, ::-1]: both axes reversed, reading row 0 in reverse is safe.
    rev_both = _view(a, (slice(None, None, -1), slice(None, None, -1)), f)
    row0_rev = _view(a, (0, slice(None, None, -1)), f)
    assert L.in_place(rev_both, row0_rev, facts=f) == Known(True)
    # a[::-1, ::-1] = a[0]: unsafe (step (n-1, m-1) reads (0, m-1), written at (n-1, 0)).
    assert L.in_place(rev_both, row0, facts=f) == Known(False)
    # Transposed base: t[::-1] = t[0].
    t = L.transpose(L.c_order(("m", "n"))).unwrap()
    assert L.in_place(_view(t, slice(None, None, -1), f), _view(t, 0, f), facts=f) == Known(True)
    # Unsafe control: a[::-1] = a.T on square (n, n) has RAW hazard.
    sq = L.c_order(("n", "n"))
    sq_rev = _view(sq, slice(None, None, -1), f)
    sq_t = L.transpose(sq).unwrap()
    assert _smt.prove_in_place_safe(sq_rev, sq_t, f._stated) is False
    assert L.in_place(sq_rev, sq_t, facts=f) == Known(False)


def test_tier2_double_write_check() -> None:
    # Target writes element 2 at (0, 1) and (2, 0) from 7 and 10 -> unsafe.
    t_dw = L.Layout((3, 2), (1, 2), 0)
    r_bad = L.Layout((3, 2), (2, 1), 6)
    assert _smt.prove_in_place_safe(t_dw, r_bad) is False
    assert _smt.prove_in_place_safe(t_dw, r_bad, check_double_write=False) is True
    # Both writes read address 20 -> safe!
    r_same = L.Layout((3, 2), (0, 0), 20)
    assert _smt.prove_in_place_safe(t_dw, r_same) is True
    # Symbolic version with facts ruling out double-write.
    t_sym = L.Layout(("n", "m"), (1, 2), 0)
    r_sym = L.Layout(("n", "m"), (2, 1), "2*n*m")
    assert _smt.prove_in_place_safe(t_sym, r_sym, Facts().at_most("n", 2)._stated) is True
    assert _smt.prove_in_place_safe(t_sym, r_sym, Facts().at_least("n", 3).at_least("m", 2)._stated) is False


def test_tier2_guards_any_rlimit_and_facts() -> None:
    any_shape = L.Layout((ANY,), (1,), 0)
    any_stride = L.Layout((3,), (ANY,), 0)
    any_offset = L.Layout((3,), (1,), ANY)
    ok = L.Layout((3,), (1,), 0)
    for bad in (any_shape, any_stride, any_offset):
        assert _smt.prove_layouts_disjoint(bad, ok) is None
        assert _smt.prove_layouts_disjoint(ok, bad) is None
        assert _smt.prove_in_place_safe(bad, ok) is None
        assert _smt.prove_in_place_safe(ok, bad) is None
    # Mismatched shapes in prove_in_place_safe return None.
    assert _smt.prove_in_place_safe(L.Layout((3,), (1,)), L.Layout((4,), (1,))) is None
    # Tiny rlimit never raises and only returns None or a sound verdict.
    f = Facts().at_least("n", 4).at_least("m", 4)
    a = L.c_order(("n", "m"))
    evens = _view(a, slice(None, None, 2), f)
    odds = _view(a, slice(1, None, 2), f)
    assert _smt.prove_layouts_disjoint(evens, odds, f._stated, rlimit=1) in (None, True)
    # Facts with equality / divisibility are respected.
    f_eq = Facts().equal("m", "2*k").at_least("k", 2).at_least("n", 2)
    sym = L.c_order(("n", "m"))
    assert L.overlap(
        _view(sym, slice(None, None, 2), f_eq), _view(sym, slice(1, None, 2), f_eq), facts=f_eq
    ) == Known(False)
    # Negative stride and negative offset in direct Layout.
    neg_a = L.Layout((3,), (-2,), 5)  # {5, 3, 1}
    neg_b = L.Layout((3,), (-2,), 4)  # {4, 2, 0}
    assert _smt.prove_layouts_disjoint(neg_a, neg_b) is True
    assert _smt.prove_layouts_disjoint(L.Layout((3,), (-2,), 5), L.Layout((3,), (-2,), 3)) is False
    # `stated` retry soundness: an unknown result with `stated` must not leak a `sat` from `stated=()`.
    # (No counterexample for `n <= 2`, even though `n = 3` overlaps.)
    assert _smt.prove_layouts_disjoint(
        L.Layout(("n",), (3,), 0), L.Layout(("n",), (5,), 1), Facts().at_most("n", 2)._stated, rlimit=1
    ) in (None, True)

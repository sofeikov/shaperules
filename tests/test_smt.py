"""Tests for the isolated Z3-backed SMT proof layer and the reproducers it resolves (#263)."""
from __future__ import annotations

import itertools
import random
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from functools import reduce
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _points, _smt, _witness, cases, dims, forms
from shaperules.cases import all_of, any_of, compare, divides
from shaperules.chains import Chain, Ref, Step
from shaperules.dims import ANY, Dim
from shaperules.facts import Contradiction, Facts
from shaperules.matching import Bindings
from shaperules.outcome import Known, Outcome, Refused, Unknown


def test_floor_division_matches_python_on_negative_dividends() -> None:
    z3, ctx = _smt._z3()
    env = _smt._Env(z3, ctx)
    solver = _smt._new_solver(z3, ctx, _smt.DEFAULT_RLIMIT)
    diff = dims.sub(dims.sym("a"), dims.sym("b"))
    assert isinstance(diff, forms.PolyForm)
    # Test both `dims.floordiv` and a raw `Floor` over a negative dividend.
    floored = _smt.to_z3(dims.floordiv(diff, 3), env)
    raw_floor = _smt.to_z3(forms.atom(forms.Floor(diff, 3)), env)
    solver.add(*env.domain(), env.var("a") == 1, env.var("b") == 2)
    assert solver.check() == z3.sat
    model = solver.model()
    assert model.eval(floored).as_long() == (1 - 2) // 3
    assert model.eval(raw_floor).as_long() == (1 - 2) // 3


def test_any_slots_do_not_alias() -> None:
    # Two ANY values are distinct fresh variables, so they are neither proven equal nor unequal.
    assert _smt.prove_poly((), ANY, "==", ANY) is False
    assert _smt.prove_poly((), ANY, "!=", ANY) is False
    assert _smt.joint_unsat((("meet", ANY, 2), ("meet", ANY, 3))) is False


def test_find_model_and_unique_filtering() -> None:
    facts = Facts().equal("u", "2*a + 3*b").equal("u", 13).equal("v", "3*a + 2*b").equal("v", 12)
    model = _smt.find_model(facts._stated)
    assert model is not None
    assert model["a"] == 2 and model["b"] == 3
    verdict, pinned = _smt.solve_unique([(dims.dim("a + b"), 5), (dims.dim("a - b"), 1)], ["a", "b"])
    assert verdict == "sat"
    assert pinned == {"a": 3, "b": 2}
    # Underdetermined system pins nothing.
    verdict2, pinned2 = _smt.solve_unique([(dims.dim("a + b"), 5)], ["a", "b"])
    assert verdict2 == "sat"
    assert pinned2 == {}


def test_rlimit_returns_inconclusive() -> None:
    # A tiny rlimit should never raise or fabricate a proof.
    res = _smt.prove_poly((), dims.dim("a*a*a + b*b*b - c*c*c"), "!=", 0, rlimit=1)
    assert res in (None, False)


def test_facts_coupled_linear_systems_and_contradictions() -> None:
    f = Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "3*a+2*b").equal("v", 12)
    assert f.bounds("a") == (2, 2)
    assert f.bounds("b") == (3, 3)

    with pytest.raises(Contradiction):
        Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "4*a+6*b").equal("v", 24)


def test_facts_transitive_inequality_chain() -> None:
    f = Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d")
    assert dims.never_negative("d - a", facts=f) is True
    sliced = sr.index(("d",), slice(dims.sym("a"), dims.sym("d")), facts=f)
    assert isinstance(sliced, Known)
    assert dims.equal(sliced.value[0], "d - a", facts=f)


def test_dims_floor_quadratic_and_frobenius() -> None:
    assert dims.equal("n//2 + (n+1)//2", "n") is True
    assert dims.never_negative("n*n - 3*n + 2") is True
    assert dims.never_negative("n*n - 2*n*m + m*m") is True
    assert dims.can_be("2*a + 3*b", 1) is False
    assert dims.unequal("2*a + 3*b", 1) is True
    assert dims.can_be("3*a + 5*b", 7) is False
    assert dims.can_be("2*a + 3*b", 5) is True


def test_condition_under_via_smt() -> None:
    f = Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d")
    assert compare("d", ">=", "a").under(f) is True
    assert compare("d", "<=", "a").under(Facts().at_most("a", "b - 1").at_most("b", "c").at_most("c", "d")) is False
    assert divides("n*n + n", 2).under() is True
    assert all_of(compare("a + b", "==", 5), compare("a + b", "==", 6)).under() is False


def test_reshape_smt_divisibility_and_fixed_fallthrough() -> None:
    even = sr.reshape(("n", "n+1"), (2, -1))
    assert isinstance(even, Known)
    assert dims.equal(even.value[0], 2)
    assert dims.equal(even.value[1], "(n*n + n)//2")

    even_four = sr.reshape(("n+1", "2*n"), (2, 2, -1))
    assert isinstance(even_four, Known)
    assert dims.equal(even_four.value[2], "(n*n + n)//2")

    odd_never = sr.reshape(("2*n + 1", "2*m + 1"), (2, -1))
    assert isinstance(odd_never, Refused)
    assert odd_never.refusal.kind == "reshape-size"

    f = Facts().equal("m", "n")
    r = sr.reshape(("n", "n"), ("m", -1), facts=f)
    assert isinstance(r, Unknown)
    assert r.cases is not None
    assert str(r.cases.valid) == "m >= 1"


def test_match_shapes_smt() -> None:
    assert sr.match_shapes({"x": ("a+b", "a-b")}, {"x": (10, 2)}) == Known(Bindings({"a": 6, "b": 4}))
    assert sr.match_shapes({"x": ("a*a",)}, {"x": (9,)}) == Known(Bindings({"a": 3}))
    f = Facts().equal("a", 2).equal("z", 99)
    res = sr.match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=f)
    assert res == Known(Bindings({"a": 2, "b": 3}))
    assert "z" not in res.value.dims

    bad = sr.match_shapes({"x": ("a+b", "2*a+2*b")}, {"x": (5, 11)})
    assert isinstance(bad, Refused)
    assert bad.refusal.kind == "match-size"

    bad_facts = sr.match_shapes({"x": ("a+b",)}, {"x": (1,)}, facts=Facts().at_least("a", 2))
    assert isinstance(bad_facts, Refused)
    assert bad_facts.refusal.kind == "match-facts"


def test_cross_axis_joint_unsat_and_likely() -> None:
    f = Facts().at_least("n", 2)
    b = sr.broadcast(("n", "n"), (2, 3), facts=f)
    assert isinstance(b, Refused)
    assert b.refusal.kind == "broadcast"

    bt = sr.broadcast_to(("n", "n"), (2, 3), facts=f)
    assert isinstance(bt, Refused)
    assert bt.refusal.kind == "broadcast-to"

    mm = sr.matmul(("n", 2, "n"), (3, 4, 5))
    assert isinstance(mm, Unknown)
    assert isinstance(mm.likely, Refused) and mm.likely.refusal.kind == "matmul-core"
    assert mm.cases is not None and mm.cases.valid.under() is False

    mm_batch = sr.matmul(("n", "n", 2, 4), (2, 3, 4, 5), facts=f)
    assert isinstance(mm_batch, Refused)
    assert mm_batch.refusal.kind == "matmul-batch"

    mm_core = sr.matmul(("n-5", 2, "n"), (3, 4, 5))
    assert isinstance(mm_core, Refused)
    assert mm_core.refusal.kind == "matmul-core"

    td = sr.tensordot(("a+b", "a-b"), (10, 3), axes=2)
    assert isinstance(td, Refused)
    assert td.refusal.kind == "tensordot-size"

    vc = sr.vecdot(("n", "n"), (3, 4))
    assert isinstance(vc, Unknown)
    assert isinstance(vc.likely, Refused) and vc.likely.refusal.kind == "vecdot-core"
    assert vc.cases is not None and vc.cases.valid.under() is False

    vc_batch = sr.vecdot(("n", "n", 4), (2, 3, 4), facts=f)
    assert isinstance(vc_batch, Refused)
    assert vc_batch.refusal.kind == "vecdot-batch"

    cc = sr.concatenate([("a", "a+b", "a-b"), ("a", 10, 3)], axis=0)
    assert isinstance(cc, Refused)
    assert cc.refusal.kind == "join-mismatch"

    # Without facts, broadcast(("n", "n"), (2, 3)) can succeed at n=1, but likely is Refused.
    b_open = sr.broadcast(("n", "n"), (2, 3))
    assert isinstance(b_open, Unknown)
    assert isinstance(b_open.likely, Refused)


@given(n=st.integers(min_value=0, max_value=30))
@settings(max_examples=30, deadline=None)
def test_floor_identity_property(n: int) -> None:
    lhs: Dim = dims.dim("n//2 + (n+1)//2")
    assert dims.equal(lhs, "n")
    assert forms.evaluate(lhs, {"n": n}) == n


def test_facts_monotonicity_under_rlimit_fallback() -> None:
    # Issue #273: adding k >= 1 pushed Z3's NIA search past DEFAULT_RLIMIT (100_000).
    ops = [("k*n+1", "k*m+1", 0), ("m", "n//2*n", 0)]
    f = Facts().at_least("k", 1)
    plain = sr.concatenate(ops, -1)
    with_facts = sr.concatenate(ops, -1, facts=f)
    assert isinstance(plain, Refused) and plain.refusal.kind == "join-mismatch"
    assert isinstance(with_facts, Refused) and with_facts.refusal.kind == "join-mismatch"

    s0 = (dims.dim("k*n+1"), dims.dim("k*m+1"), 0)
    s1 = (dims.dim("m"), dims.dim("n//2*n"), 0)
    constraints = (("meet", s0[0], s1[0]), ("meet", s0[1], s1[1]))
    sizes = (s0[0], s0[1], s1[0], s1[1])
    assert _smt.joint_unsat(constraints, sizes=sizes, stated=()) is True
    assert _smt.joint_unsat(constraints, sizes=sizes, stated=f._stated) is True

    # Other proof entry points also preserve unconditional proofs under non-empty stated facts.
    assert _smt.prove_poly(f._stated, dims.dim("n//2 + (n+1)//2"), "==", dims.dim("n")) is True
    assert _smt.prove_divides(f._stated, dims.dim("n*n + n"), 2) is True
    assert _smt.prove_condition(f._stated, compare("n//2 + (n+1)//2", "==", "n")) is True


def test_smt_cache_keys_normalized_for_default_and_explicit_rlimit() -> None:
    # Issue #276: omitted default kwargs vs. explicit rlimit must hit the same lru_cache entry.
    s0 = (dims.dim("n//2*k"), dims.dim("m*n"))
    s1 = (dims.dim("2*m"), dims.dim("k*k+1"))
    cs = (("meet", s0[0], s1[0]), ("meet", s0[1], s1[1]))
    szs = (s0[0], s0[1], s0[0], s0[1], s1[0], s1[1], dims.dim("k"))
    _smt._joint_unsat_cached.cache_clear()
    first = _smt.joint_unsat(cs, sizes=szs, stated=())
    after_first = _smt._joint_unsat_cached.cache_info()
    second = _smt.joint_unsat(cs, sizes=szs, stated=(), rlimit=_smt.DEFAULT_RLIMIT)
    after_second = _smt._joint_unsat_cached.cache_info()
    assert first == second
    assert after_second.hits == after_first.hits + 1
    assert after_second.misses == after_first.misses

    # sr.stack with and without Facts(n >= 1) agree on the #276 case.
    ops = [("n//2*k", "m*n", ANY), ("n//2*k", "m*n", ANY), ("2*m", "k*k+1", "k")]
    plain = sr.stack(ops, 0)
    with_facts = sr.stack(ops, 0, facts=Facts().at_least("n", 1))
    assert type(plain) is type(with_facts)
    if isinstance(plain, Refused):
        assert isinstance(with_facts, Refused) and with_facts.refusal.raises == plain.refusal.raises


def _forget() -> None:
    """Empty the caches of the proofs, so that every question reaches Z3 again."""
    for module in (_smt, _points, _witness, cases, dims, forms):
        for value in list(vars(module).values()):
            if hasattr(value, "cache_clear"):
                value.cache_clear()


def _condition_limits(monkeypatch: pytest.MonkeyPatch, call: Callable[[], Any]) -> tuple[list[int], Any]:
    """The resource limit of each question a call asks about a whole condition, and what it returns."""
    limits: list[int] = []
    both, one = _smt._prove_condition_cached, _points._all_alike
    with monkeypatch.context() as patched:
        patched.setattr(_smt, "_prove_condition_cached", lambda *args: limits.append(args[2]) or both(*args))
        patched.setattr(_points, "_all_alike", lambda *args: limits.append(args[3]) or one(*args))
        out = call()
    return limits, out


def contexts(monkeypatch: pytest.MonkeyPatch, call: Callable[[], Any]) -> tuple[int, Any]:
    """How many Z3 contexts a call makes when nothing was asked before, and what it returns. No clock is read."""
    _forget()
    made: list[None] = []
    new = _smt._z3
    with monkeypatch.context() as patched:
        patched.setattr(_smt, "_z3", lambda: made.append(None) or new())
        out = call()
    return len(made), out


@pytest.mark.parametrize("earlier", [0, 3, 5, 8])
def test_answers_do_not_depend_on_earlier_calls(earlier: int) -> None:
    # Issue #279: in a context shared by all queries, only 5 earlier calls or more gave `Contradiction`.
    _forget()
    for i in range(earlier):
        dims.equal(f"(a+{i})//3 + b*b", "c//2 + d", Facts())
    f = Facts().equal("b", "e*f + d").equal("u", "7*d + 5*e + 6*f + 1").equal("u", 26)
    with pytest.raises(Contradiction):
        f.equal("v", "3*a + 7*b + 3*c + 1").equal("v", 21)


def _hard_questions(count: int) -> list[tuple[_smt.Stated, Dim, int]]:
    """Nonlinear systems, some near or past what `rlimit` allows, each with a formula and a value."""
    r = random.Random(279)

    def formula() -> Dim:
        products = ("*".join(r.choices("abcde", k=r.randint(1, 3))) for _ in range(3))
        text = " + ".join(f"{r.randint(1, 9)}*{product}" for product in products)
        return dims.dim(f"({text})//{r.randint(2, 7)}" if r.random() < 0.3 else text)

    out: list[tuple[_smt.Stated, Dim, int]] = []
    for _ in range(count):
        stated: list[tuple[str, str, Dim]] = []
        for i in range(r.randint(1, 3)):
            stated += [(f"y{i}", "==", formula()), (f"y{i}", "==", r.randint(5, 300))]
        stated += [(r.choice("abcde"), ">=", r.randint(1, 4)), (r.choice("abcde"), "<=", formula())]
        out.append((tuple(stated), formula(), r.randint(1, 400)))
    return out


def test_answers_do_not_depend_on_order_or_threads() -> None:
    questions = _hard_questions(16)

    def ask(i: int, order: random.Random | None = None) -> Any:
        stated, size, value = questions[i]
        if order is not None:
            stated = tuple(order.sample(stated, len(stated)))
        return _smt.unique_from_stated(stated, "abcde"), _smt.prove_poly(stated, size, "!=", value)

    _forget()
    want = [ask(i) for i in range(len(questions))]
    _forget()
    assert [ask(i, random.Random(1)) for i in reversed(range(len(questions)))] == want[::-1]
    _forget()
    got: dict[int, Any] = {}
    threads = [
        threading.Thread(target=lambda first: got.update({i: ask(i) for i in range(first, 16, 4)}), args=(first,))
        for first in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [got[i] for i in range(len(questions))] == want


def test_hard_systems_return() -> None:
    # Issue #279: `rlimit` did not bound these. The first took minutes at 9 facts, and the second at 12 axes.
    f = Facts()
    for i in range(12):
        f = f.equal(f"y{i}", f"x{i}*x{i + 1} + x{i + 2} - {i}")
    sizes = tuple(f"a{i}*a{i + 1}+a{i + 2}" for i in range(12))
    assert isinstance(sr.match_shapes({"x": sizes}, {"x": tuple(100 + 7 * i for i in range(12))}), Unknown)
    # A system in two names, which the exact real-algebra step alone does not finish.
    small = (("u", "==", dims.dim("460668*b*b - 14398*a")), ("u", "==", 207744), ("v", "==", dims.dim("a*a + 43")),
             ("v", "==", dims.dim("236361*a*b - 189022*b*b + 896116*a - 284512*b")))
    assert _smt.check_stated_sat(small) in (None, False)


def test_six_distinct_names_do_not_fit_five_values() -> None:
    names = [f"p{i}" for i in range(6)]
    f = Facts()
    for name in names:
        f = f.at_most(name, 4)
    with pytest.raises(Contradiction):
        for a, b in itertools.combinations(names, 2):
            f = f.not_equal(a, b)


def test_an_integer_too_long_for_z3_is_undecided() -> None:
    # Issue #279: Python refuses to convert more than 4300 digits, and that `ValueError` reads as a contradiction.
    big = 10**4400
    assert dims.can_be("n*n", big)
    assert not dims.unequal("n*n + m", big, Facts())
    assert _smt.solve_unique([(dims.dim("n*m"), big)], ["n", "m"]) == ("unknown", {})
    # A fact with such an integer is left out, and what holds without it is still proven.
    f = Facts().at_least("k", 1).equal("n", big)
    assert _smt.prove_poly(f._stated, dims.dim("m//2 + (m+1)//2"), "==", dims.dim("m")) is True
    assert _smt.check_stated_sat(f._stated) is None
    # A divisor is an integer of the question too; divisors past MAX_COEFF_BITS degrade to ANY.
    assert dims.at_most(dims.floordiv("n*m", big), 3) is False
    assert dims.floordiv("n*m", 10**150) is sr.ANY
    assert _smt.prove_poly((), dims.floordiv("n*m", 10**70), "<=", dims.dim("n*m")) is True
    assert _smt.prove_poly((), dims.floordiv("n*m", 10**200), "<=", dims.dim("n*m")) is False
    # The value Z3 finds may be longer than the integers it was given.
    long = 10**600
    products = [(dims.dim("a"), long), (dims.dim("b"), long), (dims.dim("c"), long), (dims.dim("d"), dims.dim("a*b*c"))]
    assert _smt.solve_unique([*products, (dims.dim("e"), dims.dim("a*b*c*d"))], "abcde")[0] != "unsat"


def test_a_deep_condition_asks_z3_a_bounded_number_of_times(monkeypatch: pytest.MonkeyPatch) -> None:
    # Issue #279: each level asked about its whole subtree, so the work was quadratic in the depth.
    condition = compare("a0*b0", ">=", "c0 + 1")
    for i in range(1, 200):
        condition = (all_of if i % 2 else any_of)(condition, compare(f"a{i % 5}*b{i % 7}", ">=", f"c{i % 3} + {i}"))
    asked: list[object] = []
    prove = _smt.prove_condition
    monkeypatch.setattr(_smt, "prove_condition", lambda stated, c, **kw: asked.append(c) or prove(stated, c, **kw))
    assert condition.under(Facts().at_least("a0", 1)) is None
    assert 0 < len(asked) <= 40


@pytest.mark.parametrize(("size", "never"), [
    ("n*n + m*m - 2*n*m", True),
    ("n*n + m*m - 3*n*m", False),
    ("4*n*n - 4*n + 1", True),
    ("n*n + m*m + k*k - n*m - m*k - n*k", True),
    ("n*n - 2*n*m + m*m - m", False),
    ("n*n - m", False),
    ("n*n - 2*n", False),
])
def test_a_sum_of_squares_is_never_negative(size: str, never: bool) -> None:
    assert dims.never_negative(size) is never
    form = dims.sub(dims.dim(size), 0)
    assert isinstance(form, forms.PolyForm)
    assert _smt._never_negative_quadratic(form) is never



@pytest.mark.parametrize(("a", "b"), [("n*n", "2*n+1"), ("n*n", "n*m*n + 2*n + 1"), ("4*n*n", "2*m + 1"), ("n", "m")])
def test_no_facts_are_the_empty_facts(a: str, b: str) -> None:
    # Issue #280: `unequal` did not ask Z3 where `facts` was None.
    for ask in (dims.equal, dims.unequal):
        assert ask(a, b) == ask(a, b, Facts())
    for bound in (dims.never_negative, dims.never_positive):
        assert bound(dims.sub(a, b)) == bound(dims.sub(a, b), Facts())
    calls = (
        lambda **kw: sr.matmul(("a", a), (b, "b"), **kw),
        lambda **kw: sr.concatenate([("a", a), ("a", b)], 0, **kw),
        lambda **kw: sr.reshape((a, 3), (b, 3), **kw),
    )
    for call in calls:
        assert type(call()) is type(call(facts=Facts()))


def _refusal(answer: Any) -> Any:
    assert isinstance(answer, Refused), answer
    return answer.refusal


def test_a_joint_refusal_blames_the_axes_that_conflict() -> None:
    # Issue #280: the last axis in doubt was named, whether or not it took part.
    f = Facts().at_least("m", 3)
    assert _refusal(sr.broadcast(("n-1", "n-2"), ("2*n", "m"), ("n-2", 3), facts=f)).axis == -2
    joined = _refusal(sr.concatenate([("a+b", "a-b", "k", 1), (10, 3, "m", 1)], axis=3))
    assert (joined.axis, joined.sizes) == (None, ())
    assert "axes 0 and 1" in joined.message
    stacked = _refusal(sr.stack([("k", "a+b", "a-b"), ("m", 10, 3)]))
    assert stacked.axis is None and "axes 1 and 2" in stacked.message
    two = Facts().at_least("n", 2)
    wide = _refusal(sr.broadcast(("n", "n", "k"), (2, 3, "m"), facts=two))
    assert wide.axis is None and "axes -3 and -2" in wide.message
    to = _refusal(sr.broadcast_to(("n", "n", "k"), (2, 3, "m"), facts=two))
    assert to.axis is None and "axes -3 and -2" in to.message
    batch = _refusal(sr.matmul(("n", "n", "k", 2, 4), (2, 3, "m", 4, 5), facts=two))
    assert (batch.kind, batch.axis) == ("matmul-batch", None) and "axes -3 and -2" in batch.message
    likely = sr.broadcast(("n", "n", "k"), (2, 3, "m"))
    assert isinstance(likely, Unknown) and _refusal(likely.likely).axis is None


def test_a_name_the_facts_fix_is_bound_where_its_axis_no_longer_holds_it() -> None:
    # Issue #280: `n = 0` turns `n*m` into 0, which no longer mentions `m`.
    f = Facts().equal("m", 2)
    for patterns, shape in ((("n*m",), (0,)), (("n", "n*m"), (0, 0))):
        assert sr.match_shapes({"x": patterns}, {"x": shape}, facts=f) == Known(Bindings({"n": 0, "m": 2}))
    assert isinstance(sr.match_shapes({"x": ("n", "n*m")}, {"x": (0, 0)}), Unknown)


_ATOMS = st.sampled_from(["a", "b", "c", "a*b", "a*a", "b*c", "a//2", "(a+1)//2", "(a*b+1)//3", "c//3*b"])
_FORMULAS = st.lists(st.tuples(st.integers(-3, 4).filter(bool), _ATOMS), min_size=1, max_size=3)
_SIZES = [dict(zip("abc", sizes, strict=True)) for sizes in itertools.product(range(7), repeat=3)]


def _formula(terms: list[tuple[int, str]], extra: int) -> Dim:
    out: Dim = extra
    for times, text in terms:
        out = dims.add(out, dims.mul(times, dims.dim(text)))
    return out


def _at(size: Dim, sizes: dict[str, int]) -> int:
    return size if isinstance(size, int) else forms.evaluate(size, sizes)  # type: ignore[arg-type]


_HOLDS: dict[str, Callable[[int, int], bool]] = {
    "==": int.__eq__, "!=": int.__ne__, "<=": int.__le__, ">=": int.__ge__, "<": int.__lt__, ">": int.__gt__,
}


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.one_of(
        st.tuples(st.sampled_from("abc"), st.sampled_from(["==", "<=", ">=", "!="]),
                  st.one_of(st.integers(0, 6), _ATOMS)),
        st.tuples(st.sampled_from("abc"), st.just("%"), st.integers(2, 6)),
    ), max_size=4),
    _FORMULAS, st.integers(-6, 9), st.sampled_from(["==", "!=", "<=", ">=", "<", ">"]), st.integers(2, 6),
)
def test_proofs_hold_at_every_small_size(
    facts: list[tuple[str, str, int | str]], terms: list[tuple[int, str]], extra: int, op: str, divisor: int
) -> None:
    holds = {**_HOLDS, "%": lambda size, by: size % by == 0}
    stated = tuple((who, relation, dims.dim(bound)) for who, relation, bound in facts)
    size = _formula(terms, extra)
    allowed = [s for s in _SIZES if all(holds[relation](s[who], _at(bound, s)) for who, relation, bound in stated)]
    if allowed:
        assert _smt.check_stated_sat(stated) is not False
    if _smt.prove_poly(stated, size, op, 0) is True:
        assert all(holds[op](_at(size, s), 0) for s in allowed)
    divides = _smt.prove_divides(stated, size, divisor)
    if divides is not None:
        assert all((_at(size, s) % divisor == 0) is divides for s in allowed)
    verdict, pinned = _smt.solve_unique([(size, 0)], "abc", stated=stated)
    solutions = [s for s in allowed if _at(size, s) == 0]
    assert not (verdict == "unsat" and solutions)
    assert all(s[name] == value for s in solutions for name, value in pinned.items())


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.one_of(
        st.tuples(st.sampled_from("abc"), st.sampled_from(["==", "<=", ">=", "!="]),
                  st.one_of(st.integers(0, 6), _ATOMS)),
        st.tuples(st.sampled_from("abc"), st.just("%"), st.integers(2, 6)),
    ), max_size=4),
    _FORMULAS, _FORMULAS, st.sampled_from(["==", "!=", "<=", ">="]), st.integers(2, 6),
)
def test_sizes_tried_first_change_no_answer(
    facts: list[tuple[str, str, int | str]], one: list[tuple[int, str]], two: list[tuple[int, str]], op: str, by: int
) -> None:
    """Issues #356 and #357: what a few sizes settle, Z3 answers alike, or leaves open."""
    stated = tuple((who, relation, dims.dim(bound)) for who, relation, bound in facts)
    left, right = _formula(one, 0), _formula(two, 1)
    either = any_of(compare(left, op, right), compare("a", "==", "b"))
    both = all_of(compare(left, op, right), compare("a", "!=", 1), divides("b", by))
    pairs = (("broadcast", left, right), ("meet", dims.dim("a"), dims.dim("b")))

    def ask() -> list[Any]:
        _forget()
        return [
            _smt.check_stated_sat(stated) or None, _smt.unique_from_stated(stated, "abc")[1],
            _smt.prove_poly(stated, left, op, right) or None, _smt.prove_divides(stated, left, by),
            _smt.prove_condition(stated, either), _smt.prove_condition(stated, both),
            _smt.joint_unsat(pairs, sizes=(left, right), stated=stated),
            _smt.joint_unsat(pairs, sizes=(left, right), stated=stated, assume_large=True),
        ]

    found = ask()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_smt, "_tried", lambda *_: iter(()))
        alone = ask()
    # A size found shows what Z3 may leave open: that the facts allow one.
    assert found[1:] == alone[1:] and (found[0] == alone[0] or alone[0] is None)


def test_the_sizes_tried_keep_to_the_facts() -> None:
    f = Facts().equal("b", "a*a").at_least("a", 3).at_most("c", "a").multiple_of("d", 4).not_equal("c", 1)
    tried = list(_smt._tried(f._stated, [dims.dim("c + e")]))
    assert len(tried) >= 5 and len({tuple(sorted(sizes.items())) for sizes in tried}) == len(tried)
    for sizes in tried:
        assert sizes["b"] == sizes["a"] ** 2 and sizes["a"] >= 3 and sizes["c"] <= sizes["a"] and sizes["c"] != 1
        assert sizes["d"] % 4 == 0 and "e" in sizes
    # The sizes at which an equation holds come first.
    assert next(_smt._tried(f._stated, [dims.dim("e")], (dims.dim("e"), dims.dim("a + 7"))))["e"] >= 10
    # No size is an `ANY`, and none breaks facts that contradict each other or hold a long integer.
    assert not list(_smt._tried((), [ANY])) and not list(_smt._tried((("n", ">=", 2), ("n", "<=", 1)), ()))
    assert not list(_witness.points({}, (("n", ">=", _witness._MAX_SIZE + 1),), ()))


_THREE = Facts().multiple_of("n", 3)
_SETTLED = Facts().equal("m", 3)
_TORCH = sr.library("torch")


@pytest.mark.parametrize("only_without_facts", [False, True])
@pytest.mark.parametrize(
    ("rule", "f", "kind"),
    [
        # The fact refuses the leading axes, and the sizes summed over never fit by themselves.
        (lambda **kw: sr.vecdot((0, 0, 0), (0, "n-1", "k+n"), -1, **kw), _THREE, "vecdot-core"),
        (lambda **kw: sr.matmul((0, 0, 0), ("n-1", "k+n", 0), **kw), _THREE, "matmul-core"),
        # The fact settles one axis, or one pair, of those that never fit at once.
        (lambda **kw: sr.tensordot(("n-5", "m", "n+m"), (3, 7), 2, **kw), _SETTLED, "tensordot-size"),
        (lambda **kw: sr.tensordot(("n-5", "n+m", "m"), (7, 3), 2, **kw), _SETTLED, "tensordot-size"),
        (lambda **kw: _TORCH.tensordot(("n-5", "m+2", "n+m+2"), (5, 9), 2, **kw), _SETTLED, "tensordot-size"),
        (lambda **kw: sr.broadcast(("n-5", "m+2", "n+m+2"), (5, 9), **kw), _SETTLED, "broadcast"),
        (lambda **kw: sr.where(("n-5", "m+2", "n+m+2"), (5, 9), (), **kw), _SETTLED, "broadcast"),
        (lambda **kw: sr.clip(("n-5", "m+2", "n+m+2"), (5, 9), (), **kw), _SETTLED, "broadcast"),
        (lambda **kw: sr.broadcast_to(("m+2", "n+m+2"), ("n-5", 5, 9), **kw), _SETTLED, "broadcast-to"),
        (lambda **kw: sr.matmul(("n-5", "m+2", "n+m+2", 1, 4), (5, 9, 4, 1), **kw), _SETTLED, "matmul-batch"),
        (lambda **kw: sr.vecdot(("n-5", "m+2", "n+m+2", 4), (5, 9, 4), **kw), _SETTLED, "vecdot-batch"),
        (lambda **kw: _TORCH.vecdot(("n-5", "m+2", "n+m+2", 4), (5, 9, 4), **kw), _SETTLED, "vecdot-batch"),
        (lambda **kw: sr.concatenate([("m", "n+m", "n-5", 1), (3, 7, "k", 1)], -1, **kw), _SETTLED, "join-mismatch"),
        (lambda **kw: sr.stack([("m", "n+m", "n-5"), (3, 7, "k")], **kw), _SETTLED, "stack-mismatch"),
    ],
)
def test_a_refusal_without_facts_stands_with_them(
    rule: Callable[..., Outcome[Any]], f: Facts, kind: str, only_without_facts: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #295: a fact changed what the rule asked Z3, so the proof without facts was lost.
    if only_without_facts:
        # Z3 may leave any question open once facts are stated, and the question without them then decides (#273).
        asked = _smt._joint_unsat_cached
        monkeypatch.setattr(_smt, "_joint_unsat_cached", lambda cs, sizes, stated, *rest: asked(cs, sizes, (), *rest))
    for facts in (None, Facts(), f):
        answer = rule(facts=facts)
        assert isinstance(answer, Refused) and answer.refusal.kind == kind, (facts, answer)


@pytest.mark.parametrize(
    ("rule", "asks"),
    [
        # The answer is settled, or no name is shared: nothing to ask.
        (lambda: sr.broadcast((2, 3), (2, 1)), False),
        (lambda: sr.broadcast(("n", "n", 2), (2, 3, 3)), False),
        (lambda: sr.broadcast(("n", "n"), ("m", "m"), facts=Facts().equal("n", "m")), False),
        (lambda: sr.broadcast(("n",), ("m",)), False),
        (lambda: sr.broadcast(("n", "k"), ("m", "l")), False),
        # Two axes share a name, one shares it with the size n-5, or the facts relate the names.
        (lambda: sr.broadcast(("n", "n"), (2, 3)), True),
        (lambda: sr.broadcast(("n-5", "n"), ("n-5", 4)), True),
        (lambda: sr.broadcast(("n",), ("m",), facts=Facts().not_equal("n", "m")), True),
        # Refused leading axes do not settle the sizes summed over, and a pair the facts settle counts too (#295).
        (lambda: sr.vecdot((0, 0, 0), (0, "n-1", "k+n"), facts=_THREE), True),
        (lambda: sr.tensordot(("m", "n+m"), (3, 7), 2, facts=_SETTLED), True),
    ],
)
def test_the_sizes_are_asked_to_fit_at_once_only_in_doubt(
    rule: Callable[[], Outcome[Any]], asks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The gate that docs/internals/design.md describes under "Integration and pairwise Facts.not_equal".
    calls = []
    joint_unsat = _smt.joint_unsat
    monkeypatch.setattr(_smt, "joint_unsat", lambda *args, **kw: calls.append(args) or joint_unsat(*args, **kw))
    rule()
    assert bool(calls) is asks


def _times(factor: str, times: int) -> str:
    return "*".join([f"({factor})"] * times)


def _returns(call: str) -> None:
    """Fail where `call` does not return in time, in a process of its own."""
    names = "import shaperules as sr; from shaperules import _smt, dims, layout; from shaperules.chains import *"
    subprocess.run([sys.executable, "-c", f"{names}; {call}"], check=True, timeout=30)


@pytest.mark.parametrize("call", [
    f"dims.at_most('{_times('a+b-1', 5)}', 1)",
    "dims.at_most('(a-b-1)*(a+b-c)*(a-b)*(a+b-c)*(a-b-1)', 1)",
    f"dims.at_most('{_times('n-1', 24)}', 1)",
    "dims.equal('a*(a-2)*(b-2*(b//2))*a*(a-2)*(a-2)*a*(a-2)', 0)",
    f"sr.partition(('{_times('b*(b-1)*((a+1)//2)', 4)}',), 0)",
    f"sr.diff(('{_times('a+b-1', 5)}',), 1)",
    f"layout.overlap(*(layout.c_order(('{_times('a+b-1', 5)}',), offset=i) for i in (0, 3)))",
    "sr.requires(Chain({'x': ('b-1', '(a+1)//2', 'b')}, [Step('outer', Ref('x'), Ref('x')),"
    " Step('outer', Ref(0), Ref(0)), Step('partition', Ref(1), 0, axis=None)]))",
    # Each of these holds one setting of `_smt`: optimize_bounds, grobner on grouped products, grobner_max_simplified.
    f"dims.at_most('{_times('b+1', 17)}*{_times('b-2', 13)}', 23)",
    f"_smt.prove_divides((), dims.dim('{_times('2*b-3', 3)}*{_times('2*b', 5)}*{_times('b-3*(b//3)', 4)}'), 11)",
    f"_smt.joint_unsat((('meet', dims.dim('{_times('a-b', 5)}*{_times('a-b-3', 2)}'), 54),"
    f" ('meet', dims.dim('(b-4)*{_times('a-3', 3)}'), 44)),"
    f" sizes=(dims.dim('{_times('a-b', 5)}*{_times('a-b-3', 2)}'),))",
])
def test_a_query_of_high_degree_returns(call: str) -> None:
    # Issue #321: Z3 did work that `rlimit` does not count, for a minute or without an end. Each call takes about 1 s.
    _returns(call)


@pytest.mark.parametrize(("names", "digits", "equations"), [("abcde", 60, 2), ("abc", 180, 1)])
def test_a_query_with_long_integers_returns(names: str, digits: int, equations: int) -> None:
    # Issue #321: a step takes longer on longer integers. Without `_FULL_BITS`, the first takes over 50 s.
    rng = random.Random(1)

    def long() -> int:
        return rng.randint(1, 10**digits)

    def linear() -> str:
        return "(" + "+".join(f"{long()}*{name}" for name in names) + f"-{long()})"

    pairs = ", ".join(f"(dims.dim('{linear()}*{linear()}'), {long()})" for _ in range(equations))
    _returns(f"_smt.solve_unique([{pairs}], {names!r})")


def test_a_short_pass_assumes_no_bound() -> None:
    huge = (("n", ">=", _smt._LARGEST + 1),)
    assert _smt.check_stated_sat(huge) is True
    assert _smt.prove_poly(huge, dims.dim("n"), "<=", 1) is False


@pytest.mark.parametrize(("size", "other"), [
    ("2*a+1", "(h-a)*(a+1)-3"),  # needs the short pass without branching
    ("(h//2)*h*(b-1)+b*h", "b-1"),  # needs the short pass without Groebner bases
])
def test_each_short_pass_proves_what_the_others_leave_open(size: str, other: str) -> None:
    # The long passes prove nothing here: `h` is over the bound they assume.
    huge = (("h", ">=", _smt._LARGEST + 1),)
    assert _smt.prove_poly(huge, dims.dim(size), "!=", dims.dim(other)) is True


@given(
    factors=st.lists(st.sampled_from(["a", "b", "b-2", "(a-b)//2"]), min_size=1, max_size=9),
    a=st.integers(0, 4),
    b=st.integers(0, 4),
)
@settings(max_examples=30, deadline=None)
def test_a_long_product_keeps_its_value(factors: list[str], a: int, b: int) -> None:
    # With this small limit, a product of six factors or more reaches Z3 in groups. `(a-b)//2` may be negative.
    apart = forms.sub(forms.atom("a"), forms.atom("b"))
    parts = {
        "a": forms.atom("a"), "b": forms.atom("b"), "b-2": forms.sub(forms.atom("b"), forms.const(2)),
        "(a-b)//2": forms.atom(forms.Floor(apart, 2)),
    }
    size = reduce(forms.mul, (parts[factor] for factor in factors))
    value = forms.evaluate(size, {"a": a, "b": b})
    raised = forms.add(size, forms.const(max(0, -value)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_smt, "_MAX_SPLITS", 2**5)
        _forget()
        solved = _smt.solve_unique([(dims.dim("a"), a), (dims.dim("b"), b), (raised, dims.dim("v"))], ["v"])
    assert solved == ("sat", {"v": max(0, value)})


def test_an_assumed_bound_proves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Issue #321: the long passes assume that no size is over `_LARGEST`, which this one is.
    monkeypatch.setattr(_smt, "_PASSES", [passed for passed in _smt._PASSES if passed[-1]])
    _forget()
    # The product keeps the question from `_order`, which holds sizes of any length.
    huge = (("n", "<=", dims.dim("m*m")), ("n", ">=", _smt._LARGEST + 1))
    assert _smt.check_stated_sat(huge) is None
    assert _smt.prove_poly(huge, dims.dim("n"), "<=", 1) is None
    _forget()


def _renamed(text: str, new: dict[str, str]) -> str:
    return re.sub("[a-z]+", lambda name: new.get(name[0], name[0]), text)


def _stated(facts: str, new: dict[str, str]) -> Facts:
    """Facts from a text: `"8 | d, l == h*w"`."""
    f = Facts()
    for fact in filter(None, facts.split(", ")):
        left, relation, right = _renamed(fact, new).split(" ", 2)
        if relation == "|":
            f = f.multiple_of(right, int(left))
        else:
            f = f.at_least(left, int(right)) if relation == ">=" else f.equal(left, dims.dim(right))
    return f


# The names as written, in reverse order, and turned around: Z3 and the order of terms depend on them.
_NAMES = [dict(zip("abcdghklmntw", new, strict=True)) for new in ("abcdghklmntw", "wtnmlkhgdcba", "ghklmntwabcd")]


@pytest.mark.parametrize("new", _NAMES)
@pytest.mark.parametrize(("left", "right", "facts"), [
    ("b*d", "8*b*(d//8)", "8 | d"),
    ("h*w", "4*(h//2)*(w//2)", "2 | h, 2 | w"),
    ("(h*w)//16", "(h//4)*(w//4)", "4 | h, 4 | w"),
    ("(n//2)*m", "4*(n//8)*m", "8 | n"),
    ("b*t*d", "3*b*t*(d//3)", "24 | d"),
    ("b*t*d", "24*b*t*(d//24)", "3 | d, 8 | d"),
    ("4*(l//4)", "l", "2 | h, 2 | w, l == h*w"),
    ("4*b*c*(l//4)", "b*c*l", "2 | h, 2 | w, l == h*w"),
    ("b*h*k", "b*g*m", "d == h*k, d == g*m"),
    ("8*m*b", "n*b", "8 | n, m == (n+7)//8"),
    ("160*b*(n-1)", "b*t", "160 | t, n == t//160+1"),
    ("a*w+b*w", "n*w", "a == n//2, b == (n+1)//2"),
])
def test_a_product_is_proven_with_the_facts_put_into_it(
    left: str, right: str, facts: str, new: dict[str, str]
) -> None:
    # Issue #349: Z3 leaves these open as they are written.
    f, a, b = _stated(facts, new), _renamed(left, new), _renamed(right, new)
    assert dims.equal(a, b, f)
    assert compare(a, "==", b).under(f) is True
    assert compare(a, "!=", b).under(f) is False
    # One more element is never the same number, and without the facts neither is proven.
    assert not dims.equal(a, dims.add(dims.dim(b), 1), f)
    assert not dims.equal(a, b)


@pytest.mark.parametrize(("left", "right", "facts"), [
    ("d", "8*(d//8)", "12 | d"),
    ("b*d", "8*b*(d//8)", "12 | d"),
    ("b*d", "8*b*(d//8)", "4 | d"),
    ("(h*w)//16", "(h//4)*(w//4)", "4 | h, 2 | w"),
    ("b*h*k", "b*g*m", "d == h*k, c == g*m"),
    ("a*w+b*w", "n*w", "a == n//2, b == n//2"),
    ("8*m*b", "n*b", "4 | n, m == (n+7)//8"),
])
def test_a_product_that_looks_alike_is_not_proven(left: str, right: str, facts: str) -> None:
    f = _stated(facts, {})
    assert not dims.equal(left, right, f) and not dims.unequal(left, right, f)


@pytest.fixture
def _only_rewritten(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Leave every question open as it is written, so that an answer comes from the rewritten question."""
    decide = _smt._decide

    def open_as_written(env: _smt._Env, asserted: Sequence[Any], rlimit: int) -> Iterator[tuple[Any, Any, Any]]:
        yield from [(env, "unknown", None)] if env.put is None else decide(env, asserted, rlimit)

    monkeypatch.setattr(_smt, "_decide", open_as_written)
    _forget()
    yield
    _forget()


@pytest.mark.usefixtures("_only_rewritten")
@pytest.mark.parametrize("op", ["==", "!=", "<=", ">="])
def test_a_shared_factor_counts_where_it_is_0(op: str) -> None:
    # `c == b*c` with `d == c` also holds at `c == 0`, and `c != b*c` needs `c != 0` as well as `b != 1`.
    f = Facts().multiple_of("b", 8).equal("d", "c")
    left, right = dims.dim("d"), dims.dim("b*c")
    holds = _HOLDS[op]
    seen = {holds(c, b * c) for b in (0, 8, 16) for c in (0, 1, 2)}
    assert seen == {True, False}
    assert _smt.prove_condition(f._stated, compare(left, op, right)) is None
    # With `c` at 0, both sides are 0. With `b` and `c` at least 1, the left side is smaller.
    none, some = f.equal("c", 0), f.at_least("c", 1).at_least("b", 1)
    assert _smt.prove_condition(none._stated, compare(dims.dim("d*n"), op, dims.dim("b*c*n"))) is holds(0, 0)
    assert _smt.prove_condition(some._stated, compare(left, op, right)) is holds(1, 8)


def test_a_factor_that_may_be_0_settles_no_difference() -> None:
    # `b*x != b*y` needs `b != 0` too. No answer says that they differ, unless the facts rule 0 out.
    f = Facts().multiple_of("d", 8).equal("n", "d//8 + 1")
    left, right = dims.dim("b*d"), dims.dim("8*b*n")
    assert not dims.unequal(left, right, f)
    assert not isinstance(sr.reshape(("b", "d"), ("b", 8, "n"), facts=f), Refused)
    assert compare(left, "!=", right).under(f) is None
    some = f.at_least("b", 1)
    assert dims.unequal(left, right, some)
    assert isinstance(sr.reshape(("b", "d"), ("b", 8, "n"), facts=some), Refused)
    assert _smt.prove_poly(f._stated, left, "<=", right) is True
    assert _smt.prove_poly(f._stated, left, "<", right) is not True
    assert _smt.prove_poly(some._stated, left, "<", right) is True


@pytest.mark.parametrize(("b", "t", "d", "h", "w"), ["btdhw", "wdbth", "xyzuv"])
def test_heads_are_split_and_merged(b: str, t: str, d: str, h: str, w: str) -> None:
    # Issue #349: each of these was `Unknown`, and the repair of the last chain swapped a correct `matmul`.
    f = Facts().multiple_of(d, 8)
    whole, split = (b, t, d), (b, t, 8, f"{d}//8")
    assert sr.reshape(whole, split, facts=f) == Known(tuple(map(dims.dim, split)))
    assert sr.reshape(split, whole, facts=f) == Known(tuple(map(dims.dim, whole)))
    assert [str(a) for a in sr.synthesize_adapter(split, whole, facts=f)] == [f"reshape(({b}, {t}, {d}))"]
    heads = Chain({"x": whole}, [
        Step("reshape", Ref("x"), split), Step("transpose", Ref(0), (0, 2, 1, 3)),
        Step("transpose", Ref(1), (0, 2, 1, 3)), Step("reshape", Ref(2), whole),
    ])
    assert [str(repair) for repair in sr.repair_graph(heads, facts=f)] == ["no edit"]
    assert str(sr.requires(heads, facts=f).guard) == "True"
    shapes = {"x": (b, t, f"({h}*{w})//16"), "y": (f"({h}//4)*({w}//4)", t)}
    patches = Chain(shapes, [Step("matmul", Ref("x"), Ref("y"))])
    fours = Facts().multiple_of(h, 4).multiple_of(w, 4)
    assert [str(repair) for repair in sr.repair_graph(patches, facts=fours)] == ["no edit"]


@pytest.mark.parametrize(("sizes", "shape", "facts", "want"), [
    (("n*n+n",), (10302,), "", {"n": 101}),
    (("n*(n-1)//2",), (4950,), "n >= 2", {"n": 100}),
    (("h*w", "h+w"), (50176, 448), "", {"h": 224, "w": 224}),
    (("c*h*w",), (364,), "c == 3", None),
    (("n*n+n",), (10303,), "", None),
    (("n*(n-1)//2",), (4951,), "", None),
])
def test_a_quadratic_size_is_matched(
    sizes: tuple[str, ...], shape: tuple[int, ...], facts: str, want: dict[str, int] | None
) -> None:
    # Issue #349: Z3 leaves these open, and a square root in integers settles them.
    answer = sr.match_shapes({"x": sizes}, {"x": shape}, facts=_stated(facts, {}))
    assert isinstance(answer, Refused) if want is None else answer == Known(Bindings(want))


@given(
    a=st.integers(-4, 4), b=st.integers(-30, 30), c=st.integers(-60, 60),
    times=st.integers(-3, 3), inner=st.sampled_from(["n*n", "n*n+n", "n+2", "3*n*n+n+1"]), div=st.integers(2, 5),
)
@settings(max_examples=100, deadline=None)
def test_the_sizes_of_a_quadratic_are_all_found(a: int, b: int, c: int, times: int, inner: str, div: int) -> None:
    n = forms.atom("n")
    zero = reduce(forms.add, (
        forms.scale(forms.mul(n, n), a), forms.scale(n, b), forms.const(c),
        forms.scale(dims.floordiv(dims.dim(inner), div), times),  # type: ignore[arg-type]
    ))
    found = _smt._sizes(zero)
    if found is not None:
        assert {size for size in range(200) if forms.evaluate(zero, {"n": size}) == 0} == {s for s in found if s < 200}


def test_a_name_that_only_the_division_hides_is_not_solved() -> None:
    # Without its division, `a - 2*((a+b)//2)` is `-b` less a remainder: `a` is gone, and still free.
    form = dims.sub("a", dims.mul(2, dims.dim("(a+b)//2")))
    assert isinstance(form, forms.PolyForm) and _smt._sizes(form) is None
    # Here `b` is gone and `a` is left. A division inside a product leaves the product.
    form = dims.sub("b", dims.mul(2, dims.dim("(a+b)//2")))
    assert isinstance(form, forms.PolyForm) and _smt._sizes(form) is None
    form = dims.sub("n*(n//2)+n//2", 12)
    assert isinstance(form, forms.PolyForm) and _smt._sizes(form) is None
    f = Facts().equal("k", "2*((a+b)//2)").equal("k", "a")
    # The facts hold where `a` is even and `b` is 0 or 1.
    assert not dims.equal("b", 0, f) and dims.can_be("a", 8, f) and not dims.can_be("a", 7, f)


def test_the_facts_are_put_into_each_other_until_none_is_left() -> None:
    def rewritten(*facts: tuple[str, str, int | str]) -> tuple[dict[str, str], list[str]]:
        put, rest = _smt._rewritten(_smt._canonical(tuple((who, op, dims.dim(size)) for who, op, size in facts)))
        left = [f"{dims.fmt(who)} {op} {dims.fmt(size)}" for who, op, size in rest if not isinstance(who, str)]
        return {name: dims.fmt(form) for name, form in put.items() if " " not in name}, left

    # All divisors of a name count. A new name has a space, which no name of a user has.
    assert rewritten(("d", "%", 8), ("d", "%", 12)) == ({"d": "24*d /8 /3"}, [])
    assert rewritten(("n", "==", "8*k+1"), ("m", "==", "(n+7)//8")) == ({"m": "k+1", "n": "8*k+1"}, [])
    # Equalities in a circle end, and one that is left over stays.
    assert rewritten(("a", "<=", "b"), ("b", "<=", "a"), ("b", "==", "a")) == ({"a": "b"}, [])
    assert rewritten(("d", "==", "g*m"), ("d", "==", "h*k")) == ({"d": "g*m"}, ["g*m-h*k == 0"])
    # A formula that may be negative is stated not to be.
    assert rewritten(("a", "==", dims.sub("b*c", 1))) == ({"a": "b*c-1"}, ["b*c-1 >= 0"])
    assert rewritten(("d", "%", 8), ("d", "==", "h*k")) == ({"d": "h*k"}, ["h*k % 8"])
    # Squares of squares double in length with each fact, so nothing is put into them.
    squares = tuple((f"x{i + 1}", "==", f"x{i}*x{i}") for i in range(40))
    assert rewritten(*squares) == ({}, [])


def test_long_integers_are_not_put_into_each_other() -> None:
    # The facts are short enough as written, and their squares are not. A first pass on such a question took 15 s.
    def bits(length: int) -> tuple[int, int, bool]:
        """The bits of the question as written and of the rewritten one, and whether the second is asked."""
        x = 2**length + 1
        facts = (("w", "==", f"{x}*a*a*b + {x}*b*b + {x}*a"), ("u", ">=", "w*w*a"), ("v", ">=", "w*w*b + w"))
        stated = _smt._canonical(tuple((who, op, dims.dim(size)) for who, op, size in facts))
        put, rest = _smt._rewritten(stated)
        env = _smt._Env(*_smt._z3(), put)
        _smt.stated_to_z3(rest, env)
        question = _smt._Question(stated, lambda env: None)
        return question._written[0].bits, env.bits, question._in_fewer_names is not None

    written, rewritten, asked = bits(10)
    assert written < rewritten < _smt._FULL_BITS and asked
    written, rewritten, asked = bits(120)
    assert written < _smt._FULL_BITS < rewritten and not asked


def test_a_rewritten_question_with_long_products_gets_no_groebner_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    # Of formulas put into each other, one short pass with a Groebner basis took 8 s on a question of 927 bits.
    made: list[bool] = []
    new = _smt._new_solver

    def seen(z3: Any, ctx: Any, rlimit: int, params: Any) -> Any:
        made.append(params.get("smt.arith.nl.grobner", True))
        return new(z3, ctx, rlimit, params)

    monkeypatch.setattr(_smt, "_new_solver", seen)
    for degree, groebner in ((2, True), (14, False)):
        size = dims.dim("*".join(["b"] * degree) + "+a*c")
        stated = _smt._canonical((("w", "==", size), ("a", "%", 8)))
        put, facts = _smt._rewritten(stated)
        env = _smt._Env(*_smt._z3(), put)
        asserted = [*_smt.stated_to_z3(facts, env), _smt.compare_to_z3(dims.dim("w"), "==", 7, env)]
        made.clear()
        next(_smt._decide(env, asserted, 1000))
        assert bool(env.products) is not groebner and made == [groebner]


def test_a_stated_difference_without_a_name_ends() -> None:
    # Division by the constant -1 gave the same question again, without end.
    stated = (("x", "!=", dims.dim("x+1")),)
    assert _smt.prove_poly(stated, dims.dim("n*n*n+m*m*m+4"), "!=", dims.dim("9*k")) is not False


@pytest.mark.usefixtures("_only_rewritten")
def test_a_model_of_the_rewritten_facts_keeps_to_the_facts() -> None:
    f = Facts().multiple_of("d", 8).equal("n", "d//8 + 1").at_least("d", 20)
    model = _smt.find_model(f._stated, [(dims.dim("d*n"), dims.dim("q*q + 95"))])
    assert model is not None
    assert model["d"] % 8 == 0 and model["n"] == model["d"] // 8 + 1 and model["d"] >= 20
    assert model["d"] * model["n"] == model["q"] ** 2 + 95


def test_product_bounds_floors_and_triangular_numbers() -> None:
    # Issue #375: C1 to C6.
    le = Facts().at_most("m", "n")
    p = sr.parse
    assert isinstance(sr.index(("h*w",), slice(None, p("4*(h//2)*(w//2)"))), Known)
    assert isinstance(sr.pad(("h*w",), (0, p("64*((h+7)//8)*((w+7)//8) - h*w"))), Known)
    assert isinstance(sr.index(("n*(n-1)//2",), slice(None, p("m*(m-1)//2")), facts=le), Known)
    assert isinstance(
        sr.index(("n*h*d",), slice(None, p("m*a*c")), facts=le.at_most("a", "h").at_most("c", "d")), Known
    )
    assert isinstance(sr.index(("n*n",), slice(None, p("4*j*j")), facts=Facts().at_most("j", "n//2")), Known)
    assert dims.unequal("n*(n+1)//2", "m*(m+1)//2", Facts().not_equal("n", "m")) is True

    # Related variants: mixed floor + ceiling, chained bounds, strict bounds, larger divisors.
    assert dims.never_negative("h*w - 9*(h//3)*(w//3)") is True
    assert dims.never_negative("16*((h+3)//4)*((w+3)//4) - h*w") is True
    assert dims.never_negative("8*((n+7)//8) - n") is True
    assert dims.never_negative("64*((h+7)//8)*((w+7)//8) - 4*(h//2)*(w//2)") is True
    assert dims.never_negative("n*(n+1)//2 - m*(m+1)//2", le) is True
    assert dims.never_negative("n*n - 9*j*j", Facts().at_most("j", "n//3")) is True
    assert dims.never_negative("n*n - 4*j*j", Facts().at_most("j", "k").at_most("k", "n//2")) is True
    assert dims.never_negative("c*c - a*a", Facts().at_most("a", "b").at_most("b", "c")) is True
    assert _smt.prove_poly(Facts().at_most("m", "n - 1")._stated, dims.dim("n*n"), ">", dims.dim("m*m")) is True
    assert dims.unequal("b*(n*(n+1)//2)", "b*(m*(m+1)//2)", Facts().not_equal("n", "m").at_least("b", 1)) is True

    # Soundness: closely related false statements are never proven.
    assert dims.never_negative("h*w - 4*(h//2)*(w//2) - 1") is False
    assert dims.never_negative("64*((h+7)//8)*((w+7)//8) - h*w - 1") is False
    assert dims.never_negative("n*(n-1)//2 - m*(m-1)//2") is False
    assert dims.unequal("n*(n+1)//2", "m*(m+1)//2") is False
    assert dims.unequal("n*(n-1)//2", "m*(m-1)//2", Facts().not_equal("n", "m")) is False
    assert dims.never_negative("n*n - 4*j*j", Facts().at_most("j", "(n+1)//2")) is False


@pytest.mark.parametrize(("expr", "want"), [
    ("s*s - s", True),
    ("2*m*s + s*s - s", True),
    ("m*s*s - m*s", True),
    ("s*s*s + s*s - 2*s", True),
    ("s*s - s + 5", True),
    ("s*s - 2*s", False),
    ("m*s - s", False),
    ("s*s - s - 1", False),
    ("s*s*t - s*t", True),
])
def test_dominated_nonneg(expr: str, want: bool) -> None:
    form = dims.dim(expr)
    assert isinstance(form, forms.PolyForm)
    assert _smt._dominated_nonneg(form) is want
    if want:
        for m, s, t in itertools.product(range(6), repeat=3):
            assert forms.evaluate(form, {"m": m, "s": s, "t": t}) >= 0


@pytest.mark.parametrize(("expr", "want"), [
    ("n*n*n + n - 1010", {10}),
    ("1010 - n*n*n - n", {10}),
    ("n*n*n + n - 1011", set()),
    ("n*n*n - 27", {3}),
    ("n*n*n + n + 1", set()),
    ("n*n*n + n", {0}),
    ("n*n*n - n", None),
])
def test_monotone_univariate_sizes(expr: str, want: set[int] | None) -> None:
    form = dims.dim(expr)
    assert isinstance(form, forms.PolyForm)
    assert _smt._sizes(form) == want
    assert _smt._sizes(dims.sub("n*n*n", 10**4400)) is None  # type: ignore[arg-type]


@given(
    _FORMULAS,
    st.lists(
        st.tuples(st.sampled_from("abc"), st.sampled_from(["<=", ">=", "<", ">"]), _ATOMS),
        max_size=3,
    ),
)
@settings(max_examples=120, deadline=None)
def test_slack_and_floor_clearance_are_sound(
    terms: list[tuple[int, str]], raw_facts: list[tuple[str, str, str]]
) -> None:
    stated = _smt._canonical(tuple((who, op, dims.dim(bound)) for who, op, bound in raw_facts))
    target = _formula(terms, 0)
    if _smt._prove_nonneg_by_slack(stated, target, ">=", 0):
        for s in _SIZES:
            if all(_HOLDS[op](s[who], _at(bound, s)) for who, op, bound in stated):
                assert _at(target, s) >= 0


def test_halving_chain_reuses_solvers_367(monkeypatch: pytest.MonkeyPatch) -> None:
    # Issue #367: _solve_unique_impl reuses one solver per pass and tries the last winning pass first.
    solvers = 0
    checks = 0
    orig_new = _smt._new_solver
    orig_check = _smt._check

    def count_new(*args: Any, **kwargs: Any) -> Any:
        nonlocal solvers
        solvers += 1
        return orig_new(*args, **kwargs)

    def count_check(*args: Any, **kwargs: Any) -> Any:
        nonlocal checks
        checks += 1
        return orig_check(*args, **kwargs)

    monkeypatch.setattr(_smt, "_new_solver", count_new)
    monkeypatch.setattr(_smt, "_check", count_check)
    _forget()

    f = Facts()
    for i in range(35):
        f = f.equal(f"h{i + 1}", f"h{i}//2").at_least(f"h{i + 1}", 1)
    assert len(f._fixed) == 35
    assert f.bounds("h0") == (0, None)
    assert f.bounds("h35") == (1, None)
    with pytest.raises(Contradiction):
        f.at_most("h0", (1 << 35) - 1)
    # Without solver reuse and pass preference this made 2,926 solvers and 2,926 checks.
    assert solvers <= 250
    assert checks <= 1200

    # Fact order does not change the derived bounds or fixed map.
    _forget()
    pairs = [(f"h{i + 1}", f"h{i}//2") for i in range(20)]
    fwd = Facts()
    for name, rhs in pairs:
        fwd = fwd.equal(name, rhs).at_least(name, 1)
    rev = Facts()
    for name, rhs in reversed(pairs):
        rev = rev.at_least(name, 1).equal(name, rhs)
    assert fwd._fixed == rev._fixed
    assert {f"h{i}": fwd.bounds(f"h{i}") for i in range(21)} == {f"h{i}": rev.bounds(f"h{i}") for i in range(21)}


def test_witness_evaluation_on_chains() -> None:
    # Short floored-half chain rewritten through `_smt._rewritten` yields valid witnesses.
    n = 6
    stated = _smt._canonical(
        tuple((f"x{i}", "==", dims.dim(f"(x{i + 1} + {i}*x{i + 2} + 1)//2")) for i in range(n))
    )
    put, _ = _smt._rewritten(stated)
    found = list(_witness.points(put, stated, [f"x{i}" for i in range(n + 2)]))
    assert len(found) >= 2
    assert len({sample["x0"] for sample in found}) >= 2
    for sample in found:
        for i in range(n):
            assert sample[f"x{i}"] == (sample[f"x{i + 1}"] + i * sample[f"x{i + 2}"] + 1) // 2

    # Cyclic equalities stay in `free` instead of raising or looping.
    cyclic = (
        ("a", "==", dims.dim("b + 1")),
        ("b", "==", dims.dim("a + 1")),
    )
    assert list(_witness.points({}, cyclic, ("a", "b"))) == []

    # Mixed plain_eq (a <= b, b <= a) and floored halves rewritten via `_smt._rewritten` respect all facts.
    mixed = _smt._canonical(
        (
            ("x0", "==", dims.dim("(x1 + 1)//2")),
            ("x1", "<=", dims.dim("x2")),
            ("x2", "<=", dims.dim("x1")),
            ("x2", ">=", 3),
        )
    )
    put_mixed, _ = _smt._rewritten(mixed)
    mixed_found = list(_witness.points(put_mixed, mixed, ("x0", "x1", "x2")))
    assert len(mixed_found) >= 2
    for sample in mixed_found:
        assert sample["x1"] == sample["x2"] >= 3
        assert sample["x0"] == (sample["x1"] + 1) // 2

    # Pinned and contradictory chains are still decided properly by Z3.
    short = Facts()
    for i in range(12):
        short = short.equal(f"x{i}", f"(x{i + 1} + {i}*x{i + 2} + 1)//2")
    pinned = short.equal("x12", 0).equal("x13", 0)
    assert pinned.simplify("x0") == 0
    with pytest.raises(Contradiction):
        pinned.at_least("x0", 1)


def test_issue_264_zero_z3_and_reshape_fact_simplification(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    orig_decide = _smt._Question.decide

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return orig_decide(self, *args, **kwargs)

    monkeypatch.setattr(_smt._Question, "decide", spy)
    _smt._prove_poly_cached.cache_clear()
    _smt._prove_divides_cached.cache_clear()

    assert dims.never_negative("n*n - 3*n + 2") is True
    assert dims.never_negative("n*n - 2*n*m + m*m") is True
    assert dims.never_negative("n*n - 101*n + 2550") is True
    assert dims.never_negative("n*n - 2*n*m + m*m + k*k - 3*k + 2") is True
    assert dims.unequal("n*n", "2*n + 1") is True
    assert dims.unequal("n*n", "100*n + 1") is True
    assert isinstance(sr.reshape(("n", "n+1"), (2, -1)), Known)
    assert isinstance(sr.reshape(("n+1", "n+2"), (2, -1)), Known)
    assert isinstance(sr.reshape(("n", "n+1", "n+2", "n+3", "n+4"), (120, -1)), Known)
    assert isinstance(sr.reshape(("a", "a+2"), (8, -1), facts=Facts().multiple_of("a", 2)), Known)
    assert cases._divides(dims.dim("n*(n+1)"), 6, Facts().multiple_of("n", 3)) is True
    assert isinstance(sr.reshape(("n*n + n + 1",), (2, "m", -1)), Refused)
    assert calls == []

    # Fact-simplified factored reshape preserves likely shape and cases when rest may be 0.
    r1 = sr.reshape(("n", "n"), (2, "m", -1), facts=Facts().equal("m", "n").multiple_of("n", 2))
    assert isinstance(r1, Unknown)
    assert r1.likely == Known((2, dims.sym("m"), dims.dim("m//2")))
    assert r1.cases is not None
    assert r1.cases.at({"m": 4}) == Known((2, 4, 2))
    assert isinstance(r1.cases.at({"m": 0}), Refused)

    r2 = sr.reshape(("a", "b"), (2, "c", -1), facts=Facts().equal("c", "b").multiple_of("a", 2))
    assert isinstance(r2, Unknown)
    assert r2.likely == Known((2, dims.sym("c"), dims.dim("a//2")))
    assert r2.cases is not None
    assert r2.cases.at({"a": 6, "c": 3}) == Known((2, 3, 3))
    assert isinstance(r2.cases.at({"a": 6, "c": 0}), Refused)

    r3 = sr.reshape(("n", "n+1"), (2, "m", -1), facts=Facts().equal("m", "n"))
    assert isinstance(r3, Unknown)
    assert r3.cases is not None
    assert r3.cases.at({"m": 3, "n": 3}) == Known((2, 3, 2))
    assert isinstance(r3.cases.at({"m": 2, "n": 2}), Refused)
    assert isinstance(r3.cases.at({"m": 0, "n": 0}), Refused)


def test_many_free_names_facts_avoid_z3_and_preserve_deductions(monkeypatch: pytest.MonkeyPatch) -> None:
    # Issue #466 (Part 2): Facts with >64 free names and products must not fall back to Z3 per fact.
    _forget()
    solve_calls: list[tuple[int, int]] = []
    orig_solve = _smt._solve_unique_impl

    def spy_solve(
        stated: _smt.Stated,
        equations: tuple[_smt.Equation, ...],
        names: tuple[str, ...],
        rlimit: int,
    ) -> tuple[_smt.TriResult, tuple[tuple[str, int], ...]]:
        solve_calls.append((len(stated), len(names)))
        return orig_solve(stated, equations, names, rlimit)

    monkeypatch.setattr(_smt, "_solve_unique_impl", spy_solve)

    # 30 disjoint layers: 90 free names (c/h/w), 120 total names, 120 stated facts (<= MAX_FACTS).
    facts = Facts()
    for i in range(30):
        facts = facts.equal(f"d{i}", f"c{i}*h{i}*w{i}")
        for name in "chw":
            facts = facts.at_least(f"{name}{i}", 1)
    assert solve_calls == []
    assert len(facts._stated) == 120
    assert len(facts._fixed) == 30
    for i in range(30):
        assert facts.bounds(f"d{i}") == (1, None)
        for name in "chw":
            assert facts.bounds(f"{name}{i}") == (1, None)

    # Pinning and contradiction detection still work accurately in >64-name Facts.
    pinned = facts.equal("d29", 1)
    assert pinned.bounds("c29") == (1, 1)
    assert pinned.bounds("h29") == (1, 1)
    assert pinned.bounds("w29") == (1, 1)
    assert pinned.bounds("c0") == (1, None)
    with pytest.raises(Contradiction):
        facts.equal("d29", 1).at_least("c29", 2)

    # A single connected component with >64 free names (25 layers, 75 free names, 124 facts) also uses witnesses.
    solve_calls.clear()
    connected = Facts()
    for i in range(25):
        connected = connected.equal(f"d{i}", f"c{i}*h{i}*w{i}")
        for name in "chw":
            connected = connected.at_least(f"{name}{i}", 1)
        if i > 0:
            connected = connected.at_most(f"c{i - 1}", f"c{i}")
    assert solve_calls == []
    assert connected.bounds("d24") == (1, None)
    put_conn, _ = _smt._rewritten(_smt._canonical(connected._stated))
    assert len(list(_witness.points(put_conn, connected._stated, ("d0", "d24")))) >= 2


def test_find_minimal_model_caps_binary_search_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    orig_check = _smt._PassCache.check

    def spy_check(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_check(self, *args, **kwargs)

    monkeypatch.setattr(_smt._PassCache, "check", spy_check)
    # Minimal model requires x >= 2**100; without the step cap, binary search would run >100 Z3 checks.
    verdict, model = _smt.find_minimal_model((), cases.compare("x", ">=", 2**100), ("x",))
    assert verdict == "sat" and model is not None and model["x"] >= 2**100
    assert calls <= _smt._MAX_MINIMIZE_STEPS + 5


def test_rewritten_scales_without_cubic_blowup(monkeypatch: pytest.MonkeyPatch) -> None:
    # Issue #466 (Part 3.3): pairwise equalities over 128 names must not scan all equations per step or call Z3.
    _forget()
    n = 128
    eqs = tuple((dims.sym(f"n{i}"), dims.sym(f"n{j}")) for i in range(n) for j in range(i + 1, n))
    least = tuple((f"n{i}", ">=", 2) for i in range(n))
    solved_calls = 0
    orig_solved = _smt._solved

    def count_solved(zero: forms.PolyForm) -> tuple[str, forms.PolyForm] | None:
        nonlocal solved_calls
        solved_calls += 1
        return orig_solved(zero)

    monkeypatch.setattr(_smt, "_solved", count_solved)
    put, rest = _smt._rewritten(least, eqs)
    assert len(put) == n - 1
    assert set(put.values()) == {dims.sym("n99")}
    assert len(rest) == n
    assert solved_calls == n - 1

    made, res = contexts(monkeypatch, lambda: sr.broadcast(*[(f"n{i}",) for i in range(32)]))
    assert made == 0
    assert isinstance(res, Unknown) and res.likely is None

    # Alias + divisibility, cycle, and `_TooLong` edge cases preserve exact semantics.
    _smt._rewritten.cache_clear()
    put_div, rest_div = _smt._rewritten(
        _smt._canonical((("a", "==", dims.sym("d")), ("d", "%", 8), ("d", "%", 12)))
    )
    assert put_div["a"] == put_div["d"] and dims.fmt(put_div["d"]) == "24*d /8 /3"
    assert rest_div == ()

    _smt._rewritten.cache_clear()
    put_cyc, rest_cyc = _smt._rewritten(
        _smt._canonical((("a", "==", dims.sym("b")), ("b", "==", dims.sym("c")), ("c", "==", dims.sym("a"))))
    )
    assert put_cyc == {"a": dims.sym("c"), "b": dims.sym("c")} and rest_cyc == ()

    _smt._rewritten.cache_clear()
    huge_stated = _smt._canonical((("x", "==", dims.sym("y")), ("x", "==", 10**600)))
    assert _smt._rewritten(huge_stated) == ({}, huge_stated)


def test_a_part_that_comes_again_is_the_same_term() -> None:
    part = any_of(compare("a*b", "<=", "c+3"), all_of(compare("a", ">=", 2), divides("b+c", 3)))
    whole = all_of(compare("c", ">=", 5), any_of(all_of(part, compare("a", "!=", "c")), all_of(part, divides("a", 4))))

    class Alone(dict[Any, Any]):
        def __setitem__(self, key: Any, value: Any) -> None:
            """Keep nothing."""

    once, again = _smt._Env(*_smt._z3()), _smt._Env(*_smt._z3())
    again.conditions = Alone()
    assert _smt.condition_to_z3(whole, once).sexpr() == _smt.condition_to_z3(whole, again).sexpr()
    assert part in once.conditions and not again.conditions
    # The integers count each time, as they decide how many steps a pass gets.
    assert once.bits == again.bits > 0


def test_the_first_model_is_enough_where_only_the_verdict_is_read() -> None:
    names = ("a", "b")
    stated = Facts().at_least("a", 3)._stated
    low, high = compare("a", ">=", "2*b+9"), compare("a", "<=", 2)
    verdict, sizes = _smt.find_minimal_model(stated, low, names, least=False)
    assert verdict == "sat" and sizes is not None and low.holds(sizes) and sizes["a"] >= 3
    assert _smt.find_minimal_model(stated, low, names) == ("sat", {"a": 9, "b": 0})
    assert _smt.find_minimal_model(stated, high, names, least=False) == ("unsat", None)

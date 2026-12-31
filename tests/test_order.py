"""Tests for `_order`, which decides comparisons of two sizes in Python, and for the facts a question is asked with."""
from __future__ import annotations

import itertools
import random
from typing import Any

import pytest

import shaperules as sr
from shaperules import _order, _points, _smt, _witness, dims, forms
from shaperules.cases import AllOf, AnyOf, Compare, Condition, all_of, any_of, compare

from .test_smt import contexts


def _literal(pick: random.Random, names: str) -> Condition:
    left, right = dims.dim(pick.choice(names)), dims.dim(pick.randint(0, 4))
    if pick.random() < 0.6:
        right = forms.add(forms.atom(pick.choice(names)), forms.const(pick.randint(-3, 3)))
    if pick.random() < 0.2:
        left = dims.mul(left, 2)
        if isinstance(right, forms.PolyForm):
            right = forms.add(forms.scale(right, 2), forms.const(pick.randint(0, 1)))
    return Compare(left, pick.choice(("==", "!=", "<=", ">=")), right)


def _condition(pick: random.Random, names: str, deep: int) -> Condition:
    if deep and pick.random() < 0.6:
        join = pick.choice((AllOf, AnyOf))
        return join(tuple(_condition(pick, names, deep - 1) for _ in range(pick.randint(1, 4))))
    return _literal(pick, names)


def _some_facts(pick: random.Random, names: str) -> tuple[tuple[str, str, dims.Dim], ...]:
    facts: list[tuple[str, str, dims.Dim]] = [
        (pick.choice(names), pick.choice(("<=", ">=", "!=")), pick.randint(0, 4)) for _ in range(pick.randint(0, 3))
    ]
    if len(names) > 1:
        low, high = pick.sample(names, 2)
        facts.append((low, "<=", dims.dim(high)))
    return tuple(facts)


def test_an_order_answers_as_all_small_sizes_do() -> None:
    """What the sizes up to 15 say is the answer: these comparisons of at most three names need no larger one."""
    seen = set()
    for seed in range(700):
        pick = random.Random(seed)
        names = "abc"[:pick.randint(1, 3)]
        facts, condition = _some_facts(pick, names), _condition(pick, names, 2)
        claim = _order.read_condition(condition)
        assert claim is not None
        every = (dict(zip(names, values, strict=True)) for values in itertools.product(range(16), repeat=len(names)))
        fit = [sizes for sizes in every if all(_witness.keeps(fact, sizes) for fact in facts)]
        held = [sizes for sizes in fit if condition.holds(sizes)]
        order = _order.Order(facts)
        case = (facts, str(condition))
        assert order.holds is bool(fit), case
        assert order.allows((claim,)) is bool(held), case
        verdict = True if len(held) == len(fit) else None if held else False
        assert order.verdict(claim) is verdict, case
        fixed = {name: held[0][name] for name in names if len({sizes[name] for sizes in held}) == 1}
        assert order.fixed(names, (claim,)) == (fixed if held else None), case
        seen.add(verdict)
    assert seen == {True, False, None}


def test_an_order_says_nothing_past_its_work(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = tuple((f"a{i}", "!=", forms.atom(f"a{i + 1}")) for i in range(20))
    claim = _order.read(forms.atom("a0"), "<=", 5)
    assert claim is not None
    assert _order.Order(facts).verdict(claim) is None
    monkeypatch.setattr(_order, "_MAX_WORK", 3)
    assert _order.Order(facts).verdict(claim) == _order.OPEN


def test_an_order_leaves_open_what_a_fact_it_does_not_hold_may_settle() -> None:
    square = (("n", "==", dims.dim("m*m")), ("n", "<=", 3), ("n", ">=", 2))
    order = _order.Order(square)
    assert not order.exact and order.holds
    # No square is 2 or 3, but only the bounds are held here.
    assert order.allows((_order.ALWAYS,)) is None
    assert _smt.check_stated_sat(square) is False


@pytest.mark.parametrize("link", ["chain", "equal", "shuffled", "star", "offsets"])
def test_a_broadcast_of_chained_names_asks_no_z3(link: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """32 operands whose names the facts chain are decided in Python, whatever the shape of the chain."""
    count = 32
    pairs = [(f"a{i}", f"a{i + 1}") for i in range(count - 1)]
    if link == "shuffled":
        random.Random(3).shuffle(pairs)
    if link == "star":
        pairs = [(f"a{i}", "a0") for i in range(1, count)]
    facts = sr.Facts().equal("a0", "a1") if link == "equal" else sr.Facts()
    for low, high in pairs:
        facts = facts.at_most(low, f"{high}+3" if link == "offsets" else high)
    asked: list[int] = []
    real = _smt._z3

    def counted() -> Any:
        asked.append(1)
        return real()

    monkeypatch.setattr(_smt, "_z3", counted)
    answer = sr.broadcast(*[(f"a{i}",) for i in range(count)], facts=facts)
    assert isinstance(answer, sr.Unknown) and answer.cases is not None
    assert not asked


def test_facts_of_other_names_change_no_answer() -> None:
    """A question is asked with the facts that its names reach."""
    near = sr.Facts().at_most("n", "m").not_equal("n", 1)
    far = near
    for i in range(20):
        far = far.at_most(f"q{i}", f"q{i + 1}")
    for shapes in ([("n",), ("m",)], [("n",), ("k",)], [("n", "m"), ("m", "k")]):
        one, other = sr.broadcast(*shapes, facts=near), sr.broadcast(*shapes, facts=far)
        assert repr(one) == repr(other)
        assert isinstance(one, sr.Unknown) and isinstance(other, sr.Unknown)
        assert repr(one.cases) == repr(other.cases)


def test_facts_that_leave_a_name_alone_are_not_asked_about(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bounds of a name that no fact ties to another say all there is: the other facts are not looked at."""
    facts = sr.Facts().at_least("a", 11).at_least("b", 11).equal("d", "a*b").equal("d", "c*c+7")
    made, answer = contexts(monkeypatch, lambda: sr.squeeze(("n",), facts=facts))
    assert made == 0 and isinstance(answer, sr.Unknown)


def test_points_ask_the_order_before_z3(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = sr.Facts().at_most("a", "b").at_most("b", "c")
    condition = all_of(compare("a", "<=", "c"), any_of(compare("a", "<=", "b"), compare("a", "==", 1)))
    seen = _points.seeing(facts, ("a", "b", "c"))
    assert seen._seen is not None
    assert contexts(monkeypatch, lambda: _points.prove_condition(seen, condition)) == (0, True)


def test_the_groups_of_facts_kept_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_smt, "_MOST_VIEWS", 8)
    groups = _smt._Groups(tuple((f"a{i}", ">=", 1) for i in range(8)))
    for one, other in itertools.combinations(range(8), 2):
        short, whole = groups.views((f"a{one}", f"a{other}"))
        assert {who for who, _, _ in short} == {f"a{one}", f"a{other}"} and whole == groups.stated
        assert len(groups._seen) <= 8


def test_facts_of_other_names_hide_no_proof() -> None:
    """With the facts about x, y and z in the question, Z3 gave up on this refusal, which it proves without them."""
    near = sr.Facts().equal("a", "(b+2)//2").at_most("b", 12)
    far = near.not_equal("y", 2).at_most("x", "z-1")
    for facts in (near, far):
        assert isinstance(sr.reshape(("c*c+2",), ("(a*b+2)//3", "b", "c"), facts=facts), sr.Refused)


def test_what_the_facts_fix_needs_no_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two names that the facts make one are equal before an order of the names is worked out for the new facts."""
    asked: list[None] = []
    real = _smt.compared
    monkeypatch.setattr(_smt, "compared", lambda *question: asked.append(None) or real(*question))
    facts = sr.Facts().equal("n", "k").equal("k", "j")
    assert dims.equal("n", "j", facts) and dims.equal("2*n+m", "k+j+m", facts) and not asked
    assert not dims.equal("n", "m", facts) and asked


def test_a_question_asked_again_is_answered_from_what_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = sr.Facts().not_equal("a", 3).at_most("b", "c").equal("n", "k").at_most("k", "j")
    first = dims.can_be("a", 4, facts), dims.can_be("a", 3, facts), dims.equal("n", "j", facts)
    assert first == (True, False, False)

    def refused(*_: Any) -> Any:
        raise AssertionError("worked out again")

    for name in ("simplify", "bounds"):
        monkeypatch.setattr(sr.Facts, name, refused)
    monkeypatch.setattr(_smt._Groups, "_compare", refused)
    assert (dims.can_be("a", 4, facts), dims.can_be("a", 3, facts), dims.equal("n", "j", facts)) == first


def test_a_name_apart_does_not_ask_whether_the_other_facts_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    real = _smt._Groups._holds
    monkeypatch.setattr(_smt._Groups, "_holds", lambda self, group: asked.append(group) or real(self, group))
    facts = sr.Facts().multiple_of("c", 2).at_least("b", 1).multiple_of("d", 4).at_most("b", "d")
    assert _smt.compared(facts._stated, dims.dim("c"), "==", 4) is None and not asked
    assert _smt.compared(facts._stated, dims.dim("c"), "==", 5) == _smt.OPEN and not asked
    assert _smt.compared(facts._stated, dims.dim("b"), "==", 0) is False and asked
    assert dims.can_be("c", 4, facts) and not dims.can_be("c", 5, facts)


def test_sizes_are_drawn_that_keep_to_a_divisor(monkeypatch: pytest.MonkeyPatch) -> None:
    """No fixed step gives `c + e` a multiple of 8 with `c` above 0: one that puts each name at multiples of 8 does."""
    facts = sr.Facts().equal("d", "c+e").multiple_of("d", 8)
    assert contexts(monkeypatch, lambda: dims.equal("d", "e", facts)) == (0, False)
    drawn = list(_witness.points({"d": forms.add(forms.atom("c"), forms.atom("e"))}, facts._stated, ("d", "e")))
    assert any(sizes["c"] for sizes in drawn) and all(sizes["d"] == sizes["c"] + sizes["e"] for sizes in drawn)
    assert all(sizes["d"] % 8 == 0 for sizes in drawn)


def test_a_comparison_with_an_integer_reads_as_a_difference_does() -> None:
    for text in ("n", "n+3", "2*n-4", "n-m", "n-m+2", "3*n-3*m+6", "n+m", "n*m", "n//2", "2*n-m"):
        size = dims.dim(text)
        for op, number in itertools.product(("==", "!=", "<=", ">=", "<", ">"), (-3, 0, 1, 6)):
            # The same comparison with a name on both sides, which cancels.
            assert isinstance(size, forms.PolyForm)
            other = forms.add(forms.const(number), forms.atom("z"))
            assert _order.read(size, op, number) == _order.read(forms.add(size, forms.atom("z")), op, other)

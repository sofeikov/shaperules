"""Regression tests for issue #512: a lost guard, proofs lost by one more fact, a slow walk, and unchecked names."""
from __future__ import annotations

import itertools
import random

import pytest

import shaperules as sr
from shaperules import Facts, Known, Refused, _points, _smt, adapters, cases, chains, dims, forms
from shaperules import facts as facts_module
from shaperules._demand import backward_demands, demand_accepts, exact_slot, fixed_demand, join_demand
from shaperules.chains import Chain, Ref, Step


def _agrees(guard: sr.Condition, expected: sr.Condition, names: str, most: int = 9) -> bool:
    return all(
        guard.holds(sizes) == expected.holds(sizes)
        for values in itertools.product(range(most), repeat=len(names))
        for sizes in [dict(zip(names, values, strict=True))]
    )


# --- item 1 ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("no_copy", [False, True])
@pytest.mark.parametrize("size", ["2*b", "b+2", "b"])
def test_requires_splits_a_broadcast_where_a_reshape_needs_it(size: str, no_copy: bool) -> None:
    """The axis is `size` where `n == 1 or size == n`, and `reshape(n, -1)` is open on both at once."""
    steps = [Step("broadcast", Ref("x"), Ref("y")), Step("reshape", Ref(0), ("n", -1))]
    found = sr.requires(Chain({"x": ("n",), "y": (size,)}, steps), no_copy=no_copy)
    assert found.complete
    for n, b in itertools.product(range(9), repeat=2):
        sizes = {"n": n, "b": b}
        joined = sr.broadcast((n,), (dims.substitute(size, sizes),))
        runs = isinstance(joined, Known) and isinstance(sr.reshape(joined.value, (n, -1)), Known)
        assert found.guard.holds(sizes) == runs, sizes
        shapes = [dims.substitute_shape(path.shape, sizes) for path in found.paths if path.when.holds(sizes)]
        if runs:
            assert isinstance(joined, Known)
            assert shapes and {Known(shape) for shape in shapes} == {sr.reshape(joined.value, (n, -1))}, sizes


def test_a_path_that_no_way_settles_stays_one() -> None:
    steps = [Step("broadcast", Ref("x"), Ref("y")), Step("reshape", Ref(0), ("c", -1, "d"))]
    found = sr.requires(Chain({"x": ("n", 3), "y": ("2*b", "k")}, steps))
    assert not found.complete
    assert len(found.open) == len({(left.step, left.when) for left in found.open})


def test_a_split_costs_no_path_that_was_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the ways of the open paths are too many, the walk is as it was without them."""
    steps = [Step("broadcast", Ref("x"), Ref("y")), Step("reshape", Ref(0), ("n", -1))]
    chain = Chain({"x": ("n", "m"), "y": ("2*b", "k")}, steps)
    kept = {most: sr.requires(chain, max_paths=most) for most in (1, 2, 3, 4, 6, 256)}
    monkeypatch.setattr(chains, "_by_way", lambda state, known: [])
    for most, found in kept.items():
        plain = sr.requires(chain, max_paths=most)
        for n, m, b, k in itertools.product(range(4), repeat=4):
            sizes = {"n": n, "m": m, "b": b, "k": k}
            assert found.guard.holds(sizes) >= plain.guard.holds(sizes), (most, sizes)
            assert found.necessary.holds(sizes) <= plain.necessary.holds(sizes), (most, sizes)


# --- item 2 ---------------------------------------------------------------------------------------------------


def test_requires_of_slices_makes_few_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each `Facts` costs a search for its bounds. This chain made 480 of them, and makes 100."""
    made = 0
    derive = facts_module._derive

    def counted(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal made
        made += 1
        return derive(*args, **kwargs)

    monkeypatch.setattr(facts_module, "_derive", counted)
    steps = [
        Step("index", Ref(i - 1) if i else Ref("x"), slice(sr.dim(f"s{i % 5}"), sr.dim(f"e{i % 5}"))) for i in range(6)
    ]
    found = sr.requires(Chain({"x": ("a", "c")}, steps))
    assert found.guard == cases.TRUE and found.complete
    assert made <= 200


def test_one_answer_for_all_cases_is_still_found() -> None:
    """`a[3:]` on `m + 2` is `m - 1` where `m >= 1`, else 0: both are 0 with `m <= 1`."""
    assert sr.slice_length("m+2", slice(3, None), facts=Facts().at_most("m", 1)) == Known(0)
    assert not isinstance(sr.slice_length("m+2", slice(3, None), facts=Facts().at_most("m", 2)), Known)


def test_points_keep_to_chained_bounds() -> None:
    facts = Facts().at_most("s", "n").at_most("t", "n-s").at_most("u", "n-s-t").multiple_of("u", 2).at_least("n", 1)
    points = _points.drawn(facts, ("n", "s", "t", "u"))
    assert points is not None and points.all.bit_count() >= _points._ENOUGH
    for n, s, t, u in zip(*(points.values(forms.atom(name)) for name in "nstu"), strict=True):
        assert facts.holds({"n": n, "s": s, "t": t, "u": u})


# --- items 3 and 4 --------------------------------------------------------------------------------------------


def test_a_fact_about_another_name_loses_no_proof() -> None:
    facts = Facts().at_least("m", 1).at_least("k", 1)
    for given in (facts, facts.at_least("n", 1)):
        assert dims.unequal("m//2*m", "k*(m+1)", given)
        assert dims.unequal("k*(m+1)", "m//2*m", given)


def test_the_sign_asked_first_does_not_matter() -> None:
    facts = Facts().at_least("n", 1).at_least("m", 1).at_least("k", 1)
    left, right = dims.dim("m//2*m"), dims.dim("k*(m+1)")
    assert isinstance(left, forms.PolyForm) and isinstance(right, forms.PolyForm)
    for a, b in ((left, right), (right, left)):
        for cached in (_smt._prove_poly_cached, _smt._prove_other_sign_cached):
            cached.cache_clear()
        assert _smt.prove_poly(facts._stated, forms.sub(a, b), "!=", 0) is True
        assert _smt.prove_poly(facts._stated, forms.sub(b, a), "!=", 0) is True


def test_reshape_that_never_fits_is_refused() -> None:
    answer = sr.reshape(
        ("((a+2)//2)*a*a",), ("((a+2)//2)*a", "(a//3)//2", "(a+2)//2"), facts=Facts().equal("a", "(h+2)//2")
    )
    assert isinstance(answer, Refused)
    for h in range(200):
        a = (h + 2) // 2
        assert (a + 2) // 2 * a * a != (a + 2) // 2 * a * (a // 3 // 2) * ((a + 2) // 2)


# --- item 5 ---------------------------------------------------------------------------------------------------


def test_no_multiple_between_two_bounds() -> None:
    facts = Facts().at_least("k", 2).at_most("k", 7)
    for given in (facts, facts.at_most("k", "j")):
        assert dims.unequal("k", "8*g", facts=given)
        assert dims.unequal("8*g", "k", facts=given)
        assert isinstance(sr.broadcast(("k",), ("8*g",), facts=given), Refused)


def test_between_two_bounds_is_exact_at_both_ends() -> None:
    """Every interval, divisor and offset, of either sign, against the integers in it."""
    for low, width, step, offset in itertools.product(range(9), range(8), (2, 3, 5, 8), range(-9, 10)):
        facts = Facts().at_least("k", low).at_most("k", low + width)
        diff = dims._difference(dims.dim("k"), dims.dim(f"{step}*g"))
        assert isinstance(diff, forms.PolyForm)
        shifted = forms.add(diff, forms.const(offset))
        assert isinstance(shifted, forms.PolyForm)
        meets = any((k + offset) % step == 0 for k in range(low, low + width + 1))
        assert facts._between_multiples(shifted) == (not meets), (low, width, step, offset)
        assert facts._between_multiples(forms.neg(shifted)) == (not meets), (low, width, step, offset)


def test_between_multiples_claims_nothing_false() -> None:
    draw = random.Random(512)
    proven = 0
    for _ in range(400):
        facts, ranges = Facts(), {}
        for name in "abc":
            low, high = draw.randint(0, 6), None
            facts = facts.at_least(name, low)
            if draw.random() < 0.7:
                high = low + draw.randint(0, 4)
                facts = facts.at_most(name, high)
            ranges[name] = range(low, (low + 14 if high is None else high) + 1)
        sides = [
            {name: draw.choice((0, 0, 1, 2, 3, 4, 6, 8, 12)) for name in "abc"} | {"": draw.randint(0, 15)}
            for _ in range(2)
        ]
        texts = ["+".join(f"{c}*{name}" if name else str(c) for name, c in side.items()) for side in sides]
        if dims.unequal(*texts, facts=facts):
            proven += 1
            left, right = sides
            for a, b, c in itertools.product(*ranges.values()):
                gaps = [(left[n] - right[n]) * v for n, v in {"a": a, "b": b, "c": c, "": 1}.items()]
                assert sum(gaps) != 0, (texts, facts, a, b, c)
    assert proven > 100


# --- items 6 and 7 --------------------------------------------------------------------------------------------


def test_a_run_is_named_without_its_star() -> None:
    """As `match_shapes(known_runs=...)` says of it."""
    facts = Facts().rank_at_least("*B", 2)
    assert facts.holds({}, runs={"B": (5,)}) is False
    shape = sr.shape("*B", 3)
    for key in ("*B", " B", "", "?", "if"):
        with pytest.raises(ValueError, match="not a run name"):
            facts.holds({}, runs={key: (5,)})
        with pytest.raises(ValueError, match="not a run name"):
            dims.substitute_shape(shape, {}, runs={key: (5,)})
    for bad in (sr.Run("B"), None, 1):
        with pytest.raises(TypeError, match="a run's name is a str"):
            facts.holds({}, runs={bad: (5,)})  # type: ignore[dict-item]
    assert dims.substitute_shape(shape, {}, runs={"B": (5,), "\u03bc": (1,)}) == (5, 3)


def test_a_formula_is_no_name() -> None:
    for key in ("a+b", "2*a", "a//2", "(a)", "3", "", "a + b", "a // 2", "*a", "?", "a-1", "a/2", "a\uff0bb"):
        with pytest.raises(ValueError, match="a size is given for one name"):
            sr.match_shapes({"x": "a+b, a"}, {"x": (5, 1)}, known={key: 3})
        with pytest.raises(ValueError, match="a size is given for one name"):
            dims.substitute("a+b", {key: 3})
        with pytest.raises(ValueError, match="a size is given for one name"):
            Facts().at_least("a", 1).holds({key: 3})
    assert sr.match_shapes({"x": "a+b, a"}, {"x": (5, 1)}, known={"b": 4}) == Known(sr.Bindings({"a": 1, "b": 4}))


@pytest.mark.parametrize("name", ["n'", "if", "n.if", "a.b", "\u00b5", "\u03bc", "\u5927", "n\u2032", "k$1", "x:0"])
def test_names_a_form_may_hold_are_taken(name: str) -> None:
    held = forms.atom("\u03bc" if name == "\u00b5" else name)
    assert dims.substitute(held, {name: 3}) == 3
    assert dims.substitute(held, {held: 3}) == 3


def test_a_fresh_name_is_taken_as_text() -> None:
    held = dims.fresh("k")
    assert dims.substitute(held, {dims.names(held)[0]: 3}) == 3


# The names that the package makes for itself: of `_demand`, of `adapters` and of `_smt`.
_OUR_NAMES = ("<axis 0>", "<other a 0>", "stride 0", " s1", "n /4")


@pytest.mark.parametrize("name", _OUR_NAMES)
def test_our_own_names_are_taken(name: str) -> None:
    """A caller reads the `ValueError` of a substitution as "no sizes take this case": a name refused loses the case."""
    held = forms.atom(name)
    for sizes in ({name: 3}, {"b": 1, name: 3}, {"k#1": 1, name: 3}):
        assert dims.substitute(held, sizes) == 3
        assert dims.substitute_shape((held, "c"), sizes) == (3, dims.dim("c"))
        assert cases.compare(held, "==", 3).holds(sizes)
        assert cases.compare(held, "==", 3).substitute(sizes) == cases.TRUE
    assert Facts().at_least("n", 1).holds({"n": 1, name: 3})


def test_a_demand_keeps_the_case_of_an_empty_axis() -> None:
    """`diff` of 0 elements has 0 elements, as `diff` of 1 has."""
    step = Step("diff", Ref("x"), 1, axis=0)
    (_, _, demand), = backward_demands(step, fixed_demand([exact_slot(0)]), {"x": (0,)})
    assert demand == join_demand(fixed_demand([exact_slot(1)]), fixed_demand([exact_slot(0)]))


@pytest.mark.parametrize("step", [
    *(Step("diff", Ref("x"), n, axis=axis) for n in (1, 2, 3) for axis in (0, -1)),
    Step("diff", Ref("x"), 1, axis=0, prepend=Ref("y")),
    Step("diff", Ref("x"), 2, axis=-1, append=Ref("y")),
    Step("squeeze", Ref("x"), axis=0),
    Step("pad", Ref("x"), 1),
    Step("tile", Ref("x"), 0),
    Step("tile", Ref("x"), (2, 1, 1)),
    Step("repeat", Ref("x"), 2, axis=0),
    Step("partition", Ref("x"), 1, axis=-1),
    Step("argpartition", Ref("x"), 1, axis=0),
    Step("arg_reduce", Ref("x"), axis=0),
    Step("reduce", Ref("x"), axis=None, keepdims=True),
], ids=str)
def test_a_demand_takes_every_operand_that_gives_the_output(step: Step) -> None:
    rule = chains._SHAPE_RULES[step.rule]
    ran = 0
    for x in [(a,) for a in range(5)] + list(itertools.product(range(4), repeat=2)):
        for y in ([x, (1,) * len(x)] if any(value == Ref("y") for value in step.kwargs.values()) else [x]):
            shapes: dict[str | int, sr.Shape] = {"x": x, "y": y}
            args, kwargs = step._resolve_args(shapes)
            answer = rule(*args, **kwargs)
            if not isinstance(answer, Known):
                continue
            ran += 1
            for _, ref, demand in backward_demands(step, fixed_demand(map(exact_slot, answer.value)), shapes):
                assert demand_accepts(demand, shapes[ref.to]), (shapes, answer, demand)
    assert ran


def test_an_adapter_search_keeps_its_witness_for_unknown_strides() -> None:
    laid = sr.Layout(("n", "k"), [forms.atom("stride 0"), forms.atom("stride 1")])
    source = (dims.dim("n"), dims.dim("k"))
    for facts in (None, Facts().at_least("n", 1)):
        witness = adapters._Sizes(source, laid, source[::-1], facts).witness
        assert witness is not None and set(witness) == {"n", "k", "stride 0", "stride 1"}


# --- item 8 ---------------------------------------------------------------------------------------------------


def test_the_guard_is_the_condition_of_the_cases_where_one_is_open() -> None:
    key = (slice(1, sr.sym("k")), [0])
    found = sr.requires(Chain({"x": ("n", "m")}, [Step("index", Ref("x"), key)]))
    assert str(found.guard) == "m >= 1"
    assert found.open and not found.complete
    answer = sr.index(("n", "m"), key)
    assert isinstance(answer, sr.Unknown) and answer.cases is not None
    assert _agrees(found.guard, answer.cases.valid, "nmk", 6)
    paths = cases.any_of(*(path.when for path in found.paths))
    assert _agrees(found.guard, paths, "nmk", 6)


# --- item 9 ---------------------------------------------------------------------------------------------------

_WIDE = Chain(
    {"x": ("1000000000000*n",), "y": ("n", 2000)},
    [Step("matmul", Ref("y"), Ref("y")), Step("broadcast", Ref("x"), Ref("x"))],
)


@pytest.mark.parametrize("no_copy", [False, True])
def test_a_pinned_input_may_be_wide(no_copy: bool) -> None:
    found = sr.requires(_WIDE, no_copy=no_copy)
    assert (str(found.guard), found.complete) == ("n == 2000", True)
    assert [path.shape for path in found.paths] == [(2 * 10**15,)]
    for rule in ("reshape", "broadcast_to"):
        steps = [_WIDE.steps[0], Step(rule, Ref("x"), Ref("x"))]
        found = sr.requires(Chain(_WIDE.inputs, steps), no_copy=no_copy)
        assert (str(found.guard), found.complete) == ("n == 2000", True)


def test_diverge_chain_takes_a_pinned_wide_input() -> None:
    report = sr.diverge_chain("numpy", "torch", _WIDE)
    assert report.complete
    assert any(regime.when.holds({"n": 2000}) for regime in report.regimes)


def test_a_wide_size_the_caller_wrote_is_still_refused() -> None:
    for shape in ((10**16,), ("10000000000000000*n",), ("n",) * 33):
        steps = [Step("matmul", Ref("y"), Ref("y")), Step("broadcast", Ref("x"), Ref("x"))]
        chain = Chain({"x": shape, "y": ("n", 2000)}, steps)
        with pytest.raises(sr.UnsupportedArgument):
            sr.requires(chain)
        with pytest.raises(sr.UnsupportedArgument):
            sr.diverge_chain("numpy", "torch", chain)

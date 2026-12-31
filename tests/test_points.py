"""Sizes tried before Z3 (`shaperules._points`), and the work they save in the proofs of adapters (#358)."""
from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _points, _smt, cases, dims, forms, layout
from shaperules.cases import _LAYOUT_RLIMIT, FALSE, Condition, _reduce, all_of, any_of, compare, divides
from shaperules.chains import Chain, Ref, Step
from shaperules.dims import ANY, substitute_shape
from shaperules.facts import Facts

from .test_smt import contexts

NAMES = ("a", "b", "c", "d")

FACTS = [
    Facts(),
    Facts().at_least("a", 1).at_most("b", 5),
    Facts().equal("a", "3*b").equal("c", "3*a"),
    Facts().equal("a", "b*c").at_least("b", 2),
    Facts().multiple_of("a", 8).not_equal("b", 1).at_least("b", 1),
    Facts().at_most("a", "b").not_equal("c", "d"),
    Facts().at_most("a", "b").at_most("b", "a").equal("d", "a//2 + 1"),
    Facts().at_least("a", 1000).at_most("a", 1003),
    Facts().rank_at_least("B", 1).at_least("a", 1),
]


def _sizes(points: _points.Points) -> list[dict[str, int]]:
    """The points, each as the size of every name."""
    columns = {name: points.values(forms.atom(name)) for name in points.names}
    return [dict(zip(columns, row, strict=True)) for row in zip(*columns.values(), strict=True)]


def _set(points: _points.Points, found: int) -> list[bool]:
    return [bool(holds) for holds in found.to_bytes(points.all.bit_length() // 8 + 1, "little")]


def _allows(facts: Facts, sizes: Mapping[str, int]) -> bool:
    for who, relation, bound in facts._stated:
        value = bound if isinstance(bound, int) else dims.substitute(bound, sizes)
        assert isinstance(value, int)
        size = sizes.get(who, 0)
        if not {
            ">=": size >= value, "<=": size <= value, "==": size == value, "!=": size != value,
            "%": relation == "%" and size % value == 0, "rank>=": True,
        }[relation]:
            return False
    return True


def _condition(draw: random.Random, depth: int = 2) -> Condition:
    if depth and draw.random() < 0.7:
        parts = [_condition(draw, depth - 1) for _ in range(draw.randint(2, 3))]
        return all_of(*parts) if draw.random() < 0.5 else any_of(*parts)

    def size() -> Any:
        return draw.choice(["a", "b", "a*b", "b*c", "a*b*c", "c*d", "a//2", "(a+b)//3", "2*c", "a+b", "d*d", 1, 4, 12])

    if draw.random() < 0.15:
        found = divides(size(), draw.randint(2, 4))
        return ~found if draw.random() < 0.5 else found
    return compare(size(), draw.choice(["==", "!=", "<=", ">="]), size())


@pytest.mark.parametrize("facts", FACTS, ids=repr)
def test_the_points_keep_the_facts_and_answer_as_the_condition(facts: Facts) -> None:
    points = _points.drawn(facts, NAMES)
    assert points is not None
    every = _sizes(points)
    assert set(NAMES) <= points.names and all(_allows(facts, sizes) for sizes in every)
    draw = random.Random(1)
    for _ in range(60):
        condition = _condition(draw)
        assert _set(points, points.where(condition)) == [condition.holds(sizes) for sizes in every], str(condition)
    # They depend on the facts and the names alone.
    _points.drawn.cache_clear()
    again = _points.drawn(facts, NAMES)
    assert again is not None and _sizes(again) == every


@pytest.mark.parametrize("facts", FACTS, ids=repr)
def test_the_points_change_no_answer(facts: Facts) -> None:
    draw = random.Random(2)
    seen = _points.seeing(facts, NAMES)
    assert seen == facts and seen._seen is not None and facts._seen is None
    for _ in range(40):
        condition = _condition(draw)
        assert condition.under(seen) == condition.under(facts), str(condition)
        reduced = _reduce(condition, seen, rlimit=_LAYOUT_RLIMIT)
        assert reduced == _reduce(condition, facts, rlimit=_LAYOUT_RLIMIT), str(condition)
        try:
            more = condition.facts_part(facts)
        except ValueError as why:
            with pytest.raises(type(why)):
                condition.facts_part(seen)
            continue
        with_points = condition.facts_part(seen)
        assert with_points == more
        # `_met` and `_swaps` keep what the questions asked so far found, not a fact.
        kept = [slot for slot in Facts.__slots__ if slot not in ("_seen", "_met", "_swaps")]
        assert all(getattr(with_points, slot) == getattr(more, slot) for slot in kept)
        if with_points._seen is not None:
            points, among = with_points._seen
            assert among and all(
                _allows(more, sizes) for sizes, kept in zip(_sizes(points), _set(points, among), strict=True) if kept
            )


PATH = (
    Facts().at_most("s", "e").at_most("t", "u").at_least("s", 1).at_most("s", "a-1").at_most("t", "e-s")
    .at_most("u", "e-s-1").at_most("e", "a").at_least("t", 1).not_equal("a", 7)
)
"""The facts of a path of slices: few of the sizes drawn keep to all of them."""


def test_points_around_one_size_keep_the_facts_and_change_no_answer() -> None:
    assert len(PATH._stated) >= _points.MANY_FACTS
    seen = _points.around(PATH, ("a", "b"))
    assert seen == PATH and seen._seen is not None and seen._seen[0].names >= {"a", "b", "e", "s", "t", "u"}
    sizes = _sizes(seen._seen[0])
    assert len(sizes) > 20 and all(_allows(PATH, one) for one in sizes)
    for left, op, right in itertools.product(("a-s", "e-s-t", "u-t", "a*b"), ("==", "<=", ">="), ("t", "u", 1)):
        condition = any_of(compare(left, op, right), compare("a", "==", "u"))
        assert condition.under(seen) == condition.under(PATH), str(condition)


def test_one_answer_for_all_cases_is_found_with_points_and_without() -> None:
    def common(cases_: list[tuple[Condition, Any]], facts: Facts) -> Any:
        found = cases._common([cases.Case(when, sr.Known((dims.dim(size),))) for when, size in cases_], facts)
        return None if found is None else dims.fmt(found.value[0])

    one, zero, more = compare("m", "==", 1), compare("m", "==", 0), compare("m", ">=", 2)
    for facts in (Facts().at_most("m", 1), PATH.at_most("m", 1)):
        for given in (facts, _points.seeing(facts, ("m", "n")), _points.around(facts, ("m", "n"))):
            assert common([(one, "m-1"), (zero, 0)], given) == "0"
            assert common([(one, "m"), (zero, 0)], given) == "m"
            assert common([(one, "m"), (zero, 1)], given) == "1"
            assert common([(one, "n"), (zero, 1)], given) is None
            assert common([(one, "n"), (zero, "n+m")], given) == "n"
            # A case that the facts rule out has no say, wherever it stands.
            assert common([(more, "n"), (one, "m"), (zero, 0)], given) == "m"
            assert common([(one, "m"), (more, "n"), (zero, 0)], given) == "m"
            # One case that no facts can state leaves the answer open.
            assert common([(one, 1), (compare("m*n", ">=", 3), 1)], given) is None


def test_a_part_met_before_is_reduced_and_tidied_once() -> None:
    from shaperules.chains import _tidy_guard

    draw = random.Random(3)
    facts = Facts().at_most("a", "b").at_least("c", 1)
    reduced: dict[Condition, Condition | None] = {}
    tidied: dict[Condition, Condition | None] = {}
    parts = [_condition(draw) for _ in range(8)]
    for _ in range(40):
        condition = draw.choice([all_of, any_of])(*draw.sample(parts, 3))
        assert _reduce(condition, facts, kept=reduced) == _reduce(condition, facts), str(condition)
        assert str(_tidy_guard(condition, tidied)) == str(_tidy_guard(condition)), str(condition)


def test_a_claim_about_an_unknown_name_or_size_goes_to_z3() -> None:
    seen = _points.seeing(Facts(), ("a",))
    assert seen._seen is not None
    assert _points.prove_poly(seen, dims.sub("b*b", "b"), ">=", 0) is True
    assert _points.prove_poly(seen, ANY, ">=", 0) is not False
    assert _points.narrowed(seen._seen, (("b", ">=", 1),)) is None
    assert not _points.pins_none(seen._seen, ("b",)) and _points.pins_none(seen._seen, ("a",))
    assert not _points.pins_none(_points.narrowed(seen._seen, (("a", "==", 3),)), ("a",))


def test_a_product_of_many_factors_is_compared() -> None:
    """Long operator chains are worked out in a loop without hitting Python's recursion limit."""
    assert str(compare("+".join(["n"] * 1100), "<=", "k*m")) == "k*m >= 1100*n"
    assert dims.dim("*".join(["n"] * 1100)) is ANY


def test_only_a_claim_for_z3_draws_points(monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[object] = []
    seeing = _points.seeing
    monkeypatch.setattr(_points, "seeing", lambda facts, names: drawn.append(names) or seeing(facts, names))
    compare("a + b", "==", "c + d")
    assert not drawn
    compare("a*b", "==", "c + d")
    compare("3*a + 5*b", "==", 4)
    assert len(drawn) == 2


def test_points_forget_what_they_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    # The points without facts serve the whole process.
    monkeypatch.setattr(_points, "_MOST_KEPT", 10)
    points = _points.Points({"a": [1, 2, 3], "b": [3, 2, 1]}, 3)
    for i in range(100):
        assert _set(points, points.where(compare("a*b", "==", i))) == [i == 3, i == 4, i == 3]
        assert len(points._where) <= 10


# The calls of issue #358.

CHAIN = Chain({"x": ("n", "k", "m"), "y": ("k", 1)}, [
    Step("transpose", Ref("x"), (1, 2, 0)),
    Step("reduce_shape", "sum", Ref(0), axis=0),
    Step("matmul", Ref(1), Ref("y")),
])
CHAIN_FACTS = Facts().equal("n", "3*b").equal("k", "3*n")
FLAT = ("C*H*W", "C*H*W", "N"), ("N", "C*H*W", "C*H*W")
PATCHES = ("B", "C", "h*P", "w*P"), ("B", "h*w", "P*P*C")
NHWC = layout.transpose(layout.c_order(("B", "h*P", "w*P", "C")), (0, 3, 1, 2)).unwrap()


@pytest.mark.parametrize(("call", "answers", "most"), [
    # Each with the contexts it makes now and those it made before.
    pytest.param(lambda: sr.repair_graph(CHAIN, facts=CHAIN_FACTS), 23, 300, id="repair: 177, 3322 before"),
    pytest.param(lambda: sr.synthesize_adapter(*FLAT), 26, 450, id="equal axes: 270, 2565 before"),
    pytest.param(lambda: sr.synthesize_adapter(*PATCHES), 4, 80, id="patches: 37, 155 before"),
    pytest.param(lambda: sr.synthesize_adapter(*PATCHES, layout=NHWC), 4, 550, id="NHWC: 328, 4431 before"),
    pytest.param(
        lambda: sr.synthesize_adapter(*PATCHES, layout=NHWC, max_candidates=1), 1, 330, id="first: 194, 2934 before"
    ),
])
def test_the_proof_of_a_view_asks_z3_little(
    monkeypatch: pytest.MonkeyPatch, call: Callable[[], Any], answers: int, most: int
) -> None:
    """Issue #358: these calls took 5 to 9 s, nearly all of it for questions that a few sizes answer."""
    made, found = contexts(monkeypatch, call)
    assert len(found) == answers and 0 < made <= most


def test_the_plain_edits_of_the_chain_come_first() -> None:
    found = sr.repair_graph(CHAIN, facts=CHAIN_FACTS)
    assert str(found[0]) == "node 0 (transpose): axes (1, 2, 0) -> (0, 2, 1)"
    edges = [str(repair).startswith("edge") for repair in found]
    assert edges == sorted(edges)


@pytest.mark.parametrize("options", [
    {"source": PATCHES[0], "expect": PATCHES[1], "layout": NHWC},
    {"source": PATCHES[0], "expect": PATCHES[1]},
    {"source": FLAT[0], "expect": FLAT[1], "max_candidates": 8},
], ids=["NHWC", "patches", "equal axes"])
def test_the_guards_of_the_adapters_are_as_numpy_does(options: dict[str, Any]) -> None:
    """No guard claims a view where NumPy copies, and a complete one leaves no view out."""
    found = sr.synthesize_adapter(**options)
    for count in range(1, len(found) + 1):
        assert sr.synthesize_adapter(**{**options, "max_candidates": count}) == found[:count]
    source = dims.as_shape(options["source"])
    laid = options.get("layout", layout.c_order(source))
    names = sorted({name for size in source for name in dims.names(size)})  # type: ignore[arg-type]
    views = copies = 0
    for sizes in itertools.product((1, 2, 3), repeat=len(names)):
        at = dict(zip(names, sizes, strict=True))
        shape = substitute_shape(laid.shape, at)
        strides = [stride if isinstance(stride, int) else forms.evaluate(stride, at) for stride in laid.strides]
        size = int(np.prod(shape))
        array = np.lib.stride_tricks.as_strided(np.zeros(size, np.int8), shape, strides)  # type: ignore[arg-type]
        for adapter in found:
            out, kept = array, True
            for step in adapter.steps:
                args = [
                    substitute_shape(arg, at) if step.op is sr.adapters.AdapterOp.RESHAPE else arg for arg in step.args
                ]
                out = getattr(np, step.op.value)(out, *args)
                kept = kept and np.shares_memory(array, out)
            holds = adapter.guard.holds(at)
            assert kept or not holds, (str(adapter), at)
            assert holds or not (kept and adapter.complete), (str(adapter), at)
            views, copies = views + kept, copies + (not kept)
    assert views and copies


def test_a_branch_that_no_size_reaches_does_not_grow() -> None:
    """The tree of cases stops at 256 places. Branches that no size reaches filled it here, and no case was given."""
    # Every other element of the last axis of a `(P, H, C, 2*H)` array of which every other one was taken before.
    laid = layout.Layout(("P", "H", "C", "(H+1)//2"), ("2*C*H*H", "2*C*H", "2*H", 4), 0)
    answer = layout.reshape(laid, ("C", 1, "H", "H", "P"), facts=Facts())
    assert isinstance(answer, sr.Unknown) and answer.cases is not None
    kinds = set()
    for p, h, c in itertools.product(range(4), range(5), range(4)):
        at = {"P": p, "H": h, "C": c}
        array = np.zeros((p, h, c, 2 * h), np.int8)[..., ::2][..., ::2]
        got = answer.cases.at(at)
        try:
            real = array.reshape(c, 1, h, h, p)
        except ValueError:
            assert isinstance(got, sr.Refused) and got.refusal.kind != "reshape-copies", at
            kinds.add("refused")
            continue
        if isinstance(got, sr.Known):
            assert got.value.layout.shape == real.shape and (not real.size or np.shares_memory(array, real)), at
            kinds.add("view")
        else:
            assert got.refusal.kind == "reshape-copies" and not np.shares_memory(array, real), at
    # The sizes agree only where `H` is 0 or 1, and every such reshape is a view.
    assert kinds == {"refused", "view"}


# The calls of issue #435.

IMG_CHAIN = Chain(
    {"x": ("b", "h*p", "w*q", "c")},
    [
        Step("transpose", Ref("x"), (0, 3, 1, 2)),
        Step("reshape", Ref(0), ("b", "c", "h", "p", "w", "q")),
        Step("transpose", Ref(1), (0, 2, 4, 1, 3, 5)),
        Step("reshape", Ref(2), ("b", "h*w", "c*p*q")),
    ],
)
VIDEO = Chain(
    {"x": ("b", "t*p", "h*q", "w*r", "c")},
    [
        Step("transpose", Ref("x"), (0, 4, 1, 2, 3)),
        Step("reshape", Ref(0), ("b", "c", "t", "p", "h", "q", "w", "r")),
        Step("transpose", Ref(1), (0, 2, 4, 6, 1, 3, 5, 7)),
        Step("reshape", Ref(2), ("b", "t*h*w", "c*p*q*r")),
    ],
)
IMAGE = ("b", "c", "h*p", "w*q")
PATCHES435 = Chain(
    {"x": ("p*q*c", "h*w", "b")},
    [Step("transpose", Ref("x")), Step("broadcast", Ref(0), IMAGE)],
)
IMG_SHAPE = ("b", "h*w", "p*q*c")
VID_SHAPE = ("b", "t*h*w", "p*q*r*c")
VID_TARGET = ("b", "c", "t*p", "h*q", "w*r")


def _clear_proof_caches() -> None:
    for mod in (_smt, _points, cases):
        for name in dir(mod):
            obj = getattr(mod, name)
            if hasattr(obj, "cache_clear"):
                obj.cache_clear()


@pytest.mark.parametrize(("call", "most", "check"), [
    pytest.param(
        lambda: sr.requires(VIDEO, no_copy=True),
        450,
        lambda res: not res.complete and {o.reason for o in res.open} == {"too many layout cases"},
        id="video no_copy: was 3296",
    ),
    pytest.param(
        lambda: sr.requires(IMG_CHAIN, no_copy=True),
        250,
        lambda res: res.complete and not res.open,
        id="NHWC image chain: was 402",
    ),
    pytest.param(
        lambda: sr.repair_graph(PATCHES435, expect=IMAGE),
        650,
        lambda res: len(res) == 8,
        id="repair_graph(patches): was 1801",
    ),
    pytest.param(
        lambda: sr.synthesize_adapter(IMG_SHAPE, IMAGE, layout=layout.f_order(IMG_SHAPE)),
        650,
        lambda res: len(res) == 12,
        id="image F order: was 2858",
    ),
    pytest.param(
        lambda: sr.synthesize_adapter(VID_SHAPE, VID_TARGET, layout=layout.f_order(VID_SHAPE), max_candidates=1),
        550,
        lambda res: len(res) == 1,
        id="video F order max=1: was 3116",
    ),
    pytest.param(
        lambda: sr.synthesize_adapter(VID_SHAPE, VID_TARGET, layout=layout.f_order(VID_SHAPE)),
        650,
        lambda res: len(res) == 36,
        id="video F order all: did not finish in 100s",
    ),
])
def test_the_shared_layout_budget_bounds_z3_work(
    monkeypatch: pytest.MonkeyPatch, call: Callable[[], Any], most: int, check: Callable[[Any], bool]
) -> None:
    """Issue #435: a shared walk and adapter budget bounds work on three-split and non-C-order reshapes."""
    _clear_proof_caches()
    made, result = contexts(monkeypatch, call)
    assert check(result) and 0 < made <= most


def test_video_requires_no_copy_is_sound_against_numpy() -> None:
    """Issue #435: even when the shared budget leaves paths open, guard and necessary stay sound."""
    pre = sr.requires(VIDEO, no_copy=True)
    assert not pre.complete
    names = ("b", "t", "p", "h", "q", "w", "r", "c")
    # Include all 0/1/2 combinations on a representative subset plus every single-axis 0 or 1 case.
    sample: set[tuple[int, ...]] = {(1,) * 8, (2,) * 8, (0,) * 8}
    for at in range(8):
        for val in (0, 1):
            row = [2] * 8
            row[at] = val
            sample.add(tuple(row))
    for i in range(8):
        for j in range(i + 1, 8):
            row = [2] * 8
            row[i] = 1
            row[j] = 1
            sample.add(tuple(row))
    views = copies = 0
    for vals in sorted(sample):
        at = dict(zip(names, vals, strict=True))
        b, t, p, h, q, w, r, c = vals
        x = np.zeros((b, t * p, h * q, w * r, c), np.int8)
        y0 = np.transpose(x, (0, 4, 1, 2, 3))
        y1 = y0.reshape((b, c, t, p, h, q, w, r))
        y2 = np.transpose(y1, (0, 2, 4, 6, 1, 3, 5, 7))
        y3 = y2.reshape((b, t * h * w, c * p * q * r))
        is_view = x.size == 0 or (
            np.shares_memory(x, y0)
            and np.shares_memory(x, y1)
            and np.shares_memory(x, y2)
            and np.shares_memory(x, y3)
        )
        assert not pre.guard.holds(at) or is_view, at
        assert pre.necessary.holds(at) or not is_view, at
        views, copies = views + is_view, copies + (not is_view)
    assert views and copies


@pytest.mark.parametrize(("shape", "target", "limit"), [
    (IMG_SHAPE, IMAGE, None),
    (VID_SHAPE, VID_TARGET, 2),
])
def test_fortran_unpatch_adapters_are_sound_and_prefix_stable(
    shape: tuple[str, ...], target: tuple[str, ...], limit: int | None
) -> None:
    """Issue #435: Fortran-order un-patch guards never claim a view where NumPy copies, and prefixes match."""
    laid = layout.f_order(shape)
    found = sr.synthesize_adapter(
        shape, target, layout=laid, **({} if limit is None else {"max_candidates": limit})
    )
    for count in range(1, len(found) + 1):
        assert sr.synthesize_adapter(shape, target, layout=laid, max_candidates=count) == found[:count]
    names = sorted({name for size in shape for name in dims.names(size)})  # type: ignore[arg-type]
    sample: set[tuple[int, ...]] = {(1,) * len(names), (2,) * len(names)}
    for at in range(len(names)):
        row = [2] * len(names)
        row[at] = 1
        sample.add(tuple(row))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            row = [2] * len(names)
            row[i] = 1
            row[j] = 1
            sample.add(tuple(row))
    for vals in sorted(sample):
        at = dict(zip(names, vals, strict=True))
        conc = substitute_shape(laid.shape, at)
        strides = [s if isinstance(s, int) else forms.evaluate(s, at) for s in laid.strides]
        array = np.lib.stride_tricks.as_strided(
            np.zeros(int(np.prod(conc)), np.int8), conc, strides  # type: ignore[arg-type]
        )
        for adapter in found:
            out, kept = array, True
            for step in adapter.steps:
                args = [
                    substitute_shape(arg, at) if step.op is sr.adapters.AdapterOp.RESHAPE else arg
                    for arg in step.args
                ]
                out = getattr(np, step.op.value)(out, *args)
                kept = kept and (out.size == 0 or np.shares_memory(array, out))
            holds = adapter.guard.holds(at)
            assert kept or not holds, (str(adapter), at)
            assert holds or not (kept and adapter.complete), (str(adapter), at)


def test_layout_budget_is_independent_of_caches() -> None:
    """Issue #435: charging Z3 questions before cache lookup gives identical results cold and warm."""
    _clear_proof_caches()
    cold_pre = sr.requires(VIDEO, no_copy=True)
    cold_ads = sr.synthesize_adapter(IMG_SHAPE, IMAGE, layout=layout.f_order(IMG_SHAPE))
    warm_pre = sr.requires(VIDEO, no_copy=True)
    warm_ads = sr.synthesize_adapter(IMG_SHAPE, IMAGE, layout=layout.f_order(IMG_SHAPE))
    assert warm_pre == cold_pre
    assert warm_ads == cold_ads


def test_carry_layout_pins_expands_monomial_products() -> None:
    """Exact monomial-product constraints over non-negative names expand without touching floors."""
    cond, pins = layout._carry_layout_pins(compare("p*t", "==", 1))
    assert pins == {"p": 1, "t": 1} and cond == all_of(compare("p", "==", 1), compare("t", "==", 1))

    assert layout._carry_layout_pins(compare("2*p*t", "==", 1)) == (FALSE, {})

    nz_cond, nz_pins = layout._carry_layout_pins(compare("p*t", "!=", 0))
    assert nz_pins == {} and nz_cond == all_of(compare("p", ">=", 1), compare("t", ">=", 1))

    ge_cond, ge_pins = layout._carry_layout_pins(compare("p*t", ">=", 1))
    assert ge_pins == {} and ge_cond == all_of(compare("p", ">=", 1), compare("t", ">=", 1))

    # A floored division can be negative, so it must not be expanded.
    floor_cmp = compare(forms.mul(forms.floor_div(forms.atom("p"), 2), forms.atom("t")), "==", 1)
    assert layout._carry_layout_pins(floor_cmp) == (floor_cmp, {})

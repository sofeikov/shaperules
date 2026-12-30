"""Regression tests for issue #513: lost view proofs, own results refused, and faults in the list of adapters."""
from __future__ import annotations

import itertools
import random
from typing import Any

import numpy as np
import pytest
from numpy.lib.stride_tricks import as_strided

import shaperules as sr
from shaperules import Facts, Known, Layout, Refused, Unknown, dims, layout
from shaperules.adapters import Adapter
from shaperules.cases import FALSE, TRUE

from .test_adapters import _execute


def _assignments(names: str, facts: Facts | None = None, most: int = 4) -> list[dict[str, int]]:
    every = (dict(zip(names, values, strict=True)) for values in itertools.product(range(most), repeat=len(names)))
    return [sizes for sizes in every if facts is None or facts.holds(sizes)]


def _array(laid: Layout, sizes: dict[str, int]) -> np.ndarray[Any, Any]:
    """The array of a layout with no negative stride, over a buffer of its own."""
    made = laid._substitute(sizes)
    shape, strides = [int(str(d)) for d in made.shape], [int(str(s)) for s in made.strides]
    last = sum((d - 1) * s for d, s in zip(shape, strides, strict=True) if d)
    buffer = np.arange(last + 1, dtype=np.int64)
    return as_strided(buffer, shape, [s * buffer.itemsize for s in strides])


def _check_adapters(found: sr.Adapters, laid: Layout, names: str, facts: Facts | None = None, most: int = 4) -> None:
    """Each adapter gives the target, with every element once, and says rightly whether it copies."""
    for sizes in _assignments(names, facts, most):
        x = _array(laid, sizes)
        for adapter in found:
            y = _execute(adapter, x, sizes)
            assert y.shape == sr.substitute_shape(adapter.result, sizes), (str(adapter), sizes)
            assert sorted(y.ravel().tolist()) == sorted(x.ravel().tolist()), (str(adapter), sizes)
            if y.size:
                shared = np.shares_memory(x, y)
                assert adapter.zero_copy in (None, shared), (str(adapter), sizes)
                assert shared or not adapter.guard.holds(sizes), (str(adapter), sizes)
                assert not shared or adapter.guard.holds(sizes) or not adapter.complete, (str(adapter), sizes)


# --- item 1 ---------------------------------------------------------------------------------------------------

_ONES = [
    (("n", "m"), Facts().at_most("m", 1)),
    (("n", "m"), Facts().at_most("n", 1)),
    (("n", "k", "m"), Facts().at_most("k", 1)),
    (("n", "k", "m"), Facts().at_most("m", 1).at_most("k", 1)),
    (("n", "k", "m"), Facts().at_most("n", 1).at_most("m", 1)),
    (("n", "m*k", "m"), Facts().at_most("m", 1)),
    (("n", "m+1", "m"), Facts().at_most("m", 1)),
    (("n", "k", "m"), Facts().at_most("m", 1).equal("k", "2*m")),
]


@pytest.mark.parametrize(("shape", "facts"), _ONES)
def test_a_size_of_at_most_1_loses_no_proof_of_contiguity(shape: tuple[str, ...], facts: Facts) -> None:
    c, f = layout.c_order(shape), layout.f_order(shape)
    assert layout.c_contiguous(c, facts=facts) == Known(True)
    assert layout.f_contiguous(f, facts=facts) == Known(True)
    for made in (
        layout.ravel(c, facts=facts), layout.reshape(c, (-1,), facts=facts), layout.reshape(c, shape[::-1], facts=facts)
    ):
        assert isinstance(made, Known) and made.value.view
    assert layout.ravel(c, facts=facts).unwrap().layout.strides == (1,)


def test_a_stride_without_the_size_of_at_most_1_stays_proven() -> None:
    """`x[:, :k]` with `k <= 1` keeps strides that do not hold `k`."""
    facts = Facts().at_most("k", 1)
    assert layout.c_contiguous(Layout(("n", "k", "m"), ("m", "m", 1)), facts=facts) == Known(True)
    assert layout.f_contiguous(Layout(("m", "k", "n"), (1, "m", "m")), facts=facts) == Known(True)
    two = facts.at_most("j", 1)
    for strides in (("m", 7, "m", 1), ("j*m", 7, "m", 1), ("k*m", 7, "m", 1), ("j*k*m", "k*m", "m", 1)):
        assert layout.c_contiguous(Layout(("n", "j", "k", "m"), strides), facts=two) == Known(True), strides


def test_sizes_of_at_most_1_that_are_never_all_1_leave_no_element() -> None:
    facts = Facts().at_most("k", 1).at_most("m", 1).not_equal("k", "m")
    assert layout.c_contiguous(Layout(("n", "k", "m"), (5, 3, 1)), facts=facts) == Known(True)


def test_contiguity_with_sizes_of_at_most_1_against_numpy() -> None:
    rng = random.Random(513)
    sizes_, strides_ = ("n", "m", "k", 1, 2, "2*m", "m*k", "m+1"), ("m", "k", "m*k", 1, 2, "2*m", "n", "m+1")
    seen = {True: 0, False: 0}
    for _ in range(400):
        rank = rng.randint(1, 3)
        laid = Layout([rng.choice(sizes_) for _ in range(rank)], [rng.choice(strides_) for _ in range(rank)])
        facts = Facts()
        for name in "nmk":
            facts = rng.choice([facts, facts.at_most(name, 1), facts.at_most(name, 1), facts.at_least(name, 1)])
        c, f = layout.c_contiguous(laid, facts=facts), layout.f_contiguous(laid, facts=facts)
        flat = layout.ravel(laid, facts=facts)
        for sizes in _assignments("nmk", facts):
            x = _array(laid, sizes)
            for answer, flag in ((c, x.flags.c_contiguous), (f, x.flags.f_contiguous)):
                if isinstance(answer, Known):
                    assert answer.value == flag, (layout.text(laid), facts, sizes)
                    seen[flag] += 1
            if isinstance(flat, Known) and x.size:
                assert flat.value.view == np.shares_memory(x, np.ravel(x)), (layout.text(laid), facts, sizes)
    assert min(seen.values()) > 100


# --- item 2 ---------------------------------------------------------------------------------------------------


def test_the_axis_movers_take_a_layout_of_more_than_32_axes() -> None:
    wide = layout.expand_dims(layout.c_order((1,) * 30 + (2, 3)), 0).unwrap()
    x = np.expand_dims(np.arange(6).reshape((1,) * 30 + (2, 3)), 0)
    assert len(wide.shape) == 33
    for made, wanted in (
        (layout.transpose(wide), np.transpose(x)),
        (layout.swapaxes(wide, 0, -1), np.swapaxes(x, 0, -1)),
        (layout.moveaxis(wide, -1, 0), np.moveaxis(x, -1, 0)),
        (layout.expand_dims(wide, 1), np.expand_dims(x, 1)),
    ):
        laid = made.unwrap()
        assert laid.shape == wanted.shape
        long = [at for at, size in enumerate(laid.shape) if size != 1]
        assert len(long) == 2
        assert [laid.strides[at] for at in long] == [wanted.strides[at] // x.itemsize for at in long]
    assert isinstance(layout.swapaxes(wide, 0, 33), Refused)
    # What a caller writes is held to the limit as before.
    with pytest.raises(sr.UnsupportedArgument):
        layout.c_order((1,) * 33)


# --- item 3 ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("offset", "shared"), [((0, 0, 1), False), ((0, 0, 0), True), ((1, 0, 2), True)])
def test_axes_joined_past_the_limit_of_a_given_size(offset: tuple[int, int, int], shared: bool) -> None:
    def laid(s: int, o: int = 0) -> Layout:
        return Layout((3, s, s), (2 * s * s, s, 1), o)

    def moved(s: int) -> Layout:
        return laid(s, offset[0] + offset[1] * s + offset[2] * s * s)

    assert layout.overlap(laid(10**8), moved(10**8)) == layout.overlap(laid(10), moved(10)) == Known(shared)
    safe = layout.in_place(laid(10), moved(10))
    assert isinstance(safe, Known) and layout.in_place(laid(10**8), moved(10**8)) == safe
    first = set(_array(laid(10), {}).ravel().tolist())
    assert bool(first & {place + moved(10).offset for place in first}) == shared


# --- item 4 ---------------------------------------------------------------------------------------------------

_WIDE = tuple(f"a{i}" for i in range(17))


def test_reshape_of_17_symbolic_axes() -> None:
    assert sr.reshape(_WIDE, _WIDE) == Known(dims.as_shape(_WIDE))
    joined = ("a0*a1", *_WIDE[2:])
    assert sr.reshape(_WIDE, joined) == Known(dims.as_shape(joined))
    pairs = tuple(f"a{i}*a{i + 1}" for i in range(0, 16, 2))
    assert sr.reshape(_WIDE, (*pairs, "a16")) == Known(dims.as_shape((*pairs, "a16")))
    same = Facts().equal("a0", "b")
    assert sr.reshape(_WIDE, ("b", *_WIDE[1:]), facts=same) == Known(dims.as_shape(("b", *_WIDE[1:])))


def test_equal_axes_that_may_be_0_refuse_nothing() -> None:
    """`2*a0` elements fit `a0` where another axis is 0."""
    asked = ("2*a0", *_WIDE[1:])
    left_open = sr.reshape(_WIDE, asked)
    assert isinstance(left_open, Unknown) and isinstance(left_open.likely, Refused)
    facts = Facts()
    for name in _WIDE:
        facts = facts.at_least(name, 1)
    assert isinstance(sr.reshape(_WIDE, asked, facts=facts), Refused)
    assert left_open.cases is not None
    for empty in (None, "a0", "a9"):
        sizes = {name: 0 if name == empty else 1 for name in _WIDE}
        (then,) = [case.then for case in left_open.cases.expanded() if case.when.holds(sizes)]
        assert isinstance(then, Known) == (empty is not None)


def test_the_size_to_work_out_among_17_axes() -> None:
    asked = ("a0*a1", -1, *_WIDE[3:])
    filled = dims.as_shape(("a0*a1", *_WIDE[2:]))
    facts = Facts()
    for name in _WIDE:
        if name != "a2":
            facts = facts.at_least(name, 1)
    assert sr.reshape(_WIDE, asked, facts=facts) == Known(filled)
    left_open = sr.reshape(_WIDE, asked)
    assert isinstance(left_open, Unknown) and left_open.likely == Known(filled)
    assert left_open.cases is not None
    for empty, runs in ((None, True), ("a2", True), ("a9", False)):
        sizes = {name: 0 if name == empty else 1 for name in _WIDE}
        (then,) = [case.then for case in left_open.cases.expanded() if case.when.holds(sizes)]
        assert isinstance(then, Known) == runs


def test_reshape_past_the_degree_limit_agrees_with_the_element_counts() -> None:
    rng = random.Random(513)
    known = refused = 0
    for _ in range(150):
        source = [rng.choice(("n", "m", "k", "n+1")) for _ in range(rng.randint(17, 20))]
        target: list[Any] = rng.sample(source, len(source))
        for _ in range(rng.randint(0, 3)):
            at = rng.randrange(len(target) - 1)
            target[at:at + 2] = [f"({target[at]})*({target[at + 1]})"]
        change = rng.random()
        if change < 0.6:
            target[rng.randrange(len(target))] = -1 if change < 0.3 else rng.choice(("n", "2*m", 3))
        facts = Facts()
        for name in "nmk":
            facts = rng.choice([facts, facts.at_least(name, 1), facts.at_most(name, 1), facts.at_least(name, 2)])
        answer = sr.reshape(source, target, facts=facts)
        cases = answer.cases.expanded() if isinstance(answer, Unknown) and answer.cases is not None else ()
        for sizes in _assignments("nmk", facts, 3):
            shape = sr.substitute_shape(source, sizes)
            asked = tuple(-1 if d == -1 else dims.substitute(d, sizes) for d in target)
            there = next((case.then for case in cases if case.when.holds(sizes)), answer)
            if isinstance(there, Unknown):
                continue
            real = sr.reshape(shape, asked)
            assert isinstance(there, Known) == isinstance(real, Known), (source, target, facts, sizes)
            known += isinstance(real, Known)
            refused += isinstance(real, Refused)
            if isinstance(there, Known) and isinstance(real, Known):
                assert sr.substitute_shape(there.value, sizes) == real.value, (source, target, facts, sizes)
    assert known > 100 and refused > 100


def test_adapters_of_17_symbolic_axes() -> None:
    target = ("a0*a1", *_WIDE[2:])
    found = sr.synthesize_adapter(_WIDE, target)
    assert str(found[0]) == f"reshape({dims.fmt_shape(dims.as_shape(target))})"
    assert found[0].zero_copy and not found.truncated
    x = np.arange(2 * 3 * 4).reshape((2, 3, 4) + (1,) * 14)
    y = _execute(found[0], x, dict(zip(_WIDE, x.shape, strict=True)))
    assert y.shape == (6, 4) + (1,) * 14 and np.shares_memory(x, y) and np.array_equal(x.ravel(), y.ravel())


# --- item 5 ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("facts", [Facts().equal("b", 0), Facts().at_most("b", 0)])
@pytest.mark.parametrize(("source", "target"), [
    (("b-1", 6), (2, 3, "b-1")),
    (("b-1", 6), (6, "b-1", 1)),
    ((2, 3, "b-2"), (6, "b-2")),
    ((6,), ("b-1", 6)),
])
def test_a_size_the_facts_make_negative_has_no_adapter(source: Any, target: Any, facts: Facts) -> None:
    found = sr.synthesize_adapter(source, target, facts=facts)
    assert found == () and not found.truncated


def test_a_size_that_may_be_negative_keeps_its_adapters() -> None:
    assert sr.synthesize_adapter(("b-1", 6), (6, "b-1"), facts=Facts().at_most("b", 1))
    assert sr.synthesize_adapter(("b-1", 6), (2, 3, "b-1"), facts=Facts().at_least("b", 1))


# --- item 6 ---------------------------------------------------------------------------------------------------


def test_a_whole_list_is_not_truncated() -> None:
    whole = sr.synthesize_adapter(("n", "n-1"), ("n", 1, "n-1"))
    one = sr.synthesize_adapter(("n", "n-1"), ("n", 1, "n-1"), max_candidates=1)
    assert one == whole and len(one) == 1
    assert not whole.truncated and not one.truncated


@pytest.mark.parametrize("zero_copy", [False, True])
@pytest.mark.parametrize(("source", "target", "facts"), [
    (("n", "n-1"), ("n", 1, "n-1"), None),
    (("B", "T", "H*D"), ("B", "H", "T", "D"), None),
    (("H", "T", "D"), ("T", "H*D"), Facts().at_least("H", 2).at_least("T", 2).at_least("D", 2)),
    (("n", "m"), ("m", "n"), None),
    ((2, 2, 4), (4, 2, 1, 2), None),
    ((3, 4), (6, 2), None),
    ((4, 3, 2), (6, 4), None),
])
def test_truncated_says_whether_a_longer_list_has_more(
    source: Any, target: Any, facts: Facts | None, zero_copy: bool
) -> None:
    whole = sr.synthesize_adapter(source, target, facts=facts, zero_copy=zero_copy, max_candidates=1024)
    assert not whole.truncated
    for count in range(1, len(whole) + 2):
        some = sr.synthesize_adapter(source, target, facts=facts, zero_copy=zero_copy, max_candidates=count)
        assert some == whole[:count] and some.truncated == (count < len(whole)), count


# --- item 7 ---------------------------------------------------------------------------------------------------


def test_the_order_and_the_filter_once_the_budget_is_spent() -> None:
    facts = Facts().at_least("a", 1).at_least("b", 1).equal("c", "2*b")
    source, target = ("a", "c", "4*c", "b*b"), ("2*a*b*b*c", "2*c")
    found = sr.synthesize_adapter(source, target, facts=facts)
    views = [{True: 0, None: 1, False: 2}[adapter.zero_copy] for adapter in found]
    assert {1, 2} <= set(views)
    assert views == sorted(views)
    kept = tuple(adapter for adapter in found if adapter.zero_copy is not False)
    assert sr.synthesize_adapter(source, target, facts=facts, zero_copy=True) == kept
    for adapter in found:
        assert (adapter.zero_copy is False) == (adapter.guard == FALSE and adapter.complete)
    for a, b in ((1, 1), (2, 1), (1, 2), (3, 2)):
        sizes = {"a": a, "b": b, "c": 2 * b}
        x = _array(layout.c_order(source), sizes)
        for adapter in found:
            assert adapter.zero_copy in (None, np.shares_memory(x, _execute(adapter, x, sizes))), (str(adapter), sizes)


def test_a_name_of_0_or_1_keeps_the_order() -> None:
    """With `n <= 1`, `n*n` is `n`, so the last passes of the search find a pipeline that keeps the axes."""
    facts = Facts().at_least("k", 2).at_most("n", 1)
    source, target = ("n", "n*n", "n", "k"), (1, "n*n", "n", "n", "k")
    found = sr.synthesize_adapter(source, target, facts=facts)
    keys = [(adapter.mixes_axes, len(adapter.steps)) for adapter in found]
    assert all(adapter.zero_copy for adapter in found) and keys == sorted(keys) and keys[0] == (False, 1)
    assert sr.synthesize_adapter(source, target, facts=facts, max_candidates=1) == found[:1]
    _check_adapters(found, layout.c_order(source), "nk", facts)


# --- item 8 ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("source", "target", "first"), [
    ((2, 2, 4), (4, 2, 1, 2), "reshape((4, 2, 1, 2))"),
    ((4, 2, 2), (2, 2, 4, 1), "reshape((2, 2, 4, 1))"),
    ((6, 6, 3, 2, 6), (3, 2, 1, 6, 6, 6), "reshape((3, 2, 1, 6, 6, 6))"),
    ((2, 2, 4), (4, 2, 2), "moveaxis(2, 0)"),  # A move of an axis comes before a `reshape`.
])
def test_the_view_of_a_shape_of_integers_that_keeps_the_axes(source: Any, target: Any, first: str) -> None:
    found = sr.synthesize_adapter(source, target)
    assert str(found[0]) == first
    whole: list[Adapter] = [adapter for adapter in found if str(adapter) == f"reshape({target})"]
    assert len(whole) == 1 and whole[0].guard == TRUE and not whole[0].mixes_axes and not found.truncated
    _check_adapters(found, layout.c_order(source), "")
    named = sr.synthesize_adapter(("B", *source), ("B", *target))
    assert f"reshape((B, {', '.join(map(str, target))}))" in map(str, named)


@pytest.mark.parametrize(("source", "target"), [
    ((3, 4), (4, 3)), ((2, 3, 4), (4, 3, 2)), ((2, 2, 4), (2, 2, 4)), ((2, 3, 4, 5, 7), (7, 5, 4, 3, 2)),
])
def test_a_reshape_that_mixes_axes_is_not_added(source: Any, target: Any) -> None:
    found = sr.synthesize_adapter(source, target)
    assert found and not found.truncated
    assert not any(step.op.value == "reshape" for adapter in found for step in adapter.steps)

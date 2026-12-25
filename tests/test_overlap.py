"""Overlap held against NumPy: two chains of views of one buffer, for every assignment.

The base is `np.arange(size).reshape(shape)`, as in the layout tests. Two
chains of view-making calls are asked of the layout rules and made on the
real array. Where both layouts are `Known` and `overlap` answers `Known`,
`np.shares_memory` must give the same answer for every assignment the
facts allow. An `Unknown` claims nothing, and its likely reading is `True`.
"""
from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Unknown
from shaperules import layout as L

from .oracle import HIDDEN, NAMES, at, concrete_shapes, seen, shapes
from .test_layout import operations, owner_of, real_step, rule_step
from .test_shape_rules import RUNS

lows = st.fixed_dictionaries({name: st.integers(0, 6) for name in NAMES})


def facts_of(low: dict[str, int]) -> sr.Facts:
    facts = sr.Facts()
    for name, bound in low.items():
        if bound:
            facts = facts.at_least(name, bound)
    return facts


def allowed(base: Sequence[Any], facts: sr.Facts | None) -> Iterator[dict[str, int]]:
    """Four sizes for each name the base mentions, from the least the facts allow."""
    found = sorted({n for d in base for n in sr.dims.names(sr.dim(d))})
    ranges = [range(0, 4) if n in HIDDEN or facts is None else range(facts.low(n), facts.low(n) + 4) for n in found]
    for values in itertools.product(*ranges):
        yield dict(zip(found, values, strict=True))


def chain(layout: L.Layout, ops: list[tuple[Any, ...]], facts: sr.Facts | None) -> L.Layout | None:
    """The layout at the end of a chain, or None where a rule along it is not `Known`."""
    for op in ops:
        answer = rule_step(layout, op, facts)
        if not isinstance(answer, Known):
            return None
        layout = answer.value
    return layout


def real_chain(owner: np.ndarray[Any, Any], base: tuple[int, ...], ops: list[tuple[Any, ...]]) -> Any:
    """The real view at the end of a chain, or None where NumPy raises or copies."""
    array: Any = owner.reshape(base)
    for op in ops:
        try:
            array = real_step(array, op)
        except Exception:  # noqa: BLE001 - not this test's concern
            return None
        if isinstance(array, np.generic):
            # Every axis indexed by an integer: NumPy gives the element
            # itself, whose value in an arange base is where it lies. A
            # view of that one element stands for it.
            where = int(array)
            array = owner[where:where + 1].reshape(())
    if array.size and owner_of(array) is not owner:
        return None
    return array


def held(
    base: Sequence[Any],
    ops_a: list[tuple[Any, ...]],
    ops_b: list[tuple[Any, ...]],
    facts: sr.Facts | None,
    limit: int = 12,
) -> sr.Outcome[bool] | None:
    """Ask `overlap` about the ends of two chains, and hold a `Known` answer to NumPy."""
    start = L.c_order(seen(base))
    a, b = chain(start, ops_a, facts), chain(start, ops_b, facts)
    if a is None or b is None:
        return None
    answer = L.overlap(a, b, facts=facts)
    if isinstance(answer, Unknown):
        assert answer.likely == Known(True), answer
        return answer
    assert isinstance(answer, Known), answer
    for sizes in allowed(base, facts):
        if facts is not None and not facts.holds(sizes):
            continue
        real_base = at(base, sizes, limit)
        if real_base is None:
            continue
        owner = np.arange(int(np.prod(real_base)), dtype=np.int64)
        ra, rb = real_chain(owner, real_base, ops_a), real_chain(owner, real_base, ops_b)
        if ra is None or rb is None:
            continue
        real = bool(np.shares_memory(ra, rb))
        assert real == answer.value, (
            f"at {sizes}, base {real_base}, {ops_a} gives {L.text(a)}, {ops_b} gives {L.text(b)}: "
            f"{answer}, numpy says {real}"
        )
    return answer


@RUNS
@given(shapes(min_rank=1, max_rank=3), st.lists(operations, max_size=3), st.lists(operations, max_size=3), lows)
def test_overlap_of_views(
    base: tuple[str, ...], ops_a: list[tuple[Any, ...]], ops_b: list[tuple[Any, ...]], low: dict[str, int]
) -> None:
    held(base, ops_a, ops_b, facts_of(low))


@RUNS
@given(concrete_shapes(min_rank=1, max_rank=3), st.lists(operations, max_size=3), st.lists(operations, max_size=3))
def test_overlap_of_known_sizes(
    base: tuple[int, ...], ops_a: list[tuple[Any, ...]], ops_b: list[tuple[Any, ...]]
) -> None:
    held(base, ops_a, ops_b, None)


# Long axes: every slice of a few elements has a layout, so the proofs
# about formulas are what is tested.
long_sizes = st.lists(st.sampled_from(["n", "m", "k", "n+2", "2*m", "m+1", 3, 4]), min_size=1, max_size=3)


@RUNS
@given(long_sizes.map(tuple), st.lists(operations, max_size=3), st.lists(operations, max_size=3))
def test_overlap_of_views_of_long_axes(
    base: tuple[Any, ...], ops_a: list[tuple[Any, ...]], ops_b: list[tuple[Any, ...]]
) -> None:
    held(base, ops_a, ops_b, facts_of(dict.fromkeys(NAMES, 6)), limit=20)


# Two picks from one array: rows, columns, every other element, the ends.
# These are the pairs a client fusing a write asks about, and many are apart.
near = st.one_of(st.none(), st.integers(-4, 4))
picks = st.one_of(
    st.integers(-3, 3),
    st.builds(slice, near, near, st.sampled_from([None, 1, 2, 3, -1, -2])),
)


@RUNS
@given(long_sizes.map(tuple), st.lists(picks, min_size=1, max_size=3), st.lists(picks, min_size=1, max_size=3))
def test_overlap_of_two_picks(base: tuple[Any, ...], key_a: list[Any], key_b: list[Any]) -> None:
    held(base, [("index", tuple(key_a))], [("index", tuple(key_b))], facts_of(dict.fromkeys(NAMES, 6)), limit=20)


# The table of the issue and of the guide.

AT_LEAST_3 = sr.Facts().at_least("n", 3)


def view(layout: L.Layout, key: Any, facts: sr.Facts | None = AT_LEAST_3) -> L.Layout:
    return L.index(layout, key, facts=facts).unwrap()


def test_the_rows_of_the_table() -> None:
    u = L.c_order(("n",))
    evens, odds = view(u, slice(None, None, 2)), view(u, slice(1, None, 2))
    assert L.overlap(evens, odds, facts=AT_LEAST_3) == Known(False)
    assert L.overlap(view(u, slice(None, 3)), view(u, slice(3, None)), facts=AT_LEAST_3) == Known(False)
    a = L.c_order(("n+2", "m"))
    assert L.overlap(view(a, 0, None), view(a, 1, None)) == Known(False)
    inner, left = view(u, slice(1, -1)), view(u, slice(None, -2))
    assert L.overlap(inner, left, facts=AT_LEAST_3) == Unknown(
        "the layouts are not proven apart; the element at offset 1 is in both if n-2 is at least 2", Known(True)
    )
    assert L.overlap(inner, left, facts=sr.Facts().at_least("n", 4)) == Known(True)
    assert L.overlap(u, u) == Unknown(
        "the layouts are not proven apart; the element at offset 0 is in both if n is at least 1", Known(True)
    )
    assert L.overlap(u, u, facts=sr.Facts().at_least("n", 1)) == Known(True)


def test_the_rows_against_numpy() -> None:
    for n in range(3, 10):
        u = np.arange(n)
        assert not np.shares_memory(u[::2], u[1::2])
        assert not np.shares_memory(u[:3], u[3:])
        assert np.shares_memory(u[1:-1], u[:-2]) == (n >= 4)
        a = np.arange((n + 2) * 3).reshape(n + 2, 3)
        assert not np.shares_memory(a[0], a[1])


def test_more_than_one_axis() -> None:
    b = L.c_order(("n", "m"))
    f = sr.Facts().at_least("n", 4).at_least("m", 4)
    # Two columns: the stride m divides both, and the offsets are 1 apart.
    assert L.overlap(view(b, (slice(None), 0), f), view(b, (slice(None), 1), f), facts=f) == Known(False)
    # A neighbour on the diagonal: one step along each axis.
    inner = view(b, (slice(1, -1), slice(1, -1)), f)
    assert L.overlap(inner, view(b, (slice(2, None), slice(2, None)), f), facts=f) == Known(True)
    assert L.overlap(L.transpose(b).unwrap(), b, facts=f) == Known(True)
    # A reversed view starts at the other end.
    assert L.overlap(view(b, slice(None, None, -1), f), b, facts=f) == Known(True)
    # Every other row: proven apart by the SMT fallback.
    assert L.overlap(view(b, slice(None, None, 2), f), view(b, slice(1, None, 2), f), facts=f) == Known(False)


def test_an_empty_view_shares_nothing() -> None:
    u = L.c_order(("n",))
    assert L.overlap(view(u, slice(2, 2)), u) == Known(False)
    assert L.overlap(L.c_order((0, "n")), L.c_order(("n",))) == Known(False)


def test_single_elements() -> None:
    u = L.c_order((5,))
    assert L.overlap(view(u, 2, None), view(u, 2, None)) == Known(True)
    assert L.overlap(view(u, 2, None), view(u, 3, None)) == Known(False)
    assert L.overlap(view(u, -1, None), view(u, slice(None, None, -1), None)) == Known(True)

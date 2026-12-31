"""Where `layout.index` places the first element of a slice: it matters only where the slice selects one."""
from __future__ import annotations

import itertools
import os
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Facts, Known, Unknown, forms
from shaperules import layout as L
from shaperules.chains import Chain, Ref, Step
from shaperules.dims import AnyDim

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "100")), deadline=None)

_SIZES = ("n", "m", "n+1", "2*n", "n//2", 1, 3)
_BOUNDS = (None, 0, 1, -1, -2, 4, "k", "m", "n", "-k", "-n", "n-1", "m-1", "n-k", "1-n", "-2*n", "n//2", "2*m-1")
_STEPS = (None, 1, 2, -1, -2, -3)
_FACTS = (None, Facts(), Facts().at_most("k", "n"), Facts().equal("k", 2), Facts().at_least("n", 1))
_POINTS = [dict(zip("kmn", values, strict=True)) for values in itertools.product(range(4), repeat=3)]

_bounds = st.sampled_from(_BOUNDS)
_item = st.tuples(_bounds, _bounds, st.sampled_from(_STEPS))


def _read(value: int | str | None) -> Any:
    return sr.dim(value) if isinstance(value, str) else value


def _at(value: Any, sizes: dict[str, int]) -> int:
    assert not isinstance(value, AnyDim)
    return value if isinstance(value, int) else forms.evaluate(value, sizes)


@pytest.mark.parametrize("facts", [None, Facts()])
@pytest.mark.parametrize(
    ("item", "length", "stride", "start"),
    [
        # `n - 1` is negative at `n == 0` alone, where nothing is selected.
        (slice("n-1", None, -1), "n", -1, "n-1"),
        # Past the end or not, the slice selects nothing, and is placed at 0.
        (slice("m", "n", -1), 0, -1, 0),
        (slice("n//2", -1, -1), 0, -1, 0),
    ],
)
def test_a_start_is_proven_where_the_slice_selects_an_element(
    item: slice, length: int | str, stride: int, start: int | str, facts: Facts | None
) -> None:
    key = slice(_read(item.start), _read(item.stop), item.step)
    assert L.index(L.c_order(("n",)), key, facts=facts) == Known(L.Layout((length,), (stride,), start))


def test_a_start_that_depends_on_the_sizes_stays_open() -> None:
    # `x[1::-3]` has one element for `n` of 1 or 2, at 0 or at 1.
    answer = L.index(L.c_order(("n",)), slice(1, None, -3), facts=Facts().at_least("n", 1))
    assert sr.index(("n",), slice(1, None, -3), facts=Facts().at_least("n", 1)) == Known((1,))
    assert isinstance(answer, Unknown)


def test_a_reversed_axis_is_followed_through_a_chain() -> None:
    steps = [Step("index", Ref("x"), slice(sr.dim("n-1"), None, -1)), Step("reshape", Ref(0), (1, -1))]
    assert sr.requires(Chain({"x": ("n",)}, steps), no_copy=True).guard == sr.cases.TRUE
    # A length proven with a negative integer as the start, on an axis whose size is a formula.
    item = slice(-2, sr.dim("n-1"), 2)
    chain = Chain({"x": ("n//2",)}, [Step("index", Ref("x"), item), Step("reshape", Ref(0), (-1,))])
    assert sr.requires(chain, no_copy=True).complete


@given(
    st.lists(st.tuples(st.sampled_from(_SIZES), _item), min_size=1, max_size=2),
    st.sampled_from(_FACTS),
)
@RUNS
def test_the_place_of_a_slice_is_numpy_s(
    axes: list[tuple[int | str, tuple[int | str | None, int | str | None, int | None]]], facts: Facts | None
) -> None:
    shape = tuple(_read(size) for size, _ in axes)
    key = tuple(slice(_read(start), _read(stop), step) for _, (start, stop, step) in axes)
    answer = L.index(L.c_order(shape), key, facts=facts)
    if not isinstance(answer, Known):
        return
    layout = answer.value
    for sizes in _POINTS:
        if facts is not None and not facts.holds(sizes):
            continue
        x = np.zeros([_at(size, sizes) for size in shape], dtype=np.int8)
        view = x[tuple(
            slice(*(None if end is None else _at(end, sizes) for end in (item.start, item.stop)), item.step)
            for item in key
        )]
        assert view.shape == tuple(_at(size, sizes) for size in layout.shape), sizes
        if not view.size:
            continue
        assert view.ctypes.data - x.ctypes.data == _at(layout.offset, sizes), sizes
        for length, stride, expected in zip(view.shape, layout.strides, view.strides, strict=True):
            assert length == 1 or _at(stride, sizes) == expected, sizes

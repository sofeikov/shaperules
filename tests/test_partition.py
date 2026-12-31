"""`partition` and `argpartition` prove without facts what they prove with an empty `Facts()`."""
from __future__ import annotations

import itertools
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Facts, Known, Outcome, Refused, Unknown, forms
from shaperules.dims import AnyDim, Dim, Shape

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "100")), deadline=None)

_SIZES = ("n", "m", "2*n", "3*n", "n*m", "n+1", "m+n", "n//2", "0", "1", "2", "3")
_POINTS = [{"m": m, "n": n} for m, n in itertools.product(range(4), repeat=2)]


def _at(size: Any, sizes: dict[str, int]) -> int:
    assert not isinstance(size, AnyDim)
    return size if isinstance(size, int) else forms.evaluate(size, sizes)


@pytest.mark.parametrize("facts", [None, Facts()])
@pytest.mark.parametrize("rule", [sr.partition, sr.argpartition])
def test_an_index_that_fits_or_an_empty_array_is_proven(
    rule: Callable[..., Outcome[Shape]], facts: Facts | None
) -> None:
    # 2*n*m elements: none, or at least 2.
    assert rule((2, "n*m"), 1, None, facts=facts) == Known((sr.dim("2*n*m"),))
    # The axis has an element wherever the array has one.
    assert rule(("n*m", "n+1"), 0, 0, facts=facts) == Known(sr.shape("n*m", "n+1"))
    # `n` may be 1.
    assert isinstance(rule((2, "n"), 1, facts=facts), Unknown)


@pytest.mark.parametrize("facts", [None, Facts()])
def test_an_index_that_never_fits_is_refused(facts: Facts | None) -> None:
    # `3 - 2*n` is a size only for `n` of 0 or 1, and is 3 or 1 there.
    assert isinstance(sr.partition((sr.dim("3 - 2*n"),), 5, facts=facts), Refused)
    for size in (3, 1):
        with pytest.raises(ValueError, match="kth"):
            np.partition(np.zeros(size), 5)


@given(
    st.lists(st.sampled_from(_SIZES), min_size=1, max_size=3),
    st.lists(st.integers(-4, 3), min_size=1, max_size=2),
    st.sampled_from([None, 0, -1]),
    st.sampled_from([(sr.partition, np.partition), (sr.argpartition, np.argpartition)]),
)
@RUNS
def test_no_facts_answer_as_an_empty_facts_and_as_numpy(
    written: list[str], kth: list[int], axis: int | None, rules: tuple[Callable[..., Any], Callable[..., Any]]
) -> None:
    rule, numpy = rules
    shape: tuple[Dim, ...] = tuple(sr.dim(size) for size in written)
    answer, empty = rule(shape, kth, axis), rule(shape, kth, axis, facts=Facts())
    assert type(answer) is type(empty)
    if isinstance(answer, Unknown):
        return
    assert answer == empty
    for sizes in _POINTS:
        array = np.zeros([_at(size, sizes) for size in shape])
        if isinstance(answer, Refused):
            with pytest.raises(ValueError, match="kth"):
                numpy(array, kth, axis=axis)
        else:
            assert numpy(array, kth, axis=axis).shape == tuple(_at(size, sizes) for size in answer.value)

"""A slice is proven by its sizes, not by how its bounds are written or whether facts are passed (issue #516)."""
from __future__ import annotations

import itertools
import os

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Facts, Known, Unknown, forms
from shaperules.dims import AnyDim, Dim

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "100")), deadline=None)

_NAMES = ("k", "m", "n")
_SIZES = ("n", "2*n", "n+1", "k*n", "k*n+1", "n*m", "n//2", "m+n", 4, 7)
_BOUNDS = (
    None, 0, 1, 2, -1, -2, "m", "k", "n", "n-1", "n+1", "-n", "-m", "-k", "1-n", "m-1", "n-m", "m-n", "n//2", "2*n",
    "k*n", "-k*n", "k*n-1", "n-k", "2*n-1", "n-2", "n//2-1",
)
_STEPS = (None, 1, 2, 3, -1, -2, -3)
_GIVEN = (
    Facts(),
    Facts().at_least("n", 1),
    Facts().at_most("m", "n"),
    Facts().equal("n", "2*m"),
    Facts().multiple_of("n", 2),
    Facts().equal("m", "n"),
)

_sizes = st.sampled_from(_SIZES)
_bounds = st.sampled_from(_BOUNDS)
_steps = st.sampled_from(_STEPS)


def _dim(value: int | str) -> Dim:
    # `dim` refuses the text of a negative integer, which `-k` is once `k` is an integer.
    return int(value) if isinstance(value, int) or value.lstrip("-").isdigit() else sr.dim(value)



def _slice(start: int | str | None, stop: int | str | None, step: int | None) -> slice:
    return slice(None if start is None else _dim(start), None if stop is None else _dim(stop), step)


def _with_k(value: int | str | None, k: int) -> int | str | None:
    """The same formula with the integer written for `k`."""
    return value.replace("k", str(k)) if isinstance(value, str) else value


def _at(value: Dim, sizes: dict[str, int]) -> int:
    assert not isinstance(value, AnyDim)
    return value if isinstance(value, int) else forms.evaluate(value, sizes)


@pytest.mark.parametrize("facts", [None, Facts()])
@pytest.mark.parametrize(
    ("size", "item", "length"),
    [
        ("n", _slice("n-1", None, -1), "n"),
        ("n", _slice("m", "n", -1), 0),
        ("n", _slice(1, "n", 2), "n//2"),
        ("n", _slice("n//2", -1, -1), 0),
        # An axis of `n - 1` exists only where that is not negative.
        ("n-1", _slice("n-2", None, -1), "n-1"),
    ],
)
def test_a_slice_is_proven_without_facts_as_with_none_stated(
    size: str, item: slice, length: int | str, facts: Facts | None
) -> None:
    assert sr.slice_length(size, item, facts=facts) == Known(_dim(length))
    assert sr.index((size,), item, facts=facts) == Known((_dim(length),))


def test_a_name_fixed_to_an_integer_keeps_the_proof_in_a_product() -> None:
    assert sr.index(("k*n",), _slice("k*n-1", None, -1), facts=Facts().equal("k", 2)) == Known((sr.dim("k*n"),))
    assert sr.slice_length(4, _slice("-k*n", None, None), facts=Facts().equal("k", 4)) == Known(4)
    assert sr.slice_length(4, _slice("-4*n", None, None)) == Known(4)


def test_a_length_that_is_an_integer_is_written_as_one() -> None:
    # At both sizes of `m` the length `-m+(2*m+2)//3` of another case is 0 too: the integer is the answer.
    facts = Facts().at_most("m", 1)
    assert sr.index(("n",), _slice("-n", "m-1", -3), facts=facts) == Known((0,))


def test_a_slice_whose_length_depends_on_the_sizes_stays_open() -> None:
    for item in (_slice(None, "k", None), _slice("m", "k", None), _slice("-k", None, None), _slice("n-2", None, -1)):
        for facts in (None, Facts()):
            assert isinstance(sr.slice_length("n", item, facts=facts), Unknown), (item, facts)


@given(_sizes, _bounds, _bounds, _steps)
@RUNS
def test_no_facts_answer_as_an_empty_facts(
    size: int | str, start: int | str | None, stop: int | str | None, step: int | None
) -> None:
    """The two agree, `index` agrees with `slice_length`, and a length proven is Python's at every small size."""
    item = _slice(start, stop, step)
    answer = sr.slice_length(size, item)
    empty = sr.slice_length(size, item, facts=Facts())
    shape = sr.index((_dim(size),), item)
    assert isinstance(answer, Known) == isinstance(empty, Known) == isinstance(shape, Known)
    if not isinstance(answer, Known):
        return
    assert answer == empty
    assert shape == Known((answer.value,)) == sr.index((_dim(size),), item, facts=Facts())
    for values in itertools.product(range(5), repeat=len(_NAMES)):
        sizes = dict(zip(_NAMES, values, strict=True))
        ends = [None if end is None else _at(end, sizes) for end in (item.start, item.stop)]
        expected = len(range(*slice(*ends, step).indices(_at(_dim(size), sizes))))
        assert _at(answer.value, sizes) == expected, sizes


@given(_sizes, _bounds, _bounds, _steps, st.sampled_from(_GIVEN), st.integers(1, 4))
@RUNS
def test_a_name_fixed_to_an_integer_proves_what_the_integer_does(
    size: int | str, start: int | str | None, stop: int | str | None, step: int | None, facts: Facts, k: int
) -> None:
    assume(any(isinstance(value, str) and "k" in value for value in (size, start, stop)))
    pinned = facts.equal("k", k)
    named = sr.slice_length(size, _slice(start, stop, step), facts=pinned)
    size_k = _with_k(size, k)
    assert size_k is not None
    written = sr.slice_length(size_k, _slice(_with_k(start, k), _with_k(stop, k), step), facts=facts)
    if isinstance(written, Known):
        assert isinstance(named, Known)
        assert sr.dims.equal(named.value, written.value, pinned)


@given(
    _sizes, _bounds, _bounds, _steps, st.sampled_from(_GIVEN),
    st.sampled_from([("at_least", "n", 2), ("at_least", "q", 2), ("at_most", "k", 5), ("at_most", "k", "n"),
                     ("at_most", "m", "n"), ("equal", "k", 3)]),
)
@RUNS
def test_one_more_fact_loses_no_proof(
    size: int | str, start: int | str | None, stop: int | str | None, step: int | None, facts: Facts,
    fact: tuple[str, str, int | str],
) -> None:
    how, name, bound = fact
    more: Facts = getattr(facts, how)(name, bound)
    # Two integer bounds are read by stretches of sizes, a method of its own that `_one_length` is not asked after.
    assume(not all(end is None or isinstance(more.simplify(_dim(end)), int) for end in (start, stop)))
    item = _slice(start, stop, step)
    if isinstance(sr.slice_length(size, item, facts=facts), Known):
        assert isinstance(sr.slice_length(size, item, facts=more), Known)

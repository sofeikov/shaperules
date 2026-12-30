"""Regression tests for issue #510: slices and `index` at long axes, large divisors and high degrees."""
from __future__ import annotations

import copy
import dataclasses
import itertools
import random
import time

import pytest

import shaperules as sr
from shaperules import Facts, IntArray, Known, Mask, Refused, Unknown
from shaperules._slices import _int_root, _undivided, slice_count
from shaperules.chains import Chain, Ref, Step, _minted

BOUND = 2**31
ids = IntArray((2,))
one = IntArray(())


def test_a_slice_of_a_product_of_capped_names_is_answered() -> None:
    """Item 1: the root of a size past a float's precision, or past its range, is found at once."""
    for cap in (10**400, 10**100, 10**15):  # The first raises without the fix, where the last never returns.
        facts = Facts()
        for name in "abcde":
            facts = facts.at_most(name, cap)
        answer = sr.slice_length("a*b*c*d*e", slice(sr.sym("k"), sr.dim("a*b*c")), facts=facts)
        assert isinstance(answer, Unknown), cap


def test_int_root_is_the_floor_of_the_root() -> None:
    """Item 1: `root**d <= n < (root + 1)**d`, which one integer meets."""
    draw = random.Random(510)
    near = [2**e + by for e in (31, 53, 63, 64, 1023, 1024, 1025, 4000) for by in (-1, 0, 1)]
    powers = [r**d + by for r in (3, 10**15, 2**63 + 1, 2**1024 + 7) for d in (2, 3, 4) for by in (-1, 0, 1)]
    drawn = [draw.getrandbits(draw.randint(1, 3000)) for _ in range(300)]
    for n, d in itertools.product([*range(700), *near, *powers, *drawn], (1, 2, 3, 4, 7)):
        root = _int_root(n, d)
        assert root**d <= n < (root + 1) ** d, (n, d)


def test_slice_count_is_the_length_of_the_range() -> None:
    """Item 4: `slice_count` counts as `len(range(...))` does, also past `sys.maxsize`, where that raises."""
    ends = (None, *range(-7, 8))
    for size, start, stop, step in itertools.product(range(6), ends, ends, (None, -3, -2, -1, 1, 2, 3)):
        item = slice(start, stop, step)
        assert slice_count(size, item) == len(range(*item.indices(size))), (size, item)
    far = (None, 0, 5, -5, 2**63, -(2**63), 2**1024)
    for size, start, stop, step in itertools.product(
        (2**63 - 1, 2**63, 2**64 + 3, 2**1024 + 1), far, far, (None, -(2**63), -3, -1, 1, 2, 2**62)
    ):
        item = slice(start, stop, step)
        taken = range(*item.indices(size))
        assert slice_count(size, item) == ((taken[-1] - taken[0]) // taken.step + 1 if taken else 0), (size, item)


def test_a_stepped_slice_of_an_axis_past_the_largest_range_is_known() -> None:
    """Item 4."""
    long = 2**64
    facts = Facts().equal("n", long)
    assert sr.index(("n",), slice(None, None, -1), facts=facts) == Known((long,))
    assert sr.index(("n",), slice(None, None, 3), facts=facts) == Known(((long + 2) // 3,))
    assert sr.slice_length("n", slice(5, None, 2), facts=facts) == Known((long - 4) // 2)


def test_the_search_for_an_undivided_value_ends_where_the_whole_one_does() -> None:
    """Item 5: the shorter search gives the value that one step for each unit of the largest divisor gives."""

    def whole(value: int, stride: int, divs: tuple[int, ...], excluded: frozenset[int], low: int) -> int:
        for shifted in range(value, value + stride * max(divs), stride):
            if shifted >= low and all(shifted % d for d in divs) and shifted not in excluded:
                return shifted
        return value

    draw = random.Random(510)
    sets = [divs for k in (1, 2) for divs in itertools.combinations(range(3, 13), k)]
    sets += [tuple(draw.sample(range(3, 31), draw.randint(3, 5))) for _ in range(60)]
    for divs, stride in itertools.product(sets, (1, 2, 3, 4, 5, 6, 8, 12, 30)):
        for value in (0, 1, draw.randrange(400), 60 * draw.randrange(9)):
            for way in (stride, -stride):
                for excluded in (frozenset(), frozenset(value + way * draw.randrange(6) for _ in range(3))):
                    low = 0 if way > 0 else draw.choice((0, max(0, value - 3 * stride)))
                    call = (value, way, divs, excluded, low)
                    assert _undivided(*call) == whole(*call), call


def test_a_bound_of_two_floored_divisions_takes_no_longer_with_the_divisor() -> None:
    """Item 5: a hundredth of a second, where a step for each unit of the divisor took five."""
    unit = 2**23
    bound = sr.dim(f"n//{2 * unit}+n//{10 * unit}-k")
    before = time.process_time()
    answer = sr.slice_length("n", slice(bound, None), facts=Facts().multiple_of("n", unit))
    assert time.process_time() - before < 2
    assert isinstance(answer, Unknown) and answer.likely is not None


def test_index_by_several_arrays_of_one_shape_is_proven_at_any_degree() -> None:
    """Item 6: five arrays of four sizes are of degree 20 with each size counted once an array."""
    shape = (sr.sym("a"), sr.sym("b"), sr.sym("c"), sr.sym("d"))
    assert sr.index(("a",) * 5, (IntArray(shape),) * 5) == Known(shape)
    # The arrays may still pick an element of an empty axis.
    assert not isinstance(sr.index(("n",) * 5, (IntArray(shape),) * 5), Known)
    refused = sr.index((0,) * 5, (IntArray(shape),) * 5, facts=Facts().at_least("a", 1).at_least("b", 1)
                       .at_least("c", 1).at_least("d", 1))
    assert isinstance(refused, Refused) and refused.refusal.kind == "index-out-of-bounds"


def test_dataclasses_replace_takes_a_mask() -> None:
    """Item 7, with the mark of a length that the mask named itself, which goes with that length."""
    given = Mask(("n",), "k")
    assert dataclasses.replace(given) == given
    assert dataclasses.replace(given, length="m") == Mask(("n",), "m")
    assert dataclasses.replace(given, shape=("p", 3)) == Mask(("p", 3), "k")
    with pytest.raises(ValueError, match="selects at most 3 elements"):
        dataclasses.replace(given, shape=(3,), length=4)

    def unknown(mask: Mask) -> int:
        return len(_minted(Chain({"x": ("n",)}, [Step("index", Ref("x"), mask)])))

    named = Mask(("n",))
    assert unknown(given) == unknown(~given) == 0
    for mask in (named, ~named, ~~named):
        assert unknown(mask) == 1
        assert dataclasses.replace(mask) == mask == copy.copy(mask)
        assert unknown(dataclasses.replace(mask)) == unknown(copy.copy(mask)) == 1
        assert unknown(~dataclasses.replace(mask, shape=("n", 1))) == 1
        assert unknown(dataclasses.replace(mask, length="k")) == 0
        assert unknown(dataclasses.replace(mask, length=sr.fresh("k"))) == 0


def _overflows(shape: tuple[object, ...], key: object, facts: Facts | None = None) -> bool:
    answer = sr.library("jax").index(shape, key, facts=facts)  # type: ignore[arg-type]
    return isinstance(answer, Refused) and answer.refusal.kind == "argument-overflow"


def test_jax32_gathers_no_position_past_its_default_integer() -> None:
    """Items 2 and 3. `tools/check_profile.py` holds keys of the same kinds against JAX (`LONG_KEYS`)."""
    jax32, jax64 = sr.library("jax"), sr.library("jax", x64=True)
    n = BOUND + 5
    # Beside an array of some axes, a mask or a boolean scalar: a gather.
    for item, at in ((-1, n - 1), (-5, n - 5), (slice(None, None, -1), n - 1), (slice(-1, None, 2), n - 1)):
        past = BOUND + (n - at)  # The shortest axis on which the position is 2**31.
        for rest, axis in ((ids, 3), (Mask((3,), 2), 3)):
            assert _overflows((n, axis), (item, rest)) and _overflows((axis, n), (rest, item))
            assert _overflows((past, axis), (item, rest))
            assert isinstance(jax32.index((past - 1, axis), (item, rest)), Known)
            assert isinstance(jax64.index((n, axis), (item, rest)), Known)
        assert _overflows((n,), (True, item))
    assert jax32.index((n, 3), (0, ids)) == jax32.index((n, 3), (-6, ids)) == Known((2,))
    assert jax32.index((n, 3), (slice(None, None, 2), ids)) == Known((BOUND // 2 + 3, 2))
    assert jax32.index((n, 3), (slice(-1, None), ids)) == Known((1, 2))
    # A mask of an axis that long.
    assert _overflows((BOUND,), Mask((BOUND,), 3)) and _overflows((BOUND,), Mask((0,)))
    assert jax32.index((BOUND - 1,), Mask((BOUND - 1,), 3)) == Known((3,))

    # An array of no axes alone, or beside slices of step 1 and -1: a `dynamic_slice`, for an axis of any size.
    assert jax32.index((BOUND, 4), one) == Known((4,))
    assert jax32.index((n, n), (one, -1)) == jax32.index((n, n), (one, one)) == Known(())
    assert jax32.index((3, n), (one, slice(None, None, -1))) == Known((n,))
    # With another step, or beside an array of some axes, it is gathered.
    assert _overflows((BOUND, 4), (one, slice(None, None, 2))) and _overflows((BOUND, 4), (one, ids))
    assert _overflows((3, n), (one, slice(None, None, -2)))
    # So is an integer out of range beside another step, with no array in the key.
    assert _overflows((3, n), (7, slice(None, None, -2)))
    assert isinstance(jax32.index((3, n), (2, slice(None, None, -2))), Known)
    assert jax32.index((3, n), (7, slice(None, None, -1))) == Known((n,))
    # JAX reads a key with a boolean scalar and `None` with the wrong axes: it gives this one a shape.
    assert isinstance(jax32.index((3, n), (None, None, True, slice(None), -1)), Unknown)
    assert isinstance(jax32.index((3, n), (None, None, True, slice(None), ids)), Unknown)
    # NumPy converts nothing.
    assert sr.index((n, 3), (-1, ids)) == Known((2,))


def test_jax32_long_axes_known_by_facts() -> None:
    """Items 2 and 3 with names: refused where proven, `Unknown` where the position may or may not fit."""
    jax32 = sr.library("jax")
    long, longer = Facts().at_least("n", BOUND), Facts().at_least("n", BOUND + 1)
    for item in (-1, slice(None, None, -1)):
        assert _overflows(("n", 3), (item, ids), longer)
        assert isinstance(jax32.index(("n", 3), (item, ids), facts=long), Unknown)
        exact = jax32.index(("n", 3), (item, ids), facts=Facts().equal("n", BOUND))
        assert isinstance(exact, Known)
        # A name with no facts is read as one that fits, as under an index array.
        assert not _overflows(("n", 3), (item, ids))
    assert jax32.index(("n", "m"), one, facts=long) == Known((sr.sym("m"),))
    # Whether 7 is in range decides the path, and `k` where the slice starts.
    stepped = slice(None, None, -2)
    assert isinstance(jax32.index(("m", BOUND + 5), (7, stepped), facts=Facts().at_least("m", 1)), Unknown)
    assert _overflows(("m", BOUND + 5), (7, stepped), Facts().at_most("m", 7))
    assert isinstance(jax32.index(("m", BOUND + 5), (7, stepped), facts=Facts().at_least("m", 8)), Known)
    assert isinstance(jax32.index((BOUND + 5, 3), (slice(sr.sym("k"), None, 2), ids)), Unknown)
    # With a run of axes in the shape, the axis is named from the back after it.
    run = jax32.index("*B, n, 3", (..., -1, ids), facts=longer)
    assert isinstance(run, Refused) and run.refusal.kind == "argument-overflow" and run.refusal.axis == -2

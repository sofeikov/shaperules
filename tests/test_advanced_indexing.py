"""Indexing by arrays of integers and boolean masks, held against NumPy for every assignment."""
from __future__ import annotations

from typing import Any

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Refused, Unknown

from .oracle import assignments, at, call, concrete_shapes, empty, matches, refused_as, seen, shapes, xp
from .test_shape_rules import RUNS, items

# The number of elements every mask of a key selects, a name of its own.
LENGTH = "j"


@st.composite
def advanced_keys(draw: st.DrawFn, concrete: bool = False) -> list[tuple[Any, ...]]:
    """A key as a list of specs: a basic item, an array of positions, a mask, or a list."""
    some_shape = concrete_shapes(max_rank=2) if concrete else shapes(max_rank=2)
    spec: list[tuple[Any, ...]] = []
    for _ in range(draw(st.integers(1, 4))):
        kind = draw(st.sampled_from(["basic", "array", "mask", "bool", "list"]))
        if kind == "basic":
            spec.append(("basic", draw(items)))
        elif kind == "array":
            spec.append(("array", draw(some_shape)))
        elif kind == "mask":
            spec.append(("mask", draw(some_shape), draw(st.booleans())))
        elif kind == "bool":
            spec.append(("basic", draw(st.booleans())))
        else:
            spec.append(("list", draw(st.integers(0, 3))))
    return spec


def rule_key(spec: list[tuple[Any, ...]], length: object) -> tuple[Any, ...]:
    key: list[Any] = []
    for entry in spec:
        if entry[0] == "basic":
            key.append(entry[1])
        elif entry[0] == "array":
            key.append(sr.IntArray(seen(entry[1])))
        elif entry[0] == "mask":
            mask = sr.Mask(seen(entry[1]), length)
            key.append(~mask if entry[2] else mask)
        else:
            key.append([0] * entry[1])
    return tuple(key)


def real_key(spec: list[tuple[Any, ...]], sizes: dict[str, int]) -> tuple[Any, ...] | None:
    key: list[Any] = []
    for entry in spec:
        if entry[0] == "basic":
            key.append(entry[1])
        elif entry[0] == "array":
            shape = at(entry[1], sizes)
            if shape is None:
                return None
            key.append(np.zeros(shape, np.intp))
        elif entry[0] == "mask":
            shape = at(entry[1], sizes)
            if shape is None or sizes[LENGTH] > int(np.prod(shape)):
                return None
            mask = np.arange(int(np.prod(shape))).reshape(shape) < sizes[LENGTH]
            key.append(~mask if entry[2] else mask)
        else:
            key.append([0] * entry[1])
    return tuple(key)


def check_advanced(shape: tuple[Any, ...], spec: list[tuple[Any, ...]], length: object) -> None:
    answer = sr.index(seen(shape), rule_key(spec, length))
    inputs = [shape, (length,)] + [entry[1] for entry in spec if entry[0] in ("array", "mask")]
    for sizes in assignments(*inputs):
        sizes.setdefault(LENGTH, length if isinstance(length, int) else 0)
        real_shape = at(shape, sizes)
        key = real_key(spec, sizes)
        if real_shape is None or key is None:
            continue
        real = call(lambda real_shape=real_shape, key=key: xp.index(empty(real_shape), key))  # type: ignore[misc]
        where = f"at {sizes}, shape {real_shape}, key {key}: numpy gave {real!r}, rule said {answer}"
        if isinstance(answer, Known):
            assert not isinstance(real, BaseException), where
            assert matches(answer.value, sizes, real), where
        elif isinstance(answer, Refused):
            assert refused_as(real, answer.refusal.raises), where


@RUNS
@given(shapes(max_rank=4), advanced_keys())
def test_index_by_arrays_and_masks(shape: tuple[str, ...], spec: list[tuple[Any, ...]]) -> None:
    check_advanced(shape, spec, LENGTH)


@RUNS
@given(concrete_shapes(max_rank=4), advanced_keys(concrete=True), st.integers(0, 4))
def test_index_by_arrays_and_masks_of_known_sizes(
    shape: tuple[int, ...], spec: list[tuple[Any, ...]], length: int
) -> None:
    for entry in spec:
        if entry[0] == "mask" and length > int(np.prod(entry[1])):
            return
    answer = sr.index(shape, rule_key(spec, length))
    if isinstance(answer, Unknown) and "from NumPy 2.3" in answer.reason:
        # Positions on an empty axis, in a result with no elements: NumPy
        # 2.3 raises IndexError, older versions let them pass with a
        # DeprecationWarning. No answer holds for both; the likely reading
        # is the newer one.
        assert isinstance(answer.likely, Refused), answer
        key = real_key(spec, {LENGTH: length})
        if np.lib.NumpyVersion(np.__version__) >= "2.3.0" and key is not None:
            real = call(lambda: xp.index(empty(shape), key))
            assert isinstance(real, IndexError), (shape, key, real)
        return
    assert not isinstance(answer, Unknown), answer
    check_advanced(shape, spec, length)


def test_one_mask_one_length() -> None:
    n = sr.sym("n")
    mask = sr.Mask((n,))
    x, y = sr.index((n, 3), mask).unwrap(), sr.index((n,), mask).unwrap()
    assert x[0] == y[0] == mask.length
    assert sr.concatenate([sr.index((n,), mask).unwrap(), sr.index((n,), ~mask).unwrap()]) == Known((n,))
    assert sr.index((n,), sr.Mask((n,))).unwrap() != y


def test_where_the_advanced_axes_go() -> None:
    i = sr.IntArray((5,))
    assert sr.index((2, 3, 4), (0, slice(None), [0, 1])) == Known((2, 3))
    assert sr.index((2, 3, 4), (slice(None), i, i)) == Known((2, 5))
    assert sr.index((2, 3, 4), (i, ..., i)) == Known((5, 3))
    assert sr.index((2, 3, 4), (slice(None), i, ..., i)) == Known((5, 2))
    assert sr.index((2, 3, 4), (True,)) == Known((1, 2, 3, 4))
    assert sr.index((2, 3), [True, False]) == Known((1, 3))
    assert sr.index((2, 3), sr.Mask((3,))).refusal.kind == "index-mask-shape"  # type: ignore[union-attr]
    assert sr.index((2, 3), ([0, 1], [0, 1, 2])).refusal.kind == "index-broadcast"  # type: ignore[union-attr]
    assert sr.index((0, 3), sr.IntArray((2,))).refusal.kind == "index-out-of-bounds"  # type: ignore[union-attr]
    assert sr.index((0, 3), sr.IntArray((0,))) == Known((0, 3))


def test_nonzero_flatnonzero_argwhere() -> None:
    mask = sr.Mask(("n", 3))
    k = mask.length
    assert sr.nonzero(mask) == Known((k,))
    assert sr.flatnonzero(mask) == Known((k,))
    assert sr.argwhere(mask) == Known((k, 2))
    assert sr.nonzero(sr.Mask((), 1)).refusal.kind == "nonzero-scalar"  # type: ignore[union-attr]
    real = np.ones((2, 3), bool)
    real[0, 0] = False
    assert len(np.nonzero(real)) == 2 and np.nonzero(real)[0].shape == (5,)
    assert np.argwhere(real).shape == (5, 2) and np.flatnonzero(real).shape == (5,)
    assert sr.argwhere(sr.Mask((2, 3), 5)) == Known((5, 2))

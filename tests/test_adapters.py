"""Tests for `shaperules.adapters`: layout morphism algebra and NumPy soundness."""
from __future__ import annotations

import copy
import itertools
import math
import os
import pickle
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Layout, Unknown, adapters
from shaperules.adapters import Adapter, AdapterOp, Adapters, AdapterStep
from shaperules.cases import FALSE, TRUE
from shaperules.dims import Shape

from .test_smt import _condition_limits

_INTERLEAVED = tuple("abcdefgh"), ("a*c*e*g", "b*d*f*h")
"""A shape and a target `requires` gives up on, with too many cases: a view wherever b, d, f and h are 1."""


def _concrete_arg(arg: Any, sizes: dict[str, int]) -> Any:
    """Substitute concrete integer sizes into a shape tuple argument."""
    if isinstance(arg, tuple):
        try:
            return tuple(sr.substitute_shape(arg, sizes))
        except (TypeError, ValueError):
            return tuple(_concrete_arg(x, sizes) for x in arg)
    return arg


def _execute(adapter: Adapter, array: np.ndarray[Any, Any], sizes: dict[str, int]) -> np.ndarray[Any, Any]:
    """Run an `Adapter`'s canonical view steps against NumPy."""
    out = array
    for step in adapter.steps:
        args = tuple(_concrete_arg(arg, sizes) for arg in step.args)
        out = getattr(np, step.op.value)(out, *args)
    return out


def test_split_then_permute_attention_adapter() -> None:
    found = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
    assert found
    adapter = found[0]
    assert str(adapter) == "reshape((B, T, H, D)); swapaxes(1, 2)"
    assert adapter.view == Known(True)
    assert adapter.zero_copy is True
    sizes = {"B": 2, "T": 4, "H": 3, "D": 5}
    x = np.arange(120).reshape((2, 4, 15))
    y = _execute(adapter, x, sizes)
    assert y.shape == (2, 3, 4, 5)
    assert np.shares_memory(x, y)
    assert np.array_equal(y, x.reshape(2, 4, 3, 5).swapaxes(1, 2))


def test_the_guard_of_an_adapter_is_settled_within_a_small_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #322: Z3 worked to its full limit on each guard. This one needs Z3: of H and T, one is at most 1."""
    facts = sr.Facts().equal("P", "H*T").at_most("P", 3)
    limits, (adapter,) = _condition_limits(
        monkeypatch, lambda: sr.synthesize_adapter(("H", "T", "D"), expect=("T", "H*D"), facts=facts)
    )
    assert adapter.guard == TRUE and adapter.complete
    assert limits and max(limits) <= 2_000


def test_permute_then_merge_is_guarded_never_flat_reshape() -> None:
    found = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))
    assert found
    adapter = found[0]
    assert str(adapter) == "swapaxes(1, 2); reshape((B, T, D*H))"
    assert isinstance(adapter.view, Unknown)
    assert adapter.zero_copy is None
    for sizes in (
        {"B": 2, "H": 3, "T": 4, "D": 5},
        {"B": 1, "H": 3, "T": 4, "D": 5},
        {"B": 2, "H": 1, "T": 4, "D": 5},
        {"B": 2, "H": 3, "T": 1, "D": 5},
        {"B": 2, "H": 3, "T": 4, "D": 1},
    ):
        concrete = tuple(sr.substitute_shape(("B", "H", "T", "D"), sizes))
        x = np.arange(int(np.prod(concrete))).reshape(concrete)
        y = _execute(adapter, x, sizes)
        assert y.shape == tuple(sr.substitute_shape(("B", "T", "H*D"), sizes))
        if adapter.guard.holds(sizes):
            assert np.shares_memory(x, y), (sizes, adapter)


def test_non_c_order_layout_coalescence_finds_zero_copy_order() -> None:
    layout = Layout(("B", "D", "H"), ("D*H", 1, "D"))
    found = sr.synthesize_adapter(("B", "D", "H"), expect=("B", "H*D"), layout=layout, zero_copy=True)
    assert found
    adapter = found[0]
    assert str(adapter) == "swapaxes(1, 2); reshape((B, D*H))"
    assert adapter.view == Known(True)
    base = np.arange(2 * 3 * 4).reshape((2, 3, 4))
    arr = base.swapaxes(1, 2)  # shape (2, 4, 3), strides (12, 1, 4) in elements
    y = _execute(adapter, arr, {"B": 2, "D": 4, "H": 3})
    assert y.shape == (2, 12)
    assert np.shares_memory(arr, y)


def test_block_refactoring_coalesces_constants() -> None:
    found = sr.synthesize_adapter(("B", 4, 3, "T"), expect=("B", 2, "T", 6), zero_copy=True)
    assert found
    adapter = found[0]
    assert str(adapter) == "reshape((B, 2, 6, T)); swapaxes(2, 3)"
    assert adapter.view == Known(True)
    x = np.arange(2 * 4 * 3 * 5).reshape((2, 4, 3, 5))
    y = _execute(adapter, x, {"B": 2, "T": 5})
    assert y.shape == (2, 2, 5, 6)
    assert np.shares_memory(x, y)


def test_split_permute_merge_three_phase() -> None:
    found = sr.synthesize_adapter(("B*H", "T", "D"), expect=("B", "T", "H*D"))
    assert found
    adapter = found[0]
    assert str(adapter) == "reshape((B, H, T, D)); swapaxes(1, 2); reshape((B, T, D*H))"
    x = np.arange(2 * 3 * 4 * 5).reshape((6, 4, 5))
    y = _execute(adapter, x, {"B": 2, "H": 3, "T": 4, "D": 5})
    assert y.shape == (2, 4, 15)


def test_polynomial_factorization_with_facts() -> None:
    facts = sr.Facts().at_least("n", 1)
    found = sr.synthesize_adapter(("n*n - 1",), expect=("n - 1", "n + 1"), facts=facts, zero_copy=True)
    assert found
    adapter = found[0]
    assert adapter.steps == (AdapterStep(AdapterOp.RESHAPE, ((sr.dim("n - 1"), sr.dim("n + 1")),)),)
    assert adapter.view == Known(True)
    for n in (1, 2, 4):
        x = np.arange(n * n - 1)
        y = _execute(adapter, x, {"n": n})
        assert y.shape == (n - 1, n + 1)
        if x.size > 0:
            assert np.shares_memory(x, y)


def test_coarse_integer_preserved_when_matching() -> None:
    found = sr.synthesize_adapter((6, "n"), expect=("n", 6), zero_copy=True)
    assert found
    assert str(found[0]) == "swapaxes(0, 1)"
    assert found[0].view == Known(True)


def test_copying_pipeline_reported_and_filtered() -> None:
    source = (2, 3, 4, 5)
    target = (2, 4, 15)
    found = sr.synthesize_adapter(source, expect=target)
    assert found
    assert found[0].view == Known(False)
    assert sr.synthesize_adapter(source, expect=target, zero_copy=True) == ()
    x = np.arange(120).reshape(source)
    y = _execute(found[0], x, {})
    assert y.shape == target and not np.shares_memory(x, y)


def test_zero_d_scalar_and_empty_shapes() -> None:
    to_scalar = sr.synthesize_adapter((1,), expect=(), zero_copy=True)
    assert to_scalar and to_scalar[0].view == Known(True)
    assert _execute(to_scalar[0], np.array([7]), {}).shape == ()

    from_scalar = sr.synthesize_adapter((), expect=(1,), zero_copy=True)
    assert from_scalar and from_scalar[0].view == Known(True)
    assert _execute(from_scalar[0], np.array(7), {}).shape == (1,)

    empty = sr.synthesize_adapter((0, 5), expect=(0, 6), zero_copy=True)
    assert empty and empty[0].view == Known(True)
    assert _execute(empty[0], np.zeros((0, 5)), {}).shape == (0, 6)


def test_identity_first_and_symmetry_ambiguity() -> None:
    found = sr.synthesize_adapter(("n", "n"), expect=("n", "n"))
    assert found[0].steps == ()
    assert str(found[0]) == "identity"
    assert found[0].view == Known(True)
    assert any(step.op is AdapterOp.SWAPAXES for a in found[1:] for step in a.steps)


def test_dialect_shape_proof_without_numpy_zero_copy_claim() -> None:
    jax = sr.library("jax")
    found = jax.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
    assert found
    assert str(found[0]) == "reshape((B, T, H, D)); swapaxes(1, 2)"
    assert isinstance(found[0].view, Unknown)
    assert "numpy only" in found[0].view.reason


def test_validation_errors() -> None:
    assert sr.synthesize_adapter((2, 3), expect=(4, 5)) == ()
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("*B", "n"), expect=("n",))
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("n",), expect=("m",), layout=sr.layout.c_order(("k",)))
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("n",), expect=("n",), max_candidates=0)
    with pytest.raises(TypeError):
        sr.synthesize_adapter(("n",), expect=("n",), facts="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.synthesize_adapter(("n",), expect=("n",), layout="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="-1"):
        sr.synthesize_adapter(("A", "B"), expect=("A", -1))
    with pytest.raises(ValueError):
        AdapterStep("invalid")


EXAMPLES = settings(max_examples=max(10, int(os.environ.get("SHAPERULES_EXAMPLES", "100")) // 4), deadline=None)


@st.composite
def _shape_pair(draw: st.DrawFn) -> tuple[tuple[str, ...], tuple[str, ...]]:
    src = tuple(draw(st.lists(st.sampled_from(["n", "m", "1", "2"]), min_size=1, max_size=3)))
    tgt = tuple(draw(st.lists(st.sampled_from(["n", "m", "n*m", "2*n", "1", "2"]), min_size=1, max_size=3)))
    return src, tgt


@EXAMPLES
@given(_shape_pair())
def test_property_synthesized_adapters_sound_in_numpy(pair: tuple[tuple[str, ...], tuple[str, ...]]) -> None:
    source, target = pair
    found = sr.synthesize_adapter(source, expect=target)
    tgt_shape_sym = tuple(sr.as_shape(target))
    for adapter in found:
        assert adapter.result == tgt_shape_sym
        for n in (1, 2):
            for m in (1, 2):
                sizes = {"n": n, "m": m}
                s_conc = tuple(sr.substitute_shape(sr.as_shape(source), sizes))
                t_conc = tuple(sr.substitute_shape(tgt_shape_sym, sizes))
                if int(np.prod(s_conc)) != int(np.prod(t_conc)):
                    continue
                x = np.arange(int(np.prod(s_conc))).reshape(s_conc)
                y = _execute(adapter, x, sizes)
                assert y.shape == t_conc, (source, target, adapter, sizes)
                if adapter.view == Known(True):
                    assert np.shares_memory(x, y), (source, target, adapter, sizes)
                elif adapter.view == Known(False) and int(np.prod(s_conc)) > 0:
                    assert not np.shares_memory(x, y), (source, target, adapter, sizes)
                elif isinstance(adapter.view, Unknown) and adapter.guard.holds(sizes):
                    assert np.shares_memory(x, y), (source, target, adapter, sizes)


@EXAMPLES
@given(
    st.lists(st.integers(min_value=2, max_value=4), min_size=2, max_size=3),
    st.data(),
)
def test_property_arbitrary_strided_layouts(base_shape: list[int], data: st.DataObject) -> None:
    shape_tuple = tuple(base_shape)
    lay = sr.layout.c_order(shape_tuple)
    arr = np.arange(int(np.prod(shape_tuple))).reshape(shape_tuple)
    if data.draw(st.booleans()):
        i, j = data.draw(st.sampled_from([(0, 1), (0, len(shape_tuple) - 1)]))
        lay = sr.layout.swapaxes(lay, i, j).unwrap()
        arr = np.swapaxes(arr, i, j)
    target = (shape_tuple[0], int(np.prod(shape_tuple[1:])))
    found = sr.synthesize_adapter(lay.shape, expect=target, layout=lay)
    for adapter in found:
        y = _execute(adapter, arr, {})
        assert y.shape == target
        if adapter.view == Known(True):
            assert np.shares_memory(arr, y), (lay, target, adapter)
        elif adapter.view == Known(False):
            assert not np.shares_memory(arr, y), (lay, target, adapter)


def test_a_pipeline_left_open_is_not_a_proven_copy() -> None:
    source, target = _INTERLEAVED
    adapter = sr.synthesize_adapter(source, expect=target)[0]
    assert isinstance(adapter.view, Unknown)
    assert (adapter.guard, adapter.complete, adapter.zero_copy) == (FALSE, False, None)
    assert adapter in sr.synthesize_adapter(source, expect=target, zero_copy=True)
    x = np.zeros((2, 1, 3, 1, 4, 1, 5, 1))
    assert np.shares_memory(x, _execute(adapter, x, dict(zip(source, x.shape, strict=True))))


def test_guard_that_is_only_sufficient_says_so() -> None:
    source = ("(A+1)*(B-1)", "A+1")
    layout = Layout(source, (1, "(A+1)*(B-1)"))
    found = sr.synthesize_adapter(source, expect=(1, "(A+1)*(B-1)", "A+1"), layout=layout)
    sizes = {"A": 0, "B": 4}
    x = np.arange(3).reshape(1, 3).T
    missed = [adapter for adapter in found if not adapter.guard.holds(sizes)]
    assert missed
    for adapter in missed:
        assert np.shares_memory(x, _execute(adapter, x, sizes))
        assert not adapter.complete and isinstance(adapter.view, Unknown)


@pytest.mark.parametrize("name", ["torch", "jax", "mlx", "array-api-strict"])
def test_no_view_is_claimed_where_buffers_are_not_modelled(name: str) -> None:
    library = sr.library(name)
    copied, = library.synthesize_adapter((2, 3, 4, 5), (2, 4, 15), max_candidates=1)
    assert isinstance(copied.view, Unknown) and "numpy only" in copied.view.reason
    assert (copied.guard, copied.complete) == (FALSE, False)
    assert copied in library.synthesize_adapter((2, 3, 4, 5), (2, 4, 15), zero_copy=True)
    identity = library.synthesize_adapter((2, 3), (2, 3))[0]
    assert identity.steps == ()
    assert (identity.view, identity.guard, identity.complete) == (Known(True), TRUE, True)


@pytest.mark.parametrize("name", ["torch", "jax", "mlx", "array-api-strict"])
def test_every_library_keeps_the_axes_where_numpy_does(name: str) -> None:
    library = sr.library(name)
    for source in [(2, 3), ("n", "m"), ("a", "b", "c"), ("a", 2, "b*c")]:
        for order in itertools.permutations(source):
            for places in [(), (0,), (len(source),), (0, 0), (0, 2), (1, len(source) + 1), (0, 1, 2)]:
                target = list(order)
                for place in places:
                    target.insert(place, 1)
                for ends in [(source, target), (target, source)]:
                    first = library.synthesize_adapter(*ends, max_candidates=1)[0]
                    assert not first.mixes_axes, (ends, str(first))
                    if name in ("jax", "mlx"):
                        assert first.steps == sr.synthesize_adapter(*ends, max_candidates=1)[0].steps


@pytest.mark.parametrize(("name", "source", "target", "first"), [
    ("array-api-strict", (2, 3), (3, 2), "moveaxis(1, 0)"),
    ("array-api-strict", ("n", "m"), ("m", "n"), "moveaxis(1, 0)"),
    ("array-api-strict", ("a", "b", "c"), ("a", "c", "b"), "moveaxis(2, 1)"),
    ("array-api-strict", ("a", "b", "c"), ("c", "b", "a"), "transpose((2, 1, 0))"),
    ("array-api-strict", (2, 3), (3, 2, 1, 1), "moveaxis(1, 0); expand_dims((2, 3))"),
    ("torch", (2, 3), (3, 2, 1, 1), "swapaxes(0, 1); expand_dims(2); expand_dims(3)"),
    ("torch", ("a", "b", "c"), ("b", "c", "a", 1, 1), "moveaxis(0, 2); expand_dims(3); expand_dims(4)"),
    ("torch", ("a", "b"), (1, "a", 1, "b"), "reshape((1, a, 1, b))"),
])
def test_a_step_is_spelled_as_the_library_takes_it(
    name: str, source: tuple[Any, ...], target: tuple[Any, ...], first: str
) -> None:
    adapter = sr.library(name).synthesize_adapter(source, target)[0]
    assert (str(adapter), adapter.mixes_axes) == (first, False)
    sizes = {"a": 2, "b": 3, "c": 5, "n": 2, "m": 3}
    shape, wanted = (sr.substitute_shape(sr.dims.as_shape(s), sizes) for s in (source, target))
    array = np.zeros([int(size) for size in shape])  # type: ignore[arg-type]
    assert _execute(adapter, array, sizes).shape == wanted


def test_numpy_view_guard_and_complete_agree() -> None:
    copied = sr.synthesize_adapter((2, 3, 4, 5), expect=(2, 4, 15))[0]
    assert (copied.view, copied.guard, copied.complete) == (Known(False), FALSE, True)
    # With `n >= 2` left out, `n` may be 0, and NumPy reshapes an array with no elements into a view.
    facts = sr.Facts().at_least("n", 2)
    assert sr.synthesize_adapter(("n", 3, 5), expect=("n", 15), facts=facts)[0].view == Known(True)
    assert sr.synthesize_adapter((3, "n", 5), expect=("n", 15), facts=facts)[0].view == Known(False)
    maybe_empty = sr.synthesize_adapter((3, "n", 5), expect=("n", 15))[0]
    assert isinstance(maybe_empty.view, Unknown) and maybe_empty.complete
    assert [n for n in range(5) if maybe_empty.guard.holds({"n": n})] == [0, 1]


def test_adapter_keeps_equality_repr_and_pickling() -> None:
    assert Adapter((), (2,), Known(True)).complete is True
    adapter = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))[0]
    left_open = Adapter(adapter.steps, adapter.result, adapter.view, adapter.guard, complete=False)
    assert adapter.complete and adapter != left_open
    assert repr(left_open).endswith("complete=False, mixes_axes=False)")
    for one in (adapter, left_open):
        assert pickle.loads(pickle.dumps(one)) == one


_VIEW_DIM = st.sampled_from(["A", "B", "C", "A", "B", "C", "A+1", "2*A", "A*B", 1, 2, 3])
_VIEW_FACTS = st.sampled_from([
    None, None, sr.Facts().at_least("A", 1).at_least("B", 1).at_least("C", 1), sr.Facts().at_least("B", 2),
    sr.Facts().at_least("A", 2).at_least("B", 2).at_least("C", 2), sr.Facts().equal("A", 1),
    sr.Facts().at_most("B", 1), sr.Facts().at_most("A", 1).at_most("C", 1), sr.Facts().at_least("B", 1).at_most("B", 1),
    sr.Facts().at_least("A", 1).at_most("B", 1), sr.Facts().at_most("A", 0),
])


@st.composite
def _regrouping(draw: st.DrawFn) -> tuple[tuple[Any, ...], tuple[int, ...], tuple[Any, ...]]:
    """A shape in C order, the axes to transpose it by, and a target that permutes and joins or splits the result."""
    # Two or more products can take seconds each.
    base = tuple(draw(st.lists(_VIEW_DIM, min_size=1, max_size=3).filter(lambda dims: dims.count("A*B") < 2)))
    axes = tuple(range(len(base)))
    if draw(st.booleans()):
        axes = tuple(draw(st.permutations(axes)))
    target: list[Any] = [base[axis] for axis in axes]
    if draw(st.booleans()):
        target = list(draw(st.permutations(target)))
    if len(target) > 1 and draw(st.integers(0, 3)):
        at = draw(st.integers(0, len(target) - 2))
        target[at:at + 2] = [sr.dims.mul(sr.dim(target[at]), sr.dim(target[at + 1]))]
    if draw(st.booleans()):
        target.insert(draw(st.integers(0, len(target))), 1)
    if draw(st.booleans()):
        target = [part for dim in target for part in (("A", "B") if dim == "A*B" else (dim,))]
    return base, axes, tuple(target)


def _is_view(result: np.ndarray[Any, Any], owner: np.ndarray[Any, Any]) -> bool:
    """Whether `result` is a view of `owner`, also with no elements, where `numpy.shares_memory` says False."""
    held: Any = result
    while held is not owner and held.base is not None:
        held = held.base
    return held is owner


@EXAMPLES
@example((("A+1", "(A+1)*(B-1)"), (1, 0), (1, "(A+1)*(B-1)", "A+1")), None)
@example((("A", "B", "C", 2), (0, 1, 2, 3), ("A", "C", "2*B")), None)
@example(((2, 3, 4, 5), (0, 1, 2, 3), (2, 4, 15)), None)
@given(_regrouping(), _VIEW_FACTS)
def test_property_view_guard_and_complete_against_shares_memory(
    drawn: tuple[Sequence[Any], tuple[int, ...], Sequence[Any]], facts: sr.Facts | None
) -> None:
    base, axes, target = drawn
    layout = sr.layout.transpose(sr.layout.c_order(base), axes).unwrap()
    found = sr.synthesize_adapter(layout.shape, expect=target, layout=layout, facts=facts)
    for values in itertools.product(range(5), repeat=3):
        sizes = dict(zip("ABC", values, strict=True))
        if facts is not None and not facts.holds(sizes):
            continue
        try:
            owner = np.zeros(sr.substitute_shape(base, sizes))
        except ValueError:  # `B - 1` where B is 0.
            continue
        x = owner.transpose(axes)
        for adapter in found:
            y = _execute(adapter, x, sizes)
            told = (base, axes, target, adapter, sizes)
            view = _is_view(y, owner)
            if x.size:
                assert view == np.shares_memory(x, y), told
            else:
                assert view, told
            holds = adapter.guard.holds(sizes)
            assert view or not holds, told
            assert holds or not (view and adapter.complete), told
            assert isinstance(adapter.view, Unknown) or adapter.view.unwrap() == view, told
    for adapter in found:
        assert (adapter.view == Known(True)) == (adapter.guard == TRUE)
        assert (adapter.view == Known(False)) == (adapter.guard == FALSE and adapter.complete)


def _texts(source: Sequence[Any], target: Sequence[Any], **options: Any) -> list[str]:
    return [str(adapter) for adapter in sr.synthesize_adapter(tuple(source), expect=tuple(target), **options)]


@pytest.mark.parametrize(("source", "target", "first"), [
    (("N*M", 4, 3), ("N", "M", 3, 4), "reshape((N, M, 4, 3)); swapaxes(2, 3)"),
    (("B*2", 3, 5), ("B", 2, 5, 3), "reshape((B, 2, 3, 5)); swapaxes(2, 3)"),
])
def test_a_pipeline_that_keeps_the_axes_comes_first(
    source: tuple[Any, ...], target: tuple[Any, ...], first: str
) -> None:
    found = sr.synthesize_adapter(source, expect=target)
    assert str(found[0]) == first
    # The bare reshape is one step shorter, and mixes the two literal axes.
    bare = next(adapter for adapter in found if len(adapter.steps) == 1)
    assert (found[0].mixes_axes, bare.mixes_axes) == (False, True)


@pytest.mark.parametrize(("source", "target", "mixed"), [
    (("B", "T", "H*D"), ("B", "H", "T", "D"), {False}),  # A cut only.
    ((2, 3), (6,), {False}),  # A join only.
    ((6,), (3, 2), {False}),
    (("B", "H", "T", "D"), ("B", "T", "H*D"), {False}),
    ((3, 4), (2, 6), {True}),
    (("B*H", "T", "D"), ("B", "T", "H*D"), {True}),  # H is cut from B and joined with D.
    ((1, 4, 1), (1, 1, 2, 2), {False}),  # Unit axes have no piece to mix.
    ((0, 5), (0, 6), {True}),  # No size says where the axis is cut.
])
def test_mixes_axes(source: tuple[Any, ...], target: tuple[Any, ...], mixed: set[bool]) -> None:
    assert {adapter.mixes_axes for adapter in sr.synthesize_adapter(source, expect=target)} == mixed


def _mixes(source: tuple[Any, ...], *steps: tuple[str, *tuple[Any, ...]], facts: sr.Facts | None = None) -> bool:
    """What `mixes_axes` says about steps the search does not give itself."""
    shape = tuple(sr.dim(size) for size in source)
    made = tuple(AdapterStep(op, args) for op, *args in steps)
    return adapters._mixes_axes(made, shape, adapters._Sizes(shape, sr.layout.c_order(shape), shape, facts))


def test_mixes_axes_follows_the_steps() -> None:
    assert _mixes((4, 3), ("reshape", (3, 4)))
    assert _mixes((3, 4), ("reshape", (2, 6)))
    # Whole axes joined and cut again at the same place, or cut and joined again.
    assert not _mixes((4, 3), ("reshape", (12,)), ("reshape", (4, 3)))
    assert not _mixes((4, 3), ("reshape", (2, 2, 3)), ("reshape", (4, 3)), ("swapaxes", 0, 1))
    assert not _mixes(("A", "B"), ("reshape", (sr.dim("A*B"),)), ("reshape", (sr.dim("A"), sr.dim("B"))))
    assert _mixes((4, 3), ("reshape", (12,)), ("reshape", (3, 4)))
    # The pieces of the axis of 4 lie on both sides of the axis of 3.
    assert _mixes((4, 3), ("reshape", (2, 2, 3)), ("swapaxes", 1, 2), ("reshape", (12,)))
    assert not _mixes((4, 3), ("moveaxis", 0, 1), ("expand_dims", 1), ("squeeze", 1), ("transpose", (1, 0)))
    # Nothing relates A to C, so the cut is not known; with A == 2*C it is.
    source, target = ("A", "B"), (sr.dim("C"), sr.dim("2*B"))
    assert _mixes(source, ("reshape", target))
    assert _mixes(source, ("reshape", target), facts=sr.Facts().equal("A", "2*C"))
    assert not _mixes(("A",), ("reshape", (sr.dim("C"), 2)), facts=sr.Facts().equal("A", "2*C"))


def test_sizes_that_are_negatives_of_each_other() -> None:
    assert _texts(("A-B", "B-A"), ("A-B", "B-A")) == ["identity"]
    assert _texts(("A-B", "B-A", "C"), ("C", "A-B", "B-A"))[0] == "moveaxis(2, 0)"
    assert _texts(("(A-B)*C", "B-A"), ("A-B", "C", "B-A"), facts=sr.Facts().at_least("C", 1)) != []


@pytest.mark.parametrize(("source", "target", "first"), [
    ((1, "A", "B"), ("B", 1, "A"), "moveaxis(2, 0)"),
    ((1, "A", "B", 1), ("B", 1, "A"), "squeeze(3); moveaxis(2, 0)"),
    (("A", "B", 1), (1, "B", 1, "A"), "swapaxes(0, 2); expand_dims(2)"),
    ((1, "A", 1, "B"), ("A", 1, "B"), "squeeze(0)"),
    (("B", "T", "H*D"), ("B", 1, "H", "T", "D"), "reshape((B, 1, T, H, D)); swapaxes(2, 3)"),
    # Unit axes are interchangeable, so the simplest move that gives the shape is taken.
    ((1, "A", 1), ("A", 1, 1), "swapaxes(0, 1)"),
    ((1, "A", 1, "B"), ("A", 1, 1, "B"), "swapaxes(0, 1)"),
    ((1, "A", 1, "B", "C"), ("C", "A", 1, "B", 1), "swapaxes(0, 4)"),
    (("A*B", 2), ("B", 2, 1, "A"), "reshape((B, A, 1, 2)); swapaxes(1, 3)"),
])
def test_unit_axes_move_with_the_others(source: tuple[Any, ...], target: tuple[Any, ...], first: str) -> None:
    found = sr.synthesize_adapter(source, expect=target)[0]
    assert (str(found), found.view, found.mixes_axes) == (first, Known(True), False)


_MOVES = (AdapterOp.SWAPAXES, AdapterOp.MOVEAXIS, AdapterOp.TRANSPOSE)
"""The axis moves, the simplest first."""


def _dropped(shape: tuple[Any, ...], count: int) -> set[tuple[Any, ...]]:
    """Every shape that is left when `count` unit axes go."""
    units = [at for at, size in enumerate(shape) if size == 1]
    return {
        tuple(size for at, size in enumerate(shape) if at not in gone)
        for gone in itertools.combinations(units, max(count, 0))
    }


def _simplest_move(source: tuple[Any, ...], target: tuple[Any, ...]) -> int | None:
    """The index in `_MOVES` of the simplest move that gives `target`, before or after unit axes go or come.

    It runs every swap and every move with NumPy. The names in the shapes are distinct. None says that no move is
    needed.
    """
    starts = _dropped(source, len(source) - len(target))
    ends = _dropped(target, len(target) - len(source))
    if starts & ends:
        return None
    for index, move in enumerate((np.swapaxes, np.moveaxis)):
        for shape in starts:
            for i, j in itertools.permutations(range(len(shape)), 2):
                # Each axis has its own index as its size.
                moved = move(np.empty(range(len(shape))), i, j)
                if tuple(shape[at] for at in moved.shape) in ends:
                    return index
    return 2


@st.composite
def _with_unit_axes(draw: st.DrawFn) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Two shapes of the same distinct names, each with up to three unit axes."""
    names = ["A", "B", "C"][:draw(st.integers(1, 3))]
    source, target = (tuple(draw(st.permutations([*names, *[1] * draw(st.integers(0, 3))]))) for _ in range(2))
    return source, target


@EXAMPLES
@example(((1, "A", 1), ("A", 1, 1)))
@example(((1, "A", 1, "B", "C"), ("C", "A", 1, "B", 1)))
@example((("A", "B", 1), (1, "B", 1, "A")))
@given(_with_unit_axes())
def test_property_the_axis_move_is_the_simplest(drawn: tuple[tuple[Any, ...], tuple[Any, ...]]) -> None:
    source, target = drawn
    found = next(
        adapter for adapter in sr.synthesize_adapter(source, expect=target)
        if all(step.op is not AdapterOp.RESHAPE for step in adapter.steps)
    )
    moves = [_MOVES.index(step.op) for step in found.steps if step.op in _MOVES]
    wanted = _simplest_move(source, target)
    assert moves == ([] if wanted is None else [wanted]), (source, target, str(found))
    assert len(found.steps) == len(moves) + (len(source) != len(target)), (source, target, str(found))


def _counted(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the pipelines the search proves."""
    proofs = [0]
    prove = adapters._prove

    def counting(*args: Any) -> Adapter | None:
        proofs[0] += 1
        return prove(*args)

    monkeypatch.setattr(adapters, "_prove", counting)
    return proofs


@pytest.mark.parametrize(("source", "target"), [
    (("C*H*W", "C*H*W", "N"), ("N", "C*H*W", "C*H*W")),
    (("A*12", "B*12", "C*12"), ("A*B*12", "C*144")),
    (("B", "H", "T", "D"), ("B", "T", "H*D")),  # No view: the first may be one, and copies at a witness.
])
def test_one_candidate_takes_one_proof(
    monkeypatch: pytest.MonkeyPatch, source: tuple[str, ...], target: tuple[str, ...]
) -> None:
    proofs = _counted(monkeypatch)
    assert len(sr.synthesize_adapter(source, expect=target, max_candidates=1)) == 1
    assert proofs == [1]


@pytest.mark.parametrize("count", [10, 14])
def test_broadcast_axes_do_not_blow_up_the_search(count: int) -> None:
    shape, strides = (2,) * count, (0,) * count
    joined, = sr.synthesize_adapter((*shape, 3), expect=(2**count * 3,), layout=Layout((*shape, 3), (*strides, 1)))
    assert (str(joined), joined.view) == (f"reshape(({2**count * 3},))", Known(False))
    # Among themselves axes of stride 0 lie in any order.
    split = (2 ** (count // 2), 3, 2 ** (count - count // 2))
    found, = sr.synthesize_adapter((*shape, 3), split, layout=Layout((*shape, 3), (*strides, 1)), max_candidates=1)
    assert found.view == Known(True)
    x = np.broadcast_to(np.arange(3), (*shape, 3))
    assert np.shares_memory(x, _execute(found, x, {}))


def test_a_join_in_memory_order_is_a_proven_view() -> None:
    # `F` and `G` stay beside each other, which `requires` gives up on: each of the other sizes may be 1.
    source, target = ("A*B*C*D*E*F", "G"), ("F*G", "A", "E", "B*D", "C")
    found = sr.synthesize_adapter(source, expect=target, max_candidates=1)[0]
    assert (found.view, found.guard, found.mixes_axes) == (Known(True), TRUE, True)
    for sizes in ({"A": 2, "B": 3, "C": 2, "D": 1, "E": 3, "F": 2, "G": 5}, dict.fromkeys("ABCDEFG", 2)):
        x = np.zeros(tuple(sr.substitute_shape(sr.as_shape(source), sizes)))
        assert np.shares_memory(x, _execute(found, x, sizes))


def _reads_mixed(source: Sequence[int], result: np.ndarray[Any, Any]) -> bool:
    """Whether the elements of `np.arange(...).reshape(source)`, as `result` holds them, mix two source axes.

    It reads only where each element went. A source axis is cut where its index changes along two axes of the result,
    and joined with another where both change along one. Axes joined whole are read one inside the other.
    """
    index = np.unravel_index(result, tuple(source))
    along = {
        i: {j for j, size in enumerate(result.shape) if size > 1 and np.diff(index[i], axis=j).any()}
        for i, size in enumerate(source) if size > 1
    }
    for j in range(result.ndim):
        joined = [i for i, places in along.items() if j in places]
        if len(joined) < 2:
            continue
        if any(len(along[i]) > 1 for i in joined):
            return True
        line = tuple(slice(None) if at == j else 0 for at in range(result.ndim))
        read = list(zip(*(index[i][line].tolist() for i in joined), strict=True))
        orders = itertools.permutations(range(len(joined)))
        if not any(read == sorted(read, key=lambda at, order=order: [at[k] for k in order]) for order in orders):
            return True
    return False


@st.composite
def _concrete(draw: st.DrawFn) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """A shape in C order, the axes to transpose it by, the axes to broadcast, and a target of as many elements."""
    base = tuple(draw(st.lists(st.sampled_from([1, 2, 3, 4, 5, 6, 8]), min_size=1, max_size=4)
                      .filter(lambda sizes: int(np.prod(sizes)) <= 720)))
    axes = tuple(draw(st.permutations(range(len(base))))) if draw(st.booleans()) else tuple(range(len(base)))
    still = tuple(draw(st.sets(st.sampled_from(axes), max_size=2))) if draw(st.integers(0, 3)) == 0 else ()
    factors = [prime for size in base for prime in {1: (), 4: (2, 2), 6: (2, 3), 8: (2, 2, 2)}.get(size, (size,))]
    target = [1] * draw(st.integers(1, 4))
    for factor in factors:
        target[draw(st.integers(0, len(target) - 1))] *= factor
    return base, axes, still, tuple(target)


def _array(
    base: tuple[int, ...], axes: tuple[int, ...], still: tuple[int, ...]
) -> tuple[np.ndarray[Any, Any], Layout]:
    """`base` in C order with the axes of `still` broadcast, transposed by `axes`: the array and its layout."""
    owner = np.zeros([1 if i in still else size for i, size in enumerate(base)], np.int8)
    array = np.broadcast_to(owner, base).transpose(axes)
    return array, Layout(array.shape, array.strides)


_PLAIN = (0, 1, 2), ()
_ANSWERS = settings(EXAMPLES, max_examples=2 * EXAMPLES.max_examples)


@_ANSWERS
@example(((3, 4), (0, 1), (), (2, 6)))
@example(((4, 3), (0, 1), (), (3, 4)))
@example(((7, 30, 11), *_PLAIN, (22, 21, 5)))
@example(((5, 4, 3, 2), (0, 1, 2, 3), (), (5, 2, 2, 6)))
@given(_concrete())
def test_property_results_and_mixed_axes_against_numpy(
    drawn: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]
) -> None:
    base, axes, still, target = drawn
    array, layout = _array(base, axes, still)
    numbered = np.arange(array.size).reshape(array.shape)
    found = sr.synthesize_adapter(array.shape, expect=target, layout=layout)
    assert found
    for adapter in found:
        told = (array.shape, layout.strides, target, str(adapter))
        read = _execute(adapter, numbered, {})
        assert read.shape == target, told
        assert np.array_equal(np.sort(read, axis=None), numbered.ravel()), told
        assert adapter.mixes_axes == _reads_mixed(array.shape, read), told
        assert adapter.view == Known(np.shares_memory(array, _execute(adapter, array, {}))), told


@_ANSWERS
@given(st.data())
def test_property_axes_said_to_be_kept_are_kept(data: st.DataObject) -> None:
    source, _, _, target = data.draw(_concrete())
    steps: list[tuple[str, Any]] = []
    shape = source
    for _ in range(data.draw(st.integers(1, 3))):
        wanted = data.draw(st.permutations(target))
        steps += [("reshape", tuple(wanted)), ("transpose", tuple(data.draw(st.permutations(range(len(wanted))))))]
        shape = tuple(wanted)
    made = Adapter(tuple(AdapterStep(op, (arg,)) for op, arg in steps), shape, Known(True))
    read = _execute(made, np.arange(int(np.prod(source))).reshape(source), {})
    assert _mixes(source, *steps) or not _reads_mixed(source, read), (source, steps)


@EXAMPLES
@example((("A", 1, "B"), (0, 1, 2), ("B", "A")), None)
@example((("A*B", 2, "C"), (0, 1, 2), ("A", "2*B", "C")), None)
@given(_regrouping(), _VIEW_FACTS)
def test_property_kept_axes_are_kept_at_every_size(
    drawn: tuple[Sequence[Any], tuple[int, ...], Sequence[Any]], facts: sr.Facts | None
) -> None:
    base, _, target = drawn
    found = sr.synthesize_adapter(tuple(base), expect=tuple(target), facts=facts, max_candidates=8)
    for values in itertools.product((1, 2, 3), repeat=3):
        sizes = dict(zip("ABC", values, strict=True))
        if facts is not None and not facts.holds(sizes):
            continue
        source = tuple(sr.substitute_shape(sr.as_shape(tuple(base)), sizes))
        numbered = np.arange(int(np.prod(source))).reshape(source)
        for adapter in found:
            if not adapter.mixes_axes:
                assert not _reads_mixed(source, _execute(adapter, numbered, sizes)), (base, target, adapter, sizes)


@EXAMPLES
@example((("B", 4, 3), (0, 1, 2), ("B", 3, 4)), None)
@example((("B", 2, 2), (0, 1, 2), (2, "B", 2)), None)
@given(_regrouping(), _VIEW_FACTS)
def test_property_no_reshape_leaves_the_shape_as_it_is(
    drawn: tuple[Sequence[Any], tuple[int, ...], Sequence[Any]], facts: sr.Facts | None
) -> None:
    base, _, target = drawn
    for adapter in sr.synthesize_adapter(tuple(base), expect=tuple(target), facts=facts, max_candidates=12):
        shape = sr.as_shape(tuple(base))
        for step in adapter.steps:
            made = getattr(sr, step.op.value)(shape, *step.args, facts=facts).unwrap()
            if step.op is AdapterOp.RESHAPE:
                assert len(made) != len(shape) or not all(
                    sr.dims.equal(old, new, facts) for old, new in zip(shape, made, strict=True)
                ), (base, target, str(adapter))
            shape = made


def _documented_key(adapter: Adapter, source: Shape, facts: sr.Facts | None) -> tuple[Any, ...]:
    """The documented order, up to the text of the steps."""
    ops = [step.op.value for step in adapter.steps]
    simplest = ("swapaxes", "moveaxis", "transpose")
    moves = [simplest.index(op) for op in ops if op in simplest]
    view = {True: 0, None: 1, False: 2}[adapter.zero_copy]
    inversions = adapters._axis_inversions(adapter.steps, source, facts)
    assert adapter._inversions == inversions
    return adapter.mixes_axes, view, len(ops), ops.count("reshape"), inversions, max(moves, default=-1)


@EXAMPLES
@example((("A*12", "B*12", "C*12"), (0, 1, 2), ("A*B*12", "C*144")), None, 1)
@example((("N*M", 4, 3), (0, 1, 2), ("N", "M", 3, 4)), None, 1)
@example(((3, "A", 2), (0, 1, 2), ("A", 6)), None, 1)
@example((("3*B", 2), (1, 0), ("2*B", 3)), sr.Facts().at_most("B", 1), 1)
@example((("B", 2, 2), (0, 1, 2), (2, "2*B")), sr.Facts().at_most("B", 1), 1)
@given(_regrouping(), _VIEW_FACTS, st.integers(1, 6))
def test_property_fewer_candidates_are_the_first_of_more(
    drawn: tuple[Sequence[Any], tuple[int, ...], Sequence[Any]], facts: sr.Facts | None, count: int
) -> None:
    base, axes, target = drawn
    layout = sr.layout.transpose(sr.layout.c_order(tuple(base)), axes).unwrap()
    options: dict[str, Any] = {"expect": tuple(target), "layout": layout, "facts": facts}
    found = sr.synthesize_adapter(layout.shape, max_candidates=12, **options)
    assert sr.synthesize_adapter(layout.shape, max_candidates=count, **options) == found[:count]
    keys = [_documented_key(adapter, layout.shape, facts) for adapter in found]
    assert keys == sorted(keys)
    if len(found) < 12:
        kept = tuple(adapter for adapter in found if adapter.zero_copy is not False)
        assert sr.synthesize_adapter(layout.shape, zero_copy=True, max_candidates=12, **options) == kept


@_ANSWERS
@example(((7, 30, 11), *_PLAIN, (21, 22, 5)), [1, 0, 2])
@example(((5, 30, 7), *_PLAIN, (10, 3, 35)), [2, 0, 1])
@given(_concrete(), st.none())
def test_property_the_order_of_the_target_axes_loses_no_view(
    drawn: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]], order: list[int] | None
) -> None:
    base, axes, still, target = drawn
    array, layout = _array(base, axes, still)
    orders = itertools.permutations(range(len(target))) if order is None else [range(len(target)), order]
    views = {
        tuple(target[j] for j in places): any(
            adapter.zero_copy for adapter in sr.synthesize_adapter(
                array.shape, expect=tuple(target[j] for j in places), layout=layout, zero_copy=True
            )
        )
        for places in orders
    }
    assert len(set(views.values())) == 1, (array.shape, layout.strides, views)


def test_facts_about_a_fresh_name() -> None:
    # Issue #315: any fact about a mask's length raised ValueError, where 0.20.1 answered.
    k = sr.Mask(("n",)).length
    plain = [str(adapter) for adapter in sr.synthesize_adapter(("h", "d"), ("d", "h"))]
    assert plain == ["swapaxes(0, 1)"]
    for facts in (sr.Facts().at_most(k, "n"), sr.Facts().at_least(k, 1), sr.Facts().at_least(k, 1).equal("h", 3)):
        assert [str(adapter) for adapter in sr.synthesize_adapter(("h", "d"), ("d", "h"), facts=facts)] == plain


def test_a_fresh_name_has_a_witness_as_a_plain_name_has() -> None:
    # Issue #315: the search for a witness under facts gave up on `k#1`, so sizes that differ went to a proof.
    for k in (sr.sym("k"), sr.fresh("k")):
        facts = sr.Facts().at_least(k, 1).at_most(k, "n")
        shape = sr.as_shape((k, "n"))
        sizes = adapters._Sizes(shape, sr.layout.c_order(shape), shape, facts)  # type: ignore[arg-type]
        assert sizes.witness is not None
        assert facts.holds(sizes.witness)


def test_array_api_strict_head_split_order_and_unit_moveaxis() -> None:
    """Issue #344: head-split ties match NumPy's factor order and unit moves prefer `moveaxis` over `transpose`."""
    split_src, split_tgt = ("B", "T", "H*D"), ("B", "H", "T", "D")
    unit_src, unit_tgt = (1, "a", "b"), (1, "b", "a", 1)
    for name in ("numpy", "jax", "torch", "mlx"):
        library = sr.library(name)
        assert [str(a) for a in library.synthesize_adapter(split_src, expect=split_tgt)] == [
            "reshape((B, T, H, D)); swapaxes(1, 2)",
            "reshape((B, T, D, H)); moveaxis(3, 1)",
        ], name
        assert [str(a) for a in library.synthesize_adapter(unit_src, expect=unit_tgt)] == [
            "swapaxes(0, 2); expand_dims(0)",
        ], name
    strict = sr.library("array-api-strict")
    assert [str(a) for a in strict.synthesize_adapter(split_src, expect=split_tgt)] == [
        "reshape((B, T, H, D)); moveaxis(2, 1)",
        "reshape((B, T, D, H)); moveaxis(3, 1)",
    ]
    assert [str(a) for a in strict.synthesize_adapter(unit_src, expect=unit_tgt)] == [
        "moveaxis(2, 1); expand_dims(3)",
    ]
    for src, tgt in ((split_src, split_tgt), (unit_src, unit_tgt)):
        adapter = strict.synthesize_adapter(src, expect=tgt)[0]
        assert not adapter.mixes_axes
        sizes = {"B": 2, "T": 4, "H": 3, "D": 5, "a": 2, "b": 3}
        concrete = tuple(sr.substitute_shape(sr.dims.as_shape(src), sizes))
        expected = tuple(sr.substitute_shape(sr.dims.as_shape(tgt), sizes))
        assert _execute(adapter, np.zeros(concrete), sizes).shape == expected


def test_adapters_truncated_flag_and_exact_fit() -> None:
    """Issue #371: `Adapters.truncated` reports `max_candidates` and internal search limits accurately."""
    def run(count: int, limit: int) -> Adapters:
        same = ("N",) * count
        return sr.synthesize_adapter((*same, "M*K"), expect=("M", *same, "K"), max_candidates=limit)

    four_exact = run(4, 48)
    assert isinstance(four_exact, Adapters) and isinstance(four_exact, tuple)
    assert len(four_exact) == 48 and not four_exact.truncated

    four_64 = run(4, 64)
    assert len(four_64) == 48 and not four_64.truncated

    four_1k = run(4, 1024)
    assert len(four_1k) == 48 and not four_1k.truncated

    five_64 = run(5, 64)
    assert len(five_64) == 64 and five_64.truncated

    five_exact = run(5, 240)
    assert len(five_exact) == 240 and not five_exact.truncated

    five_1k = run(5, 1024)
    assert len(five_1k) == 240 and not five_1k.truncated

    six_64 = run(6, 64)
    assert len(six_64) == 64 and six_64.truncated

    six_1k = run(6, 1024)
    assert len(six_1k) == 512 and six_1k.truncated

    with pytest.raises(ValueError, match="between 1 and 1024"):
        run(4, 1025)

    assert all(a.complete for a in five_64) and all(a.complete for a in six_1k)


def test_adapters_container_semantics() -> None:
    """`Adapters` preserves tuple equality/hashing, read-only `truncated`, repr, copy, deepcopy, and pickle."""
    empty = Adapters()
    assert empty == () and not empty.truncated
    assert hash(empty) == hash(())

    found = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"), max_candidates=1)
    assert isinstance(found, Adapters) and isinstance(found, tuple)
    assert len(found) == 1 and found.truncated
    assert found == tuple(found)
    assert hash(found) == hash(tuple(found))
    assert "truncated=True" in repr(found)
    assert "truncated=" not in repr(Adapters(found, truncated=False))

    with pytest.raises(AttributeError):
        found.truncated = False  # type: ignore[misc]

    copied = copy.copy(found)
    deep = copy.deepcopy(found)
    for clone in (copied, deep):
        assert isinstance(clone, Adapters)
        assert clone == found and clone.truncated == found.truncated
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(found, protocol=protocol))
        assert isinstance(restored, Adapters)
        assert restored == found and restored.truncated == found.truncated

    untruncated = Adapters(found, truncated=False)
    for clone in (copy.copy(untruncated), copy.deepcopy(untruncated), pickle.loads(pickle.dumps(untruncated))):
        assert isinstance(clone, Adapters)
        assert clone == untruncated and not clone.truncated


def test_adapters_internal_caps_set_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hitting internal search caps marks the returned `Adapters` as truncated even under `max_candidates`."""
    monkeypatch.setattr(adapters, "_MAX_PLANS", 1)
    found = sr.synthesize_adapter(("N", "N", "M*K"), expect=("M", "N", "N", "K"), max_candidates=64)
    assert len(found) < 64 and found.truncated

    monkeypatch.setattr(adapters, "_MAX_PLANS", 256)
    monkeypatch.setattr(adapters, "_MAX_PLAN_NODES", 5)
    found_nodes = sr.synthesize_adapter(("N", "N", "M*K"), expect=("M", "N", "N", "K"), max_candidates=64)
    assert found_nodes.truncated

    monkeypatch.setattr(adapters, "_MAX_PLAN_NODES", 20_000)
    monkeypatch.setattr(adapters, "_MAX_CHUNK_ORDERS", 1)
    found_chunks = sr.synthesize_adapter(("N", "N", "M*K"), expect=("M", "N", "N", "K"), max_candidates=64)
    assert found_chunks.truncated

    monkeypatch.setattr(adapters, "_MAX_CHUNK_ORDERS", 36)
    monkeypatch.setattr(adapters, "_MAX_SPARE_PROOFS", 1)
    found_spare = sr.synthesize_adapter(
        ("N", "N", "N", "N", "M*K"), expect=("M", "N", "N", "N", "N", "K"), max_candidates=64
    )
    assert found_spare.truncated

    monkeypatch.setattr(adapters, "_MAX_SPARE_PROOFS", 128)
    monkeypatch.setattr(adapters, "_MAX_PATH_NODES", 1)
    path, cut = adapters._hamiltonian_path([0, 1, 2], {0: [1, 2], 1: [2, 0], 2: [0, 1]})
    assert path is None and cut


def test_adapter_with_negative_stride_and_offset_layout() -> None:
    """Issue #401: `_prove_buffer` skips negative strides and offsets instead of passing them to `dims.names`."""
    c_layout = sr.layout.c_order(("A", "A", 2))
    reversed_layout = sr.layout.index(c_layout, (slice(None), slice(None), slice(None, None, -1))).unwrap()
    assert reversed_layout.strides[-1] == -1
    found = sr.synthesize_adapter(reversed_layout.shape, expect=("A", "2*A"), layout=reversed_layout)
    assert [str(adapter) for adapter in found] == ["reshape((A, 2*A))", "swapaxes(0, 1); reshape((A, 2*A))"]
    assert all(isinstance(adapter.view, Unknown) and adapter.complete for adapter in found)

    neg_offset = Layout(("A", 2), (2, -1), -1)
    offset_found = sr.synthesize_adapter(neg_offset.shape, expect=("2*A",), layout=neg_offset)
    assert [str(adapter) for adapter in offset_found] == ["reshape((2*A,))"]
    assert isinstance(offset_found[0].view, Unknown) and offset_found[0].complete

    neg_poly = sr.layout.index(sr.layout.c_order(("A", "B")), (slice(None, None, -1), slice(None))).unwrap()
    poly_found = sr.synthesize_adapter(neg_poly.shape, expect=("A*B",), layout=neg_poly)
    assert [str(adapter) for adapter in poly_found] == ["reshape((A*B,))"]
    assert isinstance(poly_found[0].view, Unknown) and poly_found[0].complete


def test_synthesize_adapter_with_large_prime_and_composite_sizes() -> None:
    """Issue #329: pairwise-coprime GCD refinement handles large primes and composites without trial division."""
    big_prime = 10**14 + 31
    p = 10**7 + 19
    q = 10**7 + 79
    start = time.perf_counter()
    for size in (10**12 + 39, big_prime, 10**15 - 11, p * q, p * p):
        found = sr.synthesize_adapter((size, 6), expect=(2, size, 3), max_candidates=1)
        assert str(found[0]) == f"reshape(({size}, 2, 3)); swapaxes(0, 1)"
        assert found[0].zero_copy is True and not found[0].mixes_axes
    split_pq = sr.synthesize_adapter((p * q, 6), expect=(2 * p, 3 * q), max_candidates=1)
    assert str(split_pq[0]) == f"reshape(({p}, {q}, 2, 3)); swapaxes(1, 2); reshape(({2 * p}, {3 * q}))"
    split_pp = sr.synthesize_adapter((p * p, 6), expect=(2 * p, 3 * p), max_candidates=1)
    assert str(split_pp[0]) == f"reshape(({p}, {p}, 2, 3)); swapaxes(1, 2); reshape(({2 * p}, {3 * p}))"
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize("values", [
    [4, 6],
    [6, 4],
    [12, 18],
    [18, 12],
    [2**60, 2**31],
    [2**31, 2**60],
    [36, 54, 12, 18],
    [6, 10, 15, 30],
])
def test_coprime_base_is_pairwise_coprime_and_generates_inputs(values: list[int]) -> None:
    """`_coprime_base` produces pairwise-coprime atoms > 1 that factor every input exactly."""
    basis = adapters._coprime_base(values)
    assert all(atom > 1 for atom in basis)
    for left, right in itertools.combinations(basis, 2):
        assert math.gcd(left, right) == 1
    for value in values:
        factors = adapters._coprime_factors(value, basis)
        assert math.prod(atom**power for atom, power in factors.items()) == value


def test_zero_copy_truncated_skips_unproved_copies() -> None:
    """`has_more` ignores unproved copy candidates skipped under `zero_copy=True` once a shape is proven."""
    full_single = sr.synthesize_adapter((3, 4), (6, 2), zero_copy=True)
    assert len(full_single) == 1 and not full_single.truncated
    one_single = sr.synthesize_adapter((3, 4), (6, 2), zero_copy=True, max_candidates=1)
    assert one_single == full_single and not one_single.truncated

    full_multi = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"), zero_copy=True)
    assert len(full_multi) >= 2 and not full_multi.truncated
    one_multi = sr.synthesize_adapter(
        ("B", "T", "H*D"), expect=("B", "H", "T", "D"), zero_copy=True, max_candidates=1
    )
    assert len(one_multi) == 1 and one_multi.truncated
    assert one_multi[0] == full_multi[0]


def test_synthesize_adapter_multiple_of_head_split() -> None:
    """Issue #465: `multiple_of` facts produce non-mixing adapters and exact `_Sizes.quotient` results."""
    facts = sr.Facts().multiple_of("C", 8)
    found = sr.synthesize_adapter(("B", "T", "C"), expect=("B", 8, "T", "C//8"), facts=facts)
    assert [str(a) for a in found] == [
        "reshape((B, T, 8, C//8)); swapaxes(1, 2)",
        "reshape((B, T, C//8, 8)); moveaxis(3, 1)",
    ]
    assert all(not a.mixes_axes and a.view == Known(True) for a in found)
    for c in (0, 8, 16, 24):
        sizes = {"B": 2, "T": 3, "C": c}
        x = np.arange(2 * 3 * c).reshape((2, 3, c))
        y = _execute(found[0], x, sizes)
        assert y.shape == (2, 8, 3, c // 8)
        if x.size:
            assert np.shares_memory(x, y)

    # Sub-divisors, multiple factors, sums, products, and reverse merges.
    sub4 = sr.synthesize_adapter(("B", "T", "C"), expect=("B", 4, "T", "C//4"), facts=facts)
    assert str(sub4[0]) == "reshape((B, T, 4, C//4)); swapaxes(1, 2)"
    assert not sub4[0].mixes_axes and sub4[0].view == Known(True)

    split24 = sr.synthesize_adapter(("B", "T", "C"), expect=("B", 2, 4, "T", "C//8"), facts=facts)
    assert not split24[0].mixes_axes and split24[0].view == Known(True)

    scaled = sr.synthesize_adapter(("B", "T", "C"), expect=("B", 4, "T", "2*(C//8)"), facts=facts)
    assert str(scaled[0]) == "reshape((B, T, 4, 2*(C//8))); swapaxes(1, 2)"
    assert not scaled[0].mixes_axes and scaled[0].view == Known(True)

    plus3 = sr.synthesize_adapter(("B", "T", "C"), expect=("B", 8, "T", "(C+3)//8"), facts=facts)
    assert str(plus3[0]) == "reshape((B, T, 8, C//8)); swapaxes(1, 2)"
    assert not plus3[0].mixes_axes and plus3[0].view == Known(True)

    reverse = sr.synthesize_adapter(("B", 8, "T", "C//8"), expect=("B", "T", "C"), facts=facts)
    assert str(reverse[0]) == "swapaxes(1, 2); reshape((B, T, C))"
    assert not reverse[0].mixes_axes

    prod_split = sr.synthesize_adapter(("B", "T*C"), expect=("B", 8, "T", "C//8"), facts=facts)
    assert str(prod_split[0]) == "reshape((B, 8, T, C//8))"
    assert not prod_split[0].mixes_axes and prod_split[0].view == Known(True)

    eq_prod = sr.synthesize_adapter(
        ("B", "T", "C*H"), expect=("B", 8, "T", "(C//8)*D"), facts=facts.equal("H", "D")
    )
    assert str(eq_prod[0]) == "reshape((B, T, 8, D*(C//8))); swapaxes(1, 2)"
    assert not eq_prod[0].mixes_axes and eq_prod[0].view == Known(True)

    summed = sr.synthesize_adapter(
        ("C+D",), expect=(8, "C//8 + D//8"), facts=facts.multiple_of("D", 8)
    )
    assert str(summed[0]) == "reshape((8, C//8+D//8))"
    assert not summed[0].mixes_axes and summed[0].view == Known(True)

    f12 = sr.Facts().multiple_of("C", 4).multiple_of("C", 6)
    for k in (3, 4, 6, 12):
        res = sr.synthesize_adapter(("B", "T", "C"), expect=("B", k, "T", f"C//{k}"), facts=f12)
        assert str(res[0]) == f"reshape((B, T, {k}, C//{k})); swapaxes(1, 2)"
        assert not res[0].mixes_axes and res[0].view == Known(True)

    # Non-C-order layout with `multiple_of`.
    fortran = sr.synthesize_adapter(
        ("B", "C"), expect=("B", 8, "C//8"), facts=facts, layout=Layout(("B", "C"), (1, "B"))
    )
    assert str(fortran[0]) == "reshape((B, 8, C//8))"
    assert not fortran[0].mixes_axes and fortran[0].view == Known(True)

    # Untouched `multiple_of` axis is not unnecessarily split.
    untouched = sr.synthesize_adapter(("C", "D"), expect=("D", "C"), facts=facts)
    assert [str(a) for a in untouched] == ["swapaxes(0, 1)"]

    # `_Sizes.quotient` handles `multiple_of` directly (used by `_mixes_axes` and `_kept_layout`).
    src_shape = sr.as_shape(("B", "T", "C"))
    sz = adapters._Sizes(src_shape, sr.layout.c_order(src_shape), sr.as_shape(("B", 8, "T", "C//8")), facts)  # type: ignore[arg-type]
    assert sz.quotient(sr.dim("C"), 8) == sr.dim("C//8")
    assert sz.quotient(sr.dim("C"), sr.dim("C//8")) == 8
    assert sz.quotient(sr.dim("C"), 4) == sr.dim("C//4")
    assert sz.quotient(sr.dim("C"), sr.dim("C//4")) == 4
    assert sz.quotient(sr.dim("C//2"), 4) == sr.dim("C//8")
    assert sz.quotient(sr.dim("C"), 3) is None
    assert sz.quotient(sr.dim("C"), 16) is None


def test_synthesize_adapter_multiple_of_unsound_and_zero_cases() -> None:
    """Unsound `multiple_of` splits are rejected; `C == 0` never invents a non-mixing split."""
    assert sr.synthesize_adapter(("B", "T", "C"), expect=("B", 8, "T", "C//8")) == ()
    assert sr.synthesize_adapter(
        ("B", "T", "C"), expect=("B", 3, "T", "C//3"), facts=sr.Facts().multiple_of("C", 8)
    ) == ()
    assert sr.synthesize_adapter(
        ("B", "T", "C"), expect=("B", 8, "T", "C//8"), facts=sr.Facts().multiple_of("C", 4)
    ) == ()
    assert sr.synthesize_adapter(
        ("B", "T", "C"), expect=("B", 8, "T", "(C+8)//8"), facts=sr.Facts().multiple_of("C", 8)
    ) == ()
    zero_c = sr.synthesize_adapter(
        ("B", "T", "C"), expect=("B", 8, "T", "C//8"), facts=sr.Facts().multiple_of("C", 8).equal("C", 0)
    )
    assert len(zero_c) == 1 and zero_c[0].mixes_axes and zero_c[0].view == Known(True)


def test_synthesize_adapter_zero_sized_axes() -> None:
    """Issue #465: matching zero-sized axes keep non-mixing adapters without dropping zero constraints."""
    found = sr.synthesize_adapter((0, 3, 4), expect=(0, 4, 3))
    assert str(found[0]) == "swapaxes(1, 2)"
    assert not found[0].mixes_axes and found[0].view == Known(True)
    x = np.zeros((0, 3, 4))
    assert _execute(found[0], x, {}).shape == (0, 4, 3)

    moved = sr.synthesize_adapter((0, 3, 4), expect=(4, 0, 3))
    assert str(moved[0]) == "moveaxis(2, 0)"
    assert not moved[0].mixes_axes and moved[0].view == Known(True)

    joined = sr.synthesize_adapter((0, 3, 4), expect=(0, 12))
    assert str(joined[0]) == "reshape((0, 12))" and not joined[0].mixes_axes

    split = sr.synthesize_adapter((0, 12), expect=(0, 3, 4))
    assert str(split[0]) == "reshape((0, 3, 4))" and not split[0].mixes_axes

    two_zeros = sr.synthesize_adapter((0, 3, 0, 4), expect=(0, 4, 0, 3))
    assert str(two_zeros[0]) == "swapaxes(1, 3)" and not two_zeros[0].mixes_axes

    # Literal block coalescing preserves the zero axis separately.
    block = sr.synthesize_adapter((0, 4, 3, "T"), expect=(0, 2, "T", 6))
    assert str(block[0]) == "reshape((0, 2, 6, T)); swapaxes(2, 3)"
    assert block[0].mixes_axes and block[0].view == Known(True)

    # Combined zero axis + `multiple_of` split.
    both = sr.synthesize_adapter(
        (0, "B", "T", "C"), expect=(0, "B", 8, "T", "C//8"), facts=sr.Facts().multiple_of("C", 8)
    )
    assert str(both[0]) == "reshape((0, B, T, 8, C//8)); swapaxes(2, 3)"
    assert not both[0].mixes_axes and both[0].view == Known(True)

    # Symbolic zero via facts and non-C-order layout.
    for z_facts in (sr.Facts().equal("Z", 0), sr.Facts().at_most("Z", 0)):
        sym_zero = sr.synthesize_adapter(("Z", 3, 4), expect=("Z", 4, 3), facts=z_facts)
        assert str(sym_zero[0]) == "swapaxes(1, 2)"
        assert not sym_zero[0].mixes_axes and sym_zero[0].view == Known(True)

    non_c = sr.synthesize_adapter((0, 3, 4), expect=(0, 4, 3), layout=Layout((0, 3, 4), (0, 1, 3)))
    assert str(non_c[0]) == "swapaxes(1, 2)"
    assert not non_c[0].mixes_axes and non_c[0].view == Known(True)

    # Empty array reshapes are views, so `zero_copy=True` must not drop candidates via `_view_bound`.
    all_empty = sr.synthesize_adapter((0, 3, 4), expect=(0, 2, 6))
    zc_empty = sr.synthesize_adapter((0, 3, 4), expect=(0, 2, 6), zero_copy=True)
    assert all_empty and zc_empty == all_empty
    assert all(a.view == Known(True) and a.mixes_axes for a in zc_empty)

    # Unit axes alongside a zero axis.
    assert str(sr.synthesize_adapter((0, 3), expect=(0, 1, 3))[0]) == "expand_dims(1)"
    assert str(sr.synthesize_adapter((0, 1, 3), expect=(0, 3))[0]) == "squeeze(1)"

    # Mismatched / unsound zero cases stay mixed or refused.
    assert sr.synthesize_adapter(("A", 3, 4), expect=(0, 4, 3)) == ()
    assert adapters._refine((0, 3), (0, 0), None) is None
    assert adapters._refine((0,), (3,), None) is None
    assert all(a.mixes_axes for a in sr.synthesize_adapter((0, 3, 4), expect=(0, 5, 7)))
    assert all(a.mixes_axes for a in sr.synthesize_adapter((0, 3), expect=(0, 0)))
    assert str(sr.synthesize_adapter((0, 3), expect=(0,))[0]) == "reshape((0,))"


def test_adapter_preserves_split_and_equal_axis_order() -> None:
    """Issue #471: prefer preserving split-piece and equal-axis order over a cheaper axis move."""
    image = sr.synthesize_adapter(("B", "H*W", "C"), expect=("B", "C", "H", "W"))
    assert [str(a) for a in image[:2]] == [
        "reshape((B, H, W, C)); moveaxis(3, 1)",
        "reshape((B, W, H, C)); swapaxes(1, 3)",
    ]
    x = np.arange(2 * 3 * 5 * 7).reshape(2, 3 * 5, 7)
    sizes = {"B": 2, "H": 3, "W": 5, "C": 7}
    assert np.array_equal(_execute(image[0], x, sizes), x.reshape(2, 3, 5, 7).transpose(0, 3, 1, 2))

    concrete = sr.synthesize_adapter(("B", 12, "C"), expect=("B", "C", 3, 4))
    assert [str(a) for a in concrete[:2]] == [
        "reshape((B, 3, 4, C)); moveaxis(3, 1)",
        "reshape((B, 4, 3, C)); swapaxes(1, 3)",
    ]
    xc = np.arange(2 * 12 * 5).reshape(2, 12, 5)
    assert np.array_equal(_execute(concrete[0], xc, {"B": 2, "C": 5}), xc.reshape(2, 3, 4, 5).transpose(0, 3, 1, 2))

    square_sym = sr.synthesize_adapter(("B", "H*H", "C"), expect=("B", "C", "H", "H"))
    assert [str(a) for a in square_sym[:2]] == [
        "reshape((B, H, H, C)); moveaxis(3, 1)",
        "reshape((B, H, H, C)); swapaxes(1, 3)",
    ]

    square_lit = sr.synthesize_adapter(("B", 4, "C"), expect=("B", "C", 2, 2))
    assert [str(a) for a in square_lit[:2]] == [
        "reshape((B, 2, 2, C)); moveaxis(3, 1)",
        "reshape((B, 2, 2, C)); swapaxes(1, 3)",
    ]
    xl = np.arange(2 * 4 * 5).reshape(2, 4, 5)
    assert np.array_equal(_execute(square_lit[0], xl, {"B": 2, "C": 5}), xl.reshape(2, 2, 2, 5).transpose(0, 3, 1, 2))

    sep_eq = sr.synthesize_adapter(("B", "H", "H", "C"), expect=("B", "C", "H", "H"))
    assert [str(a) for a in sep_eq[:2]] == [
        "moveaxis(3, 1)",
        "swapaxes(1, 3)",
    ]

    fact_eq = sr.synthesize_adapter(("B", "H", "W", "C"), expect=("B", "C", "H", "W"), facts=sr.Facts().equal("H", "W"))
    assert [str(a) for a in fact_eq[:2]] == [
        "moveaxis(3, 1)",
        "swapaxes(1, 3)",
    ]

    # Zero-copy still ranks ahead of order inversions when memory contiguity demands it.
    regroup = sr.synthesize_adapter((3, 4), expect=(2, 6))
    assert regroup[0].zero_copy is True and regroup[0].mixes_axes
    f_like = Layout(("B", "D", "H"), ("D*H", 1, "D"))
    contig = sr.synthesize_adapter(("B", "D", "H"), expect=("B", "H*D"), layout=f_like, zero_copy=True)
    assert str(contig[0]) == "swapaxes(1, 2); reshape((B, D*H))" and contig[0].zero_copy is True


def test_adapter_stores_inversions_and_preserves_hash_equality_repr_and_pickle() -> None:
    """`Adapter._inversions` matches `_axis_inversions` without leaking into public equality, hashing, or repr."""
    found = sr.synthesize_adapter(("B", "H*W", "C"), expect=("B", "C", "H", "W"))
    assert len(found) >= 2
    assert found[0]._inversions == 0
    assert found[1]._inversions == 1
    source = sr.as_shape(("B", "H*W", "C"))
    for adapter in found:
        assert adapter._inversions == adapters._axis_inversions(adapter.steps, source)
        restored = pickle.loads(pickle.dumps(adapter))
        assert restored == adapter and hash(restored) == hash(adapter)
        assert restored._inversions == adapter._inversions
        rebuilt = Adapter(
            adapter.steps, adapter.result, adapter.view, adapter.guard, adapter.complete, adapter.mixes_axes
        )
        assert rebuilt == adapter and hash(rebuilt) == hash(adapter)
        assert "_inversions" not in repr(adapter)


def test_synthesize_adapter_prove_view_false() -> None:
    """Issue #504: `prove_view=False` skips view proofs for non-identity pipelines while keeping validation."""
    numpy_lib = sr.library("numpy")
    jax_lib = sr.library("jax")

    # Default `prove_view=True` still proves views and copies.
    proven_view = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))[0]
    assert proven_view.view == Known(True) and proven_view.guard == TRUE and proven_view.complete is True
    proven_copy = sr.synthesize_adapter((2, 3, 4, 5), expect=(2, 4, 15), max_candidates=1)[0]
    assert proven_copy.view == Known(False) and proven_copy.guard == FALSE and proven_copy.complete is True

    for call in (sr.synthesize_adapter, numpy_lib.synthesize_adapter, jax_lib.synthesize_adapter):
        found = call(("B", "T", "H*D"), expect=("B", "H", "T", "D"), prove_view=False)
        assert found
        assert str(found[0]) == "reshape((B, T, H, D)); swapaxes(1, 2)"
        for adapter in found:
            assert isinstance(adapter.view, Unknown)
            assert adapter.zero_copy is None
            assert adapter.guard == FALSE
            assert adapter.complete is False

        identity = call(("n", "n"), expect=("n", "n"), prove_view=False)[0]
        assert identity.steps == ()
        assert identity.view == Known(True)
        assert identity.zero_copy is True
        assert identity.guard == TRUE
        assert identity.complete is True

    # Under `prove_view=False`, `zero_copy=True` keeps non-identity pipelines because none is proven to copy.
    kept = numpy_lib.synthesize_adapter((2, 3, 4, 5), expect=(2, 4, 15), zero_copy=True, prove_view=False)
    assert kept and isinstance(kept[0].view, Unknown) and kept[0].zero_copy is None
    assert kept[0].guard == FALSE and kept[0].complete is False

    # `layout` validation still runs when `prove_view=False`.
    with pytest.raises(TypeError, match="Layout"):
        sr.synthesize_adapter(("n",), expect=("n",), layout="bad", prove_view=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="layout has shape"):
        sr.synthesize_adapter(("n",), expect=("n",), layout=sr.layout.c_order(("m",)), prove_view=False)

    # Gate rejects non-bool `prove_view` values.
    for bad in (0, 1, None, np.True_):
        for call in (sr.synthesize_adapter, numpy_lib.synthesize_adapter):
            with pytest.raises(sr.UnsupportedArgument):
                call(("n",), expect=("n",), prove_view=bad)  # type: ignore[arg-type]

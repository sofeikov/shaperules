"""Preconditions of a chain of calls (`sr.requires`), held against NumPy (#182)."""
from __future__ import annotations

import copy
import itertools
import math
import os
import pickle
import random
import string
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _dialect, chains
from shaperules._libraries import NUMPY
from shaperules.cases import FALSE, TRUE, all_of, any_of, compare, divides
from shaperules.chains import Chain, GuardParts, Path, Precondition, Ref, Step, _resolve, _step_lookup, _tidy_guard

from .test_cases import conditions

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "200")), deadline=None)
SMALL_RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "80")), deadline=None)

NUMPY_ERRORS = (ValueError, IndexError, ZeroDivisionError, np.exceptions.AxisError)

StepRunner = Callable[[dict[str | int, np.ndarray[Any, Any]]], np.ndarray[Any, Any]]


def _arr(shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    return np.zeros(shape, dtype=np.float64)


def _run_numpy(
    inputs: dict[str, tuple[str | int, ...]],
    runners: list[StepRunner],
    sizes: dict[str, int],
) -> tuple[bool, tuple[int, ...] | None]:
    env: dict[str | int, np.ndarray[Any, Any]] = {}
    for name, raw in inputs.items():
        concrete = tuple(sizes[d] if isinstance(d, str) else d for d in raw)
        env[name] = _arr(concrete)
    last: np.ndarray[Any, Any] | None = None
    for i, runner in enumerate(runners):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                last = runner(env)
        except NUMPY_ERRORS:
            return False, None
        env[i] = last
    assert last is not None
    return True, tuple(last.shape)


def _eval_compiled(text: str) -> Any:
    return compile(text, "<guard>", "eval")


def _shape_matches(real: tuple[int, ...], expect: tuple[str | int | sr.AnyDim, ...], sizes: dict[str, int]) -> bool:
    if len(real) != len(expect):
        return False
    for got, want in zip(real, expect, strict=True):
        if isinstance(want, sr.AnyDim):
            continue
        target = sizes[want] if isinstance(want, str) else want
        if got != target:
            return False
    return True


# --- Hypothesis chain generator ------------------------------------------------------------------------------
# Each runner returns what NumPy returns, a NumPy scalar where it gives one, never wrapped in `np.asarray`,
# which would make a new array where NumPy gives a scalar and hide that from the steps after it (#219).


@st.composite
def random_chain(
    draw: st.DrawFn,
) -> tuple[tuple[str, ...], dict[str, tuple[str | int, ...]], Chain, list[StepRunner]]:
    n_names = draw(st.integers(2, 4))
    names = ("a", "b", "c", "d")[:n_names]
    atom = st.sampled_from([*names, *names, 0, 1, 2, 3])
    n_inputs = draw(st.integers(2, 3))
    input_names = [f"x{i}" for i in range(n_inputs)]
    raw_inputs: dict[str, tuple[str | int, ...]] = {
        name: tuple(draw(st.lists(atom, min_size=1, max_size=3))) for name in input_names
    }
    n_steps = draw(st.integers(2, 5))
    steps: list[Step] = []
    runners: list[StepRunner] = []
    available: list[str | int] = list(input_names)

    for step_idx in range(n_steps):
        # Prefer reading the previous step often so the chain actually composes.
        def pick_ref(idx: int = step_idx) -> str | int:
            if idx > 0 and draw(st.booleans()):
                return idx - 1
            return draw(st.sampled_from(available))

        kind = draw(
            st.sampled_from([
                "broadcast",
                "where",
                "clip",
                "broadcast_to",
                "matmul",
                "dot",
                "inner",
                "vecdot",
                "concatenate",
                "stack",
                "hstack",
                "vstack",
                "reduce_max",
                "arg_reduce",
                "index_int",
                "index_slice",
                "squeeze",
                "reshape_div",
                "diff",
                "tile",
                "repeat",
                "pad",
                "partition",
                "transpose",
                "expand_dims",
            ])
        )

        if kind == "broadcast":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("broadcast", Ref(r1), Ref(r2)))
            runners.append(lambda env, r1=r1, r2=r2: _arr(np.broadcast_shapes(env[r1].shape, env[r2].shape)))
        elif kind == "where":
            r1, r2, r3 = pick_ref(), pick_ref(), pick_ref()
            steps.append(Step("where", Ref(r1), Ref(r2), Ref(r3)))
            runners.append(
                lambda env, r1=r1, r2=r2, r3=r3: np.where(env[r1].astype(bool), env[r2], env[r3])
            )
        elif kind == "clip":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("clip", Ref(r1), Ref(r2), None))
            runners.append(lambda env, r1=r1, r2=r2: np.clip(env[r1], env[r2], None))
        elif kind == "broadcast_to":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("broadcast_to", Ref(r1), Ref(r2)))
            runners.append(lambda env, r1=r1, r2=r2: np.broadcast_to(env[r1], env[r2].shape))
        elif kind == "matmul":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("matmul", Ref(r1), Ref(r2)))
            runners.append(lambda env, r1=r1, r2=r2: np.matmul(env[r1], env[r2]))
        elif kind == "dot":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("dot", Ref(r1), Ref(r2)))
            runners.append(lambda env, r1=r1, r2=r2: np.dot(env[r1], env[r2]))
        elif kind == "inner":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("inner", Ref(r1), Ref(r2)))
            runners.append(lambda env, r1=r1, r2=r2: np.inner(env[r1], env[r2]))
        elif kind == "vecdot":
            r1, r2 = pick_ref(), pick_ref()
            axis = draw(st.integers(-2, 1))
            steps.append(Step("vecdot", Ref(r1), Ref(r2), axis=axis))
            runners.append(lambda env, r1=r1, r2=r2, axis=axis: np.vecdot(env[r1], env[r2], axis=axis))
        elif kind == "concatenate":
            r1, r2 = pick_ref(), pick_ref()
            axis = draw(st.one_of(st.none(), st.integers(-2, 2)))
            steps.append(Step("concatenate", [Ref(r1), Ref(r2)], axis=axis))
            runners.append(lambda env, r1=r1, r2=r2, axis=axis: np.concatenate([env[r1], env[r2]], axis=axis))
        elif kind == "stack":
            r1, r2 = pick_ref(), pick_ref()
            axis = draw(st.integers(-2, 2))
            steps.append(Step("stack", [Ref(r1), Ref(r2)], axis=axis))
            runners.append(lambda env, r1=r1, r2=r2, axis=axis: np.stack([env[r1], env[r2]], axis=axis))
        elif kind == "hstack":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("hstack", [Ref(r1), Ref(r2)]))
            runners.append(lambda env, r1=r1, r2=r2: np.hstack([env[r1], env[r2]]))
        elif kind == "vstack":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("vstack", [Ref(r1), Ref(r2)]))
            runners.append(lambda env, r1=r1, r2=r2: np.vstack([env[r1], env[r2]]))
        elif kind == "reduce_max":
            r1 = pick_ref()
            red = draw(st.sampled_from(["max", "min", "average"]))
            axis = draw(st.one_of(st.none(), st.integers(-2, 1)))
            keepdims = draw(st.booleans())
            steps.append(Step("reduce_shape", red, Ref(r1), axis=axis, keepdims=keepdims))
            runners.append(
                lambda env, r1=r1, red=red, axis=axis, keepdims=keepdims: getattr(np, red)(
                    env[r1], axis=axis, keepdims=keepdims
                )
            )
        elif kind == "arg_reduce":
            r1 = pick_ref()
            axis = draw(st.one_of(st.none(), st.integers(-2, 1)))
            keepdims = draw(st.booleans())
            steps.append(Step("arg_reduce", Ref(r1), axis=axis, keepdims=keepdims))
            runners.append(
                lambda env, r1=r1, axis=axis, keepdims=keepdims: np.argmax(env[r1], axis=axis, keepdims=keepdims)
            )
        elif kind == "index_int":
            r1 = pick_ref()
            idx = draw(st.integers(-2, 2))
            steps.append(Step("index", Ref(r1), idx))
            runners.append(lambda env, r1=r1, idx=idx: env[r1][idx])
        elif kind == "index_slice":
            r1 = pick_ref()
            start = draw(st.sampled_from([None, 0, 1, -1]))
            stop = draw(st.sampled_from([None, 1, 2, -1]))
            step = draw(st.sampled_from([None, 1, 2]))
            sl = slice(start, stop, step)
            steps.append(Step("index", Ref(r1), sl))
            runners.append(lambda env, r1=r1, sl=sl: env[r1][sl])
        elif kind == "squeeze":
            r1 = pick_ref()
            axis = draw(st.one_of(st.none(), st.integers(-2, 1)))
            steps.append(Step("squeeze", Ref(r1), axis=axis))
            runners.append(lambda env, r1=r1, axis=axis: np.squeeze(env[r1], axis=axis))
        elif kind == "reshape_div":
            r1 = pick_ref()
            div = draw(st.integers(1, 3))
            steps.append(Step("reshape", Ref(r1), (div, -1)))
            runners.append(lambda env, r1=r1, div=div: np.reshape(env[r1], (div, -1)))
        elif kind == "diff":
            r1 = pick_ref()
            n = draw(st.integers(0, 2))
            axis = draw(st.integers(-2, 1))
            steps.append(Step("diff", Ref(r1), n=n, axis=axis))
            runners.append(lambda env, r1=r1, n=n, axis=axis: np.diff(env[r1], n=n, axis=axis))
        elif kind == "tile":
            r1 = pick_ref()
            reps = draw(st.sampled_from([(2,), (1, 2), (-1,), (0, 2)]))
            steps.append(Step("tile", Ref(r1), reps))
            runners.append(lambda env, r1=r1, reps=reps: np.tile(env[r1], reps))
        elif kind == "repeat":
            r1 = pick_ref()
            rep = draw(st.sampled_from([0, 2, -1]))
            axis = draw(st.one_of(st.none(), st.integers(-2, 1)))
            steps.append(Step("repeat", Ref(r1), rep, axis=axis))
            runners.append(lambda env, r1=r1, rep=rep, axis=axis: np.repeat(env[r1], rep, axis=axis))
        elif kind == "pad":
            r1 = pick_ref()
            width = draw(st.sampled_from([0, 1]))
            mode = draw(st.sampled_from(["constant", "edge", "reflect"]))
            steps.append(Step("pad", Ref(r1), width, mode=mode))
            runners.append(lambda env, r1=r1, width=width, mode=mode: np.pad(env[r1], width, mode=mode))
        elif kind == "partition":
            r1 = pick_ref()
            kth = draw(st.integers(-2, 2))
            axis = draw(st.one_of(st.none(), st.integers(-2, 1)))
            steps.append(Step("partition", Ref(r1), kth, axis=axis))
            runners.append(lambda env, r1=r1, kth=kth, axis=axis: np.partition(env[r1], kth, axis=axis))
        elif kind == "transpose":
            r1 = pick_ref()
            steps.append(Step("transpose", Ref(r1)))
            runners.append(lambda env, r1=r1: np.transpose(env[r1]))
        else:  # expand_dims
            r1 = pick_ref()
            axis = draw(st.integers(-2, 2))
            steps.append(Step("expand_dims", Ref(r1), axis))
            runners.append(lambda env, r1=r1, axis=axis: np.expand_dims(env[r1], axis))

        available.append(step_idx)

    return names, raw_inputs, Chain(raw_inputs, steps), runners


# --- Property tests against NumPy ----------------------------------------------------------------------------


# `_tidy_guard` dropped a part of `not X` that `A` also holds, and widened `a >= 1` to True (#227).
_TIDY_DROPPED = (
    ("a", "b"),
    {"x0": ("a", "a"), "x1": ("a",)},
    Chain(
        inputs={"x0": ("a", "a"), "x1": ("a",)},
        steps=[
            Step("index", Ref("x0"), slice(-1, 1)),
            Step("matmul", Ref(0), Ref("x0")),
            Step("arg_reduce", Ref("x0"), axis=None, keepdims=False),
            Step("reshape", Ref(0), (1, -1)),
        ],
    ),
    [
        lambda env: env["x0"][-1:1],
        lambda env: np.matmul(env[0], env["x0"]),
        lambda env: np.argmax(env["x0"], axis=None, keepdims=False),
        lambda env: np.reshape(env[0], (1, -1)),
    ],
)


@RUNS
@given(random_chain())
@example(_TIDY_DROPPED)
def test_requires_matches_numpy(
    drawn: tuple[tuple[str, ...], dict[str, tuple[str | int, ...]], Chain, list[StepRunner]],
) -> None:
    names, raw_inputs, chain, runners = drawn
    pre = sr.requires(chain)
    guard_code = _eval_compiled(str(pre.guard))
    nec_code = _eval_compiled(str(pre.necessary))
    if pre.complete:
        assert pre.guard == pre.necessary
        assert pre.open == ()
    for values in itertools.product(range(4), repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        g = pre.guard.holds(sizes)
        n = pre.necessary.holds(sizes)
        assert eval(guard_code, {}, sizes) == g, (chain, pre.guard, sizes)
        assert eval(nec_code, {}, sizes) == n, (chain, pre.necessary, sizes)
        ok, real_shape = _run_numpy(raw_inputs, runners, sizes)
        if pre.complete:
            assert g == ok, (chain, pre.guard, sizes, ok)
        else:
            if g:
                assert ok, (chain, pre.guard, sizes)
            if ok:
                assert n, (chain, pre.necessary, sizes)
        if g:
            holding = [p for p in pre.paths if p.when.holds(sizes)]
            assert holding, (chain, pre.paths, sizes)
            for p in holding:
                assert sr.substitute_shape(p.shape, sizes) == real_shape, (chain, p, sizes, real_shape)


@SMALL_RUNS
@given(random_chain(), st.data())
def test_requires_expect_matches_numpy(
    drawn: tuple[tuple[str, ...], dict[str, tuple[str | int, ...]], Chain, list[StepRunner]],
    data: st.DataObject,
) -> None:
    names, raw_inputs, chain, runners = drawn
    rank = data.draw(st.integers(0, 3))
    expect_atom = st.sampled_from([*names, 0, 1, 2, 3, sr.ANY])
    expected: tuple[str | int | sr.AnyDim, ...] = tuple(data.draw(st.lists(expect_atom, min_size=rank, max_size=rank)))
    pre = sr.requires(chain, expect=expected)
    guard_code = _eval_compiled(str(pre.guard))
    nec_code = _eval_compiled(str(pre.necessary))
    for values in itertools.product(range(4), repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        g = pre.guard.holds(sizes)
        n = pre.necessary.holds(sizes)
        assert eval(guard_code, {}, sizes) == g
        assert eval(nec_code, {}, sizes) == n
        ok, real_shape = _run_numpy(raw_inputs, runners, sizes)
        matched = ok and real_shape is not None and _shape_matches(real_shape, expected, sizes)
        if pre.complete:
            assert g == matched, (chain, expected, pre.guard, sizes, ok, real_shape)
        else:
            if g:
                assert matched, (chain, expected, pre.guard, sizes, ok, real_shape)
            if matched:
                assert n, (chain, expected, pre.necessary, sizes, ok, real_shape)


@SMALL_RUNS
@given(random_chain(), st.data())
def test_requires_with_facts_matches_numpy(
    drawn: tuple[tuple[str, ...], dict[str, tuple[str | int, ...]], Chain, list[StepRunner]],
    data: st.DataObject,
) -> None:
    names, raw_inputs, chain, runners = drawn
    base = sr.Facts()
    for name in names:
        choice = data.draw(st.sampled_from(["none", "ge1", "le2", "eq"]))
        if choice == "ge1":
            base = base.at_least(name, 1)
        elif choice == "le2":
            base = base.at_most(name, 2)
        elif choice == "eq":
            base = base.equal(name, data.draw(st.integers(0, 3)))
    pre = sr.requires(chain, facts=base)
    for values in itertools.product(range(4), repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        if not base.holds(sizes):
            continue
        ok, _ = _run_numpy(raw_inputs, runners, sizes)
        if pre.complete:
            assert pre.guard.holds(sizes) == ok, (chain, base, pre.guard, sizes, ok)
        else:
            if pre.guard.holds(sizes):
                assert ok
            if ok:
                assert pre.necessary.holds(sizes)


# --- Unit tests ----------------------------------------------------------------------------------------------


def test_mlp_example_against_numpy() -> None:
    chain = Chain(
        inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
        steps=[
            Step("matmul", Ref("x"), Ref("w")),
            Step("broadcast", Ref(0), Ref("bias")),
            Step("reduce_shape", "max", Ref(1), axis=-1),
        ],
    )
    pre = sr.requires(chain)
    assert pre.complete is True
    assert pre.open == ()
    assert pre.guard == pre.necessary
    assert str(pre.guard) == "(d == e and g >= 1 and h == 1) or (d == e and h >= 2 and (g == h or g == 1))"
    code = _eval_compiled(str(pre.guard))
    for n, d, e, h, g in itertools.product(range(4), repeat=5):
        sizes = {"n": n, "d": d, "e": e, "h": h, "g": g}
        held = pre.guard.holds(sizes)
        assert eval(code, {}, sizes) == held
        try:
            y = np.matmul(_arr((n, d)), _arr((e, h)))
            z = np.broadcast_to(y, np.broadcast_shapes(y.shape, (g,)))
            out = np.max(z, axis=-1)
            ok, real_shape = True, out.shape
        except NUMPY_ERRORS:
            ok, real_shape = False, None
        assert held == ok, sizes
        if ok:
            matching = [p for p in pre.paths if p.when.holds(sizes)]
            assert len(matching) == 1
            assert sr.substitute_shape(matching[0].shape, sizes) == real_shape


def test_two_layer_mlp_merges_paths() -> None:
    chain = Chain(
        inputs={"x": ("n", "d"), "w1": ("e", "h"), "b1": ("g",), "w2": ("h2", "o")},
        steps=[
            Step("matmul", Ref("x"), Ref("w1")),
            Step("broadcast", Ref(0), Ref("b1")),
            Step("matmul", Ref(1), Ref("w2")),
        ],
    )
    pre = sr.requires(chain)
    assert pre.complete is True
    # Both the `h == 1` and `h != 1` branches yield `(n, o)` after step 2 and merge into one Path.
    assert len(pre.paths) == 1
    assert pre.paths[0].shape == sr.shape("n", "o")


def test_facts_from_earlier_step_close_later_step() -> None:
    chain = Chain(
        inputs={"x": ("n", "m")},
        steps=[
            Step("index", Ref("x"), 0),
            Step("reduce_shape", "max", Ref("x"), axis=0),
        ],
    )
    pre = sr.requires(chain)
    assert pre.complete is True
    assert str(pre.guard) == "n >= 1"
    # Caller facts narrow the guard to TRUE.
    narrowed = sr.requires(chain, facts=sr.Facts().at_least("n", 1))
    assert narrowed.complete is True and narrowed.guard == TRUE


def test_expect_constrains_last_shape() -> None:
    chain = Chain(
        inputs={"x": ("n", "m")},
        steps=[Step("squeeze", Ref("x"))],
    )
    pre = sr.requires(chain, expect=(3,))
    assert pre.complete is True
    for n, m in itertools.product(range(4), repeat=2):
        sizes = {"n": n, "m": m}
        real = np.squeeze(_arr((n, m))).shape
        assert pre.guard.holds(sizes) == (real == (3,))

    # ANY wildcard in expect.
    any_pre = sr.requires(chain, expect=(sr.ANY,))
    assert any_pre.complete is True
    for n, m in itertools.product(range(4), repeat=2):
        sizes = {"n": n, "m": m}
        real = np.squeeze(_arr((n, m))).shape
        assert any_pre.guard.holds(sizes) == (len(real) == 1)

    # Wrong rank drops every path.
    impossible = sr.requires(Chain({"x": ("n",)}, [Step("transpose", Ref("x"))]), expect=(2, 3))
    assert impossible.complete is True and impossible.guard == FALSE and impossible.paths == ()


def test_open_paths_and_necessary() -> None:
    # A step whose rule writes no cases (symbolic divisor in reshape) leaves the path open.
    chain = Chain(
        inputs={"x": ("n", "k")},
        steps=[
            Step("index", Ref("x"), 0),
            Step("reshape", Ref(0), ("m", -1)),
        ],
    )
    pre = sr.requires(chain)
    assert pre.complete is False
    assert pre.guard == FALSE
    assert str(pre.necessary) == "n >= 1"
    assert len(pre.open) == 1 and pre.open[0].step == 1

    # Partial completeness: n == 0 finishes (k >= 1 -> (k, 0)), while n >= 1 opens at reshape((n-1, m), (k, -1)).
    mixed = Chain(
        inputs={"x": ("n", "m")},
        steps=[
            Step("index", Ref("x"), slice(1, None)),
            Step("reshape", Ref(0), ("k", -1)),
        ],
    )
    pre_mixed = sr.requires(mixed)
    assert pre_mixed.complete is False
    assert str(pre_mixed.guard) == "k >= 1 and n == 0"
    assert str(pre_mixed.necessary) == "k >= 1 or n >= 1"
    for n, m, k in itertools.product(range(4), repeat=3):
        sizes = {"n": n, "m": m, "k": k}
        try:
            _arr((n, m))[1:].reshape((k, -1))
            ok = True
        except NUMPY_ERRORS:
            ok = False
        if pre_mixed.guard.holds(sizes):
            assert ok
        if ok:
            assert pre_mixed.necessary.holds(sizes)


def test_fresh_name_from_mask_opens_unless_named() -> None:
    # Unnamed Mask(("n",)) mints fresh `k#1`: step 1's broadcast condition mentions it -> open.
    unnamed = Chain(
        inputs={"x": ("n",)},
        steps=[
            Step("index", Ref("x"), sr.Mask(("n",))),
            Step("broadcast", Ref(0), (3,)),
        ],
    )
    pre_unnamed = sr.requires(unnamed)
    assert pre_unnamed.complete is False
    assert pre_unnamed.guard == FALSE
    assert pre_unnamed.necessary == TRUE
    assert len(pre_unnamed.open) == 1 and pre_unnamed.open[0].step == 1
    assert "#" not in str(pre_unnamed.guard) and "#" not in str(pre_unnamed.necessary)

    # Named Mask(("n",), length="k") makes `k` an input name: complete!
    named = Chain(
        inputs={"x": ("n",)},
        steps=[
            Step("index", Ref("x"), sr.Mask(("n",), length="k")),
            Step("broadcast", Ref(0), (3,)),
        ],
    )
    pre_named = sr.requires(named)
    assert pre_named.complete is True
    assert str(pre_named.guard) == "k == 1 or k == 3"

    # Fresh name untouched by any condition stays complete.
    untouched = Chain(
        inputs={"x": ("n",)},
        steps=[
            Step("index", Ref("x"), sr.Mask(("n",))),
            Step("transpose", Ref(0)),
        ],
    )
    pre_untouched = sr.requires(untouched)
    assert pre_untouched.complete is True and pre_untouched.guard == TRUE

    # Fresh name constrained by expect opens at the last step.
    exp_fresh = sr.requires(untouched, expect=(3,))
    assert exp_fresh.complete is False and exp_fresh.guard == FALSE and exp_fresh.necessary == TRUE


def test_max_paths_cap() -> None:
    # squeeze of 4 names splits into 2**4 = 16 paths.
    chain = Chain(
        inputs={"x": ("a", "b", "c", "d")},
        steps=[
            Step("squeeze", Ref("x")),
            Step("broadcast", Ref(0), (3,)),
        ],
    )
    capped = sr.requires(chain, max_paths=4)
    assert capped.complete is False
    assert capped.guard == FALSE
    assert capped.necessary == TRUE
    assert len(capped.open) == 1
    assert capped.open[0].step == 0 and capped.open[0].reason == "too many cases"

    full = sr.requires(chain, max_paths=32)
    assert full.complete is True


def _transposed_pairs(names: str) -> Chain:
    return Chain({"x": tuple(names)}, [Step("transpose", Ref("x")), Step("reshape", Ref(0), (-1, 2))])


def test_a_transpose_and_a_reshape_of_five_names_is_complete() -> None:
    """Issue #323: this chain ran out of its budget after 10 s."""
    pre = sr.requires(_transposed_pairs("abcde"), no_copy=True)
    assert pre.complete and not pre.open
    for sizes in itertools.product(range(4), repeat=5):
        x = np.zeros(sizes).T
        view = x.size % 2 == 0 and (x.size == 0 or np.shares_memory(x, x.reshape(-1, 2)))
        assert pre.guard.holds(dict(zip("abcde", sizes, strict=True))) == view, sizes


@pytest.mark.parametrize(
    "shape, target, least", [("cba", ("x", "y", "z", "t", "u"), 1), ("cbac", ("y", "a+b", "2*a", "x"), 0)]
)
def test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete(
    shape: str, target: tuple[str, ...], least: int
) -> None:
    """Issue #323: these fill nearly all of the budget, and Z3 gives up on some of their comparisons."""
    chain = Chain({"x": tuple(shape)}, [Step("transpose", Ref("x")), Step("reshape", Ref(0), target)])
    pre = sr.requires(chain, no_copy=True)
    assert pre.complete and not pre.open
    names = sorted({*shape, *"".join(target)} & set(string.ascii_lowercase))
    for sizes in itertools.product(range(least, 3), repeat=len(names)):
        at = dict(zip(names, sizes, strict=True))
        x = np.zeros([at[name] for name in shape]).T
        to = cast(tuple[int, ...], sr.substitute_shape(target, at))
        view = x.size == math.prod(to) and (x.size == 0 or np.shares_memory(x, x.reshape(to)))
        assert pre.guard.holds(at) == view, at


def test_an_open_path_says_that_the_layout_cases_ran_out() -> None:
    """Issue #323: it gave the reason of the shape rule, that the elements must divide by 2."""
    pre = sr.requires(_transposed_pairs("abcdef"), no_copy=True)
    assert not pre.complete and [(o.step, o.reason) for o in pre.open] == [(1, "too many layout cases")]
    # More paths do not help: the budget is that of one layout.
    assert sr.requires(_transposed_pairs("abcdef"), no_copy=True, max_paths=1024).open == pre.open
    with pytest.raises(ValueError, match="between 1 and 1024"):
        sr.requires(_transposed_pairs("abcdef"), no_copy=True, max_paths=1025)
    # Where a size is unknown, the reason of the shape rule is the right one.
    unknown = Chain({"x": ("a", "b")}, [Step("transpose", Ref("x")), Step("reshape", Ref(0), ("m", -1))])
    assert [o.reason for o in sr.requires(unknown, no_copy=True).open] == ["reshape: a*b elements must divide by m"]


def _layers(count: int, residual: bool = False) -> Chain:
    """`x = x @ w + b`, or `x = x + (x @ w + b)`, again and again. Every size has a name of its own."""
    inputs: dict[str, tuple[str, ...]] = {"x": ("n", "d")}
    steps: list[Step] = []
    last = Ref("x")
    for i in range(count):
        inputs[f"w{i}"], inputs[f"b{i}"] = (f"p{i}", f"q{i}"), (f"g{i}",)
        start = last
        for rule, other in (("matmul", f"w{i}"), ("broadcast", f"b{i}")):
            steps.append(Step(rule, last, Ref(other)))
            last = Ref(len(steps) - 1)
        if residual:
            steps.append(Step("broadcast", start, last))
            last = Ref(len(steps) - 1)
    return Chain(inputs, steps)


@pytest.mark.parametrize("no_copy", [False, True])
def test_the_guard_of_a_stack_of_layers_grows_with_the_layers(no_copy: bool) -> None:
    # Two paths meet at each product. Written once for each of them, the condition of the layers before would double:
    # the guard of 16 layers had 6 million characters.
    guards = {}
    for count in (8, 16, 24):
        pre = sr.requires(_layers(count), no_copy=no_copy)
        assert pre.complete and len(pre.paths) == 2 and pre.necessary == pre.guard
        guards[count] = str(pre.guard)
        # Checked at each count, since a guard that doubles would fill the memory at the last one.
        assert len(guards[count]) < 190 * count
    assert len(guards[24]) - len(guards[16]) < 1.1 * (len(guards[16]) - len(guards[8]))


@pytest.mark.parametrize("residual", [False, True])
def test_the_guard_of_two_layers_is_exact(residual: bool) -> None:
    chain = _layers(2, residual)
    pre = sr.requires(chain)
    assert pre.complete
    guard = _eval_compiled(str(pre.guard))
    runners: list[StepRunner] = []
    for step in chain.steps:
        one, two = (arg.to for arg in step.args)
        run = np.matmul if step.rule == "matmul" else np.add
        runners.append(lambda env, run=run, one=one, two=two: run(env[one], env[two]))
    names = pre.guard.names()
    assert len(names) == 7
    for values in itertools.product(range(3), repeat=len(names)):
        sizes = {"n": 2, **dict(zip(names, values, strict=True))}
        inputs = {name: sr.substitute_shape(given, sizes) for name, given in chain.inputs.items()}
        ran, shape = _run_numpy(inputs, runners, sizes)
        assert eval(guard, {}, sizes) == pre.guard.holds(sizes) == ran, sizes
        assert [sr.substitute_shape(path.shape, sizes) for path in pre.paths if path.when.holds(sizes)] == [shape] * ran


def test_too_many_comparisons_leave_the_paths_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chains, "_PATH_LENGTH", 1)
    chain = _layers(4, residual=True)
    short = sr.requires(chain)
    assert not short.complete and short.guard == FALSE and short.paths == ()
    assert {(one.step, one.reason) for one in short.open} == {(10, "too many comparisons")}
    full = sr.requires(chain, max_paths=1024)
    assert full.complete
    names = full.guard.names()
    for name, other in itertools.product(names, names):
        for size in (0, 1, 3):
            sizes = {**dict.fromkeys(names, 1), name: size, other: size}
            assert short.necessary.holds(sizes) or not full.guard.holds(sizes)
    assert short.necessary.holds(dict.fromkeys(names, 3))


def test_a_small_max_paths_does_not_lower_the_limit_on_comparisons(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = _layers(4, residual=True)
    whole = sr.requires(chain)
    # The paths of this chain hold 342 comparisons at most: over 2 for each of 16 paths, below 2 for each of 256.
    monkeypatch.setattr(chains, "_PATH_LENGTH", 2)
    assert whole.complete and sr.requires(chain, max_paths=16) == whole
    monkeypatch.setattr(chains, "_PATH_LENGTH", 1)
    assert not sr.requires(chain, max_paths=16).complete


def test_always_refuses_and_always_runs() -> None:
    bad = Chain(inputs={"x": (2, 3), "w": (4, 5)}, steps=[Step("matmul", Ref("x"), Ref("w"))])
    pre_bad = sr.requires(bad)
    assert pre_bad == Precondition(guard=FALSE, necessary=FALSE, paths=(), open=(), complete=True)

    good = Chain(inputs={"x": ("n", "m")}, steps=[Step("transpose", Ref("x")), Step("expand_dims", Ref(0), 0)])
    pre_good = sr.requires(good)
    assert pre_good.complete is True and pre_good.guard == TRUE and pre_good.necessary == TRUE
    assert pre_good.paths == (Path(TRUE, sr.shape(1, "m", "n")),)


def test_guard_tidying_rewrites() -> None:
    a, b, x = compare("a", "==", 1), compare("b", "==", 2), compare("n", "==", 1)
    # (A and X) or (A and ~X and B) -> (A and X) or (A and B)
    raw = any_of(all_of(a, x), all_of(a, ~x, b))
    tidied = _tidy_guard(raw)
    assert str(tidied) == "(a == 1 and b == 2) or (a == 1 and n == 1)"
    # A or (A and B) -> A
    assert _tidy_guard(any_of(a, all_of(a, b))) == a
    # n == 0 and n >= 1 cancel cleanly.
    zero_split = any_of(all_of(a, compare("n", "==", 0)), all_of(a, compare("n", ">=", 1)))
    assert _tidy_guard(zero_split) == a
    # AnyOf opposite (g == 1 or g == h) vs (g != 1 and g != h).
    g_ok = any_of(compare("g", "==", 1), compare("g", "==", "h"))
    g_bad = ~g_ok
    assert _tidy_guard(any_of(all_of(a, g_ok), all_of(a, g_bad))) == a
    # `not (n >= 3 or n == 0)` is `n <= 2 and n >= 1`, and `A` holds `n >= 1` too: dropping that widens the guard to
    # True, where it is `n >= 1` (#227).
    shared = any_of(
        all_of(any_of(compare("n", ">=", 3), compare("n", "==", 0)), compare("n", ">=", 1)),
        all_of(compare("n", ">=", 1), compare("n", "<=", 2)),
    )
    assert not _tidy_guard(shared).holds({"n": 0})
    assert all(_tidy_guard(shared).holds({"n": n}) for n in range(1, 6))


def test_dialect_requires() -> None:
    # JAX clamps an integer index out of range: x[5] needs n >= 1 under JAX vs n >= 6 under NumPy.
    idx_chain = Chain(inputs={"x": ("n", 4)}, steps=[Step("index", Ref("x"), 5)])
    np_pre = sr.library("numpy").requires(idx_chain)
    jax_pre = sr.library("jax").requires(idx_chain)
    assert np_pre == sr.requires(idx_chain)
    assert str(np_pre.guard) == "n >= 6"
    assert str(jax_pre.guard) == "n >= 1"

    # torch squeeze with an axis ignores a size other than 1 where NumPy raises.
    sq_chain = Chain(inputs={"x": ("n", 3)}, steps=[Step("squeeze", Ref("x"), 0)])
    assert str(sr.requires(sq_chain).guard) == "n == 1"
    torch_pre = sr.library("torch").requires(sq_chain)
    assert torch_pre.complete is True and torch_pre.guard == TRUE

    # An unheld rule on a custom Dialect opens the path at that step.
    small_dialect = _dialect.Dialect(NUMPY, held=_dialect.PLAIN | {"matmul"})
    chain = Chain(
        inputs={"x": ("n", "d"), "w": ("e", "h")},
        steps=[Step("matmul", Ref("x"), Ref("w")), Step("transpose", Ref(0))],
    )
    pre = small_dialect.requires(chain)
    assert pre.complete is False
    assert pre.guard == FALSE
    assert str(pre.necessary) == "d == e"
    assert len(pre.open) == 1 and pre.open[0].step == 1 and "transpose" in pre.open[0].reason

    # Dialect limits (max_axes) refuse a step past the limit.
    limited = sr.library("numpy", max_axes=2)
    too_deep = Chain(inputs={"x": ("n", "m")}, steps=[Step("expand_dims", Ref("x"), 0)])
    assert limited.requires(too_deep).guard == FALSE


def test_chain_types_pickle_and_validate() -> None:
    chain = Chain(
        inputs={"x": ("n", "d"), "w": ("e", "h")},
        steps=[Step("matmul", Ref("x"), Ref("w")), Step("reduce_shape", "max", Ref(0), axis=-1)],
    )
    again = pickle.loads(pickle.dumps(chain))
    assert again == chain
    assert sr.requires(again) == sr.requires(chain)

    with pytest.raises(TypeError):
        Ref(True)
    with pytest.raises(TypeError):
        Ref(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Ref(-1)
    with pytest.raises(TypeError):
        Step(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Step("matmul", Ref("x"), Ref("w"), facts=sr.Facts())
    with pytest.raises(ValueError):
        Chain({"x": ("n",)}, [])
    with pytest.raises(ValueError):
        Chain({"x": ("n",)}, [Step("not_a_rule", Ref("x"))])
    with pytest.raises(ValueError):
        Chain({"x": ("n",)}, [Step("transpose", Ref("missing"))])
    with pytest.raises(ValueError):
        Chain({"x": ("n",)}, [Step("transpose", Ref(0))])
    with pytest.raises(ValueError):
        Chain({"x": ("n",)}, [Step("transpose", Ref("x")), Step("transpose", Ref(2))])
    with pytest.raises(ValueError):
        sr.requires(chain, max_paths=0)
    with pytest.raises(TypeError):
        sr.requires(chain, facts=3)  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.requires("not a chain")  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.requires(chain, max_paths=True)


# --- GuardParts (#183) ---------------------------------------------------------------------------------------


def _rebuilt_holds(parts: GuardParts, sizes: dict[str, int]) -> bool:
    for group in parts.same:
        if len({sizes[name] for name in group}) != 1:
            return False
    for name, formula in parts.solved.items():
        target = formula if isinstance(formula, int) else sr.forms.evaluate(formula, sizes)
        if sizes[name] != target:
            return False
    if not parts.bounds.holds(sizes):
        return False
    for div in parts.divides:
        if not div.holds(sizes):
            return False
    return parts.other.holds(sizes)


def _check_parts_invariants(parts: GuardParts) -> None:
    seen: set[str] = set()
    for group in parts.same:
        assert len(group) >= 2
        assert not (seen & group)
        seen.update(group)
    for div in parts.divides:
        assert not div.negated
    # `solved` must be acyclic.
    for start in parts.solved:
        visited: set[str] = set()
        stack = [start]
        while stack:
            cur = stack.pop()
            formula = parts.solved.get(cur)
            if formula is None or isinstance(formula, int):
                continue
            for nxt in sr.dims.names(formula):
                assert nxt != start, f"cycle in solved: {parts.solved}"
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)


@RUNS
@given(conditions())
def test_guard_parts_rebuilds_random_conditions(condition: sr.Condition) -> None:
    parts = Path(condition, ()).parts()
    _check_parts_invariants(parts)
    for n, m, k in itertools.product(range(4), repeat=3):
        sizes = {"n": n, "m": m, "k": k}
        assert _rebuilt_holds(parts, sizes) == condition.holds(sizes), (condition, parts, sizes)

    generic = Path(condition, ()).parts(generic=True)
    _check_parts_invariants(generic)
    for n, m, k in itertools.product(range(2, 5), repeat=3):
        sizes = {"n": n, "m": m, "k": k}
        assert _rebuilt_holds(generic, sizes) == condition.holds(sizes), (condition, generic, sizes)


@SMALL_RUNS
@given(random_chain())
def test_guard_parts_rebuilds_random_chains(
    drawn: tuple[tuple[str, ...], dict[str, tuple[str | int, ...]], Chain, list[StepRunner]],
) -> None:
    names, _, chain, _ = drawn
    pre = sr.requires(chain)
    whole = pre.parts()
    whole_generic = pre.parts(generic=True)
    _check_parts_invariants(whole)
    _check_parts_invariants(whole_generic)
    for values in itertools.product(range(4), repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        assert _rebuilt_holds(whole, sizes) == pre.guard.holds(sizes)
    for values in itertools.product(range(2, 5), repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        assert _rebuilt_holds(whole_generic, sizes) == pre.guard.holds(sizes)
    for path in pre.paths:
        p = path.parts()
        pg = path.parts(generic=True)
        _check_parts_invariants(p)
        _check_parts_invariants(pg)
        for values in itertools.product(range(4), repeat=len(names)):
            sizes = dict(zip(names, values, strict=True))
            assert _rebuilt_holds(p, sizes) == path.when.holds(sizes)
        for values in itertools.product(range(2, 5), repeat=len(names)):
            sizes = dict(zip(names, values, strict=True))
            assert _rebuilt_holds(pg, sizes) == path.when.holds(sizes)


def test_guard_parts_mlp_signature_inference() -> None:
    # Unannotated MLP parameters get one fresh axis name each: x:(x0, x1), w:(w0, w1), bias:(b0,).
    chain = Chain(
        inputs={"x": ("x0", "x1"), "w": ("w0", "w1"), "bias": ("b0",)},
        steps=[
            Step("matmul", Ref("x"), Ref("w")),
            Step("broadcast", Ref(0), Ref("bias")),
            Step("reduce_shape", "max", Ref(1), axis=-1),
        ],
    )
    pre = sr.requires(chain)
    # Exact parts common to every path: x1 == w0 holds everywhere, while the w1==1 vs w1>=2 split stays in `other`.
    common = pre.parts()
    assert common.same == (frozenset({"w0", "x1"}),)
    assert common.solved == {}
    assert common.bounds == sr.Facts()
    assert common.divides == ()
    assert common.other != TRUE

    # Generic reading drops `b0 == 1` and the `w1 == 1` branch: x1 == w0 and b0 == w1, with w1 >= 2.
    generic = pre.paths[0].parts(generic=True)
    assert generic.same == (frozenset({"b0", "w1"}), frozenset({"w0", "x1"}))
    assert generic.solved == {}
    assert generic.bounds == sr.Facts().at_least("w1", 2)
    assert generic.divides == ()
    assert generic.other == TRUE
    assert pre.parts(generic=True) == generic


def test_guard_parts_fields_and_edge_cases() -> None:
    # Transitive `same`, `solved` formulas and ints, `bounds`, `divides`, and `other`.
    cond = all_of(
        compare("x1", "==", "w0"),
        compare("w0", "==", "k"),
        compare("b", "==", "2*c"),
        compare("p", "==", 3),
        compare("n", ">=", 1),
        compare("m", "<=", "n"),
        divides("a", 4),
        ~divides("q", 2),
        compare("r", "!=", 1),
        compare("2*u", "==", "3*v"),
    )
    parts = Path(cond, ()).parts()
    assert parts.same == (frozenset({"k", "w0", "x1"}),)
    assert dict(parts.solved) == {"b": sr.dim("2*c"), "p": 3}
    assert parts.bounds == sr.Facts().at_least("n", 1).at_most("m", "n")
    assert parts.divides == (divides("a", 4),)
    assert parts.other == all_of(~divides("q", 2), compare("r", "!=", 1), compare("2*u", "==", "3*v"))

    # Symmetric `a == b` vs `b == a` factored across an "or".
    sym_or = any_of(
        all_of(compare("a", "==", "b"), compare("n", "==", 2)),
        all_of(compare("b", "==", "a"), compare("n", "==", 3)),
    )
    sym_parts = Path(sym_or, ()).parts()
    assert sym_parts.same == (frozenset({"a", "b"}),)
    assert sym_parts.other == any_of(compare("n", "==", 2), compare("n", "==", 3))

    # Duplicate / non-overwriting solved equations keep both faithfully.
    two_eq = all_of(compare("b", "==", "2*c"), compare("b", "==", "3*d"))
    two_parts = Path(two_eq, ()).parts()
    assert dict(two_parts.solved) == {"b": sr.dim("2*c")}
    assert two_parts.other == compare("b", "==", "3*d")

    # TRUE, FALSE, and contradictory bounds.
    assert Path(TRUE, ()).parts() == GuardParts((), {}, sr.Facts(), (), TRUE)
    assert Path(FALSE, ()).parts() == GuardParts((), {}, sr.Facts(), (), FALSE)
    contra = all_of(compare("n", "<=", "m"), compare("m", "<=", "n - 1"))
    assert Path(contra, ()).parts().other == FALSE

    # Pickling and read-only `solved`.
    again = pickle.loads(pickle.dumps(parts))
    assert again == parts
    with pytest.raises(TypeError):
        parts.solved["z"] = 1  # type: ignore[index]


# --- no_copy=True (#184) -------------------------------------------------------------------------------------


@st.composite
def random_view_chain(
    draw: st.DrawFn,
) -> tuple[
    tuple[str, ...],
    dict[str, tuple[str | int, ...]],
    Chain,
    list[tuple[bool, StepRunner]],
]:
    """A chain mixing view ops, C-order ops, and at least one reshape/ravel, paired with NumPy runners."""
    n_names = draw(st.integers(2, 3))
    names = ("a", "b", "c")[:n_names]
    atom = st.sampled_from([*names, *names, 0, 1, 2, 3])
    raw_inputs: dict[str, tuple[str | int, ...]] = {
        "x0": tuple(draw(st.lists(atom, min_size=1, max_size=3))),
        "x1": tuple(draw(st.lists(atom, min_size=1, max_size=3))),
    }
    n_steps = draw(st.integers(2, 4))
    steps: list[Step] = []
    runners: list[tuple[bool, StepRunner]] = []
    available: list[str | int] = ["x0", "x1"]

    for step_idx in range(n_steps):
        def pick_ref(idx: int = step_idx) -> str | int:
            if idx > 0 and draw(st.booleans()):
                return idx - 1
            return draw(st.sampled_from(available))

        # Ensure the last step is a reshape or ravel so no_copy is actually exercised.
        if step_idx == n_steps - 1:
            kind = draw(st.sampled_from(["reshape_flat", "reshape_div", "ravel"]))
        else:
            kind = draw(
                st.sampled_from([
                    "transpose",
                    "swapaxes",
                    "expand_dims",
                    "squeeze",
                    "index_slice",
                    "index_int",
                    "broadcast",
                    "matmul",
                    "reshape_flat",
                    "ravel",
                ])
            )

        if kind == "transpose":
            r1 = pick_ref()
            steps.append(Step("transpose", Ref(r1)))
            runners.append((False, lambda env, r1=r1: np.transpose(env[r1])))
        elif kind == "swapaxes":
            r1 = pick_ref()
            a1, a2 = draw(st.integers(-2, 1)), draw(st.integers(-2, 1))
            steps.append(Step("swapaxes", Ref(r1), a1, a2))
            runners.append((False, lambda env, r1=r1, a1=a1, a2=a2: np.swapaxes(env[r1], a1, a2)))
        elif kind == "expand_dims":
            r1 = pick_ref()
            axis = draw(st.integers(-2, 2))
            steps.append(Step("expand_dims", Ref(r1), axis))
            runners.append((False, lambda env, r1=r1, axis=axis: np.expand_dims(env[r1], axis)))
        elif kind == "squeeze":
            r1 = pick_ref()
            axis = draw(st.one_of(st.none(), st.integers(-2, 1)))
            steps.append(Step("squeeze", Ref(r1), axis=axis))
            runners.append((False, lambda env, r1=r1, axis=axis: np.squeeze(env[r1], axis=axis)))
        elif kind == "index_slice":
            r1 = pick_ref()
            start = draw(st.sampled_from([None, 0, 1, -1]))
            stop = draw(st.sampled_from([None, 1, 2, -1]))
            step = draw(st.sampled_from([None, 1, 2, -1]))
            sl = slice(start, stop, step)
            steps.append(Step("index", Ref(r1), sl))
            runners.append((False, lambda env, r1=r1, sl=sl: env[r1][sl]))
        elif kind == "index_int":
            r1 = pick_ref()
            idx = draw(st.integers(-2, 2))
            steps.append(Step("index", Ref(r1), idx))
            runners.append((False, lambda env, r1=r1, idx=idx: env[r1][idx]))
        elif kind == "broadcast":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("broadcast", Ref(r1), Ref(r2)))
            runners.append((False, lambda env, r1=r1, r2=r2: _arr(np.broadcast_shapes(env[r1].shape, env[r2].shape))))
        elif kind == "matmul":
            r1, r2 = pick_ref(), pick_ref()
            steps.append(Step("matmul", Ref(r1), Ref(r2)))
            runners.append((False, lambda env, r1=r1, r2=r2: np.matmul(env[r1], env[r2])))
        elif kind == "reshape_flat":
            r1 = pick_ref()
            steps.append(Step("reshape", Ref(r1), (-1,)))
            runners.append((True, lambda env, r1=r1: np.reshape(env[r1], (-1,))))
        elif kind == "reshape_div":
            r1 = pick_ref()
            div = draw(st.integers(1, 3))
            steps.append(Step("reshape", Ref(r1), (div, -1)))
            runners.append((True, lambda env, r1=r1, div=div: np.reshape(env[r1], (div, -1))))
        else:  # ravel
            r1 = pick_ref()
            steps.append(Step("ravel", Ref(r1)))
            runners.append((True, lambda env, r1=r1: np.ravel(env[r1])))

        available.append(step_idx)

    return names, raw_inputs, Chain(raw_inputs, steps), runners


def _run_numpy_no_copy(
    inputs: dict[str, tuple[str | int, ...]],
    steps: tuple[Step, ...],
    runners: list[tuple[bool, StepRunner]],
    sizes: dict[str, int],
) -> tuple[bool, tuple[int, ...] | None]:
    env: dict[str | int, np.ndarray[Any, Any]] = {}
    for name, raw in inputs.items():
        concrete = tuple(sizes[d] if isinstance(d, str) else d for d in raw)
        env[name] = np.arange(int(np.prod(concrete)), dtype=np.int64).reshape(concrete)
    last: np.ndarray[Any, Any] | None = None
    for i, (step, (check_view, runner)) in enumerate(zip(steps, runners, strict=True)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out = runner(env)
        except NUMPY_ERRORS:
            return False, None
        if check_view and out.size > 0:
            src_ref = step.args[0]
            assert isinstance(src_ref, Ref)
            if not np.shares_memory(out, env[src_ref.to]):
                return False, None
        env[i] = out
        last = out
    assert last is not None
    return True, tuple(last.shape)


# The same as `_TIDY_DROPPED`, under `no_copy`: `x0[0]` raises at `a = 0` (#227).
_TIDY_DROPPED_NO_COPY = (
    ("a", "b"),
    {"x0": ("a",), "x1": ("a",)},
    Chain(
        inputs={"x0": ("a",), "x1": ("a",)},
        steps=[Step("index", Ref("x0"), slice(-1, 1)), Step("index", Ref("x0"), 0), Step("reshape", Ref(0), (-1,))],
    ),
    [
        (False, lambda env: env["x0"][-1:1]),
        (False, lambda env: env["x0"][0]),
        (True, lambda env: np.reshape(env[0], (-1,))),
    ],
)

# `matmul` of a transposed operand is not in C order, so the `reshape` after it copies at `a >= 2` (#230).
_MATMUL_NOT_C_ORDER = (
    ("a", "b"),
    {"x0": ("a",), "x1": ("a", "a", "a")},
    Chain(
        inputs={"x0": ("a",), "x1": ("a", "a", "a")},
        steps=[
            Step("transpose", Ref("x1")),
            Step("expand_dims", Ref(0), 2),
            Step("matmul", Ref(1), Ref("x0")),
            Step("reshape", Ref(2), (-1,)),
        ],
    ),
    [
        (False, lambda env: np.transpose(env["x1"])),
        (False, lambda env: np.expand_dims(env[0], 2)),
        (False, lambda env: np.matmul(env[1], env["x0"])),
        (True, lambda env: np.reshape(env[2], (-1,))),
    ],
)




def _unlaid_merged(third: Step, run: StepRunner) -> tuple[Any, ...]:
    """Two paths of `matmul`'s cases, of different shapes and one unknown layout, merged into one (#235)."""
    inputs: dict[str, tuple[str | int, ...]] = {"x0": ("a", "b"), "x1": ("a",)}
    steps = [Step("swapaxes", Ref("x0"), 0, 1), Step("matmul", Ref(0), Ref(0)), third, Step("reshape", Ref(2), (-1,))]
    runners: list[tuple[bool, StepRunner]] = [
        (False, lambda env: np.swapaxes(env["x0"], 0, 1)),
        (False, lambda env: np.matmul(env[0], env[0])),
        (False, run),
        (True, lambda env: np.reshape(env[2], (-1,))),
    ]
    return ("a", "b"), inputs, Chain(inputs=inputs, steps=steps), runners


@SMALL_RUNS
@given(random_view_chain())
@example(_TIDY_DROPPED_NO_COPY)
@example(_MATMUL_NOT_C_ORDER)
@example(_unlaid_merged(Step("transpose", Ref(1)), lambda env: np.transpose(env[1])))
@example(_unlaid_merged(Step("swapaxes", Ref(1), 0, 0), lambda env: np.swapaxes(env[1], 0, 0)))
def test_requires_no_copy_matches_numpy(
    drawn: tuple[tuple[str, ...], dict[str, tuple[str | int, ...]], Chain, list[tuple[bool, StepRunner]]],
) -> None:
    names, raw_inputs, chain, runners = drawn
    pre = sr.requires(chain, no_copy=True)
    guard_code = _eval_compiled(str(pre.guard))
    nec_code = _eval_compiled(str(pre.necessary))
    for values in itertools.product(range(4), repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        g = pre.guard.holds(sizes)
        n = pre.necessary.holds(sizes)
        assert eval(guard_code, {}, sizes) == g
        assert eval(nec_code, {}, sizes) == n
        ok, real_shape = _run_numpy_no_copy(raw_inputs, chain.steps, runners, sizes)
        if pre.complete:
            assert g == ok, (chain, pre.guard, sizes, ok)
        else:
            if g:
                assert ok, (chain, pre.guard, sizes)
            if ok:
                assert n, (chain, pre.necessary, sizes)
        if g:
            holding = [p for p in pre.paths if p.when.holds(sizes)]
            assert holding
            for p in holding:
                assert sr.substitute_shape(p.shape, sizes) == real_shape


@pytest.mark.parametrize(
    ("inputs", "steps", "runner", "copies"),
    [
        # `x @ x` of 1-d `x` is a NumPy scalar at every size, which `reshape` copies.
        ({"x": ("a",)}, [Step("matmul", Ref("x"), Ref("x")), Step("reshape", Ref(0), (-1,))],
         lambda x: (x @ x, lambda r: np.reshape(r, (-1,))), True),
        ({"x": ("a",)}, [Step("vecdot", Ref("x"), Ref("x")), Step("ravel", Ref(0))],
         lambda x: (np.vecdot(x, x), np.ravel), True),
        # `transpose` of a scalar is the scalar.
        ({"x": ("a",)}, [Step("dot", Ref("x"), Ref("x")), Step("transpose", Ref(0)), Step("ravel", Ref(1))],
         lambda x: (np.transpose(np.dot(x, x)), np.ravel), True),
        # So it is where the operand is given by its name.
        ({"x": ("a",)}, [Step("dot", Ref("x"), Ref("x")), Step("transpose", shape=Ref(0)), Step("ravel", Ref(1))],
         lambda x: (np.transpose(np.dot(x, x)), np.ravel), True),
        ({"x": ("a", "b")}, [Step("reduce", Ref("x")), Step("reshape", Ref(0), (1,))],
         lambda x: (np.sum(x), lambda r: np.reshape(r, (1,))), True),
        # An index that takes every axis with an integer gives a scalar; with `...` it gives a view.
        ({"x": ("a", "b")}, [Step("index", Ref("x"), (0, 0)), Step("ravel", Ref(0))],
         lambda x: (x[0, 0], np.ravel), True),
        ({"x": ("a", "b")}, [Step("index", Ref("x"), (0, 0, Ellipsis)), Step("ravel", Ref(0))],
         lambda x: (x[0, 0, ...], np.ravel), False),
        # `expand_dims` of a scalar is a new array, whose own buffer `ravel` keeps.
        ({"x": ("a",)}, [Step("matmul", Ref("x"), Ref("x")), Step("expand_dims", Ref(0), 0), Step("ravel", Ref(1))],
         lambda x: (np.expand_dims(x @ x, 0), np.ravel), False),
        # A product of 2-d arrays is an array.
        ({"x": ("a", "a")}, [Step("matmul", Ref("x"), Ref("x")), Step("ravel", Ref(0))],
         lambda x: (x @ x, np.ravel), False),
    ],
)
def test_requires_no_copy_numpy_scalars(
    inputs: dict[str, tuple[str, ...]], steps: list[Step], runner: Callable[[Any], Any], copies: bool
) -> None:
    """NumPy gives a scalar, not an array, for some results with no axes, and `reshape` or `ravel` of one copies."""
    pre = sr.requires(Chain(inputs=inputs, steps=steps), no_copy=True)
    assert pre.complete
    for a, b in itertools.product(range(1, 4), repeat=2):
        sizes = {"a": a, "b": b}
        shape = tuple(sizes[d] for d in inputs["x"])
        before, last = runner(np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape))
        kept = np.shares_memory(last(before), before)
        assert kept is not copies
        assert pre.guard.holds(sizes) is not copies, (steps, sizes, pre.guard)


@pytest.mark.parametrize(("shape", "steps"), [
    # `y` with `y` is `y + y`, in the order of `y`, and a view of it given by its name keeps that.
    (("a", "a"), [
        Step("transpose", Ref("x")), Step("broadcast", Ref(0), Ref(0)), Step("expand_dims", shape=Ref(1), axis=0),
    ]),
    # `x + x` of arrays with no axes is a NumPy scalar.
    ((), [Step("broadcast", Ref("x"), Ref("x"))]),
])
def test_requires_no_copy_leaves_open_what_may_copy(shape: tuple[str, ...], steps: list[Step]) -> None:
    pre = sr.requires(Chain({"x": shape}, [*steps, Step("reshape", Ref(len(steps) - 1), (-1,))]), no_copy=True)
    assert not pre.complete and pre.necessary == TRUE
    x = np.zeros((2,) * len(shape))
    y = np.expand_dims(x.T + x.T, 0) if shape else x + x
    assert not np.shares_memory(y, np.reshape(y, (-1,)))
    assert not pre.guard.holds({"a": 2})


_REDUCED_WITH_KEEPDIMS = [
    (name, axis, keepdims)
    for name in sr.reduce_shape_names() for axis in (None, ()) for keepdims in (False, True)
    if not (name in ("argmax", "argmin", "nanargmax", "nanargmin") and axis == ())
]


def _reduced(name: str, axis: Any, keepdims: bool) -> Callable[[Any], Any]:
    middle = (0.5,) if name.endswith("ile") else ()
    return lambda x: getattr(np, name)(x, *middle, axis=axis, keepdims=keepdims)


_NO_AXES: list[tuple[Step, Callable[[Any], Any]]] = [
    *((Step("reduce_shape", name, Ref("x"), axis, kept), _reduced(name, axis, kept))
      for name, axis, kept in _REDUCED_WITH_KEEPDIMS),
    (Step("reduce_shape", name="median", shape=Ref("x"), keepdims=True), _reduced("median", None, True)),
    (Step("reduce", Ref("x"), None, True), _reduced("sum", None, True)),
    (Step("reduce", Ref("x"), None, True), _reduced("nanmedian", None, True)),
    (Step("reduce", Ref("x"), keepdims=True, needs_elements=True), _reduced("max", None, True)),
    (Step("arg_reduce", Ref("x"), None, True), _reduced("argmax", None, True)),
    (Step("broadcast", Ref("x"), Ref("x")), lambda x: x + x),
    (Step("broadcast_to", Ref("x"), ()), lambda x: np.broadcast_to(x, ())),
    (Step("clip", Ref("x"), None, Ref("x")), lambda x: np.clip(x, None, x)),
    (Step("diff", Ref("x"), 0), lambda x: np.diff(x, 0)),
    (Step("diff", shape=Ref("x"), n=0), lambda x: np.diff(x, n=0)),
    (Step("dot", Ref("x"), Ref("x")), lambda x: np.dot(x, x)),
    (Step("expand_dims", Ref("x"), ()), lambda x: np.expand_dims(x, ())),
    (Step("index", Ref("x"), ()), lambda x: x[()]),
    (Step("index", Ref("x"), Ellipsis), lambda x: x[...]),
    (Step("inner", Ref("x"), Ref("x")), lambda x: np.inner(x, x)),
    (Step("like", Ref("x")), np.zeros_like),
    (Step("moveaxis", Ref("x"), (), ()), lambda x: np.moveaxis(x, (), ())),
    (Step("pad", Ref("x"), 1), lambda x: np.pad(x, 1)),
    (Step("searchsorted", (3,), Ref("x")), lambda x: np.searchsorted(np.ones(3), x)),
    (Step("squeeze", Ref("x")), np.squeeze),
    (Step("tensordot", Ref("x"), Ref("x"), 0), lambda x: np.tensordot(x, x, 0)),
    (Step("tile", Ref("x"), ()), lambda x: np.tile(x, ())),
    (Step("transpose", Ref("x")), np.transpose),
    (Step("where", Ref("x"), Ref("x"), Ref("x")), lambda x: np.where(x, x, x)),
]
"""A call of each rule whose result has no axes where its operand has none, and what NumPy runs for it."""


@pytest.mark.parametrize(("step", "call"), _NO_AXES, ids=lambda value: str(value.rule) if type(value) is Step else "")
@pytest.mark.parametrize("scalar", [False, True])
def test_requires_no_copy_knows_which_results_with_no_axes_are_scalars(
    step: Step, call: Callable[[Any], Any], scalar: bool
) -> None:
    """`ravel` copies a NumPy scalar and keeps the buffer of an array with no axes (#301)."""
    x: Any = np.float64(1) if scalar else np.array(1.0)
    before = call(x)
    assert np.shape(before) == ()
    kept = isinstance(before, np.ndarray) and np.shares_memory(before, np.ravel(before))
    chain = Chain({"x": ()}, [step, Step("ravel", Ref(0))])
    if scalar:
        def of_scalar(value: Any) -> Any:
            return Ref(0) if isinstance(value, Ref) else value

        after = Step(step.rule, *map(of_scalar, step.args), **{k: of_scalar(v) for k, v in step.kwargs.items()})
        chain = Chain({"x": ("n",)}, [Step("matmul", Ref("x"), Ref("x")), after, Step("ravel", Ref(1))])
    pre = sr.requires(chain, no_copy=True)
    assert pre.guard == (TRUE if kept and pre.complete else FALSE)
    assert pre.necessary == (TRUE if kept or not pre.complete else FALSE)
    # Left open: `reduce` and `broadcast`, which stand for more than one call, and what differs with NumPy's version.
    name = step.kwargs.get("name", step.args[0] if step.args else None)
    keepdims = True in (*step.args[3:], step.kwargs.get("keepdims"))
    differs = step.rule == "reduce_shape" and keepdims and str(name).endswith(("median", "ile"))
    stands_for_more = step.rule == "broadcast" or (step.rule == "reduce" and "needs_elements" not in step.kwargs)
    assert pre.complete is not (differs or stands_for_more)


@pytest.mark.parametrize("scalar", [
    Step("broadcast", Ref("x"), Ref("x")), Step("reduce_shape", "median", Ref("x"), keepdims=True),
])
@pytest.mark.parametrize(("view", "shape", "last"), [
    (Step("expand_dims", Ref(0), 0), (1,), True),
    (Step("index", Ref(0), None), (1,), True),
    (Step("index", Ref(0), Ellipsis), (), True),
    (Step("transpose", Ref(0)), (), None),
    (Step("moveaxis", Ref(0), (), ()), (), None),
    (Step("squeeze", Ref(0)), (), None),
    (Step("diff", Ref(0), 0), (), None),
    (Step("index", Ref(0), ()), (), False),
])
def test_requires_no_copy_of_a_view_of_what_may_be_a_scalar(
    scalar: Step, view: Step, shape: tuple[int, ...], last: bool | None
) -> None:
    """No view of it calls `reshape` or `ravel`. `last` says whether a `ravel` of the view keeps a buffer, if known."""
    pre = sr.requires(Chain({"x": ()}, [scalar, view]), no_copy=True)
    assert (pre.guard, pre.complete, [path.shape for path in pre.paths]) == (TRUE, True, [shape])
    then = sr.requires(Chain({"x": ()}, [scalar, view, Step("ravel", Ref(1))]), no_copy=True)
    assert then.complete is (last is not None)
    assert then.guard == (TRUE if last else FALSE)
    assert then.necessary == (FALSE if last is False else TRUE)


_CUT = (Ellipsis, slice(0, 0))
_SUM = Step("reduce", Ref(1), -1)
_JOIN = Step("vstack", [Ref(2), Ref("y"), Ref("y")])


@pytest.mark.parametrize(("inputs", "steps", "run"), [
    # The strides of the array cut to nothing are those of `x` with its axes swapped, and the sum follows them.
    ({"x": (3, 2, 4)}, [Step("swapaxes", Ref("x"), 0, 1), Step("index", Ref(0), _CUT), _SUM],
     lambda x: np.swapaxes(x, 0, 1)[..., 0:0].sum(-1)),
    ({"x": (3, 2, 6, 4), "w": (0, 5)},
     [Step("swapaxes", Ref("x"), 0, 1), Step("index", Ref(0), _CUT), Step("matmul", Ref(1), Ref("w"))],
     lambda x, w: np.swapaxes(x, 0, 1)[..., 0:0] @ w),
    # A `reshape` to the same shape keeps the strides.
    ({"x": (3, 2, 4)},
     [Step("index", Ref("x"), _CUT), Step("swapaxes", Ref(0), 0, 1), Step("reshape", Ref(1), (2, 3, 0)),
      Step("reduce", Ref(2), -1)],
     lambda x: np.reshape(np.swapaxes(x[..., 0:0], 0, 1), (2, 3, 0)).sum(-1)),
    # A `reshape` to another shape gives strides that are not 0, where a new array has strides of 0.
    ({"x": (3, 2, 0)}, [Step("reshape", Ref("x"), (2, 3, 0)), Step("swapaxes", Ref(0), 0, 1), _SUM],
     lambda x: np.swapaxes(np.reshape(x, (2, 3, 0)), 0, 1).sum(-1)),
    # So does one with a -1, also where the shape stays the same.
    ({"x": (3, 2, 4)},
     [Step("index", Ref("x"), _CUT), Step("swapaxes", Ref(0), 0, 1), Step("reshape", Ref(1), (2, 3, -1)),
      Step("swapaxes", Ref(2), 0, 1), Step("reduce", Ref(3), -1)],
     lambda x: np.swapaxes(np.reshape(np.swapaxes(x[..., 0:0], 0, 1), (2, 3, -1)), 0, 1).sum(-1)),
    ({"x": (3, 2, 0)},
     [Step("swapaxes", Ref("x"), 0, 1), Step("reshape", Ref(0), newshape=(2, 3, -1)), Step("swapaxes", Ref(1), 0, 1),
      Step("reduce", Ref(2), -1)],
     lambda x: np.swapaxes(np.reshape(np.swapaxes(x, 0, 1), (2, 3, -1)), 0, 1).sum(-1)),
    # `numpy.expand_dims` is a `reshape`.
    ({"x": (3, 2, 4)},
     [Step("index", Ref("x"), _CUT), Step("swapaxes", Ref(0), 0, 1), Step("expand_dims", Ref(1), 0),
      Step("swapaxes", Ref(2), 1, 2), Step("reduce", Ref(3), -1)],
     lambda x: np.swapaxes(np.expand_dims(np.swapaxes(x[..., 0:0], 0, 1), 0), 1, 2).sum(-1)),
    ({"x": ("n", 3, 5)},
     [Step("swapaxes", Ref("x"), 1, 2), Step("expand_dims", Ref(0), 0), Step("swapaxes", Ref(1), 2, 3),
      Step("reduce", Ref(2), 1)],
     lambda x: np.swapaxes(np.expand_dims(np.swapaxes(x, 1, 2), 0), 2, 3).sum(1)),
    # The strides (0, 0, 1) of `c_order((3, 2, 0))` stay the same when the axes are swapped, those of an array need not.
    ({"x": sr.layout.c_order((3, 2, 0))}, [Step("swapaxes", Ref("x"), 0, 1), Step("reduce", Ref(0), -1)],
     lambda x: np.swapaxes(np.reshape(x, (2, 3, 0)).reshape(3, 2, 0), 0, 1).sum(-1)),
    # The layout has the strides (15, 5, 1) of C order for `(0, 3, 5)`; the array NumPy gives there has not.
    ({"x": ("n", 3, 5)},
     [Step("swapaxes", Ref("x"), 1, 2), Step("reshape", Ref(0), ("n", 1, 5, 3)), Step("swapaxes", Ref(1), 2, 3),
      Step("reduce", Ref(2), 0)],
     lambda x: np.swapaxes(np.reshape(np.swapaxes(x, 1, 2), (len(x), 1, 5, 3)), 2, 3).sum(0)),
    # Cut to nothing where `k` is at least the size of the axis.
    ({"x": ("n", 2, 4)},
     [Step("swapaxes", Ref("x"), 0, 1), Step("index", Ref(0), (Ellipsis, slice(sr.dim("k"), None))), _SUM],
     lambda x: np.swapaxes(x, 0, 1)[..., 4:].sum(-1)),
    # A `reshape` to the same shape keeps the strides (4, 1), also of an array in C order. A new array has (1, 1).
    ({"x": (3, 4), "y": (1, 3)},
     [Step("index", Ref("x"), _CUT), Step("reshape", Ref(0), (3, 0)), Step("transpose", Ref(1)), _JOIN],
     lambda x, y: np.vstack([np.reshape(x[..., 0:0], (3, 0)).T, y, y])),
    ({"x": ("a", 4), "y": (1, "a")},
     [Step("index", Ref("x"), _CUT), Step("reshape", Ref(0), ("a", 0)), Step("transpose", Ref(1)), _JOIN],
     lambda x, y: np.vstack([np.reshape(x[..., 0:0], (len(x), 0)).T, y, y])),
    # The new shape is the old one at some sizes only.
    ({"x": ("a", 4), "y": (1, "b")},
     [Step("index", Ref("x"), _CUT), Step("reshape", Ref(0), ("b", 0)), Step("transpose", Ref(1)), _JOIN],
     lambda x, y: np.vstack([np.reshape(x[..., 0:0], (y.shape[1], 0)).T, y, y])),
    ({"x": (3, 4), "y": (1, 3)},
     [Step("index", Ref("x"), _CUT), Step("expand_dims", Ref(0), ()), Step("transpose", Ref(1)), _JOIN],
     lambda x, y: np.vstack([np.expand_dims(x[..., 0:0], ()).T, y, y])),
    # A slice with a step that leaves nothing keeps the stride of its axis, here 1 and not 2.
    ({"x": sr.layout.f_order((2, 3, 1)), "y": (1, 1, 3)},
     [Step("index", Ref("x"), slice(0, 0)), Step("swapaxes", Ref(0), 1, 2), Step("index", Ref(1), slice(None, None, 2)),
      _JOIN],
     lambda x, y: np.vstack([np.swapaxes(np.asfortranarray(x)[0:0], 1, 2)[::2], y, y])),
    ({"x": (3, 2, 1), "y": (1, 3, 2)},
     [Step("index", Ref("x"), _CUT), Step("transpose", Ref(0), (2, 0, 1)), Step("index", Ref(1), slice(None, None, 2)),
      _JOIN],
     lambda x, y: np.vstack([np.transpose(x[..., 0:0], (2, 0, 1))[::2], y, y])),
    # The strides (4, 2) of an array cut to nothing stay where a case then gives `a` a size.
    ({"x": sr.Layout(("a", 3, 2), (12, 4, 2)), "y": (1, "3*a")},
     [Step("reshape", Ref("x"), (3, "a", 2)), Step("reshape", Ref(0), ("3*a", 2)), Step("index", Ref(1), _CUT),
      Step("transpose", Ref(2)), Step("vstack", [Ref(3), Ref("y"), Ref("y")])],
     lambda x, y: np.vstack([np.zeros((len(x), 3, 4))[..., ::2].reshape(3 * len(x), 2)[..., 0:0].T, y, y])),
    # The layout of the sum of two arrays not in C order is not known, and a cut and a `reshape` do not make it known.
    ({"x": (4, 3, 5)},
     [Step("swapaxes", Ref("x"), 1, 2), Step("broadcast", Ref(0), Ref(0)), Step("index", Ref(1), slice(0, 0)),
      Step("reshape", Ref(2), (0, 5, 3)), Step("reduce", Ref(3), 0)],
     lambda x: np.reshape((np.swapaxes(x, 1, 2) + np.swapaxes(x, 1, 2))[0:0], (0, 5, 3)).sum(0)),
])
def test_requires_no_copy_follows_the_strides_of_an_array_with_no_elements(
    inputs: dict[str, Any], steps: list[Step], run: Callable[..., Any]
) -> None:
    """A reduction or a product over an axis of size 0 has elements, and NumPy orders them by the operand's strides."""
    sizes = {"n": 3 if steps[-1].args[1:] == (-1,) else 0, "k": 4, "a": 3, "b": 3}
    chain = Chain(inputs, [*steps, Step("reshape", Ref(len(steps) - 1), (-1,))])
    made = run(*(np.zeros(sr.substitute_shape(shape, sizes)) for shape in chain.inputs.values()))
    assert made.size and not np.shares_memory(made, np.reshape(made, (-1,)))
    pre = sr.requires(chain, no_copy=True)
    assert not pre.guard.holds(sizes) and pre.necessary.holds(sizes)


@pytest.mark.parametrize(("inputs", "steps", "run"), [
    ({"x": (3, 2, 0)}, [Step("reduce", Ref("x"), -1)], lambda x: x.sum(-1)),
    ({"x": sr.layout.c_order((3, 2, 0))}, [Step("reduce", Ref("x"), -1)], lambda x: x.sum(-1)),
    ({"x": (3, 2, 4)}, [Step("index", Ref("x"), _CUT), Step("reduce", Ref(0), -1)], lambda x: x[..., 0:0].sum(-1)),
    ({"x": (3, "b", 4)}, [Step("index", Ref("x"), _CUT), Step("reduce", Ref(0), -1)], lambda x: x[..., 0:0].sum(-1)),
    # `expand_dims` and a `reshape` to another shape give an array with no elements new strides, in C order.
    ({"x": (3, 2, 4)},
     [Step("index", Ref("x"), _CUT), Step("swapaxes", Ref(0), 0, 1), Step("expand_dims", Ref(1), 0),
      Step("reduce", Ref(2), -1)],
     lambda x: np.expand_dims(np.swapaxes(x[..., 0:0], 0, 1), 0).sum(-1)),
    ({"x": (3, 2, 4)},
     [Step("index", Ref("x"), _CUT), Step("swapaxes", Ref(0), 0, 1), Step("reshape", Ref(1), (3, 2, 0)),
      Step("reduce", Ref(2), -1)],
     lambda x: np.reshape(np.swapaxes(x[..., 0:0], 0, 1), (3, 2, 0)).sum(-1)),
    ({"x": ("a", "b", "c")},
     [Step("swapaxes", Ref("x"), 0, 1), Step("swapaxes", Ref(0), 0, 1), _SUM],
     lambda x: np.swapaxes(np.swapaxes(x, 0, 1), 0, 1).sum(-1)),
    ({"x": ("a", "b", "c")},
     [Step("reshape", Ref("x"), ("a*b", 1, "c")), Step("transpose", Ref(0), (2, 0, 1)), Step("squeeze", Ref(1), 2),
      Step("index", Ref(2), (slice(None), None)), Step("moveaxis", Ref(3), 0, 2), Step("broadcast", Ref(4))],
     lambda x: np.moveaxis(np.squeeze(np.transpose(
         np.reshape(x, (x.shape[0] * x.shape[1], 1, x.shape[2])), (2, 0, 1)), 2)[:, None], 0, 2) + 1),
])
def test_requires_no_copy_knows_c_order_where_sizes_may_be_0(
    inputs: dict[str, Any], steps: list[Step], run: Callable[..., Any]
) -> None:
    """Strides in C order give a result in C order, whether the array has elements or not."""
    chain = Chain(inputs, [*steps, Step("reshape", Ref(len(steps) - 1), (-1,))])
    pre = sr.requires(chain, no_copy=True)
    assert pre.complete and pre.guard == TRUE
    for values in itertools.product((0, 2, 3), repeat=3):
        made = run(np.zeros(sr.substitute_shape(chain.inputs["x"], dict(zip("abc", values, strict=True)))))
        assert not made.size or np.shares_memory(made, np.reshape(made, (-1,)))


@pytest.mark.parametrize("axis", [0, 1, 2, 3])
@pytest.mark.parametrize("build_facts", [
    lambda name: sr.Facts().equal(name, 1),
    lambda name: sr.Facts().at_least(name, 1).at_most(name, 1),
    lambda name: sr.Facts().equal(name, "k").equal("k", 1),
    lambda name: sr.Facts().at_least(name, 1).at_most(name, 2).not_equal(name, 2),
])
def test_requires_no_copy_unit_axis_fact_matches_literal_one(
    axis: int, build_facts: Callable[[str], sr.Facts]
) -> None:
    """A fact pinning an axis to 1 gives the same proof and guard as a literal 1 in the shape (#359)."""
    names = ("b", "c", "h", "w")
    pinned = names[axis]
    literal_shape = tuple(1 if i == axis else name for i, name in enumerate(names))
    steps = [Step("broadcast", Ref("x"), Ref("x")), Step("reshape", Ref(0), ("b", -1))]
    literal_steps = [Step("broadcast", Ref("x"), Ref("x")), Step("reshape", Ref(0), (1 if axis == 0 else "b", -1))]
    by_fact = sr.requires(Chain({"x": names}, steps), facts=build_facts(pinned), no_copy=True)
    by_literal = sr.requires(Chain({"x": literal_shape}, literal_steps), no_copy=True)
    assert by_fact.complete is True
    assert by_literal.complete is True
    assert by_fact.open == ()
    assert by_fact.guard == by_literal.guard
    # Cross-check against NumPy on small sizes including 0s.
    for other in itertools.product((0, 1, 2), repeat=3):
        sizes = dict(zip([n for i, n in enumerate(names) if i != axis], other, strict=True))
        sizes[pinned] = 1
        x = np.zeros(tuple(sizes[n] for n in names))
        if sizes["b"] == 0:
            assert not by_fact.guard.holds(sizes)
            continue
        assert by_fact.guard.holds(sizes)
        np.reshape(x + x, (sizes["b"], x[0].size), copy=False)


def test_requires_no_copy_unit_axis_fact_small_and_other_rules() -> None:
    """Unit-axis facts preserve C-order proofs for ravel, where, cumulative, concatenate, and sum (#359)."""
    c_one = sr.Facts().equal("c", 1)
    small = Chain({"x": ("n", "c")}, [Step("broadcast", Ref("x"), Ref("x")), Step("ravel", Ref(0))])
    small_pre = sr.requires(small, facts=c_one, no_copy=True)
    assert small_pre.complete is True and small_pre.guard == TRUE
    assert chains._c_laid(chains._in_c_order(("n", "c")), c_one) is True
    for n in range(4):
        x = np.zeros((n, 1))
        np.reshape(x + x, (-1,), copy=False)

    names = ("b", "c", "h", "w")
    literal_names = ("b", 1, "h", "w")
    for op, run in (
        (Step("where", Ref("x"), Ref("x"), Ref("x")), lambda x: np.where(x, x, x)),
        (Step("cumulative", Ref("x"), axis=0), lambda x: np.cumsum(x, axis=0)),
        (Step("concatenate", [Ref("x"), Ref("x")], axis=0), lambda x: np.concatenate([x, x], axis=0)),
        (Step("reduce_shape", "sum", Ref("x"), axis=-1), lambda x: np.sum(x, axis=-1)),
    ):
        for tail in (Step("reshape", Ref(0), ("b", -1)), Step("ravel", Ref(0))):
            by_fact = sr.requires(Chain({"x": names}, [op, tail]), facts=c_one, no_copy=True)
            by_literal = sr.requires(Chain({"x": literal_names}, [op, tail]), no_copy=True)
            assert by_fact.complete is True and by_fact.open == ()
            assert by_fact.guard == by_literal.guard
            for b, h, w in itertools.product((0, 1, 2), repeat=3):
                out = run(np.zeros((b, 1, h, w)))
                if tail.rule == "ravel":
                    assert by_fact.guard.holds({"b": b, "c": 1, "h": h, "w": w})
                    np.reshape(out, (-1,), copy=False)
                elif b >= 1:
                    assert by_fact.guard.holds({"b": b, "c": 1, "h": h, "w": w})
                    np.reshape(out, (b, -1), copy=False)
                else:
                    assert not by_fact.guard.holds({"b": b, "c": 1, "h": h, "w": w})

    # `sum` over the last axis with w == 1 also hits `_c_laid` before `reshape(("b", -1))`.
    w_one = sr.Facts().equal("w", 1)
    sum_last = [Step("reduce_shape", "sum", Ref("x"), axis=-1), Step("reshape", Ref(0), ("b", -1))]
    assert sr.requires(Chain({"x": names}, sum_last), facts=w_one, no_copy=True).guard == sr.requires(
        Chain({"x": ("b", "c", "h", 1)}, sum_last), no_copy=True
    ).guard


def test_c_laid_drops_zero_and_non_constant_facts_when_empty_possible() -> None:
    """When a size may be 0, `_c_laid` keeps positive integer pins and drops 0 and non-constant facts (#359)."""
    b, c, h = sr.dim("b"), sr.dim("c"), sr.dim("h")
    # `b*c == c` holds only when `c == 0`; `c == 0` must not be kept in `known`.
    zero_only = chains._Laid(sr.layout.Layout((b, c), (sr.dims.mul(b, c), 1)))
    assert chains._c_laid(zero_only, sr.Facts().equal("c", 0)) is False
    # `c == 2` is a positive constant pin, so it acts like a literal 2 even when `b` and `h` may be 0.
    pos_pin = chains._Laid(sr.layout.Layout((b, c, h), (sr.dims.mul(c, h), h, 1)))
    assert chains._c_laid(pos_pin, sr.Facts().equal("c", 2)) is True
    # A non-constant pin `b == h` is not kept when sizes may be 0.
    sym_stride = chains._Laid(sr.layout.Layout((b, h), (b, 1)))
    assert chains._c_laid(sym_stride, sr.Facts().equal("b", "h")) is False
    # A fresh name pinned to 1 is also preserved cleanly.
    fresh_c = sr.fresh("c")
    fresh_laid = chains._in_c_order((b, fresh_c, h))
    assert chains._c_laid(fresh_laid, sr.Facts().equal(fresh_c, 1)) is True


@pytest.mark.parametrize(("shape", "steps", "run"), [
    ((3, 2, 0), [Step("broadcast", Ref(0), Ref(0))], lambda x: x + x),
    (("a", 2, 0), [Step("broadcast", Ref(0), Ref(0))], lambda x: x + x),
    ((3, 2, 0), [Step("concatenate", [Ref(0), Ref(0)], 0)], lambda x: np.concatenate([x, x], 0)),
    ((3, 2, 4), [Step("index", Ref(0), _CUT), Step("broadcast", Ref(1), Ref(1))], lambda x: x[..., 0:0] + 1),
    ((3, 2, 0), [Step("broadcast_to", Ref(0), (4, 2, 3, 0))], lambda x: np.broadcast_to(x, (4, 2, 3, 0))),
])
def test_requires_no_copy_of_an_unknown_layout_with_no_elements(
    shape: tuple[Any, ...], steps: list[Step], run: Callable[[Any], Any]
) -> None:
    """NumPy always gives a view of an array with no elements, so its layout need not be known."""
    def base(array: Any) -> Any:
        return array if array.base is None else base(array.base)

    x = np.zeros(sr.substitute_shape(shape, {"a": 3}))
    made = run(np.swapaxes(x, 0, 1))
    before = [Step("swapaxes", Ref("x"), 0, 1), *steps]
    for step, viewed in (
        (Step("ravel", Ref(len(steps))), np.ravel(made)),
        (Step("reshape", Ref(len(steps)), (-1,)), np.reshape(made, (-1,))),
        (Step("reshape", Ref(len(steps)), (0, 7)), np.reshape(made, (0, 7))),
    ):
        assert base(viewed) is base(made)
        pre = sr.requires(Chain({"x": shape}, [*before, step]), no_copy=True)
        assert (pre.guard, pre.complete, [path.shape for path in pre.paths]) == (TRUE, True, [viewed.shape])
    # The shape is still checked.
    pre = sr.requires(Chain({"x": shape}, [*before, Step("reshape", Ref(len(steps)), (7,))]), no_copy=True)
    assert (pre.guard, pre.complete) == (FALSE, True)


def test_requires_no_copy_examples_and_errors() -> None:
    # Transposed matrix flattened: without no_copy always runs; with no_copy needs m <= 1 or n <= 1.
    t_flat = Chain(
        inputs={"x": ("n", "m")},
        steps=[Step("transpose", Ref("x")), Step("reshape", Ref(0), (-1,))],
    )
    assert sr.requires(t_flat).guard == TRUE
    nc = sr.requires(t_flat, no_copy=True)
    assert nc.complete is True
    for n in range(4):
        for m in range(4):
            base = np.arange(n * m, dtype=np.int64).reshape(n, m)
            out = base.T.reshape(-1)
            assert nc.guard.holds({"n": n, "m": m}) == (out.size == 0 or np.shares_memory(out, base))

    # Every other element of a 1-d array: reshape(-1) is a view, while ravel() copies unless length <= 1.
    evens_reshape = Chain(
        inputs={"x": ("n",)},
        steps=[Step("index", Ref("x"), slice(None, None, 2)), Step("reshape", Ref(0), (-1,))],
    )
    evens_ravel = Chain(
        inputs={"x": ("n",)},
        steps=[Step("index", Ref("x"), slice(None, None, 2)), Step("ravel", Ref(0))],
    )
    assert sr.requires(evens_reshape, no_copy=True).guard == TRUE
    rv_nc = sr.requires(evens_ravel, no_copy=True)
    assert rv_nc.complete is True
    for n in range(6):
        base = np.arange(n, dtype=np.int64)
        out = base[::2].ravel()
        assert rv_nc.guard.holds({"n": n}) == (out.size == 0 or np.shares_memory(out, base))

    # Non-C-order input layout given via `layouts=` or directly in `inputs=`.
    f_lay = sr.layout.f_order(("n", "m"))
    c_from_kw = Chain(inputs={"x": ("n", "m")}, steps=[Step("ravel", Ref("x"))], layouts={"x": f_lay})
    c_from_in = Chain(inputs={"x": f_lay}, steps=[Step("ravel", Ref("x"))])
    assert c_from_kw == c_from_in
    assert pickle.loads(pickle.dumps(c_from_kw)) == c_from_kw
    f_pre = sr.requires(c_from_kw, no_copy=True)
    assert f_pre.complete is True
    for n in range(4):
        for m in range(4):
            base = np.asfortranarray(np.arange(n * m, dtype=np.int64).reshape(n, m))
            out = base.ravel()
            assert f_pre.guard.holds({"n": n, "m": m}) == (out.size == 0 or np.shares_memory(out, base))

    # no_copy=True works on NumPy Dialect, and raises ValueError on JAX and torch.
    assert sr.library("numpy").requires(t_flat, no_copy=True) == nc
    for lib in ("jax", "torch"):
        with pytest.raises(ValueError, match="numpy"):
            sr.library(lib).requires(t_flat, no_copy=True)

    # Chain layout validation.
    with pytest.raises(ValueError):
        Chain({"x": ("n", "m")}, [Step("ravel", Ref("x"))], layouts={"missing": f_lay})
    with pytest.raises(ValueError):
        Chain({"x": ("n",)}, [Step("ravel", Ref("x"))], layouts={"x": f_lay})
    with pytest.raises(TypeError):
        Chain({"x": ("n", "m")}, [Step("ravel", Ref("x"))], layouts={"x": (1, 2)})  # type: ignore[dict-item]


def _orders(shape: tuple[int, ...]) -> list[np.ndarray[Any, Any]]:
    """Index arrays of zeros of `shape`: in C order, in F order, reversed, and strided."""
    return [
        np.zeros(shape, np.intp), np.zeros(shape, np.intp, order="F"),
        np.zeros(shape[::-1], np.intp).T[tuple(slice(None, None, -1) for _ in shape)],
        np.zeros(tuple(2 * n for n in shape), np.intp)[tuple(slice(None, None, 2) for _ in shape)],
    ]


_IDS = sr.IntArray(("t", "b"))
_ANY_IDS = "b == 1 or t == 1"


@pytest.mark.parametrize(("shape", "key", "low", "guard"), [
    # The index arrays take every axis: the result is laid out like them.
    (("n",), _IDS, 1, _ANY_IDS),
    (("n", "d"), (_IDS, 0), 1, _ANY_IDS),
    (("n", "d"), (_IDS, _IDS), 1, _ANY_IDS),
    (("n", "d"), (_IDS, [0]), 1, _ANY_IDS),
    (("n", "d"), (sr.IntArray(("b",)), _IDS), 1, _ANY_IDS),
    # So it is where the axes left hold one element.
    (("n",), (None, _IDS), 1, _ANY_IDS),
    (("n",), (_IDS, Ellipsis), 1, _ANY_IDS),
    (("n", 1), _IDS, 1, _ANY_IDS),
    (("n", "d"), (_IDS, slice(0, 1)), 1, _ANY_IDS),
    (("n", "d"), (_IDS, slice(0, 1), None), 1, _ANY_IDS),
    (("n", "d"), _IDS, 1, "d != 1 or b == 1 or t == 1"),
    (("n", 1, "d"), (_IDS, slice(None), _IDS), 1, _ANY_IDS),
    (("n", "d", "n"), (None, _IDS, slice(None), _IDS), 1, "d != 1 or b == 1 or t == 1"),
    # These are in C order for every order of the index arrays.
    (("n", "d"), _IDS, 2, "True"),
    (("n", 3), (None, _IDS), 1, "True"),
    (("n", "d", "n"), (_IDS, slice(None), _IDS), 2, "True"),
    (("n",), sr.IntArray(("t",)), 1, "True"),
    (("n",), sr.IntArray(("t", 1)), 1, "True"),
    (("n",), sr.IntArray((1, "t", 1)), 1, "True"),
    (("n", "d"), (sr.IntArray(("t", 1)), sr.IntArray(("b",))), 1, "True"),
    (("n", "d"), (sr.IntArray(("b",)), sr.IntArray(("t", 1))), 1, "True"),
    (("n", "d"), (sr.Mask(("n",), 1), sr.IntArray(("t",))), 1, "True"),
])
def test_requires_no_copy_holds_for_every_order_of_the_index_arrays(
    shape: tuple[Any, ...], key: Any, low: int, guard: str
) -> None:
    """NumPy lays out `x[ids]` like `ids` where the axes left hold one element, and in C order elsewhere (#350)."""
    facts = sr.Facts()
    for name in ("n", "d", "t", "b"):
        facts = facts.at_least(name, low)
    steps = [Step("index", Ref("x"), key), Step("reshape", Ref(0), (-1,))]
    pre = sr.requires(Chain({"x": shape}, steps), facts=facts, no_copy=True)
    assert pre.complete == (guard == "True")
    copied = False
    for n, d, t, b in itertools.product(range(low, 4), repeat=4):
        sizes = {"n": n, "d": d, "t": t, "b": b}
        assert pre.guard.holds(sizes) == eval(guard, {}, sizes), (pre.guard, sizes)
        items = key if isinstance(key, tuple) else (key,)
        choices: list[list[Any]] = [
            _orders(cast("tuple[int, ...]", sr.substitute_shape(item.shape, sizes))) if isinstance(item, sr.IntArray)
            else [np.arange(n) == 0] if isinstance(item, sr.Mask) else [item]
            for item in items
        ]
        x = np.zeros(sr.substitute_shape(sr.shape(*shape), sizes))
        for chosen in itertools.product(*choices):
            picked = x[chosen]
            kept = np.shares_memory(picked, picked.reshape(-1))
            assert kept or not pre.guard.holds(sizes), (sizes, picked.strides)
            copied = copied or not kept
    # Each open path has an order of the index arrays that copies.
    assert copied == (not pre.complete)


@pytest.mark.parametrize("shape", [("t", "b"), ("t", -1), ("t", 1, "b")])
def test_a_reshape_that_joins_no_axes_is_a_view_for_every_order(shape: tuple[Any, ...]) -> None:
    facts = sr.Facts().at_least("n", 1).at_least("t", 1).at_least("b", 1)
    steps = [Step("index", Ref("x"), _IDS), Step("reshape", Ref(0), shape)]
    pre = sr.requires(Chain({"x": ("n",)}, steps), facts=facts, no_copy=True)
    assert (pre.guard, pre.complete) == (TRUE, True)
    for ids in _orders((2, 3)):
        picked = np.zeros(1)[ids]
        assert np.shares_memory(picked, picked.reshape([{"t": 2, "b": 3}.get(size, size) for size in shape]))
    # The first step leaves the order unknown still.
    steps.append(Step("reshape", Ref(1), (-1,)))
    assert not sr.requires(Chain({"x": ("n",)}, steps), facts=facts, no_copy=True).complete


@pytest.mark.parametrize(("ids", "shape"), [
    (("t", "b", "k"), ("t", "b", "k")),
    (("t", "b", "k"), ("t", "b", "k", 1)),
    (("t", "b", "k"), ("t", "b", 1, "k")),
    (("t", "b", "k"), (1, "t", "b", "k")),
    (("t", "b", "k"), ("t", "b", -1)),
    (("t", "b", 4), ("t", 1, "b", 2, 2)),
    (("t", 1, "b"), ("t", "b")),
])
def test_a_reshape_that_joins_no_axes_is_a_view_whichever_sizes_are_1(
    ids: tuple[Any, ...], shape: tuple[Any, ...]
) -> None:
    """The proof reads no size as 1 or not, so three axes and no facts cost it nothing."""
    steps = [Step("index", Ref("x"), sr.IntArray(ids)), Step("reshape", Ref(0), shape)]
    facts = sr.Facts().at_least("n", 1).at_least("t", 1).at_least("b", 1).at_least("k", 1)
    pre = sr.requires(Chain({"x": ("n",)}, steps), facts=facts, no_copy=True)
    assert (pre.guard, pre.complete) == (TRUE, True)
    assert sr.requires(Chain({"x": ("n",)}, steps), no_copy=True).complete
    for t, b, k in itertools.product((1, 2, 3), repeat=3):
        sizes = {"t": t, "b": b, "k": k}
        old = tuple(sizes.get(size, size) for size in ids)
        for order in itertools.permutations(range(len(old))):
            index = np.zeros([old[axis] for axis in order], np.intp).transpose(np.argsort(order))
            picked = np.zeros(1)[index]
            assert np.shares_memory(picked, picked.reshape([sizes.get(size, size) for size in shape]))
    # A lookup that such a reshape reads keeps the sizes at which its order does not matter.
    steps = [steps[0], steps[1], Step("ravel", Ref(1))]
    pre = sr.requires(Chain({"x": ("n",)}, steps), facts=facts, no_copy=True)
    assert not pre.complete and pre.guard.holds({"n": 1, "t": 1, "b": 1, "k": 1})


def test_a_reshape_that_splits_an_axis_is_a_view_where_it_divides() -> None:
    steps = [Step("index", Ref("x"), _IDS), Step("reshape", Ref(0), ("t", 2, -1))]
    facts = sr.Facts().at_least("n", 1).at_least("t", 1).at_least("b", 1)
    pre = sr.requires(Chain({"x": ("n",)}, steps), facts=facts, no_copy=True)
    assert (str(pre.guard), pre.complete) == ("b % 2 == 0", True)


@pytest.mark.parametrize(("make", "then", "run"), [
    (Step("reduce", Ref(0), axis=-1), [], lambda y: np.sum(y, axis=-1)),
    (Step("reduce", Ref(0), axis=0, keepdims=True), [], lambda y: np.sum(y, axis=0, keepdims=True)),
    (Step("reduce_shape", "median", Ref(0), axis=0), [], lambda y: np.median(y, axis=0)),
    (Step("index", Ref(0), (0, [0, 0])), [], lambda y: y[0, [0, 0]]),
    (Step("reduce", Ref(0), axis=-1), [Step("stack", [Ref(1), Ref(1)])], lambda y: np.stack([np.sum(y, axis=-1)] * 2)),
    (
        Step("reduce", Ref(0), axis=-1),
        [Step("expand_dims", Ref(1), 1), Step("broadcast", Ref("y"), Ref(2))],
        lambda y: np.zeros((3, 8)) + np.sum(y, axis=-1)[:, None],
    ),
])
def test_a_new_array_with_one_axis_is_in_c_order(make: Step, then: list[Step], run: Any) -> None:
    """NumPy packs it whatever the order of the operand, so `ravel` keeps its buffer (#350)."""
    facts = sr.Facts().at_least("n", 1).at_least("t", 1).at_least("b", 1)
    steps = [Step("index", Ref("x"), _IDS), make, *then]
    chain = Chain({"x": ("n",), "y": ("t", 8)}, [*steps, Step("ravel", Ref(len(steps) - 1))])
    pre = sr.requires(chain, facts=facts, no_copy=True)
    assert (pre.guard, pre.complete) == (TRUE, True)
    for ids in _orders((3, 2)):
        made = run(np.zeros(1)[ids])
        assert np.shares_memory(made, np.ravel(made))


def test_one_axis_that_is_not_of_a_new_array_may_be_strided() -> None:
    """`numpy.diff` for `n=0` gives its operand back, and an index by integers and slices is a view."""
    strided = np.broadcast_to(np.zeros(1), (3,))
    assert not np.shares_memory(strided, np.ravel(np.diff(strided, n=0)))
    broadcast = Step("broadcast_to", Ref("x"), (3,))
    column = sr.IntArray(())  # It may be `numpy.int64(0)`, an integer to NumPy.
    turned = Chain({"x": (2, 3)}, [Step("transpose", Ref("x")), Step("index", Ref(0), column), Step("ravel", Ref(1))])
    assert not sr.requires(turned, no_copy=True).complete
    row = np.zeros((2, 3)).T[np.int64(0)]
    assert not np.shares_memory(row, np.ravel(row))
    for step in (
        Step("diff", Ref(0), n=0), Step("diff", Ref(0), 0), Step("index", Ref(0), slice(None)),
    ):
        pre = sr.requires(Chain({"x": (1,)}, [broadcast, step, Step("ravel", Ref(1))]), no_copy=True)
        assert (pre.guard, pre.complete) == (FALSE, False)
    pre = sr.requires(Chain({"x": (1,)}, [broadcast, Step("diff", Ref(0)), Step("ravel", Ref(1))]), no_copy=True)
    assert (pre.guard, pre.complete) == (TRUE, True)


def test_lookups_joined_into_one_array_split_the_paths_once() -> None:
    """Eight lookups, each of a table of its own width: a split at each would give 256 paths."""
    count = 8
    facts = sr.Facts().at_least("b", 1).at_least("t", 1)
    for at in range(count):
        facts = facts.at_least(f"n{at}", 1).at_least(f"d{at}", 1)
    steps = [Step("index", Ref(f"x{at}"), _IDS) for at in range(count)]
    joined = [Step("concatenate", [Ref(at) for at in range(count)], axis=-1), Step("reshape", Ref(count), (-1,))]
    chain = Chain({f"x{at}": (f"n{at}", f"d{at}") for at in range(count)}, [*steps, *joined])
    pre = sr.requires(chain, facts=facts, no_copy=True)
    assert len(pre.open) == 1
    ones = {name: 1 for name in ("b", "t", *(f"{kind}{at}" for kind in "nd" for at in range(count)))}
    assert pre.guard.holds(ones) and pre.guard.holds({**ones, "b": 2})
    assert not pre.guard.holds({**ones, "b": 2, "t": 2})
    assert not pre.guard.holds({name: 2 for name in ones} | {"d3": 1})
    assert pre.guard.holds({name: 2 for name in ones})


def test_requires_attention_reshape_and_advanced_index() -> None:
    # Multi-head attention reshape `(b, s, d) -> (b, s, 4, -1) -> (b, 4, s, d//4)` is complete.
    attn = Chain(
        inputs={"x": ("b", "s", "d")},
        steps=[
            Step("reshape", Ref("x"), ("b", "s", 4, -1)),
            Step("transpose", Ref(0), (0, 2, 1, 3)),
        ],
    )
    pre = sr.requires(attn)
    assert pre.complete is True
    assert str(pre.guard) == "b*s >= 1 and d % 4 == 0"
    assert pre.paths == (Path(pre.guard, sr.shape("b", 4, "s", "d//4")),)
    parts = pre.parts()
    assert [str(d) for d in parts.divides] == ["d % 4 == 0"]

    # Chain with IntArray and Mask stays complete and agrees with NumPy.
    adv = Chain(
        inputs={"x": ("n", 4)},
        steps=[
            Step("index", Ref("x"), sr.IntArray(("k",))),
            Step("index", Ref(0), sr.Mask(("m",), length="j")),
        ],
    )
    adv_pre = sr.requires(adv)
    assert adv_pre.complete is True
    for n in range(3):
        for k in range(3):
            for m in range(3):
                for j in range(min(m, 2) + 1):
                    sizes = {"n": n, "k": k, "m": m, "j": j}
                    try:
                        a = np.zeros((n, 4))[np.zeros((k,), np.intp)]
                        mask = np.arange(m) < j
                        _ = a[mask]
                        ok = True
                    except IndexError:
                        ok = False
                    assert adv_pre.guard.holds(sizes) == ok, (sizes, ok)


# --- The limits of a Dialect (#306) ---------------------------------------------------------------------------


@pytest.mark.parametrize("no_copy", [False, True])
@pytest.mark.parametrize(("limits", "inputs", "steps", "guard"), [
    # The shape of a case is held to the limits.
    ({"max_axes": 31}, {"x": ("n",)}, [Step("broadcast_to", Ref("x"), (1,) * 31 + (5,))], "False"),
    ({"max_axes": 32}, {"x": ("n",)}, [Step("broadcast_to", Ref("x"), (1,) * 31 + (5,))], "n == 1 or n == 5"),
    ({"max_size": 100}, {"x": ("n",)}, [Step("broadcast_to", Ref("x"), (200,))], "False"),
    # One case is past the limit and the other is not, and no later step reads the result.
    ({"max_axes": 1}, {"x": ("n", 4)}, [Step("squeeze", Ref("x")), Step("expand_dims", (), 0)], "n == 1"),
    # A view.
    ({"max_axes": 2}, {"x": ("n", "m")}, [Step("expand_dims", Ref("x"), 0)], "False"),
    ({"max_axes": 32}, {"x": (1,) * 32}, [Step("expand_dims", Ref("x"), 0)], "False"),
    ({"max_axes": 3, "max_size": 10}, {"x": ("n", "m")}, [Step("expand_dims", Ref("x"), 0)], "True"),
    ({"max_size": 10}, {"x": (4, 4)}, [Step("ravel", Ref("x"))], "False"),
    # A formula is held to `max_size` by its least value.
    ({"max_size": 100}, {"x": ("n",)}, [Step("outer", Ref("x"), (3,))], "True"),
])
def test_the_guard_keeps_the_limits_of_the_dialect(
    limits: dict[str, int], inputs: dict[str, Any], steps: list[Step], guard: str, no_copy: bool
) -> None:
    pre = sr.library("numpy", **limits).requires(Chain(inputs, steps), no_copy=no_copy)
    assert (str(pre.guard), pre.complete) == (guard, True)


def test_the_limits_read_the_facts() -> None:
    three = sr.Facts().at_least("m", 3)
    rules = sr.library("numpy", max_size=10)
    view = Chain({"x": (5, "m")}, [Step("expand_dims", Ref("x"), 0)])
    case = Chain({"x": ("n",)}, [Step("broadcast_to", Ref("x"), ("m", 5))])
    for no_copy in (False, True):
        assert str(rules.requires(view, facts=three, no_copy=no_copy).guard) == "False"
        assert str(rules.requires(case, facts=three, no_copy=no_copy).guard) == "False"
        assert str(rules.requires(view, no_copy=no_copy).guard) == "True"


def _first_refusal(rules: sr.Dialect, chain: Chain, sizes: dict[str, int]) -> tuple[int, str] | None:
    """The first step that `rules` refuse at these sizes, and the kind of the refusal, or None where all are `Known`."""
    values: dict[str | int, Any] = {name: sr.substitute_shape(shape, sizes) for name, shape in chain.inputs.items()}
    for index, step in enumerate(chain.steps):
        kwargs = {key: _resolve(value, values) for key, value in step.kwargs.items()}
        answer = _step_lookup(rules)(step.rule)(*_resolve(step.args, values), **kwargs)
        if isinstance(answer, sr.Refused):
            return index, answer.refusal.kind
        if isinstance(answer, sr.Unknown) and "from NumPy 2.6" in answer.reason:
            return index, "version-dependent"
        assert isinstance(answer, sr.Known), (chain, index, sizes, answer)
        values[index] = answer.value
    return None


@pytest.mark.parametrize("no_copy", [False, True])
@SMALL_RUNS
@given(
    st.one_of(random_chain(), random_view_chain()), st.none() | st.integers(1, 4), st.none() | st.integers(1, 12),
)
def test_the_limits_take_from_a_guard_the_sizes_they_refuse(
    no_copy: bool, drawn: tuple[tuple[str, ...], dict[str, tuple[str | int, ...]], Chain, Any],
    max_axes: int | None, max_size: int | None,
) -> None:
    names, _, chain, _ = drawn
    rules = _dialect.Dialect(NUMPY, _dialect.RULES, max_axes=max_axes, max_size=max_size)
    pre, unlimited = rules.requires(chain, no_copy=no_copy), sr.requires(chain, no_copy=no_copy)
    for values in itertools.product(range(4), repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        refusal = _first_refusal(rules, chain, sizes)
        if not pre.guard.holds(sizes):
            assert refusal is not None or not unlimited.guard.holds(sizes), (chain, pre.guard, sizes)
        elif refusal is not None:
            # A size that is a formula is held to `max_size` by its least value, not by its value here.
            index, kind = refusal
            assert kind == "size-too-large", (chain, pre.guard, sizes, refusal)
            paths = rules.requires(Chain(chain.inputs, chain.steps[: index + 1]), no_copy=no_copy).paths
            shapes = [path.shape for path in paths if path.when.holds(sizes)]
            assert shapes and all(any(not isinstance(size, int) for size in shape) for shape in shapes), (
                chain, pre.guard, sizes, shapes,
            )


def test_a_cropped_axis_does_not_prove_a_guard() -> None:
    """Issue #351: torch crops axis 1, and raises for axis 0 at `n = 2` and `k = 3`; the guard was True."""
    chain = Chain(inputs={"x": ("n", 8)}, steps=[Step("pad", Ref("x"), [("k", "-k"), (0, -1)])])
    torch = sr.library("torch")
    pre = torch.requires(chain)
    assert not pre.guard.holds({"n": 2, "k": 3}) and pre.guard.holds({"n": 3, "k": 3}) and pre.complete
    # Widths that are never negative leave the certain crop alone.
    padded = torch.requires(replace(chain, steps=[Step("pad", Ref("x"), [("k", "k"), (0, -1)])]))
    assert padded.guard == TRUE and padded.complete


def test_a_fact_about_the_length_of_a_mask() -> None:
    # Issue #315: `requires` fixes `d` for a branch, and a bound of the mask's length then raised ValueError.
    mask = sr.Mask(("n",))
    facts = sr.Facts().at_most(mask.length, "n")
    rows = Step("index", Ref("x"), mask)
    matmul = Chain({"x": ("n", "d"), "w": (3, "c")}, [rows, Step("matmul", Ref(0), Ref("w"))])
    squeeze = Chain({"x": ("n", "d")}, [rows, Step("squeeze", Ref(0), 1)])
    for chain, size in ((matmul, 3), (squeeze, 1)):
        for given_facts in (None, facts):
            assert sr.requires(chain, facts=given_facts).guard == compare("d", "==", size)


@pytest.mark.parametrize("make", [sr.sym, sr.fresh])
def test_a_fresh_name_of_the_caller_is_in_the_guard(make: Callable[[str], Any]) -> None:
    # Only a name in an input's shape counted as the caller's, so any other left the path open.
    n = make("n")
    reshape = Chain({"x": ("h", "c", "d")}, [Step("reshape", Ref("x"), (n, "d"))])
    turned = Chain({"x": ("h", "d")}, [Step("transpose", Ref("x"))])
    for pre, guard in (
        (sr.requires(reshape), compare("c*d*h", "==", sr.dims.mul("d", n))),
        (sr.requires(turned, expect=("d", n)), compare("h", "==", n)),
    ):
        assert pre.complete
        for h, c, d, size in itertools.product(range(5), repeat=4):
            sizes = {"h": h, "c": c, "d": d, sr.fmt(n): size}
            assert pre.guard.holds(sizes) == guard.holds(sizes)


def test_the_length_of_a_mask_in_the_chain_stays_open() -> None:
    # Nobody knows it before the chain runs, though an argument, `expect` or a fact names it too.
    mask = sr.Mask(("n",))
    k = mask.length
    rows = Step("index", Ref("x"), mask)
    rest = Step("index", Ref("x"), (~mask, slice(None)))
    for chain, facts, expect in (
        (Chain({"x": ("n", "d")}, [rows, Step("reshape", Ref(0), (k, "c"))]), None, None),
        (Chain({"x": ("n", "d")}, [rows]), None, (3, "d")),
        (Chain({"x": ("n", "d")}, [rest]), None, (3, "d")),
        (Chain({"x": ("n", "d")}, [rows]), sr.Facts().at_most(k, "n"), ("m", "d")),
        (Chain({"x": ("n", "d"), "y": ("m", "d")}, [rows]), None, ("m", "d")),
    ):
        pre = sr.requires(chain, facts=facts, expect=expect)
        assert not pre.complete and "#" not in str(pre.guard) and "#" not in str(pre.necessary)
    # The length in the shape of an input is known.
    pre = sr.requires(Chain({"x": ("n", "d"), "y": (k, "d")}, [rows]), expect=(3, "d"))
    assert pre.complete and pre.guard == compare(k, "==", 3)


@pytest.mark.parametrize("length", [None, "k"])
def test_expect_is_compared_under_the_facts(length: str | None) -> None:
    # The comparison with `expect` did not read the facts: it repeated `k == 3`, or left an unnamed length open.
    mask = sr.Mask(("n",), length=length)
    k = mask.length
    chain = Chain({"x": ("n", "d"), "w": (3, "c")}, [Step("index", Ref("x"), mask), Step("matmul", Ref(0), Ref("w"))])
    runs = compare("d", "==", 3)
    for facts, size, guard in (
        (sr.Facts().equal(k, 1), k, runs),
        (sr.Facts().equal(k, 3), k, runs),
        (sr.Facts().equal(k, 3), 3, runs),
        (sr.Facts().equal(k, "m"), "m", runs),
        (sr.Facts().equal(k, "2*m"), "2*m", runs),
        (sr.Facts().equal(k, 3), 4, FALSE),
        (sr.Facts().at_most(k, 2), 3, FALSE),
    ):
        pre = sr.requires(chain, facts=facts, expect=(size, "c"))
        assert pre.complete and pre.guard == guard, (facts, size, pre)
    fixed = sr.requires(chain, facts=sr.Facts().equal(k, 3), expect=("m", "c"))
    assert fixed.complete
    for d, m in itertools.product(range(5), repeat=2):
        assert fixed.guard.holds({"d": d, "m": m, sr.fmt(k): 3}) == (d == 3 and m == 3)


@pytest.mark.parametrize("value", [3, "c", "m", "2*m", "m + 1"])
def test_a_fact_that_fixes_the_length_of_a_mask_closes_the_path(value: str | int) -> None:
    # The facts keep the first of two equal names, `c` for `c == k#1` but `k#1` for `k#1 == m`: both close the path.
    answers = []
    for length in (None, "k"):
        mask = sr.Mask(("n",), length=length)
        k = mask.length
        facts = sr.Facts().equal(k, value)
        rows = Step("index", Ref("x"), mask)
        x = {"x": ("n", "d")}
        found = [
            sr.requires(Chain(x, [rows, Step("reshape", Ref(0), ("a", "b"))]), facts=facts),
            sr.requires(Chain(x, [rows, Step("broadcast", Ref(0), ("a", "d"))]), facts=facts),
            sr.requires(Chain(x, [rows]), facts=facts, expect=(3, "d")),
            sr.requires(Chain(x, [rows]), facts=facts, expect=("a", "d")),
        ]
        assert all(pre.complete for pre in found)
        answers.append((sr.fmt(k), found))
    for ours, theirs in zip(answers[0][1], answers[1][1], strict=True):
        assert answers[0][0] not in ours.guard.names()
        for a, b, d, c, m in itertools.product(range(5), repeat=5):
            count = {3: 3, "c": c, "m": m, "2*m": 2 * m, "m + 1": m + 1}[value]
            sizes = {"a": a, "b": b, "d": d, "c": c, "m": m, "k": count}
            assert ours.guard.holds(sizes) == theirs.guard.holds(sizes)


def test_the_shape_of_an_inverted_mask_is_the_callers() -> None:
    # `~mask` has the length `p - k#1`: `p` is known, though it is a fresh name in a mask's length.
    p = sr.fresh("p")
    for mask in (sr.Mask((p,)), ~sr.Mask((p,))):
        chain = Chain({"x": ("h", "d")}, [Step("reshape", Ref("x"), (p,)), Step("index", Ref(0), mask)])
        pre = sr.requires(chain)
        assert pre.complete and pre.guard == compare(sr.dims.mul("d", "h"), "==", p)


def test_mask_with_fresh_length_keeps_its_guard() -> None:
    """A `Mask` given an explicit `sr.fresh` length closes `requires` instead of staying open (#438)."""
    rows = sr.fresh("rows")
    explicit = sr.Mask(("p",), rows)
    unnamed = sr.Mask(("p",))
    for mask, should_close in (
        (explicit, True),
        (copy.copy(explicit), True),
        (copy.deepcopy(explicit), True),
        (pickle.loads(pickle.dumps(explicit)), True),
        (unnamed, False),
        (~unnamed, False),
        (copy.copy(unnamed), False),
        (copy.deepcopy(unnamed), False),
        (pickle.loads(pickle.dumps(unnamed)), False),
        (pickle.loads(pickle.dumps(~unnamed)), False),
    ):
        chain = Chain({"x": ("p", "d")}, [Step("index", Ref("x"), mask)])
        pre = sr.requires(chain, expect=(3, "d"))
        assert pre.complete is should_close
        if should_close:
            assert pre.open == () and pre.guard == compare(rows, "==", 3)
        else:
            assert pre.open and pre.guard == FALSE


def test_dataclasses_replace_on_step() -> None:
    # Issue #361: dataclasses.replace passed args= and kwargs= as rule keywords.
    step = Step("matmul", Ref("x"), Ref("w"))
    same = replace(step)
    assert same == step
    assert copy.copy(step) == step
    assert pickle.loads(pickle.dumps(step)) == step
    assert replace(step, rule="inner") == Step("inner", Ref("x"), Ref("w"))

    inputs = {"x": ("n", 3), "w": ("k", "m")}
    assert replace(Chain(inputs, [step])) == Chain(inputs, [step])
    assert sr.requires(Chain(inputs, [same])).guard == sr.requires(Chain(inputs, [step])).guard == compare("k", "==", 3)

    turned = {"x": ("n", "d"), "w": ("c", "d")}
    assert [str(r) for r in sr.repair_graph(Chain(turned, [same]))] == [
        str(r) for r in sr.repair_graph(Chain(turned, [step]))
    ]

    with_kw = Step("reduce", Ref("x"), axis=0, keepdims=True)
    assert replace(with_kw) == with_kw
    assert replace(with_kw, rule="arg_reduce") == Step("arg_reduce", Ref("x"), axis=0, keepdims=True)
    assert replace(with_kw, args=(Ref("y"),)) == Step("reduce", Ref("y"), axis=0, keepdims=True)
    assert replace(with_kw, kwargs={"axis": 1}) == Step("reduce", Ref("x"), axis=1)

    with pytest.raises(TypeError, match="unexpected keyword"):
        replace(with_kw, axis=1)
    with pytest.raises(TypeError, match="cannot take rule keyword"):
        Step("matmul", Ref("x"), args=(Ref("w"),))
    with pytest.raises(TypeError, match="cannot take rule keyword"):
        Step("matmul", args=(Ref("x"),))
    with pytest.raises(TypeError, match="cannot take rule keyword"):
        Step("matmul", kwargs={"axis": 0})
    with pytest.raises(TypeError, match="must be a tuple"):
        replace(step, args=[Ref("x"), Ref("w")])
    with pytest.raises(TypeError, match="must be a mapping"):
        replace(step, kwargs=123)
    with pytest.raises(ValueError, match="pass facts to requires"):
        replace(step, kwargs={"facts": sr.Facts()})


def test_tidy_guard_five_axis_broadcast_325() -> None:
    # Issue #325: _tidy_guard completes each resolution pass before restarting subsumption.
    chain_3 = Chain(
        {k: tuple(f"{k}{i}" for i in range(3)) for k in "xyz"},
        [Step("broadcast", Ref("x"), Ref("y"), Ref("z"))],
    )
    pre_3 = sr.requires(chain_3)
    assert pre_3.complete is True and len(pre_3.paths) == 27
    for vals in itertools.product(range(3), repeat=9):
        sizes = {f"{k}{i}": vals[ki * 3 + i] for ki, k in enumerate("xyz") for i in range(3)}
        ok = all(len({s for s in (sizes[f"x{i}"], sizes[f"y{i}"], sizes[f"z{i}"]) if s != 1}) <= 1 for i in range(3))
        assert pre_3.guard.holds(sizes) == ok, sizes

    chain_5 = Chain(
        {k: tuple(f"{k}{i}" for i in range(5)) for k in "xyz"},
        [Step("broadcast", Ref("x"), Ref("y"), Ref("z"))],
    )
    pre_5 = sr.requires(chain_5)
    assert pre_5.complete is True and len(pre_5.paths) == 243


def test_deeply_nested_chains_helpers_at_depth_1200() -> None:
    from shaperules.cases import AllOf
    from shaperules.chains import _factor_common, _generic, _masks

    a, b = sr.dims.sym("a"), sr.dims.sym("b")
    depth = 1200
    cond = compare(a, ">=", 1)
    for i in range(depth):
        leaf = compare(a, "!=", i + 2) if i % 2 == 0 else compare(b, "!=", i + 2)
        cond = (cond & leaf) if i % 2 == 0 else (cond | leaf)
    assert _generic(cond) == cond
    assert _tidy_guard(cond).holds({"a": 1, "b": 1}) == cond.holds({"a": 1, "b": 1})

    all_c = compare(a, ">=", 1)
    for i in range(depth):
        all_c = AllOf((all_c, compare(a, "!=", i + 2)))
    factored = _factor_common(all_c)
    assert len(factored) == depth + 1

    # Also check _generic drops 0/1-pinned branches and _masks preserves order.
    pinned = any_of(compare(a, "==", 0), all_c)
    assert _generic(pinned) == all_of(*factored)

    m1, m2 = sr.Mask(("n",)), sr.Mask(("m",))
    t: Any = m1
    for _ in range(depth):
        t = (t,)
    assert list(_masks((t, [m2]))) == [m1, m2]


def test_large_computed_step_shapes_in_requires_and_given_by() -> None:
    """Computed step outputs past 10**15 and 2**63 pass through later steps, limits and _given_by; inputs stay gated."""
    big = 10**19
    d = sr.library("numpy", max_axes=64, max_size=big - 1)
    c_limit = Chain({"x": (10**15, 10**4)}, [Step("reshape", Ref("x"), (-1,))])
    pre_nc = d.requires(c_limit, no_copy=True)
    pre_c = d.requires(c_limit, no_copy=False)
    assert pre_nc == pre_c and pre_nc.guard == FALSE and pre_nc.complete is True

    # Under max_size=None, all 11 step-1 rules handle Ref(0) == (10**19,) consistently for no_copy=False/True.
    step1_expected: list[tuple[Step, bool, tuple[int, ...] | None]] = [
        (Step("reshape", Ref(0), (-1,)), True, (big,)),
        (Step("transpose", Ref(0)), True, (big,)),
        (Step("squeeze", Ref(0)), True, (big,)),
        (Step("index", Ref(0), slice(None)), True, (big,)),
        (Step("reduce_shape", "sum", Ref(0), keepdims=True), True, (1,)),
        (Step("broadcast", Ref(0), Ref("y")), False, None),
        (Step("matmul", Ref(0), Ref("y")), False, None),
        (Step("pad", Ref(0), (1, 1)), True, (big + 2,)),
        (Step("diff", Ref(0)), True, (big - 1,)),
        (Step("like", Ref(0)), True, (big,)),
        (Step("broadcast_to", Ref("z"), Ref(0)), True, (big,)),
    ]
    for step1, succeeds, want_shape in step1_expected:
        ch = Chain({"x": (10**15,), "y": (10**15,), "z": (1,)}, [Step("repeat", Ref("x"), 10**4), step1])
        pre_false = sr.requires(ch, no_copy=False)
        pre_true = sr.requires(ch, no_copy=True)
        assert pre_false == pre_true, (step1.rule, pre_false, pre_true)
        assert pre_false.complete is True
        if succeeds:
            assert pre_false.guard == TRUE and pre_false.paths[0].shape == want_shape
        else:
            assert pre_false.guard == FALSE and pre_false.paths == ()

    # Symbolic sibling axis alongside computed 10**19 works for both no_copy=False and no_copy=True.
    c_sym = Chain(
        {"x": (10**15, "n")},
        [Step("repeat", Ref("x"), 10**4, axis=0), Step("transpose", Ref(0)), Step("reshape", Ref(1), (-1,))],
    )
    assert sr.requires(c_sym, no_copy=False).complete is True
    pre_sym_nc = sr.requires(c_sym, no_copy=True)
    assert pre_sym_nc.complete is True
    assert {p.shape for p in pre_sym_nc.paths} == {(0,), (big,)}

    # _given_by tracks computed (10**19,) layouts across steps.
    c_gb = Chain(
        {"x": (10**15,)},
        [Step("repeat", Ref("x"), 10**4), Step("transpose", Ref(0)), Step("reshape", Ref(1), (10**15, 10**4))],
    )
    gb_wide = chains._given_by(c_gb, 1, None, _step_lookup(None))
    assert isinstance(gb_wide, sr.layout.Layout) and gb_wide.shape == (big,)
    gb_back = chains._given_by(c_gb, 2, None, _step_lookup(None))
    assert isinstance(gb_back, sr.layout.Layout) and gb_back.shape == (10**15, 10**4)

    # Keyword shape=Ref(0) and Ref(0) beside Ref(0) work.
    c_kw = Chain({"x": (10**15,)}, [Step("repeat", Ref("x"), 10**4), Step("transpose", shape=Ref(0))])
    assert sr.requires(c_kw, no_copy=True).paths[0].shape == (big,)
    c_both = Chain({"x": (10**15,)}, [Step("repeat", Ref("x"), 10**4), Step("broadcast", Ref(0), Ref(0))])
    assert sr.requires(c_both, no_copy=True).paths[0].shape == (big,)

    # Non-NumPy dialects handle computed (10**19,) step outputs when max_size=None.
    c_rep = Chain({"x": (10**15,)}, [Step("repeat", Ref("x"), 10**4), Step("transpose", Ref(0))])
    for lib_name in ("torch", "jax", "mlx", "array-api-strict"):
        lib = sr.library(lib_name, max_axes=64, max_size=None)
        pre = lib.requires(c_rep)
        assert pre.complete is True and pre.guard == TRUE and pre.paths[0].shape == (big,), (lib_name, pre)

    # Caller-supplied input shapes and literal step arguments past 10**15 and 2**63 still raise UnsupportedArgument.
    with pytest.raises(sr.UnsupportedArgument):
        sr.requires(Chain({"x": (big,)}, [Step("transpose", Ref("x"))]))
    with pytest.raises(sr.UnsupportedArgument):
        sr.requires(Chain({"x": (10**15,)}, [Step("repeat", Ref("x"), 10**4), Step("reshape", Ref(0), (big,))]))
    with pytest.raises(sr.UnsupportedArgument):
        bad_lit = Chain({"x": (10**15,)}, [Step("repeat", Ref("x"), 10**4), Step("reshape", Ref(0), (big,))])
        sr.requires(bad_lit, no_copy=True)


def test_step_snapshots_mutable_args_and_kwargs() -> None:
    """Mutating caller lists or dicts after Step/Chain creation cannot alter Step or bypass DAG checks."""
    from types import MappingProxyType

    operands = [Ref("x"), Ref("x")]
    step = Step("concatenate", operands, axis=0)
    chain = Chain({"x": ("n", 3)}, [step])
    assert type(step.args[0]) is list
    operands.append(Ref(99))
    operands[0] = Ref("missing")
    assert step.args == ([Ref("x"), Ref("x")],)
    assert sr.requires(chain).guard == TRUE

    # Nested list inside a tuple (e.g., an index key containing a list).
    idx_list: list[Any] = [0, 1]
    key = (idx_list, slice(None))
    idx_step = Step("index", Ref("x"), key)
    assert type(idx_step.args[1]) is tuple and type(idx_step.args[1][0]) is list
    idx_list.append(Ref("missing"))
    idx_list[0] = Ref(5)
    assert idx_step.args[1] == ([0, 1], slice(None))

    # Dict inside kwargs is snapshotted as a read-only MappingProxyType with copied nested lists.
    nested_list = [0, 1]
    settings_dict: dict[str, Any] = {"axes": nested_list}
    fn_step = Step("function_shape", "numpy.transpose", Ref("x"), settings=settings_dict)
    assert isinstance(fn_step.kwargs["settings"], MappingProxyType)
    assert type(fn_step.kwargs["settings"]["axes"]) is list
    settings_dict["extra"] = Ref("missing")
    nested_list.append(2)
    assert dict(fn_step.kwargs["settings"]) == {"axes": [0, 1]}
    with pytest.raises(TypeError):
        fn_step.kwargs["settings"]["axes"] = (0, 1)
    # Round-trips through pickle and copy.deepcopy even with MappingProxyType snapshots.
    assert pickle.loads(pickle.dumps(fn_step)) == fn_step
    assert copy.deepcopy(fn_step) == fn_step

    # Wrapping a mutable dict in MappingProxyType before passing still isolates the Step.
    backing: dict[str, Any] = {"axes": [1, 0]}
    mp_step = Step("function_shape", "numpy.transpose", Ref("x"), settings=MappingProxyType(backing))
    backing["axes"].append(2)
    backing["other"] = 1
    assert dict(mp_step.kwargs["settings"]) == {"axes": [1, 0]}

    # dataclasses.replace also snapshots fresh caller containers.
    arg_list = [Ref("x")]
    replaced = replace(step, args=(arg_list,))
    arg_list.append(Ref(99))
    assert replaced.args == ([Ref("x")],)


def test_repeat_open_region_requires() -> None:
    """repeat with a symbolic count splits its version-dependent empty-axis region into Open."""
    chain = Chain({"x": ("n", "d")}, [Step("repeat", Ref("x"), "m-k", axis=0)])
    pre = sr.requires(chain)
    assert str(pre.guard) == "-k+m >= 0"
    assert pre.complete is False
    assert str(pre.necessary) == "-k+m >= 0 or n == 0"
    assert len(pre.open) == 1
    assert str(pre.open[0].when) == "-k+m <= -1 and n == 0"
    assert "from NumPy 2.6" in pre.open[0].reason
    for n, m, k in itertools.product(range(4), repeat=3):
        sizes = {"n": n, "m": m, "k": k}
        assert pre.guard.holds(sizes) == (m >= k)
        assert pre.necessary.holds(sizes) == (m >= k or n == 0)


def test_requires_deduplicates_reversed_any_of_clauses() -> None:
    """Issue #503: broadcasting transposed and original inputs emits one canonical AnyOf clause."""
    chain = Chain(
        inputs={"x": ("a", "b")},
        steps=[
            Step("transpose", Ref("x"), (1, 0)),
            Step("broadcast", Ref("x"), Ref(0)),
        ],
    )
    res = sr.requires(chain, facts=sr.Facts().not_equal("a", "b"))
    assert res.guard.text() == "a == 1 or b == 1"
    assert res.guard == any_of(compare("a", "==", 1), compare("b", "==", 1))



def _long_sum(count: int) -> Chain:
    """`x + b0 + b1 + ...`, each term a vector with its own size."""
    inputs = {"x": ("n",), **{f"b{i}": (f"g{i}",) for i in range(count)}}
    return Chain(inputs, [Step("broadcast", Ref(i - 1) if i else Ref("x"), Ref(f"b{i}")) for i in range(count)])


def test_requires_of_a_long_sum_names_the_first_size_that_is_not_1() -> None:
    pre = sr.requires(_long_sum(3))
    assert pre.complete
    assert [(str(path.when), sr.fmt_shape(path.shape)) for path in pre.paths] == [
        ("n != 1 and (g0 == n or g0 == 1) and (g1 == n or g1 == 1) and (g2 == n or g2 == 1)", "(n,)"),
        ("g0 != 1 and n == 1 and (g0 == g1 or g1 == 1) and (g0 == g2 or g2 == 1)", "(g0,)"),
        ("g0 == 1 and g1 != 1 and n == 1 and (g1 == g2 or g2 == 1)", "(g1,)"),
        ("g0 == 1 and g1 == 1 and n == 1", "(g2,)"),
    ]
    for n, *terms in itertools.product(range(4), repeat=4):
        sizes = {"n": n, **{f"g{i}": size for i, size in enumerate(terms)}}
        assert pre.guard.holds(sizes) == (len({n, *terms} - {1}) <= 1)


def test_requires_of_a_long_sum_works_out_only_what_a_step_adds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A path that a step leaves as it is but for one more "or" is not folded and substituted anew."""
    whole: list[object] = []
    carry = chains._carry_pins

    def counted(condition: sr.Condition) -> tuple[sr.Condition, dict[str, int]]:
        whole.append(condition)
        return carry(condition)

    monkeypatch.setattr(chains, "_carry_pins", counted)
    # At 80 terms a path states more than `MAX_FACTS` facts, so that some of them are left out.
    for count in (10, 80):
        whole.clear()
        pre = sr.requires(_long_sum(count))
        assert pre.complete and len(pre.paths) == count + 1
        # One for each step, where a path splits off: the pairs of a path and a step are `count**2 / 2`.
        assert len(whole) <= 2 * count


def test_a_condition_grown_part_by_part_is_the_one_folded_at_once() -> None:
    """`_Known.narrowed` gives what `_carry_pins` gives for the whole condition, whatever a part says."""
    pick = random.Random(7)
    sides = ["a", "b", "c", "d", "a+1", "2*b", "c-1"]

    def part(deep: int) -> sr.Condition:
        if deep and pick.random() < 0.5:
            join = pick.choice((all_of, any_of))
            return join(*(part(deep - 1) for _ in range(pick.randint(1, 3))))
        if pick.random() < 0.15:
            return divides(pick.choice("abcd"), pick.choice((2, 3)))
        right = pick.choice([0, 1, 1, 2, *sides])
        return compare(pick.choice(sides), pick.choice(("==", "!=", "<=", ">=")), right)

    for _ in range(1500):
        known = chains._Known(sr.Facts())
        when = TRUE
        for _ in range(5):
            more = part(2)
            whole, pins = chains._carry_pins(all_of(when, more))
            grown, grown_pins = known.narrowed(when, more)
            assert grown == whole, (str(when), str(more))
            if whole == FALSE:
                break
            assert grown_pins == pins
            assert str(known.where(grown)) == str(chains._Known(sr.Facts()).where(whole))
            when = whole

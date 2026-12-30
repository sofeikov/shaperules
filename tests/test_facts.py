"""Facts about names: what they let the rules prove, held against NumPy.

The property tests draw facts with the shapes. A rule given the facts is
checked for every assignment of small sizes that satisfies them, and a
`Known` or `Refused` it gives without facts stays the same with them.
"""
from __future__ import annotations

import itertools
import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Refused, Unknown, forms, layout
from shaperules import facts as facts_module
from shaperules.chains import Chain, Ref, Step
from shaperules.dims import names as dim_names
from shaperules.dims import sub

from .oracle import NAMES, SIZES, check, check_cases, empty, formulas, integers, seen, shapes, xp
from .test_shape_rules import (
    RUNS,
    axis_arguments,
    counts,
    keys,
    kths,
    pad_widths,
    partition_axes,
    reps,
    reshape_targets,
    tensordot_axes,
)


@st.composite
def facts(draw: st.DrawFn) -> sr.Facts:
    """Facts about the names the shapes use: bounds, `name <= other`, `name != c/other`, divisors and equalities."""
    out = sr.Facts()
    for name in NAMES:
        kind = draw(
            st.sampled_from(
                [
                    "none",
                    "none",
                    "low",
                    "low",
                    "high",
                    "both",
                    "within",
                    "fixed",
                    "same",
                    "neq",
                    "neq_name",
                    "div",
                    "formula",
                ]
            )
        )
        try:
            if kind == "fixed":
                out = out.equal(name, draw(st.integers(0, 2)))
            if kind == "same":
                out = out.equal(name, draw(st.sampled_from([n for n in NAMES if n != name])))
            if kind in ("low", "both"):
                out = out.at_least(name, draw(st.sampled_from([1, 1, 2, 3])))
            if kind in ("high", "both"):
                out = out.at_most(name, draw(st.integers(0, 3)))
            if kind == "within":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                shift = draw(st.sampled_from(["", "", "-1", "+1", "*2"]))
                out = out.at_most(name, f"{other}{shift}")
            if kind == "neq":
                out = out.not_equal(name, draw(st.integers(0, 3)))
            if kind == "neq_name":
                out = out.not_equal(name, draw(st.sampled_from([n for n in NAMES if n != name])))
            if kind == "div":
                out = out.multiple_of(name, draw(st.sampled_from([2, 3, 4])))
            if kind == "formula":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                expr = draw(st.sampled_from([f"2*{other}", f"{other}+1", f"{other}-1", f"2*{other}+1"]))
                out = out.equal(name, expr)
        except ValueError:
            assume(False)
    return out


def same_proof(
    plain: sr.Outcome[Any], answer: sr.Outcome[Any], f: sr.Facts, inputs: Sequence[Sequence[str]] = ()
) -> None:
    """Facts add knowledge, so a proof without them stands with them.

    The shape proven may be written otherwise: with `m <= 0`, `m` is 0.
    The rule also knows that each size of `inputs` is at least 0, which
    `dims.equal` does not: with `k <= 1`, an axis `k-1` is 0 (#228). Where
    `dims.equal` cannot prove two sizes equal, they agree wherever the facts
    hold and no size of the inputs is negative.
    """
    if isinstance(plain, Known):
        assert isinstance(answer, Known), (plain, answer)
        assert len(answer.value) == len(plain.value), (plain, answer)
        for a, b in zip(answer.value, plain.value, strict=True):
            assert a is b or sr.dims.equal(a, b, f) or agree(a, b, f, inputs), (plain, answer)
    elif isinstance(plain, Refused):
        assert (
            (isinstance(answer, Refused) and answer.refusal.raises == plain.refusal.raises)
            or vacuous(f, inputs)
        ), (plain, answer)


def vacuous(f: sr.Facts, inputs: Sequence[Sequence[str]]) -> bool:
    """Whether no non-negative assignment satisfies `f` and keeps every input size non-negative."""
    from shaperules import _smt

    sizes: list[Any] = []
    for shape in inputs:
        for d in shape:
            s = sr.dims.dim_or_int(d)
            if isinstance(s, int) and s < 0:
                return True
            if isinstance(s, sr.forms.PolyForm):
                sizes.append(s)
    if not sizes:
        return False
    return _smt.joint_unsat((("meet", sizes[0], sizes[0]),), sizes=tuple(sizes), stated=f._stated)


def _value(size: Any, sizes: dict[str, int]) -> int | None:
    """A size under an assignment of `NAMES`, or None where it is not a formula in them."""
    size = sr.dim(size) if isinstance(size, str) else size
    if isinstance(size, int):
        return size
    if not isinstance(size, sr.forms.PolyForm) or not set(sr.dims.names(size)) <= set(NAMES):
        return None
    return sr.forms.evaluate(size, sizes)


def agree(a: Any, b: Any, f: sr.Facts, inputs: Sequence[Sequence[str]]) -> bool:
    """Whether two sizes are equal wherever the facts hold and no size of the inputs is negative.

    Sizes of the names up to 7, and every assignment with no such sizes counts as agreeing: then the facts and
    the inputs cannot both hold.
    """
    for values in itertools.product(range(8), repeat=len(NAMES)):
        sizes = dict(zip(NAMES, values, strict=True))
        if not f.holds(sizes):
            continue
        given = [_value(d, sizes) for shape in inputs for d in shape]
        if any(value is not None and value < 0 for value in given):
            continue
        x, y = _value(a, sizes), _value(b, sizes)
        if x is None or y is None or x != y:
            return False
    return True


def held(
    rule: Callable[..., sr.Outcome[Any]],
    f: sr.Facts,
    inputs: list[tuple[str, ...]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    likely: bool = True,
) -> sr.Outcome[Any]:
    """Ask the rule with and without the facts, and hold both answers to their claims."""
    answer = rule(facts=f)
    same_proof(rule(), answer, f, inputs)
    check(answer, inputs, numpy_call, likely=likely, facts=f)
    return answer


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), facts())
# The facts fix k to 0, so k-1 is the integer -1: it once crashed apart_when_large.
@example([("0", "0", "h1"), ("k-1",)], sr.Facts().at_most("k", 0))
# With m == 0, m-2 is negative (vacuous input); without facts, m-2 >= 0 proves refusal on axis -1.
@example([("m-2", "m"), ("0", "k", "0")], sr.Facts().at_most("m", 0))
def test_broadcast(operands: list[tuple[str, ...]], f: sr.Facts) -> None:
    held(lambda **kw: sr.broadcast(*[seen(s) for s in operands], **kw), f, operands,
         lambda real: np.broadcast_shapes(*real))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_broadcast_to(shape: tuple[str, ...], target: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.broadcast_to(seen(shape), seen(target), **kw), f, [shape, target],
         lambda real: np.broadcast_to(empty(real[0]), real[1]))


@RUNS
@given(st.sampled_from(NAMES), st.sampled_from([*NAMES, 0, 1, 2, 3]), facts())
def test_broadcast_pair(a: str, b: str | int, f: sr.Facts) -> None:
    answer = sr.broadcast_pair(a, b, facts=f)
    plain = sr.broadcast_pair(a, b)
    if not isinstance(plain, Unknown):
        assert type(answer) is type(plain), (plain, answer)
    for sizes in itertools.product(SIZES, repeat=len(NAMES)):
        values = dict(zip(NAMES, sizes, strict=True))
        if not f.holds(values):
            continue
        x, y = values[a], b if isinstance(b, int) else values[b]
        fits = x == y or 1 in (x, y)
        if isinstance(answer, Known):
            assert fits and sr.dims.substitute(answer.value, values) == (y if x == 1 else x), (a, b, f, values)
        elif isinstance(answer, Refused):
            assert not fits, (a, b, f, values)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
# As in test_vecdot: the fact refuses the leading axis, 0 against n-1, before the sizes multiplied are settled (#295).
@example(("0", "0", "0"), ("n-1", "k+n", "0"), sr.Facts().multiple_of("n", 3))
def test_matmul(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.matmul(seen(a), seen(b), **kw), f, [a, b],
         lambda real: np.matmul(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_dot(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.dot(seen(a), seen(b), **kw), f, [a, b],
         lambda real: np.dot(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_inner(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.inner(seen(a), seen(b), **kw), f, [a, b],
         lambda real: np.inner(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), integers(-4, 3), facts())
# Core (k*m == k+1) holds at k=1, m=2 while batch fails, so both plain and with m>=1 stay Unknown (Issue #150).
@example(("0", "k*m", "0"), ("m+1", "k+1", "0"), 1, sr.Facts().at_least("m", 1))
# n-1 is a size, so n >= 1 and k+n is never 0. With n % 3 == 0 the leading axes, 0 and n-1, never broadcast either,
# and the rule then no longer asked about 0 and k+n: the refusal without facts was lost (#295).
@example(("0", "0", "0"), ("0", "n-1", "k+n"), -1, sr.Facts().multiple_of("n", 3))
def test_vecdot(a: tuple[str, ...], b: tuple[str, ...], axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.vecdot(seen(a), seen(b), axis, **kw), f, [a, b],
         lambda real: np.vecdot(empty(real[0]), empty(real[1]), axis=axis))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), tensordot_axes, facts())
@example(("0", "k//3+1", "0"), ("3",), 2, sr.Facts())  # k//3 + 1 and 3 meet at k = 7 (#231)
# m == 3 settles the pair (m, 3), and the pair left was not asked about beside the size n-5 (#295).
@example(("n-5", "m", "n+m"), ("3", "7"), ([1, 2], [0, 1]), sr.Facts().equal("m", 3))
def test_tensordot(a: tuple[str, ...], b: tuple[str, ...], axes: object, f: sr.Facts) -> None:
    held(lambda **kw: sr.tensordot(seen(a), seen(b), axes, **kw), f, [a, b],  # type: ignore[arg-type]
         lambda real: np.tensordot(empty(real[0]), empty(real[1]), axes))  # type: ignore[arg-type]


@RUNS
@given(shapes(), axis_arguments, st.booleans(), facts())
def test_reduce_that_needs_elements(shape: tuple[str, ...], axis: Any, keepdims: bool, f: sr.Facts) -> None:
    held(lambda **kw: sr.reduce(seen(shape), axis, keepdims, needs_elements=True, **kw), f, [shape],
         lambda real: np.max(empty(real[0]), axis=axis, keepdims=keepdims))


@RUNS
@given(shapes(max_rank=3), st.one_of(st.none(), st.integers(-3, 3)), facts())
def test_squeeze(shape: tuple[str, ...], axis: int | None, f: sr.Facts) -> None:
    held(lambda **kw: sr.squeeze(seen(shape), axis, **kw), f, [shape],
         lambda real: np.squeeze(empty(real[0]), axis=axis))


@RUNS
@given(shapes(), keys, facts())
# One stretch of sizes, 1 and 2, where the length's formula is 0 at both: the answer is 0, as without facts.
@example(("m+1",), slice(-1, 0, 2), sr.Facts().at_most("m", 1))
# With k <= 1 the axis k-1 is 0, since it is a size: the rule says 0, which dims.equal cannot prove is k-1 (#228).
@example(("k-1",), slice(None), sr.Facts().at_most("k", 1))
@example(("0", "k+1", "n-1", "0"), (slice(None), 0, slice(None)), sr.Facts().at_most("n", 1))
def test_index(shape: tuple[str, ...], key: Any, f: sr.Facts) -> None:
    held(lambda **kw: sr.index(seen(shape), key, **kw), f, [shape], lambda real: empty(real[0])[key], likely=False)


@RUNS
@given(shapes(max_rank=3), reshape_targets(), facts())
# n == k canonicalizes n to k; reshape must rewrite the quotient back to call-local n (#485).
@example(("1", "m+n", "(m+1)*n"), (-1, "m*n"), sr.Facts().at_least("k", 1).equal("m", 1).equal("n", "k"))
# Same canonical alias in Unknown.cases when m*n may be 0 (#485).
@example(("1", "m+n", "(m+1)*n"), (-1, "m*n"), sr.Facts().equal("m", 1).equal("n", "k"))
# Fact-only name `k` leaked into Known/cases when `m == 2*k` and `n == m` (#484).
@example(("m", "n", "n"), (-1, "m", "m"), sr.Facts().equal("m", "2*k").at_most("n", "m").at_most("m", "n"))
def test_reshape(shape: tuple[str, ...], target: tuple[str | int, ...], f: sr.Facts) -> None:
    asked = [-1 if d == -1 else seen([d])[0] for d in target]
    named = [d for d in target if d != -1]

    def numpy_call(real: list[tuple[int, ...]]) -> object:
        rest = iter(real[1])
        return np.reshape(empty(real[0]), tuple(-1 if d == -1 else next(rest) for d in target))

    held(lambda **kw: sr.reshape(seen(shape), asked, **kw), f, [shape, tuple(named)], numpy_call)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), st.integers(-3, 3), facts())
# Adding k >= 1 pushed Z3's nonlinear search past rlimit=100_000, losing the refusal without facts (#273).
@example([("k*n+1", "k*m+1", "0"), ("m", "n//2*n", "0")], -1, sr.Facts().at_least("k", 1))
def test_concatenate(operands: list[tuple[str, ...]], axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.concatenate([seen(s) for s in operands], axis, **kw), f, operands,
         lambda real: np.concatenate([empty(s) for s in real], axis=axis))


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), st.integers(-4, 4), facts())
# Default vs. explicit rlimit split joint_unsat's lru_cache key on Z3 fallback (#276).
@example([("n//2*k", "m*n", "h1"), ("n//2*k", "m*n", "h1"), ("2*m", "k*k+1", "k")], 0, sr.Facts().at_least("n", 1))
def test_stack(operands: list[tuple[str, ...]], axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.stack([seen(s) for s in operands], axis, **kw), f, operands,
         lambda real: np.stack([empty(s) for s in real], axis=axis))


@RUNS
@given(
    st.lists(shapes(max_rank=3), min_size=1, max_size=3),
    st.sampled_from(["hstack", "vstack", "column_stack", "dstack"]),
    facts(),
)
def test_the_stacks(operands: list[tuple[str, ...]], name: str, f: sr.Facts) -> None:
    held(lambda **kw: getattr(sr, name)([seen(s) for s in operands], **kw), f, operands,
         lambda real: getattr(np, name)([empty(s) for s in real]))


@RUNS
@given(shapes(min_rank=1, max_rank=3), st.integers(0, 3), st.integers(-1, 0), facts())
def test_diff(shape: tuple[str, ...], n: int, axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.diff(seen(shape), n, axis, **kw), f, [shape],
         lambda real: np.diff(empty(real[0]), n=n, axis=axis), likely=False)


@RUNS
@given(shapes(), st.one_of(st.none(), integers(-4, 3)), st.booleans(), facts())
def test_arg_reduce(shape: tuple[str, ...], axis: int | None, keepdims: bool, f: sr.Facts) -> None:
    held(lambda **kw: sr.arg_reduce(seen(shape), axis, keepdims, **kw), f, [shape],
         lambda real: np.argmax(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


@RUNS
@given(shapes(max_rank=3), reps, facts())
@example(  # n == k - 1 made k*n + 1 provably at least 0, not 1, so the refusal without facts was lost (#224)
    ("k*n+1", "k"), (-1, 0), sr.Facts().at_least("k", 1).at_most("k", 2).equal("n", "k-1")
)
# k <= 0 and the axis k-1 cannot both hold: no sizes to compare the answers at (#228).
@example(("0", "k-1", "0"), -1, sr.Facts().at_most("k", 0))
def test_tile(shape: tuple[str, ...], repetitions: object, f: sr.Facts) -> None:
    held(lambda **kw: sr.tile(seen(shape), repetitions, **kw), f, [shape],  # type: ignore[arg-type]
         lambda real: np.tile(empty(real[0]), repetitions))  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), counts, st.one_of(st.none(), integers(-3, 2)), facts())
def test_repeat(shape: tuple[str, ...], repeats: object, axis: int | None, f: sr.Facts) -> None:
    held(lambda **kw: sr.repeat(seen(shape), repeats, axis, **kw), f, [shape],  # type: ignore[arg-type]
         lambda real: np.repeat(empty(real[0]), repeats, axis=axis))  # type: ignore[call-overload]


@RUNS
@given(shapes(max_rank=3), pad_widths, st.sampled_from(["constant", "edge", "reflect", "wrap", "empty"]), facts())
def test_pad(shape: tuple[str, ...], pad_width: object, mode: str, f: sr.Facts) -> None:
    held(lambda **kw: sr.pad(seen(shape), pad_width, mode, **kw), f, [shape],  # type: ignore[arg-type]
         lambda real: np.pad(empty(real[0]), pad_width, mode=mode))  # type: ignore[call-overload]


@RUNS
@given(formulas(), facts())
def test_bounds_hold_for_every_assignment(text: str, f: sr.Facts) -> None:
    size = seen([text])[0]
    assume(not isinstance(size, sr.AnyDim))
    low, high = sr.dims.bounds(size, f)
    names = sorted(set(sr.dims.names(size)) | set(NAMES))
    for values in itertools.product(SIZES, repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        if not f.holds(sizes):
            continue
        value = size if isinstance(size, int) else sr.forms.evaluate(size, sizes)
        assert low is None or value >= low, (size, f, sizes, low)
        assert high is None or value <= high, (size, f, sizes, high)


@RUNS
@given(formulas(), formulas(), st.integers(1, 3), facts())
def test_the_bounds_and_signs_of_a_difference_hold_for_every_assignment(
    left: str, right: str, divisor: int, f: sr.Facts
) -> None:
    # Issue #187: a division relaxed to its range, and each name written as its least size plus a new name.
    a, b = seen([left, right])
    assume(not isinstance(a, sr.AnyDim) and not isinstance(b, sr.AnyDim))
    for difference in (sub(a, b), sub(a, sr.dims.floordiv(b, divisor)), sub(sr.dims.floordiv(a, divisor), b)):
        if isinstance(difference, sr.AnyDim):
            continue
        low, high = sr.dims.bounds(difference, f)
        above, below = sr.dims.never_negative(difference, f), sr.dims.never_positive(difference, f)
        names = sorted(set(sr.forms.names(difference)) | set(NAMES))
        for values in itertools.product(SIZES, repeat=len(names)):
            sizes = dict(zip(names, values, strict=True))
            if not f.holds(sizes):
                continue
            value = difference if isinstance(difference, int) else sr.forms.evaluate(difference, sizes)
            assert low is None or value >= low, (difference, f, sizes, low)
            assert high is None or value <= high, (difference, f, sizes, high)
            assert not above or value >= 0, (difference, f, sizes)
            assert not below or value <= 0, (difference, f, sizes)


def test_a_lower_bound_proves_what_names_can_be_zero_did_not() -> None:
    f = sr.Facts().at_least("n", 1)
    assert isinstance(sr.index(("n", 4), 0), Unknown)
    assert sr.index(("n", 4), 0, facts=f) == Known((4,))
    assert sr.index(("n", 4), -1, facts=f) == Known((4,))
    assert sr.fmt_shape(sr.index(("n", 4), slice(1, None), facts=f).unwrap()) == "(n-1, 4)"
    assert sr.reduce_shape("max", ("n", 3), 0, False, facts=f) == Known((3,))
    assert sr.arg_reduce(("n",), facts=f) == Known(())
    assert sr.reshape(("n", 4), ("n", -1), facts=f) == Known((sr.sym("n"), 4))


def test_an_upper_bound() -> None:
    k = sr.fresh("k")
    assert isinstance(sr.index((k,), slice(0, 5)), Unknown)
    assert sr.index((k,), slice(0, 5), facts=sr.Facts().at_most(k, 5)) == Known((k,))
    assert sr.squeeze(("n", 3), facts=sr.Facts().at_least("n", 2)) == Known((sr.sym("n"), 3))
    assert isinstance(sr.broadcast(("n",), (3,), facts=sr.Facts().at_least("n", 4)), Refused)


def test_a_name_at_most_another() -> None:
    n = sr.sym("n")
    mask = sr.Mask((n,))
    f = sr.Facts().at_most(mask.length, n)
    rest = sr.index((n,), ~mask).unwrap()[0]
    assert sr.dims.bounds(rest) == (None, None)
    assert sr.dims.bounds(rest, f) == (0, None)
    g = f.at_least(n, 5).at_most(mask.length, 3)
    assert sr.index((sub(n, mask.length), 4), 1, facts=g) == Known((4,))
    assert sr.Facts().at_least("k", 3).at_most("k", "n").low("n") == 3


@pytest.mark.parametrize(
    "build",
    [
        lambda: sr.Facts().at_least("n", 3).at_most("n", 1),
        lambda: sr.Facts().at_most("n", -1),
        lambda: sr.Facts().at_least("k", 3).at_most("k", "n").at_most("n", 2),
        lambda: sr.Facts().at_most("k", "n - 1").at_most("n", "k"),
    ],
)
def test_facts_that_contradict_each_other(build: Callable[[], sr.Facts]) -> None:
    with pytest.raises(ValueError, match="contradict"):
        build()


def test_what_a_fact_can_be_about() -> None:
    k = sr.fresh("k")
    assert sr.Facts().at_least(k, 2).low(k) == 2
    assert sr.Facts().at_least("pkg.N", 2).low("pkg.N") == 2
    with pytest.raises(ValueError, match="one name"):
        sr.Facts().at_least("n + 1", 1)
    with pytest.raises(ValueError, match="by itself"):
        sr.Facts().at_most("n", "2*n")
    with pytest.raises(ValueError, match="ANY"):
        sr.Facts().at_most("n", sr.ANY)
    with pytest.raises(TypeError):
        sr.Facts().at_least("n", 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Facts object"):
        sr.reduce(("n",), facts="n >= 1")  # type: ignore[arg-type]


def test_facts_are_values() -> None:
    f = sr.Facts().at_least("n", 1).at_most("k", "n")
    assert f == sr.Facts().at_most("k", "n").at_least("n", 1)
    assert hash(f) == hash(sr.Facts().at_most("k", "n").at_least("n", 1))
    assert f != sr.Facts()
    assert repr(f) == "Facts(n >= 1, k <= n)"
    assert sr.Facts().at_least("n", 1) is not sr.Facts().at_least("n", 1).at_least("n", 1)
    with pytest.raises(AttributeError):
        f.extra = 1  # type: ignore[attr-defined]
    assert f.holds({"n": 2, "k": 2}) and not f.holds({"n": 2, "k": 3}) and not f.holds({"n": 0})


def test_no_facts_are_left_behind() -> None:
    f = sr.Facts().at_least("n", 1)
    assert sr.index(("n",), 0, facts=f) == Known(())
    assert isinstance(sr.index(("n",), 0), Unknown)
    assert not sr.dims.at_least(sr.sym("n"), 1)
    assert sr.dims.at_least(sr.sym("n"), 1, f)


@RUNS
@given(st.sampled_from(["partition", "argpartition"]), shapes(max_rank=3), kths, partition_axes, facts())
def test_partition_given_facts(name: str, shape: tuple[str, ...], kth: object, axis: int | None, f: sr.Facts) -> None:
    answer = getattr(sr, name)(seen(shape), kth, axis, facts=f)
    check(answer, [shape], lambda real: getattr(xp, name)(empty(real[0]), kth, axis=axis), facts=f)


def test_a_name_fixed_to_one_value_is_that_value() -> None:
    n, m = sr.sym("N"), sr.sym("M")
    one = sr.Facts().at_least(n, 1).at_most(n, 1)
    nm = sr.parse("N*M")
    assert not sr.dims.equal(nm, m)
    assert sr.dims.equal(nm, m, facts=one)
    assert not sr.dims.unequal(nm, m, facts=one)
    assert sr.dims.bounds(sub(nm, m), one) == (0, 0)
    assert isinstance(sr.broadcast((nm,), (m,)), Unknown)
    assert sr.broadcast((nm,), (m,), facts=one) == Known((m,))
    assert sr.broadcast((m,), (nm,), facts=one) == Known((m,))
    # A size the facts were not needed for stays as it is written.
    assert sr.broadcast((nm, 3), (nm, 1), facts=one) == Known((nm, 3))
    assert sr.reshape((nm,), (m,), facts=one) == Known((m,))
    assert sr.concatenate([(nm, 2), (m, 3)], 1, facts=one) == Known((m, 5))
    assert sr.matmul((3, nm), (m, 4), facts=one) == Known((3, 4))
    assert sr.index((n,), 0, facts=one) == Known(())
    assert sr.Facts().equal(n, 1) == one
    zero = sr.Facts().at_most(n, 0)
    assert sr.broadcast((sr.parse("N+M"),), (m,), facts=zero) == Known((m,))


def test_a_name_fixed_to_another_name_is_that_name() -> None:
    n, m, k = sr.sym("n"), sr.sym("m"), sr.sym("k")
    same = sr.Facts().equal(n, m)
    assert same == sr.Facts().at_most(n, m).at_most(m, n)
    assert sr.Facts().equal(n, n) == sr.Facts()
    nk, mk = sr.parse("n*k"), sr.parse("m*k")
    assert sr.dims.equal(nk, mk, facts=same)
    assert sr.broadcast((nk,), (mk,), facts=same) == Known((mk,))
    assert sr.matmul((3, n), (m, 4), facts=same) == Known((3, 4))
    assert sr.reshape((n, k), (mk,), facts=same) == Known((mk,))
    assert not sr.dims.can_be(sr.parse("n+m"), 3, facts=same)
    assert sr.dims.unequal(n, sr.parse("m+1"), facts=same)
    # The condition `n == m` of a case is the same fact.
    assert sr.cases.compare(n, "==", m).as_facts() == same
    # Other facts about the names carry over: with k <= n and n == m, k <= m.
    assert sr.dims.bounds(sr.parse("m - k"), same.at_most(k, n)) == (0, None)
    # Names fixed to one another are written as the first of them.
    chain = sr.Facts().equal("c", "b").equal("b", "a")
    assert chain.simplify("a + b + c") == sr.parse("3*a")


def test_simplify() -> None:
    one = sr.Facts().equal("n", 1)
    assert one.simplify("n*m + n") == sr.parse("m + 1")
    assert one.simplify("n") == 1
    assert one.simplify(4) == 4
    assert one.simplify(sr.ANY) is sr.ANY
    assert sr.Facts().simplify("n*m") == sr.parse("n*m")
    assert sr.Facts().equal("n", 2).simplify("(m + n)//2") == sr.parse("(m + 2)//2")


def test_a_name_fixed_twice() -> None:
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().equal("n", 1).equal("n", 2)
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().equal("n", "m").at_least("n", 3).at_most("m", 2)
    with pytest.raises(ValueError, match="in terms of itself"):
        sr.Facts().equal("n", "n + 1")
    with pytest.raises(ValueError, match="ANY"):
        sr.Facts().equal("n", sr.ANY)


def test_a_size_the_facts_pin_to_one_stretches() -> None:
    # sofeikov/shaperules#130: broadcast_to and broadcast_pair checked a 1 as it was written.
    one = sr.Facts().equal("n", 1)
    assert np.broadcast_to(np.zeros(1), (3,)).shape == (3,)
    assert sr.broadcast(("n",), (3,), facts=one) == Known((3,))
    assert sr.broadcast_to(("n",), (3,), facts=one) == Known((3,))
    assert sr.broadcast_pair("n", 3, facts=one) == Known(3)
    assert sr.matmul(("n", 2, 3), (4, 3, 5), facts=one) == Known((4, 2, 5))
    assert sr.broadcast_to(("n", 3), ("*B", 3), facts=one.rank_at_least("B", 1)) == Known((sr.Run("B"), 3))
    # A size the facts keep from 1 and from the target is still refused.
    other = sr.broadcast_to(("n",), (3,), facts=sr.Facts().equal("n", 2))
    assert isinstance(other, Refused) and other.refusal.kind == "broadcast-to"


def test_bounds_that_leave_only_sizes_that_stretch() -> None:
    n = sr.sym("n")
    zero = sr.Facts().equal("n", 0).at_most("m", 1)
    assert {np.broadcast_shapes((0,), (m,)) for m in (0, 1)} == {(0,)}
    assert sr.broadcast(("n",), ("m",), facts=zero) == Known((n,))
    assert sr.broadcast_pair("n", "m", facts=zero) == Known(n)
    assert sr.broadcast_to(("m",), ("n",), facts=zero) == Known((n,))
    two = sr.Facts().at_least("m", 1).at_most("m", 2)
    assert sr.broadcast(("m",), (2,), facts=two) == Known((2,))
    assert sr.broadcast_to(("m", 3), (2, 3), facts=two) == Known((2, 3))
    # A third size within the bounds may not stretch.
    assert isinstance(sr.broadcast(("m",), (2,), facts=sr.Facts().at_least("m", 1).at_most("m", 3)), Unknown)
    assert isinstance(sr.broadcast_to(("m",), (0,), facts=sr.Facts().at_most("m", 2)), Unknown)


def test_a_contradiction_through_a_difference_of_names() -> None:
    # sofeikov/shaperules#130: n <= m - k and m <= k make n at most 0.
    with pytest.raises(ValueError, match="n would be at least 1 and at most 0"):
        sr.Facts().at_least("n", 1).at_most("n", "m - k").at_most("m", "k")
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().at_least("n", 5).at_most("n", "m + k").at_most("m", 2).at_most("k", "n - 4")
    f = sr.Facts().at_most("n", "m - k").at_most("m", "k")
    assert f.bounds("n") == (0, 0)
    assert sr.index(("n",), 0, facts=f).refusal.kind == "index-out-of-bounds"  # type: ignore[union-attr]


@st.composite
def stated_facts(draw: st.DrawFn) -> list[tuple[str, str, str | int]]:
    """Facts as stated, some of them bounds over a sum or a difference of two other names."""
    out: list[tuple[str, str, str | int]] = []
    for name in NAMES:
        for _ in range(draw(st.integers(0, 2))):
            kind = draw(st.sampled_from([">=", "<=", "within"]))
            if kind != "within":
                out.append((name, kind, draw(st.integers(0, 3))))
                continue
            a, b = draw(st.permutations([n for n in NAMES if n != name]))
            shape = draw(st.sampled_from(["{a}", "{a} - 1", "{a} + {b}", "{a} - {b}", "{a} - {b} + 1", "2*{a} - {b}"]))
            out.append((name, "<=", shape.format(a=a, b=b)))
    return out


@RUNS
@given(stated_facts())
def test_facts_contradict_only_where_nothing_satisfies_them(stated: list[tuple[str, str, str | int]]) -> None:
    def satisfied(sizes: dict[str, int]) -> bool:
        for who, relation, bound in stated:
            value = bound if isinstance(bound, int) else sr.forms.evaluate(sr.parse(bound), sizes)
            if (sizes[who] < value) if relation == ">=" else (sizes[who] > value):
                return False
        return True

    every = [dict(zip(NAMES, values, strict=True)) for values in itertools.product(range(9), repeat=len(NAMES))]
    f = sr.Facts()
    try:
        for who, relation, bound in stated:
            f = f.at_least(who, bound) if relation == ">=" else f.at_most(who, bound)  # type: ignore[arg-type]
    except ValueError:
        # Sizes up to 8 satisfy any of these facts that some sizes satisfy.
        assert not any(satisfied(sizes) for sizes in every), stated
        return
    for name in NAMES:
        low, high = f.bounds(name)
        assert low is None or high is None or low <= high, (stated, name, low, high)
    for sizes in every:
        if satisfied(sizes):
            for name in NAMES:
                low, high = f.bounds(name)
                assert (low is None or sizes[name] >= low) and (high is None or sizes[name] <= high), (stated, sizes)


def test_a_size_the_facts_fix_settles_the_answer() -> None:
    # Issue #152: with `k == 4`, 1 element never fills `(-1, 4, 1)`, as NumPy says.
    four = sr.Facts().equal("k", 4)
    answer = sr.reshape((), (-1, "k", 1), facts=four)
    assert isinstance(answer, Refused) and answer.refusal.kind == "reshape-size"
    with pytest.raises(ValueError):
        np.empty(()).reshape(-1, 4, 1)
    # Without the fact, 1 element fills `(-1, k, 1)` only at `k == 1`: likely refused.
    assert isinstance(sr.reshape((), (-1, "k", 1)).likely, Refused)
    # With `n <= 0` the axis is empty: a reduction with no identity is refused, and a negative count or
    # repetition of nothing makes nothing.
    empty_n = sr.Facts().at_most("n", 0)
    for answer in (
        sr.reduce(("n",), None, needs_elements=True, facts=empty_n),
        sr.reduce(("n", 3), 0, needs_elements=True, facts=empty_n),
        sr.reduce_shape("max", ("n", 3), 0, facts=empty_n),
        sr.arg_reduce(("n", 3), 0, facts=empty_n),
        sr.reduce(("*B", "n"), None, needs_elements=True, facts=empty_n),
    ):
        assert isinstance(answer, Refused) and answer.refusal.kind == "reduce-empty", answer
    with pytest.raises(ValueError):
        np.max(np.empty((0, 3)), axis=0)
    rep_neg = sr.repeat(("n",), -1, facts=empty_n)
    assert isinstance(rep_neg, Unknown) and isinstance(rep_neg.likely, Refused)
    assert rep_neg.likely.refusal.kind == "negative-size"
    rep_sym = sr.repeat(("n", 3), "k - 1", axis=0, facts=empty_n)
    assert isinstance(rep_sym, Unknown) and rep_sym.likely == Known((0, 3))
    assert sr.tile(("n",), (-1,), facts=empty_n) == Known((0,))
    assert sr.tile(("n", 2), ("k - 1", 1), facts=empty_n) == Known((0, 2))
    if np.lib.NumpyVersion(np.__version__) >= "2.6.0":
        with pytest.raises(ValueError):
            np.repeat(np.empty(0), -1)
    else:
        assert np.repeat(np.empty(0), -1).shape == (0,)
    assert np.tile(np.empty((0, 2)), (-1, 1)).shape == (0, 2)


def test_a_size_the_facts_fix_settles_a_call_that_fits() -> None:
    # Issue #166: with `k == 3`, 6 elements fill `(k, -1)` as `(k, 2)`; with `k == 4` they fill nothing.
    three = sr.Facts().equal("k", 3)
    assert sr.reshape((6,), ("k", -1), facts=three) == Known((sr.dim("k"), 2))
    assert np.zeros(6).reshape(3, -1).shape == (3, 2)
    assert isinstance(sr.reshape((6,), ("k", -1), facts=sr.Facts().equal("k", 4)), Refused)
    assert sr.reshape(("2*n",), ("k", -1), facts=sr.Facts().equal("k", 2)) == Known((sr.dim("k"), sr.dim("n")))
    # `pad` reflects no axis the facts make empty, whatever the widths.
    answer = sr.pad(("n",), 2, mode="reflect", facts=sr.Facts().equal("n", 0))
    assert isinstance(answer, Refused) and answer.refusal.kind == "pad-empty-axis"
    with pytest.raises(ValueError):
        np.pad(np.zeros(0), 2, mode="reflect")
    assert isinstance(sr.pad(("n",), ("k", 1), mode="reflect", facts=sr.Facts().at_most("n", 0)), Refused)
    assert isinstance(sr.pad(("n",), "k", mode="reflect", facts=sr.Facts().equal("n", 0)), Unknown)
    assert np.pad(np.zeros(0), 0, mode="reflect").shape == (0,)


def test_facts_take_a_name_parse_refuses_without_reading_it_as_text() -> None:
    # Issue #164: a fresh name, `k#1`, is kept without failing when read back as text.
    k = sr.fresh("k")
    name = sr.fmt(k)
    f = sr.Facts().equal("m", k)
    assert f == sr.Facts().at_most("m", k).at_most(k, "m")
    assert f.holds({"m": 3, name: 3}) and not f.holds({"m": 3, name: 4})
    assert f.simplify(sr.dims.sub(k, "m")) == 0
    assert sr.Facts().at_least(k, 2).equal("m", k).low("m") == 2
    assert sr.Facts().at_most("m", name) == sr.Facts().at_most("m", k)
    # At `k#1 = 2` and `m = 4`, NumPy gives one element, not `m`: the answer is not `Known((m,))`.
    answer = sr.index((sub(k, 1),), slice(None, sr.dim("m")), facts=sr.Facts().equal("m", 4))
    assert np.zeros(2 - 1)[:4].shape == (1,)
    assert isinstance(answer, Unknown), answer
    assert type(sr.index(("k-1",), slice(None, sr.dim("m")), facts=sr.Facts().equal("m", 4))) is Unknown


def test_facts_read_an_integer_written_as_text_as_the_integer() -> None:
    # Issue #164: `"3"` is the integer 3, as `dim("3")` and `at_most("m", "3")` read it, not a name.
    assert sr.dim("3") == 3
    f = sr.Facts().equal("m", "3")
    assert f == sr.Facts().equal("m", 3)
    assert f.low("m") == 3 and f.high("m") == 3 and not f.holds({"m": 0})
    assert sr.reduce(("m",), 0, needs_elements=True, facts=f) == Known(())
    assert sr.Facts().at_most("m", "3") == sr.Facts().at_most("m", 3)
    # A fact is about a name: the text `"3"` is no more one than the integer 3 is.
    for value in ("3", 3, " 3 ", "?"):
        with pytest.raises(ValueError, match="one name"):
            sr.Facts().at_least(value, 1)
    with pytest.raises(ValueError, match="one name"):
        sr.Facts().equal("3", "m")


def test_a_name_spelled_as_digits_is_refused() -> None:
    for bad in ("3", "4", "if", "None", "k#1"):
        with pytest.raises(ValueError, match="not a size name"):
            sr.sym(bad)


def test_a_contradiction_is_told_from_an_argument_the_facts_refuse() -> None:
    from shaperules.facts import Contradiction

    with pytest.raises(Contradiction):
        sr.Facts().at_least("n", 3).at_most("n", 2)
    # Still a `ValueError`, as the facts document it.
    assert issubclass(Contradiction, ValueError)
    with pytest.raises(ValueError) as refused:
        sr.Facts().at_most("m", "n+")
    assert not isinstance(refused.value, Contradiction)


def test_not_equal() -> None:
    import pickle

    from shaperules.facts import Contradiction

    n, m = sr.sym("n"), sr.sym("m")
    # `n != 0` is stored as the bound `n >= 1`, and negative values change nothing.
    assert sr.Facts().not_equal("n", 0) == sr.Facts().at_least("n", 1)
    assert repr(sr.Facts().not_equal("n", 0)) == "Facts(n >= 1)"
    assert sr.Facts().not_equal("n", -1) == sr.Facts()

    # Bounds tighten past excluded integers.
    assert sr.Facts().at_least("n", 1).not_equal("n", 1).low("n") == 2
    assert sr.Facts().not_equal("n", 1).at_least("n", 1).low("n") == 2
    assert sr.Facts().at_most("n", 2).not_equal("n", 2).high("n") == 1
    assert sr.Facts().at_most("n", 1).not_equal("n", 1).bounds("n") == (0, 0)

    # `squeeze`, `broadcast`, and `dims` read `n != 1`.
    f = sr.Facts().not_equal("n", 1)
    assert repr(f) == "Facts(n != 1)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert f.holds({"n": 0}) and not f.holds({"n": 1}) and f.holds({"n": 2})
    assert sr.squeeze(("n", 3), facts=f) == Known((n, 3))
    assert isinstance(sr.squeeze(("n", 3), 0, facts=f), Refused)
    assert not sr.dims.can_be("n", 1, f) and sr.dims.can_be("n", 0, f)
    assert sr.dims.unequal("n", 1, f) and sr.dims.unequal("2*n + 1", 3, f)
    assert isinstance(sr.broadcast(("n",), (3,), facts=f.not_equal("n", 3)), Refused)

    # Shared across equal names and checked against fixed integers.
    same = sr.Facts().equal("n", "m").not_equal("n", 1)
    assert sr.squeeze(("m", 3), facts=same) == Known((m, 3))
    assert not same.holds({"m": 1})
    assert sr.dims.unequal("n", "m", sr.Facts().equal("n", 1).not_equal("m", 1))

    # Contradictions and argument checks.
    with pytest.raises(Contradiction):
        sr.Facts().equal("n", 1).not_equal("n", 1)
    with pytest.raises(Contradiction):
        sr.Facts().at_least("n", 1).at_most("n", 2).not_equal("n", 1).not_equal("n", 2)
    with pytest.raises(TypeError):
        sr.Facts().not_equal("n", 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.Facts().not_equal("n", True)
    k = sr.fresh("k")
    assert sr.squeeze((k, 3), facts=sr.Facts().not_equal(k, 1)) == Known((k, 3))


def test_not_equal_between_names() -> None:
    import pickle

    from shaperules.facts import Contradiction

    n, m, k = sr.sym("n"), sr.sym("m"), sr.sym("k")
    f = sr.Facts().not_equal("n", "m")
    g = sr.Facts().not_equal("m", "n")
    assert f == g
    assert hash(f) == hash(g)
    assert repr(f) == "Facts(m != n)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert sr.Facts().not_equal("µ", "n") == sr.Facts().not_equal("μ", "n")
    assert sr.Facts().not_equal("n", "3") == sr.Facts().not_equal("n", 3)
    assert sr.Facts().not_equal("n", "0") == sr.Facts().at_least("n", 1)
    assert sr.Facts().not_equal(n, m) == f

    # `fresh` names work in pairwise `not_equal`.
    a_fresh = sr.fresh("a")
    b_fresh = sr.fresh("b")
    f_fresh = sr.Facts().not_equal(a_fresh, b_fresh)
    assert f_fresh.holds({a_fresh: 2, b_fresh: 3}) and not f_fresh.holds({a_fresh: 2, b_fresh: 2})

    # `holds` checks direct, omitted, and aliased pairs.
    assert f.holds({"n": 1, "m": 2}) and not f.holds({"n": 2, "m": 2})
    assert f.holds({"n": 2})
    aliased = sr.Facts().equal("a", "b").not_equal("a", "c")
    assert not aliased.holds({"b": 3, "c": 3}) and aliased.holds({"b": 3, "c": 4})

    # Tier 1 pin propagation and strict-inequality tightening.
    assert sr.Facts().equal("a", 0).not_equal("a", "b").low("b") == 1
    assert sr.squeeze(("b", 3), facts=sr.Facts().equal("a", 1).not_equal("a", "b")) == Known((sr.sym("b"), 3))
    assert sr.Facts().at_most("a", "b").not_equal("a", "b").low("b") == 1
    assert sr.Facts().at_most("a", "b").at_most("b", 2).not_equal("a", "b").high("a") == 1

    # Tier 2 Z3 pigeonhole contradiction and pinning.
    with pytest.raises(Contradiction):
        (
            sr.Facts()
            .at_most("a", 1)
            .at_most("b", 1)
            .at_most("c", 1)
            .not_equal("a", "b")
            .not_equal("b", "c")
            .not_equal("a", "c")
        )
    pinned = sr.Facts().at_most("a", 1).at_most("b", 1).not_equal("a", "b").multiple_of("a", 2)
    assert pinned.bounds("a") == (0, 0) and pinned.bounds("b") == (1, 1)

    # Contradictions.
    for bad in (
        lambda: sr.Facts().not_equal("n", "n"),
        lambda: sr.Facts().equal("n", "m").not_equal("n", "m"),
        lambda: sr.Facts().not_equal("n", "m").equal("n", "m"),
        lambda: sr.Facts().equal("a", "b").equal("b", "c").not_equal("a", "c"),
        lambda: sr.Facts().equal("a", "c+1").equal("b", "c+1").not_equal("a", "b"),
        lambda: sr.Facts().at_most("a", "b").at_most("b", "a").not_equal("a", "b"),
    ):
        with pytest.raises(Contradiction):
            bad()

    # Argument validation.
    for bad_val in ("m + 1", sr.ANY, "?"):
        with pytest.raises(ValueError):
            sr.Facts().not_equal("n", bad_val)
    for bad_type in (1.5, True, None):
        with pytest.raises(TypeError):
            sr.Facts().not_equal("n", bad_type)  # type: ignore[arg-type]

    # Rules use pairwise `not_equal`.
    large_neq = sr.Facts().at_least("n", 2).at_least("m", 2).not_equal("n", "m")
    assert isinstance(sr.broadcast((n,), (m,), facts=large_neq), Refused)
    no_one_neq = sr.Facts().not_equal("n", 1).not_equal("m", 1).not_equal("n", "m")
    assert isinstance(sr.broadcast((n,), (m,), facts=no_one_neq), Refused)
    plain_bc = sr.broadcast((n,), (m,), facts=f)
    assert isinstance(plain_bc, Unknown) and isinstance(plain_bc.likely, Refused)
    assert plain_bc.likely.refusal.kind == "broadcast"
    chain_neq = sr.Facts().at_least("n", 2).at_least("m", 2).at_least("k", 2).not_equal("n", "k")
    assert isinstance(sr.broadcast((n, m), (m, k), facts=chain_neq), Refused)
    mm_refused = sr.matmul((2, n), (m, 3), facts=f)
    assert isinstance(mm_refused, Refused) and mm_refused.refusal.kind == "matmul-core"


def test_multiple_of() -> None:
    import pickle

    from shaperules.facts import Contradiction

    n, b, s, d = sr.sym("n"), sr.sym("b"), sr.sym("s"), sr.sym("d")
    f = sr.Facts().multiple_of("n", 4)
    assert repr(f) == "Facts(n % 4 == 0)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert sr.Facts().multiple_of("n", 1) == sr.Facts()
    assert f.holds({"n": 0}) and f.holds({"n": 4}) and not f.holds({"n": 2})

    # `reshape` with `-1` reads a divisor, including with a symbolic common factor.
    assert sr.reshape(("n",), (4, -1), facts=f) == Known((4, sr.dims.floordiv(n, 4)))
    assert sr.reshape(("n",), (2, -1), facts=f) == Known((2, sr.dims.floordiv(n, 2)))
    assert isinstance(sr.reshape(("n + 1",), (4, -1), facts=f), Refused)
    assert isinstance(sr.reshape(("n",), (6, -1), facts=f), Unknown)
    assert sr.reshape(("n",), (6, -1), facts=sr.Facts().multiple_of("n", 2).multiple_of("n", 3)) == Known(
        (6, sr.dims.floordiv(n, 6))
    )
    attn = sr.Facts().multiple_of("d", 4).at_least("b", 1).at_least("s", 1)
    assert sr.reshape(("b", "s", "d"), ("b", "s", 4, -1), facts=attn) == Known((b, s, 4, sr.dims.floordiv(d, 4)))
    assert isinstance(sr.reshape(("b", "s", "d + 1"), ("b", "s", 4, -1), facts=sr.Facts().multiple_of("d", 4)), Refused)

    # `squeeze`, `broadcast` and `dims` use divisibility too.
    assert sr.squeeze(("n", 3), facts=f) == Known((n, 3))
    assert isinstance(sr.broadcast(("n",), (3,), facts=f), Refused)
    assert sr.dims.unequal("n", "2*m + 1", sr.Facts().multiple_of("n", 2))
    assert not sr.dims.can_be("n", 1, f)

    # Bounds tighten to multiples of the divisor, and impossible intervals contradict.
    assert sr.Facts().at_least("n", 1).multiple_of("n", 4).low("n") == 4
    assert sr.Facts().at_most("n", 3).multiple_of("n", 4).bounds("n") == (0, 0)
    with pytest.raises(Contradiction):
        sr.Facts().equal("n", 6).multiple_of("n", 4)
    with pytest.raises(Contradiction):
        sr.Facts().at_least("n", 5).at_most("n", 7).multiple_of("n", 4)
    with pytest.raises(ValueError, match="positive"):
        sr.Facts().multiple_of("n", 0)
    with pytest.raises(ValueError, match="positive"):
        sr.Facts().multiple_of("n", -2)
    with pytest.raises(TypeError):
        sr.Facts().multiple_of("n", True)
    with pytest.raises(TypeError):
        sr.Facts().multiple_of("n", 2.5)  # type: ignore[arg-type]


def test_equal_to_formula() -> None:
    import pickle

    from shaperules.facts import Contradiction

    b, c = sr.sym("b"), sr.sym("c")
    f = sr.Facts().equal("b", "2*c")
    assert repr(f) == "Facts(b == 2*c)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert f.simplify("b") == sr.parse("2*c")
    assert f.holds({"b": 6, "c": 3}) and not f.holds({"b": 5, "c": 3}) and not f.holds({"b": 3})
    assert sr.dims.equal("b", "2*c", f)
    assert sr.dims.unequal("b", "2*m + 1", f)
    assert sr.squeeze(("b", 3), facts=f) == Known((b, 3))
    assert sr.reshape(("b",), (2, -1), facts=f) == Known((2, sr.dims.floordiv(b, 2)))
    assert sr.reshape(("b",), ("c", -1), facts=f.at_least("c", 1)) == Known((c, 2))
    assert sr.broadcast(("b",), ("2*c",), facts=f) == Known((sr.parse("2*c"),))

    # Chains settle in either order, and bounds propagate both ways.
    assert sr.Facts().equal("a", "b + 1").equal("b", "2*c").simplify("a") == sr.parse("2*c + 1")
    assert sr.Facts().equal("b", "2*c").equal("a", "b + 1").simplify("a") == sr.parse("2*c + 1")
    g = f.at_least("b", 3)
    assert g.low("c") == 2 and g.low("b") == 4
    h = sr.Facts().equal("n", "m - 1")
    assert h.low("m") == 1 and h.bounds("n*k") == (0, None) and not sr.dims.can_be("n*n", 5, h)

    # Two equations can pin a name; consistent cycles stay valid and settle quickly.
    pinned = sr.Facts().equal("a", "b + 1").equal("a", "2*b")
    assert pinned.bounds("b") == (1, 1) and pinned.bounds("a") == (2, 2)
    cycle = sr.Facts().equal("a", "b + 1").equal("b", "a - 1")
    assert cycle.holds({"a": 3, "b": 2}) and not cycle.holds({"a": 3, "b": 3})
    zero_cycle = sr.Facts().equal("k", "2*m").equal("m", "2*k")
    assert zero_cycle.bounds("k") == (0, 0) and zero_cycle.bounds("m") == (0, 0)
    same_cycle = sr.Facts().equal("k", "2*m").equal("m", "k")
    assert same_cycle.bounds("k") == (0, 0) and same_cycle.bounds("m") == (0, 0)
    quad = sr.Facts().equal("k", "n").equal("m", "n").equal("n", "k*m")
    assert quad.holds({"k": 0, "m": 0, "n": 0}) and quad.holds({"k": 1, "m": 1, "n": 1})

    # Contradictions.
    for bad in (
        lambda: sr.Facts().equal("b", "2*c").equal("b", 3),
        lambda: sr.Facts().equal("b", "2*c").equal("b", "2*c + 1"),
        lambda: sr.Facts().equal("a", "b + 1").equal("b", "a + 1"),
        lambda: sr.Facts().equal("b", "2*c + 1").multiple_of("b", 2),
        lambda: sr.Facts().equal("b", "2*c").at_most("b", "2*c - 1"),
        lambda: sr.Facts().equal("k", "n + 1").equal("m", "n + 1").equal("n", "k*m"),
        lambda: quad.at_least("n", 2),
    ):
        with pytest.raises(Contradiction):
            bad()


@st.composite
def mixed_stated_facts(draw: st.DrawFn) -> list[tuple[str, str, str | int]]:
    """Stated facts across all kinds: bounds, `name <= formula`, `name != c/other`, divisors and `name == formula`."""
    out: list[tuple[str, str, str | int]] = []
    for name in NAMES:
        for _ in range(draw(st.integers(0, 2))):
            kind = draw(st.sampled_from([">=", "<=", "within", "!=", "!=name", "%", "=="]))
            if kind in (">=", "<=", "!="):
                out.append((name, kind, draw(st.integers(0, 3))))
            elif kind == "!=name":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                out.append((name, "!=", other))
            elif kind == "%":
                out.append((name, "%", draw(st.sampled_from([2, 3, 4]))))
            elif kind == "==":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                expr = draw(st.sampled_from([other, f"2*{other}", f"{other}+1", f"{other}-1", f"2*{other}+1"]))
                out.append((name, "==", expr))
            else:
                a, b = draw(st.permutations([n for n in NAMES if n != name]))
                shape = draw(st.sampled_from(["{a}", "{a} - 1", "{a} + {b}", "{a} - {b}"]))
                out.append((name, "<=", shape.format(a=a, b=b)))
    return out


def build(stated: Sequence[tuple[str, str, str | int]]) -> sr.Facts:
    """The facts, stated one by one in the order given."""
    f = sr.Facts()
    for who, relation, bound in stated:
        if relation == ">=":
            f = f.at_least(who, bound)  # type: ignore[arg-type]
        elif relation == "<=":
            f = f.at_most(who, bound)
        elif relation == "!=":
            f = f.not_equal(who, bound)
        elif relation == "%":
            f = f.multiple_of(who, bound)  # type: ignore[arg-type]
        else:
            f = f.equal(who, bound)
    return f


@RUNS
@given(mixed_stated_facts())
def test_extended_facts_contradict_only_where_nothing_satisfies_them(
    stated: list[tuple[str, str, str | int]],
) -> None:
    def satisfied(sizes: dict[str, int]) -> bool:
        for who, relation, bound in stated:
            if relation == "%":
                assert isinstance(bound, int)
                if sizes[who] % bound != 0:
                    return False
                continue
            value = bound if isinstance(bound, int) else sr.forms.evaluate(sr.parse(bound), sizes)
            if (
                (relation == ">=" and sizes[who] < value)
                or (relation == "<=" and sizes[who] > value)
                or (relation == "!=" and sizes[who] == value)
                or (relation == "==" and sizes[who] != value)
            ):
                return False
        return True

    every = [dict(zip(NAMES, values, strict=True)) for values in itertools.product(range(9), repeat=len(NAMES))]
    try:
        f = build(stated)
    except ValueError:
        assert not any(satisfied(sizes) for sizes in every), stated
        return
    for sizes in every:
        assert f.holds(sizes) == satisfied(sizes), (stated, f, sizes)
        if satisfied(sizes):
            for name in NAMES:
                low, high = f.bounds(name)
                assert (low is None or sizes[name] >= low) and (high is None or sizes[name] <= high), (stated, sizes)


def known(*shape: str | int) -> Known[sr.Shape]:
    return Known(sr.as_shape(shape))


M_N = [("m", ">=", 1), ("n", ">=", 1)]
TWO = [("d", "==", "h*w"), ("d", "==", "64*g")]


@pytest.mark.parametrize(
    ("stated", "ask", "want"),
    [
        (
            [*M_N, ("k", "==", "3*n"), ("k", "==", "2*m")],
            lambda f: sr.reshape(("k",), ("m", -1), facts=f),
            Known((sr.sym("m"), 2)),
        ),
        (
            [*M_N, ("k", "==", "2*n"), ("k", "==", "3*m")],
            lambda f: type(sr.reshape(("2*n",), ("n", "k*m"), facts=f)),
            Refused,
        ),
        (
            [("h", ">=", 1), ("d", "==", "a*b"), ("d", "==", "4*h")],
            lambda f: sr.reshape(("d",), ("h", -1), facts=f),
            Known((sr.sym("h"), 4)),
        ),
        ([("b", "==", "a - c"), ("a", "==", "b*c")], lambda f: sr.squeeze(("a",), facts=f), Known((sr.sym("a"),))),
        (
            [("b", "==", "a*a//4"), ("a", "==", "2*b")],
            lambda f: sr.broadcast(("b",), ("a",), facts=f),
            Known((sr.sym("a"),)),
        ),
        ([("a", "==", "b + 3"), ("a", "==", "b*b*c")], lambda f: f.bounds("b"), (1, 1)),
        ([("c", "%", 2), ("b", "==", "a + c"), ("a", "==", "b*b"), ("b", "<=", 4)], lambda f: f.high("a"), 4),
        (TWO, lambda f: sr.reshape(("b", "n", "d"), ("b", "n", "h", "w"), facts=f), known("b", "n", "h", "w")),
        (TWO, lambda f: sr.reshape(("b", "n", "h", "w"), ("b", "n", "d"), facts=f), known("b", "n", "d")),
        (
            [("h", ">=", 1), ("w", ">=", 1), *TWO],
            lambda f: sr.reshape(("d", "c"), ("h", "w", -1), facts=f),
            known("h", "w", "c"),
        ),
        (
            [("g", ">=", 1), *TWO],
            lambda f: sr.reshape(("n", "d"), ("g", 64, -1), facts=f),
            known("g", 64, "n"),
        ),
        (
            [("d", "==", "p*q"), ("d", "==", "4*h")],
            lambda f: sr.reshape(("n", "d"), (4, -1), facts=f),
            known(4, "d*n//4"),
        ),
        (
            [*TWO, ("d", "==", "a*b")],
            lambda f: [f.bounds(f"n*d - n*{value}") for value in ("h*w", "64*g", "a*b")],
            [(0, 0)] * 3,
        ),
        (
            [*TWO, ("x", "<=", "h*w"), ("y", "<=", "64*g")],
            lambda f: (f.bounds("n*d - n*x"), f.bounds("n*d - n*y")),
            ((0, None), (0, None)),
        ),
        (
            [*TWO, ("x", "<=", "d")],
            lambda f: [f.bounds(f"n*{value} - n*x{more}") for value in ("h*w", "64*g") for more in ("", " + m - m//2")],
            [(0, None)] * 4,
        ),
        ([*TWO, ("x", "<=", "d")], lambda f: f.bounds("n*x - n*64*g - m + m//2"), (None, 0)),
        ([*TWO, ("d", "<=", 128), ("n", "<=", 4)], lambda f: f.bounds("n*d - n*64*g"), (0, 0)),
        (
            [*TWO, ("e", "==", "a*b")],
            lambda f: [f.bounds(f"n*d + n*e - n*{value} - n*a*b") for value in ("h*w", "64*g")],
            [(0, 0)] * 2,
        ),
        (
            [("g", ">=", 1), ("b", "%", 2), *TWO],
            lambda f: sr.reshape(("b", "d"), ("g", 128, -1), facts=f),
            known("g", 128, "b//2"),
        ),
        (
            [("d", "==", "h*w"), ("h", "==", "2*g"), ("d", "==", "8*q")],
            lambda f: sr.reshape(("n", "d"), ("n", "h", "w"), facts=f),
            known("n", "h", "w"),
        ),
        (
            [*TWO, ("e", "==", "2*d")],
            lambda f: sr.reshape(("n", "e"), ("n", "h", 2, "w"), facts=f),
            known("n", "h", 2, "w"),
        ),
        (
            [*TWO, ("e", "==", "a*b"), ("e", "==", "32*c")],
            lambda f: f.bounds("n*d + n*e - h*n*w - a*b*n"),
            (0, 0),
        ),
        (
            [("t", "==", "h*w"), ("t", "==", "(n + 3)//4")],
            lambda f: (sr.reshape(("b", "t", "c"), ("b", "h", "w", "c"), facts=f), sr.fmt(f.simplify("t"))),
            (known("b", "h", "w", "c"), "h*w"),
        ),
        ([("d", "==", "a*b"), ("d", "==", "4*h"), ("a", "<=", 3), ("b", "<=", 3)], lambda f: f.high("h"), 2),
        ([("d", "==", "a*b"), ("d", "==", "4*h"), ("h", "<=", 2)], lambda f: f.high("d"), 8),
    ],
)
def test_equal_facts_prove_the_same(
    stated: list[tuple[str, str, str | int]], ask: Callable[[sr.Facts], object], want: object
) -> None:
    # sofeikov/shaperules#314: the first equation stated gave a name its value, and the bounds followed from it.
    # A name with two equations is read with each of them: `d` is `h*w` and `64*g`.
    for order in itertools.permutations(stated):
        assert ask(build(order)) == want, order


VALUES = ["m*n", "2*m", "3*n", "n + 1", "m + n", "m*m", "2*m*n", "(m + 1)//2", "(n + 3)//4", "m*n//2"]


@RUNS
@given(
    st.lists(st.sampled_from(VALUES), min_size=2, max_size=3, unique=True),
    st.sampled_from(VALUES),
    st.booleans(),
    st.sampled_from(["split", "merge", "ratio", "hole"]),
)
def test_a_name_with_two_values_against_numpy(values: list[str], other: str, positive: bool, call: str) -> None:
    held = []
    for m, n in itertools.product(range(1 if positive else 0, 12), repeat=2):
        k = eval(values[0], {"m": m, "n": n})
        if all(eval(value, {"m": m, "n": n}) == k for value in values):
            held.append({"k": k, "m": m, "n": n})
    try:
        f = build([*(M_N if positive else []), *(("k", "==", value) for value in values)])
    except ValueError:
        assert not held
        return
    shape, target = {
        "split": (("m", "k"), ("m", other)),
        "merge": (("m", other), ("m", "k")),
        "ratio": (("k", "m"), (other, -1)),
        "hole": (("k", "m"), ("n", -1)),
    }[call]
    answer = sr.reshape(sr.as_shape(shape), [d if d == -1 else sr.dim(d) for d in target], facts=f)
    least, most = f.bounds(sub(sr.dim("m*k"), sr.dim(f"m*({other})")))
    for sizes in held:
        assert f.holds(sizes)
        gap = sizes["m"] * (sizes["k"] - eval(other, dict(sizes)))
        assert (least is None or least <= gap) and (most is None or gap <= most), (f, sizes)
        real_shape, real_target = ([d if d == -1 else eval(str(d), dict(sizes)) for d in s] for s in (shape, target))
        try:
            real = np.empty(real_shape, bool).reshape(real_target).shape
        except ValueError:
            assert not isinstance(answer, Known), (f, answer, sizes)
        else:
            assert not isinstance(answer, Refused), (f, answer, sizes)
            if isinstance(answer, Known):
                assert sr.dims.substitute_shape(answer.value, sizes) == real, (f, answer, sizes)


@st.composite
def two_orders(draw: st.DrawFn) -> tuple[list[tuple[str, str, str | int]], list[tuple[str, str, str | int]]]:
    """The same facts in two orders, products and divisions of names among them."""
    stated = draw(mixed_stated_facts())
    for name in draw(st.lists(st.sampled_from(NAMES), max_size=2)):
        a, b = draw(st.permutations([n for n in NAMES if n != name]))
        shape = draw(st.sampled_from(["{a}*{b}", "{a}*{a}", "{a} + {b}", "{a} - {b}", "3*{a}", "{a}*{a}//4"]))
        stated.append((name, "==", shape.format(a=a, b=b)))
    return stated, draw(st.permutations(stated))


@RUNS
@given(two_orders(), formulas(), shapes(max_rank=2), shapes(max_rank=2))
def test_the_order_of_the_facts_changes_nothing(
    orders: tuple[list[tuple[str, str, str | int]], list[tuple[str, str, str | int]]],
    text: str,
    one: tuple[str, ...],
    two: tuple[str, ...],
) -> None:
    def answers(f: sr.Facts) -> object:
        a, b = seen(one), seen(two)
        return (
            [(f.low(name), f.high(name), f.simplify(name)) for name in NAMES],
            f.bounds(text),
            f.simplify(text),
            sr.broadcast(a, b, facts=f),
            sr.reshape(a, b, facts=f),
            sr.squeeze(a, facts=f),
            sr.index((*a, "k"), (..., slice(1, None)), facts=f),
        )

    held: list[sr.Facts] = []
    for stated in orders:
        try:
            held.append(build(stated))
        except ValueError:
            pass
    if len(held) == 2:
        assert answers(held[0]) == answers(held[1]), orders
    for f in held if len(held) == 1 else ():
        # Z3 has a work limit: it can prove that the first few facts contradict each other, and leave them all open.
        every = itertools.product(range(9), repeat=len(NAMES))
        assert not any(f.holds(dict(zip(NAMES, values, strict=True))) for values in every), orders


SLOW = "99*x//100 + 1"  # x <= y and y <= SLOW lower x and y by a small step in each round.


def test_bounds_that_settle_slowly_are_no_contradiction() -> None:
    # sofeikov/shaperules#304: facts that needed more than 200 rounds raised `Contradiction`, and a case was dropped.
    from shaperules.facts import Contradiction

    f = sr.Facts().at_most("x", "y").at_most("y", SLOW).at_most("x", "z")
    assert isinstance(sr.index(("z",), slice(0, 1000), facts=f), Unknown)
    assert isinstance(layout.index(layout.c_order(("z",)), slice(0, 1000), facts=f), Unknown)
    chain = Chain({"z": ("z",)}, [Step("index", Ref("z"), slice(0, 1000)), Step("broadcast", Ref(0), (5,))])
    five = {"x": 0, "y": 0, "z": 5}
    assert f.holds(five) and sr.requires(chain, facts=f).guard.holds(five)
    assert any(r.shapes[1] == (5,) for r in sr.repair_graph(chain, facts=f, allow_guarded=True))
    assert sr.Facts().at_most("x", 1000).at_most("x", "y").at_most("y", SLOW).holds({"x": 0, "y": 0})
    g = sr.Facts().equal("k", "50*b").at_most("a", "b").at_most("k", "51*a - 1000")
    assert g.holds({"a": 1000, "b": 1000, "k": 50000})
    with pytest.raises(Contradiction):
        sr.Facts().equal("b", "2*a + 1").at_most("b", "a")


def test_a_long_chain_gives_the_same_bounds_in_each_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from shaperules import facts as module

    chain: list[tuple[str, str, Any]] = [(f"x{i}", "<=", sr.sym(f"x{i + 1}")) for i in range(120)]
    # The names of the second chain fall: one round over the sorted facts takes a bound one name further.
    falling: list[tuple[str, str, Any]] = [(f"x{90 - i}", "<=", sr.sym(f"x{89 - i}")) for i in range(30)]
    for stated, first, last in ((chain, "x0", "x120"), (falling, "x90", "x60")):
        for order in (stated, stated[::-1]):
            assert isinstance(sr.index((first,), slice(1, None), facts=module._stated(tuple(order))), Unknown)
            assert module._stated(((first, ">=", 1), *order)).low(last) == 1
        # However few the rounds for each set of facts, there is one for each bound.
        monkeypatch.setattr(module, "_ROUNDS", 0)


def test_facts_do_not_depend_on_the_hash_seed() -> None:
    # The pairs `x != y` were gone through in the order of a set: this chain raised for the seed 4 and not for 0.
    # With ten rounds, too few for the chain, the bounds show the order of the pairs.
    code = """
from shaperules.dims import sym
from shaperules import facts
names = [f"x{i}" for i in range(60)]
pairs = [(a, b) for a, b in zip(names, names[1:])]
stated = (*((a, "<=", sym(b)) for a, b in pairs), *((min(p), "!=", sym(max(p))) for p in pairs))
f = facts._stated(stated)
print(f.low("x59"), f.bounds("x30"))
facts._ROUNDS = 10 - len(pairs)
f = facts._stated(stated)
print([f.low(name) for name in names])
"""
    found = set()
    for seed in ("0", "4"):
        done = subprocess.run(
            [sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True
        )
        assert done.stdout.startswith("59 (30, None)\n"), done.stderr
        found.add(done.stdout)
    assert len(found) == 1


@RUNS
@given(
    st.lists(
        st.sampled_from(
            [("x", "<=", "z"), ("z", "<=", "x + 40"), ("z", ">=", 3), ("w", "==", "x + z"), ("x", "<=", 1000)]
        ),
        unique=True,
    ),
    st.sampled_from(["z", "x", "y", "w", "z + 1"]),
    st.sampled_from([slice(0, 1000), slice(1, None), slice(0, 300), slice(-1, None), slice(500, 1000)]),
)
def test_facts_that_settle_slowly_against_numpy(
    more: list[tuple[str, str, str | int]], size: str, key: slice
) -> None:
    f = build([("x", "<=", "y"), ("y", "<=", SLOW), *more])
    answer = sr.index((size,), key, facts=f)
    held = 0
    for x, y, z in itertools.product((0, 1, 2, 40, 90, 101), (0, 1, 2, 40, 90, 101), (0, 1, 3, 5, 41, 301, 1200)):
        sizes = {"x": x, "y": y, "z": z, "w": x + z}
        if f.holds(sizes):
            held += 1
            want = np.empty(sr.forms.evaluate(sr.parse(size), sizes))[key].shape
            assert not isinstance(answer, Refused)
            if isinstance(answer, Known):
                assert sr.dims.substitute_shape(answer.value, sizes) == want, (f, size, key, sizes)
    assert held


@pytest.mark.parametrize("make", [lambda: sr.Mask(("n",)).length, lambda: sr.fresh("k"), lambda: sr.sym("k")])
def test_a_fresh_name_with_a_bound_next_to_a_fixed_name(make: Callable[[], Any]) -> None:
    # Issue #315: once some name had a fixed value, a size as the bound of `k#1` was refused as "not a size formula".
    k = make()
    for name, value in (("h", 3), ("h", "2*c"), ("h", "c"), ("n", 3), ("n", "2*c"), ("n", "m")):
        for f in (sr.Facts().equal(name, value).at_most(k, "n"), sr.Facts().at_most(k, "n").equal(name, value)):
            assert f.bounds(sub("n", k))[0] == 0
            assert f.high(k) == (3 if (name, value) == ("n", 3) else None)
        both = sr.cases.compare(k, "<=", "n") & sr.cases.compare(name, "==", value)
        assert both.as_facts() == sr.Facts().at_most(k, "n").equal(name, value)
    # Two facts that do contradict each other still say so.
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().at_least(k, 4).at_most(k, "n").equal("n", 3)


def test_a_mask_as_an_index_with_its_bound_and_a_fixed_name() -> None:
    # Issue #315: the length's bound next to a known size gives the answer of the bound alone.
    mask = sr.Mask(("n",))
    bounded = sr.Facts().at_most(mask.length, "n")
    for facts in (bounded, bounded.equal("h", 3), sr.Facts().equal("h", 3).at_most(mask.length, "n")):
        assert sr.index(("n", "d"), mask, facts=facts) == Known((mask.length, sr.sym("d")))


def test_a_chain_of_26_product_equalities_bounds_work(monkeypatch: pytest.MonkeyPatch) -> None:
    # sofeikov/shaperules#320: substitute must not multiply single-term factors one by one,
    # and equations dropped by _add_fixed for size limits must not trigger _other_values rebuilds.
    import inspect

    from shaperules import forms

    chain = sr.cases.all_of(*(sr.cases.compare(f"x{i}", "==", f"x{i + 1}*x{i + 2}") for i in range(26)))
    orig_mul = forms.mul
    sub_mul_calls = 0
    total_mul_calls = 0

    def counting_mul(a: sr.PolyForm, b: sr.PolyForm) -> sr.PolyForm:
        nonlocal sub_mul_calls, total_mul_calls
        total_mul_calls += 1
        frame = inspect.currentframe()
        if frame is not None and frame.f_back is not None and frame.f_back.f_code.co_name == "substitute":
            sub_mul_calls += 1
        return orig_mul(a, b)

    monkeypatch.setattr(forms, "mul", counting_mul)
    f = chain.as_facts()
    assert sub_mul_calls == 0
    assert total_mul_calls < 15_000
    assert f._others == ()
    assert isinstance(sr.index(("x3",), slice(1, None), facts=f), Unknown)

    # An algebraically open alternative equation alongside the chain still builds its other map.
    combined = sr.cases.all_of(
        *(sr.cases.compare(f"x{i}", "==", f"x{i + 1}*x{i + 2}") for i in range(26)),
        sr.cases.compare("d", "==", "h*w"),
        sr.cases.compare("d", "==", "64*g"),
    ).as_facts()
    assert len(combined._others) == 1
    assert combined.bounds("n*d - n*h*w") == (0, 0)
    assert combined.bounds("n*d - n*64*g") == (0, 0)


@pytest.mark.parametrize(
    ("stated", "all_raise"),
    [
        # sofeikov/shaperules#345: Z3 proves the contradiction on a 3-fact prefix and hits its work limit on all 4.
        ([("at_least", "e", 3), ("equal", "b", "d+e"), ("equal", "b", "2*a"), ("equal", "b", "c*d*e")], False),
        ([("at_least", "n", 3), ("at_most", "n", "m"), ("at_most", "m", 2)], True),
        ([("equal", "a", "b+1"), ("equal", "a", "2*b"), ("at_most", "a", 1)], True),
        ([("equal", "k", "n+1"), ("equal", "m", "n+1"), ("equal", "n", "k*m")], True),
    ],
)
def test_contradicting_facts_in_every_order(stated: list[tuple[str, str, str | int]], all_raise: bool) -> None:
    from shaperules.facts import Contradiction

    raised = 0
    accepted: list[sr.Facts] = []
    for order in itertools.permutations(stated):
        f = sr.Facts()
        try:
            for method, left, right in order:
                f = getattr(f, method)(left, right)
        except Contradiction:
            raised += 1
        else:
            accepted.append(f)
    if all_raise:
        assert raised == len(list(itertools.permutations(stated)))
    else:
        names = sorted(
            {
                n
                for _, left, right in stated
                for n in (left, *(sr.dims.names(right) if isinstance(right, str) else ()))
            }
        )
        for f in accepted:
            assert not any(
                f.holds(dict(zip(names, vals, strict=True)))
                for vals in itertools.product(range(6), repeat=len(names))
            )


def test_holds_runs_nfkc_and_validation() -> None:
    facts = sr.Facts().rank_at_least("B", 2)
    assert facts.holds({}, runs={"B": (2, 3)}) is True
    assert facts.holds({}, runs={"\uff22": (2, 3)}) is True
    assert facts.holds({}, runs={"B": (2, 3), "\uff22": (2, 3)}) is True
    assert facts.holds({}, runs={"\uff22": (2,)}) is False
    for bad_runs in ({"B": (2, 3), "\uff22": (4, 5)}, {"\uff22": (4, 5), "B": (2, 3)}):
        with pytest.raises(ValueError, match="run 'B' is given two sizes"):
            facts.holds({}, runs=bad_runs)
    for bad_val in ("23", b"23", bytearray(b"23"), 23, {1: 2, 3: 4}):
        with pytest.raises(TypeError, match="are a sequence"):
            facts.holds({}, runs={"B": bad_val})  # type: ignore[dict-item]


def test_chained_quadratic_equalities_stay_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from shaperules import _smt, facts, forms

    # Disable Z3 only so this regression test isolates polynomial substitution work.
    monkeypatch.setattr(_smt, "unique_from_stated", lambda *a, **kw: ("unknown", {}))

    for n in (10, 20, 40):
        stated = tuple((f"x{i}", "==", sr.dim(f"x{i + 1}*x{i + 1} + 1")) for i in range(n))
        f = object.__new__(facts.Facts)
        f._set(stated)
        assert all(
            not isinstance(v, sr.PolyForm) or (len(v.terms) <= forms.MAX_TERMS and forms.within(v))
            for v in f._fixed.values()
        )
        assert f._others == ()

    for stated in (
        tuple((f"x{i}", "==", sr.dim(f"(x{i + 1} + x{i + 2})*(x{i + 1} + x{i + 2})")) for i in range(10)),
        tuple((f"x{i}", "==", sr.dim(f"x{i + 1}*x{i + 2} + 1")) for i in range(15)),
    ):
        f = object.__new__(facts.Facts)
        f._set(stated)
        assert all(
            not isinstance(v, sr.PolyForm) or (len(v.terms) <= forms.MAX_TERMS and forms.within(v))
            for v in f._fixed.values()
        )

    # Normal chains keep their exact simplified values.
    monkeypatch.undo()
    normal = sr.Facts().equal("x0", "x1*x1 + 1").equal("x1", "x2 + 1").equal("x2", 2)
    assert normal.simplify("x0") == 10
    assert normal.simplify("x1") == 3
    chain = sr.Facts().equal("a", "b + 1").equal("b", "c + 2").equal("c", 3)
    assert chain.simplify("a") == 6


def test_plain_eq_facts_skip_smt_while_preserving_coupled_proofs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #436: pure `plain_eq` + bounds/exclusions/divisors skip SMT; coupled proofs remain exact."""
    from shaperules import _smt, dims

    unique_calls = 0
    prove_poly_calls = 0
    orig_unique = _smt.unique_from_stated
    orig_prove = _smt.prove_poly

    def count_unique(*args: Any, **kwargs: Any) -> Any:
        nonlocal unique_calls
        unique_calls += 1
        return orig_unique(*args, **kwargs)

    def count_prove(*args: Any, **kwargs: Any) -> Any:
        nonlocal prove_poly_calls
        prove_poly_calls += 1
        return orig_prove(*args, **kwargs)

    monkeypatch.setattr(_smt, "unique_from_stated", count_unique)
    monkeypatch.setattr(_smt, "prove_poly", count_prove)

    facts = (
        sr.Facts()
        .equal("a", "b")
        .equal("c", "d")
        .not_equal("a", 1)
        .not_equal("c", 1)
        .multiple_of("a", 2)
        .at_least("e", 2)
        .at_most("e", 10)
    )
    assert dims.equal("a", "b", facts) is True
    assert dims.equal("a", "c", facts) is False
    assert dims.equal("a", "e", facts) is False
    assert dims.equal("b + e", "a + e", facts) is True
    assert unique_calls == 0
    assert prove_poly_calls == 0

    monkeypatch.undo()

    # Nonlinear equality: c <= 2, c != 1 => c in {0, 2} => c*c == 2*c.
    nl = sr.Facts().at_most("c", 2).not_equal("c", 1)
    assert dims.equal("c*c", "2*c", nl) is True

    # Floor equality: x % 2 == 0 => 2*(x//2) == x.
    ev = sr.Facts().multiple_of("x", 2)
    assert dims.equal("2*(x//2)", "x", ev) is True

    # 3-cycle inequality: a <= b, b <= c, c <= a => a == c.
    cyc = sr.Facts().at_most("a", "b").at_most("b", "c").at_most("c", "a")
    assert dims.equal("a", "c", cyc) is True

    # Pairwise inequality: x <= 1, y <= 1, x != y => x + y == 1.
    pair = sr.Facts().at_most("x", 1).at_most("y", 1).not_equal("x", "y")
    assert dims.equal("x + y", 1, pair) is True

    # Mix of plain_eq and two non-eq inequalities still triggers SMT / exact propagation.
    mixed = sr.Facts().equal("x", "z").at_most("z", "2 - y").at_most("y", "x").at_least("y", 1)
    assert dims.equal("x", 1, mixed) is True
    assert dims.equal("y", 1, mixed) is True
    assert dims.equal("z", 1, mixed) is True


def test_chain_of_floored_halves_bounds_work(monkeypatch: pytest.MonkeyPatch) -> None:
    # Chained floored halves within MAX_DEPTH / MAX_ATOMS keep exact bounds without Z3 fallbacks.
    from shaperules import _smt, forms

    _smt._unique_from_stated_cached.cache_clear()
    _smt._rewritten.cache_clear()

    counts = {"solve": 0, "mul_bounded": 0}
    orig_solve = _smt._solve_unique_impl
    orig_mul_bounded = forms._mul_bounded

    def count_solve(*args: Any, **kwargs: Any) -> Any:
        counts["solve"] += 1
        return orig_solve(*args, **kwargs)

    def count_mul_bounded(*args: Any, **kwargs: Any) -> Any:
        counts["mul_bounded"] += 1
        return orig_mul_bounded(*args, **kwargs)

    monkeypatch.setattr(_smt, "_solve_unique_impl", count_solve)
    monkeypatch.setattr(forms, "_mul_bounded", count_mul_bounded)

    n = 6
    f = sr.Facts()
    for i in range(n):
        f = f.equal(f"x{i}", f"(x{i + 1} + {i}*x{i + 2} + 1)//2")

    assert counts["solve"] == 0
    assert counts["mul_bounded"] == 0
    assert len(f._stated) == n
    for i in range(n + 2):
        assert f.bounds(f"x{i}") == (0, None)

    for tail in ((0, 0), (2, 3)):
        vals = {n: tail[0], n + 1: tail[1]}
        for i in range(n - 1, -1, -1):
            vals[i] = (vals[i + 1] + i * vals[i + 2] + 1) // 2
        named = {f"x{i}": v for i, v in vals.items()}
        assert f.holds(named) is True
        bad = dict(named)
        bad["x0"] = vals[0] + 1
        assert f.holds(bad) is False

    assert sr.fmt(f.simplify("x5")) == "2*x7+(x6+x7+1)//2"
    assert sr.fmt(f.simplify("x4")) == "2*x6+x7+(x6+x7+3)//4"
    assert len(f._others) == 1

    # Pinning the tail pins x0; contradicting it raises Contradiction.
    monkeypatch.undo()
    from shaperules import facts as facts_mod

    pinned = f.equal("x6", 0).equal("x7", 0)
    assert pinned.simplify("x0") == 0
    with pytest.raises(facts_mod.Contradiction):
        pinned.at_least("x0", 1)


def test_facts_cap_and_others_cap() -> None:
    from shaperules import facts as facts_mod

    f = sr.Facts()
    for i in range(facts_mod.MAX_FACTS):
        f = f.at_least(f"x{i}", 1)
    assert len(f._stated) == facts_mod.MAX_FACTS
    # Restating an identical fact is idempotent and does not exceed MAX_FACTS.
    assert f.at_least("x0", 1) is f
    with pytest.raises(ValueError, match=f"at most {facts_mod.MAX_FACTS} stated facts"):
        f.at_least("overflow", 1)

    # Alternate substitution maps in `_others` are capped at `_MAX_OTHERS`.
    multi = sr.Facts()
    for i in range(12):
        multi = multi.equal("d", f"a{i}*b{i}")
    assert len(multi._others) <= facts_mod._MAX_OTHERS


def test_bounds_do_not_weaken_under_upper_bounds() -> None:
    # sofeikov/shaperules#461: adding a true upper bound or equality must not loosen
    # SOS quadratic, floor-division relaxation, or swap bounds.
    f = sr.Facts().at_least("n", 64)
    f_capped = f.at_most("n", 512)
    assert sr.slice_length("n - n//2", slice(None, 8), facts=f) == Known(8)
    assert sr.slice_length("n - n//2", slice(None, 8), facts=f_capped) == Known(8)
    assert sr.dims.bounds("n - n//2", f) == (32, None)
    assert sr.dims.bounds("n - n//2", f_capped) == (32, 256)

    # Halved / floor-divided forms and negated variants under caps.
    assert sr.dims.bounds("n//2 - n", f) == (None, -32)
    assert sr.dims.bounds("n//2 - n", f_capped) == (-256, -32)
    assert sr.dims.bounds("n - (n + 1)//2", f) == (32, None)
    assert sr.dims.bounds("n - (n + 1)//2", f_capped) == (32, 256)
    f10 = sr.Facts().at_least("n", 10)
    f10_100 = f10.at_most("n", 100)
    assert sr.dims.bounds("n - n//3", f10) == (7, None)
    assert sr.dims.bounds("n - n//3", f10_100) == (7, 67)
    assert sr.dims.bounds("n//3 - n", f10) == (None, -7)
    assert sr.dims.bounds("n//3 - n", f10_100) == (-67, -7)
    assert sr.dims.bounds("n - n//4", sr.Facts().at_least("n", 16)) == (12, None)
    assert sr.dims.bounds("n - n//4", sr.Facts().at_least("n", 16).at_most("n", 100)) == (12, 75)
    assert sr.dims.bounds("2*(n//2) - n", sr.Facts()) == (-1, 0)
    assert sr.dims.bounds("2*(n//2) - n", f10_100) == (-1, 0)
    assert sr.dims.bounds("n - k//2", sr.Facts().at_most("k", "n")) == (0, None)
    assert sr.dims.bounds("n - k//2", sr.Facts().at_most("k", "n").at_most("n", 100)) == (0, 100)
    nested_lo, nested_hi = sr.dims.bounds("n - (n - n//2)//2", f)
    nested_cap_lo, nested_cap_hi = sr.dims.bounds("n - (n - n//2)//2", f_capped)
    assert nested_lo is not None and nested_lo >= 48 and nested_hi is None
    assert nested_cap_lo is not None and nested_cap_lo >= nested_lo
    assert nested_cap_hi is not None and nested_cap_hi <= 384

    # Multivariate quadratics / SOS and negated SOS under upper bounds.
    square = "n*n - 2*n*m + m*m"
    neg_square = "-n*n + 2*n*m - m*m"
    caps = sr.Facts().at_most("n", 10).at_most("m", 10)
    box = caps.at_least("n", 5).at_least("m", 5)
    assert sr.dims.bounds(square, sr.Facts()) == (0, None)
    assert sr.dims.bounds(square, caps) == (0, 200)
    assert sr.dims.bounds(square, box) == (0, 150)
    assert sr.dims.bounds(neg_square, sr.Facts()) == (None, 0)
    assert sr.dims.bounds(neg_square, caps) == (-200, 0)
    assert sr.dims.bounds(neg_square, box) == (-150, 0)
    assert sr.dims.bounds("n*n - 2*n + m*m - 2*m", sr.Facts()) == (-2, None)
    assert sr.dims.bounds("n*n - 2*n + m*m - 2*m", caps) == (-2, 200)
    assert sr.dims.bounds("n*n - 2*n*m + m*m + k - k//2", sr.Facts()) == (0, None)
    assert sr.dims.bounds("n*n - 2*n*m + m*m + k - k//2", caps.at_most("k", 20)) == (0, 210)

    # Formula equalities do not drop bounds that held on the original names.
    assert sr.dims.bounds(square, sr.Facts().equal("n", "a*b")) == (0, None)
    assert sr.dims.bounds("n - n//2", f.equal("n", "a*b")) == (32, None)
    assert sr.dims.bounds("n - n//2", f_capped.equal("n", "a*b")) == (32, 256)
    assert sr.dims.bounds("n - k", sr.Facts().at_most("k", "n").equal("k", "2*a")) == (0, None)
    assert sr.dims.bounds("n - k", sr.Facts().at_most("k", "n").equal("k", "a*b")) == (0, None)
    assert sr.dims.bounds("n - m", sr.Facts().at_most("m", "k").at_most("k", "n").equal("k", "2*a")) == (0, None)
    assert sr.dims.bounds("n - k//2", sr.Facts().at_most("k", "n").equal("k", "a*b")) == (0, None)


@st.composite
def _monotonicity_expr(draw: st.DrawFn) -> sr.Dim:
    kind = draw(st.sampled_from(["formula", "diff", "diff_div", "quad", "neg_quad"]))
    if kind == "formula":
        return seen([draw(formulas())])[0]
    if kind == "diff":
        a, b = seen([draw(formulas()), draw(formulas())])
        assume(not isinstance(a, sr.AnyDim) and not isinstance(b, sr.AnyDim))
        return sub(a, b)
    if kind == "diff_div":
        a, b = seen([draw(formulas()), draw(formulas())])
        assume(not isinstance(a, sr.AnyDim) and not isinstance(b, sr.AnyDim))
        d = draw(st.integers(2, 4))
        if draw(st.booleans()):
            return sub(a, sr.dims.floordiv(b, d))
        return sub(sr.dims.floordiv(a, d), b)
    a_name, b_name = draw(st.permutations(NAMES[:3]))[:2]
    c = draw(st.integers(-3, 3))
    if kind == "quad":
        return sr.parse(f"{a_name}*{a_name} - 2*{a_name}*{b_name} + {b_name}*{b_name} + {c}*{a_name}")
    return sr.parse(f"-{a_name}*{a_name} + 2*{a_name}*{b_name} - {b_name}*{b_name} + {c}*{a_name}")


@st.composite
def _extra_bound_fact(draw: st.DrawFn) -> tuple[str, str, int | str]:
    name = draw(st.sampled_from(NAMES))
    kind = draw(st.sampled_from(["at_least", "at_most_int", "at_most_other", "not_equal", "multiple_of"]))
    if kind == "at_least":
        return ("at_least", name, draw(st.integers(0, 10)))
    if kind == "at_most_int":
        return ("at_most", name, draw(st.integers(0, 10)))
    if kind == "at_most_other":
        other = draw(st.sampled_from([n for n in NAMES if n != name]))
        shift = draw(st.sampled_from(["", "-1", "+1", "*2"]))
        return ("at_most", name, f"{other}{shift}")
    if kind == "not_equal":
        return ("not_equal", name, draw(st.integers(0, 4)))
    return ("multiple_of", name, draw(st.sampled_from([2, 3, 4])))


@RUNS
@given(_monotonicity_expr(), facts(), _extra_bound_fact())
def test_bounds_are_monotonic_under_added_bounds(
    size: sr.Dim, f: sr.Facts, step: tuple[str, str, int | str]
) -> None:
    assume(not isinstance(size, sr.AnyDim))
    method, name, bound = step
    try:
        tighter = getattr(f, method)(name, bound)
    except ValueError:
        assume(False)
    low, high = f.bounds(size)
    new_low, new_high = tighter.bounds(size)
    if low is not None:
        assert new_low is not None and new_low >= low, (size, f, step, (low, high), (new_low, new_high))
    if high is not None:
        assert new_high is not None and new_high <= high, (size, f, step, (low, high), (new_low, new_high))


def test_reshape_and_requires_negative_size_under_facts() -> None:
    """Issue #460: negative target sizes or factored quotients under Facts never raise ValueError."""
    from shaperules.cases import FALSE

    f_m3 = sr.Facts().equal("m", 3)
    # Exact reproducers from #460.
    r1 = sr.reshape(("n",), ("n", "m-5", -1), facts=f_m3)
    assert isinstance(r1, Refused) and r1.refusal.kind == "reshape-two-unknowns"
    repro_chain = Chain({"x": ("b",)}, [Step("reshape", Ref("x"), ("b", "t-k+1", -1))])
    f_tk = sr.Facts().equal("t", 1).equal("k", 4)
    for no_copy in (False, True):
        pre = sr.requires(repro_chain, facts=f_tk, no_copy=no_copy)
        assert pre.complete is True and pre.guard == FALSE and pre.paths == ()

    # Layout and text-form newshape.
    assert isinstance(sr.layout.reshape(sr.layout.c_order(("n",)), ("n", "m-5", -1), facts=f_m3), Refused)
    assert isinstance(sr.reshape("n", "n, m-5, -1", facts=f_m3), Refused)

    # Negative quotients other than -1 (`q = -2, -3`).
    assert isinstance(sr.reshape(("n", 2), ("n", "m-8", -1), facts=sr.Facts().equal("m", 5)), Refused)
    assert isinstance(sr.reshape(("3*n",), ("n", "m-5", -1), facts=f_m3), Refused)
    assert isinstance(sr.reshape(("n", "k"), ("n", "m-5", -1), facts=f_m3.equal("k", 3)), Refused)

    # No literal -1 (two doubtful sizes); unreduced symbolic division has cases=None.
    r_two_a = sr.reshape(("n",), ("n", "a-5", "b-5"), facts=sr.Facts().equal("a", 3))
    assert isinstance(r_two_a, Unknown)
    r_two_b = sr.reshape(("3*n",), ("n", "m-5", "k-1"), facts=f_m3)
    assert isinstance(r_two_b, Unknown)

    # Satisfiable >= 0 branch (only at 0) still exercises factored quotient reduction.
    f_b0 = sr.Facts().equal("b", 0)
    assert isinstance(sr.reshape(("n", "a"), ("n", "b-2*a", -1), facts=f_b0), Refused)
    assert isinstance(sr.reshape(("n", "a"), ("n", "b-2*a", "c-1"), facts=f_b0), Unknown)
    assert isinstance(sr.reshape(("n", "2-k"), ("n", "m-5", -1), facts=sr.Facts().equal("m", "2*k+1")), Refused)
    assert isinstance(sr.reshape(("n", "a"), ("n", "m-2", -1), facts=sr.Facts().equal("m", "2-2*a")), Refused)

    # Non-_signed path where facts make total negative or zero while target is non-negative.
    f_k2 = sr.Facts().at_least("k", 2).equal("m", "2*k-4")
    assert isinstance(sr.reshape(("n", "2-k"), ("n", "m", -1), facts=f_k2), Refused)
    assert isinstance(sr.reshape(("n", "2-k", "a"), ("n", "m", -1), facts=f_k2), Unknown)

    # Symbolic negative numerator `q` and negative denominator in `_factored_reshape`.
    assert isinstance(sr.reshape(("n", "a"), ("n", "m-5", "k-1"), facts=f_m3), Unknown)
    assert isinstance(sr.reshape(("n", "a"), ("n", "m-5", "k-1"), facts=f_m3.multiple_of("a", 2)), Unknown)
    assert isinstance(sr.reshape(("n", "a*c"), ("n", "b-2*a", -1), facts=f_b0), Refused)
    assert isinstance(sr.reshape(("n", "a"), ("n", "b-2*a", -1), facts=f_b0.equal("a", 0).multiple_of("a", 2)), Refused)

    # Cross-dialect checks: no dialect raises ValueError.
    for lib_name in ("jax", "torch", "mlx", "array-api-strict"):
        dialect = sr.library(lib_name)
        ans = dialect.reshape(("n",), ("n", "m-5", -1), facts=f_m3)
        assert isinstance(ans, Unknown if lib_name == "mlx" else Refused), (lib_name, ans)
        ans2 = dialect.reshape(("n",), ("n", "a-5", "b-5"), facts=sr.Facts().equal("a", 3))
        assert isinstance(ans2, Refused if lib_name in ("jax", "torch") else Unknown), (lib_name, ans2)

    # Target equal to -1 under facts: with -1 refuses, without -1 resolves using live reading.
    assert isinstance(sr.reshape(("n",), ("n", "m-4", -1), facts=f_m3), Refused)
    r_m4 = sr.reshape(("n",), ("n", "m-4"), facts=f_m3)
    assert isinstance(r_m4, Unknown) and r_m4.likely == Known((sr.dim("n"), 1))
    assert r_m4.cases is not None and r_m4.cases.at({"n": 2, "m": 3}) == Known((2, 1))
    assert isinstance(r_m4.cases.at({"n": 0, "m": 3}), Refused)

    # Conditionally vs unconditionally negative in requires, and multi-path pin before reshape.
    pre_no_hole = sr.requires(Chain({"x": ("b",)}, [Step("reshape", Ref("x"), ("b", "t-k+1"))]), facts=f_tk)
    assert pre_no_hole.complete is True and str(pre_no_hole.guard) == "b >= 1"
    pre_cond = sr.requires(Chain({"x": ("b",)}, [Step("reshape", Ref("x"), ("b", "t-k+1"))]))
    assert pre_cond.complete is True and len(pre_cond.paths) == 2
    multi = Chain(
        {"x": ("b",), "y": ("m",), "z": (3,)},
        [Step("broadcast", Ref("y"), Ref("z")), Step("reshape", Ref("x"), ("b", "m-5", -1))],
    )
    assert sr.requires(multi).guard is not None

    # Zero sizes alongside negative / -1 sizes.
    assert isinstance(sr.reshape((0,), (0, "m-5", -1), facts=f_m3), Refused)
    assert isinstance(sr.reshape(("n",), (0, "m-5", -1), facts=f_m3), Refused)
    assert isinstance(sr.reshape(("n",), ("n", "m-5", -1), facts=f_m3.equal("n", 0)), Refused)
    assert isinstance(sr.reshape(("n",), ("n", "m-3", -1), facts=f_m3), Refused)
    assert isinstance(sr.reshape(("n", "a"), ("n", "b-2*a", -1), facts=f_b0.equal("a", 0)), Refused)

    # More than _SIGNED_MOST doubtful sizes with one pinned negative does not leak dead plain branch as likely.
    r_many = sr.reshape(("n",), ("n", "a-5", "b-5", "c-5", "d-5", -1), facts=sr.Facts().equal("a", 3))
    assert isinstance(r_many, Unknown) and r_many.likely is None


@RUNS
@given(
    st.sampled_from([("n",), ("3*n",), ("n", "a"), ("n", 2), ("n", "k"), (0,)]),
    st.integers(1, 6),
    st.integers(0, 5),
    st.sampled_from(["hole", "none", "doubt"]),
    st.sampled_from(["eq_int", "eq_zero_sym"]),
)
def test_reshape_and_requires_negative_target_under_facts(
    src: tuple[str | int, ...],
    offset: int,
    m_val: int,
    extra: str,
    fact_kind: str,
) -> None:
    """Property test drawing target expressions made negative (or zero) by Facts, checking reshape and requires."""
    if fact_kind == "eq_int":
        target_dim = f"m-{offset}"
        given = sr.Facts().equal("m", m_val)
        check_names = sorted({n for d in src if isinstance(d, str) for n in dim_names(d)} | {"m", "n"})
        dst_vars: dict[str, Callable[[dict[str, int]], int]] = {target_dim: lambda s: s["m"] - offset}
    else:
        target_dim = "m-2*a"
        given = sr.Facts().equal("m", 0)
        check_names = sorted({n for d in src if isinstance(d, str) for n in dim_names(d)} | {"m", "a", "n"})
        dst_vars = {target_dim: lambda s: s["m"] - 2 * s["a"]}

    dst: list[str | int] = ["n", target_dim]
    if extra == "hole":
        dst.append(-1)
    elif extra == "doubt":
        dst.append("k-1")
        if "k" not in check_names:
            check_names.append("k")
            check_names.sort()
        dst_vars["k-1"] = lambda s: s["k"] - 1
    dst_tuple = tuple(dst)

    answer = sr.reshape(src, dst_tuple, facts=given)
    pre = sr.requires(Chain({"x": src}, [Step("reshape", Ref("x"), dst_tuple)]), facts=given)

    # Instantiate concrete sizes satisfying the facts and verify against NumPy.
    domains = [
        [m_val] if name == "m" and fact_kind == "eq_int" else ([0] if name == "m" else [0, 1, 2, 3])
        for name in check_names
    ]
    for values in itertools.product(*domains):
        sizes = dict(zip(check_names, values, strict=True))
        if not given.holds(sizes):
            continue
        real_src = tuple(d if isinstance(d, int) else sr.substitute(sr.dim(d), sizes) for d in src)
        real_dst = tuple(
            d if isinstance(d, int) else dst_vars[d](sizes) if d in dst_vars else sr.substitute(sr.dim(d), sizes)
            for d in dst_tuple
        )
        try:
            made: tuple[int, ...] | None = np.zeros(real_src).reshape(real_dst).shape
        except ValueError:
            made = None
        if isinstance(answer, Known):
            assert made == tuple(sr.substitute(d, sizes) for d in answer.value), (src, dst_tuple, given, sizes, answer)
        elif isinstance(answer, Refused):
            assert made is None, (src, dst_tuple, given, sizes, made, answer)
        elif answer.cases is not None:
            got = answer.cases.at(sizes)
            if isinstance(got, Known):
                assert made == tuple(sr.substitute(d, sizes) for d in got.value), (
                    src,
                    dst_tuple,
                    given,
                    sizes,
                    got,
                    made,
                )
            else:
                assert made is None, (src, dst_tuple, given, sizes, got, made)
        if pre.complete:
            assert pre.guard.holds(sizes) == (made is not None), (src, dst_tuple, given, sizes, pre.guard, made)
        else:
            if pre.guard.holds(sizes):
                assert made is not None, (src, dst_tuple, given, sizes, pre.guard)
            if made is not None:
                assert pre.necessary.holds(sizes), (src, dst_tuple, given, sizes, pre.necessary)


def test_reshape_negative_one_with_equal_and_floor_facts() -> None:
    heads = sr.Facts().equal("d", "h*hd").at_least("h", 1).at_least("b", 1).at_least("t", 1)
    b, t, h, hd, n, k = (sr.sym(name) for name in ("b", "t", "h", "hd", "n", "k"))
    assert sr.reshape(("b", "t", "d"), ("b", "t", "h", "hd"), facts=heads) == Known((b, t, h, hd))
    assert sr.reshape(("b", "t", "d"), ("b", "t", "h", -1), facts=heads) == Known((b, t, h, hd))

    even = sr.Facts().at_least("n", 1).multiple_of("n", 2)
    assert sr.reshape(("n//2", 2, 3), ("n", 3), facts=even) == Known((n, 3))
    assert sr.reshape(("n//2", 2, 3), ("n", -1), facts=even) == Known((n, 3))

    # Symbolic quotient, 0 elements, floor in rest, nested floor, and powers of a floor.
    assert sr.reshape(("n//2", 2, "k"), ("n", -1), facts=even) == Known((n, k))
    assert sr.reshape(("n//2", 2, 0), ("n", -1), facts=even) == Known((n, 0))
    assert sr.reshape(("n", 3), ("n//2", 2, -1), facts=even) == Known((sr.dim("n//2"), 2, 3))
    assert sr.reshape(("n//2", "n//2", 4), ("n", -1), facts=even) == Known((n, n))
    assert sr.reshape(("n//2", "n//2", 2), ("n", -1), facts=even) == Known((n, sr.dim("n//2")))
    nested = sr.Facts().at_least("n", 1).multiple_of("n", 6).multiple_of("m", 3)
    assert sr.reshape(("(n//2 + m)//3", 6), ("n + 2*m", -1), facts=nested) == Known((sr.dim("n + 2*m"), 1))
    # Sum of floors with different divisors.
    six = sr.Facts().at_least("n", 1).multiple_of("n", 2).at_least("m", 1).multiple_of("m", 3)
    assert sr.reshape(("n//2 + m//3", 6), ("3*n + 2*m", -1), facts=six) == Known((sr.dim("3*n + 2*m"), 1))
    # Floor inside a non-divisible outer floor still simplifies when exact.
    assert sr.reshape(("((n//2)*2 + 1)//3", 3), ("(n + 1)//3", -1), facts=even) == Known((sr.dim("(n + 1)//3"), 3))
    # Fact-introduced quotient through factored reshape.
    even_hd = sr.Facts().equal("d", "h*hd").multiple_of("hd", 2).at_least("h", 1)
    assert sr.reshape(("d",), ("2*h", -1), facts=even_hd) == Known((sr.dim("2*h"), sr.dim("hd//2")))
    # Combination of equal fact introducing a name and floor division.
    both = sr.Facts().equal("d", "h*hd").multiple_of("n", 2).at_least("h", 1).at_least("n", 1)
    assert sr.reshape(("n//2", 2, "d"), ("n", "h", -1), facts=both) == Known((n, h, hd))
    # Call-local name is still preferred when one exists.
    same = sr.Facts().equal("b", "a").at_least("c", 1)
    assert sr.reshape(("b", "c"), ("c", -1), facts=same) == Known((sr.sym("c"), b))

    # When rest may be 0, answer Unknown with a >= 1 split rather than unsound Known.
    heads_zero = sr.Facts().equal("d", "h*hd")
    r_heads = sr.reshape(("b", "t", "d"), ("b", "t", "h", -1), facts=heads_zero)
    assert isinstance(r_heads, Unknown) and r_heads.likely == Known((b, t, h, hd))
    assert r_heads.cases is not None
    assert r_heads.cases.at({"b": 2, "t": 3, "h": 4, "hd": 5}) == Known((2, 3, 4, 5))
    assert isinstance(r_heads.cases.at({"b": 2, "t": 3, "h": 0, "hd": 5}), Refused)

    even_zero = sr.Facts().multiple_of("n", 2)
    r_even = sr.reshape(("n//2", 2, 3), ("n", -1), facts=even_zero)
    assert isinstance(r_even, Unknown) and r_even.likely == Known((n, 3))
    assert r_even.cases is not None
    assert r_even.cases.at({"n": 4}) == Known((4, 3))
    assert isinstance(r_even.cases.at({"n": 0}), Refused)

    r_rest = sr.reshape(("n", 3), ("n//2", 2, -1), facts=even_zero)
    assert isinstance(r_rest, Unknown) and r_rest.likely == Known((sr.dim("n//2"), 2, 3))
    assert r_rest.cases is not None
    assert r_rest.cases.at({"n": 4}) == Known((2, 2, 3))
    assert isinstance(r_rest.cases.at({"n": 0}), Refused)

    r_zero_elem = sr.reshape(("n//2", 2, 0), ("n", -1), facts=even_zero)
    assert isinstance(r_zero_elem, Unknown) and r_zero_elem.likely == Known((n, 0))
    assert r_zero_elem.cases is not None
    assert r_zero_elem.cases.at({"n": 4}) == Known((4, 0))
    assert isinstance(r_zero_elem.cases.at({"n": 0}), Refused)

    # Without divisibility (or with normalized (n-1)//2), floor must remain opaque.
    no_div = sr.Facts().at_least("n", 1)
    assert isinstance(sr.reshape(("n//2", 2, 3), ("n", -1), facts=no_div), Unknown)
    assert isinstance(sr.reshape(("(n-1)//2", 2, 3), ("n", -1), facts=even), Unknown)
    # Divisor cancelled to 0 in rest refuses.
    assert isinstance(sr.reshape(("n",), ("n - 2*(n//2)", -1), facts=even), Refused)

    # Works identically across all library dialects.
    for lib in (
        sr.library("numpy"),
        sr.library("torch"),
        sr.library("jax"),
        sr.library("jax", x64=True),
        sr.library("mlx"),
        sr.library("array-api-strict"),
    ):
        assert lib.reshape(("b", "t", "d"), ("b", "t", "h", "hd"), facts=heads) == Known((b, t, h, hd)), lib.name
        assert lib.reshape(("b", "t", "d"), ("b", "t", "h", -1), facts=heads) == Known((b, t, h, hd)), lib.name
        assert lib.reshape(("n//2", 2, 3), ("n", 3), facts=even) == Known((n, 3)), lib.name
        assert lib.reshape(("n//2", 2, 3), ("n", -1), facts=even) == Known((n, 3)), lib.name

    # repair_graph proposes no edits for the already-valid chains.
    heads_chain = Chain({"x": ("b", "t", "d")}, [Step("reshape", Ref("x"), ("b", "t", "h", -1))])
    even_chain = Chain({"x": ("n//2", 2, 3)}, [Step("reshape", Ref("x"), ("n", -1))])
    heads_repairs = sr.repair_graph(heads_chain, facts=heads)
    even_repairs = sr.repair_graph(even_chain, facts=even)
    assert len(heads_repairs) == 1 and heads_repairs[0].edits == () and heads_repairs[0].result == (b, t, h, hd)
    assert len(even_repairs) == 1 and even_repairs[0].edits == () and even_repairs[0].result == (n, 3)


def test_reshape_rewrites_fact_only_quotients_into_allowed_names() -> None:
    m, n = sr.sym("m"), sr.sym("n")

    # Exact reproducer from #484: `m == 2*k, n == m` must emit `m`, never fact-only `2*k`.
    f484 = sr.Facts().equal("m", "2*k").at_most("n", "m").at_most("m", "n")
    r484 = sr.reshape(("m", "n", "n"), (-1, "m", "m"), facts=f484)
    assert isinstance(r484, Unknown) and r484.likely == Known((m, m, m))
    assert r484.cases is not None
    assert r484.cases.at({"m": 2, "n": 2}) == Known((2, 2, 2))
    assert isinstance(r484.cases.at({"m": 0, "n": 0}), Refused)
    assert sr.reshape(("m", "n", "n"), (-1, "m", "m"), facts=f484.at_least("m", 1)) == Known((m, m, m))

    # `m == 2*k, n == k`: direct `k -> n` rewrites `4*k` deterministically to `4*n` (no fact-only `k`).
    f_scaled = sr.Facts().equal("m", "2*k").equal("n", "k").at_least("n", 1)
    assert sr.reshape(("m", "m"), (-1, "n"), facts=f_scaled) == Known((sr.dim("4*n"), n))
    assert sr.reshape(("m", "m"), (-1, "k"), facts=sr.Facts().equal("m", "2*k").at_least("k", 1)) == Known(
        (sr.dim("4*k"), sr.sym("k"))
    )

    # `m == 2*k`: quotient `k` rewrites to `m//2`.
    f_half = sr.Facts().equal("m", "2*k").equal("n", 2)
    assert sr.reshape(("m",), (-1, "n"), facts=f_half) == Known((sr.dim("m//2"), n))

    # `m == 2*k + 1`: quotient `k` rewrites to `(m - 1)//2` (canonical `(m+1)//2 - 1`).
    f_odd = sr.Facts().equal("m", "2*k + 1").equal("n", 2)
    r_odd = sr.reshape(("m - 1",), (-1, "n"), facts=f_odd)
    assert r_odd == Known((sr.dim("(m - 1)//2"), n))
    assert f_odd.express_in(sr.dim("k"), {"m"}, nonneg=True, allow_floor=True) == sr.dim("(m - 1)//2")

    # `m == k + 1` -> `m - 1`, and `m == k - 1` -> `m + 1` (preferred over floor `d//2`).
    f_plus = sr.Facts().equal("m", "k + 1").equal("d", "2*k").equal("n", 2).at_least("m", 1)
    assert sr.reshape(("d", "m"), (-1, "n", "m"), facts=f_plus) == Known((sr.dim("m - 1"), n, m))
    assert sr.Facts().equal("m", "k + 1").express_in(sr.dim("k"), {"m"}, nonneg=True, allow_floor=True) == sr.dim(
        "m - 1"
    )
    f_minus = sr.Facts().equal("m", "k - 1").equal("d", "2*k").equal("n", 2).at_least("m", 1)
    assert sr.reshape(("d", "m"), (-1, "n", "m"), facts=f_minus) == Known((sr.dim("m + 1"), n, m))
    assert sr.Facts().equal("m", "k - 1").express_in(sr.dim("k"), {"m"}, nonneg=True, allow_floor=True) == sr.dim(
        "m + 1"
    )

    # Negative slope: `m == 10 - 2*k` -> `k == (10 - m)//2`, `2*k == 10 - m`.
    f_neg = sr.Facts().equal("m", "10 - 2*k")
    assert f_neg.express_in(sr.dim("k"), {"m"}, nonneg=True, allow_floor=True) == sr.dim("(10 - m)//2")
    assert f_neg.express_in(sr.dim("2*k"), {"m"}, nonneg=True, allow_floor=True) == sr.dim("10 - m")

    # Chained equalities: `m == 2*a, a == 2*k`.
    f_chain = sr.Facts().equal("m", "2*a").equal("a", "2*k").equal("n", 2).equal("d", 4)
    assert sr.reshape(("m",), (-1, "n"), facts=f_chain) == Known((sr.dim("m//2"), n))
    assert sr.reshape(("m",), (-1, "d"), facts=f_chain) == Known((sr.dim("m//4"), sr.sym("d")))

    # Nonlinear equality: `m == 2*p*q, n == m` -> `m`.
    f_nl = sr.Facts().equal("m", "2*p*q").equal("n", "m").at_least("m", 1)
    assert sr.reshape(("m", "n", "n"), (-1, "m", "m"), facts=f_nl) == Known((m, m, m))

    # `m == 2*a + 3*b, n == a` (cached alias rewrites `a -> n` inside `expr` before linear inversion).
    f_direct_in_expr = sr.Facts().equal("m", "2*a + 3*b").equal("n", "a")
    assert f_direct_in_expr.express_in(sr.dim("b"), {"m", "n"}, nonneg=True, allow_floor=True) == sr.dim("(m - 2*n)//3")

    # Fact-only LHS `z == m - 2*k` eliminated when substituted into `z + 2*k`.
    f_lhs = sr.Facts().equal("z", "m - 2*k")
    assert f_lhs.express_in(sr.dim("z + 2*k"), {"m"}, nonneg=True, allow_floor=True) == m

    # Exact `d == h*hd` from #462 still resolves to `hd` when no call-local expression exists.
    heads = sr.Facts().equal("d", "h*hd").at_least("h", 1).at_least("b", 1).at_least("t", 1)
    assert sr.reshape(("b", "t", "d"), ("b", "t", "h", -1), facts=heads) == Known(
        (sr.sym("b"), sr.sym("t"), sr.sym("h"), sr.sym("hd"))
    )

    # Direct `express_in` checks for exact_div, offset, squared, floor-bearing, and multi-variable cases.
    f_double = sr.Facts().equal("m", "2*k")
    assert f_double.express_in(sr.dim("4*k"), {"m"}, nonneg=True, allow_floor=True) == sr.dim("2*m")
    f_prod = sr.Facts().equal("m", "2*p*q")
    assert f_prod.express_in(sr.dim("2*p*q + n"), {"m", "n"}, nonneg=True, allow_floor=True) == sr.dim("m + n")
    assert f_double.express_in(sr.dim("4*k*k"), {"m"}, nonneg=True, allow_floor=True) == sr.dim("m*m")
    assert f_double.express_in(sr.dim("2*(k//2)"), {"m"}, nonneg=True, allow_floor=True) == sr.dim("2*(m//4)")
    assert sr.Facts().equal("m", "2*a").equal("n", "2*b").express_in(
        sr.dim("2*a + 2*b"), {"m", "n"}, nonneg=True, allow_floor=True
    ) == sr.dim("m + n")


def test_propagate_equations_caps_excluded_values(monkeypatch: pytest.MonkeyPatch) -> None:
    # sofeikov/shaperules#466 part 3.1: redundant or cyclic linear equations with `not_equal`
    # must not generate unbounded excluded sets in `_propagate_equations`.
    from shaperules import facts as facts_mod

    rounds = 0
    max_set = 0
    orig_propagate = facts_mod._propagate_equations

    def counted_propagate(
        equations: Any,
        low: Any,
        high: Any,
        excluded: Any,
        divisors: Any,
        low_cap: int,
        div_cap: int,
        excl_cap: int,
    ) -> bool:
        nonlocal rounds, max_set
        rounds += 1
        res = orig_propagate(equations, low, high, excluded, divisors, low_cap, div_cap, excl_cap)
        for vals in excluded.values():
            if len(vals) > max_set:
                max_set = len(vals)
        return res

    monkeypatch.setattr(facts_mod, "_propagate_equations", counted_propagate)

    # Reproducer from #466 (3 redundant equations) plus 4th and 5th redundant equations.
    f = sr.Facts().not_equal("a", 6).equal("b", "2*a-3").equal("a", "3*b-6").equal("b", "4*a-9")
    assert f.bounds("a") == (3, 3)
    assert f.bounds("b") == (3, 3)
    assert f.holds({"a": 3, "b": 3}) and not f.holds({"a": 6, "b": 9})
    assert rounds <= 10
    assert max_set <= 4

    f5 = f.equal("a", "5*b-12").equal("b", "6*a-15")
    assert f5.bounds("a") == (3, 3)
    assert f5.bounds("b") == (3, 3)
    assert rounds <= 15
    assert max_set <= 4

    # Unsolved cyclic linear system (not pinned until Z3 runs) stays bounded during propagation.
    rounds = 0
    max_set = 0
    unsolved = (
        sr.Facts()
        .not_equal("a", (2**40) * (3**40))
        .equal("x", "2*a")
        .equal("x", "3*b")
        .equal("y", "3*a")
        .equal("y", "2*b")
        .equal("z", "5*a")
        .equal("z", "2*b")
    )
    assert all(unsolved.bounds(name) == (0, 0) for name in ("a", "b", "x", "y", "z"))
    assert max_set <= facts_mod._EXCLUDED_CAP + 4
    assert rounds < facts_mod._ROUNDS

    monkeypatch.undo()

    # Contradictions on pinned values are still detected, both reduced and unsolved.
    with pytest.raises(facts_mod.Contradiction):
        sr.Facts().not_equal("a", 3).equal("b", "2*a-3").equal("a", "3*b-6")
    with pytest.raises(facts_mod.Contradiction):
        sr.Facts().not_equal("b", 3).equal("b", "2*a-3").equal("a", "3*b-6")
    with pytest.raises(facts_mod.Contradiction):
        (
            sr.Facts()
            .not_equal("a", 1)
            .equal("x", "2*a - 2")
            .equal("x", "3*b - 3")
            .equal("y", "3*a - 3")
            .equal("y", "2*b - 2")
        )

    # Normal excluded-value propagation and boundary tightening stay exact.
    fwd = sr.Facts().not_equal("a", 6).equal("b", "2*a-3")
    assert not sr.dims.can_be("b", 9, fwd)
    bwd = sr.Facts().not_equal("b", 9).equal("b", "2*a-3")
    assert not sr.dims.can_be("a", 6, bwd)
    tight = sr.Facts().at_least("a", 2).at_most("a", 4).equal("b", "2*a-3").not_equal("b", 1)
    assert tight.bounds("a") == (3, 4) and tight.bounds("b") == (3, 5)
    tight_b = sr.Facts().at_least("b", 1).equal("b", "2*a-3").not_equal("b", 1)
    assert tight_b.low("a") == 3 and tight_b.low("b") == 3
    neg_slope = sr.Facts().at_most("b", 5).equal("b", "7 - 2*a").not_equal("b", 5)
    assert neg_slope.low("a") == 2 and neg_slope.high("b") == 3


def test_bounds_nested_divisions_linear_work(monkeypatch: pytest.MonkeyPatch) -> None:
    # sofeikov/shaperules#466 part 3.2: `Facts._bounds` and `_interval` must do O(depth)
    # work on nested floor divisions instead of O(2^depth) or O(depth^2).
    from shaperules import facts as facts_mod

    bounds_calls = 0
    interval_calls = 0
    orig_bounds = sr.Facts._bounds
    orig_interval = facts_mod._interval

    def counted_bounds(self: sr.Facts, *args: Any, **kwargs: Any) -> tuple[int | None, int | None]:
        nonlocal bounds_calls
        bounds_calls += 1
        return orig_bounds(self, *args, **kwargs)

    def counted_interval(*args: Any, **kwargs: Any) -> tuple[int | None, int | None, bool]:
        nonlocal interval_calls
        interval_calls += 1
        return orig_interval(*args, **kwargs)

    monkeypatch.setattr(sr.Facts, "_bounds", counted_bounds)
    monkeypatch.setattr(facts_mod, "_interval", counted_interval)

    f_base = sr.Facts().at_least("h", 1)
    f_within = f_base.at_most("k", "p")
    f_fixed = f_base.equal("p", "k + 1")

    for depth in (8, 14):
        size = "h"
        for _ in range(depth):
            size = f"(({size})+2*p-k)//2+1"
        expr = sr.dim(size)

        bounds_calls = interval_calls = 0
        assert f_base.bounds(expr) == (None, None)
        assert bounds_calls <= 2 * depth + 1
        assert interval_calls <= 2 * depth * depth

        bounds_calls = interval_calls = 0
        assert f_within.bounds(expr) == (1, None)
        assert bounds_calls <= 2 * depth + 1
        assert interval_calls <= 4 * depth * depth

        bounds_calls = interval_calls = 0
        lo_fixed, hi_fixed = f_fixed.bounds(expr)
        assert lo_fixed is not None and lo_fixed >= 1 and hi_fixed is None
        assert bounds_calls <= 4 * depth + 2
        assert interval_calls <= 4 * depth * depth

    # Depths past MAX_DEPTH degrade cleanly to ANY.
    size_deep = "h"
    for _ in range(sr.forms.MAX_DEPTH + 1):
        size_deep = f"(({size_deep})+2*p-k)//2+1"
    assert sr.dim(size_deep) is sr.ANY

    monkeypatch.undo()

    # Exact reproducer from #466 returns the same Unknown/likely answer (and Known with k <= p).
    size14 = "h"
    for _ in range(14):
        size14 = f"(({size14})+2*p-k)//2+1"
    ans = sr.index((size14,), slice(1, None), facts=f_base)
    assert isinstance(ans, Unknown) and ans.likely == Known((sr.dims.sub(sr.dim(size14), 1),))
    ans_within = sr.index((size14,), slice(1, None), facts=f_within)
    assert ans_within == Known((sr.dims.sub(sr.dim(size14), 1),))


def test_reshape_canonical_alias_keeps_call_local_names() -> None:
    # Both #485 cases must emit call-local `2*n + 2`, never foreign alias `k`.
    f_pos = sr.Facts().at_least("k", 1).equal("m", 1).equal("n", "k")
    known = sr.reshape(("1", "m+n", "(m+1)*n"), (-1, "m*n"), facts=f_pos)
    assert known == Known((sr.dim("2*n + 2"), sr.dim("m*n")))
    assert set(dim_names(known.value)) == {"m", "n"}

    f_zero = sr.Facts().equal("m", 1).equal("n", "k")
    uncertain = sr.reshape(("1", "m+n", "(m+1)*n"), (-1, "m*n"), facts=f_zero)
    assert isinstance(uncertain, Unknown)
    assert uncertain.likely == Known((sr.dim("2*n + 2"), sr.dim("m*n")))
    assert uncertain.cases is not None
    assert uncertain.cases.at({"m": 1, "n": 1}) == Known((4, 1))
    assert isinstance(uncertain.cases.at({"m": 1, "n": 0}), Refused)
    for split in uncertain.cases.splits:
        for case in split.cases:
            assert "k" not in case.when.names()
            if isinstance(case.then, Known):
                assert "k" not in dim_names(case.then.value)

    # Multiple aliases in `allowed` pick the alphabetically smallest call-local name deterministically.
    f_multi = sr.Facts().at_least("a", 1).equal("m", 1).equal("n", "a").equal("p", "a")
    multi = sr.reshape(("1", "m+n", "(m+1)*p"), (-1, "m*p"), facts=f_multi)
    assert multi == Known((sr.dim("2*n + 2"), sr.dim("m*p")))

    # Factored reshape, floor-scaled reshape, reduced cases, and slice cancellation keep call-local `n`.
    f_even = sr.Facts().equal("m", 1).equal("n", "k").multiple_of("n", 2).at_least("n", 1)
    assert sr.reshape(("m + n + 1", "n"), ("2*m*n", -1), facts=f_even) == Known((sr.dim("2*m*n"), sr.dim("n//2 + 1")))
    assert sr.reshape(("n//2", "2*(m+n)"), ("m*n", -1), facts=f_even) == Known((sr.dim("m*n"), sr.dim("n + 1")))
    f_red = sr.Facts().equal("m", 1).equal("n", "k")
    reduced = sr.reshape(("m+n", "n"), ("2*m*n", -1), facts=f_red)
    assert isinstance(reduced, Unknown) and reduced.cases is not None
    assert reduced.cases.at({"m": 1, "n": 3}) == Known((6, 2))
    assert isinstance(reduced.cases.at({"m": 1, "n": 2}), Refused)
    for split in reduced.cases.splits:
        for case in split.cases:
            assert "k" not in case.when.names()
            if isinstance(case.then, Known):
                assert "k" not in dim_names(case.then.value)

    assert sr.slice_length("2*n + m", slice(sr.dim("n + 1"), None), facts=f_red) == Known(sr.sym("n"))
    f_step = sr.Facts().equal("m", 1).equal("n", "k").at_least("n", 1)
    assert sr.slice_length("(m+1)*n", slice(None, None, sr.dim("m*n")), facts=f_step) == Known(2)
    assert sr.slice_length("m*n + n*n", slice(None, None, sr.dim("m*n")), facts=f_step) == Known(sr.dim("n + 1"))


def test_facts_only_reshape_quotient_and_oracle_multi_witness() -> None:
    # A genuinely `Facts`-only quotient (no call-local alias) still resolves and passes `held` / `oracle.check`.
    f_known = sr.Facts().equal("n", "m*k").at_least("m", 1)
    ans_known = held(
        lambda **kw: sr.reshape(("n",), ("m", -1), **kw),
        f_known,
        [("n",), ("m",)],
        lambda real: np.reshape(empty(real[0]), (real[1][0], -1)),
    )
    assert ans_known == Known((sr.sym("m"), sr.sym("k")))

    f_cases = sr.Facts().equal("n", "m*k")
    ans_cases = held(
        lambda **kw: sr.reshape(("n",), ("m", -1), **kw),
        f_cases,
        [("n",), ("m",)],
        lambda real: np.reshape(empty(real[0]), (real[1][0], -1)),
    )
    assert isinstance(ans_cases, Unknown) and ans_cases.cases is not None
    assert ans_cases.likely == Known((sr.sym("m"), sr.sym("k")))

    # An unconstrained foreign name in `Known` or `Unknown.cases` must fail `oracle.check` across witnesses.
    f_open = sr.Facts().at_least("m", 1)
    bogus_known = Known((sr.sym("k"),))
    with pytest.raises(AssertionError):
        check(
            bogus_known,
            [("m",)],
            lambda real: np.reshape(empty(real[0]), (-1,)),
            facts=f_open,
        )

    bogus_cases = sr.Cases((
        sr.cases.Split((
            sr.cases.Case(sr.cases.compare("m", ">=", 1), Known((sr.sym("k"),))),
            sr.cases.Case(sr.cases.compare("m", "<=", 0), Known((0,))),
        )),
    ))
    with pytest.raises(AssertionError):
        check_cases(
            bogus_cases,
            [("m",)],
            lambda real: np.reshape(empty(real[0]), (-1,)),
            facts=sr.Facts(),
        )


def test_facts_express_in() -> None:
    # Transitive plain-name equivalence classes pick the alphabetically smallest allowed name.
    f_alias = sr.Facts().equal("a", "b").equal("b", "c").equal("c", "d")
    assert f_alias.express_in("a", {"c", "d"}) == sr.sym("c")
    assert f_alias.express_in("2*a + 1", {"d"}) == sr.dim("2*d + 1")

    # Pass-through for constants, ANY, empty facts, and already-allowed forms.
    assert f_alias.express_in(5, {"c"}) == 5
    assert f_alias.express_in(sr.ANY, {"c"}) is sr.ANY
    assert sr.Facts().express_in("a", {"b"}) == sr.sym("a")
    assert f_alias.express_in("c + 1", {"c"}) == sr.dim("c + 1")

    # `allow_floor=False` rejects floor inversions while keeping exact ones.
    f_double = sr.Facts().equal("m", "2*k")
    assert f_double.express_in("k", {"m"}) == sr.sym("k")
    assert f_double.express_in("k", {"m"}, allow_floor=True) == sr.dim("m//2")
    assert f_double.express_in("4*k", {"m"}) == sr.dim("2*m")
    assert f_double.express_in("4*k*k", {"m"}) == sr.dim("m*m")

    # `nonneg=False` allows signed differences; `nonneg=True` requires proven non-negativity.
    f_diff = sr.Facts().equal("m", "k + 1")
    neg_k = sr.dims.sub(0, sr.sym("k"))
    assert f_diff.express_in(neg_k, {"m"}, nonneg=False) == sr.dims.sub(1, sr.sym("m"))
    assert f_diff.express_in(neg_k, {"m"}, nonneg=True) == neg_k
    assert f_diff.express_in("k", {"m"}, nonneg=True) == sr.dim("m - 1")

    # Linear inversion with negative constant term (`m == n - 1` -> `b = -1` inside `_linear_in_one`).
    f_minus_one = sr.Facts().equal("m", "n - 1")
    assert f_minus_one.express_in(sr.dim("k*(k + n - 1)"), {"k", "m"}, nonneg=True, allow_floor=True) == sr.dim(
        "k*(k + m)"
    )

    # Minted-name alias reversal (as in `chains._told`): `k#1` sorts before `m`.
    fresh_k = sr.fresh("k")
    f_minted = sr.Facts().equal("m", fresh_k)
    assert f_minted.express_in(fresh_k, {"m"}, nonneg=True) == sr.sym("m")

    # Unrewritable foreign name stays unchanged.
    assert sr.Facts().equal("d", "h*w").express_in("w", {"d", "h"}, nonneg=True, allow_floor=True) == sr.sym("w")


def test_facts_consistent_with() -> None:
    # Empty assignment is always consistent.
    f = sr.Facts().at_least("a", 2).at_most("a", 10).multiple_of("a", 2).not_equal("a", 6)
    assert f.consistent_with({})
    assert f.consistent_with({"a": 4})
    assert not f.consistent_with({"a": 1})
    assert not f.consistent_with({"a": 3})
    assert not f.consistent_with({"a": 6})
    assert not f.consistent_with({"a": 12})

    # Partial assignment propagating through `==` detects non-divisibility and out-of-range values.
    f_eq = sr.Facts().equal("m", "2*k").at_most("k", 5)
    assert f_eq.consistent_with({"m": 6})
    assert not f_eq.consistent_with({"m": 5})
    assert not f_eq.consistent_with({"m": 12})

    # Multi-variable `==` with one variable left unassigned pins the remaining variable and checks exclusions/divisors.
    f_sum = sr.Facts().equal("a", "b + c").not_equal("b", 3).multiple_of("b", 3)
    assert f_sum.consistent_with({"a": 10, "c": 4})  # b = 6
    assert not f_sum.consistent_with({"a": 7, "c": 4})  # b = 3 is excluded
    assert not f_sum.consistent_with({"a": 8, "c": 4})  # b = 4 not multiple of 3

    # Transitive `<=` and `!=` propagation across unassigned names.
    f_chain = sr.Facts().at_most("a", "b").at_most("b", "c").at_most("c", 5)
    assert f_chain.consistent_with({"a": 5})
    assert not f_chain.consistent_with({"a": 6})

    f_neq = sr.Facts().equal("a", "b").not_equal("a", "c").at_most("c", 4).at_least("c", 4)
    assert f_neq.consistent_with({"b": 3})
    assert not f_neq.consistent_with({"b": 4})

    # Floor-bearing `<=` relaxation under partial assignment: `a <= (b + c)//2` with `a = 5, b = 2` needs `c >= 8`.
    f_floor = sr.Facts().at_most("a", "(b + c)//2").at_most("c", 7)
    assert f_floor.consistent_with({"a": 4, "b": 2})
    assert not f_floor.consistent_with({"a": 5, "b": 2})

    # Derived `_negated_linear_bounds` (`a == b - c` implies `c <= b`).
    f_sub = sr.Facts().equal("a", "b - c")
    assert f_sub.consistent_with({"b": 5, "c": 3})
    assert not f_sub.consistent_with({"b": 2, "c": 5})




def _dense(k: int, most: int | None = None) -> sr.Facts:
    """`k` facts, each name at most the sum of the others less 1, and each name at most `most`."""
    f = sr.Facts()
    for i in range(k):
        f = f.at_most(f"x{i}", "+".join(f"x{j}" for j in range(k) if j != i) + "-1")
        if most is not None:
            f = f.at_most(f"x{i}", most)
    return f


def test_many_long_facts_answer() -> None:
    """Facts of many terms bound what fewer facts of the same shape bound."""
    f = _dense(24)
    assert (f._low, f._high, f._fixed) == ({}, {}, {})
    assert f.bounds(sr.dim("x0 + x1")) == (0, None)
    # x0 <= x1 + ... + x23 - 1, so the rest is at least x0 + 1.
    rest = "+".join(f"x{j}" for j in range(1, 24))
    assert f.bounds(sub(sr.dim(rest), sr.dim("x0"))) == (1, None)
    assert f.at_most("y", "x0 - 1").bounds(sub(sr.dim(rest), sr.dim("y"))) == (2, None)
    with pytest.raises(ValueError, match="contradict"):
        g = f
        for j in range(2, 24):
            g = g.at_most(f"x{j}", 0)

    # The size left by a swap may have more than the 64 terms a size keeps.
    f = sr.Facts().at_most("a", "y" + "".join(f"-g{i}" for i in range(10)))
    assert f.bounds(sr.dim("+".join(f"m{i}" for i in range(59)) + "+y-a")) == (0, None)


@pytest.mark.parametrize("most", [None, 100])
def test_many_long_facts_work(monkeypatch: pytest.MonkeyPatch, most: int | None) -> None:
    """The swaps of dense facts build no size, and take a second swap only where it can matter."""
    k = 24
    calls = {"swap": 0, "built": 0}
    swap, built = facts_module._Swaps._swap, facts_module._Swaps._built

    def counted_swap(self: Any, *args: Any) -> int | None:
        calls["swap"] += 1
        return swap(self, *args)

    def counted_built(self: Any, *args: Any) -> int | None:
        calls["built"] += 1
        return built(self, *args)

    monkeypatch.setattr(facts_module._Swaps, "_swap", counted_swap)
    monkeypatch.setattr(facts_module._Swaps, "_built", counted_built)
    f = _dense(k, most)
    # With no greatest size for any name, two swaps leave a name with none: nothing to read.
    # Otherwise each of `len(f._stated)` calls reads at most `k * k` swaps a round, in a few rounds.
    assert calls["built"] == 0
    assert calls["swap"] <= (0 if most is None else 3 * len(f._stated) * k * k)


def _mixed_signs(i: int) -> str:
    return "q" + "".join(f"{'+' if (i * j) % 3 else '-'}x{j}" for j in range(12) if j != i)


def test_work_of_swaps_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the work allowed the bounds are weaker and true, and do not depend on the order of the facts."""
    def stated(order: Sequence[int]) -> sr.Facts:
        f = sr.Facts().at_most("q", 9)
        for i in order:
            f = f.at_most(f"x{i}", _mixed_signs(i))
        return f

    asked = [sub(sr.dim(_mixed_signs(i)), sr.dim(f"x{i}")) for i in range(12)]
    whole = stated(range(12))
    full = [whole.bounds(size) for size in asked]
    for work in (100, 30, 0):
        monkeypatch.setattr(facts_module, "_SWAP_WORK", work)
        cut, back = stated(range(12)), stated(range(11, -1, -1))
        assert (cut._low, cut._high) == (back._low, back._high)
        few = [cut.bounds(size) for size in asked]
        assert few == [back.bounds(size) for size in asked] == [cut.bounds(size) for size in asked]
        for (low, high), (least, most) in zip(few, full, strict=True):
            assert low is None or (least is not None and low <= least)
            assert high is None or (most is not None and high >= most)
    assert few != full
    # What the swaps no longer show, Z3 still refuses.
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().at_most("a", "b - 1").at_most("b", "c").at_most("c", "a")


def test_work_of_one_question_is_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """A question asked while another is worked out, as a second thread does, takes none of its work."""
    k = 12

    def asked(i: int) -> Any:
        return sub(sr.dim("+".join(f"x{j}" for j in range(k) if j != i) + "+z1"), sr.dim("z2"))

    f = sr.Facts().at_most("z1", "z2")
    for i in range(k):
        f = f.at_most(f"x{i}", "+".join(f"x{(i + j) % k}" for j in range(1, 5)) + f"-w{i}").at_most(f"x{i}", 50)

    def bounds(i: int, work: int) -> tuple[int | None, int | None]:
        monkeypatch.setattr(facts_module, "_SWAP_WORK", work)
        f._met.clear()
        return f.bounds(asked(i))

    whole = bounds(1, 2**18)
    enough = next(work for work in itertools.count(0, 10) if bounds(1, work) == whole)
    assert enough
    swap, inside = facts_module._Swaps._swap, [False]

    def interrupted(self: Any, *args: Any) -> int | None:
        if not inside[0]:
            inside[0] = True
            f.bounds(asked(5))
        return swap(self, *args)

    monkeypatch.setattr(facts_module._Swaps, "_swap", interrupted)
    assert bounds(1, enough) == whole
    assert inside[0]


@st.composite
def _swap_questions(
    draw: st.DrawFn,
) -> tuple[str | None, forms.PolyForm, list[tuple[str, forms.PolyForm]], dict[str, int], dict[str, int]]:
    """A name or None, a size without it, facts `name <= size`, and any least and greatest sizes."""
    letters = "abcdef"

    def form(without: str | None) -> forms.PolyForm:
        some = [n for n in letters if n != without]
        out = forms.const(draw(st.integers(-4, 4)))
        for _ in range(draw(st.integers(1, 4))):
            name, other = draw(st.sampled_from(some)), draw(st.sampled_from(some))
            atom = forms.atom(name)
            kind = draw(st.sampled_from(["name", "name", "name", "product", "half"]))
            if kind == "product":
                atom = forms.mul(atom, forms.atom(other))
            elif kind == "half":
                atom = forms.floor_div(forms.add(atom, forms.atom(other)), 2)
            out = forms.add(out, forms.scale(atom, draw(st.sampled_from([1, 1, 2, -1, -1, -3]))))
        return out

    who = draw(st.sampled_from([None, *letters]))
    within = [(name, form(name)) for name in draw(st.lists(st.sampled_from(letters), min_size=1, max_size=6))]
    low = draw(st.dictionaries(st.sampled_from(letters), st.integers(0, 4)))
    high = {n: low.get(n, 0) + c for n, c in draw(st.dictionaries(st.sampled_from(letters), st.integers(0, 6))).items()}
    return who, form(who), within, low, high


@given(_swap_questions())
def test_swaps_against_each_size_built(
    question: tuple[str | None, forms.PolyForm, list[tuple[str, forms.PolyForm]], dict[str, int], dict[str, int]],
) -> None:
    """`_Swaps` gives the least of what every size one or two swaps make gives, at any bounds of the names."""
    who, value, within, low, high = question

    def swapped(size: forms.PolyForm, depth: int) -> Iterator[forms.PolyForm]:
        for name, bound in within if depth else ():
            if {c > 0 for mono, c in size.terms if name in mono} != {True} or facts_module._inside_floor(size, name):
                continue
            made = forms.substitute(size, {name: bound})
            yield made
            yield from swapped(made, depth - 1)

    def every() -> list[int | None]:
        if who is None:
            return [facts_module._interval(size, low, high)[1] for size in swapped(value, 2)]
        return [facts_module._greatest(who, size, low, high) for size in swapped(value, 2)]

    def least(read: Callable[[], list[int | None]]) -> int | str | None:
        # Beside what the size gives with no swap, as the callers read it.
        rest = [facts_module._interval(value, low, high)[1], high.get(who) if who is not None else None]
        try:
            found = min((most for most in (*rest, *read()) if most is not None), default=None)
        except facts_module.Contradiction:
            return "refused"
        return "refused" if who is not None and found is not None and found < low.get(who, 0) else found

    swaps = facts_module._Swaps(within, {}, {})
    swaps.follow(low, high)
    assert least(lambda: [swaps.most(who, value)]) == least(every)

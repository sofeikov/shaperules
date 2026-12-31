"""Property tests for `shaperules._demand`: lattice laws and Galois soundness."""
from __future__ import annotations

import importlib
import itertools
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, reject, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, _step_edits
from shaperules._context import LIBRARY
from shaperules._demand import (
    _AXISWISE,
    BOT_DEMAND,
    BOT_SLOT,
    TOP_DEMAND,
    TOP_SLOT,
    PatternKind,
    ShapeDemand,
    SlotDemand,
    _axis_atom,
    _branches,
    _edge_call,
    _named_rank,
    _options,
    _takes_every_axis,
    _volume_factor,
    at_least_slot,
    at_most_slot,
    backward_demands,
    bcast_slot,
    demand_accepts,
    demand_from_shape,
    exact_slot,
    fixed_demand,
    instantiate_targets,
    join_demand,
    meet_demand,
    meet_slot,
    numel_demand,
    rearranged_targets,
    resized_targets,
    slot_accepts,
    slot_proven,
    solve_step_edits,
    suffix_demand,
)
from shaperules._libraries import Library
from shaperules._step_edits import _bipartite_perms
from shaperules.chains import _SHAPE_RULES, Ref, Step
from shaperules.graph import _ask_step

EXAMPLES = settings(max_examples=max(20, int(os.environ.get("SHAPERULES_EXAMPLES", "100"))), deadline=None)

_DIMS = st.sampled_from([sr.dim(1), sr.dim(2), sr.dim(3), sr.dim("n"), sr.dim("m"), sr.dim("n*m")])
_CONC_SHAPES = st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=4).map(tuple)


@st.composite
def _slot_strategy(draw: st.DrawFn) -> SlotDemand:
    kind = draw(st.sampled_from(["top", "bot", "at_least", "at_most", "bcast", "exact"]))
    if kind == "top":
        return TOP_SLOT
    if kind == "bot":
        return BOT_SLOT
    if kind == "at_least":
        return at_least_slot(draw(st.integers(min_value=1, max_value=4)))
    if kind == "at_most":
        return at_most_slot(draw(st.integers(min_value=0, max_value=4)))
    d = draw(_DIMS)
    if kind == "bcast":
        return bcast_slot(d)
    return exact_slot(d)


@st.composite
def _demand_strategy(draw: st.DrawFn) -> ShapeDemand:
    kind = draw(st.sampled_from(["top", "bot", "fixed", "suffix", "numel", "join"]))
    if kind == "join":
        return join_demand(*(
            fixed_demand(draw(st.lists(_slot_strategy(), max_size=3))) for _ in range(draw(st.integers(2, 3)))
        ))
    if kind == "top":
        return TOP_DEMAND
    if kind == "bot":
        return BOT_DEMAND
    if kind == "numel":
        return numel_demand(draw(st.sampled_from([sr.dim(2), sr.dim(4), sr.dim(6), sr.dim("n*m")])))
    slots = draw(st.lists(_slot_strategy(), min_size=0, max_size=3))
    if kind == "fixed":
        return fixed_demand(slots)
    return suffix_demand(slots)


@EXAMPLES
@given(_slot_strategy(), _slot_strategy())
def test_slot_meet_commutative_and_idempotent(a: SlotDemand, b: SlotDemand) -> None:
    assert meet_slot(a, b) == meet_slot(b, a)
    assert meet_slot(a, a) == a
    assert meet_slot(a, TOP_SLOT) == a
    assert meet_slot(a, BOT_SLOT) == BOT_SLOT


def _spelled(demand: ShapeDemand) -> set[str]:
    """The options of `demand` as text, in no order."""
    return {str(option) for option in _options(demand)}


@EXAMPLES
@given(_demand_strategy(), _demand_strategy())
def test_demand_meet_commutative_and_idempotent(a: ShapeDemand, b: ShapeDemand) -> None:
    # The options of a join stand likeliest first, so their order follows that of the two.
    assert _spelled(meet_demand(a, b)) == _spelled(meet_demand(b, a))
    assert _spelled(meet_demand(a, a)) == _spelled(a)
    assert meet_demand(a, TOP_DEMAND) == a
    assert meet_demand(a, BOT_DEMAND) == BOT_DEMAND


def test_cross_tightening_fixed_and_numel() -> None:
    d_fixed = fixed_demand((exact_slot(sr.dim("B")), TOP_SLOT))
    d_vol = numel_demand(sr.dim("B*D"))
    # Without B >= 1, B could be 0 so the open axis cannot safely tighten to D.
    assert meet_demand(d_fixed, d_vol).slots[1] == TOP_SLOT
    # With B >= 1, cross-tightening narrows the open axis to Exact(D).
    facts = sr.Facts().at_least("B", 1)
    met = meet_demand(d_fixed, d_vol, facts=facts)
    assert met == fixed_demand((exact_slot(sr.dim("B")), exact_slot(sr.dim("D"))), numel=sr.dim("B*D"), facts=facts)
    # Contradictory volume collapses to BOT.
    assert meet_demand(fixed_demand((exact_slot(2), exact_slot(3))), numel_demand(5)).is_bot()


def test_fixed_and_suffix_right_alignment() -> None:
    f = fixed_demand((exact_slot(sr.dim("B")), TOP_SLOT))
    s = suffix_demand((bcast_slot(sr.dim("T")),))
    met = meet_demand(f, s)
    assert met == fixed_demand((exact_slot(sr.dim("B")), bcast_slot(sr.dim("T"))))
    # Missing leading axis acts as 1; incompatible Exact(2) collapses to BOT.
    assert meet_demand(fixed_demand((exact_slot(3),)), suffix_demand((exact_slot(2), exact_slot(3)))).is_bot()


def _check_galois(step: Step, env: dict[str | int, sr.Shape], out_demand: ShapeDemand) -> None:
    """Assert forward Known(R) in out_demand implies every operand is accepted by backward_demands."""
    rule = _SHAPE_RULES[step.rule]
    from shaperules.chains import _resolve

    args = tuple(_resolve(a, env) for a in step.args)
    kwargs = {k: _resolve(v, env) for k, v in step.kwargs.items()}
    outcome = rule(*args, **kwargs)
    if not isinstance(outcome, Known):
        return
    if not demand_accepts(out_demand, outcome.value):
        return
    for _, ref, in_demand in backward_demands(step, out_demand, env):
        actual_in = env[ref.to]
        assert demand_accepts(in_demand, actual_in), (
            f"Galois violation on {step}: out={outcome.value} in {out_demand}, "
            f"but operand {ref.to}={actual_in} rejected by {in_demand}"
        )


@EXAMPLES
@given(_CONC_SHAPES, _CONC_SHAPES, _demand_strategy())
# outer backward demand must only emit numel_demand for SlotKind.EXACT slots, not BCAST (#277).
@example((1,), (1,), fixed_demand((TOP_SLOT, bcast_slot(2))))
def test_galois_soundness_broadcast_and_matmul(
    a: tuple[int, ...],
    b: tuple[int, ...],
    d_out: ShapeDemand,
) -> None:
    env: dict[str | int, sr.Shape] = {"a": a, "b": b}
    _check_galois(Step("broadcast", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("matmul", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("inner", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("dot", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("outer", Ref("a"), Ref("b")), env, d_out)


@EXAMPLES
@given(_CONC_SHAPES, st.data(), _demand_strategy())
def test_galois_soundness_axis_and_reshape_ops(
    shape: tuple[int, ...],
    data: st.DataObject,
    d_out: ShapeDemand,
) -> None:
    env: dict[str | int, sr.Shape] = {"x": shape}
    rank = len(shape)
    axis = data.draw(st.integers(min_value=0, max_value=rank - 1))
    keepdims = data.draw(st.booleans())
    _check_galois(Step("reduce", Ref("x"), axis=axis, keepdims=keepdims), env, d_out)
    _check_galois(Step("squeeze", Ref("x"), axis=axis), env, d_out)
    _check_galois(Step("expand_dims", Ref("x"), axis=axis), env, d_out)
    _check_galois(Step("diff", Ref("x"), 1, axis=axis), env, d_out)
    _check_galois(Step("pad", Ref("x"), 1), env, d_out)
    _check_galois(Step("tile", Ref("x"), 2), env, d_out)
    _check_galois(Step("repeat", Ref("x"), 2, axis=axis), env, d_out)
    _check_galois(Step("reshape", Ref("x"), (-1,)), env, d_out)
    _check_galois(Step("ravel", Ref("x")), env, d_out)
    _check_galois(Step("cumulative", Ref("x"), axis=axis), env, d_out)
    if rank >= 2:
        other = data.draw(st.integers(min_value=0, max_value=rank - 1))
        _check_galois(Step("swapaxes", Ref("x"), axis, other), env, d_out)
        _check_galois(Step("moveaxis", Ref("x"), axis, other), env, d_out)
        perm = tuple(reversed(range(rank)))
        _check_galois(Step("transpose", Ref("x"), perm), env, d_out)


@EXAMPLES
@given(_CONC_SHAPES, _CONC_SHAPES, st.data(), _demand_strategy())
def test_galois_soundness_joins(
    a: tuple[int, ...],
    b: tuple[int, ...],
    data: st.DataObject,
    d_out: ShapeDemand,
) -> None:
    env: dict[str | int, sr.Shape] = {"a": a, "b": b}
    axis = data.draw(st.integers(min_value=0, max_value=max(len(a), len(b))))
    _check_galois(Step("concatenate", [Ref("a"), Ref("b")], axis=axis), env, d_out)
    _check_galois(Step("stack", [Ref("a"), Ref("b")], axis=axis), env, d_out)


@EXAMPLES
@given(_CONC_SHAPES, _demand_strategy())
def test_galois_soundness_self_interfering_broadcast(a: tuple[int, ...], d_out: ShapeDemand) -> None:
    env: dict[str | int, sr.Shape] = {"a": a}
    step = Step("broadcast", Ref("a"), Ref("a"))
    outcome = sr.broadcast(a, a)
    if isinstance(outcome, Known) and demand_accepts(d_out, outcome.value):
        for _, ref, in_d in backward_demands(step, d_out, env, self_interfering=True):
            assert demand_accepts(in_d, env[ref.to])


def test_tile_and_repeat_symbolic_divisibility_sound() -> None:
    env: dict[str | int, sr.Shape] = {"x": (1, 1)}
    demand = fixed_demand((TOP_SLOT, exact_slot("n")))
    _check_galois(Step("tile", Ref("x"), 2), env, demand)
    _check_galois(Step("repeat", Ref("x"), 2, axis=1), env, demand)


def test_broadcast_to_demand_with_any() -> None:
    env: dict[str | int, sr.Shape] = {"x": (1, 3)}
    step: Any = Step("broadcast_to", Ref("x"), (2, 3))
    edges = backward_demands(step, TOP_DEMAND, env)
    assert len(edges) == 1
    assert demand_accepts(edges[0][2], (1, 3))


# --- A demand comes from the output, the parameters and the other operands alone (#284) ---

LIBRARIES = ("numpy", "torch", "jax", "mlx", "array-api-strict")

_SIZES = st.one_of(st.integers(min_value=0, max_value=4), st.sampled_from([sr.dim("n"), sr.dim("m"), sr.dim("n*m")]))
_SHAPES: st.SearchStrategy[sr.Shape] = st.lists(_SIZES, max_size=4).map(tuple)


def _profile(name: str) -> Library:
    """The profile the rules read for the library `name`."""
    module = importlib.import_module(f"shaperules._libraries.{name.replace('-', '_')}")
    found = [value for value in vars(module).values() if isinstance(value, Library)]
    return next(value for value in found if value.name == name)


@contextmanager
def _library(name: str) -> Iterator[Any]:
    """Answer for the library `name`, as its `repair_graph` does, and give what `_ask_step` asks."""
    token = LIBRARY.set(_profile(name))
    try:
        yield None if name == "numpy" else sr.library(name)
    finally:
        LIBRARY.reset(token)


def _asked(library: str, step: Step, out: ShapeDemand | sr.Shape, **known: sr.Shape) -> ShapeDemand:
    """The demand on operand `x` of `step`, for an output `out`."""
    demand = out if isinstance(out, ShapeDemand) else demand_from_shape(out)
    with _library(library):
        return next(found for _, ref, found in backward_demands(step, demand, dict(known)) if ref.to == "x")


@st.composite
def _axes_of(draw: st.DrawFn, rank: int) -> Any:
    """An `axis` argument for an array of `rank` axes: in range or not, one or several, or None."""
    one = st.integers(min_value=-rank - 1, max_value=rank)
    return draw(st.one_of(one, one, st.none(), st.lists(one, max_size=3).map(tuple)))


@st.composite
def _shape_near(draw: st.DrawFn, shape: sr.Shape) -> sr.Shape:
    """A shape that often fits beside `shape`: some axes 1, some gone, one resized, or any shape."""
    if draw(st.integers(0, 3)) == 0:
        return draw(_SHAPES)
    sizes = [draw(st.sampled_from([size, size, size, 1])) for size in shape]
    if sizes and draw(st.booleans()):
        sizes[draw(st.integers(0, len(sizes) - 1))] = draw(_SIZES)
    return tuple(sizes[draw(st.sampled_from([0, 0, 0, 1])):])


@st.composite
def _contracted_with(draw: st.DrawFn, rule: str, x: sr.Shape, x_is_left: bool) -> sr.Shape:
    """A shape a product of `rule` takes beside `x`: the axes joined agree, and the others are often not those of `x`.

    A shape near `x` seldom does, unless its sizes are equal or 1.
    """
    if not x or draw(st.integers(0, 4)) == 0:
        return draw(_shape_near(x))
    if rule == "vecdot":
        return (*draw(_shape_near(x[:-1])), x[-1])
    if rule == "inner":
        return (*draw(st.lists(_SIZES, max_size=2)), x[-1])
    # `matmul` and `dot` join the last axis of the left operand to the last but one of the right.
    joined = x[-1] if x_is_left or len(x) == 1 else x[-2]
    if draw(st.integers(0, 3)) == 0:
        return (joined,)
    pair = (joined, draw(_SIZES)) if x_is_left else (draw(_SIZES), joined)
    batch = draw(_shape_near(x[:-2])) if rule == "matmul" else tuple(draw(st.lists(_SIZES, max_size=1)))
    return (*batch, *pair)


@st.composite
def _call(draw: st.DrawFn, rule: str, x: sr.Shape) -> tuple[Step, dict[str | int, sr.Shape]]:
    """A call of `rule` with the operand `x` under repair and its other operands, `y` and `z`."""
    rank = len(x)
    y, z = draw(_shape_near(x)), draw(_shape_near(x))
    env: dict[str | int, sr.Shape] = {"x": x, "y": y, "z": z}
    one = st.integers(min_value=-rank - 1, max_value=rank)
    axis = draw(_axes_of(rank))
    flag = draw(st.booleans())
    count = st.integers(min_value=0, max_value=3)
    others = [Ref("x"), draw(st.sampled_from([Ref("y"), Ref("x"), y])), draw(st.sampled_from([Ref("z"), z]))]
    operands = draw(st.permutations(others[:draw(st.integers(1, 3))]))
    args: tuple[tuple[str, Any], ...]
    if rule in ("reduce", "arg_reduce"):
        args = (("shape", Ref("x")), ("axis", axis), ("keepdims", flag))
    elif rule == "reduce_shape":
        name = draw(st.sampled_from(sorted(sr.reduce_shape_names())))
        args = (("name", name), ("shape", Ref("x")), ("axis", axis), ("keepdims", flag))
    elif rule == "transpose":
        axes = draw(st.one_of(st.none(), st.permutations(range(rank)).map(tuple), st.lists(one, max_size=3).map(tuple)))
        args = (("shape", Ref("x")), ("axes", axes))
    elif rule == "swapaxes":
        args = (("shape", Ref("x")), ("axis1", draw(one)), ("axis2", draw(one)))
    elif rule == "moveaxis":
        args = (("shape", Ref("x")), ("source", draw(one)), ("destination", draw(one)))
        if rank > 1 and draw(st.booleans()):
            args = (("shape", Ref("x")), ("source", (0, 1)), ("destination", (draw(one), draw(one))))
    elif rule in ("squeeze", "expand_dims", "cumulative"):
        args = (("shape", Ref("x")), ("axis", axis))
    elif rule in ("partition", "argpartition"):
        args = (("shape", Ref("x")), ("kth", draw(st.integers(-2, 2))), ("axis", axis))
    elif rule == "diff":
        ends = [draw(st.sampled_from([None, Ref("y"), y, Ref("x"), ()])), draw(st.sampled_from([None, Ref("z"), z]))]
        data: Any = Ref("x")
        if flag and draw(st.booleans()):
            data, ends[0] = Ref("y"), Ref("x")
        args = (("shape", data), ("n", draw(count)), ("axis", draw(one)), ("prepend", ends[0]), ("append", ends[1]))
    elif rule == "pad":
        pair = st.tuples(count, count)
        width = draw(st.one_of(count, pair, st.lists(pair, min_size=rank, max_size=rank).map(tuple), st.just("n")))
        args = (("shape", Ref("x")), ("pad_width", width), ("mode", draw(st.sampled_from(["constant", "edge"]))))
    elif rule == "repeat":
        repeats = draw(st.one_of(count, st.lists(count, max_size=3).map(tuple), st.just("n")))
        args = (("shape", Ref("x")), ("repeats", repeats), ("axis", axis))
    elif rule == "tile":
        args = (("shape", Ref("x")), ("reps", draw(st.one_of(count, st.lists(count, max_size=5).map(tuple)))))
    elif rule == "concatenate":
        args = (("shapes", operands), ("axis", draw(st.one_of(one, one, st.none()))))
    elif rule == "stack":
        args = (("shapes", operands), ("axis", draw(one)))
    elif rule in ("broadcast", "broadcast_arrays"):
        return Step(rule, *operands), env
    elif rule == "where":
        args = tuple(zip(("condition", "x", "y"), draw(st.permutations(others)), strict=True))
    elif rule == "clip":
        ends = [others[1], draw(st.sampled_from([None, others[2]]))]
        args = (("a", Ref("x")), *zip(("a_min", "a_max"), draw(st.permutations(ends)), strict=True))
        if flag:
            args = (("a", ends[0]), ("a_min", Ref("x")), ("a_max", ends[1]))
    elif rule == "broadcast_to":
        args = (("shape", Ref("x")), ("target", draw(st.sampled_from([x, (2, *x), y, Ref("y")]))))
    elif rule == "reshape":
        turned = draw(st.permutations(x))
        news = [(-1,), tuple(turned), (*turned, 1), (*x[1:], -1)]
        args = (("shape", Ref("x")), ("newshape", draw(st.sampled_from(news))))
    elif rule == "ravel":
        args = (("shape", Ref("x")),)
    elif rule == "outer":
        args = tuple(zip(("a", "b"), draw(st.permutations(others[:2])), strict=True))
    else:
        y = env["y"] = draw(_contracted_with(rule, x, flag))
        pair = (Ref("x"), draw(st.sampled_from([Ref("y"), Ref("y"), Ref("y"), Ref("x"), y])))
        args = tuple(zip(("a", "b"), pair if flag else pair[::-1], strict=True))
    # Some of the arguments by position, the rest by keyword.
    split = draw(st.integers(0, len(args)))
    return Step(rule, *(value for _, value in args[:split]), **dict(args[split:])), env


@st.composite
def _demand_around(draw: st.DrawFn, result: sr.Shape) -> ShapeDemand:
    """A demand that accepts `result`: often its sizes, some of them loosened, or any other demand that does."""
    exact = demand_from_shape(result)
    kind = draw(st.sampled_from(["exact", "tail", "loose", "suffix", "tail", "numel", "join", "any"]))
    rank = len(result)
    if kind == "exact":
        return exact
    if kind == "numel":
        return numel_demand(sr.dims.prod(result), min_rank=draw(st.integers(0, rank)))
    if kind == "join":
        return join_demand(draw(_demand_strategy()), exact)
    if kind == "any":
        found = draw(_demand_strategy())
        return found if demand_accepts(found, result) else TOP_DEMAND
    if kind == "tail":
        # A step after this one often asks for the last axis or two only, and for as many axes as there are.
        return suffix_demand(exact.slots[max(0, rank - draw(st.integers(1, 2))):], min_rank=rank)
    slots = [
        draw(st.sampled_from([exact_slot(size), exact_slot(size), bcast_slot(size), TOP_SLOT]))
        if not isinstance(size, int) else
        draw(st.sampled_from([exact_slot(size), bcast_slot(size), at_least_slot(size), at_most_slot(size), TOP_SLOT]))
        for size in result if not isinstance(size, sr.Run)
    ]
    if kind == "loose":
        return fixed_demand(slots)
    return suffix_demand(slots[draw(st.integers(0, len(slots))):], min_rank=draw(st.integers(0, len(slots))))


_BACKWARD_RULES = (
    "transpose", "swapaxes", "moveaxis", "reduce", "reduce_shape", "arg_reduce", "squeeze", "expand_dims",
    "cumulative", "partition", "argpartition", "diff", "pad", "repeat", "tile", "concatenate", "stack",
    "broadcast", "broadcast_arrays", "where", "clip", "broadcast_to", "matmul", "dot", "inner", "outer", "vecdot",
    "reshape", "ravel",
)


@st.composite
def _case(draw: st.DrawFn) -> tuple[str, Step, sr.Shape, ShapeDemand, dict[str | int, sr.Shape]]:
    """A library, a call it takes, its right operand `x`, a demand on its output, and shapes known of its operands.

    The shape known of `x` is any shape, as the shape a broken chain gives it is, or none. That of `y` and `z` is
    the right one or none, as for an operand whose own step is refused.
    """
    library = draw(st.sampled_from(LIBRARIES))
    x = draw(_SHAPES)
    step, env = draw(_call(draw(st.sampled_from(_BACKWARD_RULES)), x))
    with _library(library) as dialect:
        try:
            outcome = _ask_step(step, env, None, dialect)
        except (TypeError, ValueError):
            reject()
    if not isinstance(outcome, Known):
        reject()
    known = {name: shape for name, shape in env.items() if name != "x" and draw(st.integers(0, 3))}
    wrong = draw(st.one_of(st.none(), _SHAPES))
    if wrong is not None:
        known["x"] = wrong
    return library, step, x, draw(_demand_around(outcome.value)), known


_XY = (Ref("x"), Ref("y"))
_ROWS_OPEN = ShapeDemand(PatternKind.SUFFIX, (exact_slot(5),), None, 2)
_EMPTY_OR_NOT = join_demand(demand_from_shape((0, 0, 1)), fixed_demand((TOP_SLOT,)))


@settings(EXAMPLES, max_examples=5 * EXAMPLES.max_examples, suppress_health_check=[HealthCheck.filter_too_much])
@given(_case())
# The four cases of #284: a wrong rank, `axis` None, `prepend`, and an operand with no shape.
@example(("numpy", Step("reduce", Ref("x"), axis=-1), (2, 3, 4), demand_from_shape((2, 3)), {"x": (2, 12)}))
@example(("numpy", Step("cumulative", Ref("x"), axis=None), ("A", "B"), demand_from_shape(("A*B",)), {"x": ("B", "C")}))
@example(("numpy", Step("partition", Ref("x"), 0, axis=None), (2, 3), demand_from_shape((6,)), {"x": (3, 4)}))
@example(("numpy", Step("argpartition", Ref("x"), 0, axis=None), (2, 3), demand_from_shape((6,)), {"x": (3, 4)}))
@example(("numpy", Step("diff", Ref("x"), 1, 0, prepend=(1,)), (4,), demand_from_shape((4,)), {"x": (7,)}))
@example(("numpy", Step("where", (1, 1), *_XY), (7, 1), demand_from_shape((7, 5)), {"x": (7, "D")}))
# An operand with no axes: torch reduces it over axis 0, JAX keeps no axis, and NumPy accumulates it to one.
@example(("torch", Step("reduce_shape", "sum", Ref("x"), axis=(0,), keepdims=True), (), demand_from_shape(()), {}))
@example(("jax", Step("reduce_shape", "median", Ref("x"), keepdims=True), (), demand_from_shape((1,)), {}))
@example(("numpy", Step("cumulative", Ref("x"), axis=0), (), demand_from_shape((1,)), {}))
# torch squeezes no axis but one of size 1, and takes `axis=()` as every axis in a reduction.
@example(("torch", Step("squeeze", Ref("x"), axis=0), (2, 3), demand_from_shape((2, 3)), {"x": (2, 3, 4)}))
@example(("torch", Step("reduce_shape", "sum", Ref("x"), axis=()), (2, 3), demand_from_shape(()), {"x": (2,)}))
# With `n` 0, NumPy's `diff` returns the array and does not read its ends.
@example(("numpy", Step("diff", Ref("x"), n=0, prepend=Ref("x")), (2, 12), demand_from_shape((2, 12)), {"x": (4, 6)}))
@example(("numpy", Step("diff", Ref("y"), n=0, axis=0, prepend=Ref("x")), (0,), demand_from_shape(()), {}))
# The last axis of a product is the right operand's, so it says nothing of the left one.
@example(("numpy", Step("matmul", *_XY), (3, 4), _ROWS_OPEN, {"y": (4, 5)}))
# torch leaves an operand of shape (0,) out of a join, whatever the axis, even where it is the only one.
@example(("torch", Step("concatenate", [*_XY], axis=-2), (0,), _EMPTY_OR_NOT, {"y": (0,)}))
@example(("torch", Step("concatenate", [Ref("x")], axis=2), (0,), demand_from_shape((0,)), {"x": (3, 0)}))
# A volume with no rank asked for is one size only where the result has one axis.
@example(("numpy", Step("pad", Ref("x"), 1), (0, 1), numel_demand(6), {}))
@example(("numpy", Step("broadcast", *_XY), (2, 1), numel_demand(6), {"y": (3,)}))
def test_demand_accepts_the_right_operand_whatever_the_known_shapes(
    case: tuple[str, Step, sr.Shape, ShapeDemand, dict[str | int, sr.Shape]],
) -> None:
    """A wrong shape, or none, at the operand under repair never prunes the right one, nor does a sibling unknown."""
    library, step, right, out_demand, known = case
    right = sr.shape(*right)
    known = {name: sr.shape(*shape) for name, shape in known.items()}
    with _library(library):
        for loc, ref, demand in backward_demands(step, out_demand, known):
            assert ref.to != "x" or demand_accepts(demand, right), (
                f"{library}: {step} gives {out_demand} from x={sr.fmt_shape(right)}, but at {loc}, with {known}, "
                f"the demand is {demand}"
            )


_SMALL = [shape for rank in range(4) for shape in itertools.product((1, 2, 3), repeat=rank) if len({*shape}) == rank]


@pytest.mark.parametrize("step", [
    Step("matmul", *_XY), Step("matmul", *_XY[::-1]), Step("dot", *_XY), Step("dot", *_XY[::-1]), Step("inner", *_XY),
    Step("outer", *_XY), Step("vecdot", *_XY), Step("broadcast", *_XY), Step("stack", [*_XY], -1),
    Step("concatenate", [*_XY], 0), Step("concatenate", [*_XY], -1),
], ids=repr)
def test_demand_of_a_step_of_two_operands_on_every_small_shape(step: Step) -> None:
    """Every pair of shapes with no two axes of one size, and every tail of the result with every least rank.

    Such pairs tell each axis from the others, and random shapes seldom give one that fits.
    """
    fitting = 0
    for x, y in itertools.product(_SMALL, repeat=2):
        outcome = _ask_step(step, {"x": x, "y": y}, None, None)
        if not isinstance(outcome, Known):
            continue
        fitting += 1
        slots, rank = demand_from_shape(outcome.value).slots, len(outcome.value)
        for kept, least in itertools.product(range(rank + 1), repeat=2):
            out_demand = suffix_demand(slots[rank - kept:], min_rank=least)
            for _, ref, demand in backward_demands(step, out_demand, {"x": (9,), "y": y}):
                assert ref.to != "x" or demand_accepts(demand, x), (x, y, str(out_demand), str(demand))
    assert fitting > 10


@pytest.mark.parametrize("wrong", [None, (), (5,), (2, 12), (9, 9, 9, 9)])
def test_demand_is_as_sharp_as_the_output_whatever_the_known_shape(wrong: sr.Shape | None) -> None:
    """The formulas of the design, for an operand of no known shape or of any wrong one."""
    known: dict[str, sr.Shape] = {} if wrong is None else {"x": wrong}
    b, d, n = sr.dim("B"), sr.dim("D"), sr.dim("n")

    def asked(step: Step, out: sr.Shape, **others: sr.Shape) -> ShapeDemand:
        return _asked("numpy", step, sr.shape(*out), **known, **others)

    x = Ref("x")
    assert asked(Step("reduce", x, axis=-1), (2, 3)) == fixed_demand((exact_slot(2), exact_slot(3), TOP_SLOT))
    assert asked(Step("reduce", x, axis=0), (b, d)) == fixed_demand((TOP_SLOT, exact_slot(b), exact_slot(d)))
    assert asked(Step("reduce", x, axis=0, keepdims=True), (1, d)) == fixed_demand((TOP_SLOT, exact_slot(d)))
    assert asked(Step("reduce", x, axis=0, keepdims=True), (2, d)).is_bot()
    assert asked(Step("transpose", x, (1, 2, 0)), (b, d, n)) == demand_from_shape((n, b, d))
    assert asked(Step("transpose", x), (b, d)) == demand_from_shape((d, b))
    assert asked(Step("swapaxes", x, 0, -1), (b, d, n)) == demand_from_shape((n, d, b))
    assert asked(Step("moveaxis", x, 0, -1), (b, d, n)) == demand_from_shape((n, b, d))
    assert asked(Step("expand_dims", x, 1), (b, 1, d)) == demand_from_shape((b, d))
    assert asked(Step("expand_dims", x, 1), (b, 2, d)).is_bot()
    assert asked(Step("squeeze", x, axis=1), (b, d)) == demand_from_shape((b, 1, d))
    assert asked(Step("diff", x, 2), (b, 3)) == demand_from_shape((b, 5))
    assert asked(Step("pad", x, ((1, 2), (0, 1))), (b, d)) == demand_from_shape(sr.shape("B - 3", "D - 1"))
    assert asked(Step("repeat", x, 2, axis=0), ("2*n", d)) == demand_from_shape((n, d))
    assert asked(Step("cumulative", x, axis=0), (b, d)) == demand_from_shape((b, d))
    assert asked(Step("partition", x, 0), (4, d)) == demand_from_shape((4, d))
    for step in (Step("cumulative", x, axis=None), Step("reshape", x, (-1,))):
        assert asked(step, (6,)) == numel_demand(6)
    assert asked(Step("concatenate", [x, Ref("y")], 0), (b, d), y=(2, d)) == demand_from_shape(sr.shape("B - 2", "D"))
    assert asked(Step("stack", [x, Ref("y")], 1), (b, 2, d)) == demand_from_shape((b, d))
    where = asked(Step("where", (1, 1), x, Ref("y")), (7, 5))
    assert where == suffix_demand((bcast_slot(7), bcast_slot(5)))


def test_demand_reads_the_ends_of_diff() -> None:
    """`prepend` and `append` take their lengths off the array's, and the array takes its own off an end's."""
    step = Step("diff", Ref("x"), 1, 0, prepend=Ref("p"), append=(2,))
    assert _asked("numpy", step, (4,), p=(1,)) == demand_from_shape((2,))
    assert _asked("numpy", step, (4,), p=()) == demand_from_shape((2,))
    # An end of unknown length leaves the array's open, but not its rank.
    assert _asked("numpy", step, (4,)) == fixed_demand((TOP_SLOT,))
    # One end alone is longer than the output allows.
    assert _asked("numpy", step, (4,), p=(10,)).is_bot()
    end = _asked("numpy", Step("diff", Ref("y"), axis=0, prepend=Ref("x")), (3, "D"), y=(3, "D"))
    # One with no axes counts as one element.
    assert demand_accepts(end, (1, "D")) and demand_accepts(end, ()) and not demand_accepts(end, (2, "D"))


def test_demand_of_a_product_with_open_rows() -> None:
    """The left operand of `matmul` has the output's rows, and the right one its columns."""
    x, y = _XY
    assert _asked("numpy", Step("matmul", x, y), _ROWS_OPEN, y=(4, 5)) == suffix_demand(
        (TOP_SLOT, exact_slot(4)), min_rank=2
    )
    assert _asked("numpy", Step("matmul", y, x), _ROWS_OPEN, y=(3, 4)) == suffix_demand(
        (exact_slot(4), exact_slot(5)), min_rank=2
    )


def test_demand_of_a_join_reads_the_output_and_the_siblings() -> None:
    x, y = _XY
    open_axis = fixed_demand((exact_slot(2), TOP_SLOT, exact_slot(2), exact_slot(3)))
    assert _asked("numpy", Step("stack", [y, x], 0), open_axis, y=(5, 2, 3)) == demand_from_shape((5, 2, 3))
    alone = _asked("numpy", Step("stack", [x, y], 0), open_axis)
    assert alone == fixed_demand((TOP_SLOT, exact_slot(2), exact_slot(3)))
    open_axis = fixed_demand((TOP_SLOT, exact_slot(4), exact_slot(3)))
    assert _asked("numpy", Step("concatenate", [y, x], 1), open_axis, y=(5, 2, 3)) == demand_from_shape((5, 2, 3))
    # A volume settles the axis joined once a sibling settles the others.
    assert _asked("numpy", Step("concatenate", [y, x], 0), numel_demand(12), y=(1, 3)) == demand_from_shape((3, 3))
    # Where a sibling does not fit the output, either is at fault: the demand accepts what fits one of them.
    apart = _asked("numpy", Step("stack", [y, x], 0), demand_from_shape((2, 5)), y=(3,))
    assert _spelled(apart) == {str(demand_from_shape((5,))), str(demand_from_shape((3,)))}


def test_demand_of_a_join_that_leaves_an_operand_out() -> None:
    """torch's `concatenate` of `(0,)` alone, or beside others, reads no axis of it."""
    x, y = _XY
    demand = _asked("torch", Step("concatenate", [x, y], axis=-2), _EMPTY_OR_NOT, y=(0,))
    assert demand_accepts(demand, (0,)) and demand_accepts(demand, (0, 0, 1)) and not demand_accepts(demand, (2,))
    assert _asked("torch", Step("concatenate", [x], axis=2), (0,)) == demand_from_shape((0,))


def test_demand_keeps_a_volume() -> None:
    """A step that keeps the volume, or multiplies it, passes it on whatever the rank of its output."""
    x, y = _XY
    kept = (
        Step("diff", x, 0, prepend=(2,)), Step("cumulative", x, axis=0), Step("transpose", x),
        Step("squeeze", x, axis=0), Step("where", (1,), x, ()), Step("broadcast", x, y), Step("tile", x, (1, 1)),
    )
    for step in kept:
        demand = _asked("numpy", step, numel_demand(6), y=(1, 1))
        assert demand_accepts(demand, (1, 2, 3)) and not demand_accepts(demand, (1, 5)), step
    for step in (Step("tile", x, (2, 1)), Step("repeat", x, 2, axis=0), Step("stack", [x, y], 0)):
        demand = _asked("numpy", step, numel_demand(12))
        assert demand_accepts(demand, (2, 3)) and not demand_accepts(demand, (3, 4)), step
    # Two axes repeated by an unknown count, or resized, keep no volume.
    assert demand_accepts(_asked("numpy", Step("tile", x, "k"), numel_demand(12)), (5, 5))


def test_demand_of_a_volume_is_a_size_where_there_is_one_axis() -> None:
    """`pad` keeps no volume, but a result of one axis and 6 elements has the length 6."""
    demand = _asked("numpy", Step("pad", Ref("x"), 1), numel_demand(6))
    assert demand_accepts(demand, (4,)) and not demand_accepts(demand, (5,)) and demand_accepts(demand, (0, 1))
    demand = _asked("numpy", Step("reduce", Ref("x"), axis=0), numel_demand(6))
    assert demand_accepts(demand, (3, 6)) and not demand_accepts(demand, (6, 3)) and demand_accepts(demand, (5, 2, 3))


def test_demand_of_a_step_that_is_empty_or_not() -> None:
    """`diff` stops at 0, so an output of 0 asks for a length of at most `n`."""
    demand = _asked("numpy", Step("diff", Ref("x"), 2), (0,))
    assert [demand_accepts(demand, (size,)) for size in range(4)] == [True, True, True, False]


def test_demand_joins_the_ranks_an_operand_may_have() -> None:
    """torch reduces an operand with no axes over axis 0, and JAX does not."""
    step = Step("reduce", Ref("x"), axis=0)
    assert _spelled(_asked("torch", step, ())) == {str(fixed_demand((TOP_SLOT,))), str(fixed_demand(()))}
    assert _asked("jax", step, ()) == fixed_demand((TOP_SLOT,))


def test_demand_of_every_operand_wherever_it_stands() -> None:
    """An operand given by keyword, in a list or in a keyword's list has the demand of one given by position."""
    x, y = _XY
    out, known = demand_from_shape((5, 3)), {"y": (3, 3)}
    for step, where in (
        (Step("concatenate", [x, y], 0), (0, 0)),
        (Step("concatenate", shapes=[x, y], axis=0), ("shapes", 0)),
    ):
        found = {ref.to: (loc, demand) for loc, ref, demand in backward_demands(step, out, known)}
        assert found["x"] == (where, demand_from_shape((2, 3)))
    found = {ref.to: (loc, demand) for loc, ref, demand in backward_demands(Step("transpose", shape=x), out, {})}
    assert found["x"] == ("shape", demand_from_shape((3, 5)))


def test_demand_of_one_edge_keeps_the_other_operand() -> None:
    """A repair of a producer changes both operands that read it; a repair of one edge leaves the other."""
    step = Step("concatenate", [Ref("x"), Ref("x")], 0)
    out, known = demand_from_shape((5, 3)), {"x": (2, 3)}
    both = [demand for *_, demand in backward_demands(step, out, known)]
    one = [demand for *_, demand in backward_demands(step, out, known, one_edge=True)]
    assert both == [fixed_demand((TOP_SLOT, exact_slot(3)))] * 2
    assert one == [demand_from_shape((3, 3))] * 2


def test_at_most_slot() -> None:
    assert at_most_slot(-1) == BOT_SLOT
    assert meet_slot(at_most_slot(3), at_most_slot(1)) == at_most_slot(1)
    assert meet_slot(at_most_slot(1), at_least_slot(2)) == BOT_SLOT
    assert meet_slot(at_most_slot(1), exact_slot(1)) == exact_slot(1)
    assert meet_slot(at_most_slot(1), exact_slot(2)) == BOT_SLOT
    assert [slot_accepts(at_most_slot(1), size) for size in (0, 1, 2, sr.dim("n"))] == [True, True, False, True]


def test_join_of_demands() -> None:
    one, two = demand_from_shape((2, 3)), demand_from_shape((6,))
    assert join_demand() == BOT_DEMAND
    assert join_demand(one, BOT_DEMAND) == one
    assert join_demand(one, TOP_DEMAND) == TOP_DEMAND
    assert join_demand(one, fixed_demand((exact_slot(2), TOP_SLOT))) == fixed_demand((exact_slot(2), TOP_SLOT))
    both = join_demand(one, two)
    assert demand_accepts(both, (2, 3)) and demand_accepts(both, (6,)) and not demand_accepts(both, (3, 2))
    assert meet_demand(both, fixed_demand((TOP_SLOT,))) == two


@EXAMPLES
@given(_demand_strategy(), _demand_strategy(), _CONC_SHAPES)
def test_join_accepts_what_its_options_accept(a: ShapeDemand, b: ShapeDemand, shape: sr.Shape) -> None:
    joined = join_demand(a, b)
    assert demand_accepts(joined, shape) or not (demand_accepts(a, shape) or demand_accepts(b, shape))


# --- Targets and orders of axes for a repair (#284, #287, #288) ---


_AXIS_SIZES = st.sampled_from([1, 2, 3, "A", "B"]).map(sr.dim)
_ASKED = st.one_of(st.just(TOP_SLOT), _AXIS_SIZES.map(exact_slot), _AXIS_SIZES.map(bcast_slot))


@EXAMPLES
@given(st.integers(0, 5).flatmap(lambda rank: st.tuples(
    st.lists(_AXIS_SIZES, min_size=rank, max_size=rank).map(tuple), st.lists(_ASKED, min_size=rank, max_size=rank),
)))
def test_every_order_that_fits_is_found(asked: tuple[sr.Shape, list[SlotDemand]]) -> None:
    shape, slots = asked
    every = [
        order for order in itertools.permutations(range(len(shape)))
        if all(slot_accepts(slot, shape[axis]) for slot, axis in zip(slots, order, strict=True))
    ]
    proven = {
        order for order in every if all(slot_proven(slot, shape[axis]) for slot, axis in zip(slots, order, strict=True))
    }
    found = _bipartite_perms(shape, slots, None, 1000)
    assert sorted(found) == every
    assert {*found[:len(proven)]} == proven, "what is proven comes before what only may fit"
    few = _bipartite_perms(shape, slots, None, 8)
    assert len(few) == len({*few}) == min(8, len(every)) and {*few} <= {*every}
    results = {tuple(shape[axis] for axis in order) for order in proven}
    if len(results) <= 8:
        assert results <= {tuple(shape[axis] for axis in order) for order in few}, "a new shape before a second way"


@pytest.mark.parametrize("rank", [12, 24, 64])
def test_orders_of_a_high_rank(rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The work grows with the rank, not with the number of orders: counted in sizes compared, not in seconds."""
    asked = [0]
    accepts = _step_edits.slot_accepts

    def counted(*args: Any) -> bool:
        asked[0] += 1
        return accepts(*args)

    monkeypatch.setattr(_step_edits, "slot_accepts", counted)
    assert _bipartite_perms((2,) * (rank - 1) + (3,), [exact_slot(2)] * rank, None, 32) == []
    ends = [bcast_slot(2), *[bcast_slot(3)] * (rank - 1)]
    found = _bipartite_perms((1,) * (rank - 2) + (2, 3), ends, None, 32)
    assert len(found) == 32 and all(order[0] == rank - 2 for order in found[:rank - 1])
    assert asked[0] <= 2 * rank * rank


def test_an_adapter_target_with_a_one() -> None:
    """A slot that takes 1 or `D` is given the 1 where the sizes of the operand are to be kept (#288)."""
    asked = fixed_demand((bcast_slot(sr.dim("N")), bcast_slot(sr.dim("D"))))
    assert sr.shape("N", 1) in instantiate_targets(asked, sr.shape("N"))
    assert sr.shape("A", "C*D") in instantiate_targets(
        suffix_demand((bcast_slot(sr.dim("A")), bcast_slot(sr.dim("C*D")))), sr.shape("A", "C", "D")
    ), "as few axes as the demand allows"


def test_other_orders_of_the_axes() -> None:
    """An exchange of two axes comes first, then a move of one, then the rest (#287)."""
    found = rearranged_targets(TOP_DEMAND, (2, 3, 4), limit=10)
    assert found == [(2, 4, 3), (4, 3, 2), (3, 2, 4), (2, 3, 4), (3, 4, 2), (4, 2, 3)]
    assert rearranged_targets(suffix_demand((exact_slot(2),)), (2, 3, 4)) == [(4, 3, 2), (3, 4, 2)]
    assert len(rearranged_targets(TOP_DEMAND, tuple(range(2, 32)), limit=5)) == 5
    assert rearranged_targets(TOP_DEMAND, None) == []


@EXAMPLES
@given(_demand_strategy(), _CONC_SHAPES)
def test_targets_may_be_as_large_as_the_operand(demand: ShapeDemand, shape: sr.Shape) -> None:
    volume = sr.dims.prod(shape)
    assert not any(sr.dims.unequal(sr.dims.prod(target), volume) for target in instantiate_targets(demand, shape))
    orders = rearranged_targets(demand, shape)
    assert all(sorted(order) == sorted(shape) and demand_accepts(demand, order) for order in orders)


@pytest.mark.parametrize(("expect", "takes", "refuses"), [
    ((sr.ANY_RUN, "D"), [("D",), ("B", "D"), ("B", "T", "D")], [()]),
    (("B", sr.ANY_RUN), [("B",), ("B", "T", "D")], [()]),
    (("B", sr.ANY_RUN, 3), [("B", 3), ("B", 4, 3)], [(3,), ("B", 3, 4)]),
])
def test_demand_of_a_shape_with_a_run(expect: Any, takes: list[Any], refuses: list[Any]) -> None:
    """The axes after the run are asked for, and as many axes as there are beside it."""
    demand = demand_from_shape(sr.dims.as_shape(expect))
    assert all(demand_accepts(demand, sr.dims.as_shape(shape)) for shape in takes)
    assert not any(demand_accepts(demand, sr.dims.as_shape(shape)) for shape in refuses)


def test_axes_before_a_run_have_a_place_in_a_shape_of_each_rank() -> None:
    demand = demand_from_shape(sr.dims.as_shape(("B", sr.ANY_RUN, 3)), most_axes=4)
    assert [len(option.slots) for option in _options(demand)] == [2, 3, 4, 1]
    for shape, fits in ((("B", 4, 3), True), ((5, 4, 3), True), ((3,), False), (("B", 3, 4), False)):
        assert demand_accepts(demand, sr.dims.as_shape(shape)) is fits
    first = demand_from_shape(sr.dims.as_shape((2, sr.ANY_RUN)), most_axes=3)
    assert not demand_accepts(first, (4, 5, 6)) and demand_accepts(first, (2, 5, 6))
    assert demand_accepts(first, (4, 5, 6, 7)), "past `most_axes` only the number of axes is asked for"


def test_a_wide_join_keeps_the_last_axes_it_shares() -> None:
    ranks = [fixed_demand((*(TOP_SLOT,) * count, exact_slot(count + 5), exact_slot("K"))) for count in range(14)]
    assert join_demand(*ranks) == suffix_demand((exact_slot("K"),), min_rank=2)


def test_one_axis_of_1_more_or_less() -> None:
    assert resized_targets(TOP_DEMAND, (2, 3)) == [(2, 1, 3), (2, 3, 1)]
    assert resized_targets(ShapeDemand(PatternKind.TOP, min_rank=3), (2, 3)) == [(1, 2, 3), (2, 1, 3), (2, 3, 1)]
    assert resized_targets(fixed_demand((TOP_SLOT,)), (1, 3)) == [(3,)]
    assert resized_targets(TOP_DEMAND, ()) == []


@pytest.mark.parametrize(("shape", "first"), [((), None), ((3,), "()"), ((3, 1), None)])
def test_a_sum_over_no_axis(shape: sr.Shape, first: str | None) -> None:
    """Where the operand has the shape asked for already, `axis=()` keeps it, if no axis of 1 can be summed instead."""
    edits = solve_step_edits(Step("reduce", Ref("x")), demand_from_shape(shape), {"x": shape})
    assert any(edit.kwargs.get("axis") == () for edit in edits) is (first is not None)


@pytest.mark.parametrize("step", [
    Step("broadcast_arrays", Ref("x0"), Ref("x1")),
    Step("where", Ref("x1"), Ref("x0"), (1,)),
    Step("clip", Ref("x0"), Ref("x1"), None),
])
def test_broadcast_invert_symbolic_sibling_may_be_one(step: Step) -> None:
    """A sibling axis not proven unequal to 1 may pass any operand size through broadcast."""
    out_d = suffix_demand([exact_slot(1)])
    known: dict[str | int, sr.Shape] = {"x0": (), "x1": ("a", "a")}
    edge = next(d for _, ref, d in backward_demands(step, out_d, known) if ref.to == "x0")
    assert demand_accepts(edge, (3, 1), sr.Facts().equal("a", 1)) is True
    assert edge == suffix_demand([exact_slot(1)])
    assert demand_accepts(
        next(d for _, ref, d in backward_demands(step, out_d, known, facts=sr.Facts().equal("a", 1)) if ref.to == "x0"),
        (3, 1),
        sr.Facts().equal("a", 1),
    ) is True
    # When facts prove a != 1, output exact_slot(1) is impossible (BOT), and TOP_DEMAND keeps bcast_slot("a").
    not_one = sr.Facts().at_least("a", 2)
    assert next(d for _, ref, d in backward_demands(step, out_d, known, facts=not_one) if ref.to == "x0").is_bot()
    sharp = next(d for _, ref, d in backward_demands(step, TOP_DEMAND, known, facts=not_one) if ref.to == "x0")
    assert sharp == suffix_demand([bcast_slot("a", not_one), bcast_slot("a", not_one)])


def test_broadcast_invert_at_least_requires_unequal_to_one() -> None:
    """The AT_LEAST branch only emits bcast_slot(b_dim) when b_dim is also proven unequal to 1."""
    step = Step("broadcast_arrays", Ref("x0"), Ref("x1"))
    known: dict[str | int, sr.Shape] = {"x0": (), "x1": ("a",)}
    at_least_one = suffix_demand([at_least_slot(1)])
    for facts in (None, sr.Facts().at_least("a", 1)):
        edge = backward_demands(step, at_least_one, known, facts=facts)[0][2]
        assert edge == TOP_DEMAND
        assert demand_accepts(edge, (3,), sr.Facts().equal("a", 1)) is True

    # With a >= 2 proven, both at_least(a, bound) and unequal(a, 1) hold.
    ge_two = sr.Facts().at_least("a", 2)
    for bound in (1, 2):
        edge = backward_demands(step, suffix_demand([at_least_slot(bound)]), known, facts=ge_two)[0][2]
        assert edge == suffix_demand([bcast_slot("a", ge_two)])
        assert demand_accepts(edge, (1,), ge_two) is True
        assert demand_accepts(edge, (2,), ge_two) is True
        assert demand_accepts(edge, (3,), sr.Facts().equal("a", 2)) is False


def test_transpose_explicit_axes_fixes_rank_for_open_output_demand() -> None:
    """Explicit `axes` fixes `transpose`'s operand rank even when output demand is open-ranked (#465)."""
    x = Ref("x")
    out = suffix_demand((bcast_slot("B"), bcast_slot("H"), exact_slot("T"), exact_slot("D")), min_rank=2)
    expected = fixed_demand((bcast_slot("B"), exact_slot("T"), bcast_slot("H"), exact_slot("D")))

    # Both tuple/list and positional/keyword forms fix the rank and invert the permutation.
    for step in (
        Step("transpose", x, (0, 2, 1, 3)),
        Step("transpose", x, [0, 2, 1, 3]),
        Step("transpose", x, axes=(0, 2, 1, 3)),
        Step("transpose", x, (0, -2, 1, -1)),
    ):
        assert _asked("numpy", step, out) == expected

    # TOP_DEMAND and numel_demand still gain the fixed rank.
    assert _asked("numpy", Step("transpose", x, (0, 2, 1, 3)), TOP_DEMAND) == fixed_demand((TOP_SLOT,) * 4)
    assert _asked("numpy", Step("transpose", x, (0, 2, 1, 3)), numel_demand(24)) == fixed_demand(
        (TOP_SLOT,) * 4, numel=24
    )

    # axes=None leaves the rank open: two axes are the last two of the output exchanged.
    assert _asked("numpy", Step("transpose", x, None), out) == join_demand(
        fixed_demand((exact_slot("D"), exact_slot("T"))), ShapeDemand(PatternKind.TOP, min_rank=3)
    )

    # Identity axes with min_rank above len(axes) is unsatisfiable.
    assert _asked("numpy", Step("transpose", x, (0, 1, 2)), suffix_demand((exact_slot("T"),), min_rank=5)).is_bot()


def test_transpose_edge_case_axes_for_open_output_demand() -> None:
    """Empty, single-int, and invalid `axes` behave soundly under open-ranked demands."""
    x = Ref("x")

    # Empty axes fix rank to 0.
    assert _asked("numpy", Step("transpose", x, ()), TOP_DEMAND) == fixed_demand(())
    assert _asked("numpy", Step("transpose", x, ()), suffix_demand((exact_slot(1),))) == fixed_demand(())
    assert _asked("numpy", Step("transpose", x, ()), suffix_demand((exact_slot(3),))).is_bot()

    # Single integer axis fixes rank to 1 under NumPy; other libraries refuse it and fall back cleanly.
    assert _asked("numpy", Step("transpose", x, 0), suffix_demand((exact_slot("T"),))) == fixed_demand(
        (exact_slot("T"),)
    )
    for lib in ("jax", "torch", "mlx"):
        fallback = _asked(lib, Step("transpose", x, 0), suffix_demand((exact_slot("T"),)))
        assert demand_accepts(fallback, (5,))

    # Duplicate, out-of-range, and wrong-type axes fall back without crashing.
    out = suffix_demand((exact_slot("T"),))
    for bad_axes in ((0, 0), (0, -1, 2), (0, 5), (True, False), (0, "a"), 1.5, True):
        demand = _asked("numpy", Step("transpose", x, bad_axes), out)
        assert demand == ShapeDemand(PatternKind.TOP, (), None, out.min_rank)


def test_pad_per_axis_widths_fixes_rank_for_open_output_demand() -> None:
    """Per-axis `pad_width` sequences of length >= 2 fix `pad`'s operand rank for open demands."""
    x = Ref("x")
    assert _asked("numpy", Step("pad", x, ((0, 0), (1, 1), (2, 2))), suffix_demand((exact_slot(10),))) == fixed_demand(
        (TOP_SLOT, TOP_SLOT, exact_slot(6))
    )
    assert _asked(
        "numpy", Step("pad", x, ([0, 0], [1, 1])), suffix_demand((exact_slot(10), exact_slot(20)))
    ) == fixed_demand((exact_slot(10), exact_slot(18)))
    assert _asked("numpy", Step("pad", x, ((1,), (2,))), TOP_DEMAND) == fixed_demand((TOP_SLOT, TOP_SLOT))

    # Broadcastable widths leave the rank open.
    for width in (1, (1, 2), ((1, 2),)):
        assert _asked("numpy", Step("pad", x, width), TOP_DEMAND) == TOP_DEMAND

    # Invalid or mixed widths fall back cleanly without crashing.
    for bad_width in (((), ()), (1, (2, 3))):
        assert _asked("numpy", Step("pad", x, bad_width), TOP_DEMAND) == TOP_DEMAND


# --- An output of open rank: the rule asked at each rank of its operand (#517) ---


def _open_calls(rule: str) -> Iterator[Step]:
    """Calls of `rule` on `x` that name axes from both ends, few enough to enumerate."""
    x, pairs = Ref("x"), [*itertools.product(range(-3, 3), repeat=2)]
    several: list[Any] = [None, (), *range(-4, 4)]
    several += [axes for count in (2, 3) for axes in itertools.combinations(range(-4, 4), count)]
    if rule == "transpose":
        orders = [order for count in range(5) for order in itertools.permutations(range(count))]
        yield from (Step(rule, shape=x, axes=axes) for axes in (None, 0, -1, (0, -1), (-1, 0, 1), *orders))
    elif rule == "swapaxes":
        yield from (Step(rule, shape=x, axis1=one, axis2=other) for one, other in pairs)
    elif rule == "moveaxis":
        yield from (Step(rule, shape=x, source=one, destination=other) for one, other in pairs)
        yield from (Step(rule, shape=x, source=one, destination=other) for one in pairs[::5] for other in pairs)
    elif rule in ("reduce", "arg_reduce", "reduce_shape"):
        name = {"name": "sum"} if rule == "reduce_shape" else {}
        yield from (Step(rule, **name, shape=x, axis=axis, keepdims=keep) for axis in several for keep in (False, True))
    elif rule in ("squeeze", "expand_dims"):
        yield from (Step(rule, shape=x, axis=axis) for axis in several)
    elif rule in ("cumulative", "partition", "argpartition", "repeat", "diff"):
        more: list[dict[str, Any]] = [{"kth": 0} if "partition" in rule else {"repeats": 2} if rule == "repeat" else {}]
        if rule == "diff":
            more += [{"n": 0}, {"n": 2}, *({"prepend": end, "append": Ref("y")} for end in ((), (1,), (2, 2, 2)))]
        yield from (Step(rule, shape=x, axis=axis, **rest) for axis in range(-4, 4) for rest in more)
    elif rule == "pad":
        widths = (0, 1, (1, 2), *(((1, 0),) * count for count in range(1, 6)))
        modes = ("constant", "edge")
        yield from (Step(rule, shape=x, pad_width=width, mode=mode) for width in widths for mode in modes)
    elif rule == "tile":
        yield from (Step(rule, shape=x, reps=reps) for reps in (0, 2, (), (2,), (1, 1), (1, 1, 1, 3), (2, 3, 1, 1, 1)))
    else:
        assert rule == "index", f"no calls of {rule}"
        items = (slice(None), slice(1, None), 0, None, Ellipsis)
        keys = [key for count in range(4) for key in itertools.product(items, repeat=count) if key.count(...) < 2]
        keys += [(slice(None),) * 4 + (0,), (slice(np.int64(1), None), np.int64(-1))]
        yield from (Step(rule, shape=x, key=key) for key in (0, *keys))


@pytest.mark.parametrize("rule", sorted(_AXISWISE))
def test_a_rule_does_one_thing_at_every_rank_past_the_ones_it_tells_apart(rule: str) -> None:
    """What `_open_rank_backward` takes for granted of all larger ranks, for every library.

    Past `_named_rank`, a rule that refuses a rank refuses every larger one,
    and one that does not takes away as many axes, changes the volume by as
    much and is the identity or not at each.
    """
    calls = 0
    for library, step in itertools.product(LIBRARIES, _open_calls(rule)):
        call = _edge_call(step, "shape", {})
        assert call is not None
        named = _named_rank(call)
        with _library(library):
            profile = LIBRARY.get()
            if _takes_every_axis(profile, call):
                continue
            answers = [_branches(profile, call, rank, rank) for rank in range(named + 1, named + 7)]
        calls += 1
        taken = answers.index(None) if None in answers else len(answers)
        assert not any(answers[taken:]), f"{library}: {step} takes a rank past {named + 1 + taken}, which it refuses"
        ways = {
            frozenset(
                (rank - len(branch.out), _volume_factor(branch), branch.out == tuple(map(_axis_atom, range(rank))))
                for branch in found or () if branch.out is not None
            )
            for rank, found in enumerate(answers[:taken], named + 1)
        }
        assert len(ways) < 2, f"{library}: {step} does {ways} past {named} axes"
    assert calls >= 35


@pytest.mark.parametrize("rule", sorted(_AXISWISE))
def test_demand_of_an_open_rank_accepts_operands_of_every_rank(rule: str) -> None:
    """Operands of more and of fewer axes than the ranks asked about, below a tail, a volume and a wide join."""
    checks = 0
    wide = [fixed_demand((*(TOP_SLOT,) * count, exact_slot(97))) for count in range(14)]
    for step, rank in itertools.product([*_open_calls(rule)][::3], range(9)):
        axes = step.kwargs.get("axis") if rule == "squeeze" else ()
        ones = {axis % rank for axis in ((axes,) if isinstance(axes, int) else axes or ()) if rank}
        shape = tuple(1 if axis in ones else axis + 2 for axis in range(rank))
        for y in ((), (1,) * rank) if Ref("y") in step.kwargs.values() else ((),):
            outcome = _ask_step(step, {"x": shape, "y": y}, None, None)
            if not isinstance(outcome, Known):
                continue
            slots = demand_from_shape(outcome.value).slots
            outs = [suffix_demand(slots[at:], min_rank=len(slots) - at) for at in range(len(slots) + 1)]
            outs += [TOP_DEMAND, numel_demand(sr.dims.prod(outcome.value))]
            outs += [join_demand(*wide, suffix_demand(slots[-1:]))]
            for out, ranks in itertools.product(outs, ((), (4, 1), (6,))):
                (_, _, demand), *_ = backward_demands(step, out, {"y": y}, ranks=ranks)
                assert demand_accepts(demand, shape), f"{step} gives {out} from {shape}, not {demand} ({ranks=})"
                checks += 1
    assert checks > 300


def test_an_open_rank_is_asked_about_at_each_rank_given() -> None:
    """The known last sizes reach an operand of each rank, in the order given, and larger ones keep the rank alone."""
    out = suffix_demand((exact_slot("T"), exact_slot("D")), min_rank=2)
    (_, _, demand), = backward_demands(Step("swapaxes", Ref("x"), 1, 2), out, {}, ranks=(4, 3))
    t, d = exact_slot("T"), exact_slot("D")
    assert _options(demand) == (
        fixed_demand((TOP_SLOT, t, TOP_SLOT, d)), fixed_demand((TOP_SLOT, d, t)),
        fixed_demand((TOP_SLOT, TOP_SLOT, TOP_SLOT, t, d)), ShapeDemand(PatternKind.TOP, min_rank=6),
    )
    # Two of these axes are one at 5 and at 6 axes, which the rule refuses, but not at 7.
    (_, _, demand), = backward_demands(Step("reduce", Ref("x"), axis=(3, -2, -3)), TOP_DEMAND, {}, ranks=(4,))
    assert demand_accepts(demand, (2,) * 7)


def test_demand_of_a_join_reads_the_options_its_operands_agree_with() -> None:
    """An output that the other operands rule out says something only where they rule out every one."""
    other, fits = fixed_demand((TOP_SLOT,) * 3), fixed_demand((TOP_SLOT, exact_slot(5)))
    for step, y in ((Step("concatenate", [*_XY], 1), (3, 4)), (Step("stack", [*_XY], 0), (5,))):
        assert _asked("numpy", step, join_demand(other, fits), y=y) == _asked("numpy", step, fits, y=y)
        assert not _asked("numpy", step, other, y=y).is_bot()

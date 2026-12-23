"""Tests for `shaperules.graph`: bidirectional whole-DAG repair and NumPy soundness."""
from __future__ import annotations

import functools
import itertools
import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules.cases import TRUE
from shaperules.chains import _MAX_TRAILS, _SHAPE_RULES, Chain, Ref, Step, _resolve, _step_paths
from shaperules.dims import names
from shaperules.graph import (
    EdgeEdit,
    Edit,
    GraphRepair,
    StepEdit,
    _ask_step,
    _chain_key,
    _operand_refs,
    _same_call,
    _splice_adapter,
    _Standing,
    _with_one_edit_less,
    _with_step,
    _written_before,
)

from .oracle import SIZES, satisfiable


def _run_step(step: Step, arrays: dict[str | int, np.ndarray[Any, Any]], sizes: dict[str, int]) -> Any:
    """Execute one `Chain` step on NumPy arrays."""
    args = tuple(_resolve(arg, arrays) for arg in step.args)
    kwargs = {key: _resolve(val, arrays) for key, val in step.kwargs.items()}

    def concrete(value: Any) -> Any:
        if isinstance(value, tuple):
            if all(not isinstance(x, (slice, type(None), np.ndarray, bool)) for x in value):
                try:
                    return tuple(sr.substitute_shape(value, sizes))
                except (TypeError, ValueError):
                    pass
            return tuple(concrete(x) for x in value)
        if isinstance(value, list):
            return [concrete(x) for x in value]
        return value

    args = concrete(args)
    kwargs = concrete(kwargs)
    rule = step.rule
    if rule == "broadcast":
        return np.zeros(np.broadcast_shapes(*[a.shape for a in args]))
    if rule == "broadcast_to":
        return np.broadcast_to(args[0], kwargs.get("target", args[1] if len(args) > 1 else ()))
    if rule == "matmul":
        return np.matmul(args[0], args[1])
    if rule in ("reduce", "reduce_shape"):
        name = "sum" if rule == "reduce" else args[0]
        arr_arg = args[0] if rule == "reduce" else args[1]
        axis = kwargs.get("axis", args[1] if rule == "reduce" and len(args) > 1 else args[2] if len(args) > 2 else None)
        keepdims = kwargs.get("keepdims", False)
        return getattr(np, name)(arr_arg, axis=axis, keepdims=keepdims)
    if rule == "transpose":
        return np.transpose(args[0], axes=kwargs.get("axes", args[1] if len(args) > 1 else None))
    if rule == "swapaxes":
        return np.swapaxes(
            args[0],
            kwargs.get("axis1", args[1] if len(args) > 1 else None),
            kwargs.get("axis2", args[2] if len(args) > 2 else None),
        )
    if rule == "moveaxis":
        return np.moveaxis(
            args[0],
            kwargs.get("source", args[1] if len(args) > 1 else None),
            kwargs.get("destination", args[2] if len(args) > 2 else None),
        )
    if rule == "squeeze":
        return np.squeeze(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else None))
    if rule == "expand_dims":
        return np.expand_dims(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else None))
    if rule == "reshape":
        return np.reshape(args[0], kwargs.get("newshape", args[1]) if len(args) > 1 else kwargs["newshape"])
    if rule == "index":
        return args[0][args[1]] if len(args) > 1 else args[0][kwargs["key"]]
    if rule == "concatenate":
        return np.concatenate(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else 0))
    if rule == "stack":
        return np.stack(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else 0))
    raise AssertionError(f"unsupported rule in executor: {rule}")


def _assignments(chain: Chain, expect: sr.Shape | None) -> Iterator[dict[str, int]]:
    """Yield small concrete size assignments for all symbolic names in `chain`."""
    names: set[str] = set()
    shapes = list(chain.inputs.values()) + ([expect] if expect is not None else [])
    for shape in shapes:
        for dim in shape:
            if not isinstance(dim, sr.Run):
                names.update(sr.dims.names(dim))
    ordered = sorted(names)
    for values in itertools.product(SIZES[:3], repeat=len(ordered)):
        yield dict(zip(ordered, values, strict=True))


def _hold_repair(chain: Chain, repair: GraphRepair, facts: sr.Facts | None = None) -> None:
    """Execute `repair.chain` on NumPy and assert every proven shape holds."""
    for sizes in _assignments(chain, repair.result):
        if facts is not None and not (facts.holds(sizes) and satisfiable(facts, sizes)):
            continue
        if repair.guard != sr.cases.TRUE and not repair.guard.holds(sizes):
            continue
        arrays: dict[str | int, np.ndarray[Any, Any]] = {
            name: np.zeros(sr.substitute_shape(shape, sizes)) for name, shape in chain.inputs.items()
        }
        for idx, step in enumerate(repair.chain.steps):
            result = _run_step(step, arrays, sizes)
            if idx in repair.shapes:
                claimed = sr.substitute_shape(repair.shapes[idx], sizes)
                assert np.shape(result) == claimed, f"step {idx} at {sizes}: {np.shape(result)} != {claimed}"
            arrays[idx] = np.asarray(result)
        assert np.shape(arrays[len(repair.chain.steps) - 1]) == sr.substitute_shape(repair.result, sizes)


def test_attention_upstream_keepdims_repair() -> None:
    chain = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "H", "T", "K"))
    assert found
    assert isinstance(found[0].edits[0], StepEdit)
    assert str(found[0]) == "node 0 (reduce): keepdims False -> True"
    assert found[0].shapes[0] == sr.shape("B", "H", "T", 1)
    _hold_repair(chain, found[0])


def test_non_sink_upstream_reshape_repair() -> None:
    chain = Chain(
        {"x": ("B", "T", "D"), "w": ("B", "D", "K")},
        [
            Step("reshape", Ref("x"), ("B", "D", "T")),
            Step("matmul", Ref(0), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "T", "K"))
    assert found
    assert isinstance(found[0].edits[0], StepEdit)
    assert found[0].edits[0].step == 0
    assert found[0].edits[0].after == Step("reshape", Ref("x"), sr.shape("B", "T", "D"))
    _hold_repair(chain, found[0])


def test_non_sink_upstream_broadcast_to_repair() -> None:
    chain = Chain(
        {"x": ("B", 1, "D"), "w": ("D", "K")},
        [
            Step("broadcast_to", Ref("x"), ("B", "K", "D")),
            Step("matmul", Ref(0), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "T", "K"))
    assert found
    assert isinstance(found[0].edits[0], StepEdit)
    assert found[0].edits[0].after == Step("broadcast_to", Ref("x"), sr.shape("B", "T", "D"))
    _hold_repair(chain, found[0])


def test_high_rank_transpose_solved_without_cutoff() -> None:
    in_shape = ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7")
    expect = ("a0", "a7", "a2", "a3", "a4", "a5", "a6", "a1")
    chain = Chain({"x": in_shape}, [Step("transpose", Ref("x"), (0, 1, 2, 3, 4, 5, 6, 7))])
    found = sr.repair_graph(chain, expect=expect)
    assert found
    assert found[0].edits[0] == StepEdit(
        0,
        chain.steps[0],
        Step("transpose", Ref("x"), (0, 7, 2, 3, 4, 5, 6, 1)),
    )
    _hold_repair(chain, found[0])


def test_high_rank_reduce_solved_by_dp() -> None:
    in_shape = ("a0", "a1", "a2", "a3", "a4", "a5")
    chain = Chain({"x": in_shape}, [Step("reduce", Ref("x"), axis=0, keepdims=False)])
    found = sr.repair_graph(chain, expect=("a0", "a2", "a4", "a5"))
    assert found
    assert any(
        isinstance(r.edits[0], StepEdit) and r.edits[0].after == Step("reduce", Ref("x"), axis=(1, 3), keepdims=False)
        for r in found
    )
    _hold_repair(chain, found[0])


def test_index_none_and_int_to_unit_slice() -> None:
    dropped_none = Chain({"x": ("B", "T", "D")}, [Step("index", Ref("x"), (slice(None), slice(None), slice(None)))])
    found_none = sr.repair_graph(dropped_none, expect=("B", 1, "T", "D"))
    assert found_none
    assert isinstance(found_none[0].edits[0], StepEdit)
    assert found_none[0].edits[0].after.args[1] == (slice(None), None, slice(None), slice(None))
    _hold_repair(dropped_none, found_none[0])

    # Integer index converted to unit slice to preserve axis rank for broadcast/expect.
    int_idx = Chain({"x": ("B", "T", "D")}, [Step("index", Ref("x"), (slice(None), 0, slice(None)))])
    found_slice = sr.repair_graph(int_idx, expect=("B", 1, "D"), facts=sr.Facts().at_least("T", 1))
    assert found_slice
    assert isinstance(found_slice[0].edits[0], StepEdit)
    assert any(
        isinstance(r.edits[0], StepEdit) and r.edits[0].after.args[1] == (slice(None), slice(0, 1), slice(None))
        for r in found_slice
    )
    _hold_repair(int_idx, found_slice[0], facts=sr.Facts().at_least("T", 1))


def test_diamond_fanout_meet_and_contradiction() -> None:
    # Consistent diamond: node 0 feeds both broadcast and matmul.
    chain = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "H", "T", "K"))
    assert found and str(found[0]) == "node 0 (reduce): keepdims False -> True"

    # Self-interfering diamond (already valid under k == n): node 0 feeds both sides of broadcast(0, transpose(0)).
    self_int = Chain(
        {"x": ("n", "k")},
        [
            Step("transpose", Ref("x"), (0, 1)),
            Step("transpose", Ref(0), (1, 0)),
            Step("broadcast", Ref(0), Ref(1)),
        ],
    )
    found_self = sr.repair_graph(self_int, expect=("n", "n"), facts=sr.Facts().equal("k", "n"))
    assert found_self

    # Broken self-interfering diamond: node 0 feeds both sides of broadcast(0, 0).
    broken_diamond = Chain(
        {"x": ("B", "H", "T", "D")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref(0)),
            Step("broadcast", Ref(1), Ref("x")),
        ],
    )
    found_broken = sr.repair_graph(broken_diamond, expect=("B", "H", "T", "D"))
    assert found_broken and str(found_broken[0]) == "node 0 (reduce): keepdims False -> True"
    _hold_repair(broken_diamond, found_broken[0])


def test_edge_adapter_insertion_and_allow_insert_flag() -> None:
    chain = Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))])
    assert sr.repair_graph(chain, expect=("B", "T", "K"), allow_insert=False) == ()
    found = sr.repair_graph(chain, expect=("B", "T", "K"), allow_insert=True)
    assert found
    assert isinstance(found[0].edits[0], EdgeEdit)
    assert str(found[0]) == "edge w -> node 0[1]: swapaxes(0, 1)"
    _hold_repair(chain, found[0])


def test_multi_edit_two_bugs_fixed() -> None:
    # Bug 1: node 0 drops keepdims=False. Bug 2: weight w is (B, H, K, D) instead of (B, H, D, K).
    chain = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "K", "D")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    assert sr.repair_graph(chain, expect=("B", "H", "T", "K"), max_edits=1) == ()
    found = sr.repair_graph(chain, expect=("B", "H", "T", "K"), max_edits=2)
    assert found
    assert len(found[0].edits) == 2
    assert found[0].result == sr.shape("B", "H", "T", "K")
    _hold_repair(chain, found[0])


def test_guarded_repair_returns_condition() -> None:
    chain = Chain({"x": ("n", "d"), "w": ("e", "k")}, [Step("matmul", Ref("x"), Ref("w"))])
    assert sr.repair_graph(chain, expect=("n", "k"), allow_insert=False, allow_guarded=False) == ()
    found = sr.repair_graph(chain, expect=("n", "k"), allow_insert=False, allow_guarded=True)
    # The chain runs as written wherever `d == e`.
    assert (str(found[0]), str(found[0].guard)) == ("no edit", "d == e")
    assert found[0].chain == chain
    assert found[0].shapes[0] == found[0].result == sr.shape("n", "k")


def test_valid_graph_returns_empty_edit_and_dialects_work() -> None:
    valid = Chain({"x": ("n", "k")}, [Step("transpose", Ref("x"), (1, 0))])
    found = sr.repair_graph(valid, expect=("k", "n"))
    assert found[0].edits == ()
    assert str(found[0]) == "no edit"
    assert found[0].chain is valid

    broken = Chain(
        {"x": ("B", "T", "D"), "w": ("B", "D", "K")},
        [Step("reshape", Ref("x"), ("B", "D", "T")), Step("matmul", Ref(0), Ref("w"))],
    )
    for name in ("torch", "jax", "mlx", "array-api-strict"):
        res = sr.library(name).repair_graph(broken, expect=("B", "T", "K"))
        assert res and res[0].result == sr.shape("B", "T", "K"), name


def test_validation_errors() -> None:
    chain = Chain({"x": (2, 3)}, [Step("transpose", Ref("x"))])
    with pytest.raises(ValueError):
        sr.repair_graph(chain, max_edits=0)
    with pytest.raises(ValueError):
        sr.repair_graph(chain, max_candidates=0)
    with pytest.raises(TypeError):
        sr.repair_graph("not a chain")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.repair_graph(chain, facts="bad")  # type: ignore[arg-type]


_NAMES = ("A", "B", "C")
"""The names every chain drawn below is written over."""


def _concrete(value: Any, sizes: dict[str, int]) -> Any:
    """A step's argument with a size for every name: shapes, targets and the parts of slices."""
    if isinstance(value, (str, sr.PolyForm)):
        return sr.substitute(value, sizes)
    if isinstance(value, slice):
        return slice(*(_concrete(part, sizes) for part in (value.start, value.stop, value.step)))
    if isinstance(value, (tuple, list)):
        return type(value)(_concrete(item, sizes) for item in value)
    return value


def _every_size(facts: sr.Facts | None) -> list[dict[str, int]]:
    """Each size from 0 to 3 for the names the drawn chains use, where the facts hold."""
    every = (dict(zip(_NAMES, sizes, strict=True)) for sizes in itertools.product(SIZES, repeat=len(_NAMES)))
    return [sizes for sizes in every if facts is None or facts.holds(sizes)]


def _check_shapes(repair: GraphRepair, assignments: list[dict[str, int]]) -> None:
    """Run `repair.chain` with integer sizes wherever its guard holds, and compare every shape."""
    steps = repair.chain.steps
    assert set(repair.shapes) == {*repair.chain.inputs, *range(len(steps))}, "a shape for every input and step"
    assert repair.shapes[len(steps) - 1] == repair.result
    for sizes in assignments:
        if not repair.guard.holds(sizes):
            continue
        values: dict[str | int, Any] = {
            name: sr.substitute_shape(shape, sizes) for name, shape in repair.chain.inputs.items()
        }
        for index, step in enumerate(steps):
            named = step.args[:1] if step.rule == "reduce_shape" else ()
            args = [*named, *(_concrete(_resolve(arg, values), sizes) for arg in step.args[len(named):])]
            kwargs = {key: _concrete(_resolve(arg, values), sizes) for key, arg in step.kwargs.items()}
            outcome = _SHAPE_RULES[step.rule](*args, **kwargs)
            assert isinstance(outcome, sr.Known), f"{repair}, step {index} at {sizes}: {outcome}, guard {repair.guard}"
            values[index] = outcome.value
        for key, shape in repair.shapes.items():
            assert values[key] == sr.substitute_shape(shape, sizes), f"{repair}, {key!r} at {sizes}: {repair.guard}"


def _edited(chain: Chain, edit: Edit) -> Chain:
    """The chain with one edit made."""
    if isinstance(edit, StepEdit):
        return _with_step(chain, edit.step, edit.after)
    return _splice_adapter(chain, edit.consumer, edit.arg_index, edit.source_ref, edit.adapter)


def _check_guarded(
    chain: Chain, expect: Any = None, facts: sr.Facts | None = None, max_edits: int = 1
) -> tuple[GraphRepair, ...]:
    """Check the repairs `allow_guarded=True` gives at concrete sizes, and against the call without it."""
    plain = sr.repair_graph(chain, expect=expect, facts=facts, max_edits=max_edits, max_candidates=1000)
    found = sr.repair_graph(
        chain, expect=expect, facts=facts, max_edits=max_edits, max_candidates=1000, allow_guarded=True
    )
    # The proven repairs, first and in the same order, then the others proven from the cases, then the conditional ones.
    assert found[: len(plain)] == plain
    guarded = [repair.guard != TRUE for repair in found]
    assert guarded == sorted(guarded)
    assert not any(guarded[: len(plain)])

    allowed = _every_size(facts)
    for repair in found:
        _check_shapes(repair, allowed)
        assert not any(str(edit).endswith(": edit") for edit in repair.edits)
        for index, before in _written_before(repair.edits):
            # The step an edit replaced, moved to where the edits after it left it, over the same operands.
            after = repair.chain.steps[index]
            assert before.rule == after.rule
            assert before.rule == "matmul" or _operand_refs(before) == _operand_refs(after)
        # The chain the last edit was made on is among those with one edit undone.
        if repair.edits:
            before_last = functools.reduce(_edited, repair.edits[:-1], chain)
            assert _chain_key(before_last) in map(_chain_key, _with_one_edit_less(repair.edits, repair.chain))

    # The chain as written is offered wherever `requires` says it runs, unless there are too many shapes to keep.
    as_written = [repair.guard for repair in found if not repair.edits]
    if len(as_written) < _MAX_TRAILS:
        try:
            runs = sr.requires(chain, expect=expect, facts=facts).guard
        except (TypeError, ValueError):
            return found
        for sizes in allowed:
            assert runs.holds(sizes) == any(guard.holds(sizes) for guard in as_written), (sizes, runs, as_written)
    return found


_AXIS = st.integers(-3, 2)
_DIM = st.sampled_from([*_NAMES, *_NAMES, 1, 2, "2*A", "A+1"])
_SHAPE = st.lists(_DIM, min_size=1, max_size=3).map(tuple)
_INDEX_ITEM = st.sampled_from([0, -1, 1, None, Ellipsis, slice(None), slice(0, 1), slice(1, None)])
_FACTS = st.sampled_from([
    None, None, sr.Facts().at_least("A", 1).at_least("B", 1), sr.Facts().equal("A", "B"), sr.Facts().at_least("C", 2),
    sr.Facts().at_most("B", 1),
])


@st.composite
def _broken_chain(draw: st.DrawFn) -> Chain:
    """A chain of one to three calls whose arguments are drawn without a look at the shapes, some malformed."""
    inputs = {name: draw(_SHAPE) for name in ("x", "y")[: draw(st.integers(1, 2))]}
    steps: list[Step] = []
    for index in range(draw(st.integers(1, 3))):
        refs = st.sampled_from([Ref(name) for name in inputs] + [Ref(i) for i in range(index)] * 2)
        one, two = draw(refs), draw(refs)
        rule = draw(st.sampled_from([
            "broadcast", "matmul", "reduce", "reduce_shape", "transpose", "swapaxes", "moveaxis", "squeeze",
            "expand_dims", "reshape", "broadcast_to", "index", "concatenate", "stack",
        ]))
        if rule in ("broadcast", "matmul"):
            step = Step(rule, one, two)
        elif rule == "reduce":
            step = Step(rule, one, axis=draw(st.none() | _AXIS), keepdims=draw(st.booleans()))
        elif rule == "reduce_shape":
            step = Step(rule, draw(st.sampled_from(["max", "sum"])), one, draw(_AXIS))
        elif rule == "transpose":
            step = Step(rule, one, draw(st.none() | st.sampled_from([(1, 0), (0, 2, 1), (-1, 0, 1), (0, 0), "b@d"])))
        elif rule in ("swapaxes", "moveaxis"):
            step = Step(rule, one, draw(_AXIS), draw(_AXIS))
        elif rule == "squeeze":
            step = Step(rule, one, axis=draw(st.none() | _AXIS))
        elif rule == "expand_dims":
            step = Step(rule, one, draw(_AXIS))
        elif rule in ("reshape", "broadcast_to"):
            step = Step(rule, one, draw(_SHAPE | st.sampled_from([None, (-1,), ("A", -1)])))
        elif rule == "index":
            step = Step(rule, one, draw(_INDEX_ITEM | st.lists(_INDEX_ITEM, min_size=1, max_size=3).map(tuple)))
        else:
            step = Step(rule, [one, two], axis=draw(_AXIS))
        if draw(st.integers(0, 9)) == 0:
            # Malformed: an argument of a form no rule takes, or none at all.
            kept = step.args[:2] if rule == "reduce_shape" else step.args[:1]
            step = Step(rule, *kept, *draw(st.sampled_from([(), (None,), ("b@d",), (1.5,), ((0, "b@d"),), (None, 0)])))
        steps.append(step)
    return Chain(inputs, steps)


def _told(found: tuple[GraphRepair, ...]) -> list[tuple[str, str, str]]:
    """Each repair as its edits, result and guard."""
    return [(str(repair), sr.fmt_shape(repair.result), str(repair.guard)) for repair in found]


def test_guarded_repair_for_each_path_with_its_own_shape() -> None:
    chain = Chain({"x": ("A", "B")}, [Step("index", Ref("x"), (Ellipsis, 0))])
    edit = "node 0 (index): key (Ellipsis, 0) -> (Ellipsis, slice(0, 1, None))"
    found = _told(_check_guarded(chain))
    assert (edit, "(A, 0)", "B == 0") in found
    assert (edit, "(A, 1)", "B >= 1") in found
    # The facts leave one path of the two, which is then no condition at all.
    proven = _told(_check_guarded(chain, facts=sr.Facts().at_most("B", 0)))
    assert (edit, "(A, 0)", "True") in proven
    assert not any(guard == "B >= 1" for _, _, guard in proven)

    joined = Chain({"x": ("A", "C"), "y": ("B",)}, [Step("transpose", Ref("x")), Step("broadcast", Ref(0), Ref("y"))])
    swapped = "node 0 (transpose): axes None -> (0, 1)"
    told = _told(_check_guarded(joined))
    assert told[:2] == [("no edit", "(C, A)", "A != 1 and (B == 1 or B == A)"), ("no edit", "(C, B)", "A == 1")]
    assert (swapped, "(A, C)", "C != 1 and (B == 1 or B == C)") in told
    assert (swapped, "(A, B)", "C == 1") in told


@pytest.mark.parametrize("max_edits", [1, 2])
def test_conditional_repairs_come_after_every_proven_one(max_edits: int) -> None:
    chain = Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))])
    expect = ("B", "T", "K")
    plain = sr.repair_graph(chain, expect=expect, max_edits=max_edits)
    found = sr.repair_graph(chain, expect=expect, max_edits=max_edits, allow_guarded=True)
    assert plain and found[: len(plain)] == plain
    assert _told(found)[len(plain)] == ("no edit", "(B, T, D)", "D == K")
    assert all(repair.guard != TRUE for repair in found[len(plain):])
    first = sr.repair_graph(chain, expect=expect, max_edits=max_edits, allow_guarded=True, max_candidates=1)
    assert first == plain[:1]


def test_multi_edit_search_goes_on_past_a_conditional_repair() -> None:
    # Either edit alone leaves a condition on the sizes. The two together are proven.
    chain = Chain(
        {"x": ("B", "T", "D"), "w": ("K", "D")},
        [Step("reduce", Ref("x"), axis=-1), Step("broadcast", Ref(0), Ref("x")), Step("matmul", Ref(1), Ref("w"))],
    )
    expect = ("B", "T", "K")
    plain = sr.repair_graph(chain, expect=expect, max_edits=2, max_candidates=500)
    found = sr.repair_graph(chain, expect=expect, max_edits=2, allow_guarded=True, max_candidates=500)
    assert plain and {len(repair.edits) for repair in plain} == {2}
    assert found[: len(plain)] == plain
    assert {len(repair.edits) for repair in found[len(plain):]} >= {0, 1}


def test_guarded_shapes_hold_every_step() -> None:
    chain = Chain(
        {"x": ("A", "B"), "y": ("C",)},
        [Step("broadcast", Ref("x"), Ref("y")), Step("expand_dims", Ref(0), 0), Step("transpose", Ref(1))],
    )
    found = _check_guarded(chain)
    assert _told(found)[:2] == [
        ("no edit", "(B, A, 1)", "B != 1 and (C == 1 or C == B)"), ("no edit", "(C, A, 1)", "B == 1")
    ]
    assert [sr.fmt_shape(found[1].shapes[index]) for index in range(3)] == ["(A, C)", "(1, A, C)", "(C, A, 1)"]


@pytest.mark.parametrize(("step", "same", "other"), [
    (Step("transpose", Ref("x")), "(2, 1, 0)", "(0, 1, 2)"),
    (Step("swapaxes", Ref("x"), -1, 0), "axis1 -1 -> 0, axis2 0 -> 2", "axis1 -1 -> 0, axis2 0 -> 1"),
    (Step("moveaxis", Ref("x"), (0,), (-1,)), "source (0,) -> 0, destination (-1,) -> 2", "destination (-1,) -> 1"),
    (Step("reduce", Ref("x"), 0), "keepdims None -> False", "axis 0 -> 1"),
    (Step("expand_dims", Ref("x"), -1), "axis -1 -> 3", "axis -1 -> 2"),
    (Step("reshape", Ref("x"), ("A", "B", "C")), "newshape (A, B, C) -> ('A', 'B', -1)", "newshape (A, B, C) -> (-1,)"),
])
def test_an_edit_that_changes_nothing_is_never_listed(step: Step, same: str, other: str) -> None:
    # The broadcast then runs under a guard, whatever the first step gives.
    chain = Chain({"x": ("A", "B", "C"), "y": ("A+1", "A+1")}, [step, Step("broadcast", Ref(0), Ref("y"))])
    found = [str(repair) for repair in _check_guarded(chain)]
    assert "no edit" in found
    assert not any(same in edit and "node 0" in edit and "->" in edit for edit in found), found
    assert any(other in edit for edit in found), found


@pytest.mark.parametrize(("library", "step", "inputs", "expect", "edit"), [
    ("numpy", Step("reduce", Ref("x"), axis=[0]), ("A", "B"), ("B",), "axis [0] -> 0"),
    ("numpy", Step("reduce", Ref("x"), axis=[0, 1]), ("A", "B"), (), "axis [0, 1] -> None"),
    ("numpy", Step("arg_reduce", Ref("x"), axis=(0,)), ("A+1", "B+1"), ("B+1",), "axis (0,) -> 0"),
    ("numpy", Step("squeeze", Ref("x"), [0]), (1, "A"), ("A",), "axis [0] -> 0"),
    ("numpy", Step("vecdot", Ref("x"), Ref("x"), axis=(1,)), ("A", "B"), ("A",), "axis (1,) -> 1"),
    ("numpy", Step("concatenate", [Ref("x"), Ref("x")], axis=(0,)), ("A", "B"), ("2*A", "B"), "axis (0,) -> 0"),
    ("numpy", Step("stack", [Ref("x"), Ref("x")], axis=(0,)), ("A", "B"), (2, "A", "B"), "axis (0,) -> 0"),
    ("torch", Step("expand_dims", Ref("x"), (0,)), ("A", "B"), (1, "A", "B"), "axis (0,) -> 0"),
    ("torch", Step("reshape", Ref("x"), 6), (3, 2), (6,), "newshape 6 -> (6,)"),
    ("jax", Step("reduce_shape", "sum", Ref("x"), [0]), ("A", "B"), ("B",), "axis [0] -> 0"),
    ("mlx", Step("moveaxis", Ref("x"), (0,), (1,)), ("A", "B"), ("B", "A"), "source (0,) -> 0, destination (1,) -> 1"),
])
def test_a_spelling_the_library_refuses_is_repaired(
    library: str, step: Step, inputs: Any, expect: Any, edit: str
) -> None:
    chain = Chain({"x": inputs}, [step])
    for guarded in (False, True):
        found = sr.library(library).repair_graph(chain, expect=expect, allow_guarded=guarded)
        assert f"node 0 ({step.rule}): {edit}" in [str(repair) for repair in found]
        assert "no edit" not in [str(repair) for repair in found]


@pytest.mark.parametrize("step", [Step("reduce", Ref("x"), axis=[0]), Step("arg_reduce", Ref("x"), axis=(0,))])
def test_a_refused_spelling_is_repaired_under_a_guard_too(step: Step) -> None:
    chain = Chain({"x": ("A+1", "B+1"), "y": ("C",)}, [step, Step("broadcast", Ref(0), Ref("y"))])
    found = [repair for repair in _check_guarded(chain) if str(repair).endswith("-> 0") and len(repair.shapes[0]) == 1]
    assert [sr.fmt_shape(repair.shapes[0]) for repair in found] == ["(B+1,)", "(1,)"]
    assert all(repair.guard != TRUE for repair in found)


def _layers(count: int) -> Chain:
    """A stack of `count` layers, each a product with a matrix and a broadcast with a bias."""
    inputs: dict[str, Any] = {"x": ("n", "h0")}
    steps: list[Step] = []
    last = Ref("x")
    for i in range(count):
        inputs |= {f"w{i}": (f"h{i}", f"h{i + 1}"), f"b{i}": (f"g{i}",)}
        steps += [Step("matmul", last, Ref(f"w{i}")), Step("broadcast", Ref(2 * i), Ref(f"b{i}"))]
        last = Ref(2 * i + 1)
    return Chain(inputs, steps)


@pytest.mark.parametrize("count", [1, 2, 6, 8])
def test_paths_do_not_grow_with_the_steps_that_split(count: int) -> None:
    # Each broadcast gives `(n, h)` or, where `h` is 1, `(n, g)`. The next product runs only where `g` is then 1 too, so
    # `(n, h)` is right on both sides and only the last broadcast gives two shapes.
    chain = _layers(count)
    paths = _step_paths(None, chain)
    assert len(paths) == len(sr.requires(chain).paths) == 2
    assert [sr.fmt_shape(shape) for shape in paths[0].shapes] == [f"(n, h{i // 2 + 1})" for i in range(2 * count)]
    found = sr.repair_graph(chain, allow_guarded=True)
    assert [str(repair) for repair in found].count("no edit") == 2
    assert count == 1 or len({str(repair) for repair in found}) >= 3
    ones = {name: 1 for shape in chain.inputs.values() for name in names(shape)}
    for sizes in (ones, {**ones, "h1": 3}, {**ones, "h1": 3, "g0": 3}, {**ones, f"g{count - 1}": 4}, {**ones, "n": 0}):
        assert [repair.guard.holds(sizes) for repair in found[:2]].count(True) == 1
        for repair in found[:2]:
            _check_shapes(repair, [sizes])


def test_a_path_is_given_again_only_where_no_one_shape_fits() -> None:
    # The sum drops the axis the broadcast gives two sizes to, so nothing after it says which.
    steps = [Step("broadcast", Ref("x"), Ref("y")), Step("reduce", Ref(0), axis=-1)]
    chain = Chain({"x": ("A", "B"), "y": ("A", "C")}, steps)
    assert len(sr.requires(chain).paths) == 1
    found = [repair for repair in _check_guarded(chain) if not repair.edits]
    assert [sr.fmt_shape(repair.shapes[0]) for repair in found] == ["(A, B)", "(A, C)"]


def test_one_candidate_does_not_fill_the_repairs() -> None:
    chain = Chain({"x": tuple("abcde"), "y": tuple("ABCDE")}, [Step("broadcast", Ref("x"), Ref("y"))])
    assert len(sr.requires(chain).paths) == 32
    found = [str(repair) for repair in sr.repair_graph(chain, allow_guarded=True)]
    assert found[:5].count("no edit") == 4 and len(set(found)) > 10
    everything = [str(repair) for repair in sr.repair_graph(chain, allow_guarded=True, max_candidates=5000)]
    assert everything[: len(found)] == found and everything.count("no edit") == 32


def test_two_edits_are_kept_where_neither_alone_runs() -> None:
    chain = Chain({"x": (3, "C")}, [Step("reduce", Ref("x"), axis=None), Step("reshape", Ref(0), (2, "B"))])
    found = _told(_check_guarded(chain, max_edits=2))
    one, two = "node 0 (reduce): axis None -> 0", "node 1 (reshape): newshape (2, B) -> (2, -1)"
    assert (one, "(2, B)", "C == 2*B") in found
    assert (f"{one}; {two}", "(2, C//2)", "C % 2 == 0") in found

    # Either order of the two, and none of them where one edit runs at each of the sizes.
    swapped = Chain({"x": ("B", "A", "C"), "w": (2, "C")}, [Step("matmul", Ref("x"), Ref("w"))])
    repairs = _check_guarded(swapped, ("B", "A", 2), max_edits=2)
    singles = [repair.guard for repair in repairs if len(repair.edits) == 1]
    assert TRUE in singles
    for repair in repairs:
        if len(repair.edits) == 2 and repair.guard != TRUE:
            less = {_chain_key(chain) for chain in _with_one_edit_less(repair.edits, repair.chain)}
            assert not less & {_chain_key(other.chain) for other in repairs if other.guard in (TRUE, repair.guard)}


def test_an_edit_that_changes_nothing_alone_is_kept_with_another() -> None:
    # The sum of everything has no axes, so a new axis at 0 or -1 is one call. The sum over axis 2 leaves two axes.
    steps = [Step("reduce", Ref("x"), None), Step("squeeze", Ref(0)), Step("expand_dims", Ref(0), 0)]
    expect = ("A+1", 2, "A+1")
    found = [str(repair) for repair in _check_guarded(Chain({"x": expect}, steps), expect, max_edits=2)]
    both = {"node 2 (expand_dims): axis 0 -> -1", "node 0 (reduce): axis None -> 2"}
    assert both in [set(text.split("; ")) for text in found]


def test_same_call_compares_calls_not_their_spelling() -> None:
    values: dict[str | int, sr.Shape] = {"x": sr.shape("A", "B", 1), "m": sr.shape("A", 3)}
    x, m = Ref("x"), Ref("m")

    def same(one: Step, two: Step, facts: sr.Facts | None = None) -> bool:
        try:
            outcome = _ask_step(two, values, facts, None)
        except (TypeError, ValueError):
            outcome = sr.Unknown("raises")
        gives = outcome.value if isinstance(outcome, sr.Known) else ()
        return _same_call(one, two, values, facts, None, gives, _Standing.CASES)

    assert same(Step("transpose", x), Step("swapaxes", x, 0, 2)) is False, "another rule is another call"
    assert same(Step("transpose", x), Step("transpose", x, axes=(-1, 1, 0)))
    assert same(Step("concatenate", [m, m], axis=-1), Step("concatenate", (m, m), 1)) is False, "operands as written"
    assert same(Step("concatenate", [m, m], axis=-1), Step("concatenate", [m, m], 1))
    assert same(Step("concatenate", [m, m]), Step("concatenate", [m, m], axis=-2))
    assert same(Step("stack", [m, m], -1), Step("stack", [m, m], 2))
    assert same(Step("vecdot", m, m), Step("vecdot", m, m, 1))
    assert same(Step("tensordot", m, m), Step("tensordot", m, m, ([1, 0], [1, 0])))
    assert not same(Step("tensordot", m, m), Step("tensordot", m, m, ([1, 0], [0, 1])))
    assert same(Step("reduce", x), Step("reduce", x, (2, 0, 1), False))
    assert not same(Step("reduce", x), Step("reduce", x, (0, 1)))
    assert not same(Step("reduce", x, 0), Step("reduce", x, 0, True))
    assert same(Step("index", m, (0,)), Step("index", m, (0, Ellipsis)))
    assert same(Step("index", m, (None, 0)), Step("index", m, (0, None, slice(None))))
    assert same(Step("index", m, (slice(None), 2)), Step("index", m, (slice(0, "A"), -1)))
    assert not same(Step("index", m, (slice(None), 0)), Step("index", m, (slice(None), slice(0, 1))))
    assert not same(Step("index", m, -1), Step("index", m, 0))
    masks = np.array([0, 1]), np.array([0, 2])
    assert same(Step("index", m, (masks[0],)), Step("index", m, (masks[0],)))
    assert not same(Step("index", m, (masks[0],)), Step("index", m, (masks[1],)))
    assert not same(Step("squeeze", x), Step("squeeze", x, 2)), "A may be 1"
    assert same(Step("squeeze", x), Step("squeeze", x, 2), sr.Facts().at_least("A", 2).at_least("B", 2))
    assert same(Step("reshape", m, (3, "A")), Step("reshape", m, (-1, "A")), sr.Facts().at_least("A", 1))
    assert not same(Step("reduce", x, [0]), Step("reduce", x, 0)), "NumPy takes no list of axes"
    assert not same(Step("reshape", m, None), Step("reshape", m, ("A", 3)))
    assert not same(Step("transpose", x, "b@d"), Step("transpose", x))


@pytest.mark.parametrize("step", [
    Step("reshape", Ref("x"), None), Step("reshape", Ref("x")), Step("transpose", Ref("x"), "b@d"),
    Step("reduce", Ref("x"), axis=1.5), Step("swapaxes", Ref("x"), 0), Step("index", Ref("x"), "b@d"),
])
@pytest.mark.parametrize("max_edits", [1, 2])
def test_malformed_step_never_raises(step: Step, max_edits: int) -> None:
    for chain in (Chain({"x": ("A", "B")}, [step]), Chain({"x": ("A", "B")}, [step, Step("transpose", Ref(0))])):
        for expect in (("B", "A"), None):
            plain = sr.repair_graph(chain, expect=expect, max_edits=max_edits)
            found = sr.repair_graph(chain, expect=expect, max_edits=max_edits, allow_guarded=True)
            assert found[: len(plain)] == plain
    chain = Chain({"x": ("A", "B")}, [Step("reshape", Ref("x"), None)])
    assert str(sr.repair_graph(chain, expect=("B", "A"), allow_guarded=True)[0]).endswith("newshape None -> (B, A)")


def test_guarded_repairs_through_other_libraries() -> None:
    chain = Chain({"x": ("n", "d"), "w": ("e", "k")}, [Step("matmul", Ref("x"), Ref("w")), Step("ravel", Ref(0))])
    for name in ("torch", "jax", "mlx", "array-api-strict"):
        found = sr.library(name).repair_graph(chain, allow_guarded=True, allow_insert=False)
        assert (str(found[0]), str(found[0].guard)) == ("no edit", "d == e"), name
        assert found[0].shapes[0] == sr.shape("n", "k") and found[0].result == sr.shape("k*n"), name


EXAMPLES = settings(max_examples=max(20, int(os.environ.get("SHAPERULES_EXAMPLES", "100"))), deadline=None)


@EXAMPLES
@example(Chain({"x": ("A", "B")}, [Step("index", Ref("x"), (Ellipsis, 0))]), None, None, 1)
@example(
    Chain({"x": ("A", "C"), "y": ("B",)}, [Step("transpose", Ref("x")), Step("broadcast", Ref(0), Ref("y"))]),
    None, None, 1,
)
@example(Chain({"x": ("B", "A", "C"), "w": (2, "C")}, [Step("matmul", Ref("x"), Ref("w"))]), ("B", "A", 2), None, 2)
@example(
    Chain({"x": ("A", "B"), "b": ("C",), "w": ("B", "A")}, [
        Step("broadcast", Ref("x"), Ref("b")), Step("matmul", Ref(0), Ref("w")), Step("broadcast", Ref(1), Ref("b")),
    ]),
    None, None, 1,
)
@example(
    Chain({"x": ("A", "B"), "y": ("A", "C")}, [Step("broadcast", Ref("x"), Ref("y")), Step("reduce", Ref(0), axis=-1)]),
    None, None, 1,
)
@example(
    Chain({"x": (3, "C")}, [Step("reduce", Ref("x"), axis=None), Step("reshape", Ref(0), (2, "B"))]),
    None, None, 2,
)
@example(Chain({"x": ("A", "B")}, [Step("reduce", Ref("x"), axis=[0])]), ("B",), None, 1)
@example(Chain({"x": ("A", "B")}, [Step("reshape", Ref("x"), None)]), ("B", "A"), None, 1)
@example(Chain({"x": ("A", "B")}, [Step("transpose", Ref("x"), "b@d")]), ("A",), None, 1)
@example(Chain({"x": ()}, [Step("transpose", Ref("x"), (0, 0))]), ("B",), None, 1)
@given(_broken_chain(), st.none() | _SHAPE, _FACTS, st.sampled_from([1, 1, 1, 2]))
def test_property_guarded_repairs_hold_at_concrete_sizes(
    chain: Chain, expect: Any, facts: sr.Facts | None, max_edits: int
) -> None:
    _check_guarded(chain, expect, facts, max_edits)

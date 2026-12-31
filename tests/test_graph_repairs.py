"""Tests for `shaperules.graph`: bidirectional whole-DAG repair and NumPy soundness."""
from __future__ import annotations

import contextlib
import copy
import functools
import itertools
import os
import pickle
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pytest
from hypothesis import event, example, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import graph
from shaperules.cases import FALSE, TRUE, Condition, all_of, any_of, compare
from shaperules.chains import (
    _MAX_TRAILS,
    _SHAPE_RULES,
    Chain,
    Ref,
    Step,
    _bind_step,
    _joined,
    _Known,
    _replace_fields,
    _resolve,
    _rule_signature,
    _step_lookup,
    _step_paths,
    _Trail,
    _ways,
)
from shaperules.dims import names
from shaperules.graph import (
    EdgeEdit,
    GraphRepair,
    StepEdit,
    _cases_of,
    _changed_fields,
    _forward_pass,
    _implies,
    _matches,
    _normal_call,
    _operand_refs,
    _places,
    _spread,
    _with_edits,
)
from shaperules.outcome import Unknown

from .oracle import SIZES, satisfiable
from .test_smt import contexts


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
        # A ufunc of the operands, so that the result is laid out like them.
        return functools.reduce(np.add, args, 0.0)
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
    if rule == "ravel":
        return np.ravel(args[0])
    if rule == "diff":
        return np.diff(*args, **kwargs)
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


def _every_size(facts: sr.Facts | None, chain: Chain) -> list[dict[str, int]]:
    """Each size from 0 to 3 for the names of `chain` and those the drawn ones use, where the facts hold."""
    used = sorted({*_NAMES, *(name for shape in chain.inputs.values() for name in names(shape))})
    few = SIZES if len(used) <= 4 else (0, 1, 3) if len(used) <= 5 else (1, 3)
    every = (dict(zip(used, sizes, strict=True)) for sizes in itertools.product(few, repeat=len(used)))
    return [sizes for sizes in every if facts is None or facts.holds(sizes)]


def _check_shapes(repair: GraphRepair, assignments: list[dict[str, int]], dialect: Any = None) -> None:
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
            outcome = _step_lookup(dialect)(step.rule)(*args, **kwargs)
            assert isinstance(outcome, sr.Known), f"{repair}, step {index} at {sizes}: {outcome}, guard {repair.guard}"
            values[index] = outcome.value
        for key, shape in repair.shapes.items():
            assert values[key] == sr.substitute_shape(shape, sizes), f"{repair}, {key!r} at {sizes}: {repair.guard}"


def _runs(chain: Chain, expect: Any, facts: sr.Facts | None, dialect: Any = None) -> bool:
    """Whether the rules prove every step of `chain`, and the shape asked for."""
    shapes, fail = _forward_pass(chain, facts, dialect)
    return fail == len(chain.steps) and (expect is None or _matches(shapes[-1], sr.dims.as_shape(expect), facts))


def _parts(edits: Sequence[Any]) -> Iterator[tuple[Any, ...]]:
    """Every part of `edits` but the whole: fewer edits, or an edit of fewer of the arguments that one changes."""
    singles: list[tuple[int, Any]] = []
    for at, edit in enumerate(edits):
        changed = _changed_fields(edit.before, edit.after) if isinstance(edit, StepEdit) else []
        singles += [(at, (name, new)) for name, _, new in changed] or [(at, None)]
    for count in range(len(singles)):
        for some in itertools.combinations(singles, count):
            kept: list[Any] = []
            for at, group in itertools.groupby(some, key=lambda single: single[0]):
                updates = [update for _, update in group]
                edit = edits[at]
                whole = updates == [None]
                kept.append(edit if whole else StepEdit(edit.step, edit.before, _replace_fields(edit.before, *updates)))
            yield tuple(kept)


def _check_edits(
    chain: Chain, found: tuple[GraphRepair, ...], expect: Any, facts: sr.Facts | None = None, dialect: Any = None
) -> None:
    """The edits name steps of `chain`, make the repaired chain of it, and none of them can be left out."""
    listed = {repr(repair.edits) for repair in found if repair.guard == TRUE}
    for repair in found:
        assert repr(_with_edits(chain, repair.edits)) == repr(repair.chain)
        places = [edit.step for edit in repair.edits if isinstance(edit, StepEdit)]
        assert len(places) == len(set(places)), "a step is edited once"
        edges = [(edit.consumer, edit.arg_index) for edit in repair.edits if isinstance(edit, EdgeEdit)]
        assert len(edges) == len(set(edges)), "an edge is adapted once"
        for edit in repair.edits:
            if isinstance(edit, StepEdit):
                assert edit.before is chain.steps[edit.step]
                before, now = (sorted(repr(ref) for _, ref in _operand_refs(s)) for s in (edit.before, edit.after))
                assert before == now, "an edited step reads what it read before"
            else:
                after = {e.step: e.after for e in repair.edits if isinstance(e, StepEdit)}
                step = after.get(edit.consumer, chain.steps[edit.consumer])
                assert (edit.arg_index, edit.source_ref) in _operand_refs(step)
        for fewer in _parts(repair.edits):
            assert repr(fewer) not in listed, f"{repair} holds a smaller repair"
            if any(
                isinstance(e, EdgeEdit) and (e.arg_index, e.source_ref) not in _operand_refs(
                    next((s.after for s in fewer if isinstance(s, StepEdit) and s.step == e.consumer),
                         chain.steps[e.consumer])
                ) for e in fewer
            ):
                continue
            assert not _runs(_with_edits(chain, fewer), expect, facts, dialect), f"{repair} needs only {fewer}"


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

    allowed = _every_size(facts, chain)
    for repair in found:
        _check_shapes(repair, allowed)
        assert not any(str(edit).endswith(": edit") for edit in repair.edits)
    _check_edits(chain, found, expect, facts)

    # The chain as written is offered wherever `requires` says it runs, unless there are too many shapes to keep.
    as_written = [repair.guard for repair in found if not repair.edits]
    if len(as_written) < _MAX_TRAILS:
        if expect is not None and sr.dims.run_at(sr.dims.as_shape(expect)) is not None:
            # `requires` has no unnamed run of axes: give it the rank there is.
            ends = {repair.result for repair in found if not repair.edits}
            assert len(ends) == 1
            expect = _spread(sr.dims.as_shape(expect), next(iter(ends)))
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
    edit = "node 0 (index): key (..., 0) -> (..., 0:1)"
    found = _told(_check_guarded(chain))
    assert (edit, "(A, 0)", "B == 0") in found
    assert (edit, "(A, 1)", "B >= 1") in found
    # The facts leave one path of the two, which is then no condition at all.
    proven = _told(_check_guarded(chain, facts=sr.Facts().at_most("B", 0)))
    assert (edit, "(A, 0)", "True") in proven
    assert not any(guard == "B >= 1" for _, _, guard in proven)

    joined = Chain({"x": ("A", "C"), "y": ("B",)}, [Step("transpose", Ref("x")), Step("broadcast", Ref(0), Ref("y"))])
    swapped = "node 0 (transpose): axes None -> (0, 1) (no-op; remove step)"
    told = _told(_check_guarded(joined))
    assert told[:2] == [("no edit", "(C, A)", "A != 1 and (A == B or B == 1)"), ("no edit", "(C, B)", "A == 1")]
    assert (swapped, "(A, C)", "C != 1 and (B == C or B == 1)") in told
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
        ("no edit", "(B, A, 1)", "B != 1 and (B == C or C == 1)"), ("no edit", "(C, A, 1)", "B == 1")
    ]
    assert [sr.fmt_shape(found[1].shapes[index]) for index in range(3)] == ["(A, C)", "(1, A, C)", "(C, A, 1)"]


@pytest.mark.parametrize(("step", "same", "other"), [
    (Step("transpose", Ref("x")), "(2, 1, 0)", "(0, 1, 2)"),
    (Step("swapaxes", Ref("x"), -1, 0), "axis1 -1 -> 0, axis2 0 -> 2", "axis1 -1 -> -2"),
    (Step("moveaxis", Ref("x"), (0,), (-1,)), "source (0,) -> 0, destination (-1,) -> 2", "destination (-1,) -> -2"),
    (Step("reduce", Ref("x"), 0), "keepdims False -> False", "axis 0 -> 1"),
    (Step("expand_dims", Ref("x"), -1), "axis -1 -> 3", "axis -1 -> -2"),
    (Step("reshape", Ref("x"), ("A", "B", "C")), "newshape (A, B, C) -> (A, B, -1)", "newshape (A, B, C) -> (-1,)"),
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
    ("numpy", Step("reduce", Ref("x"), axis=[0, 1]), ("A", "B"), (), "axis [0, 1] -> (0, 1)"),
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


def test_a_long_condition_is_split_to_see_that_one_shape_fits() -> None:
    """The paths that end in `(2, 3)` or `(1, 3)` meet with what they share written once (#326)."""
    first = slice(None, 2)
    chain = Chain({"x": ("A", "B"), "y": ("B", "A"), "c": ("C",), "d": ("D",), "e": (3,), "f": ("F",)}, [
        Step("broadcast", Ref("x"), Ref("y")), Step("index", Ref(0), first), Step("where", Ref("c"), Ref(1), Ref("d")),
        Step("broadcast", Ref(2), Ref(1)), Step("index", Ref(3), first), Step("where", Ref("e"), Ref(4), Ref("f")),
    ])
    paths = _step_paths(None, chain)
    assert sorted(sr.fmt_shape(path.shapes[-1]) for path in paths) == ["(1, 3)", "(1, 3)", "(2, 3)", "(2, 3)"]
    assert max(len(str(path.when)) for path in paths) > 250
    pre = sr.requires(chain)
    for values in itertools.product((0, 1, 2, 3), repeat=5):
        sizes = dict(zip("ABCDF", values, strict=True))
        arrays: dict[str | int, Any] = {
            name: np.zeros(sr.substitute_shape(shape, sizes)) for name, shape in chain.inputs.items()
        }
        ran = True
        try:
            for index, step in enumerate(chain.steps):
                if step.rule == "where":
                    arrays[index] = np.where(*(arrays[arg.to] for arg in step.args))
                else:
                    arrays[index] = _run_step(step, arrays, sizes)
        except ValueError:
            ran = False
        held = [path for path in paths if path.when.holds(sizes)]
        assert bool(held) == pre.guard.holds(sizes) == ran, sizes
        for path in held:
            assert [sr.substitute_shape(shape, sizes) for shape in path.shapes] == [
                arrays[index].shape for index in range(len(chain.steps))
            ], sizes


def test_the_ways_of_a_joined_condition_state_what_it_shares() -> None:
    one, two, three, four, five = (compare(name, ">=", 2) for name in "ABCDE")
    inner = all_of(two, any_of(three, four))
    assert _ways(all_of(one, two)) == (all_of(one, two),)
    assert _ways(any_of(one, two)) == (one, two)
    assert _ways(all_of(one, any_of(inner, five))) == (
        all_of(one, five), all_of(one, two, three), all_of(one, two, four)
    )


def test_cases_of_splits_any_of_parts_with_a_limit() -> None:
    # Non-trailing AnyOf parts inside an AllOf are split too, dropping contradictory branches.
    not_one_a, one_a, eq_ab = compare("A", "!=", 1), compare("A", "==", 1), compare("A", "==", "B")
    not_one_b, one_b, eq_bc = compare("B", "!=", 1), compare("B", "==", 1), compare("B", "==", "C")
    eq_ca = compare("C", "==", "A")
    cases = _cases_of(all_of(not_one_a, any_of(one_a, eq_ab), not_one_b, any_of(one_b, eq_bc), eq_ca))
    assert len(cases) == 1
    assert set(cases[0].parts) == {not_one_a, eq_ab, not_one_b, eq_bc, eq_ca}  # type: ignore[attr-defined]
    # Case limit leaves remaining AnyOf parts partially split rather than growing without bound.
    choices = [any_of(compare(f"x{i}", "==", 1), compare(f"x{i}", "==", 2)) for i in range(6)]
    capped = _cases_of(all_of(*choices), limit=4)
    assert len(capped) <= 4
    # A contradiction collapses to FALSE.
    dead = all_of(not_one_a, any_of(one_a, all_of(one_a, eq_ab)))
    assert _cases_of(dead) == (FALSE,)
    # A contradictory branch beside a live sibling drops only the dead branch.
    live = compare("B", "==", 2)
    assert _cases_of(any_of(dead, live)) == (live,)
    assert not _implies(any_of(dead, live), [compare("B", "==", 3)], _Known(sr.Facts()))


def test_guarded_repair_omits_redundant_repairs_for_2d_and_3d_broadcasts() -> None:
    # Issue #333: conditional repairs whose guard is covered by `no edit` must be omitted.
    for shape, expect in ((("B", "C"), ("C", "B")), (("A", "B", "C"), ("C", "B", "A"))):
        chain = Chain({"x": shape}, [Step("broadcast", Ref("x"), Ref("x"))])
        found = sr.repair_graph(chain, expect=expect, allow_guarded=True)
        assert [str(r) for r in found] == ["no edit"]
        names_list = list(shape)
        for vals in itertools.product(range(4), repeat=len(names_list)):
            sizes = dict(zip(names_list, vals, strict=True))
            expected = all(sizes[a] == sizes[b] for a, b in zip(shape, expect, strict=True))
            assert found[0].guard.holds(sizes) == expected

    # Verify every listed conditional repair adds a size not covered by `no edit` or fewer edits.
    cases = [
        (Chain({"x": ("B", "C")}, [Step("broadcast", Ref("x"), Ref("x"))]), ("C", "B")),
        (Chain({"x": ("A", "B", "C")}, [Step("broadcast", Ref("x"), Ref("x"))]), ("C", "B", "A")),
        (
            Chain({"x": ("A", "C"), "y": ("B",)}, [Step("transpose", Ref("x")), Step("broadcast", Ref(0), Ref("y"))]),
            None,
        ),
        (Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))]), ("B", "T", "K")),
    ]
    for chain, expect in cases:
        found = sr.repair_graph(chain, expect=expect, allow_guarded=True, max_candidates=200)
        allowed = _every_size(None, chain)
        by_edits: dict[tuple[str, sr.Shape | None], list[Condition]] = {}
        for repair in found:
            key = (repr(repair.edits), repair.result if expect is None else None)
            by_edits.setdefault(key, []).append(repair.guard)
        for repair in found:
            if repair.guard == TRUE or not repair.edits:
                continue
            same_result = repair.result if expect is None else None
            smaller_guards = [
                guard
                for fewer in _parts(repair.edits)
                for guard in by_edits.get((repr(fewer), same_result), ())
            ]
            assert any(
                repair.guard.holds(sizes) and not any(g.holds(sizes) for g in smaller_guards)
                for sizes in allowed
            ), (chain, expect, repair, repair.guard, smaller_guards)


def test_guarded_pair_search_work_scales_at_most_quadratically(monkeypatch: pytest.MonkeyPatch) -> None:
    # Issue #327: draft() must reuse untouched nodes and paths() must memoize per draft.
    orig_node = graph._Search.node
    orig_call_text = graph._call_text
    results: dict[int, tuple[int, int, list[str]]] = {}
    for more in (20, 40):
        counts = {"node": 0, "call_text": 0}

        def count_node(self: Any, index: int, step: Step, _c: dict[str, int] = counts) -> Any:
            _c["node"] += 1
            return orig_node(self, index, step)

        def count_call_text(step: Step, _c: dict[str, int] = counts) -> str:
            _c["call_text"] += 1
            return orig_call_text(step)

        monkeypatch.setattr(graph._Search, "node", count_node)
        monkeypatch.setattr(graph, "_call_text", count_call_text)
        steps = [Step("matmul", Ref("x"), Ref("w"))] + [Step("broadcast", Ref(i), Ref("b")) for i in range(more)]
        chain = Chain({"x": ("B", "T", "D"), "w": ("D", "D"), "b": ("D",)}, steps)
        found = sr.repair_graph(chain, expect=("B", "T", "K"), max_edits=2, allow_guarded=True)
        results[more + 1] = (counts["node"], counts["call_text"], [str(r) for r in found])
        assert results[more + 1][2] == ["no edit"]

    assert results[41][0] <= 4 * results[21][0], results
    assert results[41][1] <= 4 * results[21][1], results


def test_trails_join_only_where_the_shape_fits_all_of_them() -> None:
    same, other, unit = compare("A", "==", "B"), compare("A", "!=", "B"), compare("C", "==", 1)
    left, right = (sr.dims.as_shape(("A",)),), (sr.dims.as_shape(("B",)),)

    def joined(*trails: tuple[Condition, Any]) -> list[tuple[str, Any]]:
        *old, new = (_Trail(when, shapes) for when, shapes in trails)
        return [(str(trail.when), trail.shapes) for trail in _joined([tuple(old), (new,)], _Known(sr.Facts()))]

    # `(A,)` is right for the first trail, where `A == B`, and not for the second, where only `C == 1` is known.
    assert joined((same, right), (unit, right), (other, left)) == [
        (str(any_of(same, unit)), right), (str(other), left)
    ]
    # Here it is right for both, so the three are one.
    first, second = all_of(same, unit), all_of(same, compare("C", "==", 3))
    assert joined((first, right), (second, right), (other, left)) == [(str(any_of(first, second, other)), left)]


def test_a_guard_is_implied_case_by_case() -> None:
    facts = _Known(sr.Facts())
    known, one, three = compare("A", ">=", 2), compare("n", "==", 1), compare("n", "==", 3)
    # No fact can hold these two, so they are known only as they are written.
    left, right = compare("A*B", "!=", "C*D"), compare("A*C", "!=", "B*D")
    written = all_of(known, any_of(left, right))
    assert _implies(written, [written], facts)
    assert _implies(written, [left, right], facts)
    assert not _implies(written, [left], facts)
    # Each case states a fact of its own.
    either = all_of(known, any_of(one, three))
    assert _implies(either, [compare("n", "<=", 2), three], facts)
    assert not _implies(either, [compare("n", "<=", 2)], facts)


def test_one_candidate_does_not_fill_the_repairs() -> None:
    chain = Chain({"x": tuple("abcde"), "y": tuple("ABCDE")}, [Step("broadcast", Ref("x"), Ref("y"))])
    assert len(sr.requires(chain).paths) == 32
    found = [str(repair) for repair in sr.repair_graph(chain, allow_guarded=True)]
    assert found[:5].count("no edit") == 4 and len(set(found)) > 10
    everything = [str(repair) for repair in sr.repair_graph(chain, allow_guarded=True, max_candidates=1024)]
    assert everything[: len(found)] == found and everything.count("no edit") == 32
    with pytest.raises(ValueError, match="between 1 and 4"):
        sr.repair_graph(chain, max_edits=5)
    with pytest.raises(ValueError, match="between 1 and 1024"):
        sr.repair_graph(chain, max_candidates=1025)
    with pytest.raises(ValueError, match="at most 256 steps"):
        Chain({"x": (2, 2)}, [Step("transpose", Ref("x"))] * 257)


def test_two_edits_are_kept_where_neither_alone_runs() -> None:
    chain = Chain({"x": (3, "C")}, [Step("reduce", Ref("x"), axis=None), Step("reshape", Ref(0), (2, "B"))])
    found = _told(_check_guarded(chain, max_edits=2))
    one, two = "node 0 (reduce): axis None -> 0", "node 1 (reshape): newshape (2, B) -> (2, -1)"
    assert (one, "(2, B)", "2*B == C") in found
    assert (f"{one}; {two}", "(2, C//2)", "C % 2 == 0") in found

    # Either order of the two, and none of them where one edit runs at each of the sizes.
    swapped = Chain({"x": ("B", "A", "C"), "w": (2, "C")}, [Step("matmul", Ref("x"), Ref("w"))])
    repairs = _check_guarded(swapped, ("B", "A", 2), max_edits=2)
    singles = [repair.guard for repair in repairs if len(repair.edits) == 1]
    assert TRUE in singles
    for repair in repairs:
        if len(repair.edits) == 2 and repair.guard != TRUE:
            fewer = {repr((edit,)) for edit in repair.edits}
            assert not fewer & {repr(other.edits) for other in repairs if other.guard in (TRUE, repair.guard)}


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
        calls = [_normal_call(step, values, facts) for step in (one, two)]
        return None not in calls and repr(calls[0]) == repr(calls[1])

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


def test_guarded_repairs_keep_the_limits_of_the_dialect() -> None:
    chain = Chain({"x": ("n",)}, [Step("broadcast_to", Ref("x"), (1,) * 31 + (5,))])
    fewer = "node 0 (broadcast_to): target (" + "1, " * 31 + "5) -> (n,)"
    assert [(edit, guard) for edit, _, guard in _told(sr.repair_graph(chain, allow_guarded=True))] == [
        (fewer, "True"), ("no edit", "n == 1 or n == 5"),
    ]
    assert _texts(sr.library("numpy", max_axes=31).repair_graph(chain, allow_guarded=True)) == [fewer]
    wide = Chain({"x": (1,) * 32}, [Step("expand_dims", Ref("x"), 0)])
    for rules, kept in ((sr, ["True"]), (sr.library("numpy", max_axes=32), [])):
        found = rules.repair_graph(wide, allow_guarded=True)
        assert [str(repair.guard) for repair in found if not repair.edits] == kept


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
@example(Chain({"x": ("A",)}, [Step("index", Ref("x"))]), None, None, 1)
@given(_broken_chain(), st.none() | _SHAPE, _FACTS, st.sampled_from([1, 1, 1, 2]))
def test_property_guarded_repairs_hold_at_concrete_sizes(
    chain: Chain, expect: Any, facts: sr.Facts | None, max_edits: int
) -> None:
    _check_guarded(chain, expect, facts, max_edits)


# --- The demand of a step does not read the shape its operand has now (#284) ---


def _step_edits(found: tuple[GraphRepair, ...]) -> list[Step]:
    """The steps the repairs of one edit write, where they edit a step."""
    return [r.edits[0].after for r in found if len(r.edits) == 1 and isinstance(r.edits[0], StepEdit)]


def test_wrong_reshape_rank_before_a_reduction() -> None:
    chain = Chain({"x": (2, 3, 4)}, [Step("reshape", Ref("x"), (2, 12)), Step("reduce", Ref(0), axis=-1)])
    found = sr.repair_graph(chain, expect=(2, 3))
    # `(2, 3, -1)` is the same call, so it is not listed too.
    assert _step_edits(found) == [Step("reshape", Ref("x"), (2, 3, 4))]
    for repair in found:
        _hold_repair(chain, repair)


@pytest.mark.parametrize(("rule", "args"), [("cumulative", ()), ("partition", (0,)), ("argpartition", (0,))])
def test_step_before_a_flattening_one(rule: str, args: tuple[int, ...]) -> None:
    chain = Chain({"x": ("A", "B", "C")}, [Step("reduce", Ref("x"), axis=0), Step(rule, Ref(0), *args, axis=None)])
    found = sr.repair_graph(chain, expect=("A*B",))
    assert Step("reduce", Ref("x"), axis=2) in _step_edits(found)
    assert all(repair.result == sr.shape("A*B") for repair in found)


def test_step_before_a_partition_of_the_last_axis() -> None:
    chain = Chain({"x": (2, 3, 4)}, [Step("reshape", Ref("x"), (4, 6)), Step("partition", Ref(0), 0)])
    assert Step("reshape", Ref("x"), (2, 12)) in _step_edits(sr.repair_graph(chain, expect=(2, 12)))


@pytest.mark.parametrize("end", ["prepend", "append"])
def test_step_before_a_diff_with_an_end(end: str) -> None:
    chain = Chain(
        {"x": (4, 7), "p": (1,)},
        [Step("reduce", Ref("x"), axis=0), Step("diff", Ref(0), 1, 0, **{end: Ref("p")})],
    )
    found = sr.repair_graph(chain, expect=(4,))
    assert Step("reduce", Ref("x"), axis=1) in _step_edits(found)
    for repair in found:
        _hold_repair(chain, repair)


def test_step_that_gives_an_end_of_diff() -> None:
    chain = Chain({"x": (4, 7)}, [Step("reduce", Ref("x"), axis=0), Step("diff", (4,), axis=0, prepend=Ref(0))])
    found = sr.repair_graph(chain, expect=(7,), allow_insert=False)
    assert Step("reduce", Ref("x"), axis=1) in _step_edits(found)


def test_ends_longer_than_the_result_leave_no_repair() -> None:
    chain = Chain({"x": (2,), "p": (10,)}, [Step("diff", Ref("x"), axis=0, prepend=Ref("p"))])
    assert sr.repair_graph(chain, expect=(1,)) == ()


def test_diff_of_order_0_does_not_read_its_ends() -> None:
    chain = Chain(
        {"x": (2, 3, 4)}, [Step("reshape", Ref("x"), (4, 6)), Step("diff", Ref(0), n=0, prepend=Ref(0))]
    )
    found = sr.repair_graph(chain, expect=(2, 12), allow_insert=False)
    assert _step_edits(found) == [Step("reshape", Ref("x"), (2, 12))]


def test_diff_that_leaves_nothing() -> None:
    chain = Chain({"x": (1, 3)}, [Step("reduce", Ref("x"), axis=0), Step("diff", Ref(0), axis=0)])
    found = sr.repair_graph(chain, expect=(0,), allow_insert=False)
    assert Step("reduce", Ref("x"), axis=1) in _step_edits(found)


def test_order_of_steps_does_not_change_the_repairs() -> None:
    """A sibling of a later step has no shape yet when the bad step refuses, wherever it stands."""
    inputs = {"x": (1, "D"), "L": (7, "D"), "y": (5, 7)}
    bad, turned = Step("swapaxes", Ref("x"), 0, 0), Step("transpose", Ref("y"))
    late = Chain(inputs, [bad, Step("matmul", Ref("L"), Ref(0)), turned, Step("where", (1, 1), Ref(1), Ref(2))])
    early = Chain(inputs, [turned, bad, Step("matmul", Ref("L"), Ref(1)), Step("where", (1, 1), Ref(2), Ref(0))])
    found = [sr.repair_graph(chain, expect=(7, 5)) for chain in (late, early)]
    assert len(found[0]) == len(found[1]) == 5
    assert _step_edits(found[0]) == _step_edits(found[1]) == [Step("swapaxes", Ref("x"), 0, 1)]


@pytest.mark.parametrize(("library", "last", "expect"), [
    ("torch", Step("reduce_shape", "sum", Ref(0), axis=(0,), keepdims=True), ()),
    ("torch", Step("reduce", Ref(0), axis=0), ()),
    ("jax", Step("reduce_shape", "median", Ref(0), keepdims=True), (1,)),
])
def test_reduction_of_an_operand_with_no_axes(library: str, last: Step, expect: sr.Shape) -> None:
    chain = Chain({"x": ()}, [Step("reduce", Ref("x"), axis=9), last])
    found = sr.library(library).repair_graph(chain, expect=expect, allow_insert=False)
    assert Step("reduce", Ref("x"), axis=None) in _step_edits(found)


def test_torch_squeeze_that_keeps_its_axis() -> None:
    chain = Chain({"x": (2, 3, 4)}, [Step("reduce", Ref("x"), axis=9), Step("squeeze", Ref(0), axis=0)])
    found = sr.library("torch").repair_graph(chain, expect=(2, 3), allow_insert=False)
    assert Step("reduce", Ref("x"), axis=2) in _step_edits(found)


def test_torch_reduction_over_no_axis_named() -> None:
    chain = Chain({"x": (2, 3)}, [Step("swapaxes", Ref("x"), 9, 0), Step("reduce_shape", "sum", Ref(0), axis=())])
    found = sr.library("torch").repair_graph(chain, expect=(), allow_insert=False)
    assert Step("swapaxes", Ref("x"), 1, 0) in _step_edits(found)


def test_operands_given_by_keyword() -> None:
    # torch leaves an empty array of one axis out of the join.
    joined = Step("concatenate", shapes=[Ref(0), (2, 3)], axis=0)
    chain = Chain({"x": (0, 3)}, [Step("reduce", Ref("x"), axis=9), joined])
    found = sr.library("torch").repair_graph(chain, expect=(2, 3), allow_insert=False)
    assert Step("reduce", Ref("x"), axis=1) in _step_edits(found)

    chain = Chain({"x": (2, 3)}, [Step("reduce", Ref("x"), axis=9), Step("concatenate", shapes=[Ref(0), (3,)], axis=0)])
    found = sr.repair_graph(chain, expect=(5,), allow_insert=False)
    assert Step("reduce", Ref("x"), axis=1) in _step_edits(found)


@pytest.mark.parametrize(("step", "location"), [
    (Step("matmul", a=Ref("x"), b=Ref("w")), "b"),
    (Step("concatenate", shapes=[Ref("x"), Ref("w")], axis=0), ("shapes", 1)),
])
def test_adapter_on_an_operand_given_by_keyword(step: Step, location: Any) -> None:
    chain = Chain({"x": (3, 4), "w": (5, 4)}, [step])
    expect = (3, 5) if step.rule == "matmul" else (8, 4)
    if step.rule == "concatenate":
        chain = Chain({"x": (3, 4), "w": (4, 5)}, [step])
    found = sr.repair_graph(chain, expect=expect)
    edges = [r for r in found if len(r.edits) == 1 and isinstance(r.edits[0], EdgeEdit)]
    assert [r for r in edges if isinstance(r.edits[0], EdgeEdit) and r.edits[0].arg_index == location]
    assert all(r.result == expect for r in edges)


def test_two_edits_where_the_later_step_is_wrong_for_the_first() -> None:
    """The first edit may give a shape the later step does not take yet, for the second edit to mend."""
    chain = Chain(
        {"x": (2, 4)}, [Step("reduce", Ref("x"), axis=0, keepdims=True), Step("transpose", Ref(0), (1, 0, 2))]
    )
    found = sr.repair_graph(chain, expect=(4,), max_edits=2)
    assert any(len(repair.edits) == 2 and repair.result == (4,) for repair in found)


# --- What a later step asks for reaches the step at fault through the steps between them (#284) ---


@pytest.mark.parametrize("library", ["numpy", "torch"])
@pytest.mark.parametrize(("inputs", "first", "last", "expect", "mended"), [
    ({"x": (3, 4)}, Step("transpose", Ref("x"), (1, 0)), 0, (7,), Step("transpose", Ref("x"), (0, 1))),
    ({"x": (3, 4)}, Step("transpose", Ref("x"), (1, 0)), None, (sr.ANY, 7), Step("transpose", Ref("x"), (0, 1))),
    ({"x": (2, 3, 4)}, Step("reduce", Ref("x"), axis=2), 0, (7,), Step("reduce", Ref("x"), axis=1)),
])
def test_step_before_two_products_whose_rows_are_open(
    library: str, inputs: dict[str, sr.Shape], first: Step, last: int | None, expect: sr.Shape, mended: Step
) -> None:
    """The last axis of a product is the right operand's, and says nothing of the left one's rows."""
    steps = [first, Step("matmul", Ref(0), Ref("B")), Step("matmul", Ref(1), Ref("C"))]
    if last is not None:
        steps.append(Step("reduce", Ref(2), axis=last))
    ask = sr if library == "numpy" else sr.library(library)
    found = ask.repair_graph(Chain({**inputs, "B": (4, 5), "C": (5, 7)}, steps), expect=expect)
    assert mended in _step_edits(found)


@pytest.mark.parametrize(("inputs", "join", "axis", "expect"), [
    ({"x": (2, 3), "y": (5, 2, 3)}, Step("stack", [Ref("y"), Ref(0)], axis=0), 1, (2, 2, 3)),
    ({"x": (2, 3), "y": (5, 2, 3)}, Step("concatenate", [Ref("y"), Ref(0)], axis=1), 0, (4, 3)),
])
def test_step_before_a_join_whose_sibling_settles_a_size(
    inputs: dict[str, sr.Shape], join: Step, axis: int, expect: sr.Shape
) -> None:
    """The reduction leaves the size it takes away open, and the other operand of the join has it."""
    chain = Chain(inputs, [Step("broadcast_to", Ref("x"), (4, 2, 3)), join, Step("reduce", Ref(1), axis=axis)])
    found = sr.repair_graph(chain, expect=expect, allow_insert=False)
    assert _step_edits(found) == [Step("broadcast_to", Ref("x"), (5, 2, 3))]


_FLAT = Step("partition", Ref(1), 0, axis=None)


@pytest.mark.parametrize(("inputs", "steps", "expect", "mended"), [
    (
        {"x": ()}, [Step("broadcast_to", Ref("x"), (5,)), Step("where", (1,), Ref("x"), Ref(0)), _FLAT], (2,),
        Step("broadcast_to", Ref("x"), (2,)),
    ),
    (
        {"x": (0, 5, 7, 2)}, [Step("reduce", Ref("x"), axis=None), Step("diff", Ref(0), 0, 0, prepend=(2,)), _FLAT],
        (2,), Step("reduce", Ref("x"), axis=(0, 1, 2)),
    ),
    (
        {"x": ()}, [Step("broadcast_to", Ref("x"), (5,)), Step("pad", Ref(0), 1), _FLAT], (4,),
        Step("broadcast_to", Ref("x"), (2,)),
    ),
    (
        {"x": ()}, [Step("broadcast_to", Ref("x"), (5,)), Step("concatenate", [Ref(0), (3,)]), _FLAT], (4,),
        Step("broadcast_to", Ref("x"), (1,)),
    ),
    (
        {"x": (3, 1, 0)},
        [Step("reduce", Ref("x"), axis=(0, 2)), Step("cumulative", Ref(0), axis=None), Step("broadcast", Ref(1), (1,))],
        (0,), Step("reduce", Ref("x"), axis=1),
    ),
])
def test_step_far_before_a_flattening_one(
    inputs: dict[str, sr.Shape], steps: list[Step], expect: sr.Shape, mended: Step
) -> None:
    """The number of elements a flattening step asks for goes back through the steps before it."""
    found = sr.repair_graph(Chain(inputs, steps), expect=expect, allow_insert=False)
    assert mended in _step_edits(found)
    assert all(repair.result == expect for repair in found)


def test_reduction_where_little_is_asked() -> None:
    """A reduction is also tried over one axis, and over two."""
    chain = Chain(
        {"x": (1, 2, 2), "w": (4, 1)},
        [Step("reduce", Ref("x")), Step("dot", Ref("w"), Ref(0)), Step("cumulative", Ref(1), axis=None)],
    )
    found = sr.repair_graph(chain, expect=(8,), allow_insert=False)
    assert Step("reduce", Ref("x"), axis=1) in _step_edits(found)

    # torch leaves `(B,)` out of the join where B is 0, so it does not settle the rank of the other operand.
    joined = Step("concatenate", [Ref("w"), Ref(0)], axis=0)
    chain = Chain({"x": ("B", 4, 0), "w": ("B",)}, [Step("reduce_shape", "sum", Ref("x")), joined])
    found = sr.library("torch").repair_graph(chain, allow_insert=False)
    assert Step("reduce_shape", "sum", Ref("x"), axis=(0, 2)) in _step_edits(found)


def test_reduction_to_fewer_axes_than_a_broadcast_gives() -> None:
    """The axes a broadcast adds are of size 1, so an operand with fewer axes fits as well."""
    chain = Chain(
        {"x": (1, 5, 2, 7), "y": (1, 5, 2)},
        [
            Step("reduce", Ref("x"), axis=-2, keepdims=True), Step("cumulative", Ref(0), axis=-2),
            Step("broadcast", Ref("y"), Ref(1)), Step("arg_reduce", Ref(2), axis=2),
        ],
    )
    axes = [step.kwargs["axis"] for step in _step_edits(sr.repair_graph(chain, expect=(1, 5), allow_insert=False))]
    # Counted from the end, as the axis written is.
    assert {-1, (-4, -1), (-3, -1)} <= {*axes}


def test_adapter_on_an_edge_that_only_may_fit() -> None:
    """`(A, 0, n)` could fit the `diff` where `n` is 0, but nothing proves it, so the edge is asked about too."""
    chain = Chain({"x": ("A", 0, "n")}, [Step("diff", Ref("x"), 1, 1), Step("swapaxes", Ref(0), 0, -3)])
    found = sr.repair_graph(chain, expect=("A", "n", 0))
    assert "edge x -> node 0[0]: reshape((A, n+1, 0))" in map(str, itertools.chain(*(repair.edits for repair in found)))


def test_transpose_whose_order_does_not_matter() -> None:
    chain = Chain({"x": (5, "A", "n")}, [Step("transpose", Ref("x"), (3, 0, 2, 1)), Step("ravel", Ref(0))])
    orders = {step.args[1] for step in _step_edits(sr.repair_graph(chain, allow_insert=False))}
    # `None` is the order `(2, 1, 0)`, which is listed once.
    assert orders == {*itertools.permutations(range(3))}


def _pairs(found: tuple[GraphRepair, ...]) -> list[tuple[str, ...]]:
    """The repairs of two edits, each edit as text."""
    return [tuple(map(str, repair.edits)) for repair in found if len(repair.edits) == 2]


def test_two_edits_around_a_join() -> None:
    """Where two operands of a join do not fit each other and the output, the edit may be to either."""
    chain = Chain(
        {"x": ("n",), "y": ("n", 1)},
        [
            Step("reshape", Ref("x"), ("n", 1, 1)), Step("stack", [Ref(0), Ref("y")], axis=0),
            Step("reduce", Ref(1), axis=-3),
        ],
    )
    found = sr.repair_graph(chain, expect=("n", 1), max_edits=2)
    assert any("edge y -> node 1[(0, 1)]" in edge and "axis -3 -> (0, 2)" in step for edge, step in _pairs(found))


def test_two_edits_that_move_an_axis_and_reduce_it() -> None:
    chain = Chain(
        {"x": (1, 5, 0, 4), "y": (1, 1, 0)},
        [Step("moveaxis", Ref("x"), -3, 3), Step("broadcast", Ref("y"), Ref(0)), Step("arg_reduce", Ref(1), axis=2)],
    )
    found = sr.repair_graph(chain, expect=(1, 5, 0), max_edits=2, allow_insert=False)
    pair = ("node 0 (moveaxis): source -3 -> 3, destination 3 -> 0", "node 2 (arg_reduce): axis 2 -> 0")
    assert pair in _pairs(found)


def test_adapters_are_found_only_for_the_repairs_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adapters are dear to find, so the search looks for the shapes alone and asks once for each adapter it lists."""
    made: list[tuple[sr.Shape, sr.Shape]] = []
    synthesize = graph._synthesize_adapter_bound

    def counted(dialect: Any, source: sr.Shape, target: sr.Shape, **options: Any) -> Any:
        made.append((source, target))
        return synthesize(dialect, source, target, **options)

    monkeypatch.setattr(graph, "_synthesize_adapter_bound", counted)
    chain = Chain(
        {"x": ("n", "n", 3, "n"), "y": ("n", "n", "2*n", 3)},
        [Step("transpose", Ref("x"), (2, 0, 1, 3)), Step("tile", Ref(0), (2, 1)), Step("stack", [Ref("y"), Ref(1)], 3)],
    )
    expect = ("n", "n", "2*n", 2, 3)
    found = sr.repair_graph(chain, expect=expect, max_edits=2)
    results = {edit.adapter.result for repair in found for edit in repair.edits if isinstance(edit, EdgeEdit)}
    assert {target for _, target in made} == results
    assert len(made) == len({*made}) < 30
    made.clear()
    assert sr.repair_graph(chain, expect=expect, max_edits=2, max_candidates=1) == found[:1]
    assert made == []


@pytest.mark.parametrize("axis", [0, 3])
def test_an_arg_reduction_can_keep_its_axis(axis: int) -> None:
    # `arg_reduce` has `keepdims` as `reduce` has: only a tuple of axes is not for it.
    kept = Step("arg_reduce", Ref("x"), axis=axis, keepdims=True)
    squeezed = Chain({"x": (4, 5, 6)}, [kept, Step("squeeze", Ref(0), axis=2)])
    assert f"node 0 (arg_reduce): axis {axis} -> 2" in map(str, sr.repair_graph(squeezed, expect=(4, 5)))
    dropped = Chain({"x": (3, 4)}, [Step("arg_reduce", Ref("x"), axis=1), Step("broadcast", Ref(0), Ref("x"))])
    assert "node 0 (arg_reduce): keepdims False -> True" in map(str, sr.repair_graph(dropped, expect=(3, 4)))


# --- One search for any number of edits (#284, #287, #288) ---


def _texts(found: tuple[GraphRepair, ...]) -> list[str]:
    return [str(repair) for repair in found]


def _attention(b: Any, h: Any, t: Any, s: Any, d: Any) -> tuple[Chain, tuple[Any, ...]]:
    return Chain({"q": (b, h, t, d), "k": (b, h, s, d), "v": (b, h, s, d)}, [
        Step("matmul", Ref("q"), Ref("k")), Step("matmul", Ref(0), Ref("v")),
    ]), (b, h, t, d)


def _linear(n: Any, d: Any, k: Any) -> tuple[Chain, tuple[Any, ...]]:
    return Chain({"x": (n, d), "w": (k, d), "b": (k,)}, [
        Step("matmul", Ref("x"), Ref("w")), Step("broadcast", Ref(0), Ref("b")),
    ]), (n, k)


def _two_products(n: Any, d: Any, k: Any, m: Any) -> tuple[Chain, tuple[Any, ...]]:
    return Chain({"x": (n, d), "w": (d, k), "v": (m, k)}, [
        Step("matmul", Ref("x"), Ref("w")), Step("matmul", Ref(0), Ref("v")),
    ]), (n, m)


def _norm(b: Any, t: Any, d: Any) -> tuple[Chain, tuple[Any, ...]]:
    return Chain({"x": (b, t, d)}, [
        Step("reduce", Ref("x"), axis=1), Step("broadcast", Ref("x"), Ref(0)),
    ]), (b, t, d)


@pytest.mark.parametrize(("chain", "names", "sizes", "first"), [
    (_attention, "BHTSD", (2, 4, 5, 7, 8), "edge k -> node 0[1]: swapaxes(2, 3)"),
    (_linear, "NDK", (5, 4, 3), "edge w -> node 0[1]: swapaxes(0, 1)"),
    (_two_products, "NDKM", (5, 4, 3, 7), "edge v -> node 1[1]: swapaxes(0, 1)"),
    (_norm, "BTD", (5, 4, 3), "node 0 (reduce): keepdims False -> True"),
])
def test_names_are_repaired_as_integers_are(
    chain: Callable[..., tuple[Chain, tuple[Any, ...]]], names: str, sizes: tuple[int, ...], first: str
) -> None:
    """Where the demand gives no target, as from a product whose other sizes are open, new orders of axes do (#287)."""
    found = [_check_guarded(*chain(*given)) for given in (names, sizes)]
    assert [str(each[0]) for each in found] == [first, first]


@pytest.mark.parametrize(("x", "y"), [
    (("D", 1, "B", 2, "A"), ("D", "B", "A", "C")), ((13, 1, 7, 2, 5), (13, 7, 5, 11)),
])
def test_a_lost_unit_axis_is_put_back_where_little_is_asked(x: tuple[Any, ...], y: tuple[Any, ...]) -> None:
    """A step that reads the product twice leaves its sizes open, and the product then asks its operand for none."""
    chain = Chain({"x": x, "y": y, "m": (y[-1],)}, [
        Step("matmul", Ref("x"), Ref("y")), Step("where", Ref("m"), Ref(0), Ref(0)),
    ])
    assert str(sr.repair_graph(chain, expect=(*x[:4], y[-1]))[0]) == "edge y -> node 0[1]: expand_dims(1)"


@pytest.mark.parametrize(("x", "y", "axis"), [
    (("N", "D"), ("N",), 1), ((3, 4), (3,), 1), (("B", "T", "D"), ("B", "T"), 2), (("A", "B", "C"), ("A", "C"), 1),
])
def test_a_lost_unit_axis_is_put_back(x: tuple[Any, ...], y: tuple[Any, ...], axis: int) -> None:
    """A slot that takes 1 or `D` is also offered a 1 (#288)."""
    found = _check_guarded(Chain({"x": x, "y": y}, [Step("broadcast", Ref("x"), Ref("y"))]), x)
    assert str(found[0]) == f"edge y -> node 0[1]: expand_dims({axis})"


@EXAMPLES
@example(("B", "B"), 1)
@example((2, 1, 3), 1)
@example(("A", 1, "B"), 2)
@given(st.lists(_DIM, min_size=2, max_size=4).map(tuple), st.integers(0, 3))
def test_property_a_lost_unit_axis_is_put_back(x: tuple[Any, ...], axis: int) -> None:
    axis %= len(x)
    y = (*x[:axis], *x[axis + 1:])
    found = sr.repair_graph(Chain({"x": x, "y": y}, [Step("broadcast", Ref("x"), Ref("y"))]), expect=x)
    whole = sr.shape(*x[:axis], 1, *x[axis + 1:])
    assert any(
        not repair.edits or (isinstance(edit := repair.edits[0], EdgeEdit) and edit.adapter.result == whole)
        for repair in found
    ), _texts(found)


def test_a_new_order_of_axes_is_found_under_a_guard() -> None:
    """The product asks for no order of `k` here. The likeliest one is followed all the same."""
    chain = Chain({"q": tuple("BHTD"), "k": tuple("BHSE"), "v": tuple("BHSD")}, [
        Step("matmul", Ref("q"), Ref("k")), Step("matmul", Ref(0), Ref("v")),
    ])
    found = _told(sr.repair_graph(chain, expect=tuple("BHTD"), allow_guarded=True))
    assert ("edge k -> node 0[1]: swapaxes(2, 3)", "(B, H, T, D)", "D == E") in found


@pytest.mark.parametrize(("most", "walks"), [(1, 10), (2, 30)])
def test_few_paths_are_followed_for_a_guard(monkeypatch: pytest.MonkeyPatch, most: int, walks: int) -> None:
    """To follow the paths of a draft costs more than all else, and most orders of axes run where all sizes are one."""
    asked: list[Chain] = []

    def follow(dialect: Any, chain: Chain, **kwargs: Any) -> Any:
        asked.append(chain)
        return _step_paths(dialect, chain, **kwargs)

    monkeypatch.setattr(graph, "_step_paths", follow)
    chain, expect = _attention(*"BHTSD")
    assert len(sr.repair_graph(chain, expect=expect, max_edits=most, allow_guarded=True)) >= 2
    assert len(asked) <= walks


def test_edits_name_the_steps_of_the_chain_given() -> None:
    chain = Chain({"x": ("A", "B"), "w": ("A", "C")}, [Step("matmul", Ref("x"), Ref("w"))])
    found = _check_guarded(chain, ("C", "B"), max_edits=2)
    assert str(found[0]) == (
        "node 0 (matmul): args (Ref(to='x'), Ref(to='w')) -> (Ref(to='w'), Ref(to='x')); "
        "edge w -> node 0[0]: swapaxes(0, 1)"
    )


def test_one_call_is_listed_in_one_way_only() -> None:
    chain = Chain({"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")}, [
        Step("reduce", Ref("x"), axis=-1, keepdims=False), Step("broadcast", Ref(0), Ref("x")),
        Step("matmul", Ref(1), Ref("w")),
    ])
    found = _texts(_check_guarded(chain, ("B", "H", "T", "K")))
    assert found[0] == "node 0 (reduce): keepdims False -> True"
    assert not any("keepdims False -> True, axis -1 -> 3" in text for text in found)

    for size in ("n", 3):
        # A new axis after a slice of the one there is, whatever the place of the ellipsis.
        chain = Chain({"x": (size,)}, [Step("index", Ref("x"), (slice(None), Ellipsis))])
        found = _texts(sr.repair_graph(chain, expect=(size, 1), allow_insert=False))
        before, after = "(:, ...)", "(:, ..., None)"
        assert found == [f"node 0 (index): key {before} -> {after}"]


def test_shapes_are_compared_under_the_facts() -> None:
    same = sr.Facts().equal("n", "m")
    whole = Chain({"x": ("n",)}, [Step("broadcast", Ref("x"))])
    for expect in [("n",), ("m",)]:
        assert _texts(sr.repair_graph(whole, expect=expect, facts=same)) == ["no edit"]
    # The adapter of `w` may give `(H*K, C)` or `(B, C)`, which are one shape.
    facts = sr.Facts().equal("B", "H*K")
    chain = Chain({"x": ("A", "B"), "w": ("C", "B")}, [Step("matmul", Ref("x"), Ref("w"))])
    for guarded in (False, True):
        texts = _texts(sr.repair_graph(chain, expect=("A", "C"), facts=facts, allow_guarded=guarded))
        assert texts.count("edge w -> node 0[1]: swapaxes(0, 1)") == 1
    assert len(sr.repair_graph(chain, expect=("A", "C"), facts=facts, max_candidates=2)) == 1
    # A `newshape` in the words of `expect`, and no other one for the same shape.
    joined = Chain({"x": ("A", "B")}, [Step("reshape", Ref("x"), (7,))])
    found = sr.repair_graph(joined, expect=("A*B",), facts=sr.Facts().equal("A", "B"), allow_insert=False)
    assert _texts(found) == ["node 0 (reshape): newshape (7,) -> (A*B,)"]


def test_two_sets_of_edits_that_make_one_chain_are_listed_once() -> None:
    # An adapter after the `transpose`, or one before it that does what the `transpose` did.
    chain = Chain({"x": ("C", "B", "B"), "y": ("C", "B", "B"), "w": (2, "A")}, [
        Step("stack", [Ref("x"), Ref("y")], axis=0), Step("transpose", Ref(0), (2, 3, 0, 1)),
        Step("matmul", Ref(1), Ref("w")),
    ])
    found = sr.repair_graph(chain, expect=("B", "B", "C", "A"), max_edits=2)
    made = [(repr(repair.chain), repr(repair.guard), repr(repair.shapes)) for repair in found]
    assert len(made) == len(set(made))


def test_an_exchange_of_axes_in_the_words_of_the_library() -> None:
    chain = Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))])
    found = sr.library("array-api-strict").repair_graph(chain)
    assert str(found[0]) == "edge w -> node 0[1]: moveaxis(1, 0)"


@pytest.mark.parametrize(("chain", "options", "kind"), [
    (Chain({"x": (2, 3)}, [Step("transpose", Ref("x"))]), {}, None),
    (Chain({"x": (2, 3)}, [Step("reduce", Ref("x"), axis=0)]), {"expect": (2,)}, StepEdit),
    (Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))]), {}, EdgeEdit),
    (Chain({"x": ("A", "B")}, [Step("index", Ref("x"), (..., 0))]), {"allow_guarded": True}, StepEdit),
])
@pytest.mark.parametrize("again", [lambda value: pickle.loads(pickle.dumps(value)), copy.deepcopy])
def test_a_repair_is_pickled_and_copied(
    chain: Chain, options: dict[str, Any], kind: Any, again: Callable[[Any], Any]
) -> None:
    found = sr.repair_graph(chain, **options)
    assert {type(edit) for repair in found for edit in repair.edits} >= ({kind} if kind else set())
    assert any(repair.guard != TRUE for repair in found) == bool(options.get("allow_guarded"))
    for repair in found:
        made = again(repair)
        assert made == repair and str(made) == str(repair)
        with pytest.raises(TypeError):
            made.shapes["x"] = (1,)


def test_no_repair_holds_a_smaller_one() -> None:
    chain = Chain({"x": ("B", "T", "D"), "w": ("D", "D")}, [
        Step("matmul", Ref("x"), Ref("w")), Step("reduce", Ref("x"), axis=1, keepdims=True),
    ])
    kept = "node 1 (reduce): keepdims True -> False"
    for most in (1, 2, 3):
        # Another axis with an adapter that undoes it is no part of the repair, though it edits the same step.
        assert _texts(sr.repair_graph(chain, expect=("B", "D"), max_edits=most)) == [kept]
    assert _texts(_check_guarded(chain, ("B", "D"), max_edits=3))[0] == kept


def test_an_edit_changes_no_argument_it_need_not() -> None:
    chain = Chain({"x": ("A", "B", "C")}, [Step("reduce", Ref("x"), axis=0), Step("cumulative", Ref(0), axis=None)])
    _check_guarded(chain, ("A",))
    # Either way of `keepdims` gives as many elements.
    assert _texts(sr.repair_graph(chain, expect=("A",), allow_insert=False)) == ["node 0 (reduce): axis 0 -> (1, 2)"]


def test_two_edits_where_one_alone_is_refused_by_jax() -> None:
    chain = Chain({"x": (5, 4, 1)}, [
        Step("broadcast_to", Ref("x"), (0, 5, 4, 1)), Step("reduce", Ref(0), axis=-4), Step("tile", Ref(1), 2),
    ])
    jax = sr.library("jax")
    found = jax.repair_graph(chain, expect=(0, 1, 4, 2), max_edits=2)
    pair = "node 1 (reduce): axis -4 -> -1; edge 1 -> node 2[0]: reshape((0, 1, 4, 1))"
    assert pair in _texts(found)
    _check_edits(chain, found, (0, 1, 4, 2), dialect=jax)


def test_a_pair_that_holds_a_repair_is_not_listed() -> None:
    # Any other edit of step 0 or 1 beside one of these is a repair too, but one that needs less.
    chain = Chain({"x": ("n", 5)}, [
        Step("reshape", Ref("x"), ("n", 5, 1)), Step("reshape", Ref(0), (1, 5, "n")), Step("tile", Ref(1), (2, 1)),
    ])
    torch = sr.library("torch")
    found = torch.repair_graph(chain, expect=("n", 10, 1), max_edits=2)
    assert found and all(len(repair.edits) == 1 for repair in found)
    _check_edits(chain, found, ("n", 10, 1), dialect=torch)


@pytest.mark.parametrize("expect", [
    (sr.ANY_RUN, "T", "K"), (sr.ANY_RUN, "K"), ("B", sr.ANY_RUN), ("B", sr.ANY_RUN, "K"), ("B", "T", "K", sr.ANY_RUN),
    (sr.ANY_RUN, "B", "T", "K"), ("B", sr.ANY_RUN, "T", "K"), (sr.ANY, "T", "K"), (sr.ANY, sr.ANY, sr.ANY),
    (sr.ANY_RUN,), (sr.ANY, sr.ANY_RUN),
])
def test_open_axes_of_expect_guide_the_search(expect: tuple[Any, ...]) -> None:
    """`ANY_RUN` stands for any number of axes at any place, none included, and keeps the adapters."""
    chain = Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))])
    found = _check_guarded(chain, expect)
    assert str(found[0]) == "edge w -> node 0[1]: swapaxes(0, 1)"
    assert "no edit" in _texts(found), "it runs as written where `D == K`"


@pytest.mark.parametrize("expect", [
    ("B", "T", "K"), ("B", sr.ANY, "K"), ("B", sr.ANY_RUN), ("B", sr.ANY_RUN, "K"), ("B", "T", sr.ANY_RUN),
    (sr.ANY_RUN, "T", "K"),
])
def test_a_chain_that_gives_another_shape_is_adapted(expect: tuple[Any, ...]) -> None:
    """The chain runs as written, so no step says that its operand is wrong."""
    chain = Chain({"x": ("T", "B", "D"), "w": ("D", "K")}, [Step("matmul", Ref("x"), Ref("w"))])
    assert str(_check_guarded(chain, expect)[0]) == "edge x -> node 0[0]: swapaxes(0, 1)"


@pytest.mark.parametrize("size", ["C", 11])
def test_an_axis_that_an_index_takes_is_exchanged(size: Any) -> None:
    chain = Chain({"x": (size, 2)}, [Step("index", Ref("x"), (0, slice(None)))])
    found = _texts(_check_guarded(chain, (size,)))
    assert found[0] == "node 0 (index): key (0, :) -> (:, 0)"
    assert "edge x -> node 0[0]: swapaxes(0, 1)" in found


@pytest.mark.parametrize(("x", "step", "expect", "result"), [
    (tuple("ABCDE"), Step("transpose", Ref("x"), (0, 1, 2, 3, 4)), ("E", "C", sr.ANY_RUN), tuple("ECABD")),
    (tuple("ABCDE"), Step("transpose", Ref("x"), (0, 1, 2, 3, 4)), ("E", sr.ANY_RUN, "A"), tuple("EBCDA")),
    ((2,), Step("broadcast_to", Ref("x"), (3, 2)), (4, sr.ANY_RUN, 2), (4, 2)),
    ((4, 6), Step("reshape", Ref("x"), (3, 8)), (2, sr.ANY_RUN), (2, 12)),
])
def test_axes_before_a_run_guide_the_edit_of_a_step(x: Any, step: Step, expect: Any, result: Any) -> None:
    found = sr.repair_graph(Chain({"x": x}, [step]), expect=expect, allow_insert=False)
    assert sr.shape(*result) in [repair.result for repair in found]
    # A step that reads the edited one takes the same axes back.
    longer = Chain({"x": x}, [step, Step("cumulative", Ref(0), axis=0)])
    found = sr.repair_graph(longer, expect=expect, allow_insert=False)
    assert sr.shape(*result) in [repair.result for repair in found]


def test_a_named_run_in_expect_is_an_axis_like_the_others() -> None:
    twice = Chain({"x": ("*S", "D", "T")}, [Step("swapaxes", Ref("x"), -1, -1)])
    found = sr.repair_graph(twice, expect=("*S", "T", "D"), allow_guarded=True)
    assert [repair.guard.holds({"D": 3, "T": size}) for repair in found for size in (3, 4)] == [True, False]
    product = Chain({"x": ("*S", "T", "D"), "w": ("D", "K")}, [Step("matmul", Ref("x"), Ref("w"))])
    for first in ("*S", sr.ANY_RUN):
        # An unnamed run takes the named one, which stands for any number of axes too.
        found = sr.repair_graph(product, expect=(first, "T", "J"), allow_guarded=True)
        assert [(str(repair), str(repair.guard)) for repair in found] == [("no edit", "J == K")]


@pytest.mark.parametrize(("expect", "fits"), [
    ((sr.ANY_RUN, "D"), True), (("B", sr.ANY_RUN), True), (("B", "T", "D", sr.ANY_RUN), True),
    (("B", sr.ANY_RUN, "B", "T", "D"), False), ((sr.ANY_RUN, "T"), False),
])
def test_a_run_in_expect_takes_any_number_of_axes(expect: tuple[Any, ...], fits: bool) -> None:
    chain = Chain({"x": ("B", "T", "D")}, [Step("transpose", Ref("x"), (0, 1, 2))])
    assert (_texts(sr.repair_graph(chain, expect=expect)) == ["no edit"]) is fits


def test_an_operand_with_no_axes_does_not_stop_the_search() -> None:
    """The step after a sum of everything has no axes to move, and no solver raises (#284)."""
    chain = Chain({"x": ("A",)}, [Step("reduce", Ref("x")), Step("transpose", Ref(0), (0,))])
    assert str(_check_guarded(chain, (1,))[0]) == "node 0 (reduce): keepdims False -> True"
    assert str(_check_guarded(chain, ("A",))[0]) == "node 0 (reduce): axis None -> ()"
    two = Chain({"x": ("A", "B")}, chain.steps)
    assert str(_check_guarded(two, ("A",))[0]) == "node 0 (reduce): axis None -> 1"


@pytest.mark.parametrize("rank", range(5))
@pytest.mark.parametrize("step", [
    Step("transpose", Ref(0), (0,)), Step("transpose", Ref(0)), Step("swapaxes", Ref(0), 0, 9),
    Step("moveaxis", Ref(0), 0, 9), Step("reduce", Ref(0), axis=9), Step("arg_reduce", Ref(0), axis=9),
    Step("cumulative", Ref(0), axis=9), Step("squeeze", Ref(0), axis=9), Step("expand_dims", Ref(0), axis=9),
    Step("reshape", Ref(0), (0, 7)), Step("broadcast_to", Ref(0), (0, 7)), Step("index", Ref(0), (0,) * 5),
    Step("concatenate", [Ref(0), Ref(0)], 9), Step("stack", [Ref(0), Ref("x")], 9), Step("matmul", Ref(0), Ref("x")),
    Step("tensordot", Ref(0), Ref("x"), 9), Step("vecdot", Ref(0), Ref("x"), axis=9), Step("tile", Ref(0), "bad"),
    Step("repeat", Ref(0), 2, axis=9), Step("partition", Ref(0), 0, axis=9), Step("diff", Ref(0), 1, 9),
    Step("broadcast_arrays", Ref(0), Ref("x")), Step("ravel", Ref(0)),
], ids=lambda step: step.rule)
def test_no_solver_raises_for_any_rank(step: Step, rank: int) -> None:
    chain = Chain({"x": ("A", 2, 1, "B")[:rank]}, [Step("transpose", Ref("x")), step])
    for expect in (None, (), ("A",), (1,), (sr.ANY_RUN, "A"), ("A", 1, "B", 2)):
        for guarded in (False, True):
            sr.repair_graph(chain, expect=expect, allow_guarded=guarded)


def test_operands_given_one_by_one() -> None:
    """`broadcast_arrays` takes its operands as separate arguments, and gives the one shape they share."""
    y = Step("broadcast_arrays", Ref(0), Ref("y"))
    chain = Chain({"x": (1, 3), "y": (1, 4)}, [Step("transpose", Ref("x"), (0, 1)), y])
    assert _texts(_check_guarded(chain, (3, 4)))[0] == "node 0 (transpose): axes (0, 1) -> (1, 0)"
    twice = Chain({"x": (3, 1), "y": (1, 4)}, [Step("broadcast_arrays", Ref("x"), Ref("y")), y])
    assert _texts(_check_guarded(twice, (3, 4))) == ["no edit"]


def test_orders_of_many_axes() -> None:
    """The search for an order of axes ends at once where there is none, and is short where axes are alike (#284)."""
    none = Chain({"x": (2,) * 11 + (3,)}, [Step("transpose", Ref("x"), (*range(11), 0))])
    assert sr.repair_graph(none, expect=(2,) * 12) == ()
    ends = (2, *(3,) * 10)
    alike = Chain({"x": (*(1,) * 9, 2, 3), "y": ends}, [
        Step("transpose", Ref("x"), tuple(range(11))), Step("broadcast", Ref(0), Ref("y")),
    ])
    assert sr.repair_graph(alike, expect=ends)[0].result == ends
    named = Chain({"x": ("A", "B", "C", "D", "E")}, [Step("transpose", Ref("x"), (0, 1, 2, 3, 4))])
    assert _texts(_check_guarded(named, ("C", "E", "A", "D", "B"))[:1]) == [
        "node 0 (transpose): axes (0, 1, 2, 3, 4) -> (2, 4, 0, 3, 1)"
    ]


def test_an_adapter_whose_guard_gives_a_size() -> None:
    """The adapters are made for the shapes as they are, not for those where the guard holds."""
    chain = Chain({"x": ("A", "D")}, [Step("squeeze", Ref("x"), axis=0)])
    guards = {str(repair): str(repair.guard) for repair in _check_guarded(chain, ("A",))}
    assert guards["edge x -> node 0[0]: swapaxes(0, 1)"] == "D == 1", guards


@pytest.mark.parametrize("library", ["torch", "numpy"])
def test_a_kept_axis_in_the_words_of_the_library(library: str) -> None:
    """`reduce` has no `keepdims=True` for torch: `reduce_shape` with a name has (#286)."""
    spoken = sr.library(library)
    for step in (Step("reduce_shape", "sum", Ref("x"), axis=-1), Step("reduce", Ref("x"), axis=-1)):
        chain = Chain({"x": ("B", "N")}, [step, Step("broadcast", Ref("x"), Ref(0))])
        kept = any("keepdims False -> True" in text for text in _texts(spoken.repair_graph(chain, expect=("B", "N"))))
        assert kept is (library == "numpy" or step.rule == "reduce_shape")


_SIZES = st.sampled_from([("A", "B", "C"), (2, 3, 5)])


class _Built:
    """A chain that runs, made step by step, with the steps that a fault leaves out."""

    def __init__(self) -> None:
        self.inputs: dict[str, Any] = {}
        self.steps: list[Step] = []
        self.shapes: dict[str | int, Any] = {}
        self.spare: list[int] = []

    def operand(self, shape: Any) -> Ref:
        name = f"i{len(self.inputs)}"
        self.inputs[name] = self.shapes[name] = sr.dims.as_shape(shape)
        return Ref(name)

    def then(self, step: Step, spare: bool = False) -> Ref:
        args = [_resolve(arg, self.shapes) for arg in step.args]
        outcome = _SHAPE_RULES[step.rule](*args, **step.kwargs)
        assert isinstance(outcome, sr.Known), (step, outcome)
        at = len(self.steps)
        self.steps.append(step)
        self.shapes[at] = outcome.value
        if spare:
            self.spare.append(at)
        return Ref(at)


@st.composite
def _running_chain(draw: st.DrawFn, most: int) -> _Built:
    """A chain of up to `most` calls the rules prove, each reading the one before it."""
    built = _Built()
    sizes = st.sampled_from(draw(_SIZES))
    last = built.operand(draw(st.lists(sizes, min_size=2, max_size=3)))
    for _ in range(draw(st.integers(1, most))):
        shape = built.shapes[last.to]
        axis = st.integers(0, len(shape) - 1)
        rule = draw(st.sampled_from([
            "reduce", "transpose", "swapaxes", "moveaxis", "reshape", "matmul", "broadcast", "expand_dims", "stack",
        ]))
        if rule == "reduce":
            if len(shape) > 1:
                last = built.then(Step(rule, last, axis=draw(axis), keepdims=draw(st.booleans())))
        elif rule == "transpose":
            last = built.then(Step(rule, last, tuple(draw(st.permutations(range(len(shape)))))))
        elif rule in ("swapaxes", "moveaxis"):
            last = built.then(Step(rule, last, draw(axis), draw(axis)))
        elif rule == "reshape":
            if len(shape) > 1:
                joined = sr.dims.prod(shape[:2])
                last = built.then(Step(rule, last, (joined, *shape[2:])))
        elif rule == "matmul":
            if len(shape) > 1:
                other = built.operand((draw(sizes), shape[-1]))
                last = built.then(Step(rule, last, built.then(Step("swapaxes", other, 0, 1), spare=True)))
        elif rule == "broadcast":
            at = draw(axis)
            other = built.operand((*shape[:at], *shape[at + 1:]))
            last = built.then(Step(rule, last, built.then(Step("expand_dims", other, at), spare=True)))
        elif rule == "expand_dims":
            if len(shape) < 4:
                last = built.then(Step(rule, last, draw(st.integers(0, len(shape)))))
        elif len(shape) < 4:
            last = built.then(Step(rule, [last, built.operand(shape)], axis=draw(st.integers(0, len(shape)))))
    return built


def _without(steps: list[Step], at: int) -> list[Step]:
    """The steps without the one at `at`: what read it reads its operand."""
    source = steps[at].args[0]

    def moved(value: Any) -> Any:
        if isinstance(value, Ref):
            to = source.to if value.to == at else value.to
            return Ref(to - 1) if isinstance(to, int) and to > at else Ref(to)
        return [moved(item) for item in value] if isinstance(value, list) else value

    return [
        Step(step.rule, *map(moved, step.args), **step.kwargs) for index, step in enumerate(steps) if index != at
    ]


@st.composite
def _faulty_chain(draw: st.DrawFn, faults: int, most: int) -> tuple[Chain, Any]:
    """A chain that ran, with `faults` of its calls spoiled in one argument or left out, and the shape it gave."""
    built = draw(_running_chain(most).filter(lambda built: len(built.steps) >= faults))
    expect = built.shapes[len(built.steps) - 1]
    steps = list(built.steps)
    # From the last one, so that a step left out moves none of those still to be spoiled.
    places = draw(st.lists(st.integers(0, len(steps) - 1), min_size=faults, max_size=faults, unique=True))
    for at in sorted(places, reverse=True):
        step = steps[at]
        source = step.args[0]
        axis = st.integers(0, 2)
        if at in built.spare:
            steps = _without(steps, at)
        elif step.rule == "reduce":
            kwargs = dict(step.kwargs)
            field = draw(st.sampled_from(["axis", "keepdims"]))
            kwargs[field] = draw(axis) if field == "axis" else not kwargs["keepdims"]
            steps[at] = Step("reduce", source, **kwargs)
        elif step.rule == "transpose":
            steps[at] = Step("transpose", source, tuple(draw(st.permutations(step.args[1]))))
        elif step.rule in ("swapaxes", "moveaxis"):
            steps[at] = Step(step.rule, source, step.args[1], draw(axis))
        elif step.rule == "expand_dims":
            steps[at] = Step("expand_dims", source, draw(axis))
        elif step.rule == "stack":
            steps[at] = Step("stack", source, axis=draw(axis))
        elif step.rule == "reshape":
            steps[at] = Step("reshape", source, (*step.args[1][:-1], 7))
    return Chain(built.inputs, steps), expect


def test_an_adapter_that_keeps_the_axes_comes_first() -> None:
    chain = Chain({"x": ("B", 4, 3), "w": (4, "K")}, [Step("matmul", Ref("x"), Ref("w"))])
    found = sr.repair_graph(chain, expect=("B", 3, "K"))
    assert [(str(repair.edits[0].adapter), repair.edits[0].adapter.mixes_axes) for repair in found  # type: ignore[union-attr]
            ] == [("swapaxes(1, 2)", False), ("reshape((B, 3, 4))", True)]


def test_an_adapter_adds_no_leading_unit_axis() -> None:
    """A missing axis in front counts as a 1, so an adapter that gives one says nothing new."""
    chain = Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))])
    assert list(map(str, sr.repair_graph(chain, expect=("B", "T", "K")))) == ["edge w -> node 0[1]: swapaxes(0, 1)"]


@EXAMPLES
# The wrong entry has a size only for the shape a later step reads.
@example(
    (
        Chain(
            {"x": ("A", "C", "D"), "y": ("C*D",)},
            [Step("reshape", Ref("x"), ("A", 7)), Step("expand_dims", Ref("y"), 0), Step("broadcast", Ref(0), Ref(1))],
        ),
        ("A", "C*D"),
    )
)
@given(_faulty_chain(1, 4))
def test_property_one_fault_is_repaired(broken: tuple[Chain, Any]) -> None:
    chain, expect = broken
    assert _check_guarded(chain, expect)
    assert sr.repair_graph(chain, expect=expect), "one edit undoes the fault"


@EXAMPLES
# Two edges: what the later step still lacks is asked by the step itself.
@example(
    (
        Chain(
            {"i0": (2, 3, 2), "i1": (2, 2), "i2": (3, 2)},
            [Step("broadcast", Ref("i0"), Ref("i1")), Step("matmul", Ref(0), Ref("i2"))],
        ),
        (2, 3, 3),
    )
)
@given(_faulty_chain(2, 3))
def test_property_two_faults_are_repaired(broken: tuple[Chain, Any]) -> None:
    chain, expect = broken
    assert _check_guarded(chain, expect, max_edits=2)
    assert sr.repair_graph(chain, expect=expect, max_edits=2), "two edits undo the faults"


@EXAMPLES
@given(_faulty_chain(1, 3), st.integers(0, 3), st.integers(0, 3))
def test_property_a_run_in_expect_loses_no_repair(broken: tuple[Chain, Any], start: int, stop: int) -> None:
    """Where any stretch of the shape asked for is left open, the chain has a repair still."""
    chain, expect = broken
    start, stop = sorted((min(start, len(expect)), min(stop, len(expect))))
    assert sr.repair_graph(chain, expect=(*expect[:start], sr.ANY_RUN, *expect[stop:]))


# --- The view of an adapter that reads the result of a step (#301) ---------------------------------------------


def _owner(array: Any) -> Any:
    """The array that owns the buffer of `array`, which tells a view from a copy with no elements too."""
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


def _hold_views(chain: Chain, repair: GraphRepair, sizes: dict[str, int]) -> list[bool]:
    """Run a repaired chain, and hold the `view`, `guard` and `complete` of each adapter to what NumPy does.

    Gives whether NumPy keeps the buffer, for each adapter.
    """
    env: dict[str | int, Any] = {}
    for name, shape in chain.inputs.items():
        env[name] = np.zeros(sr.substitute_shape(shape, sizes))
        if name in chain.layouts:
            layout = chain.layouts[name]._substitute(sizes)
            strides = [8 * stride for stride in layout.strides if isinstance(stride, int)]
            env[name] = np.lib.stride_tricks.as_strided(np.zeros(env[name].size), env[name].shape, strides)
    for at, step in enumerate(repair.chain.steps):
        env[at] = _run_step(step, env, sizes)
    places = _places(len(chain.steps), repair.edits)
    edges = [edit for edit in repair.edits if isinstance(edit, EdgeEdit)]
    views = []
    for index, edit in enumerate(edges):
        # The adapters of one step stand right before it, in the order of the edits.
        end = places[edit.consumer] - sum(
            len(later.adapter.steps) for later in edges[index + 1:] if later.consumer == edit.consumer
        )
        read = repair.chain.steps[end - len(edit.adapter.steps)].args[0]
        before, after = env[read.to], env[end - 1]
        view = isinstance(before, np.ndarray) and _owner(after) is _owner(before)
        if np.size(before):
            assert view == np.shares_memory(before, after)
        told = (str(repair), edit.adapter, sizes)
        holds = edit.adapter.guard.holds(sizes)
        assert view or not holds, told
        assert holds or not (view and edit.adapter.complete), told
        assert isinstance(edit.adapter.view, sr.Unknown) or edit.adapter.view.unwrap() == view, told
        assert "#" not in repr(edit.adapter), told
        views.append(view)
    return views


def _views(chain: Chain, expect: Any, max_edits: int = 1) -> dict[str, list[sr.Outcome[bool]]]:
    """The views of the adapters of each repair, by the repair's text. All of them are held to NumPy."""
    out = {}
    for repair in sr.repair_graph(chain, expect=expect, max_edits=max_edits):
        for sizes in _assignments(chain, repair.result):
            _hold_views(chain, repair, sizes)
        out[str(repair)] = [edit.adapter.view for edit in repair.edits if isinstance(edit, EdgeEdit)]
    return out


def test_an_adapter_of_a_swapped_result_follows_its_layout() -> None:
    """The bare `reshape((1, 12))` of the array, which is not in C order, copies."""
    chain = Chain({"x": (4, 3), "w": (12, 5)}, [Step("swapaxes", Ref("x"), 0, 1), Step("matmul", Ref(0), Ref("w"))])
    assert _views(chain, (1, 5)) == {
        "edge x -> node 0[0]: reshape((12, 1))": [sr.Known(True)],
        "edge 0 -> node 1[0]: swapaxes(0, 1); reshape((1, 12))": [sr.Known(True)],
    }
    # Every other row: the rows left do not follow each other in memory, so a join of them with the columns copies.
    rows = Step("index", Ref("x"), (slice(None), slice(None, None, 2)))
    chain = Chain({"x": (5, 4, 6)}, [rows, Step("broadcast", Ref(0))])
    assert _views(chain, (5, 12))["edge 0 -> node 1[0]: reshape((5, 12))"] == [sr.Known(False)]


def test_an_adapter_of_a_result_whose_layout_is_not_known() -> None:
    """A join of its axes is left open, with the reason. A cut and another order of the axes are views at any layout."""
    chain = Chain({"x": ("A", 6)}, [Step("broadcast_to", Ref("x"), (2, "A", 6)), Step("broadcast", Ref(0))])
    joined = sr.repair_graph(chain, expect=(2, "6*A"))[0].edits[0]
    assert isinstance(joined, EdgeEdit)
    reason = "broadcast_to may give an array not in C order"
    assert (joined.adapter.view, joined.adapter.guard, joined.adapter.complete) == (sr.Unknown(reason), FALSE, False)
    assert _views(chain, (2, "6*A")) == {"edge 0 -> node 1[0]: reshape((2, 6*A))": [sr.Unknown(reason)]}
    assert _views(chain, (2, "A", 2, 3))["edge 0 -> node 1[0]: reshape((2, A, 2, 3))"] == [sr.Known(True)]
    assert _views(chain, ("A", 2, 6)) == {"edge 0 -> node 1[0]: swapaxes(0, 1)": [sr.Known(True)]}


@pytest.mark.parametrize(("table", "low", "joined", "proven"), [
    (("n",), 2, "b*t", False),
    (("n", 1), 2, "b*t", False),
    (("n", "d"), 1, "b*t*d", False),
    (("n", "d"), 2, "b*t*d", True),
    (("n", 3), 1, "3*b*t", True),
])
def test_an_adapter_of_an_advanced_index_holds_for_every_order_of_the_index_arrays(
    table: tuple[Any, ...], low: int, joined: str, proven: bool
) -> None:
    """`table[ids]` has the order of `ids`, maybe a transposed array, where no axis longer than 1 is left (#350)."""
    facts = sr.Facts()
    for name in ("n", "d", "t", "b"):
        facts = facts.at_least(name, low)
    steps = [Step("index", Ref("table"), sr.IntArray(("t", "b"))), Step("broadcast", Ref(0), Ref("p"))]
    chain = Chain({"table": table, "p": (joined,)}, steps)
    edit = sr.repair_graph(chain, facts=facts, expect=(joined,))[0].edits[0]
    assert isinstance(edit, EdgeEdit) and str(edit.adapter).startswith("reshape")
    adapter = edit.adapter
    assert (adapter.view == sr.Known(True), adapter.guard == TRUE, adapter.complete) == (proven,) * 3
    assert proven or isinstance(adapter.view, sr.Unknown)
    sizes = {"n": low, "d": low}
    picked = np.zeros([sizes.get(size, size) for size in table])[np.zeros((2, 3), np.intp).T]
    assert np.shares_memory(picked, picked.reshape(-1)) is proven


def test_the_edits_before_a_step_settle_the_layout_its_adapter_reads() -> None:
    """A sum is laid out like its operands: in C order only where the first edit leaves both of them so."""
    steps = [
        Step("transpose", Ref("x"), (0, 2, 1)), Step("broadcast", Ref(0), Ref("y")), Step("broadcast", Ref(1)),
    ]
    found = _views(Chain({"x": ("B", 4, 3), "y": ("B", 4, 3)}, steps), ("B", 12), max_edits=2)
    last = {text.split("; edge 1")[0]: views[-1] for text, views in found.items()}
    assert last.pop("node 0 (transpose): axes (0, 2, 1) -> (0, 1, 2) (no-op; remove step)") == sr.Known(True)
    assert last.pop("edge x -> node 0[0]: swapaxes(1, 2)") == sr.Known(True)
    assert last.pop("edge 0 -> node 1[0]: swapaxes(1, 2)") == sr.Known(True)
    assert {text: str(view)[:7] for text, view in last.items()} == {
        "edge y -> node 1[1]: swapaxes(1, 2)": "Unknown",
        "edge x -> node 0[0]: reshape((B, 3, 4))": "Unknown",
        "edge y -> node 1[1]: reshape((B, 3, 4))": "Unknown",
    }


def test_a_reshape_of_the_chain_that_copies_gives_a_new_array() -> None:
    steps = [Step("swapaxes", Ref("x"), 0, 1), Step("reshape", Ref(0), (2, 3, 2)), Step("broadcast", Ref(1))]
    chain = Chain({"x": (4, 3)}, steps)
    assert sr.requires(chain, no_copy=True).guard == FALSE
    assert _views(chain, (2, 6))["edge 1 -> node 2[0]: reshape((2, 6))"] == [sr.Known(True)]
    # `ravel` gives C order at any layout, by a view or by a copy.
    steps = [Step("broadcast_to", Ref("x"), (2, 4, 3)), Step("ravel", Ref(0)), Step("broadcast", Ref(1))]
    assert _views(Chain({"x": (4, 3)}, steps), (4, 6))["edge 1 -> node 2[0]: reshape((4, 6))"] == [sr.Known(True)]


@pytest.mark.parametrize(("step", "view"), [
    (Step("matmul", Ref("x"), Ref("x")), sr.Known(False)),
    (Step("index", Ref("x"), 0), sr.Known(False)),
    (Step("index", Ref("x"), (0, Ellipsis)), sr.Known(True)),
    # The rule stands for `x + y`, a scalar, and for the shape alone.
    (Step("broadcast", Ref("one"), Ref("one")), sr.Unknown("the operand may be a NumPy scalar, which has no buffer")),
])
def test_an_adapter_of_a_numpy_scalar_has_no_buffer_to_keep(step: Step, view: sr.Outcome[bool]) -> None:
    chain = Chain({"x": (3,), "one": ()}, [step, Step("concatenate", [Ref(0), Ref("x")], 0)])
    found = _views(chain, (4,))["edge 0 -> node 1[(0, 0)]: expand_dims(0)"]
    assert str(found[0]).startswith(str(view).split(",")[0])


def test_the_layout_of_an_input_is_followed_through_the_steps() -> None:
    """`swapaxes` puts the axes of `x` in the order they have in memory, so that a join of them is a view."""
    layout = sr.layout.swapaxes(sr.layout.c_order((2, "B", "A")), 1, 2).unwrap()
    steps = [Step("swapaxes", Ref("x"), 1, 2), Step("broadcast", Ref(0))]
    assert _views(Chain({"x": layout}, steps), (2, "A*B")) == {
        "edge 0 -> node 1[0]: reshape((2, A*B))": [sr.Known(True)]
    }
    assert _views(Chain({"x": layout.shape}, steps), (2, "A*B")) == {
        "edge 0 -> node 1[0]: swapaxes(1, 2); reshape((2, A*B))": [sr.Known(True)]
    }


def test_no_layout_is_followed_for_another_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """The layouts are NumPy's, so the others keep their one answer and do not pay for the walk."""
    chain = Chain({"x": (4, 3), "w": (12, 5)}, [Step("swapaxes", Ref("x"), 0, 1), Step("matmul", Ref(0), Ref("w"))])
    assert sr.library("numpy").repair_graph(chain, expect=(1, 5)) == sr.repair_graph(chain, expect=(1, 5))
    monkeypatch.setattr(graph, "_given_by", None)
    edit = sr.library("torch").repair_graph(chain, expect=(1, 5))[0].edits[0]
    assert isinstance(edit, EdgeEdit)
    assert "numpy only" in str(edit.adapter.view) and not edit.adapter.complete


@st.composite
def _read_by_adapters(draw: st.DrawFn) -> tuple[Chain, Any, int]:
    """A chain whose last call asks another shape of the step before it, that shape, and how many edits it needs."""
    built = _Built()
    sizes = st.sampled_from(draw(st.sampled_from([(2, 3, 4), (2, 3, 4), (1, 2, 3), ("A", "B", 2)])))
    last = built.operand(draw(st.lists(sizes, min_size=2, max_size=3)))
    if draw(st.booleans()):
        axes = tuple(draw(st.permutations(range(len(built.shapes[last.to])))))
        built.inputs["i0"] = sr.layout.transpose(sr.layout.c_order(built.shapes["i0"]), axes).unwrap()
        built.shapes["i0"] = built.inputs["i0"].shape
    for _ in range(draw(st.integers(1, 3))):
        shape = built.shapes[last.to]
        rank = len(shape)
        axis = st.integers(0, max(0, rank - 1))
        rule = draw(st.sampled_from([
            "transpose", "swapaxes", "index", "index", "broadcast_to", "broadcast", "sum", "reduce", "reshape", "ravel",
            "matmul",
        ]))
        if rule == "transpose":
            last = built.then(Step(rule, last, tuple(draw(st.permutations(range(rank))))))
        elif rule == "swapaxes" and rank > 1:
            last = built.then(Step(rule, last, 0, draw(axis)))
        elif rule == "index" and rank:
            if type(shape[at := draw(axis)]) is int:
                # `slice(1, None)` may have left no element for an integer to take.
                one = [0, -1] if shape[at] else []
                item = draw(st.sampled_from([slice(None, None, -1), slice(None, None, 2), slice(1, None), *one]))
                last = built.then(Step(rule, last, (*[slice(None)] * at, item)))
        elif rule == "broadcast_to" and rank < 4:
            last = built.then(Step(rule, last, (2, *shape)))
        elif rule == "broadcast":
            last = built.then(Step(rule, last, last))
        elif rule == "sum" and rank > 1:
            turned = (*range(1, rank), 0)
            other = built.then(Step("transpose", built.operand((shape[-1], *shape[:-1])), turned))
            last = built.then(Step("broadcast", last, other))
        elif rule == "reduce" and rank > 1:
            last = built.then(Step(rule, last, axis=draw(axis), keepdims=draw(st.booleans())))
        elif rule == "reshape" and rank > 1:
            last = built.then(Step(rule, last, (sr.dims.prod(shape[1:]), shape[0])))
        elif rule == "ravel":
            last = built.then(Step(rule, last))
        elif rule == "matmul" and rank == 1:
            last = built.then(Step(rule, last, last))
    if not built.steps:
        last = built.then(Step("swapaxes", last, 0, 1))
    steps, shape, edits = list(built.steps), built.shapes[last.to], 1
    if len(shape) > 1 and draw(st.integers(0, 3)) == 0:
        turned_shape = tuple(draw(st.permutations(shape)))
        steps.append(Step("broadcast", last, built.operand(turned_shape)))
        last, shape, edits = Ref(len(steps) - 1), turned_shape, 2
    target = list(draw(st.permutations(shape)) if draw(st.integers(0, 3)) == 0 else shape)
    if len(target) > 1 and draw(st.integers(0, 7)):
        at = draw(st.integers(0, len(target) - 2))
        target[at:at + 2] = [sr.dims.prod(target[at:at + 2])]
    if draw(st.integers(0, 3)) == 0 or not target:
        target.insert(draw(st.integers(0, len(target))), 1)
    return Chain(built.inputs, [*steps, Step("broadcast", last)]), tuple(target), edits


@EXAMPLES
@example(
    (
        Chain(
            {"i0": ("A", "A", 2)},
            [Step("index", Ref("i0"), (slice(None), slice(None), slice(None, None, -1))), Step("broadcast", Ref(0))],
        ),
        ("A", "2*A"),
        1,
    )
)
@given(_read_by_adapters())
def test_property_views_of_the_adapters_of_results_against_numpy(drawn: tuple[Chain, Any, int]) -> None:
    chain, expect, edits = drawn
    for repair in sr.repair_graph(chain, expect=expect, max_edits=edits, max_candidates=6):
        edges = [edit for edit in repair.edits if isinstance(edit, EdgeEdit)]
        for sizes in _assignments(chain, repair.result):
            _hold_views(chain, repair, sizes)
        for edit in edges:
            if isinstance(edit.source_ref.to, int):
                event(f"the result of a step: {str(edit.adapter.view)[:17]}")
        copies = any(step.rule in ("reshape", "ravel") for step in chain.steps)
        if edges and not copies and all(edit.adapter.view == sr.Known(True) for edit in edges):
            pre = sr.requires(repair.chain, no_copy=True)
            assert pre.necessary != FALSE, str(repair)


def test_an_adapter_of_a_sum_over_an_axis_cut_to_nothing() -> None:
    """The sum has elements, in the order of the strides of the array it reads, which has none."""
    cut = [Step("index", Ref(0), (Ellipsis, slice(0, 0))), Step("reduce", Ref(1), axis=-1), Step("broadcast", Ref(2))]
    turned = Chain({"x": (3, 2, 4)}, [Step("swapaxes", Ref("x"), 0, 1), *cut])
    assert isinstance(_views(turned, (6,))["edge 2 -> node 3[0]: reshape((6,))"][0], sr.Unknown)
    straight = Chain({"x": (3, 2, 4)}, [Step("swapaxes", Ref("x"), 0, 0), *cut])
    assert _views(straight, (6,))["edge 2 -> node 3[0]: reshape((6,))"] == [sr.Known(True)]


@pytest.mark.parametrize(("renewed", "axes", "expect"), [
    (Step("reshape", Ref(1), (2, 3, -1)), (0, 1), (6,)), (Step("expand_dims", Ref(1), 0), (1, 2), (1, 6)),
])
def test_an_adapter_after_new_strides_of_an_array_with_no_elements(
    renewed: Step, axes: tuple[int, int], expect: tuple[int, ...]
) -> None:
    """`reshape` with a -1 and `expand_dims` give an array with no elements the strides of C order (#301)."""
    cut = [Step("index", Ref("x"), (Ellipsis, slice(0, 0))), Step("swapaxes", Ref(0), 0, 1), renewed]
    turned = [Step("swapaxes", Ref(2), *axes), Step("reduce", Ref(3), axis=-1), Step("broadcast", Ref(4))]
    joined = f"reshape({sr.fmt_shape(expect)})"
    view, = _views(Chain({"x": (3, 2, 4)}, [*cut, *turned]), expect)[f"edge 4 -> node 5[0]: {joined}"]
    assert isinstance(view, sr.Unknown)
    straight = Chain({"x": (3, 2, 4)}, [*cut, Step("reduce", Ref(2), axis=-1), Step("broadcast", Ref(3))])
    assert _views(straight, expect)[f"edge 3 -> node 4[0]: {joined}"] == [sr.Known(True)]


def test_an_adapter_of_a_median_that_keeps_no_axes() -> None:
    """NumPy 2.5 gives an array for `keepdims=True` of an array with no axes. Every other reduction gives a scalar."""
    views = {}
    for name in ("max", "median"):
        reduced = Step("reduce_shape", name, Ref("x"), keepdims=True)
        chain = Chain({"x": (), "y": (3,)}, [reduced, Step("concatenate", [Ref(0), Ref("y")], 0)])
        found = {str(repair): repair.edits[0] for repair in sr.repair_graph(chain, expect=(4,))}
        edit = found["edge 0 -> node 1[(0, 0)]: expand_dims(0)"]
        assert isinstance(edit, EdgeEdit)
        views[name] = str(edit.adapter.view)[:7]
    assert views == {"max": "Known(v", "median": "Unknown"}


@EXAMPLES
@given(_broken_chain(), st.none() | _SHAPE, st.integers(1, 3))
def test_property_guarded_repairs_keep_the_limit_on_axes(chain: Chain, expect: Any, max_axes: int) -> None:
    rules = sr.library("numpy", max_axes=max_axes)
    for repair in rules.repair_graph(chain, expect=expect, allow_guarded=True, max_candidates=1000):
        _check_shapes(repair, _every_size(None, chain), rules)


_EVEN, _ODD, _HD = (..., slice(None, None, 2)), (..., slice(1, None, 2)), "H*D"

_ROTARY = Chain({"x": ("b", "h", "2*k", "t"), "cos": ("t", "k")}, [
    Step("index", Ref("x"), _EVEN), Step("index", Ref("x"), _ODD),
    Step("broadcast", Ref(0), Ref("cos")), Step("broadcast", Ref(1), Ref("cos")), Step("broadcast", Ref(2), Ref(3)),
    Step("broadcast", Ref(1), Ref("cos")), Step("broadcast", Ref(0), Ref("cos")), Step("broadcast", Ref(5), Ref(6)),
    Step("stack", [Ref(4), Ref(7)], axis=-1), Step("reshape", Ref(8), ("b", "h", "t", "2*k")),
])
"""A rotary embedding whose input has its last two axes the wrong way round."""

_ATTENTION = Chain(
    {"x": ("B", "T", _HD), **dict.fromkeys(("wq", "wk", "wv", "wo"), (_HD, _HD)), "mask": ("T", "T")},
    [
        *(Step("matmul", Ref("x"), Ref(w)) for w in ("wq", "wk", "wv")),
        Step("reshape", Ref(0), ("B", "T", "H", "D")), Step("transpose", Ref(3), (0, 2, 1, 3)),
        Step("reshape", Ref(1), ("B", "T", "H", "D")), Step("transpose", Ref(5), (0, 1, 2, 3)),
        Step("reshape", Ref(2), ("B", "T", "H", "D")), Step("transpose", Ref(7), (0, 2, 1, 3)),
        Step("swapaxes", Ref(6), -1, -2), Step("matmul", Ref(4), Ref(9)), Step("broadcast", Ref(10), Ref("mask")),
        Step("matmul", Ref(11), Ref(8)), Step("transpose", Ref(12), (0, 2, 1, 3)),
        Step("reshape", Ref(13), ("B", "T", _HD)), Step("matmul", Ref(14), Ref("wo")),
        Step("broadcast", Ref(15), Ref("x")),
    ],
)
"""An attention block in which the transpose of the keys, node 6, does not exchange two axes."""


def _at_least(least: int, sizes: str) -> sr.Facts:
    return functools.reduce(lambda facts, name: facts.at_least(name, least), sizes, sr.Facts())


@pytest.mark.parametrize(("chain", "expect", "facts", "most", "repairs"), [
    (_ROTARY, ("b", "h", "t", "2*k"), _at_least(0, "bhtk"), 400, 53),
    (_ROTARY, ("b", "h", "t", "2*k"), _at_least(1, "bhtk"), 400, 16),
    (_ATTENTION, ("B", "T", _HD), None, 50, 64),
])
def test_a_guarded_search_asks_z3_little(
    monkeypatch: pytest.MonkeyPatch, chain: Chain, expect: Any, facts: sr.Facts | None, most: int, repairs: int
) -> None:
    # Issue #357: these made 5082, 2945 and 2059 contexts, and make 207, 197 and 4.
    # Issue #333 dropped 2 redundant conditional repairs from the second rotary case (12 -> 10).
    # Issue #465 stopped `_solve_index` from reordering `Ellipsis` across slices (64 -> 48, 10 -> 8).
    # Issue #464 Part 2 puts never-1 sizes first in `stretch_split`, cutting Z3 contexts (77, 176) and merging
    # duplicate cases while finding 2 new valid edits in each rotary case (48 -> 41, 8 -> 12; 0 unsound).
    # Issue #503 canonicalizes `AllOf`/`AnyOf` part order and fixes `_cases_of`, `_part_holds`, and `_ways`
    # focus/FALSE handling; Z3 contexts stay low (197, 209 <= 400) with 0 lost unique repairs and 0 unsound
    # repairs (41 -> 53, 12 -> 16).
    made, found = contexts(
        monkeypatch, lambda: sr.repair_graph(chain, expect=expect, facts=facts, allow_guarded=True)
    )
    assert made <= most and len(found) == repairs


_NORMALIZATION = Chain({"x": ("b", "c", "h", "w"), "g": ("c2",)}, [
    Step("reduce_shape", "mean", Ref("x"), (2, 3), keepdims=True),
    Step("reduce_shape", "std", Ref("x"), (2, 3), keepdims=True),
    Step("broadcast", Ref("x"), Ref(0), Ref(1)), Step("broadcast", Ref(2), Ref("g")),
])
"""A normalization, then a gain of the wrong shape."""

_GROUP_NORM = Chain({"x": ("b", "g*c", "h", "w")}, [
    Step("reshape", Ref("x"), ("b", "g", "c", "h", "w")), Step("reduce_shape", "mean", Ref(0), axis=(2, 3, 4)),
    Step("broadcast", Ref(0), Ref(1)), Step("reshape", Ref(2), ("b", "g*c", "h", "w")),
])
"""A group norm whose mean forgets `keepdims=True`."""

_EIGHT = Chain({"x": tuple("ABCDEKMN"), "y": tuple("NMKEDCBA")}, [
    Step("broadcast", Ref("x"), ()), Step("broadcast", Ref(0), Ref("y")), Step("broadcast", Ref("y"), Ref("y")),
    Step("broadcast", Ref(1), Ref(2)),
])


@pytest.mark.parametrize(("library", "chain", "expect", "facts", "repairs"), [
    ("torch", _NORMALIZATION, None, None, 0),
    ("numpy", _GROUP_NORM, ("b", "g*c", "h", "w"), _at_least(1, "bgchw"), 64),
    ("numpy", _ATTENTION, ("B", "T", _HD), None, 28),
    ("numpy", _EIGHT, tuple("NMKEDCBA"), None, 3),
])
def test_a_search_for_two_edits_asks_z3_little(
    monkeypatch: pytest.MonkeyPatch, library: str, chain: Chain, expect: Any, facts: sr.Facts | None, repairs: int
) -> None:
    # Issue #356: these made 2992, 3090, 1063 and 910 contexts, and make 13, 0, 9 and 0.
    # Issue #465 adds one proven reshape pair for `_ATTENTION` (26 -> 27), and issue #517 the reshape before the
    # transpose, to (B, H, T, D) (27 -> 28).
    repair = sr.library(library).repair_graph
    made, found = contexts(monkeypatch, lambda: repair(chain, expect=expect, facts=facts, max_edits=2))
    assert made <= 50 and len(found) == repairs


def test_steps_that_make_one_call_share_an_answer() -> None:
    same = Step("broadcast", Ref("x"), Ref("y"))
    chain = Chain({"x": ("n", 1), "y": ("n", "m"), "z": ("n", 1)}, [
        same, same, Step("broadcast", Ref("z"), Ref("y")), Step("broadcast", Ref("y"), Ref("x")),
        Step("reduce", Ref("x"), axis=0), Step("reduce", Ref("x"), axis=False),
    ])
    search = graph._Search(chain, None, None, None, False)
    calls = [node.call for node in search.user]
    # The third reads another operand of the same shape, and the fourth has the two exchanged. `False` is not `0`.
    assert calls[:4] == [calls[0]] * 4 and len(set(calls)) == 3
    assert len(search._answers) == 4


def test_facts_about_the_length_of_a_mask() -> None:
    # Issue #315: any fact about a mask's length raised ValueError, where 0.20.1 answered.
    mask = sr.Mask(("n",))
    k = mask.length
    turned = Chain(
        {"x": ("n", "d"), "w": ("c", "d")}, [Step("index", Ref("x"), mask), Step("matmul", Ref(0), Ref("w"))]
    )
    for facts in (None, sr.Facts().at_most(k, "n"), sr.Facts().at_least(k, 1)):
        found = sr.repair_graph(turned, facts=facts, expect=(k, "c"))
        assert [str(repair) for repair in found] == ["edge w -> node 1[1]: swapaxes(0, 1)"]


@pytest.mark.parametrize("make", [sr.sym, sr.fresh])
def test_a_guarded_repair_about_a_fresh_name_of_the_caller(make: Callable[[str], Any]) -> None:
    n = make("n")
    chain = Chain({"x": ("h", "c", "d")}, [Step("reshape", Ref("x"), (n, "d"))])
    found = sr.repair_graph(chain, allow_guarded=True, expect=(n, "d"))
    assert [(str(repair), repair.guard) for repair in found][:1] == [("no edit", sr.requires(chain).guard)]
    assert found[0].guard not in (TRUE, FALSE)


@pytest.mark.parametrize("length", [None, "k"])
def test_a_guarded_repair_where_a_fact_fixes_the_length_of_a_mask(length: str | None) -> None:
    mask = sr.Mask(("n",), length=length)
    k = mask.length
    turned = Chain(
        {"x": ("n", "d"), "w": ("c", "d")}, [Step("index", Ref("x"), mask), Step("matmul", Ref(0), Ref("w"))]
    )
    found = sr.repair_graph(turned, facts=sr.Facts().equal(k, 1), expect=(k, "c"), allow_guarded=True)
    assert [(str(repair), repair.guard) for repair in found] == [
        ("edge w -> node 1[1]: swapaxes(0, 1)", TRUE), ("no edit", compare("d", "==", "c")),
    ]


@pytest.mark.parametrize(("value", "size"), [(3, "m"), ("m", 3), ("c", 3)])
def test_a_guarded_repair_past_the_step_of_a_mask(value: int | str, size: int | str) -> None:
    # The walk starts at the `matmul`, where the mask's length is a size of an input.
    mask = sr.Mask(("n",))
    chain = Chain(
        {"x": ("n", "d"), "w": ("e", "h")}, [Step("index", Ref("x"), mask), Step("matmul", Ref(0), Ref("w"))]
    )
    facts = sr.Facts().equal(mask.length, value)
    found = sr.repair_graph(chain, facts=facts, expect=(size, "h"), allow_guarded=True)
    guard = all_of(compare("d", "==", "e"), compare("m" if value != "c" else "c", "==", 3))
    assert (str(found[0]), found[0].guard) == ("no edit", guard)
    assert sr.requires(chain, facts=facts, expect=(size, "h")).guard == guard


def test_a_guarded_repair_where_an_input_no_later_step_reads_names_the_size() -> None:
    k = (mask := sr.Mask(("n",))).length
    chain = Chain({"x": ("n", "d"), "y": (k, "d")}, [Step("index", Ref("x"), mask)])
    found = sr.repair_graph(chain, expect=(3, "d"), allow_guarded=True)
    assert [(str(repair), repair.guard) for repair in found] == [("no edit", compare(k, "==", 3))]


def test_guarded_repair_drops_guards_making_sizes_negative() -> None:
    # Issue #317: guards that make an input or step size negative raised ValueError or survived.
    chain = Chain({"x": ("n-1", "n")}, [Step("reduce", Ref("x"), axis=-1)])
    expected = [("no edit", "n == 1")]
    for kwargs in ({}, {"facts": sr.Facts().at_least("n", 1)}, {"allow_insert": False}):
        found = sr.repair_graph(chain, expect=(0,), allow_guarded=True, **kwargs)
        assert [(str(repair), str(repair.guard)) for repair in found] == expected
    for name in ("jax", "torch", "mlx"):
        found = sr.library(name).repair_graph(chain, expect=(0,), allow_guarded=True)
        assert [(str(repair), str(repair.guard)) for repair in found] == expected

    # A guard that relates two names without pinning either must also drop negative inputs.
    rel = Chain({"x": ("n-k-1", "n")}, [Step("reduce", Ref("x"), axis=-1)])
    found = sr.repair_graph(rel, expect=("k",), allow_guarded=True)
    for repair in found:
        known = repair.guard.facts_part(sr.Facts())
        for shape in (*repair.chain.inputs.values(), *repair.shapes.values()):
            for d in shape:
                if isinstance(d, sr.forms.PolyForm):
                    high = known.bounds(d)[1]
                    assert high is None or high >= 0, (repair, repair.guard, shape)


@pytest.mark.parametrize("step", [
    Step("reduce", Ref("x"), axis=-1),
    Step("reduce", Ref("x"), axis=0),
    Step("squeeze", Ref("x"), axis=-1),
    Step("squeeze", Ref("x"), axis=0),
    Step("expand_dims", Ref("x"), axis=0),
    Step("transpose", Ref("x")),
    Step("swapaxes", Ref("x"), 0, 1),
    Step("reshape", Ref("x"), (-1,)),
])
def test_one_step_guarded_repairs_with_difference_input_shapes_do_not_raise(step: Step) -> None:
    chain = Chain({"x": ("n-1", "n")}, [step])
    for expect in ((0,), (1,), ("n",), None):
        found = sr.repair_graph(chain, expect=expect, allow_guarded=True)
        for repair in found:
            known = repair.guard.facts_part(sr.Facts())
            for shape in (*repair.chain.inputs.values(), *repair.shapes.values()):
                for d in shape:
                    if isinstance(d, sr.forms.PolyForm):
                        high = known.bounds(d)[1]
                        assert high is None or high >= 0, (step, expect, repair, repair.guard, shape)


def test_repair_text_distinguishes_omitted_axis_from_none() -> None:
    # Issue #363: concatenate and stack default to axis=0, not axis=None.
    for kwargs, want in (
        ({}, "node 0 (concatenate): axis 0 -> 1"),
        ({"axis": 0}, "node 0 (concatenate): axis 0 -> 1"),
        ({"axis": None}, "node 0 (concatenate): axis None -> 1"),
    ):
        step = Step("concatenate", [Ref("x"), Ref("h")], **kwargs)
        chain = Chain({"x": (4, 2), "h": (4, 3)}, [step])
        assert str(sr.repair_graph(chain, expect=(4, 5))[0]) == want
    stack_chain = Chain({"x": (4, 2)}, [Step("stack", [Ref("x"), Ref("x")])])
    assert str(sr.repair_graph(stack_chain, expect=(4, 2, 2))[0]) == "node 0 (stack): axis 0 -> 1"


def test_repair_text_formats_index_keys_concisely() -> None:
    # Issue #363: Mask, IntArray, and symbolic slices must not leak PolyForm(terms=...).
    facts = sr.Facts().at_least("k", 1).at_most("k", "n")
    unnamed = sr.Mask(("n",))
    unnamed_len = sr.fmt(unnamed.length)
    cases = [
        (sr.Mask(("n",), "k"), ("k", "d"), "node 1 (index): key Mask((n,), k) -> (Mask((n,), k), None)"),
        (
            unnamed,
            (unnamed.length, "d"),
            f"node 1 (index): key Mask((n,), {unnamed_len}) -> (Mask((n,), {unnamed_len}), None)",
        ),
        (sr.IntArray(("k",)), ("k", "d"), "node 1 (index): key IntArray((k,)) -> (IntArray((k,)), None)"),
        (slice(0, sr.dim("k")), ("k", "d"), "node 1 (index): key 0:k -> (0:k, None)"),
        (slice(None, sr.dim("k"), 2), ("(k+1)//2", "d"), "node 1 (index): key :k:2 -> (:k:2, None)"),
    ]
    for key, expect, expected in cases:
        chain = Chain({"x": ("n", "d"), "y": ("n",)}, [
            Step("index", Ref("x"), key),
            Step("index", Ref("y"), key),
            Step("broadcast", Ref(0), Ref(1)),
        ])
        text = str(sr.repair_graph(chain, expect=expect, facts=facts)[0])
        assert "PolyForm(" not in text
        assert text == expected


def test_step_edit_formats_args_without_raw_reprs() -> None:
    a = sr.dims.sym("A")
    # reshape with PolyForm alongside -1, 1-tuple, list, Run, and ANY.
    reshape_edit = StepEdit(0, Step("reshape", Ref("x"), (a, -1)), Step("reshape", Ref("x"), (a,)))
    assert str(reshape_edit) == "node 0 (reshape): newshape (A, -1) -> (A,)"
    reshape_list_edit = StepEdit(0, Step("reshape", Ref("x"), [a, -1]), Step("reshape", Ref("x"), [sr.Run("R"), -1]))
    assert str(reshape_list_edit) == "node 0 (reshape): newshape [A, -1] -> [*R, -1]"
    reshape_any_edit = StepEdit(0, Step("reshape", Ref("x"), (sr.ANY, -1)), Step("reshape", Ref("x"), a))
    assert str(reshape_any_edit) == "node 0 (reshape): newshape (?, -1) -> A"

    # pad, repeat, and tile with PolyForm arguments.
    pad_edit = StepEdit(0, Step("pad", Ref("x"), ((a, 0),)), Step("pad", Ref("x"), ((a, 1),)))
    assert str(pad_edit) == "node 0 (pad): pad_width ((A, 0),) -> ((A, 1),)"
    repeat_edit = StepEdit(0, Step("repeat", Ref("x"), a), Step("repeat", Ref("x"), sr.dims.add(a, 1)))
    assert str(repeat_edit) == "node 0 (repeat): repeats A -> A+1"
    tile_edit = StepEdit(0, Step("tile", Ref("x"), (a,)), Step("tile", Ref("x"), (a, 2)))
    assert str(tile_edit) == "node 0 (tile): reps (A,) -> (A, 2)"

    # index with a list key containing PolyForm, Mask, IntArray, and slice.
    list_key_before = [a, sr.Mask(("n",), a), sr.IntArray((a,)), slice(0, a, 2)]
    list_key_after = [a, sr.Mask(("n",), a)]
    index_edit = StepEdit(0, Step("index", Ref("x"), list_key_before), Step("index", Ref("x"), list_key_after))
    assert str(index_edit) == (
        "node 0 (index): key [A, Mask((n,), A), IntArray((A,)), 0:A:2] -> [A, Mask((n,), A)]"
    )

    # Non-shape/key changed field uses _format_arg too.
    axis_edit = StepEdit(0, Step("reduce", Ref("x"), axis=a), Step("reduce", Ref("x"), axis=sr.ANY))
    assert str(axis_edit) == "node 0 (reduce): axis A -> ?"

    for edit in (reshape_edit, reshape_list_edit, reshape_any_edit, pad_edit, repeat_edit, tile_edit, index_edit,
                 axis_edit):
        text = str(edit)
        assert "PolyForm(" not in text
        assert "Run(" not in text
        assert "AnyDim" not in text


def test_noop_edits_marked_and_described() -> None:
    # Issue #372: edits rewriting swapaxes/transpose/moveaxis to identity set no_op=True.
    single_chains = [
        (Chain({"x": ("N", "K")}, [Step("swapaxes", Ref("x"), 0, 1)]), ("N", "K")),
        (Chain({"x": ("N", "K")}, [Step("transpose", Ref("x"), (1, 0))]), ("N", "K")),
        (Chain({"x": ("N", "K")}, [Step("moveaxis", Ref("x"), 0, 1)]), ("N", "K")),
    ]
    for chain, expect in single_chains:
        found = sr.repair_graph(chain, expect=expect, max_edits=2)
        first = found[0]
        assert len(first.edits) == 1 and isinstance(first.edits[0], StepEdit)
        assert first.edits[0].no_op is True
        assert "(no-op; remove step)" in str(first)
        assert pickle.loads(pickle.dumps(first)) == first
        assert copy.deepcopy(first) == first

    two_edits = Chain(
        {"x": ("N", "K"), "s": ("N",)},
        [Step("transpose", Ref("x"), (1, 0)), Step("broadcast", Ref(0), Ref("s"))],
    )
    found = sr.repair_graph(two_edits, expect=("N", "K"), max_edits=2)
    step_repairs = [r for r in found if any(isinstance(e, StepEdit) for e in r.edits)]
    assert step_repairs
    for repair in step_repairs:
        step_edit = next(e for e in repair.edits if isinstance(e, StepEdit))
        assert step_edit.no_op is True
        assert "(no-op; remove step)" in str(repair)

    # Real edits remain no_op=False and keep the plain string format.
    real = sr.repair_graph(
        Chain({"x": ("N", "K")}, [Step("transpose", Ref("x"), (0, 1))]),
        expect=("K", "N"),
    )[0]
    assert isinstance(real.edits[0], StepEdit)
    assert real.edits[0].no_op is False
    assert "no-op" not in str(real)

    # 3-arg StepEdit defaults no_op to False and participates in equality.
    before = Step("swapaxes", Ref("x"), 0, 1)
    after = Step("swapaxes", Ref("x"), 0, 0)
    plain = StepEdit(0, before, after)
    flagged = StepEdit(0, before, after, no_op=True)
    assert plain.no_op is False
    assert flagged.no_op is True
    assert plain != flagged
    assert "no_op=" not in repr(plain)
    assert repr(flagged).endswith(", no_op=True)")


@pytest.mark.parametrize(("shape", "step", "expected"), [
    (("N", "K"), Step("swapaxes", Ref("x"), 0, 0), True),
    (("N", "K"), Step("swapaxes", Ref("x"), -2, 0), True),
    (("N", "K"), Step("swapaxes", Ref("x"), -1, 1), True),
    ((3, 3), Step("swapaxes", Ref("x"), 0, 1), False),
    (("N", "K"), Step("swapaxes", Ref("x"), -1, 0), False),
    (("N", "K"), Step("moveaxis", Ref("x"), 0, 0), True),
    (("N", "K"), Step("moveaxis", Ref("x"), 0, -2), True),
    (("A", "B", "C"), Step("moveaxis", Ref("x"), (0, 1), (-3, -2)), True),
    (("A", "B", "C"), Step("moveaxis", Ref("x"), (0, 2), (0, 2)), True),
    (("N", "K"), Step("moveaxis", Ref("x"), (0, 1), (1, 0)), False),
    (("N", "K"), Step("moveaxis", Ref("x"), 0, 1), False),
    (("N", "K"), Step("transpose", Ref("x"), (0, 1)), True),
    (("N", "K"), Step("transpose", Ref("x"), (-2, -1)), True),
    ((3, 3), Step("transpose", Ref("x"), (1, 0)), False),
    (("N", "K"), Step("transpose", Ref("x"), None), False),
    (("N", "K"), Step("transpose", Ref("x")), False),
    (("N",), Step("transpose", Ref("x"), None), True),
    (("N",), Step("transpose", Ref("x")), True),
    ((), Step("transpose", Ref("x"), None), True),
    ((), Step("transpose", Ref("x")), True),
    ((), Step("transpose", Ref("x"), ()), True),
    (("*S", "D", "T"), Step("swapaxes", Ref("x"), -1, -1), False),
    (("N", "K"), Step("reshape", Ref("x"), ("N", "K")), False),
    (("N", "K"), Step("reduce", Ref("x"), axis=0), False),
])
def test_is_no_op_step(shape: sr.Shape, step: Step, expected: bool) -> None:
    assert graph._is_no_op_step(step, {"x": sr.dims.as_shape(shape)}) is expected


@pytest.mark.parametrize(("step", "expect"), [
    (Step("swapaxes", Ref("x"), -1, 0), ("N", "K")),
    (Step("moveaxis", Ref("x"), -1, 0), ("N", "K")),
])
def test_noop_edits_with_negative_axes(step: Step, expect: sr.Shape) -> None:
    repair = sr.repair_graph(Chain({"x": expect}, [step]), expect=expect)[0]
    assert isinstance(repair.edits[0], StepEdit)
    assert repair.edits[0].no_op is True
    assert "(no-op; remove step)" in str(repair)


@pytest.mark.parametrize("bad_name", ["\x000", "\x00\x00s:0"])
@pytest.mark.parametrize("allow_guarded", [False, True])
def test_repair_graph_null_byte_step_input_names_do_not_collide(bad_name: str, allow_guarded: bool) -> None:
    """User input names starting with null bytes must not collide with internal step sentinels."""
    chain = Chain({bad_name: (2, 3), "x": (5, 7), "m": ("K",)}, [
        Step("transpose", Ref("x")),
        Step("broadcast", Ref(0), Ref("m")),
        Step("broadcast", Ref(1), Ref(bad_name)),
    ])
    assert sr.repair_graph(chain, allow_guarded=allow_guarded) == ()


@pytest.mark.parametrize("bad_name", ["\x000", "\x00\x00s:0"])
def test_repair_graph_null_byte_step_input_names_preserve_valid_guarded_repair(bad_name: str) -> None:
    """Valid guarded chains with null-byte input names keep each input's own shape."""
    chain = Chain({bad_name: (2, 3), "x": (3, 2), "m": ("K",)}, [
        Step("transpose", Ref("x")),
        Step("broadcast", Ref(0), Ref("m")),
        Step("broadcast", Ref(1), Ref(bad_name)),
    ])
    found = sr.repair_graph(chain, allow_guarded=True)
    assert found
    assert found[0].edits == ()
    assert found[0].shapes[bad_name] == (2, 3)
    assert found[0].shapes[0] == (2, 3)
    assert found[0].result == (2, 3)
    assert found[0].guard.holds({"K": 1}) and found[0].guard.holds({"K": 3}) and not found[0].guard.holds({"K": 2})


@pytest.mark.parametrize("fed_name", ["\x00'x' as (2, 3)", "\x00f:'x' as (2, 3)", "\x00\x00f:'x' as (2, 3)"])
@pytest.mark.parametrize("allow_guarded", [False, True])
def test_repair_graph_fed_sentinel_like_input_names_do_not_collide(fed_name: str, allow_guarded: bool) -> None:
    """User input names shaped like `_Fed` sentinels must not collide with adapter edges."""
    incompatible = Chain({fed_name: (5, 7), "x": (3, 2), "y": (2, 3)}, [
        Step("broadcast", Ref("x"), Ref("y")),
        Step("broadcast", Ref(0), Ref(fed_name)),
    ])
    assert sr.repair_graph(incompatible, allow_guarded=allow_guarded) == ()

    compatible = Chain({fed_name: (1, 3), "x": (3, 2)}, [
        Step("broadcast", Ref("x"), Ref(fed_name)),
    ])
    found = sr.repair_graph(compatible, expect=(2, 3), allow_guarded=allow_guarded)
    assert found
    assert any(isinstance(e, EdgeEdit) for e in found[0].edits)
    assert found[0].shapes[fed_name] == (1, 3)
    assert found[0].shapes["x"] == (3, 2)
    assert found[0].result == (2, 3)


def test_repair_graph_fed_and_step_sentinels_coexist_with_guarded_inputs() -> None:
    """Both `_Fed`-shaped and step-ref-shaped null-byte inputs remain isolated under `allow_guarded=True`."""
    fed_name = "\x00f:'x' as (2, 3)"
    step_name = "\x00s:0"
    chain = Chain({fed_name: (1, 3), step_name: (2, 1), "x": (3, 2), "m": ("K",)}, [
        Step("broadcast", Ref("x"), Ref(fed_name)),
        Step("broadcast", Ref(0), Ref(step_name)),
        Step("broadcast", Ref(1), Ref("m")),
    ])
    found = sr.repair_graph(chain, expect=(2, 3), allow_guarded=True)
    assert found
    assert found[0].shapes[fed_name] == (1, 3)
    assert found[0].shapes[step_name] == (2, 1)
    assert found[0].shapes["x"] == (3, 2)
    assert found[0].result == (2, 3)


def test_non_tuple_reshape_prefers_same_tuple_and_preserves_axes() -> None:
    """A non-tuple `reshape` shape ranks the same shape as a tuple first and never puts `(m, n)` before `(n, m)`."""
    strict = sr.library("array-api-strict")

    list_chain = Chain({"x": ("n", "m")}, [Step("reshape", Ref("x"), ["n", 1, "m"])])
    list_repairs = strict.repair_graph(list_chain)
    list_results = [sr.fmt_shape(r.result) for r in list_repairs]
    assert isinstance(list_repairs[0].edits[0], StepEdit)
    assert list_repairs[0].edits[0].after == Step("reshape", Ref("x"), ("n", 1, "m"))
    assert str(list_repairs[0]) == "node 0 (reshape): newshape [n, 1, m] -> (n, 1, m)"
    assert list_results[0] == "(n, 1, m)"
    assert "(n, m)" in list_results
    # Sizes that fit are kept in their order.
    assert "(m, n)" not in list_results

    hole_chain = Chain({"x": ("n", "m")}, [Step("reshape", Ref("x"), [-1, "m"])])
    hole_repairs = strict.repair_graph(hole_chain)
    hole_results = [sr.fmt_shape(r.result) for r in hole_repairs]
    assert isinstance(hole_repairs[0].edits[0], StepEdit)
    assert hole_repairs[0].edits[0].after == Step("reshape", Ref("x"), sr.shape("n", "m"))
    assert hole_results[0] == "(n, m)"
    assert hole_results.index("(n, m)") < hole_results.index("(m, n)")

    hole_positive = strict.repair_graph(hole_chain, facts=sr.Facts().at_least("m", 1))
    hole_positive_results = [sr.fmt_shape(r.result) for r in hole_positive]
    assert isinstance(hole_positive[0].edits[0], StepEdit)
    assert hole_positive[0].edits[0].after == Step("reshape", Ref("x"), (-1, "m"))
    assert hole_positive_results[0] == "(n, m)"
    assert hole_positive_results.index("(n, m)") < hole_positive_results.index("(m, n)")

    hole_lit_chain = Chain({"x": ("n", 3)}, [Step("reshape", Ref("x"), [-1, 3])])
    hole_lit = strict.repair_graph(hole_lit_chain)
    hole_lit_results = [sr.fmt_shape(r.result) for r in hole_lit]
    assert isinstance(hole_lit[0].edits[0], StepEdit)
    assert hole_lit[0].edits[0].after == Step("reshape", Ref("x"), (-1, 3))
    assert hole_lit_results[0] == "(n, 3)"
    assert hole_lit_results.index("(n, 3)") < hole_lit_results.index("(3, n)")

    hole_unit_chain = Chain({"x": ("n", "m")}, [Step("reshape", Ref("x"), [-1, 1, "m"])])
    hole_unit = strict.repair_graph(hole_unit_chain)
    assert sr.fmt_shape(hole_unit[0].result) == "(n, 1, m)"
    hole_unit_pos = strict.repair_graph(hole_unit_chain, facts=sr.Facts().at_least("m", 1))
    assert isinstance(hole_unit_pos[0].edits[0], StepEdit)
    assert hole_unit_pos[0].edits[0].after == Step("reshape", Ref("x"), (-1, 1, "m"))
    assert sr.fmt_shape(hole_unit_pos[0].result) == "(n, 1, m)"

    int_chain = Chain({"x": ("n", "m")}, [Step("reshape", Ref("x"), -1)])
    for lib_name in ("array-api-strict", "torch", "mlx"):
        int_repairs = sr.library(lib_name).repair_graph(int_chain)
        int_results = [sr.fmt_shape(r.result) for r in int_repairs]
        assert isinstance(int_repairs[0].edits[0], StepEdit), lib_name
        assert int_repairs[0].edits[0].after == Step("reshape", Ref("x"), (-1,)), lib_name
        assert int_results[0] == "(m*n,)", lib_name
        assert int_results.index("(n, m)") < int_results.index("(m, n)"), lib_name

    six_chain = Chain({"x": (2, 3)}, [Step("reshape", Ref("x"), 6)])
    for lib_name in ("array-api-strict", "torch", "mlx"):
        six_repairs = sr.library(lib_name).repair_graph(six_chain)
        six_results = [sr.fmt_shape(r.result) for r in six_repairs]
        assert isinstance(six_repairs[0].edits[0], StepEdit), lib_name
        assert six_repairs[0].edits[0].after == Step("reshape", Ref("x"), (6,)), lib_name
        assert six_results[0] == "(6,)", lib_name
        assert six_results.index("(2, 3)") < six_results.index("(3, 2)"), lib_name

    swapped_list_chain = Chain({"x": ("n", "m")}, [Step("reshape", Ref("x"), ["m", "n"])])
    swapped_list = strict.repair_graph(swapped_list_chain)
    assert isinstance(swapped_list[0].edits[0], StepEdit)
    assert swapped_list[0].edits[0].after == Step("reshape", Ref("x"), ("m", "n"))
    assert sr.fmt_shape(swapped_list[0].result) == "(m, n)"

    for scalar_input in ((), (1,)):
        empty_list = strict.repair_graph(Chain({"x": scalar_input}, [Step("reshape", Ref("x"), [])]))
        assert isinstance(empty_list[0].edits[0], StepEdit)
        assert empty_list[0].edits[0].after == Step("reshape", Ref("x"), ())
        assert empty_list[0].result == ()


def test_reshape_repair_order_keeps_input_axes_before_mixing() -> None:
    """For an invalid tuple reshape on `(n, m)`, `(n, m)` ranks before axis-mixing `(m, n)`."""
    chain = Chain({"x": ("n", "m")}, [Step("reshape", Ref("x"), ("a", "b"))])
    found = sr.repair_graph(chain)
    results = [sr.fmt_shape(r.result) for r in found]
    assert results.index("(n, m)") < results.index("(m, n)")


def test_non_tuple_reshape_allow_guarded_keeps_plain_repairs_first() -> None:
    """With `allow_guarded=True`, plain repairs stay at the front in the same order."""
    strict = sr.library("array-api-strict")
    for shape in (["n", 1, "m"], [-1, "m"], -1):
        chain = Chain({"x": ("n", "m")}, [Step("reshape", Ref("x"), shape)])
        plain = strict.repair_graph(chain)
        guarded = strict.repair_graph(chain, allow_guarded=True)
        assert [str(r) for r in guarded[:len(plain)]] == [str(r) for r in plain]
        assert [sr.fmt_shape(r.result) for r in guarded[:len(plain)]] == [sr.fmt_shape(r.result) for r in plain]


def test_guarded_repair_on_8_layer_free_name_mlp_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #436: an 8-layer MLP with free names skips redundant SMT work and caps implication cases."""
    from shaperules import _smt

    inputs: dict[str, tuple[str, ...]] = {"x": ("b", "t", "d0")}
    steps: list[Step] = []
    last = Ref("x")
    for i in range(8):
        inputs[f"w{i}"], inputs[f"bias{i}"] = (f"a{i}", f"c{i}"), (f"e{i}",)
        steps.append(Step("matmul", last, Ref(f"w{i}")))
        steps.append(Step("broadcast", Ref(2 * i), Ref(f"bias{i}")))
        last = Ref(2 * i + 1)
    chain = Chain(inputs, steps)

    unique_calls = 0
    orig_unique = _smt.unique_from_stated

    def count_unique(*args: Any, **kwargs: Any) -> Any:
        nonlocal unique_calls
        unique_calls += 1
        return orig_unique(*args, **kwargs)

    way_calls = 0
    orig_way = graph._way_implies

    def count_way(
        when: Condition,
        way: Condition,
        guards: Sequence[Condition],
        where: Callable[[Condition], sr.Facts | None],
        *,
        budget: list[int] | None = None,
    ) -> bool:
        nonlocal way_calls
        before = None if budget is None else budget[0]
        res = orig_way(when, way, guards, where, budget=budget)
        if before is not None and budget is not None and budget[0] < before:
            way_calls += 1
        return res

    monkeypatch.setattr(_smt, "unique_from_stated", count_unique)
    monkeypatch.setattr(graph, "_way_implies", count_way)

    made, found = contexts(monkeypatch, lambda: sr.repair_graph(chain, allow_guarded=True))
    assert len(found) == 64
    assert str(found[0]) == "no edit"
    assert unique_calls == 0
    assert way_calls <= graph._MAX_IMPLIES_CASES
    assert made <= 50


def test_implies_early_out_budget_and_where_light(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_implies` skips empty guards, preserves syntactic hits at zero budget, and uses `where_light`."""
    from shaperules import _smt

    known = _Known(sr.Facts())
    a_eq_1 = compare("A", "==", 1)
    b_eq_2 = compare("B", "==", 2)
    c_eq_3 = compare("C", "==", 3)
    when = all_of(a_eq_1, any_of(b_eq_2, c_eq_3))

    def fail_cases_of(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_cases_of should not be called when guards are empty or budget is spent")

    monkeypatch.setattr(graph, "_cases_of", fail_cases_of)
    assert not _implies(when, (), known, budget=[10])
    assert not _implies(when, (a_eq_1,), known, budget=[0])
    monkeypatch.undo()

    # Syntactic match consumes no budget.
    budget = [1]
    assert _implies(when, (a_eq_1,), known, budget=budget)
    assert budget == [1]

    # Non-syntactic check spends budget and returns False once exhausted.
    budget = [1]
    assert not _implies(when, (compare("A", "<=", 2),), known, budget=budget)
    assert budget == [0]
    assert not _implies(all_of(compare("A", "<=", 2), b_eq_2), (compare("A", "<=", 2),), known, budget=budget)

    # `_Known.where_light` skips `_smt.unique_from_stated` and does not pollute `_Known._held`.
    unique_calls = 0
    orig_unique = _smt.unique_from_stated

    def count_unique(*args: Any, **kwargs: Any) -> Any:
        nonlocal unique_calls
        unique_calls += 1
        return orig_unique(*args, **kwargs)

    monkeypatch.setattr(_smt, "unique_from_stated", count_unique)
    multi_eq = all_of(compare("a", "==", "b + 1"), compare("a", "==", "2*b"))
    fresh_known = _Known(sr.Facts())
    light = fresh_known.where_light(multi_eq)
    assert light is not None
    assert unique_calls == 0
    assert multi_eq not in fresh_known._held

    full = fresh_known.where(multi_eq)
    assert full is not None
    assert unique_calls > 0
    assert fresh_known.where_light(multi_eq) is full


def test_fresh_stride_name_does_not_collide_with_unknown_layout_strides() -> None:
    """A caller fact relating `stride#1` and `stride#2` must not prove a view for an unknown layout (#438)."""
    from shaperules import forms

    base_facts = sr.Facts().at_least("n", 1).at_least("a", 2).at_least("b", 2).at_least("c", 2)
    chain = Chain(
        {"w": ("n",), "y": ("a", "b*c")},
        [
            Step("index", Ref("w"), sr.IntArray(("a", "b", "c"))),
            Step("concatenate", [Ref(0), Ref("y")], axis=0),
        ],
    )
    s1, s2 = sr.fresh("stride"), sr.fresh("stride")
    for known in (
        base_facts.equal(s1, sr.dims.mul(sr.dim("c"), s2)),
        base_facts.equal(forms.atom("stride#1"), sr.dims.mul(sr.dim("c"), forms.atom("stride#2"))),
        base_facts.equal(forms.atom("stride#0"), sr.dims.mul(sr.dim("b"), forms.atom("stride#1"))),
    ):
        found = [r for r in sr.repair_graph(chain, facts=known) if str(r).endswith("reshape((a, b*c))")]
        assert found
        for repair in found:
            assert isinstance(repair.edits[0], EdgeEdit)
            assert isinstance(repair.edits[0].adapter.view, sr.Unknown)


def test_format_shape_arg_leaves_negative_reshape_dims_unquoted() -> None:
    """Issue #465 part 4: reshape targets with `-1` format without quotes around symbolic names."""
    chain = Chain({"x": ("b", "t", "d")}, [Step("reshape", Ref("x"), ("b", -1))])
    assert str(sr.repair_graph(chain, expect=("b", "d", "t"))[0]) == "node 0 (reshape): newshape (b, -1) -> (b, d, t)"
    for raw, want in (
        (("b", -1), "(b, -1)"),
        (["b", -1], "[b, -1]"),
        ((-1,), "(-1,)"),
        ([-1], "[-1]"),
        (("b", "2*d", -1), "(b, 2*d, -1)"),
        (("b", -2), "(b, -2)"),
        (("b", "bad@dim", -1), "(b, 'bad@dim', -1)"),
        (("b", "-1"), "(b, '-1')"),
        (("b", True, -1), "(b, True, -1)"),
        (("b", None, -1), "(b, None, -1)"),
    ):
        assert graph._format_shape_arg(raw) == want


def test_read_field_uses_non_none_axis_and_axes_defaults() -> None:
    """Issue #465 part 4: omitted `axis`/`axes` report rule defaults while explicit `None` stays `None`."""
    vecdot_chain = Chain({"a": (3, 5), "b": (3, 5)}, [Step("vecdot", Ref("a"), Ref("b"))])
    assert str(sr.repair_graph(vecdot_chain, expect=(5,))[0]) == "node 0 (vecdot): axis -1 -> 0"
    explicit_neg = Chain({"a": (3, 5), "b": (3, 5)}, [Step("vecdot", Ref("a"), Ref("b"), axis=-1)])
    assert str(sr.repair_graph(explicit_neg, expect=(5,))[0]) == "node 0 (vecdot): axis -1 -> -2"
    explicit_none = Chain({"a": (3, 5), "b": (3, 5)}, [Step("vecdot", Ref("a"), Ref("b"), axis=None)])
    assert str(sr.repair_graph(explicit_none, expect=(5,))[0]) == "node 0 (vecdot): axis None -> 0"

    assert _changed_fields(
        Step("vecdot", Ref("a"), Ref("b")), Step("vecdot", Ref("a"), Ref("b"), axis=-1)
    ) == []
    assert _changed_fields(
        Step("tensordot", Ref("a"), Ref("b")), Step("tensordot", Ref("a"), Ref("b"), axes=2)
    ) == []
    td_default = _bind_step(Step("tensordot", Ref("a"), Ref("b")))
    td_none = _bind_step(Step("tensordot", Ref("a"), Ref("b"), axes=None))
    assert td_default is not None and td_default.effective["axes"] == 2 and "axes" not in td_default.explicit
    assert td_none is not None and td_none.effective["axes"] is None and td_none.explicit["axes"] is None
    for rule, field, default in (
        ("concatenate", "axis", 0),
        ("stack", "axis", 0),
        ("vecdot", "axis", -1),
        ("argpartition", "axis", -1),
        ("partition", "axis", -1),
        ("diff", "axis", -1),
        ("tensordot", "axes", 2),
    ):
        args: tuple[Any, ...] = ([Ref("a"), Ref("b")],) if rule in ("concatenate", "stack") else (
            (Ref("a"), 0) if rule in ("argpartition", "partition") else (
                (Ref("a"),) if rule == "diff" else (Ref("a"), Ref("b"))
            )
        )
        omitted = _bind_step(Step(rule, *args))
        explicit = _bind_step(Step(rule, *args, **{field: None}))
        assert omitted is not None and omitted.effective[field] == default and field not in omitted.explicit
        assert explicit is not None and explicit.effective[field] is None and explicit.explicit[field] is None
    red = _bind_step(Step("reduce", Ref("a")))
    assert red is not None and red.effective["axis"] is None and red.effective["keepdims"] is False
    assert "axis" not in red.explicit and "keepdims" not in red.explicit


def test_tensordot_distance_prefers_count_matching_user_style() -> None:
    """Issue #465 part 4: `tensordot` prefers `axes=1` over `axes=([1], [0])` unless user passed sequences."""
    chain = Chain({"a": ("N", "D"), "b": ("D", "K")}, [Step("tensordot", Ref("a"), Ref("b"), axes=2)])
    assert str(sr.repair_graph(chain, expect=("N", "K"))[0]) == "node 0 (tensordot): axes 2 -> 1"
    omitted = Chain({"a": ("N", "D"), "b": ("D", "K")}, [Step("tensordot", Ref("a"), Ref("b"))])
    assert str(sr.repair_graph(omitted, expect=("N", "K"))[0]) == "node 0 (tensordot): axes 2 -> 1"

    a, b = Ref("a"), Ref("b")
    as_count = Step("tensordot", a, b, axes=1)
    as_lists = Step("tensordot", a, b, axes=([1], [0]))
    for written in (Step("tensordot", a, b, axes=2), Step("tensordot", a, b), Step("tensordot", a, b, axes=None)):
        assert graph._distance([(written, as_count)]) < graph._distance([(written, as_lists)])
    seq_written = Step("tensordot", a, b, axes=([0, 1], [0, 1]))
    assert graph._distance([(seq_written, as_lists)]) < graph._distance([(seq_written, as_count)])


def test_repair_order_prefers_fewer_adapters_with_max_edits_2() -> None:
    """Issue #465 part 4: one StepEdit plus one EdgeEdit sorts before two EdgeEdits."""
    chain = Chain(
        {"x": ("B", "D", "T"), "w": ("K", "D")},
        [Step("transpose", Ref("x"), (0, 1, 2)), Step("matmul", Ref(0), Ref("w"))],
    )
    found = sr.repair_graph(chain, expect=("B", "T", "K"), max_edits=2)
    counts = [sum(isinstance(edit, EdgeEdit) for edit in repair.edits) for repair in found]
    assert 1 in counts and 2 in counts
    assert counts == sorted(counts)
    assert str(found[0]) == "node 0 (transpose): axes (0, 1, 2) -> (0, 2, 1); edge w -> node 1[1]: swapaxes(0, 1)"

    mix_chain = Chain(
        {"x": ("B", "T", "D"), "w": ("K", "D")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    mix_found = sr.repair_graph(mix_chain, expect=("B", "T", "K"), max_edits=2)
    mix_counts = [sum(isinstance(edit, EdgeEdit) for edit in repair.edits) for repair in mix_found]
    assert 1 in mix_counts and 2 in mix_counts
    assert mix_counts == sorted(mix_counts)


def test_issue_465_cross_part_repairs() -> None:
    """Combined regression tests across demand, step-edits, adapters, and graph fixes for issue #465."""
    # Part 1: reshape followed by transpose and matmul keeps the reshape edit first.
    split = Step("reshape", Ref("q"), ("B", "H", "T", "D"))
    turn = Step("transpose", Ref(0), (0, 2, 1, 3))
    alone = Chain({"q": ("B", "T", "H*D")}, [split, turn])
    full = Chain({"q": ("B", "T", "H*D"), "k": ("B", "H", "D", "S")}, [split, turn, Step("matmul", Ref(1), Ref("k"))])
    assert str(sr.repair_graph(alone, expect=("B", "H", "T", "D"))[0]) == (
        "node 0 (reshape): newshape (B, H, T, D) -> (B, T, H, D)"
    )
    assert str(sr.repair_graph(full, expect=("B", "H", "T", "S"))[0]) == (
        "node 0 (reshape): newshape (B, H, T, D) -> (B, T, H, D)"
    )

    # Part 2 + Part 4: tensordot positional/keyword/omitted axes and named vecdot operands.
    ab = {"a": ("N", "D"), "b": ("D", "K")}
    for step in (
        Step("tensordot", Ref("a"), Ref("b"), 2),
        Step("tensordot", Ref("a"), Ref("b"), axes=2),
        Step("tensordot", Ref("a"), Ref("b")),
    ):
        assert _texts(sr.repair_graph(Chain(ab, [step]), expect=("N", "K"))) == ["node 0 (tensordot): axes 2 -> 1"]
    vec = Chain({"a": (3, 5), "b": (3, 5)}, [Step("vecdot", a=Ref("a"), b=Ref("b"))])
    assert _texts(sr.repair_graph(vec, expect=(5,))) == ["node 0 (vecdot): axis -1 -> 0"]

    # Part 2: broadcast_to followed by matmul returns both (1, Q, D) and (B, Q, D).
    bcast = Chain(
        {"q": ("Q", "D"), "k": ("B", "D", "S")},
        [Step("broadcast_to", Ref("q"), ("Q", "B", "D")), Step("matmul", Ref(0), Ref("k"))],
    )
    assert _texts(sr.repair_graph(bcast, expect=("B", "Q", "S"))) == [
        "node 0 (broadcast_to): target (Q, B, D) -> (B, Q, D)",
        "node 0 (broadcast_to): target (Q, B, D) -> (Q, D)",
        "node 0 (broadcast_to): target (Q, B, D) -> (1, Q, D)",
    ]

    # Part 3 + Part 4: repair_graph proposes non-mixing EdgeEdits for multiple_of splits and zero-sized axes.
    div = Chain({"x": ("B", "T", "C")}, [Step("broadcast", Ref("x"))])
    div_repairs = sr.repair_graph(div, expect=("B", 8, "T", "C//8"), facts=sr.Facts().multiple_of("C", 8))
    div_edges = [edit for edit in div_repairs[0].edits if isinstance(edit, EdgeEdit)]
    assert len(div_edges) == 1 and div_edges[0].adapter.mixes_axes is False
    zero = Chain({"x": (0, 3, 4)}, [Step("broadcast", Ref("x"))])
    zero_repairs = sr.repair_graph(zero, expect=(0, 4, 3))
    zero_edges = [edit for edit in zero_repairs[0].edits if isinstance(edit, EdgeEdit)]
    assert len(zero_edges) == 1 and zero_edges[0].adapter.mixes_axes is False


@pytest.mark.parametrize("turn", [
    Step("transpose", Ref(0), (0, 2, 1, 3)), Step("swapaxes", Ref(0), 1, 2), Step("moveaxis", Ref(0), 1, 2),
], ids=lambda step: str(step.rule))
def test_a_wrong_reshape_before_a_step_that_reorders_axes_is_mended(turn: Step) -> None:
    """Issue #517: the batch axes that `matmul` leaves open do not hide the last sizes it asks for."""
    split = Step("reshape", Ref("q"), ("B", "T", "H"))
    chain = Chain({"q": ("B", "T", "H*D"), "k": ("B", "H", "D", "S")}, [split, turn, Step("matmul", Ref(1), Ref("k"))])
    assert _texts(sr.repair_graph(chain, expect=("B", "H", "T", "S"))) == [
        "node 0 (reshape): newshape (B, T, H) -> (B, T, H, D)"
    ]


@pytest.mark.parametrize(("step", "expect"), [
    (Step("index", Ref(0), (slice(None), 0)), ("B", "H", "S")),
    (Step("index", Ref(0), (slice(None), np.int64(-1))), ("B", "H", "S")),
    (Step("index", Ref(0), (slice(None), slice(0, np.int64(1)))), ("B", 1, "H", "S")),
    (Step("expand_dims", Ref(0), 1), ("B", 1, "T", "H", "S")),
    (Step("repeat", Ref(0), 2, axis=1), ("B", "2*T", "H", "S")),
    (Step("diff", Ref(0), 1, 1), ("B", "T-1", "H", "S")),
], ids=lambda value: str(value.rule) if isinstance(value, Step) else "")
def test_a_wrong_reshape_before_a_step_on_one_axis_is_mended(step: Step, expect: Any) -> None:
    split = Step("reshape", Ref("q"), ("B", "T", "H"))
    chain = Chain({"q": ("B", "T", "H*D"), "w": ("D", "S")}, [split, step, Step("matmul", Ref(1), Ref("w"))])
    found = sr.repair_graph(chain, expect=expect, facts=sr.Facts().at_least("T", 1))
    assert str(found[0]) == "node 0 (reshape): newshape (B, T, H) -> (B, T, H, D)"


@pytest.mark.parametrize("late", [Step("index", Ref(2), (slice(None), 0)), Step("diff", Ref(2), 1, 1)], ids=repr)
def test_ranks_that_the_other_operands_rule_out_crowd_out_no_repair(late: Step) -> None:
    """Of the ranks an open demand names, only the one of the arrays joined is solved for, so no edit is cut off."""
    x, y, z = ("H+1", "B*T", "B"), ("C", "M", "H+1", "B*T", "B"), ("C", "M+1", "H+1", "M", "B")
    chain = Chain({"x": x, "y": y, "z": z}, [
        Step("broadcast_to", Ref("x"), (1, 1, *x)),
        Step("concatenate", [Ref(0), Ref("y")], axis=1),
        Step("concatenate", [Ref(1), Ref("z")], axis=3),
        late,
        Step("reshape", Ref(3), (-1,)),
    ])
    assert "node 0 (broadcast_to): target (1, 1, H+1, B*T, B) -> (C, 1, H+1, B*T, B)" in _texts(
        sr.repair_graph(chain, allow_insert=False)
    )


def test_repair_graph_preserves_repeat_open_region_guard() -> None:
    chain = Chain({"x": ("n", "d")}, [Step("repeat", Ref("x"), "m-k", axis=0)])
    assert sr.repair_graph(chain) == ()
    guarded = sr.repair_graph(chain, allow_guarded=True)
    assert guarded
    for repair in guarded:
        assert str(repair.guard) == "-k+m >= 0"
        assert repair.guard.holds({"m": 3, "k": 3}) is True
        assert repair.guard.holds({"m": 2, "k": 3}) is False


def _transformer_block(bug: str) -> Chain:
    """A 27-step Pre-LN transformer block with a configurable shape bug."""
    steps = [
        Step("reduce_shape", "mean", Ref("x"), axis=-1, keepdims=True),
        Step("broadcast", Ref("x"), Ref(0)),
        Step("broadcast", Ref(1), Ref("g1"), Ref("b1")),
        Step("matmul", Ref(2), Ref("wq")),
        Step("matmul", Ref(2), Ref("wk")),
        Step("matmul", Ref(2), Ref("wv")),
        Step("reshape", Ref(3), ("B", "T", "H", "D")),
        Step("transpose", Ref(6), (0, 2, 1, 3)),
        Step("reshape", Ref(4), ("B", "T", "H", "D")),
        Step("transpose", Ref(8), (0, 1, 2, 3) if bug in ("attn", "two") else (0, 2, 1, 3)),
        Step("reshape", Ref(5), ("B", "T", "H", "D")),
        Step("transpose", Ref(10), (0, 2, 1, 3)),
        Step("swapaxes", Ref(9), -1, -2),
        Step("matmul", Ref(7), Ref(12)),
        Step("broadcast", Ref(13), Ref("mask")),
        Step("matmul", Ref(14), Ref(11)),
        Step("transpose", Ref(15), (0, 2, 1, 3)),
        Step("reshape", Ref(16), ("B", "T", _HD)),
        Step("matmul", Ref(17), Ref("wo")),
        Step("broadcast", Ref(18), Ref("x")),
        Step("reduce_shape", "mean", Ref(19), axis=-1, keepdims=(bug not in ("ln2", "two"))),
        Step("broadcast", Ref(19), Ref(20)),
        Step("broadcast", Ref(21), Ref("g2"), Ref("b2")),
        Step("matmul", Ref(22), Ref("w1")),
        Step("broadcast", Ref(23), Ref(23)),
        Step("matmul", Ref(24), Ref("w2")),
        Step("broadcast", Ref(25), Ref(19)),
    ]
    w2_shape = (_HD, "4*H*D") if bug == "w2" else ("4*H*D", _HD)
    return Chain(
        {
            "x": ("B", "T", _HD),
            "g1": (_HD,),
            "b1": (_HD,),
            **dict.fromkeys(("wq", "wk", "wv", "wo"), (_HD, _HD)),
            "mask": ("T", "T"),
            "g2": (_HD,),
            "b2": (_HD,),
            "w1": (_HD, "4*H*D"),
            "w2": w2_shape,
        },
        steps,
    )


@pytest.mark.parametrize(("bug", "top_edit", "max_expansions"), [
    ("attn", "node 9 (transpose): axes (0, 1, 2, 3) -> (0, 2, 1, 3)", 250),
    ("ln2", "node 20 (reduce_shape): keepdims False -> True", 150),
    ("w2", "edge w2 -> node 25[1]: swapaxes(0, 1)", 150),
])
def test_transformer_block_max_edits_2_avoids_full_state_budget(
    monkeypatch: pytest.MonkeyPatch, bug: str, top_edit: str, max_expansions: int
) -> None:
    """Issue #466 part 3.6: a 27-step transformer block with a 1-edit repair does not burn 512 expansions."""
    chain = _transformer_block(bug)
    assert len(chain.steps) == 27
    expect = ("B", "T", _HD)

    orig_children = graph._Search.children
    calls = 0

    def count_children(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_children(self, *args, **kwargs)

    monkeypatch.setattr(graph._Search, "children", count_children)

    plain = sr.repair_graph(chain, expect=expect, max_edits=2)
    assert plain and top_edit in _texts(plain)
    plain_calls = calls
    assert plain_calls <= max_expansions, (bug, plain_calls)

    calls = 0
    guarded = sr.repair_graph(chain, expect=expect, max_edits=2, allow_guarded=True)
    assert guarded[: len(plain)] == plain
    assert calls == plain_calls, (bug, calls, plain_calls)


def test_transformer_block_two_bugs_still_found_with_max_edits_2() -> None:
    """Skipping regressed drafts only applies when a smaller repair is already proven; two real bugs are still fixed."""
    chain = _transformer_block("two")
    expect = ("B", "T", _HD)
    assert sr.repair_graph(chain, expect=expect, max_edits=1) == ()
    found = sr.repair_graph(chain, expect=expect, max_edits=2)
    assert found and all(len(r.edits) == 2 for r in found)
    expected = "node 9 (transpose): axes (0, 1, 2, 3) -> (0, 2, 1, 3); node 20 (reduce_shape): keepdims False -> True"
    assert expected in _texts(found)


@pytest.mark.parametrize("shape", [("B", "T", "D"), (2, 5, 7)])
@pytest.mark.parametrize("use_expect", [True, False])
def test_missing_keepdims_ranks_first_for_symbolic_and_concrete_shapes(
    shape: tuple[Any, ...], use_expect: bool
) -> None:
    """Issue #471: lost counts names dropped relative to the original step, so keepdims=True beats changing axis."""
    expect = shape if use_expect else None
    for step in (
        Step("reduce_shape", "mean", Ref("x"), axis=(1, 2)),
        Step("reduce", Ref("x"), axis=(1, 2)),
    ):
        chain = Chain({"x": shape}, [step, Step("broadcast", Ref("x"), Ref(0))])
        found = sr.repair_graph(chain, expect=expect)
        assert str(found[0]) == f"node 0 ({step.rule}): keepdims False -> True"


def test_repair_graph_edge_edit_preserves_adapter_inversion_order() -> None:
    """Issue #471: repair_graph preserves adapter order inversions even when names sort in reverse."""
    chain = Chain(
        inputs={"x": ("B", "Y*X", "C"), "w": ("B", "C", "Y", "X")},
        steps=[Step("broadcast", Ref("x"), Ref("w"))],
    )
    found = sr.repair_graph(chain, expect=("B", "C", "Y", "X"))
    assert found
    assert str(found[0]) == "edge x -> node 0[0]: reshape((B, Y, X, C)); moveaxis(3, 1)"


def test_bind_step_and__replace_fields() -> None:
    """`bind_step` handles positional, keyword, varargs, defaults, and invalid args; `replace_fields` keeps style."""
    # Positional, keyword, and defaults.
    pos = _bind_step(Step("tensordot", Ref("a"), Ref("b"), 1))
    kw = _bind_step(Step("tensordot", b=Ref("b"), a=Ref("a")))
    assert pos is not None and kw is not None
    assert dict(pos.explicit) == {"a": Ref("a"), "b": Ref("b"), "axes": 1}
    assert dict(pos.effective) == {"a": Ref("a"), "b": Ref("b"), "axes": 1}
    assert list(kw.explicit) == ["a", "b"]
    assert list(kw.effective) == ["a", "b", "axes"]
    assert kw.effective["axes"] == 2 and kw.defaults["axes"] == 2 and kw.complete is True
    assert "facts" not in kw.defaults and "facts" not in kw.effective

    # Variadic positional rules (`broadcast`, `function_shape`).
    bcast = _bind_step(Step("broadcast", Ref("x"), Ref("y")))
    bcast_empty = _bind_step(Step("broadcast"))
    fn = _bind_step(Step("function_shape", "add", Ref("x"), settings={"a": 1}))
    assert bcast is not None and bcast.explicit["shapes"] == (Ref("x"), Ref("y"))
    assert bcast_empty is not None and "shapes" not in bcast_empty.explicit and bcast_empty.effective["shapes"] == ()
    assert fn is not None and fn.explicit["operands"] == (Ref("x"),) and fn.effective["settings"] == {"a": 1}
    assert _bind_step(Step("broadcast", shapes=(Ref("x"),))) is None

    # Duplicate, extra positional, unknown keyword, and missing required arguments.
    assert _bind_step(Step("matmul", Ref("a"), Ref("b"), a=Ref("c"))) is None
    assert _bind_step(Step("matmul", Ref("a"), Ref("b"), Ref("c"))) is None
    assert _bind_step(Step("matmul", Ref("a"), Ref("b"), bogus=1)) is None
    assert _bind_step(Step("reshape", Ref("x"))) is None
    partial = _bind_step(Step("reshape", Ref("x")), partial=True)
    assert partial is not None and partial.complete is False and dict(partial.explicit) == {"shape": Ref("x")}
    assert _bind_step(Step("matmul", Ref("a"), Ref("b"), a=Ref("c")), partial=True) is None
    assert _bind_step(Step("matmul", Ref("a"), Ref("b"), bogus=1), partial=True) is None
    assert _rule_signature(sr.Rule.RESHAPE).bind(Step("matmul", Ref("a"), Ref("b"))) is None

    # `replace_fields` preserves positional vs keyword placement and adds new fields as keywords.
    assert _replace_fields(Step("tensordot", Ref("a"), Ref("b"), 2), ("axes", 1)) == Step(
        "tensordot", Ref("a"), Ref("b"), 1
    )
    assert _replace_fields(Step("tensordot", Ref("a"), Ref("b"), axes=2), ("axes", 1)) == Step(
        "tensordot", Ref("a"), Ref("b"), axes=1
    )
    assert _replace_fields(Step("tensordot", Ref("a"), Ref("b")), ("axes", 1)) == Step(
        "tensordot", Ref("a"), Ref("b"), axes=1
    )
    assert _replace_fields(Step("matmul", Ref("a"), b=Ref("b")), ("a", Ref("b")), ("b", Ref("a"))) == Step(
        "matmul", Ref("b"), b=Ref("a")
    )


def _plain_walk(
    search: graph._Search, draft: graph.Draft, whole: bool = False
) -> tuple[graph.Values, int, graph._Standing]:
    """The shapes of `draft`, its first step that is not proven and how far it stands, by asking each step in turn.

    With `whole` the walk goes on after that step, to those that do not depend on it.
    """
    steps = list(search.chain.steps)
    for node in draft:
        steps[node.index] = node.step
    values: graph.Values = {name: sr.as_shape(shape) for name, shape in search.chain.inputs.items()}
    failed: tuple[int, graph._Standing] | None = None
    for index, step in enumerate(steps):
        fed = [ref for _, ref in _operand_refs(step) if isinstance(ref, graph._Fed)]
        values.update({ref.to: ref.target for ref in fed if search.adaptable(values.get(ref.source.to), ref.target)})
        outcome: sr.Outcome[sr.Shape] | None = None
        if all(ref.to in values for _, ref in _operand_refs(step)):
            with contextlib.suppress(TypeError, ValueError):
                outcome = graph._ask_step(step, values, search.facts, search.dialect)
        if isinstance(outcome, sr.Known):
            values[index] = outcome.value
        elif failed is None:
            failed = index, search.unproven(outcome)
            if not whole:
                break
    return values, *(failed or (len(steps), search.result(values[len(steps) - 1])))


_TWO_BRANCHES = [
    Step("reshape", Ref("x"), ("B", "T", "D", "H")),
    Step("transpose", Ref(0), (0, 2, 1, 3)),
    Step("reduce", Ref("y"), axis=-1),
    Step("broadcast", Ref("y"), Ref(2)),
    Step("matmul", Ref(1), Ref("w")),
    Step("transpose", Ref(3), (1, 0, 2)),
    Step("matmul", Ref(5), Ref("v")),
    Step("concatenate", [Ref(4), Ref(4)], axis=1),
]
"""Two faults on one branch, at steps 0 and 7, and one on the other, at step 2, that no step of the first reads."""


@pytest.mark.parametrize(
    ("chain", "expect", "facts", "max_edits", "guarded", "breaks"),
    [
        (
            Chain({"x": ("B", "T", "H*D"), "y": ("B", "T", "D"), "w": ("D", "K"), "v": ("D", "D")}, _TWO_BRANCHES),
            ("B", "H", "T", "K"), None, 3, False, False,
        ),
        (
            Chain({"x": ("B", "T", "H*D"), "y": ("B", "T", "D"), "w": ("D", "K"), "v": ("D", "D")}, _TWO_BRANCHES),
            ("B", "2*H", "T", "K"), sr.Facts().at_least("T", 2).equal("H", "D"), 2, True, False,
        ),
        (
            Chain(
                {"x": ("*S", "T", "D"), "w": ("D", "K")},
                [
                    Step("reduce", Ref("x"), axis=-1),
                    Step("broadcast", Ref("x"), Ref(0)),
                    Step("matmul", Ref(1), Ref("w")),
                    Step("reduce", Ref(2), axis=-1),
                    Step("broadcast", Ref(2), Ref(3)),
                ],
            ),
            ("*S", "T", "K"), sr.Facts().rank_at_least("S", 1).at_most("T", 64), 3, True, False,
        ),
        (
            Chain(
                {"x": ("B", "T", "D"), "w": ("D", "K")},
                [
                    Step("transpose", Ref("x"), (0, 1, 2)),
                    Step("matmul", Ref(0), Ref("w")),
                    Step("transpose", Ref(1), (0, 2, 1)),
                    Step("reduce", Ref(2), axis=-1),
                    Step("broadcast", Ref(2), Ref(3)),
                ],
            ),
            ("B", "T", "K"), None, 3, False, True,
        ),
    ],
    ids=["two branches", "guards and facts", "runs", "edits that break a step"],
)
def test_runs_of_drafts_are_those_of_a_plain_walk(
    monkeypatch: pytest.MonkeyPatch, chain: Chain, expect: Any, facts: sr.Facts | None, max_edits: int, guarded: bool,
    breaks: bool,
) -> None:
    """Issue #517: a run is put together from the shapes that differ, and says what asking every step says.

    With `breaks`, some of the drafts expanded fail at a step that the user's chain proves.
    """
    monkeypatch.setattr(graph, "_MAX_STATES", 64)
    search = graph._Search(chain, sr.as_shape(expect), facts, None, guarded)
    children = search.children
    met: set[str] = set()
    broken = False

    def checked(draft: graph.Draft, *args: Any) -> Iterator[tuple[int, int, graph.Draft, graph._Run]]:
        nonlocal broken
        run = search.run(draft)
        broken |= run.fail < search.user_run.fail
        assert (search.beyond(draft, run), run.fail, run.standing) == _plain_walk(search, draft, whole=True)
        for late, guess, child, child_run in children(draft, *args):
            assert search.run(child) == child_run
            values, fail, standing = _plain_walk(search, child)
            assert (child_run.fail, child_run.standing) == (fail, standing)
            assert search.shapes(child_run.changed, fail) == tuple(values[index] for index in range(fail))
            met.add(f"{len(child)} edited, {'proven' if child_run.fail == len(chain.steps) else 'not proven'}")
            yield late, guess, child, child_run

    search.children = checked  # type: ignore[method-assign]
    search.repairs(max_edits, True)
    assert met >= {"1 edited, not proven", "2 edited, not proven", "2 edited, proven"}
    assert broken or not breaks


def _guarded_search() -> tuple[graph._Search, list[graph.Draft], list[graph.Draft]]:
    """A search with `allow_guarded`, its drafts of one edit and those of two."""
    chain = Chain(
        {"x": ("B", "T", "H*D"), "w": ("D", "K"), "b": ("S", "K")},
        [
            Step("reshape", Ref("x"), ("B", "T", "D", "H")),
            Step("transpose", Ref(0), (0, 2, 1, 3)),
            Step("matmul", Ref(1), Ref("w")),
            Step("broadcast", Ref(2), Ref("b")),
        ],
    )
    search = graph._Search(chain, sr.as_shape(("B", "H", "T", "K")), None, None, True)
    one = dict.fromkeys(child for left in (2, 1) for _, _, child, _ in search.children((), left, True))
    two = dict.fromkeys(child for draft in one for _, _, child, _ in search.children(draft, 1, True))
    return search, list(one), [draft for draft in two if draft not in one]


def test_paths_that_drafts_share_are_those_of_each(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #517: drafts alike from the first step not proven on share its paths, each with its own shapes before."""
    monkeypatch.setattr(graph, "_MAX_WALKS", (10**6, 10**6))
    search, one, two = _guarded_search()
    # Of two edits, one may be before the first step not proven and one after, which reads what the first changed.
    drafts = one + two[::3]
    shared = {draft: search.paths(draft) for draft in drafts}
    assert sum(map(bool, shared.values())) > len(search._paths) > 1
    for draft, paths in shared.items():
        search._paths.clear()
        search._whole_paths.clear()
        assert search.paths(draft) == paths
        for _, shapes in paths:
            assert len(shapes) == len(search.chain.steps)


def test_a_draft_refused_a_walk_stays_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A draft past `_MAX_WALKS` has no paths, also where a draft walked later has the ones it would share."""
    monkeypatch.setattr(graph, "_MAX_WALKS", (10**6, 0))
    search, one, two = _guarded_search()
    for draft in one:
        search.paths(draft)
    assert any(map(search.paths, two))

    search, one, two = _guarded_search()
    assert not any(map(search.paths, two))
    assert any(map(search.paths, one))
    assert not any(map(search.paths, two))


def test_what_a_search_holds_does_not_grow_with_chain_and_drafts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #517: `repair_graph` kept every shape of every draft, over 1 GB for 75 steps with guards."""
    monkeypatch.setattr(graph, "_MAX_WALKS", (8, 4))
    monkeypatch.setattr(graph, "_MAX_KEPT", 64)
    steps: list[Step] = []
    for index in range(48):
        last = Ref(index - 1) if index else Ref("x")
        order = (0, 1, 3, 2) if index != 24 else (0, 3, 1, 2)
        steps.append(Step("matmul", last, Ref("w")) if index % 3 == 2 else Step("transpose", last, order))
    chain = Chain({"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "D")}, steps)
    search = graph._Search(chain, sr.as_shape(("B", "H", "T", "D")), None, None, True)
    children = search.children
    drafts: set[graph.Draft] = set()

    def noted(*args: Any) -> Iterator[tuple[int, int, graph.Draft, graph._Run]]:
        for found in children(*args):
            drafts.add(found[2])
            yield found

    search.children = noted  # type: ignore[method-assign]
    assert search.repairs(2, True)
    assert len(drafts) > 40_000
    assert max(map(len, drafts)) == 2
    # There were more answers to share than are kept.
    assert len(search._followed) == len(search._whole_paths) == graph._MAX_KEPT

    seen: set[int] = set()

    def held(value: Any) -> int:
        """How many items `value` holds, and those in it, each counted once."""
        if isinstance(value, graph._Run):
            value = value.changed
        if id(value) in seen or not isinstance(value, (dict, tuple, list, set, frozenset)):
            return 0
        seen.add(id(value))
        inside = itertools.chain(value, value.values()) if isinstance(value, dict) else value
        return len(value) + sum(map(held, inside))

    # A shape for each step of each draft would be 48 a draft, and is what the search held: 2.8 million items.
    assert sum(map(held, vars(search).values())) < 4 * len(drafts)


def test_search_memoizes_reshape_mixes_axes(monkeypatch: pytest.MonkeyPatch) -> None:
    """`graph._Search` caches `(source, target)` reshape axis-flow checks instead of rebuilding `_Sizes` repeatedly."""
    calls: list[tuple[sr.Shape, sr.Shape]] = []
    orig = graph._reshape_mixes_axes

    def counted(source: sr.Shape, target: sr.Shape, facts: sr.Facts | None = None) -> bool:
        calls.append((source, target))
        return orig(source, target, facts)

    monkeypatch.setattr(graph, "_reshape_mixes_axes", counted)
    chain = Chain({"x": (3, 4)}, [Step("reshape", Ref("x"), (2, 6))])
    search = graph._Search(chain, None, None, None, False)
    s, t = sr.shape(3, 4), sr.shape(2, 6)
    assert search.reshape_mixes_axes(s, t) is True
    assert search.reshape_mixes_axes(s, t) is True
    assert calls == [(s, t)]


def test_repair_graph_prove_view_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #504: `prove_view=False` skips `_given_by` layout tracking and adapter view proofs."""
    numpy_lib = sr.library("numpy")
    chain = Chain(
        inputs={"x": ("B", "H", "T", "D"), "w": ("B", "T", "D", "K")},
        steps=[
            Step("transpose", Ref("x"), (0, 2, 1, 3)),
            Step("matmul", Ref(0), Ref("w")),
        ],
    )
    expect = ("B", "T", "H", "K")
    # Default `prove_view=True` tracks intermediate layouts and proves adapter views.
    given_calls = 0
    orig_given_by = graph._given_by

    def counted_given_by(*args: Any, **kwargs: Any) -> Any:
        nonlocal given_calls
        given_calls += 1
        return orig_given_by(*args, **kwargs)

    monkeypatch.setattr(graph, "_given_by", counted_given_by)

    # Use an intermediate reshape/matmul chain that triggers an EdgeEdit on step 0's output.
    edge_chain = Chain(
        inputs={"x": ("B", "T", "H*D"), "w": ("B", "H", "D", "K")},
        steps=[
            Step("swapaxes", Ref("x"), 0, 1),
            Step("matmul", Ref(0), Ref("w")),
        ],
    )
    proven = sr.repair_graph(edge_chain, expect=("B", "H", "T", "K"))
    proven_edges = [edit for repair in proven for edit in repair.edits if isinstance(edit, EdgeEdit)]
    assert proven_edges and given_calls > 0
    assert any(edit.adapter.complete for edit in proven_edges)

    for call in (sr.repair_graph, numpy_lib.repair_graph):
        given_calls = 0
        skipped = call(edge_chain, expect=("B", "H", "T", "K"), prove_view=False)
        assert skipped
        assert given_calls == 0
        edge_edits = [edit for repair in skipped for edit in repair.edits if isinstance(edit, EdgeEdit)]
        assert edge_edits
        for edit in edge_edits:
            assert edit.adapter.steps
            assert isinstance(edit.adapter.view, Unknown)
            assert edit.adapter.zero_copy is None
            assert edit.adapter.guard == FALSE
            assert edit.adapter.complete is False

    # Gate rejects non-bool `prove_view` values.
    for bad in (0, 1, None):
        for call in (sr.repair_graph, numpy_lib.repair_graph):
            with pytest.raises(sr.UnsupportedArgument):
                call(chain, expect=expect, prove_view=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("expect", [None, ("B", "T+1", "K")])
def test_a_size_that_no_step_asks_for_is_found(expect: Any) -> None:
    """Issue #517: `concatenate` leaves the size of its axis open, and the target needs the class token's 1 there."""
    chain = Chain({"c": ("D",), "x": ("B", "T", "D"), "w": ("D", "K")}, [
        Step("broadcast_to", Ref("c"), (1, "D")), Step("concatenate", [Ref(0), Ref("x")], axis=1),
        Step("matmul", Ref(1), Ref("w")),
    ])
    found = sr.repair_graph(chain, expect=expect)
    assert str(found[0]) == "node 0 (broadcast_to): target (1, D) -> (B, 1, D)"
    _hold_repair(chain, found[0])


@pytest.mark.parametrize("max_edits", [1, 2])
def test_an_argument_with_an_entry_missing_takes_one_edit(max_edits: int) -> None:
    """Issue #517: a sum over one axis where two were meant, with nothing after it that gives the other size."""
    chain = Chain({"x": ("B", "C", "H", "W"), "g": (1, "C", 1, 1)}, [
        Step("reduce", Ref("x"), axis=2, keepdims=True), Step("broadcast", Ref(0), Ref("g")),
    ])
    found = sr.repair_graph(chain, expect=("B", "C", 1, 1), max_edits=max_edits)
    assert str(found[0]) == "node 0 (reduce): axis 2 -> (2, 3)"
    _hold_repair(chain, found[0])

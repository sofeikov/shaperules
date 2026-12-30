"""Unit tests for local algebraic step-parameter solvers in `shaperules._step_edits`."""

from __future__ import annotations

import pytest

import shaperules as sr
from shaperules._demand import (
    TOP_SLOT,
    bcast_slot,
    demand_from_shape,
    exact_slot,
    fixed_demand,
    suffix_demand,
)
from shaperules._step_edits import instantiate_targets, solve_step_edits
from shaperules.chains import Chain, Ref, Step
from shaperules.graph import StepEdit


def _first_edit(chain: Chain, expect: tuple[object, ...]) -> StepEdit:
    found = sr.repair_graph(chain, expect=expect)  # type: ignore[arg-type]
    assert found
    edit = found[0].edits[0]
    assert isinstance(edit, StepEdit)
    return edit


# --- broadcast_to ---


def test_broadcast_to_matmul_suffix_bcast_demand() -> None:
    chain = Chain(
        {"q": ("Q", "D"), "k": ("B", "D", "S")},
        [
            Step("broadcast_to", Ref("q"), ("Q", "B", "D")),
            Step("matmul", Ref(0), Ref("k")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "Q", "S"))
    afters = [r.edits[0].after for r in found if r.edits and isinstance(r.edits[0], StepEdit)]
    assert Step("broadcast_to", Ref("q"), sr.shape("B", "Q", "D")) in afters

    demand = suffix_demand((bcast_slot(sr.dim("B")), exact_slot(sr.dim("Q")), exact_slot(sr.dim("D"))), min_rank=2)
    direct = solve_step_edits(chain.steps[0], demand, {"q": sr.shape("Q", "D"), "k": sr.shape("B", "D", "S")})
    assert direct[0] == Step("broadcast_to", Ref("q"), sr.shape("B", "Q", "D"))


def test_broadcast_to_into_broadcast_all_bcast_slots() -> None:
    chain = Chain(
        {"q": ("Q", "D"), "k": ("B", "Q", "D")},
        [
            Step("broadcast_to", Ref("q"), ("Q", "B", "D")),
            Step("broadcast", Ref(0), Ref("k")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "Q", "D"))
    afters = [r.edits[0].after for r in found if r.edits and isinstance(r.edits[0], StepEdit)]
    assert Step("broadcast_to", Ref("q"), sr.shape("B", "Q", "D")) in afters


def test_broadcast_to_open_slot_filled_from_in_shape_without_numel_filter() -> None:
    chain = Chain(
        {"q": ("Q", "D"), "k": ("B", "D", "S")},
        [
            Step("broadcast_to", Ref("q"), ("Q", "B", "D")),
            Step("matmul", Ref(0), Ref("k")),
        ],
    )
    edit = _first_edit(chain, ("B", sr.ANY, "S"))
    assert edit.step == 0
    assert edit.after == Step("broadcast_to", Ref("q"), sr.shape("B", "Q", "D"))


def test_broadcast_to_fixed_demand_with_open_slot() -> None:
    chain = Chain(
        {"q": ("Q", "D")},
        [Step("broadcast_to", Ref("q"), ("X", "B", "D"))],
    )
    demand = fixed_demand((TOP_SLOT, exact_slot(sr.dim("Q")), exact_slot(sr.dim("D"))))
    edits = solve_step_edits(chain.steps[0], demand, {"q": sr.shape("Q", "D")})
    assert edits
    assert edits[0] == Step("broadcast_to", Ref("q"), sr.shape(1, "Q", "D"))


def test_broadcast_to_preserves_keyword_style() -> None:
    chain = Chain(
        {"q": ("Q", "D"), "k": ("B", "D", "S")},
        [
            Step("broadcast_to", shape=Ref("q"), target=("Q", "B", "D")),
            Step("matmul", Ref(0), Ref("k")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "Q", "S"))
    afters = [r.edits[0].after for r in found if r.edits and isinstance(r.edits[0], StepEdit)]
    assert Step("broadcast_to", shape=Ref("q"), target=sr.shape("B", "Q", "D")) in afters


def test_broadcast_to_single_size_target_wrapped_in_tuple() -> None:
    step = Step("broadcast_to", Ref("x"), "N")
    demand = fixed_demand((exact_slot(sr.dim("N")),))
    edits = solve_step_edits(step, demand, {"x": sr.shape("N")})
    assert Step("broadcast_to", Ref("x"), ("N",)) in edits


def test_instantiate_targets_suffix_bcast_and_min_rank() -> None:
    demand = suffix_demand((bcast_slot(sr.dim("B")), exact_slot(sr.dim("Q")), exact_slot(sr.dim("D"))), min_rank=2)
    assert instantiate_targets(demand, None) == [sr.shape("B", "Q", "D"), sr.shape(1, "Q", "D")]

    too_short = suffix_demand((exact_slot(sr.dim("D")),), min_rank=2)
    assert instantiate_targets(too_short, None) == []

    # Source with a run also emits BCAST suffix targets.
    assert sr.shape("B", "Q", "D") in instantiate_targets(demand, sr.shape(sr.ANY_RUN, "D"))


def test_broadcast_to_with_run_in_source_does_not_crash() -> None:
    step = Step("broadcast_to", Ref("q"), ("Q", "B", "D"))
    demand = suffix_demand((bcast_slot(sr.dim("B")), exact_slot(sr.dim("Q")), exact_slot(sr.dim("D"))), min_rank=2)
    edits = solve_step_edits(step, demand, {"q": sr.shape(sr.ANY_RUN, "D")})
    assert Step("broadcast_to", Ref("q"), sr.shape("B", "Q", "D")) in edits


# --- Named operands and positional axes ---


def test_tensordot_positional_and_keyword_axes_both_repaired() -> None:
    ab = {"a": ("N", "D"), "b": ("D", "K")}
    pos_step = Step("tensordot", Ref("a"), Ref("b"), 2)
    kw_step = Step("tensordot", Ref("a"), Ref("b"), axes=2)

    pos_edit = _first_edit(Chain(ab, [pos_step]), ("N", "K"))
    kw_edit = _first_edit(Chain(ab, [kw_step]), ("N", "K"))

    # Both preserve their own argument style and propose the same contraction axes.
    assert len(pos_edit.after.args) == 3 and "axes" not in pos_edit.after.kwargs
    assert len(kw_edit.after.args) == 2 and "axes" in kw_edit.after.kwargs
    assert pos_edit.after.args[2] == kw_edit.after.kwargs["axes"]

    # Direct solver emits scalar axes=1 before explicit pair ([1], [0]).
    values = {"a": sr.shape("N", "D"), "b": sr.shape("D", "K")}
    edits = solve_step_edits(pos_step, demand_from_shape(sr.shape("N", "K")), values)
    idx_scalar = edits.index(Step("tensordot", Ref("a"), Ref("b"), 1))
    idx_pair = edits.index(Step("tensordot", Ref("a"), Ref("b"), ([1], [0])))
    assert idx_scalar < idx_pair


@pytest.mark.parametrize(
    ("step", "expected_after"),
    [
        (Step("matmul", Ref("a"), Ref("b")), Step("matmul", Ref("b"), Ref("a"))),
        (Step("matmul", a=Ref("a"), b=Ref("b")), Step("matmul", a=Ref("b"), b=Ref("a"))),
        (Step("matmul", Ref("a"), b=Ref("b")), Step("matmul", Ref("b"), b=Ref("a"))),
        (Step("matmul", b=Ref("b"), a=Ref("a")), Step("matmul", a=Ref("b"), b=Ref("a"))),
        (Step("dot", a=Ref("a"), b=Ref("b")), Step("dot", a=Ref("b"), b=Ref("a"))),
        (Step("inner", a=Ref("a"), b=Ref("b")), Step("inner", a=Ref("b"), b=Ref("a"))),
    ],
)
def test_solve_exchange_handles_named_and_mixed_operands(step: Step, expected_after: Step) -> None:
    values = {"a": sr.shape("D", "K"), "b": sr.shape("N", "D")}
    edits = solve_step_edits(step, demand_from_shape(sr.shape("N", "K")), values)
    assert edits == [expected_after]


def test_matmul_named_operands_repaired_in_graph() -> None:
    chain = Chain({"a": ("D", "K"), "b": ("N", "D")}, [Step("matmul", a=Ref("a"), b=Ref("b"))])
    edit = _first_edit(chain, ("N", "K"))
    assert edit.after == Step("matmul", a=Ref("b"), b=Ref("a"))


@pytest.mark.parametrize(
    ("step", "expected_exchange", "expected_axes_1"),
    [
        (
            Step("tensordot", Ref("a"), Ref("b"), 2),
            Step("tensordot", Ref("b"), Ref("a"), 2),
            Step("tensordot", Ref("a"), Ref("b"), 1),
        ),
        (
            Step("tensordot", a=Ref("a"), b=Ref("b"), axes=2),
            Step("tensordot", a=Ref("b"), b=Ref("a"), axes=2),
            Step("tensordot", a=Ref("a"), b=Ref("b"), axes=1),
        ),
        (
            Step("tensordot", b=Ref("b"), a=Ref("a"), axes=2),
            Step("tensordot", a=Ref("b"), b=Ref("a"), axes=2),
            Step("tensordot", a=Ref("a"), b=Ref("b"), axes=1),
        ),
        (
            Step("tensordot", Ref("a"), b=Ref("b"), axes=2),
            Step("tensordot", Ref("b"), b=Ref("a"), axes=2),
            Step("tensordot", Ref("a"), b=Ref("b"), axes=1),
        ),
        (
            Step("tensordot", a=Ref("a"), b=Ref("b")),
            Step("tensordot", a=Ref("b"), b=Ref("a")),
            Step("tensordot", a=Ref("a"), b=Ref("b"), axes=1),
        ),
    ],
)
def test_tensordot_solver_named_mixed_and_positional_forms(
    step: Step, expected_exchange: Step, expected_axes_1: Step
) -> None:
    values = {"a": sr.shape("N", "D"), "b": sr.shape("D", "K")}
    edits = solve_step_edits(step, demand_from_shape(sr.shape("N", "K")), values)
    assert expected_exchange in edits
    assert expected_axes_1 in edits


def test_tensordot_with_constant_operand_shape() -> None:
    step = Step("tensordot", a=Ref("a"), b=("D", "K"), axes=2)
    edits = solve_step_edits(step, demand_from_shape(sr.shape("N", "K")), {"a": sr.shape("N", "D")})
    assert Step("tensordot", a=Ref("a"), b=("D", "K"), axes=1) in edits


@pytest.mark.parametrize(
    ("step", "expected_edit"),
    [
        (Step("vecdot", Ref("a"), Ref("b"), 1), Step("vecdot", Ref("a"), Ref("b"), 0)),
        (Step("vecdot", Ref("a"), Ref("b"), axis=1), Step("vecdot", Ref("a"), Ref("b"), axis=0)),
        (Step("vecdot", a=Ref("a"), b=Ref("b"), axis=1), Step("vecdot", a=Ref("a"), b=Ref("b"), axis=0)),
        (Step("vecdot", Ref("a"), b=Ref("b")), Step("vecdot", Ref("a"), b=Ref("b"), axis=0)),
    ],
)
def test_vecdot_named_mixed_and_positional_forms(step: Step, expected_edit: Step) -> None:
    chain = Chain({"a": (3, 5), "b": (3, 5)}, [step])
    edit = _first_edit(chain, (5,))
    assert edit.after == expected_edit


@pytest.mark.parametrize(
    "step",
    [
        Step("matmul", Ref("a")),
        Step("matmul", a=Ref("a")),
        Step("matmul", b=Ref("b")),
        Step("matmul", Ref("a"), Ref("b"), Ref("c")),
        Step("matmul", Ref("a"), Ref("b"), a=Ref("c")),
        Step("tensordot", Ref("a"), Ref("b"), 2, axes=1),
        Step("tensordot", Ref("a"), Ref("b"), 2, 3),
        Step("vecdot", Ref("a")),
        Step("vecdot", Ref("a"), Ref("b"), 1, axis=0),
        Step("vecdot", Ref("a"), Ref("b"), 1, 2),
    ],
)
def test_binary_solvers_reject_missing_duplicate_or_extra_args(step: Step) -> None:
    values = {"a": sr.shape("N", "D"), "b": sr.shape("D", "K"), "c": sr.shape("K")}
    assert solve_step_edits(step, demand_from_shape(sr.shape("N", "K")), values) == []


def test_sibling_solvers_with_named_operands() -> None:
    concat = Chain(
        {"a": (2, 3), "b": (2, 4)},
        [Step("concatenate", shapes=(Ref("a"), Ref("b")), axis=0)],
    )
    assert _first_edit(concat, (2, 7)).after == Step("concatenate", shapes=(Ref("a"), Ref("b")), axis=1)

    reduce_step = Chain(
        {"x": (2, 3, 4)},
        [Step("reduce_shape", name="sum", shape=Ref("x"), axis=1)],
    )
    assert _first_edit(reduce_step, (2, 1, 4)).after == Step(
        "reduce_shape", name="sum", shape=Ref("x"), axis=1, keepdims=True
    )


# --- index moving None ---


def test_index_moves_none_to_front() -> None:
    chain = Chain({"x": ("B", "E")}, [Step("index", Ref("x"), (slice(None), None))])
    edit = _first_edit(chain, (1, "B", "E"))
    assert edit.after == Step("index", Ref("x"), (None, slice(None)))


def test_index_moves_none_to_middle() -> None:
    chain = Chain({"x": ("B", "E")}, [Step("index", Ref("x"), (None, slice(None)))])
    edit = _first_edit(chain, ("B", 1, "E"))
    assert edit.after == Step("index", Ref("x"), (slice(None), None))


def test_index_moves_none_to_end() -> None:
    chain = Chain({"x": ("B", "E")}, [Step("index", Ref("x"), (None, slice(None), slice(None)))])
    edit = _first_edit(chain, ("B", "E", 1))
    assert edit.after == Step("index", Ref("x"), (slice(None), slice(None), None))


def test_index_moves_none_across_multiple_axes_and_ellipsis() -> None:
    chain = Chain({"x": ("A", "B", "E")}, [Step("index", Ref("x"), (slice(None), slice(None), None))])
    edit = _first_edit(chain, (1, "A", "B", "E"))
    assert edit.after == Step("index", Ref("x"), (None, slice(None), slice(None)))

    mid_edit = _first_edit(chain, ("A", 1, "B", "E"))
    assert mid_edit.after == Step("index", Ref("x"), (slice(None), None, slice(None)))

    ell = Chain({"x": ("B", "E")}, [Step("index", Ref("x"), (Ellipsis, None))])
    assert _first_edit(ell, (1, "B", "E")).after == Step("index", Ref("x"), (None, Ellipsis))


def test_index_moves_none_with_int_index_and_preserves_kwarg_style() -> None:
    step = Step("index", shape=Ref("x"), key=(None, slice(None), 0))
    edits = solve_step_edits(step, demand_from_shape(sr.shape("B", 1)), {"x": sr.shape("B", "E")})
    assert Step("index", shape=Ref("x"), key=(slice(None), None, 0)) in edits
    assert Step("index", shape=Ref("x"), key=(slice(None), 0, None)) in edits


def test_index_move_prioritized_before_insert_and_skips_identity() -> None:
    key = (slice(None), None)
    step = Step("index", Ref("x"), key)
    edits = solve_step_edits(step, demand_from_shape(sr.shape(1, "B", "E")), {"x": sr.shape("B", "E")}, max_solutions=2)
    keys = [e.args[1] for e in edits]
    assert keys == [slice(None), (None, slice(None))]
    assert key not in keys


def test_index_multiple_nones_and_single_none_edge_cases() -> None:
    step_two = Step("index", Ref("x"), (slice(None), None, slice(None), None))
    edits = solve_step_edits(
        step_two, demand_from_shape(sr.shape(1, "B", 1, "E")), {"x": sr.shape("B", "E")}
    )
    keys = [e.args[1] for e in edits]
    assert (None, slice(None), None, slice(None)) in keys
    assert (slice(None), None, None, slice(None)) in keys
    assert (slice(None), None, slice(None), None) not in keys

    for scalar_key in (None, (None,)):
        single = Step("index", Ref("x"), scalar_key)
        edits_single = solve_step_edits(single, demand_from_shape(sr.shape(1, "B")), {"x": sr.shape("B")})
        assert edits_single

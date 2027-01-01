"""Steps with holes, and the repairs of `repair_graph` that come from them (issue #517)."""
from __future__ import annotations

import itertools
import os
from collections import Counter
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _sketch, graph
from shaperules._demand import _operand_refs
from shaperules.cases import TRUE, all_of, any_of, compare
from shaperules.chains import Chain, Ref, Step, _resolve
from shaperules.graph import GraphRepair, _forward_pass

EXAMPLES = settings(max_examples=max(20, int(os.environ.get("SHAPERULES_EXAMPLES", "100"))), deadline=None)
ALL = slice(None)
X = Ref("x")
R = Ref


def _any_shape(shape: Any) -> bool:
    return True


def _filled(step: Step, shape: Any, *whens: Any, ranks: Any = (), facts: sr.Facts | None = None) -> list[Any]:
    """The last argument of each step that `whens` make of the sketches of `step`."""
    found = []
    for sketch in _sketch.sketches(step, sr.as_shape(shape), ranks, _any_shape, facts):
        found += _sketch.solved(sketch, whens, facts or sr.Facts())
    return [one.args[-1] for _, one in sorted(found, key=lambda one: one[0])]


def _hole(at: int) -> Any:
    return sr.forms.atom(f"#{at}")


@pytest.mark.parametrize(("old", "new", "count"), [
    (("B", 1, "D"), sr.shape("B", 1, "D"), 0), (("B", "D"), ("B", 1, "D"), 1), (("B", "T", "D"), ("B", "D", "T"), 1),
    (2, (2, 3), 1), (((0, 0), (1, 0)), ((1, 0), (0, 0)), 1), ((-1, "D"), ("B", "D"), 1), (True, 1, 1), (None, 0, 1),
    # All axes in another order are one change, and so are two entries exchanged. Other entries moved are not.
    ((0, 1, 2), (2, 0, 1), 1), (("B", "T", "D"), ("D", "B", "T"), 2), ((0, 2, 3), (3, 0, 2), 2),
    ((np.int64(0), 2), (0, 2), 0), (("B", np.int64(3)), ("B", "T", 3), 1), ((0, True), (0, 1), 1),
    # Long lists are compared by what is between their common ends, or counted.
    (([0] * 50_000,), ([0] * 50_000, None), 1), ([1] * 50_000, [2] * 50_000, 50_000),
])
def test_changed_entries(old: Any, new: Any, count: int) -> None:
    assert _sketch.changed_entries(old, new) == count


def test_a_hole_is_no_name_of_the_users() -> None:
    for name in ("#0", "x#0", "#1"):
        with pytest.raises(ValueError, match="#"):
            sr.dims.sym(name)
    assert not str(sr.fresh("x")).startswith("#")


def test_listed_steps_are_the_nearest_first_and_count_axes_as_the_user_does() -> None:
    steps = _sketch.listed(Step("reduce", X, axis=2, keepdims=True), {"x": sr.shape("B", "C", "H", "W")})
    assert Step("reduce", X, axis=(2, 3), keepdims=True) in steps
    costs = [
        _sketch.changed_entries(2, step.kwargs["axis"]) + (step.kwargs["keepdims"] is not True) for step in steps
    ]
    assert costs == sorted(costs)
    for axis in (-1, np.int64(-1)):
        back = _sketch.listed(Step("cumulative", X, axis=axis), {"x": sr.shape("B", "C", "H")})
        assert {step.kwargs["axis"] for step in back if isinstance(step.kwargs["axis"], int)} == {-1, -2, -3, -4}


@pytest.mark.parametrize("rank", [5, 6, 9, 12, 32])
@pytest.mark.parametrize("written", [(1, 2, 3), (0, 1, 2, 3), (-4, -3, -2)])
def test_the_sets_of_axes_one_off_are_listed_at_every_rank(rank: int, written: tuple[int, ...]) -> None:
    listed = _sketch.listed(Step("reduce", X, axis=written), {"x": sr.as_shape([f"n{at}" for at in range(rank)])})
    found = {step.kwargs["axis"] for step in listed if "keepdims" not in step.kwargs}
    axes = range(-rank, 0) if written[0] < 0 else range(rank)
    for less in itertools.combinations(written, len(written) - 1):
        assert less in found
        assert {tuple(sorted((*less, axis))) for axis in axes if axis not in less} <= found | {written}
    assert {tuple(sorted((*written, axis))) for axis in axes if axis not in written} <= found


def test_farther_sets_and_exchanged_items_are_listed_too() -> None:
    values = {"x": sr.as_shape(tuple("ABCDEF"))}
    # There are 210 sets of 4 axes with the new ones, but 15 of the operand's own.
    axes = [step.kwargs["axis"] for step in _sketch.listed(Step("reduce", X, axis=(0, 1, 2)), values)]
    assert (2, 3, 4, 5) in axes and (0, 1, 2, 9) in axes and (6, 7, 8, 9) not in axes
    keys = [step.args[1] for step in _sketch.listed(Step("index", X, (0, slice(1, None))), values)]
    assert (slice(1, None), 0) in keys
    assert Step("matmul", R("y"), X) in _sketch.listed(Step("matmul", X, R("y")), values)


def test_what_is_listed_for_two_operands_fits_both() -> None:
    """An operand may be a shape written out, and one `axis` of both counts from the end where the ranks differ."""
    values = {"x": sr.shape("A", "B", "C")}
    dot = _sketch.listed(Step("tensordot", ("K", "A"), X, 1), values)
    pairs = (f"([{i}], [{j}])" for i in (0, 1) for j in (0, 1, 2))
    assert {repr(step.args[2]) for step in dot[1:]} >= {"0", "2", *pairs}
    assert not any(step.args[2] == 3 for step in dot if isinstance(step.args[2], int))
    assert _sketch.listed(Step("tensordot", X, R("unknown"), 1), values)[0].args[0] == R("unknown")
    assert {step.kwargs.get("axis") for step in _sketch.listed(Step("vecdot", X, ("C",), axis=2), values)} == {-1, 0, 2}


def test_a_step_without_an_argument_it_needs_is_not_sketched() -> None:
    values = {"x": sr.shape("A", "B")}
    for rule in ("index", "partition", "expand_dims", "swapaxes"):
        assert _sketch.listed(Step(rule, X), values) == [], rule


def test_listed_steps_are_bounded() -> None:
    wide = sr.as_shape([f"n{at}" for at in range(32)])
    for step in (
        Step("reduce", X, axis=0), Step("expand_dims", X, tuple(range(16))), Step("moveaxis", X, 0, 1),
        Step("transpose", X, tuple(range(32))), Step("index", X, tuple(slice(at, None) for at in range(32))),
    ):
        assert len(_sketch.listed(step, {"x": wide})) < 4000, step.rule


def test_holes_get_the_sizes_that_the_equations_and_the_written_entries_give() -> None:
    reshape = Step("reshape", X, ("B", "T", "H"))
    count = compare(sr.dims.prod(map(_hole, range(4))), "==", "B*T*H*D")
    # One equation for four sizes: three of the written ones stay, and it gives the fourth.
    found = _filled(reshape, ("B", "T", "H*D"), all_of(count, compare(_hole(3), "==", "D")), ranks=(4,))
    assert found[0] == sr.shape("B", "T", "H", "D")
    # What no whole size solves gives nothing.
    assert _filled(Step("tile", X, (1,)), ("B",), compare(sr.dims.mul(_hole(0), "B"), "==", "B+1")) == []


def test_an_equation_may_hold_under_the_facts_alone() -> None:
    facts = sr.Facts().at_least("K", 1).at_most("K", 1)
    when = all_of(compare(_hole(0), "==", "B"), compare(sr.dims.mul(_hole(0), "K"), "==", "B"))
    assert _filled(Step("repeat", X, 3), ("B",), when, facts=facts) == [sr.dim("B")]
    assert _filled(Step("repeat", X, 3), ("B",), when) == []


@pytest.mark.parametrize(("written", "read"), [
    (1, (1, 1, 1, 1)), ((1, 2), (1, 2, 1, 2)), (((1, 2),), (1, 2, 1, 2)), (((1,), (2,)), (1, 1, 2, 2)),
    (((1, 2), (0, "K")), (1, 2, 0, sr.dim("K"))), (((1, 2),) * 3, (1, 2, 1, 2)), (None, (0, 0, 0, 0)),
])
def test_written_widths_are_read_as_the_rule_reads_them(written: Any, read: tuple[Any, ...]) -> None:
    (sketch,) = _sketch.sketches(Step("pad", X, written), sr.shape("H", "W"), (), _any_shape, None)
    assert sketch.hints[0] == read


def test_each_way_to_hold_a_condition_is_solved() -> None:
    either = any_of(compare(_hole(0), "==", 1), compare(_hole(0), "==", "D"))
    assert set(_filled(Step("repeat", X, 3), ("B",), either)) == {1, sr.dim("D")}


def test_an_open_size_is_kept_where_the_shape_allows_it() -> None:
    chain = Chain({"x": ("B", "T", "C"), "w": ("C*T", "K")}, [
        Step("reshape", X, (-1, "T")), Step("matmul", R(0), R("w")),
    ])
    facts = sr.Facts().at_least("T", 1).at_least("C", 1)
    assert _texts(sr.repair_graph(chain, facts=facts))[0] == "node 0 (reshape): newshape (-1, T) -> (-1, C*T)"
    # Where `C` or `T` may be 0, no library finds the open size.
    assert _texts(sr.repair_graph(chain))[0] == "node 0 (reshape): newshape (-1, T) -> (B, C*T)"


def test_a_width_that_may_be_negative_is_proposed_only_to_who_wrote_one() -> None:
    torch = sr.library("torch")

    def widths(written: Any) -> list[str]:
        chain = Chain({"x": ("B", "T"), "m": ("B", "S")}, [
            Step("pad", X, written), Step("broadcast", R(0), R("m")),
        ])
        return _texts(torch.repair_graph(chain, allow_insert=False))

    assert widths(((0, 0), (1, 0))) == []
    assert "node 0 (pad): pad_width ((0, 0), (K-1, 0)) -> ((0, 0), (S-T, 0))" in widths(((0, 0), ("K-1", 0)))


# --- The search ---------------------------------------------------------------------------------


def _texts(found: tuple[GraphRepair, ...]) -> list[str]:
    return list(map(str, found))


def _concrete(value: Any, sizes: dict[str, int]) -> Any:
    """An argument of a step with a number for each name."""
    if isinstance(value, (tuple, list)):
        return type(value)(_concrete(item, sizes) for item in value)
    if isinstance(value, (str, sr.forms.PolyForm)):
        return sr.substitute_shape((value,), sizes)[0]
    return value


_CALLS: dict[str, Any] = {
    "reduce": np.sum, "cumulative": np.cumsum, "index": lambda x, key: x[key],
    "broadcast": lambda *operands: np.broadcast_arrays(*operands)[0],
}


def _hold(found: tuple[GraphRepair, ...]) -> None:
    """Run each repaired chain on NumPy arrays, at sizes of 2 and more all apart and at 0 and 1."""
    for repair in found:
        assert repair.guard == TRUE
        written = [*repair.chain.inputs.values(), *((*s.args, *s.kwargs.values()) for s in repair.chain.steps)]
        named = [size for size in _sketch.flat(written) if isinstance(size, sr.forms.PolyForm)]
        names = sorted({name for size in named for name in sr.dims.names(size)})
        for numbers in ((2, 3, 5, 4, 7), (1, 0), (1, 1, 2)):
            sizes = dict(zip(names, itertools.cycle(numbers), strict=False))
            arrays: dict[Any, Any] = {
                name: np.zeros(sr.substitute_shape(shape, sizes)) for name, shape in repair.chain.inputs.items()
            }
            for at, step in enumerate(repair.chain.steps):
                args = _concrete([_resolve(arg, arrays) for arg in step.args], sizes)
                kwargs = {name: _concrete(value, sizes) for name, value in step.kwargs.items()}
                arrays[at] = _CALLS.get(step.rule, getattr(np, step.rule, None))(*args, **kwargs)
                assert np.shape(arrays[at]) == sr.substitute_shape(repair.shapes[at], sizes), f"{repair}, {at}, {sizes}"


def _broadcast(x: Any, step: Step, y: Any, expect: Any = None) -> list[str]:
    """The repairs of `step` where its result is broadcast with `y`."""
    chain = Chain({"x": x, "y": y}, [step, Step("broadcast", R(0), R("y"))])
    found = sr.repair_graph(chain, expect=expect, allow_insert=False)
    _hold(found)
    return _texts(found)


@pytest.mark.parametrize(("x", "step", "y", "edit"), [
    (("B", "T"), Step("pad", X, ((1, 0), (0, 0))), ("B", "T+1"), "pad_width ((1, 0), (0, 0)) -> ((0, 0), (1, 0))"),
    (("T", "S"), Step("tile", X, ("B", 1)), ("B", "T", "S"), "reps (B, 1) -> (B, 1, 1)"),
    (("B", "T"), Step("diff", X, 1, 0), ("B", "T-1"), "axis 0 -> 1"),
    (("B", "T"), Step("repeat", X, 3, axis=1), ("B", "2*T"), "repeats 3 -> 2"),
    (("B", "T"), Step("cumulative", X, axis=None), ("B", "T"), "axis None -> 0"),
    (("B", 4), Step("partition", X, 7, axis=1), ("B", 4), "kth 7 -> 0"),
])
def test_rules_whose_arguments_no_demand_solves(x: Any, step: Step, y: Any, edit: str) -> None:
    facts = sr.Facts().at_least("T", 1)
    chain = Chain({"x": x, "y": y}, [step, Step("broadcast", R(0), R("y"))])
    found = _texts(sr.repair_graph(chain, expect=y, facts=facts, allow_insert=False))
    assert f"node 0 ({step.rule}): {edit}" in found[:2]


def test_user_names_like_those_of_the_holes() -> None:
    """A name made by `sr.fresh` has a `#` too, after its label."""
    h, d = sr.fresh("h"), sr.fresh("h")
    chain = Chain({"x": ("B", sr.dims.mul(h, d)), "y": ("B", h, d)}, [
        Step("reshape", X, ("B", h)), Step("broadcast", R(0), R("y")),
    ])
    assert sr.repair_graph(chain, allow_insert=False)[0].shapes[0] == sr.shape("B", h, d)


@pytest.mark.parametrize("rank", [6, 7, 9, 12, 20])
def test_steps_of_many_axes_are_repaired(rank: int) -> None:
    """Of so many holes each is 2 or more, or the demands give the edit: no cap leaves the chain without one."""
    whole = tuple(f"n{at}" for at in range(rank))
    joined = ("n0*n1", *whole[2:])
    split = Chain({"x": joined, "y": whole}, [Step("reshape", X, joined), Step("broadcast", R(0), R("y"))])
    found = sr.repair_graph(split, expect=whole, allow_insert=False)
    assert found[0].shapes[0] == sr.shape(*whole)
    turned = Chain({"x": whole, "y": whole[::-1]}, [Step("transpose", X, None), Step("broadcast", R(0), R("x"))])
    assert sr.repair_graph(turned, expect=whole, allow_insert=False)[0].shapes[0] == sr.shape(*whole)


def test_sizes_of_a_result_of_many_axes_are_found_without_expect() -> None:
    whole = tuple(f"n{at}" for at in range(12))
    joined = ("n0*n1", *whole[2:])
    chain = Chain({"x": joined, "y": whole}, [Step("reshape", X, joined), Step("broadcast", R(0), R("y"))])
    assert sr.repair_graph(chain, allow_insert=False)[0].shapes[0] == sr.shape(*whole)


@pytest.mark.parametrize(("rank", "written", "meant"), [
    (5, (0, 1, 3, 2), (0, 1, 3, 4)), (6, (1, 3, 4, 5), (2, 3, 4, 5)), (9, (1, 2, 3), (1, 2, 3, 4)),
    (10, (1, 2), (1, 2, 3)), (12, (2, 5), (2, 5, 7)),
])
def test_a_reduction_of_many_axes_gets_the_nearest_set(
    rank: int, written: tuple[int, ...], meant: tuple[int, ...]
) -> None:
    shape = tuple(f"n{at}" for at in range(rank))
    want = tuple(1 if at in meant else size for at, size in enumerate(shape))
    chain = Chain({"x": shape}, [Step("reduce", X, axis=written, keepdims=True)])
    found = sr.repair_graph(chain, expect=want, allow_insert=False)
    assert _texts(found) == [f"node 0 (reduce): axis {written} -> {meant}"]


def _walks(monkeypatch: pytest.MonkeyPatch, chain: Chain, **options: Any) -> tuple[list[int], tuple[GraphRepair, ...]]:
    """How many steps each walk of a sketch follows in the search for the repairs of `chain`, and the repairs."""
    walked: list[int] = []
    walk = graph._step_paths

    def counted(dialect: Any, chain: Chain, **options: Any) -> Any:
        walked.append(len(chain.steps))
        return walk(dialect, chain, **options)

    monkeypatch.setattr(graph, "_step_paths", counted)
    return walked, sr.repair_graph(chain, allow_insert=False, **options)


def _split_and_joined(times: int) -> Chain:
    """A long chain that reshapes to and fro, and fails at its last step."""
    shapes = itertools.islice(itertools.cycle([("B", "T", "H", "D"), ("B", "T", "H*D")]), times)
    steps = [Step("reshape", R(at - 1) if at else X, shape) for at, shape in enumerate(shapes)]
    return Chain({"x": ("B", "T", "H*D"), "w": ("H", "K")}, [*steps, Step("matmul", R(times - 1), R("w"))])


def test_no_step_is_sketched_whose_result_a_later_one_overrules(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `reshape` gives the shape it asks for, whatever it reads: only the last one can mend the `matmul`."""
    walked, found = _walks(monkeypatch, _split_and_joined(100))
    assert found and set(walked) == {2}


def test_the_step_that_fails_may_ask_for_one_shape() -> None:
    """What the failing step reads matters, even where the shape it gives is written out."""
    steps = [Step("broadcast_to", X, ("B", 1)), Step("reshape", R(0), ("B", "D"))]
    found = _texts(sr.repair_graph(Chain({"x": ("B", 1)}, steps), expect=("B", "D"), allow_insert=False))
    assert "node 0 (broadcast_to): target (B, 1) -> (B, D)" in found


def test_a_long_search_leaves_the_demands(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past `_MAX_WALKED` steps no sketch is walked, those nearest to the failure first, and the solvers go on."""
    steps = [Step("reshape", X, ("B", "H*D")), *(Step("cumulative", R(at), axis=1) for at in range(8))]
    chain = Chain({"x": ("B", "H*D"), "y": ("B", "H", "D")}, [*steps, Step("broadcast", R(8), R("y"))])
    edit = "node 0 (reshape): newshape (B, D*H) -> (B, H, D)"
    for most, walks in ((55, True), (54, False)):
        monkeypatch.setattr(graph, "_MAX_WALKED", most)
        walked, found = _walks(monkeypatch, chain, expect=("B", "H", "D"))
        assert bool(walked) is walks and _texts(found)[0] == edit


def test_two_edits_allowed_list_the_same_single_edits() -> None:
    """The solvers' edits that are farther than the nearest ones are not listed with `max_edits=2` either."""
    chain = Chain({"x": ("B", 1, "K"), "y": ("B", "K")}, [
        Step("reshape", X, (1, "K")), Step("broadcast", R(0), R("y")),
    ])
    one, two = (sr.repair_graph(chain, allow_insert=False, max_edits=most) for most in (1, 2))
    assert _texts(one) == [text for text, repair in zip(_texts(two), two, strict=True) if len(repair.edits) == 1]


def test_a_sketch_that_cannot_be_walked_leaves_the_demands(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = Chain({"q": ("B", "T", "H*D"), "k": ("B", "T", "H", "D")}, [
        Step("reshape", R("q"), ("B", "T", "H")), Step("broadcast", R(0), R("k")),
    ])
    expected = "node 0 (reshape): newshape (B, T, H) -> (B, T, H, D)"
    assert _texts(sr.repair_graph(chain, expect=("B", "T", "H", "D"), allow_insert=False))[0] == expected
    monkeypatch.setattr(graph, "_step_paths", lambda *args, **kwargs: ())
    assert _texts(sr.repair_graph(chain, expect=("B", "T", "H", "D"), allow_insert=False))[0] == expected


def test_the_nearest_edits_come_first() -> None:
    """Fewer entries changed, then the names kept, then no size out of nowhere, and no axes flattened (#517)."""
    token = Chain({"c": ("D",), "x": ("B", "T", "D")}, [
        Step("broadcast_to", R("c"), (1, "D")), Step("concatenate", [R(0), R("x")], axis=1),
    ])
    assert _texts(sr.repair_graph(token, allow_insert=False)) == [
        "node 0 (broadcast_to): target (1, D) -> (B, 1, D)", "node 0 (broadcast_to): target (1, D) -> (B, D, D)",
        "node 1 (concatenate): axis 1 -> None",
    ]
    join = Chain({"x": ("A", "B"), "y": ("A", "C")}, [Step("concatenate", [X, R("y")], axis=0)])
    assert _texts(sr.repair_graph(join, allow_insert=False)) == [
        "node 0 (concatenate): axis 0 -> 1", "node 0 (concatenate): axis 0 -> None",
    ]
    split = Chain({"x": ("B", "T*D"), "w": ("D", "K")}, [
        Step("reshape", X, ("B", "T")), Step("matmul", R(0), R("w")),
    ])
    shapes = [sr.fmt_shape(repair.shapes[0]) for repair in sr.repair_graph(split, allow_insert=False)]
    assert shapes[0] == "(B, T, D)" and shapes.index("(T, B, D)") < shapes.index("(B*T, D)")
    # A size written once more is as far as one from nowhere.
    lacking = Chain({"x": ("B", "T", "D"), "w": ("D", "K")}, [
        Step("broadcast_to", X, ("B", "T")), Step("matmul", R(0), R("w")),
    ])
    shapes = [sr.fmt_shape(repair.shapes[0]) for repair in sr.repair_graph(lacking, allow_insert=False)]
    assert shapes == ["(B, T, D)", "(1, B, T, D)", "(B, B, T, D)"]


@pytest.mark.parametrize(("x", "steps", "inputs", "first"), [
    # Channels first and last taken for each other: the inverse order is one change, as an exchange is.
    (("N", "C", "H", "W"), [Step("transpose", X, (0, 3, 1, 2)), Step("matmul", R(0), R("w"))], {"w": ("C", "K")},
     "node 0 (transpose): axes (0, 3, 1, 2) -> (0, 2, 3, 1)"),
    # Operands exchanged are one change too, and no nearer than an argument changed.
    (("K", "E"), [Step("transpose", X, (0, 1)), Step("matmul", R(0), R("w"))], {"w": ("K", "K")},
     "node 0 (transpose): axes (0, 1) -> (1, 0)"),
    (("H", "W"), [Step("pad", X, 1), Step("broadcast", R(0), R("w"))], {"w": ("H+2", "W+3")},
     "node 0 (pad): pad_width 1 -> ((1, 1), (1, 2))"),
    (("N", "C"), [Step("expand_dims", X, (2, 3)), Step("broadcast", R(0), R("w"))], {"w": ("N", "C", "D", "H", "W")},
     "node 0 (expand_dims): axis (2, 3) -> (2, 3, 4)"),
    (("C",), [Step("expand_dims", X, (2, 3)), Step("broadcast", R(0), R("w"))], {"w": ("N", "C", "H", "W")},
     "node 0 (expand_dims): axis (2, 3) -> (0, 2, 3)"),
])
def test_the_usual_slips_are_answered_first(x: Any, steps: list[Step], inputs: dict[str, Any], first: str) -> None:
    found = sr.repair_graph(Chain({"x": x, **inputs}, steps), allow_insert=False)
    assert _texts(found)[0] == first
    _hold(found)


def test_a_new_axis_is_moved_past_several_items_of_a_key() -> None:
    chain = Chain({"x": ("G", 1, "M"), "y": (1, "K")}, [
        Step("index", X, (None, ..., -1, ALL)), Step("matmul", R(0), R("y")),
    ])
    assert "node 0 (index): key (None, ..., -1, :) -> (..., -1, :, None)" in _texts(sr.repair_graph(chain))


def test_a_contraction_of_two_shapes_written_out() -> None:
    """The right step is read in the search too, and a wrong one is repaired."""
    steps = [Step("tensordot", ("A", "B"), ("B", "D"), 1), Step("reduce", X, axis=1), Step("broadcast", R(0), R(1))]
    chain = Chain({"x": ("T", "A", "D")}, steps)
    assert _texts(sr.repair_graph(chain, expect=("A", "D"), allow_insert=False))[0] == "node 1 (reduce): axis 1 -> 0"
    wrong = Chain({"x": ("A", "D")}, [Step("tensordot", ("A", "B"), ("B", "D"), 2), Step("broadcast", R(0), X)])
    assert _texts(sr.repair_graph(wrong, allow_insert=False)) == ["node 0 (tensordot): axes 2 -> 1"]


# --- Completeness: one argument of a chain that runs is broken ----------------------------------

_PROGRAMS: dict[str, tuple[dict[str, Any], list[Step]]] = {
    "heads": ({"q": ("B", "T", "H*D"), "k": ("B", "H", "D", "S")}, [
        Step("reshape", R("q"), ("B", "T", "H", "D")), Step("transpose", R(0), (0, 2, 1, 3)),
        Step("matmul", R(1), R("k")),
    ]),
    "merge": ({"x": ("B", "H", "T", "D"), "w": ("H*D", "K")}, [
        Step("swapaxes", X, 1, 2), Step("reshape", R(0), ("B", "T", "H*D")), Step("matmul", R(1), R("w")),
    ]),
    "class token": ({"c": ("D",), "x": ("B", "T", "D"), "w": ("D", "K")}, [
        Step("broadcast_to", R("c"), ("B", 1, "D")), Step("concatenate", [R(0), X], axis=1),
        Step("matmul", R(1), R("w")),
    ]),
    "squeeze and excite": ({"x": ("B", "C", "H", "W"), "g": (1, "C", 1, 1)}, [
        Step("reduce", X, axis=(2, 3), keepdims=True), Step("broadcast", R(0), R("g")), Step("broadcast", R(1), X),
    ]),
    "channels last": ({"x": ("N", "C", "H", "W"), "w": ("C", "K")}, [
        Step("moveaxis", X, 1, -1), Step("matmul", R(0), R("w")), Step("moveaxis", R(1), -1, 1),
    ]),
    "integral": ({"x": ("B", "T", "D"), "m": ("B", "T+1", "D")}, [
        Step("cumulative", X, axis=1), Step("pad", R(0), ((0, 0), (1, 0), (0, 0))), Step("broadcast", R(1), R("m")),
    ]),
    "mask": ({"m": ("T", "S"), "a": ("B", "H", "T", "S")}, [
        Step("expand_dims", R("m"), (0, 1)), Step("tile", R(0), ("B", 1, 1, 1)), Step("broadcast", R(1), R("a")),
    ]),
    "difference": ({"x": ("B", "T"), "y": ("B", "T")}, [
        Step("pad", X, ((0, 0), (1, 0))), Step("diff", R(0), 1, 1), Step("broadcast", R(1), R("y")),
    ]),
    "upsample": ({"x": ("N", 1, "H"), "y": ("N", "2*H"), "w": ("N", "N")}, [
        Step("squeeze", X, 1), Step("repeat", R(0), 2, axis=1), Step("broadcast", R(1), R("y")),
        Step("matmul", R("w"), R(2)),
    ]),
    "top": ({"x": ("B", 5, "D"), "w": ("D", "K")}, [
        Step("partition", X, 2, axis=1), Step("index", R(0), (ALL, 0)), Step("matmul", R(1), R("w")),
    ]),
    "pair": ({"a": ("B", "D"), "b": ("B", "D"), "w": ("D", "K")}, [
        Step("stack", [R("a"), R("b")], axis=1), Step("reduce", R(0), axis=1),
        Step("tensordot", R(1), R("w"), ([1], [0])),
    ]),
    "scores": ({"q": ("B", "T", 7), "k": ("B", "T", 7), "z": ("B", "T"), "y": ("B", "T")}, [
        Step("arg_reduce", R("q"), axis=2), Step("vecdot", R("q"), R("k"), axis=2),
        Step("broadcast", R(0), R("z")), Step("broadcast", R(1), R("y")), Step("broadcast", R(2), R(3)),
    ]),
}


def _around(sizes: tuple[Any, ...]) -> Iterator[tuple[Any, ...]]:
    """`sizes` with one left out, one that is 1, a 1 more, or two exchanged."""
    for at, size in enumerate(sizes):
        yield (*sizes[:at], *sizes[at + 1:])
        if size != 1:
            yield (*sizes[:at], 1, *sizes[at + 1:])
    for at in range(len(sizes) + 1):
        yield (*sizes[:at], 1, *sizes[at:])
    for one, two in itertools.combinations(range(len(sizes)), 2):
        moved = list(sizes)
        moved[one], moved[two] = moved[two], moved[one]
        yield tuple(moved)


def _broken(step: Step, rank: int) -> Iterator[Step]:
    """`step`, over `rank` axes, with one of its arguments wrong."""
    def put(value: Any, at: int = 1) -> Step:
        return Step(step.rule, *step.args[:at], value, *step.args[at + 1:], **step.kwargs)

    if step.rule in ("reshape", "broadcast_to", "tile"):
        yield from map(put, _around(step.args[1]))
    elif step.rule == "pad":
        yield from map(put, itertools.permutations(step.args[1]))
        yield from (put(step.args[1][1:]), put(1))
    elif step.rule == "transpose":
        yield from map(put, itertools.permutations(range(rank)))
    elif step.rule in ("swapaxes", "moveaxis"):
        yield from (put(axis, at) for at in (1, 2) for axis in range(rank))
    elif step.rule == "index":
        yield from map(put, ((ALL, slice(0, 1)), 0, (ALL, ALL, 0), (ALL, None, 0), (0, ALL)))
    elif step.rule == "tensordot":
        yield from (put(axes, 2) for axes in (0, 2, ([0], [0]), ([0], [1]), ([1], [1])))
    else:
        for name, values in {
            "axis": (*range(rank + 1), None), "keepdims": (False, True),
        }.items():
            if name in step.kwargs:
                yield from (Step(step.rule, *step.args, **{**step.kwargs, name: value}) for value in values)
        if step.rule in ("expand_dims", "squeeze"):
            yield from map(put, range(rank + 1))
        elif step.rule in ("repeat", "diff", "partition"):
            yield from map(put, (0, 1, 2, 3, 9))
        if step.rule == "diff":
            yield from (put(axis, 2) for axis in range(rank))


def _values(inputs: dict[str, Any], steps: list[Step]) -> dict[Any, sr.Shape]:
    """The shapes of the inputs, and of the steps up to the first one that the rules do not prove."""
    chain = Chain(inputs, steps)
    return {**chain.inputs, **dict(enumerate(_forward_pass(chain, None, None)[0]))}


def test_the_original_step_is_proposed() -> None:
    """Issue #517: break one argument of a chain that runs, and count how often the original is among the repairs."""
    cases, first = Counter[bool](), Counter[bool]()
    lost: list[str] = []
    for name, (inputs, steps) in _PROGRAMS.items():
        right = _values(inputs, steps)
        want = right[len(steps) - 1]
        for at, step in enumerate(steps):
            rank = len(right[_operand_refs(step)[0][1].to])
            for wrong in {repr(one): one for one in _broken(step, rank)}.values():
                broken = [*steps[:at], wrong, *steps[at + 1:]]
                got = _values(inputs, broken)
                for expect in (None, want):
                    if len(got) == len(right) and expect in (None, got[len(steps) - 1]):
                        continue
                    found = sr.repair_graph(Chain(inputs, broken), expect=expect, allow_insert=False)
                    places = [place for place, repair in enumerate(found) if {**repair.shapes} == right]
                    cases[expect is None] += 1
                    first[expect is None] += places[:1] == [0]
                    if not places:
                        lost.append(f"{name}: {wrong}, expect={expect}")
    assert not lost
    assert min(cases.values()) > 120
    # With `expect`, and with less to tell the repairs apart without it.
    assert first[False] / cases[False] > 0.9, first[True] / cases[True] > 0.8


@st.composite
def _faulty_chain(draw: st.DrawFn) -> tuple[Chain, sr.Shape, bool]:
    """A chain of calls that each read the one before, with one argument wrong, and the shape it gave before that.

    The last part says whether some repair is sure to be found. A `reshape` can
    join the axes that a `pad` before it made. One equation then holds the
    widths of all of them, and only those written are tried for the others.
    """
    sizes = st.sampled_from(("A", "B", "C", 1, 3, "A*B"))
    inputs: dict[str, Any] = {"x": tuple(draw(st.lists(sizes, min_size=1, max_size=3)))}
    steps: list[Step] = []
    for _ in range(draw(st.integers(1, 4))):
        last = R(len(steps) - 1) if steps else X
        shape = _values(inputs, steps)[last.to] if steps else sr.as_shape(inputs["x"])
        rank = len(shape)
        axis, widths = draw(st.integers(0, rank - 1)), st.tuples(st.integers(0, 1), st.integers(0, 2))
        steps.append(draw(st.sampled_from([
            Step("reshape", last, (*shape[:axis], sr.dims.prod(shape[axis:]))),
            Step("broadcast_to", last, (draw(sizes), *shape)),
            Step("transpose", last, tuple(draw(st.permutations(range(rank))))),
            Step("moveaxis", last, axis, draw(st.integers(0, rank - 1))),
            Step("cumulative", last, axis=axis),
            Step("reduce", last, axis=axis, keepdims=draw(st.booleans()) or rank == 1),
            Step("expand_dims", last, axis),
            Step("stack", [last, last], axis=axis),
            Step("concatenate", [last, last], axis=axis),
            Step("tile", last, (*(1 for _ in range(axis)), draw(sizes), *(1 for _ in range(axis + 1, rank)))),
            Step("repeat", last, draw(sizes), axis=axis),
            Step("pad", last, tuple(draw(widths) for _ in range(rank))),
        ])))
    right = _values(inputs, steps)
    want = right[len(steps) - 1]
    inputs["end"] = want
    at = draw(st.integers(0, len(steps) - 1))
    wrong = draw(st.sampled_from(list(_broken(steps[at], len(right[_operand_refs(steps[at])[0][1].to])))))
    sure = wrong.rule != "pad" or all(step.rule != "reshape" for step in steps[at + 1:])
    chain = Chain(inputs, [*steps[:at], wrong, *steps[at + 1:], Step("broadcast", R(len(steps) - 1), R("end"))])
    return chain, want, sure


@EXAMPLES
@given(_faulty_chain())
def test_property_repairs_of_random_chains_run(broken: tuple[Chain, sr.Shape, bool]) -> None:
    chain, expect, sure = broken
    for want in (expect, None):
        found = sr.repair_graph(chain, expect=want, allow_insert=False)
        assert found or not sure, "one edit undoes the fault"
        _hold(found[:12])

"""Tests for the seven items of issue #511: repairs at the limits, and text that names the edit."""
from __future__ import annotations

import copy
import itertools
import pickle
from typing import Any

import pytest

import shaperules as sr
from shaperules.cases import TRUE
from shaperules.chains import MAX_CHAIN_STEPS, Chain, Ref, Step, _chain
from shaperules.graph import GraphRepair

LIBRARIES = ("numpy", "torch", "jax", "mlx", "array-api-strict")
BIG = 10**8


def _checked(
    chain: Chain, expect: Any = None, library: str = "numpy", **options: Any
) -> tuple[GraphRepair, ...]:
    """The repairs of `chain`, each accepted by `requires` wherever its guard holds, and each equal to its pickle."""
    api = sr.library(library)
    found: tuple[GraphRepair, ...] = api.repair_graph(chain, expect=expect, **options)
    for repair in found:
        runs = api.requires(repair.chain, expect=expect).guard
        if repair.guard == TRUE:
            assert runs == TRUE, f"{repair}: {runs}"
        else:
            named = sorted({name for shape in chain.inputs.values() for name in sr.dims.names(shape)})
            for sizes in itertools.product((0, 1, 2, BIG, BIG**2), repeat=len(named)):
                at = dict(zip(named, sizes, strict=True))
                assert not repair.guard.holds(at) or runs.holds(at), f"{repair} at {at}: {repair.guard}, {runs}"
        assert pickle.loads(pickle.dumps(repair)) == repair
        assert copy.deepcopy(repair.chain) == repair.chain
    return found


def _texts(found: tuple[GraphRepair, ...]) -> list[str]:
    return [str(repair) for repair in found]


# --- 1. An operand of 32 axes ---


@pytest.mark.parametrize("library", LIBRARIES)
@pytest.mark.parametrize(("rule", "count"), [("broadcast", 1), ("broadcast", 2), ("stack", 2), ("concatenate", 2),
                                             ("matmul", 2)])
def test_repairs_takes_operands_of_as_many_axes_as_the_rule(library: str, rule: str, count: int) -> None:
    found = sr.library(library).repairs(rule, [(1,) * 32] * count)
    assert str(found[0]) == "no edit"
    assert max(len(shape) for repair in found for shape in repair.operands) == 32


def test_repairs_edits_other_operands_beside_one_of_32_axes() -> None:
    ones = (1,) * 30
    found = sr.repairs("matmul", [(*ones, "n", "k"), ("n", "k")], expect=(*ones, "n", "n"))
    assert str(found[0]) == "operand 1: swap axes -2 and -1"
    # An axis is still added to the operand that has room for one, and to one of 31 axes.
    added = sr.repairs("broadcast", [(1,) * 31 + ("n",), ("n",)], expect=(1,) * 30 + ("n", "n"))
    assert "operand 1: add an axis of size 1 at -1" in map(str, added)
    assert sr.repairs("broadcast", [(1,) * 31], expect=(1,) * 32)
    # A run is no axis of the 32.
    assert str(sr.repairs("broadcast", [("*B", *(1,) * 32)])[0]) == "no edit"


# --- 2. A chain of 256 steps ---


def _long(steps: int) -> Chain:
    """`steps` products, the last of them with an operand whose axes are exchanged."""
    last = steps - 1
    products = [
        Step("matmul", Ref(at - 1) if at else Ref("x"), Ref("w" if at < last else "out")) for at in range(steps)
    ]
    return _chain({"x": ("B", "D"), "w": ("D", "D"), "out": ("V", "D")}, tuple(products), {})


@pytest.mark.parametrize("options", [{}, {"prove_view": False}, {"allow_guarded": True}])
def test_an_adapter_may_take_a_chain_past_its_most_steps(options: dict[str, Any]) -> None:
    found = _checked(_long(MAX_CHAIN_STEPS), ("B", "V"), **options)
    assert str(found[0]) == "edge out -> node 255[1]: swapaxes(0, 1)"
    assert len(found[0].chain.steps) == MAX_CHAIN_STEPS + 1
    # The repaired chain is one to ask about again.
    assert _texts(_checked(found[0].chain, ("B", "V"), **options)) == ["no edit"]
    with pytest.raises(ValueError, match="at most 256 steps, not 257"):
        Chain(found[0].chain.inputs, found[0].chain.steps)


def test_a_repair_of_a_long_chain_that_adds_no_step() -> None:
    steps = [Step("reduce", Ref("x"), axis=-1), *(Step("broadcast", Ref(at), Ref("x")) for at in range(255))]
    found = _checked(Chain({"x": ("B", "D")}, steps))
    assert str(found[0]) == "node 0 (reduce): keepdims False -> True"
    assert len(found[0].chain.steps) == MAX_CHAIN_STEPS


@pytest.mark.parametrize("guarded", [False, True])
def test_a_repaired_chain_past_the_limit_can_be_repaired_again(guarded: bool) -> None:
    # The adapter reads step 256, so the layout of a chain of 257 steps is followed.
    longer = _checked(_long(MAX_CHAIN_STEPS), ("B", "V"))[0].chain
    broken = _chain(
        {**longer.inputs, "y": ("B", "K")}, (*longer.steps, Step("matmul", Ref(256), Ref("y"))), {}
    )
    found = _checked(broken, ("V", "K"), allow_guarded=guarded)
    assert str(found[0]) == "edge 256 -> node 257[0]: swapaxes(0, 1)"
    assert found[0].edits[0].adapter.view == sr.Known(True)  # type: ignore[union-attr]
    assert len(found[0].chain.steps) == 259


def test_a_chain_past_the_limit_may_have_conditional_repairs() -> None:
    # As a repaired chain may be: the walk is of all 257 steps.
    steps = (Step("matmul", Ref("x"), Ref("y")), *(Step("matmul", Ref(at), Ref("w")) for at in range(256)))
    long = _chain({"x": ("B", "D"), "y": ("C", "D"), "w": ("D", "D")}, steps, {})
    first = sr.repair_graph(long, allow_guarded=True, allow_insert=False)[0]
    assert (str(first), str(first.guard)) == ("no edit", "C == D")


# --- 3. Computed sizes past 10**15 ---


def _flat(size: int) -> Chain:
    return Chain({"x": (size, size)}, [Step("reshape", Ref("x"), (-1,)), Step("expand_dims", Ref(0), 5)])


@pytest.mark.parametrize("library", LIBRARIES)
def test_a_computed_size_past_the_limit_hides_no_repair(library: str) -> None:
    small, big = (_texts(_checked(_flat(size), library=library)) for size in (10**3, BIG))
    assert big == small
    assert big[:2] == ["node 1 (expand_dims): axis 5 -> 0", "node 1 (expand_dims): axis 5 -> 1"]


@pytest.mark.parametrize("max_edits", [1, 2])
@pytest.mark.parametrize(("steps", "edit"), [
    # An adapter reads the shape: of a view, of a new array, and of an array whose layout is not known.
    ([Step("expand_dims", Ref(0), 0), Step("matmul", Ref(1), Ref("z"))], "edge 1 -> node 2[0]: swapaxes(0, 1)"),
    ([Step("stack", [Ref(0), Ref(0)]), Step("matmul", Ref(1), Ref("v"))], "edge 1 -> node 2[0]: swapaxes(0, 1)"),
    ([
        Step("stack", [Ref(0), Ref(0)]), Step("swapaxes", Ref(1), 0, 1), Step("broadcast", Ref(2), Ref(2)),
        Step("matmul", Ref("u"), Ref(3)),
    ], "edge 3 -> node 4[1]: swapaxes(0, 1)"),
    # One edge of a join is adapted where the other operand is past the limit.
    ([Step("concatenate", [Ref(0), Ref("y")])], "edge y -> node 1[(0, 1)]: reshape((7,))"),
    ([Step("broadcast", Ref(0), Ref("v"))], "edge v -> node 1[1]: expand_dims(2)"),
    # No edit of a step gives the shape that this adapter does.
    ([Step("outer", Ref(0), Ref("c")), Step("matmul", Ref("u"), Ref(1))], "edge 1 -> node 2[1]: swapaxes(0, 1)"),
    # The edit is a slice of the long axis.
    ([Step("index", Ref(0), 0), Step("concatenate", [Ref(1), Ref(1)])], "node 1 (index): key 0 -> 0:1"),
])
def test_steps_and_adapters_read_a_computed_size_past_the_limit(steps: list[Step], edit: str, max_edits: int) -> None:
    inputs = {"x": (BIG, BIG, BIG), "y": (7, 1), "z": (1, 3), "v": (2, 5), "u": (5, 2), "c": (2,)}
    chain = Chain(inputs, [Step("reshape", Ref("x"), (-1,)), *steps])
    assert edit in _texts(_checked(chain, max_edits=max_edits, max_candidates=100))


def test_the_operand_of_a_join_past_the_limit_still_says_what_the_other_must_be() -> None:
    # Only torch's rule is asked about the other operands, since it drops those of shape `(0,)`.
    chain = Chain({"x": (2 * 10**6,) * 3, "y": (5 * 10**6, 2 * 10**6)}, [
        Step("reshape", Ref("x"), (-1,)), Step("concatenate", [Ref(0), Ref("y")], axis=1),
    ])
    assert _texts(_checked(chain, library="torch"))[:2] == [
        "node 0 (reshape): newshape (-1,) -> (5000000, -1)",
        "edge 0 -> node 1[(0, 0)]: reshape((5000000, 1600000000000))",
    ]


def test_a_key_that_takes_an_axis_longer_than_a_range_can_count() -> None:
    chain = Chain({"x": (BIG, BIG, BIG, 3)}, [
        Step("reshape", Ref("x"), (-1, 3)), Step("index", Ref(0), (slice(None), None, 0)),
        Step("reduce", Ref(1), axis=-1), Step("expand_dims", Ref(2), 2),
    ])
    assert "node 1 (index): key (:, None, 0) -> (:, None, 0, None)" in _texts(_checked(chain))


def test_a_size_the_caller_gives_is_held_to_the_limit() -> None:
    # The step that reads the input is refused, and so is an edit or an adapter that would write out such a size.
    for shape in ((10**16, "n"), ("n", 10**16)):
        chain = Chain({"x": shape, "w": ("n", "k")}, [Step("matmul", Ref("x"), Ref("w"))])
        for options in ({}, {"max_edits": 2}, {"allow_guarded": True}):
            assert sr.repair_graph(chain, **options) == ()
    for repair in _checked(Chain({"x": (BIG, BIG)}, [
        Step("reshape", Ref("x"), (-1,)), Step("matmul", Ref(0), Ref("x")),
    ]), max_edits=2, max_candidates=1000):
        assert str(BIG**2) not in str(repair)


def test_conditional_repairs_read_a_computed_size_past_the_limit() -> None:
    chain = Chain({"x": ("n", BIG, BIG), "y": ("m", "p")}, [
        Step("reshape", Ref("x"), ("n", -1)),
        Step("broadcast", Ref(0), Ref("y")),
        Step("concatenate", [Ref(1), Ref(0)], axis=0),
    ])
    found = _checked(chain, allow_guarded=True)
    assert _texts(found)[:2] == ["no edit", "no edit"]
    assert str(found[0].guard) == f"n >= 2 and (m == n or m == 1) and (p == 1 or p == {BIG**2})"
    # `m == 1` writes the shape of step 0 anew before step 3 reads it again.
    again = Chain({"x": (BIG, BIG), "y": ("m", "p")}, [
        Step("reshape", Ref("x"), (-1,)), Step("squeeze", Ref("y"), 0), Step("broadcast", Ref(0), Ref(1)),
        Step("concatenate", [Ref(2), Ref(0)]),
    ])
    first = _checked(again, allow_guarded=True)[0]
    assert (str(first), str(first.guard)) == ("no edit", f"m == 1 and (p == 1 or p == {BIG**2})")
    # What an adapter gives is computed too.
    turned = Chain({"x": (BIG, BIG), "w": ("p", "m")}, [
        Step("reshape", Ref("x"), (-1,)), Step("stack", [Ref(0), Ref(0)]), Step("matmul", Ref(1), Ref("w")),
    ])
    guards = {str(repair): str(repair.guard) for repair in _checked(turned, allow_guarded=True)}
    assert guards["edge 1 -> node 2[0]: swapaxes(0, 1)"] == "p == 2"
    assert guards["edge w -> node 2[1]: swapaxes(0, 1)"] == f"m == {BIG**2}"


def test_a_computed_shape_of_more_than_32_axes_hides_no_repair() -> None:
    chain = Chain({"x": (1,) * 32}, [Step("expand_dims", Ref("x"), 0), Step("expand_dims", Ref(0), 99)])
    # As many as the search tries of one step, and as many as for an operand of 31 axes.
    assert len(_checked(chain)) == len(_checked(Chain({"x": (1,) * 31}, chain.steps))) == 32


# --- 4. and 5. The text of an edit ---


@pytest.mark.parametrize("step", [
    Step("reduce", Ref("x"), axis=-1), Step("reduce", Ref("x"), -1), Step("arg_reduce", Ref("x"), axis=-1),
    Step("reduce_shape", "sum", Ref("x"), axis=-1), Step("reduce", Ref("x"), axis=-1, keepdims=False),
])
def test_the_text_names_the_default_of_keepdims(step: Step) -> None:
    chain = Chain({"x": (4, 3)}, [step, Step("broadcast", Ref("x"), Ref(0))])
    assert _texts(_checked(chain, (4, 3)))[0] == f"node 0 ({step.rule}): keepdims False -> True"


def test_the_text_of_an_axis_no_longer_kept() -> None:
    chain = Chain({"x": ("B", "N")}, [Step("reduce", Ref("x"), axis=-1, keepdims=True)])
    assert "node 0 (reduce): keepdims True -> False" in _texts(_checked(chain, ("B",)))


@pytest.mark.parametrize("rule", ["matmul", "dot", "inner", "tensordot"])
def test_the_text_names_operands_exchanged_by_keyword(rule: str) -> None:
    inputs = {"x": ("A", "B"), "w": ("C", "A")}
    expect: tuple[str, ...] = ("C", "B")
    if rule == "inner":
        inputs, expect = {"x": ("A", "B"), "w": ("C", "B")}, ("C", "A")
    rest = {"axes": 1} if rule == "tensordot" else {}
    want = f"node 0 ({rule}): args (Ref(to='x'), Ref(to='w')) -> (Ref(to='w'), Ref(to='x'))"
    for step in (
        Step(rule, a=Ref("x"), b=Ref("w"), **rest),
        Step(rule, b=Ref("w"), a=Ref("x"), **rest),
        Step(rule, Ref("x"), b=Ref("w"), **rest),
        Step(rule, Ref("x"), Ref("w"), **rest),
    ):
        assert _texts(_checked(Chain(inputs, [step]), expect))[0] == want
    # Operands and axes given by position are still told together.
    if rule == "tensordot":
        step = Step(rule, Ref("x"), Ref("w"), 1)
        assert _texts(_checked(Chain(inputs, [step]), expect))[0] == want.replace("'w'))", "'w'), 1)").replace(
            "'x'))", "'x'), 1)")


# --- 6. `stack` with `axis=None` ---


def test_mlx_repairs_stack_with_no_axis() -> None:
    mlx = sr.library("mlx")
    found = mlx.repairs("stack", [(3, 4), (3, 4)], axis=None)
    assert (str(found[0]), found[0].result) == ("no edit", (2, 3, 4))
    assert found == mlx.repairs("stack", [(3, 4), (3, 4)], axis=0)
    assert [str(repair) for repair in mlx.repairs(mlx.stack, [("n", "k"), ("k", "n")], (2, "n", "k"), axis=None)] == [
        "operand 1: swap axes -2 and -1"
    ]
    for library in LIBRARIES:
        if library != "mlx":
            with pytest.raises(ValueError, match="stack takes an integer axis, not None"):
                sr.library(library).repairs("stack", [(3, 4), (3, 4)], axis=None)


def test_mlx_repairs_a_step_that_stacks_with_no_axis() -> None:
    chain = Chain({"x": (3, 4)}, [Step("stack", [Ref("x"), Ref("x")], axis=None)])
    assert _texts(_checked(chain, (2, 3, 4), library="mlx")) == ["no edit"]
    assert _texts(_checked(chain, (3, 2, 4), library="mlx"))[0] == "node 0 (stack): axis None -> 1"


# --- 7. An operand with a run of axes ---


def test_an_operand_with_a_run_gets_no_adapter() -> None:
    # As docs/guide/graph-repairs.md says: `synthesize_adapter` takes no run.
    found = {}
    for lead in ("b", "*B"):
        shape = (lead, "n", "k")
        chain = Chain({"x": shape, "y": shape}, [Step("matmul", Ref("x"), Ref("y"))])
        found[lead] = _texts(_checked(chain, (lead, "n", "n")))
    assert found == {"b": ["edge y -> node 0[1]: swapaxes(1, 2)"], "*B": []}

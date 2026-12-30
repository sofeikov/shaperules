"""Regression tests for the rules and matching items in issue #470."""
from __future__ import annotations

import numpy as np
import pytest

import shaperules as sr
from shaperules import Bindings, Facts, FoundRule, Known, Refused, Unknown, dim, functions

from .oracle import numpy_only


@numpy_only
@pytest.mark.parametrize(
    "target",
    [
        str(2**63),
        f"({2**63},)",
        (str(2**63),),
        (str(2**63), 2),
        str(-2**63 - 1),
        (str(-2**63 - 1),),
        f"{2**63 - 1} + 1",
    ],
)
def test_docs6_broadcast_to_and_like_text_past_intp(target: object) -> None:
    bcast = sr.broadcast_to((1,), target)  # type: ignore[arg-type]
    assert isinstance(bcast, Refused)
    assert bcast.refusal.kind == "argument-overflow"
    assert bcast.refusal.raises == "ValueError"

    liked = sr.like((1,), target)  # type: ignore[arg-type]
    assert isinstance(liked, Refused)
    assert liked.refusal.kind == "argument-overflow"
    assert liked.refusal.raises == "ValueError"


@numpy_only
@pytest.mark.parametrize(
    "target",
    ["-1, 3", "(-1, 3)", ("-1", 3), "0-1, 3", "-2, 3"],
)
def test_rules3_broadcast_to_negative_text_numpy(target: object) -> None:
    answer = sr.broadcast_to("4, 3", target)  # type: ignore[arg-type]
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "broadcast-to-negative"
    assert answer.refusal.raises == "ValueError"


@numpy_only
def test_rules3_broadcast_to_negative_text_torch() -> None:
    torch_rules = sr.library("torch")
    assert torch_rules.broadcast_to("4, 3", "-1, 3") == Known((4, 3))
    assert torch_rules.broadcast_to((4, 3), ("-1", 3)) == Known((4, 3))
    assert torch_rules.broadcast_to("4, 3", "(-1, 3)") == Known((4, 3))
    neg = torch_rules.broadcast_to("4, 3", "-2, 3")
    assert isinstance(neg, Refused)
    assert neg.refusal.kind == "broadcast-to"
    empty = torch_rules.broadcast_to((0,), "-2, -1")
    assert isinstance(empty, Unknown)


@numpy_only
def test_realfacts1_reshape_fewer_elements_than_row() -> None:
    refused = sr.reshape((3,), (-1, "k"), facts=Facts().at_least("k", 4))
    assert isinstance(refused, Refused)
    assert refused.refusal.kind == "reshape-size"

    sym = sr.reshape(("n",), (-1, "n + 1"), facts=Facts().at_least("n", 1))
    assert isinstance(sym, Refused)
    assert sym.refusal.kind == "reshape-size"

    # When k == 3 is still allowed, (-1, k) can be (1, 3).
    possible = sr.reshape((3,), (-1, "k"), facts=Facts().at_least("k", 3))
    assert isinstance(possible, Unknown)

    # An empty array reshapes to (0, k) even when k >= 4.
    assert sr.reshape((0,), (-1, "k"), facts=Facts().at_least("k", 4)) == Known((0, dim("k")))

    # Without n >= 1, n == 0 can reshape to (0, 1).
    zero_ok = sr.reshape(("n",), (-1, "n + 1"))
    assert isinstance(zero_ok, Unknown)
    assert isinstance(zero_ok.likely, Refused)


@numpy_only
def test_siblings5_reshape_negative_when_large_likely() -> None:
    empty = sr.reshape((0,), (0, "1-n"))
    assert isinstance(empty, Unknown)
    assert isinstance(empty.likely, Refused)
    assert empty.likely.refusal.kind == "reshape-size"

    # Under NumPy, 1-n is negative for large n and is read as -1 -> (2, 3).
    filled = sr.reshape((6,), (2, "1-n"))
    assert isinstance(filled, Unknown)
    assert filled.likely == Known((2, 3))

    two = sr.reshape((6,), ("1-n", "1-m"))
    assert isinstance(two, Unknown)
    assert isinstance(two.likely, Refused)
    assert two.likely.refusal.kind == "reshape-two-unknowns"

    # Under torch, 1-n <= -2 for large n is refused.
    torch_empty = sr.library("torch").reshape((0,), (0, "1-n"))
    assert isinstance(torch_empty, Unknown)
    assert isinstance(torch_empty.likely, Refused)
    assert torch_empty.likely.refusal.kind == "reshape-size"

    torch_filled = sr.library("torch").reshape((6,), (2, "1-n"))
    assert isinstance(torch_filled, Unknown)
    assert isinstance(torch_filled.likely, Refused)
    assert torch_filled.likely.refusal.kind == "reshape-size"

    # Under MLX, negative size below -1 has no likely shape.
    mlx_empty = sr.library("mlx").reshape((0,), (0, "1-n"))
    assert isinstance(mlx_empty, Unknown)
    assert mlx_empty.likely is None


@numpy_only
def test_siblings5_reshape_many_doubtful_negative_when_large() -> None:
    many = sr.reshape((0,), (0, "1-n", "1-m", "1-k", "1-j"))
    assert isinstance(many, Unknown)
    assert many.likely is None


@numpy_only
def test_matching1_match_shapes_order_independent() -> None:
    expected = Known(Bindings(dims={"a": 13, "b": 8, "c": 8}))
    assert sr.match_shapes({"x": ("a+b+c", "a*a+b*c")}, {"x": (29, 233)}) == expected
    assert sr.match_shapes({"x": ("a*a+b*c", "a+b+c")}, {"x": (233, 29)}) == expected


@numpy_only
def test_matching2_function_shape_contradictory_raise_pattern() -> None:
    # numpy.take has raise pattern 0*+ (axis 0 is 0 and index length >= 1).
    same = sr.function_shape("numpy.take", ("n", "n"), ("n",), settings={"axis": 0})
    assert isinstance(same, Unknown)
    assert "n == 0 and n >= 1" not in same.reason
    assert "raises IndexError" not in same.reason

    shorter = sr.function_shape("numpy.take", ("n", "n"), ("n-1",), settings={"axis": 0})
    assert isinstance(shorter, Unknown)
    assert "raises IndexError" not in shorter.reason

    linked = sr.function_shape(
        "numpy.take", ("n", "n"), ("k",), settings={"axis": 0}, facts=Facts().equal("n", "k")
    )
    assert isinstance(linked, Unknown)
    assert "raises IndexError" not in linked.reason

    # When n == 0 and n + 1 >= 1 can hold together, the raise doubt stays.
    longer = sr.function_shape("numpy.take", ("n", "n"), ("n+1",), settings={"axis": 0})
    assert isinstance(longer, Unknown)
    assert "n == 0 and n+1 >= 1" in longer.reason


@numpy_only
def test_matching3_register_list_ranks_leaves_no_empty_entry() -> None:
    name = "test.issue470_list_ranks"
    with pytest.raises(TypeError, match="ranks is a tuple"):
        functions.register(name, FoundRule(ranks=[1], results=(("a0",),)))  # type: ignore[arg-type]
    assert name not in functions.function_names()
    assert functions.found_rules(name) == ()

    with pytest.raises(ValueError, match="not the ranks"):
        functions.register(name, FoundRule(ranks=(True,), results=(("a0",),)))
    assert name not in functions.function_names()

    with pytest.raises(ValueError, match="not the ranks"):
        functions.register(name, FoundRule(ranks=(1.0,), results=(("a0",),)))  # type: ignore[arg-type]
    assert name not in functions.function_names()


@numpy_only
def test_matching5_register_numpy_int_replaces_python_int() -> None:
    name = "test.issue470_np_int_setting"
    try:
        functions.register(name, FoundRule(ranks=(1,), results=(("a0",),), settings=(("axis", 0),)))
        with pytest.raises(ValueError, match="already"):
            functions.register(name, FoundRule(ranks=(1,), results=(("2*a0",),), settings=(("axis", np.int64(0)),)))
        functions.register(
            name, FoundRule(ranks=(1,), results=(("2*a0",),), settings=(("axis", np.int64(0)),)), replace=True
        )
        assert len(functions.found_rules(name)) == 1
        assert sr.function_shape(name, ("n",), settings={"axis": 0}).likely == Known((dim("2*n"),))
        assert sr.function_shape(name, ("n",), settings={"axis": np.int32(0)}).likely == Known((dim("2*n"),))

        # Python int replaces NumPy int too, and bool/float stay distinct.
        functions.register(name, FoundRule(ranks=(1,), results=(("3*a0",),), settings=(("axis", False),)))
        functions.register(name, FoundRule(ranks=(1,), results=(("4*a0",),), settings=(("axis", 0.0),)))
        functions.register(
            name, FoundRule(ranks=(1,), results=(("5*a0",),), settings=(("axis", 0),)), replace=True
        )
        assert len(functions.found_rules(name)) == 3
        assert sr.function_shape(name, ("n",), settings={"axis": 0}).likely == Known((dim("5*n"),))
        assert sr.function_shape(name, ("n",), settings={"axis": False}).likely == Known((dim("3*n"),))
        assert sr.function_shape(name, ("n",), settings={"axis": 0.0}).likely == Known((dim("4*n"),))
    finally:
        functions.unregister(name)

    nested = "test.issue470_np_int_nested"
    try:
        functions.register(nested, FoundRule(ranks=(1,), results=(("a0",),), settings=(("x", ((1,),)),)))
        functions.register(
            nested, FoundRule(ranks=(1,), results=(("2*a0",),), settings=(("x", ((np.uint8(1),),)),)), replace=True
        )
        assert len(functions.found_rules(nested)) == 1
        assert sr.function_shape(nested, ("n",), settings={"x": ((1,),)}).likely == Known((dim("2*n"),))
    finally:
        functions.unregister(nested)

"""Hashing invariants for `Step`, `Chain`, `GuardParts`, `GraphRepair`, and peers."""
from __future__ import annotations

import copy
import functools
import pickle
from types import MappingProxyType
from typing import Any

import pytest

import shaperules as sr
from shaperules import layout
from shaperules.cases import TRUE
from shaperules.chains import Chain, GuardParts, Open, Path, Precondition, Ref, Step
from shaperules.facts import Facts
from shaperules.graph import EdgeEdit, GraphRepair, StepEdit
from shaperules.matching import Bindings


def _assert_hash_eq(a: Any, b: Any) -> None:
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1
    assert {a: "v"}[b] == "v"


def test_step_hash_simple_and_collections() -> None:
    s1 = Step("squeeze", Ref("x"))
    s2 = Step("squeeze", Ref("x"))
    s3 = Step("squeeze", Ref("y"))
    _assert_hash_eq(s1, s2)
    assert s1 != s3
    assert len({s1, s2, s3}) == 2

    @functools.lru_cache(maxsize=8)
    def describe(step: Step) -> str:
        return step.rule.value

    assert describe(s1) == "squeeze"
    assert describe(s2) == "squeeze"
    assert describe.cache_info().hits == 1


def test_step_hash_kwargs_order_and_numeric_equality() -> None:
    s1 = Step("reduce_shape", "sum", Ref("x"), axis=0, keepdims=True)
    s2 = Step("reduce_shape", "sum", Ref("x"), keepdims=True, axis=0)
    _assert_hash_eq(s1, s2)

    s_bool = Step("reduce_shape", "sum", Ref("x"), axis=0, keepdims=True)
    s_int = Step("reduce_shape", "sum", Ref("x"), axis=0, keepdims=1)
    _assert_hash_eq(s_bool, s_int)

    s_kw_a = Step("function_shape", "foo", Ref("x"), alpha=1, beta=2)
    s_kw_b = Step("function_shape", "foo", Ref("x"), beta=2, alpha=1)
    _assert_hash_eq(s_kw_a, s_kw_b)


def test_step_hash_list_slice_and_nested_containers() -> None:
    concat1 = Step("concatenate", [Ref("x"), Ref("y")], axis=0)
    concat2 = Step("concatenate", [Ref("x"), Ref("y")], axis=0)
    concat_tuple = Step("concatenate", (Ref("x"), Ref("y")), axis=0)
    _assert_hash_eq(concat1, concat2)
    assert concat1 != concat_tuple

    idx_list = Step("index", Ref("x"), [0, 1])
    _assert_hash_eq(idx_list, Step("index", Ref("x"), [0, 1]))

    pad_step = Step("pad", Ref("x"), [(1, 1)])
    _assert_hash_eq(pad_step, Step("pad", Ref("x"), [(1, 1)]))

    # `slice` is unhashable in Python 3.11; `_hash_value` handles it explicitly.
    sl1 = Step("index", Ref("x"), slice(1, 5, 2))
    sl2 = Step("index", Ref("x"), slice(1, 5, 2))
    _assert_hash_eq(sl1, sl2)

    sl_sym1 = Step("index", Ref("x"), slice(None, sr.dim("n"), 2))
    sl_sym2 = Step("index", Ref("x"), slice(None, sr.dim("n"), 2))
    _assert_hash_eq(sl_sym1, sl_sym2)

    # Nested dict vs MappingProxyType with keys in different orders.
    n1 = Step("function_shape", "f", Ref("x"), cfg={"a": [1, slice(0, 2)], "b": {"k": 1, "m": 2}})
    n2 = Step("function_shape", "f", Ref("x"), cfg=MappingProxyType({"b": {"m": 2, "k": 1}, "a": [1, slice(0, 2)]}))
    _assert_hash_eq(n1, n2)

    # Defensively copied lists stay lists and keep equality/hash.
    raw = [Ref("x"), Ref("y")]
    snap = Step("concatenate", raw, axis=0)
    before = hash(snap)
    raw.append(Ref("z"))
    assert hash(snap) == before
    assert snap.args == ([Ref("x"), Ref("y")],)
    assert type(snap.args[0]) is list


def test_step_hash_unhashable_foreign_value_raises() -> None:
    bad = Step("function_shape", "f", Ref("x"), extra={1, 2})
    with pytest.raises(TypeError):
        hash(bad)

    bad_nested = Step("function_shape", "f", Ref("x"), extra=[{"k": bytearray(b"x")}])
    with pytest.raises(TypeError):
        hash(bad_nested)


def test_chain_hash_orders_pickle_deepcopy_and_cache() -> None:
    step_a = Step("concatenate", [Ref("x"), Ref("y")], axis=0)
    step_b = Step("index", Ref(0), slice(0, 2))
    lx = layout.c_order(("n", 1))
    ly = layout.c_order((2, 3))

    c1 = Chain({"x": ("n", 1), "y": (2, 3)}, [step_a, step_b], layouts={"x": lx, "y": ly})
    c2 = Chain({"y": (2, 3), "x": ("n", 1)}, [step_a, step_b], layouts={"y": ly, "x": lx})
    _assert_hash_eq(c1, c2)

    c_diff = Chain({"x": ("n", 1), "y": (2, 4)}, [step_a, step_b])
    assert c1 != c_diff
    assert len({c1, c2, c_diff}) == 2

    @functools.lru_cache(maxsize=8)
    def step_count(chain: Chain) -> int:
        return len(chain.steps)

    assert step_count(c1) == 2
    assert step_count(c2) == 2
    assert step_count.cache_info().hits == 1

    restored = pickle.loads(pickle.dumps(c1))
    _assert_hash_eq(c1, restored)
    copied = copy.deepcopy(c1)
    _assert_hash_eq(c1, copied)
    assert repr(c1) == repr(restored)


def test_guard_parts_hash_solved_order_and_pickle() -> None:
    chain = Chain({"x": ("n", "m"), "w": ("k", "d")}, [Step("matmul", Ref("x"), Ref("w"))])
    parts = sr.requires(chain).parts()
    _assert_hash_eq(parts, pickle.loads(pickle.dumps(parts)))
    _assert_hash_eq(parts, copy.deepcopy(parts))

    g1 = GuardParts((frozenset({"a", "b"}),), {"x": 1, "y": sr.dim("2*a")}, Facts(), (), TRUE)
    g2 = GuardParts((frozenset({"a", "b"}),), MappingProxyType({"y": sr.dim("2*a"), "x": 1}), Facts(), (), TRUE)
    _assert_hash_eq(g1, g2)
    _assert_hash_eq(g1, pickle.loads(pickle.dumps(g1)))


def test_graph_repair_and_edits_hash() -> None:
    chain = Chain({"x": (2, 3)}, [Step("squeeze", Ref("x"))])
    repaired = sr.repair_graph(chain)[0]
    _assert_hash_eq(repaired, pickle.loads(pickle.dumps(repaired)))
    _assert_hash_eq(repaired, copy.deepcopy(repaired))

    r1 = GraphRepair((), chain, {"x": (2, 3), 0: (2, 3)}, (2, 3), TRUE)
    r2 = GraphRepair((), chain, MappingProxyType({0: (2, 3), "x": (2, 3)}), (2, 3), TRUE)
    _assert_hash_eq(r1, r2)

    se1 = StepEdit(0, Step("squeeze", Ref("x")), Step("reduce_shape", "sum", Ref("x"), axis=0, keepdims=True))
    se2 = StepEdit(0, Step("squeeze", Ref("x")), Step("reduce_shape", "sum", Ref("x"), keepdims=True, axis=0))
    _assert_hash_eq(se1, se2)

    adapter = sr.synthesize_adapter((2, 3), (3, 2))[0]
    ee1 = EdgeEdit(0, 0, Ref("x"), adapter)
    ee2 = EdgeEdit(0, 0, Ref("x"), adapter)
    _assert_hash_eq(ee1, ee2)


def test_precondition_path_open_and_bindings_hash() -> None:
    chain = Chain({"x": ("n", "m")}, [Step("matmul", Ref("x"), Ref("x"))])
    pre = sr.requires(chain)
    assert isinstance(pre, Precondition)
    _assert_hash_eq(pre, pickle.loads(pickle.dumps(pre)))

    path = Path(TRUE, (1, 2))
    _assert_hash_eq(path, Path(TRUE, (1, 2)))

    opened = Open(0, TRUE, "reason")
    _assert_hash_eq(opened, Open(0, TRUE, "reason"))

    b1 = Bindings({"a": 2, "b": 3}, {"B": (4, 5), "C": (6,)})
    b2 = Bindings({"b": 3, "a": 2}, {"C": (6,), "B": (4, 5)})
    _assert_hash_eq(b1, b2)

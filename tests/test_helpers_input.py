"""The helpers outside the rules read sizes as the rules do, and raise TypeError or ValueError for bad input (#131)."""
from __future__ import annotations

import copy
import pickle
from collections.abc import Callable

import pytest

import shaperules as sr
from shaperules import dims


def test_the_size_helpers_read_text_as_a_size() -> None:
    assert sr.fmt_shape(("n", 3)) == "(n, 3)"
    assert sr.fmt_shape("*B, n") == "(*B, n)"
    assert sr.fmt("n+1") == "n+1"
    assert sr.fmt("*B") == "*B"
    assert sr.substitute("n+1", {"n": 2}) == 3
    assert dims.at_least("n+1", 1)
    assert dims.at_most("n", 3, sr.Facts().at_most("n", 2))
    assert dims.can_be("n", 1)
    assert dims.bounds("n+1") == (1, None)
    assert dims.bounds(-2) == (-2, -2)
    assert dims.equal("n+m", "m+n")
    assert dims.unequal("n", "n+1")


@pytest.mark.parametrize(
    "call",
    [
        lambda: sr.fmt(2.5),
        lambda: sr.fmt_shape((None,)),
        lambda: sr.substitute(2.5, {}),
        lambda: dims.at_least(None, 1),
        lambda: dims.can_be(object(), 1),
        lambda: dims.bounds(1.5),
        lambda: dims.equal(sr.sym("n"), True),
        lambda: sr.parse(3),
        lambda: sr.sym(3),
        lambda: sr.Run(3),
        lambda: sr.as_shape(None),
        lambda: sr.Facts().holds(3),
        lambda: sr.Facts().holds({}, runs=3),
        lambda: sr.repairs("broadcast", [(2, 3), (3,)], facts=3),
        lambda: sr.argwhere((2, 3)),
        lambda: sr.nonzero((2, 3)),
        lambda: sr.flatnonzero((2, 3)),
        lambda: sr.slice_length(5, 2),
        lambda: sr.function_shape("numpy.kron", (2,), (3,), settings=3),
        lambda: sr.like(None, new_shape=(2, 2)),
        lambda: sr.substitute(sr.dim("n + 2"), {"n": 2.5}),
        lambda: sr.substitute(sr.dim("n + 2"), {"n": True}),
        lambda: sr.substitute_shape(("n",), {"n": "3"}),
    ],
)
def test_a_value_of_the_wrong_kind_is_a_type_error(call: Callable[[], object]) -> None:
    with pytest.raises(TypeError):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: sr.substitute(sr.dim("n + 2"), {"n": -1}),
        lambda: sr.substitute_shape(("n",), {"n": -1}),
        lambda: sr.as_shape("(n,,3)"),
        lambda: sr.as_shape("(,)"),
        lambda: sr.as_shape("n,,"),
        lambda: sr.dim("(" * 1000 + "n" + ")" * 1000),
        lambda: sr.dim("-" * 5000 + "n"),
    ],
)
def test_a_malformed_value_is_a_value_error(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()


def test_one_comma_after_the_last_item_is_read() -> None:
    assert sr.as_shape("(n,)") == (sr.sym("n"),)
    assert sr.as_shape("()") == ()
    assert sr.as_shape("") == ()
    assert sr.as_shape("n, 3,") == (sr.sym("n"), 3)


def test_a_numpy_integer_is_a_size_to_substitute() -> None:
    np = pytest.importorskip("numpy")
    assert sr.substitute("n+1", {"n": np.int64(2)}) == 3


def test_a_long_formula_is_read_without_recursion() -> None:
    assert sr.dim("+".join(["n"] * 1000)) == sr.dim("1000*n")
    assert sr.dim("+".join(["n"] * 500) + "-" + "-".join(["n"] * 499)) == sr.sym("n")
    assert sr.dim("*".join(["2"] * 100) + "*n") == sr.dim(f"{2 ** 100}*n")
    assert sr.dim(" + ".join(f"n{i}" for i in range(40))) == sr.dim(" + ".join(f"n{i}" for i in reversed(range(40))))
    assert sr.dim("n - m + k") == sr.dim("k + n - m")
    assert sr.dim("2*n*3 + 1 - n") == sr.dim("5*n + 1")


def test_facts_pickle_and_copy() -> None:
    facts = sr.Facts().at_least("n", 1).at_most("k", "n").rank_at_least("B", 2)
    again = pickle.loads(pickle.dumps(facts))
    assert again == facts
    assert repr(again) == repr(facts)
    assert again.bounds(sr.dim("k")) == facts.bounds(sr.dim("k"))
    assert pickle.loads(pickle.dumps(sr.Facts())) == sr.Facts()
    assert copy.copy(facts) is facts
    assert copy.deepcopy(facts) is facts
    assert sr.broadcast(("n",), (1,), facts=again) == sr.broadcast(("n",), (1,), facts=facts)


@pytest.mark.parametrize("settings", [{}, {"x64": True}])
def test_a_library_pickles_to_the_same_object(settings: dict[str, bool]) -> None:
    for name in ("numpy", "torch", "jax"):
        if name != "jax" and settings:
            continue
        rules = sr.library(name, **settings)
        assert pickle.loads(pickle.dumps(rules)) is rules
        assert copy.deepcopy(rules) is rules


def test_a_size_has_no_operators() -> None:
    n, m = sr.sym("n"), sr.sym("m")
    for call in (
        lambda: n * 0,
        lambda: 2 * n,
        lambda: n + m,
        lambda: (1, 2) + n,
        lambda: n < m,
        lambda: n <= m,
        lambda: n > m,
        lambda: n >= m,
    ):
        with pytest.raises(TypeError):
            call()
    assert n == sr.sym("n")
    assert n != m
    assert hash(n) == hash(sr.sym("n"))

"""Regression tests for issue #514: names in `reshape`, `dataclasses.replace`, `nan` settings and argument checks."""
from __future__ import annotations

import copy
import dataclasses
import itertools
import pickle
import random
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import Facts, FoundRule, IntArray, Known, Mask, Refused, Unknown, dtypes, functions, layout
from shaperules.chains import Chain, Ref, Step

# --- items 1 and 2: the size for -1 ---------------------------------------------------------------------------


def _reshaped(shape: tuple[Any, ...], new: tuple[Any, ...], facts: Facts) -> str:
    return sr.fmt_shape(sr.reshape(shape, new, facts=facts).unwrap())


def test_the_size_for_minus_one_keeps_to_the_names_of_the_call() -> None:
    facts = Facts().equal("m", "n").at_least("m", 1)
    assert _reshaped(("m", "a//2"), ("n", -1), facts) == "(n, a//2)"
    assert _reshaped(("m", "a//2"), ("n", -1), facts.equal("a", "h*w")) == "(n, a//2)"
    # Every name of the call is one value that the call cannot write.
    square = Facts().equal("w", "b").equal("n", "b").equal("b", "h*m").at_least("b", 1)
    assert _reshaped(("w", "(n*n)//3"), (-1, "b"), square) == "(b*b//3, b)"
    # `b` is written by no name of the call, and `w` is, by `b`.
    twice = Facts().equal("w", "2*b").equal("b", "2*a*h + 1").at_least("w", 1)
    assert _reshaped(("w", "b//4", "w+1"), (-1, "b", 2), twice) == "(2*b*(b//4)+b//4, b, 2)"


def test_the_size_for_minus_one_uses_another_name_where_the_call_cannot_write_it() -> None:
    facts = Facts().equal("a", "h*w").at_least("h", 1)
    assert _reshaped(("a",), ("h", -1), facts) == "(h, w)"


def test_the_size_for_minus_one_is_an_integer_where_a_fact_fixes_it() -> None:
    facts = Facts().at_least("n", 1).equal("m", 1)
    assert _reshaped(("3*n", "m+1"), ("3*n", -1, 2), facts) == "(3*n, 1, 2)"
    assert _reshaped(("n", "2*m"), ("n", -1), facts) == "(n, 2)"
    # As in 0.25.0, a size the facts were not needed for stays as it was written.
    assert _reshaped(("m",), (-1,), facts) == "(m,)"


NAMES = ("n", "m", "a", "h", "w")


def _size(draw: random.Random, names: list[str]) -> str:
    text = f"{draw.choice((1, 1, 2, 3))}*{draw.choice(names)}"
    if draw.random() < 0.4:
        text += draw.choice("+*") + draw.choice(names)
    return f"({text} + {draw.randint(0, 2)})//{draw.choice((2, 3))}" if draw.random() < 0.6 else text


def _facts(draw: random.Random) -> Facts:
    facts = Facts()
    for _ in range(draw.randint(1, 4)):
        name = draw.choice(NAMES)
        others = [other for other in NAMES if other != name]
        kind = draw.randrange(5)
        try:
            if kind == 0:
                facts = facts.equal(name, draw.choice(others))
            elif kind == 1:
                facts = facts.equal(name, f"{draw.choice(others)}*{draw.choice(others)} + {draw.randint(0, 1)}")
            elif kind == 2:
                facts = facts.equal(name, draw.randint(0, 3))
            elif kind == 3:
                facts = facts.at_least(name, 1)
            else:
                facts = facts.multiple_of(name, 2)
        except ValueError:  # This fact contradicts those before it.
            pass
    return facts


@pytest.mark.parametrize("seed", range(8))
def test_the_size_for_minus_one_by_brute_force(seed: int) -> None:
    """`(*rest, q)` into `(*rest, -1)`, some of `rest` under another name: right at every size, by the call's names."""
    draw = random.Random(seed)
    grid = [dict(zip(NAMES, sizes, strict=True)) for sizes in itertools.product(range(4), repeat=len(NAMES))]
    known = 0
    for _ in range(60):
        facts = _facts(draw)
        names = draw.sample(NAMES, 3)
        size, rest = _size(draw, names), [draw.choice([*names, "2"]) for _ in range(draw.randint(1, 2))]
        held = [
            draw.choice([other for other in NAMES if other == d or (d in NAMES and sr.dims.equal(d, other, facts))])
            if d in NAMES else d
            for d in rest
        ]
        call = (*held, size), (*rest, -1)
        answer = sr.reshape(*call, facts=facts)
        allowed = [sizes for sizes in grid if facts.holds(sizes)]
        for sizes in allowed:
            # Python reads the sizes, not the package.
            least = eval("*".join(rest), {}, sizes)
            if isinstance(answer, Known):
                shown = sr.fmt(answer.value[-1])
                assert least and eval(shown, {}, sizes) == eval(size, {}, sizes), (call, facts, shown, sizes)
            elif isinstance(answer, Refused):
                assert least == 0, (call, facts, sizes)
        if isinstance(answer, Known):
            known += 1
            assert set(sr.dims.names(answer.value)) <= set(sr.dims.names((*held, *rest, size))), (call, facts, answer)
    assert known >= 10


# --- item 3: `dataclasses.replace` on an `Unknown` ------------------------------------------------------------


@pytest.mark.parametrize("read_first", [False, True])
def test_replace_keeps_the_cases_of_an_unknown(read_first: bool) -> None:
    answer = sr.broadcast(("n",), (3,))
    assert isinstance(answer, Unknown)
    if read_first:
        assert answer.cases is not None
    other = dataclasses.replace(answer, reason="x")
    assert other.reason == "x" and other.cases is not None and other.cases == answer.cases
    assert dataclasses.replace(answer) == answer
    for same in (copy.copy(other), pickle.loads(pickle.dumps(other))):
        assert same == other and same.cases == answer.cases
    assert "_cases" not in repr(other) and Unknown.__match_args__ == ("reason", "likely", "doubts", "partial")


# --- item 4: a setting of `nan` -------------------------------------------------------------------------------


@pytest.fixture
def full() -> Any:
    yield "issue514.full"
    if "issue514.full" in functions.function_names():
        functions.unregister("issue514.full")


def _rule(value: object, size: str = "a") -> FoundRule:
    return FoundRule(ranks=(None,), results=((size,),), settings=(("fill_value", value),))


def test_a_found_rule_with_a_setting_of_nan_is_reached(full: str) -> None:
    settings = {"fill_value": float("nan")}
    functions.register(full, functions.find_rule(np.full, (None,), settings=settings))
    for given in (settings, {"fill_value": float("nan")}, {"fill_value": np.float32("nan")}):
        answer = sr.function_shape(full, "n", settings=given)
        assert isinstance(answer, Unknown) and answer.likely == Known((sr.dim("n"),))
    for other in (0.0, None, "nan", complex(float("nan"), 1), np.datetime64("NaT", "s")):
        assert _best(full, "n", other) is None


NAN = float("nan")


def _best(name: str, size: object, value: object) -> Any:
    answer = sr.function_shape(name, size, settings={"fill_value": value})
    assert isinstance(answer, Unknown)
    return answer.best()


@pytest.mark.parametrize(("held", "given"), [
    (NAN, float("nan")),
    (NAN, np.float64("nan")),
    (np.float32("nan"), NAN),
    (NAN, np.array(NAN)),
    (NAN, complex(NAN, 0)),
    (complex(1, NAN), np.complex64(complex(1, NAN))),
    ((0.0, (NAN, 1)), [0.0, [np.float16("nan"), 1]]),
    ((NAN, 1.0), np.array([NAN, 1.0])),
    (np.datetime64("NaT", "D"), np.datetime64("NaT", "s")),
])
def test_nan_is_one_setting_wherever_it_is(held: Any, given: Any, full: str) -> None:
    functions.register(full, _rule(held))
    assert _best(full, "n", given) == (sr.dim("n"),)
    # The registry's key agrees: a second rule for the setting would never be asked.
    again = _rule(functions._held(given) if not isinstance(given, np.ndarray) or given.ndim else NAN, "a+1")
    with pytest.raises(ValueError, match="registered already"):
        functions.register(full, again)
    functions.register(full, again, replace=True)
    assert len(functions.found_rules(full)) == 1
    assert _best(full, "n", given) == (sr.dim("n+1"),)


def test_values_that_hold_nan_apart_stay_apart(full: str) -> None:
    times = [np.datetime64("NaT", "s"), np.timedelta64("NaT", "s")]
    values = [NAN, complex(NAN, 1), complex(NAN, 2), complex(1, NAN), *times]
    for i, value in enumerate(values):
        functions.register(full, _rule(value, f"a+{i}"))
    for i, value in enumerate(values):
        assert _best(full, 1, value) == (1 + i,)


# --- item 6: `ufunc_table` and NumPy's error state ------------------------------------------------------------


@pytest.mark.parametrize("ufunc", [np.arctanh, np.divide, np.log, np.float_power], ids=lambda ufunc: ufunc.__name__)
def test_ufunc_table_does_not_read_the_error_state(ufunc: np.ufunc) -> None:
    table = dtypes.ufunc_table(ufunc)
    with np.errstate(all="raise"):
        before = np.geterr()
        assert dtypes.ufunc_table(ufunc) == table
        assert np.geterr() == before
    assert "#" not in dtypes.ufunc_table(np.arctanh).cells


# --- item 7: the sizes of an `IntArray` or a `Mask` -----------------------------------------------------------

WIDE = 10**15 + 1


@pytest.mark.parametrize("item", [
    IntArray((10**20,)), IntArray((2, WIDE)), IntArray((f"n + {WIDE}",)), IntArray((f"{WIDE}*n",)),
    Mask((10**20,)), Mask((3, WIDE), 1), Mask(("n",), WIDE), Mask((sr.ANY,), WIDE),
], ids=repr)
def test_an_array_in_a_key_is_held_to_the_limit_of_sizes(item: IntArray | Mask) -> None:
    for key in (item, (0, item), (item, None)):
        with pytest.raises(sr.UnsupportedArgument, match="key must be"):
            sr.index((3, 3), key)
        with pytest.raises(sr.UnsupportedArgument, match="key must be"):
            layout.index(layout.c_order((3, 3)), key)
    with pytest.raises(sr.UnsupportedArgument, match=r"not (IntArray|Mask) with an integer outside \[-10\*\*15"):
        sr.index((3, 3), item)
    if isinstance(item, Mask):
        for rule in (sr.nonzero, sr.argwhere, sr.flatnonzero):
            with pytest.raises(sr.UnsupportedArgument, match="mask must be a Mask"):
                rule(item)
    chain = Chain({"x": (3, 3)}, [Step("index", Ref("x"), item)])
    with pytest.raises(sr.UnsupportedArgument):
        sr.requires(chain)


def test_computed_sizes_past_the_limit_are_taken() -> None:
    side = 10**10
    assert sr.index((3,), IntArray((side, side))) == Known((side, side))
    assert sr.index((3, 10**15), (IntArray((10**15,)), None)) == Known((10**15, 1, 10**15))
    few = Mask((side, side), 7)
    for mask, count in ((few, 7), (~few, side**2 - 7), (~~few, 7), (~Mask((side, side), 0), side**2)):
        assert sr.index((side, side), mask) == Known((count,))
        assert sr.argwhere(mask) == Known((count, 2))
    some = Mask((side, side))
    assert sr.index((side, side), ~some) == Known((sr.dims.sub(side**2, some.length),))
    chain = Chain({"x": (side, side)}, [Step("index", Ref("x"), ~few), Step("reshape", Ref(0), (-1,))])
    assert sr.requires(chain).paths[0].shape == (side**2 - 7,)


# --- item 8: one size given as text ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mlx", "torch"])
def test_one_size_as_text_is_one_size(name: str) -> None:
    rules = sr.library(name)
    for text in ("n", " n ", "(n)", "n + 1", "3", "?", "-1"):
        for answer in (rules.broadcast_to((1,), text), rules.reshape(("n",), text)):
            assert isinstance(answer, Refused) and answer.refusal.kind == "shape-not-a-tuple", (text, answer)
    for text, shape in (("(n,)", ("n",)), ("n,", ("n",)), ("2, n", (2, "n"))):
        assert rules.broadcast_to((1,), text) == rules.broadcast_to((1,), shape) == Known(sr.as_shape(shape))
    # A run stands for several sizes: it is a shape.
    for text in ("*B", "(*B)"):
        assert rules.broadcast_to(("*B",), text) == Known(sr.as_shape("*B"))
        assert isinstance(rules.reshape(("n",), text), Unknown)
    for rule, shape in ((rules.broadcast_to, (1,)), (rules.reshape, (1,))):
        assert rule(shape, "()") == rule(shape, ()) and rule(shape, "") == rule(shape, ())
        with pytest.raises(ValueError, match="not a size formula"):
            rule(shape, "[n]")


@pytest.mark.parametrize("name", ["numpy", "jax", "array-api-strict"])
def test_one_size_as_text_is_taken_where_the_library_takes_one(name: str) -> None:
    rules = sr.library(name)
    for text in ("n", "(n)", "n,"):
        assert rules.broadcast_to((1,), text) == Known((sr.dim("n"),))
        if name != "array-api-strict":
            assert rules.reshape(("n",), text) == Known((sr.dim("n"),))
    # `like` stands for calls that take one size under every library that takes a shape.
    if name != "array-api-strict":
        assert rules.like((3,), "n") == Known((sr.dim("n"),))


# --- item 9: MLX's `argmax` of an empty array -----------------------------------------------------------------


def test_mlx_arg_reduce_names_what_argmax_raises() -> None:
    mlx = sr.library("mlx")
    for axis in (0, None):
        named = [mlx.arg_reduce((2, 0), axis), *(mlx.reduce_shape(name, (2, 0), axis) for name in ("argmax", "argmin"))]
        for answer in named:
            assert isinstance(answer, Refused)
            assert (answer.refusal.kind, answer.refusal.raises) == ("reduce-empty-array", "ValueError")


# --- item 10: torch's `broadcast_shapes` and NumPy integers ---------------------------------------------------


def test_torch_broadcast_takes_no_numpy_integer_in_a_shape() -> None:
    torch = sr.library("torch")
    two = np.int64(2)
    for shapes in (((two,), (2,)), ((2,), [1, two]), ((np.uint8(1),),), (("n", two), (2,))):
        with pytest.raises(sr.UnsupportedArgument, match="no NumPy integers.* under torch"):
            torch.broadcast(*shapes)
        # The rules of calls on tensors, whose shapes hold Python integers, answer as before.
        assert torch.broadcast_arrays(*shapes) == sr.broadcast(*shapes)
    assert torch.broadcast((2, 1), (3,), 3, "n, 1, 1") == sr.broadcast((2, 1), (3,), 3, "n, 1, 1")
    assert torch.where((two,), (2,), (1,)) == Known((2,))
    # A chain holds its inputs as Python integers.
    chain = Chain({"x": (two, 1), "y": (two,)}, [Step("broadcast", Ref("x"), Ref("y"))])
    assert torch.requires(chain).paths[0].shape == (2, 2)
    for name in ("numpy", "jax", "mlx", "array-api-strict"):
        assert sr.library(name).broadcast((two,), (2,)) == Known((2,))


# --- item 11: the guard that the docs describe ----------------------------------------------------------------


@pytest.mark.parametrize("widths", [(1, 0), (0, 1), (1, 1)])
def test_mlx_edge_padding_of_an_empty_axis_is_open_on_either_side(widths: tuple[int, int]) -> None:
    assert isinstance(sr.library("mlx").pad((0,), (widths,), "edge"), Unknown)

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
        # #151: facts that are not Facts, bounds that are not integers, values that are not conditions or sizes.
        lambda: dims.equal("n", "m", facts=3),  # type: ignore[arg-type]
        lambda: dims.unequal("n", "m", facts=3),  # type: ignore[arg-type]
        lambda: dims.bounds("n", facts=3),  # type: ignore[arg-type]
        lambda: dims.can_be("n", 3, facts=3),  # type: ignore[arg-type]
        lambda: dims.at_least("n", 1, facts=3),  # type: ignore[arg-type]
        lambda: dims.rank_low(sr.Run("B"), facts=3),  # type: ignore[arg-type]
        lambda: dims.rank_low(3),  # type: ignore[arg-type]
        lambda: sr.cases.compare("n", ">=", 1).under(3),  # type: ignore[arg-type]
        lambda: sr.cases.compare("n", ">=", 1).as_facts(3),  # type: ignore[arg-type]
        lambda: sr.cases.divides("n", 2).as_facts(3),  # type: ignore[arg-type]
        lambda: sr.cases.compare("n", ">=", 1).facts_part(3),  # type: ignore[arg-type]
        lambda: sr.cases.compare("n", ">=", 1).substitute(3),  # type: ignore[arg-type]
        lambda: sr.cases.compare("n", ">=", 1).substitute({"n": 2.5}),  # type: ignore[dict-item]
        lambda: sr.cases.compare("n", ">=", 1).substitute({"n": True}),
        lambda: sr.cases.compare("n", ">=", 1).substitute({3: 1}),  # type: ignore[dict-item]
        lambda: sr.cases.all_of(sr.cases.compare("n", ">=", 1)).under(3),  # type: ignore[arg-type]
        lambda: sr.broadcast(("n",), (3,)).cases.under(3),  # type: ignore[union-attr, arg-type]
        lambda: sr.cases.all_of("n"),  # type: ignore[arg-type]
        lambda: sr.cases.all_of(3),  # type: ignore[arg-type]
        lambda: sr.cases.any_of("n"),  # type: ignore[arg-type]
        lambda: dims.at_least(3, 2.5),  # type: ignore[arg-type]
        lambda: dims.at_least(3, None),  # type: ignore[arg-type]
        lambda: dims.at_most(3, True),
        lambda: dims.at_most("n", 2.5),  # type: ignore[arg-type]
        lambda: dims.can_be(3, 3.0),  # type: ignore[arg-type]
        lambda: dims.can_be("n", None),  # type: ignore[arg-type]
        lambda: sr.cases.divides("n", 2.5),  # type: ignore[arg-type]
        lambda: sr.cases.divides("n", True),
        lambda: sr.cases.compare("n", ">=", 1).holds({"n": 2.5}),  # type: ignore[dict-item]
        lambda: sr.cases.compare("n", ">=", 1).holds({"n": True}),
        lambda: sr.Facts().at_least("n", 1).holds({"n": 2.5}),  # type: ignore[dict-item]
        lambda: sr.Facts().at_least("n", 1).holds({"n": False}),
        lambda: sr.broadcast(("n",), (3,)).cases.at({"n": 2.5}),  # type: ignore[union-attr, dict-item]
        lambda: sr.substitute("n", {3: 1}),  # type: ignore[dict-item]
        lambda: dims.names(2.5),  # type: ignore[arg-type]
        lambda: sr.is_known(True),
        lambda: sr.is_known(2.5),  # type: ignore[arg-type]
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
        # #151: negative sizes, and sizes that substitution leaves never a size.
        lambda: sr.cases.compare("n", ">=", 1).holds({"n": -2}),
        lambda: sr.cases.compare("n", ">=", 1).substitute({"n": -1}),
        lambda: sr.cases.compare("n", ">=", 1).substitute({sr.dim("n + m"): 1}),
        lambda: sr.cases.compare("n", ">=", 1).substitute({"n": 1, sr.sym("n"): 2}),
        lambda: sr.Facts().holds({"n": -1}),
        lambda: sr.is_known(-1),
        lambda: sr.is_known("n +"),
        lambda: sr.substitute("a*c - 1", {"a": 0}),
        lambda: sr.substitute("c - a - 4", {"c": 3}),
        lambda: sr.substitute_shape(("c - a - 4",), {"c": 3}),
        lambda: sr.substitute("n + m", {sr.dim("n + m"): 1}),
        lambda: sr.substitute("n", {"n": 1, sr.sym("n"): 2}),
        lambda: dims.rank_low("B C"),
        lambda: dims.same_run("", "B"),
        lambda: sr.parse(sr.fmt(sr.fresh("k"))),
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


def test_a_run_is_given_as_a_run_or_its_name() -> None:
    facts = sr.Facts().rank_at_least("B", 2)
    for run in ("B", "*B", " *B ", sr.Run("B")):
        assert dims.rank_low(run, facts) == 2
        assert dims.same_run(run, "B")
    assert dims.rank_low("*?", facts) == 0
    assert not dims.same_run("*?", "*?")
    assert not dims.same_run("A", "B")


def test_names_and_is_known_read_a_size_as_dim_does() -> None:
    assert dims.names("n+m") == ("m", "n")
    assert dims.names(("n+m", 3, "*B", sr.Run("C"), "?")) == ("m", "n")
    assert dims.names(["k", "2*k"]) == ("k",)
    assert dims.names("*B") == ()
    assert sr.is_known("3") and sr.is_known(0)
    assert not sr.is_known("n") and not sr.is_known("?") and not sr.is_known(sr.ANY)


def test_a_division_has_no_operators() -> None:
    f = sr.Floor(sr.forms.atom("n"), 2)
    for call in (lambda: f * 0, lambda: 0 * f, lambda: f + f, lambda: (1,) + f, lambda: f < f, lambda: f >= f):
        with pytest.raises(TypeError):
            call()
    assert f == sr.Floor(sr.forms.atom("n"), 2)


def test_a_size_beside_a_numpy_integer() -> None:
    np = pytest.importorskip("numpy")
    n = sr.dim("n")
    three = np.int64(3)
    assert (n == three) is False and (three == n) is False
    assert n != three and three != n
    assert n not in [three]
    assert sr.dim("3") in [three]
    for call in (
        lambda: n + three,
        lambda: three + n,
        lambda: three * n,
        lambda: n * three,
        lambda: three < n,
        lambda: n >= three,
        lambda: np.int32(1) - n,
    ):
        with pytest.raises(TypeError):
            call()
    f = sr.Floor(sr.forms.atom("n"), 2)
    assert (f == three) is False
    with pytest.raises(TypeError):
        three * f


def test_substitute_takes_a_name_as_the_size_sym_returns() -> None:
    n = sr.sym("n")
    assert sr.substitute("n + 1", {n: 2}) == 3
    assert sr.fmt(sr.substitute("n + m", {n: 2})) == "m+2"
    assert sr.substitute_shape(("n", "k"), {n: 2, sr.sym("k"): 1}) == (2, 1)
    k = sr.fresh("k")
    assert sr.substitute(sr.dims.add(k, 1), {k: 4}) == 5
    assert sr.cases.compare(k, ">=", 1).holds({k: 1})
    assert sr.Facts().at_least(k, 2).holds({k: 1}) is False
    assert sr.substitute("n", {"n": 1, n: 1}) == 1


def test_substitute_refuses_a_formula_left_never_a_size() -> None:
    # A formula that may still be a size is kept: `n - m` is 0 where both are 0.
    assert sr.substitute("n - m + k", {"k": 0}) == sr.dims.sub("n", "m")
    assert sr.fmt(sr.substitute("a*c + 1", {"a": 0})) == "1"
    with pytest.raises(ValueError, match="whatever the other names are"):
        sr.substitute("a*c - 1", {"a": 0})


def test_a_name_has_one_spelling_in_nfkc() -> None:
    micro, mu = "\u00b5", "\u03bc"
    assert sr.dim(micro) == sr.sym(micro) == sr.sym(mu)
    facts = sr.Facts().at_least(micro, 1)
    assert sr.index((micro,), 0, facts=facts) == sr.Known(())
    assert sr.index((mu,), 0, facts=facts) == sr.Known(())
    assert sr.substitute(micro, {micro: 2}) == 2
    assert sr.substitute(mu, {micro: 2}) == 2
    assert sr.cases.compare(micro, ">=", 1).holds({mu: 1})
    assert facts.holds({micro: 0}) is False
    assert sr.sym("\ufb01") == sr.dim("fi")


def test_divisions_nested_deep_are_any() -> None:
    x = sr.sym("n")
    for _ in range(340):
        x = dims.floordiv(dims.add(x, "m"), 2)
    assert x is sr.ANY
    assert sr.fmt(x) == "?"
    assert isinstance(sr.broadcast((x,), (x,)), sr.Unknown)
    y = sr.sym("n")
    for _ in range(sr.forms.MAX_DEPTH):
        y = dims.floordiv(dims.add(y, "m"), 2)
    assert isinstance(y, sr.PolyForm)
    assert sr.forms.within(y) and not sr.forms.within(y, depth=sr.forms.MAX_DEPTH - 1)
    assert sr.parse(sr.fmt(y)) == y
    assert dims.floordiv(dims.add(y, "m"), 2) is sr.ANY


def test_divisions_that_double_their_text_are_any() -> None:
    # `n*3//2` is `n + n//2`, and each `*3//2` holds the size before it twice.
    assert sr.fmt(sr.dim("n*3//2*3//2")) == "n+n//2+(n+n//2)//2"
    assert isinstance(sr.dim("n*3//2" + "*3//2" * 6), sr.PolyForm)
    assert sr.dim("n*3//2" + "*3//2" * 7) is sr.ANY
    assert sr.dim("n*3//2" + "*3//2" * 500) is sr.ANY


def test_a_chain_of_divisions_is_read_without_recursion() -> None:
    assert sr.dim("n" + "//2" * 1000) == sr.dims.floordiv("n", 2**1000)
    assert sr.dim("6*n//2*5//3") == sr.dim("5*n")
    assert sr.dim("n//2*2") == sr.dim("2*(n//2)")
    assert sr.dim("1 + n//2//3 - 1") == sr.dim("n//6")
    with pytest.raises(ValueError, match="positive integer"):
        sr.dim("n//2//m")


def test_from_repr_stops_a_product_before_it_multiplies_out() -> None:
    def floor(i: int) -> str:
        return f"Floor(inner=PolyForm(terms=((('a{i}',), 2), (('b{i}',), 1))), div=2)"

    text = "PolyForm(terms=((({},), 1),))".format(", ".join(floor(i) for i in range(16)))
    with pytest.raises(ValueError, match="more than 64 terms"):
        sr.forms.from_repr(text)
    few = "PolyForm(terms=((({},), 1),))".format(", ".join(floor(i) for i in range(3)))
    assert len(sr.forms.from_repr(few).terms) == 8


def test_the_exceptions_of_unwrap_pickle_and_copy() -> None:
    refused = sr.reshape((6,), (4,))
    unknown = sr.broadcast(("n",), (3,))
    for answer, kind in ((refused, sr.ShapeRefused), (unknown, sr.ShapeUnknown)):
        with pytest.raises(kind) as caught:
            answer.unwrap()
        error = caught.value
        for again in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):
            assert type(again) is kind
            assert str(again) == str(error)
            assert again.args == error.args
    with pytest.raises(sr.ShapeRefused) as caught:
        refused.unwrap()
    assert pickle.loads(pickle.dumps(caught.value)).refusal == refused.refusal  # type: ignore[union-attr]


def test_a_bool_is_not_printed_as_a_size() -> None:
    # As `dim(True)` and `fmt(np.True_)` refuse a bool (#164).
    for call in (
        lambda: sr.fmt(True),
        lambda: sr.fmt(False),
        lambda: sr.fmt_shape((False,)),
        lambda: sr.fmt_shape((3, True)),
        lambda: sr.dim(True),
    ):
        with pytest.raises(TypeError, match="not a bool"):
            call()
    assert sr.fmt(3) == "3"
    assert sr.fmt_shape((0, 1)) == "(0, 1)"


@pytest.mark.parametrize("value", [3, None, ("n",), b"n, m"])
def test_listed_takes_text_only(value: object) -> None:
    with pytest.raises(TypeError, match="text"):
        dims.listed(value)  # type: ignore[arg-type]

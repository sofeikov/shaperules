"""Rules found by calling the function: the finder, the registry, and the rules shipped for NumPy."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import FoundRule, Known, Refused, Unknown, functions
from shaperules._found import RULES
from shaperules.functions import RuleNotFound, find_rule

from . import oracle

ROOT = Path(__file__).resolve().parent.parent


def load_tool() -> Any:
    spec = importlib.util.spec_from_file_location("find_rules", ROOT / "tools" / "find_rules.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["find_rules"] = module
    spec.loader.exec_module(module)
    return module


tool = load_tool()


@pytest.fixture(autouse=True)
def clean_registry() -> Iterator[None]:
    yield
    for name in list(functions._REGISTERED):
        functions.unregister(name)


def results(rule: FoundRule) -> list[tuple[str, ...]]:
    return list(rule.results)


# The finder.


@pytest.mark.parametrize(
    ("function", "ranks", "fixed", "dtypes", "found"),
    [
        (np.kron, (2, 2), {}, None, [("a0*b0", "a1*b1")]),
        (np.take, (2, 1), {"axis": 0}, ("float64", "intp"), [("b0", "a1")]),
        (np.meshgrid, (1, 1), {}, None, [("b0", "a0"), ("b0", "a0")]),
        (np.append, (2, 2), {"axis": 0}, None, [("a0+b0", "a1")]),
        (np.convolve, (1, 1), {}, None, [("a0+b0-1",)]),
        (np.fft.rfft, (2,), {}, None, [("a0", "a1//2+1")]),
        (np.triu_indices, (None,), {}, (), [("(a*a+a)//2",), ("(a*a+a)//2",)]),
    ],
)
def test_the_formulas_of_the_issue(
    function: Any, ranks: tuple[int | None, ...], fixed: dict[str, Any], dtypes: Any, found: list[tuple[str, ...]]
) -> None:
    rule = find_rule(function, ranks, settings=fixed, dtypes=dtypes)
    assert results(rule) == found
    assert rule.settings == tuple(sorted(fixed.items()))


def test_where_the_found_functions_raise() -> None:
    take = find_rule(np.take, (2, 1), settings={"axis": 0}, dtypes=("float64", "intp"))
    assert take.raises == (("0*+", "IndexError"),)
    append = find_rule(np.append, (2, 2), settings={"axis": 0})
    assert append.same == (("b1", "a1", "ValueError"),)
    assert find_rule(np.convolve, (1, 1)).raises == (("*0", "ValueError"), ("0*", "ValueError"))
    assert find_rule(np.fft.rfft, (2,)).raises == (("*0", "ValueError"),)
    assert find_rule(np.kron, (2, 2)).raises == ()
    assert find_rule(np.meshgrid, (1, 1)).many and not find_rule(np.kron, (2, 2)).many


@pytest.mark.parametrize(
    ("function", "ranks", "fixed"),
    [
        (np.convolve, (1, 1), {"mode": "same"}),  # the larger of the two sizes
        (lambda a: np.linalg.svd(a, compute_uv=False), (2,), {}),  # the smaller of the two
    ],
)
def test_the_larger_and_the_smaller_of_two_sizes_are_not_found(
    function: Any, ranks: tuple[int, ...], fixed: dict[str, Any]
) -> None:
    with pytest.raises(RuleNotFound, match="no formula fits"):
        find_rule(function, ranks, settings=fixed)


def test_a_formula_that_fails_beyond_the_fit_is_not_returned() -> None:
    # The length is n up to 12 and 12 after: every size fitted to says n.
    with pytest.raises(RuleNotFound, match="held to"):
        find_rule(lambda a: a[:12], (1,))
    with pytest.raises(RuleNotFound, match="held to"):
        find_rule(lambda a: np.zeros(a.shape[0] if a.shape[0] < 15 else 0), (1,))


def test_what_the_finder_reports() -> None:
    with pytest.raises(RuleNotFound, match="raised for every size"):
        find_rule(lambda a: 1 / 0, (1,))
    with pytest.raises(RuleNotFound, match="ranks, change"):
        find_rule(lambda a: a if a.shape[0] % 2 else a[None], (1,))
    with pytest.raises(RuleNotFound, match="not told by which sizes"):
        find_rule(lambda a: a if a.shape[0] != 5 else 1 / 0, (1,))
    with pytest.raises(ValueError, match="6 at most"):
        find_rule(np.add, (4, 3))
    with pytest.raises(ValueError, match="element types"):
        find_rule(np.add, (1, 1), dtypes=("int8",))


def test_a_function_of_no_size() -> None:
    rule = find_rule(lambda: np.zeros((2, 3)), ())
    assert results(rule) == [("2", "3")]
    assert sr.functions.FoundRule(ranks=(), results=(("2", "3"),))._at(()) == (None, ((2, 3),))


# Run on functions that have a hand-written rule, it finds the same formula.


def _named(rule: FoundRule) -> list[str]:
    """Each name, or the name it must equal."""
    rep = {name: other for name, other, _ in rule.same}
    return [rep.get(name, name) for name in rule.names]


def _shapes(rule: FoundRule) -> list[tuple[str, ...]]:
    names = iter(_named(rule))
    return [tuple(next(names) for _ in range(rank or 0)) for rank in rule.ranks]


@pytest.mark.parametrize(
    ("function", "ranks", "written"),
    [
        (np.matmul, (2, 2), lambda a, b: sr.matmul(a, b)),
        (np.matmul, (3, 2), lambda a, b: sr.matmul(a, b)),
        (lambda a, b: np.concatenate((a, b), axis=0), (2, 2), lambda a, b: sr.concatenate([a, b], 0)),
        (lambda a, b: np.concatenate((a, b), axis=1), (2, 2), lambda a, b: sr.concatenate([a, b], 1)),
        (lambda a: np.pad(a, ((1, 2), (0, 3))), (2,), lambda a: sr.pad(a, ((1, 2), (0, 3)))),
        (lambda a: np.tile(a, (2, 3)), (2,), lambda a: sr.tile(a, (2, 3))),
        (lambda a: np.tile(a, (2, 1, 3)), (2,), lambda a: sr.tile(a, (2, 1, 3))),
        (lambda a, b: np.outer(a, b), (1, 1), lambda a, b: sr.outer(a, b)),
        (lambda a: np.repeat(a, 3, axis=1), (2,), lambda a: sr.repeat(a, 3, axis=1)),
    ],
)
def test_a_hand_written_rule_is_found_again(function: Any, ranks: tuple[int, ...], written: Any) -> None:
    rule = find_rule(function, ranks)
    assert rule.raises == ()
    answer = written(*_shapes(rule))
    found = tuple(sr.dim(f) for f in rule.results[0])
    assert isinstance(answer, Known), answer
    assert answer.value == found, (answer, rule)


def test_a_hand_written_rule_with_a_floor_is_found_again() -> None:
    rule = find_rule(lambda a: a[1::2], (1,))
    assert results(rule) == [("a0//2",)]
    assert sr.index(("a0",), slice(1, None, 2), facts=sr.Facts().at_least("a0", 1)).value == (sr.dim("a0//2"),)
    rule = find_rule(lambda a: a[::3], (2,))
    assert results(rule) == [("(a0+2)//3", "a1")]


# The registry.


def test_a_rule_survives_its_repr() -> None:
    rule = find_rule(np.kron, (2, 2))
    again = eval(repr(rule), {"FoundRule": FoundRule})
    assert again == rule


def test_a_function_of_another_library() -> None:
    def pairs(a: Any, b: Any) -> Any:
        return np.stack(np.meshgrid(a, b), axis=-1)

    functions.register("mylib.pairs", find_rule(pairs, (1, 1)))
    answer = sr.function_shape("mylib.pairs", ("n",), ("m + 1",))
    assert isinstance(answer, Unknown)
    assert answer.likely == Known((sr.dim("m + 1"), sr.dim("n"), 2))
    assert "mylib.pairs" in functions.function_names()
    assert functions.found_rules("mylib.pairs")[0].ranks == (1, 1)


def test_what_register_refuses() -> None:
    rule = FoundRule(ranks=(1,), results=(("a0",),))
    with pytest.raises(ValueError, match="dotted"):
        functions.register("thing", rule)
    functions.register("test.thing", rule)
    with pytest.raises(ValueError, match="already"):
        functions.register("test.thing", rule)
    functions.register("test.thing", FoundRule(ranks=(1,), results=(("2*a0",),)), replace=True)
    assert sr.function_shape("test.thing", ("n",)).likely == Known((sr.dim("2*n"),))
    functions.register("test.thing", FoundRule(ranks=(2,), results=(("a1",),)))
    assert len(functions.found_rules("test.thing")) == 2
    with pytest.raises(ValueError, match="names"):
        functions.register("test.bad", FoundRule(ranks=(1,), results=(("b0",),)))
    with pytest.raises(ValueError, match="pattern"):
        functions.register("test.bad", FoundRule(ranks=(1,), results=(("a0",),), raises=(("00", "ValueError"),)))
    with pytest.raises(ValueError, match="two of the names"):
        functions.register("test.bad", FoundRule(ranks=(1,), results=(("a0",),), same=(("a0", "a0", "ValueError"),)))
    with pytest.raises(ValueError, match="one shape"):
        functions.register("test.bad", FoundRule(ranks=(1,), results=(("a0",), ("a0",))))
    with pytest.raises(ValueError, match="not a size formula"):
        functions.register("test.bad", FoundRule(ranks=(1,), results=(("a0 +",),)))
    functions.unregister("test.thing")
    with pytest.raises(KeyError):
        functions.unregister("test.thing")


def test_a_registered_rule_wins_over_a_shipped_one() -> None:
    functions.register("numpy.kron", FoundRule(ranks=(2, 2), results=(("a0", "b1"),)))
    assert sr.function_shape("numpy.kron", ("n", "m"), ("k", "j")).likely == Known((sr.dim("n"), sr.dim("j")))
    assert sr.function_shape("numpy.kron", ("n",), ("k",)).likely is None
    functions.unregister("numpy.kron")
    assert sr.function_shape("numpy.kron", ("n", "m"), ("k", "j")).likely == Known(
        (sr.dim("n*k"), sr.dim("m*j"))
    )


def test_what_function_shape_answers() -> None:
    def reason(answer: sr.Outcome[Any]) -> str:
        assert isinstance(answer, Unknown)
        return answer.reason

    assert "no rule" in reason(sr.function_shape("numpy.nothing", (3,)))
    assert "settings" in reason(sr.function_shape("numpy.take", ("n", 4), (3,)))
    assert "ranks" in reason(sr.function_shape("numpy.convolve", ("n", 2), ("m",)))
    assert "run of axes" in reason(sr.function_shape("numpy.kron", ("*B", "n"), (2, 3)))
    assert sr.function_shape("numpy.kron", ("?", "n"), (2, 3)).likely == Known((sr.ANY, sr.dim("3*n")))
    # Where it may raise, the reason says so.
    take = sr.function_shape("numpy.take", ("n", "m"), ("k",), settings={"axis": 0})
    assert "IndexError where n == 0 and k >= 1" in reason(take)
    assert take.likely == Known((sr.dim("k"), sr.dim("m")))
    assert "unless j == m" in reason(sr.function_shape("numpy.append", ("n", "m"), ("k", "j"), settings={"axis": 0}))
    # Where it surely raises, the likely reading is refused.
    refused = sr.function_shape("numpy.take", ("0", 4), ("k + 1",), settings={"axis": 0}).likely
    assert isinstance(refused, Refused)
    assert (refused.refusal.kind, refused.refusal.raises) == ("found", "IndexError")
    # Issue #152: from no rows, it raises for every count of positions but 0, so the likely reading is refused.
    refused = sr.function_shape("numpy.take", (0, "n"), ("k",), settings={"axis": 0}).likely
    assert isinstance(refused, Refused) and refused.refusal.raises == "IndexError"
    with pytest.raises(IndexError):
        np.take(np.zeros((0, 5)), np.zeros(2, np.intp), axis=0)
    refused = sr.function_shape("numpy.append", ("n", 3), ("k", 4), settings={"axis": 0}).likely
    assert isinstance(refused, Refused) and refused.refusal.sizes == (4, 3)
    # Issue #166: by `k//3` or `k - 2` positions too, which are likely not 0, as `sr.index` reads them.
    for positions in ("k//3", "k - 2"):
        refused = sr.function_shape("numpy.take", (0, 3), (positions,), settings={"axis": 0}).likely
        assert isinstance(refused, Refused) and refused.refusal.raises == "IndexError", positions
        assert isinstance(sr.index((0, 3), sr.IntArray((positions,))).likely, Refused)
    for k in range(3, 9):
        for positions in (k // 3, k - 2):
            with pytest.raises(IndexError):
                np.take(np.zeros((0, 3)), np.zeros(positions, np.intp), axis=0)
    # A size that is at most 0 wherever no name is 0 or 1 is likely 0: `2 - k` positions.
    assert sr.function_shape("numpy.take", (0, 3), ("2 - k",), settings={"axis": 0}).likely == Known(
        (sr.dim("2 - k"), 3)
    )
    # Issue #166: sizes equal only where a name is 0, as `concatenate` reads them, and sizes never equal.
    for second, last in ((("k", "m"), "2*m"), (("k", "b*b"), 5), (("k", "b*b"), 2)):
        refused = sr.function_shape("numpy.append", ("n", last), second, settings={"axis": 0}).likely
        assert isinstance(refused, Refused) and refused.refusal.raises == "ValueError", (second, last)
    assert isinstance(sr.concatenate([("n", "2*m"), ("k", "m")], 0).likely, Refused)
    assert isinstance(sr.concatenate([(3, 5), (2, "b*b")], 0), Refused)
    for m in range(1, 5):
        with pytest.raises(ValueError):
            np.append(np.zeros((3, 2 * m)), np.zeros((2, m)), axis=0)
    for b in range(5):
        with pytest.raises(ValueError):
            np.append(np.zeros((3, 5)), np.zeros((2, b * b)), axis=0)
    # Facts settle a pattern.
    facts = sr.Facts().at_least("n", 1)
    assert "IndexError" not in reason(sr.function_shape("numpy.take", ("n", "m"), ("k",), settings={"axis": 0},
                                                        facts=facts))
    # A tuple of results.
    mesh = sr.function_shape("numpy.meshgrid", ("n",), ("m",))
    assert isinstance(mesh, Unknown)
    assert mesh.likely == Known(((sr.dim("m"), sr.dim("n")), (sr.dim("m"), sr.dim("n"))))


def test_an_integer_operand() -> None:
    functions.register("test.triu_indices", find_rule(np.triu_indices, (None,), dtypes=()))
    answer = sr.function_shape("test.triu_indices", "n")
    assert isinstance(answer, Unknown) and answer.likely is not None
    assert answer.likely.value == ((sr.dim("(n*n+n)//2"),), (sr.dim("(n*n+n)//2"),))
    assert sr.function_shape("test.triu_indices", 4).likely == Known(((10,), (10,)))
    assert sr.function_shape("test.triu_indices", (4,)).likely is None


def test_function_shape_size_operands_and_registration_order() -> None:
    """Issue #360: size operands do not raise TypeError, and PolyForm sizes match integer rules in any order."""
    for operands in (((3, 3), 5), (5, (3, 3)), ((3, 3), sr.dim("n")), ((3, 3), ())):
        answer = sr.function_shape("numpy.kron", *operands)
        assert isinstance(answer, Unknown) and answer.likely is None, operands
        assert answer.reason == "numpy.kron has no rule found for 2 operands of these ranks", operands

    name = "numpy.random.permutation"
    of_array = find_rule(np.random.permutation, (1,))
    of_int = find_rule(np.random.permutation, (None,), dtypes=())
    orders = ((of_int,), (of_int, of_array), (of_array, of_int))
    try:
        for rules in orders:
            for rule in rules:
                functions.register(name, rule)
            assert sr.function_shape(name, 5).likely == Known((5,)), rules
            assert sr.function_shape(name, "n").likely == Known((sr.dim("n"),)), rules
            assert sr.function_shape(name, sr.dim("n")).likely == Known((sr.dim("n"),)), rules
            functions.unregister(name)
    finally:
        if name in functions.function_names():
            functions.unregister(name)


def test_without_numpy() -> None:
    script = """
import sys
sys.modules["numpy"] = None
import shaperules as sr
from shaperules import FoundRule, functions
rule = eval("FoundRule(ranks=(1, 1), results=(('a0+b0-1',),), raises=(('*0', 'ValueError'), ('0*', 'ValueError')))")
functions.register("scipy.signal.fftconvolve", rule)
assert sr.fmt_shape(sr.function_shape("scipy.signal.fftconvolve", ("n",), ("m",)).likely.value) == "(m+n-1,)"
assert sr.fmt_shape(sr.function_shape("numpy.kron", ("n", 2), (3, "m")).likely.value) == "(3*n, 2*m)"
assert sys.modules["numpy"] is None
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert done.stdout.strip() == "ok", done.stderr


# The rules shipped for NumPy.


def test_the_shipped_rules_are_found_again() -> None:
    assert tool.found() == {name: list(rules) for name, rules in RULES.items()}


def _numpy_call(spec: Any, shapes: Sequence[tuple[int, ...]]) -> tuple[str | None, Any]:
    kinds = iter(spec.dtypes or ("float64",) * len(shapes))
    operands = [np.zeros(shape, dtype=next(kinds)) for shape in shapes]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = spec.function(*operands, **spec.settings)
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return type(error).__name__, None
    if isinstance(out, (tuple, list)):
        return None, tuple(np.shape(x) for x in out)
    return None, np.shape(out)


def _concrete(answer: sr.Outcome[Any]) -> tuple[str | None, Any]:
    assert isinstance(answer, Unknown), answer
    likely = answer.likely
    if isinstance(likely, Refused):
        return likely.refusal.raises, None
    assert isinstance(likely, Known), answer
    return None, likely.value


@st.composite
def calls(draw: st.DrawFn) -> tuple[Any, list[tuple[str, ...]]]:
    spec = draw(st.sampled_from(tool.SPECS))
    inputs = [tuple(draw(oracle.formulas(hidden=())) for _ in range(rank)) for rank in spec.ranks]
    return spec, inputs


@settings(max_examples=150, deadline=None)
@given(calls())
def test_a_shipped_rule_holds_against_numpy(call: tuple[Any, list[tuple[str, ...]]]) -> None:
    """At every assignment of small sizes, and at large ones, the likely reading is what NumPy does."""
    spec, inputs = call
    answer = sr.function_shape(spec.name, *[oracle.seen(s) for s in inputs], settings=spec.settings)
    assert isinstance(answer, Unknown)
    for sizes in [*oracle.assignments(*inputs), oracle.LARGE]:
        actual = [oracle.at(shape, sizes, limit=20) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        real = _numpy_call(spec, actual)  # type: ignore[arg-type]
        said = _concrete(sr.function_shape(spec.name, *actual, settings=spec.settings))
        assert said == real, (sizes, actual, said, real)
        if real[0] is None and isinstance(answer.likely, Known):
            many = functions.found_rules(spec.name)[0].many
            claimed = answer.likely.value if many else (answer.likely.value,)
            got = real[1] if many else (real[1],)
            assert len(claimed) == len(got)
            for one, other in zip(claimed, got, strict=True):
                assert oracle.matches(one, sizes, other), (sizes, answer, real)


# Arguments of the wrong kind and settings a lookup can never match (#164).


def test_register_and_function_shape_refuse_arguments_of_the_wrong_kind() -> None:
    rule = FoundRule(ranks=(1,), results=(("a0",),))
    with pytest.raises(TypeError, match="name is text"):
        functions.register(3, rule)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="FoundRule"):
        functions.register("a.b", "rule")  # type: ignore[arg-type]
    for name in (3, [], None):
        with pytest.raises(sr.UnsupportedArgument, match="function_shape: name must be a str"):
            sr.function_shape(name, (2,))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="name is text"):
            functions.found_rules(name)  # type: ignore[arg-type]
    assert functions._REGISTERED == {}


def test_function_shape_refuses_settings_numpy_refuses() -> None:
    functions.register("mylib.sort", find_rule(np.sort, (1,), settings={"kind": "stable"}))
    kinds = np.array(["stable", "quicksort"])
    with pytest.raises(TypeError):
        np.sort(np.zeros(3), kind=kinds)  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="kind= is one value"):
        sr.function_shape("mylib.sort", ("n",), settings={"kind": kinds})
    with pytest.raises(TypeError):
        np.sort(np.zeros(3), **{1: "stable"})  # type: ignore[misc]
    with pytest.raises(TypeError, match="keyword is text"):
        sr.function_shape("mylib.sort", ("n",), settings={1: "stable"})  # type: ignore[dict-item]
    # NumPy reads `kind=` as text only, so a 0-d array of text matches no rule.
    with pytest.raises(TypeError):
        np.sort(np.zeros(3), kind=np.array("stable"))  # type: ignore[call-overload]
    assert sr.function_shape("mylib.sort", ("n",), settings={"kind": np.array("stable")}).likely is None
    assert sr.function_shape("mylib.sort", ("n",), settings={"kind": np.str_("stable")}).likely == Known((sr.dim("n"),))


def test_settings_that_are_not_sorted_are_refused() -> None:
    rule = FoundRule(ranks=(2,), results=(("a1", "a0"),), settings=(("b", 1), ("a", 2)))
    with pytest.raises(ValueError, match="sorted by keyword"):
        rule.check()
    with pytest.raises(ValueError, match="sorted by keyword"):
        functions.register("mylib.t", rule)
    with pytest.raises(ValueError, match="twice"):
        functions.register("mylib.t", FoundRule(ranks=(2,), results=(("a1", "a0"),), settings=(("a", 1), ("a", 1))))
    with pytest.raises(TypeError, match="keyword is text"):
        functions.register("mylib.t", FoundRule(ranks=(2,), results=(("a1", "a0"),), settings=((1, 1),)))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="hashable"):
        functions.register("mylib.t", FoundRule(ranks=(2,), results=(("a1", "a0"),), settings=(("axes", [1, 0]),)))
    assert functions._REGISTERED == {}
    functions.register("mylib.t", FoundRule(ranks=(2,), results=(("a1", "a0"),), settings=(("a", 2), ("b", 1))))
    assert sr.function_shape("mylib.t", (3, 4), settings={"b": 1, "a": 2}).likely == Known((4, 3))


@pytest.mark.parametrize("axes", [[1, 0], (1, 0), np.array([1, 0])])
def test_a_list_setting_is_held_as_a_tuple(axes: Any) -> None:
    rule = find_rule(np.transpose, (2,), settings={"axes": axes})
    assert rule.settings == (("axes", (1, 0)),)
    functions.register("mylib.transpose", rule)
    for later in ([1, 0], (1, 0), np.array([1, 0])):
        assert np.transpose(np.zeros((3, 4)), axes=later).shape == (4, 3)
        assert sr.function_shape("mylib.transpose", (3, 4), settings={"axes": later}).likely == Known((4, 3))
    assert sr.function_shape("mylib.transpose", (3, 4), settings={"axes": [0, 1]}).likely is None


def test_find_rule_refuses_settings_of_the_wrong_kind() -> None:
    with pytest.raises(TypeError, match="keyword is text"):
        find_rule(np.sort, (1,), settings={1: "stable"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="hashable"):
        find_rule(np.sort, (1,), settings={"kind": {"stable": 1}})


@pytest.mark.parametrize(
    ("function", "found"),
    [
        (lambda a: np.repeat(a[::2], 3), "3*((a0+1)//2)"),
        (lambda a: a[: len(a) - len(a) % 2], "2*(a0//2)"),
        (lambda a: np.repeat(a[::3], 2), "2*((a0+2)//3)"),
        (lambda a: np.repeat(a[1::2], 5), "5*(a0//2)"),
        (lambda a: a[: len(a) // 2], "a0//2"),
        (lambda a: np.zeros(len(a) - len(a) // 2 * 2), "a0-2*(a0//2)"),
    ],
)
def test_a_floor_with_a_coefficient_is_written_as_one_term(function: Any, found: str) -> None:
    rule = find_rule(function, (1,))
    assert rule.results == ((found,),)
    for n in range(30):
        assert rule._at((n,)) == (None, (function(np.zeros(n)).shape,))


def test_found_rule_with_facts_pinned_negative_and_negative_when_large_formula() -> None:
    """`FoundRule` omits `likely` when a result formula is negative under facts or negative when large."""
    r_sub = FoundRule(ranks=(1,), results=(("a0-3",),), raises=(("0", "ValueError"),))
    r_rev = FoundRule(ranks=(1,), results=(("3-a0",),))
    r_one = FoundRule(ranks=(1,), results=(("1-a0",),))
    functions.register("test.neg_sub", r_sub, replace=True)
    functions.register("test.neg_rev", r_rev, replace=True)
    functions.register("test.neg_one", r_one, replace=True)
    try:
        res_pinned = sr.function_shape("test.neg_sub", ("n",), facts=sr.Facts().equal("n", 1))
        assert isinstance(res_pinned, Unknown) and res_pinned.likely is None
        res_bounded = sr.function_shape("test.neg_sub", ("n",), facts=sr.Facts().at_most("n", 2))
        assert isinstance(res_bounded, Unknown) and res_bounded.likely is None
        res_ok = sr.function_shape("test.neg_sub", ("n",), facts=sr.Facts().at_least("n", 3))
        assert isinstance(res_ok, Unknown) and res_ok.likely == Known((sr.dim("n-3"),))
        res_rev_neg = sr.function_shape("test.neg_rev", ("n",), facts=sr.Facts().at_least("n", 4))
        assert isinstance(res_rev_neg, Unknown) and res_rev_neg.likely is None
        res_one = sr.function_shape("test.neg_one", ("n",))
        assert isinstance(res_one, Unknown) and res_one.likely is None
        # `3 - n` is 1 at `n = 2`, so without facts `below_when_large("3 - n", 0)` is False (matching `2 - k`).
        res_rev_open = sr.function_shape("test.neg_rev", ("n",))
        assert isinstance(res_rev_open, Unknown) and res_rev_open.likely == Known((sr.dim("3-n"),))
    finally:
        for name in ("test.neg_sub", "test.neg_rev", "test.neg_one"):
            functions.unregister(name)


def test_register_distinguishes_int_bool_and_float_settings() -> None:
    """Settings `1`, `True`, and `1.0` (and nested tuples of them) coexist and replace independently."""
    for order in (
        (("int", 1, "a0"), ("bool", True, "2*a0"), ("float", 1.0, "3*a0")),
        (("float", 1.0, "3*a0"), ("bool", True, "2*a0"), ("int", 1, "a0")),
    ):
        name = "test.typed_settings"
        try:
            for _, value, formula in order:
                functions.register(name, FoundRule(ranks=(1,), results=((formula,),), settings=(("x", value),)))
            assert len(functions.found_rules(name)) == 3
            with pytest.raises(ValueError, match="already"):
                functions.register(name, FoundRule(ranks=(1,), results=(("4*a0",),), settings=(("x", True),)))
            assert sr.function_shape(name, ("n",), settings={"x": 1}).likely == Known((sr.dim("n"),))
            assert sr.function_shape(name, ("n",), settings={"x": True}).likely == Known((sr.dim("2*n"),))
            assert sr.function_shape(name, ("n",), settings={"x": 1.0}).likely == Known((sr.dim("3*n"),))
            assert sr.function_shape(name, ("n",), settings={"x": np.int64(1)}).likely == Known((sr.dim("n"),))
            # Replacing only `True` leaves `1` and `1.0` untouched.
            functions.register(
                name, FoundRule(ranks=(1,), results=(("5*a0",),), settings=(("x", True),)), replace=True
            )
            assert len(functions.found_rules(name)) == 3
            assert sr.function_shape(name, ("n",), settings={"x": 1}).likely == Known((sr.dim("n"),))
            assert sr.function_shape(name, ("n",), settings={"x": True}).likely == Known((sr.dim("5*n"),))
            assert sr.function_shape(name, ("n",), settings={"x": 1.0}).likely == Known((sr.dim("3*n"),))
        finally:
            functions.unregister(name)
        assert functions.found_rules(name) == ()

    # Nested tuples containing `1`, `True`, and `1.0` also stay distinct.
    nested = "test.typed_nested"
    try:
        functions.register(nested, FoundRule(ranks=(1,), results=(("a0",),), settings=(("x", ((1,),)),)))
        functions.register(nested, FoundRule(ranks=(1,), results=(("2*a0",),), settings=(("x", ((True,),)),)))
        functions.register(nested, FoundRule(ranks=(1,), results=(("3*a0",),), settings=(("x", ((1.0,),)),)))
        assert len(functions.found_rules(nested)) == 3
        assert sr.function_shape(nested, ("n",), settings={"x": ((1,),)}).likely == Known((sr.dim("n"),))
        assert sr.function_shape(nested, ("n",), settings={"x": ((True,),)}).likely == Known((sr.dim("2*n"),))
        assert sr.function_shape(nested, ("n",), settings={"x": ((1.0,),)}).likely == Known((sr.dim("3*n"),))
    finally:
        functions.unregister(nested)

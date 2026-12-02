"""The size algebra: every claim holds for every assignment of the names."""
from __future__ import annotations

import itertools
import os
import pickle

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, dims, forms
from shaperules.dims import Dim

from .oracle import NAMES, formulas

# SHAPERULES_EXAMPLES=20000 makes a long run; the default keeps the suite to seconds.
RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "500")), deadline=None)
ASSIGNMENTS = [dict(zip(NAMES, values, strict=True)) for values in itertools.product(range(5), repeat=len(NAMES))]

sizes = formulas().map(lambda text: sr.ANY if text.startswith("h") else sr.parse(text))


def value(d: Dim, at: dict[str, int]) -> int | None:
    """What a size stands for under an assignment; None for `ANY`."""
    if d is ANY:
        return None
    if isinstance(d, int):
        return d
    return forms.evaluate(d, at)  # type: ignore[arg-type]


@RUNS
@given(sizes, sizes)
def test_arithmetic_is_arithmetic_on_values(a: Dim, b: Dim) -> None:
    for name, function, reference in [
        ("add", dims.add, lambda x, y: x + y),
        ("sub", dims.sub, lambda x, y: x - y),
        ("mul", dims.mul, lambda x, y: x * y),
    ]:
        result = function(a, b)
        if result is ANY:
            continue
        for at in ASSIGNMENTS:
            x, y = value(a, at), value(b, at)
            if x is None or y is None:
                # Only a product with a known 0 is known without both operands.
                assert name == "mul" and result == 0
                continue
            assert value(result, at) == reference(x, y), (name, a, b, at)


@RUNS
@given(sizes, st.integers(1, 6))
def test_floordiv_is_floordiv_on_values(a: Dim, divisor: int) -> None:
    result = dims.floordiv(a, divisor)
    if result is ANY:
        return
    for at in ASSIGNMENTS:
        x = value(a, at)
        assert x is not None
        assert value(result, at) == x // divisor, (a, divisor, at)


@RUNS
@given(sizes, sizes)
def test_exact_div_times_the_divisor_is_the_dividend(a: Dim, b: Dim) -> None:
    quotient = dims.exact_div(a, b)
    if quotient is None:
        return
    for at in ASSIGNMENTS:
        x, y = value(a, at), value(b, at)
        assert x is not None and y is not None
        if y != 0:
            assert value(quotient, at) * y == x, (a, b, at)  # type: ignore[operator]


@RUNS
@given(sizes, sizes)
def test_equal_and_unequal_are_proofs(a: Dim, b: Dim) -> None:
    values = [(value(a, at), value(b, at)) for at in ASSIGNMENTS]
    if dims.equal(a, b):
        assert all(x == y for x, y in values)
    if dims.unequal(a, b):
        assert all(x != y for x, y in values)
    assert not (dims.equal(a, b) and dims.unequal(a, b))


@RUNS
@given(sizes, st.integers(-2, 8))
def test_bounds_are_proofs(a: Dim, bound: int) -> None:
    # A formula is a size only where it is not negative.
    values = [v for at in ASSIGNMENTS if (v := value(a, at)) is not None and v >= 0]
    if dims.at_least(a, bound):
        assert all(v >= bound for v in values)
    if dims.at_most(a, bound):
        assert all(v <= bound for v in values)
    if not dims.can_be(a, bound):
        assert all(v != bound for v in values)


@RUNS
@given(sizes)
def test_a_size_has_one_spelling(a: Dim) -> None:
    assert sr.parse(sr.fmt(a)) == a
    assert sr.dim(a) == a
    if not isinstance(a, (int, sr.AnyDim)):
        assert forms.from_repr(repr(a)) == a


@RUNS
@given(sizes, st.fixed_dictionaries({}, optional={name: st.integers(0, 4) for name in NAMES}))
def test_substitute_agrees_with_evaluation(a: Dim, part: dict[str, int]) -> None:
    try:
        reduced = sr.substitute(a, part)
    except ValueError:
        return
    if a is ANY:
        assert reduced is ANY
        return
    for at in ASSIGNMENTS:
        if any(at[name] != size for name, size in part.items()):
            continue
        if reduced is not ANY:
            assert value(reduced, at) == value(a, at), (a, part, at)


def test_spellings() -> None:
    assert sr.fmt(sr.parse("n + n")) == "2*n"
    assert sr.fmt(sr.parse("2*(n+1)")) == "2*n+2"
    assert sr.fmt(sr.parse("(2*n+2)//4")) == "(n+1)//2"
    assert sr.parse("(n+2)//2") == sr.parse("n//2+1")
    assert sr.fmt(sr.parse("(n+5)//2")) == "(n+1)//2+2"
    assert sr.fmt(sr.parse("(n-1)//2")) == "(n+1)//2-1"
    assert sr.fmt(sr.parse("(4*n+2)//2")) == "2*n+1"
    assert sr.fmt(sr.parse("h*w*2")) == "2*h*w"
    assert sr.fmt(sr.parse("n - n")) == "0"
    assert sr.parse("3") == 3
    assert sr.parse("?") is ANY
    assert sr.parse("n*m+1") is ANY
    assert sr.parse("pkg.mod.N") == sr.sym("pkg.mod.N")
    assert sr.fmt_shape(sr.as_shape("batch, n, 3")) == "(batch, n, 3)"
    assert sr.fmt_shape(sr.shape("n")) == "(n,)"
    assert sr.fmt_shape(()) == "()"
    assert sr.as_shape("()") == ()


@pytest.mark.parametrize("text", ["", "n +", "n / 2", "n // 0", "n // m", "n ** 2", "-3", "-n-1", "f(n)", "1.5"])
def test_not_a_formula(text: str) -> None:
    with pytest.raises(ValueError):
        sr.parse(text)


def test_dim_refuses_what_is_not_a_size() -> None:
    with pytest.raises(ValueError):
        sr.dim(-1)
    with pytest.raises(TypeError):
        sr.dim(True)
    with pytest.raises(TypeError):
        sr.dim(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sr.sym("two words")


def test_any_is_one_object_and_equals_nothing() -> None:
    assert sr.AnyDim() is ANY
    assert pickle.loads(pickle.dumps(ANY)) is ANY
    assert not dims.equal(ANY, ANY)
    assert not dims.unequal(ANY, ANY)
    assert dims.mul(ANY, 0) == 0


def test_fresh_names_differ() -> None:
    a, b = sr.fresh("mask"), sr.fresh("mask")
    assert a != b
    # No formula a caller writes can spell a fresh name.
    assert sr.parse(sr.fmt(a)) != a
    assert dims.equal(a, a)
    assert not dims.equal(a, b) and not dims.unequal(a, b)


def test_names() -> None:
    assert dims.names(sr.parse("2*n+m")) == ("m", "n")
    assert dims.names(sr.shape("n", 3, "h*w", "?")) == ("h", "n", "w")
    assert sr.is_known(3) and not sr.is_known(sr.sym("n"))


def test_from_repr_accepts_only_forms() -> None:
    form = sr.parse("(n+1)//2")
    assert forms.from_repr(repr(form)) == form
    assert forms.from_repr("LinForm(coeffs=(('n', 1),), const=-2)") == sr.parse("n-2")
    with pytest.raises(ValueError):
        # Only the public class names: a text is not evaluated.
        forms.from_repr("_LinForm(coeffs=(('n', 1),), const=-2)")
    assert forms.from_repr("MonoForm(coeff=2, vars=('h', 'w'))") == sr.parse("2*h*w")
    not_forms = ["__import__('os')", "LinForm(1, 2)", "LinForm(coeffs=(), const=1.5)", "Other(coeffs=(), const=1)", "("]
    for text in not_forms:
        with pytest.raises(ValueError):
            forms.from_repr(text)


def test_wild_names_prove_nothing() -> None:
    a, b = sr.parse("u+1"), sr.parse("u")
    assert forms.provably_ne(a, b)
    assert not forms.provably_ne(a, b, is_wild=lambda name: name == "u")
    assert forms.never_size(forms.LinForm((("n", -1),), -1))
    assert not forms.never_size(forms.LinForm((("n", -1),), 0))

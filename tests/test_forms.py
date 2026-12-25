"""Tests for canonical polynomial forms: `forms.shifted` limits and `forms.substitute`."""
from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import dims, forms
from shaperules.forms import Atom, PolyForm


def _nested_div(depth: int, template: str = "({size}*m*k+1)//5") -> str:
    size = "n"
    for _ in range(depth):
        size = template.format(size=size)
    return size


def _naive_substitute(form: PolyForm, values: dict[str, int | PolyForm]) -> PolyForm:
    """Reference `substitute` multiplying one factor at a time."""
    if not any(n in values for n in forms.names(form)):
        return form
    out = forms.ZERO
    for m, c in form.terms:
        term = forms.const(c)
        for a in m:
            if isinstance(a, str):
                given = values.get(a)
                factor = forms.atom(a) if given is None else forms.const(given) if isinstance(given, int) else given
            else:
                factor = forms.floor_div(_naive_substitute(a.inner, values), a.div)
            term = forms.mul(term, factor)
        out = forms.add(out, term)
    return out


def test_shifted_stops_at_max_atoms_for_nested_divisions() -> None:
    # sofeikov/shaperules#330: nested divisions multiply atoms at each level even with few outer terms.
    by = {"n": 2, "m": 2, "k": 2}
    for depth in (1, 2, 3, 4):
        size = dims.dim(_nested_div(depth))
        assert isinstance(size, PolyForm)
        repl: dict[str, int | PolyForm] = {
            name: forms.add(forms.atom(name), forms.const(step)) for name, step in by.items()
        }
        want = _naive_substitute(size, repl)
        assert forms.shifted(size, by) == want
    for depth in (1, 2, 3, 4, 5):
        size = dims.dim(_nested_div(depth))
        assert isinstance(size, PolyForm)
        got = forms.shifted(size, by)
        assert got is not None and forms.within(got)
    for depth in (6, 12, 13, 60):
        size = dims.dim(_nested_div(depth))
        assert isinstance(size, PolyForm)
        assert forms.shifted(size, by) is None
        assert isinstance(sr.squeeze((size,), 0), sr.Unknown)
        assert isinstance(sr.broadcast_to((size,), (7,)), sr.Unknown)


def test_shifted_stops_at_max_atoms_in_intermediate_term_and_sum() -> None:
    # A product of two divisions each under MAX_ATOMS can exceed MAX_ATOMS when multiplied together.
    d5 = dims.dim(_nested_div(5))
    assert isinstance(d5, PolyForm)
    # Build a distinct division of the same shape so both stay inside the shift.
    other = dims.dim(_nested_div(5).replace("n", "p").replace("m", "q").replace("k", "r"))
    assert isinstance(other, PolyForm)
    by = {"n": 2, "m": 2, "k": 2, "p": 2, "q": 2, "r": 2}
    assert forms.shifted(d5, by) is not None
    assert forms.shifted(forms.mul(d5, other), by) is None
    assert forms.shifted(forms.add(d5, other), by) is None


def test_shifted_reshape_deep_nested_division_returns_unknown() -> None:
    size = _nested_div(22, template="({size}*m+1)//2")
    assert isinstance(sr.reshape((size, "m"), (-1, 2)), sr.Unknown)


def test_shifted_docstring_names_both_limits() -> None:
    doc = forms.shifted.__doc__ or ""
    assert "MAX_TERMS" in doc
    assert "MAX_ATOMS" in doc


@pytest.mark.parametrize(
    ("formula", "values"),
    [
        ("x*y*z", {"x": 0, "y": "a*b"}),
        ("2*x*x*y + 3*z", {"x": "a*b", "y": 4, "z": "c + d"}),
        ("x*(y + 1)*z", {"x": "a*b", "y": "c", "z": "d*e"}),
        ("x*((y + 1)//2)*z", {"x": "a*b", "y": "2*c + 1", "z": 3}),
        ("((x + y)//3)*z + w", {"x": 1, "y": "2*a", "z": "b*c", "w": 0}),
        ("x*y", {"x": "1", "y": "1"}),
        ("x*y + z", {"x": 0, "z": 0}),
    ],
)
def test_substitute_matches_naive(formula: str, values: dict[str, int | str]) -> None:
    parsed = dims.dim(formula)
    assert isinstance(parsed, PolyForm)
    mapped: dict[str, int | PolyForm] = {}
    for key, val in values.items():
        if isinstance(val, int):
            mapped[key] = val
        else:
            d = dims.dim(val)
            assert isinstance(d, (int, PolyForm))
            mapped[key] = d
    assert forms.substitute(parsed, mapped) == _naive_substitute(parsed, mapped)


def test_substitute_long_monomial_sorts_once(monkeypatch: pytest.MonkeyPatch) -> None:
    atoms: tuple[Atom, ...] = tuple(f"x{i}" for i in range(64))
    form = forms.monomial(atoms)
    values: dict[str, int | PolyForm] = {f"x{i}": forms.monomial((f"y{i}", f"z{i}")) for i in range(64)}
    calls = 0
    orig_mul = forms.mul

    def counting_mul(a: PolyForm, b: PolyForm) -> PolyForm:
        nonlocal calls
        calls += 1
        return orig_mul(a, b)

    monkeypatch.setattr(forms, "mul", counting_mul)
    got = forms.substitute(form, values)
    assert calls == 0
    assert got == _naive_substitute(form, values)


@given(
    st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=1, max_size=5),
    st.dictionaries(
        st.sampled_from(["a", "b", "c"]),
        st.one_of(
            st.integers(0, 3),
            st.sampled_from(["p", "p*q", "2*p", "p + 1", "(p + 1)//2"]),
        ),
    ),
)
def test_substitute_property_matches_naive(factors: list[str], raw_values: dict[str, int | str]) -> None:
    form = forms.monomial(factors)
    values: dict[str, int | PolyForm] = {}
    for k, v in raw_values.items():
        if isinstance(v, int):
            values[k] = v
        else:
            d = dims.dim(v)
            assert isinstance(d, (int, PolyForm))
            values[k] = d
    assert forms.substitute(form, values) == _naive_substitute(form, values)

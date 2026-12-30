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
    for depth in (1, 2, 3):
        size = dims.dim(_nested_div(depth))
        assert isinstance(size, PolyForm)
        repl: dict[str, int | PolyForm] = {
            name: forms.add(forms.atom(name), forms.const(step)) for name, step in by.items()
        }
        want = _naive_substitute(size, repl)
        assert forms.shifted(size, by) == want
        got = forms.shifted(size, by)
        assert got is not None and forms.within(got)
    for depth in (4, 6, 12, 16):
        size = dims.dim(_nested_div(depth))
        assert isinstance(size, PolyForm)
        assert forms.shifted(size, by) is None
        assert isinstance(sr.squeeze((size,), 0), sr.Unknown)
        assert isinstance(sr.broadcast_to((size,), (7,)), sr.Unknown)
    # Depths past MAX_DEPTH degrade straight to ANY at dims.dim.
    assert dims.dim(_nested_div(forms.MAX_DEPTH + 1)) is sr.ANY


def test_shifted_stops_at_max_atoms_in_intermediate_term_and_sum() -> None:
    # A product or sum of two divisions each under MAX_ATOMS can exceed MAX_ATOMS together.
    d3 = dims.dim(_nested_div(3))
    assert isinstance(d3, PolyForm)
    # Build a distinct division of the same shape so both stay inside the shift.
    other = dims.dim(_nested_div(3).replace("n", "p").replace("m", "q").replace("k", "r"))
    assert isinstance(other, PolyForm)
    by = {"n": 2, "m": 2, "k": 2, "p": 2, "q": 2, "r": 2}
    assert forms.shifted(d3, by) is not None
    assert forms.shifted(forms.mul(d3, other), by) is None
    assert forms.shifted(forms.add(d3, other), by) is None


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


def test_mul_bounded_matches_mul_and_stops_at_limit() -> None:
    a = dims.parse("x + y")
    b = dims.parse("x - y")
    assert isinstance(a, PolyForm) and isinstance(b, PolyForm)
    # Cancellation brings (x + y)*(x - y) down to 2 terms.
    assert forms._mul_bounded(a, b, 2) == forms.mul(a, b)
    assert forms._mul_bounded(a, b, 1) is None

    big = PolyForm(tuple(((f"v{i}",), 1) for i in range(forms.MAX_TERMS + 1)))
    assert forms._mul_bounded(big, forms.ZERO, forms.MAX_TERMS) == forms.ZERO
    assert forms._mul_bounded(forms.ZERO, big, forms.MAX_TERMS) == forms.ZERO
    assert forms._mul_bounded(big, forms.const(1), forms.MAX_TERMS) is None
    assert forms._mul_bounded(forms.const(1), big, forms.MAX_TERMS) is None

    # Product of two valid forms exceeding MAX_DEGREE returns None.
    half_deg = forms.monomial(("a",) * (forms.MAX_DEGREE // 2 + 1))
    assert forms.within(half_deg)
    assert forms._mul_bounded(half_deg, half_deg, forms.MAX_TERMS) is None

    # Product of two valid forms staying within MAX_DEGREE but exceeding MAX_ATOMS returns None.
    # Each term has degree 8 (20 terms = 160 atoms <= 256); times (x + y) gives 40 terms of degree 9 (360 > 256).
    many_atoms = PolyForm(tuple(((f"a{i}",) * 8, 1) for i in range(20)))
    assert forms.within(many_atoms)
    assert forms._mul_bounded(many_atoms, a, forms.MAX_TERMS) is None


def test_substitute_bounded_matches_and_aborts_on_blowup() -> None:
    import time

    # Degree-16 univariate polynomial (9 terms), as built by 3 squarings from a*a.
    sq = dims.parse("a*a")
    assert isinstance(sq, PolyForm)
    repl_sq = dims.parse("a*a + 1")
    assert isinstance(repl_sq, PolyForm)
    for _ in range(3):
        got = forms.substitute_bounded(sq, {"a": repl_sq})
        assert got is not None
        sq = got
    assert len(sq.terms) == 9 and sq._degree == forms.MAX_DEGREE

    # One more squaring yields degree 32 (> MAX_DEGREE).
    assert forms.substitute_bounded(sq, {"a": repl_sq}) is None

    # Substituting a 3-term polynomial into sq aborts immediately (exceeds MAX_DEGREE and MAX_TERMS).
    tri = dims.parse("a*b + c + 1")
    assert isinstance(tri, PolyForm)
    t0 = time.perf_counter()
    assert forms.substitute_bounded(sq, {"a": tri}) is None
    assert time.perf_counter() - t0 < 0.05

    # dims._substitute returns ANY when substitute_bounded returns None.
    sq_z = forms.add(sq, forms.atom("z"))
    t0 = time.perf_counter()
    assert dims._substitute(sq_z, {"a": tri}) is sr.ANY  # type: ignore[dict-item]
    assert time.perf_counter() - t0 < 0.05

    # Power-of-64 binomial aborts immediately without exponential expansion.
    p64 = forms.monomial(("a",) * 64)
    x_plus_y = dims.parse("x + y")
    assert isinstance(x_plus_y, PolyForm)
    t0 = time.perf_counter()
    assert forms.substitute_bounded(p64, {"a": x_plus_y}) is None
    assert time.perf_counter() - t0 < 0.05

    # Repeated floor atom is cached and bounded.
    fl = dims.parse("((n + 1)//2)*((n + 1)//2) + ((n + 1)//2)")
    two_k_plus_1 = dims.parse("2*k + 1")
    assert isinstance(fl, PolyForm) and isinstance(two_k_plus_1, PolyForm)
    want = forms.substitute(fl, {"n": two_k_plus_1})
    assert forms.substitute_bounded(fl, {"n": two_k_plus_1}) == want

    # Nested floor growth past MAX_ATOMS returns None.
    deep = dims.dim(_nested_div(4))
    assert isinstance(deep, PolyForm)
    assert (
        forms.substitute_bounded(
            deep,
            {name: forms.add(forms.atom(name), forms.const(2)) for name in ("n", "m", "k")},
        )
        is None
    )

    # Custom max_terms limit.
    poly = dims.parse("x*x + 2*x + 1")
    a_plus_b = dims.parse("a + b")
    assert isinstance(poly, PolyForm) and isinstance(a_plus_b, PolyForm)
    assert forms.substitute_bounded(poly, {"x": a_plus_b}, max_terms=6) == forms.substitute(
        poly, {"x": a_plus_b}
    )
    assert forms.substitute_bounded(poly, {"x": a_plus_b}, max_terms=5) is None


def test_degree_and_coeff_bit_ceilings() -> None:
    # Degree cap: <= MAX_DEGREE stays PolyForm; > MAX_DEGREE degrades to ANY in dims.
    at_deg = dims.parse("*".join(["n"] * forms.MAX_DEGREE))
    assert isinstance(at_deg, PolyForm) and forms.within(at_deg)
    assert dims.parse("*".join(["n"] * (forms.MAX_DEGREE + 1))) is sr.ANY
    assert dims.mul(at_deg, "n") is sr.ANY

    # Coefficient and divisor bit cap: <= MAX_COEFF_BITS stays PolyForm; wider degrades to ANY.
    fit = (1 << forms.MAX_COEFF_BITS) - 1
    wide = 1 << forms.MAX_COEFF_BITS
    assert isinstance(dims.mul("n", fit), PolyForm)
    assert dims.mul("n", wide) is sr.ANY
    assert isinstance(dims.floordiv("n", fit), PolyForm)
    assert dims.floordiv("n", wide) is sr.ANY

    # relaxed() aborts cleanly when lcm of floor divisors exceeds MAX_COEFF_BITS.
    primes = [
        101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197,
        199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313,
    ]
    expr = forms.ZERO
    for i, p in enumerate(primes):
        expr = forms.add(expr, forms.floor_div(forms.atom(f"n{i}"), p))
    assert forms.relaxed(expr, upper=False) is None

    # _sos_residual aborts cleanly on over-wide coefficients.
    huge = 1 << (forms.MAX_COEFF_BITS + 10)
    quad = forms.add(forms.scale(forms.monomial(("a", "a")), huge), forms.const(1))
    assert forms._sos_residual(quad) is None


@given(
    st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=1, max_size=5),
    st.dictionaries(
        st.sampled_from(["a", "b", "c"]),
        st.one_of(
            st.integers(0, 3),
            st.sampled_from(["p", "p*q", "2*p", "p + 1", "(p + 1)//2"]),
        ),
    ),
    st.integers(1, 16),
)
def test_substitute_bounded_property(
    factors: list[str], raw_values: dict[str, int | str], max_terms: int
) -> None:
    form = forms.monomial(factors)
    values: dict[str, int | PolyForm] = {}
    for k, v in raw_values.items():
        if isinstance(v, int):
            values[k] = v
        else:
            d = dims.dim(v)
            assert isinstance(d, (int, PolyForm))
            values[k] = d
    got = forms.substitute_bounded(form, values, max_terms=max_terms)
    if got is not None:
        assert got == forms.substitute(form, values)
        assert len(got.terms) <= max_terms
        assert forms.within(got)


def test_polyform_and_floor_hash_consed_immutable_and_picklable() -> None:
    import copy
    import pickle

    from shaperules.forms import Floor

    a = dims.dim("(n + 1)//2 + m")
    b = dims.dim("m + (n + 1)//2")
    assert isinstance(a, PolyForm) and isinstance(b, PolyForm)
    assert a is b
    assert not isinstance(a, tuple)
    assert hash(a) == hash(b)

    fl = next(atom for mono, _ in a.terms for atom in mono if isinstance(atom, Floor))
    fl2 = Floor(fl.inner, fl.div)
    assert fl is fl2
    assert not isinstance(fl, tuple)
    assert hash(fl) == hash(fl2)
    assert repr(fl) == f"Floor(inner={fl.inner!r}, div={fl.div!r})"
    assert repr(a) == f"PolyForm(terms={a.terms!r})"
    assert forms.from_repr(repr(a)) is a

    with pytest.raises(AttributeError):
        a.terms = ()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del a.terms  # type: ignore[misc]
    with pytest.raises(AttributeError):
        fl.div = 3  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del fl.div  # type: ignore[misc]

    for op in (
        lambda x: x + 1,
        lambda x: 1 + x,
        lambda x: x * 2,
        lambda x: 2 * x,
        lambda x: x < 1,
        lambda x: x <= 1,
        lambda x: x > 1,
        lambda x: x >= 1,
    ):
        with pytest.raises(TypeError):
            op(a)
        with pytest.raises(TypeError):
            op(fl)

    assert copy.copy(a) is a
    assert copy.deepcopy(a) is a
    assert copy.copy(fl) is fl
    assert copy.deepcopy(fl) is fl
    assert pickle.loads(pickle.dumps(a)) is a
    assert pickle.loads(pickle.dumps(fl)) is fl

    fresh = dims.fresh("dag")
    nested = dims.floordiv(dims.add(fresh, 1), 2)
    assert isinstance(nested, PolyForm)
    assert forms._has_fresh(nested)
    assert pickle.loads(pickle.dumps(nested)) == nested


def test_deep_fibonacci_floor_dag_operations() -> None:
    # Build a depth-30 Fibonacci Floor DAG with >10^6 unfolded nodes but only ~30 distinct PolyForms.
    seq: list[PolyForm] = [forms.atom("a"), forms.atom("b")]
    for i in range(2, 32):
        nxt = forms.floor_div(forms.add(forms.add(seq[i - 1], seq[i - 2]), forms.const(1)), 2)
        seq.append(nxt)
    top = seq[-1]
    assert forms.has_floor(top) is True
    assert forms.names(top) == ("a", "b")
    assert forms.within(top) is False
    assert top._depth <= 30

    sizes = {"a": 100, "b": 150}
    expected = [100, 150]
    for _ in range(2, 32):
        expected.append((expected[-1] + expected[-2] + 1) // 2)
    assert forms.evaluate(top, sizes) == expected[-1]
    assert forms.substitute(top, {"a": 100, "b": 150}) == forms.const(expected[-1])
    assert forms.substitute_bounded(top, {"a": 100, "b": 150}) == forms.const(expected[-1])
    assert forms.substitute_bounded(top, {"a": forms.atom("c"), "b": forms.atom("d")}) is None


def test_poly_divides_residues_crt_and_var_divisors() -> None:
    def p(text: str) -> forms.PolyForm:
        value = dims.dim(text)
        assert isinstance(value, forms.PolyForm)
        return value

    assert forms.poly_divides_residues(p("n*(n+1)"), 2) is True
    assert forms.poly_divides_residues(p("(n+1)*(n+2)"), 2) is True
    assert forms.poly_divides_residues(p("n*(n+1)*(n+2)"), 6) is True
    assert forms.poly_divides_residues(p("n*(n+1)*(n+2)*(n+3)"), 24) is True
    # 120 = 8 * 3 * 5 decomposes via CRT without exceeding limit=64.
    assert forms.poly_divides_residues(p("n*(n+1)*(n+2)*(n+3)*(n+4)"), 120) is True
    assert forms.poly_divides_residues(p("n*n + n + 1"), 2) is False
    assert forms.poly_divides_residues(p("n*n + 1"), 3) is False
    # Large prime factor cannot prove True, but a failing small factor still proves False.
    assert forms.poly_divides_residues(p("n*n + n + 1"), 2 * 1_000_000_007) is False
    assert forms.poly_divides_residues(p("n*(n+1)"), 2 * 1_000_000_007) is None
    # Variable divisors restrict residues.
    assert forms.poly_divides_residues(p("n*(n+1)"), 6, {"n": 3}) is True
    assert forms.poly_divides_residues(p("a*(a+2)"), 8, {"a": 2}) is True
    assert forms.poly_divides_residues(p("a*(a+2)"), 8) is None
    # Floors are skipped.
    assert forms.poly_divides_residues(p("(n+1)//2"), 2) is None


def test_quadratic_bounds_sos_and_roots() -> None:
    def f(text: str) -> forms.PolyForm:
        value = dims._formula(text)
        assert isinstance(value, forms.PolyForm)
        return value

    assert forms.lower_bound(f("n*n - 3*n + 2")) == 0
    assert forms.upper_bound(f("n*n - 3*n + 2")) is None
    assert forms.lower_bound(f("n*n - 4*n + 5")) == 1
    assert forms.lower_bound(f("n*n - 2*n")) == -1
    assert forms.lower_bound(f("n*n - 2*n*m + m*m")) == 0
    assert forms.lower_bound(f("n*n - 2*n*m + m*m + k*k - 3*k + 2")) == 0
    assert forms.lower_bound(f("n*n - 2*n*m + m*m + m + 1")) == 1
    assert forms.lower_bound(f("n*n - 101*n + 2550")) == 0
    assert forms.upper_bound(f("-n*n + 3*n - 3")) == -1
    assert forms.never_size(f("-n*n + 3*n - 3")) is True
    assert forms.can_equal(f("n*n - 2*n - 1"), 0) is False
    assert forms.can_equal(f("n*n - 100*n - 1"), 0) is False
    assert forms.can_equal(f("n*n - 3*n + 2"), 0) is True
    assert forms.provably_ne(dims.dim("n*n"), dims.dim("2*n + 1")) is True
    assert forms.provably_ne(dims.dim("n*n"), dims.dim("100*n + 1")) is True
    assert forms.provably_ne(dims.dim("2*n*n"), dims.dim("n"), nonzero=True) is True
    assert forms.provably_ne(dims.dim("2*n*n"), dims.dim("n"), nonzero=False) is False


def test_clear_exact_floors() -> None:
    # No floor atoms -> None.
    plain = dims.dim("2*n + 1")
    assert isinstance(plain, forms.PolyForm)
    assert forms.clear_exact_floors(plain, lambda _inner, _d: True) is None

    # Exact top-level floor clears and reduces gcd with scale.
    f1 = dims.dim("n//2 + m")
    assert isinstance(f1, forms.PolyForm)
    assert forms.clear_exact_floors(f1, lambda inner, d: inner == dims.dim("n") and d == 2) == (dims.dim("n + 2*m"), 2)

    # Nested exact floor clears recursively.
    f2 = dims.dim("(n//2)//3")
    assert isinstance(f2, forms.PolyForm)
    assert forms.clear_exact_floors(f2, lambda inner, d: inner == dims.dim("n") and d in (2, 6)) == (dims.dim("n"), 6)

    # Oracle refusing all floors -> None.
    assert forms.clear_exact_floors(f1, lambda _inner, _d: False) is None

    # `max_scale_bits` cap rejects oversized scale.
    assert (
        forms.clear_exact_floors(f2, lambda inner, d: inner == dims.dim("n") and d in (2, 6), max_scale_bits=2) is None
    )


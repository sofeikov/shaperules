"""Regression tests for GitHub issue #464, Part 3: canonical comparison side order."""
from __future__ import annotations

import itertools

import shaperules as sr
from shaperules.cases import TRUE, Compare, all_of, any_of, compare, negate
from shaperules.chains import Chain, Ref, Step


def test_issue464_part3_repro() -> None:
    assert all_of(compare("n", "==", "m"), compare("m", "==", "n")) == compare("m", "==", "n")
    assert str(all_of(compare("n", "==", "m"), compare("m", "==", "n"))) == "m == n"
    assert any_of(compare("n", "==", "m"), compare("m", "!=", "n")) == TRUE

    there_and_back = Chain(
        {"x": ("b", "c", "h", "w")},
        [Step("reshape", Ref("x"), ("b", "c", "l")), Step("reshape", Ref(0), ("b", "c", "h", "w"))],
    )
    assert str(sr.requires(there_and_back).guard) == "b*c*h*w == b*c*l"


def test_two_name_comparisons_canonicalize() -> None:
    for op, flipped in (("==", "=="), ("!=", "!="), ("<=", ">="), (">=", "<=")):
        assert compare("n", op, "m") == compare("m", flipped, "n")
    assert str(compare("n", "==", "m")) == "m == n"
    assert str(compare("n", "<=", "m")) == "m >= n"
    assert str(compare("n", ">=", "m")) == "m <= n"
    assert all_of(compare("n", "<=", "m"), compare("m", ">=", "n")) == compare("m", ">=", "n")
    assert any_of(compare("n", "<=", "m"), compare("n", ">=", "m + 1")) == TRUE
    assert any_of(compare("n", "<=", "m - 1"), compare("m", "<=", "n")) == TRUE
    assert any_of(compare("n + 1", "<=", "m + 1"), compare("m", "<=", "n - 1")) == TRUE


def test_polynomial_and_constant_canonicalization() -> None:
    assert compare("b*c*h*w", "==", "b*c*l") == compare("b*c*l", "==", "b*c*h*w")
    assert all_of(compare("b*c*h*w", "==", "b*c*l"), compare("b*c*l", "==", "b*c*h*w")) == compare(
        "b*c*h*w", "==", "b*c*l"
    )
    assert any_of(compare("b*c*h*w", "==", "b*c*l"), compare("b*c*l", "!=", "b*c*h*w")) == TRUE
    assert compare("b*c*h*w", "<=", "b*c*l") == compare("b*c*l", ">=", "b*c*h*w")
    assert compare("a*b", "==", "c*d") == compare("c*d", "==", "a*b")
    assert compare("a*b", "<=", "c*d") == compare("c*d", ">=", "a*b")
    assert compare("(n+1)//2", "==", "m") == compare("m", "==", "(n+1)//2")
    assert compare("n + 1", "==", "m + 1") == compare("m", "==", "n")
    assert compare("n + 1", "<=", "m + 1") == compare("m", ">=", "n")
    assert compare("n", ">=", "m + 1") == negate(compare("n", "<=", "m"))
    assert compare("m + 1", "<=", "n") == compare("n", ">=", "m + 1")
    assert compare("n + m + 1", "<=", 4) == compare("n + m", "<=", 3)
    assert compare(4, ">=", "n + m + 1") == compare("n + m", "<=", 3)
    assert compare(0, ">=", "m*n") == compare("m*n", "==", 0)
    assert compare(3, "<=", "n") == compare("n", ">=", 3)
    assert str(compare("n", "<=", 5)) == "n <= 5"


def test_negate_round_trips_and_stays_canonical() -> None:
    wide = "+".join(f"x{i}" for i in range(64))
    cases = [
        compare("n", "==", "m"),
        compare("n", "!=", "m"),
        compare("n", "<=", "m"),
        compare("n", ">=", "m"),
        compare("n", "<=", "m + 1"),
        compare("n", ">=", "m + 1"),
        compare("b*c*h*w", "==", "b*c*l"),
        compare("b*c*h*w", "<=", "b*c*l"),
        compare("b*c*h + b*c - d*e", ">=", "b*c*h + 1"),
        compare("n + m", "<=", "a + b + 1"),
        compare("n", "<=", wide),
        compare("n", ">=", wide),
        compare(wide, ">=", "n"),
        compare(wide, "<=", "n"),
        compare("(n+1)//2", "<=", "m"),
    ]
    for cond in cases:
        opp = negate(cond)
        assert negate(opp) == cond
        assert any_of(cond, opp) == TRUE
        if isinstance(cond, Compare) and isinstance(opp, Compare):
            assert cond.left == opp.left


def test_canonical_comparisons_agree_on_holds_and_under() -> None:
    facts = sr.Facts().at_most("m", "n")
    assert compare("n", ">=", "m").under(facts) is True
    assert compare("m", "<=", "n").under(facts) is True
    assert compare("n", "<=", "m - 1").under(facts) is False
    assert compare("m", ">=", "n + 1").under(facts) is False
    assert compare("m", "==", "n").as_facts() == compare("n", "==", "m").as_facts()
    assert compare("m", "<=", "n").as_facts() == compare("n", ">=", "m").as_facts()

    for m, n in itertools.product(range(4), range(4)):
        sizes = {"m": m, "n": n}
        for op, flipped in (("==", "=="), ("!=", "!="), ("<=", ">="), (">=", "<=")):
            a, b = compare("n", op, "m"), compare("m", flipped, "n")
            assert a == b
            assert a.holds(sizes) == b.holds(sizes)
            assert eval(str(a), {}, sizes) == a.holds(sizes)

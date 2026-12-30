"""Tests for issue #464 part 1: Compare.under SMT fallback and _divides interval check."""
from __future__ import annotations

from unittest.mock import patch

import shaperules as sr
from shaperules import _smt
from shaperules.cases import Compare, compare, divides
from shaperules.outcome import Known, Refused


def test_issue_464_part1_repro() -> None:
    pooled = sr.Facts().equal("h", "n//2").at_least("h", 1)
    assert sr.dims.can_be("n", 1, pooled) is False
    assert isinstance(sr.squeeze(("n", 3), facts=pooled), Known)
    assert compare("n", "!=", 1).under(pooled) is True
    assert compare("n", "==", 1).under(pooled) is False

    few = sr.Facts().at_least("n", 1).at_most("n", 7)
    assert isinstance(sr.reshape(("n",), (8, -1), facts=few), Refused)
    assert divides("n", 8).under(few) is False
    assert (~divides("n", 8)).under(few) is True


def test_compare_under_inequalities_with_smt() -> None:
    pooled = sr.Facts().equal("h", "n//2").at_least("h", 1)
    assert compare("n", ">=", 2).under(pooled) is True
    assert compare("n", "<=", 1).under(pooled) is False
    assert compare("n", ">=", 3).under(pooled) is None
    assert compare("n", "<=", 2).under(pooled) is None

    pinned_half = sr.Facts().equal("h", "n//2").equal("h", 1)
    assert compare("n", ">=", 2).under(pinned_half) is True
    assert compare("n", "<=", 3).under(pinned_half) is True
    assert compare("n", "<=", 1).under(pinned_half) is False
    assert compare("n", ">=", 4).under(pinned_half) is False
    assert compare("n", "!=", 1).under(pinned_half) is True
    assert compare("n", "==", 2).under(pinned_half) is None

    even_pinned = pinned_half.multiple_of("n", 2)
    assert compare("n", "==", 2).under(even_pinned) is True
    assert compare("n", "!=", 2).under(even_pinned) is False

    zero_half = sr.Facts().equal("h", "n//2").at_most("h", 0)
    assert compare("n", "<=", 1).under(zero_half) is True
    assert compare("n", ">=", 2).under(zero_half) is False


def test_compare_under_direct_int_on_left() -> None:
    pooled = sr.Facts().equal("h", "n//2").at_least("h", 1)
    n = sr.dim("n")
    assert Compare(1, "!=", n).under(pooled) is True
    assert Compare(1, "==", n).under(pooled) is False
    assert Compare(2, "<=", n).under(pooled) is True
    assert Compare(1, ">=", n).under(pooled) is False
    assert Compare(3, "<=", n).under(pooled) is None
    assert Compare(2, ">=", n).under(pooled) is None


def test_squeeze_and_compare_symmetric_under_name_exchange() -> None:
    for first, second in (("a", "b"), ("b", "a")):
        facts = sr.Facts().equal(first, second).equal("h", f"{first}//2").at_least("h", 1)
        assert isinstance(sr.squeeze((first, 3), facts=facts), Known)
        assert isinstance(sr.squeeze((second, 3), facts=facts), Known)
        assert isinstance(sr.squeeze((first, 3), 0, facts=facts), Refused)
        assert isinstance(sr.squeeze((second, 3), 0, facts=facts), Refused)
        assert compare(first, "!=", 1).under(facts) is True
        assert compare(second, "!=", 1).under(facts) is True
        assert compare(first, "==", 1).under(facts) is False
        assert compare(second, "==", 1).under(facts) is False

    for h, n in (("a", "b"), ("b", "a")):
        facts = sr.Facts().equal(h, f"{n}//2").at_least(h, 1)
        assert isinstance(sr.squeeze((n, 3), facts=facts), Known)
        assert compare(n, "!=", 1).under(facts) is True


def test_compare_under_skips_smt_without_formula_facts() -> None:
    simple = (
        sr.Facts(),
        sr.Facts().at_least("n", 1).at_most("n", 7),
        sr.Facts().not_equal("n", 2),
        sr.Facts().multiple_of("n", 2),
        sr.Facts().not_equal("n", 2).multiple_of("n", 2),
    )
    with patch.object(_smt, "prove_poly", side_effect=AssertionError("Z3 should not be called")):
        for facts in simple:
            for op in ("==", "!=", "<=", ">="):
                compare("n", op, 4).under(facts)


def test_divides_bounded_interval_cases() -> None:
    # No multiple of 8 in [1, 7] or [9, 15].
    for low, high in ((1, 7), (9, 15), (2, 6)):
        facts = sr.Facts().at_least("n", low).at_most("n", high)
        assert divides("n", 8).under(facts) is False
        assert isinstance(sr.reshape(("n",), (8, -1), facts=facts), Refused)
        assert isinstance(sr.reshape(("n",), (-1, 8), facts=facts), Refused)

    # Intervals containing a multiple of 8 (including 0 and the boundary 8) stay undecided.
    for low, high in ((0, 7), (1, 8), (8, 15), (0, 8)):
        facts = sr.Facts().at_least("n", low).at_most("n", high)
        assert divides("n", 8).under(facts) is None

    # Exact pinned values keep working.
    assert divides("n", 8).under(sr.Facts().equal("n", 0)) is True
    assert divides("n", 8).under(sr.Facts().equal("n", 8)) is True
    assert divides("n", 8).under(sr.Facts().equal("n", 7)) is False

    # Scaled expression whose bounds lie strictly between multiples of 8.
    scaled = sr.Facts().at_least("n", 1).at_most("n", 3)
    assert divides("2*n", 8).under(scaled) is False

    # Negative and zero bounds on differences.
    n = sr.dim("n")
    assert divides(sr.dims._difference(n, 7), 8).under(sr.Facts().at_most("n", 6)) is False
    assert divides(sr.dims._difference(n, 8), 8).under(sr.Facts().at_most("n", 7)) is None
    assert divides(sr.dims._difference(n, 15), 8).under(sr.Facts().at_most("n", 6)) is False
    assert divides(sr.dims._difference(n, 1), 8).under(sr.Facts().at_most("n", 2)) is None

    # Bounds tightening with multiple_of.
    even_small = sr.Facts().at_least("n", 1).at_most("n", 7).multiple_of("n", 2)
    assert divides("n", 8).under(even_small) is False

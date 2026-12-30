"""Tests for issue #464 Part 2: joining cases under facts and simplifying never-raising guards."""
from __future__ import annotations

import itertools

import numpy as np

import shaperules as sr
from shaperules import Known, Unknown
from shaperules.cases import FALSE, TRUE, Case, Cases, Split, all_of, any_of, compare
from shaperules.chains import Chain, Ref, Step


def test_repro_snippet_part2() -> None:
    first4 = Chain({"x": ("n",)}, [Step("index", Ref("x"), slice(0, 4))])
    assert sr.requires(first4, facts=sr.Facts().multiple_of("n", 8)).guard == TRUE

    for f in (sr.Facts(), sr.Facts().at_least("n", 1)):
        assert sr.index((4,), slice(sr.dim("1-n"), 0), facts=f) == Known((0,))
        assert sr.slice_length(4, slice(sr.dim("1-n"), 0), facts=f) == Known(0)

    small = sr.Facts().at_most("n", 1)
    assert sr.broadcast(("2*n",), ("n",), facts=small) == Known((sr.dim("2*n"),))
    assert sr.broadcast(("n",), ("2*n",), facts=small) == Known((sr.dim("2*n"),))


def test_sized_slice_facts_do_not_lose_proof() -> None:
    for f in (
        sr.Facts(),
        sr.Facts().at_least("n", 1),
        sr.Facts().at_most("n", 1),
        sr.Facts().at_least("n", 2),
        sr.Facts().at_least("n", 1).at_most("n", 5),
        sr.Facts().at_least("n", 6),
        sr.Facts().multiple_of("n", 2),
    ):
        assert sr.index((4,), slice(sr.dim("1-n"), 0), facts=f) == Known((0,)), f
        assert sr.slice_length(4, slice(sr.dim("1-n"), 0), facts=f) == Known(0), f

    # Also verify against NumPy for small values of n.
    x = np.zeros(4)
    for n in range(10):
        assert x[1 - n : 0].shape == (0,)

    # Other crossed / pinned slice bounds under facts.
    assert sr.index((4,), slice(sr.dim("2-n"), 0), facts=sr.Facts().at_least("n", 2)) == Known((0,))
    assert sr.index((4,), slice(0, sr.dim("n-1")), facts=sr.Facts().at_most("n", 1).at_least("n", 1)) == Known((0,))
    assert sr.index((4,), slice(sr.dim("n-1"), 0), facts=sr.Facts().at_least("n", 1)) == Known((0,))


def test_common_joins_any_of_cases() -> None:
    cases = Cases((
        Split((
            Case(compare("n", "<=", 1), Known((sr.dim("n-1"),))),
            Case(
                any_of(all_of(compare("n", ">=", 2), compare("n", "<=", 5)), compare("n", ">=", 6)),
                Known((0,)),
            ),
        )),
    ))
    assert cases.under(sr.Facts().at_least("n", 1)) == Known((0,))


def test_common_any_of_contradicting_disjunct_and_unknown_disjunct() -> None:
    # One disjunct contradicts facts, the other agrees with the candidate.
    cases_drop = Cases((
        Split((
            Case(compare("n", "==", 0), Known((0,))),
            Case(any_of(compare("n", "==", 1), compare("n", "==", 2)), Known((sr.dim("n-1"),))),
        )),
    ))
    assert cases_drop.under(sr.Facts().at_most("n", 1)) == Known((0,))

    # A disjunct facts cannot express leaves the split undecided.
    cases_keep = Cases((
        Split((
            Case(compare("n", "==", 0), Known((0,))),
            Case(any_of(compare("n", "==", 1), ~sr.cases.divides("n", 2)), Known((sr.dim("n-1"),))),
        )),
    ))
    assert isinstance(cases_keep.under(sr.Facts().at_most("n", 1)), Cases)


def test_broadcast_symmetry_under_facts() -> None:
    small = sr.Facts().at_most("n", 1)
    assert sr.broadcast(("2*n",), ("n",), facts=small) == Known((sr.dim("2*n"),))
    assert sr.broadcast(("n",), ("2*n",), facts=small) == Known((sr.dim("2*n"),))
    assert sr.broadcast_pair("2*n", "n", facts=small) == Known(sr.dim("2*n"))
    assert sr.broadcast_pair("n", "2*n", facts=small) == Known(sr.dim("2*n"))
    assert sr.broadcast(("n",), ("3*n",), facts=small) == Known((sr.dim("3*n"),))
    assert sr.broadcast(("3*n",), ("n",), facts=small) == Known((sr.dim("3*n"),))
    assert sr.broadcast(("n",), ("m*n",), facts=small) == Known((sr.dim("m*n"),))
    assert sr.broadcast(("m*n",), ("n",), facts=small) == Known((sr.dim("m*n"),))
    assert sr.broadcast(("1",), ("n",), ("2*n",), facts=small) == Known((sr.dim("2*n"),))
    assert sr.broadcast(("n",), ("2*n",), ("1",), facts=small) == Known((sr.dim("2*n"),))
    assert sr.broadcast_arrays(("n",), ("2*n",), facts=small) == Known((sr.dim("2*n"),))
    assert sr.where(("n",), ("2*n",), (1,), facts=small) == Known((sr.dim("2*n"),))
    assert sr.clip(("n",), ("2*n",), None, facts=small) == Known((sr.dim("2*n"),))
    assert sr.matmul(("n", 2, 3), ("2*n", 3, 4), facts=small) == Known((sr.dim("2*n"), 2, 4))

    # Through an equality fact linking `a` and `2*n`.
    linked = sr.Facts().equal("a", "2*n").at_most("n", 1)
    assert sr.broadcast(("n",), ("a",), facts=linked) == Known((sr.dim("a"),))
    assert sr.broadcast(("a",), ("n",), facts=linked) == Known((sr.dim("a"),))

    # Cases obtained without facts also collapse under `small` in both operand orders.
    b1 = sr.broadcast(("n",), ("2*n",))
    b2 = sr.broadcast(("2*n",), ("n",))
    assert isinstance(b1, Unknown) and b1.cases is not None
    assert isinstance(b2, Unknown) and b2.cases is not None
    assert b1.cases.under(small) == Known((sr.dim("2*n"),))
    assert b2.cases.under(small) == Known((sr.dim("2*n"),))

    # Multi-operand case where a third axis is unconstrained remains Unknown.
    assert isinstance(sr.broadcast(("n",), ("2*n",), ("m",), facts=small), Unknown)

    # Check against NumPy for n in {0, 1}.
    for n in (0, 1):
        assert np.broadcast_shapes((n,), (2 * n,)) == (2 * n,)
        assert np.broadcast_shapes((2 * n,), (n,)) == (2 * n,)


def test_broadcast_covers_ordered_bounded_names() -> None:
    # n <= m <= 1 allows (0, 0), (0, 1), (1, 1): m is always 1 or n.
    ordered = sr.Facts().at_most("n", "m").at_most("m", 1)
    for n, m in itertools.product(range(2), repeat=2):
        if n <= m:
            assert np.broadcast_shapes((n,), (m,)) == (n,)
    assert sr.broadcast(("n",), ("m",), facts=ordered) == Known((sr.dim("n"),))
    assert sr.broadcast(("m",), ("n",), facts=ordered) == Known((sr.dim("n"),))


def test_requires_guard_for_never_raising_slices_and_chains() -> None:
    m8 = sr.Facts().multiple_of("n", 8)

    for desc, chain, facts, expected in [
        ("x[:4], n%8==0", Chain({"x": ("n",)}, [Step("index", Ref("x"), slice(0, 4))]), m8, "True"),
        ("x[1:4], n%8==0", Chain({"x": ("n",)}, [Step("index", Ref("x"), slice(1, 4))]), m8, "True"),
        (
            "x[2:n] on (m,), n>=2",
            Chain({"x": ("m",)}, [Step("index", Ref("x"), slice(2, sr.dim("n")))]),
            sr.Facts().at_least("n", 2),
            "True",
        ),
        (
            "x[a:b] on (n,)",
            Chain({"x": ("n",)}, [Step("index", Ref("x"), slice(sr.dim("a"), sr.dim("b")))]),
            sr.Facts(),
            "True",
        ),
        (
            "squeeze + slice(1,4), n%8==0",
            Chain({"x": ("n", "m")}, [Step("squeeze", Ref("x")), Step("index", Ref(0), slice(1, 4))]),
            m8,
            "True",
        ),
        (
            "slice(1,4) + slice(0,2), n%8==0",
            Chain({"x": ("n",)}, [Step("index", Ref("x"), slice(1, 4)), Step("index", Ref(0), slice(0, 2))]),
            m8,
            "True",
        ),
        (
            "matmul + slice(1,4), n%8==0",
            Chain(
                {"x": ("n", "d"), "w": ("e", "h")},
                [Step("matmul", Ref("x"), Ref("w")), Step("index", Ref(0), slice(1, 4))],
            ),
            m8,
            "d == e",
        ),
        (
            "matmul + slice(1,4) + slice(0,2), n%8==0",
            Chain(
                {"x": ("n", "d"), "w": ("e", "h")},
                [
                    Step("matmul", Ref("x"), Ref("w")),
                    Step("index", Ref(0), slice(1, 4)),
                    Step("index", Ref(1), slice(0, 2)),
                ],
            ),
            m8,
            "d == e",
        ),
        (
            "x[1:4, 0] on (n, m), n%8==0",
            Chain({"x": ("n", "m")}, [Step("index", Ref("x"), (slice(1, 4), 0))]),
            m8,
            "m >= 1",
        ),
    ]:
        pre = sr.requires(chain, facts=facts)
        assert pre.complete is True, desc
        assert str(pre.guard) == expected, (desc, str(pre.guard))
        assert pre.necessary == pre.guard, desc

    # A slice followed by a step that CAN refuse keeps the exact path condition.
    mixed = Chain(
        {"x": ("n",), "y": ("k",)},
        [Step("index", Ref("x"), slice(1, 4)), Step("broadcast", Ref(0), Ref("y"))],
    )
    pre_mixed = sr.requires(mixed, facts=m8)
    assert pre_mixed.complete is True
    for n in (0, 8, 16):
        for k in range(5):
            try:
                np.broadcast_shapes(np.zeros(n)[1:4].shape, (k,))
                ok = True
            except ValueError:
                ok = False
            assert pre_mixed.guard.holds({"n": n, "k": k}) == ok, (n, k, pre_mixed.guard)

    # A slice with `expect` still filters by the expected shape.
    exp = sr.requires(Chain({"x": ("n",)}, [Step("index", Ref("x"), slice(1, 4))]), facts=m8, expect=(3,))
    assert str(exp.guard) == "n >= 8"

    # A slice followed by a step that refuses one branch does NOT collapse to True.
    partial_refuse = Chain(
        {"x": ("n",)},
        [Step("index", Ref("x"), slice(1, 4)), Step("broadcast", Ref(0), (2,))],
    )
    pre_partial = sr.requires(partial_refuse, facts=m8)
    assert pre_partial.complete is True
    assert pre_partial.guard == FALSE

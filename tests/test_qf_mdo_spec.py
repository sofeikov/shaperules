"""Unit, property, and corpus tests for the Artifact 2A `QF_MDO` executable specification."""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import z3
from experimental.tensor_nia.qf_mdo_ir import (
    FactorRule,
    LogRational,
    LoweringStatus,
    MdoComparison,
    MdoConjunction,
    MdoDivisibility,
    MdoLiteralKind,
    MonomialTerm,
    SignClass,
    compute_rounding_witness,
    dominance_constraints_for_factor,
    expand_factored,
    factor_polynomial,
    lower_to_mdo_ir,
    verify_log_inequality,
)
from experimental.tensor_nia.smt_classifier import (
    Fragment,
    Poly,
    RelOp,
    Subtag,
    VarAtom,
    VarKind,
    _poly_mul,
    _PolyBuilder,
    classify_assertions,
)
from hypothesis import given, settings
from hypothesis import strategies as st

_ROOT = Path(__file__).resolve().parent.parent
_QUERIES_DIR = _ROOT / "experimental" / "tensor_nia" / "benchmarks" / "queries"


def _vars(*names: str) -> tuple[z3.Context, list[z3.ArithRef]]:
    """Create a fresh Z3 context and integer variables for the given names.

    Args:
        *names: Raw Z3 symbol names to declare.

    Returns:
        A pair `(ctx, vars_list)` owning the newly declared Z3 `Int` symbols.
    """
    ctx = z3.Context()
    return ctx, [z3.Int(name, ctx=ctx) for name in names]


def _parse_smt2_file(path: Path) -> list[Any]:
    """Parse a committed `.smt2` benchmark file into a list of Z3 assertion ASTs.

    Args:
        path: Path to an `.smt2` file under `experimental/tensor_nia/benchmarks/queries/`.

    Returns:
        List of Z3 boolean assertion expressions parsed into a fresh `z3.Context`.
    """
    clean = "\n".join(
        ln
        for ln in path.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith(("(set-logic", "(set-info", "(check-sat"))
    )
    return list(z3.parse_smt2_string(clean, ctx=z3.Context()))


def _var_atom(name: str) -> VarAtom:
    """Construct a `VarAtom` with `VarKind.DIM` for polynomial factorization tests.

    Args:
        name: Variable name string.

    Returns:
        `VarAtom(name, VarKind.DIM)`.
    """
    return VarAtom(name, VarKind.DIM)


def _mul_polys(*polys: Poly) -> Poly:
    """Multiply a sequence of `Poly` objects into one expanded `Poly`.

    Args:
        *polys: One or more polynomials to multiply together.

    Returns:
        Exact expanded polynomial product.
    """
    acc: Poly = {(): 1}
    for poly in polys:
        nxt = _poly_mul(acc, poly)
        assert nxt is not None
        acc = nxt
    return acc


def test_log_rational_exact_ordering_and_arithmetic() -> None:
    """`LogRational` performs exact `Lambda_Q` arithmetic, ordering, and root bounds without floats."""
    zero = LogRational.zero()
    assert zero.is_zero()
    assert zero.sign() == 0
    assert zero.floor_exp() == 1
    assert zero.ceil_exp() == 1

    half_log2 = LogRational.from_int(2).scale(Fraction(1, 2))
    third_log3 = LogRational.from_int(3).scale(Fraction(1, 3))
    half_log3 = LogRational.from_int(3).scale(Fraction(1, 2))
    assert half_log2 < third_log3 < half_log3
    assert half_log3 > third_log3 > half_log2
    assert third_log3 <= third_log3 and third_log3 >= third_log3

    # Exact cancellation: log(3/2) + log(2/3) == 0.
    lr_pos = LogRational.from_fraction(Fraction(3, 2))
    lr_neg = LogRational.from_fraction(Fraction(2, 3))
    assert (lr_pos + lr_neg) == zero
    assert lr_neg.sign() == -1
    assert lr_neg.floor_exp() == 0
    assert lr_neg.ceil_exp() == 1

    # Exact integer bounds for 10^(1/2) ~ 3.162... and 27^(1/3) == 3.
    sqrt_10 = LogRational.from_int(10).scale(Fraction(1, 2))
    assert sqrt_10.floor_exp() == 3
    assert sqrt_10.ceil_exp() == 4
    cbrt_27 = LogRational.from_int(27).scale(Fraction(1, 3))
    assert cbrt_27 == LogRational.from_int(3)
    assert cbrt_27.floor_exp() == 3
    assert cbrt_27.ceil_exp() == 3

    # Large integer factorization (> 1000^2) exercises Pollard-rho path cleanly,
    # including composites above `_MR_DETERMINISTIC_LIMIT` such as `1009**8`.
    big_n = 1009 * 1013 * 1019
    assert LogRational.from_int(big_n).as_root_ratio() == (big_n, 1, 1)
    huge_composite = 1009**8
    lr_huge = LogRational.from_int(huge_composite)
    assert lr_huge.exponents == ((1009, Fraction(8)),)
    assert lr_huge.as_root_ratio() == (huge_composite, 1, 1)

    with pytest.raises(ValueError):
        LogRational.from_int(0)
    with pytest.raises(ValueError):
        LogRational.from_fraction(Fraction(-1, 2))
    with pytest.raises(ValueError):
        LogRational.from_prime_powers({4: 1})
    # Smallest strong pseudoprime to the 12 Miller-Rabin bases (399165290221 * 798330580441)
    # must raise ValueError rather than silently passing `_is_prime`.
    with pytest.raises(ValueError):
        LogRational.from_int(318_665_857_834_031_151_167_461)
    with pytest.raises(ValueError):
        LogRational.from_prime_powers({318_665_857_834_031_151_167_461: 1})


@given(
    e2=st.fractions(min_value=-4, max_value=4, max_denominator=4),
    e3=st.fractions(min_value=-3, max_value=3, max_denominator=4),
    e5=st.fractions(min_value=-2, max_value=2, max_denominator=4),
)
@settings(max_examples=80, deadline=None)
def test_log_rational_floor_and_ceil_exp_property(e2: Fraction, e3: Fraction, e5: Fraction) -> None:
    """`floor_exp` and `ceil_exp` satisfy exact big-integer `D`-th power bracket inequalities.

    Args:
        e2: Rational exponent of `log(2)`.
        e3: Rational exponent of `log(3)`.
        e5: Rational exponent of `log(5)`.
    """
    lr = LogRational.from_prime_powers({2: e2, 3: e3, 5: e5})
    num, den, denom_exp = lr.as_root_ratio()
    assert math.gcd(num, den) == 1
    assert (lr.sign() == 0) == lr.is_zero()
    assert (-lr).sign() == -lr.sign()

    fl = lr.floor_exp()
    cl = lr.ceil_exp()
    assert fl >= 0 and cl >= 1
    assert (fl**denom_exp) * den <= num < ((fl + 1) ** denom_exp) * den
    assert ((cl - 1) ** denom_exp) * den < num <= (cl**denom_exp) * den
    if fl == cl:
        assert (fl**denom_exp) * den == num
    else:
        assert cl == fl + 1


def test_divisibility_composite_negation_produces_prime_disjunction() -> None:
    """Composite `d !| t` decomposes into a prime-witness disjunction, whereas `d | t` is conjunctive."""
    term_a = MonomialTerm.var("a")
    pos_6 = MdoDivisibility(modulus=6, term=term_a, negated=False)
    neg_6 = MdoDivisibility(modulus=6, term=term_a, negated=True)
    assert pos_6.kind is MdoLiteralKind.DIVISIBILITY
    assert neg_6.kind is MdoLiteralKind.DIVISIBILITY

    pos_dnf = pos_6.prime_power_constraints()
    assert len(pos_dnf) == 1
    assert len(pos_dnf[0]) == 2
    assert {(b.prime, b.bound, b.is_upper) for b in pos_dnf[0]} == {(2, 1, False), (3, 1, False)}

    neg_dnf = neg_6.prime_power_constraints()
    assert len(neg_dnf) == 2
    assert {(clause[0].prime, clause[0].bound, clause[0].is_upper) for clause in neg_dnf} == {
        (2, 0, True),
        (3, 0, True),
    }

    # Coefficient absorption: `12 !| 2*a` needs `v_2(a) <= 0` OR `v_3(a) <= 0`.
    neg_12 = MdoDivisibility(modulus=12, term=MonomialTerm.var("a", coeff=2), negated=True)
    neg_12_dnf = neg_12.prime_power_constraints()
    assert {(clause[0].prime, clause[0].bound, clause[0].is_upper) for clause in neg_12_dnf} == {
        (2, 0, True),
        (3, 0, True),
    }

    # Tautology and contradiction edge cases.
    assert MdoDivisibility(4, MonomialTerm.var("a", coeff=4), negated=False).prime_power_constraints() == ((),)
    assert MdoDivisibility(4, MonomialTerm.var("a", coeff=4), negated=True).prime_power_constraints() == ()
    assert MdoDivisibility(4, MonomialTerm.const(0), negated=False).prime_power_constraints() == ((),)
    assert MdoDivisibility(4, MonomialTerm.const(0), negated=True).prime_power_constraints() == ()


@given(
    modulus=st.integers(min_value=1, max_value=120),
    coeff=st.integers(min_value=1, max_value=60),
    e1=st.integers(min_value=0, max_value=3),
    e2=st.integers(min_value=0, max_value=3),
    negated=st.booleans(),
    x=st.integers(min_value=1, max_value=120),
    y=st.integers(min_value=1, max_value=120),
)
@settings(max_examples=120, deadline=None)
def test_divisibility_prime_power_equivalence_property(
    modulus: int,
    coeff: int,
    e1: int,
    e2: int,
    negated: bool,
    x: int,
    y: int,
) -> None:
    """Prime-power DNF decomposition matches `MdoDivisibility.eval` on every positive assignment.

    Args:
        modulus: Positive divisor `d`.
        coeff: Positive monomial coefficient `c`.
        e1: Exponent of variable `x`.
        e2: Exponent of variable `y`.
        negated: Whether the divisibility literal is negated (`d !| t`).
        x: Positive test value for `x`.
        y: Positive test value for `y`.
    """
    powers = tuple((name, exp) for name, exp in (("x", e1), ("y", e2)) if exp > 0)
    lit = MdoDivisibility(modulus=modulus, term=MonomialTerm(coeff, powers), negated=negated)
    env = {"x": x, "y": y}
    dnf = lit.prime_power_constraints()
    dnf_holds = any(all(bound.eval_positive(env) for bound in clause) for clause in dnf)
    assert dnf_holds == lit.eval(env)


def test_lower_to_mdo_ir_strict_pm1_product_splits_and_rejections() -> None:
    """`lower_to_mdo_ir` handles `±1` offsets, `p:k` splits, mods, disjunctions, and non-MDO atoms."""
    ctx, (a, b, c, d, p0) = _vars("v:a", "v:b", "v:c", "v:d", "p:0")
    res = lower_to_mdo_ir(
        [
            a >= 0,
            b >= 0,
            c >= 0,
            d >= 0,
            p0 == a * b,
            p0 - c * d + 1 <= 0,  # strict a*b < c*d
            a - b - 1 >= 0,  # strict a > b
            ((-2) * a) % 4 == 0,
            z3.Not((c * d) % 6 == 0),
            z3.Distinct(a, c),
            a + 5 >= 0,  # tautology on Z>=0
        ],
        z3=z3,
    )
    assert res.status is LoweringStatus.LOWERED
    assert res.system is not None
    assert res.system.used_strict_offset_pm1 is True
    assert res.system.variables == ("v:a", "v:b", "v:c", "v:d")
    assert len(res.system.divisibilities) == 2

    # Disjunction returns `LoweringStatus.CONTAINS_DISJUNCTION`.
    disj = lower_to_mdo_ir([a >= 0, b >= 0, z3.Or(a == 1, b == 1)], z3=z3)
    assert disj.status is LoweringStatus.CONTAINS_DISJUNCTION
    assert disj.system is None

    # Additive LIA or mixed nonlinear atoms return `LoweringStatus.OUTSIDE_FRAGMENT`.
    out_lia = lower_to_mdo_ir([a >= 0, b >= 0, c >= 0, a + b == c], z3=z3)
    assert out_lia.status is LoweringStatus.OUTSIDE_FRAGMENT
    out_nl = lower_to_mdo_ir([a >= 0, b >= 0, c >= 0, d >= 0, a * b - c * d == 1], z3=z3)
    assert out_nl.status is LoweringStatus.OUTSIDE_FRAGMENT


    # Empty `Or([])` and `Not(And([]))` are contradictions (`False`); `And([])` and `Not(Or([]))` are tautologies.
    empty_or = lower_to_mdo_ir([a >= 0, z3.Or([], ctx)], z3=z3)
    assert empty_or.status is LoweringStatus.LOWERED and empty_or.system is not None
    assert empty_or.system.eval({"v:a": 0}) is False
    assert empty_or.system.propagate_signs().consistent is False

    neg_empty_and = lower_to_mdo_ir([a >= 0, z3.Not(z3.And([], ctx))], z3=z3)
    assert neg_empty_and.status is LoweringStatus.LOWERED and neg_empty_and.system is not None
    assert neg_empty_and.system.eval({"v:a": 0}) is False
    assert neg_empty_and.system.propagate_signs().consistent is False

    empty_and = lower_to_mdo_ir([a >= 0, z3.And([], ctx), z3.Not(z3.Or([], ctx))], z3=z3)
    assert empty_and.status is LoweringStatus.LOWERED and empty_and.system is not None
    assert empty_and.system.eval({"v:a": 0}) is True
    assert empty_and.system.propagate_signs().consistent is True

    # Missing explicit non-negative lower bound (`>= 0`) returns `OUTSIDE_FRAGMENT`.
    missing_lb = lower_to_mdo_ir([a < 0], z3=z3)
    assert missing_lb.status is LoweringStatus.OUTSIDE_FRAGMENT
    assert missing_lb.system is None
    missing_eq = lower_to_mdo_ir([a == b], z3=z3)
    assert missing_eq.status is LoweringStatus.OUTSIDE_FRAGMENT
    # `Not(a <= -1)` is exact `a >= 0` over integers and lowers cleanly.
    neg_le_neg1 = lower_to_mdo_ir([z3.Not(a <= -1)], z3=z3)
    assert neg_le_neg1.status is LoweringStatus.LOWERED and neg_le_neg1.system is not None
    assert neg_le_neg1.system.eval({"v:a": 0}) is True
    assert neg_le_neg1.system.eval({"v:a": -1}) is False

    # Boolean `Distinct` must not be lowered as integers.
    p_bool, q_bool, r_bool = z3.Bools("P Q R", ctx=ctx)
    bool_dist = lower_to_mdo_ir([z3.Distinct(p_bool, q_bool, r_bool)], z3=z3)
    assert bool_dist.status is LoweringStatus.CONTAINS_DISJUNCTION
    assert bool_dist.system is None
    bool_dist2 = lower_to_mdo_ir([z3.Distinct(p_bool, q_bool)], z3=z3)
    assert bool_dist2.status is LoweringStatus.CONTAINS_DISJUNCTION

    # Exact `±1` offset `M1 - M2 - 1 < 0` lowers to `M1 <= M2` (not `<`), and 3-arg `Distinct` checks all pairs.
    pm1_le = lower_to_mdo_ir([a >= 0, b >= 0, a - b - 1 < 0], z3=z3)
    assert pm1_le.status is LoweringStatus.LOWERED and pm1_le.system is not None
    assert pm1_le.system.eval({"v:a": 3, "v:b": 3}) is True
    assert pm1_le.system.eval({"v:a": 4, "v:b": 3}) is False

    dist3 = lower_to_mdo_ir([a >= 0, b >= 0, c >= 0, z3.Distinct(a, b, c)], z3=z3)
    assert dist3.status is LoweringStatus.LOWERED and dist3.system is not None
    assert dist3.system.eval({"v:a": 1, "v:b": 2, "v:c": 1}) is False
    assert dist3.system.eval({"v:a": 1, "v:b": 2, "v:c": 3}) is True

    # `Not(Or(...))` negates every child.
    not_or = lower_to_mdo_ir([a >= 0, b >= 0, z3.Not(z3.Or(a == 1, b == 2))], z3=z3)
    assert not_or.status is LoweringStatus.LOWERED and not_or.system is not None
    assert not_or.system.eval({"v:a": 1, "v:b": 3}) is False
    assert not_or.system.eval({"v:a": 3, "v:b": 2}) is False
    assert not_or.system.eval({"v:a": 3, "v:b": 3}) is True


def test_lower_to_mdo_ir_strict_pm1_boundaries_and_mutant_guards() -> None:
    """Explicit boundary cases at `M1 == M2` for all four `±1` encodings plus conjunction/false/unsat guards."""
    ctx, (a, b, c, d) = _vars("v:a", "v:b", "v:c", "v:d")
    m1 = a * b
    m2 = c * d
    # Point where M1 == M2 == 6, plus strict neighbors M1 < M2 (5 < 6) and M1 > M2 (7 > 6).
    eq_env = {"v:a": 2, "v:b": 3, "v:c": 1, "v:d": 6}
    lt_env = {"v:a": 1, "v:b": 5, "v:c": 1, "v:d": 6}
    gt_env = {"v:a": 1, "v:b": 7, "v:c": 1, "v:d": 6}

    pm1_cases: tuple[tuple[Any, RelOp, bool, bool, bool], ...] = (
        (m1 - m2 + 1 <= 0, RelOp.LT, False, True, False),
        (m1 - m2 - 1 >= 0, RelOp.GT, False, False, True),
        (m1 - m2 + 1 > 0, RelOp.GE, True, False, True),
        (m1 - m2 - 1 < 0, RelOp.LE, True, True, False),
    )
    for expr, expected_op, at_eq, at_lt, at_gt in pm1_cases:
        res = lower_to_mdo_ir([a >= 0, b >= 0, c >= 0, d >= 0, expr], z3=z3)
        assert res.status is LoweringStatus.LOWERED and res.system is not None
        assert res.system.used_strict_offset_pm1 is True
        nl_cmps = [cmp for cmp in res.system.comparisons if cmp.lhs.degree() == 2]
        assert len(nl_cmps) == 1 and nl_cmps[0].op is expected_op
        assert res.system.eval(eq_env) is at_eq
        assert res.system.eval(lt_env) is at_lt
        assert res.system.eval(gt_env) is at_gt

    # `Not(And(x, y))` is a disjunction and must be rejected as a conjunction.
    neg_and = lower_to_mdo_ir([a >= 0, b >= 0, z3.Not(z3.And(a == 1, b == 1))], z3=z3)
    assert neg_and.status is LoweringStatus.CONTAINS_DISJUNCTION
    assert neg_and.system is None

    # A literal `False` assertion must not be dropped.
    false_res = lower_to_mdo_ir([a >= 0, z3.BoolVal(False, ctx=ctx)], z3=z3)
    assert false_res.status is LoweringStatus.LOWERED and false_res.system is not None
    assert false_res.system.eval({"v:a": 0}) is False
    assert false_res.system.propagate_signs().consistent is False

    # `t + k <= 0` with positive `k` is unsatisfiable over `Z>=0` and must not be treated as true.
    for bad_ineq in (a + 3 <= 0, a * b + 2 <= 0, a + 1 < 0, a + 4 == 0):
        bad_res = lower_to_mdo_ir([a >= 0, b >= 0, bad_ineq], z3=z3)
        assert bad_res.status is LoweringStatus.LOWERED and bad_res.system is not None
        assert bad_res.system.eval({"v:a": 0, "v:b": 0}) is False
        assert bad_res.system.propagate_signs().consistent is False


def test_lower_to_mdo_ir_drops_trivial_nonneg_atoms_matching_classifier() -> None:
    """`lower_to_mdo_ir` skips the same trivial non-negative atoms as `classify_assertions`."""
    ctx, (a, b, c, d) = _vars("v:a", "v:b", "v:c", "v:d")
    queries: tuple[list[Any], ...] = (
        [a >= 0, b >= 0, c >= 0, d >= 0, a * b == c * d, a * b + c >= 0],
        [a >= 0, b >= 0, c >= 0, d >= 0, a * b == c * d, a * a + 1 >= 0],
        [a >= 0, b >= 0, c >= 0, d >= 0, a * b <= c * d, a * b + c * d + 2 > 0],
        [a >= 0, b >= 0, c >= 0, d >= 0, a * b == c * d, -(a * b + c) <= 0],
    )
    for assertions in queries:
        cls = classify_assertions(assertions, z3=z3)
        assert cls.bucket is Fragment.QF_MDO
        assert Subtag.HAS_DISJUNCTION not in cls.subtags
        res = lower_to_mdo_ir(assertions, z3=z3)
        assert res.status is LoweringStatus.LOWERED and res.system is not None
        assert res.system.eval({"v:a": 2, "v:b": 3, "v:c": 1, "v:d": 6}) is True
        assert res.system.eval({"v:a": 2, "v:b": 3, "v:c": 1, "v:d": 5}) is False


def _build_z3_mono(vs: tuple[Any, Any, Any], coeff: int, exps: tuple[int, int, int], ctx: z3.Context) -> Any:
    """Build a Z3 monomial expression `coeff * x**e0 * y**e1 * z**e2`.

    Args:
        vs: Triple `(x, y, z)` of Z3 `Int` variables.
        coeff: Non-negative integer coefficient.
        exps: Triple of non-negative exponents `(e0, e1, e2)`.
        ctx: Owning `z3.Context`.

    Returns:
        Z3 arithmetic expression representing the monomial.
    """
    acc: Any = z3.IntVal(coeff, ctx=ctx)
    for var, exp in zip(vs, exps, strict=True):
        for _ in range(exp):
            acc = acc * var
    return acc


def _apply_z3_relop(lhs: Any, op_idx: int, rhs: Any) -> Any:
    """Construct a Z3 comparison from an integer operator index `0..5`.

    Args:
        lhs: Left-hand Z3 arithmetic expression.
        op_idx: Operator selector in `0..5` (`==, !=, <, <=, >, >=`).
        rhs: Right-hand Z3 arithmetic expression.

    Returns:
        Z3 boolean comparison expression.
    """
    if op_idx == 0:
        return lhs == rhs
    if op_idx == 1:
        return lhs != rhs
    if op_idx == 2:
        return lhs < rhs
    if op_idx == 3:
        return lhs <= rhs
    if op_idx == 4:
        return lhs > rhs
    return lhs >= rhs


@st.composite
def _random_mdo_atom_spec(draw: st.DrawFn) -> tuple[Any, ...]:
    """Draw a specification tuple for one random conjunctive `QF_MDO` Z3 assertion.

    Covers product comparisons (with side swaps and sign flips), all four `±1` strict-offset
    encodings, single-monomial bounds, constant comparisons, positive/negative divisibilities,
    3-arg `Distinct`, `Not(Or(...))`, `Not(Implies(...))`, and double negation.

    Args:
        draw: Hypothesis `DrawFn` sampler.

    Returns:
        Hashable tuple describing one Z3 assertion to instantiate in a fresh `z3.Context`.
    """
    kind = draw(
        st.sampled_from(
            (
                "prod_cmp",
                "prod_diff_neg",
                "pm1_offset",
                "single_mono",
                "const_cmp",
                "div",
                "distinct3",
                "not_or",
                "not_implies",
            )
        )
    )
    exps_st = st.tuples(
        st.integers(min_value=0, max_value=2),
        st.integers(min_value=0, max_value=2),
        st.integers(min_value=0, max_value=1),
    )
    coeff_st = st.integers(min_value=1, max_value=3)

    if kind == "prod_cmp":
        return (
            kind,
            draw(coeff_st),
            draw(exps_st),
            draw(coeff_st),
            draw(exps_st),
            draw(st.integers(min_value=0, max_value=5)),
            draw(st.booleans()),
        )
    if kind == "prod_diff_neg":
        # Negative-leading difference `c2*M2 - c1*M1 op 0` (forces side swap + operator flip).
        return (
            kind,
            draw(coeff_st),
            draw(exps_st),
            draw(coeff_st),
            draw(exps_st),
            draw(st.integers(min_value=0, max_value=5)),
            draw(st.booleans()),
        )
    if kind == "pm1_offset":
        # All four exact `±1` strict-offset forms (plus sign-flipped / negated variants).
        offset_op = draw(st.sampled_from(((1, 3), (1, 4), (-1, 5), (-1, 2))))
        return (
            kind,
            draw(coeff_st),
            draw(exps_st),
            draw(coeff_st),
            draw(exps_st),
            offset_op[0],
            offset_op[1],
            draw(st.booleans()),
            draw(st.booleans()),
        )
    if kind == "single_mono":
        return (
            kind,
            draw(coeff_st),
            draw(exps_st),
            draw(st.integers(min_value=-4, max_value=4)),
            draw(st.integers(min_value=0, max_value=5)),
            draw(st.booleans()),
            draw(st.booleans()),
        )
    if kind == "const_cmp":
        return (
            kind,
            draw(st.integers(min_value=-3, max_value=3)),
            draw(st.integers(min_value=0, max_value=5)),
            draw(st.booleans()),
        )
    if kind == "div":
        return (
            kind,
            draw(coeff_st),
            draw(exps_st),
            draw(st.sampled_from((1, 2, 3, 4, 6))),
            draw(st.booleans()),
        )
    if kind == "distinct3":
        return (
            kind,
            draw(coeff_st),
            draw(exps_st),
            draw(coeff_st),
            draw(exps_st),
            draw(coeff_st),
            draw(exps_st),
        )
    return (
        kind,
        draw(coeff_st),
        draw(exps_st),
        draw(st.integers(min_value=0, max_value=4)),
        draw(st.integers(min_value=0, max_value=5)),
        draw(coeff_st),
        draw(exps_st),
        draw(st.integers(min_value=0, max_value=4)),
        draw(st.integers(min_value=0, max_value=5)),
    )


def _materialize_atom(spec: tuple[Any, ...], vs: tuple[Any, Any, Any], ctx: z3.Context) -> Any:
    """Instantiate a random `QF_MDO` atom specification as a Z3 boolean expression.

    Args:
        spec: Tuple generated by `_random_mdo_atom_spec`.
        vs: Triple `(x, y, z)` of Z3 `Int` variables.
        ctx: Owning `z3.Context`.

    Returns:
        Z3 boolean expression.
    """
    kind = spec[0]
    zero = z3.IntVal(0, ctx=ctx)
    if kind == "prod_cmp":
        _, c1, e1, c2, e2, op_idx, neg = spec
        expr = _apply_z3_relop(_build_z3_mono(vs, c1, e1, ctx), op_idx, _build_z3_mono(vs, c2, e2, ctx))
        return z3.Not(expr) if neg else expr
    if kind == "prod_diff_neg":
        _, c1, e1, c2, e2, op_idx, neg = spec
        diff = (-_build_z3_mono(vs, c1, e1, ctx)) + _build_z3_mono(vs, c2, e2, ctx)
        expr = _apply_z3_relop(diff, op_idx, zero)
        return z3.Not(expr) if neg else expr
    if kind == "pm1_offset":
        _, c1, e1, c2, e2, offset, op_idx, flip_sign, neg = spec
        m1 = _build_z3_mono(vs, c1, e1, ctx)
        m2 = _build_z3_mono(vs, c2, e2, ctx)
        if flip_sign:
            # Negate both sides and flip comparison so `-(m1 - m2 + offset) flip(op) 0`.
            flip_map = {2: 4, 3: 5, 4: 2, 5: 3}
            expr = _apply_z3_relop(m2 - m1 - offset, flip_map[op_idx], zero)
        else:
            expr = _apply_z3_relop(m1 - m2 + offset, op_idx, zero)
        return z3.Not(expr) if neg else expr
    if kind == "single_mono":
        _, c1, e1, k, op_idx, neg_coeff, neg = spec
        m1 = _build_z3_mono(vs, c1, e1, ctx)
        lhs = (-m1) + k if neg_coeff else m1 + k
        expr = _apply_z3_relop(lhs, op_idx, zero)
        return z3.Not(expr) if neg else expr
    if kind == "const_cmp":
        _, k, op_idx, neg = spec
        expr = _apply_z3_relop(z3.IntVal(k, ctx=ctx), op_idx, zero)
        return z3.Not(expr) if neg else expr
    if kind == "div":
        _, c1, e1, mod, neg = spec
        m1 = _build_z3_mono(vs, c1, e1, ctx)
        expr = (m1 % mod) == 0
        return z3.Not(expr) if neg else expr
    if kind == "distinct3":
        _, c1, e1, c2, e2, c3, e3 = spec
        return z3.Distinct(
            _build_z3_mono(vs, c1, e1, ctx),
            _build_z3_mono(vs, c2, e2, ctx),
            _build_z3_mono(vs, c3, e3, ctx),
        )
    if kind == "not_or":
        _, c1, e1, k1, op1, c2, e2, k2, op2 = spec
        a1 = _apply_z3_relop(_build_z3_mono(vs, c1, e1, ctx), op1, z3.IntVal(k1, ctx=ctx))
        a2 = _apply_z3_relop(_build_z3_mono(vs, c2, e2, ctx), op2, z3.IntVal(k2, ctx=ctx))
        return z3.Not(z3.Or(a1, a2))
    _, c1, e1, k1, op1, c2, e2, k2, op2 = spec
    a1 = _apply_z3_relop(_build_z3_mono(vs, c1, e1, ctx), op1, z3.IntVal(k1, ctx=ctx))
    a2 = _apply_z3_relop(_build_z3_mono(vs, c2, e2, ctx), op2, z3.IntVal(k2, ctx=ctx))
    return z3.Not(z3.Implies(a1, a2))


_TEST_BOX: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, 0),
    (1, 0, 0),
    (0, 1, 2),
    (1, 0, 2),
    (1, 2, 0),
    (1, 1, 1),
    (1, 2, 3),
    (2, 1, 1),
    (2, 2, 2),
    (3, 2, 1),
)


@given(atom_specs=st.lists(_random_mdo_atom_spec(), min_size=1, max_size=5))
@settings(max_examples=80, deadline=None)
def test_lower_to_mdo_ir_matches_z3_semantics_property(atom_specs: list[tuple[Any, ...]]) -> None:
    """Random `QF_MDO` formulas agree between `MdoConjunction.eval`, Z3, and `propagate_signs` on a box.

    Args:
        atom_specs: Random list of conjunctive `QF_MDO` Z3 assertion specifications.
    """
    ctx, (x, y, z) = _vars("v:x", "v:y", "v:z")
    vs = (x, y, z)
    assertions: list[Any] = [x >= 0, y >= 0, z >= 0]
    assertions.extend(_materialize_atom(spec, vs, ctx) for spec in atom_specs)

    res = lower_to_mdo_ir(assertions, z3=z3)
    assert res.status is LoweringStatus.LOWERED
    assert res.system is not None
    prop = res.system.propagate_signs()

    for vx, vy, vz in _TEST_BOX:
        subs = [(x, z3.IntVal(vx, ctx=ctx)), (y, z3.IntVal(vy, ctx=ctx)), (z, z3.IntVal(vz, ctx=ctx))]
        z3_holds = all(z3.is_true(z3.simplify(z3.substitute(a, subs))) for a in assertions)
        env = {"v:x": vx, "v:y": vy, "v:z": vz}
        ir_holds = res.system.eval(env)
        assert ir_holds == z3_holds, f"Mismatch at {env} on specs {atom_specs}"
        if ir_holds:
            assert prop.consistent is True
            for name, val in env.items():
                if prop.signs[name] is SignClass.ZERO:
                    assert val == 0
                elif prop.signs[name] is SignClass.POSITIVE:
                    assert val >= 1


def test_propagate_signs_unit_cases() -> None:
    """Phase 0 `propagate_signs` infers forced zeros, forced positives, and contradictions."""
    # `a >= 1` and `a * b == 0` forces `b == 0`.
    sys_zero = MdoConjunction(
        variables=("a", "b", "c"),
        comparisons=(
            MdoComparison(MonomialTerm.var("a"), RelOp.GE, MonomialTerm.const(1)),
            MdoComparison(MonomialTerm(1, (("a", 1), ("b", 1))), RelOp.EQ, MonomialTerm.const(0)),
        ),
        divisibilities=(),
    )
    prop = sys_zero.propagate_signs()
    assert prop.consistent is True
    assert prop.signs["a"] is SignClass.POSITIVE
    assert prop.signs["b"] is SignClass.ZERO
    assert prop.signs["c"] is SignClass.UNKNOWN
    assert prop.ambiguous_vars == ("c",)

    # `4 !| 4*a` is immediately inconsistent.
    sys_bad_div = MdoConjunction(
        variables=("a",),
        comparisons=(),
        divisibilities=(MdoDivisibility(4, MonomialTerm.var("a", coeff=4), negated=True),),
    )
    assert sys_bad_div.propagate_signs().consistent is False

    # `a == 0` and `a > b` is immediately inconsistent.
    sys_bad_gt = MdoConjunction(
        variables=("a", "b"),
        comparisons=(
            MdoComparison(MonomialTerm.var("a"), RelOp.EQ, MonomialTerm.const(0)),
            MdoComparison(MonomialTerm.var("a"), RelOp.GT, MonomialTerm.var("b")),
        ),
        divisibilities=(),
    )
    assert sys_bad_gt.propagate_signs().consistent is False

    # `x < 1`, `1 > y`, and `2*z <= 1` all force zero; `w >= 0` stays `UNKNOWN`.
    sys_lt1 = MdoConjunction(
        variables=("w", "x", "y", "z"),
        comparisons=(
            MdoComparison(MonomialTerm.var("w"), RelOp.GE, MonomialTerm.const(0)),
            MdoComparison(MonomialTerm.var("x"), RelOp.LT, MonomialTerm.const(1)),
            MdoComparison(MonomialTerm.const(1), RelOp.GT, MonomialTerm.var("y")),
            MdoComparison(MonomialTerm.var("z", coeff=2), RelOp.LE, MonomialTerm.const(1)),
        ),
        divisibilities=(),
    )
    prop_lt1 = sys_lt1.propagate_signs()
    assert prop_lt1.consistent is True
    assert prop_lt1.signs["x"] is SignClass.ZERO
    assert prop_lt1.signs["y"] is SignClass.ZERO
    assert prop_lt1.signs["z"] is SignClass.ZERO
    assert prop_lt1.signs["w"] is SignClass.UNKNOWN
    assert prop_lt1.ambiguous_vars == ("w",)

    # `Not(a >= 1)` lowers to `a < 1` and forces `a == 0`.
    ctx, (za,) = _vars("v:a")
    res_not_ge1 = lower_to_mdo_ir([za >= 0, z3.Not(za >= 1)], z3=z3)
    assert res_not_ge1.status is LoweringStatus.LOWERED and res_not_ge1.system is not None
    prop_not_ge1 = res_not_ge1.system.propagate_signs()
    assert prop_not_ge1.consistent is True
    assert prop_not_ge1.signs["v:a"] is SignClass.ZERO


def test_corpus_all_committed_qf_mdo_files_lower_cleanly() -> None:
    """Every committed `Fragment.QF_MDO` `.smt2` benchmark lowers cleanly and matches Phase 0 traces."""
    smt2_files = sorted(_QUERIES_DIR.rglob("*.smt2"))
    assert len(smt2_files) >= 90

    qf_mdo_checked = 0
    for path in smt2_files:
        assertions = _parse_smt2_file(path)
        cls = classify_assertions(assertions, z3=z3)
        if cls.bucket is not Fragment.QF_MDO:
            continue
        qf_mdo_checked += 1
        res = lower_to_mdo_ir(assertions, z3=z3)
        if Subtag.HAS_DISJUNCTION in cls.subtags:
            assert res.status is LoweringStatus.CONTAINS_DISJUNCTION, path
        else:
            assert res.status is LoweringStatus.LOWERED, f"{path}: {res.reason}"
            assert res.system is not None
            assert len(res.system.variables) == cls.num_vars, path

    assert qf_mdo_checked >= 14

    # Trace 1: 28-variable multiplicative Fibonacci chain (`01_qf_mdo_b44d688757.smt2`).
    fib_path = _QUERIES_DIR / "z3_timeouts" / "01_qf_mdo_b44d688757.smt2"
    fib_res = lower_to_mdo_ir(_parse_smt2_file(fib_path), z3=z3)
    assert fib_res.status is LoweringStatus.LOWERED and fib_res.system is not None
    assert len(fib_res.system.variables) == 28
    fib_signs = fib_res.system.propagate_signs()
    assert fib_signs.consistent is True
    assert fib_signs.ambiguous_vars == ()
    assert all(sign is SignClass.POSITIVE for sign in fib_signs.signs.values())

    # Trace 2: Prime-parity divisibility UNSAT (`24_qf_mdo_12ae8366b9.smt2`).
    div_path = _QUERIES_DIR / "z3_timeouts" / "24_qf_mdo_12ae8366b9.smt2"
    div_res = lower_to_mdo_ir(_parse_smt2_file(div_path), z3=z3)
    assert div_res.status is LoweringStatus.LOWERED and div_res.system is not None
    assert len(div_res.system.divisibilities) == 4
    div_signs = div_res.system.propagate_signs()
    assert div_signs.consistent is True
    assert div_signs.ambiguous_vars == ()
    assert all(sign is SignClass.POSITIVE for sign in div_signs.signs.values())

    # Trace 3: Layout reshape strict-offset query (`03_qf_mdo_737b96d238.smt2`).
    lay_path = _QUERIES_DIR / "representative" / "03_qf_mdo_737b96d238.smt2"
    lay_res = lower_to_mdo_ir(_parse_smt2_file(lay_path), z3=z3)
    assert lay_res.status is LoweringStatus.LOWERED and lay_res.system is not None
    assert lay_res.system.used_strict_offset_pm1 is True
    lay_signs = lay_res.system.propagate_signs()
    assert lay_signs.consistent is True
    assert lay_signs.ambiguous_vars == ()


def test_factor_polynomial_real_artifact1_cases() -> None:
    """`factor_polynomial` recovers exact linear factors on real Artifact 1 `.smt2` queries."""
    # Case 1: `01_mixed_poly_single_nl_c0a016f57a.smt2` -> `B*C*(qH - 1)*(qW - 1)`.
    p1_assertions = _parse_smt2_file(_QUERIES_DIR / "representative" / "01_mixed_poly_single_nl_c0a016f57a.smt2")
    not_ge = p1_assertions[-1]
    expanded_expr = not_ge.arg(0).arg(0)
    poly1 = _PolyBuilder(z3, {}).build(expanded_expr)
    fp1 = factor_polynomial(poly1)
    assert fp1.is_completely_factored()
    assert fp1.rules_applied == (FactorRule.MONOMIAL_GCD, FactorRule.BILINEAR_2VAR)
    assert fp1.coeff == 1
    assert len(fp1.monomial_gcd) == 2
    assert len(fp1.linear_factors) == 2
    assert expand_factored(fp1) == poly1

    # Case 2: `09_cyclic_nia_2b1832cc90.smt2` -> `2*a*x*y*(a + b)` and Dominance Lemma bounds.
    p2_assertions = _parse_smt2_file(_QUERIES_DIR / "representative" / "09_cyclic_nia_2b1832cc90.smt2")
    eq_lhs = p2_assertions[5].arg(0)
    poly2 = _PolyBuilder(z3, {}).build(eq_lhs)
    fp2 = factor_polynomial(poly2)
    assert fp2.is_completely_factored()
    assert fp2.rules_applied == (FactorRule.MONOMIAL_GCD,)
    assert fp2.coeff == 2
    assert len(fp2.monomial_gcd) == 3
    assert len(fp2.linear_factors) == 1
    dom = dominance_constraints_for_factor("f_ab", fp2.linear_factors[0], positive_vars={"v:a", "v:b"})
    assert len(dom) == 2
    assert all(cmp.op is RelOp.GT for cmp in dom)

    # Case 3: `22_mixed_poly_single_nl_6aab37de24.smt2` -> `b*(m - n)*(m + n + 1)`.
    p3_assertions = _parse_smt2_file(_QUERIES_DIR / "representative" / "22_mixed_poly_single_nl_6aab37de24.smt2")
    quad_rhs = p3_assertions[-1].arg(1)
    poly3 = _PolyBuilder(z3, {}).build(quad_rhs)
    fp3 = factor_polynomial(poly3)
    assert fp3.is_completely_factored()
    assert fp3.rules_applied == (FactorRule.MONOMIAL_GCD, FactorRule.SYMMETRIC_QUAD_DIFF)
    assert len(fp3.monomial_gcd) == 1
    assert len(fp3.linear_factors) == 2
    assert expand_factored(fp3) == poly3

    # Case 4: Irreducible polynomial `x*y + 1`.
    x, y = _var_atom("x"), _var_atom("y")
    irred: Poly = {(x, y): 1, (): 1}
    fp_irred = factor_polynomial(irred)
    assert not fp_irred.is_completely_factored()
    assert fp_irred.rules_applied == (FactorRule.IRREDUCIBLE,)
    assert expand_factored(fp_irred) == irred

    # Case 5: Leading-term sign normalization makes `a*x - b*x` and `b*x - a*x` share `a - b`.
    a_at, b_at = _var_atom("a"), _var_atom("b")
    p_ab: Poly = {(a_at, x): 1, (b_at, x): -1}
    p_ba: Poly = {(b_at, x): 1, (a_at, x): -1}
    fp_ab = factor_polynomial(p_ab)
    fp_ba = factor_polynomial(p_ba)
    assert fp_ab.coeff == 1 and fp_ba.coeff == -1
    assert fp_ab.monomial_gcd == (x,) and fp_ba.monomial_gcd == (x,)
    assert fp_ab.linear_factors == fp_ba.linear_factors == ({(a_at,): 1, (b_at,): -1},)
    assert expand_factored(fp_ab) == p_ab and expand_factored(fp_ba) == p_ba


@given(
    g=st.integers(min_value=-5, max_value=5).filter(lambda v: v != 0),
    p=st.integers(min_value=1, max_value=5),
    q=st.integers(min_value=-5, max_value=5).filter(lambda v: v != 0),
    r=st.integers(min_value=1, max_value=5),
    s=st.integers(min_value=-5, max_value=5).filter(lambda v: v != 0),
    use_gcd=st.booleans(),
)
@settings(max_examples=80, deadline=None)
def test_factor_polynomial_bilinear_recovery_property(
    g: int,
    p: int,
    q: int,
    r: int,
    s: int,
    use_gcd: bool,
) -> None:
    """Rule F1 + F2 recovers exact factorizations of `g * M * (p*u + q) * (r*v + s)`.

    Args:
        g: Nonzero integer scale factor.
        p: Leading coefficient of `u` factor.
        q: Constant term of `u` factor.
        r: Leading coefficient of `v` factor.
        s: Constant term of `v` factor.
        use_gcd: Whether to multiply by an additional common monomial `w`.
    """
    u, v, w = _var_atom("u"), _var_atom("v"), _var_atom("w")
    base: Poly = {(w,): g} if use_gcd else {(): g}
    f1: Poly = {(u,): p, (): q}
    f2: Poly = {(v,): r, (): s}
    expanded = _mul_polys(base, f1, f2)
    fp = factor_polynomial(expanded)
    assert fp.is_completely_factored()
    assert FactorRule.BILINEAR_2VAR in fp.rules_applied
    assert expand_factored(fp) == expanded


@given(
    g=st.integers(min_value=-5, max_value=5).filter(lambda v: v != 0),
    c2=st.integers(min_value=1, max_value=5),
    c1=st.integers(min_value=-5, max_value=5),
)
@settings(max_examples=60, deadline=None)
def test_factor_polynomial_symmetric_quad_recovery_property(g: int, c2: int, c1: int) -> None:
    """Rule F1 + F3 recovers exact factorizations of `g * b * (u - v) * (c2*u + c2*v + c1)`.

    Args:
        g: Nonzero integer scale factor.
        c2: Positive quadratic coefficient.
        c1: Linear coefficient (including `0` for difference of squares).
    """
    b, u, v = _var_atom("b"), _var_atom("u"), _var_atom("v")
    f1: Poly = {(u,): 1, (v,): -1}
    f2: Poly = {m: c for m, c in (((u,), c2), ((v,), c2), ((), c1)) if c != 0}
    expanded = _mul_polys({(b,): g}, f1, f2)
    fp = factor_polynomial(expanded)
    assert fp.is_completely_factored()
    assert FactorRule.SYMMETRIC_QUAD_DIFF in fp.rules_applied
    assert expand_factored(fp) == expanded


@given(
    c0=st.integers(min_value=0, max_value=4),
    c1=st.integers(min_value=1, max_value=4),
    c2=st.integers(min_value=1, max_value=4),
    pos_x=st.booleans(),
    pos_y=st.booleans(),
    vx=st.integers(min_value=0, max_value=10),
    vy=st.integers(min_value=0, max_value=10),
)
@settings(max_examples=80, deadline=None)
def test_dominance_constraints_soundness_property(
    c0: int,
    c1: int,
    c2: int,
    pos_x: bool,
    pos_y: bool,
    vx: int,
    vy: int,
) -> None:
    """Dominance Lemma constraints are sound for every assignment respecting `positive_vars`.

    Args:
        c0: Non-negative constant offset.
        c1: Positive coefficient of `x`.
        c2: Positive coefficient of `y`.
        pos_x: Whether `x >= 1` is known.
        pos_y: Whether `y >= 1` is known.
        vx: Candidate value for `x`.
        vy: Candidate value for `y`.
    """
    x_val = max(1, vx) if pos_x else vx
    y_val = max(1, vy) if pos_y else vy
    pos_vars = {name for name, flag in (("x", pos_x), ("y", pos_y)) if flag}
    lin_poly: Poly = {m: c for m, c in (((_var_atom("x"),), c1), ((_var_atom("y"),), c2), ((), c0)) if c != 0}
    constraints = dominance_constraints_for_factor("f_L", lin_poly, positive_vars=pos_vars)
    assert len(constraints) >= 2
    env = {"x": x_val, "y": y_val, "f_L": c1 * x_val + c2 * y_val + c0}
    assert all(cmp.eval(env) for cmp in constraints)


def test_rounding_witness_tight_irrational_cone_with_forbidden_moduli() -> None:
    """Lemma 3.2 constructs verified coprime witnesses on tight irrational-log cones."""
    # Cone:
    #   Row 0: 2*lam_0 - 3*lam_1 < log(9/8)   (tight slack: 1/6 * log(9/8))
    #   Row 1: -lam_0 + lam_1 < (1/3)*log(2)
    # Ray r = (3, 2): Row 0 dot = 6 - 6 = 0 <= 0; Row 1 dot = -3 + 2 = -1 <= 0.
    # Interior: lam_0 = (1/2)*log(3), lam_1 = (1/3)*log(3) + (1/6)*log(2)? Let's build from exact slacks:
    # Pick lam_0 = (3/2)*log(2), lam_1 = log(2):
    #   Row 0 dot = 3*log(2) - 3*log(2) = 0 < (1/6)*log(9/8)
    #   Row 1 dot = -(1/2)*log(2) < 0 < (1/3)*log(2)
    alpha = ((2, -3), (-1, 1))
    log_rhs = (
        LogRational.from_fraction(Fraction(9, 8)).scale(Fraction(1, 6)),
        LogRational.from_int(2).scale(Fraction(1, 3)),
    )
    interior = (
        LogRational.from_int(2).scale(Fraction(3, 2)),
        LogRational.from_int(2),
    )
    ray = (3, 2)
    moduli = (6, 30)

    witness = compute_rounding_witness(alpha, log_rhs, interior, ray, moduli)
    assert witness.modulus_weight == 30
    assert witness.k_shift >= 1
    assert len(witness.m_values) == 2
    for m_val, mod_val in zip(witness.m_values, moduli, strict=True):
        assert m_val >= 2
        assert math.gcd(m_val, mod_val) == 1
        assert m_val % mod_val == 1 % mod_val
    for row, rhs in zip(alpha, log_rhs, strict=True):
        assert verify_log_inequality(row, witness.m_values, rhs)


def test_rounding_witness_validation_errors() -> None:
    """`compute_rounding_witness` raises `ValueError` when any Lemma 3.2 precondition fails."""
    lam = (LogRational.from_int(2),)
    with pytest.raises(ValueError):
        compute_rounding_witness((), (), (), (), ())
    with pytest.raises(ValueError):
        compute_rounding_witness(((1,),), (LogRational.from_int(4),), (LogRational.zero(),), (1,), (1,))
    with pytest.raises(ValueError):
        # Violates recession condition `alpha . r <= 0` (`1 * 1 > 0`).
        compute_rounding_witness(((1,),), (LogRational.from_int(4),), lam, (1,), (1,))
    with pytest.raises(ValueError):
        # Violates strict interiority (`-1 * log(2) < -log(2)` is false).
        compute_rounding_witness(((-1,),), (-LogRational.from_int(2),), lam, (1,), (1,))


@given(
    r0=st.integers(min_value=1, max_value=3),
    r1=st.integers(min_value=1, max_value=3),
    lam0_num=st.integers(min_value=2, max_value=8),
    lam1_num=st.integers(min_value=2, max_value=8),
    denom0=st.integers(min_value=1, max_value=3),
    denom1=st.integers(min_value=1, max_value=3),
    slack_n=st.integers(min_value=2, max_value=6),
    m0=st.integers(min_value=1, max_value=15),
    m1=st.integers(min_value=1, max_value=15),
)
@settings(max_examples=60, deadline=None)
def test_rounding_witness_random_cones_property(
    r0: int,
    r1: int,
    lam0_num: int,
    lam1_num: int,
    denom0: int,
    denom1: int,
    slack_n: int,
    m0: int,
    m1: int,
) -> None:
    """Lemma 3.2 constructs a verified coprime witness across random cones and moduli.

    Args:
        r0: First coordinate of positive recession ray.
        r1: Second coordinate of positive recession ray.
        lam0_num: Integer > 1 for `interior[0] = (1/denom0)*log(lam0_num)`.
        lam1_num: Integer > 1 for `interior[1] = (1/denom1)*log(lam1_num)`.
        denom0: Denominator of `interior[0]`.
        denom1: Denominator of `interior[1]`.
        slack_n: Integer numerator giving positive slack `log(slack_n / (slack_n - 1))`.
        m0: Forbidden modulus `M_0`.
        m1: Forbidden modulus `M_1`.
    """
    # Construct two rows guaranteed to satisfy `alpha_k . r <= 0`:
    # Row 0: (r1, -r0) has dot `r1*r0 - r0*r1 == 0`.
    # Row 1: (-r1, r0 - 1) has dot `-r1*r0 + r0*r1 - r1 == -r1 < 0`.
    alpha = ((r1, -r0), (-r1, r0 - 1))
    interior = (
        LogRational.from_int(lam0_num).scale(Fraction(1, denom0)),
        LogRational.from_int(lam1_num).scale(Fraction(1, denom1)),
    )
    slack = LogRational.from_fraction(Fraction(slack_n, slack_n - 1))
    log_rhs = tuple(
        interior[0].scale(row[0]) + interior[1].scale(row[1]) + slack
        for row in alpha
    )
    witness = compute_rounding_witness(alpha, log_rhs, interior, (r0, r1), (m0, m1))
    for val, mod in zip(witness.m_values, (m0, m1), strict=True):
        assert val >= 2
        assert math.gcd(val, mod) == 1
    for row, rhs in zip(alpha, log_rhs, strict=True):
        assert verify_log_inequality(row, witness.m_values, rhs)

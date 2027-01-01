"""Structural decision procedure for `Layout_Bilinear` symbolic-stride SMT queries.

Implements the formal specification in `experimental/tensor_nia/layout-bilinear-spec.md`
for `shaperules._smt.prove_layouts_disjoint` and `prove_in_place_safe` queries:

- Rule L1 (`SMALL_DIM_QF_LIA_PROBE`): Concrete dimension instantiation reducing each fiber
  to decidable `QF_LIA`, with mandatory exact ground verification on the original assertions.
- Rule L2 (`CONSTANT_GCD_OBSTRUCTION`, `SYMBOLIC_FACTOR_DIVISIBILITY`): Constant-multiple
  modular/GCD obstructions and symbolic common-factor polynomial-remainder obstructions.
- Rule L3 (`BOX_INTERVAL_DISJOINT`, `MIXED_RADIX_MONOTONE_IN_PLACE`,
  `MODULAR_AND_MIXED_RADIX_PEEL`): Symbolic box-interval disjointness, mixed-radix
  injection and lexicographic monotonicity for `in_place`, and iterated constant-modular /
  symbolic Euclidean mixed-radix quotient-remainder peeling.
"""
from __future__ import annotations

import itertools
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from experimental.tensor_nia.smt_classifier import (
    _FLIP_OP,
    _NEGATE_OP,
    Atom,
    FloorAtom,
    ModAtom,
    Monomial,
    OpaqueAtom,
    Poly,
    RelOp,
    VarAtom,
    VarKind,
    _atom_sort_key,
    _extract_product_splits,
    _is_linear_poly,
    _is_pure_var_poly,
    _poly_add,
    _poly_const,
    _poly_degree,
    _poly_mul,
    _poly_neg,
    _poly_thaw,
    _poly_vars,
    _PolyBuilder,
    classify_var_kind,
)

_LIA_RLIMIT = 50_000
_FIBER_LIA_RLIMIT = 500_000
_DIM_FALLBACK_RLIMIT = 100_000
_MAX_PROBES = 36
_MAX_PEEL_DEPTH = 24
_MAX_CARRY_BOUND = 4
_MAX_CARRY_BRANCHES = 3
_MAX_BRANCH_DEPTH = 2
_MAX_UNIVARIATE_ROOT = 16


class LayoutVerdict(StrEnum):
    """Tri-state decision outcome returned by `solve_layout_bilinear`.

    Attributes:
        SAT: Verified satisfiable query with an exact concrete witness.
        UNSAT: Provably unsatisfiable query certified by a sound algebraic rule.
        UNKNOWN: Query fell outside the implemented sound decision rules.
    """

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"


class LayoutRule(StrEnum):
    """Sound structural rule that certified a `LayoutBilinearResult`.

    Attributes:
        DIRECT_QF_LIA: Query was already pure `QF_LIA` after split inlining.
        LINEAR_CONTRADICTION: Top-level linear subset (such as an empty box) was `UNSAT` in `QF_LIA`.
        SMALL_DIM_QF_LIA_PROBE: Rule L1 found and verified a concrete dimension fiber `SAT` model.
        CONSTANT_GCD_OBSTRUCTION: Rule L2a proved stride GCD cannot divide offset difference.
        SYMBOLIC_FACTOR_DIVISIBILITY: Rule L2b proved a symbolic stride factor strictly bounds offset remainder.
        MODULAR_AND_MIXED_RADIX_PEEL: Rule L3a derived contradiction or a verified SAT leaf via peeling.
        BOX_INTERVAL_DISJOINT: Rule L3b proved symbolic address box envelopes do not intersect.
        MIXED_RADIX_MONOTONE_IN_PLACE: Rule L3c proved `in_place` safety by monotonicity or mixed-radix injection.
        INCONCLUSIVE: No sound rule decided the query.
    """

    DIRECT_QF_LIA = "direct_qf_lia"
    LINEAR_CONTRADICTION = "linear_contradiction"
    SMALL_DIM_QF_LIA_PROBE = "small_dim_qf_lia_probe"
    CONSTANT_GCD_OBSTRUCTION = "constant_gcd_obstruction"
    SYMBOLIC_FACTOR_DIVISIBILITY = "symbolic_factor_divisibility"
    MODULAR_AND_MIXED_RADIX_PEEL = "modular_and_mixed_radix_peel"
    BOX_INTERVAL_DISJOINT = "box_interval_disjoint"
    MIXED_RADIX_MONOTONE_IN_PLACE = "mixed_radix_monotone_in_place"
    INCONCLUSIVE = "inconclusive"


class QueryKind(StrEnum):
    """Structural layout query family inferred from parsed Z3 assertions.

    Attributes:
        OVERLAP: `prove_layouts_disjoint`-style address equality without lexicographic order.
        IN_PLACE_RAW: `prove_in_place_safe` RAW check (address equality plus `i <lex j`).
        IN_PLACE_WAW: `prove_in_place_safe` WAW double-write check (equality, disequality, and `i <lex j`).
        GENERAL_BILINEAR: General or degenerate `Layout_Bilinear` assertion list.
    """

    OVERLAP = "overlap"
    IN_PLACE_RAW = "in_place_raw"
    IN_PLACE_WAW = "in_place_waw"
    GENERAL_BILINEAR = "general_bilinear"


class SignBound(StrEnum):
    """Provable global sign of a symbolic expression over the feasible dimension domain.

    Attributes:
        NONNEG: Expression is proven `>= 0` across all feasible dimension assignments.
        NONPOS: Expression is proven `<= 0` across all feasible dimension assignments.
        UNKNOWN: Global sign could not be certified.
    """

    NONNEG = "nonneg"
    NONPOS = "nonpos"
    UNKNOWN = "unknown"


class PairCmpKind(StrEnum):
    """Normalized comparison relation between two layout index variables.

    Attributes:
        EQ: Symmetric index equality `a == b`.
        LT: Strict index ordering `a < b`.
    """

    EQ = "eq"
    LT = "lt"


@dataclass(frozen=True)
class IndexBound:
    """Inclusive lower and upper symbolic bounds for one layout index variable.

    Attributes:
        idx: Layout index variable (`VarKind.LAYOUT_IDX`).
        lower: Symbolic lower bound `L(n)` with `idx >= L(n)` (or `None` if unbounded below).
        upper: Symbolic inclusive upper bound `U(n)` with `idx <= U(n)` (or `None`).
        dim_upper: Symbolic strict upper bound `D(n) = U(n) + 1` with `idx < D(n)` (or `None`).
    """

    idx: VarAtom
    lower: Poly | None
    upper: Poly | None
    dim_upper: Poly | None


@dataclass(frozen=True)
class BilinearEquation:
    """Top-level bilinear address constraint `offset(n) + sum_r stride_r(n) * idx_r == 0`.

    Attributes:
        poly: Full signed polynomial `offset(n) + sum_r stride_r(n) * idx_r`.
        offset: Dimension-only offset difference `delta(n)`.
        strides: Mapping from each occurring layout index `VarAtom` to its stride polynomial `s_r(n)`.
    """

    poly: Poly
    offset: Poly
    strides: Mapping[VarAtom, Poly]


@dataclass(frozen=True)
class ParsedLayoutQuery:
    """Structured representation of a `Layout_Bilinear` Z3 assertion list.

    Attributes:
        ctx: Z3 context owning all expressions in `assertions`.
        assertions: Original top-level Z3 assertions passed to the solver.
        split_defs: Extracted `_Env.split` product definitions (`p:k -> rhs`).
        var_exprs: Mapping from every Z3 variable name (including lifted floor quotients) to its `ArithRef`.
        orig_var_names: Frozenset of uninterpreted variable names present in the original `assertions`.
        floor_defs: Ordered `(q_name, dividend_expr, divisor)` definitions for lifted dim `div`/`mod` terms.
        dim_vars: Sorted tuple of non-index dimension/parameter `VarAtom`s (including lifted floor quotients).
        idx_vars: Sorted tuple of layout index `VarAtom`s (`VarKind.LAYOUT_IDX`).
        linear_z3_assertions: Original Z3 assertions that are pure `QF_LIA` (no split vars).
        dim_only_z3_assertions: Original Z3 assertions mentioning no layout index variables.
        nonlinear_count: Count of non-linear top-level assertions after inlining `p:k` splits.
        bilinear_eqs: Parsed top-level pure-polynomial bilinear equalities.
        bilinear_neqs: Parsed top-level pure-polynomial bilinear disequalities.
        index_bounds: Mapping from each layout index `VarAtom` to its `IndexBound`.
        lex_pairs: Ordered `(i_k, j_k)` pairs when a strict lexicographic ordering `i <lex j` is present.
        query_kind: Detected `QueryKind` (`OVERLAP`, `IN_PLACE_RAW`, `IN_PLACE_WAW`, or `GENERAL_BILINEAR`).
        has_opaque: Whether polynomial lowering encountered any `OpaqueAtom` or overflow.
    """

    ctx: Any
    assertions: tuple[Any, ...]
    split_defs: Mapping[str, Any]
    var_exprs: Mapping[str, Any]
    orig_var_names: frozenset[str]
    floor_defs: tuple[tuple[str, Any, int], ...]
    dim_vars: tuple[VarAtom, ...]
    idx_vars: tuple[VarAtom, ...]
    linear_z3_assertions: tuple[Any, ...]
    dim_only_z3_assertions: tuple[Any, ...]
    nonlinear_count: int
    bilinear_eqs: tuple[BilinearEquation, ...]
    bilinear_neqs: tuple[BilinearEquation, ...]
    index_bounds: Mapping[VarAtom, IndexBound]
    lex_pairs: tuple[tuple[VarAtom, VarAtom], ...]
    query_kind: QueryKind
    has_opaque: bool


@dataclass(frozen=True)
class LayoutBilinearResult:
    """Decision outcome produced by `solve_layout_bilinear`.

    Attributes:
        verdict: Certified outcome (`LayoutVerdict.SAT`, `UNSAT`, or `UNKNOWN`).
        rule: Sound structural rule (`LayoutRule`) that produced the verdict.
        query_kind: Detected `QueryKind` of the input query.
        model: Exact verified integer assignment for every variable when `SAT`, else `None`.
        explanation: Concise human-readable summary of the proof or witness.
        elapsed_ms: Wall-clock runtime of `solve_layout_bilinear` in milliseconds.
        probes_tried: Number of concrete dimension fibers evaluated by Rule L1.
        peel_steps: Number of modular or symbolic Euclidean peel steps executed.
    """

    verdict: LayoutVerdict
    rule: LayoutRule
    query_kind: QueryKind
    model: Mapping[str, int] | None = None
    explanation: str = ""
    elapsed_ms: float = 0.0
    probes_tried: int = 0
    peel_steps: int = 0


def _make_lia_solver(z3: Any, ctx: Any, rlimit: int = _LIA_RLIMIT) -> Any:
    """Create a fresh bounded `z3.SimpleSolver` configured for fast deterministic `QF_LIA`.

    Args:
        z3: Loaded `z3` module.
        ctx: Target `z3.Context`.
        rlimit: Z3 resource limit applied to the solver.

    Returns:
        Configured `z3.SimpleSolver` instance.
    """
    solver = z3.SimpleSolver(ctx=ctx)
    solver.set("rlimit", rlimit)
    return solver


def _has_non_int_arith(assertions: Sequence[Any], z3: Any) -> bool:
    """Check whether `assertions` contain any `Real` arithmetic or non-`Int` uninterpreted variables.

    Args:
        assertions: Sequence of Z3 AST expressions to inspect.
        z3: Loaded `z3` module.

    Returns:
        `True` if any `Real` expression or non-`Int` uninterpreted constant appears, else `False`.
    """
    stack = list(assertions)
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        if z3.is_real(node):
            return True
        if (
            z3.is_const(node)
            and node.decl().kind() == z3.Z3_OP_UNINTERPRETED
            and node.sort().kind() != z3.Z3_INT_SORT
        ):
            return True
        stack.extend(node.children())
    return False


def _fresh_int_var(prefix: str, existing_names: set[str], z3: Any, ctx: Any) -> Any:
    """Create a fresh Z3 `Int` variable via `z3.FreshInt` guaranteed disjoint from `existing_names`.

    Args:
        prefix: Prefix string passed to `z3.FreshInt`.
        existing_names: Mutable set of variable names already in use; updated with the new name.
        z3: Loaded `z3` module.
        ctx: Target `z3.Context`.

    Returns:
        Fresh Z3 `ArithRef` integer variable whose name is not in `existing_names`.
    """
    while True:
        var = z3.FreshInt(prefix, ctx=ctx)
        name = var.decl().name()
        if name not in existing_names:
            existing_names.add(name)
            return var


def _lift_dim_floor_mod(
    assertions: Sequence[Any],
    existing_names: set[str],
    idx_names: set[str],
    split_names: set[str],
    z3: Any,
    ctx: Any,
) -> tuple[list[Any], list[tuple[str, Any, int]], list[Any]]:
    """Replace dimension-only constant-divisor `div`/`mod` subtrees with fresh quotient variables.

    For each dimension-only `e / d` or `e % d` with concrete integer `d > 0` (where `e`
    mentions no layout index or split variables), introduces one deduplicated fresh integer
    variable `q` with exact Euclidean defining constraints `d * q <= e <= d * q + d - 1`,
    rewrites `e / d -> q` and `e % d -> e - d * q`, and returns the rewritten assertions,
    topologically ordered `(q_name, e, d)` definitions, and defining bound assertions.

    Args:
        assertions: Sequence of top-level Z3 assertions to rewrite.
        existing_names: Mutable set of symbol names already used; updated with fresh names.
        idx_names: Set of layout index variable names (`VarKind.LAYOUT_IDX`).
        split_names: Set of `_Env.split` product variable names (`p:k`).
        z3: Loaded `z3` module.
        ctx: Target `z3.Context`.

    Returns:
        Three-tuple `(rewritten_assertions, floor_defs, bound_assertions)`.
    """
    forbidden = idx_names | split_names
    memo: dict[int, Any] = {}
    quotients: dict[tuple[int, int], Any] = {}
    floor_defs: list[tuple[str, Any, int]] = []
    bound_assertions: list[Any] = []

    def rewrite(node: Any) -> Any:
        """Recursively rewrite `node` bottom-up, lifting dim-only constant-divisor `div`/`mod`.

        Args:
            node: Z3 AST node to rewrite.

        Returns:
            Rewritten Z3 AST node in `ctx`.
        """
        nid = node.get_id()
        cached = memo.get(nid)
        if cached is not None:
            return cached
        orig_children = node.children()
        if not orig_children:
            memo[nid] = node
            return node
        new_children = [rewrite(ch) for ch in orig_children]
        kind = node.decl().kind()
        if kind in (z3.Z3_OP_IDIV, z3.Z3_OP_MOD) and len(new_children) == 2:
            e_rew, d_rew = new_children
            if z3.is_int_value(d_rew):
                d_val = int(d_rew.as_long())
                if d_val > 0 and not (_expr_var_names(e_rew, z3) & forbidden):
                    key = (e_rew.get_id(), d_val)
                    q_var = quotients.get(key)
                    if q_var is None:
                        q_var = _fresh_int_var("__floor_q", existing_names, z3, ctx)
                        quotients[key] = q_var
                        floor_defs.append((q_var.decl().name(), e_rew, d_val))
                        d_z3 = z3.IntVal(d_val, ctx=ctx)
                        bound_assertions.append(d_z3 * q_var <= e_rew)
                        bound_assertions.append(e_rew <= d_z3 * q_var + z3.IntVal(d_val - 1, ctx=ctx))
                    out = q_var if kind == z3.Z3_OP_IDIV else e_rew - z3.IntVal(d_val, ctx=ctx) * q_var
                    memo[nid] = out
                    return out
        if all(nc is oc for nc, oc in zip(new_children, orig_children, strict=True)):
            memo[nid] = node
            return node
        rebuilt = node.decl()(*new_children)
        memo[nid] = rebuilt
        return rebuilt

    rewritten = [rewrite(a) for a in assertions]
    return rewritten, floor_defs, bound_assertions


def _collect_var_exprs(assertions: Sequence[Any], z3: Any) -> dict[str, Any]:
    """Collect all uninterpreted integer constant expressions occurring in `assertions`.

    Args:
        assertions: Sequence of Z3 AST expressions.
        z3: Loaded `z3` module.

    Returns:
        Dictionary mapping each raw symbol name to its Z3 `ArithRef` constant.
    """
    found: dict[str, Any] = {}
    stack = list(assertions)
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            found[node.decl().name()] = node
        else:
            stack.extend(node.children())
    return found


def _expr_var_names(expr: Any, z3: Any) -> set[str]:
    """Return all uninterpreted symbol names appearing anywhere in a single Z3 expression.

    Args:
        expr: Z3 AST expression to traverse.
        z3: Loaded `z3` module.

    Returns:
        Set of uninterpreted variable names occurring inside `expr`.
    """
    names: set[str] = set()
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            names.add(node.decl().name())
        else:
            stack.extend(node.children())
    return names


def _poly_scale(poly: Poly, factor: int) -> Poly:
    """Multiply every coefficient of `poly` by an integer scalar `factor`.

    Args:
        poly: Input canonical polynomial.
        factor: Integer multiplier.

    Returns:
        Scaled `Poly` (empty when `factor == 0`).
    """
    if factor == 0 or not poly:
        return {}
    if factor == 1:
        return dict(poly)
    return {mono: coeff * factor for mono, coeff in poly.items()}


def _poly_content(poly: Poly) -> int:
    """Return the non-negative integer GCD of all coefficients in `poly`.

    Args:
        poly: Input polynomial.

    Returns:
        Non-negative GCD of coefficients (`0` for the zero polynomial).
    """
    if not poly:
        return 0
    return math.gcd(*(abs(c) for c in poly.values()))


def _poly_div_int(poly: Poly, divisor: int) -> Poly:
    """Divide every coefficient of `poly` exactly by a positive integer `divisor`.

    Args:
        poly: Polynomial whose coefficients are all multiples of `divisor`.
        divisor: Positive integer divisor.

    Returns:
        Quotient `Poly`.

    Raises:
        ValueError: If `divisor <= 0` or any coefficient is not divisible by `divisor`.
    """
    if divisor <= 0:
        raise ValueError(f"Expected positive divisor, got {divisor}")
    out: Poly = {}
    for mono, coeff in poly.items():
        if coeff % divisor != 0:
            raise ValueError(f"Coefficient {coeff} is not divisible by {divisor}")
        out[mono] = coeff // divisor
    return out


def _poly_has_opaque(poly: Poly) -> bool:
    """Check whether any monomial in `poly` contains an `OpaqueAtom`.

    Args:
        poly: Polynomial to inspect recursively.

    Returns:
        `True` if any `OpaqueAtom` occurs anywhere in `poly`.
    """
    for mono in poly:
        for atom in mono:
            if isinstance(atom, OpaqueAtom):
                return True
            if isinstance(atom, (FloorAtom, ModAtom)) and _poly_has_opaque(_poly_thaw(atom.inner)):
                return True
    return False


def _poly_to_z3(poly: Poly, var_exprs: Mapping[str, Any], z3: Any, ctx: Any) -> Any:
    """Convert a canonical `Poly` back into a Z3 integer expression in `ctx`.

    Args:
        poly: Canonical polynomial (free of `OpaqueAtom`s).
        var_exprs: Mapping from symbol names to existing Z3 `Int` variables in `ctx`.
        z3: Loaded `z3` module.
        ctx: Target `z3.Context`.

    Returns:
        Equivalent Z3 `ArithRef` expression.

    Raises:
        ValueError: If `poly` contains an `OpaqueAtom`.
    """
    if not poly:
        return z3.IntVal(0, ctx=ctx)
    terms: list[Any] = []
    for mono, coeff in sorted(poly.items(), key=lambda kv: (len(kv[0]), tuple(_atom_sort_key(a) for a in kv[0]))):
        if not mono:
            terms.append(z3.IntVal(coeff, ctx=ctx))
            continue
        factors: list[Any] = []
        if coeff != 1:
            factors.append(z3.IntVal(coeff, ctx=ctx))
        for atom in mono:
            if isinstance(atom, VarAtom):
                expr = var_exprs.get(atom.name)
                if expr is None:
                    expr = z3.Int(atom.name, ctx=ctx)
                factors.append(expr)
            elif isinstance(atom, FloorAtom):
                inner_z3 = _poly_to_z3(_poly_thaw(atom.inner), var_exprs, z3, ctx)
                factors.append(inner_z3 / z3.IntVal(atom.div, ctx=ctx))
            elif isinstance(atom, ModAtom):
                inner_z3 = _poly_to_z3(_poly_thaw(atom.inner), var_exprs, z3, ctx)
                factors.append(inner_z3 % z3.IntVal(atom.mod, ctx=ctx))
            else:
                raise ValueError(f"Cannot convert opaque atom to Z3: {atom}")
        prod = factors[0]
        for fac in factors[1:]:
            prod = prod * fac
        terms.append(prod)
    if len(terms) == 1:
        return terms[0]
    return z3.Sum(*terms)


def _split_bilinear_poly(poly: Poly) -> BilinearEquation | None:
    """Decompose a pure-variable polynomial linear in layout indices into offset and strides.

    Args:
        poly: Signed polynomial `lhs - rhs` of a top-level comparison.

    Returns:
        `BilinearEquation` if every monomial has degree <= 1 in `VarKind.LAYOUT_IDX` and
        the polynomial contains no floor, mod, or opaque atoms; otherwise `None`.
    """
    if not _is_pure_var_poly(poly):
        return None
    offset: Poly = {}
    strides: dict[VarAtom, Poly] = {}
    for mono, coeff in poly.items():
        idx_atoms = [a for a in mono if isinstance(a, VarAtom) and a.kind == VarKind.LAYOUT_IDX]
        if len(idx_atoms) > 1:
            return None
        if len(idx_atoms) == 1:
            iv = idx_atoms[0]
            rest = tuple(a for a in mono if a != iv)
            s_poly = strides.setdefault(iv, {})
            nc = s_poly.get(rest, 0) + coeff
            if nc == 0:
                s_poly.pop(rest, None)
            else:
                s_poly[rest] = nc
        else:
            offset[mono] = offset.get(mono, 0) + coeff
            if offset[mono] == 0:
                offset.pop(mono, None)
    clean_strides = {iv: sp for iv, sp in strides.items() if sp}
    if not clean_strides:
        return None
    return BilinearEquation(poly=dict(poly), offset=offset, strides=clean_strides)


def _normalize_single_comparison(
    node: Any, neg: bool, builder: _PolyBuilder, z3: Any
) -> tuple[Poly, RelOp] | None:
    """Convert a possibly negated single Z3 integer comparison into `(diff_poly, op)`.

    Args:
        node: Z3 boolean expression (atomic comparison or `Not(comparison)`).
        neg: Surrounding polarity flag.
        builder: Shared `_PolyBuilder` inlining product splits.
        z3: Loaded `z3` module.

    Returns:
        Tuple `(diff, op)` representing `diff op 0`, or `None` if `node` is not an
        integer comparison or overflows polynomial expansion.
    """
    while node.decl().kind() == z3.Z3_OP_NOT:
        neg = not neg
        node = node.arg(0)
    kind = node.decl().kind()
    rel_map: Mapping[int, RelOp] = {
        z3.Z3_OP_EQ: RelOp.EQ,
        z3.Z3_OP_LT: RelOp.LT,
        z3.Z3_OP_LE: RelOp.LE,
        z3.Z3_OP_GT: RelOp.GT,
        z3.Z3_OP_GE: RelOp.GE,
    }
    if kind == z3.Z3_OP_DISTINCT and node.num_args() == 2:
        lhs, rhs = node.children()
        if z3.is_bool(lhs):
            return None
        op = RelOp.EQ if neg else RelOp.NE
    elif kind in rel_map:
        lhs, rhs = node.children()
        if kind == z3.Z3_OP_EQ and z3.is_bool(lhs):
            return None
        op = _NEGATE_OP[rel_map[kind]] if neg else rel_map[kind]
    else:
        return None
    lp = builder.build(lhs)
    rp = builder.build(rhs)
    diff = _poly_add(lp, rp, -1)
    if diff is None:
        builder.poly_overflow = True
        return None
    return diff, op


def _check_assertion_is_linear(expr: Any, builder: _PolyBuilder, z3: Any) -> bool:
    """Test whether every atomic integer comparison inside a Z3 boolean assertion is linear.

    Args:
        expr: Top-level Z3 boolean assertion.
        builder: `_PolyBuilder` inlining product splits.
        z3: Loaded `z3` module.

    Returns:
        `True` if every atomic predicate in `expr` is pure `QF_LIA` (and no unknown
        boolean connectives or polynomial overflows occur).
    """
    stack: list[Any] = [expr]
    rel_kinds = (z3.Z3_OP_EQ, z3.Z3_OP_LT, z3.Z3_OP_LE, z3.Z3_OP_GT, z3.Z3_OP_GE, z3.Z3_OP_DISTINCT)
    while stack:
        node = stack.pop()
        kind = node.decl().kind()
        if kind in (z3.Z3_OP_TRUE, z3.Z3_OP_FALSE):
            continue
        if kind in (z3.Z3_OP_NOT, z3.Z3_OP_AND, z3.Z3_OP_OR, z3.Z3_OP_IMPLIES):
            stack.extend(node.children())
            continue
        if kind == z3.Z3_OP_EQ and node.num_args() == 2 and z3.is_bool(node.arg(0)):
            stack.extend(node.children())
            continue
        if kind in rel_kinds:
            children = node.children()
            for ch in children:
                poly = builder.build(ch)
                if not _is_linear_poly(poly):
                    return False
            continue
        return False
    return True


def _extract_pair_cmp(
    diff: Poly, op: RelOp
) -> tuple[PairCmpKind, VarAtom, VarAtom] | None:
    """Recognize `a == b` or `a < b` between two layout index variables from `diff op 0`.

    Args:
        diff: Signed polynomial difference `lhs - rhs`.
        op: Normalized relational operator.

    Returns:
        Tuple `(rel, left, right)` where `rel` is `PairCmpKind.EQ` (symmetric) or
        `PairCmpKind.LT` (`left < right`), or `None` if `diff op 0` is not a direct
        comparison between two layout indices.
    """
    non_const = [(m, c) for m, c in diff.items() if m]
    const = diff.get((), 0)
    if len(non_const) != 2:
        return None
    (m1, c1), (m2, c2) = non_const
    if len(m1) != 1 or len(m2) != 1:
        return None
    a1, a2 = m1[0], m2[0]
    if not (isinstance(a1, VarAtom) and isinstance(a2, VarAtom)):
        return None
    if a1.kind != VarKind.LAYOUT_IDX or a2.kind != VarKind.LAYOUT_IDX:
        return None
    if abs(c1) != 1 or abs(c2) != 1 or c1 + c2 != 0:
        return None
    # Orient as `pos - neg + const op 0`.
    pos, neg_v = (a1, a2) if c1 == 1 else (a2, a1)
    if op == RelOp.EQ and const == 0:
        return (PairCmpKind.EQ, pos, neg_v)
    if (op == RelOp.LT and const == 0) or (op == RelOp.LE and const == 1):
        return (PairCmpKind.LT, pos, neg_v)
    if (op == RelOp.GT and const == 0) or (op == RelOp.GE and const == -1):
        return (PairCmpKind.LT, neg_v, pos)
    return None


def _extract_lex_order(expr: Any, builder: _PolyBuilder, z3: Any) -> tuple[tuple[VarAtom, VarAtom], ...] | None:
    """Extract ordered `(i_k, j_k)` pairs from a strict lexicographic ordering formula `i <lex j`.

    Recognizes both rank-1 strict comparisons (`i_0 < j_0`) and rank-`d` disjunctions
    `Or_k (And_{m < k} (i_m == j_m) and i_k < j_k)` as emitted by `_smt._lex_lt`.

    Args:
        expr: Top-level Z3 boolean assertion to inspect.
        builder: `_PolyBuilder` inlining product splits.
        z3: Loaded `z3` module.

    Returns:
        Ordered tuple `((i_0, j_0), ..., (i_{d-1}, j_{d-1}))` if `expr` encodes exact
        lexicographic `<`, otherwise `None`.
    """
    # Rank-1 case: single strict index comparison `i_0 < j_0`.
    single = _normalize_single_comparison(expr, False, builder, z3)
    if single is not None:
        parsed_cmp = _extract_pair_cmp(single[0], single[1])
        if parsed_cmp is not None and parsed_cmp[0] == PairCmpKind.LT:
            return ((parsed_cmp[1], parsed_cmp[2]),)
        return None

    if expr.decl().kind() != z3.Z3_OP_OR:
        return None
    disjuncts = expr.children()
    if not disjuncts:
        return None

    parsed_branches: list[tuple[frozenset[frozenset[VarAtom]], tuple[VarAtom, VarAtom]]] = []
    for branch in disjuncts:
        conjuncts: list[Any] = []
        stack = [branch]
        while stack:
            cur = stack.pop()
            if cur.decl().kind() == z3.Z3_OP_AND:
                stack.extend(reversed(cur.children()))
            else:
                conjuncts.append(cur)
        eq_pairs: set[frozenset[VarAtom]] = set()
        lt_pair: tuple[VarAtom, VarAtom] | None = None
        for conj in conjuncts:
            norm = _normalize_single_comparison(conj, False, builder, z3)
            if norm is None:
                return None
            cmp_res = _extract_pair_cmp(norm[0], norm[1])
            if cmp_res is None:
                return None
            if cmp_res[0] == PairCmpKind.EQ:
                eq_pairs.add(frozenset((cmp_res[1], cmp_res[2])))
            else:
                if lt_pair is not None:
                    return None
                lt_pair = (cmp_res[1], cmp_res[2])
        if lt_pair is None:
            return None
        parsed_branches.append((frozenset(eq_pairs), lt_pair))

    # Sort branches by prefix equality count and verify exact lex prefix chain.
    parsed_branches.sort(key=lambda item: len(item[0]))
    ordered_pairs: list[tuple[VarAtom, VarAtom]] = []
    expected_eqs: set[frozenset[VarAtom]] = set()
    used_vars: set[VarAtom] = set()
    for depth, (eq_set, lt_pair) in enumerate(parsed_branches):
        if len(eq_set) != depth or eq_set != expected_eqs:
            return None
        if lt_pair[0] in used_vars or lt_pair[1] in used_vars:
            return None
        ordered_pairs.append(lt_pair)
        used_vars.add(lt_pair[0])
        used_vars.add(lt_pair[1])
        expected_eqs.add(frozenset(lt_pair))
    return tuple(ordered_pairs)


def _update_index_bound(
    diff: Poly,
    op: RelOp,
    lowers: dict[VarAtom, list[Poly]],
    uppers: dict[VarAtom, list[Poly]],
) -> None:
    """Record a direct symbolic lower or upper bound on a layout index from `diff op 0`.

    Args:
        diff: Signed polynomial difference `lhs - rhs`.
        op: Normalized relational operator (`<`, `<=`, `>`, `>=`, or `==`).
        lowers: Mutable mapping accumulating candidate inclusive lower bounds `idx >= L(n)`.
        uppers: Mutable mapping accumulating candidate inclusive upper bounds `idx <= U(n)`.
    """
    if op == RelOp.NE or _poly_has_opaque(diff):
        return
    idx_terms: list[tuple[VarAtom, int]] = []
    rest: Poly = {}
    for mono, coeff in diff.items():
        idx_in_mono = [a for a in mono if isinstance(a, VarAtom) and a.kind == VarKind.LAYOUT_IDX]
        if len(idx_in_mono) == 1 and len(mono) == 1:
            idx_terms.append((idx_in_mono[0], coeff))
        elif idx_in_mono:
            return
        else:
            # Make sure no layout index appears inside a floor/mod atom.
            sub_vars: set[VarAtom] = set()
            _poly_vars({mono: coeff}, sub_vars)
            if any(v.kind == VarKind.LAYOUT_IDX for v in sub_vars):
                return
            rest[mono] = coeff
    if len(idx_terms) != 1:
        return
    iv, coeff = idx_terms[0]
    if abs(coeff) != 1:
        return
    # Normalize to `iv + rest_norm op_norm 0`, i.e., `iv op_norm -rest_norm`.
    if coeff == -1:
        op_norm = _FLIP_OP[op]
        rhs = rest
    else:
        op_norm = op
        rhs = _poly_neg(rest)
    if op_norm in (RelOp.GE, RelOp.EQ):
        lowers.setdefault(iv, []).append(rhs)
    elif op_norm == RelOp.GT:
        shifted = _poly_add(rhs, _poly_const(1), 1)
        if shifted is not None:
            lowers.setdefault(iv, []).append(shifted)
    if op_norm in (RelOp.LE, RelOp.EQ):
        uppers.setdefault(iv, []).append(rhs)
    elif op_norm == RelOp.LT:
        shifted = _poly_add(rhs, _poly_const(-1), 1)
        if shifted is not None:
            uppers.setdefault(iv, []).append(shifted)


def _pick_best_bound(candidates: Sequence[Poly], *, prefer_zero: bool) -> Poly | None:
    """Select the cleanest symbolic bound polynomial from collected candidates.

    Args:
        candidates: Candidate inclusive bound polynomials.
        prefer_zero: When `True` (lower bounds), prefer constant bounds and larger constants.

    Returns:
        Selected representative bound polynomial, or `None` if `candidates` is empty.
    """
    if not candidates:
        return None
    if prefer_zero:
        consts = [p.get((), 0) for p in candidates if set(p.keys()) <= {()}]
        if consts:
            return _poly_const(max(consts))
        return candidates[0]
    # For upper bounds, prefer constant bounds (smallest), else shortest pure-variable dim bound.
    consts = [p.get((), 0) for p in candidates if set(p.keys()) <= {()}]
    if consts:
        return _poly_const(min(consts))
    pure = [p for p in candidates if _is_pure_var_poly(p)]
    pool = pure if pure else list(candidates)
    return min(pool, key=lambda p: (_poly_degree(p), len(p)))


def _parse_layout_query(assertions: Sequence[Any], z3: Any) -> ParsedLayoutQuery:
    """Parse raw Z3 assertions into a `ParsedLayoutQuery` structure.

    Args:
        assertions: Sequence of top-level Z3 boolean expressions.
        z3: Loaded `z3` module.

    Returns:
        Populated `ParsedLayoutQuery` ready for Rules L1, L2, and L3.
    """
    ctx = assertions[0].ctx if assertions else z3.Context()
    orig_var_exprs = _collect_var_exprs(assertions, z3)
    orig_var_names = frozenset(orig_var_exprs.keys())
    split_defs, remaining = _extract_product_splits(assertions, z3)
    split_names = set(split_defs.keys())
    orig_idx_names = {
        name
        for name in orig_var_exprs
        if name not in split_defs and classify_var_kind(name) == VarKind.LAYOUT_IDX
    }
    used_names = set(orig_var_exprs.keys())
    split_keys = list(split_defs.keys())
    split_rhss = [split_defs[name] for name in split_keys]
    rewritten_all, floor_defs, floor_bound_assertions = _lift_dim_floor_mod(
        [*remaining, *split_rhss], used_names, orig_idx_names, split_names, z3, ctx
    )
    rewritten_remaining = rewritten_all[: len(remaining)]
    lifted_split_defs = dict(zip(split_keys, rewritten_all[len(remaining) :], strict=True))
    analysis_assertions = [*rewritten_remaining, *floor_bound_assertions]
    var_exprs = dict(orig_var_exprs)
    var_exprs.update(_collect_var_exprs([*analysis_assertions, *lifted_split_defs.values()], z3))
    builder = _PolyBuilder(z3, lifted_split_defs)

    all_var_atoms: set[VarAtom] = {
        VarAtom(name, classify_var_kind(name))
        for name in var_exprs
        if name not in split_defs
    }
    dim_vars = tuple(sorted((v for v in all_var_atoms if v.kind != VarKind.LAYOUT_IDX), key=_atom_sort_key))
    idx_vars = tuple(sorted((v for v in all_var_atoms if v.kind == VarKind.LAYOUT_IDX), key=_atom_sort_key))
    idx_names = {v.name for v in idx_vars}

    linear_z3: list[Any] = []
    dim_only_z3: list[Any] = []
    bilinear_eqs: list[BilinearEquation] = []
    bilinear_neqs: list[BilinearEquation] = []
    lowers: dict[VarAtom, list[Poly]] = {}
    uppers: dict[VarAtom, list[Poly]] = {}
    lex_pairs: tuple[tuple[VarAtom, VarAtom], ...] = ()
    nonlinear_count = 0

    for a in analysis_assertions:
        names_in_a = _expr_var_names(a, z3)
        if not (names_in_a & idx_names):
            dim_only_z3.append(a)
        is_lin = _check_assertion_is_linear(a, builder, z3)
        if is_lin and not (names_in_a & split_names):
            linear_z3.append(a)
        elif not is_lin:
            nonlinear_count += 1

        if not lex_pairs:
            found_lex = _extract_lex_order(a, builder, z3)
            if found_lex is not None:
                lex_pairs = found_lex

        norm = _normalize_single_comparison(a, False, builder, z3)
        if norm is not None:
            diff, op = norm
            _update_index_bound(diff, op, lowers, uppers)
            if op == RelOp.EQ:
                bil = _split_bilinear_poly(diff)
                if bil is not None:
                    bilinear_eqs.append(bil)
            elif op == RelOp.NE:
                bil = _split_bilinear_poly(diff)
                if bil is not None:
                    bilinear_neqs.append(bil)

    index_bounds: dict[VarAtom, IndexBound] = {}
    for iv in idx_vars:
        lo = _pick_best_bound(lowers.get(iv, ()), prefer_zero=True)
        hi = _pick_best_bound(uppers.get(iv, ()), prefer_zero=False)
        dim_u = _poly_add(hi, _poly_const(1), 1) if hi is not None else None
        index_bounds[iv] = IndexBound(idx=iv, lower=lo, upper=hi, dim_upper=dim_u)

    if lex_pairs and bilinear_eqs and bilinear_neqs:
        qkind = QueryKind.IN_PLACE_WAW
    elif lex_pairs and bilinear_eqs:
        qkind = QueryKind.IN_PLACE_RAW
    elif bilinear_eqs and not lex_pairs:
        qkind = QueryKind.OVERLAP
    else:
        qkind = QueryKind.GENERAL_BILINEAR

    return ParsedLayoutQuery(
        ctx=ctx,
        assertions=tuple(assertions),
        split_defs=split_defs,
        var_exprs=var_exprs,
        orig_var_names=orig_var_names,
        floor_defs=tuple(floor_defs),
        dim_vars=dim_vars,
        idx_vars=idx_vars,
        linear_z3_assertions=tuple(linear_z3),
        dim_only_z3_assertions=tuple(dim_only_z3),
        nonlinear_count=nonlinear_count,
        bilinear_eqs=tuple(bilinear_eqs),
        bilinear_neqs=tuple(bilinear_neqs),
        index_bounds=index_bounds,
        lex_pairs=lex_pairs,
        query_kind=qkind,
        has_opaque=builder.poly_overflow or builder.nonconst_divmod,
    )


def _extract_model_dict(model: Any, var_exprs: Mapping[str, Any]) -> dict[str, int]:
    """Read a complete integer assignment for all declared variables from a Z3 model.

    Args:
        model: Satisfying `z3.ModelRef`.
        var_exprs: Mapping from raw variable names to Z3 `ArithRef`s.

    Returns:
        Dictionary mapping every variable name to its concrete Python `int` value.
    """
    out: dict[str, int] = {}
    for name, expr in sorted(var_exprs.items()):
        val = model.eval(expr, model_completion=True)
        out[name] = int(val.as_long())
    return out


def _verify_full_model(assertions: Sequence[Any], values: Mapping[str, int], z3: Any) -> bool:
    """Verify that concrete integer values satisfy EVERY original Z3 assertion identically.

    Args:
        assertions: Original unparsed Z3 assertions submitted to `solve_layout_bilinear`.
        values: Candidate concrete integer assignment for all variables in `assertions`.
        z3: Loaded `z3` module.

    Returns:
        `True` if and only if substituting `values` into every assertion simplifies to `True`.
    """
    if not assertions:
        return True
    ctx = assertions[0].ctx
    var_exprs = _collect_var_exprs(assertions, z3)
    subs: list[tuple[Any, Any]] = []
    for name, expr in var_exprs.items():
        if name not in values:
            return False
        subs.append((expr, z3.IntVal(values[name], ctx=ctx)))
    conj = assertions[0] if len(assertions) == 1 else z3.And(*assertions)
    evaluated = z3.simplify(z3.substitute(conj, *subs))
    return bool(z3.is_true(evaluated))


def _check_linear_subset(parsed: ParsedLayoutQuery, z3: Any) -> tuple[LayoutVerdict, dict[str, int] | None]:
    """Check satisfiability of the pure `QF_LIA` subset of top-level assertions.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        z3: Loaded `z3` module.

    Returns:
        Pair `(verdict, model_dict)` where `model_dict` is populated when `SAT`.
    """
    if not parsed.linear_z3_assertions:
        return LayoutVerdict.SAT, {}
    solver = _make_lia_solver(z3, parsed.ctx)
    solver.add(*parsed.linear_z3_assertions)
    res = solver.check()
    if res == z3.unsat:
        return LayoutVerdict.UNSAT, None
    if res == z3.sat:
        return LayoutVerdict.SAT, _extract_model_dict(solver.model(), parsed.var_exprs)
    return LayoutVerdict.UNKNOWN, None


def _compute_certified_dim_lower_bounds(
    parsed: ParsedLayoutQuery,
    base_model: Mapping[str, int] | None,
    z3: Any,
) -> dict[VarAtom, int]:
    """Compute Z3-`QF_LIA`-certified integer lower bounds for dimension variables.

    Every returned entry `lb = bounds[v]` is proven by `UNSAT(linear_z3_assertions and v < lb)`.
    Uses model-guided binary search over `[0, hi]` (with no fixed constant cap) so large
    linear bounds such as `n >= 100` are certified tightly unless Z3 returns unknown.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        base_model: Optional satisfying model of `linear_z3_assertions` providing a feasible upper bracket.
        z3: Loaded `z3` module.

    Returns:
        Mapping from each non-negative dimension `VarAtom` to its certified lower bound (tight
        unless Z3 returns unknown).
    """
    if not parsed.linear_z3_assertions or not parsed.dim_vars:
        return {}
    solver = _make_lia_solver(z3, parsed.ctx)
    solver.add(*parsed.linear_z3_assertions)
    fallback_model = base_model
    if fallback_model is None and solver.check() == z3.sat:
        fallback_model = _extract_model_dict(solver.model(), parsed.var_exprs)
    certified: dict[VarAtom, int] = {}
    for dv in parsed.dim_vars:
        expr = parsed.var_exprs.get(dv.name)
        if expr is None:
            continue
        # First certify non-negativity (`dv >= 0`) quickly.
        solver.push()
        solver.add(expr < z3.IntVal(0, ctx=parsed.ctx))
        is_nonneg = solver.check() == z3.unsat
        solver.pop()
        if not is_nonneg:
            continue
        lo = 0
        hi = fallback_model.get(dv.name, 0) if fallback_model is not None else 0
        if hi < 0:
            hi = 0
        if hi > 0:
            # First test whether `dv >= hi` holds directly (1 check when `base_model` minimizes `dv`).
            solver.push()
            solver.add(expr < z3.IntVal(hi, ctx=parsed.ctx))
            chk = solver.check()
            if chk == z3.unsat:
                lo = hi
                solver.pop()
            else:
                if chk == z3.sat:
                    witness = int(solver.model().eval(expr, model_completion=True).as_long())
                    right = max(0, min(hi - 1, witness))
                else:
                    right = hi - 1
                solver.pop()
                left = 0
                for _ in range(64):
                    if left >= right:
                        break
                    mid = (left + right + 1) // 2
                    solver.push()
                    solver.add(expr < z3.IntVal(mid, ctx=parsed.ctx))
                    step_chk = solver.check()
                    if step_chk == z3.unsat:
                        solver.pop()
                        left = mid
                    elif step_chk == z3.sat:
                        step_w = int(solver.model().eval(expr, model_completion=True).as_long())
                        solver.pop()
                        right = min(mid - 1, max(left, step_w))
                    else:
                        solver.pop()
                        right = mid - 1
                lo = left
        certified[dv] = lo
    return certified


def _poly_shift_nonneg(poly: Poly, lower_bounds: Mapping[VarAtom, int]) -> bool:
    """Certify `poly(n) >= 0` for all `n >= lower_bounds` by shifted positive-cone expansion.

    Substitutes `v = y_v + lb_v` (with `y_v >= 0`) into a pure-variable polynomial `poly`
    and verifies that every resulting monomial coefficient is non-negative.

    Args:
        poly: Pure-variable polynomial to certify non-negative.
        lower_bounds: Certified lower bounds `v >= lb_v` on occurring variables.

    Returns:
        `True` if every coefficient of the shifted polynomial is `>= 0`, `False` otherwise.
    """
    if not poly:
        return True
    if not _is_pure_var_poly(poly):
        return False
    vars_in_poly: set[VarAtom] = set()
    _poly_vars(poly, vars_in_poly)
    if any(v not in lower_bounds for v in vars_in_poly):
        return False
    # Fast path: all coefficients already >= 0 and all lower bounds >= 0.
    if all(c >= 0 for c in poly.values()) and all(lower_bounds[v] >= 0 for v in vars_in_poly):
        return True
    # Necessary condition: `shifted(0, ..., 0) == poly(lower_bounds) >= 0`.
    at_lb = 0
    for mono, coeff in poly.items():
        val = coeff
        for atom in mono:
            assert isinstance(atom, VarAtom)
            val *= lower_bounds[atom]
        at_lb += val
    if at_lb < 0:
        return False
    shifted: Poly = {}
    for mono, coeff in poly.items():
        term: Poly = _poly_const(coeff)
        for atom in mono:
            assert isinstance(atom, VarAtom)
            lb = lower_bounds[atom]
            factor: Poly = {(atom,): 1}
            if lb != 0:
                factor[()] = lb
            nxt = _poly_mul(term, factor)
            if nxt is None:
                return False
            term = nxt
        nxt_sum = _poly_add(shifted, term, 1)
        if nxt_sum is None:
            return False
        shifted = nxt_sum
    return all(c >= 0 for c in shifted.values())


def _prove_poly_ge_zero(
    poly: Poly,
    lower_bounds: Mapping[VarAtom, int],
    linear_z3: Sequence[Any],
    var_exprs: Mapping[str, Any],
    z3: Any,
    ctx: Any,
) -> bool:
    """Soundly prove `poly >= 0` across all assignments satisfying `linear_z3` and `lower_bounds`.

    Args:
        poly: Polynomial expression to certify non-negative.
        lower_bounds: Certified constant lower bounds on dimension variables.
        linear_z3: Entailed `QF_LIA` Z3 assertions.
        var_exprs: Mapping from variable names to Z3 `ArithRef`s in `ctx`.
        z3: Loaded `z3` module.
        ctx: Target `z3.Context`.

    Returns:
        `True` if `poly >= 0` is mathematically proven, `False` otherwise.
    """
    if _poly_shift_nonneg(poly, lower_bounds):
        return True
    if _is_linear_poly(poly) and not _poly_has_opaque(poly):
        solver = _make_lia_solver(z3, ctx)
        solver.add(*linear_z3)
        solver.add(_poly_to_z3(poly, var_exprs, z3, ctx) < z3.IntVal(0, ctx=ctx))
        return bool(solver.check() == z3.unsat)
    return False


def _prove_poly_sign(
    poly: Poly,
    lower_bounds: Mapping[VarAtom, int],
    linear_z3: Sequence[Any],
    var_exprs: Mapping[str, Any],
    z3: Any,
    ctx: Any,
) -> SignBound:
    """Determine whether `poly` is provably `>= 0` or `<= 0` across the feasible domain.

    Args:
        poly: Polynomial to classify by global sign.
        lower_bounds: Certified constant lower bounds on dimension variables.
        linear_z3: Entailed `QF_LIA` Z3 assertions.
        var_exprs: Mapping from variable names to Z3 `ArithRef`s in `ctx`.
        z3: Loaded `z3` module.
        ctx: Target `z3.Context`.

    Returns:
        `SignBound.NONNEG`, `SignBound.NONPOS`, or `SignBound.UNKNOWN`.
    """
    if _prove_poly_ge_zero(poly, lower_bounds, linear_z3, var_exprs, z3, ctx):
        return SignBound.NONNEG
    if _prove_poly_ge_zero(_poly_neg(poly), lower_bounds, linear_z3, var_exprs, z3, ctx):
        return SignBound.NONPOS
    return SignBound.UNKNOWN


def _extract_monic_linear_pivot(base: Poly) -> tuple[VarAtom, Poly, int] | None:
    """Check whether `base` is linear and monic (`±1` coefficient) in some variable `pivot`.

    Returns `(pivot, rest, sign)` such that `base == sign * (pivot + rest)` where
    `sign in {+1, -1}` and `pivot` does not occur in `rest`.

    Args:
        base: Candidate symbolic base polynomial.

    Returns:
        Tuple `(pivot, rest, sign)`, or `None` if `base` is not a monic linear polynomial.
    """
    if not _is_pure_var_poly(base) or _poly_degree(base) != 1:
        return None
    for mono, coeff in sorted(base.items(), key=lambda kv: tuple(_atom_sort_key(a) for a in kv[0])):
        if len(mono) == 1 and abs(coeff) == 1:
            pivot = mono[0]
            assert isinstance(pivot, VarAtom)
            sign = coeff
            rest: Poly = {}
            for m2, c2 in base.items():
                if m2 == mono:
                    continue
                rest[m2] = c2 * sign
            return pivot, rest, sign
    return None


def _poly_divmod_monic_linear(poly: Poly, base: Poly) -> tuple[Poly, Poly] | None:
    """Compute exact integer polynomial division `poly == base * Q + R` for monic linear `base`.

    Uses the exact telescoping identity `v^d - (-L)^d = (v + L) * sum_{j=0}^{d-1} v^{d-1-j} (-L)^j`
    so the remainder `R` does not mention the pivot variable `v` and uses zero rationals.

    Args:
        poly: Pure-variable dividend polynomial in `Z[vars]`.
        base: Monic linear divisor polynomial `sign * (v + L)`.

    Returns:
        Exact pair `(Q, R)` satisfying `base * Q + R == poly`, or `None` if `base` is not
        monic linear or polynomial expansion exceeds term limits.
    """
    if not _is_pure_var_poly(poly):
        return None
    pivot_info = _extract_monic_linear_pivot(base)
    if pivot_info is None:
        return None
    pivot, rest, sign = pivot_info
    neg_rest = _poly_neg(rest)

    q_acc: Poly = {}
    r_acc: Poly = {}
    for mono, coeff in poly.items():
        deg = mono.count(pivot)
        if deg == 0:
            nxt_r = _poly_add(r_acc, {mono: coeff}, 1)
            if nxt_r is None:
                return None
            r_acc = nxt_r
            continue
        other_atoms = tuple(a for a in mono if a != pivot)
        base_term: Poly = {other_atoms: coeff}
        # Accumulate `sum_{j=0}^{deg-1} pivot^{deg-1-j} * (-rest)^j`.
        neg_rest_pow: Poly = _poly_const(1)
        for j in range(deg):
            p_pow_mono = (pivot,) * (deg - 1 - j)
            p_pow_poly: Poly = {p_pow_mono: 1}
            part1 = _poly_mul(base_term, p_pow_poly)
            if part1 is None:
                return None
            part2 = _poly_mul(part1, neg_rest_pow)
            if part2 is None:
                return None
            nxt_q = _poly_add(q_acc, part2, sign)
            if nxt_q is None:
                return None
            q_acc = nxt_q
            nxt_pow = _poly_mul(neg_rest_pow, neg_rest)
            if nxt_pow is None:
                return None
            neg_rest_pow = nxt_pow
        rem_part = _poly_mul(base_term, neg_rest_pow)
        if rem_part is None:
            return None
        nxt_r = _poly_add(r_acc, rem_part, 1)
        if nxt_r is None:
            return None
        r_acc = nxt_r

    # Self-verify exact identity `base * Q + R == poly`.
    prod = _poly_mul(base, q_acc)
    if prod is None:
        return None
    check = _poly_add(prod, r_acc, 1)
    if check != poly:
        return None
    return q_acc, r_acc


def _poly_divmod_monomial(poly: Poly, divisor_mono: Monomial) -> tuple[Poly, Poly]:
    """Divide `poly` by a single non-empty monomial `divisor_mono` in `Z[vars]`.

    Args:
        poly: Pure-variable dividend polynomial.
        divisor_mono: Non-empty tuple of atoms forming the monomial divisor.

    Returns:
        Exact pair `(Q, R)` such that `(divisor_mono) * Q + R == poly`.
    """
    needed: dict[Atom, int] = {}
    for a in divisor_mono:
        needed[a] = needed.get(a, 0) + 1
    q_poly: Poly = {}
    r_poly: Poly = {}
    for mono, coeff in poly.items():
        if all(mono.count(a) >= cnt for a, cnt in needed.items()):
            rem = list(mono)
            for a, cnt in needed.items():
                for _ in range(cnt):
                    rem.remove(a)
            q_mono = tuple(sorted(rem, key=_atom_sort_key))
            q_poly[q_mono] = q_poly.get(q_mono, 0) + coeff
            if q_poly[q_mono] == 0:
                q_poly.pop(q_mono, None)
        else:
            r_poly[mono] = r_poly.get(mono, 0) + coeff
            if r_poly[mono] == 0:
                r_poly.pop(mono, None)
    return q_poly, r_poly


def _poly_divmod_linear(poly: Poly, base: Poly) -> tuple[Poly, Poly] | None:
    """Compute exact integer polynomial division `poly == base * Q + R` for any linear `base`.

    Delegates to `_poly_divmod_monic_linear` when `base` has a unit-coefficient pivot, and
    performs exact integer polynomial long division in the pivot variable for non-monic
    linear divisors such as `3 * m` or `3 * m + 1` whenever every leading coefficient is
    divisible by the pivot coefficient.

    Args:
        poly: Pure-variable dividend polynomial in `Z[vars]`.
        base: Degree-1 pure-variable divisor polynomial `a * v + L`.

    Returns:
        Exact pair `(Q, R)` satisfying `base * Q + R == poly`, or `None` if exact integer
        division is not possible or expansion exceeds term limits.
    """
    if not _is_pure_var_poly(poly) or not _is_pure_var_poly(base) or _poly_degree(base) != 1:
        return None
    monic_res = _poly_divmod_monic_linear(poly, base)
    if monic_res is not None:
        return monic_res
    # Non-monic linear base `lead * pivot + rest`: try pivot with smallest `abs(lead)`.
    lin_terms: list[tuple[int, VarAtom, int]] = []
    for mono, coeff in base.items():
        if len(mono) == 1 and isinstance(mono[0], VarAtom) and coeff != 0:
            lin_terms.append((abs(coeff), mono[0], coeff))
    lin_terms.sort(key=lambda item: (item[0], _atom_sort_key(item[1])))
    for abs_lead, pivot, lead in lin_terms:
        q_acc: Poly = {}
        rem: Poly = dict(poly)
        sign = 1 if lead > 0 else -1
        failed = False
        while True:
            max_deg = max((m.count(pivot) for m in rem), default=0)
            if max_deg == 0:
                break
            lc_poly: Poly = {}
            for mono, coeff in rem.items():
                if mono.count(pivot) == max_deg:
                    if coeff % abs_lead != 0:
                        failed = True
                        break
                    other = tuple(a for a in mono if a != pivot)
                    lc_poly[other] = lc_poly.get(other, 0) + (coeff // abs_lead) * sign
            if failed or not lc_poly:
                failed = True
                break
            p_pow: Poly = {(pivot,) * (max_deg - 1): 1} if max_deg > 1 else _poly_const(1)
            q_step = _poly_mul(lc_poly, p_pow)
            if q_step is None:
                failed = True
                break
            nxt_q = _poly_add(q_acc, q_step, 1)
            sub_prod = _poly_mul(q_step, base)
            if nxt_q is None or sub_prod is None:
                failed = True
                break
            nxt_rem = _poly_add(rem, sub_prod, -1)
            if nxt_rem is None:
                failed = True
                break
            q_acc = nxt_q
            rem = nxt_rem
        if failed:
            continue
        prod = _poly_mul(base, q_acc)
        if prod is not None and _poly_add(prod, rem, 1) == poly:
            return q_acc, rem
    return None


def _poly_divmod(poly: Poly, base: Poly) -> tuple[Poly, Poly] | None:
    """Compute exact integer polynomial division `poly == base * Q + R` for supported bases.

    Supports single unit-coefficient monomials (such as `m` or `k * n`) and linear
    polynomials (monic such as `m + 1`, `n + 2`, or non-monic such as `3 * m` when exact).

    Args:
        poly: Pure-variable dividend polynomial.
        base: Candidate symbolic base polynomial.

    Returns:
        Exact `(Q, R)` pair satisfying `base * Q + R == poly`, or `None` if unsupported.
    """
    if not base or not _is_pure_var_poly(poly) or not _is_pure_var_poly(base):
        return None
    if len(base) == 1:
        ((mono, coeff),) = base.items()
        if mono and abs(coeff) == 1:
            q_raw, r_raw = _poly_divmod_monomial(poly, mono)
            q_out = _poly_scale(q_raw, coeff)
            return q_out, r_raw
    return _poly_divmod_linear(poly, base)


def _univariate_linear_factors(poly: Poly) -> list[Poly]:
    """Extract small monic linear factors `v - r` (`|r| <= _MAX_UNIVARIATE_ROOT`) of a univariate polynomial.

    Args:
        poly: Pure-variable polynomial to inspect.

    Returns:
        List of monic linear factor polynomials `v - r` that divide `poly` exactly in `Z[v]`.
    """
    if not _is_pure_var_poly(poly) or _poly_degree(poly) < 2:
        return []
    vars_set: set[VarAtom] = set()
    _poly_vars(poly, vars_set)
    if len(vars_set) != 1:
        return []
    (v,) = vars_set
    found: list[Poly] = []
    for root in range(-_MAX_UNIVARIATE_ROOT, _MAX_UNIVARIATE_ROOT + 1):
        val = 0
        for mono, coeff in poly.items():
            val += coeff * (root ** len(mono))
        if val == 0:
            fac: Poly = {(v,): 1}
            if root != 0:
                fac[()] = -root
            divmod_res = _poly_divmod_monic_linear(poly, fac)
            if divmod_res is not None and not divmod_res[1]:
                found.append(fac)
    return found


def _collect_candidate_bases(
    eq_poly: Poly,
    parsed: ParsedLayoutQuery,
) -> list[Poly]:
    """Collect candidate symbolic base polynomials `B(n)` for divisibility and mixed-radix peeling.

    Args:
        eq_poly: Current bilinear equation polynomial `E(n, idx)`.
        parsed: Parsed layout query providing dimension bounds and variables.

    Returns:
        Deduplicated list of candidate symbolic base polynomials `B(n)` (pure in dim vars).
    """
    seen: set[tuple[tuple[Monomial, int], ...]] = set()
    candidates: list[Poly] = []

    def add_cand(p: Poly, *, keep_scaled: bool = False) -> None:
        """Add a normalized non-constant pure-dim polynomial `p` to `candidates`.

        Args:
            p: Candidate polynomial to normalize and record.
            keep_scaled: When `True` and `p` is linear with integer content `> 1` (such as
                `3 * m`), also record the scaled polynomial before dividing out content.
        """
        if not p or not _is_pure_var_poly(p) or _poly_degree(p) == 0:
            return
        vs: set[VarAtom] = set()
        _poly_vars(p, vs)
        if any(v.kind == VarKind.LAYOUT_IDX for v in vs):
            return
        raw_variants = [p]
        content = _poly_content(p)
        if content > 1:
            prim = _poly_div_int(p, content)
            raw_variants = [p, prim] if (keep_scaled and _poly_degree(p) == 1) else [prim]
        for variant in raw_variants:
            items = sorted(variant.items(), key=lambda kv: (-len(kv[0]), tuple(_atom_sort_key(a) for a in kv[0])))
            norm_p = _poly_neg(variant) if items[0][1] < 0 else variant
            key = tuple(sorted(norm_p.items(), key=lambda kv: (tuple(_atom_sort_key(a) for a in kv[0]), kv[1])))
            if key not in seen:
                seen.add(key)
                candidates.append(norm_p)

    # 1. Exact index upper-bound dimensions `D_r(n)` (e.g. `m`, `m + 1`, `3 * m`, `x0 - 1`, `k * n`).
    for bound in parsed.index_bounds.values():
        if bound.dim_upper is not None:
            add_cand(bound.dim_upper, keep_scaled=True)

    # 2. Stride polynomials and their univariate linear factors / variable factors.
    bil = _split_bilinear_poly(eq_poly)
    if bil is not None:
        for stride in bil.strides.values():
            add_cand(stride, keep_scaled=True)
            for fac in _univariate_linear_factors(stride):
                add_cand(fac)
            if len(stride) == 1:
                ((mono, _),) = stride.items()
                for atom in mono:
                    if isinstance(atom, VarAtom):
                        add_cand({(atom,): 1})

    # 3. Every individual dim variable occurring in `eq_poly`.
    eq_vars: set[VarAtom] = set()
    _poly_vars(eq_poly, eq_vars)
    for v in sorted(eq_vars, key=_atom_sort_key):
        if v.kind != VarKind.LAYOUT_IDX:
            add_cand({(v,): 1})

    # Prefer linear bases (for QF_LIA quotient-range checking) before monomial products.
    candidates.sort(key=lambda p: (_poly_degree(p), len(p)))
    return candidates


def _try_rule_l2_constant_gcd(
    parsed: ParsedLayoutQuery,
    z3: Any,
) -> LayoutBilinearResult | None:
    """Rule L2a: Detect constant GCD modular obstruction across all strides of a bilinear equality.

    If `g = gcd(all stride coefficients) > 1` and `offset(n) == 0 (mod g)` is unsatisfiable,
    the bilinear equality has no integer solution.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        z3: Loaded `z3` module.

    Returns:
        `LayoutBilinearResult(UNSAT)` if proven infeasible, otherwise `None`.
    """
    for bil in parsed.bilinear_eqs:
        stride_g = 0
        for stride in bil.strides.values():
            stride_g = math.gcd(stride_g, _poly_content(stride))
        if stride_g <= 1:
            continue
        # Fast constant check: every non-constant term of `offset` is divisible by `stride_g`.
        non_const_div = all(c % stride_g == 0 for m, c in bil.offset.items() if m)
        const_rem = bil.offset.get((), 0) % stride_g
        if non_const_div and const_rem != 0:
            return LayoutBilinearResult(
                verdict=LayoutVerdict.UNSAT,
                rule=LayoutRule.CONSTANT_GCD_OBSTRUCTION,
                query_kind=parsed.query_kind,
                explanation=(
                    f"All stride coefficients are divisible by {stride_g}, "
                    f"while offset == {const_rem} (mod {stride_g})."
                ),
            )
        # General linear offset check modulo `stride_g` via `QF_LIA`.
        if _is_linear_poly(bil.offset):
            solver = _make_lia_solver(z3, parsed.ctx)
            solver.add(*parsed.linear_z3_assertions)
            off_z3 = _poly_to_z3(bil.offset, parsed.var_exprs, z3, parsed.ctx)
            solver.add(off_z3 % z3.IntVal(stride_g, ctx=parsed.ctx) == z3.IntVal(0, ctx=parsed.ctx))
            if solver.check() == z3.unsat:
                return LayoutBilinearResult(
                    verdict=LayoutVerdict.UNSAT,
                    rule=LayoutRule.CONSTANT_GCD_OBSTRUCTION,
                    query_kind=parsed.query_kind,
                    explanation=(
                        f"All stride coefficients are divisible by {stride_g}, "
                        f"and linear offset cannot be 0 (mod {stride_g})."
                    ),
                )
    return None


def _try_rule_l2_symbolic_factor(
    parsed: ParsedLayoutQuery,
    dim_lbs: Mapping[VarAtom, int],
    z3: Any,
) -> LayoutBilinearResult | None:
    """Rule L2b: Detect symbolic common-factor divisibility obstruction `F(n) | R(n)`.

    If a symbolic factor `F(n) >= 1` divides every stride polynomial `s_r(n)` in `Z[n]`,
    and the polynomial remainder `R(n)` of `offset(n) mod F(n)` provably satisfies
    `0 < R(n) < F(n)` or `-F(n) < R(n) < 0`, then `F(n) | R(n)` is impossible.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        dim_lbs: Certified constant lower bounds on dimension variables.
        z3: Loaded `z3` module.

    Returns:
        `LayoutBilinearResult(UNSAT)` if proven infeasible, otherwise `None`.
    """
    for bil in parsed.bilinear_eqs:
        candidates = _collect_candidate_bases(bil.poly, parsed)
        for base in candidates:
            # Check first (cheaply in Python) that `base` divides every stride polynomial identically.
            divides_all = True
            for stride in bil.strides.values():
                dm = _poly_divmod(stride, base)
                if dm is None or dm[1]:
                    divides_all = False
                    break
            if not divides_all:
                continue
            off_dm = _poly_divmod(bil.offset, base)
            if off_dm is None:
                continue
            _, rem = off_dm
            if not rem:
                continue
            # Certify `base >= 1` across the feasible domain.
            base_minus_1 = _poly_add(base, _poly_const(-1), 1)
            if base_minus_1 is None:
                continue
            if not _prove_poly_ge_zero(
                base_minus_1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
            ):
                continue
            # Check `0 < rem < base` or `-base < rem < 0`.
            rem_minus_1 = _poly_add(rem, _poly_const(-1), 1)
            base_minus_rem = _poly_add(base, rem, -1)
            base_minus_rem_1 = _poly_add(base_minus_rem, _poly_const(-1), 1) if base_minus_rem is not None else None
            neg_rem_minus_1 = _poly_add(_poly_neg(rem), _poly_const(-1), 1)
            base_plus_rem = _poly_add(base, rem, 1)
            base_plus_rem_1 = _poly_add(base_plus_rem, _poly_const(-1), 1) if base_plus_rem is not None else None
            pos_strict = (
                rem_minus_1 is not None
                and base_minus_rem_1 is not None
                and _prove_poly_ge_zero(
                    rem_minus_1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
                )
                and _prove_poly_ge_zero(
                    base_minus_rem_1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
                )
            )
            neg_strict = (
                neg_rem_minus_1 is not None
                and base_plus_rem_1 is not None
                and _prove_poly_ge_zero(
                    neg_rem_minus_1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
                )
                and _prove_poly_ge_zero(
                    base_plus_rem_1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
                )
            )
            if pos_strict or neg_strict:
                return LayoutBilinearResult(
                    verdict=LayoutVerdict.UNSAT,
                    rule=LayoutRule.SYMBOLIC_FACTOR_DIVISIBILITY,
                    query_kind=parsed.query_kind,
                    explanation=(
                        "Symbolic common stride factor F(n) >= 1 strictly bounds "
                        "non-zero offset remainder 0 < |R(n)| < F(n)."
                    ),
                )
    return None


def _try_rule_l3_box_disjoint(
    parsed: ParsedLayoutQuery,
    dim_lbs: Mapping[VarAtom, int],
    z3: Any,
) -> LayoutBilinearResult | None:
    """Rule L3b: Prove address equation `E(n, idx) == 0` impossible via symbolic box-interval bounds.

    Computes symbolic global lower and upper envelopes `E_min(n) <= E(n, idx) <= E_max(n)`
    over the index box and certifies `E_min(n) >= 1` or `E_max(n) <= -1`.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        dim_lbs: Certified constant lower bounds on dimension variables.
        z3: Loaded `z3` module.

    Returns:
        `LayoutBilinearResult(UNSAT)` if the address boxes are provably disjoint, else `None`.
    """
    for bil in parsed.bilinear_eqs:
        e_min: Poly | None = dict(bil.offset)
        e_max: Poly | None = dict(bil.offset)
        possible = True
        for iv, stride in bil.strides.items():
            bound = parsed.index_bounds.get(iv)
            if bound is None or bound.lower is None or bound.upper is None:
                possible = False
                break
            if not _is_pure_var_poly(bound.lower) or not _is_pure_var_poly(bound.upper):
                possible = False
                break
            sign = _prove_poly_sign(stride, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx)
            if sign == SignBound.UNKNOWN:
                possible = False
                break
            lo_term = _poly_mul(stride, bound.lower)
            hi_term = _poly_mul(stride, bound.upper)
            if lo_term is None or hi_term is None:
                possible = False
                break
            assert e_min is not None and e_max is not None
            if sign == SignBound.NONNEG:
                e_min = _poly_add(e_min, lo_term, 1)
                e_max = _poly_add(e_max, hi_term, 1)
            else:
                e_min = _poly_add(e_min, hi_term, 1)
                e_max = _poly_add(e_max, lo_term, 1)
            if e_min is None or e_max is None:
                possible = False
                break
        if not possible or e_min is None or e_max is None:
            continue
        min_minus_1 = _poly_add(e_min, _poly_const(-1), 1)
        if min_minus_1 is not None and _prove_poly_ge_zero(
            min_minus_1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
        ):
            return LayoutBilinearResult(
                verdict=LayoutVerdict.UNSAT,
                rule=LayoutRule.BOX_INTERVAL_DISJOINT,
                query_kind=parsed.query_kind,
                explanation="Symbolic box-interval envelope satisfies E_min(n) >= 1 > 0 across all valid indices.",
            )
        neg_max_minus_1 = _poly_add(_poly_neg(e_max), _poly_const(-1), 1)
        if neg_max_minus_1 is not None and _prove_poly_ge_zero(
            neg_max_minus_1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
        ):
            return LayoutBilinearResult(
                verdict=LayoutVerdict.UNSAT,
                rule=LayoutRule.BOX_INTERVAL_DISJOINT,
                query_kind=parsed.query_kind,
                explanation="Symbolic box-interval envelope satisfies E_max(n) <= -1 < 0 across all valid indices.",
            )
    return None


def _try_rule_l3_monotone_in_place(
    parsed: ParsedLayoutQuery,
    dim_lbs: Mapping[VarAtom, int],
    z3: Any,
) -> LayoutBilinearResult | None:
    """Rule L3c: Prove `in_place` safety via lexicographic monotonicity or mixed-radix injection.

    For a query carrying strict lexicographic ordering `i <lex j` over matched axes
    `0 <= i_k, j_k <= U_k(n)` and an address equality `phi_T(i) - phi_R(j) == 0`:

    1. **Lexicographic monotonicity:** If `s_R,m >= s_T,m >= 0` for all `m` and
       `(off_R - off_T) + s_R,k - sum_{m>k} U_m * s_T,m >= 1` for every `k` (or the
       reversed-stride dual `s_R,m <= s_T,m <= 0`), then `i <lex j` implies `phi_T(i) != phi_R(j)`.
    2. **Arbitrary-permutation mixed-radix injection:** If `off_T == off_R` and `s_T,k == s_R,k`
       for every `k`, and some axis ordering `pi` satisfies
       `|s_{pi(k)}| - sum_{m>k} U_{pi(m)} * |s_{pi(m)}| >= 1`, then `phi_T(i) == phi_T(j)`
       forces `i == j`, contradicting `i <lex j`.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        dim_lbs: Certified constant lower bounds on dimension variables.
        z3: Loaded `z3` module.

    Returns:
        `LayoutBilinearResult(UNSAT)` if proven safe, otherwise `None`.
    """
    if not parsed.lex_pairs or not parsed.bilinear_eqs:
        return None
    lex_set = {v for pair in parsed.lex_pairs for v in pair}
    # Collect matched `0 <= i_k, j_k <= U_k(n)` upper bounds.
    axis_uppers: list[Poly] = []
    for ik, jk in parsed.lex_pairs:
        bi = parsed.index_bounds.get(ik)
        bj = parsed.index_bounds.get(jk)
        if (
            bi is None
            or bj is None
            or bi.lower != {}
            or bj.lower != {}
            or bi.upper is None
            or bj.upper is None
            or bi.upper != bj.upper
            or not _is_pure_var_poly(bi.upper)
        ):
            return None
        axis_uppers.append(bi.upper)

    d = len(parsed.lex_pairs)
    for bil in parsed.bilinear_eqs:
        if any(iv not in lex_set for iv in bil.strides):
            continue
        # Orient equation as `E = orient * bil.poly == 0` -> `-E = (off_R - off_T) + sum(s_R*j - s_T*i)`.
        # Checking both `orient in (+1, -1)` covers both positive monotone (`phi_R(j) > phi_T(i)`)
        # and reversed-stride monotone (`phi_T(i) > phi_R(j)`).
        for orient in (1, -1):
            s_t = [
                _poly_scale(bil.strides.get(ik, {}), orient) for ik, _ in parsed.lex_pairs
            ]
            s_r = [
                _poly_scale(bil.strides.get(jk, {}), -orient) for _, jk in parsed.lex_pairs
            ]
            off_r_minus_t = _poly_scale(bil.offset, -orient)

            # Check 1: Lexicographic monotonicity (`s_R[m] >= s_T[m] >= 0` and gap >= 1 for every k).
            pos_diffs = [_poly_add(s_r[m], s_t[m], -1) for m in range(d)]
            if all(
                pos_diffs[m] is not None
                and _prove_poly_ge_zero(s_t[m], dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx)
                and _prove_poly_ge_zero(
                    pos_diffs[m],  # type: ignore[arg-type]
                    dim_lbs,
                    parsed.linear_z3_assertions,
                    parsed.var_exprs,
                    z3,
                    parsed.ctx,
                )
                for m in range(d)
            ):
                all_k_ok = True
                for k in range(d):
                    gap: Poly | None = _poly_add(off_r_minus_t, s_r[k], 1)
                    for m in range(k + 1, d):
                        if gap is None:
                            break
                        span = _poly_mul(axis_uppers[m], s_t[m])
                        if span is None:
                            gap = None
                            break
                        gap = _poly_add(gap, span, -1)
                    gap_m1 = _poly_add(gap, _poly_const(-1), 1) if gap is not None else None
                    if gap_m1 is None or not _prove_poly_ge_zero(
                        gap_m1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
                    ):
                        all_k_ok = False
                        break
                if all_k_ok:
                    return LayoutBilinearResult(
                        verdict=LayoutVerdict.UNSAT,
                        rule=LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE,
                        query_kind=parsed.query_kind,
                        explanation="Lexicographic monotonicity proves strict address ordering for all i <lex j.",
                    )

            # Check 2: Arbitrary-permutation mixed-radix injection when `off_T == off_R` and `s_T == s_R`.
            if orient == 1 and not bil.offset and all(s_t[m] == s_r[m] for m in range(d)):
                abs_strides: list[Poly] = []
                signs_ok = True
                for m in range(d):
                    sgn = _prove_poly_sign(
                        s_t[m], dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
                    )
                    if sgn == SignBound.NONNEG:
                        abs_strides.append(s_t[m])
                    elif sgn == SignBound.NONPOS:
                        abs_strides.append(_poly_neg(s_t[m]))
                    else:
                        signs_ok = False
                        break
                if signs_ok:
                    # Try greedy peeling from outermost (largest stride) to innermost.
                    remaining = list(range(d))
                    order_ok = True
                    while remaining:
                        picked: int | None = None
                        for cand in remaining:
                            gap = dict(abs_strides[cand])
                            for other in remaining:
                                if other == cand or gap is None:
                                    continue
                                span = _poly_mul(axis_uppers[other], abs_strides[other])
                                if span is None:
                                    gap = None
                                    break
                                gap = _poly_add(gap, span, -1)
                            gap_m1 = _poly_add(gap, _poly_const(-1), 1) if gap is not None else None
                            if gap_m1 is not None and _prove_poly_ge_zero(
                                gap_m1, dim_lbs, parsed.linear_z3_assertions, parsed.var_exprs, z3, parsed.ctx
                            ):
                                picked = cand
                                break
                        if picked is None:
                            order_ok = False
                            break
                        remaining.remove(picked)
                    if order_ok:
                        return LayoutBilinearResult(
                            verdict=LayoutVerdict.UNSAT,
                            rule=LayoutRule.MIXED_RADIX_MONOTONE_IN_PLACE,
                            query_kind=parsed.query_kind,
                            explanation=(
                                "Mixed-radix stride dominance proves address map is injective, "
                                "contradicting i <lex j."
                            ),
                        )
    return None


def _generate_dim_probes(
    parsed: ParsedLayoutQuery,
    dim_lbs: Mapping[VarAtom, int],
    base_model: Mapping[str, int] | None,
    z3: Any,
) -> list[dict[str, int]]:
    """Generate small candidate concrete dimension assignments for Rule L1 fiber probing.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        dim_lbs: Certified constant lower bounds on dimension variables.
        base_model: Satisfying model from Step 0's `QF_LIA` check, if available.
        z3: Loaded `z3` module.

    Returns:
        Deduplicated list (up to `_MAX_PROBES`) of concrete `dim_name -> int` assignments.
    """
    probe_dims = [dv for dv in parsed.dim_vars if dv.name in parsed.orig_var_names]
    dim_names = [dv.name for dv in probe_dims]
    if not dim_names:
        return [{}]

    seen: set[tuple[int, ...]] = set()
    probes: list[dict[str, int]] = []

    def add_probe(mapping: Mapping[str, int]) -> None:
        """Append a deduplicated dimension assignment up to `_MAX_PROBES`.

        Args:
            mapping: Complete `dim_name -> int` assignment.
        """
        if len(probes) >= _MAX_PROBES:
            return
        key = tuple(mapping[name] for name in dim_names)
        if key not in seen:
            seen.add(key)
            probes.append(dict(mapping))

    # 1. Start from the `QF_LIA` feasible point if present.
    if base_model is not None and all(name in base_model for name in dim_names):
        add_probe({name: base_model[name] for name in dim_names})

    # 2. Certified lower-bound anchor `lb` plus uniform shifts `lb + delta`.
    anchor = {dv.name: dim_lbs.get(dv, 1) for dv in probe_dims}
    for delta in (0, 1, 2, 3, 4):
        add_probe({name: anchor[name] + delta for name in dim_names})

    # 3. Also anchor at `max(1, lb)` and `max(2, lb)` (handles unconstrained dims needing >= 2).
    for floor_val in (1, 2, 3):
        add_probe({name: max(floor_val, anchor[name]) for name in dim_names})

    # 4. Small Cartesian grid when there are at most 3 dimension variables.
    if len(dim_names) <= 3:
        per_dim_vals = [
            [anchor[name] + d for d in (0, 1, 2, 3)]
            for name in dim_names
        ]
        for combo in itertools.product(*per_dim_vals):
            add_probe(dict(zip(dim_names, combo, strict=True)))
            if len(probes) >= _MAX_PROBES - 6:
                break
    else:
        # Single-axis bumps from `anchor` and `anchor + 1`.
        for base_shift in (0, 1):
            for bump_name in dim_names:
                cand = {name: anchor[name] + base_shift for name in dim_names}
                cand[bump_name] += 1
                add_probe(cand)
                if len(probes) >= _MAX_PROBES - 4:
                    break

    # 5. If `dim_only_z3_assertions` exist and we still have room, ask Z3 for diverse dim points.
    if parsed.dim_only_z3_assertions and len(probes) < _MAX_PROBES:
        solver = _make_lia_solver(z3, parsed.ctx, rlimit=_DIM_FALLBACK_RLIMIT)
        solver.add(*parsed.dim_only_z3_assertions)
        dim_z3_vars = [parsed.var_exprs[n] for n in dim_names if n in parsed.var_exprs]
        if len(dim_z3_vars) == len(dim_names):
            for existing in probes[:8]:
                neq_parts = [
                    v != z3.IntVal(existing[n], ctx=parsed.ctx)
                    for v, n in zip(dim_z3_vars, dim_names, strict=True)
                ]
                solver.add(z3.Or(*neq_parts))
            for _ in range(3):
                if len(probes) >= _MAX_PROBES:
                    break
                if solver.check() != z3.sat:
                    break
                mdl = solver.model()
                pt = {
                    n: int(mdl.eval(v, model_completion=True).as_long())
                    for v, n in zip(dim_z3_vars, dim_names, strict=True)
                }
                add_probe(pt)
                solver.add(
                    z3.Or(*[v != z3.IntVal(pt[n], ctx=parsed.ctx) for v, n in zip(dim_z3_vars, dim_names, strict=True)])
                )

    return probes


def _evaluate_floor_defs(
    parsed: ParsedLayoutQuery,
    dim_assign: Mapping[str, int],
    z3: Any,
) -> dict[str, int]:
    """Evaluate lifted dimension-only floor quotient variables `q = floor(e / d)` concretely.

    Args:
        parsed: Parsed `Layout_Bilinear` query containing `floor_defs`.
        dim_assign: Concrete assignment for original dimension variables.
        z3: Loaded `z3` module.

    Returns:
        Dictionary mapping each resolved lifted quotient variable name to its Euclidean floor.
    """
    if not parsed.floor_defs:
        return {}
    ctx = parsed.ctx
    resolved: dict[str, int] = dict(dim_assign)
    floor_vals: dict[str, int] = {}
    for q_name, e_expr, d_val in parsed.floor_defs:
        subs = [
            (parsed.var_exprs[k], z3.IntVal(v, ctx=ctx))
            for k, v in resolved.items()
            if k in parsed.var_exprs
        ]
        ev = z3.simplify(z3.substitute(e_expr, *subs)) if subs else z3.simplify(e_expr)
        if z3.is_int_value(ev):
            q_val = int(ev.as_long()) // d_val
            floor_vals[q_name] = q_val
            resolved[q_name] = q_val
    return floor_vals


def _evaluate_split_defs(
    parsed: ParsedLayoutQuery,
    dim_assign: Mapping[str, int],
    z3: Any,
) -> dict[str, int]:
    """Evaluate all `_Env.split` product variables `p:k` whose defining RHS depends only on dims.

    Iterates to a fixed point so nested product splits (`p:2` referencing `p:0` and `p:1`)
    collapse cleanly to concrete integers before fiber substitution, ensuring every
    concrete-dimension fiber becomes pure `QF_LIA`.

    Args:
        parsed: Parsed `Layout_Bilinear` query containing `split_defs`.
        dim_assign: Concrete assignment for all dimension variables.
        z3: Loaded `z3` module.

    Returns:
        Dictionary mapping each resolved `"p:k"` name to its exact integer value.
    """
    if not parsed.split_defs:
        return {}
    ctx = parsed.ctx
    resolved: dict[str, int] = dict(dim_assign)
    split_vals: dict[str, int] = {}
    for _ in range(len(parsed.split_defs) + 1):
        progressed = False
        subs = [
            (parsed.var_exprs[k], z3.IntVal(v, ctx=ctx))
            for k, v in resolved.items()
            if k in parsed.var_exprs
        ]
        for sp_name, sp_rhs in parsed.split_defs.items():
            if sp_name in split_vals:
                continue
            ev = z3.simplify(z3.substitute(sp_rhs, *subs)) if subs else z3.simplify(sp_rhs)
            if z3.is_int_value(ev):
                val = int(ev.as_long())
                split_vals[sp_name] = val
                resolved[sp_name] = val
                progressed = True
        if not progressed:
            break
    return split_vals


def _probe_dim_list(
    parsed: ParsedLayoutQuery,
    probes: Sequence[Mapping[str, int]],
    z3: Any,
) -> tuple[LayoutBilinearResult | None, int]:
    """Evaluate concrete dimension fibers in `probes` via pure `QF_LIA` and exact verification.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        probes: Candidate concrete `dim_name -> int` assignments to test.
        z3: Loaded `z3` module.

    Returns:
        Pair `(result_or_none, probes_tried)`.
    """
    ctx = parsed.ctx
    tried = 0
    for dim_assign in probes:
        tried += 1
        floor_vals = _evaluate_floor_defs(parsed, dim_assign, z3)
        split_vals = _evaluate_split_defs(parsed, dim_assign, z3)
        known_vals = {**dim_assign, **split_vals}
        dim_check_vals = {**known_vals, **floor_vals}
        dim_check_subs = [
            (parsed.var_exprs[name], z3.IntVal(val, ctx=ctx))
            for name, val in dim_check_vals.items()
            if name in parsed.var_exprs
        ]
        # Quick pre-filter on dim-only assertions to skip infeasible dim points cheaply.
        dim_ok = True
        for da in parsed.dim_only_z3_assertions:
            ev = z3.simplify(z3.substitute(da, *dim_check_subs)) if dim_check_subs else z3.simplify(da)
            if z3.is_false(ev):
                dim_ok = False
                break
        if not dim_ok:
            continue

        # Substitute dims and resolved `p:k` splits into every original assertion -> pure `QF_LIA`!
        subs = [
            (parsed.var_exprs[name], z3.IntVal(val, ctx=ctx))
            for name, val in known_vals.items()
            if name in parsed.var_exprs
        ]
        fiber_assertions: list[Any] = []
        trivially_false = False
        for a in parsed.assertions:
            sub_a = z3.simplify(z3.substitute(a, *subs)) if subs else z3.simplify(a)
            if z3.is_false(sub_a):
                trivially_false = True
                break
            if not z3.is_true(sub_a):
                fiber_assertions.append(sub_a)
        if trivially_false:
            continue

        solver = _make_lia_solver(z3, ctx, rlimit=_FIBER_LIA_RLIMIT)
        if fiber_assertions:
            solver.add(*fiber_assertions)
        if solver.check() == z3.sat:
            mdl = solver.model()
            orig_exprs = {k: parsed.var_exprs[k] for k in parsed.orig_var_names if k in parsed.var_exprs}
            full_model = _extract_model_dict(mdl, orig_exprs)
            full_model.update(known_vals)
            # Re-evaluate any remaining split vars that depended on index vars.
            for sp_name, sp_rhs in parsed.split_defs.items():
                if sp_name in split_vals:
                    continue
                sp_subs = [
                    (parsed.var_exprs[k], z3.IntVal(v, ctx=ctx))
                    for k, v in full_model.items()
                    if k in parsed.var_exprs
                ]
                ev_sp = z3.simplify(z3.substitute(sp_rhs, *sp_subs))
                if z3.is_int_value(ev_sp):
                    full_model[sp_name] = int(ev_sp.as_long())
            if _verify_full_model(parsed.assertions, full_model, z3):
                return (
                    LayoutBilinearResult(
                        verdict=LayoutVerdict.SAT,
                        rule=LayoutRule.SMALL_DIM_QF_LIA_PROBE,
                        query_kind=parsed.query_kind,
                        model=full_model,
                        explanation=f"Verified SAT witness on concrete dimension fiber {dict(dim_assign)}.",
                        probes_tried=tried,
                    ),
                    tried,
                )
    return None, tried


def _split_poly_mod_const(poly: Poly, modulus: int) -> tuple[Poly, Poly] | None:
    """Split `poly == modulus * Q + R_lin` where `R_lin` is purely linear.

    Requires every nonlinear monomial (degree >= 2) in `poly` to have coefficient divisible
    by `modulus`; linear and constant terms are split via centered/Euclidean remainder.

    Args:
        poly: Pure-variable polynomial to decompose modulo `modulus`.
        modulus: Integer modulus `>= 2`.

    Returns:
        Exact pair `(Q, R_lin)` with `R_lin` linear and non-empty, or `None` if a nonlinear
        term is not divisible by `modulus`.
    """
    q_poly: Poly = {}
    r_poly: Poly = {}
    for mono, coeff in poly.items():
        if len(mono) >= 2:
            if coeff % modulus != 0:
                return None
            q_poly[mono] = coeff // modulus
        else:
            q_val, r_val = divmod(coeff, modulus)
            # Keep small signed remainder in `(-modulus/2, modulus/2]` when helpful for `-idx`.
            if r_val > modulus // 2:
                r_val -= modulus
                q_val += 1
            if q_val != 0:
                q_poly[mono] = q_val
            if r_val != 0:
                r_poly[mono] = r_val
    if not r_poly or not q_poly:
        return None
    return q_poly, r_poly


def _constant_mod_candidates(eq_poly: Poly) -> list[int]:
    """Extract candidate constant moduli `g >= 2` that divide all nonlinear terms of `eq_poly`.

    Args:
        eq_poly: Current polynomial equation `E(n, idx) == 0`.

    Returns:
        Sorted list of candidate integer moduli `g >= 2`.
    """
    nl_gcd = 0
    for mono, coeff in eq_poly.items():
        if len(mono) >= 2:
            nl_gcd = math.gcd(nl_gcd, abs(coeff))
    if nl_gcd <= 1:
        return []
    cands = [nl_gcd]
    # Also include small prime factors of `nl_gcd` in case only a factor helps.
    rem = nl_gcd
    d = 2
    while d * d <= rem and d <= 64:
        if rem % d == 0:
            if d != nl_gcd:
                cands.append(d)
            while rem % d == 0:
                rem //= d
        d += 1
    if rem > 1 and rem != nl_gcd and rem <= 64:
        cands.append(rem)
    return sorted(set(cands), reverse=True)


def _find_valid_symbolic_quotients(
    rem_poly: Poly,
    base_poly: Poly,
    lia_context: Sequence[Any],
    parsed: ParsedLayoutQuery,
    dim_lbs: Mapping[VarAtom, int],
    z3: Any,
) -> list[int] | None:
    """Compute a provably complete finite list of valid integer quotients `k` for `rem == k * base`.

    Assumes `base_poly >= 1` is already proven. Uses pure `QF_LIA` when `rem_poly` and
    `base_poly` are linear, and falls back to symbolic box-interval bounds when `base_poly`
    is nonlinear (such as a monomial product `k * n`).

    Args:
        rem_poly: Remainder polynomial `R(n, idx)`.
        base_poly: Symbolic base polynomial `B(n)` proven `>= 1`.
        lia_context: Entailed `QF_LIA` Z3 constraints (top-level linear assertions + peeled eqs).
        parsed: Parsed layout query.
        dim_lbs: Certified constant lower bounds on dimension variables.
        z3: Loaded `z3` module.

    Returns:
        Complete list of integer `k` values for which `R == k * B` is not proven `UNSAT`
        (empty list certifies `UNSAT`), or `None` if no finite bound on `k` can be proven.
    """
    ctx = parsed.ctx
    if _is_linear_poly(rem_poly) and _is_linear_poly(base_poly) and not _poly_has_opaque(rem_poly):
        r_z3 = _poly_to_z3(rem_poly, parsed.var_exprs, z3, ctx)
        b_z3 = _poly_to_z3(base_poly, parsed.var_exprs, z3, ctx)
        solver = _make_lia_solver(z3, ctx)
        solver.add(*lia_context)

        # Find tight lower bound `k_min`: prove `R <= (k_min - 1) * B` is UNSAT.
        k_min: int | None = None
        for k_try in range(0, _MAX_CARRY_BOUND + 2):
            # Test negative side `-k_try` first when `k_try > 0`, and positive side `+k_try`.
            solver.push()
            solver.add(r_z3 <= z3.IntVal(k_try - 1, ctx=ctx) * b_z3)
            if solver.check() == z3.unsat:
                solver.pop()
                k_min = k_try
            else:
                solver.pop()
                if k_min is not None:
                    break
                # Try negative bounds `-1, -2, ...`
                for neg_k in range(-1, -_MAX_CARRY_BOUND - 2, -1):
                    solver.push()
                    solver.add(r_z3 <= z3.IntVal(neg_k - 1, ctx=ctx) * b_z3)
                    if solver.check() == z3.unsat:
                        solver.pop()
                        k_min = neg_k
                        break
                    solver.pop()
                break
        if k_min is None:
            return None

        # Find tight upper bound `k_max`: prove `R >= (k_max + 1) * B` is UNSAT.
        k_max: int | None = None
        for k_try in range(0, -_MAX_CARRY_BOUND - 2, -1):
            solver.push()
            solver.add(r_z3 >= z3.IntVal(k_try + 1, ctx=ctx) * b_z3)
            if solver.check() == z3.unsat:
                solver.pop()
                k_max = k_try
            else:
                solver.pop()
                if k_max is not None:
                    break
                for pos_k in range(1, _MAX_CARRY_BOUND + 2):
                    solver.push()
                    solver.add(r_z3 >= z3.IntVal(pos_k + 1, ctx=ctx) * b_z3)
                    if solver.check() == z3.unsat:
                        solver.pop()
                        k_max = pos_k
                        break
                    solver.pop()
                break
        if k_max is None:
            return None

        if k_min > k_max:
            return []
        valid: list[int] = []
        for k_val in range(k_min, k_max + 1):
            solver.push()
            solver.add(r_z3 == z3.IntVal(k_val, ctx=ctx) * b_z3)
            if solver.check() != z3.unsat:
                valid.append(k_val)
            solver.pop()
        return valid

    # Nonlinear base fallback: check `-B < R < B` directly from symbolic index box bounds.
    if not _is_pure_var_poly(rem_poly):
        return None
    bil_rem = _split_bilinear_poly(rem_poly)
    if bil_rem is None:
        return None
    r_min: Poly | None = dict(bil_rem.offset)
    r_max: Poly | None = dict(bil_rem.offset)
    for iv, stride in bil_rem.strides.items():
        bound = parsed.index_bounds.get(iv)
        if bound is None or bound.lower is None or bound.upper is None:
            return None
        if not _is_pure_var_poly(bound.lower) or not _is_pure_var_poly(bound.upper):
            return None
        sgn = _prove_poly_sign(stride, dim_lbs, lia_context, parsed.var_exprs, z3, ctx)
        if sgn == SignBound.UNKNOWN:
            return None
        lo_t = _poly_mul(stride, bound.lower)
        hi_t = _poly_mul(stride, bound.upper)
        if lo_t is None or hi_t is None or r_min is None or r_max is None:
            return None
        if sgn == SignBound.NONNEG:
            r_min = _poly_add(r_min, lo_t, 1)
            r_max = _poly_add(r_max, hi_t, 1)
        else:
            r_min = _poly_add(r_min, hi_t, 1)
            r_max = _poly_add(r_max, lo_t, 1)
    if r_min is None or r_max is None:
        return None
    # Certify `-B < R_min` and `R_max < B` -> unique `k = 0`.
    lo_sum = _poly_add(r_min, base_poly, 1)
    hi_diff = _poly_add(base_poly, r_max, -1)
    lo_gap = _poly_add(lo_sum, _poly_const(-1), 1) if lo_sum is not None else None
    hi_gap = _poly_add(hi_diff, _poly_const(-1), 1) if hi_diff is not None else None
    if (
        lo_gap is not None
        and hi_gap is not None
        and _prove_poly_ge_zero(lo_gap, dim_lbs, lia_context, parsed.var_exprs, z3, ctx)
        and _prove_poly_ge_zero(hi_gap, dim_lbs, lia_context, parsed.var_exprs, z3, ctx)
    ):
        return [0]
    return None


def _try_extract_verified_leaf_model(
    model: Any,
    parsed: ParsedLayoutQuery,
    z3: Any,
) -> dict[str, int] | None:
    """Extract a candidate integer assignment from a `QF_LIA` leaf model and verify it identically.

    Args:
        model: Satisfying `z3.ModelRef` returned by a leaf `QF_LIA` check.
        parsed: Parsed layout query carrying original assertions and variable names.
        z3: Loaded `z3` module.

    Returns:
        Verified integer assignment over `parsed.orig_var_names`, or `None` if verification fails.
    """
    orig_exprs = {k: parsed.var_exprs[k] for k in parsed.orig_var_names if k in parsed.var_exprs}
    candidate = _extract_model_dict(model, orig_exprs)
    if parsed.split_defs:
        ctx = parsed.ctx
        dim_assign = {k: candidate[k] for k in candidate if k not in parsed.split_defs}
        split_vals = _evaluate_split_defs(parsed, dim_assign, z3)
        candidate.update(split_vals)
        for sp_name, sp_rhs in parsed.split_defs.items():
            if sp_name in split_vals:
                continue
            sp_subs = [
                (parsed.var_exprs[k], z3.IntVal(v, ctx=ctx))
                for k, v in candidate.items()
                if k in parsed.var_exprs
            ]
            ev_sp = z3.simplify(z3.substitute(sp_rhs, *sp_subs))
            if z3.is_int_value(ev_sp):
                candidate[sp_name] = int(ev_sp.as_long())
    if _verify_full_model(parsed.assertions, candidate, z3):
        return candidate
    return None


def _peel_equation(
    eq_poly: Poly,
    lia_context: list[Any],
    parsed: ParsedLayoutQuery,
    dim_lbs: Mapping[VarAtom, int],
    used_names: set[str],
    z3: Any,
    *,
    depth: int,
    branch_depth: int,
    stats: list[int],
) -> tuple[LayoutVerdict, dict[str, int] | None]:
    """Recursively decide `eq_poly == 0` via iterated modular and symbolic mixed-radix peeling.

    Every derived equation added to `lia_context` is logically entailed on the current
    branch, case splits require ALL valid branches to return `UNSAT`, and any `SAT` model
    obtained at a linear leaf is accepted only after exact ground verification against
    every original assertion in `parsed.assertions`.

    Args:
        eq_poly: Current polynomial equation `E(n, idx) == 0`.
        lia_context: Accumulated entailed `QF_LIA` Z3 constraints on this branch.
        parsed: Parsed layout query.
        dim_lbs: Certified constant lower bounds on dimension variables.
        used_names: Mutable set of variable names already in use (prevents fresh-var clashes).
        z3: Loaded `z3` module.
        depth: Current recursion depth (capped by `_MAX_PEEL_DEPTH`).
        branch_depth: Current case-split depth (capped by `_MAX_BRANCH_DEPTH`).
        stats: Single-element mutable counter `[peel_steps]` recording performed reductions.

    Returns:
        Pair `(verdict, verified_model)` where `verdict` is `UNSAT`, `SAT` (with verified
        model), or `UNKNOWN`.
    """
    ctx = parsed.ctx
    # Base case 1: constant polynomial (`0 == 0` or nonzero constant `c == 0`).
    if not eq_poly:
        solver = _make_lia_solver(z3, ctx)
        solver.add(*lia_context)
        chk = solver.check()
        if chk == z3.unsat:
            return LayoutVerdict.UNSAT, None
        if chk == z3.sat:
            verified = _try_extract_verified_leaf_model(solver.model(), parsed, z3)
            if verified is not None:
                return LayoutVerdict.SAT, verified
        return LayoutVerdict.UNKNOWN, None
    if set(eq_poly.keys()) <= {()}:
        if eq_poly.get((), 0) != 0:
            return LayoutVerdict.UNSAT, None
        return LayoutVerdict.UNKNOWN, None

    # Base case 2: equation has been reduced to pure linear arithmetic!
    if _is_linear_poly(eq_poly) and not _poly_has_opaque(eq_poly):
        solver = _make_lia_solver(z3, ctx)
        solver.add(*lia_context)
        solver.add(_poly_to_z3(eq_poly, parsed.var_exprs, z3, ctx) == z3.IntVal(0, ctx=ctx))
        chk = solver.check()
        if chk == z3.unsat:
            return LayoutVerdict.UNSAT, None
        if chk == z3.sat:
            verified = _try_extract_verified_leaf_model(solver.model(), parsed, z3)
            if verified is not None:
                return LayoutVerdict.SAT, verified
        return LayoutVerdict.UNKNOWN, None

    if depth >= _MAX_PEEL_DEPTH:
        return LayoutVerdict.UNKNOWN, None

    # Check if the current `lia_context` is already UNSAT.
    base_solver = _make_lia_solver(z3, ctx)
    base_solver.add(*lia_context)
    if base_solver.check() == z3.unsat:
        return LayoutVerdict.UNSAT, None

    # Divide out any overall integer content of `eq_poly` (`c * E == 0 <=> E == 0`).
    overall_g = _poly_content(eq_poly)
    if overall_g > 1:
        eq_poly = _poly_div_int(eq_poly, overall_g)

    # Phase A: Constant modular peeling (`E == g * Q + R_lin`, `R_lin == g * k`).
    for mod_g in _constant_mod_candidates(eq_poly):
        split_res = _split_poly_mod_const(eq_poly, mod_g)
        if split_res is None:
            continue
        q_poly, r_lin = split_res
        r_z3 = _poly_to_z3(r_lin, parsed.var_exprs, z3, ctx)
        k_var = _fresh_int_var("__peel_k", used_names, z3, ctx)
        solver = _make_lia_solver(z3, ctx)
        solver.add(*lia_context)
        solver.add(r_z3 == z3.IntVal(mod_g, ctx=ctx) * k_var)
        res = solver.check()
        if res == z3.unsat:
            stats[0] += 1
            return LayoutVerdict.UNSAT, None
        if res == z3.sat:
            k_first = int(solver.model().eval(k_var, model_completion=True).as_long())
            solver.add(k_var != z3.IntVal(k_first, ctx=ctx))
            if solver.check() == z3.unsat:
                # Unique quotient `k_first`! Substitute `R_lin == mod_g * k_first` and divide by `mod_g`.
                stats[0] += 1
                next_eq = _poly_add(q_poly, _poly_const(k_first), 1)
                if next_eq is None:
                    continue
                next_lia = [*lia_context, r_z3 == z3.IntVal(mod_g * k_first, ctx=ctx)]
                return _peel_equation(
                    next_eq,
                    next_lia,
                    parsed,
                    dim_lbs,
                    used_names,
                    z3,
                    depth=depth + 1,
                    branch_depth=branch_depth,
                    stats=stats,
                )

    # Phase B: Symbolic mixed-radix Euclidean peeling (`E == B(n) * Q + R`).
    candidates = _collect_candidate_bases(eq_poly, parsed)
    deferred_branches: list[tuple[Poly, Poly, Poly, list[int]]] = []
    for base in candidates:
        base_m1 = _poly_add(base, _poly_const(-1), 1)
        if base_m1 is None:
            continue
        if not _prove_poly_ge_zero(base_m1, dim_lbs, lia_context, parsed.var_exprs, z3, ctx):
            continue
        dm = _poly_divmod(eq_poly, base)
        if dm is None:
            continue
        q_poly, rem_poly = dm
        if not q_poly:
            continue
        # Require strict simplification (smaller degree or fewer terms) to guarantee progress.
        if _poly_degree(q_poly) >= _poly_degree(eq_poly) and len(q_poly) >= len(eq_poly):
            continue

        valid_ks = _find_valid_symbolic_quotients(rem_poly, base, lia_context, parsed, dim_lbs, z3)
        if valid_ks is None:
            continue
        if not valid_ks:
            stats[0] += 1
            return LayoutVerdict.UNSAT, None
        if len(valid_ks) == 1:
            k_star = valid_ks[0]
            stats[0] += 1
            next_eq = _poly_add(q_poly, _poly_const(k_star), 1)
            if next_eq is None:
                continue
            next_lia = list(lia_context)
            if _is_linear_poly(rem_poly) and _is_linear_poly(base):
                r_z3 = _poly_to_z3(rem_poly, parsed.var_exprs, z3, ctx)
                b_z3 = _poly_to_z3(base, parsed.var_exprs, z3, ctx)
                next_lia.append(r_z3 == z3.IntVal(k_star, ctx=ctx) * b_z3)
            elif k_star == 0 and _is_linear_poly(rem_poly):
                r_z3 = _poly_to_z3(rem_poly, parsed.var_exprs, z3, ctx)
                next_lia.append(r_z3 == z3.IntVal(0, ctx=ctx))
            return _peel_equation(
                next_eq,
                next_lia,
                parsed,
                dim_lbs,
                used_names,
                z3,
                depth=depth + 1,
                branch_depth=branch_depth,
                stats=stats,
            )
        if (
            branch_depth < _MAX_BRANCH_DEPTH
            and len(valid_ks) <= _MAX_CARRY_BRANCHES
            and _is_linear_poly(rem_poly)
            and _is_linear_poly(base)
        ):
            deferred_branches.append((base, q_poly, rem_poly, valid_ks))

    # Phase C: Bounded carry case-splitting if no deterministic unique peel applied.
    for base, q_poly, rem_poly, valid_ks in deferred_branches[:2]:
        r_z3 = _poly_to_z3(rem_poly, parsed.var_exprs, z3, ctx)
        b_z3 = _poly_to_z3(base, parsed.var_exprs, z3, ctx)
        all_branches_unsat = True
        for k_val in valid_ks:
            next_eq = _poly_add(q_poly, _poly_const(k_val), 1)
            if next_eq is None:
                all_branches_unsat = False
                break
            next_lia = [*lia_context, r_z3 == z3.IntVal(k_val, ctx=ctx) * b_z3]
            stats[0] += 1
            b_verdict, b_model = _peel_equation(
                next_eq,
                next_lia,
                parsed,
                dim_lbs,
                used_names,
                z3,
                depth=depth + 1,
                branch_depth=branch_depth + 1,
                stats=stats,
            )
            if b_verdict == LayoutVerdict.SAT and b_model is not None:
                return LayoutVerdict.SAT, b_model
            if b_verdict != LayoutVerdict.UNSAT:
                all_branches_unsat = False
                break
        if all_branches_unsat:
            return LayoutVerdict.UNSAT, None

    return LayoutVerdict.UNKNOWN, None


def _try_rule_l3_peel(
    parsed: ParsedLayoutQuery,
    dim_lbs: Mapping[VarAtom, int],
    z3: Any,
) -> tuple[LayoutBilinearResult | None, int]:
    """Rule L3a: Run iterated constant-modular and symbolic Euclidean mixed-radix peeling.

    Args:
        parsed: Parsed `Layout_Bilinear` query.
        dim_lbs: Certified constant lower bounds on dimension variables.
        z3: Loaded `z3` module.

    Returns:
        Pair `(result_or_none, peel_steps)`.
    """
    stats = [0]
    used_names = set(parsed.var_exprs.keys())
    for bil in parsed.bilinear_eqs:
        verdict, model = _peel_equation(
            bil.poly,
            list(parsed.linear_z3_assertions),
            parsed,
            dim_lbs,
            used_names,
            z3,
            depth=0,
            branch_depth=0,
            stats=stats,
        )
        if verdict == LayoutVerdict.UNSAT:
            return (
                LayoutBilinearResult(
                    verdict=LayoutVerdict.UNSAT,
                    rule=LayoutRule.MODULAR_AND_MIXED_RADIX_PEEL,
                    query_kind=parsed.query_kind,
                    explanation=(
                        "Iterated modular/mixed-radix quotient-remainder peeling "
                        f"derived contradiction in {stats[0]} step(s)."
                    ),
                    peel_steps=stats[0],
                ),
                stats[0],
            )
        if verdict == LayoutVerdict.SAT and model is not None:
            return (
                LayoutBilinearResult(
                    verdict=LayoutVerdict.SAT,
                    rule=LayoutRule.MODULAR_AND_MIXED_RADIX_PEEL,
                    query_kind=parsed.query_kind,
                    model=model,
                    explanation=(
                        "Iterated modular/mixed-radix quotient-remainder peeling "
                        f"reached a verified SAT leaf in {stats[0]} step(s)."
                    ),
                    peel_steps=stats[0],
                ),
                stats[0],
            )
    return None, stats[0]


def solve_layout_bilinear(
    assertions: Sequence[Any],
    z3: Any | None = None,
) -> LayoutBilinearResult:
    """Decide a `Layout_Bilinear` Z3 assertion sequence using sound structural rules.

    Combines fast `QF_LIA` linear screening, constant/symbolic congruence obstructions
    (Rule L2), symbolic box-interval disjointness and mixed-radix `in_place` monotonicity
    (Rule L3b/L3c), small-dimension `QF_LIA` fiber probing with exact model verification
    (Rule L1), and iterated modular / symbolic Euclidean mixed-radix peeling (Rule L3a).

    Variable-naming convention: layout index variables are recognized by `shaperules._smt`
    prefixes (`v: i:`, `v: j:`, `i:`, `j:`, `wi:`, `wj:`, e.g. `v: i:0`, `v: j:0`); all
    other `Int` symbols (e.g. `v:n`, `v:s`) are treated as dimension or parameter
    variables. Queries containing `Real` arithmetic or non-`Int` uninterpreted variables
    are rejected conservatively with `LayoutVerdict.UNKNOWN`.

    Args:
        assertions: Sequence of Z3 boolean assertions forming the query conjunction.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        A `LayoutBilinearResult` with certified verdict, winning `LayoutRule`, optional
        verified `SAT` model, and timing telemetry.
    """
    t0 = time.perf_counter()
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    if not assertions:
        return LayoutBilinearResult(
            verdict=LayoutVerdict.SAT,
            rule=LayoutRule.DIRECT_QF_LIA,
            query_kind=QueryKind.GENERAL_BILINEAR,
            model={},
            explanation="Empty assertion sequence is trivially SAT.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if _has_non_int_arith(assertions, z3):
        return LayoutBilinearResult(
            verdict=LayoutVerdict.UNKNOWN,
            rule=LayoutRule.INCONCLUSIVE,
            query_kind=QueryKind.GENERAL_BILINEAR,
            explanation="Input contains non-integer (e.g. Real) variables or arithmetic.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    parsed = _parse_layout_query(assertions, z3)

    # Fast path 0: purely linear query (no nonlinear atoms after split inlining).
    if parsed.nonlinear_count == 0 and not parsed.split_defs:
        lin_verdict, lin_model = _check_linear_subset(parsed, z3)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if lin_verdict == LayoutVerdict.UNSAT:
            return LayoutBilinearResult(
                verdict=LayoutVerdict.UNSAT,
                rule=LayoutRule.DIRECT_QF_LIA,
                query_kind=parsed.query_kind,
                explanation="Pure QF_LIA query proven UNSAT directly.",
                elapsed_ms=elapsed,
            )
        if lin_verdict == LayoutVerdict.SAT and lin_model is not None:
            user_model = {k: lin_model[k] for k in parsed.orig_var_names if k in lin_model}
            if _verify_full_model(assertions, user_model, z3):
                return LayoutBilinearResult(
                    verdict=LayoutVerdict.SAT,
                    rule=LayoutRule.DIRECT_QF_LIA,
                    query_kind=parsed.query_kind,
                    model=user_model,
                    explanation="Pure QF_LIA query solved and verified directly.",
                    elapsed_ms=elapsed,
                )

    # Step 0: Check linear subset satisfiability (catches empty boxes / direct linear UNSAT).
    lin_verdict, base_model = _check_linear_subset(parsed, z3)
    if lin_verdict == LayoutVerdict.UNSAT:
        return LayoutBilinearResult(
            verdict=LayoutVerdict.UNSAT,
            rule=LayoutRule.LINEAR_CONTRADICTION,
            query_kind=parsed.query_kind,
            explanation="Top-level linear constraints and index bounds are already UNSAT in QF_LIA.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    dim_lbs = _compute_certified_dim_lower_bounds(parsed, base_model, z3)

    # Fast algebraic UNSAT checks (Rules L2a, L2b, L3b, L3c) before fiber probing.
    for fast_res in (
        _try_rule_l2_constant_gcd(parsed, z3),
        _try_rule_l2_symbolic_factor(parsed, dim_lbs, z3),
        _try_rule_l3_box_disjoint(parsed, dim_lbs, z3),
        _try_rule_l3_monotone_in_place(parsed, dim_lbs, z3),
    ):
        if fast_res is not None:
            return LayoutBilinearResult(
                verdict=fast_res.verdict,
                rule=fast_res.rule,
                query_kind=fast_res.query_kind,
                model=fast_res.model,
                explanation=fast_res.explanation,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    # Rule L1 (fast pass): first 5 small-dim `QF_LIA` fibers catch typical SAT witnesses in < 5 ms.
    all_probes = _generate_dim_probes(parsed, dim_lbs, base_model, z3)
    fast_probes = all_probes[:5]
    rest_probes = all_probes[5:]
    l1_res, fast_tried = _probe_dim_list(parsed, fast_probes, z3)
    if l1_res is not None:
        return LayoutBilinearResult(
            verdict=l1_res.verdict,
            rule=l1_res.rule,
            query_kind=l1_res.query_kind,
            model=l1_res.model,
            explanation=l1_res.explanation,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            probes_tried=fast_tried,
        )

    # Rule L3a: Iterated constant-modular and symbolic Euclidean mixed-radix peeling.
    peel_res, peel_steps = _try_rule_l3_peel(parsed, dim_lbs, z3)
    if peel_res is not None:
        return LayoutBilinearResult(
            verdict=peel_res.verdict,
            rule=peel_res.rule,
            query_kind=peel_res.query_kind,
            model=peel_res.model,
            explanation=peel_res.explanation,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            probes_tried=fast_tried,
            peel_steps=peel_steps,
        )

    # Rule L1 (extended pass): remaining small-dim fibers for harder non-uniform SAT witnesses.
    l1_ext, ext_tried = _probe_dim_list(parsed, rest_probes, z3)
    total_probes = fast_tried + ext_tried
    if l1_ext is not None:
        return LayoutBilinearResult(
            verdict=l1_ext.verdict,
            rule=l1_ext.rule,
            query_kind=l1_ext.query_kind,
            model=l1_ext.model,
            explanation=l1_ext.explanation,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            probes_tried=total_probes,
            peel_steps=peel_steps,
        )

    return LayoutBilinearResult(
        verdict=LayoutVerdict.UNKNOWN,
        rule=LayoutRule.INCONCLUSIVE,
        query_kind=parsed.query_kind,
        explanation="No structural Layout_Bilinear rule decided the query.",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        probes_tried=total_probes,
        peel_steps=peel_steps,
    )

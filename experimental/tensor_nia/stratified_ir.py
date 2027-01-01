"""Executable IR, CRT decomposition, unit-group solver, and rounding verifier for `Stratified_LIA_MDO`.

Implements the formal mathematical objects and lemmas specified in
`experimental/tensor_nia/stratified-spec.md` (Artifact 2F / GitHub issue #531):

- `CongruenceKind`, `PrimePinKind`, `StratifiedStatus`, `UnitGroupStatus`: `StrEnum`
  discriminant tags for congruences, prime-power pins, stratification analysis, and
  unit-group solving.
- `UnaryCongruence`, `PrimePinConstraint`, `UnitGroupConstraint`, `CongruenceDecomposition`,
  `merge_unary_congruences`: Exact CRT prime-power decomposition separating zero-residue
  valuation lower bounds (`v_p(x) >= mu`) from nonzero-residue exact valuation pins
  (`v_p(x) == e`) paired with unit-group congruences in `(Z / p^{mu - e} Z)*`.
- `LiaComponent`, `StratifiedDecomposition`, `extract_stratified_components`: Partitions a
  Z3 query into additive `QF_LIA` connected components (including private-variable pure
  bounds), their single interface variables, and the `QF_MDO` core.
- `UnitGroupSolution`, `compute_generator_moduli`, `verify_unit_group_residues`,
  `solve_unit_group_residues`: Prime-local CRT unit-group solver with modular-inverse
  propagation over `prod_j (Z / M_j Z)*`.
- `CongruenceRoundingWitness`, `compute_congruence_rounding_witness`: Exact Lemma 2F.2
  coprime target-residue witness builder and big-integer verifier.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from experimental.tensor_nia.qf_mdo_ir import (
    LogRational,
    MdoComparison,
    MdoConjunction,
    MdoDivisibility,
    _factorize_int,
    _has_nonnegative_bound,
    _iroot_ceil,
    _is_prime,
    _lower_mdo_atom,
    _v_p,
    verify_log_inequality,
)
from experimental.tensor_nia.smt_classifier import (
    _NEGATE_OP,
    AtomicCheck,
    OpaqueAtom,
    OpaqueKind,
    RelOp,
    VarAtom,
    _classify_atom,
    _collect_ast_vars,
    _extract_product_splits,
    _poly_add,
    _poly_atom,
    _poly_const,
    _PolyBuilder,
    drop_trivial_nonneg_atoms,
)


class CongruenceKind(StrEnum):
    """Classification of a unary congruence `x >= L and x == r (mod m)`.

    Attributes:
        TRIVIAL: Modulus `m == 1` (tautological congruence).
        ZERO_RESIDUE: Modulus `m > 1` with `r % m == 0` (pure `QF_MDO` divisibility).
        NONZERO_RESIDUE: Modulus `m > 1` with `r % m != 0` (forces `x >= 1` plus unit-group pins).
    """

    TRIVIAL = "trivial"
    ZERO_RESIDUE = "zero_residue"
    NONZERO_RESIDUE = "nonzero_residue"


class PrimePinKind(StrEnum):
    """Kind of `p`-adic valuation constraint produced by CRT prime-power decomposition.

    Attributes:
        LOWER_BOUND: Pure valuation lower bound `v_p(x) >= mu` (zero-residue prime power).
        EXACT_PIN: Exact valuation equality `v_p(x) == e` paired with a unit-group congruence.
    """

    LOWER_BOUND = "lower_bound"
    EXACT_PIN = "exact_pin"


class StratifiedStatus(StrEnum):
    """Stratification classification returned by `extract_stratified_components`.

    Attributes:
        STRATIFIED_SINGLE_INTERFACE: At least one additive LIA component touches 1 MDO variable and none touches `>= 2`.
        STRATIFIED_DECOUPLED: Additive LIA components exist, all disjoint from the MDO variable closure.
        PURE_MDO: No additive LIA components; pure `QF_MDO` query.
        PURE_LIA: No nonlinear MDO atoms; pure `QF_LIA` query.
        NON_STRATIFIED_CYCLIC: Some additive LIA component touches `>= 2` MDO-closure variables.
        OUTSIDE_FRAGMENT: Contains mixed nonlinear atoms, polynomial overflow, or unsupported boolean ops.
    """

    STRATIFIED_SINGLE_INTERFACE = "stratified_single_interface"
    STRATIFIED_DECOUPLED = "stratified_decoupled"
    PURE_MDO = "pure_mdo"
    PURE_LIA = "pure_lia"
    NON_STRATIFIED_CYCLIC = "non_stratified_cyclic"
    OUTSIDE_FRAGMENT = "outside_fragment"


class UnitGroupStatus(StrEnum):
    """Satisfiability status returned by `solve_unit_group_residues`.

    Attributes:
        SAT: At least one valid unit-group residue tuple exists in `prod_j (Z / M_j Z)*`.
        UNSAT: Proven no residue tuple satisfies the unit-group congruences for the given base.
    """

    SAT = "sat"
    UNSAT = "unsat"


def _canonical_residue(value: int, modulus: int) -> int:
    """Normalize a unit residue into `[1, modulus]` (`1` when `modulus == 1`, else `value % modulus`).

    Args:
        value: Integer residue coprime to `modulus`.
        modulus: Positive integer modulus `>= 1`.

    Returns:
        `1` when `modulus == 1`, otherwise `value % modulus` in `{1, ..., modulus - 1}`.

    Raises:
        ValueError: If `modulus <= 0` or `gcd(value, modulus) != 1`.
    """
    if modulus <= 0:
        raise ValueError(f"Expected positive modulus, got {modulus}")
    if math.gcd(value, modulus) != 1:
        raise ValueError(f"Residue {value} is not coprime to modulus {modulus}")
    if modulus == 1:
        return 1
    return value % modulus


def _crt_pair(r1: int, m1: int, r2: int, m2: int) -> tuple[int, int] | None:
    """Combine two congruences `x == r1 (mod m1)` and `x == r2 (mod m2)` via CRT.

    Args:
        r1: First integer residue.
        m1: First positive integer modulus.
        r2: Second integer residue.
        m2: Second positive integer modulus.

    Returns:
        Canonical pair `(r, lcm(m1, m2))` with `0 <= r < lcm(m1, m2)`, or `None` if
        no integer satisfies both congruences simultaneously.

    Raises:
        ValueError: If `m1 <= 0` or `m2 <= 0`.
    """
    if m1 <= 0 or m2 <= 0:
        raise ValueError(f"Moduli must be >= 1, got m1={m1}, m2={m2}")
    g = math.gcd(m1, m2)
    diff = r2 - r1
    if diff % g != 0:
        return None
    m1_red = m1 // g
    m2_red = m2 // g
    lcm_mod = m1_red * m2
    inv = pow(m1_red, -1, m2_red)
    k = ((diff // g) * inv) % m2_red
    res = (r1 + m1 * k) % lcm_mod
    return (res, lcm_mod)


@dataclass(frozen=True)
class PrimePinConstraint:
    """Prime-local valuation constraint `v_p(var) >= exponent` or `v_p(var) == exponent`.

    Attributes:
        var: Variable symbol name.
        prime: Prime base `p >= 2`.
        kind: `PrimePinKind.LOWER_BOUND` (`v_p(var) >= exponent`) or
            `PrimePinKind.EXACT_PIN` (`v_p(var) == exponent`).
        exponent: Non-negative target exponent (`>= 1` for `LOWER_BOUND`, `>= 0` for `EXACT_PIN`).
    """

    var: str
    prime: int
    kind: PrimePinKind
    exponent: int

    def __post_init__(self) -> None:
        """Validate prime base and exponent range invariants.

        Raises:
            ValueError: If `prime` is not prime, `exponent < 0`, or `LOWER_BOUND` has `exponent < 1`.
        """
        if not _is_prime(self.prime):
            raise ValueError(f"PrimePinConstraint requires a prime base, got {self.prime}")
        if self.exponent < 0:
            raise ValueError(f"PrimePinConstraint exponent must be >= 0, got {self.exponent}")
        if self.kind is PrimePinKind.LOWER_BOUND and self.exponent < 1:
            raise ValueError(f"LOWER_BOUND pin requires exponent >= 1, got {self.exponent}")

    def eval_positive(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate this prime-valuation constraint on a positive integer assignment.

        Args:
            assignment: Mapping from variable names to strictly positive integers (`>= 1`).

        Returns:
            `True` iff `v_p(assignment[self.var])` satisfies the lower bound or exact pin.

        Raises:
            ValueError: If `assignment[self.var] <= 0`.
        """
        val = assignment[self.var]
        if val <= 0:
            raise ValueError(f"PrimePinConstraint.eval_positive requires positive value, got {val}")
        vp = _v_p(val, self.prime)
        if self.kind is PrimePinKind.LOWER_BOUND:
            return vp >= self.exponent
        return vp == self.exponent


@dataclass(frozen=True)
class UnitGroupConstraint:
    """Unit-group congruence `(var / prime**pin_exponent) == unit_residue (mod prime**power)`.

    Attributes:
        var: Variable symbol name.
        prime: Prime base `p >= 2`.
        power: Positive prime-power exponent `k = mu - e >= 1` (modulus is `prime**power`).
        unit_residue: Canonical residue in `{1, ..., prime**power - 1}` coprime to `prime`.
        pin_exponent: Exact `p`-adic valuation `e = v_p(r) >= 0` pinned on `var` (defaults to `0`).
    """

    var: str
    prime: int
    power: int
    unit_residue: int
    pin_exponent: int = 0

    def __post_init__(self) -> None:
        """Validate prime power, pin exponent, and unit-group membership invariants.

        Raises:
            ValueError: If `prime` is not prime, `power < 1`, `pin_exponent < 0`, or
                `unit_residue` is not coprime to `prime`.
        """
        if not _is_prime(self.prime):
            raise ValueError(f"UnitGroupConstraint requires a prime base, got {self.prime}")
        if self.power < 1:
            raise ValueError(f"UnitGroupConstraint power must be >= 1, got {self.power}")
        if self.pin_exponent < 0:
            raise ValueError(f"UnitGroupConstraint pin_exponent must be >= 0, got {self.pin_exponent}")
        mod = self.prime**self.power
        norm = self.unit_residue % mod
        if norm == 0 or math.gcd(norm, self.prime) != 1:
            raise ValueError(
                f"UnitGroupConstraint unit_residue {self.unit_residue} is not a unit mod {self.prime}^{self.power}"
            )
        object.__setattr__(self, "unit_residue", norm)

    @property
    def modulus(self) -> int:
        """Return the prime-power unit-group modulus `prime**power`.

        Returns:
            Exact integer `self.prime ** self.power`.
        """
        return int(self.prime**self.power)

    def eval_positive(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate this unit-group constraint on a positive integer assignment.

        Checks that `p**pin_exponent` divides `x` and `(x // p**pin_exponent) % p**power == unit_residue`,
        which automatically implies `v_p(x) == pin_exponent` because `gcd(unit_residue, p) == 1`.

        Args:
            assignment: Mapping from variable names to strictly positive integers (`>= 1`).

        Returns:
            `True` iff `assignment[self.var]` satisfies both the exact valuation pin and
            the unit-group residue congruence.

        Raises:
            ValueError: If `assignment[self.var] <= 0`.
        """
        val = assignment[self.var]
        if val <= 0:
            raise ValueError(f"UnitGroupConstraint.eval_positive requires positive value, got {val}")
        divisor = int(self.prime**self.pin_exponent)
        if val % divisor != 0:
            return False
        return bool((val // divisor) % self.modulus == self.unit_residue)


@dataclass(frozen=True)
class CongruenceDecomposition:
    """Exact CRT prime-power decomposition of a `UnaryCongruence` over positive integers.

    Attributes:
        congruence: Source `UnaryCongruence` being decomposed.
        kind: `CongruenceKind` (`TRIVIAL`, `ZERO_RESIDUE`, or `NONZERO_RESIDUE`).
        requires_positive: `True` when `x = 0` is ruled out (`NONZERO_RESIDUE` or `lower_bound >= 1`).
        prime_pins: Sorted tuple of `PrimePinConstraint`s (lower bounds and exact pins).
        unit_constraints: Sorted tuple of `UnitGroupConstraint`s for nonzero-residue prime powers.
    """

    congruence: UnaryCongruence
    kind: CongruenceKind
    requires_positive: bool
    prime_pins: tuple[PrimePinConstraint, ...]
    unit_constraints: tuple[UnitGroupConstraint, ...]

    def eval_positive(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate the decomposed lower bound, prime pins, and unit-group constraints on positive inputs.

        Args:
            assignment: Mapping from variable names to strictly positive integers (`>= 1`).

        Returns:
            `True` iff `assignment[var] >= lower_bound`, every prime pin holds, and every
            unit-group congruence holds.

        Raises:
            ValueError: If `assignment[self.congruence.var] <= 0`.
        """
        val = assignment[self.congruence.var]
        if val <= 0:
            raise ValueError(f"CongruenceDecomposition.eval_positive requires positive value, got {val}")
        if val < self.congruence.lower_bound:
            return False
        return all(pin.eval_positive(assignment) for pin in self.prime_pins) and all(
            uc.eval_positive(assignment) for uc in self.unit_constraints
        )


@dataclass(frozen=True)
class UnaryCongruence:
    """Unary Presburger arithmetic progression `var >= lower_bound and var == residue (mod modulus)`.

    Attributes:
        var: Variable symbol name.
        residue: Canonical remainder in `{0, ..., modulus - 1}` (normalized in `__post_init__`).
        modulus: Positive integer modulus `m >= 1`.
        lower_bound: Non-negative integer lower bound `L >= 0` (defaults to `0`).
    """

    var: str
    residue: int
    modulus: int
    lower_bound: int = 0

    def __post_init__(self) -> None:
        """Validate modulus and lower bound and normalize `residue` into `[0, modulus - 1]`.

        Raises:
            ValueError: If `modulus <= 0` or `lower_bound < 0`.
        """
        if self.modulus <= 0:
            raise ValueError(f"UnaryCongruence modulus must be >= 1, got {self.modulus}")
        if self.lower_bound < 0:
            raise ValueError(f"UnaryCongruence lower_bound must be >= 0, got {self.lower_bound}")
        object.__setattr__(self, "residue", self.residue % self.modulus)

    @property
    def kind(self) -> CongruenceKind:
        """Classify this congruence as `TRIVIAL`, `ZERO_RESIDUE`, or `NONZERO_RESIDUE`.

        Returns:
            The matching `CongruenceKind` enum member.
        """
        if self.modulus == 1:
            return CongruenceKind.TRIVIAL
        if self.residue == 0:
            return CongruenceKind.ZERO_RESIDUE
        return CongruenceKind.NONZERO_RESIDUE

    def eval(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate this unary arithmetic progression under a non-negative integer assignment.

        Args:
            assignment: Mapping from variable names to integer values.

        Returns:
            `True` iff `x >= 0`, `x >= self.lower_bound`, and `x % self.modulus == self.residue`.
        """
        val = assignment[self.var]
        return val >= 0 and val >= self.lower_bound and (val % self.modulus) == self.residue

    def decompose(self) -> CongruenceDecomposition:
        """Decompose `var == residue (mod modulus)` via CRT into prime pins and unit-group congruences.

        For each prime power `p**mu || modulus`:
        - If `residue % p**mu == 0`, emits `PrimePinConstraint(var, p, LOWER_BOUND, mu)`.
        - Otherwise, sets `e = v_p(residue % p**mu) < mu`, `k = mu - e >= 1`, and
          `u = (residue % p**mu) // p**e`, emitting both `PrimePinConstraint(var, p, EXACT_PIN, e)`
          and `UnitGroupConstraint(var, p, k, u, pin_exponent=e)`.

        Returns:
            Exact `CongruenceDecomposition` equivalent to `self` on all positive integers.
        """
        kind = self.kind
        req_pos = kind is CongruenceKind.NONZERO_RESIDUE or self.lower_bound >= 1
        if self.modulus == 1:
            return CongruenceDecomposition(
                congruence=self,
                kind=kind,
                requires_positive=req_pos,
                prime_pins=(),
                unit_constraints=(),
            )
        factors = _factorize_int(self.modulus)
        pins: list[PrimePinConstraint] = []
        units: list[UnitGroupConstraint] = []
        for p, mu in factors.items():
            p_pow = p**mu
            r_p = self.residue % p_pow
            if r_p == 0:
                pins.append(PrimePinConstraint(self.var, p, PrimePinKind.LOWER_BOUND, mu))
            else:
                e = _v_p(r_p, p)
                power = mu - e
                unit_res = r_p // (p**e)
                pins.append(PrimePinConstraint(self.var, p, PrimePinKind.EXACT_PIN, e))
                units.append(UnitGroupConstraint(self.var, p, power, unit_res, pin_exponent=e))
        return CongruenceDecomposition(
            congruence=self,
            kind=kind,
            requires_positive=req_pos,
            prime_pins=tuple(pins),
            unit_constraints=tuple(units),
        )


def merge_unary_congruences(congruences: Sequence[UnaryCongruence]) -> UnaryCongruence | None:
    """Merge a non-empty sequence of `UnaryCongruence` constraints on the same variable via CRT.

    Args:
        congruences: Non-empty sequence of `UnaryCongruence` objects sharing the same `var`.

    Returns:
        A single equivalent `UnaryCongruence` with `modulus = lcm_i m_i` and
        `lower_bound = max_i L_i`, or `None` if the congruences are incompatible.

    Raises:
        ValueError: If `congruences` is empty or targets more than one variable name.
    """
    if not congruences:
        raise ValueError("merge_unary_congruences requires at least one congruence")
    var = congruences[0].var
    cur_res = congruences[0].residue
    cur_mod = congruences[0].modulus
    cur_lb = congruences[0].lower_bound
    for cong in congruences[1:]:
        if cong.var != var:
            raise ValueError(f"Expected congruences on {var!r}, got {cong.var!r}")
        combined = _crt_pair(cur_res, cur_mod, cong.residue, cong.modulus)
        if combined is None:
            return None
        cur_res, cur_mod = combined
        cur_lb = max(cur_lb, cong.lower_bound)
    return UnaryCongruence(var=var, residue=cur_res, modulus=cur_mod, lower_bound=cur_lb)


@dataclass(frozen=True)
class LiaComponent:
    """Connected component of additive/floor `QF_LIA` atoms in a `Stratified_LIA_MDO` query.

    Attributes:
        interface_vars: Sorted tuple of variables shared with the `QF_MDO` variable closure
            (length 0 for decoupled, length 1 for single-variable stratified, `>= 2` for cyclic).
        private_vars: Sorted tuple of variables occurring in this component outside the MDO closure.
        atoms: Tuple of `AtomicCheck` predicates belonging to this component.
    """

    interface_vars: tuple[str, ...]
    private_vars: tuple[str, ...]
    atoms: tuple[AtomicCheck, ...]

    @property
    def interface_var(self) -> str | None:
        """Return the unique interface variable name when `len(interface_vars) == 1`, else `None`.

        Returns:
            Unique interface variable symbol name, or `None` when decoupled or cyclic.
        """
        return self.interface_vars[0] if len(self.interface_vars) == 1 else None

    @property
    def is_single_interface(self) -> bool:
        """Return whether this component meets the single-variable interface bound (`<= 1`).

        Returns:
            `True` iff `len(self.interface_vars) <= 1`.
        """
        return len(self.interface_vars) <= 1


@dataclass(frozen=True)
class StratifiedDecomposition:
    """Partition of a Z3 query into additive `QF_LIA` components and its `QF_MDO` core.

    Attributes:
        status: Categorized `StratifiedStatus` of the query.
        has_disjunction: Whether the NNF walk encountered any multi-branch disjunction.
        mdo_vars: Sorted tuple of variable names in the `QF_MDO` variable closure.
        mdo_atoms: Tuple of core `QF_MDO` `AtomicCheck` predicates (nonlinear MDO + MDO bounds).
        mdo_core: Lowered conjunctive `MdoConjunction` when conjunctive and stratified/pure MDO,
            otherwise `None`.
        lia_components: Tuple of extracted `LiaComponent`s sorted deterministically.
        reason: Diagnostic explanation when `status` is cyclic or outside the fragment.
    """

    status: StratifiedStatus
    has_disjunction: bool
    mdo_vars: tuple[str, ...]
    mdo_atoms: tuple[AtomicCheck, ...]
    mdo_core: MdoConjunction | None
    lia_components: tuple[LiaComponent, ...]
    reason: str = ""


def _lower_mdo_atoms_to_conjunction(mdo_atoms: Sequence[AtomicCheck]) -> tuple[MdoConjunction | None, str]:
    """Lower a sequence of pure `QF_MDO` `AtomicCheck` atoms into an `MdoConjunction`.

    Enforces the same explicit non-negative lower-bound requirement (`>= 0` on every
    variable) as `lower_to_mdo_ir` so variables that can take negative integer values are
    rejected rather than lowered under `Z>=0` semantics.

    Args:
        mdo_atoms: Sequence of conjunctive `QF_MDO` atomic predicates.

    Returns:
        A pair `(conjunction, reason)` where `conjunction` is the canonical
        `MdoConjunction` on success or `None` (with a diagnostic `reason`) if any
        predicate fails `QF_MDO` lowering or any variable lacks an explicit `>= 0` bound.
    """
    comparisons: list[MdoComparison] = []
    divisibilities: list[MdoDivisibility] = []
    variables: set[str] = set()
    used_pm1 = False
    for atom in mdo_atoms:
        lit, atom_pm1, extra_vars, ok = _lower_mdo_atom(atom.diff, atom.op)
        if not ok:
            return None, f"atom outside QF_MDO (op={atom.op}, terms={len(atom.diff)})"
        variables.update(extra_vars)
        if atom_pm1:
            used_pm1 = True
        if isinstance(lit, MdoComparison):
            comparisons.append(lit)
        elif isinstance(lit, MdoDivisibility):
            divisibilities.append(lit)

    bounded_nonneg = {name for cmp in comparisons if (name := _has_nonnegative_bound(cmp)) is not None}
    unbounded_vars = sorted(variables - bounded_nonneg)
    if unbounded_vars:
        return (
            None,
            f"variables lack explicit non-negative lower bounds (>= 0): {', '.join(unbounded_vars)}",
        )

    return (
        MdoConjunction(
            variables=tuple(sorted(variables)),
            comparisons=tuple(comparisons),
            divisibilities=tuple(divisibilities),
            used_strict_offset_pm1=used_pm1,
        ),
        "",
    )


def extract_stratified_components(
    assertions: Sequence[Any],
    z3: Any | None = None,
) -> StratifiedDecomposition:
    """Partition a Z3 assertion sequence into `QF_LIA` components, interface vars, and `QF_MDO` core.

    Inlines `p:k` product splits, pushes negations to NNF, skips trivial non-negative
    nonlinear guards via `drop_trivial_nonneg_atoms`, closes the nonlinear `QF_MDO`
    variable set under two-variable pure comparisons, assigns all non-MDO pure bounds that
    transitively touch additive LIA variables into the LIA component graph (preventing
    unsound cross-component private-variable coupling such as `h < w`), checks the
    single-variable interface condition `|I(C_r)| <= 1`, and requires explicit `>= 0`
    lower bounds on all `QF_MDO` core variables when lowering a conjunctive `mdo_core`.

    Args:
        assertions: Sequence of Z3 boolean assertions.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        A `StratifiedDecomposition` recording the `StratifiedStatus`, `lia_components`,
        `mdo_vars`, `mdo_atoms`, and (for conjunctive queries) lowered `mdo_core`.
    """
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    split_defs, remaining = _extract_product_splits(assertions, z3)
    builder = _PolyBuilder(z3, split_defs)

    atoms: list[AtomicCheck] = []
    has_disjunction = False
    unknown_bool_ops = False

    rel_ops: Mapping[int, RelOp] = {
        z3.Z3_OP_EQ: RelOp.EQ,
        z3.Z3_OP_LT: RelOp.LT,
        z3.Z3_OP_LE: RelOp.LE,
        z3.Z3_OP_GT: RelOp.GT,
        z3.Z3_OP_GE: RelOp.GE,
    }

    stack: list[tuple[Any, bool, bool]] = [(a, False, True) for a in reversed(remaining)]
    while stack:
        node, neg, top = stack.pop()
        kind = node.decl().kind()

        if kind == z3.Z3_OP_TRUE:
            if neg:
                atoms.append(_classify_atom(_poly_const(1), RelOp.EQ, is_top_level=top))
            continue
        if kind == z3.Z3_OP_FALSE:
            if not neg:
                atoms.append(_classify_atom(_poly_const(1), RelOp.EQ, is_top_level=top))
            continue
        if kind == z3.Z3_OP_NOT:
            stack.append((node.arg(0), not neg, top))
            continue
        if kind == z3.Z3_OP_AND:
            children = node.children()
            if neg:
                if not children:
                    atoms.append(_classify_atom(_poly_const(1), RelOp.EQ, is_top_level=top))
                    continue
                if len(children) > 1:
                    has_disjunction = True
                for ch in reversed(children):
                    stack.append((ch, True, False if len(children) > 1 else top))
            else:
                for ch in reversed(children):
                    stack.append((ch, False, top))
            continue
        if kind == z3.Z3_OP_OR:
            children = node.children()
            if not neg:
                if not children:
                    atoms.append(_classify_atom(_poly_const(1), RelOp.EQ, is_top_level=top))
                    continue
                if len(children) > 1:
                    has_disjunction = True
                for ch in reversed(children):
                    stack.append((ch, False, False if len(children) > 1 else top))
            else:
                for ch in reversed(children):
                    stack.append((ch, True, top))
            continue
        if kind == z3.Z3_OP_IMPLIES:
            a, b = node.children()
            if not neg:
                has_disjunction = True
                stack.append((b, False, False))
                stack.append((a, True, False))
            else:
                stack.append((b, True, top))
                stack.append((a, False, top))
            continue
        if kind == z3.Z3_OP_DISTINCT:
            children = node.children()
            if len(children) == 2:
                op = RelOp.EQ if neg else RelOp.NE
                lp = builder.build(children[0])
                rp = builder.build(children[1])
                diff = _poly_add(lp, rp, -1)
                if diff is None:
                    builder.poly_overflow = True
                    diff = _poly_atom(
                        OpaqueAtom(OpaqueKind.DIFF_OVERFLOW, node.sexpr(), _collect_ast_vars(node, z3), True)
                    )
                atoms.append(_classify_atom(diff, op, is_top_level=top))
            else:
                if neg:
                    has_disjunction = True
                pair_op = RelOp.EQ if neg else RelOp.NE
                for i in range(len(children)):
                    for j in range(i + 1, len(children)):
                        lp = builder.build(children[i])
                        rp = builder.build(children[j])
                        diff = _poly_add(lp, rp, -1)
                        if diff is None:
                            builder.poly_overflow = True
                            diff = _poly_atom(
                                OpaqueAtom(
                                    OpaqueKind.DIFF_OVERFLOW, node.sexpr(), _collect_ast_vars(node, z3), True
                                )
                            )
                        atoms.append(_classify_atom(diff, pair_op, is_top_level=(top and not neg)))
            continue
        if kind in rel_ops:
            lhs, rhs = node.children()
            if kind == z3.Z3_OP_EQ and z3.is_bool(lhs):
                has_disjunction = True
                stack.append((lhs, False, False))
                stack.append((rhs, False, False))
                continue
            op = _NEGATE_OP[rel_ops[kind]] if neg else rel_ops[kind]
            lp = builder.build(lhs)
            rp = builder.build(rhs)
            diff = _poly_add(lp, rp, -1)
            if diff is None:
                builder.poly_overflow = True
                diff = _poly_atom(
                    OpaqueAtom(OpaqueKind.DIFF_OVERFLOW, node.sexpr(), _collect_ast_vars(node, z3), True)
                )
            atoms.append(_classify_atom(diff, op, is_top_level=top))
            continue

        unknown_bool_ops = True

    if unknown_bool_ops or builder.poly_overflow:
        reason = "unknown boolean operator" if unknown_bool_ops else "polynomial expansion overflow"
        return StratifiedDecomposition(
            status=StratifiedStatus.OUTSIDE_FRAGMENT,
            has_disjunction=has_disjunction,
            mdo_vars=(),
            mdo_atoms=(),
            mdo_core=None,
            lia_components=(),
            reason=reason,
        )

    atoms = list(drop_trivial_nonneg_atoms(atoms))

    mdo_nl_atoms: list[AtomicCheck] = []
    additive_lia_atoms: list[AtomicCheck] = []
    pure_bound_atoms: list[AtomicCheck] = []
    mixed_nl_atoms: list[AtomicCheck] = []

    for atom in atoms:
        if atom.is_lia:
            if atom.is_pure_bound_or_cmp:
                pure_bound_atoms.append(atom)
            else:
                additive_lia_atoms.append(atom)
        elif atom.is_mdo:
            mdo_nl_atoms.append(atom)
        else:
            mixed_nl_atoms.append(atom)

    if mixed_nl_atoms:
        return StratifiedDecomposition(
            status=StratifiedStatus.OUTSIDE_FRAGMENT,
            has_disjunction=has_disjunction,
            mdo_vars=(),
            mdo_atoms=(),
            mdo_core=None,
            lia_components=(),
            reason=f"contains {len(mixed_nl_atoms)} mixed nonlinear atom(s)",
        )

    if not mdo_nl_atoms:
        lia_all = [*additive_lia_atoms, *pure_bound_atoms]
        lia_comps = _build_lia_components(lia_all, mdo_closure=set())
        return StratifiedDecomposition(
            status=StratifiedStatus.PURE_LIA,
            has_disjunction=has_disjunction,
            mdo_vars=(),
            mdo_atoms=(),
            mdo_core=None,
            lia_components=lia_comps,
        )

    # Close MDO variables under 2-variable pure bounds/comparisons.
    mdo_closure: set[VarAtom] = set()
    for atom in mdo_nl_atoms:
        mdo_closure.update(atom.variables)

    pair_adj: dict[VarAtom, set[VarAtom]] = defaultdict(set)
    for atom in pure_bound_atoms:
        if len(atom.variables) == 2:
            u, v = tuple(atom.variables)
            pair_adj[u].add(v)
            pair_adj[v].add(u)

    queue = list(mdo_closure)
    while queue:
        cur = queue.pop()
        for nxt in pair_adj.get(cur, ()):
            if nxt not in mdo_closure:
                mdo_closure.add(nxt)
                queue.append(nxt)

    if not additive_lia_atoms:
        core_atoms = [*mdo_nl_atoms, *pure_bound_atoms]
        all_core_vars = set(mdo_closure)
        for atom in pure_bound_atoms:
            all_core_vars.update(atom.variables)
        mdo_core: MdoConjunction | None = None
        if not has_disjunction:
            mdo_core, lower_reason = _lower_mdo_atoms_to_conjunction(core_atoms)
            if mdo_core is None:
                return StratifiedDecomposition(
                    status=StratifiedStatus.OUTSIDE_FRAGMENT,
                    has_disjunction=has_disjunction,
                    mdo_vars=(),
                    mdo_atoms=(),
                    mdo_core=None,
                    lia_components=(),
                    reason=lower_reason,
                )
        return StratifiedDecomposition(
            status=StratifiedStatus.PURE_MDO,
            has_disjunction=has_disjunction,
            mdo_vars=tuple(sorted(v.name for v in all_core_vars)),
            mdo_atoms=tuple(core_atoms),
            mdo_core=mdo_core,
            lia_components=(),
        )

    # Partition pure bounds: bounds wholly in `mdo_closure` stay in the MDO core; bounds
    # outside `mdo_closure` attach to LIA components when transitively connected to additive atoms.
    mdo_bound_atoms: list[AtomicCheck] = []
    non_mdo_bound_atoms: list[AtomicCheck] = []
    for atom in pure_bound_atoms:
        if atom.variables.issubset(mdo_closure):
            mdo_bound_atoms.append(atom)
        else:
            non_mdo_bound_atoms.append(atom)

    # Reachability from additive LIA private variables across `non_mdo_bound_atoms`.
    lia_private_vars: set[VarAtom] = set()
    for atom in additive_lia_atoms:
        lia_private_vars.update(atom.variables - mdo_closure)

    non_mdo_var_to_bounds: dict[VarAtom, list[int]] = defaultdict(list)
    for b_idx, atom in enumerate(non_mdo_bound_atoms):
        for v in atom.variables:
            non_mdo_var_to_bounds[v].append(b_idx)

    attached_bound_indices: set[int] = set()
    v_queue = list(lia_private_vars)
    seen_vars = set(lia_private_vars)
    while v_queue:
        cur = v_queue.pop()
        for b_idx in non_mdo_var_to_bounds.get(cur, ()):
            if b_idx not in attached_bound_indices:
                attached_bound_indices.add(b_idx)
                for nb in non_mdo_bound_atoms[b_idx].variables:
                    if nb not in seen_vars:
                        seen_vars.add(nb)
                        v_queue.append(nb)

    lia_side_atoms: list[AtomicCheck] = list(additive_lia_atoms)
    for b_idx, atom in enumerate(non_mdo_bound_atoms):
        if b_idx in attached_bound_indices:
            lia_side_atoms.append(atom)
        else:
            mdo_bound_atoms.append(atom)

    lia_components = _build_lia_components(lia_side_atoms, mdo_closure)
    core_atoms = [*mdo_nl_atoms, *mdo_bound_atoms]
    all_mdo_vars = set(mdo_closure)
    for atom in mdo_bound_atoms:
        all_mdo_vars.update(atom.variables)

    cyclic_comps = [comp for comp in lia_components if not comp.is_single_interface]
    if cyclic_comps:
        worst = cyclic_comps[0]
        return StratifiedDecomposition(
            status=StratifiedStatus.NON_STRATIFIED_CYCLIC,
            has_disjunction=has_disjunction,
            mdo_vars=tuple(sorted(v.name for v in all_mdo_vars)),
            mdo_atoms=tuple(core_atoms),
            mdo_core=None,
            lia_components=lia_components,
            reason=f"LIA component touches {len(worst.interface_vars)} MDO variables: {worst.interface_vars}",
        )

    any_interface = any(len(comp.interface_vars) == 1 for comp in lia_components)
    status = (
        StratifiedStatus.STRATIFIED_SINGLE_INTERFACE
        if any_interface
        else StratifiedStatus.STRATIFIED_DECOUPLED
    )
    mdo_core = None
    if not has_disjunction:
        mdo_core, lower_reason = _lower_mdo_atoms_to_conjunction(core_atoms)
        if mdo_core is None:
            return StratifiedDecomposition(
                status=StratifiedStatus.OUTSIDE_FRAGMENT,
                has_disjunction=has_disjunction,
                mdo_vars=(),
                mdo_atoms=(),
                mdo_core=None,
                lia_components=(),
                reason=lower_reason,
            )
    return StratifiedDecomposition(
        status=status,
        has_disjunction=has_disjunction,
        mdo_vars=tuple(sorted(v.name for v in all_mdo_vars)),
        mdo_atoms=tuple(core_atoms),
        mdo_core=mdo_core,
        lia_components=lia_components,
    )


def _build_lia_components(
    lia_atoms: Sequence[AtomicCheck],
    mdo_closure: set[VarAtom],
) -> tuple[LiaComponent, ...]:
    """Group LIA-side `AtomicCheck` predicates into connected components by shared variables.

    Args:
        lia_atoms: Sequence of LIA-side atomic predicates.
        mdo_closure: Set of `VarAtom`s belonging to the `QF_MDO` variable closure.

    Returns:
        Deterministically sorted tuple of `LiaComponent` objects.
    """
    var_to_atoms: dict[VarAtom, list[int]] = defaultdict(list)
    for idx, atom in enumerate(lia_atoms):
        for v in atom.variables:
            var_to_atoms[v].append(idx)

    visited: set[int] = set()
    components: list[LiaComponent] = []
    for start in range(len(lia_atoms)):
        if start in visited:
            continue
        comp_indices: list[int] = []
        comp_vars: set[VarAtom] = set()
        stack = [start]
        visited.add(start)
        while stack:
            ci = stack.pop()
            comp_indices.append(ci)
            for v in lia_atoms[ci].variables:
                comp_vars.add(v)
                for nb in var_to_atoms[v]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        comp_indices.sort()
        iface = tuple(sorted(v.name for v in (comp_vars & mdo_closure)))
        priv = tuple(sorted(v.name for v in (comp_vars - mdo_closure)))
        components.append(
            LiaComponent(
                interface_vars=iface,
                private_vars=priv,
                atoms=tuple(lia_atoms[i] for i in comp_indices),
            )
        )

    components.sort(key=lambda c: (c.interface_vars, c.private_vars, len(c.atoms)))
    return tuple(components)


def compute_generator_moduli(
    variables: Sequence[str],
    generators: Sequence[Sequence[int]],
    unit_constraints: Sequence[UnitGroupConstraint],
    forbidden_moduli: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Compute exact generator moduli `M_j = lcm(M_j^{forbid}, M_j^{unit})` for Lemma 2F.1.

    For each generator `g_j`, `M_j` combines its prime-level forbidden modulus `M_j^{forbid}`
    with `p**k` for every unit-group constraint `(var, p, k, u, e)` where `g_j[var] > 0`.

    Args:
        variables: Ordered sequence of variable names `(x_1, ..., x_m)`.
        generators: Sequence of `s` non-negative integer Hilbert basis vectors, each of length `m`.
        unit_constraints: Sequence of `UnitGroupConstraint`s on variables in `variables`.
        forbidden_moduli: Optional sequence of `s` positive forbidden moduli `M_j^{forbid}`
            (defaults to all `1`s).

    Returns:
        Tuple `(M_1, ..., M_s)` of positive integer generator moduli.

    Raises:
        ValueError: If lengths mismatch, any generator entry is negative, any forbidden
            modulus is `< 1`, or any constraint references an unknown variable.
    """
    m = len(variables)
    s = len(generators)
    var_index = {name: idx for idx, name in enumerate(variables)}
    if len(var_index) != m:
        raise ValueError(f"Duplicate variable names in variables={variables}")
    if forbidden_moduli is None:
        moduli = [1] * s
    else:
        if len(forbidden_moduli) != s:
            raise ValueError(f"Length mismatch: {len(forbidden_moduli)} forbidden_moduli vs {s} generators")
        if any(mod < 1 for mod in forbidden_moduli):
            raise ValueError(f"Forbidden moduli must be >= 1, got {forbidden_moduli}")
        moduli = list(forbidden_moduli)

    for j, gen in enumerate(generators):
        if len(gen) != m:
            raise ValueError(f"Generator {j} has length {len(gen)}, expected {m}")
        if any(entry < 0 for entry in gen):
            raise ValueError(f"Generator {j} must be entrywise non-negative, got {gen}")

    for uc in unit_constraints:
        if uc.var not in var_index:
            raise ValueError(f"UnitGroupConstraint variable {uc.var!r} not in {variables}")
        v_idx = var_index[uc.var]
        for j, gen in enumerate(generators):
            if gen[v_idx] > 0:
                moduli[j] = math.lcm(moduli[j], uc.modulus)

    return tuple(moduli)


def verify_unit_group_residues(
    variables: Sequence[str],
    generators: Sequence[Sequence[int]],
    base_x0: Mapping[str, int],
    unit_constraints: Sequence[UnitGroupConstraint],
    generator_moduli: Sequence[int],
    residues: Sequence[int],
) -> bool:
    """Verify a residue assignment `rho_j in (Z / M_j Z)*` against all unit-group constraints.

    Args:
        variables: Ordered sequence of variable names `(x_1, ..., x_m)`.
        generators: Sequence of `s` non-negative integer generator vectors of length `m`.
        base_x0: Positive integer base assignment `x^{(0)}` for every variable in `variables`.
        unit_constraints: Sequence of `UnitGroupConstraint`s to verify.
        generator_moduli: Positive integer moduli `(M_1, ..., M_s)`.
        residues: Candidate residue tuple `(rho_1, ..., rho_s)`.

    Returns:
        `True` iff every `gcd(rho_j, M_j) == 1`, every base variable has exact valuation
        `v_p(x_i^{(0)}) == pin_exponent`, and every unit-group congruence holds modulo `p**k`.

    Raises:
        ValueError: If sequence dimensions mismatch or `base_x0` contains non-positive values.
    """
    m = len(variables)
    s = len(generators)
    if len(generator_moduli) != s or len(residues) != s:
        raise ValueError(
            f"Generator length mismatch: s={s}, moduli={len(generator_moduli)}, residues={len(residues)}"
        )
    var_index = {name: idx for idx, name in enumerate(variables)}
    for name in variables:
        if base_x0[name] <= 0:
            raise ValueError(f"base_x0[{name!r}] must be >= 1, got {base_x0[name]}")
    for j, gen in enumerate(generators):
        if len(gen) != m:
            raise ValueError(f"Generator {j} has length {len(gen)}, expected {m}")
        if generator_moduli[j] < 1:
            raise ValueError(f"generator_moduli[{j}] must be >= 1, got {generator_moduli[j]}")
        if math.gcd(residues[j], generator_moduli[j]) != 1:
            return False

    for uc in unit_constraints:
        v_idx = var_index[uc.var]
        x0_val = base_x0[uc.var]
        if _v_p(x0_val, uc.prime) != uc.pin_exponent:
            return False
        mod = uc.modulus
        acc = (x0_val // (uc.prime**uc.pin_exponent)) % mod
        for j, gen in enumerate(generators):
            exp = gen[v_idx]
            if exp > 0:
                if generator_moduli[j] % mod != 0:
                    return False
                acc = (acc * pow(residues[j] % mod, exp, mod)) % mod
        if acc != uc.unit_residue:
            return False
    return True


def _units_mod_prime_power(prime: int, power: int) -> tuple[int, ...]:
    """Enumerate all canonical units in `(Z / prime**power Z)*` (returning `(1,)` when `power == 0`).

    Args:
        prime: Prime integer `p >= 2`.
        power: Non-negative exponent `c >= 0`.

    Returns:
        Sorted tuple of canonical unit residues (`(1,)` if `power == 0`, else all `1 <= u < p**c`
        not divisible by `prime`).
    """
    if power == 0:
        return (1,)
    mod = prime**power
    return tuple(u for u in range(1, mod) if u % prime != 0)


def _solve_prime_local_units(
    prime: int,
    p_powers: Sequence[int],
    active_constraints: Sequence[tuple[int, int, int, tuple[tuple[int, int], ...]]],
    max_solutions: int | None,
) -> list[tuple[int, ...]]:
    """Solve all unit-group constraints for a single prime `p` over `prod_j (Z / p^{c_j} Z)*`.

    Uses active-variable projection, constant-constraint checking, and backtracking with
    exact modular-inverse / invertible-root unit propagation whenever a constraint has a
    single unassigned generator whose exponent is coprime to `phi(p**k)`.

    Args:
        prime: Prime base `p >= 2`.
        p_powers: Sequence `(c_1, ..., c_s)` where generator `j` has `p`-part modulus `p^{c_j}`.
        active_constraints: Sequence of normalized prime-local equations
            `(power_k, mod_pk, target_ratio, ((gen_idx, exp), ...))` representing
            `prod (rho_j ** exp) == target_ratio (mod p**power_k)`.
        max_solutions: Maximum number of prime-local residue tuples to return, or `None` for all.

    Returns:
        List of valid tuples `(rho_{1,p}, ..., rho_{s,p})` with `rho_{j,p} in (Z / p^{c_j} Z)*`.
    """
    s = len(p_powers)
    p_mods = tuple(prime**c for c in p_powers)

    # Check constraints touching zero generators immediately.
    nontrivial: list[tuple[int, int, int, tuple[tuple[int, int], ...]]] = []
    active_set: set[int] = set()
    for power_k, mod_pk, target, terms in active_constraints:
        if not terms:
            if 1 % mod_pk != target % mod_pk:
                return []
            continue
        nontrivial.append((power_k, mod_pk, target, terms))
        for j, _ in terms:
            active_set.add(j)

    active_vars = sorted(active_set, key=lambda j: (p_powers[j], j))
    inactive_vars = [j for j in range(s) if j not in active_set]

    # Map each active variable to its incident constraints for instant incremental pruning.
    var_constraints: dict[int, list[int]] = {j: [] for j in active_vars}
    for c_idx, (_, _, _, terms) in enumerate(nontrivial):
        for j, _ in terms:
            var_constraints[j].append(c_idx)

    # Precompute unit domains and Euler totients for prime powers.
    domains: dict[int, tuple[int, ...]] = {j: _units_mod_prime_power(prime, p_powers[j]) for j in active_vars}
    phi_cache: dict[int, int] = {
        power_k: (prime ** (power_k - 1)) * (prime - 1) for power_k, _, _, _ in nontrivial
    }

    assignment: list[int | None] = [None] * s
    active_solutions: list[tuple[int, ...]] = []
    limit_active = max_solutions

    def is_consistent_and_deduce(
        assigned_vars: list[int],
    ) -> tuple[bool, list[tuple[int, int]]]:
        """Verify all complete constraints and deduce forced values for invertible 1-unassigned constraints.

        Args:
            assigned_vars: List of generator indices recently assigned (used to focus propagation).

        Returns:
            Pair `(ok, forced)` where `ok` is `False` on contradiction and `forced` lists
            `(gen_idx, forced_value)` assignments deduced at the full modulus `p^{c_j}`.
        """
        forced: list[tuple[int, int]] = []
        checked: set[int] = set()
        for var_j in assigned_vars:
            for c_idx in var_constraints[var_j]:
                if c_idx in checked:
                    continue
                checked.add(c_idx)
                power_k, mod_pk, target, terms = nontrivial[c_idx]
                prod = 1
                unassigned: list[tuple[int, int]] = []
                for j, exp in terms:
                    val = assignment[j]
                    if val is None:
                        unassigned.append((j, exp))
                    else:
                        prod = (prod * pow(val % mod_pk, exp, mod_pk)) % mod_pk
                if not unassigned:
                    if prod != target:
                        return (False, [])
                elif len(unassigned) == 1:
                    uj, uexp = unassigned[0]
                    # Only force a unique residue when `mod_pk == p_mods[uj]` and `gcd(uexp, phi) == 1`.
                    phi_pk = phi_cache[power_k]
                    if mod_pk == p_mods[uj] and math.gcd(uexp, phi_pk) == 1:
                        rhs = (target * pow(prod, -1, mod_pk)) % mod_pk
                        inv_exp = pow(uexp, -1, phi_pk)
                        deduced = pow(rhs, inv_exp, mod_pk)
                        if deduced == 0 or deduced % prime == 0:
                            return (False, [])
                        forced.append((uj, deduced))
        return (True, forced)

    def backtrack() -> None:
        """Recursively assign remaining active generators with unit-group propagation."""
        if limit_active is not None and len(active_solutions) >= limit_active:
            return
        remaining_vars = [j for j in active_vars if assignment[j] is None]
        if not remaining_vars:
            # Verify every constraint explicitly at leaf.
            for _, mod_pk, target, terms in nontrivial:
                prod = 1
                for j, exp in terms:
                    val = assignment[j]
                    assert val is not None
                    prod = (prod * pow(val % mod_pk, exp, mod_pk)) % mod_pk
                if prod != target:
                    return
            active_solutions.append(tuple(val if val is not None else 1 for val in assignment))
            return

        # Choose the unassigned variable with smallest domain (tie-breaking by highest constraint degree).
        chosen = min(remaining_vars, key=lambda j: (len(domains[j]), -len(var_constraints[j]), j))
        for cand in domains[chosen]:
            if limit_active is not None and len(active_solutions) >= limit_active:
                return
            trail: list[int] = []
            assignment[chosen] = cand
            trail.append(chosen)
            ok = True
            frontier = [chosen]
            while ok and frontier:
                step_ok, forced = is_consistent_and_deduce(frontier)
                if not step_ok:
                    ok = False
                    break
                frontier = []
                for fj, fval in forced:
                    prev = assignment[fj]
                    if prev is None:
                        assignment[fj] = fval
                        trail.append(fj)
                        frontier.append(fj)
                    elif prev != fval:
                        ok = False
                        break
            if ok:
                backtrack()
            for tj in trail:
                assignment[tj] = None

    # Seed any single-variable full-modulus constraints before branching.
    seed_ok = True
    seed_trail: list[int] = []
    for power_k, mod_pk, target, terms in nontrivial:
        if len(terms) == 1:
            uj, uexp = terms[0]
            phi_pk = phi_cache[power_k]
            if mod_pk == p_mods[uj] and math.gcd(uexp, phi_pk) == 1:
                inv_exp = pow(uexp, -1, phi_pk)
                deduced = pow(target, inv_exp, mod_pk)
                prev = assignment[uj]
                if prev is None:
                    assignment[uj] = deduced
                    seed_trail.append(uj)
                elif prev != deduced:
                    seed_ok = False
                    break

    if seed_ok:
        if seed_trail:
            ok, _ = is_consistent_and_deduce(seed_trail)
            if ok:
                backtrack()
        else:
            backtrack()

    if not active_solutions:
        return []
    if not inactive_vars or (max_solutions is not None and max_solutions == 1):
        return active_solutions[:max_solutions] if max_solutions is not None else active_solutions

    # Expand inactive generator domains (only when enumerating > 1 solutions).
    expanded: list[tuple[int, ...]] = []
    inactive_domains = [(j, _units_mod_prime_power(prime, p_powers[j])) for j in inactive_vars]

    def fill_inactive(idx: int, buf: list[int]) -> None:
        """Fill inactive generator residues for full enumeration.

        Args:
            idx: Current position inside `inactive_domains`.
            buf: Mutable residue tuple buffer being populated in place.
        """
        if max_solutions is not None and len(expanded) >= max_solutions:
            return
        if idx == len(inactive_domains):
            expanded.append(tuple(buf))
            return
        j_var, dom = inactive_domains[idx]
        for val in dom:
            if max_solutions is not None and len(expanded) >= max_solutions:
                return
            buf[j_var] = val
            fill_inactive(idx + 1, buf)

    for base_sol in active_solutions:
        fill_inactive(0, list(base_sol))
        if max_solutions is not None and len(expanded) >= max_solutions:
            break
    return expanded


@dataclass(frozen=True)
class UnitGroupSolution:
    """Result of solving unit-group congruences over `prod_j (Z / M_j Z)*` (Lemma 2F.1).

    Attributes:
        status: `UnitGroupStatus.SAT` if at least one valid residue tuple exists, else `UNSAT`.
        generator_moduli: Exact generator moduli `(M_1, ..., M_s)` with `M_j = lcm(M_j^{forbid}, M_j^{unit})`.
        residues: First canonical valid residue tuple `(rho_1, ..., rho_s)` (`1 <= rho_j <= M_j`,
            `gcd(rho_j, M_j) == 1`) when `SAT`, else `None`.
        all_solutions: Tuple of all collected valid residue tuples (up to `max_solutions`).
        reason: Diagnostic explanation when `status is UnitGroupStatus.UNSAT`.
    """

    status: UnitGroupStatus
    generator_moduli: tuple[int, ...]
    residues: tuple[int, ...] | None
    all_solutions: tuple[tuple[int, ...], ...]
    reason: str = ""


def solve_unit_group_residues(
    variables: Sequence[str],
    generators: Sequence[Sequence[int]],
    base_x0: Mapping[str, int],
    unit_constraints: Sequence[UnitGroupConstraint],
    forbidden_moduli: Sequence[int] | None = None,
    max_solutions: int | None = 1,
) -> UnitGroupSolution:
    """Solve finite multiplicative residue assignments `rho_j in (Z / M_j Z)*` (Lemma 2F.1).

    Decomposes `prod_j (Z / M_j Z)*` prime-by-prime via CRT, solves each prime's unit-group
    congruences independently with modular-inverse propagation, recombines valid tuples via CRT,
    and explicitly verifies every returned solution against `verify_unit_group_residues`.

    Args:
        variables: Ordered sequence of variable names `(x_1, ..., x_m)`.
        generators: Sequence of `s` non-negative integer Hilbert basis vectors, each of length `m`.
        base_x0: Positive integer base assignment `x^{(0)}` mapping each variable name to `>= 1`.
        unit_constraints: Sequence of `UnitGroupConstraint`s produced by CRT decomposition.
        forbidden_moduli: Optional sequence of `s` positive forbidden moduli `M_j^{forbid}`
            (defaults to all `1`s).
        max_solutions: Maximum number of residue tuples to collect (`1` by default, or `None`
            to enumerate all valid residue tuples in `prod_j (Z / M_j Z)*`).

    Returns:
        A verified `UnitGroupSolution` with status `SAT` or `UNSAT`.

    Raises:
        ValueError: If inputs fail dimension/positivity checks or `max_solutions < 1`.
        AssertionError: If a constructed solution ever fails `verify_unit_group_residues`.
    """
    if max_solutions is not None and max_solutions < 1:
        raise ValueError(f"max_solutions must be >= 1 or None, got {max_solutions}")
    gen_moduli = compute_generator_moduli(variables, generators, unit_constraints, forbidden_moduli)
    var_index = {name: idx for idx, name in enumerate(variables)}
    for name in variables:
        if base_x0[name] <= 0:
            raise ValueError(f"base_x0[{name!r}] must be >= 1, got {base_x0[name]}")

    # Check exact base valuations upfront (required by Lemma 2F.1 from S_p).
    for uc in unit_constraints:
        actual_vp = _v_p(base_x0[uc.var], uc.prime)
        if actual_vp != uc.pin_exponent:
            return UnitGroupSolution(
                status=UnitGroupStatus.UNSAT,
                generator_moduli=gen_moduli,
                residues=None,
                all_solutions=(),
                reason=(
                    f"base_x0[{uc.var!r}] has v_{uc.prime}={actual_vp}, expected pin_exponent={uc.pin_exponent}"
                ),
            )

    s = len(generators)
    if s == 0:
        if all(uc.eval_positive(base_x0) for uc in unit_constraints):
            return UnitGroupSolution(
                status=UnitGroupStatus.SAT,
                generator_moduli=(),
                residues=(),
                all_solutions=((),),
            )
        return UnitGroupSolution(
            status=UnitGroupStatus.UNSAT,
            generator_moduli=(),
            residues=None,
            all_solutions=(),
            reason="base_x0 fails unit-group constraints with zero generators",
        )

    # Collect all primes dividing any M_j or appearing in any unit-group constraint.
    primes: set[int] = set()
    for mod in gen_moduli:
        if mod > 1:
            primes.update(_factorize_int(mod).keys())
    for uc in unit_constraints:
        primes.add(uc.prime)

    if not primes:
        trivial = (1,) * s
        assert verify_unit_group_residues(variables, generators, base_x0, unit_constraints, gen_moduli, trivial)
        return UnitGroupSolution(
            status=UnitGroupStatus.SAT,
            generator_moduli=gen_moduli,
            residues=trivial,
            all_solutions=(trivial,),
        )

    per_prime_solutions: list[tuple[int, tuple[int, ...], list[tuple[int, ...]]]] = []
    for p in sorted(primes):
        p_powers = tuple(_v_p(mod, p) for mod in gen_moduli)
        p_mods = tuple(p**c for c in p_powers)
        p_eqs: list[tuple[int, int, int, tuple[tuple[int, int], ...]]] = []
        for uc in unit_constraints:
            if uc.prime != p:
                continue
            v_idx = var_index[uc.var]
            mod_pk = uc.modulus
            x0_unit = (base_x0[uc.var] // (p**uc.pin_exponent)) % mod_pk
            target = (uc.unit_residue * pow(x0_unit, -1, mod_pk)) % mod_pk
            terms = tuple((j, generators[j][v_idx]) for j in range(s) if generators[j][v_idx] > 0)
            p_eqs.append((uc.power, mod_pk, target, terms))
        sols_p = _solve_prime_local_units(p, p_powers, p_eqs, max_solutions)
        if not sols_p:
            return UnitGroupSolution(
                status=UnitGroupStatus.UNSAT,
                generator_moduli=gen_moduli,
                residues=None,
                all_solutions=(),
                reason=f"no unit-group residue solution modulo powers of prime {p}",
            )
        per_prime_solutions.append((p, p_mods, sols_p))

    # Combine prime-local residue tuples via CRT up to `max_solutions`.
    combined: list[tuple[int, ...]] = []

    def combine_primes(p_idx: int, cur_res: list[int], cur_mod: list[int]) -> None:
        """Cartesian-combine prime-local residue tuples via CRT up to `max_solutions`.

        Args:
            p_idx: Index into `per_prime_solutions`.
            cur_res: Current partial residues modulo `cur_mod` for each generator.
            cur_mod: Current partial moduli (coprime across primes) for each generator.
        """
        if max_solutions is not None and len(combined) >= max_solutions:
            return
        if p_idx == len(per_prime_solutions):
            sol = tuple(_canonical_residue(r, m) for r, m in zip(cur_res, gen_moduli, strict=True))
            assert verify_unit_group_residues(variables, generators, base_x0, unit_constraints, gen_moduli, sol)
            combined.append(sol)
            return
        _, p_mods, sols_p = per_prime_solutions[p_idx]
        for sol_p in sols_p:
            if max_solutions is not None and len(combined) >= max_solutions:
                return
            next_res: list[int] = []
            next_mod: list[int] = []
            for j in range(s):
                merged = _crt_pair(cur_res[j], cur_mod[j], sol_p[j], p_mods[j])
                assert merged is not None
                next_res.append(merged[0])
                next_mod.append(merged[1])
            combine_primes(p_idx + 1, next_res, next_mod)

    combine_primes(0, [0] * s, [1] * s)
    return UnitGroupSolution(
        status=UnitGroupStatus.SAT,
        generator_moduli=gen_moduli,
        residues=combined[0],
        all_solutions=tuple(combined),
    )


@dataclass(frozen=True)
class CongruenceRoundingWitness:
    """Exact integer witness constructed by Lemma 2F.2 (Generalized Coprime-Residue Rounding).

    Attributes:
        k_shift: Elementary recession-ray shift factor `K = max(1, W * max_k (d_k * (B_k + 1)))`.
        max_slack_inv: Tight per-row slack denominator bound `max_k (d_k * (B_k + 1))`.
        modulus_weight: Maximum positive-coefficient modulus weight `W`.
        moduli: Positive integer generator moduli `(M_1, ..., M_s)`.
        target_residues: Canonical target residues `(rho_1, ..., rho_s)` (`1 <= rho_j <= M_j`).
        m_values: Verified positive integers `(m_1, ..., m_s)` satisfying `m_j >= 2`,
            `gcd(m_j, M_j) == 1`, `m_j % M_j == target_residues[j] % M_j`, and
            `sum_j alpha_{kj} * log(m_j) < log(r_k)` for every inequality row `k`.
    """

    k_shift: int
    max_slack_inv: int
    modulus_weight: int
    moduli: tuple[int, ...]
    target_residues: tuple[int, ...]
    m_values: tuple[int, ...]


def compute_congruence_rounding_witness(
    alpha: Sequence[Sequence[int]],
    log_rhs: Sequence[LogRational],
    interior: Sequence[LogRational],
    ray: Sequence[int],
    moduli: Sequence[int],
    target_residues: Sequence[int],
) -> CongruenceRoundingWitness:
    """Construct and verify an exact target-residue integer witness via Lemma 2F.2.

    Generalizes Lemma 3.2 (`compute_rounding_witness`) from `m_j == 1 (mod M_j)` to any
    coprime target residue class `m_j == target_residues[j] (mod M_j)` (`gcd(rho_j, M_j) == 1`).
    Computes `K = max(1, W * max_k (d_k * (B_k + 1)))` and picks the unique integer
    `m_j in [u_j, u_j + M_j - 1]` with `m_j == target_residues[j] (mod M_j)`, where
    `u_j = ceil(K^{r_j} * exp(lambda*_j))`.

    Args:
        alpha: Integer inequality matrix of shape `(num_rows, s)`.
        log_rhs: Sequence of `num_rows` exact `LogRational` right-hand sides `log(r_k)`.
        interior: Strictly positive rational-log point `lambda*` of length `s`.
        ray: Strictly positive integer recession ray `r` of length `s` with `alpha_k . r <= 0`.
        moduli: Positive integer generator moduli `(M_1, ..., M_s)`.
        target_residues: Integer target residues `(rho_1, ..., rho_s)` satisfying
            `gcd(target_residues[j], moduli[j]) == 1` for every `j`.

    Returns:
        A verified `CongruenceRoundingWitness` satisfying exact target congruences,
        coprimality, `m_j >= 2`, and `verify_log_inequality` for every row.

    Raises:
        ValueError: If dimensions mismatch, any target residue is not coprime to its modulus,
            or any hypothesis of Lemma 2F.2 fails.
        AssertionError: If the constructed witness ever fails exact big-integer verification.
    """
    s = len(interior)
    if s == 0:
        raise ValueError("Expected at least one coordinate in interior point")
    if len(ray) != s or len(moduli) != s or len(target_residues) != s:
        raise ValueError(
            f"Coordinate length mismatch: interior={s}, ray={len(ray)}, "
            f"moduli={len(moduli)}, target_residues={len(target_residues)}"
        )
    if len(alpha) != len(log_rhs):
        raise ValueError(f"Row count mismatch: alpha={len(alpha)}, log_rhs={len(log_rhs)}")

    canonical_targets: list[int] = []
    for j in range(s):
        if interior[j].sign() <= 0:
            raise ValueError(f"Interior coordinate {j} must be strictly positive")
        if ray[j] < 1:
            raise ValueError(f"Recession ray coordinate {j} must be >= 1, got {ray[j]}")
        if moduli[j] < 1:
            raise ValueError(f"Modulus {j} must be >= 1, got {moduli[j]}")
        if math.gcd(target_residues[j], moduli[j]) != 1:
            raise ValueError(
                f"Target residue {target_residues[j]} at coordinate {j} is not coprime to modulus {moduli[j]}"
            )
        canonical_targets.append(_canonical_residue(target_residues[j], moduli[j]))

    slacks: list[LogRational] = []
    for k, (row, rhs) in enumerate(zip(alpha, log_rhs, strict=True)):
        if len(row) != s:
            raise ValueError(f"Row {k} has length {len(row)}, expected {s}")
        ray_dot = sum(a * r for a, r in zip(row, ray, strict=True))
        if ray_dot > 0:
            raise ValueError(f"Row {k} violates recession condition alpha_k . r <= 0 (got {ray_dot})")
        dot = LogRational.zero()
        for a, lam in zip(row, interior, strict=True):
            if a != 0:
                dot = dot + lam.scale(a)
        eps = rhs - dot
        if eps.sign() <= 0:
            raise ValueError(f"Row {k} is not strictly satisfied by interior point")
        slacks.append(eps)

    max_slack_inv = 0
    for eps in slacks:
        _, b_k, d_k = eps.as_root_ratio()
        max_slack_inv = max(max_slack_inv, d_k * (b_k + 1))

    modulus_weight = 0
    for row in alpha:
        row_w = sum(a * m_mod for a, m_mod in zip(row, moduli, strict=True) if a > 0)
        modulus_weight = max(modulus_weight, row_w)

    k_shift = max(1, modulus_weight * max_slack_inv)

    m_values: list[int] = []
    for j in range(s):
        n_j, q_j, d_j = interior[j].as_root_ratio()
        scaled_num = (k_shift ** (ray[j] * d_j)) * n_j
        u_j = _iroot_ceil(scaled_num, q_j, d_j)
        mod_j = moduli[j]
        rho_j = canonical_targets[j]
        offset = (rho_j - u_j) % mod_j
        m_j = u_j + offset
        assert m_j >= 2
        assert math.gcd(m_j, mod_j) == 1
        assert m_j % mod_j == target_residues[j] % mod_j
        m_values.append(m_j)

    m_tuple = tuple(m_values)
    for row, rhs in zip(alpha, log_rhs, strict=True):
        assert verify_log_inequality(row, m_tuple, rhs)

    return CongruenceRoundingWitness(
        k_shift=k_shift,
        max_slack_inv=max_slack_inv,
        modulus_weight=modulus_weight,
        moduli=tuple(moduli),
        target_residues=tuple(canonical_targets),
        m_values=m_tuple,
    )

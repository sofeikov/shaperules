"""Executable IR, exact rational-log arithmetic, certified polynomial factorizer, and witness rounding for `QF_MDO`.

Implements the formal mathematical objects specified in `experimental/tensor_nia/qf-mdo-spec.md`:

- `LogRational`: Exact ordered Q-vector space `span_Q{log p : p prime}` with big-integer
  sign testing and integer root bounds (`floor_exp`, `ceil_exp`). No sign or bound depends on floats: a float only
  picks the start of a root, and exact rounds correct any start.
- `MonomialTerm`, `MdoComparison`, `MdoDivisibility`, `MdoConjunction`, `lower_to_mdo_ir`:
  Canonical `QF_MDO` intermediate representation, Phase 0 zero/positivity propagation, and
  prime-power divisibility/non-divisibility decomposition.
- `FactoredPoly`, `factor_polynomial`, `expand_factored`, `dominance_constraints_for_factor`:
  Certified polynomial factorization (Rules F1, F2, F3) and sound Dominance Lemma constraints.
- `RoundingWitness`, `compute_rounding_witness`: Exact Lemma 3.2 coprime-residue witness
  construction and big-integer verification.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Any

from experimental.tensor_nia.smt_classifier import (
    _FLIP_OP,
    _NEGATE_OP,
    Atom,
    AtomicCheck,
    ModAtom,
    Monomial,
    Poly,
    RelOp,
    VarAtom,
    _atom_sort_key,
    _classify_atom,
    _extract_product_splits,
    _is_linear_poly,
    _is_pure_var_mono,
    _is_pure_var_poly,
    _poly_add,
    _poly_const,
    _poly_mul,
    _poly_thaw,
    _PolyBuilder,
    drop_trivial_nonneg_atoms,
)


class SignClass(StrEnum):
    """Sign classification of a non-negative integer variable during Phase 0 propagation."""

    ZERO = "zero"
    POSITIVE = "positive"
    UNKNOWN = "unknown"


class MdoLiteralKind(StrEnum):
    """Discriminant tag for canonical `QF_MDO` atomic literals."""

    COMPARISON = "comparison"
    DIVISIBILITY = "divisibility"


class FactorRule(StrEnum):
    """Algebraic factorization rule applied by `factor_polynomial`."""

    MONOMIAL_GCD = "monomial_gcd"
    BILINEAR_2VAR = "bilinear_2var"
    SYMMETRIC_QUAD_DIFF = "symmetric_quad_diff"
    IRREDUCIBLE = "irreducible"


class LoweringStatus(StrEnum):
    """Outcome of lowering a Z3 assertion sequence into a conjunctive `QF_MDO` IR."""

    LOWERED = "lowered"
    CONTAINS_DISJUNCTION = "contains_disjunction"
    OUTSIDE_FRAGMENT = "outside_fragment"


_SMALL_PRIMES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_MR_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
# Smallest strong pseudoprime to all 12 prime bases in `_MR_BASES` (Sorenson & Webster 2015, OEIS A014233):
# 318665857834031151167461 = 399165290221 * 798330580441.
_MR_DETERMINISTIC_LIMIT: int = 318_665_857_834_031_151_167_461
# Longest root, in bits, whose Newton iteration starts from a floating-point logarithm.
_FLOAT_ROOT_BITS: int = 40


def _is_prime(n: int) -> bool:
    """Test whether an integer `n` is prime using deterministic Miller-Rabin bases.

    The 12 prime bases `(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)` are proved
    deterministic for every `n < 318_665_857_834_031_151_167_461` (`_MR_DETERMINISTIC_LIMIT`).
    Composites at or above that bound that fail a base return `False` so factorization can
    still split them; only an unproved probable prime `>= _MR_DETERMINISTIC_LIMIT` raises
    `ValueError`.

    Args:
        n: Integer to test for primality.

    Returns:
        `True` if `n` is a proved prime `2 <= n < _MR_DETERMINISTIC_LIMIT`, `False` if
        `n < 2` or a composite witness is found.

    Raises:
        ValueError: If `n >= _MR_DETERMINISTIC_LIMIT` and passes all 12 Miller-Rabin bases.
    """
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    if n >= _MR_DETERMINISTIC_LIMIT:
        raise ValueError(
            f"Deterministic Miller-Rabin primality test requires n < {_MR_DETERMINISTIC_LIMIT}, got {n}"
        )
    return True


def _pollard_rho_factor(n: int) -> int:
    """Find a nontrivial factor of an odd composite integer `n` via Brent's Pollard-rho.

    Args:
        n: Odd composite integer `n >= 9`.

    Returns:
        A proper divisor `d` satisfying `1 < d < n`.
    """
    if n % 2 == 0:
        return 2
    for c in range(1, n):
        y = 2
        r = 1
        q = 1
        g = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                step = min(128, r - k)
                for _ in range(step):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += step
            r *= 2
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if 1 < g < n:
            return g
    return n


def _factorize_int(n: int) -> dict[int, int]:
    """Compute the exact prime factorization of a positive integer `n`.

    Args:
        n: Positive integer to factor (`n >= 1`).

    Returns:
        Dictionary mapping each prime divisor `p` of `n` to its positive multiplicity `v_p(n)`.

    Raises:
        ValueError: If `n <= 0`, or if a cofactor `>= _MR_DETERMINISTIC_LIMIT` passes all
            12 deterministic Miller-Rabin bases.
    """
    if n <= 0:
        raise ValueError(f"Expected positive integer to factorize, got {n}")
    factors: dict[int, int] = {}
    rem = n

    for p in _SMALL_PRIMES:
        if rem % p == 0:
            exp = 0
            while rem % p == 0:
                rem //= p
                exp += 1
            factors[p] = exp

    # Trial division up to 1000 handles small moduli quickly without invoking Pollard-rho.
    d = 41
    step = 2
    while d * d <= rem and d <= 1000:
        if rem % d == 0:
            exp = 0
            while rem % d == 0:
                rem //= d
                exp += 1
            factors[d] = exp
        d += step
        step = 6 - step

    stack: list[int] = [rem] if rem > 1 else []
    while stack:
        cur = stack.pop()
        if cur <= 1:
            continue
        if _is_prime(cur):
            factors[cur] = factors.get(cur, 0) + 1
            continue
        div = _pollard_rho_factor(cur)
        if div == cur:
            # Deterministic trial fallback if Brent's cycle ever returns `cur`.
            f = 1003
            while f * f <= cur and cur % f != 0:
                f += 2
            div = f if cur % f == 0 else cur
        stack.append(div)
        stack.append(cur // div)

    return dict(sorted(factors.items()))


def _v_p(n: int, prime: int) -> int:
    """Return the `p`-adic valuation `v_p(n)` for positive integers `n` and `prime`.

    Args:
        n: Positive integer whose valuation is computed.
        prime: Prime base `>= 2`.

    Returns:
        Largest non-negative integer `k` such that `prime**k` divides `n`.

    Raises:
        ValueError: If `n <= 0` or `prime < 2`.
    """
    if n <= 0 or prime < 2:
        raise ValueError(f"Expected n > 0 and prime >= 2, got n={n}, prime={prime}")
    k = 0
    while n % prime == 0:
        n //= prime
        k += 1
    return k


def floor_root(value: int, degree: int) -> int:
    """Compute the integer part of a root by Newton's method.

    From `x >= 1` one round gives `y = ((degree - 1) * x + value // x**(degree - 1)) // degree`. The mean of
    `degree - 1` times `x` and once `value / x**(degree - 1)` is at least their geometric mean, the real root. So
    `y` is at least the integer part `r` of the root. When `x > r`, then `x` is above the real root, the quotient
    is below `x`, and `y < x`. So from any `x >= r` the rounds decrease, and they stop at `r` and nowhere else.

    The number of rounds stays small only when the start is close. For a degree of 10,000 a start at twice the
    root would need about 7,000 rounds, each with a power as long as `value`.

    Args:
        value: Non-negative integer.
        degree: Positive degree.

    Returns:
        Largest `r` with `r**degree <= value`.
    """
    if value < 2 or degree == 1:
        return value
    if degree >= value.bit_length():
        # 2**degree > value.
        return 1
    if degree == 2:
        return math.isqrt(value)
    length = value.bit_length() // degree
    if length <= _FLOAT_ROOT_BITS:
        # The start may have any error, because one round takes it to `r` or above. The margin of 2**-40 is more than
        # the rounding errors of the logarithm and the power, so in practice the start is at most 3 above the root.
        x = int(2 ** (math.log2(value) / degree) * (1 + 2**-40)) + 1
        x = ((degree - 1) * x + value // x ** (degree - 1)) // degree
    else:
        # With `s` the root of the leading digits, (s + 1)**degree > value / 2**(degree * cut), so the start is above
        # the root. It has a little more than half of the digits right, and one round finds the others.
        cut = max(1, (length - degree.bit_length()) // 2)
        x = (floor_root(value >> degree * cut, degree) + 1) << cut
    while True:
        y = ((degree - 1) * x + value // x ** (degree - 1)) // degree
        if y >= x:
            return x
        x = y


def ceil_root(value: int, degree: int) -> int:
    """Compute a root rounded up to an integer.

    Args:
        value: Non-negative integer.
        degree: Positive degree.

    Returns:
        Smallest `r >= 0` with `r**degree >= value`.
    """
    root = floor_root(value, degree)
    return root if root**degree == value else root + 1


def _iroot_floor(num: int, den: int, root: int) -> int:
    """Return the largest integer `u >= 0` satisfying `u**root * den <= num`.

    Args:
        num: Non-negative numerator integer.
        den: Positive denominator integer.
        root: Positive root degree.

    Returns:
        Exact integer floor of `(num / den)**(1 / root)`.

    Raises:
        ValueError: If `num < 0`, `den <= 0`, or `root <= 0`.
    """
    if num < 0 or den <= 0 or root <= 0:
        raise ValueError(f"Invalid root arguments: num={num}, den={den}, root={root}")
    # An integer power is at most num / den exactly when it is at most the integer part.
    return floor_root(num // den, root)


def _iroot_ceil(num: int, den: int, root: int) -> int:
    """Return the smallest integer `u >= 0` satisfying `u**root * den >= num`.

    Args:
        num: Non-negative numerator integer.
        den: Positive denominator integer.
        root: Positive root degree.

    Returns:
        Exact integer ceiling of `(num / den)**(1 / root)`.

    Raises:
        ValueError: If `num < 0`, `den <= 0`, or `root <= 0`.
    """
    if num < 0 or den <= 0 or root <= 0:
        raise ValueError(f"Invalid root arguments: num={num}, den={den}, root={root}")
    # An integer power is at least num / den exactly when it is at least the quotient rounded up.
    return ceil_root(-(-num // den), root)


def _eval_relop(lhs: int, op: RelOp, rhs: int) -> bool:
    """Evaluate an integer relational comparison `lhs op rhs`.

    Args:
        lhs: Left-hand integer value.
        op: Relational operator (`RelOp`).
        rhs: Right-hand integer value.

    Returns:
        Boolean truth value of `lhs op rhs`.
    """
    if op is RelOp.EQ:
        return lhs == rhs
    if op is RelOp.NE:
        return lhs != rhs
    if op is RelOp.LT:
        return lhs < rhs
    if op is RelOp.LE:
        return lhs <= rhs
    if op is RelOp.GT:
        return lhs > rhs
    return lhs >= rhs


@dataclass(frozen=True)
class LogRational:
    """Exact element `sum_p e_p * log(p)` of the ordered Q-vector space `Lambda_Q`.

    Represented canonically by a sorted tuple of `(prime, coeff)` pairs with nonzero
    `Fraction` coefficients. Because `{log p : p prime}` is Q-linearly independent by
    the Fundamental Theorem of Arithmetic, equality of `LogRational` values reduces to
    exact tuple equality, and ordering reduces to an exact big-integer power comparison.

    Attributes:
        exponents: Sorted tuple of `(prime, coeff)` pairs where each `prime` is a prime
            integer `>= 2` and each `coeff` is a nonzero `Fraction`.
    """

    exponents: tuple[tuple[int, Fraction], ...] = ()

    def __post_init__(self) -> None:
        """Validate canonical sorted, prime-keyed, nonzero-coefficient invariants.

        Raises:
            ValueError: If primes are not strictly increasing prime integers or any
                coefficient is zero.
        """
        prev = 1
        for p, coeff in self.exponents:
            if p <= prev or not _is_prime(p):
                raise ValueError(f"Exponents must be strictly increasing primes, got {self.exponents}")
            if coeff == 0:
                raise ValueError(f"Zero coefficient must be omitted for prime {p}")
            prev = p

    @classmethod
    def zero(cls) -> LogRational:
        """Return the additive identity `0 = log(1)`.

        Returns:
            The zero `LogRational`.
        """
        return cls(())

    @classmethod
    def from_int(cls, value: int) -> LogRational:
        """Construct `log(value)` for a positive integer `value`.

        Args:
            value: Positive integer (`value >= 1`).

        Returns:
            Exact `LogRational` equal to `log(value)`.

        Raises:
            ValueError: If `value <= 0`, or if factoring `value` encounters a probable
                prime cofactor `>= _MR_DETERMINISTIC_LIMIT`.
        """
        if value <= 0:
            raise ValueError(f"LogRational.from_int requires value > 0, got {value}")
        if value == 1:
            return cls.zero()
        facs = _factorize_int(value)
        return cls(tuple((p, Fraction(e)) for p, e in facs.items()))

    @classmethod
    def from_fraction(cls, value: Fraction) -> LogRational:
        """Construct `log(value)` for a positive rational number `value`.

        Args:
            value: Positive `Fraction` (`value > 0`).

        Returns:
            Exact `LogRational` equal to `log(value.numerator) - log(value.denominator)`.

        Raises:
            ValueError: If `value <= 0`.
        """
        if value <= 0:
            raise ValueError(f"LogRational.from_fraction requires value > 0, got {value}")
        return cls.from_int(value.numerator) - cls.from_int(value.denominator)

    @classmethod
    def from_prime_powers(cls, powers: Mapping[int, Fraction | int]) -> LogRational:
        """Construct a `LogRational` from a mapping of primes to rational exponents.

        Args:
            powers: Mapping `{p: e_p}` where each key `p` is prime and each value is an
                `int` or `Fraction`. Zero entries are dropped automatically.

        Returns:
            Canonical `LogRational` with sorted nonzero entries.

        Raises:
            ValueError: If any key with a nonzero coefficient is not prime.
        """
        items: list[tuple[int, Fraction]] = []
        for p, raw in sorted(powers.items()):
            coeff = Fraction(raw)
            if coeff == 0:
                continue
            if not _is_prime(p):
                raise ValueError(f"Expected prime key in LogRational, got {p}")
            items.append((p, coeff))
        return cls(tuple(items))

    def is_zero(self) -> bool:
        """Return whether this element equals `0` (`log(1)`).

        Returns:
            `True` when `self.exponents` is empty, `False` otherwise.
        """
        return not self.exponents

    def as_dict(self) -> dict[int, Fraction]:
        """Return a mutable copy of the prime-to-exponent mapping.

        Returns:
            Dictionary `{prime: coeff}` for all nonzero prime exponents.
        """
        return dict(self.exponents)

    def as_root_ratio(self) -> tuple[int, int, int]:
        """Express `self` as `(1 / denom_exp) * log(num / den)` with `gcd(num, den) == 1`.

        Returns:
            Three-tuple `(num, den, denom_exp)` of positive integers where `denom_exp`
            is the LCM of all exponent denominators and `self == (1/denom_exp)*log(num/den)`.
        """
        if not self.exponents:
            return (1, 1, 1)
        denom_exp = 1
        for _, coeff in self.exponents:
            denom_exp = math.lcm(denom_exp, coeff.denominator)
        num = 1
        den = 1
        for p, coeff in self.exponents:
            scaled = coeff * denom_exp
            assert scaled.denominator == 1
            k = scaled.numerator
            if k > 0:
                num *= p**k
            else:
                den *= p ** (-k)
        return (num, den, denom_exp)

    def sign(self) -> int:
        """Compute the exact sign (`-1`, `0`, or `+1`) of this element without floating point.

        Returns:
            `-1` if `self < 0`, `0` if `self == 0`, or `+1` if `self > 0`.
        """
        if not self.exponents:
            return 0
        num, den, _ = self.as_root_ratio()
        if num > den:
            return 1
        if num < den:
            return -1
        return 0

    def floor_exp(self) -> int:
        """Compute the exact integer floor `floor(exp(self))`.

        Returns:
            Largest integer `u >= 0` such that `log(u) <= self` (or `0` when `self < 0`).
        """
        num, den, denom_exp = self.as_root_ratio()
        return _iroot_floor(num, den, denom_exp)

    def ceil_exp(self) -> int:
        """Compute the exact integer ceiling `ceil(exp(self))`.

        Returns:
            Smallest integer `u >= 1` such that `log(u) >= self`.
        """
        num, den, denom_exp = self.as_root_ratio()
        return _iroot_ceil(num, den, denom_exp)

    def scale(self, factor: Fraction | int) -> LogRational:
        """Multiply this element by a rational scalar `factor`.

        Args:
            factor: Exact `int` or `Fraction` multiplier.

        Returns:
            Scaled `LogRational` equal to `factor * self`.
        """
        fac = Fraction(factor)
        if fac == 0 or not self.exponents:
            return LogRational.zero()
        return LogRational(tuple((p, c * fac) for p, c in self.exponents))

    def to_float(self) -> float:
        """Return a floating-point approximation for display or diagnostics only.

        Returns:
            Approximate float value `sum_p float(e_p) * math.log(p)`.
        """
        return sum(float(c) * math.log(p) for p, c in self.exponents)

    def __neg__(self) -> LogRational:
        """Return the additive inverse `-self`.

        Returns:
            Negated `LogRational`.
        """
        return LogRational(tuple((p, -c) for p, c in self.exponents))

    def __add__(self, other: object) -> LogRational:
        """Return the exact sum `self + other`.

        Args:
            other: Another `LogRational` addend.

        Returns:
            Exact `LogRational` sum, or `NotImplemented` for incompatible types.
        """
        if not isinstance(other, LogRational):
            return NotImplemented
        merged: dict[int, Fraction] = dict(self.exponents)
        for p, c in other.exponents:
            nv = merged.get(p, Fraction(0)) + c
            if nv == 0:
                merged.pop(p, None)
            else:
                merged[p] = nv
        return LogRational(tuple(sorted(merged.items())))

    def __sub__(self, other: object) -> LogRational:
        """Return the exact difference `self - other`.

        Args:
            other: Another `LogRational` subtrahend.

        Returns:
            Exact `LogRational` difference, or `NotImplemented` for incompatible types.
        """
        if not isinstance(other, LogRational):
            return NotImplemented
        return self + (-other)

    def __lt__(self, other: object) -> bool:
        """Test exact strict ordering `self < other`.

        Args:
            other: Another `LogRational` to compare against.

        Returns:
            `True` iff `self - other < 0`, or `NotImplemented` for incompatible types.
        """
        if not isinstance(other, LogRational):
            return NotImplemented
        return (self - other).sign() < 0

    def __le__(self, other: object) -> bool:
        """Test exact non-strict ordering `self <= other`.

        Args:
            other: Another `LogRational` to compare against.

        Returns:
            `True` iff `self - other <= 0`, or `NotImplemented` for incompatible types.
        """
        if not isinstance(other, LogRational):
            return NotImplemented
        return (self - other).sign() <= 0

    def __gt__(self, other: object) -> bool:
        """Test exact strict ordering `self > other`.

        Args:
            other: Another `LogRational` to compare against.

        Returns:
            `True` iff `self - other > 0`, or `NotImplemented` for incompatible types.
        """
        if not isinstance(other, LogRational):
            return NotImplemented
        return (self - other).sign() > 0

    def __ge__(self, other: object) -> bool:
        """Test exact non-strict ordering `self >= other`.

        Args:
            other: Another `LogRational` to compare against.

        Returns:
            `True` iff `self - other >= 0`, or `NotImplemented` for incompatible types.
        """
        if not isinstance(other, LogRational):
            return NotImplemented
        return (self - other).sign() >= 0


@dataclass(frozen=True)
class MonomialTerm:
    """Canonical non-negative integer monomial term `coeff * prod_i var_i ** exp_i`.

    Attributes:
        coeff: Non-negative integer coefficient (`coeff >= 0`). When `coeff == 0`,
            `powers` is always empty.
        powers: Sorted tuple of `(var_name, exponent)` pairs with strictly positive
            exponents (`exponent >= 1`).
    """

    coeff: int
    powers: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        """Validate non-negative coefficient and canonical variable-exponent ordering.

        Raises:
            ValueError: If `coeff < 0`, `coeff == 0` with non-empty `powers`, variable
                names are not strictly increasing, or any exponent is `<= 0`.
        """
        if self.coeff < 0:
            raise ValueError(f"MonomialTerm coeff must be >= 0, got {self.coeff}")
        if self.coeff == 0 and self.powers:
            raise ValueError(f"Zero MonomialTerm must have empty powers, got {self.powers}")
        prev: str | None = None
        for name, exp in self.powers:
            if prev is not None and name <= prev:
                raise ValueError(f"MonomialTerm powers must be strictly sorted by name, got {self.powers}")
            if exp <= 0:
                raise ValueError(f"MonomialTerm exponents must be >= 1, got {(name, exp)}")
            prev = name

    @classmethod
    def const(cls, value: int) -> MonomialTerm:
        """Construct a constant monomial term with empty variable powers.

        Args:
            value: Non-negative integer constant.

        Returns:
            Constant `MonomialTerm(value, ())`.
        """
        return cls(value, ())

    @classmethod
    def var(cls, name: str, exponent: int = 1, coeff: int = 1) -> MonomialTerm:
        """Construct a single-variable monomial term `coeff * name**exponent`.

        Args:
            name: Variable symbol name.
            exponent: Positive integer exponent (defaults to `1`).
            coeff: Non-negative integer coefficient (defaults to `1`).

        Returns:
            Canonical `MonomialTerm`.
        """
        if coeff == 0:
            return cls(0, ())
        return cls(coeff, ((name, exponent),))

    @classmethod
    def from_poly_term(cls, coeff: int, mono: Monomial) -> MonomialTerm:
        """Construct a `MonomialTerm` from a non-negative coefficient and pure-variable `Monomial`.

        Args:
            coeff: Non-negative integer coefficient.
            mono: Tuple of `VarAtom` factors (repeated atoms become higher exponents).

        Returns:
            Canonical `MonomialTerm`.

        Raises:
            ValueError: If `coeff < 0` or any atom in `mono` is not a `VarAtom`.
        """
        if coeff < 0:
            raise ValueError(f"Expected non-negative coefficient, got {coeff}")
        if coeff == 0:
            return cls(0, ())
        counts: dict[str, int] = {}
        for atom in mono:
            if not isinstance(atom, VarAtom):
                raise ValueError(f"MonomialTerm requires VarAtom factors, got {atom!r}")
            counts[atom.name] = counts.get(atom.name, 0) + 1
        return cls(coeff, tuple(sorted(counts.items())))

    def variables(self) -> frozenset[str]:
        """Return the set of variable names occurring with positive exponent in this term.

        Returns:
            Frozen set of variable names.
        """
        return frozenset(name for name, _ in self.powers)

    def is_constant(self) -> bool:
        """Return whether this term contains no variables.

        Returns:
            `True` when `self.powers` is empty, `False` otherwise.
        """
        return not self.powers

    def degree(self) -> int:
        """Return the total degree `sum_i exp_i` of this monomial term.

        Returns:
            Sum of variable exponents (`0` for constants).
        """
        return sum(exp for _, exp in self.powers)

    def eval(self, assignment: Mapping[str, int]) -> int:
        """Evaluate this monomial term at an integer variable assignment.

        Args:
            assignment: Mapping from variable names to non-negative integer values.

        Returns:
            Exact integer value `coeff * prod_i assignment[var_i]**exp_i`.
        """
        if self.coeff == 0:
            return 0
        acc = self.coeff
        for name, exp in self.powers:
            acc *= assignment[name] ** exp
        return acc


@dataclass(frozen=True)
class MdoComparison:
    """Canonical `QF_MDO` product comparison `lhs op rhs` over non-negative integers.

    Attributes:
        lhs: Left-hand `MonomialTerm`.
        op: Normalized relational operator (`RelOp`).
        rhs: Right-hand `MonomialTerm`.
    """

    lhs: MonomialTerm
    op: RelOp
    rhs: MonomialTerm

    @property
    def kind(self) -> MdoLiteralKind:
        """Return the literal discriminant tag `MdoLiteralKind.COMPARISON`.

        Returns:
            `MdoLiteralKind.COMPARISON`.
        """
        return MdoLiteralKind.COMPARISON

    def variables(self) -> frozenset[str]:
        """Return all variable names appearing in either side of the comparison.

        Returns:
            Union of `lhs.variables()` and `rhs.variables()`.
        """
        return self.lhs.variables() | self.rhs.variables()

    def eval(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate this comparison under an integer assignment.

        Args:
            assignment: Mapping from variable names to non-negative integer values.

        Returns:
            Boolean truth value of `lhs(assignment) op rhs(assignment)`.
        """
        return _eval_relop(self.lhs.eval(assignment), self.op, self.rhs.eval(assignment))


@dataclass(frozen=True)
class PrimeExponentBound:
    """Prime-local linear inequality on `p`-adic valuations `sum_i e_i * v_p(x_i) <=/>= bound`.

    Attributes:
        prime: Prime base `p >= 2`.
        coeffs: Sorted tuple of `(var_name, e_i)` pairs with positive integer coefficients.
        bound: Integer right-hand bound (`>= 0` for lower bounds, `>= -1` for upper bounds).
        is_upper: `True` for upper bound (`<= bound`), `False` for lower bound (`>= bound`).
    """

    prime: int
    coeffs: tuple[tuple[str, int], ...]
    bound: int
    is_upper: bool

    def eval_positive(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate this prime-exponent bound on a positive integer assignment.

        Args:
            assignment: Mapping from variable names to strictly positive integers (`>= 1`).

        Returns:
            `True` if the `p`-adic valuation sum satisfies the bound, `False` otherwise.
        """
        total = sum(e * _v_p(assignment[name], self.prime) for name, e in self.coeffs)
        return total <= self.bound if self.is_upper else total >= self.bound


@dataclass(frozen=True)
class MdoDivisibility:
    """Canonical `QF_MDO` constant-modulus monomial divisibility `d | term` or `d !| term`.

    Attributes:
        modulus: Positive integer modulus `d >= 1`.
        term: Non-negative `MonomialTerm` being tested for divisibility by `modulus`.
        negated: `False` for positive divisibility `d | term`, `True` for `d !| term`.
    """

    modulus: int
    term: MonomialTerm
    negated: bool = False

    def __post_init__(self) -> None:
        """Validate that the modulus is a strictly positive integer.

        Raises:
            ValueError: If `modulus <= 0`.
        """
        if self.modulus <= 0:
            raise ValueError(f"MdoDivisibility modulus must be >= 1, got {self.modulus}")

    @property
    def kind(self) -> MdoLiteralKind:
        """Return the literal discriminant tag `MdoLiteralKind.DIVISIBILITY`.

        Returns:
            `MdoLiteralKind.DIVISIBILITY`.
        """
        return MdoLiteralKind.DIVISIBILITY

    def variables(self) -> frozenset[str]:
        """Return all variable names appearing in `self.term`.

        Returns:
            Frozen set of variable names.
        """
        return self.term.variables()

    def eval(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate this divisibility literal under a non-negative integer assignment.

        Args:
            assignment: Mapping from variable names to non-negative integer values.

        Returns:
            `True` iff `(term(assignment) % modulus == 0) != negated`.
        """
        divides = (self.term.eval(assignment) % self.modulus) == 0
        return (not divides) if self.negated else divides

    def prime_power_constraints(self) -> tuple[tuple[PrimeExponentBound, ...], ...]:
        """Decompose this divisibility over positive variables (`x_i >= 1`) into a DNF of prime bounds.

        Positive divisibility `d | c * prod x_i^{e_i}` returns a single conjunctive clause
        over all primes `p | d` with `v_p(d) > v_p(c)`. Negative divisibility `d !| c * prod x_i^{e_i}`
        returns a disjunction of singleton clauses, one witness prime per `p | d` with `v_p(d) > v_p(c)`.

        Returns:
            Tuple of conjunctive clauses `(clause_1, clause_2, ...)` representing a DNF:
            `()` means unconditionally false on positive inputs; `((),)` means tautology.

        Raises:
            ValueError: If factoring `self.modulus` encounters a probable prime cofactor
                `>= _MR_DETERMINISTIC_LIMIT`.
        """
        if self.term.coeff == 0:
            return () if self.negated else ((),)
        mod_factors = _factorize_int(self.modulus)
        needed: list[tuple[int, int]] = []
        for p, delta_p in mod_factors.items():
            req = delta_p - _v_p(self.term.coeff, p)
            if req > 0:
                needed.append((p, req))
        if not self.negated:
            if not needed:
                return ((),)
            clause = tuple(
                PrimeExponentBound(prime=p, coeffs=self.term.powers, bound=req, is_upper=False)
                for p, req in needed
            )
            return (clause,)
        if not needed:
            return ()
        return tuple(
            (PrimeExponentBound(prime=p, coeffs=self.term.powers, bound=req - 1, is_upper=True),)
            for p, req in needed
        )


@dataclass(frozen=True)
class SignPropagationResult:
    """Outcome of Phase 0 deterministic zero/positivity propagation on an `MdoConjunction`.

    Attributes:
        signs: Mapping from every variable name in the conjunction to its inferred `SignClass`.
        consistent: `False` if sign propagation derived a direct contradiction (`0 == 1`,
            a variable forced both `ZERO` and `POSITIVE`, or `d !| 0`), `True` otherwise.
        ambiguous_vars: Sorted tuple of variables whose sign remained `SignClass.UNKNOWN`.
        passes: Passes over the literals. A chain of definitions in the wrong order needs one for each.
    """

    signs: Mapping[str, SignClass]
    consistent: bool
    ambiguous_vars: tuple[str, ...]
    passes: int = 1


@dataclass(frozen=True)
class MdoConjunction:
    """Canonical conjunctive `QF_MDO` formula over non-negative integer variables `Z>=0`.

    Attributes:
        variables: Sorted tuple of all variable names occurring in the system.
        comparisons: Tuple of canonical `MdoComparison` literals.
        divisibilities: Tuple of canonical `MdoDivisibility` literals.
        used_strict_offset_pm1: Whether lowering relied on the exact `±1` integer
            strict-inequality encoding.
    """

    variables: tuple[str, ...]
    comparisons: tuple[MdoComparison, ...]
    divisibilities: tuple[MdoDivisibility, ...]
    used_strict_offset_pm1: bool = False

    def eval(self, assignment: Mapping[str, int]) -> bool:
        """Evaluate the full conjunction under an integer variable assignment.

        Args:
            assignment: Mapping from every variable in `self.variables` to an integer.

        Returns:
            `True` iff every variable is `>= 0` and every comparison and divisibility holds.
        """
        if any(assignment[name] < 0 for name in self.variables):
            return False
        return all(cmp.eval(assignment) for cmp in self.comparisons) and all(
            div.eval(assignment) for div in self.divisibilities
        )

    def propagate_signs(self) -> SignPropagationResult:
        """Run Phase 0 deterministic zero/positivity propagation to a fixed point.

        Propagates forced `SignClass.POSITIVE` (`>= 1`) and `SignClass.ZERO` (`== 0`)
        classifications across all comparisons and divisibility literals without branching.

        Returns:
            A `SignPropagationResult` recording inferred signs, consistency, and any
            remaining `SignClass.UNKNOWN` variables needing zero-splitting.
        """
        signs: dict[str, SignClass] = {name: SignClass.UNKNOWN for name in self.variables}
        consistent = True

        def term_sign(term: MonomialTerm) -> SignClass:
            """Infer the sign class of `term` from the current `signs` map.

            Args:
                term: Monomial term to evaluate abstractly.

            Returns:
                `SignClass.ZERO`, `SignClass.POSITIVE`, or `SignClass.UNKNOWN`.
            """
            if term.coeff == 0:
                return SignClass.ZERO
            all_pos = True
            for name, _ in term.powers:
                st = signs[name]
                if st is SignClass.ZERO:
                    return SignClass.ZERO
                if st is SignClass.UNKNOWN:
                    all_pos = False
            return SignClass.POSITIVE if all_pos else SignClass.UNKNOWN

        def set_sign(name: str, target: SignClass) -> bool:
            """Assign `target` to variable `name`, flagging inconsistency on conflict.

            Args:
                name: Variable name to update.
                target: Target `SignClass` (`ZERO` or `POSITIVE`).

            Returns:
                `True` if `signs[name]` changed from `UNKNOWN`, `False` otherwise.
            """
            nonlocal consistent
            prev = signs[name]
            if prev is target:
                return False
            if prev is SignClass.UNKNOWN:
                signs[name] = target
                return True
            consistent = False
            return False

        def force_positive(term: MonomialTerm) -> bool:
            """Enforce `term >= 1`, forcing every variable factor to `SignClass.POSITIVE`.

            Args:
                term: Monomial term forced to be strictly positive.

            Returns:
                `True` if at least one variable sign changed.
            """
            nonlocal consistent
            if term.coeff == 0:
                consistent = False
                return False
            changed_any = False
            for name, _ in term.powers:
                if set_sign(name, SignClass.POSITIVE):
                    changed_any = True
            return changed_any

        def force_zero(term: MonomialTerm) -> bool:
            """Enforce `term == 0`, forcing the sole non-positive factor to zero when unique.

            Args:
                term: Monomial term forced to equal zero.

            Returns:
                `True` if a variable sign changed.
            """
            nonlocal consistent
            if term.coeff == 0:
                return False
            if not term.powers:
                consistent = False
                return False
            unknowns: list[str] = []
            for name, _ in term.powers:
                st = signs[name]
                if st is SignClass.ZERO:
                    return False
                if st is SignClass.UNKNOWN:
                    unknowns.append(name)
            if not unknowns:
                consistent = False
                return False
            if len(unknowns) == 1:
                return set_sign(unknowns[0], SignClass.ZERO)
            return False

        changed = True
        passes = 0
        while changed and consistent:
            changed = False
            passes += 1
            for div in self.divisibilities:
                if div.negated:
                    if div.term.coeff % div.modulus == 0:
                        consistent = False
                        break
                    if force_positive(div.term):
                        changed = True
            if not consistent:
                break

            for cmp in self.comparisons:
                ls = term_sign(cmp.lhs)
                rs = term_sign(cmp.rhs)
                if cmp.lhs.is_constant() and cmp.rhs.is_constant():
                    if not _eval_relop(cmp.lhs.coeff, cmp.op, cmp.rhs.coeff):
                        consistent = False
                        break
                    continue

                if cmp.op is RelOp.EQ:
                    if ls is SignClass.ZERO and force_zero(cmp.rhs):
                        changed = True
                    elif rs is SignClass.ZERO and force_zero(cmp.lhs):
                        changed = True
                    elif ls is SignClass.POSITIVE and force_positive(cmp.rhs):
                        changed = True
                    elif rs is SignClass.POSITIVE and force_positive(cmp.lhs):
                        changed = True
                    if (ls is SignClass.ZERO and rs is SignClass.POSITIVE) or (
                        rs is SignClass.ZERO and ls is SignClass.POSITIVE
                    ):
                        consistent = False
                        break
                elif cmp.op is RelOp.NE:
                    if ls is SignClass.ZERO:
                        if rs is SignClass.ZERO:
                            consistent = False
                            break
                        if force_positive(cmp.rhs):
                            changed = True
                    elif rs is SignClass.ZERO and force_positive(cmp.lhs):
                        changed = True
                elif cmp.op is RelOp.GT:
                    if ls is SignClass.ZERO:
                        consistent = False
                        break
                    if force_positive(cmp.lhs):
                        changed = True
                    if cmp.lhs.is_constant() and cmp.rhs.coeff >= cmp.lhs.coeff and force_zero(cmp.rhs):
                        changed = True
                elif cmp.op is RelOp.LT:
                    if rs is SignClass.ZERO:
                        consistent = False
                        break
                    if force_positive(cmp.rhs):
                        changed = True
                    if cmp.rhs.is_constant() and cmp.lhs.coeff >= cmp.rhs.coeff and force_zero(cmp.lhs):
                        changed = True
                elif cmp.op is RelOp.GE:
                    if ls is SignClass.ZERO:
                        if rs is SignClass.POSITIVE:
                            consistent = False
                            break
                        if force_zero(cmp.rhs):
                            changed = True
                    elif rs is SignClass.POSITIVE and force_positive(cmp.lhs):
                        changed = True
                    if cmp.lhs.is_constant() and cmp.rhs.coeff > cmp.lhs.coeff and force_zero(cmp.rhs):
                        changed = True
                elif cmp.op is RelOp.LE:
                    if rs is SignClass.ZERO:
                        if ls is SignClass.POSITIVE:
                            consistent = False
                            break
                        if force_zero(cmp.lhs):
                            changed = True
                    elif ls is SignClass.POSITIVE and force_positive(cmp.rhs):
                        changed = True
                    if cmp.rhs.is_constant() and cmp.lhs.coeff > cmp.rhs.coeff and force_zero(cmp.lhs):
                        changed = True

        ambiguous = tuple(sorted(name for name, st in signs.items() if st is SignClass.UNKNOWN))
        return SignPropagationResult(signs, consistent, ambiguous, passes)


@dataclass(frozen=True)
class LoweringResult:
    """Result of attempting to lower Z3 assertions into a conjunctive `QF_MDO` IR.

    Attributes:
        status: Categorized `LoweringStatus` outcome.
        system: Populated `MdoConjunction` when `status is LoweringStatus.LOWERED`, else `None`.
        reason: Human-readable explanation when `system is None` (empty string when lowered).
    """

    status: LoweringStatus
    system: MdoConjunction | None
    reason: str = ""


def _lower_mdo_atom(
    diff: Poly,
    op: RelOp,
) -> tuple[MdoComparison | MdoDivisibility | None, bool, frozenset[str], bool]:
    """Attempt to lower one normalized predicate `diff op 0` into a canonical `QF_MDO` literal.

    Args:
        diff: Signed polynomial difference `lhs - rhs`.
        op: Normalized relational operator (`RelOp`).

    Returns:
        Four-tuple `(literal, used_pm1, extra_vars, is_mdo)` where:
        - `literal` is the resulting `MdoComparison`, `MdoDivisibility`, or `None` for a tautology;
        - `used_pm1` is `True` when the `±1` strict-inequality rewrite fired;
        - `extra_vars` lists variable names dropped when a tautology/contradiction simplified;
        - `is_mdo` is `False` if the atom falls outside `QF_MDO`.
    """
    non_const = [(m, c) for m, c in diff.items() if m]
    const = diff.get((), 0)

    # Divisibility atom: `c * ModAtom(inner, d) == 0` or `!= 0`.
    if len(non_const) == 1 and len(non_const[0][0]) == 1 and isinstance(non_const[0][0][0], ModAtom):
        mod_atom = non_const[0][0][0]
        if const == 0 and op in (RelOp.EQ, RelOp.NE):
            inner = _poly_thaw(mod_atom.inner)
            inner_nc = [(m, c) for m, c in inner.items() if m]
            inner_const = inner.get((), 0)
            if len(inner_nc) == 0:
                term = MonomialTerm.const(abs(inner_const))
                return (
                    MdoDivisibility(modulus=mod_atom.mod, term=term, negated=(op is RelOp.NE)),
                    False,
                    frozenset(),
                    True,
                )
            if inner_const == 0 and len(inner_nc) == 1 and _is_pure_var_mono(inner_nc[0][0]):
                mono, ic = inner_nc[0]
                term = MonomialTerm.from_poly_term(abs(ic), mono)
                return (
                    MdoDivisibility(modulus=mod_atom.mod, term=term, negated=(op is RelOp.NE)),
                    False,
                    term.variables(),
                    True,
                )
        return (None, False, frozenset(), False)

    if not _is_pure_var_poly(diff):
        return (None, False, frozenset(), False)

    pos_terms = [(m, c) for m, c in non_const if c > 0]
    neg_terms = [(m, -c) for m, c in non_const if c < 0]
    eff_op = op
    eff_const = const
    if len(pos_terms) < len(neg_terms):
        pos_terms, neg_terms = neg_terms, pos_terms
        eff_const = -eff_const
        eff_op = _FLIP_OP[eff_op]

    if len(pos_terms) == 0 and len(neg_terms) == 0:
        if eff_const >= 0:
            lit = MdoComparison(MonomialTerm.const(eff_const), eff_op, MonomialTerm.const(0))
        else:
            lit = MdoComparison(MonomialTerm.const(0), eff_op, MonomialTerm.const(-eff_const))
        return (lit, False, frozenset(), True)

    if len(pos_terms) == 1 and len(neg_terms) == 0:
        mono, coeff = pos_terms[0]
        term = MonomialTerm.from_poly_term(coeff, mono)
        if eff_const <= 0:
            lit = MdoComparison(term, eff_op, MonomialTerm.const(-eff_const))
            return (lit, False, term.variables(), True)
        # Over integers, `c * v + k > 0` with `1 <= k <= c` is exact `v >= 0` (e.g. `Not(v <= -1)`).
        if (
            eff_op is RelOp.GT
            and len(mono) == 1
            and isinstance(mono[0], VarAtom)
            and eff_const <= coeff
        ):
            lit = MdoComparison(MonomialTerm.var(mono[0].name), RelOp.GE, MonomialTerm.const(0))
            return (lit, False, term.variables(), True)
        # Since `term >= 0` and `eff_const > 0`, `term + eff_const > 0` holds universally.
        if eff_op in (RelOp.GT, RelOp.GE, RelOp.NE):
            return (None, False, term.variables(), True)
        contra = MdoComparison(MonomialTerm.const(1), RelOp.EQ, MonomialTerm.const(0))
        return (contra, False, term.variables(), True)

    if len(pos_terms) == 1 and len(neg_terms) == 1:
        lhs = MonomialTerm.from_poly_term(pos_terms[0][1], pos_terms[0][0])
        rhs = MonomialTerm.from_poly_term(neg_terms[0][1], neg_terms[0][0])
        all_v = lhs.variables() | rhs.variables()
        if eff_const == 0:
            return (MdoComparison(lhs, eff_op, rhs), False, all_v, True)
        if eff_const == 1 and eff_op is RelOp.LE:
            return (MdoComparison(lhs, RelOp.LT, rhs), True, all_v, True)
        if eff_const == 1 and eff_op is RelOp.GT:
            return (MdoComparison(lhs, RelOp.GE, rhs), True, all_v, True)
        if eff_const == -1 and eff_op is RelOp.GE:
            return (MdoComparison(lhs, RelOp.GT, rhs), True, all_v, True)
        if eff_const == -1 and eff_op is RelOp.LT:
            return (MdoComparison(lhs, RelOp.LE, rhs), True, all_v, True)

    return (None, False, frozenset(), False)


def _has_nonnegative_bound(cmp: MdoComparison) -> str | None:
    """Return the variable name if `cmp` directly asserts a non-negative lower bound on one variable.

    Recognizes single-variable degree-1 comparisons of the form `c * v >= k`, `c * v > k`,
    or `c * v == k` (and their symmetric `k <= c * v`, `k < c * v`, `k == c * v` forms)
    with `c >= 1` and `k >= 0`.

    Args:
        cmp: Canonical `MdoComparison` literal.

    Returns:
        The bounded variable name `v`, or `None` if `cmp` is not a direct lower bound `>= 0`.
    """
    if cmp.lhs.degree() == 1 and len(cmp.lhs.powers) == 1 and cmp.rhs.is_constant():
        if cmp.op in (RelOp.GE, RelOp.GT, RelOp.EQ):
            return cmp.lhs.powers[0][0]
    if cmp.rhs.degree() == 1 and len(cmp.rhs.powers) == 1 and cmp.lhs.is_constant():
        if cmp.op in (RelOp.LE, RelOp.LT, RelOp.EQ):
            return cmp.rhs.powers[0][0]
    return None


def lower_to_mdo_ir(assertions: Sequence[Any], z3: Any | None = None) -> LoweringResult:
    """Lower a sequence of Z3 boolean assertions into a canonical conjunctive `MdoConjunction`.

    Inlines `_Env.split` product-splitting definitions (`p:k == expr`), pushes negations
    to NNF, applies the exact `±1` strict-inequality normalization, verifies that every
    variable carries an explicit non-negative lower bound (`>= 0`), and rejects formulas
    containing multi-branch disjunctions or atoms outside `QF_MDO`.

    Args:
        assertions: Sequence of Z3 boolean AST assertions.
        z3: Optional loaded `z3` module (imported lazily if omitted).

    Returns:
        A `LoweringResult` containing either the lowered `MdoConjunction` or a structured
        `LoweringStatus` explaining why lowering did not produce a pure `QF_MDO` conjunction.
    """
    if z3 is None:
        import z3 as z3_mod

        z3 = z3_mod

    split_defs, remaining = _extract_product_splits(assertions, z3)
    builder = _PolyBuilder(z3, split_defs)

    rel_ops: Mapping[int, RelOp] = {
        z3.Z3_OP_EQ: RelOp.EQ,
        z3.Z3_OP_LT: RelOp.LT,
        z3.Z3_OP_LE: RelOp.LE,
        z3.Z3_OP_GT: RelOp.GT,
        z3.Z3_OP_GE: RelOp.GE,
    }

    raw_atoms: list[AtomicCheck] = []
    contradiction_atom = _classify_atom(_poly_const(1), RelOp.EQ, is_top_level=True)

    def collect_diff(lp: Poly, rp: Poly, op: RelOp) -> LoweringResult | None:
        """Normalize and append one relational atom `(lp - rp) op 0` before trivial-atom filtering.

        Args:
            lp: Left-hand canonical polynomial.
            rp: Right-hand canonical polynomial.
            op: Normalized relational operator.

        Returns:
            A failure `LoweringResult` on polynomial overflow, or `None` on success.
        """
        if builder.poly_overflow:
            return LoweringResult(LoweringStatus.OUTSIDE_FRAGMENT, None, "polynomial expansion overflow")
        diff = _poly_add(lp, rp, -1)
        if diff is None:
            return LoweringResult(LoweringStatus.OUTSIDE_FRAGMENT, None, "difference polynomial overflow")
        raw_atoms.append(_classify_atom(diff, op, is_top_level=True))
        return None

    stack: list[tuple[Any, bool]] = [(a, False) for a in reversed(remaining)]
    while stack:
        node, neg = stack.pop()
        kind = node.decl().kind()

        if kind == z3.Z3_OP_TRUE:
            if neg:
                raw_atoms.append(contradiction_atom)
            continue
        if kind == z3.Z3_OP_FALSE:
            if not neg:
                raw_atoms.append(contradiction_atom)
            continue
        if kind == z3.Z3_OP_NOT:
            stack.append((node.arg(0), not neg))
            continue
        if kind == z3.Z3_OP_AND:
            children = node.children()
            if neg:
                if not children:
                    raw_atoms.append(contradiction_atom)
                    continue
                if len(children) > 1:
                    return LoweringResult(
                        LoweringStatus.CONTAINS_DISJUNCTION,
                        None,
                        "negated multi-arg And produces disjunction",
                    )
                for ch in reversed(children):
                    stack.append((ch, True))
            else:
                for ch in reversed(children):
                    stack.append((ch, False))
            continue
        if kind == z3.Z3_OP_OR:
            children = node.children()
            if not neg:
                if not children:
                    raw_atoms.append(contradiction_atom)
                    continue
                if len(children) > 1:
                    return LoweringResult(
                        LoweringStatus.CONTAINS_DISJUNCTION,
                        None,
                        "multi-arg Or requires DNF/DPLL(T) branching",
                    )
                for ch in reversed(children):
                    stack.append((ch, False))
            else:
                for ch in reversed(children):
                    stack.append((ch, True))
            continue
        if kind == z3.Z3_OP_IMPLIES:
            a, b = node.children()
            if not neg:
                return LoweringResult(
                    LoweringStatus.CONTAINS_DISJUNCTION,
                    None,
                    "positive implication produces disjunction",
                )
            stack.append((b, True))
            stack.append((a, False))
            continue
        if kind == z3.Z3_OP_DISTINCT:
            children = node.children()
            if any(z3.is_bool(ch) for ch in children):
                return LoweringResult(
                    LoweringStatus.CONTAINS_DISJUNCTION,
                    None,
                    "boolean distinct produces disjunction",
                )
            if len(children) <= 1:
                if neg:
                    raw_atoms.append(contradiction_atom)
                continue
            if len(children) == 2:
                op = RelOp.EQ if neg else RelOp.NE
                err = collect_diff(builder.build(children[0]), builder.build(children[1]), op)
                if err is not None:
                    return err
                continue
            if neg:
                return LoweringResult(
                    LoweringStatus.CONTAINS_DISJUNCTION,
                    None,
                    "negated multi-arg distinct produces disjunction",
                )
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    err = collect_diff(builder.build(children[i]), builder.build(children[j]), RelOp.NE)
                    if err is not None:
                        return err
            continue
        if kind in rel_ops:
            lhs, rhs = node.children()
            if kind == z3.Z3_OP_EQ and z3.is_bool(lhs):
                return LoweringResult(
                    LoweringStatus.CONTAINS_DISJUNCTION,
                    None,
                    "boolean biconditional produces disjunction",
                )
            op = _NEGATE_OP[rel_ops[kind]] if neg else rel_ops[kind]
            err = collect_diff(builder.build(lhs), builder.build(rhs), op)
            if err is not None:
                return err
            continue

        return LoweringResult(
            LoweringStatus.OUTSIDE_FRAGMENT,
            None,
            f"unsupported boolean operator kind {kind}",
        )

    effective_atoms = drop_trivial_nonneg_atoms(raw_atoms)
    comparisons: list[MdoComparison] = []
    divisibilities: list[MdoDivisibility] = []
    variables: set[str] = set()
    used_pm1 = False
    for atom in effective_atoms:
        lit, atom_pm1, extra_vars, ok = _lower_mdo_atom(atom.diff, atom.op)
        if not ok:
            return LoweringResult(
                LoweringStatus.OUTSIDE_FRAGMENT,
                None,
                f"atom outside QF_MDO (op={atom.op}, terms={len(atom.diff)})",
            )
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
        return LoweringResult(
            LoweringStatus.OUTSIDE_FRAGMENT,
            None,
            f"variables lack explicit non-negative lower bounds (>= 0): {', '.join(unbounded_vars)}",
        )

    system = MdoConjunction(
        variables=tuple(sorted(variables)),
        comparisons=tuple(comparisons),
        divisibilities=tuple(divisibilities),
        used_strict_offset_pm1=used_pm1,
    )
    return LoweringResult(LoweringStatus.LOWERED, system)


@dataclass(frozen=True)
class FactoredPoly:
    """Certified factorization `coeff * prod(monomial_gcd) * prod(linear_factors) * remainder`.

    Attributes:
        coeff: Extracted integer content (`0` only for the zero polynomial).
        monomial_gcd: Sorted `Monomial` of common atom factors shared across all terms.
        linear_factors: Tuple of primitive linear `Poly` factors recovered by Rules F1–F3.
        remainder: Remaining unfactored cofactor (`{(): 1}` when completely factored, `{}` for zero).
        rules_applied: Ordered tuple of `FactorRule` tags recording which rules fired.
    """

    coeff: int
    monomial_gcd: Monomial
    linear_factors: tuple[Poly, ...]
    remainder: Poly
    rules_applied: tuple[FactorRule, ...]

    def is_completely_factored(self) -> bool:
        """Return whether the polynomial factored completely into monomial and linear factors.

        Returns:
            `True` if `self.remainder` is empty (zero polynomial) or `{(): 1}`.
        """
        return self.remainder == {} or self.remainder == {(): 1}


def expand_factored(factored: FactoredPoly) -> Poly:
    """Expand a `FactoredPoly` back into a canonical `Poly` over `Z[Atoms]`.

    Args:
        factored: Certified factorization record produced by `factor_polynomial`.

    Returns:
        Expanded `Poly` equal to `coeff * monomial_gcd * prod(linear_factors) * remainder`.

    Raises:
        RuntimeError: If polynomial expansion exceeds `_MAX_POLY_TERMS`.
    """
    if factored.coeff == 0 or not factored.remainder:
        return {}
    acc: Poly = {factored.monomial_gcd: factored.coeff}
    for lin in factored.linear_factors:
        nxt = _poly_mul(acc, lin)
        if nxt is None:
            raise RuntimeError("Polynomial expansion overflow in expand_factored")
        acc = nxt
    nxt = _poly_mul(acc, factored.remainder)
    if nxt is None:
        raise RuntimeError("Polynomial expansion overflow in expand_factored")
    return nxt


def _clean_poly(poly: Mapping[Monomial, int]) -> Poly:
    """Drop zero-coefficient entries from a polynomial mapping.

    Args:
        poly: Raw monomial-to-coefficient mapping.

    Returns:
        Canonical `Poly` containing only nonzero coefficients.
    """
    return {m: c for m, c in poly.items() if c != 0}


def _factor_bilinear_2var(poly: Poly) -> tuple[int, Poly, Poly] | None:
    """Attempt Rule F2 exact 2-atom bilinear factorization `a*u*v + b*u + c*v + d`.

    Args:
        poly: Primitive cofactor polynomial `Q`.

    Returns:
        Triple `(sign_flip, f1, f2)` satisfying `sign_flip * f1 * f2 == poly` with linear
        factors `f1`, `f2`, or `None` if Rule F2 does not apply.
    """
    if len(poly) != 4:
        return None
    atoms: set[Atom] = set()
    for mono in poly:
        if len(mono) > 2:
            return None
        atoms.update(mono)
    if len(atoms) != 2:
        return None
    u, v = sorted(atoms, key=_atom_sort_key)
    a = poly.get((u, v), 0)
    b = poly.get((u,), 0)
    c = poly.get((v,), 0)
    d = poly.get((), 0)
    if a == 0 or d == 0 or a * d != b * c:
        return None
    g1 = math.gcd(abs(a), abs(b))
    alpha = a // g1
    beta = b // g1
    if c % alpha != 0:
        return None
    k = c // alpha
    if k * beta != d:
        return None
    sign_flip = 1
    if alpha < 0:
        alpha = -alpha
        beta = -beta
        sign_flip = -1
    f1 = _clean_poly({(u,): g1, (): k})
    f2 = _clean_poly({(v,): alpha, (): beta})
    return (sign_flip, f1, f2)


def _factor_symmetric_quad_diff(poly: Poly) -> tuple[int, Poly, Poly] | None:
    """Attempt Rule F3 symmetric quadratic difference `c2*u^2 + c1*u - c2*v^2 - c1*v`.

    Args:
        poly: Primitive cofactor polynomial `Q`.

    Returns:
        Triple `(sign_flip, f1, f2)` satisfying `sign_flip * f1 * f2 == poly` with
        `f1 = u - v` and `f2 = c2*u + c2*v + c1`, or `None` if Rule F3 does not apply.
    """
    if len(poly) not in (2, 4):
        return None
    atoms: set[Atom] = set()
    for mono in poly:
        if len(mono) == 0 or len(mono) > 2:
            return None
        if len(mono) == 2 and mono[0] != mono[1]:
            return None
        atoms.update(mono)
    if len(atoms) != 2:
        return None
    u, v = sorted(atoms, key=_atom_sort_key)
    c2_u = poly.get((u, u), 0)
    c2_v = poly.get((v, v), 0)
    c1_u = poly.get((u,), 0)
    c1_v = poly.get((v,), 0)
    if c2_u == 0 or c2_u != -c2_v or c1_u != -c1_v:
        return None
    sign_flip = 1
    c2 = c2_u
    c1 = c1_u
    if c2 < 0:
        sign_flip = -1
        c2 = -c2
        c1 = -c1
    f1: Poly = {(u,): 1, (v,): -1}
    f2 = _clean_poly({(u,): c2, (v,): c2, (): c1})
    return (sign_flip, f1, f2)


def _monomial_sort_key(mono: Monomial) -> tuple[int, tuple[tuple[int, Any, Any], ...]]:
    """Return a canonical graded-lexicographic sort key for a `Monomial`.

    Higher-degree monomials sort first so non-constant terms always precede the constant
    term `()`, with ties broken lexicographically by `_atom_sort_key`.

    Args:
        mono: Canonical tuple of `Atom` factors.

    Returns:
        Tuple `(-len(mono), tuple(_atom_sort_key(a) for a in mono))`.
    """
    return (-len(mono), tuple(_atom_sort_key(a) for a in mono))


def factor_polynomial(poly: Poly) -> FactoredPoly:
    """Factor a canonical `Poly` using certified Rules F1 (GCD), F2 (bilinear), and F3 (quad diff).

    Verifies the exact polynomial identity `expand_factored(result) == poly` before returning.

    Args:
        poly: Canonical polynomial mapping `Monomial`s to nonzero integer coefficients.

    Returns:
        A certified `FactoredPoly` satisfying `expand_factored(result) == poly`.

    Raises:
        AssertionError: If an internal factorization rule ever violates exact polynomial identity.
    """
    cleaned = _clean_poly(poly)
    if not cleaned:
        return FactoredPoly(coeff=0, monomial_gcd=(), linear_factors=(), remainder={}, rules_applied=())

    # Rule F1: integer content (taking the sign of the leading monomial) + common monomial GCD.
    content = 0
    for c in cleaned.values():
        content = math.gcd(content, abs(c))
    leading_mono = min(cleaned.keys(), key=_monomial_sort_key)
    if cleaned[leading_mono] < 0:
        content = -content

    monos = list(cleaned.keys())
    common_atoms: list[Atom] = []
    for atom in sorted(set(monos[0]), key=_atom_sort_key):
        cmin = min(m.count(atom) for m in monos)
        for _ in range(cmin):
            common_atoms.append(atom)
    monomial_gcd: Monomial = tuple(common_atoms)

    quotient: Poly = {}
    for mono, c in cleaned.items():
        rem_atoms = list(mono)
        for atom in monomial_gcd:
            rem_atoms.remove(atom)
        quotient[tuple(rem_atoms)] = c // content

    rules: list[FactorRule] = []
    if monomial_gcd:
        rules.append(FactorRule.MONOMIAL_GCD)

    linear_factors: list[Poly] = []
    remainder: Poly = _poly_const(1)
    coeff = content

    if quotient == {(): 1}:
        pass
    elif _is_linear_poly(quotient):
        linear_factors.append(quotient)
    else:
        bi = _factor_bilinear_2var(quotient)
        if bi is not None:
            sign_flip, f1, f2 = bi
            coeff *= sign_flip
            linear_factors.extend((f1, f2))
            rules.append(FactorRule.BILINEAR_2VAR)
        else:
            qd = _factor_symmetric_quad_diff(quotient)
            if qd is not None:
                sign_flip, f1, f2 = qd
                coeff *= sign_flip
                linear_factors.extend((f1, f2))
                rules.append(FactorRule.SYMMETRIC_QUAD_DIFF)
            else:
                remainder = quotient
                rules.append(FactorRule.IRREDUCIBLE)

    result = FactoredPoly(
        coeff=coeff,
        monomial_gcd=monomial_gcd,
        linear_factors=tuple(linear_factors),
        remainder=remainder,
        rules_applied=tuple(rules),
    )
    assert expand_factored(result) == cleaned
    return result


def dominance_constraints_for_factor(
    lifted_var: str,
    linear_poly: Poly,
    positive_vars: AbstractSet[str] = frozenset(),
) -> tuple[MdoComparison, ...]:
    """Generate sound implied `QF_MDO` Dominance Lemma bounds for a positive-sum linear factor.

    For a lifted variable `f_L` standing for `L = sum_i (c_i * v_i) + c_0` where every
    variable `v_i` is a `VarAtom` over `Z>=0`, every `c_i > 0`, and `c_0 >= 0`, returns:
    - `f_L >= c_0` whenever `c_0 > 0`;
    - `f_L > c_i * v_i` whenever `c_0 >= 1` or some other `v_j` (`j != i`) is in `positive_vars`;
    - `f_L >= c_i * v_i` otherwise.

    Args:
        lifted_var: Canonical fresh variable name `f_L` representing `linear_poly`.
        linear_poly: Linear polynomial `L` to abstract.
        positive_vars: Set of variable names already proven `>= 1` under the linear context.

    Returns:
        Tuple of sound implied `MdoComparison` constraints (empty if `linear_poly` is not
        a positive linear combination of `VarAtom`s with non-negative constant term).
    """
    cleaned = _clean_poly(linear_poly)
    c0 = cleaned.get((), 0)
    if c0 < 0:
        return ()
    var_terms: list[tuple[str, int]] = []
    for mono, coeff in cleaned.items():
        if not mono:
            continue
        if len(mono) != 1 or not isinstance(mono[0], VarAtom) or coeff <= 0:
            return ()
        var_terms.append((mono[0].name, coeff))
    if not var_terms:
        return ()

    var_terms.sort(key=lambda item: item[0])
    f_term = MonomialTerm.var(lifted_var)
    out: list[MdoComparison] = []
    if c0 > 0:
        out.append(MdoComparison(f_term, RelOp.GE, MonomialTerm.const(c0)))
    pos_in_sum = {name for name, _ in var_terms if name in positive_vars}
    for name, coeff in var_terms:
        has_other_positive = c0 >= 1 or bool(pos_in_sum - {name})
        op = RelOp.GT if has_other_positive else RelOp.GE
        out.append(MdoComparison(f_term, op, MonomialTerm.var(name, coeff=coeff)))
    return tuple(out)


@dataclass(frozen=True)
class RoundingWitness:
    """Exact integer witness constructed by Lemma 3.2 (Coprime-Residue Rounding).

    Attributes:
        k_shift: Elementary recession-ray shift factor `K = max(1, W * max_k (d_k * (B_k + 1)))`.
        max_slack_inv: Tight per-row slack denominator bound `max_k (d_k * (B_k + 1))`.
        modulus_weight: Maximum positive-coefficient modulus weight `W`.
        m_values: Tuple of exact positive integers `(m_1, ..., m_s)` satisfying `m_j >= 2`,
            `gcd(m_j, M_j) == 1`, and `sum_j alpha_{kj} * log(m_j) < log(r_k)` for all `k`.
    """

    k_shift: int
    max_slack_inv: int
    modulus_weight: int
    m_values: tuple[int, ...]


def verify_log_inequality(
    coeffs: Sequence[int],
    m_values: Sequence[int],
    log_rhs: LogRational,
) -> bool:
    """Verify `sum_j coeffs[j] * log(m_values[j]) < log_rhs` in exact big-integer arithmetic.

    Avoids floating point and avoids factoring `m_values[j]`.

    Args:
        coeffs: Integer coefficient row `alpha_k`.
        m_values: Positive integer candidate values `(m_1, ..., m_s)`.
        log_rhs: Exact `LogRational` right-hand side `log(r_k)`.

    Returns:
        `True` iff `prod_{c > 0} m_j^{c * D} * den < prod_{c < 0} m_j^{-c * D} * num`.

    Raises:
        ValueError: If lengths mismatch or any `m_values[j] <= 0`.
    """
    if len(coeffs) != len(m_values):
        raise ValueError(f"Length mismatch: {len(coeffs)} coeffs vs {len(m_values)} values")
    if any(m <= 0 for m in m_values):
        raise ValueError(f"Expected strictly positive m_values, got {m_values}")
    r_num, r_den, r_d = log_rhs.as_root_ratio()
    lhs_prod = r_den
    rhs_prod = r_num
    for c, m in zip(coeffs, m_values, strict=True):
        if c > 0:
            lhs_prod *= m ** (c * r_d)
        elif c < 0:
            rhs_prod *= m ** ((-c) * r_d)
    return lhs_prod < rhs_prod


def compute_rounding_witness(
    alpha: Sequence[Sequence[int]],
    log_rhs: Sequence[LogRational],
    interior: Sequence[LogRational],
    ray: Sequence[int],
    forbidden_moduli: Sequence[int],
) -> RoundingWitness:
    """Construct and verify an exact coprime integer witness via Lemma 3.2.

    Given a strictly interior point `interior` in `Lambda_Q^s`, a strictly positive integer
    recession ray `ray` (`alpha * ray <= 0`), and coprimality moduli `forbidden_moduli`,
    computes `K = max(1, W * max_k (d_k * (B_k + 1)))` and selects the unique integer
    `m_j == 1 (mod M_j)` in `[u_j, u_j + M_j - 1]`, where `u_j = ceil(K^{r_j} * exp(lambda*_j))`.

    Args:
        alpha: Integer inequality matrix of shape `(num_rows, s)`.
        log_rhs: Sequence of `num_rows` exact `LogRational` right-hand sides `log(r_k)`.
        interior: Strictly positive rational-log point `lambda*` of length `s`.
        ray: Strictly positive integer recession ray `r` of length `s` with `alpha_k . r <= 0`.
        forbidden_moduli: Positive integer coprimality moduli `(M_1, ..., M_s)`.

    Returns:
        A verified `RoundingWitness` containing `k_shift`, `max_slack_inv`, `modulus_weight`,
        and `m_values`.

    Raises:
        ValueError: If dimensions mismatch or any hypothesis of Lemma 3.2 fails.
        AssertionError: If the constructed witness ever fails exact big-integer verification.
    """
    s = len(interior)
    if s == 0:
        raise ValueError("Expected at least one coordinate in interior point")
    if len(ray) != s or len(forbidden_moduli) != s:
        raise ValueError(f"Coordinate length mismatch: interior={s}, ray={len(ray)}, moduli={len(forbidden_moduli)}")
    if len(alpha) != len(log_rhs):
        raise ValueError(f"Row count mismatch: alpha={len(alpha)}, log_rhs={len(log_rhs)}")
    for j in range(s):
        if interior[j].sign() <= 0:
            raise ValueError(f"Interior coordinate {j} must be strictly positive")
        if ray[j] < 1:
            raise ValueError(f"Recession ray coordinate {j} must be >= 1, got {ray[j]}")
        if forbidden_moduli[j] < 1:
            raise ValueError(f"Forbidden modulus {j} must be >= 1, got {forbidden_moduli[j]}")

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
        row_w = sum(a * m_mod for a, m_mod in zip(row, forbidden_moduli, strict=True) if a > 0)
        modulus_weight = max(modulus_weight, row_w)

    k_shift = max(1, modulus_weight * max_slack_inv)

    m_values: list[int] = []
    for j in range(s):
        n_j, q_j, d_j = interior[j].as_root_ratio()
        scaled_num = (k_shift ** (ray[j] * d_j)) * n_j
        u_j = _iroot_ceil(scaled_num, q_j, d_j)
        mod_j = forbidden_moduli[j]
        offset = (1 - u_j) % mod_j
        m_j = u_j + offset
        assert m_j >= 2
        assert math.gcd(m_j, mod_j) == 1
        m_values.append(m_j)

    m_tuple = tuple(m_values)
    for row, rhs in zip(alpha, log_rhs, strict=True):
        assert verify_log_inequality(row, m_tuple, rhs)

    return RoundingWitness(
        k_shift=k_shift,
        max_slack_inv=max_slack_inv,
        modulus_weight=modulus_weight,
        m_values=m_tuple,
    )

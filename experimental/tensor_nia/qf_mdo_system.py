"""Systems over positive integers, the form a `QF_MDO` conjunction has after Phase 0, and their exact arithmetic.

A `PositiveSystem` has ratio rows `prod x_i**row_i (== | <= | < | !=) value`, bounds on the exponents of single
primes, and non-divisibilities by moduli with several primes. For example, `a*b == 6*c` with `4 !| a` has the
equality `(1, 1, -1)` with the value `log 6`, and the upper bound 1 on the exponent of 2 in `(1, 0, 0)`.

Constants are kept as `LogRational`, a combination of logarithms of primes. `Arithmetic` factors them, writes
products out, and charges both to the limits of the solve.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

from experimental.tensor_nia.log_lp import (
    BudgetExceeded,
    FarkasCertificate,
    LogPoint,
    LogRow,
    LogSystem,
    RowRelation,
    StepBudget,
    _log_bounds,
    check_farkas,
    find_point,
)
from experimental.tensor_nia.minimal_solutions import PrimeLocalSystem
from experimental.tensor_nia.qf_mdo_ir import LogRational, _is_prime, ceil_root, floor_root

# Python frames that nested case distinctions may use. The interpreter allows 1,000 by default, and a fixed limit
# keeps the answer independent of the stack of the caller.
_MAX_FRAMES = 500
# Iterations of Pollard's rho between two gcds, and the steps charged for them. A longer number costs more.
_RHO_BATCH = 128
_RHO_STEPS = 5
# Length in bits from which the work modulo a number is charged by the square of its length.
_LONG_MODULUS = 256
# Longest power, in bits, that is always written out to find its root.
_EXACT_BITS = 1 << 14
# Longest integer part, in bits, that the enclosure of an exponential gets right to the last digit.
_ENCLOSED_BITS = 2_048
# Multiplications of full length that one root, and the division of a constant by all small primes, are charged for.
_ROOT_PRODUCTS = 2
_TRIAL_PRODUCTS = 8
# Entries of integer rows that one step of about 25 microseconds reads and writes.
_ROW_ENTRIES = 300
# Coefficients and primes of a linear program that the exact check of one answer reads in such a step.
_CHECKED_NUMBERS = 5
# Coefficients, zero or not, that the code around a linear program converts and reads in one step.
_BUILT_ENTRIES = 30
# Entries of rows that take as long as one name of a row in `integer_bounds`.
_BOUND_ENTRIES = 30
# Longest constant, and longest product of the bounds on one side of an order row, in bits, that `integer_bounds` uses.
_BOUND_BITS = 1_024
# Batches spent on a bound that would only be nice to have, before the unrounded bound is kept.
_CHEAP_FACTOR_STEPS = 32

LOG_ONE = LogRational.zero()
LOG_TWO = LogRational.from_int(2)


class SideKind(StrEnum):
    """Kinds of side conditions that a search may leave open."""

    DISEQUALITY = "disequality"
    CHOICE = "choice"


@dataclass(frozen=True)
class RatioRow:
    """The rational number `prod x_i**row_i` compared with `value`, by `==` or `!=` depending on its list.

    Attributes:
        row: One integer exponent per name.
        value: Logarithm of the constant, with integer exponents.
    """

    row: tuple[int, ...]
    value: LogRational


@dataclass(frozen=True)
class OrderRow:
    """The order row `prod x_i**row_i <= value`, or `<` when it is strict.

    Attributes:
        row: One integer exponent per name.
        value: Logarithm of the constant, with integer exponents.
        strict: Whether the relation is `<`.
    """

    row: tuple[int, ...]
    value: LogRational
    strict: bool


@dataclass(frozen=True)
class PrimeRow:
    """A bound on `sum_i row_i * v_prime(x_i)`, from below or from above depending on its list.

    Attributes:
        prime: The prime.
        row: One non-negative integer per name.
        bound: The bound.
    """

    prime: int
    row: tuple[int, ...]
    bound: int


@dataclass(frozen=True)
class PositiveSystem:
    """A conjunction over the names `x_0, ..., x_{size - 1}`, each a positive integer.

    Attributes:
        size: Number of names.
        equalities: Rows with `==`.
        inequalities: Rows with `<=` or `<`.
        lower: Exponent sums that are at least their bound, from divisibilities.
        upper: Exponent sums that are at most their bound, from non-divisibilities.
        disequalities: Rows with `!=`.
        choices: Non-divisibilities by a modulus with several primes: at least one `upper` row of each holds.
    """

    size: int
    equalities: tuple[RatioRow, ...] = ()
    inequalities: tuple[OrderRow, ...] = ()
    lower: tuple[PrimeRow, ...] = ()
    upper: tuple[PrimeRow, ...] = ()
    disequalities: tuple[RatioRow, ...] = ()
    choices: tuple[tuple[PrimeRow, ...], ...] = ()


@dataclass(frozen=True)
class OpenCondition:
    """A side condition that a search could neither satisfy nor refute.

    Attributes:
        kind: List of the system that holds the condition.
        index: Position in that list.
    """

    kind: SideKind
    index: int


# A model, `None` for a refutation, or a side condition to split.
Outcome = tuple[int, ...] | OpenCondition | None


def dot(row: Sequence[int], point: Sequence[int]) -> int:
    """Compute an integer dot product.

    Args:
        row: Coefficients.
        point: Values, as many as coefficients.

    Returns:
        `sum_i row[i] * point[i]`.
    """
    return sum(a * b for a, b in zip(row, point, strict=True) if a)


def exponent_of(value: LogRational, prime: int) -> int:
    """Return the integer exponent of a prime in a constant.

    Args:
        value: Logarithm of a positive rational number.
        prime: The prime.

    Returns:
        `v_prime` of the number.
    """
    return next((e.numerator for p, e in value.exponents if p == prime), 0)


def shifted(value: LogRational, factor: int, by: LogRational) -> LogRational:
    """Subtract a multiple of a logarithm.

    Args:
        value: Minuend.
        factor: Integer multiplier.
        by: Logarithm to subtract `factor` times.

    Returns:
        `value - factor * by`.
    """
    return value - by.scale(factor) if factor and by.exponents else value


def length_steps(bits: int) -> int:
    """Count the steps of one multiplication or division of long integers.

    Python needs about `bits**1.6` operations. One step stands for 20 to 40 microseconds of such work, and numbers of
    less than 4096 bits are free.

    Args:
        bits: Length of the numbers.

    Returns:
        The steps.
    """
    blocks = bits >> 12
    return blocks * math.isqrt(blocks)


def modular_rounds(modulus: int, iterations: int) -> int:
    """Count the work of iterations of Pollard's rho, in batches for a modulus of less than 256 bits.

    Args:
        modulus: Number that is factored.
        iterations: Iterations.

    Returns:
        Number of such batches that take about as long, at least 1.
    """
    return max(1, (1 + (modulus.bit_length() // _LONG_MODULUS) ** 2) * iterations // _RHO_BATCH)


def divide_out(value: int, divisor: int) -> tuple[int, int]:
    """Remove all powers of a divisor from an integer.

    The first loop removes `divisor**1`, `divisor**2`, `divisor**4`, ... until one of them does not divide the rest.
    So the exponent that is left is smaller than this one, and the second loop removes its binary digits from the
    largest to the smallest. The number of divisions grows with the logarithm of the exponent only.

    Args:
        value: Positive integer.
        divisor: Integer of at least 2.

    Returns:
        `(rest, exponent)` with `value == rest * divisor**exponent`, where the divisor does not divide the rest.
    """
    powers = [divisor]
    exponent = 0
    while value % powers[-1] == 0:
        value //= powers[-1]
        exponent += 1 << (len(powers) - 1)
        powers.append(powers[-1] ** 2)
    for k in range(len(powers) - 2, -1, -1):
        if value % powers[k] == 0:
            value //= powers[k]
            exponent += 1 << k
    return value, exponent


def _enclose_log(powers: Sequence[tuple[int, int]], degree: int, bits: int) -> tuple[int, int]:
    """Bound `2**bits * sum_p e_p * log(p) / degree` from both sides by integers.

    Args:
        powers: Pairs `(p, e_p)` of a prime and an integer.
        degree: Positive integer.
        bits: Number of fractional bits.

    Returns:
        Integers `(low, high)` around the number.
    """
    low = high = 0
    for p, e in powers:
        below, above = _log_bounds(p, bits)
        low += e * (below if e > 0 else above)
        high += e * (above if e > 0 else below)
    return low // degree, -(-high // degree)


def _enclose_exp(low: int, high: int, bits: int) -> tuple[int, int]:
    """Bound the integers at or above, and those at or below, the exponential of a number `v`.

    Below: with `B >= 2**bits * log 2` and `low == k * B + t`, `t >= 0`, the number `v` is at least
    `k * log 2 + t / 2**bits`. All terms of the series of `exp(t / 2**bits)` are non-negative, so leaving out the
    late ones and rounding the others down gives a lower bound of `exp(v)`.

    Above: with `0 < b <= 2**bits * log 2` and `high == k * b + t`, `0 <= t < b`, the number `v` is at most
    `k * log 2 + z` with `z = t / 2**bits < 0.7`. Every term is rounded up. Once term `i >= 1` is at most one unit, the
    later ones add up to less than `z / 2 + (z / 2)**2 + ... < 1` unit.

    Args:
        low: Integer of at most `2**bits * v`.
        high: Integer of at least `2**bits * v`.
        bits: Number of fractional bits.

    Returns:
        Integers `(least, most)`: every positive integer `u >= exp(v)` has `u >= least`, and every integer
        `u <= exp(v)` has `u <= most`.
    """
    if high < 0:
        return 1, 0
    below, above = _log_bounds(2, bits)
    k, t = divmod(max(low, 0), above)
    term = total = 1 << bits
    i = 0
    while term:
        i += 1
        term = term * t // (i << bits)
        total += term
    least = -(-(total << k) >> bits)
    k, t = divmod(high, below)
    term = total = 1 << bits
    i = 0
    while term > 1:
        i += 1
        term = -(-term * t // (i << bits))
        total += term
    return least, ((total + 1) << k) >> bits


def next_coprime(value: int, modulus: int) -> int:
    """Find the next integer without a common factor with a modulus.

    Args:
        value: Integer to start from.
        modulus: Positive modulus.

    Returns:
        The first such integer at or after `value`.
    """
    while math.gcd(value, modulus) != 1:
        value += 1
    return value


def constant_primes(system: PositiveSystem) -> tuple[int, ...]:
    """Compute `P_const`, the primes that need an exponent system of their own.

    These are the primes of every constant and of every exponent bound. All other primes are alike: a solution
    may use them only through the kernel of the equalities. The primes of the order constants belong to the set
    because a tight order row becomes an equality.

    Args:
        system: System over positive names.

    Returns:
        The primes, increasing.
    """
    rows: Iterable[RatioRow | OrderRow] = (*system.equalities, *system.inequalities, *system.disequalities)
    bounds = itertools.chain(system.lower, system.upper, *system.choices)
    return tuple(sorted({p for row in rows for p, _ in row.value.exponents} | {bound.prime for bound in bounds}))


def exponent_system(system: PositiveSystem, prime: int) -> PrimeLocalSystem | None:
    """Build `S_p`, the conditions on the exponents of one prime.

    Args:
        system: System over positive names.
        prime: The prime.

    Returns:
        The system, or `None` when only the equalities restrict the exponents and they are homogeneous. Its
        solutions are then the kernel of the equalities, with 0 as the only minimal one.
    """
    equalities = tuple((eq.row, exponent_of(eq.value, prime)) for eq in system.equalities)
    lower = tuple((bound.row, bound.bound) for bound in system.lower if bound.prime == prime)
    upper = tuple((bound.row, bound.bound) for bound in system.upper if bound.prime == prime)
    if not lower and not upper and not any(rhs for _, rhs in equalities):
        return None
    return PrimeLocalSystem(system.size, equalities, lower, upper)


def answer_steps(system: LogSystem, answers: int = 1) -> int:
    """Count the steps of building a linear program and checking its answers, which the pivots do not include.

    The exact check of an answer reads every non-zero number of the system, and it often takes longer than the pivots.

    Args:
        system: The constraints.
        answers: Number of objectives, or 1 for a point.

    Returns:
        The steps, of about 25 microseconds each.
    """
    numbers = sum(1 + sum(map(bool, row.coeffs)) for row in system.rows)
    primes = len({p for row in system.rows for p, _ in row.rhs.exponents})
    built = len(system.rows) * system.num_vars // _BUILT_ENTRIES
    return built + answers * (3 + (numbers + 2 * primes) // _CHECKED_NUMBERS)


@dataclass(frozen=True)
class TightRows:
    """Rows of an order system that hold with equality in every solution.

    Attributes:
        rows: Positions of the tight order rows.
        names: Variables that are 0 in every solution.
    """

    rows: frozenset[int]
    names: frozenset[int]


def strict_point(
    size: int, fixed: Sequence[LogRow], order: Sequence[OrderRow], budget: StepBudget
) -> LogPoint | TightRows | None:
    """Find a point strictly inside every order row, or learn why there is none.

    Args:
        size: Number of variables, each `>= 0`.
        fixed: Rows to take as they are: equalities, and rows with `<=` that may be tight.
        order: Order rows.
        budget: Step counter.

    Returns:
        A point with positive coordinates that satisfies every order row strictly, `None` when the certificate
        refutes the rows, or rows and variables that are tight in every solution. In the last case there may still be
        no solution: `u <= 0` together with `u < 0` gives the first row and `u`.

    Raises:
        BudgetExceeded: If the budget runs out.
        AssertionError: If the certificate names nothing, which would be a bug.
    """
    inner = [LogRow(row.row, row.value, RowRelation.LT) for row in order]
    signs = [LogRow(tuple(-int(i == j) for i in range(size)), LOG_ONE, RowRelation.LT) for j in range(size)]
    strict = LogSystem(size, (*fixed, *inner, *signs))
    budget.spend(answer_steps(strict))
    found = find_point(strict, budget)
    if isinstance(found, LogPoint):
        return found
    stated = [LogRow(row.row, row.value, RowRelation.LT if row.strict else RowRelation.LE) for row in order]
    system = LogSystem(size, (*fixed, *stated))
    multipliers = found.row_multipliers[: len(system.rows)]
    if check_farkas(system, FarkasCertificate(multipliers)):
        return None
    totals = [sum(y * row.coeffs[j] for y, row in zip(multipliers, system.rows, strict=True) if y) for j in range(size)]
    tight = TightRows(
        frozenset(k for k, y in enumerate(multipliers[len(fixed) :]) if y > 0),
        frozenset(j for j, total in enumerate(totals) if total > 0),
    )
    if not tight.rows and not tight.names:
        raise AssertionError("a certificate without a tight row or name")
    return tight


class Arithmetic:
    """Exact arithmetic with long integers, charged to the limits of one solve.

    Attributes:
        budget: Step counter shared by every part of the solve.
        model_bits: Longest product, in bits, that may be written out.
        factor_steps: Batches of Pollard's rho that may be spent on one constant. A batch counts more when the
            constant has 256 bits or more, by the square of its length.
    """

    def __init__(self, budget: StepBudget, model_bits: int, factor_steps: int) -> None:
        """Start a solve.

        Args:
            budget: Step counter to charge.
            model_bits: Longest product, in bits, that may be written out.
            factor_steps: Batches of Pollard's rho that may be spent on one constant.
        """
        self.budget = budget
        self.model_bits = model_bits
        self.factor_steps = factor_steps
        self._frames = 0
        # Entries of rows that are not charged yet. They are less than one step.
        self._entries = 0
        # Kept per solve, not per process, so that the step count of a solve does not depend on earlier ones.
        self._factors: dict[int, LogRational] = {}

    @contextmanager
    def nested(self, frames: int) -> Iterator[None]:
        """Count Python frames while a nested case is solved.

        Args:
            frames: Frames that the case adds.

        Yields:
            Nothing.

        Raises:
            BudgetExceeded: If the cases are nested too deeply.
        """
        if self._frames + frames > _MAX_FRAMES:
            raise BudgetExceeded("the case distinctions are nested too deeply")
        self._frames += frames
        try:
            yield
        finally:
            self._frames -= frames

    def spend_entries(self, entries: int) -> None:
        """Charge work on rows that have one entry per name.

        Args:
            entries: Entries that are read or written.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        steps, self._entries = divmod(self._entries + entries, _ROW_ENTRIES)
        self.budget.spend(steps)

    def _spend_rounds(self, n: int, iterations: int, batches: StepBudget) -> None:
        """Charge work modulo a number that is factored, before it is done.

        Args:
            n: The number.
            iterations: Iterations of Pollard's rho that take as long.
            batches: Counter of this constant. The budget of the solve is charged as well.

        Raises:
            BudgetExceeded: If a counter runs out.
        """
        rounds = modular_rounds(n, iterations)
        if batches.spent + rounds > batches.limit:
            raise BudgetExceeded(f"a constant of {n.bit_length()} bits was not factored in {batches.limit} rounds")
        batches.spend(rounds)
        self.budget.spend(_RHO_STEPS * rounds)

    def _is_prime_factor(self, n: int, batches: StepBudget) -> bool:
        """Test whether a number without a factor below 1000 is prime.

        A power modulo a long number takes about as long as half as many iterations of Pollard's rho as the number has
        bits. The first of the twelve powers of the test finds nearly every composite number.

        Args:
            n: The number.
            batches: Counter of the constant that it divides.

        Returns:
            `True` for a prime, `False` for a composite number.

        Raises:
            BudgetExceeded: If a counter runs out, or `n` is so long that the test does not prove it prime.
        """
        if n < 1_000_000:
            return True
        iterations = n.bit_length() // 2
        if n.bit_length() >= _LONG_MODULUS:
            self._spend_rounds(n, iterations, batches)
        try:
            return _is_prime(n)
        except ValueError as error:
            self.budget.spend(11 * _RHO_STEPS * modular_rounds(n, iterations))
            raise BudgetExceeded(
                f"a constant has a factor of {n.bit_length()} bits, too long to prove prime"
            ) from error

    def _factor_with_rho(self, n: int, batches: StepBudget) -> int:
        """Find a proper divisor of a composite number by Brent's variant of Pollard's rho.

        Args:
            n: Odd composite number.
            batches: Counter for the batches of this constant. The budget of the solve is charged as well.

        Returns:
            A divisor `d` with `1 < d < n`.

        Raises:
            BudgetExceeded: If a counter runs out.
        """
        for c in itertools.count(1):
            y, r, q, g = 2, 1, 1, 1
            x = ys = y
            while g == 1:
                x = y
                for start in range(0, r, _RHO_BATCH):
                    size = min(_RHO_BATCH, r - start)
                    self._spend_rounds(n, size, batches)
                    for _ in range(size):
                        y = (y * y + c) % n
                done = 0
                while done < r and g == 1:
                    ys = y
                    size = min(_RHO_BATCH, r - done)
                    self._spend_rounds(n, size, batches)
                    for _ in range(size):
                        y = (y * y + c) % n
                        q = q * abs(x - y) % n
                    g = math.gcd(q, n)
                    done += _RHO_BATCH
                r *= 2
            if g == n:
                g = 1
                while g == 1:
                    ys = (ys * ys + c) % n
                    g = math.gcd(abs(x - ys), n)
            if g != n:
                return g
        raise AssertionError("itertools.count ended")

    def quick_log(self, n: int, steps: int = _CHEAP_FACTOR_STEPS) -> LogRational | None:
        """Compute the logarithm of an integer that is only one of several choices.

        Args:
            n: Positive integer.
            steps: Batches of Pollard's rho to spend.

        Returns:
            `log n`, or `None` when it does not factor with these steps.

        Raises:
            BudgetExceeded: If the budget of the solve runs out.
        """
        try:
            return self.log(n, min(steps, self.factor_steps))
        except BudgetExceeded:
            if self.budget.spent > self.budget.limit:
                raise
            return None

    def log(self, n: int, steps: int | None = None) -> LogRational:
        """Compute the logarithm of a positive integer as a combination of logarithms of primes.

        Args:
            n: Positive integer.
            steps: Batches of Pollard's rho to spend, or `None` for the limit of the solve.

        Returns:
            `log n`.

        Raises:
            BudgetExceeded: If `n` cannot be factored within the limits, or has a prime factor so large that the
                primality test of `qf_mdo_ir` proves nothing about it.
        """
        known = self._factors.get(n)
        if known is not None:
            return known
        self.budget.spend(_TRIAL_PRODUCTS * length_steps(n.bit_length()))
        batches = StepBudget(self.factor_steps if steps is None else steps)
        exponents: Counter[int] = Counter()
        rest = n
        for d in itertools.chain((2, 3, 5), range(7, 1000, 2)):
            if d * d > rest:
                break
            if rest % d == 0:
                rest, exponents[d] = divide_out(rest, d)
        # Pairs `(factor, multiplicity)`. A factor is split once, whatever its multiplicity.
        stack = [(rest, 1)] if rest > 1 else []
        while stack:
            part, count = stack.pop()
            if self._is_prime_factor(part, batches):
                exponents[part] += count
                continue
            divisor = self._factor_with_rho(part, batches)
            part, times = divide_out(part, divisor)
            stack.append((divisor, count * times))
            if part > 1:
                stack.append((part, count))
        value = LogRational(tuple((p, Fraction(e)) for p, e in sorted(exponents.items())))
        self._factors[n] = value
        return value

    def check_bits(self, bits: int, what: str) -> None:
        """Refuse numbers that are too long to write out, and charge for long ones.

        Args:
            bits: Upper bound on the length of the number.
            what: What the number is, for the reason of the limit.

        Raises:
            BudgetExceeded: If the number may be longer than `model_bits`.
        """
        if bits > self.model_bits:
            raise BudgetExceeded(f"{what} may need {bits} bits, over the limit of {self.model_bits}")
        self.budget.spend(length_steps(bits))

    def product(self, factors: Sequence[tuple[int, int]]) -> int:
        """Multiply powers of positive integers.

        Args:
            factors: Pairs `(base, exponent)` with `base >= 1` and `exponent >= 0`.

        Returns:
            The product.

        Raises:
            BudgetExceeded: If the product may be longer than `model_bits`.
        """
        # `b <= 2**k` with `k` the length of `b - 1`, which is exact for the powers of 2.
        self.check_bits(sum(e * (b - 1).bit_length() for b, e in factors if e and b > 1), "a value")
        return math.prod(b**e for b, e in factors if e)

    def root_ratio(self, value: LogRational) -> tuple[int, int, int]:
        """Write the exponential of a logarithm as a root of a fraction.

        Args:
            value: The logarithm.

        Returns:
            Positive integers `(num, den, degree)` with `value == log(num / den) / degree`.

        Raises:
            BudgetExceeded: If the fraction may be longer than `model_bits`.
        """
        degree = math.lcm(*(e.denominator for _, e in value.exponents))
        powers = [(p, e.numerator * (degree // e.denominator)) for p, e in value.exponents]
        self.check_bits(sum(abs(e) * p.bit_length() for p, e in powers), "a bound")
        num = math.prod(p**e for p, e in powers if e > 0)
        den = math.prod(p**-e for p, e in powers if e < 0)
        return num, den, degree

    def _enclosed(self, value: LogRational) -> tuple[int, int] | None:
        """Round the exponential of a logarithm outward without writing out a long power.

        `exp(value)` is a root whose degree is the common denominator of the exponents. A linear program over ten names
        can have a denominator of thousands, and then the power below the root has millions of bits although the root
        has ten.

        Args:
            value: The logarithm.

        Returns:
            The bounds of `_enclose_exp`, or `None` when the power is short, or the root itself long and the power
            within `model_bits`.

        Raises:
            BudgetExceeded: If the root itself is too long.
        """
        degree = math.lcm(*(e.denominator for _, e in value.exponents))
        powers = [(p, e.numerator * (degree // e.denominator)) for p, e in value.exponents]
        written = sum(abs(e) * p.bit_length() for p, e in powers)
        if written <= _EXACT_BITS:
            return None
        # Bits that the sum of the logarithms loses, when long terms of both signs nearly cancel.
        lost = (sum(abs(e) for _, e in powers) // degree).bit_length()
        _, high = _enclose_log(powers, degree, 64 + lost)
        length = max(0, high) // _log_bounds(2, 64 + lost)[0] + 1
        if length > _ENCLOSED_BITS and written <= self.model_bits:
            return None
        self.check_bits(length, "a bound")
        # Precision for the integer part and 64 bits more, in steps of 64 bits, so that few logarithms are computed.
        blocks = (min(length, _ENCLOSED_BITS) + lost) // 64 + 2
        self.budget.spend(len(powers) * blocks**2 // 4)
        return _enclose_exp(*_enclose_log(powers, degree, blocks << 6), blocks << 6)

    def floor_exp(self, value: LogRational) -> int:
        """Bound the integers at or below the exponential of a logarithm.

        Args:
            value: The logarithm.

        Returns:
            An integer `u >= 0` such that no integer above `u` is at most `exp(value)`. It is the largest integer of at
            most `exp(value)`, or a larger one when a long power would be needed to tell.

        Raises:
            BudgetExceeded: If the numbers are too long.
        """
        enclosed = self._enclosed(value)
        if enclosed is not None:
            return enclosed[1]
        num, den, degree = self.root_ratio(value)
        return self.floor_root(num // den, degree)

    def ceil_exp(self, value: LogRational) -> int:
        """Bound the positive integers at or above the exponential of a logarithm.

        Args:
            value: The logarithm.

        Returns:
            An integer `u >= 1` such that no positive integer below `u` is at least `exp(value)`. It is the smallest
            integer of at least `exp(value)`, or a smaller one when a long power would be needed to tell.

        Raises:
            BudgetExceeded: If the numbers are too long.
        """
        enclosed = self._enclosed(value)
        if enclosed is not None:
            return enclosed[0]
        num, den, degree = self.root_ratio(value)
        return self.ceil_root(-(-num // den), degree)

    def floor_root(self, value: int, degree: int) -> int:
        """Compute the integer part of a root and charge it by the length of the number.

        Args:
            value: Non-negative integer.
            degree: Positive degree.

        Returns:
            Largest `r` with `r**degree <= value`.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        self.budget.spend(_ROOT_PRODUCTS * length_steps(value.bit_length()))
        return floor_root(value, degree)

    def ceil_root(self, value: int, degree: int) -> int:
        """Compute a root rounded up and charge it by the length of the number.

        Args:
            value: Non-negative integer.
            degree: Positive degree.

        Returns:
            Smallest `r >= 0` with `r**degree >= value`.

        Raises:
            BudgetExceeded: If the budget runs out.
        """
        self.budget.spend(_ROOT_PRODUCTS * length_steps(value.bit_length()))
        return ceil_root(value, degree)

    def compare(self, row: Sequence[int], value: LogRational, x: Sequence[int]) -> int:
        """Compare `prod x_i**row_i` with a constant.

        Args:
            row: Integer exponents.
            value: Logarithm of the constant.
            x: Positive integers.

        Returns:
            Sign of `prod x_i**row_i - exp(value)`.

        Raises:
            BudgetExceeded: If the products are too long.
        """
        num, den, degree = self.root_ratio(value)
        if degree != 1:
            raise AssertionError("constants have integer exponents")
        left = den * self.product([(b, e) for b, e in zip(x, row, strict=True) if e > 0])
        right = num * self.product([(b, -e) for b, e in zip(x, row, strict=True) if e < 0])
        return (left > right) - (left < right)

    # -- the procedure ----------------------------------------------------------------------------------------


def integer_bounds(
    arithmetic: Arithmetic, order: Sequence[OrderRow], moduli: Sequence[int]
) -> tuple[list[int], list[int | None]] | None:
    """Bound positive integers by going through their order rows, and round each bound to an integer.

    A row says `left <= right`, or `left < right`, for `left = den * prod x_i**P_i` and `right = num * prod x_i**N_i`,
    where `num / den` is its constant, `P` its positive and `-N` its negative entries. Both sides are integers, so `<`
    says `left + 1 <= right`. Let `low <= x <= high` hold in every solution, as it does at the start with `low = 1`.
    Then `left >= den * prod low_i**P_i` and `right <= num * prod high_i**N_i`. Each side therefore bounds the other
    one, and with the bounds of the other names it bounds a power of each name there. So `low <= x <= high` still
    holds after the roots are rounded, and after `low_i` grows to the next integer without a common factor with the
    modulus.

    For example, `1 <= a < b < c <= 3` gives `b >= 2`, `c >= 3`, `b <= 2` and `a <= 1`, and with `c <= 2` no values are
    left. For real numbers there are some.

    One pass over the rows per name carries a bound along a chain of all names. Later passes could go on for ever, as
    with `a < b` and `b < a`, so no more are made than that.

    Args:
        arithmetic: Arithmetic of the solve.
        order: Order rows over the names.
        moduli: For each name, a number that it has no common factor with.

    Returns:
        The lower bounds, and the upper ones or `None` where there is none. `None` alone when no values are left.

    Raises:
        BudgetExceeded: If the budget runs out.
    """
    low = [1] * len(moduli)
    high: list[int | None] = [None] * len(moduli)
    sides = []
    for row in order:
        if sum(abs(e.numerator) * p.bit_length() for p, e in row.value.exponents) <= _BOUND_BITS:
            num, den, _ = row.value.as_root_ratio()
            left = [(i, a) for i, a in enumerate(row.row) if a > 0]
            right = [(i, -a) for i, a in enumerate(row.row) if a < 0]
            sides.append((den, left, num, right, int(row.strict)))

    def top(i: int, a: int) -> int | None:
        """Bound a power of a name from above.

        Args:
            i: The name.
            a: Its exponent.

        Returns:
            The bound, or `None` when the name has none or the number is long.
        """
        value = high[i]
        return None if value is None or a * value.bit_length() > _BOUND_BITS else value**a

    for _ in moduli:
        before = (list(low), list(high))
        for den, left, num, right, strict in sides:
            arithmetic.spend_entries(_BOUND_ENTRIES * (len(left) + len(right)))
            if sum(a * low[i].bit_length() for i, a in left) > _BOUND_BITS:
                continue
            tops = [top(i, a) for i, a in right]
            known = [power for power in tops if power is not None]
            # Two names without a bound leave every product below without one.
            if len(known) < len(tops) - 1 or sum(power.bit_length() for power in known) > _BOUND_BITS:
                continue
            smallest = den * math.prod(low[i] ** a for i, a in left)
            product = math.prod(known)
            for (i, a), power in zip(right, tops, strict=True):
                if power is None or len(known) == len(tops):
                    need = -(-(smallest + strict) // (num * (product // (power or 1))))
                    low[i] = max(low[i], next_coprime(ceil_root(need, a), moduli[i]))
            if len(known) < len(tops):
                continue
            largest = num * product - strict
            if largest < smallest:
                return None
            for i, a in left:
                # The other factors of the left side are at least as large as with the lower bounds.
                limit, above = floor_root(largest // (smallest // low[i] ** a), a), high[i]
                high[i] = limit if above is None else min(limit, above)
        if any(above is not None and above < below for below, above in zip(low, high, strict=True)):
            return None
        if before == (low, high):
            break
    return low, high

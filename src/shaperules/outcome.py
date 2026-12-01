"""The three answers a rule can give.

Every rule answers with one of:

- `Known(value)`: the result, for every assignment of the names involved.
- `Refused(refusal)`: NumPy raises, for every assignment.
- `Unknown(reason, likely)`: it depends on sizes the rule was not told.

`Known` and `Refused` are proofs. A caller that must agree with NumPy
exactly acts on those two and treats `Unknown` as "ask NumPy".

`Unknown.likely` is for a caller that wants a best reading all the same, a
type checker for one. It is what holds once the doubt is set aside: the
call is assumed to be valid, and no name is assumed to be 0 or 1 or equal
to another name. It is a `Known`, a `Refused`, or None when there is no
single best reading.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why NumPy refuses a call.

    Attributes:
        kind: A stable identifier of the check that failed, such as
            `"broadcast"`, `"matmul-core"`, `"axis-out-of-range"`.
            Listed in the reference; safe to branch on.
        message: The reason in words. These are this library's words, not
            NumPy's: to show NumPy's own message, make the call.
        raises: The name of the exception NumPy raises: `"ValueError"`,
            `"IndexError"`, `"AxisError"`, `"TypeError"`. `AxisError` is
            `numpy.exceptions.AxisError`, a `ValueError` and an `IndexError` both.
        axis: The axis at fault, for a refusal about one axis, else None.
            For `"axis-out-of-range"` and `"axis-repeated"` it is the
            axis as the caller wrote it (`-5`, not a normalised index).
            For `"squeeze-size"` it is the index of the axis whose size
            is not 1. A caller that writes its own message reads it here.
    """

    kind: str
    message: str
    raises: str = "ValueError"
    axis: int | None = None

    def __str__(self) -> str:
        return self.message


class RuleError(Exception):
    """Base of the two exceptions `unwrap` raises."""


class ShapeRefused(RuleError):
    """Raised by `unwrap` on a `Refused` answer.

    Attributes:
        refusal: Why NumPy refuses the call.
    """

    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal


class ShapeUnknown(RuleError):
    """Raised by `unwrap` on an `Unknown` answer.

    Attributes:
        reason: What the answer depends on.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Known(Generic[T_co]):
    """The result of a call, proven for every assignment of the names.

    Attributes:
        value: The result: a shape, a size, or a dtype name, by the rule.
    """

    value: T_co

    def unwrap(self) -> T_co:
        """The result.

        Returns:
            `value`.
        """
        return self.value

    def best(self) -> T_co | None:
        """The result.

        Returns:
            `value`.
        """
        return self.value


@dataclass(frozen=True, slots=True)
class Refused:
    """NumPy raises, for every assignment of the names.

    Attributes:
        refusal: Why.
    """

    refusal: Refusal

    def unwrap(self) -> None:
        """Raise the refusal.

        Raises:
            ShapeRefused: Always.
        """
        raise ShapeRefused(self.refusal)

    def best(self) -> None:
        """No result.

        Returns:
            None.
        """
        return None


@dataclass(frozen=True, slots=True)
class Unknown(Generic[T_co]):
    """The answer depends on sizes the rule was not told.

    Attributes:
        reason: What it depends on, in words.
        likely: The best reading once the doubt is set aside, or None. Not
            a proof: see the module's description.
    """

    reason: str
    likely: Known[T_co] | Refused | None = None

    def unwrap(self) -> None:
        """Raise, since nothing is proven.

        Raises:
            ShapeUnknown: Always.
        """
        raise ShapeUnknown(self.reason)

    def best(self) -> T_co | None:
        """The likely result, when there is one.

        Returns:
            The value of `likely` when it is a `Known`, else None.
        """
        return self.likely.value if isinstance(self.likely, Known) else None


Outcome: TypeAlias = Known[T] | Refused | Unknown[T]
"""What a rule returns."""


def refused(kind: str, message: str, raises: str = "ValueError", *, axis: int | None = None) -> Refused:
    """Build a `Refused` answer.

    Args:
        kind: The identifier of the check that failed.
        message: The reason in words.
        raises: The name of the exception NumPy raises.
        axis: The axis at fault, for a refusal about one axis.

    Returns:
        The answer.
    """
    return Refused(Refusal(kind, message, raises, axis))

"""Sizes: plain integers, formulas over names, and the size nothing is known about.

A `Dim` is the size of one axis:

- an `int` when it is known;
- a canonical form (`shaperules.forms`) when it is a formula over names,
  `n`, `2*n + 1`, `(n + 1) // 2`, `h*w`;
- `ANY` when nothing is known about it.

A name stands for one non-negative integer, the same one wherever it
appears. So `n` equals `n`, and `n + 1` never equals `n`. `ANY` is the
opposite: two `ANY` sizes are not known to be equal, even to each other.

Arithmetic keeps sizes canonical, so a constant is always an `int` and two
equal formulas compare equal with `==`. Where a result has no canonical form
(`n*m + 1`), the answer is `ANY`: no formula is ever approximated.
"""
from __future__ import annotations

import ast
import itertools
from collections.abc import Callable, Iterable, Mapping
from math import gcd
from typing import TYPE_CHECKING, Final, TypeAlias

from . import forms
from ._context import ACTIVE
from .forms import DivForm, Form, LinForm, MonoForm

if TYPE_CHECKING:
    from .facts import Facts


class AnyDim:
    """The size nothing is known about. Use the one instance, `ANY`."""

    __slots__ = ()
    _instance: AnyDim | None = None

    def __new__(cls) -> AnyDim:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "ANY"

    def __reduce__(self) -> tuple[type[AnyDim], tuple[()]]:
        return (AnyDim, ())


ANY: Final = AnyDim()
"""A size nothing is known about, not even that it equals itself."""

Dim: TypeAlias = int | LinForm | DivForm | MonoForm | AnyDim
"""The size of one axis: an integer, a formula over names, or `ANY`."""

DimLike: TypeAlias = int | str | LinForm | DivForm | MonoForm | AnyDim
"""What the functions of this library accept for a size.

A string is a formula, read by `parse`: `"n"`, `"2*n+1"`, `"(n+1)//2"`,
`"h*w"`, and `"?"` for `ANY`.
"""

Shape: TypeAlias = tuple[Dim, ...]
"""The shape of an array of known rank."""

ShapeLike: TypeAlias = Iterable[DimLike]
"""What the functions of this library accept for a shape."""

_fresh_ids = itertools.count(1)


def normalize(value: Form | int | AnyDim) -> Dim:
    """Bring a size to its one spelling.

    Args:
        value: An integer, a form, or `ANY`.

    Returns:
        An `int` for a constant, else the form itself.
    """
    if isinstance(value, LinForm) and not value.coeffs:
        return value.const
    if isinstance(value, MonoForm):
        if value.coeff == 0:
            return 0
        if len(value.vars) < 2:
            return normalize(forms.from_product(value.coeff, value.vars))
    if isinstance(value, DivForm):
        if not value.inner.coeffs:
            return value.inner.const // value.div + value.plus
        if value.div == 1:
            return normalize(forms.lin_add(value.inner, LinForm((), value.plus)))
        if not 0 <= value.inner.const < value.div:
            # Whole multiples of the divisor leave the division:
            # (v + q*d + r) // d == v // d + q, so `(n+2)//2` is `n//2+1`.
            whole, rest = divmod(value.inner.const, value.div)
            return DivForm(LinForm(value.inner.coeffs, rest), value.div, value.plus + whole)
    return value


def sym(name: str) -> Dim:
    """A named size: one non-negative integer, the same wherever the name appears.

    Args:
        name: The name. Any non-empty text without spaces; a dotted name
            (`pkg.mod.N`) is fine.

    Returns:
        The size `name`.

    Raises:
        ValueError: When the name is empty or holds whitespace.
    """
    if not name or any(ch.isspace() for ch in name):
        raise ValueError(f"not a size name: {name!r}")
    return LinForm(((name, 1),), 0)


def fresh(label: str = "d") -> Dim:
    """A named size no other call returns.

    For a length that is fixed but not known yet, such as how many elements
    a mask selects: it equals itself and is not known to equal anything
    else.

    Args:
        label: A prefix for the generated name, to make it readable.

    Returns:
        A new named size, `label#1`, `label#2`, and so on.
    """
    return sym(f"{label}#{next(_fresh_ids)}")


def dim(value: DimLike) -> Dim:
    """Read a size from what a caller wrote.

    Args:
        value: An integer, a formula as text, a form, or `ANY`.

    Returns:
        The size, in its one spelling.

    Raises:
        ValueError: When an integer is negative or a text is not a formula.
        TypeError: When the value is none of the accepted kinds.
    """
    if isinstance(value, bool):
        raise TypeError("a size is an integer, a formula or ANY, not a bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"a size is not negative: {value}")
        return value
    if isinstance(value, str):
        return parse(value)
    if isinstance(value, (LinForm, DivForm, MonoForm, AnyDim)):
        out = normalize(value)
        if isinstance(out, int) and out < 0:
            raise ValueError(f"a size is not negative: {out}")
        return out
    index = getattr(value, "__index__", None)
    if index is not None:
        return dim(int(index()))
    raise TypeError(f"a size is an integer, a formula or ANY, not {type(value).__name__}")


def shape(*dims: DimLike) -> Shape:
    """Build a shape from its sizes.

    Args:
        *dims: The size of each axis, as `dim` reads it.

    Returns:
        The shape.
    """
    return tuple(dim(d) for d in dims)


def as_shape(value: ShapeLike | str) -> Shape:
    """Read a shape from what a caller wrote.

    Args:
        value: The sizes, in order, or one text that lists them:
            `"batch, n, 3"` is `("batch", "n", 3)`.

    Returns:
        The shape.
    """
    if isinstance(value, str):
        text = value.strip().strip("()")
        if not text.strip():
            return ()
        return tuple(dim(part.strip()) for part in text.split(",") if part.strip())
    return tuple(dim(d) for d in value)


def is_known(value: Dim) -> bool:
    """Whether a size is a plain integer.

    Args:
        value: The size.

    Returns:
        True for an `int`.
    """
    return isinstance(value, int)


def names(value: Dim | Shape) -> tuple[str, ...]:
    """The names a size or a shape mentions, each once, sorted.

    Args:
        value: A size or a shape.

    Returns:
        The names.
    """
    if isinstance(value, tuple) and not isinstance(value, (LinForm, DivForm, MonoForm)):
        found: set[str] = set()
        for d in value:
            found.update(forms.names(d))
        return tuple(sorted(found))
    return forms.names(value)


def add(a: DimLike, b: DimLike) -> Dim:
    """The sum of two sizes.

    Args:
        a: The first size.
        b: The second size.

    Returns:
        The sum, or `ANY` when it has no canonical form.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if isinstance(x, AnyDim) or isinstance(y, AnyDim):
        return ANY
    if isinstance(x, int) and isinstance(y, int):
        return x + y
    if isinstance(x, int):
        x, y = y, x
    if isinstance(y, int):
        if y == 0:
            return x
        if isinstance(x, LinForm):
            return normalize(forms.lin_add(x, LinForm((), y)))
        if isinstance(x, DivForm):
            return normalize(DivForm(x.inner, x.div, x.plus + y))
        return ANY
    if isinstance(x, LinForm) and isinstance(y, LinForm):
        return normalize(forms.lin_add(x, y))
    if isinstance(x, MonoForm) and isinstance(y, MonoForm) and x.vars == y.vars:
        return normalize(forms.mono_normalize(x.coeff + y.coeff, x.vars))
    return ANY


def neg(a: DimLike) -> Dim | int:
    """The negation of a size, for use inside a sum.

    Args:
        a: The size.

    Returns:
        The negated formula (not a size by itself), or `ANY`.
    """
    x = dim_or_int(a)
    if isinstance(x, int):
        return -x
    if isinstance(x, LinForm):
        return normalize(forms.lin_scale(x, -1))
    if isinstance(x, MonoForm):
        return normalize(forms.mono_normalize(-x.coeff, x.vars))
    return ANY


def sub(a: DimLike, b: DimLike) -> Dim:
    """The difference of two sizes.

    The result is a formula: `sub("n", 1)` is `n - 1`, which is -1 when `n`
    is 0. A rule that subtracts checks the bounds itself.

    Args:
        a: The size to subtract from.
        b: The size to subtract.

    Returns:
        The difference, or `ANY` when it has no canonical form.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if isinstance(x, AnyDim) or isinstance(y, AnyDim):
        return ANY
    if isinstance(x, int) and isinstance(y, int):
        return x - y
    negated = neg(y)
    if isinstance(negated, AnyDim):
        return ANY
    return add(x, negated)


def mul(a: DimLike, b: DimLike) -> Dim:
    """The product of two sizes.

    Args:
        a: The first size.
        b: The second size.

    Returns:
        The product, or `ANY` when it has no canonical form. A product
        with a known 0 is 0 whatever the other size is.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if (isinstance(x, int) and x == 0) or (isinstance(y, int) and y == 0):
        return 0
    if isinstance(x, AnyDim) or isinstance(y, AnyDim):
        return ANY
    if isinstance(x, int) and isinstance(y, int):
        return x * y
    if isinstance(x, int):
        x, y = y, x
    if isinstance(y, int):
        if y == 1:
            return x
        if isinstance(x, LinForm):
            return normalize(forms.lin_scale(x, y))
        if isinstance(x, MonoForm):
            return normalize(forms.mono_normalize(x.coeff * y, x.vars))
        return ANY
    if isinstance(x, (LinForm, MonoForm)) and isinstance(y, (LinForm, MonoForm)):
        product = forms.mul(x, y)
        return ANY if product is None else normalize(product)
    return ANY


def prod(dims: Iterable[DimLike]) -> Dim:
    """The product of sizes: the number of elements of a shape.

    Args:
        dims: The sizes.

    Returns:
        The product, 1 for no sizes, `ANY` when it has no canonical form.
    """
    out: Dim = 1
    for d in dims:
        out = mul(out, d)
    return out


def floordiv(a: DimLike, b: int) -> Dim:
    """A size divided by a positive integer, rounded down.

    Args:
        a: The size.
        b: The divisor.

    Returns:
        The quotient: exact where every term divides (`4*n // 2` is `2*n`),
        a `DivForm` otherwise, `ANY` when it has no canonical form.

    Raises:
        ValueError: When the divisor is not positive.
    """
    if b <= 0:
        raise ValueError(f"the divisor must be positive: {b}")
    x = dim_or_int(a)
    if isinstance(x, AnyDim):
        return ANY
    if isinstance(x, int):
        return x // b
    if b == 1:
        return x
    if isinstance(x, LinForm):
        if all(c % b == 0 for _, c in x.coeffs):
            # Whole multiples leave the division: (b*q + r) // b == q + r // b.
            whole = LinForm(tuple((n, c // b) for n, c in x.coeffs), x.const // b)
            return normalize(whole)
        # A factor shared by every coefficient and the divisor cancels:
        # (g*q + r) // (g*d) == (q + r // g) // d.
        shared = b
        for _, c in x.coeffs:
            shared = gcd(shared, c)
        if shared > 1:
            x = LinForm(tuple((n, c // shared) for n, c in x.coeffs), x.const // shared)
            b //= shared
        return normalize(DivForm(x, b, 0))
    if isinstance(x, MonoForm):
        if x.coeff % b == 0:
            return normalize(forms.mono_normalize(x.coeff // b, x.vars))
        return ANY
    if x.plus == 0:
        # (v // p) // q == v // (p * q) for positive p and q.
        return normalize(DivForm(x.inner, x.div * b, 0))
    return ANY


def exact_div(a: DimLike, b: DimLike) -> Dim | None:
    """A size divided by another when the division leaves no remainder.

    The quotient holds wherever the divisor is not 0: `n*k / n` is `k`, and
    at `n = 0` there is no quotient to speak of. A caller that needs the
    division to exist checks the divisor with `at_least(b, 1)`.

    Args:
        a: The dividend.
        b: The divisor.

    Returns:
        The quotient, or None when the division may leave a remainder, the
        divisor is a known 0, or either side has no product form.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if isinstance(x, (AnyDim, DivForm)) or isinstance(y, (AnyDim, DivForm)):
        return None
    if isinstance(y, int) and y == 0:
        return None
    fx = LinForm((), x) if isinstance(x, int) else x
    fy = LinForm((), y) if isinstance(y, int) else y
    if isinstance(fy, LinForm) and not fy.coeffs and isinstance(fx, LinForm):
        if all(c % fy.const == 0 for _, c in fx.coeffs) and fx.const % fy.const == 0:
            return normalize(LinForm(tuple((n, c // fy.const) for n, c in fx.coeffs), fx.const // fy.const))
        return None
    quotient = forms.exact_div(fx, fy)
    return None if quotient is None else normalize(quotient)


def dim_or_int(value: DimLike | int) -> Dim | int:
    """Like `dim`, but a negative integer is let through.

    For the terms of a sum, where `-1` is a legal operand.

    Args:
        value: An integer of either sign, a formula as text, a form, or `ANY`.

    Returns:
        The integer or the size.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return dim(value)


def equal(a: Dim, b: Dim, facts: Facts | None = None) -> bool:
    """Whether two sizes are equal for every assignment of their names.

    Args:
        a: The first size.
        b: The second size.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when they are provably equal. False means "not proven": `n`
        and `m` may be equal, and `ANY` is not known to equal anything.
    """
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return False
    if a == b:
        return True
    known = facts if facts is not None else ACTIVE.get()
    if known is None:
        return False
    if known.bounds(sub(a, b)) == (0, 0):
        return True
    # Sizes whose difference has no form, `m // 2` and 0, are equal where
    # the facts pin both to one value.
    low, high = known.bounds(a)
    return low is not None and low == high and known.bounds(b) == (low, high)


def unequal(a: Dim, b: Dim, facts: Facts | None = None) -> bool:
    """Whether two sizes differ for every assignment of their names.

    Args:
        a: The first size.
        b: The second size.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when no assignment makes them equal: `3` and `4`, `n` and
        `n + 1`, `2*n` and `2*n + 1`. False means "not proven".
    """
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return False
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    known = facts if facts is not None else ACTIVE.get()
    if isinstance(a, int):
        return not can_be(b, a, known)
    if isinstance(b, int):
        return not can_be(a, b, known)
    if forms.provably_ne(a, b):
        return True
    if known is None:
        return False
    low, high = known.bounds(sub(a, b))
    if (low is not None and low > 0) or (high is not None and high < 0):
        return True
    (low_a, high_a), (low_b, high_b) = known.bounds(a), known.bounds(b)
    return (high_a is not None and low_b is not None and high_a < low_b) or (
        high_b is not None and low_a is not None and high_b < low_a
    )


def can_be(value: Dim, target: int, facts: Facts | None = None) -> bool:
    """Whether a size may equal an integer for some assignment of its names.

    Args:
        value: The size.
        target: The integer.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        False only when the size provably never has this value. `ANY` may
        be anything.
    """
    if isinstance(value, AnyDim):
        return target >= 0
    if isinstance(value, int):
        return value == target
    known = facts if facts is not None else ACTIVE.get()
    if known is not None:
        low, high = known.bounds(value)
        if (low is not None and target < low) or (high is not None and target > high):
            return False
    return forms.can_equal(value, target)


def at_least(value: Dim, bound: int, facts: Facts | None = None) -> bool:
    """Whether a size is provably no smaller than an integer.

    Every size is at least 0. Beyond that, the proof is the form's own
    lower bound: `n + 2` is at least 2, `n` is not known to be at least 1,
    unless the facts say so.

    Args:
        value: The size.
        bound: The integer to compare with.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when the size is at least `bound` for every assignment.
    """
    if bound <= 0:
        return True
    if isinstance(value, AnyDim):
        return False
    if isinstance(value, int):
        return value >= bound
    low = bounds(value, facts)[0]
    return low is not None and low >= bound


def at_most(value: Dim, bound: int, facts: Facts | None = None) -> bool:
    """Whether a size is provably no larger than an integer.

    Args:
        value: The size.
        bound: The integer to compare with.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when the size is at most `bound` for every assignment.
    """
    if isinstance(value, AnyDim):
        return False
    if isinstance(value, int):
        return value <= bound
    high = bounds(value, facts)[1]
    return high is not None and high <= bound


def bounds(value: Dim, facts: Facts | None = None) -> tuple[int | None, int | None]:
    """The least and greatest value of a size, or of a difference of sizes.

    Without facts every name is at least 0 and has no upper bound, so `n`
    is `(0, None)` and `n - 1` is `(None, None)`.

    Args:
        value: The size or formula.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        `(least, greatest)`, either None where there is no bound.
    """
    if isinstance(value, int):
        return value, value
    if isinstance(value, AnyDim):
        return None, None
    known = facts if facts is not None else ACTIVE.get()
    if known is not None:
        return known.bounds(value)
    return forms.lower_bound(value), forms.upper_bound(value)


def substitute(value: Dim, sizes: Mapping[str, int]) -> Dim:
    """Replace names by integers.

    Args:
        value: The size.
        sizes: A size for some or all of the names.

    Returns:
        The size with those names replaced: an `int` once every name has a
        value, a smaller formula otherwise. `ANY` stays `ANY`.

    Raises:
        ValueError: When the names given make the size negative.
    """
    if isinstance(value, (int, AnyDim)):
        return value
    if all(name in sizes for name in forms.names(value)):
        result = forms.evaluate(value, sizes)
        if result < 0:
            raise ValueError(f"{fmt(value)} is negative for these sizes")
        return result
    if isinstance(value, LinForm):
        const = value.const
        kept: list[tuple[str, int]] = []
        for name, coeff in value.coeffs:
            if name in sizes:
                const += coeff * sizes[name]
            else:
                kept.append((name, coeff))
        return normalize(LinForm(tuple(kept), const))
    if isinstance(value, DivForm):
        inner = substitute(value.inner, sizes)
        if isinstance(inner, (int, LinForm)):
            lin = LinForm((), inner) if isinstance(inner, int) else inner
            return normalize(DivForm(lin, value.div, value.plus))
        return ANY
    coeff = value.coeff
    rest: list[str] = []
    for name in value.vars:
        if name in sizes:
            coeff *= sizes[name]
        else:
            rest.append(name)
    return normalize(forms.from_product(coeff, tuple(rest)))


def substitute_shape(value: Shape, sizes: Mapping[str, int]) -> Shape:
    """Replace names by integers in every size of a shape.

    Args:
        value: The shape.
        sizes: A size for some or all of the names.

    Returns:
        The shape with those names replaced.
    """
    return tuple(substitute(d, sizes) for d in value)


def fmt(value: Dim, display: Callable[[str], str] | None = None) -> str:
    """A size as text: `3`, `n`, `2*n+1`, `(n+1)//2`, `h*w`, `?`.

    Args:
        value: The size.
        display: Maps a name to the text shown for it. None shows names as
            they are.

    Returns:
        The text. `parse` reads it back to the same size when every name
        is a dotted identifier and `display` is None; a name from `fresh`
        is deliberately not one.
    """
    if isinstance(value, AnyDim):
        return "?"
    if isinstance(value, int):
        return str(value)
    return forms.format_form(value, display)


def fmt_shape(value: Shape, display: Callable[[str], str] | None = None) -> str:
    """A shape as text, the way NumPy prints one: `(3, n, 2*n+1)`, `(n,)`, `()`.

    Args:
        value: The shape.
        display: Maps a name to the text shown for it.

    Returns:
        The text.
    """
    if len(value) == 1:
        return f"({fmt(value[0], display)},)"
    return "(" + ", ".join(fmt(d, display) for d in value) + ")"


def parse(text: str) -> Dim:
    """Read a size from a formula.

    The formula is integers, names, `+`, `-`, `*`, `//` by a positive
    integer, and parentheses. `?` alone is `ANY`. A name is a Python
    identifier, optionally dotted.

    Args:
        text: The formula, such as `"n"`, `"2*n+1"`, `"(n+1)//2"`, `"h*w"`.

    Returns:
        The size. A formula with no canonical form (`"n*m+1"`) is `ANY`.

    Raises:
        ValueError: When the text is not such a formula, or is negative
            whatever its names are (`"-3"`, `"-n-1"`).
    """
    source = text.strip()
    if source == "?":
        return ANY
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"not a size formula: {text!r}") from error
    value = _fold(tree.body, text)
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"a size is not negative: {text!r}")
        return value
    if forms.never_size(value):
        raise ValueError(f"a size is not negative, and this formula always is: {text!r}")
    return value


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return None if head is None else f"{head}.{node.attr}"
    return None


def _fold(node: ast.AST, text: str) -> Dim | int:
    if type(node) is ast.Constant and type(node.value) is int:
        return node.value
    name = _dotted(node)
    if name is not None:
        return sym(name)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _fold(node.operand, text)
        return operand if isinstance(node.op, ast.UAdd) else neg(operand)
    if isinstance(node, ast.BinOp):
        left = _fold(node.left, text)
        right = _fold(node.right, text)
        if isinstance(node.op, ast.Add):
            return _signed_add(left, right)
        if isinstance(node.op, ast.Sub):
            return _signed_add(left, neg(right))
        if isinstance(node.op, ast.Mult):
            return _signed_mul(left, right)
        if isinstance(node.op, ast.FloorDiv):
            if not isinstance(right, int) or right <= 0:
                raise ValueError(f"a size is divided by a positive integer only: {text!r}")
            if isinstance(left, int):
                return left // right
            return floordiv(left, right)
    raise ValueError(f"not a size formula: {text!r}")


def _signed_add(a: Dim | int, b: Dim | int) -> Dim | int:
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    return add(a, b)


def _signed_mul(a: Dim | int, b: Dim | int) -> Dim | int:
    if isinstance(a, int) and isinstance(b, int):
        return a * b
    return mul(a, b)


def _form(value: Dim) -> Form:
    assert isinstance(value, (LinForm, DivForm, MonoForm))
    return value

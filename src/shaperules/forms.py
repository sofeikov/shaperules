"""Canonical forms for symbolic sizes, and the arithmetic that keeps them canonical.

A size that is not a plain integer is written as one of three forms:

- `LinForm`: a sum of names with integer coefficients plus a constant, `2*n + m - 1`.
- `DivForm`: a floored division of a linear form by a positive integer, `(n + 1) // 2 + 3`.
- `MonoForm`: a product of two or more names with an integer coefficient, `2*h*w`.

A linear form and a product have exactly one spelling, however they were
built, so two of them are the same size for every assignment of their names
exactly when they compare equal. For a division that holds one way only:
equal forms are equal sizes, but a `DivForm` built by hand can spell one
size two ways, `(2*n)//4` and `n//2`. The arithmetic of `shaperules.dims`
reduces every division it builds (a shared factor cancels, a whole multiple
of the divisor leaves the constant). Some sizes cannot be written at all
(`n*m + n`): a function that cannot give a form answers `None`, and never
an approximation.

This module is the low-level layer. It has no notion of an unknown size and
does no coercion; `shaperules.dims` builds the friendlier `Dim` on top of it.
"""
from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from math import gcd
from typing import NamedTuple


class LinForm(NamedTuple):
    """A linear size: `sum(coeff * name) + const`.

    Attributes:
        coeffs: `(name, coefficient)` pairs, sorted by name, no zero coefficient.
        const: The constant term.
    """

    coeffs: tuple[tuple[str, int], ...]
    const: int


class DivForm(NamedTuple):
    """A floored division of a linear size: `inner // div + plus`.

    Attributes:
        inner: The dividend.
        div: The divisor, a positive integer.
        plus: A constant added after the division.
    """

    inner: LinForm
    div: int
    plus: int


class MonoForm(NamedTuple):
    """A product of names: `coeff * prod(vars)`.

    Only single products are written this way, never a sum of products. A
    product of fewer than two names is a `LinForm`, so each size keeps one
    spelling. Zero is `MonoForm(0, ())`.

    Attributes:
        coeff: The integer coefficient.
        vars: The names, sorted, a repeated name once per power.
    """

    coeff: int
    vars: tuple[str, ...]


Form = LinForm | DivForm | MonoForm
"""Any of the three canonical forms."""


def lin_add(a: LinForm, b: LinForm) -> LinForm:
    """Add two linear forms.

    Args:
        a: The first form.
        b: The second form.

    Returns:
        The canonical sum.
    """
    merged: dict[str, int] = {}
    for name, coeff in a.coeffs + b.coeffs:
        merged[name] = merged.get(name, 0) + coeff
    return LinForm(
        tuple(sorted((n, c) for n, c in merged.items() if c != 0)),
        a.const + b.const,
    )


def lin_scale(form: LinForm, c: int) -> LinForm:
    """Multiply a linear form by an integer.

    Args:
        form: The form.
        c: The factor.

    Returns:
        The canonical product.
    """
    if c == 0:
        return LinForm((), 0)
    return LinForm(tuple((n, k * c) for n, k in form.coeffs), form.const * c)


def mono_normalize(coeff: int, vars: tuple[str, ...]) -> MonoForm:
    """Build a canonical product: names sorted, zero collapsed.

    Args:
        coeff: The integer coefficient.
        vars: The names, in any order.

    Returns:
        The canonical `MonoForm`.
    """
    if coeff == 0:
        return MonoForm(0, ())
    return MonoForm(coeff, tuple(sorted(vars)))


def as_product(form: LinForm | MonoForm) -> tuple[int, tuple[str, ...]] | None:
    """Read a form as a single product.

    A constant, one name with a coefficient, and a `MonoForm` are products.
    A sum (`n + m`, `n + 2`) is not.

    Args:
        form: The form to read.

    Returns:
        `(coefficient, names)`, or None when the form is a sum.
    """
    if isinstance(form, MonoForm):
        return form.coeff, form.vars
    if not form.coeffs:
        return form.const, ()
    if len(form.coeffs) == 1 and form.const == 0:
        name, c = form.coeffs[0]
        return c, (name,)
    return None


def from_product(coeff: int, vars: tuple[str, ...]) -> LinForm | MonoForm:
    """Build the canonical form of a single product.

    Args:
        coeff: The integer coefficient.
        vars: The names, a repeated name once per power.

    Returns:
        A `LinForm` for fewer than two names, else a `MonoForm`.
    """
    if coeff == 0:
        return LinForm((), 0)
    if len(vars) <= 1:
        if not vars:
            return LinForm((), coeff)
        return LinForm(((vars[0], coeff),), 0)
    return mono_normalize(coeff, vars)


def mul(a: LinForm | MonoForm, b: LinForm | MonoForm) -> LinForm | MonoForm | None:
    """Multiply two products.

    Args:
        a: The first form.
        b: The second form.

    Returns:
        The canonical product, or None when either side is a sum.
    """
    pa = as_product(a)
    pb = as_product(b)
    if pa is None or pb is None:
        return None
    ca, va = pa
    cb, vb = pb
    return from_product(ca * cb, tuple(sorted(va + vb)))


def exact_div(numer: LinForm | MonoForm, denom: LinForm | MonoForm) -> LinForm | MonoForm | None:
    """Divide one product by another when the quotient is exact.

    Covers an integer divisor (`2*n / 2`) and cancelled names (`n*k / n`,
    `b*c*h*w / b`).

    Args:
        numer: The dividend.
        denom: The divisor.

    Returns:
        The canonical quotient, or None when either side is a sum, the
        divisor is zero, or the division leaves a remainder.
    """
    pn = as_product(numer)
    pd = as_product(denom)
    if pn is None or pd is None:
        return None
    cn, vn = pn
    cd, vd = pd
    if cd == 0:
        return None
    if cn % cd != 0:
        return None
    rest = list(vn)
    for v in vd:
        try:
            rest.remove(v)
        except ValueError:
            return None
    return from_product(cn // cd, tuple(sorted(rest)))


def names(form: object) -> tuple[str, ...]:
    """The names a form mentions, each once, sorted.

    Args:
        form: A canonical form. Anything else has no names.

    Returns:
        The names.
    """
    if isinstance(form, LinForm):
        return tuple(name for name, _ in form.coeffs)
    if isinstance(form, DivForm):
        return tuple(name for name, _ in form.inner.coeffs)
    if isinstance(form, MonoForm):
        return tuple(sorted(set(form.vars)))
    return ()


def provably_ne(
    fa: object,
    fb: object,
    nonzero: bool = False,
    *,
    is_wild: Callable[[str], bool] | None = None,
) -> bool:
    """Whether two forms differ for every assignment of their names.

    `n + 1` against `n` can never be equal, and neither can `n//2 + 1`
    against `n//2`. Two different names, a division against a linear form,
    and anything that mentions a wild name stay unproven: some sizes may
    make them equal.

    A difference in coefficients alone is another matter: `2*n` and `n` are
    equal exactly when `n` is 0, and an empty axis is a legal size. Such a
    pair counts only under `nonzero=True`, for a caller that has already
    ruled a zero factor out.

    Args:
        fa: The first form, or None.
        fb: The second form, or None.
        nonzero: Also count pairs that are equal only when a name is 0.
        is_wild: Says whether a name can stand for several sizes at once
            (an unknown minted once and met in a loop, say). Nothing is
            proven from a form that mentions one. None means no name is wild.

    Returns:
        True when no assignment makes the two forms equal. False means
        "not proven", never "equal".
    """
    if fa is None or fb is None:
        return False
    if fa == fb:
        return False
    if is_wild is not None and (any(is_wild(n) for n in names(fa)) or any(is_wild(n) for n in names(fb))):
        return False
    if isinstance(fa, LinForm) and isinstance(fb, LinForm):
        if fa.coeffs == fb.coeffs and fa.const != fb.const:
            return True
        if (
            nonzero
            and len(fa.coeffs) == 1
            and len(fb.coeffs) == 1
            and fa.coeffs[0][0] == fb.coeffs[0][0]
            and fa.const == fb.const
            and fa.coeffs[0][1] != fb.coeffs[0][1]
        ):
            return True
        return False
    if isinstance(fa, MonoForm) and isinstance(fb, MonoForm):
        return nonzero and fa.vars == fb.vars and fa.coeff != fb.coeff
    if isinstance(fa, DivForm) and isinstance(fb, DivForm):
        return fa.inner == fb.inner and fa.div == fb.div and fa.plus != fb.plus
    return False


def never_size(form: object) -> bool:
    """Whether a form is below 0 whatever its names are.

    Names are sizes, so never negative: a linear form with no positive
    coefficient is at most its constant. `-n - 1` and `-3` qualify; `-n`
    (0 on an empty axis) and `n - 1` do not.

    Args:
        form: A canonical form.

    Returns:
        True when no array can have this size.
    """
    if isinstance(form, LinForm):
        return form.const < 0 and all(c < 0 for _, c in form.coeffs)
    return False


def lower_bound(form: Form) -> int | None:
    """The least value a form takes over non-negative names, when it has one.

    Args:
        form: A canonical form.

    Returns:
        The bound, which some assignment reaches, or None when the form is
        unbounded below.
    """
    if isinstance(form, LinForm):
        return form.const if all(c > 0 for _, c in form.coeffs) else None
    if isinstance(form, DivForm):
        inner = lower_bound(form.inner)
        return None if inner is None else inner // form.div + form.plus
    return 0 if form.coeff >= 0 else None


def upper_bound(form: Form) -> int | None:
    """The greatest value a form takes over non-negative names, when it has one.

    Args:
        form: A canonical form.

    Returns:
        The bound, which some assignment reaches, or None when the form is
        unbounded above.
    """
    if isinstance(form, LinForm):
        return form.const if all(c < 0 for _, c in form.coeffs) else None
    if isinstance(form, DivForm):
        inner = upper_bound(form.inner)
        return None if inner is None else inner // form.div + form.plus
    return 0 if form.coeff <= 0 else None


def can_equal(form: Form, value: int) -> bool:
    """Whether some assignment of non-negative names may give a form a value.

    The answer errs on the side of True: False is a proof that no
    assignment works, True is the absence of one.

    Args:
        form: A canonical form.
        value: The integer to reach.

    Returns:
        False when the form provably never has this value.
    """
    low = lower_bound(form)
    if low is not None and value < low:
        return False
    high = upper_bound(form)
    if high is not None and value > high:
        return False
    if isinstance(form, LinForm):
        if not form.coeffs:
            return form.const == value
        step = 0
        for _, c in form.coeffs:
            step = gcd(step, c)
        return (value - form.const) % step == 0
    if isinstance(form, MonoForm):
        if form.coeff == 0:
            return value == 0
        # A product of names takes every non-negative multiple of its
        # coefficient only when one name can carry the whole value.
        return value % form.coeff == 0 and value // form.coeff >= 0
    return True


def evaluate(form: Form, sizes: Mapping[str, int]) -> int:
    """The value of a form under an assignment of its names.

    Args:
        form: A canonical form.
        sizes: A size for every name the form mentions.

    Returns:
        The integer the form stands for. It can be negative: `n - 1` at
        `n = 0` is -1, which is not a size.

    Raises:
        KeyError: When a name has no size.
    """
    if isinstance(form, LinForm):
        return sum(c * sizes[name] for name, c in form.coeffs) + form.const
    if isinstance(form, DivForm):
        return evaluate(form.inner, sizes) // form.div + form.plus
    out = form.coeff
    for name in form.vars:
        out *= sizes[name]
    return out


def format_form(form: Form, display: Callable[[str], str] | None = None) -> str:
    """A readable formula: `2*n+3`, `n-1`, `(n+1)//2`, `n//2+1`, `h*w`.

    Args:
        form: A canonical form.
        display: Maps a name to the text shown for it. None shows names as
            they are.

    Returns:
        The formula. `shaperules.dims.parse` reads it back to the same size
        when `display` is None and every name is a dotted identifier.
    """
    show = display if display is not None else (lambda name: name)
    if isinstance(form, MonoForm):
        body = "*".join(show(v) for v in form.vars)
        if not form.vars:
            return str(form.coeff)
        if form.coeff == 1:
            return body
        if form.coeff == -1:
            return f"-{body}"
        return f"{form.coeff}*{body}"
    if isinstance(form, DivForm):
        inner = format_form(form.inner, display)
        compound = len(form.inner.coeffs) + (form.inner.const != 0) > 1
        negative = inner.startswith("-")
        out = f"({inner})" if compound or negative else inner
        out += f"//{form.div}"
        if form.plus:
            out += f"{form.plus:+d}"
        return out
    parts: list[str] = []
    for name, coeff in form.coeffs:
        short = show(name)
        if coeff == 1:
            parts.append(short)
        elif coeff == -1:
            parts.append(f"-{short}")
        else:
            parts.append(f"{coeff}*{short}")
    out = parts[0] if parts else ""
    for part in parts[1:]:
        out += part if part.startswith("-") else f"+{part}"
    if form.const or not parts:
        out += f"{form.const:+d}" if parts else str(form.const)
    return out


_FORM_NAMES = {
    "LinForm": "lin",
    "_LinForm": "lin",
    "DivForm": "div",
    "_DivForm": "div",
    "MonoForm": "mono",
    "_MonoForm": "mono",
}


def from_repr(text: str | ast.AST) -> Form:
    """Rebuild a form from its `repr`.

    A form's `repr` is a stable text a caller can store (in a name, a cache
    key, a file) and read back. Only the three canonical shapes over
    integers, strings and tuples are accepted, so the text is never
    evaluated as code. A leading underscore on the class name is accepted
    too, for texts written before these classes were public.

    Args:
        text: The `repr` of a form, or its parsed expression.

    Returns:
        The form.

    Raises:
        ValueError: When the text is not the `repr` of a form.
    """
    if isinstance(text, str):
        try:
            node: ast.AST = ast.parse(text, mode="eval").body
        except SyntaxError as error:
            raise ValueError("not a form") from error
    else:
        node = text

    def num(n: ast.AST) -> int:
        if type(n) is ast.Constant and type(n.value) is int:
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = num(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        raise ValueError("not an int")

    def strs(n: ast.AST) -> tuple[str, ...]:
        if not isinstance(n, ast.Tuple):
            raise ValueError("not a tuple")
        out = []
        for e in n.elts:
            if type(e) is not ast.Constant or type(e.value) is not str:
                raise ValueError("not a str")
            out.append(e.value)
        return tuple(out)

    def coeffs(n: ast.AST) -> tuple[tuple[str, int], ...]:
        if not isinstance(n, ast.Tuple):
            raise ValueError("not a tuple")
        out = []
        for e in n.elts:
            if not isinstance(e, ast.Tuple) or len(e.elts) != 2:
                raise ValueError("not a pair")
            name, coeff = e.elts
            if type(name) is not ast.Constant or type(name.value) is not str:
                raise ValueError("not a name")
            out.append((name.value, num(coeff)))
        return tuple(out)

    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError("not a form")
    if node.args:
        raise ValueError("positional args")
    if any(k.arg is None for k in node.keywords):
        raise ValueError("star kwargs")
    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
    kind = _FORM_NAMES.get(node.func.id)
    if kind == "lin" and set(kw) == {"coeffs", "const"}:
        return LinForm(coeffs(kw["coeffs"]), num(kw["const"]))
    if kind == "div" and set(kw) == {"inner", "div", "plus"}:
        inner = from_repr(kw["inner"])
        if not isinstance(inner, LinForm):
            raise ValueError("not a linear dividend")
        return DivForm(inner, num(kw["div"]), num(kw["plus"]))
    if kind == "mono" and set(kw) == {"coeff", "vars"}:
        return MonoForm(num(kw["coeff"]), strs(kw["vars"]))
    raise ValueError("unknown form")

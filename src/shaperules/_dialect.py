"""The rules of one library, as one object: `sr.library(name)`.

The module functions answer for NumPy. `library("numpy")` returns a
`Dialect`, an object whose attributes are the same rules under the same
names and signatures, each answering for the library it was made for: it
sets `_context.LIBRARY` to that library's profile for the length of the
call. A client that checks code for several libraries keeps one `Dialect`
for each and calls it as it calls the module.

A rule the library's profile does not hold answers `Unknown`, with a
reason that names the library, rather than raising `AttributeError`:
numty runs inside mypy, which an exception would stop. The rules that
return a plain value rather than an answer cannot answer `Unknown`, so a
profile must hold them.

See `docs/internals/other-libraries-design.md`, Part 4.
"""
from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable
from typing import Any, ParamSpec, TypeVar, cast

from . import axes, dtypes, elementwise, functions, indexing, products, reshaping
from ._context import LIBRARY
from ._libraries import NUMPY, Library
from .outcome import Outcome, Refused, Unknown
from .repairs import repairs as _repairs

P = ParamSpec("P")
R = TypeVar("R")


class Dialect:
    """Every public rule, answering for one library: get one with `shaperules.library`.

    Each rule is NumPy's, under NumPy's name and with NumPy's arguments:
    `concatenate`, not `cat`, and `axis=`, not `dim=`. The answer is the
    library's. Translating a library's own spelling to NumPy's is the
    caller's work.

    A rule not in `held` answers `Unknown`, with a reason that names the
    library. A rule is held once its answers are checked against the
    library itself. Every rule that returns a plain value, such as
    `normalize_axis`, is held by every library.

    The size helpers (`shape`, `sym`, `fmt` and the rest), the functions
    of `shaperules.layout` and those of `shaperules.dtypes` that are not
    exported at the top level are not here: read them from the module.
    On the class itself each attribute is NumPy's rule; an object made by
    `library` holds its own.

    Attributes:
        name: The library, as `library` was given it.
        held: The names of the rules that answer for this library.
    """

    name: str
    held: frozenset[str]

    # Axes.
    arg_reduce = staticmethod(axes.arg_reduce)
    cumulative = staticmethod(axes.cumulative)
    expand_dims = staticmethod(axes.expand_dims)
    moveaxis = staticmethod(axes.moveaxis)
    normalize_axes = staticmethod(axes.normalize_axes)
    normalize_axis = staticmethod(axes.normalize_axis)
    reduce = staticmethod(axes.reduce)
    reduce_shape = staticmethod(axes.reduce_shape)
    reduce_shape_names = staticmethod(axes.reduce_shape_names)
    squeeze = staticmethod(axes.squeeze)
    swapaxes = staticmethod(axes.swapaxes)
    transpose = staticmethod(axes.transpose)
    # Broadcasting and the matrix product.
    broadcast = staticmethod(elementwise.broadcast)
    broadcast_arrays = staticmethod(elementwise.broadcast_arrays)
    broadcast_pair = staticmethod(elementwise.broadcast_pair)
    broadcast_to = staticmethod(elementwise.broadcast_to)
    clip = staticmethod(elementwise.clip)
    match_pair = staticmethod(elementwise.match_pair)
    matmul = staticmethod(elementwise.matmul)
    where = staticmethod(elementwise.where)
    # Other products.
    dot = staticmethod(products.dot)
    inner = staticmethod(products.inner)
    outer = staticmethod(products.outer)
    tensordot = staticmethod(products.tensordot)
    vecdot = staticmethod(products.vecdot)
    # Reshaping and joining.
    column_stack = staticmethod(reshaping.column_stack)
    concatenate = staticmethod(reshaping.concatenate)
    dstack = staticmethod(reshaping.dstack)
    hstack = staticmethod(reshaping.hstack)
    reshape = staticmethod(reshaping.reshape)
    stack = staticmethod(reshaping.stack)
    vstack = staticmethod(reshaping.vstack)
    # Other functions.
    argpartition = staticmethod(functions.argpartition)
    diff = staticmethod(functions.diff)
    function_shape = staticmethod(functions.function_shape)
    like = staticmethod(functions.like)
    pad = staticmethod(functions.pad)
    partition = staticmethod(functions.partition)
    repeat = staticmethod(functions.repeat)
    searchsorted = staticmethod(functions.searchsorted)
    tile = staticmethod(functions.tile)
    # Indexing.
    argwhere = staticmethod(indexing.argwhere)
    flatnonzero = staticmethod(indexing.flatnonzero)
    index = staticmethod(indexing.index)
    nonzero = staticmethod(indexing.nonzero)
    slice_length = staticmethod(indexing.slice_length)
    # Repairs.
    repairs = staticmethod(_repairs)
    # Element types.
    can_cast = staticmethod(dtypes.can_cast)
    product_dtype = staticmethod(dtypes.product_dtype)
    reduce_dtype = staticmethod(dtypes.reduce_dtype)
    result_type = staticmethod(dtypes.result_type)
    ufunc_dtype = staticmethod(dtypes.ufunc_dtype)
    ufunc_dtypes = staticmethod(dtypes.ufunc_dtypes)

    def __init__(self, profile: Library, held: Iterable[str]) -> None:
        """Answer for `profile`, holding the rules named in `held`; `library` makes these."""
        kept = frozenset(held)
        if unknown := kept - RULES:
            raise ValueError(f"{profile.name}: no rule named {', '.join(sorted(unknown))}")
        if missing := PLAIN - kept:
            raise ValueError(
                f"{profile.name}: {', '.join(sorted(missing))} return a value, not an answer, so they must be held"
            )
        self.name = profile.name
        self.held = kept
        # An object's own attributes come before the class's static methods.
        self.__dict__.update(
            {rule: (_answering if rule in kept else _not_held)(rule, _RULE_FUNCTIONS[rule], profile) for rule in RULES}
        )

    def __repr__(self) -> str:
        return f"shaperules.library({self.name!r})"


_RULE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    name: value.__func__ for name, value in vars(Dialect).items() if isinstance(value, staticmethod)
}

RULES: frozenset[str] = frozenset(_RULE_FUNCTIONS)
"""The names of every rule a `Dialect` holds."""

PLAIN: frozenset[str] = frozenset({"normalize_axis", "normalize_axes", "reduce_shape_names", "repairs"})
"""The rules that return a plain value, which cannot answer `Unknown`: every profile holds them."""


def _same(answer: Outcome[Any], library: Library, rule: str) -> Outcome[Any]:
    return answer


_RELABEL: Callable[[Outcome[Any], Library, str], Outcome[Any]] = _same
"""What names each refusal's exception as a library raises it, by the rule's name.

The identity until #53's `relabel(answer, library, rule)` is wired in
here. NumPy's names are the rules' own, so NumPy's answers stay as they
are either way.
"""


def _relabel(answer: R, profile: Library, rule: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> R:
    """The answer of `rule` with each refusal naming the exception `profile`'s library raises.

    The one place a `Dialect` changes an answer after the rule returns. A
    `Known` names no exception, nor do the values of the rules in `PLAIN`
    that are not a `Refused`, so they pass as they are. A reduction is
    named by its own name, the call's first argument: `reduce_shape:sum`.
    """
    if not isinstance(answer, Refused | Unknown):
        return answer
    if rule == "reduce_shape":
        rule = f"reduce_shape:{args[0] if args else kwargs['name']}"
    return cast(R, _RELABEL(answer, profile, rule))


def _answering(name: str, rule: Callable[P, R], profile: Library) -> Callable[P, R]:
    """`rule`, answering for `profile`'s library: the library is set for the call alone.

    The cases of an `Unknown` are written after the call returns, with the
    library no longer set; each rule binds what it needs into them.
    """
    set_library, reset = LIBRARY.set, LIBRARY.reset

    @functools.wraps(rule)
    def answer(*args: P.args, **kwargs: P.kwargs) -> R:
        token = set_library(profile)
        try:
            got = rule(*args, **kwargs)
        finally:
            reset(token)
        return _relabel(got, profile, name, args, kwargs)

    return answer


def _not_held(name: str, rule: Callable[P, Any], profile: Library) -> Callable[P, Any]:
    """`Unknown` for every call, naming the library: `rule` is not checked against it."""
    reason = f"{name} is not checked against {profile.name} yet"

    @functools.wraps(rule)
    def answer(*args: P.args, **kwargs: P.kwargs) -> Unknown[Any]:
        return Unknown(reason)

    return answer


@functools.cache
def _numpy() -> Dialect:
    return Dialect(NUMPY, RULES)


_PROFILES: dict[str, Callable[..., Dialect]] = {"numpy": _numpy}
"""What makes each library's `Dialect`, by name, from its settings as keywords.

Private: a library is added here once its profile and its `held` set are
checked against it (torch #56, JAX #55). Tests add their own.
"""


def library(name: str, **settings: Any) -> Dialect:
    """The rules answering for library `name`, under NumPy's names and signatures.

    Each call with the same name and settings returns the same object, so a
    client can keep one per library or ask again. Only `"numpy"` is
    available yet, and it takes no setting; its rules give exactly the
    module functions' answers.

        >>> import shaperules as sr
        >>> np_rules = sr.library("numpy")
        >>> np_rules.matmul((32, "n", 64), (64, 10)) == sr.matmul((32, "n", 64), (64, 10))
        True
        >>> "index" in np_rules.held
        True

    Args:
        name: The library, as its module is imported: `"numpy"`.
        **settings: The library's own settings. NumPy has none.

    Raises:
        ValueError: `name` is not a library the rules answer for.
        TypeError: a setting the library does not take.
    """
    try:
        make = _PROFILES[name]
    except KeyError:
        known = ", ".join(repr(n) for n in sorted(_PROFILES))
        raise ValueError(f"the rules do not answer for {name!r}; they answer for {known}") from None
    try:
        inspect.signature(make).bind(**settings)
    except TypeError:
        raise TypeError(f"library({name!r}) does not take the settings given: {', '.join(sorted(settings))}") from None
    return make(**settings)

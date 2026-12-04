"""NumPy as the oracle: what a rule claims is checked on real arrays.

A test draws shapes whose sizes are formulas over a few names, asks a rule,
and then makes the real NumPy call for every assignment of small sizes to
those names. What the rule may claim:

- `Known(shape)`: NumPy succeeds and gives exactly that shape, for every assignment.
- `Refused`: NumPy raises the named exception, for every assignment.
- `Unknown`: nothing, except through `likely`, which is checked where no
  name is small.

A size of `ANY` in a rule's input stands for a hidden name: the rule does
not see it, the oracle gives it every size.
"""
from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, Known, Refused, Unknown
from shaperules.dims import Dim, Shape

NAMES = ("k", "m", "n")
HIDDEN = ("h1", "h2")
SIZES = (0, 1, 2, 3)

EXCEPTIONS: dict[str, type[BaseException]] = {
    "ValueError": ValueError,
    "IndexError": IndexError,
    "TypeError": TypeError,
    "AxisError": np.exceptions.AxisError,
    "ZeroDivisionError": ZeroDivisionError,
}


@st.composite
def formulas(draw: st.DrawFn) -> str:
    """A size as text: an integer, a name, or a small formula over the names."""
    name = draw(st.sampled_from(NAMES))
    other = draw(st.sampled_from(NAMES))
    c = draw(st.integers(1, 3))
    return draw(
        st.sampled_from(
            [
                str(draw(st.integers(0, 4))),
                str(draw(st.integers(0, 4))),
                name,
                name,
                f"{name}+{c}",
                f"{name}-{c}",
                f"{c + 1}*{name}",
                f"{c + 1}*{name}+{c}",
                f"({name}+{c})//2",
                f"{name}//{c + 1}+1",
                f"{name}*{other}",
                f"{name}+{other}",
                f"{name}*{other}+{c}",
                f"({name}+{c})*{other}",
                f"{name}//2*{other}",
                draw(st.sampled_from(HIDDEN)),
            ]
        )
    )


def shapes(min_rank: int = 0, max_rank: int = 4) -> st.SearchStrategy[tuple[str, ...]]:
    """A shape as a tuple of formulas."""
    return st.lists(formulas(), min_size=min_rank, max_size=max_rank).map(tuple)


def concrete_shapes(min_rank: int = 0, max_rank: int = 4) -> st.SearchStrategy[tuple[int, ...]]:
    """A shape of small known sizes."""
    return st.lists(st.integers(0, 4), min_size=min_rank, max_size=max_rank).map(tuple)


def seen(shape: Sequence[str | int]) -> Shape:
    """The shape as a rule is given it: a hidden name becomes `ANY`."""
    return tuple(ANY if d in HIDDEN else sr.dim(d) for d in shape)


def assignments(*shapes_: Sequence[str | int]) -> Iterator[dict[str, int]]:
    """Every assignment of small sizes to the names the shapes mention."""
    names: set[str] = set()
    for shape in shapes_:
        for d in shape:
            names.update(sr.dims.names(sr.dim(d)))
    ordered = sorted(names)
    for values in itertools.product(SIZES, repeat=len(ordered)):
        yield dict(zip(ordered, values, strict=True))


def at(shape: Sequence[str | int], sizes: dict[str, int], limit: int = 12) -> tuple[int, ...] | None:
    """The shape under an assignment, or None where a formula goes negative."""
    out = []
    for d in shape:
        value = d if isinstance(d, int) else sr.forms.evaluate(_form(sr.dim(d)), sizes) if not isinstance(
            sr.dim(d), int
        ) else sr.dim(d)
        if value < 0 or value > limit:
            return None
        out.append(int(value))
    return tuple(out)


def _form(value: Dim) -> Any:
    return value


def call(function: Callable[[], Any]) -> tuple[int, ...] | BaseException:
    """The shape NumPy gives, or the exception it raises."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function()
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error
    return tuple(result) if isinstance(result, tuple) else tuple(np.shape(result))


def matches(claimed: Shape, sizes: dict[str, int], real: tuple[int, ...]) -> bool:
    """Whether a claimed shape is the real one under an assignment; `ANY` matches any size."""
    if len(claimed) != len(real):
        return False
    for want, got in zip(claimed, real, strict=True):
        if want is ANY:
            continue
        if sr.substitute(want, sizes) != got:
            return False
    return True


def check(
    answer: sr.Outcome[Shape],
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    likely: bool = True,
    facts: sr.Facts | None = None,
) -> None:
    """Hold a rule's answer against NumPy for every assignment of the names.

    Args:
        answer: What the rule said for `inputs` (as `seen` gives them).
        inputs: The shapes drawn, as formulas.
        numpy_call: Makes the real call from the shapes under one assignment.
        likely: Also hold the likely reading of an `Unknown` against NumPy
            at large sizes. Off for slices, whose likely reading assumes
            an axis longer than the slice's bounds, whatever they are.
        facts: The facts the rule was given. Only the assignments that
            satisfy them are checked.
    """
    concrete = all(isinstance(sr.dim(d), int) for shape in inputs for d in shape)
    if concrete:
        assert not isinstance(answer, Unknown), f"no answer for known sizes: {answer}"
    for sizes in assignments(*inputs):
        if facts is not None and not satisfiable(facts, sizes):
            continue
        actual = [at(shape, sizes) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        real = call(lambda actual=actual: numpy_call(actual))  # type: ignore[misc]
        where = f"at {sizes}, shapes {actual}: numpy gave {real!r}, rule said {answer}"
        if isinstance(answer, Known):
            assert not isinstance(real, BaseException), where
            assert matches(answer.value, sizes, real), where
        elif isinstance(answer, Refused):
            assert isinstance(real, EXCEPTIONS[answer.refusal.raises]), where
    if facts is not None and not facts.holds(LARGE):
        return
    if likely and isinstance(answer, Unknown) and answer.likely is not None and not _mentions_hidden(inputs):
        _check_likely(answer, inputs, numpy_call)


LARGE = {"k": 7, "m": 8, "n": 9}


def satisfiable(facts: sr.Facts, sizes: dict[str, int]) -> bool:
    """Whether the facts hold at an assignment, for some sizes of the names it leaves out.

    A fact can tie the names of the shapes through a name they do not
    mention: with `m <= n` and `n <= k - 1`, `k = m = 1` is not allowed.
    """
    missing = [name for name in NAMES if name not in sizes]
    return any(
        facts.holds({**sizes, **dict(zip(missing, values, strict=True))})
        for values in itertools.product(range(8), repeat=len(missing))
    )


def _check_likely(
    answer: Unknown[Shape],
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
) -> None:
    """Hold the likely reading against NumPy where no name is small or equal to another."""
    actual = [at(shape, LARGE, limit=64) for shape in inputs]
    if any(shape is None for shape in actual):
        return
    if sum(int(np.prod(shape)) for shape in actual if shape is not None) > 200_000:
        return
    real = call(lambda: numpy_call(actual))  # type: ignore[arg-type]
    where = f"likely reading at {LARGE}, shapes {actual}: numpy gave {real!r}, rule said {answer}"
    likely = answer.likely
    if isinstance(likely, Refused):
        assert isinstance(real, EXCEPTIONS[likely.refusal.raises]), where
    elif isinstance(likely, Known) and not isinstance(real, BaseException):
        assert matches(likely.value, LARGE, real), where


def _mentions_hidden(inputs: Sequence[Sequence[str | int]]) -> bool:
    return any(d in HIDDEN for shape in inputs for d in shape)


def empty(shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """An array of a shape, with nothing in it worth reading."""
    return np.zeros(shape, dtype=np.int8)

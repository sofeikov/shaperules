"""Indexing: integers, slices, `None` and `...`, and arrays of integers and boolean masks."""
from __future__ import annotations

import itertools
import operator
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from types import EllipsisType
from typing import Any, cast

from . import _fast, forms
from ._assemble import assemble, below_when_large, between, check_only, doubted_empty, meet, stretch_split
from ._cases import Later, either, split, with_cases
from ._context import LIBRARY
from ._gate import gated
from ._libraries.records import Decision, Indexing, IntRole, MaskAxis
from ._read import INTP, casts, checks_intp, element_kind, is_bool, is_integral, is_scalar_int
from .cases import FALSE, TRUE, Case, Condition, Split, all_of, any_of, compare
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Run,
    Shape,
    ShapeLike,
    Sizes,
    add,
    as_shape,
    at_least,
    at_most,
    bounds,
    dim,
    equal,
    floordiv,
    fmt,
    fmt_shape,
    fresh,
    never_negative,
    never_positive,
    normalize,
    prod,
    ranked,
    run_at,
    sub,
    unequal,
)
from .elementwise import _broadcast
from .facts import Facts, _given, uses_facts
from .forms import PolyForm
from .outcome import Doubt, Known, Outcome, Refusal, Refused, Unknown, refused


@dataclass(frozen=True, init=False)
class IntArray:
    """An array of integers in an index, known by its shape.

    Its values are positions along one axis. They are not known, so a rule
    proves a result only where no position is needed: an empty array, or
    an axis that holds an element. Out-of-bounds values are not modelled.
    A shape with a run of axes is not taken yet: it raises
    `dims.RunNotModelled`, a `ValueError`.

    Attributes:
        shape: The shape of the array.
    """

    shape: Sizes

    def __init__(self, shape: ShapeLike | str) -> None:
        object.__setattr__(self, "shape", ranked(shape))


@dataclass(frozen=True, init=False)
class Mask:
    """A boolean mask in an index, known by its shape and the number of elements it selects.

    The number is a name made with `fresh` unless it is given, or 0 for
    a mask with a 0 in its shape. Using one
    `Mask` object twice gives the same number twice, so `x[m]` and `y[m]`
    have the same length. `~m` selects the rest: `prod(shape) - length`.
    A shape with a run of axes is not taken yet: it raises
    `dims.RunNotModelled`, a `ValueError`.

    Attributes:
        shape: The shape of the mask.
        length: How many of its elements are true.
    """

    shape: Sizes
    length: Dim = field()

    def __init__(self, shape: ShapeLike | str, length: DimLike | None = None) -> None:
        sizes = ranked(shape)
        total = prod(sizes)
        # A mask with no elements selects none: no name is made for that count.
        count = (0 if total == 0 else fresh("k")) if length is None else dim(length)
        if isinstance(count, int) and isinstance(total, int) and count > total:
            raise ValueError(f"a mask of shape {fmt_shape(sizes)} selects at most {total} elements, not {count}")
        object.__setattr__(self, "shape", sizes)
        object.__setattr__(self, "length", count)

    def __invert__(self) -> Mask:
        """The mask of the elements this one does not select."""
        return Mask(self.shape, sub(prod(self.shape), self.length))


@dataclass(frozen=True, init=False)
class _Written(IntArray):
    """A list of integers written in the key: an `IntArray` whose positions are known, so their bounds are checked."""

    values: tuple[int, ...]
    kind: str
    """The kind of the array NumPy makes of the list, as `element_kind` names it: `"f"` or `"O"` is no index."""

    def __init__(self, shape: Sizes, values: tuple[int, ...], kind: str = "i") -> None:
        super().__init__(shape)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "kind", kind)


IndexItem = int | slice | None | EllipsisType | IntArray | Mask | list[Any] | bool
"""One item of an index: a basic item, an `IntArray`, a `Mask`, a list, or a bool."""


@gated
def index(
    shape: ShapeLike | str, key: IndexItem | Sequence[IndexItem], *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `a[key]`.

    A basic index holds integers, slices, `None` and at most one `...`. A
    slice's start, stop and step are integers or sizes (`slice(None, k)`,
    `n - 1`); a step that is a size gives `Unknown`. An integer removes its
    axis, a slice keeps it with a new size, `None` adds an axis of size 1,
    and `...` stands for the axes not named. An `IntArray`, a `Mask`, a list or a bool makes the index
    advanced: the arrays, masks and integers broadcast together, and their
    result stands where they are when they are next to each other in the
    key, and in front of the other axes when they are not.

    For a shape with a run of axes, an index is answered when the items
    before `...` take axes before the run and the items after it take axes
    after the run: `(..., 0)` on `(*B, n + 1)` is `(*B,)`, and an array of
    shape `(k,)` on `(7, *B)` gives `(k, *B)`.

    Where a mask meets an axis, or index arrays meet sizes, that may differ,
    the `Unknown` names each place as a `Doubt` (`"index-mask-shape"`,
    `"index-broadcast"`), and its likely reading is the one where the sizes
    are equal. Where a later check refuses at every size, the sizes are
    read as different, as they are at most sizes, and the likely reading
    is the earlier refusal NumPy raises there.

    Args:
        shape: The shape of the array.
        key: The index: one item, or a tuple of them.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape selected. NumPy raises `IndexError` where this answers
        `Refused`: too many indices, an integer out of bounds, two `...`,
        a mask that does not fit its axes, arrays that do not broadcast;
        and `ValueError` for a slice whose step is 0. NumPy checks the
        masks first, then the integers and the steps in the order written,
        then broadcasts the arrays, and reads the positions of each array
        last, and the refusal is the first it meets. A mask alone in the
        key with as many axes and elements as the array is one index, which
        NumPy's limit of 64 index arrays does not count.

    Raises:
        TypeError: An item is not an index, such as a string, a float or
            a NumPy array.

    Example:
        >>> from shaperules import index
        >>> index((10, 4), (slice(2, 8, 2), None, 0)).value
        (3, 1)
    """
    fast = _fast.index(shape, key)
    if fast is not None:
        return fast
    return _given(facts, general_index, shape, key)


def general_index(shape: ShapeLike | str, key: IndexItem | Sequence[IndexItem]) -> Outcome[Shape]:
    """`index` without the fast path for integer shapes; the same answer, slower."""
    entries = as_shape(shape)
    ix = LIBRARY.get().indexing
    if ix.list_key is not None and isinstance(key, (list, range)):
        return Refused(ix.list_key)
    if ix.list_as_tuple and isinstance(key, list) and _tuple_like(key):
        key = tuple(key)
    if ix.negative_step is not None and isinstance(key, slice):
        # A slice alone, not in a tuple, is read before the array is: torch refuses its step whatever the shape.
        if _step_zero(key):
            return _zero_step([])
        if _backward_step([key]):
            return Refused(ix.negative_step)
    given = key if isinstance(key, tuple) else (key,)
    if ix.max_key is not None and len(given) > ix.max_key:
        # NumPy counts the items of a tuple before it reads any of them.
        message = f"too many indices for array: a key of {len(given)} items, more than {ix.max_key}"
        return refused("index-too-many", message, "IndexError")
    if ix.default_int_key:
        past = _past_the_default(given)
        if past is not None:
            return past
    items = [_item(item) for item in given]
    floats = next((item for item in items if isinstance(item, _Written) and item.kind not in ("i", "u", "b")), None)
    if floats is not None and casts():
        # NumPy makes an array of floats or of objects of the list, and indexes with no such array.
        message = f"a list in the key makes an array of {'floats' if floats.kind == 'f' else 'objects'}, not an index"
        return refused("index-not-integer", message, "IndexError")
    if checks_intp():
        pairs = zip(given, items, strict=True)
        wide = next(((raw, item) for raw, item in pairs if type(item) is int and not -INTP <= item < INTP), None)
        if wide is not None:
            # NumPy reads each integer of the key into intp first: from 2**63 to 2**64 with OverflowError. An object
            # that is an integer only through `__index__` is no integer to it once it overflows: IndexError.
            raw, value = wide
            raises = "OverflowError" if INTP <= value < 2 * INTP and is_integral(raw) else "IndexError"
            return refused("argument-overflow", f"index {value} does not fit intp", raises)
    if ix.empty_nested_list is not None and any(
        isinstance(raw, (list, tuple)) and len(item.shape) > 1 and 0 in item.shape
        for raw, item in zip(given, items, strict=True)
    ):
        return Refused(ix.empty_nested_list)
    answer = _indexed(entries, items, ix)
    if ix.max_index_arrays is None:
        return answer
    count = sum(_arrays(item) for item in items)
    if count < ix.max_index_arrays:
        return answer
    limited = _too_many_arrays(answer, entries, items, count, ix.max_index_arrays)
    whole = _whole_mask(entries, items)
    if whole is None or isinstance(answer, Refused):
        return limited
    if equal(*whole):
        return answer
    if unequal(*whole):
        return limited
    reason = (
        f"index: a mask is one index where it has as many elements as the array, {fmt(whole[1])}, and "
        f"{count} index arrays otherwise, too many"
    )
    if isinstance(answer, Unknown):
        # Likely the mask fits, with the array's sizes and so its elements.
        return Unknown(reason, answer.likely)
    # The mask fits at every size: the elements differ only where an axis of the mask is 0 and the array's not.
    return Unknown(reason, limited.likely if isinstance(limited, Unknown) else limited)


def _whole_mask(operand: Shape, items: list[Any]) -> tuple[Dim, Dim] | None:
    """The elements of the mask and of the array, for a key that is one mask of as many axes as the array.

    NumPy reads such a mask as one index, not as an index array per axis,
    where it holds as many elements as the array: `max_index_arrays` does
    not hold it then. None for any other key, or an array with a run.
    """
    if len(items) != 1 or not isinstance(items[0], Mask) or run_at(operand) is not None:
        return None
    mask = items[0]
    if len(mask.shape) != len(operand):
        return None
    return prod(mask.shape), prod(cast(Sizes, operand))


def _indexed(entries: Shape, items: list[Any], ix: Indexing) -> Outcome[Shape]:
    """`index` of a shape by the items of a key, as the rule reads them, once the key itself is checked."""
    at = run_at(entries)
    if at is not None:
        return _with_run(entries, at, items, ix)
    operand = cast(Sizes, entries)
    if any(isinstance(item, (IntArray, Mask)) for item in items):
        return _advanced(operand, items, ix)
    if sum(1 for item in items if item is Ellipsis) > 1:
        return _several_ellipses(ix, items, operand)
    consuming = sum(1 for item in items if item is not None and item is not Ellipsis)
    if consuming > len(operand):
        return refused(
            "index-too-many",
            f"too many indices for an array of shape {fmt_shape(operand)}: {consuming} given",
            "IndexError",
        )
    if not any(item is Ellipsis for item in items):
        items.append(Ellipsis)
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = []
    # The same parts as the cases read them: a Split where a part is Unknown.
    pieces: list[Later] = []
    # The checks of the integers so far, and their pieces, for a step of 0 after them.
    checks: list[Outcome[Shape]] = []
    checked: list[Later] = []
    # The same with the steps that may be 0, in the order written.
    met: list[_Met] = []
    axis = 0
    for item in items:
        if item is None:
            parts.append(1)
            pieces.append(1)
        elif item is Ellipsis:
            skipped = len(operand) - consuming
            parts.extend(operand[axis:axis + skipped])
            pieces.extend(operand[axis:axis + skipped])
            axis += skipped
        elif isinstance(item, slice):
            if _step_zero(item):
                zero = refused("slice-step-zero", "slice step cannot be zero", "ValueError")
                return _with_steps(_zero_step(checks, checked), [*met, (zero, zero, False)])
            if ix.negative_step is not None and _backward_step([item]):
                backward = Refused(ix.negative_step)
                return _with_steps(_zero_step(checks, checked, backward), [*met, (backward, backward, False)])
            doubt = _step_doubt(item)
            if doubt is not None:
                met.append(doubt)
            length = _slice_length(operand[axis], item)
            parts.append(length)
            pieces.append(partial(_slice_split, operand[axis], item) if isinstance(length, Unknown) else length)
            axis += 1
        else:
            needed = ix.int_needs(item)
            check = _integer(operand[axis], item, axis, needed)
            parts.append(check)
            pieces.append(
                partial(_integer_split, operand[axis], item, axis, needed) if isinstance(check, Unknown) else check
            )
            checks.append(check)
            checked.append(pieces[-1])
            met.append((check, pieces[-1], False))
            axis += 1
    return _with_steps(with_cases(assemble(parts), pieces), met)


def _arrays(item: Any) -> int:
    """How many index arrays NumPy makes of one item of the key: one of an array, one for each axis of a mask."""
    if isinstance(item, IntArray):
        return 1
    if isinstance(item, Mask):
        return max(1, len(item.shape))
    return 0


def _too_many_arrays(answer: Outcome[Shape], operand: Shape, items: list[Any], count: int, most: int) -> Outcome[Shape]:
    """`answer`, held to the most index arrays the library takes, `most`, for a key of `count` of them.

    NumPy takes `most` only where the axes the index leaves besides the
    arrays, its subspace, do not hold exactly one element, and fewer
    elsewhere. It checks after the steps of the slices, whose `ValueError`
    for a step of 0 comes first; every other refusal of an advanced index
    is an `IndexError`, as this one is.
    """
    if isinstance(answer, Refused) or any(_step_zero(item) for item in items):
        return answer
    if count > most:
        return refused("index-arrays", f"too many index arrays: {count}, more than {most}", "IndexError")
    message = f"too many index arrays: {count}, more than {most - 1} where the axes left hold one element"
    over = refused("index-arrays", message, "IndexError")
    left = _subspace(operand, items)
    if left is not None:
        elements, run = left
        if unequal(elements, 1):
            return answer
        if equal(elements, 1) and not run:
            return over
    reason = f"index: {count} index arrays are too many where the axes the index leaves hold one element"
    if isinstance(answer, Unknown):
        return Unknown(reason, answer.likely, answer.doubts, answer.partial)
    if left is None or isinstance(left[0], AnyDim):
        return Unknown(reason, answer)
    single = compare(left[0], "==", 1)
    return with_cases(Unknown(reason, answer), [*answer.value, partial(either, single, over, Known(()))])


def _subspace(operand: Shape, items: list[Any]) -> tuple[Dim, bool] | None:
    """The number of elements of the axes an index leaves besides its arrays, and whether a run is among them.

    The axes are those of slices, of `None` and of `...`; the run's own
    elements are not counted. None where the index takes axes in a run,
    names more axes than there are, or holds a slice whose length is not
    known.
    """
    ellipses = [i for i, item in enumerate(items) if item is Ellipsis]
    if len(ellipses) > 1:
        return None
    cut = ellipses[0] if ellipses else len(items)
    before, after = items[:cut], items[cut + 1:]
    front, back = sum(_takes(item) for item in before), sum(_takes(item) for item in after)
    at = run_at(operand)
    head, tail = (operand, ()) if at is None else (operand[:at], operand[at + 1:])
    if at is None and front + back > len(operand):
        return None
    if at is not None and (front > len(head) or back > len(tail)):
        return None
    sizes: list[Dim] = []
    run = False
    for part, start in ((before, 0), (after, len(operand) - back)):
        axis = start
        for item in part:
            if item is None:
                sizes.append(1)
            elif isinstance(item, slice):
                length = _slice_length(cast(Dim, operand[axis]), item)
                if not isinstance(length, Known):
                    return None
                sizes.append(length.value)
            axis += _takes(item)
        if part is before:
            for size in operand[front:len(operand) - back]:
                if isinstance(size, Run):
                    run = True
                else:
                    sizes.append(size)
    return prod(sizes), run


def _tuple_like(key: list[Any]) -> bool:
    """Whether a library that reads some lists as tuples reads this one so, as torch does.

    A list of fewer than 32 items that holds a sequence, a slice, `...`,
    `None` or an array, as NumPy read one before 1.23.
    """
    return len(key) < 32 and any(
        item is None or item is Ellipsis or isinstance(item, (list, tuple, slice, IntArray, Mask)) for item in key
    )


def _together(positions: list[int]) -> bool:
    """Whether the places of the advanced indices in the key follow one another."""
    return not positions or positions == list(range(positions[0], positions[0] + len(positions)))


def _several_ellipses(ix: Indexing, items: list[Any], operand: Shape) -> Outcome[Shape]:
    """A key with more than one `...`: the library's refusal, or `Unknown` where it takes them.

    Where it takes them, too many indices are refused first, which does
    not depend on which axes each `...` stands for; on a shape with a run
    it depends on the run's length, and the answer is `Unknown`. Then a
    negative step the library refuses is refused where no integer, array
    of positions of no axes, `None` or bool comes before it: torch reads
    the others without the axes they stand on. Every `...` moves torch on by
    the axes it stands for, so one of those may meet an axis out of range
    first: `a(2, 3, 4)[..., ..., None, ::-1]` and `[..., ..., True, ::-1]`
    raise `IndexError` for the `None` and the `True`.
    """
    if ix.several_ellipses is not None:
        return Refused(ix.several_ellipses)
    consuming = sum(_takes(item) for item in items)
    fixed = sum(1 for entry in operand if not isinstance(entry, Run))
    if consuming > fixed:
        if fixed == len(operand):
            return refused(
                "index-too-many",
                f"too many indices for an array of shape {fmt_shape(operand)}: {consuming} given",
                "IndexError",
            )
        return Unknown(
            f"an index with several '...' takes {consuming} axes of {fmt_shape(operand)}, "
            "too many or not as the run's length decides"
        )
    # None and a bool make an axis where they stand, which may be out of range.
    made = next(
        (i for i, item in enumerate(items) if item is None or (isinstance(item, Mask) and not item.shape)), len(items)
    )
    first = min(_first_integer(items), made)
    if ix.negative_step is not None and _backward_step(items[:first]):
        return Refused(ix.negative_step)
    return Unknown("an index with several '...' is taken, and which axes each stands for is not modelled")


def _first_integer(items: list[Any]) -> int:
    """The place of the key's first integer, or its length: a library that checks the items in order checks it first.

    An array of positions of no axes is an integer here, as torch reads it.
    """
    return next(
        (i for i, item in enumerate(items) if isinstance(item, int) or (isinstance(item, IntArray) and not item.shape)),
        len(items),
    )


def _backward_step(items: list[Any]) -> bool:
    """Whether a slice of the key has a negative step."""
    for item in items:
        if isinstance(item, slice):
            step = _part(item.step)
            if step is not None and never_positive(add(step, 1)):
                return True
    return False


def _with_run(operand: Shape, at: int, items: list[Any], ix: Indexing) -> Outcome[Shape]:
    """An index of a shape with a run: the items before `...` take axes from the front, the rest from the back.

    The run is among the axes `...` stands for, whatever its length. An
    index with arrays or masks goes to `_advanced` with the run in place,
    where it is kept as one entry.
    """
    ellipses = [i for i, item in enumerate(items) if item is Ellipsis]
    if len(ellipses) > 1:
        return _several_ellipses(ix, items, operand)
    split = ellipses[0] if ellipses else len(items)
    before, after = items[:split], items[split + 1:]
    head, tail = cast(Sizes, operand[:at]), cast(Sizes, operand[at + 1:])
    front = sum(_takes(item) for item in before)
    back = sum(_takes(item) for item in after)
    if front > len(head) or back > len(tail):
        return Unknown(
            f"the index takes axes of {fmt_shape(operand)} in its run, or as many as the run's length decides"
        )
    if ix.negative_step is not None and _backward_step(items[:_first_integer(items)]):
        # Too many indices are refused first, which the axes taken rule out above. Refused before any
        # integer is checked; one after an integer is refused where it is met, below.
        return Refused(ix.negative_step)
    if any(isinstance(item, (IntArray, Mask)) for item in items):
        return _advanced(operand, items, ix, at)
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = []
    # The checks of the integers so far, for a step of 0 after them, and with them the steps that may be 0.
    checks: list[Outcome[Shape]] = []
    met: list[_Met] = []

    def stopped(item: Any) -> Outcome[Shape] | None:
        """The answer where NumPy refuses the step of this item, a slice; None where it reads on."""
        if _step_zero(item):
            zero = refused("slice-step-zero", "slice step cannot be zero", "ValueError")
            return _with_steps(_zero_step(checks), [*met, (zero, zero, False)], cased=False)
        if ix.negative_step is not None and _backward_step([item]):
            backward = Refused(ix.negative_step)
            return _with_steps(_zero_step(checks, None, backward), [*met, (backward, backward, False)], cased=False)
        doubt = _step_doubt(item)
        if doubt is not None:
            met.append(doubt)
        return None

    for side, sizes, axis in ((before, head, 0), (after, tail, -back)):
        if side is after:
            parts.extend(head[front:])
            parts.append(operand[at])
            parts.extend(tail[:len(tail) - back])
        for item in side:
            answer = stopped(item)
            if answer is not None:
                return answer
            parts.append(1 if item is None else _basic(item, axis, sizes[axis], ix))
            if isinstance(item, int):
                checks.append(cast(Outcome[Shape], parts[-1]))
                met.append((checks[-1], None, False))
            axis += item is not None
    return _with_steps(assemble(parts), met, cased=False)


def _basic(item: int | slice, axis: int, size: Dim, ix: Indexing) -> Outcome[Dim] | Outcome[Shape]:
    """What one integer or slice gives on one axis."""
    if isinstance(item, slice):
        return _slice_length(size, item)
    return _integer(size, item, axis, ix.int_needs(item))


def _step_zero(item: object) -> bool:
    """Whether an item of the key is a slice whose step is 0."""
    return isinstance(item, slice) and _part(item.step) == 0


_Met = tuple[Outcome[Shape], Later, bool]
"""A check NumPy makes before the arrays, its piece of the cases, and whether it is the step of a slice."""


def _step_doubt(item: object) -> _Met | None:
    """The check of a slice whose step is a size that may be 0: NumPy's `ValueError` there. None for any other item."""
    if not isinstance(item, slice):
        return None
    step = _part(item.step)
    if step is None or isinstance(step, int) or at_least(step, 1):
        return None
    zero = refused("slice-step-zero", "slice step cannot be zero", "ValueError")
    check: Unknown[Shape] = Unknown(f"the slice's step {fmt(step)} must not be 0", Known(()))
    piece = None if isinstance(step, AnyDim) else partial(either, compare(step, "==", 0), zero, Known(()))
    return check, piece, True


def _with_steps(answer: Outcome[Shape], met: Sequence[_Met], cased: bool = True) -> Outcome[Shape]:
    """`answer`, where a slice whose step is a size may raise before the check that refuses.

    `met` holds the checks NumPy makes before it reads the arrays, in its
    order: the masks, then the integers and the steps of the slices as
    written. `answer` is what the rule gives where no step is 0. Where it
    is a refusal that a step which may be 0 comes before, NumPy raises the
    step's `ValueError` where it is 0 and the refusal elsewhere, so the
    answer is `Unknown`, likely the refusal: a step is not likely 0. With
    `cased`, the pieces of `met` give its cases.
    """
    if not any(step for _, _, step in met):
        return answer
    first = next((i for i, (check, _, _) in enumerate(met) if isinstance(check, Refused)), None)
    if first is not None:
        refusal = cast(Refused, met[first][0])
        before = list(met[:first])
    elif isinstance(answer, Refused):
        refusal, before = answer, list(met)
    else:
        return answer
    if refusal.refusal.kind == "slice-step-zero":
        # A step of 0 raises that refusal too: only a step before a check that may refuse is read.
        before = [
            entry for i, entry in enumerate(before)
            if not entry[2] or any(not step and not isinstance(check, Known) for check, _, step in before[i + 1:])
        ]
    if not any(step for _, _, step in before):
        return answer
    pieces = [piece for _, piece, _ in before] if cased else None
    return _zero_step([check for check, _, _ in before], pieces, refusal, refusal.refusal.message)


def _zero_step(
    checks: Sequence[Outcome[Shape]],
    pieces: Sequence[Later] | None = None,
    step: Refused | None = None,
    then: str | None = None,
) -> Outcome[Shape]:
    """A key with a slice of step 0: NumPy's `ValueError`, unless a check it makes first refuses.

    `checks` are the checks NumPy makes before it reads the step: of the
    masks, and of the integers written before the slice. Where one of them
    refuses at every assignment, that is the answer. Where one may refuse,
    the answer is `Unknown` and its likely reading the step's refusal, and
    `pieces`, the cases of those checks in order, give its cases. With
    `step`, the slice's step is negative and that is its refusal: a library
    that refuses one, as torch does, checks the integers before it too.
    `then`, where given, says in words what follows the checks.
    """
    refusal = refused("slice-step-zero", "slice step cannot be zero", "ValueError") if step is None else step
    before = assemble(checks)
    if isinstance(before, Refused):
        return before
    if isinstance(before, Known):
        return refusal
    likely = before.likely if isinstance(before.likely, Refused) else refusal
    written = "of step 0" if step is None else "of a negative step"
    reason = f"{before.reason}, and where that holds the slice {written} raises {refusal.refusal.raises}"
    if then is not None:
        reason = f"{before.reason}, and where that holds: {then}"
    answer: Unknown[Shape] = Unknown(reason, likely)
    if pieces is None:
        return answer
    return with_cases(answer, [partial(_zero_step_cases, pieces, refusal)])


def _zero_step_cases(pieces: Sequence[Later], refusal: Refused) -> Split | Known[Sizes] | Refused | None:
    """The cases of a step of 0 after checks that may refuse, as one place.

    Each check's refusal holds where the checks before it pass, and the
    step's where they all pass. One place, rather than a place per check
    and one for the step, so that facts that leave a check undecided
    never leave the step's refusal alone.
    """
    cases: list[Case[Sizes]] = []
    passed: Condition = TRUE
    for later in pieces:
        piece = later() if callable(later) else later
        if isinstance(piece, Known):
            continue
        if not isinstance(piece, Split):
            return None
        cases.extend(Case(passed & case.when, case.then) for case in piece.cases if isinstance(case.then, Refused))
        passed = passed & piece.valid
    return split([*cases, Case(passed, refusal)])


def _takes(item: Any) -> int:
    """How many axes of the array one item of the key takes: a mask its own axes, `None` and `...` none."""
    if isinstance(item, Mask):
        return len(item.shape)
    return int(item is not None and item is not Ellipsis)


def _item(item: object) -> Any:
    """One item of an index as the rule reads it.

    An integer of any integer type is an `int`. A bool is a mask with no
    axes, which selects one element or none; a NumPy bool too, under a
    library that reads it as NumPy does. A list, or a tuple inside the
    key, is an `IntArray` of its shape whose positions are known, or a
    `Mask` when it holds only bools.
    """
    if item is None or item is Ellipsis or isinstance(item, (slice, IntArray, Mask)):
        return item
    if isinstance(item, bool):
        return Mask((), int(item))
    if is_bool(item):
        # A NumPy bool, where the library takes one (`Indexing.numpy_bool`), is a mask with no axes, as a bool array
        # with no axes is under every library.
        return Mask((), int(bool(item)))
    if isinstance(item, (list, tuple)):
        return _listed(item)
    try:
        return operator.index(item)  # type: ignore[arg-type]
    except TypeError:
        pass
    raise TypeError(f"not an index: {item!r}; an array is written IntArray(shape) or Mask(shape)")


read_item = _item
"""One item of a key as `index` reads it, raising `TypeError` for what is not one: for the facade's guards."""


def _listed(items: list[Any] | tuple[Any, ...] | range) -> IntArray | Mask:
    """A list in an index, or a tuple inside the key: integers, or bools, nested to any depth.

    A `range` is a sequence too. Bools beside integers are integers, as in
    the array NumPy, torch and JAX make of them.
    """
    shape: list[int] = []
    level: Any = items
    while isinstance(level, (list, tuple, range)):
        shape.append(len(level))
        level = level[0] if level else None
    flat: list[Any] = []

    def walk(value: Any, depth: int) -> None:
        if depth == len(shape):
            flat.append(value)
            return
        if not isinstance(value, (list, tuple, range)) or len(value) != shape[depth]:
            raise TypeError(f"not an index: {items!r} is not rectangular")
        for one in value:
            walk(one, depth + 1)

    walk(items, 0)
    if flat and all(is_bool(x) for x in flat):
        return Mask(tuple(shape), sum(bool(x) for x in flat))
    values = [int(bool(x)) if is_bool(x) else operator.index(x) for x in flat]
    # NumPy makes an empty list an array of integers, as it does no other empty array.
    kind = element_kind(flat) if flat else "i"
    if kind == "u" and casts():
        # An array of `uint64`, which NumPy casts to intp for indexing: from 2**63 the positions wrap around.
        values = [value - 2 * INTP if value >= INTP else value for value in values]
    return _Written(tuple(shape), tuple(values), kind)


def _past_the_default(given: Sequence[object]) -> Refused | None:
    """The refusal of a Python int of the key outside the library's default integer, alone or in a list, or None.

    JAX makes each an array of its default integer, `int32`, or `int64` in
    its 64-bit mode, before it reads it (`Indexing.default_int_key`). A
    slice's bounds are not made arrays.
    """
    dtypes = LIBRARY.get().dtypes
    bound = 1 << (8 * dtypes.DTYPE_INFO[dtypes.WEAK_DEFAULT[int]][1] - 1)

    def past(value: object) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool):
            return None if -bound <= value < bound else value
        if isinstance(value, (list, tuple)):
            return next((found for found in map(past, value) if found is not None), None)
        return None

    for item in given:
        found = past(item)
        if found is not None:
            message = f"index {found} does not fit the default integer, of {bound.bit_length()} bits"
            return refused("argument-overflow", message, "OverflowError")
    return None


def _advanced(operand: Shape, items: list[Any], ix: Indexing, run: int | None = None) -> Outcome[Shape]:
    """An index with an `IntArray` or a `Mask`: NumPy's advanced indexing.

    The arrays, the masks (as the positions they select) and the integers
    broadcast together. Their result goes where they stand when they are
    next to each other in the key, and in front otherwise. Every refusal
    is an `IndexError`. Under `Indexing.masks_before_broadcast` the checks
    are made in NumPy's order: the masks, the integers, the broadcast, and
    the positions of each array in turn; a check in doubt before one that
    refuses at every size makes the answer `Unknown`. A library whose
    integers are applied first (`IntRole.APPLIED_FIRST`) leaves them out,
    and the arrays of no axes with them: each removes its axis, and the
    rule places what is left.

    `run` is where the operand holds a run of axes, which `_with_run` has
    put among the axes `...` stands for; an axis after it is named from
    the back. Sizes that meet and may differ are each a `Doubt`, and the
    likely reading is the one where they are equal.
    """
    if sum(1 for item in items if item is Ellipsis) > 1:
        return _several_ellipses(ix, items, operand)
    consuming = sum(_takes(item) for item in items)

    def label(axis: int) -> int:
        return axis if run is None or axis < run else axis - len(operand)

    if consuming > len(operand):
        return refused(
            "index-too-many",
            f"too many indices for an array of shape {fmt_shape(operand)}: {consuming} given",
            "IndexError",
        )
    if not any(item is Ellipsis for item in items):
        items = [*items, Ellipsis]
    ints_first = ix.int_beside_arrays is IntRole.APPLIED_FIRST
    as_positions = ix.int_beside_arrays is IntRole.POSITION
    must_match = ix.mask_axis is MaskAxis.MUST_MATCH
    # The checks made before the arrays are broadcast, in the order written: each as the rule
    # reads it, as it reads where the call is refused anyway (`_anyway`), whether it is a mask's,
    # and its piece of the cases.
    checks: list[tuple[Outcome[Shape], Outcome[Shape], bool, Later]] = []
    # The checks of the masks against their axes, read where the call is refused anyway.
    masks: list[Outcome[Shape]] = []
    shapes: list[Sizes] = []
    # Where among `shapes` a boolean scalar whose length is a name stands: it selects one element or none.
    scalar_masks: list[int] = []
    # The arrays of positions, checked once the size of the result is known,
    # and under `IntRole.POSITION` the integers beside them.
    arrays: list[tuple[Dim, IntArray | int, int]] = []
    # The result in order: a size, an answer about one size, or None where
    # the advanced indices go; its pieces for the cases; and the position in the key of each of them.
    kept: list[Dim | Run | Outcome[Dim] | None] = []
    kept_pieces: list[Later | None] = []
    positions: list[int] = []
    # The positions of the boolean scalars among them.
    booleans: list[int] = []
    # The checks NumPy makes in the order written, with the steps of the
    # slices: of the integers, and of the arrays of no axes, which are
    # integers to it. `zero` is how many come before the first step of 0,
    # or of a negative step the library refuses, `step` that refusal.
    ordered: list[Outcome[Shape]] = []
    zero: int | None = None
    step: Refused | None = None
    # The same with the steps that may be 0, and the first step refused, for `_with_steps`.
    met: list[_Met] = []
    # Where a `...` that stands only for the run of axes is, which may be no axis at all.
    run_ellipsis: int | None = None
    axis = 0
    # Where each item stands in the key, counting no integer applied first.
    position = -1
    for item in items:
        if ints_first and isinstance(item, int):
            size = cast(Dim, operand[axis])
            needed = ix.int_needs(item)
            int_check = _integer(size, item, label(axis), needed)
            int_piece: Later = (
                partial(_integer_split, size, item, label(axis), needed)
                if isinstance(int_check, Unknown)
                else int_check
            )
            ordered.append(int_check)
            checks.append((int_check, int_check, False, int_piece))
            met.append((int_check, None, False))
            axis += 1
            continue
        if ints_first and isinstance(item, IntArray) and not item.shape:
            # An array of no axes is an integer, applied first with them.
            arrays.append((cast(Dim, operand[axis]), item, label(axis)))
            ordered.append(_one_position(cast(Dim, operand[axis]), label(axis), ix))
            met.append((ordered[-1], None, False))
            axis += 1
            continue
        position += 1
        if item is None:
            kept.append(1)
            kept_pieces.append(1)
        elif item is Ellipsis:
            skipped = len(operand) - consuming
            if not ix.empty_ellipsis_separates:
                if skipped == 0:
                    # It stands for no axis, and so stands for nothing between the advanced indices.
                    position -= 1
                elif all(isinstance(entry, Run) for entry in operand[axis:axis + skipped]):
                    run_ellipsis = position
            kept.extend(operand[axis:axis + skipped])
            if run is None:
                kept_pieces.extend(cast(Sizes, operand[axis:axis + skipped]))
            axis += skipped
        elif isinstance(item, slice):
            if zero is None and ix.negative_step is not None and _backward_step([item]):
                zero, step = len(ordered), Refused(ix.negative_step)
                met.append((step, step, False))
            if _step_zero(item):
                if zero is None:
                    zero = len(ordered)
                    met.append((refused("slice-step-zero", "slice step cannot be zero", "ValueError"), None, False))
                kept.append(1)
                kept_pieces.append(1)
            else:
                doubt = _step_doubt(item)
                if doubt is not None and zero is None:
                    met.append(doubt)
                size = cast(Dim, operand[axis])
                length = _slice_length(size, item)
                kept.append(length)
                kept_pieces.append(partial(_slice_split, size, item) if isinstance(length, Unknown) else length)
            axis += 1
        else:
            if not positions or positions[-1] != position - 1:
                kept.append(None)
                kept_pieces.append(None)
            positions.append(position)
            if isinstance(item, Mask) and not item.shape:
                booleans.append(position)
            if isinstance(item, Mask):
                covered = cast(Sizes, operand[axis:axis + len(item.shape)])
                for i, (want, have) in enumerate(zip(item.shape, covered, strict=True)):
                    fits = _mask_axis(want, have, label(axis + i), item, must_match)
                    mask_refusal = between(_mask_refusal(have, label(axis + i), item), want, have)
                    masks.append(_anyway(fits, mask_refusal))
                    mask_piece: Later = (
                        partial(_mask_axis_split, want, have, must_match, mask_refusal)
                        if isinstance(fits, Unknown)
                        else fits
                    )
                    checks.append((fits, masks[-1], True, mask_piece))
                if not item.shape and not isinstance(item.length, int):
                    scalar_masks.append(len(shapes))
                shapes.append((item.length,))
                axis += len(item.shape)
            elif isinstance(item, IntArray):
                size = cast(Dim, operand[axis])
                if not item.shape and not as_positions:
                    # An array of no axes is an integer, checked where it is written with the integers.
                    one = _one_position(size, label(axis), ix)
                    one_refusal = _position_refusal(size, item, label(axis))
                    one_piece: Later = (
                        partial(_positions_split, size, 1, FALSE, 1, one_refusal) if isinstance(one, Unknown) else one
                    )
                    ordered.append(one)
                    checks.append((one, one, False, one_piece))
                    met.append((one, None, False))
                else:
                    arrays.append((size, item, label(axis)))
                    if not item.shape:
                        ordered.append(_one_position(size, label(axis), ix))
                        met.append((ordered[-1], None, False))
                shapes.append(item.shape)
                axis += 1
            elif as_positions:
                arrays.append((cast(Dim, operand[axis]), item, label(axis)))
                ordered.append(_integer(cast(Dim, operand[axis]), item, label(axis), ix.int_needs(item)))
                met.append((ordered[-1], None, False))
                shapes.append(())
                axis += 1
            else:
                size = cast(Dim, operand[axis])
                needed = ix.int_needs(item)
                int_check = _integer(size, item, label(axis), needed)
                int_piece = (
                    partial(_integer_split, size, item, label(axis), needed)
                    if isinstance(int_check, Unknown)
                    else int_check
                )
                ordered.append(int_check)
                checks.append((int_check, int_check, False, int_piece))
                met.append((int_check, None, False))
                shapes.append(())
                axis += 1
    # NumPy reads the masks first, and the arrays of positions last. A library that refuses a
    # negative step, as torch does, reads the steps in order with the integers, and the masks later.
    masked: list[_Met] = [(check, None, False) for check in masks]
    met = [*met, *masked] if ix.negative_step is not None else [*masked, *met]
    if zero is not None:
        before = ordered[:zero] if ix.negative_step is not None else [*masks, *ordered[:zero]]
        return _with_steps(_zero_step(before, None, step), met, cased=False)
    in_order = ix.masks_before_broadcast
    if in_order:
        # The masks first, then the integers in the order written, as NumPy and JAX check them.
        checks = [entry for entry in checks if entry[2]] + [entry for entry in checks if not entry[2]]

    def placed_arrays() -> Outcome[Shape]:
        """The arrays broadcast and put in place, with the checks of their positions."""
        apart = _apart(shapes)
        joined = _as_equal(_scalar_masks_read(shapes, scalar_masks), apart)
        if isinstance(joined, Refused):
            if not in_order:
                return apart
            return _first_fault([*(anyway for _, anyway, _, _ in checks), apart])
        # When they broadcast, the advanced indices pick no element exactly when
        # one of their sizes is 0: the product of all of them is 0 just then.
        picked = prod(d for shape in shapes for d in shape)
        # Whether the advanced indices stand together, so that their result goes
        # where the first of them stands. A library that leaves the boolean
        # scalars out of that question still puts the result at the first
        # advanced index, a boolean scalar included.
        counted = positions if ix.scalar_bool_adjacency else [p for p in positions if p not in booleans]
        together = _together(counted)
        if run_ellipsis is not None and together != _together([p - (p > run_ellipsis) for p in counted]):
            return Unknown(
                "whether the advanced indices stand together depends on whether the run of axes is empty: "
                f"{fmt_shape(operand)} with a '...' that stands for its run alone"
            )
        parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = [plain for plain, _, _, _ in checks]
        if not together:
            parts.append(joined)
        placed = False
        for part in kept:
            if part is None:
                if together and not placed:
                    parts.append(joined)
                    placed = True
            else:
                parts.append(part)
        answer = assemble(parts)
        empty = ix.empty_axis_positions
        # Under `IntRole.POSITION` integers and arrays of no axes are positions
        # only beside an array of some axes; alone they are integers.
        scalars = as_positions and any(shapes)
        # An axis the key keeps whole, or a slice of known length, that is 0: the result holds no element in
        # any reading of the parts in doubt, such as a slice whose length is not known.
        nothing = any(
            part is not None and not isinstance(part, (Run, Known, Unknown, Refused)) and at_most(part, 0)
            for part in kept
        )
        held: Outcome[Shape] = Known((0,)) if nothing and not isinstance(answer, Refused) else answer
        # Whether every kept axis is proven non-empty (needed to avoid NumPy 2.1/2.3 version quirks),
        # and the condition for some kept axis to be empty (for `Decision.ACCEPT` under JAX/torch).
        can_case = run is None and not any(is_step for _, _, is_step in met)
        kept_all_positive = False
        kept_empty_cond: Condition | None = None
        if can_case:
            kept_dims: list[Dim] = []
            unknown_kept = False
            for kp in kept:
                if kp is None:
                    continue
                if isinstance(kp, Known):
                    kept_dims.append(kp.value)
                elif isinstance(kp, (Unknown, Refused, Run)):
                    unknown_kept = True
                else:
                    kept_dims.append(kp)
            if not unknown_kept:
                if any(isinstance(d, AnyDim) for d in kept_dims):
                    kept_all_positive = False
                    kept_empty_cond = None
                else:
                    kept_prod = prod(kept_dims)
                    if isinstance(kept_prod, AnyDim):
                        kept_all_positive = False
                        kept_empty_cond = None
                    else:
                        kept_all_positive = at_least(kept_prod, 1)
                        kept_empty_cond = FALSE if kept_all_positive else compare(kept_prod, "==", 0)
            elif any(not isinstance(d, AnyDim) and at_most(d, 0) for d in kept_dims):
                kept_empty_cond = TRUE
        # The positions of each array in the order written, as NumPy reads them: those on an axis of
        # size 0, and those of a list, which are known and checked as integers are where the arrays
        # pick an element.
        positioned: list[Outcome[Shape]] = []
        positioned_pieces: list[Later] = []
        for size, item, axis in arrays:
            if isinstance(item, int) and not scalars:
                needed = ix.int_needs(item)
                int_check = _integer(size, item, axis, needed)
                positioned.append(int_check)
                if can_case:
                    positioned_pieces.append(
                        partial(_integer_split, size, item, axis, needed)
                        if isinstance(int_check, Unknown)
                        else int_check
                    )
            else:
                arr = IntArray(()) if isinstance(item, int) else item
                pos_check = _positions(size, arr, axis, picked, held, empty, scalars)
                positioned.append(pos_check)
                if can_case:
                    pos_piece = _positions_piece(
                        size, arr, axis, picked, empty, scalars, kept_all_positive, kept_empty_cond, pos_check
                    )
                    if pos_piece is None:
                        can_case = False
                    else:
                        positioned_pieces.append(pos_piece)
            if isinstance(item, _Written) and item.values and not as_positions:
                w_check = _written(size, item, axis, picked, answer, ix)
                positioned.append(w_check)
                if can_case:
                    w_piece = _written_piece(
                        size, item, axis, picked, ix, kept_all_positive, kept_empty_cond, w_check
                    )
                    if w_piece is None:
                        can_case = False
                    else:
                        positioned_pieces.append(w_piece)
        whole = assemble([answer, *positioned]) if positioned else answer
        if in_order:
            whole = _in_order(whole, [*(anyway for _, anyway, _, _ in checks), _anyway(joined, apart), *positioned])
        if not can_case or not isinstance(whole, Unknown):
            return whole
        if isinstance(joined, Known):
            joined_pieces: list[Later] = list(cast(Sizes, joined.value))
        else:
            rank = max((len(s) for s in shapes), default=0)
            joined_pieces = [
                partial(
                    stretch_split,
                    [s[len(s) - (rank - i)] for s in shapes if len(s) >= rank - i],
                    apart.refusal,
                )
                for i in range(rank)
            ]
        pieces: list[Later] = [piece for _, _, _, piece in checks]
        if not together:
            pieces.extend(joined_pieces)
        placed_pieces = False
        for kp_piece in kept_pieces:
            if kp_piece is None:
                if together and not placed_pieces:
                    pieces.extend(joined_pieces)
                    placed_pieces = True
            else:
                pieces.append(kp_piece)
        pieces.extend(positioned_pieces)
        return with_cases(whole, pieces)

    return _with_steps(placed_arrays(), met, cased=False)


def _written(
    size: Dim, item: _Written, axis: int, picked: Dim, result: Outcome[Shape], ix: Indexing
) -> Outcome[Shape]:
    """The bounds check of a list of positions written in the key, as each of its positions were an integer.

    NumPy reads the positions only for the elements the advanced indices
    pick, and before 2.3 lets one out of bounds pass when the result has
    no elements: `Indexing.written_positions` says so. The refusal names the first position
    out of bounds, in the order written, as NumPy's does.
    """
    needs = [(ix.int_needs(value), value) for value in item.values]
    needed, farthest = max(needs)
    # An axis of size 0 refuses every position: `_positions` says so already.
    if size == 0 or at_least(size, needed) or (isinstance(picked, int) and picked == 0):
        return Known(())
    position = next((value for need, value in needs if isinstance(size, int) and need > size), farthest)
    check = _integer(size, position, axis, ix.int_needs(position))
    if not isinstance(check, Refused):
        return check
    if not at_least(picked, 1):
        return Unknown(f"index {position} is out of bounds for axis {axis} unless the index arrays pick no element",
                       check)
    empty = ix.written_positions
    if empty is Decision.REFUSE or (isinstance(result, Known) and _has_elements(result.value)):
        return check
    if empty is Decision.ACCEPT:
        if isinstance(result, Known) and _no_elements(result.value):
            return Known(())
        return Unknown(f"index {position} is out of bounds for axis {axis}, which passes only when the result "
                       "has no elements", check)
    return Unknown(
        f"index {position} is out of bounds for axis {axis}: an IndexError from NumPy 2.3, which passes before it "
        "when the result may have no elements",
        check,
    )


def _mask_axis(want: Dim, have: Dim, axis: int, mask: Mask, must_match: bool) -> Outcome[Shape]:
    """The check one axis of a mask needs: the array's size there, or 0.

    NumPy takes a mask axis of size 0 against an axis of any size; a
    library where it `must_match` does not.
    """
    refusal = _mask_refusal(have, axis, mask)
    answer = check_only(meet([want, have], refusal, f"the mask and axis {axis}"))
    if isinstance(answer, Known):
        return answer
    zero = not must_match and not at_least(want, 1)
    if zero and at_most(want, 0):
        return Known(())
    reason = f"the mask's size {fmt(want)} on axis {axis} must be 0 or the axis's size {fmt(have)}"
    if isinstance(answer, Refused):
        return Unknown(reason, answer) if zero else answer
    # The sizes may be equal: the likely reading is that they are, and the mask fits, unless they are equal
    # only where a name is 0 or 1.
    doubts = tuple(d if d.likely is not None else replace(d, likely=Known(have)) for d in answer.doubts)
    likely: Known[Shape] | Refused = answer.likely if isinstance(answer.likely, Refused) else Known(())
    return Unknown(reason if zero else answer.reason, likely, doubts, ())


def _mask_refusal(have: Dim, axis: int, mask: Mask) -> Refusal:
    """The refusal of a mask that does not fit axis `axis`, of size `have`."""
    return Refusal(
        "index-mask-shape",
        f"a boolean index of shape {fmt_shape(mask.shape)} does not match axis {axis}, of size {fmt(have)}",
        "IndexError",
        axis=axis,
    )


def _anyway(check: Outcome[Shape], refusal: Refused) -> Outcome[Shape]:
    """A check of sizes that must be equal, read where the call is refused whatever it says.

    The likely reading of sizes that may differ is that they are equal,
    since the call is taken to be valid. Where a later check refuses at
    every size, the call is not valid, and the sizes are taken to be what
    they are at most sizes: not equal, so this check's `refusal` comes
    first. A mask of `n` on an axis of 3 before an integer out of bounds is
    refused for the mask at every `n` but 0 and 3.
    """
    if isinstance(check, Unknown) and isinstance(check.likely, Known):
        return Unknown(check.reason, refusal, check.doubts, check.partial)
    return check


def _apart(shapes: Sequence[Sizes]) -> Refused:
    """The refusal of index arrays of these shapes, which do not broadcast."""
    listing = " ".join(fmt_shape(s) for s in shapes)
    return refused("index-broadcast", f"the index arrays do not broadcast: {listing}", "IndexError")


def _scalar_masks_read(shapes: list[Sizes], scalars: list[int]) -> Outcome[Shape]:
    """The broadcast of the index arrays, where the boolean scalars at `scalars` select one element or none.

    A boolean scalar's length is a name, but only 0 or 1: where the
    arrays broadcast to one shape at each, that is the answer, as `(0,)`
    beside a bool is `(0,)` either way.
    """
    joined = _broadcast(*shapes)
    if isinstance(joined, Known) or not scalars or len(scalars) > 3:
        return joined
    readings = set()
    for lengths in itertools.product((0, 1), repeat=len(scalars)):
        given = dict(zip(scalars, lengths, strict=True))
        reading = _broadcast(*((given[i],) if i in given else shape for i, shape in enumerate(shapes)))
        if not isinstance(reading, Known):
            return joined
        readings.add(reading.value)
    return Known(readings.pop()) if len(readings) == 1 else joined


def _first_fault(checks: Sequence[Outcome[Shape]]) -> Outcome[Shape]:
    """The checks in the order NumPy makes them, the last of which, at least, refuses at every size.

    The first refusal stands where every check before it passes. Where one
    of those may refuse, the answer is `Unknown`, likely the first of them
    likely to refuse; else the refusal.
    """
    first = next(i for i, check in enumerate(checks) if isinstance(check, Refused))
    refusal = cast(Refused, checks[first])
    return _zero_step(checks[:first], None, refusal, refusal.refusal.message)


def _in_order(answer: Outcome[Shape], checks: Sequence[Outcome[Shape]]) -> Outcome[Shape]:
    """`answer`, with its refusal the first that `checks`, in the order NumPy makes them, meet.

    `answer` is the rule's, the checks assembled with the shape. Where a
    check refuses at every size after one that may, NumPy raises the
    earlier one where it does, and `_first_fault` says so; where the
    answer is likely a refusal, it is the first check's that is.
    """
    if any(isinstance(check, Refused) for check in checks):
        return _first_fault(checks)
    if isinstance(answer, Unknown) and isinstance(answer.likely, Refused):
        likely = next(
            (check.likely for check in checks if isinstance(check, Unknown) and isinstance(check.likely, Refused)),
            answer.likely,
        )
        return Unknown(answer.reason, likely, answer.doubts, answer.partial)
    return answer


def _as_equal(joined: Outcome[Shape], apart: Refused) -> Outcome[Shape]:
    """The broadcast of the index arrays, read where the sizes that met are equal.

    Each doubt is named `"index-broadcast"`, the refusal it would be, and
    one that `broadcast` left with no likely size (two names) takes the
    first of them. The likely shape is then the partial shape with each
    doubt's size, unless a doubt is likely a refusal: sizes never equal,
    which fit only if one of them is 1. That refusal is `apart`, NumPy's
    `IndexError`, not the `ValueError` of `broadcast`.
    """
    if isinstance(joined, Refused):
        return apart
    if not isinstance(joined, Unknown):
        return joined
    if joined.partial is None:
        return Unknown(joined.reason, apart if isinstance(joined.likely, Refused) else joined.likely, joined.doubts)

    def settled(doubt: Doubt) -> Doubt:
        likely = doubt.likely
        if likely is None:
            likely = Known(next((d for d in doubt.sizes if not isinstance(d, AnyDim)), ANY))
        elif isinstance(likely, Refused):
            likely = apart
        return Doubt("index-broadcast", doubt.sizes, doubt.axis, likely)

    partial = tuple(settled(d) if isinstance(d, Doubt) else d for d in joined.partial)
    doubts = tuple(settled(d) for d in joined.doubts)
    likely: Known[Shape] | Refused | None = joined.likely
    if isinstance(likely, Refused):
        likely = apart
    else:
        readings = [d.likely for d in partial if isinstance(d, Doubt)]
        if all(isinstance(d, Known) for d in readings):
            likely = Known(tuple(
                cast(Known[Dim], d.likely).value if isinstance(d, Doubt) else cast(Dim | Run, d) for d in partial
            ))
    return Unknown(joined.reason, likely, doubts, partial)


def _positions(
    size: Dim, item: IntArray, axis: int, picked: Dim, result: Outcome[Shape], empty: Decision, scalars: bool = False
) -> Outcome[Shape]:
    """The check an array of positions needs: an element on the axis, unless nothing is picked.

    NumPy reads the positions only for the elements the advanced indices
    pick together, so an axis of size 0 is refused only when they pick
    one. `picked` is 0 just when they pick none. An array of no axes is an
    integer to NumPy, and is checked whatever is picked. NumPy before 2.3
    also lets the positions pass when the result has no elements, with a
    `DeprecationWarning`; there the answer is `Unknown`, and the likely
    reading is the refusal of the newer versions. That is `empty`,
    `Decision.DEPENDS`; a library that always refuses there is `REFUSE`,
    and one that always lets them pass is `ACCEPT`. Where `scalars`, an
    array of no axes, or an integer, is positions like the others
    (`IntRole.POSITION`).
    """
    array = bool(item.shape) or scalars
    count = picked if array else 1
    if (isinstance(count, int) and count == 0) or at_least(size, 1):
        return Known(())
    refusal = refused(
        "index-out-of-bounds",
        f"an array of positions of shape {fmt_shape(item.shape)} indexes axis {axis}, of size {fmt(size)}",
        "IndexError",
        axis=axis,
        sizes=(size,),
    )
    if at_most(size, 0) and not at_least(count, 1):
        # Every position is out of bounds, and the advanced indices may pick none.
        return Unknown(
            f"positions on axis {axis}, of size {fmt(size)}, are out of bounds unless the index arrays are empty",
            refusal,
        )
    if at_most(size, 0):
        if not array or (isinstance(result, Known) and _has_elements(result.value)):
            return refusal
        if empty is Decision.REFUSE:
            return refusal
        if empty is Decision.ACCEPT:
            if isinstance(result, Known) and _no_elements(result.value):
                return Known(())
            return Unknown(
                f"positions on axis {axis}, of size {fmt(size)}, pass only when the result has no elements", refusal
            )
        return Unknown(
            f"positions on axis {axis}, of size {fmt(size)}, are an IndexError from NumPy 2.3, "
            "and pass before it when the result may have no elements",
            refusal,
        )
    return doubted_empty(
        (size,), refusal, Known(()), f"positions on axis {axis} need its size {fmt(size)} to be at least 1"
    )


def _position_refusal(size: Dim, item: IntArray, axis: int) -> Refused:
    """The refusal of an array of positions on an axis of size `size`."""
    return refused(
        "index-out-of-bounds",
        f"an array of positions of shape {fmt_shape(item.shape)} indexes axis {axis}, of size {fmt(size)}",
        "IndexError",
        axis=axis,
        sizes=(size,),
    )


def _mask_axis_split(
    want: Dim, have: Dim, must_match: bool, refusal: Refused
) -> Split | Known[Sizes] | Refused | None:
    """The cases of one axis of a boolean mask: `want == have` (or `want == 0` where empty fits any)."""
    if isinstance(want, AnyDim) or isinstance(have, AnyDim):
        return None
    fits = compare(want, "==", have) if must_match else any_of(compare(want, "==", 0), compare(want, "==", have))
    return either(fits, Known(()), refusal)


def _positions_split(
    size: Dim, picked: Dim, kept_empty: Condition, needed: int, refusal: Refused
) -> Split | Known[Sizes] | Refused | None:
    """The cases of positions on one axis: `size >= needed`, or nothing picked, or (under ACCEPT) empty result."""
    if isinstance(size, AnyDim) or isinstance(picked, AnyDim):
        return None
    fits = any_of(compare(size, ">=", needed), compare(picked, "==", 0), kept_empty)
    return either(fits, Known(()), refusal)


def _positions_piece(
    size: Dim,
    item: IntArray,
    axis: int,
    picked: Dim,
    empty: Decision,
    scalars: bool,
    kept_all_positive: bool,
    kept_empty: Condition | None,
    check: Outcome[Shape],
) -> Later | None:
    """The lazy piece for `_positions`, or None when the answer depends on the NumPy version or `ANY`."""
    if not isinstance(check, Unknown):
        return check
    array = bool(item.shape) or scalars
    count: Dim = picked if array else 1
    if isinstance(size, AnyDim) or isinstance(count, AnyDim):
        return None
    refusal = _position_refusal(size, item, axis)
    if not array or empty is Decision.REFUSE or kept_all_positive:
        return partial(_positions_split, size, count, FALSE, 1, refusal)
    if empty is Decision.ACCEPT:
        if kept_empty is None:
            return None
        return partial(_positions_split, size, count, kept_empty, 1, refusal)
    # NumPy (`Decision.DEPENDS`) with a kept axis that may be empty: 2.1-2.2 and 2.3+ disagree at size == 0.
    return None


def _written_piece(
    size: Dim,
    item: _Written,
    axis: int,
    picked: Dim,
    ix: Indexing,
    kept_all_positive: bool,
    kept_empty: Condition | None,
    check: Outcome[Shape],
) -> Later | None:
    """The lazy piece for `_written` list positions, or None when version-dependent or `ANY`."""
    if not isinstance(check, Unknown):
        return check
    if isinstance(size, AnyDim) or isinstance(picked, AnyDim):
        return None
    needs = [(ix.int_needs(value), value) for value in item.values]
    needed, farthest = max(needs)
    position = next((value for need, value in needs if isinstance(size, int) and need > size), farthest)
    refusal = refused(
        "index-out-of-bounds",
        f"index {position} is out of bounds for axis {axis} with size {fmt(size)}",
        "IndexError",
        axis=axis,
        sizes=(size, position),
    )
    if ix.written_positions is Decision.REFUSE or kept_all_positive:
        return partial(_positions_split, size, picked, FALSE, needed, refusal)
    if ix.written_positions is Decision.ACCEPT:
        if kept_empty is None:
            return None
        return partial(_positions_split, size, picked, kept_empty, needed, refusal)
    return None


def _one_position(size: Dim, axis: int, ix: Indexing) -> Outcome[Shape]:
    """The check of an array of positions of no axes, which NumPy reads as an integer: an element on the axis."""
    return _positions(size, IntArray(()), axis, 1, Known(()), ix.empty_axis_positions)


def _has_elements(shape: Shape) -> bool:
    """Whether a shape provably has an element: never with a run, whose axes may be 0."""
    return not any(isinstance(d, Run) for d in shape) and at_least(prod(cast(Sizes, shape)), 1)


def _no_elements(shape: Shape) -> bool:
    """Whether a shape provably has no element: a size of 0 outside its run."""
    return at_most(prod(d for d in shape if not isinstance(d, Run)), 0)


@gated
@uses_facts
def nonzero(mask: Mask, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of each array `numpy.nonzero` returns: `(length,)`.

    There is one array per axis of the mask, and `np.where` with one
    operand is the same.

    Args:
        mask: The mask of the elements that are not zero.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `(mask.length,)`. `Refused`, raising `ValueError`, for a mask with
        no axes.

    Raises:
        TypeError: When `mask` is not a `Mask`: a shape is `Mask(shape)`.
    """
    _a_mask(mask, "nonzero")
    if not mask.shape:
        return refused("nonzero-scalar", "nonzero of an array with no axes is not allowed")
    return Known((mask.length,))


@gated
@uses_facts
def flatnonzero(mask: Mask, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.flatnonzero`: `(mask.length,)`.

    Args:
        mask: The mask of the elements that are not zero.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape.

    Raises:
        TypeError: When `mask` is not a `Mask`: a shape is `Mask(shape)`.
    """
    _a_mask(mask, "flatnonzero")
    return Known((mask.length,))


@gated
@uses_facts
def argwhere(mask: Mask, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.argwhere`: `(mask.length, number of axes)`.

    Args:
        mask: The mask of the elements that are not zero.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape.

    Raises:
        TypeError: When `mask` is not a `Mask`: a shape is `Mask(shape)`.
    """
    _a_mask(mask, "argwhere")
    return Known((mask.length, len(mask.shape)))


def _a_mask(mask: object, rule: str) -> None:
    if not isinstance(mask, Mask):
        raise TypeError(f"{rule} takes a Mask, not {type(mask).__name__}: a mask of shape s is Mask(s)")


def _integer(size: Dim, position: int, axis: int, needed: int) -> Outcome[Shape]:
    """An integer index: no axis in the result, and a bounds check that the axis has `needed` elements."""
    if at_least(size, needed):
        return Known(())
    refusal = refused(
        "index-out-of-bounds",
        f"index {position} is out of bounds for axis {axis} with size {fmt(size)}",
        "IndexError",
        axis=axis,
        sizes=(size, position),
    )
    if at_most(size, needed - 1):
        return refusal
    reason = f"index {position} needs {fmt(size)} to be at least {needed}"
    if below_when_large(size, needed):
        # Too short wherever no name is 0 or 1, as an axis of `2 - m` is for index 0: likely refused.
        return Unknown(reason, refusal)
    return Unknown(reason, Known(()))


def _integer_split(size: Dim, position: int, axis: int, needed: int) -> Split | Known[Sizes] | Refused | None:
    """The cases of an integer index: no axis where the size reaches it, an `IndexError` where it does not."""
    if isinstance(size, AnyDim):
        return None
    refusal = refused(
        "index-out-of-bounds",
        f"index {position} is out of bounds for axis {axis} with size {fmt(size)}",
        "IndexError",
        axis=axis,
        sizes=(size, position),
    )
    fits = compare(size, ">=", needed)
    return either(fits, Known(()), refusal)


def _slice_split(size: Dim, item: slice) -> Split | Known[Sizes] | Refused | None:
    """The cases of a slice of an axis whose size is a formula.

    Python clamps each end of a slice to the axis, and which way it clamps
    changes at a few sizes set by the bounds. Between two of those sizes,
    each end is a constant or the size plus a constant, so the length is a
    constant or one formula in the size. Each stretch of sizes is a case:
    `a[:5]` is 5 where the axis has at least 5 elements, and the size of
    the axis where it has at most 4.
    """
    start, stop, step = (_part(item.start), _part(item.stop), _part(item.step))
    if isinstance(size, AnyDim) or any(isinstance(part, AnyDim) for part in (start, stop, step)):
        return None
    if not isinstance(step, (int, type(None))):
        return None
    stride = 1 if step is None else step
    if not isinstance(start, (int, type(None))) or not isinstance(stop, (int, type(None))):
        return _sized_split(size, start, stop, stride)
    if isinstance(size, int):
        return Known((_fast.slice_count(size, slice(start, stop, stride)),))
    found = _stretch_lengths(size, start, stop, stride)
    cases: list[Case[Sizes]] = []
    for low, high, length in reversed(found):
        when = compare(size, ">=", low)
        if high is not None:
            when = all_of(when, compare(size, "<=", high))
        cases.append(Case(when, Known((length,))))
    return split(cases)


Stretch = tuple[int, int | None, Dim, tuple[int, int] | None]
"""Sizes from `low` to `high` (None: no end), the slice's length there, and its rate `(a, b)`, where the
length is `ceil((a*size + b) / k)`, or None where it is a constant."""


def _stretch_lengths(
    size: Dim, start: int | None, stop: int | None, stride: int, least: int = 0, most: int | None = None
) -> list[tuple[int, int | None, Dim]]:
    """The length of a slice with integer bounds on each stretch of sizes, as `(low, high, length)`.

    The stretches run from size `least` up to `most`, or with no end, and
    two next to each other never have the same length.
    """
    marks = {least}
    for bound in (start, stop):
        if bound is not None:
            marks.update(v for v in (bound, bound + 1, -bound, -bound - 1) if v >= least)
    # Where the span crosses the point below which the length is 0.
    k = abs(stride)
    for low, _ in _stretches(marks):
        alpha, beta = _span(low, start, stop, stride)
        if alpha == 1:
            marks.add(max(least, 1 - k - beta))
        elif alpha == -1:
            marks.add(max(least, beta + k))
    found: list[Stretch] = []
    for low, high in _stretches(marks):
        if most is not None:
            if low > most:
                break
            high = most if high is None else min(high, most)
        alpha, beta = _span(low, start, stop, stride)
        entry: Stretch
        if alpha == 0 or alpha * low + beta <= -k:
            entry = (low, high, max(0, -(-(alpha * low + beta) // k)), None)
        elif alpha == 1:
            entry = (low, high, floordiv(add(size, beta + k - 1), k), (alpha, beta))
        else:
            entry = (low, high, floordiv(sub(beta + k - 1, size), k), (alpha, beta))
        if found and found[-1][2] == entry[2]:
            found[-1] = (found[-1][0], high, entry[2], entry[3])
        else:
            found.append(entry)
    joined: list[Stretch] = []
    for entry in found:
        while joined:
            both = _joined(joined[-1], entry, k)
            if both is None:
                break
            joined.pop()
            entry = both
        joined.append(entry)
    return [(low, high, length) for low, high, length, _ in joined]


def _joined(before: Stretch, after: Stretch, k: int) -> Stretch | None:
    """Two stretches next to each other as one, where one length holds on both, or None.

    A formula that is one integer on its stretch, as `2 - n` is 0 where
    `n` is 2, is that integer. A formula that also gives the integer of
    the stretch beside it, as `n // 2` gives 0 at size 0, holds on both.
    """
    one, other = _constant(before, k), _constant(after, k)
    if one is not None and one == other:
        return (before[0], after[1], one, None)
    for value, ends, formula in ((one, before, after), (other, after, before)):
        rate = formula[3]
        if value is not None and rate is not None and ends[1] is not None:
            if all(-(-(rate[0] * v + rate[1]) // k) == value for v in (ends[0], ends[1])):
                return (before[0], after[1], formula[2], rate)
    return None


def _constant(stretch: Stretch, k: int) -> int | None:
    """The length on a stretch where it is one integer: a constant, or a rate equal at both ends of the stretch.

    A rate never falls or never rises, so equal at both ends it is equal on all of it.
    """
    low, high, length, rate = stretch
    if rate is None:
        return cast(int, length)
    if high is None:
        return None
    first, last = (-(-(rate[0] * v + rate[1]) // k) for v in (low, high))
    return first if first == last else None


def _integer_bounds(size: Dim, start: int | None, stop: int | None, stride: int) -> Outcome[Dim]:
    """A slice with integer bounds of an axis whose size is a formula, by its stretches of sizes.

    Only the sizes the axis can take, by its bounds, are read. One length
    on all of them is the answer. Otherwise the likely reading is the
    length on a long axis, the last stretch, which is never negative.
    """
    low, high = bounds(size)
    least = 0 if low is None else max(0, low)
    found = _stretch_lengths(size, start, stop, stride, least, None if high is None or high < least else high)
    if len(found) == 1:
        return Known(found[0][2])
    likely = found[-1][2]
    if stride < 0 and (start is not None or stop is not None):
        reason = f"a backward slice with bounds over an axis of size {fmt(size)} has no one formula"
    else:
        reason = f"the slice selects {fmt(likely)} elements only when the axis, of size {fmt(size)}, is long enough"
    return Unknown(reason, Known(likely))


def _sized_split(size: Dim, start: Dim | None, stop: Dim | None, stride: int) -> Split | Known[Sizes] | Refused | None:
    """The cases of a slice with a bound that is a size: each end clamped one way or the other.

    An end that is never negative is the bound where it is at most the
    size, and the size beyond. One never above -1 counts from the end. One
    of either sign has both. Each pair of ends gives the length, or 0
    where they cross. Only a positive step is written.
    """
    if stride < 0:
        return None
    starts, stops = _clamped(size, start, 0), _clamped(size, stop, size)
    if starts is None or stops is None:
        return None
    cases: list[Case[Sizes]] = []
    for when_start, low in starts:
        for when_stop, high in stops:
            when = all_of(when_start, when_stop)
            span = sub(high, low)
            count = _ceil_div(span, stride)
            if isinstance(span, AnyDim) or isinstance(count, AnyDim):
                # Past `forms.MAX_TERMS` terms, which a condition cannot mention: no cases.
                return None
            if never_negative(span):
                cases.append(Case(when, Known((count,))))
            elif never_positive(span):
                cases.append(Case(when, Known((0,))))
            else:
                cases.append(Case(all_of(when, compare(span, ">=", 1)), Known((count,))))
                cases.append(Case(all_of(when, compare(span, "<=", 0)), Known((0,))))
    return split(cases)


def _clamped(size: Dim, bound: Dim | None, default: Dim) -> list[tuple[Condition, Dim]] | None:
    """Where one end of a slice falls, by cases: `min(bound, size)` from 0 up, `max(size + bound, 0)` below.

    None where `size + bound` or `size + 1` has more than `forms.MAX_TERMS`
    terms, and so is `ANY`, which a condition cannot mention.
    """
    if bound is None:
        return [(TRUE, default)]
    moved, past = add(size, bound), add(size, 1)
    if isinstance(moved, AnyDim) or isinstance(past, AnyDim):
        return None
    ahead: list[tuple[Condition, Dim]] = [(compare(bound, "<=", size), bound), (compare(bound, ">=", past), size)]
    behind: list[tuple[Condition, Dim]] = [(compare(moved, ">=", 0), moved), (compare(moved, "<=", -1), 0)]
    if never_negative(bound):
        return ahead
    if never_positive(add(bound, 1)):
        return behind
    return [
        (all_of(compare(bound, ">=", 0), ahead[0][0]), bound),
        ahead[1],
        (all_of(compare(bound, "<=", -1), behind[0][0]), moved),
        behind[1],
    ]


def _stretches(marks: set[int]) -> list[tuple[int, int | None]]:
    """The stretches of sizes between the marks: `[(0, 2), (3, 4), (5, None)]` for marks 0, 3 and 5."""
    ordered = sorted(marks)
    return [(low, ordered[i + 1] - 1 if i + 1 < len(ordered) else None) for i, low in enumerate(ordered)]


def _span(length: int, start: int | None, stop: int | None, stride: int) -> tuple[int, int]:
    """The distance a slice covers at an axis of this length, as `(a, b)` for `a*length + b`.

    It is the stop less the start for a positive step and the start less
    the stop for a negative one, each end clamped as `slice.indices` does.
    The pair holds for every length between the same two marks.
    """
    first = _end(length, start, stride, is_start=True)
    last = _end(length, stop, stride, is_start=False)
    if stride < 0:
        first, last = last, first
    return last[0] - first[0], last[1] - first[1]


def _end(length: int, bound: int | None, stride: int, is_start: bool) -> tuple[int, int]:
    """Where a start or a stop falls, as `(a, b)` for `a*length + b`: CPython's `PySlice_AdjustIndices`."""
    forward = stride > 0
    lower, upper = ((0, 0), (1, 0)) if forward else ((0, -1), (1, -1))
    if bound is None:
        return lower if is_start == forward else upper
    if bound < 0:
        return lower if length + bound < lower[1] else (1, bound)
    return upper if bound > length + upper[1] else (0, bound)


@gated
@uses_facts
def slice_length(size: DimLike, item: slice, *, facts: Facts | None = None) -> Outcome[Dim]:
    """How many elements a slice selects from an axis.

    For a known size this is `len(range(*item.indices(size)))`. For a
    formula the answer is `Known` where one formula holds for every
    assignment (`n[::2]` is `(n+1)//2`, `n[:]` is `n`, `n[5:2]` is 0)
    and `Unknown` otherwise, likely the length on a long axis, which is
    never negative (`n[1:]` is `n-1` unless `n` is 0, `n[-2:5]` is 0
    from `n` of 7 up).

    Args:
        size: The size of the axis.
        item: The slice. Its start, stop and step are integers, sizes
            (`k`, `n - 1`) or None. A step that is a size has no formula.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The number of elements selected.

    Raises:
        ValueError: When the step is 0, as NumPy and Python do.
        TypeError: When a part of the slice is not an integer, a size or
            None, or `item` is not a slice.
    """
    if not isinstance(item, slice):
        raise TypeError(f"slice_length takes a slice, not {type(item).__name__}: slice(start, stop, step)")
    return _slice_length(dim(size), item)


def _slice_length(size: Dim, item: slice) -> Outcome[Dim]:
    start, stop, step = (_part(item.start), _part(item.stop), _part(item.step))
    if step == 0:
        raise ValueError("slice step cannot be zero")
    if step is not None and not isinstance(step, int):
        # `ceil(n / k)` has no formula here, and a step of 0 raises.
        return Unknown(f"a slice whose step is the size {fmt(step)} has no formula", Known(ANY))
    stride = 1 if step is None else step
    if not isinstance(size, AnyDim) and bounds(size) == (0, 0):
        # An empty axis, as the facts may hold a name to be: no slice selects anything.
        return Known(0)
    if isinstance(start, AnyDim) or isinstance(stop, AnyDim):
        return Unknown("a bound of the slice is not known", Known(ANY))
    if isinstance(size, int) and isinstance(start, (int, type(None))) and isinstance(stop, (int, type(None))):
        return Known(_fast.slice_count(size, slice(start, stop, stride)))
    if isinstance(size, AnyDim):
        if start is None and stop is None and abs(stride) == 1:
            return Known(ANY)
        return Unknown("the size of the axis sliced is not known", Known(ANY))
    if isinstance(start, (int, type(None))) and isinstance(stop, (int, type(None))):
        return _integer_bounds(size, start, stop, stride)
    if _crossed(start, stop, stride):
        return Known(0)
    if stride < 0:
        return _backward(size, start, stop, -stride)
    # Where each end falls, as a formula over the size, when one formula
    # holds for every assignment; `sure` records whether it does.
    low, low_sure = _forward_bound(size, start, default=0)
    high, high_sure = _forward_bound(size, stop, default=None)
    if low_sure and low == size:
        # The start is at the end of the axis at every size, as `a` of at least 1 is for an axis of 1.
        return Known(0)
    span = sub(high, low)
    if isinstance(span, AnyDim):
        return Unknown(f"the slice of an axis of size {fmt(size)} has no formula", Known(ANY))
    if isinstance(span, int):
        count: Dim = _ceil_div(span, stride) if span > 0 else 0
    else:
        count = _ceil_div(span, stride)
    if low_sure and high_sure:
        if isinstance(span, int) or never_negative(span) or span == size:
            # A span of the whole axis is never negative, as `(n - m)[-n:]` is.
            return Known(count)
        if never_positive(span):
            return Known(0)
    crossed = _on_a_long_axis(span, size) <= 0
    if crossed or isinstance(count, int):
        # One length at every size is likely here, as for a start past the end: the cases say whether.
        one = _sized_split(size, start, stop, stride)
        if isinstance(one, Known):
            return Known(one.value[0])
    if crossed:
        # The ends cross on a long axis: no element is selected.
        count = 0
    return Unknown(
        f"the slice selects {fmt(count)} elements only when the axis, of size {fmt(size)}, is long enough",
        Known(count),
    )


def _crossed(start: Dim | None, stop: Dim | None, stride: int) -> bool:
    """Whether a slice selects nothing at every size: two bounds of one sign, the stop not past the start.

    Python clamps a bound of either sign to the axis without changing the
    order of two bounds of the same sign.
    """
    if start is None or stop is None:
        return False
    if not never_positive(sub(stop, start) if stride > 0 else sub(start, stop)):
        return False
    if never_negative(start) and never_negative(stop):
        return True
    return never_positive(add(start, 1)) and never_positive(add(stop, 1))


def _on_a_long_axis(value: Dim, size: Dim) -> int:
    """The value of a formula where the axis is long: its size's names far larger than the other names."""
    if not isinstance(value, PolyForm):
        return value if isinstance(value, int) else 1
    axis = set(forms.names(size))
    return forms.evaluate(value, {name: 1 << 20 if name in axis else 1 << 10 for name in forms.names(value)})


def _forward_bound(size: Dim, bound: Dim | None, default: int | None) -> tuple[Dim, bool]:
    """Where a start or a stop falls for a positive step.

    Returns the position as a formula and whether that formula is certain.
    The clamped position is `min(bound, size)` for a non-negative bound
    and `max(size + bound, 0)` for a negative one. A bound that is a
    formula of either sign, such as `n - 1` or `-k`, is read with the sign
    it has where no name is 0, and is not certain.
    """
    if bound is None:
        return (size, True) if default is None else (default, True)
    if never_negative(bound):
        if never_negative(sub(size, bound)):
            return bound, True
        if never_positive(sub(size, bound)):
            return size, True
        # Past the end of the axis where the bound's names are large beside it, as `m` is for an axis of 3.
        return (size if _on_a_long_axis(sub(size, bound), size) < 0 else bound), False
    moved = add(size, bound)
    if never_positive(bound) and never_positive(moved):
        # At 0, or before the start of the axis, as `-2*n` is for `n`: clamped to 0 either way.
        return 0, True
    either = not never_positive(add(bound, 1))
    if either and _on_a_long_axis(bound, size) >= 0:
        # Of either sign, and not negative on a long axis, `k - 1`: read as it is there, clamped to the axis.
        return (size if _on_a_long_axis(sub(size, bound), size) < 0 else bound), False
    # Negative, or of either sign and negative on a long axis, `-k` or `1 - k`: counted from the end.
    if never_negative(moved):
        return moved, not either
    if never_positive(moved):
        return 0, not either
    # Before the start of a long axis, as `-n` of `n - 1` is, the bound is clamped to 0.
    return (0 if _on_a_long_axis(moved, size) < 0 else moved), False


def _backward(size: Dim, start: Dim | None, stop: Dim | None, stride: int) -> Outcome[Dim]:
    """A slice with a negative step and a bound that is a size: no one formula is written."""
    return Unknown(
        f"a backward slice with bounds over an axis of size {fmt(size)} has no one formula",
        Known(ANY),
    )


def _ceil_div(value: Dim, stride: int) -> Dim:
    if stride == 1:
        return value
    return floordiv(add(value, stride - 1), stride)


def _part(value: object) -> Dim | None:
    """A start, stop or step: an integer of either sign, a size such as `k` or `n - 1`, or None."""
    if value is None:
        return None
    if isinstance(value, (PolyForm, AnyDim)):
        return normalize(value)
    if is_scalar_int(value):
        return int(cast(Any, value))
    raise TypeError(f"slice indices must be integers, sizes or None, not {type(value).__name__}")

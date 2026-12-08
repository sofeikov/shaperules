"""The contract a library fills in: the decisions it makes, never a size.

A library answers questions about the fixed parts of a call: the integers
written in a key or an axis argument, and the function's name. It answers
with an enum member, an int, a frozen record or a refusal. It never sees a
symbolic size and never returns a `Dim`, a condition or an `Outcome`; the
engine (`dims`, `cases`, `_cases`, `_assemble`) does that work once for
every library, and `tests/test_library.py` stops a library module from
importing it.

No field has a default. A decision added to a record fails `mypy --strict`
until every library's profile chooses a value, so nothing is taken from
NumPy unseen.

These records hold the decisions NumPy's profile can state today, each of
which another library, or another NumPy version, makes differently.
Each library's own element types and tables, the fast paths and `held`
come with their own steps. See `docs/internals/other-libraries-design.md`,
Part 2.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from ..outcome import Refusal


class Decision(Enum):
    """A yes or no a library makes, or that it makes on what the rule is not told."""

    ACCEPT = "accept"
    REFUSE = "refuse"
    DEPENDS = "depends"
    """On what the rule is not told, such as the library's version or the element type.

    The engine answers `Unknown`. Each field that takes this value says
    which answer the engine gives as the likely one.
    """


class IntRole(Enum):
    """What an integer beside index arrays in one key is."""

    ADVANCED = "advanced"
    """An advanced index like the arrays, placed by NumPy's rule for where the advanced axes go."""
    APPLIED_FIRST = "applied-first"
    """Applied before the arrays, which are then placed by that rule among the axes left.

    An index array of no axes is an integer here, as torch's 0-d index tensors are.
    """


class MaskAxis(Enum):
    """Which axes a boolean mask in a key fits."""

    EMPTY_FITS_ANY = "empty-fits-any"
    """A mask of size 0 fits an axis of any size; any other must match."""
    MUST_MATCH = "must-match"


class AxesTaken(Enum):
    """How many axes a reduction takes."""

    ANY = "any"
    ONE = "one"
    """One int or None; a tuple is refused."""
    ONE_BY_DTYPE = "one-by-dtype"
    """One, but which exception a tuple that is not valid raises depends on the element type."""


class Empty(Enum):
    """What a reduction does when it holds no element."""

    FINE = "fine"
    REFUSE = "refuse"
    """The axes reduced must hold an element: a `ValueError`."""
    REFUSE_INDEX = "refuse-index"
    """The axes reduced must hold an element: an `IndexError`."""
    RESULT_ZERO_DIVISION = "result-zero-division"
    """The result must hold an element: a `ZeroDivisionError`."""


class EmptyTuple(Enum):
    """What `axis=()` reduces."""

    NONE = "none"
    ALL = "all"


class ZeroDAxis(Enum):
    """How an array with no axes takes an axis argument.

    Read by the reductions, `cumulative`, `squeeze`, `swapaxes` and
    `moveaxis`, where torch and JAX were measured to differ from NumPy for
    this reason. `repeat` and `diff` on such an array differ too, each in
    its own way: `Functions.repeat_scalar_axis` and
    `Functions.diff_needs_an_axis`.
    """

    PER_FUNCTION = "per-function"
    """As each function decides, as NumPy does.

    `Reduction.scalar_axis` for the reductions; `cumsum` takes 0 or -1 as
    one element, `squeeze` takes one of them alone, and `swapaxes` and
    `moveaxis` refuse them.
    """
    RANK_ONE = "rank-one"
    """As if it had one axis, so 0 and -1 are taken, alone or in a tuple, and the result has no axes."""
    REFUSE = "refuse"
    """Every axis refused."""


class SqueezeOther(Enum):
    """What `squeeze` does with an axis named whose size is not 1."""

    REFUSE = "refuse"
    IGNORE = "ignore"


class CheckOrder(Enum):
    """What a rule checks first when a call is wrong in its shapes and in its axis."""

    SHAPES_FIRST = "shapes-first"
    AXIS_FIRST = "axis-first"


class RepeatedAxisOrder(Enum):
    """Which refusal a call gets when an axis is named twice and one of its axes is out of range."""

    REPEATED_FIRST = "repeated-first"
    """Refused for the axis named twice."""
    RANGE_FIRST = "range-first"
    """The pairs of axes walked in order, so refused for the axis out of range, or for sizes before it that differ."""
    DEPENDS = "depends"
    """On the library's version: `Unknown`, with no likely answer."""


class EmptyOperand(Enum):
    """What a join does with an operand of shape `(0,)`."""

    JOINED = "joined"
    """Joined like any other operand, so its rank must match theirs."""
    DROPPED = "dropped"
    """Left out, whatever its rank against the others, before the axis is checked; none left gives `(0,)`."""


class Promotion(Enum):
    """How several element types are promoted to one, from the promotion of two."""

    KIND_ORDERED = "kind-ordered"
    """Pair by pair over the types sorted by kind, as NumPy and JAX do.

    Complex first, then float, the integers and bool. This is the smallest type every operand casts to safely: `int8`,
    `uint8` and `float16` give `float16`.
    """
    LEFT_FOLD = "left-fold"
    """Pair by pair in the order given, as torch does.

    Over NumPy's promotion of two, `int8`, `uint8` and `float16` then give
    `float32`; torch's own, where an integer with a float gives the
    float's type, gives `float16` there.
    """


class ScalarRepeat(Enum):
    """How `repeat` takes an axis for an array with no axes."""

    ONE_AXIS = "one-axis"
    """As an array of one axis of one element, so 0 and -1 are taken and the result has one axis."""
    REFUSED = "refused"
    """Every axis refused."""
    IGNORED = "ignored"
    """Any integer taken, as if no axis were given."""


class PadNegative(Enum):
    """What `pad` does with a negative width."""

    REFUSED = "refused"
    """Refused wherever it is written, even for an array with no axes."""
    ON_AXES = "on-axes"
    """Refused where it falls on an axis, so an array with no axes takes it."""
    CROPS = "crops"
    """In mode `"constant"`, cuts the axis, and is refused where the cuts leave less than nothing.

    In the other modes it is refused where it falls on an axis.
    """


@dataclass(frozen=True)
class Versions:
    """The versions of the library its profile was measured on, as (major, minor)."""

    oldest: tuple[int, int]
    newest: tuple[int, int]


@dataclass(frozen=True)
class Indexing:
    """The decisions of `index`."""

    int_needs: Callable[[int], int]
    """The least axis size an integer index at a position needs: 0 for a library that does not check.

    At most NumPy's, `position + 1` or `-position`: the fast path takes an
    integer NumPy takes without asking, and hands the rest to the rules.
    """
    negative_step: Refusal | None
    """The refusal of a slice with a negative step, or None where it is allowed."""
    int_beside_arrays: IntRole
    mask_axis: MaskAxis
    several_ellipses: Refusal | None
    """The refusal of a key with more than one `...`, or None where it is taken."""
    empty_axis_positions: Decision
    """Index arrays on an axis of size 0 when the result may hold no element. `DEPENDS`: likely refused."""


@dataclass(frozen=True)
class Reduction:
    """The decisions of one reduction, by its name."""

    axes: AxesTaken
    empty: Empty
    scalar_axis: Decision
    """`axis=0` or `-1` on an array with no axes, read where `Axes.zero_d` is `PER_FUNCTION`.

    `DEPENDS`: likely taken.
    """
    empty_tuple: EmptyTuple
    """Not read where `axes` refuses a tuple."""
    keepdims_scalar_one: bool
    """Whether `keepdims=True` on an array with no axes gives `(1,)` rather than `()`."""
    several_axes_empty_kept: Decision
    """Several axes, or none, reduced while an axis kept may be empty. `DEPENDS`: likely taken.

    Not read where `axes` refuses a tuple. Where `empty` refuses a result
    with no element, `ACCEPT` leaves that refusal, `REFUSE` puts this one
    first and `DEPENDS` is `Unknown` between the two.
    """


@dataclass(frozen=True)
class Axes:
    """The axis decisions a library makes in every function."""

    zero_d: ZeroDAxis
    squeeze_other: SqueezeOther
    check_order: CheckOrder


@dataclass(frozen=True)
class Joins:
    """The decisions of `concatenate` and the stacks built on it.

    `diff` joins its `prepend` and `append` as NumPy does whatever the
    library, since torch's `diff` refuses a `(0,)` there.
    """

    empty_1d_operand: EmptyOperand


@dataclass(frozen=True)
class Products:
    """The decisions of the products: `tensordot` and its relatives."""

    contracted_one_broadcasts: bool
    """Whether a size of 1 summed by `tensordot` broadcasts against the other operand's, rather than being refused."""
    repeated_axis_out_of_range: RepeatedAxisOrder
    """`tensordot` with an axis named twice and one out of range.

    `RANGE_FIRST` walks the pairs of axes as it would with no axis named
    twice, each in range and then its sizes, as torch does, and so meets
    the axis out of range, or sizes before it that differ.
    """
    vecdot_broadcasts_first: bool
    """Whether `vecdot` broadcasts the operands whole and sums the axis of the result, as torch's does.

    Two operands of one axis each are then summed as `vdot` sums them, with
    their sizes equal whatever the axis. Otherwise it sums the axis of each
    operand, whose sizes must be equal, and broadcasts the other axes, as
    NumPy's does.
    """
    dot_vectors_only: bool
    """Whether `dot` takes only operands of one axis, as torch's does, rather than those of any rank."""
    outer_vectors_only: bool
    """Whether `outer` takes only operands of one axis, as torch's does, rather than flattening each."""
    negative_count_refused: bool
    """Whether `tensordot` refuses a negative count of axes, as torch's does, rather than summing over none."""


@dataclass(frozen=True)
class Functions:
    """The decisions of single functions: `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `clip` and `expand_dims`."""

    clip_needs_a_bound: bool
    """Whether `clip` refuses two bounds of None, as torch's `clamp` does, rather than returning the array."""
    expand_dims_one_axis: bool
    """Whether `expand_dims` takes one integer axis only, as torch's `unsqueeze` does, refusing any sequence."""
    repeat_scalar_axis: ScalarRepeat
    repeat_negative_refused: bool
    """Whether `repeat` refuses a negative count even where no element reads it, on an empty axis."""
    tile_negative_refused: bool
    """Whether `tile` refuses a negative repetition even of an array that holds no element."""
    diff_needs_an_axis: bool
    """Whether `diff` refuses an array with no axes whatever `n` is, rather than returning it at 0.

    Such a library checks the array first, so a negative `n` is refused
    for the array too.
    """
    searchsorted_batched: bool
    """Whether `searchsorted` takes a sorted array of several axes, as torch's does.

    Its axes before the last must then be those of the values, which have
    as many axes; a sorted array of one axis takes values of any shape.
    """
    pad_constant_only: bool
    """Whether `pad` pads every axis only in mode `"constant"`, refusing the other modes.

    torch's `F.pad` pads every axis in its constant mode only; its other
    modes pad the last one to three axes of a batch of arrays.
    """
    pad_negative: PadNegative
    pad_single_widths: bool
    """Whether `pad` takes a sequence of one-element sequences, each one width for both sides of an axis.

    JAX takes only pairs there; NumPy broadcasts any shape of widths.
    """


@dataclass(frozen=True, eq=False)
class Library:
    """One library's answers to every decision the rules leave to a library.

    A profile is one object, compared and hashed by identity, so a cache
    can be keyed by it. Its reductions are read-only, whatever mapping it
    was given.
    """

    name: str
    versions: Versions
    promotion: Promotion
    """How `result_type` promotes several arrays' element types.

    The promotion of two is NumPy's until each library has its own table.
    """
    indexing: Indexing
    reductions: Mapping[str, Reduction]
    """By the reduction's NumPy name. A name missing here has no counterpart in the library."""
    axes: Axes
    joins: Joins
    products: Products
    functions: Functions
    raises: Mapping[tuple[str, str], str] | None
    """The exception the library raises for a refusal, by the rule and the refusal's kind, or None for NumPy's own.

    Inside the rules a refusal names NumPy's exception; the facade relabels
    it from this map (`shaperules._raises.relabel`). A rule is named as it
    is public, a reduction as `reduce_shape:` and its name. A pair the map
    lacks, never measured, is relabelled `Exception`. None keeps the names
    the rules give, which are NumPy's. The maps are generated:
    `_libraries.raises`.
    """

    def __post_init__(self) -> None:
        object.__setattr__(self, "reductions", MappingProxyType(dict(self.reductions)))
        if self.raises is not None:
            object.__setattr__(self, "raises", MappingProxyType(dict(self.raises)))

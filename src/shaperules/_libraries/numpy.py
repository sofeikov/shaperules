"""NumPy's profile: the decisions the rules make today, written as data.

`reduce_shape` reads its reductions, `index` its indexing, the axis
rules their axes, `concatenate` its joins, the products theirs, the
single functions theirs and `result_type` its promotion (#51). Each value is what
the code did before it was moved, and `tests/test_library.py` checks each
against the rules' own answers, while the golden capture holds those
answers to what they were. Its element types are generated from NumPy,
in `numpy_types` and `_tables` (#52).
"""
from __future__ import annotations

from types import MappingProxyType

from ..outcome import Refusal
from ..rules import Reduction as ReductionName
from ..rules import Rule
from . import generated
from .records import (
    Arguments,
    Axes,
    AxesSpelling,
    AxesTaken,
    CheckOrder,
    Decision,
    Empty,
    EmptyOperand,
    EmptyTuple,
    Functions,
    Indexing,
    IntRole,
    Joins,
    Library,
    MaskAxis,
    PadNegative,
    Products,
    Promotion,
    Reduction,
    RepeatedAxisOrder,
    ScalarRepeat,
    SeveralAxes,
    SqueezeOther,
    Versions,
    ZeroDAxis,
)


def _needs(position: int) -> int:
    """NumPy's bounds check: position `p` needs `p + 1` elements, and a negative one `-p`."""
    return position + 1 if position >= 0 else -position


INDEXING = Indexing(
    int_needs=_needs,
    negative_step=None,
    int_beside_arrays=IntRole.ADVANCED,
    mask_axis=MaskAxis.EMPTY_FITS_ANY,
    several_ellipses=Refusal("index-ellipsis", "an index can only have a single ellipsis ('...')", "IndexError"),
    # NumPy before 2.3 lets them pass when the result has no elements.
    empty_axis_positions=Decision.DEPENDS,
    written_positions=Decision.DEPENDS,
    list_key=None,
    scalar_bool_adjacency=True,
    empty_ellipsis_separates=True,
    # The masks first, then the integers, and the arrays broadcast last.
    masks_before_broadcast=True,
    empty_nested_list=None,
    list_as_tuple=False,
    numpy_bool=True,
    # Twice NumPy's most axes, 64; and 63 index arrays where the subspace holds one element.
    max_key=128,
    max_index_arrays=64,
    lone_key_taken=False,
    zero_step_unknown=None,
    negative_doubled=False,
    booleans=None,
    default_int_key=False,
    bool_items=None,
    sequence_items=None,
    every_axis=None,
    arrays_beside_integers=None,
    mask_alone=None,
    slice_bounds=None,
)

# Nine records: the eight kinds `axes.py` once named, with strict split by NumPy 2.1 to 2.4's quirk.
# A reduction of one axis refuses a tuple, so its `empty_tuple` and `several_axes_empty_kept` are
# not read.
_PLAIN = Reduction(
    axes=AxesTaken.ANY,
    empty=Empty.FINE,
    scalar_axis=Decision.ACCEPT,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.ACCEPT,
    repeated_axis=None,
)
_NEEDS_ELEMENTS = Reduction(
    axes=AxesTaken.ANY,
    empty=Empty.REFUSE,
    scalar_axis=Decision.ACCEPT,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.ACCEPT,
    repeated_axis=None,
)
_STRICT = Reduction(
    axes=AxesTaken.ANY,
    empty=Empty.FINE,
    scalar_axis=Decision.REFUSE,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.ACCEPT,
    repeated_axis=None,
)
# NumPy 2.1 to 2.4 run these through one helper that raises for several
# axes, or none, when an axis kept is empty; 2.5 does not.
_STRICT_BEFORE_2_5 = Reduction(
    axes=AxesTaken.ANY,
    empty=Empty.FINE,
    scalar_axis=Decision.REFUSE,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.DEPENDS,
    repeated_axis=None,
)
_AVERAGE = Reduction(
    axes=AxesTaken.ANY,
    empty=Empty.RESULT_ZERO_DIVISION,
    scalar_axis=Decision.REFUSE,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.ACCEPT,
    repeated_axis=None,
)
_ARG = Reduction(
    axes=AxesTaken.ONE,
    empty=Empty.REFUSE,
    scalar_axis=Decision.ACCEPT,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.ACCEPT,
    repeated_axis=None,
)
# `axis=0` on no axes: taken for a float array, refused for an integer one.
_BY_DTYPE = Reduction(
    axes=AxesTaken.ANY,
    empty=Empty.FINE,
    scalar_axis=Decision.DEPENDS,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.ACCEPT,
    repeated_axis=None,
)
_NANARG = Reduction(
    axes=AxesTaken.ONE_BY_DTYPE,
    empty=Empty.REFUSE,
    scalar_axis=Decision.ACCEPT,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.ACCEPT,
    repeated_axis=None,
)
_QUANTILE = Reduction(
    axes=AxesTaken.ANY,
    empty=Empty.REFUSE_INDEX,
    scalar_axis=Decision.REFUSE,
    empty_tuple=EmptyTuple.NONE,
    keepdims_scalar_one=False,
    keepdims_needs_an_axis=False,
    keepdims_taken=True,
    several_axes_empty_kept=Decision.DEPENDS,
    repeated_axis=None,
)

REDUCTIONS = MappingProxyType({
    ReductionName.SUM: _PLAIN, ReductionName.PROD: _PLAIN, ReductionName.NANSUM: _PLAIN, ReductionName.NANPROD: _PLAIN,
    ReductionName.ANY: _PLAIN, ReductionName.ALL: _PLAIN, ReductionName.COUNT_NONZERO: _PLAIN,
    ReductionName.NANMEAN: _BY_DTYPE, ReductionName.NANSTD: _BY_DTYPE, ReductionName.NANVAR: _BY_DTYPE,
    ReductionName.MAX: _NEEDS_ELEMENTS, ReductionName.MIN: _NEEDS_ELEMENTS,
    ReductionName.AMAX: _NEEDS_ELEMENTS, ReductionName.AMIN: _NEEDS_ELEMENTS,
    ReductionName.NANMAX: _NEEDS_ELEMENTS, ReductionName.NANMIN: _NEEDS_ELEMENTS, ReductionName.PTP: _NEEDS_ELEMENTS,
    ReductionName.MEAN: _STRICT, ReductionName.STD: _STRICT, ReductionName.VAR: _STRICT,
    ReductionName.NANMEDIAN: _STRICT, ReductionName.NANQUANTILE: _STRICT, ReductionName.NANPERCENTILE: _STRICT,
    ReductionName.MEDIAN: _STRICT_BEFORE_2_5,
    ReductionName.AVERAGE: _AVERAGE,
    ReductionName.ARGMAX: _ARG, ReductionName.ARGMIN: _ARG,
    ReductionName.NANARGMAX: _NANARG, ReductionName.NANARGMIN: _NANARG,
    ReductionName.QUANTILE: _QUANTILE, ReductionName.PERCENTILE: _QUANTILE,
})

# The reductions written in C: several axes as a tuple only, and `ValueError` for an axis past a C int.
# `mean`, `std` and `var` take a tuple only too, but convert the axis in Python, as the rest do.
_IN_C = (
    ReductionName.SUM, ReductionName.PROD, ReductionName.NANSUM, ReductionName.NANPROD, ReductionName.ANY,
    ReductionName.ALL, ReductionName.COUNT_NONZERO, ReductionName.NANMEAN, ReductionName.NANSTD, ReductionName.NANVAR,
    ReductionName.MAX, ReductionName.MIN, ReductionName.AMAX, ReductionName.AMIN, ReductionName.NANMAX,
    ReductionName.NANMIN, ReductionName.PTP,
)
_TUPLE_ONLY = (*_IN_C, ReductionName.MEAN, ReductionName.STD, ReductionName.VAR)
_ONE_AXIS_IN_C = (ReductionName.ARGMAX, ReductionName.ARGMIN, ReductionName.NANARGMAX, ReductionName.NANARGMIN)

ARGUMENTS = Arguments(
    several_axes=MappingProxyType({
        "reduce": SeveralAxes.TUPLE,
        "squeeze": SeveralAxes.TUPLE,
        "expand_dims": SeveralAxes.LIST,
        **{f"reduce_shape:{name}": SeveralAxes.TUPLE for name in _TUPLE_ONLY},
    }),
    c_integers=MappingProxyType({
        name: "ValueError"
        for name in (
            "reduce", "arg_reduce", "cumulative", "squeeze", "concatenate", "repeat", "vecdot", "argpartition",
            *(f"reduce_shape:{name}" for name in (*_IN_C, *_ONE_AXIS_IN_C)),
        )
    }),
    int_as_axes=True,
    negative_size=True,
    pad_width_signed=True,
    # `average` passes `keepdims` on to `mean`, which passes it to the C reduction.
    keepdims_integer=frozenset({"reduce", *(f"reduce_shape:{name}" for name in (*_TUPLE_ONLY, "average"))}),
    keepdims_whole_unread=frozenset({"reduce_shape:count_nonzero"}),
    keepdims_after_range=frozenset(
        f"reduce_shape:{name}" for name in ("mean", "std", "var", "average", "nanstd", "nanvar")
    ),
    keepdims_after_repeated=frozenset(f"reduce_shape:{name}" for name in ("std", "var", "average", "nanstd", "nanvar")),
    empty_in_c=frozenset(f"reduce_shape:{name}" for name in ("nanmedian", "nanquantile", "nanpercentile")),
    ravel_axis=frozenset({
        "arg_reduce", "reduce_shape:argmax", "reduce_shape:argmin", "cumulative", "repeat", "concatenate",
        "argpartition",
    }),
    ravel_axis_by_dtype=frozenset({"reduce_shape:nanargmax", "reduce_shape:nanargmin"}),
    numpy_casts=True,
    declared_types=False,
    int32_arguments=MappingProxyType({}),
)

_TYPES = generated.load("numpy")

NUMPY = Library(
    name="numpy",
    versions=Versions(oldest=(2, 1), newest=(2, 5)),
    promotion=Promotion.KIND_ORDERED,
    types=_TYPES,
    indexing=INDEXING,
    reductions=REDUCTIONS,
    axes=Axes(zero_d=ZeroDAxis.PER_FUNCTION, squeeze_other=SqueezeOther.REFUSE, check_order=CheckOrder.SHAPES_FIRST,
        reduce_repeated_axis=RepeatedAxisOrder.RANGE_FIRST, moveaxis_alike=False, moveaxis_one_axis=False,
        transpose_repeated_axis=RepeatedAxisOrder.REPEATED_FIRST,
        squeeze_repeated_axis=RepeatedAxisOrder.REPEATED_FIRST,
        squeeze_needs_an_axis=None,
        cumulative_scalar_axis=Decision.ACCEPT,
    ),
    joins=Joins(empty_1d_operand=EmptyOperand.JOINED, scalars_first=False, flat_axis=True, stack_none_is_zero=False),
    # NumPy always refuses a repeated axis paired with an out-of-range one (ValueError on 2.5, IndexError or
    # ValueError on 2.1); Refused does not promise which fault wins.
    products=Products(
        contracted_one_broadcasts=False,
        repeated_axis_out_of_range=RepeatedAxisOrder.REPEATED_FIRST,
        vecdot_broadcasts_first=False,
        dot_vectors_only=False,
        outer_vectors_only=False,
        negative_count_refused=False,
        axes_spelling=AxesSpelling.ANY_INTEGERS,
        vecdot_pads=False,
    ),
    functions=Functions(
        clip_needs_a_bound=False,
        expand_dims_one_axis=False,
        repeat_scalar_axis=ScalarRepeat.ONE_AXIS,
        repeat_one_count=False,
        repeat_python_count=False,
        repeat_negative_refused=Decision.DEPENDS,
        tile_negative_refused=False,
        diff_needs_an_axis=False,
        diff_axis_first=False,
        searchsorted_batched=False,
        pad_last_axes=None,
        pad_modes=None,
        pad_negative=PadNegative.REFUSED,
        pad_single_widths=True,
        diff_ends_strict=False,
        broadcast_to_keeps_size=False,
        broadcast_needs_shapes=False,
        like_shape=True,
        int_as_shape=frozenset({Rule.TILE, Rule.RESHAPE, Rule.BROADCAST_TO, Rule.BROADCAST}),
        reshape_takes_list=True,
        reshape_negative_unknown=None,
    ),
    arguments=ARGUMENTS,
    # The rules name NumPy's exceptions.
    lone_int_by_value=True,
    numbers_alone_promoted=True,
    bool_as_array=True,
    bool_refused_with_numbers=frozenset(),
    ints_converted_first=True,
    power_operator_before_2_3=True,
    positive_bool_before_2_6=True,
    products_refuse_no_axes_first=False,
    no_axes_beside_number_tabulated=True,
    can_cast_as_numpy="NumPy 2",
    python_int_words="int64, or uint64 or an object from 2**63",
    ints_in_object_arrays=True,
    # NumPy refuses the methods of every ufunc not of two inputs and one output.
    methods_refused=frozenset(_TYPES.unary) | {name for name, (nout, _) in _TYPES.binary.items() if nout != 1},
    # These go through NumPy's old iterator, which takes 32 axes: `RuntimeError` past them, under every version.
    operand_axes={Rule.DOT: 32, Rule.INNER: 32, Rule.BROADCAST: 32, Rule.BROADCAST_ARRAYS: 32},
    raises=None,
)

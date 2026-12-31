"""Deciding sets for NumPy shape rules: single-axis and multi-axis polynomial ops.

Beside each rule is the assumption its deciding set rests on: what the NumPy
call compares (`Compares`), together with an optional `output_degree` bound for
multi-axis ops whose output axes multiply operand sizes. Each assumption is
tested on its own, at large sizes, using single-axis affine-floor fitting
(`obeys`) or exact polynomial-basis fitting (`obeys_poly`). Then each rule's
`Known` and `Refused` answers are held against NumPy at every assignment of
their deciding set, which decides them.
"""
from __future__ import annotations

import itertools
import math
import os
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Refused
from shaperules.forms import PolyForm

from .deciding import (
    Axis,
    Compares,
    Decided,
    NotDecided,
    axis_sizes,
    check_decided,
    deciding_set,
    degree,
    hold,
    hold_cases,
    piece,
    pieces_at,
    view,
)
from .oracle import HIDDEN, NAMES, assignments, at, call, check, seen, shapes

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_DECIDED_EXAMPLES", "150")), deadline=None)
EXTENDED_RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_DECIDED_EXAMPLES", "40")), deadline=None)
MAX_ALLOC_ELEMENTS = 2_000_000
"""Upper bound on concrete element count per deciding-set evaluation for allocating NumPy ops."""


class AxisBasis(StrEnum):
    """Polynomial feature basis used by `obeys_poly` to verify multi-axis `Compares` assumptions.

    Attributes:
        LINEAR: Constants and single operand axis sizes (`1`, `s_i`).
        OUTER: Constants, single axis sizes, and element counts of operand 0 and operand 1.
        FLAT_PROD: Constants, single axis sizes, and element count of operand 0.
        CONCAT_FLAT: Constants, single axis sizes, and element count of each operand.
        TILE: Constants, single axis sizes, and pairwise products between operand 0 and operand 1.
        REPEAT: Constants, single axis sizes, operand-0 element count, pairwise products, and
            operand-0 element count times each operand-1 axis.
    """

    LINEAR = "linear"
    OUTER = "outer"
    FLAT_PROD = "flat_prod"
    CONCAT_FLAT = "concat_flat"
    TILE = "tile"
    REPEAT = "repeat"


class PadMode(StrEnum):
    """Supported `numpy.pad` mode strings tested by deciding sets.

    Attributes:
        CONSTANT: Constant-value padding (never reads array elements).
        EMPTY: Uninitialized padding (never reads array elements).
        EDGE: Edge-value padding (refuses extending empty axes).
        REFLECT: Reflection padding (refuses extending empty axes).
        WRAP: Wrap-around padding (refuses extending empty axes).
        MAXIMUM: Maximum-value padding (refuses extending empty axes).
    """

    CONSTANT = "constant"
    EMPTY = "empty"
    EDGE = "edge"
    REFLECT = "reflect"
    WRAP = "wrap"
    MAXIMUM = "maximum"


class StackKind(StrEnum):
    """Stacking helper functions built on `concatenate`.

    Attributes:
        HSTACK: Horizontal stack (`numpy.hstack`).
        VSTACK: Vertical stack (`numpy.vstack`).
        DSTACK: Depth stack (`numpy.dstack`).
        COLUMN_STACK: Column stack (`numpy.column_stack`).
    """

    HSTACK = "hstack"
    VSTACK = "vstack"
    DSTACK = "dstack"
    COLUMN_STACK = "column_stack"


class PartitionOp(StrEnum):
    """Partitioning operations covered by deciding sets.

    Attributes:
        PARTITION: Value partitioning (`numpy.partition`).
        ARGPARTITION: Index partitioning (`numpy.argpartition`).
    """

    PARTITION = "partition"
    ARGPARTITION = "argpartition"


class CumulativeOp(StrEnum):
    """Cumulative operations covered by deciding sets.

    Attributes:
        CUMSUM: Cumulative sum (`numpy.cumsum`).
        CUMPROD: Cumulative product (`numpy.cumprod`).
    """

    CUMSUM = "cumsum"
    CUMPROD = "cumprod"


class ArgReduceOp(StrEnum):
    """Arg-reduction operations covered by deciding sets.

    Attributes:
        ARGMAX: Index of maximum (`numpy.argmax`).
        ARGMIN: Index of minimum (`numpy.argmin`).
    """

    ARGMAX = "argmax"
    ARGMIN = "argmin"


class OpName(StrEnum):
    """Canonical rule names for `Question.rule` across the extended op catalog.

    Attributes:
        CONCATENATE: `shaperules.concatenate`.
        PAD: `shaperules.pad`.
        OUTER: `shaperules.outer`.
        TILE: `shaperules.tile`.
        REPEAT: `shaperules.repeat`.
        MATMUL: `shaperules.matmul`.
        DOT: `shaperules.dot`.
        INNER: `shaperules.inner`.
        TENSORDOT: `shaperules.tensordot`.
        VECDOT: `shaperules.vecdot`.
        STACK: `shaperules.stack`.
        TRANSPOSE: `shaperules.transpose`.
        SWAPAXES: `shaperules.swapaxes`.
        MOVEAXIS: `shaperules.moveaxis`.
        EXPAND_DIMS: `shaperules.expand_dims`.
        SQUEEZE: `shaperules.squeeze`.
        DIFF: `shaperules.diff`.
        SEARCHSORTED: `shaperules.searchsorted`.
        BROADCAST_TO: `shaperules.broadcast_to`.
        CUMULATIVE: `shaperules.cumulative`.
        ARG_REDUCE: `shaperules.arg_reduce`.
        LIKE: `shaperules.like`.
        CLIP: `shaperules.clip`.
        WHERE: `shaperules.where`.
    """

    CONCATENATE = "concatenate"
    PAD = "pad"
    OUTER = "outer"
    TILE = "tile"
    REPEAT = "repeat"
    MATMUL = "matmul"
    DOT = "dot"
    INNER = "inner"
    TENSORDOT = "tensordot"
    VECDOT = "vecdot"
    STACK = "stack"
    TRANSPOSE = "transpose"
    SWAPAXES = "swapaxes"
    MOVEAXIS = "moveaxis"
    EXPAND_DIMS = "expand_dims"
    SQUEEZE = "squeeze"
    DIFF = "diff"
    SEARCHSORTED = "searchsorted"
    BROADCAST_TO = "broadcast_to"
    CUMULATIVE = "cumulative"
    ARG_REDUCE = "arg_reduce"
    LIKE = "like"
    CLIP = "clip"
    WHERE = "where"


class DecideEvent(StrEnum):
    """Hypothesis event labels recorded by `decide_alloc`.

    Attributes:
        ELEMENT_BUDGET: Question skipped because concrete array allocation exceeded `MAX_ALLOC_ELEMENTS`.
        CASES_HELD: Unknown question whose case split was checked on every piece.
    """

    ELEMENT_BUDGET = "not decided: element budget"
    CASES_HELD = "cases held at every piece"


# Helpers for symbolic count arguments (`pad`, `tile`, `repeat`) and views.


def _bool_view(shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """Create a zero-stride boolean view of `shape` costing zero element memory.

    Args:
        shape: Desired concrete array shape.

    Returns:
        Broadcasted `bool` array view of `shape`.
    """
    return np.broadcast_to(np.zeros((), dtype=np.bool_), shape)


def _counts_seen(counts: object) -> object:
    """Convert raw count specifications into `shaperules` dims while keeping ints intact.

    Args:
        counts: Integer, formula string, or nested tuple/list of them.

    Returns:
        Equivalent structure with formula strings mapped via `seen`.
    """
    if isinstance(counts, str):
        return seen([counts])[0]
    if isinstance(counts, (list, tuple)):
        return type(counts)(_counts_seen(c) for c in counts)
    return counts


def _formulas_in(counts: object) -> tuple[str, ...]:
    """Extract every formula string from a nested count specification in traversal order.

    Args:
        counts: Integer, formula string, or nested tuple/list of them.

    Returns:
        Tuple of formula strings in left-to-right order.
    """
    if isinstance(counts, str):
        return (counts,)
    if isinstance(counts, (list, tuple)):
        return tuple(f for c in counts for f in _formulas_in(c))
    return ()


def _counts_at(counts: object, sizes: tuple[int, ...]) -> object:
    """Substitute concrete integer values for each formula string in `counts`.

    Args:
        counts: Integer, formula string, or nested tuple/list of them.
        sizes: Concrete values matching `_formulas_in(counts)` in order.

    Returns:
        Concrete integer or nested structure ready to pass to NumPy.
    """
    values = iter(sizes)

    def replaced(value: object) -> object:
        """Recursively substitute formula strings with values from `values`."""
        if isinstance(value, str):
            return next(values)
        if isinstance(value, (list, tuple)):
            return type(value)(replaced(c) for c in value)
        return value

    return replaced(counts)


def _symbolic_axes_in(counts: object, operand_idx: int = 1) -> object:
    """Replace each formula string in `counts` with its `(operand_idx, k)` `Axis` tuple.

    Args:
        counts: Integer, formula string, or nested tuple/list of them.
        operand_idx: Operand index holding the extracted count formulas.

    Returns:
        Structure with formula strings replaced by `(operand_idx, k)` axis identifiers.
    """
    counter = itertools.count()

    def replace(value: object) -> object:
        """Recursively map each formula string to its `(operand_idx, k)` axis."""
        if isinstance(value, str):
            return (operand_idx, next(counter))
        if isinstance(value, (list, tuple)):
            return type(value)(replace(c) for c in value)
        return value

    return replace(counts)


def _add_below(below: dict[Axis, set[int]], axis: Axis, *thresholds: int) -> None:
    """Record threshold constants for `axis` in a mutable threshold map.

    Args:
        below: Mutable mapping from `Axis` to threshold sets.
        axis: Operand axis identifier.
        *thresholds: Integer constants `c` for `s < c` comparisons.
    """
    below.setdefault(axis, set()).update(thresholds)


def _freeze_below(below: Mapping[Axis, set[int]]) -> dict[Axis, tuple[int, ...]]:
    """Convert a mutable threshold map into sorted immutable tuples.

    Args:
        below: Mapping from `Axis` to threshold sets.

    Returns:
        Dictionary mapping each `Axis` to a sorted tuple of thresholds.
    """
    return {axis: tuple(sorted(vals)) for axis, vals in below.items() if vals}


def _operand_prod_degree(sizes: Mapping[Axis, PolyForm], operand: int, rank: int, name: str) -> int:
    """Compute the polynomial degree in `name` of the product of all sizes of `operand`.

    Args:
        sizes: Operand axis size forms.
        operand: Operand index.
        rank: Number of axes of `operand`.
        name: Variable name.

    Returns:
        Sum of `degree(sizes[(operand, j)], name)` for `0 <= j < rank`.
    """
    return sum(degree(sizes[(operand, j)], name) for j in range(rank))


# What each NumPy call compares. These lines are the assumption.


def broadcast_compares(ranks: Sequence[int]) -> Compares:
    """`np.broadcast_shapes` asks of each size whether it is 1, and whether the sizes that meet on an axis are equal."""
    below = {(i, j): (1, 2) for i, rank in enumerate(ranks) for j in range(rank)}
    equal: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for back in range(1, max(ranks, default=0) + 1):
        meet = [(i, rank - back) for i, rank in enumerate(ranks) if rank >= back]
        equal.extend(itertools.combinations(meet, 2))
    return Compares(below, {}, tuple(equal))


def reduce_compares(rank: int, needs_elements: bool) -> Compares:
    """`np.sum` compares no size. `np.max` asks of each size whether it is 0."""
    return Compares({(0, j): (1,) for j in range(rank)} if needs_elements else {})


def index_compares(rank: int, key: object) -> Compares:
    """`a[key]` compares the size of each axis with the integer or the bounds of the slice that takes it.

    An integer `i` asks `s > i` (or `s >= -i` when negative). A slice asks
    whether each bound is inside the axis and whether the axis is longer
    than the two bounds together, `|start| + |stop|`. Its length on a piece
    is a formula that divides by the step. A key that holds more indices
    than the array has axes, or two `...`, is refused whatever the sizes.
    """
    items = key if isinstance(key, tuple) else (key,)
    taking = [item for item in items if item is not None and item is not Ellipsis]
    ellipses = sum(item is Ellipsis for item in items)
    if ellipses > 1 or len(taking) > rank:
        return Compares()
    cut = next((k for k, item in enumerate(items) if item is Ellipsis), len(items))
    front = [item for item in items[:cut] if item is not None]
    back = [item for item in items[cut + 1:] if item is not None]
    placed = [*enumerate(front), *((rank - len(back) + k, item) for k, item in enumerate(back))]
    below: dict[tuple[int, int], tuple[int, ...]] = {}
    divisor: dict[tuple[int, int], int] = {}
    for axis, item in placed:
        if isinstance(item, slice):
            bounds = [b for b in (item.start, item.stop) if b is not None]
            reach = sum(abs(b) for b in bounds) + 1
            below[(0, axis)] = tuple(sorted({*(b + 1 if b >= 0 else -b for b in bounds), reach}))
            divisor[(0, axis)] = abs(item.step or 1)
        else:
            below[(0, axis)] = (item + 1 if item >= 0 else -item,)  # type: ignore[operator]
    return Compares(below, divisor)


def _virtual_concat_compares(virtual_shapes: Sequence[Sequence[Axis | int]], fixed: int) -> Compares:
    """Build `Compares` for concatenating virtual shapes (holding operand `Axis`es or constant `1`s).

    Args:
        virtual_shapes: Virtual shapes after `atleast_*d` promotion, one per operand.
        fixed: Non-negative concatenation axis index.

    Returns:
        `Compares` encoding non-concatenation axis equalities and constant-1 checks.
    """
    if not virtual_shapes:
        return Compares()
    rank = len(virtual_shapes[0])
    if any(len(s) != rank for s in virtual_shapes):
        return Compares()
    below: dict[Axis, set[int]] = {}
    equal: list[tuple[Axis, Axis]] = []
    for j in range(rank):
        if j == fixed:
            continue
        col = [s[j] for s in virtual_shapes]
        has_const_one = any(isinstance(entry, int) for entry in col)
        axes = [entry for entry in col if isinstance(entry, tuple)]
        if has_const_one:
            for ax in axes:
                _add_below(below, ax, 1, 2)
        elif len(axes) >= 2:
            head = axes[0]
            for other in axes[1:]:
                equal.append((head, other))
    return Compares(_freeze_below(below), {}, tuple(equal))


def concatenate_compares(ranks: Sequence[int], axis: int | None = 0) -> Compares:
    """Build `Compares` for `numpy.concatenate`.

    Args:
        ranks: Ranks of the operands to concatenate.
        axis: Concatenation axis, or None to flatten each operand before summing.

    Returns:
        `Compares` with non-concat axis equalities or `axis=None` product degree bound.
    """
    if not ranks:
        return Compares()
    if axis is None:
        frozen_ranks = tuple(ranks)
        return Compares(
            output_degree=lambda sizes, name: max(
                (_operand_prod_degree(sizes, i, r, name) for i, r in enumerate(frozen_ranks)),
                default=0,
            )
        )
    rank0 = ranks[0]
    if rank0 == 0 or not (-rank0 <= axis < rank0):
        return Compares()
    if any(r != rank0 for r in ranks):
        return Compares()
    fixed = axis % rank0
    virtual = [[(i, j) for j in range(r)] for i, r in enumerate(ranks)]
    return _virtual_concat_compares(virtual, fixed)


def hstack_compares(ranks: Sequence[int]) -> Compares:
    """Build `Compares` for `numpy.hstack`.

    Args:
        ranks: Operand ranks.

    Returns:
        `Compares` matching `hstack`'s `atleast_1d` promotion and concatenation.
    """
    if not ranks:
        return Compares()
    virtual: list[list[Axis | int]] = [
        [1] if r == 0 else [(i, j) for j in range(r)] for i, r in enumerate(ranks)
    ]
    fixed = 0 if len(virtual[0]) == 1 else 1
    return _virtual_concat_compares(virtual, fixed)


def vstack_compares(ranks: Sequence[int]) -> Compares:
    """Build `Compares` for `numpy.vstack`.

    Args:
        ranks: Operand ranks.

    Returns:
        `Compares` matching `vstack`'s `atleast_2d` promotion and axis-0 concatenation.
    """
    virtual: list[list[Axis | int]] = []
    for i, r in enumerate(ranks):
        if r == 0:
            virtual.append([1, 1])
        elif r == 1:
            virtual.append([1, (i, 0)])
        else:
            virtual.append([(i, j) for j in range(r)])
    return _virtual_concat_compares(virtual, 0)


def dstack_compares(ranks: Sequence[int]) -> Compares:
    """Build `Compares` for `numpy.dstack`.

    Args:
        ranks: Operand ranks.

    Returns:
        `Compares` matching `dstack`'s `atleast_3d` promotion and axis-2 concatenation.
    """
    virtual: list[list[Axis | int]] = []
    for i, r in enumerate(ranks):
        if r == 0:
            virtual.append([1, 1, 1])
        elif r == 1:
            virtual.append([1, (i, 0), 1])
        elif r == 2:
            virtual.append([(i, 0), (i, 1), 1])
        else:
            virtual.append([(i, j) for j in range(r)])
    return _virtual_concat_compares(virtual, 2)


def column_stack_compares(ranks: Sequence[int]) -> Compares:
    """Build `Compares` for `numpy.column_stack`.

    Args:
        ranks: Operand ranks.

    Returns:
        `Compares` matching `column_stack`'s 1D-to-column promotion and axis-1 concatenation.
    """
    virtual: list[list[Axis | int]] = []
    for i, r in enumerate(ranks):
        if r == 0:
            virtual.append([1, 1])
        elif r == 1:
            virtual.append([(i, 0), 1])
        else:
            virtual.append([(i, j) for j in range(r)])
    return _virtual_concat_compares(virtual, 1)


def _pad_pairs_spec(pad_width: object, rank: int) -> list[tuple[int | Axis, int | Axis]] | None:
    """Resolve `pad_width` (with formula strings replaced by `(1, k)` axes) to per-axis pairs.

    Args:
        pad_width: Raw `pad_width` specification containing ints and/or formula strings.
        rank: Rank of the padded operand.

    Returns:
        List of `(before, after)` pairs of length `rank`, or None if structurally invalid or
        holding a negative constant width.
    """
    spec = _symbolic_axes_in(pad_width, operand_idx=1)
    if isinstance(pad_width, (int, str)):
        rows: list[list[int | Axis]] = [[spec]]  # type: ignore[list-item]
        shape: tuple[int, ...] = ()
    elif isinstance(pad_width, (list, tuple)) and isinstance(spec, (list, tuple)):
        raw_items = list(pad_width)
        items = list(spec)
        if not raw_items:
            return None
        if all(isinstance(x, (int, str)) for x in raw_items):
            rows = [items]  # type: ignore[list-item]
            shape = (len(items),)
        else:
            if any(isinstance(x, (int, str)) for x in raw_items):
                return None
            rows = [list(row) for row in items]  # type: ignore[arg-type]
            if not rows or len({len(row) for row in rows}) != 1:
                return None
            if any(isinstance(elem, (list, tuple)) for r_raw in raw_items for elem in r_raw):  # type: ignore[union-attr]
                return None
            shape = (len(rows), len(rows[0]))
    else:
        return None
    flat = [x for row in rows for x in row]
    if any(isinstance(x, int) and x < 0 for x in flat):
        return None
    if len(flat) == 1:
        return [(flat[0], flat[0])] * rank
    if len(flat) == 2 and shape != (2, 1):
        return [(flat[0], flat[1])] * rank
    if len(shape) == 1:
        shape = (1, shape[0])
    count, width = shape
    if count not in (1, rank) or width not in (1, 2):
        return None
    out: list[tuple[int | Axis, int | Axis]] = []
    for axis in range(rank):
        row = rows[0 if count == 1 else axis]
        out.append((row[0], row[-1]))
    return out


def pad_compares(rank: int, pad_width: object, mode: str = PadMode.CONSTANT) -> Compares:
    """Build `Compares` for `numpy.pad` with constant or symbolic widths.

    Args:
        rank: Rank of the array being padded.
        pad_width: Padding widths (ints, formula strings, or nested sequences).
        mode: Padding mode string.

    Returns:
        `Compares` marking empty-axis and zero-width checks for reading modes.
    """
    if mode not in {m.value for m in PadMode}:
        return Compares()
    pairs = _pad_pairs_spec(pad_width, rank)
    if pairs is None:
        return Compares()
    if mode in (PadMode.CONSTANT, PadMode.EMPTY):
        return Compares()
    below: dict[Axis, set[int]] = {}
    for axis, (before, after) in enumerate(pairs):
        if before == 0 and after == 0:
            continue
        _add_below(below, (0, axis), 1)
        if isinstance(before, tuple):
            _add_below(below, before, 1)
        if isinstance(after, tuple):
            _add_below(below, after, 1)
    return Compares(_freeze_below(below))


def outer_compares(rank_a: int, rank_b: int) -> Compares:
    """Build `Compares` for `numpy.outer`.

    Args:
        rank_a: Rank of the first operand.
        rank_b: Rank of the second operand.

    Returns:
        `Compares` with no size comparisons and `output_degree` bounding each flattened product.
    """
    return Compares(
        output_degree=lambda sizes, name: max(
            _operand_prod_degree(sizes, 0, rank_a, name),
            _operand_prod_degree(sizes, 1, rank_b, name),
        )
    )


def tile_compares(rank: int, reps: object) -> Compares:
    """Build `Compares` for `numpy.tile` with integer or symbolic repetitions.

    Args:
        rank: Rank of the input array.
        reps: Repetition integer, formula string, or sequence of them.

    Returns:
        `Compares` recording empty-axis checks for negative literal repetitions and the
        product `output_degree` when symbolic repetitions are present.
    """
    raw = (reps,) if isinstance(reps, (int, str)) else tuple(reps)  # type: ignore[arg-type]
    spec: tuple[int | Axis, ...] = (
        (_symbolic_axes_in(reps, operand_idx=1),)  # type: ignore[assignment]
        if isinstance(reps, (int, str))
        else tuple(_symbolic_axes_in(raw, operand_idx=1))  # type: ignore[arg-type]
    )
    out_rank = max(rank, len(spec))
    pad_a: list[Axis | None] = [None] * (out_rank - rank) + [(0, j) for j in range(rank)]
    pad_r: list[int | Axis] = [1] * (out_rank - len(spec)) + list(spec)
    # Any negative literal repetition on a leading padded 1 always raises ValueError.
    if any(ax is None and isinstance(rep, int) and rep < 0 for ax, rep in zip(pad_a, pad_r, strict=True)):
        return Compares()
    below: dict[Axis, set[int]] = {}
    mul_pairs: list[tuple[Axis | None, Axis | None]] = []
    for ax, rep in zip(pad_a, pad_r, strict=True):
        if isinstance(rep, int) and rep < 0:
            assert ax is not None
            _add_below(below, ax, 1)
        mul_pairs.append((ax, rep if isinstance(rep, tuple) else None))
    frozen_pairs = tuple(mul_pairs)

    def _tile_out_deg(sizes: Mapping[Axis, PolyForm], name: str) -> int:
        """Compute the maximum degree in `name` of `s_j * rep_j` across output axes."""
        best = 0
        for ax_a, ax_r in frozen_pairs:
            d_a = degree(sizes[ax_a], name) if ax_a is not None else 0
            d_r = degree(sizes[ax_r], name) if ax_r is not None else 0
            best = max(best, d_a + d_r)
        return best

    has_symbolic = any(ax_r is not None for _, ax_r in frozen_pairs)
    return Compares(_freeze_below(below), output_degree=_tile_out_deg if has_symbolic else None)


def repeat_compares(rank: int, repeats: object, axis: int | None = None) -> Compares:
    """Build `Compares` for `numpy.repeat` with integer or symbolic repeat counts.

    Args:
        rank: Rank of the input array.
        repeats: Repeat count integer, formula string, or sequence of them.
        axis: Axis repeated along, or None to flatten first.

    Returns:
        `Compares` encoding repeat-length, negative-count, and product `output_degree` bounds.
    """
    is_scalar_spec = isinstance(repeats, (int, str))
    spec: tuple[int | Axis, ...] = (
        (_symbolic_axes_in(repeats, operand_idx=1),)  # type: ignore[assignment]
        if is_scalar_spec
        else tuple(_symbolic_axes_in(list(repeats), operand_idx=1))  # type: ignore[arg-type]
    )
    if axis is not None:
        eff_rank = max(rank, 1)
        if not (-eff_rank <= axis < eff_rank):
            return Compares()
        fixed: int | None = axis % eff_rank
    else:
        fixed = None

    below: dict[Axis, set[int]] = {}
    if len(spec) == 1:
        count = spec[0]
        if isinstance(count, int) and count < 0:
            if fixed is None:
                for j in range(rank):
                    _add_below(below, (0, j), 1)
            elif rank > 0:
                _add_below(below, (0, fixed), 1)
        count_axis = count if isinstance(count, tuple) else None

        def _repeat_single_deg(sizes: Mapping[Axis, PolyForm], name: str) -> int:
            """Compute the maximum output axis degree in `name` for single-count `repeat`."""
            d_count = degree(sizes[count_axis], name) if count_axis is not None else 0
            if fixed is None:
                return _operand_prod_degree(sizes, 0, rank, name) + d_count
            if rank == 0:
                return d_count
            best = max((degree(sizes[(0, j)], name) for j in range(rank)), default=0)
            return max(best, degree(sizes[(0, fixed)], name) + d_count)

        needs_deg = fixed is None or count_axis is not None
        return Compares(_freeze_below(below), output_degree=_repeat_single_deg if needs_deg else None)

    # Sequence of L != 1 counts: target length must equal L.
    length = len(spec)
    if fixed is None:
        if rank > 0:
            thresholds = (1,) if length == 0 else tuple(range(1, length + 2))
            for j in range(rank):
                _add_below(below, (0, j), *thresholds)
    elif rank > 0:
        thresholds = (1,) if length == 0 else (length, length + 1)
        _add_below(below, (0, fixed), *thresholds)
    return Compares(_freeze_below(below))


def matmul_compares(rank_a: int, rank_b: int) -> Compares:
    """Build `Compares` for `numpy.matmul`.

    Args:
        rank_a: Rank of the left operand.
        rank_b: Rank of the right operand.

    Returns:
        `Compares` encoding the core contraction equality and leading batch broadcast comparisons.
    """
    if rank_a == 0 or rank_b == 0:
        return Compares()
    below: dict[Axis, set[int]] = {}
    equal: list[tuple[Axis, Axis]] = [((0, rank_a - 1), (1, rank_b - 2 if rank_b >= 2 else 0))]
    lead_a = max(rank_a - 2, 0)
    lead_b = max(rank_b - 2, 0)
    for back in range(1, max(lead_a, lead_b) + 1):
        meeting: list[Axis] = []
        if lead_a >= back:
            ax = (0, lead_a - back)
            _add_below(below, ax, 1, 2)
            meeting.append(ax)
        if lead_b >= back:
            ax = (1, lead_b - back)
            _add_below(below, ax, 1, 2)
            meeting.append(ax)
        if len(meeting) == 2:
            equal.append((meeting[0], meeting[1]))
    return Compares(_freeze_below(below), {}, tuple(equal))


def dot_compares(rank_a: int, rank_b: int) -> Compares:
    """Build `Compares` for `numpy.dot`.

    Args:
        rank_a: Rank of the left operand.
        rank_b: Rank of the right operand.

    Returns:
        `Compares` encoding the contracted axis equality when both operands have axes.
    """
    if rank_a == 0 or rank_b == 0:
        return Compares()
    return Compares(equal=(((0, rank_a - 1), (1, rank_b - 2 if rank_b >= 2 else 0)),))


def inner_compares(rank_a: int, rank_b: int) -> Compares:
    """Build `Compares` for `numpy.inner`.

    Args:
        rank_a: Rank of the left operand.
        rank_b: Rank of the right operand.

    Returns:
        `Compares` encoding equality of the last axes when both operands have axes.
    """
    if rank_a == 0 or rank_b == 0:
        return Compares()
    return Compares(equal=(((0, rank_a - 1), (1, rank_b - 1)),))


def tensordot_compares(rank_a: int, rank_b: int, axes: object = 2) -> Compares:
    """Build `Compares` for `numpy.tensordot`.

    Args:
        rank_a: Rank of the left operand.
        rank_b: Rank of the right operand.
        axes: Integer contraction count or pair of axis sequences/ints.

    Returns:
        `Compares` encoding the contracted axis equalities checked before any out-of-range axis.
    """
    if isinstance(axes, int):
        if axes <= 0:
            return Compares()
        axes_a: tuple[int, ...] = tuple(range(rank_a - axes, rank_a))
        axes_b: tuple[int, ...] = tuple(range(axes))
    else:
        raw_a, raw_b = axes  # type: ignore[misc]
        axes_a = (raw_a,) if isinstance(raw_a, int) else tuple(raw_a)
        axes_b = (raw_b,) if isinstance(raw_b, int) else tuple(raw_b)
    if len(axes_a) != len(axes_b):
        return Compares()
    if len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b):
        return Compares()
    equal: list[tuple[Axis, Axis]] = []
    for x, y in zip(axes_a, axes_b, strict=True):
        if not (-rank_a <= x < rank_a) or not (-rank_b <= y < rank_b):
            break
        equal.append(((0, x % rank_a), (1, y % rank_b)))
    return Compares(equal=tuple(equal))


def vecdot_compares(rank_a: int, rank_b: int, axis: int = -1) -> Compares:
    """Build `Compares` for `numpy.vecdot`.

    Args:
        rank_a: Rank of the left operand.
        rank_b: Rank of the right operand.
        axis: Axis contracted along.

    Returns:
        `Compares` encoding the contracted axis equality and batch broadcast comparisons.
    """
    if rank_a == 0 or rank_b == 0:
        return Compares()
    if not (-rank_a <= axis < rank_a) or not (-rank_b <= axis < rank_b):
        return Compares()
    i = axis % rank_a
    j = axis % rank_b
    below: dict[Axis, set[int]] = {}
    equal: list[tuple[Axis, Axis]] = [((0, i), (1, j))]
    rest_a = [k for k in range(rank_a) if k != i]
    rest_b = [k for k in range(rank_b) if k != j]
    for back in range(1, max(len(rest_a), len(rest_b)) + 1):
        meeting: list[Axis] = []
        if len(rest_a) >= back:
            ax = (0, rest_a[-back])
            _add_below(below, ax, 1, 2)
            meeting.append(ax)
        if len(rest_b) >= back:
            ax = (1, rest_b[-back])
            _add_below(below, ax, 1, 2)
            meeting.append(ax)
        if len(meeting) == 2:
            equal.append((meeting[0], meeting[1]))
    return Compares(_freeze_below(below), {}, tuple(equal))


def stack_compares(ranks: Sequence[int], axis: int = 0) -> Compares:
    """Build `Compares` for `numpy.stack`.

    Args:
        ranks: Operand ranks.
        axis: Axis where the new stacked dimension is inserted.

    Returns:
        `Compares` encoding all-axes equalities across operands (checked before `axis`).
    """
    del axis  # NumPy compares operand shapes before checking whether axis is in range.
    if not ranks or len(set(ranks)) > 1:
        return Compares()
    rank = ranks[0]
    equal = tuple(((0, j), (i, j)) for j in range(rank) for i in range(1, len(ranks)))
    return Compares(equal=equal)


def transpose_compares() -> Compares:
    """Build `Compares` for `numpy.transpose` (compares no operand sizes).

    Returns:
        Empty `Compares`.
    """
    return Compares()


def swapaxes_compares() -> Compares:
    """Build `Compares` for `numpy.swapaxes` (compares no operand sizes).

    Returns:
        Empty `Compares`.
    """
    return Compares()


def moveaxis_compares() -> Compares:
    """Build `Compares` for `numpy.moveaxis` (compares no operand sizes).

    Returns:
        Empty `Compares`.
    """
    return Compares()


def expand_dims_compares() -> Compares:
    """Build `Compares` for `numpy.expand_dims` (compares no operand sizes).

    Returns:
        Empty `Compares`.
    """
    return Compares()


def squeeze_compares(rank: int, axis: int | Sequence[int] | None = None) -> Compares:
    """Build `Compares` for `numpy.squeeze`.

    Args:
        rank: Rank of the operand.
        axis: Axes to squeeze, or None for all size-1 axes.

    Returns:
        `Compares` marking size-1 checks (`below = (1, 2)`) on every axis inspected.
    """
    if axis is None:
        return Compares({(0, j): (1, 2) for j in range(rank)})
    if rank == 0:
        return Compares()
    wanted = (axis,) if isinstance(axis, int) else tuple(axis)
    seen_axes: list[int] = []
    for one in wanted:
        if not (-rank <= one < rank):
            return Compares()
        fixed = one % rank
        if fixed in seen_axes:
            return Compares()
        seen_axes.append(fixed)
    return Compares({(0, j): (1, 2) for j in seen_axes})


def diff_compares(
    rank: int,
    n: int = 1,
    axis: int = -1,
    prepend_rank: int | None = None,
    append_rank: int | None = None,
) -> Compares:
    """Build `Compares` for `numpy.diff` with optional `prepend` and `append` arrays.

    Args:
        rank: Rank of the primary operand.
        n: Difference order.
        axis: Axis along which differences are taken.
        prepend_rank: Rank of `prepend`, or None when omitted.
        append_rank: Rank of `append`, or None when omitted.

    Returns:
        `Compares` encoding non-diff axis equalities and clamping thresholds against `n`.
    """
    if n <= 0 or rank == 0 or not (-rank <= axis < rank):
        return Compares()
    fixed = axis % rank
    ends = [(r, idx) for idx, r in enumerate((r for r in (prepend_rank, append_rank) if r is not None), start=1)]
    if any(r not in (0, rank) for r, _ in ends):
        return Compares()
    equal: list[tuple[Axis, Axis]] = []
    contrib_axes: list[Axis] = [(0, fixed)]
    const_extra = 0
    for r, op_idx in ends:
        if r == 0:
            const_extra += 1
        else:
            contrib_axes.append((op_idx, fixed))
            for j in range(rank):
                if j != fixed:
                    equal.append(((0, j), (op_idx, j)))
    need = n - const_extra
    below: dict[Axis, set[int]] = {}
    if need > 0:
        if len(contrib_axes) == 1:
            _add_below(below, contrib_axes[0], need)
        else:
            thresholds = tuple(range(1, need + 1))
            for ax in contrib_axes:
                _add_below(below, ax, *thresholds)
    return Compares(_freeze_below(below), {}, tuple(equal))


def partition_compares(rank: int, kth: int | Sequence[int], axis: int | None = -1) -> Compares:
    """Build `Compares` for `numpy.partition`.

    Args:
        rank: Rank of the operand.
        kth: Partition index or sequence of indices.
        axis: Axis partitioned along, or None to flatten first.

    Returns:
        `Compares` encoding empty-array and `kth`-bounds checks, plus `axis=None` product degree.
    """
    items = (kth,) if isinstance(kth, int) else tuple(kth)
    if not items:
        return Compares()
    most = max(k + 1 if k >= 0 else -k for k in items)
    if axis is None:
        below: dict[Axis, set[int]] = {}
        thresholds = (1,) if most <= 1 else tuple(range(1, most + 1))
        for j in range(rank):
            _add_below(below, (0, j), *thresholds)
        return Compares(
            _freeze_below(below),
            output_degree=lambda sizes, name: _operand_prod_degree(sizes, 0, rank, name),
        )
    if rank == 0 or not (-rank <= axis < rank):
        return Compares()
    fixed = axis % rank
    below = {}
    for j in range(rank):
        if j == fixed:
            _add_below(below, (0, j), 1, most)
        else:
            _add_below(below, (0, j), 1)
    return Compares(_freeze_below(below))


def argpartition_compares(rank: int, kth: int | Sequence[int], axis: int | None = -1) -> Compares:
    """Build `Compares` for `numpy.argpartition`.

    Args:
        rank: Rank of the operand.
        kth: Partition index or sequence of indices.
        axis: Axis partitioned along, or None to flatten first.

    Returns:
        `Compares` matching `argpartition` (0-d treated as `(1,)`, else same as `partition`).
    """
    if rank == 0:
        return Compares()
    return partition_compares(rank, kth, axis)


def searchsorted_compares() -> Compares:
    """Build `Compares` for `numpy.searchsorted` (compares no operand sizes).

    Returns:
        Empty `Compares`.
    """
    return Compares()


def broadcast_to_compares(rank_a: int, rank_target: int) -> Compares:
    """Build `Compares` for `numpy.broadcast_to`.

    Args:
        rank_a: Rank of the source array.
        rank_target: Rank of the target shape (passed as operand 1).

    Returns:
        `Compares` encoding trailing source-is-1 and source-equals-target checks.
    """
    if rank_a > rank_target:
        return Compares()
    below: dict[Axis, set[int]] = {}
    equal: list[tuple[Axis, Axis]] = []
    for back in range(1, rank_a + 1):
        ax_s = (0, rank_a - back)
        ax_t = (1, rank_target - back)
        _add_below(below, ax_s, 1, 2)
        equal.append((ax_s, ax_t))
    return Compares(_freeze_below(below), {}, tuple(equal))


def cumulative_compares(rank: int, axis: int | None = None) -> Compares:
    """Build `Compares` for `numpy.cumsum` and `numpy.cumprod`.

    Args:
        rank: Rank of the operand.
        axis: Axis accumulated along, or None to flatten first.

    Returns:
        `Compares` with no size comparisons and `axis=None` product `output_degree`.
    """
    if axis is None:
        return Compares(output_degree=lambda sizes, name: _operand_prod_degree(sizes, 0, rank, name))
    return Compares()


def arg_reduce_compares(rank: int, axis: int | None = None) -> Compares:
    """Build `Compares` for `numpy.argmax` and `numpy.argmin`.

    Args:
        rank: Rank of the operand.
        axis: Axis searched along, or None for the flattened array.

    Returns:
        `Compares` marking empty-axis checks on the searched axis or axes.
    """
    if axis is None:
        return Compares({(0, j): (1,) for j in range(rank)})
    if rank == 0 or not (-rank <= axis < rank):
        return Compares()
    return Compares({(0, axis % rank): (1,)})


def like_compares() -> Compares:
    """Build `Compares` for `numpy.zeros_like` (compares no operand sizes).

    Returns:
        Empty `Compares`.
    """
    return Compares()


def clip_compares(ranks: Sequence[int]) -> Compares:
    """Build `Compares` for `numpy.clip` (broadcasts the present operands).

    Args:
        ranks: Ranks of the non-None operands among `(a, a_min, a_max)`.

    Returns:
        `Compares` equal to `broadcast_compares(ranks)`.
    """
    return broadcast_compares(ranks)


def where_compares(ranks: Sequence[int]) -> Compares:
    """Build `Compares` for `numpy.where(condition, x, y)` (broadcasts all three operands).

    Args:
        ranks: Ranks of `(condition, x, y)`.

    Returns:
        `Compares` equal to `broadcast_compares(ranks)`.
    """
    return broadcast_compares(ranks)


# The assumption, tested on its own at large sizes.


def obeys(compares: Compares, samples: list[tuple[tuple[int, ...], ...]], numpy_call: Callable[..., Any]) -> None:
    """Assert that on each piece NumPy raises one class throughout or returns one formula per axis.

    A formula is `(a*s + b) // q` of one operand size `s`, with `a` in -1, 0
    and 1, and `q` that size's divisor; `a = 0` is a constant.
    """
    groups: dict[object, list[tuple[dict[tuple[int, int], int], object]]] = defaultdict(list)
    for shapes_ in samples:
        sizes = axis_sizes(list(shapes_))
        groups[piece(sizes, compares)].append((sizes, call(lambda s=shapes_: numpy_call(list(s)))))
    for where, members in groups.items():
        outcomes = [real for _, real in members]
        if isinstance(outcomes[0], BaseException):
            kinds = {type(real) for real in outcomes}
            assert len(kinds) == 1, f"piece {where}: {kinds}"
            continue
        assert all(isinstance(real, tuple) and len(real) == len(outcomes[0]) for real in outcomes), (  # type: ignore[arg-type]
            f"piece {where}: {outcomes[:5]}"
        )
        for k in range(len(outcomes[0])):  # type: ignore[arg-type]
            first, real = members[0]
            out = real[k]  # type: ignore[index]
            formulas: set[tuple[object, int, int]] = {(None, 0, out)}
            for axis, s in first.items():
                q = compares.divisor.get(axis, 1)
                for a in (-1, 0, 1):
                    formulas.update((axis, a, q * out - a * s + r) for r in range(q))
            for sizes, real in members:
                formulas = {f for f in formulas if _value(f, sizes, compares) == real[k]}  # type: ignore[index]
            assert formulas, f"piece {where}, axis {k}: no one formula fits {members[:6]}"


def _value(formula: tuple[object, int, int], sizes: dict[tuple[int, int], int], compares: Compares) -> int:
    axis, a, b = formula
    if axis is None:
        return b
    return (a * sizes[axis] + b) // compares.divisor.get(axis, 1)  # type: ignore[index]


def _poly_features(
    sizes: Mapping[Axis, int],
    sorted_axes: Sequence[Axis],
    ranks: Sequence[int],
    basis: AxisBasis,
) -> tuple[int, ...]:
    """Evaluate the `PolyAxisExpr` monomial basis for one sample's concrete axis sizes.

    Args:
        sizes: Concrete size mapping `(operand, axis) -> int`.
        sorted_axes: Deterministic ordering of all keys in `sizes`.
        ranks: Operand ranks.
        basis: Basis family for the operation under test.

    Returns:
        Tuple of integer feature values starting with constant `1`.
    """
    feats: list[int] = [1, *(sizes[ax] for ax in sorted_axes)]
    if basis is AxisBasis.LINEAR:
        return tuple(feats)
    op_prods = [math.prod(sizes[(i, j)] for j in range(r)) for i, r in enumerate(ranks)]
    if basis is AxisBasis.FLAT_PROD:
        feats.append(op_prods[0])
        return tuple(feats)
    if basis is AxisBasis.OUTER:
        feats.extend(op_prods[:2])
        return tuple(feats)
    if basis is AxisBasis.CONCAT_FLAT:
        feats.extend(op_prods)
        return tuple(feats)
    op0_axes = [(0, j) for j in range(ranks[0])]
    op1_axes = [(1, j) for j in range(ranks[1])] if len(ranks) > 1 else []
    if basis is AxisBasis.TILE:
        feats.extend(sizes[a] * sizes[b] for a in op0_axes for b in op1_axes)
        return tuple(feats)
    if basis is AxisBasis.REPEAT:
        feats.append(op_prods[0])
        feats.extend(sizes[a] * sizes[b] for a in op0_axes for b in op1_axes)
        feats.extend(op_prods[0] * sizes[b] for b in op1_axes)
        return tuple(feats)
    raise ValueError(f"unsupported basis: {basis}")


def _fits_integer_linear_combination(rows: Sequence[tuple[tuple[int, ...], int]]) -> bool:
    """Check whether one integer weight vector `w` satisfies `dot(w, feat) == y` for every row.

    Uses exact online Gaussian elimination over `fractions.Fraction`, then back-substitutes
    and verifies every weight is an integer matching all rows exactly.

    Args:
        rows: Sequence of `(feature_tuple, target_int)` observations on one piece.

    Returns:
        True iff an exact integer weight vector fits every row.
    """
    if not rows:
        return True
    width = len(rows[0][0])
    pivots: dict[int, tuple[list[Fraction], Fraction]] = {}
    for feat, target in rows:
        vec = [Fraction(v) for v in feat]
        rhs = Fraction(target)
        for col in sorted(pivots):
            factor = vec[col]
            if factor == 0:
                continue
            pvec, prhs = pivots[col]
            for j in range(col, width):
                vec[j] -= factor * pvec[j]
            rhs -= factor * prhs
        lead = next((j for j in range(width) if vec[j] != 0), None)
        if lead is None:
            if rhs != 0:
                return False
            continue
        inv = Fraction(1, 1) / vec[lead]
        pivots[lead] = ([v * inv for v in vec], rhs * inv)
    weights = [Fraction(0)] * width
    for col in sorted(pivots, reverse=True):
        pvec, prhs = pivots[col]
        val = prhs - sum(pvec[j] * weights[j] for j in range(col + 1, width))
        weights[col] = val
    if any(w.denominator != 1 for w in weights):
        return False
    int_weights = [int(w) for w in weights]
    return all(sum(w * f for w, f in zip(int_weights, feat, strict=True)) == target for feat, target in rows)


def _declared_output_degree(compares: Compares, sym_sizes: Mapping[Axis, PolyForm], name: str) -> int:
    """Return the output degree bound declared by `compares` for `name`."""
    if compares.output_degree is not None:
        return compares.output_degree(sym_sizes, name)
    return max((degree(f, name) for f in sym_sizes.values()), default=0)


def _fits_univariate_poly(points: Sequence[tuple[int, int]], max_deg: int) -> bool:
    """Check whether `(x, y)` points fit a univariate polynomial over `Q` of degree `<= max_deg`.

    Args:
        points: Sequence of `(x, y)` integer pairs.
        max_deg: Maximum allowed polynomial degree.

    Returns:
        True iff exact rational coefficients `c_0, ..., c_{max_deg}` satisfy
        `sum(c_j * x^j) == y` for every `(x, y)` in `points`.
    """
    if len(points) <= max_deg + 1:
        return True
    width = max_deg + 1
    pivots: dict[int, tuple[list[Fraction], Fraction]] = {}
    for x, y in points:
        vec = [Fraction(x**j) for j in range(width)]
        rhs = Fraction(y)
        for col in sorted(pivots):
            factor = vec[col]
            if factor == 0:
                continue
            pvec, prhs = pivots[col]
            for j in range(col, width):
                vec[j] -= factor * pvec[j]
            rhs -= factor * prhs
        lead = next((j for j in range(width) if vec[j] != 0), None)
        if lead is None:
            if rhs != 0:
                return False
            continue
        inv = Fraction(1, 1) / vec[lead]
        pivots[lead] = ([v * inv for v in vec], rhs * inv)
    return True


def _degree_subsets(sorted_axes: Sequence[Axis], ranks: Sequence[int]) -> list[tuple[Axis, ...]]:
    """Choose non-empty axis subsets to tie to one variable `x` when checking `output_degree`."""
    if len(sorted_axes) <= 4:
        return [
            combo
            for k in range(1, len(sorted_axes) + 1)
            for combo in itertools.combinations(sorted_axes, k)
        ]
    seen: set[tuple[Axis, ...]] = set()
    out: list[tuple[Axis, ...]] = []
    candidates: list[tuple[Axis, ...]] = [
        *((ax,) for ax in sorted_axes),
        *itertools.combinations(sorted_axes, 2),
        *(tuple((i, j) for j in range(r)) for i, r in enumerate(ranks) if r > 0),
        tuple(sorted_axes),
    ]
    for sub in candidates:
        if sub and sub not in seen:
            seen.add(sub)
            out.append(sub)
    return out


def _check_output_degree_on_piece(
    compares: Compares,
    where: object,
    members: Sequence[tuple[dict[Axis, int], tuple[int, ...]]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    sorted_axes: Sequence[Axis],
    ranks: Sequence[int],
) -> None:
    """Verify along `x = T + r + M * t` that every output axis has degree `<= output_degree`.

    For each non-empty axis subset `S` tied to one symbolic name `x`, groups members in piece
    `where` where all axes in `S` share `x >= T` and all axes outside `S` are fixed, extends one
    representative line along `x = x0 + M * t` up to `deg_bound + 2` in-piece points (within an
    element budget), and asserts every output axis fits a univariate polynomial of degree
    `<= deg_bound`. Also checks a degree-2 assignment (`x*x` on one representative axis per operand
    in `S`) so an `output_degree` callback that only counts axes and ignores their degree fails.
    """
    if not sorted_axes:
        return
    out_rank = len(members[0][1])
    x_form = sr.forms.atom("x")
    x2_form = sr.forms.mul(x_form, x_form)
    for subset in _degree_subsets(sorted_axes, ranks):
        subset_set = set(subset)
        sym_sizes = {
            ax: x_form if ax in subset_set else sr.forms.const(1)
            for ax in sorted_axes
        }
        deg_bound = _declared_output_degree(compares, sym_sizes, "x")
        t_min = max((c for ax in subset for c in compares.below.get(ax, ())), default=0)
        step = math.lcm(*(compares.divisor.get(ax, 1) for ax in subset))
        lines: dict[tuple[tuple[int, ...], int], dict[int, tuple[int, ...]]] = defaultdict(dict)
        for sizes, real in members:
            vals = {sizes[ax] for ax in subset}
            if len(vals) != 1:
                continue
            x = next(iter(vals))
            if x < t_min:
                continue
            fixed = tuple(sizes[ax] for ax in sorted_axes if ax not in subset_set)
            residue = (x - t_min) % step
            lines[(fixed, residue)][x] = real
        ordered_lines = sorted(
            lines.items(),
            key=lambda item: (
                any(v == 0 for v in item[0][0]),
                math.prod(max(1, v) for v in item[0][0]),
                min(item[1]),
            ),
        )
        fixed_axes = [ax for ax in sorted_axes if ax not in subset_set]
        extended = False
        for (fixed, residue), pts_map in ordered_lines:
            # Extend one representative line along x = x0 + M * t so we have at least deg_bound + 2
            # in-piece points (enough to reject any polynomial of degree > deg_bound).
            if not extended and len(pts_map) < deg_bound + 2:
                extended = True
                x0 = min(pts_map)
                base_fixed = dict(zip(fixed_axes, fixed, strict=True))
                t = 0
                while len(pts_map) < deg_bound + 2 and t < deg_bound + 10:
                    x_val = x0 + step * t
                    t += 1
                    if x_val in pts_map:
                        continue
                    cand_sizes = {ax: (x_val if ax in subset_set else base_fixed[ax]) for ax in sorted_axes}
                    if piece(cand_sizes, compares) != where:
                        continue
                    cand_shapes = [tuple(cand_sizes[(i, j)] for j in range(r)) for i, r in enumerate(ranks)]
                    if math.prod(max(1, math.prod(s)) for s in cand_shapes) > 100_000:
                        break
                    res = call(lambda s=cand_shapes: numpy_call(s))  # type: ignore[misc]
                    assert isinstance(res, tuple) and len(res) == out_rank, (
                        f"piece {where}, line x={x_val} (subset {subset}, r={residue}): unexpected {res!r}"
                    )
                    pts_map[x_val] = res
            if len(pts_map) <= deg_bound + 1:
                continue
            ordered = sorted(pts_map.items())
            for k in range(out_rank):
                xy = [(x_val, int(real[k])) for x_val, real in ordered]
                assert _fits_univariate_poly(xy, deg_bound), (
                    f"piece {where}, axis {k}, subset {subset}: outputs {xy} exceed declared output_degree {deg_bound}"
                )
        if not ordered_lines:
            continue
        (rep_fixed, rep_residue), rep_pts = ordered_lines[0]
        rep_base_fixed = dict(zip(fixed_axes, rep_fixed, strict=True))
        rep_x0 = min(rep_pts)
        seen_ops: set[int] = set()
        sq_candidates: list[Axis] = []
        for ax in subset:
            if ax[0] not in seen_ops:
                seen_ops.add(ax[0])
                sq_candidates.append(ax)
        for sq_ax in sq_candidates:
            sq_sym_sizes = {
                ax: x2_form if ax == sq_ax else (x_form if ax in subset_set else sr.forms.const(1))
                for ax in sorted_axes
            }
            sq_deg_bound = _declared_output_degree(compares, sq_sym_sizes, "x")
            sq_pts: dict[int, tuple[int, ...]] = {}
            t = 0
            while len(sq_pts) < sq_deg_bound + 2 and t < sq_deg_bound + 10:
                x_val = rep_x0 + step * t
                t += 1
                cand_sizes = {
                    ax: (
                        x_val * x_val
                        if ax == sq_ax
                        else (x_val if ax in subset_set else rep_base_fixed[ax])
                    )
                    for ax in sorted_axes
                }
                if piece(cand_sizes, compares) != where:
                    continue
                cand_shapes = [tuple(cand_sizes[(i, j)] for j in range(r)) for i, r in enumerate(ranks)]
                if math.prod(max(1, math.prod(s)) for s in cand_shapes) > 100_000:
                    break
                res = call(lambda s=cand_shapes: numpy_call(s))  # type: ignore[misc]
                assert isinstance(res, tuple) and len(res) == out_rank, (
                    f"piece {where}, quadratic line x={x_val} (subset {subset}, sq_ax={sq_ax}, "
                    f"r={rep_residue}): unexpected {res!r}"
                )
                sq_pts[x_val] = res
            if len(sq_pts) <= sq_deg_bound + 1:
                continue
            ordered_sq = sorted(sq_pts.items())
            for k in range(out_rank):
                xy = [(x_val, int(real[k])) for x_val, real in ordered_sq]
                assert _fits_univariate_poly(xy, sq_deg_bound), (
                    f"piece {where}, axis {k}, subset {subset}, sq_ax={sq_ax}: "
                    f"outputs {xy} exceed declared output_degree {sq_deg_bound}"
                )


def obeys_poly(
    compares: Compares,
    samples: list[tuple[tuple[int, ...], ...]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    basis: AxisBasis,
    ranks: Sequence[int],
) -> None:
    """Assert that on each piece NumPy raises one exception class or returns one `PolyAxisExpr` per axis.

    Also verifies `compares.output_degree` directly: for each piece and axis subset tied to a
    symbolic name `x`, outputs along `x = T + r + M * t` must fit a univariate polynomial of
    degree `<= output_degree`.

    Args:
        compares: Comparison specification defining the pieces and `output_degree` bound.
        samples: Concrete tuples of operand shapes covering the pieces.
        numpy_call: Callable invoking NumPy on a list of concrete operand shapes.
        basis: Monomial basis matching the operation's `PolyAxisExpr` output structure.
        ranks: Operand ranks for each sample.
    """
    groups: dict[object, list[tuple[dict[Axis, int], object]]] = defaultdict(list)
    for shapes_ in samples:
        sizes = axis_sizes(list(shapes_))
        groups[piece(sizes, compares)].append((sizes, call(lambda s=shapes_: numpy_call(list(s)))))  # type: ignore[misc]
    sorted_axes = sorted((i, j) for i, r in enumerate(ranks) for j in range(r))
    for where, members in groups.items():
        outcomes = [real for _, real in members]
        if isinstance(outcomes[0], BaseException):
            kinds = {type(real) for real in outcomes}
            assert len(kinds) == 1, f"piece {where}: {kinds}"
            continue
        assert all(isinstance(real, tuple) and len(real) == len(outcomes[0]) for real in outcomes), (  # type: ignore[arg-type]
            f"piece {where}: {outcomes[:5]}"
        )
        shape_members = [(sizes, real) for sizes, real in members if isinstance(real, tuple)]
        feats = [_poly_features(sizes, sorted_axes, ranks, basis) for sizes, _ in shape_members]
        for k in range(len(outcomes[0])):  # type: ignore[arg-type]
            rows = [(feat, int(real[k])) for feat, (_, real) in zip(feats, shape_members, strict=True)]
            assert _fits_integer_linear_combination(rows), (
                f"piece {where}, axis {k}: no single PolyAxisExpr ({basis}) fits {shape_members[:6]}"
            )
        _check_output_degree_on_piece(compares, where, shape_members, numpy_call, sorted_axes, ranks)


LARGE_SIZES = (0, 1, 2, 3, 4, 5, 8, 9, 57, 58, 1000)
ALLOC_SIZES = (0, 1, 2, 3, 5, 7)
SMALL_ALLOC_SIZES = (0, 1, 2, 3, 5)


def _grid_samples(ranks: Sequence[int], values: Sequence[int]) -> list[tuple[tuple[int, ...], ...]]:
    """Build all tuples of concrete operand shapes drawing each axis from `values`.

    Args:
        ranks: Operand ranks.
        values: Candidate integer axis sizes.

    Returns:
        List of operand-shape tuples.
    """
    out: list[tuple[tuple[int, ...], ...]] = []
    for combo in itertools.product(values, repeat=sum(ranks)):
        it = iter(combo)
        out.append(tuple(tuple(next(it) for _ in range(r)) for r in ranks))
    return out


# Existing assumption tests (unchanged).


@pytest.mark.parametrize("ranks", [(1, 1), (2, 1), (1, 1, 1), (2, 2), (3, 1), (2, 1, 1), (0, 2), (1, 1, 1, 1)])
def test_what_broadcast_compares(ranks: tuple[int, ...]) -> None:
    samples = _grid_samples(ranks, LARGE_SIZES)
    obeys(broadcast_compares(ranks), samples, lambda real: np.broadcast_shapes(*real))


axis_arguments = st.one_of(st.none(), st.integers(-4, 4), st.lists(st.integers(-4, 4), max_size=3).map(tuple))


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 3), axis_arguments, st.booleans(), st.booleans())
def test_what_reduce_compares(rank: int, axis: object, keepdims: bool, needs_elements: bool) -> None:
    function = np.max if needs_elements else np.sum
    samples = [(values,) for values in itertools.product((0, 1, 2, 3, 7, 60), repeat=rank)]
    obeys(
        reduce_compares(rank, needs_elements),
        samples,
        lambda real: function(view(real[0]), axis=axis, keepdims=keepdims),  # type: ignore[operator]
    )


bounds = st.one_of(st.none(), st.integers(-6, 6))
steps = st.one_of(st.none(), st.integers(-3, 3).filter(lambda s: s != 0))
items = st.one_of(st.integers(-5, 5), st.builds(slice, bounds, bounds, steps), st.none(), st.just(Ellipsis))
keys = st.one_of(items, st.lists(items, max_size=5).map(tuple))

EVERY_ITEM = [
    *range(-5, 6),
    *(
        slice(start, stop, step)
        for start in (None, *range(-6, 7))
        for stop in (None, *range(-6, 7))
        for step in (None, -3, -2, -1, 1, 2, 3)
    ),
]


def test_what_one_index_compares() -> None:
    """Every integer and slice the tests draw, at every size of the axis to 80, and at 1000 and 1001."""
    sizes = [*range(81), 1000, 1001]
    for item in EVERY_ITEM:
        samples = [((s,),) for s in sizes]
        obeys(index_compares(1, item), samples, lambda real, item=item: view(real[0])[item])


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 3), keys)
def test_what_index_compares(rank: int, key: object) -> None:
    samples = [(values,) for values in itertools.product((0, 1, 2, 3, 5, 6, 7, 12, 13, 40), repeat=rank)]
    obeys(index_compares(rank, key), samples, lambda real: view(real[0])[key])  # type: ignore[index]


# Multi-axis assumption tests (`test_what_*_compares`).


@pytest.mark.parametrize(
    ("ranks", "axis"),
    [
        ((1, 1), 0),
        ((2, 2), 0),
        ((2, 2), 1),
        ((2, 2), -1),
        ((1, 1, 1), 0),
        ((2, 1), 0),
        ((0, 1), 0),
        ((2, 2), 3),
        ((2, 2), None),
        ((2, 1, 0), None),
    ],
)
def test_what_concatenate_compares(ranks: tuple[int, ...], axis: int | None) -> None:
    """Verify `concatenate_compares` across matching, mismatched, and `axis=None` ranks."""
    basis = AxisBasis.CONCAT_FLAT if axis is None else AxisBasis.LINEAR
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)
    obeys_poly(
        concatenate_compares(ranks, axis),
        samples,
        lambda real: np.concatenate([view(s) for s in real], axis=axis),
        basis,
        ranks,
    )


@pytest.mark.parametrize("kind", list(StackKind))
@pytest.mark.parametrize("ranks", [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (0, 2), (1, 1, 1)])
def test_what_stacks_compare(kind: StackKind, ranks: tuple[int, ...]) -> None:
    """Verify `hstack`, `vstack`, `dstack`, and `column_stack` `Compares` assumptions."""
    cmp_fn = {
        StackKind.HSTACK: hstack_compares,
        StackKind.VSTACK: vstack_compares,
        StackKind.DSTACK: dstack_compares,
        StackKind.COLUMN_STACK: column_stack_compares,
    }[kind]
    np_fn = getattr(np, kind.value)
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)
    obeys_poly(cmp_fn(ranks), samples, lambda real: np_fn([view(s) for s in real]), AxisBasis.LINEAR, ranks)


@pytest.mark.parametrize("mode", [PadMode.CONSTANT, PadMode.EMPTY, PadMode.EDGE, PadMode.REFLECT, PadMode.WRAP])
@pytest.mark.parametrize(
    ("rank", "pad_width"),
    [
        (0, 1),
        (1, 0),
        (1, 2),
        (1, (0, 2)),
        (1, -1),
        (2, ((0, 0), (1, 2))),
        (2, ((1, 0), (0, 0))),
        (1, "w0"),
        (2, ((0, "w0"), ("w1", 1))),
    ],
)
def test_what_pad_compares(rank: int, pad_width: object, mode: PadMode) -> None:
    """Verify `pad_compares` for both integer and symbolic pad widths across modes."""
    sym_count = len(_formulas_in(pad_width))
    ranks = (rank, sym_count) if sym_count else (rank,)
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)

    def _call(real: list[tuple[int, ...]]) -> Any:
        """Invoke `np.pad` with concrete shape and resolved widths."""
        pw = _counts_at(pad_width, real[1]) if sym_count else pad_width
        return np.pad(view(real[0]), pw, mode=mode.value)  # type: ignore[call-overload]

    obeys_poly(pad_compares(rank, pad_width, mode), samples, _call, AxisBasis.LINEAR, ranks)


@pytest.mark.parametrize("ranks", [(0, 0), (0, 2), (1, 1), (2, 1), (2, 2)])
def test_what_outer_compares(ranks: tuple[int, int]) -> None:
    """Verify `outer_compares` produces bilinear element-count products on every piece."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES)
    obeys_poly(
        outer_compares(*ranks),
        samples,
        lambda real: np.outer(view(real[0]), view(real[1])),
        AxisBasis.OUTER,
        ranks,
    )


@pytest.mark.parametrize(
    ("rank", "reps"),
    [
        (0, 2),
        (0, -1),
        (1, 0),
        (1, 3),
        (1, -1),
        (2, (2, 3)),
        (2, (2, -1)),
        (1, (2, 3)),
        (1, "r0"),
        (2, ("r0", 2)),
        (2, ("r0", "r1")),
    ],
)
def test_what_tile_compares(rank: int, reps: object) -> None:
    """Verify `tile_compares` for integer, negative, and symbolic repetitions."""
    sym_count = len(_formulas_in(reps))
    ranks = (rank, sym_count) if sym_count else (rank,)
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)

    def _call(real: list[tuple[int, ...]]) -> Any:
        """Invoke `np.tile` with concrete shape and resolved repetitions."""
        r = _counts_at(reps, real[1]) if sym_count else reps
        return np.tile(view(real[0]), r)  # type: ignore[arg-type]

    obeys_poly(tile_compares(rank, reps), samples, _call, AxisBasis.TILE, ranks)


@pytest.mark.parametrize(
    ("rank", "repeats", "axis"),
    [
        (0, 2, None),
        (0, 2, 0),
        (0, 2, 1),
        (1, 3, 0),
        (1, -1, 0),
        (1, [1, 2], 0),
        (1, [], 0),
        (2, 2, None),
        (2, -1, None),
        (2, [1, 2], None),
        (2, [], None),
        (2, [1, 2, 3], 1),
        (1, "r0", 0),
        (2, "r0", None),
        (2, ["r0", "r1"], 0),
        (2, ["r0", "r1"], None),
    ],
)
def test_what_repeat_compares(rank: int, repeats: object, axis: int | None) -> None:
    """Verify `repeat_compares` for single/sequence, integer/symbolic, and `axis=None`/axis calls."""
    sym_count = len(_formulas_in(repeats))
    ranks = (rank, sym_count) if sym_count else (rank,)
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)

    def _call(real: list[tuple[int, ...]]) -> Any:
        """Invoke `np.repeat` with concrete shape and resolved counts."""
        r = _counts_at(repeats, real[1]) if sym_count else repeats
        return np.repeat(view(real[0]), r, axis=axis)  # type: ignore[call-overload]

    obeys_poly(repeat_compares(rank, repeats, axis), samples, _call, AxisBasis.REPEAT, ranks)


# Remaining single-axis assumption tests (`test_what_*_compares`).


@pytest.mark.parametrize("ranks", [(0, 1), (1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (2, 3), (3, 3)])
def test_what_matmul_compares(ranks: tuple[int, int]) -> None:
    """Verify `matmul_compares` across 0D, vector, matrix, and batched ranks (including dual-batch `(3, 3)`)."""
    values = (0, 1, 2, 3) if sum(ranks) >= 6 else (SMALL_ALLOC_SIZES if sum(ranks) >= 5 else ALLOC_SIZES)
    samples = _grid_samples(ranks, values)
    obeys(matmul_compares(*ranks), samples, lambda real: np.matmul(view(real[0]), view(real[1])))


@pytest.mark.parametrize("ranks", [(0, 2), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2)])
def test_what_dot_compares(ranks: tuple[int, int]) -> None:
    """Verify `dot_compares` across scalar, vector, and matrix ranks."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES)
    obeys(dot_compares(*ranks), samples, lambda real: np.dot(view(real[0]), view(real[1])))


@pytest.mark.parametrize("ranks", [(0, 2), (1, 1), (2, 1), (2, 2)])
def test_what_inner_compares(ranks: tuple[int, int]) -> None:
    """Verify `inner_compares` across scalar, vector, and matrix ranks."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES)
    obeys(inner_compares(*ranks), samples, lambda real: np.inner(view(real[0]), view(real[1])))


@pytest.mark.parametrize(
    ("ranks", "axes"),
    [
        ((2, 2), 0),
        ((2, 2), 1),
        ((2, 2), 2),
        ((2, 2), 3),
        ((2, 2), ([0], [1])),
        ((2, 2), ([0, 1], [1, 0])),
        ((1, 1), ([0, 1], [0, 5])),
        ((2, 2), ([0, 0], [0, 1])),
    ],
)
def test_what_tensordot_compares(ranks: tuple[int, int], axes: object) -> None:
    """Verify `tensordot_compares` including contraction-before-out-of-range ordering."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES)
    obeys(
        tensordot_compares(*ranks, axes),
        samples,
        lambda real: np.tensordot(view(real[0]), view(real[1]), axes),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("ranks", "axis"),
    [((0, 1), -1), ((1, 1), 0), ((2, 1), -1), ((2, 2), 0), ((2, 2), 1), ((2, 2), 3)],
)
def test_what_vecdot_compares(ranks: tuple[int, int], axis: int) -> None:
    """Verify `vecdot_compares` across scalar, vector, and batched ranks."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES)
    obeys(vecdot_compares(*ranks, axis), samples, lambda real: np.vecdot(view(real[0]), view(real[1]), axis=axis))


@pytest.mark.parametrize(
    ("ranks", "axis"),
    [((1, 1), 0), ((1, 1), 5), ((2, 2), 1), ((2, 1), 0), ((0, 0), 0), ((1, 1, 1), -1)],
)
def test_what_stack_compares(ranks: tuple[int, ...], axis: int) -> None:
    """Verify `stack_compares`, including shape-mismatch-before-AxisError ordering."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)
    obeys(stack_compares(ranks, axis), samples, lambda real: np.stack([view(s) for s in real], axis=axis))


@pytest.mark.parametrize(
    ("rank", "axes"),
    [(0, None), (2, None), (3, (2, 0, 1)), (2, (0, 0)), (2, (0, 1, 2)), (2, (0, 5))],
)
def test_what_transpose_compares(rank: int, axes: tuple[int, ...] | None) -> None:
    """Verify `transpose_compares` (view op, tested at large sizes up to 1000)."""
    samples = _grid_samples((rank,), LARGE_SIZES if rank <= 2 else ALLOC_SIZES)
    obeys(transpose_compares(), samples, lambda real: np.transpose(view(real[0]), axes))


@pytest.mark.parametrize(("rank", "ax1", "ax2"), [(0, 0, 0), (2, 0, 1), (3, -1, 0), (2, 0, 3)])
def test_what_swapaxes_compares(rank: int, ax1: int, ax2: int) -> None:
    """Verify `swapaxes_compares` (view op, tested at large sizes)."""
    samples = _grid_samples((rank,), LARGE_SIZES if rank <= 2 else ALLOC_SIZES)
    obeys(swapaxes_compares(), samples, lambda real: np.swapaxes(view(real[0]), ax1, ax2))


@pytest.mark.parametrize(
    ("rank", "src", "dst"),
    [(0, 0, 0), (3, 0, -1), (3, (0, 2), (2, 0)), (2, (0, 0), (0, 1)), (2, (0,), (0, 1))],
)
def test_what_moveaxis_compares(rank: int, src: Any, dst: Any) -> None:
    """Verify `moveaxis_compares` (view op, tested at large sizes)."""
    samples = _grid_samples((rank,), LARGE_SIZES if rank <= 2 else ALLOC_SIZES)
    obeys(moveaxis_compares(), samples, lambda real: np.moveaxis(view(real[0]), src, dst))


@pytest.mark.parametrize(("rank", "axis"), [(0, 0), (2, 1), (2, (0, -1)), (2, 5), (2, (0, 0))])
def test_what_expand_dims_compares(rank: int, axis: Any) -> None:
    """Verify `expand_dims_compares` (view op, tested at large sizes)."""
    samples = _grid_samples((rank,), LARGE_SIZES if rank <= 2 else ALLOC_SIZES)
    obeys(expand_dims_compares(), samples, lambda real: np.expand_dims(view(real[0]), axis))


@pytest.mark.parametrize(
    ("rank", "axis"),
    [(0, None), (0, 0), (0, 1), (2, None), (2, 0), (2, (0, 1)), (2, (0, 0)), (2, 3), (3, -1)],
)
def test_what_squeeze_compares(rank: int, axis: Any) -> None:
    """Verify `squeeze_compares` (view op, tested at large sizes)."""
    samples = _grid_samples((rank,), LARGE_SIZES if rank <= 2 else ALLOC_SIZES)
    obeys(squeeze_compares(rank, axis), samples, lambda real: np.squeeze(view(real[0]), axis=axis))


@pytest.mark.parametrize(
    ("rank", "n", "axis", "prepend_rank", "append_rank"),
    [
        (0, 0, 5, None, None),
        (0, 1, 0, None, None),
        (1, -1, 0, None, None),
        (1, 2, 0, None, None),
        (2, 2, 1, None, None),
        (1, 2, 0, 0, None),
        (1, 2, 0, 1, None),
        (2, 2, 0, 2, None),
        (1, 2, 0, 1, 1),
        (2, 1, 0, 1, None),
    ],
)
def test_what_diff_compares(
    rank: int, n: int, axis: int, prepend_rank: int | None, append_rank: int | None
) -> None:
    """Verify `diff_compares` with and without `prepend`/`append` arrays."""
    ranks = tuple(r for r in (rank, prepend_rank, append_rank) if r is not None)
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)

    def _call(real: list[tuple[int, ...]]) -> Any:
        """Invoke `np.diff` with concrete primary, `prepend`, and `append` shapes."""
        it = iter(real)
        arr = view(next(it))
        kw: dict[str, Any] = {}
        if prepend_rank is not None:
            kw["prepend"] = view(next(it))
        if append_rank is not None:
            kw["append"] = view(next(it))
        return np.diff(arr, n=n, axis=axis, **kw)

    obeys_poly(diff_compares(rank, n, axis, prepend_rank, append_rank), samples, _call, AxisBasis.LINEAR, ranks)


@pytest.mark.parametrize("op", list(PartitionOp))
@pytest.mark.parametrize(
    ("rank", "kth", "axis"),
    [
        (0, 0, 0),
        (0, 0, None),
        (1, 2, 0),
        (1, -2, 0),
        (1, (0, 2), 0),
        (2, 2, 1),
        (2, 3, None),
        (2, 0, None),
        (2, 1, 5),
    ],
)
def test_what_partition_compares(op: PartitionOp, rank: int, kth: Any, axis: int | None) -> None:
    """Verify `partition_compares` and `argpartition_compares` across axis and `axis=None`."""
    cmp = partition_compares(rank, kth, axis) if op is PartitionOp.PARTITION else argpartition_compares(rank, kth, axis)
    np_fn = getattr(np, op.value)
    samples = _grid_samples((rank,), ALLOC_SIZES)
    if axis is None and rank > 0:
        obeys_poly(cmp, samples, lambda real: np_fn(view(real[0]), kth, axis=axis), AxisBasis.FLAT_PROD, (rank,))
    else:
        obeys(cmp, samples, lambda real: np_fn(view(real[0]), kth, axis=axis))


@pytest.mark.parametrize("ranks", [(0, 1), (1, 0), (1, 2), (2, 1)])
def test_what_searchsorted_compares(ranks: tuple[int, int]) -> None:
    """Verify `searchsorted_compares` across 0D, 1D, and 2D inputs."""
    samples = _grid_samples(ranks, ALLOC_SIZES)
    obeys(searchsorted_compares(), samples, lambda real: np.searchsorted(view(real[0]), view(real[1])))


@pytest.mark.parametrize("ranks", [(0, 2), (1, 1), (1, 2), (2, 2), (2, 1)])
def test_what_broadcast_to_compares(ranks: tuple[int, int]) -> None:
    """Verify `broadcast_to_compares` (view op, tested at large sizes)."""
    samples = _grid_samples(ranks, LARGE_SIZES if sum(ranks) <= 2 else ALLOC_SIZES)
    obeys(broadcast_to_compares(*ranks), samples, lambda real: np.broadcast_to(view(real[0]), real[1]))


@pytest.mark.parametrize("op", list(CumulativeOp))
@pytest.mark.parametrize(("rank", "axis"), [(0, None), (0, 0), (0, 1), (1, 0), (2, 1), (2, None), (2, 3)])
def test_what_cumulative_compares(op: CumulativeOp, rank: int, axis: int | None) -> None:
    """Verify `cumulative_compares` for `cumsum` and `cumprod`, including `axis=None`."""
    np_fn = getattr(np, op.value)
    samples = _grid_samples((rank,), ALLOC_SIZES)
    if axis is None and rank > 0:
        obeys_poly(
            cumulative_compares(rank, axis),
            samples,
            lambda real: np_fn(view(real[0]), axis=axis),
            AxisBasis.FLAT_PROD,
            (rank,),
        )
    else:
        obeys(cumulative_compares(rank, axis), samples, lambda real: np_fn(view(real[0]), axis=axis))


@pytest.mark.parametrize("op", list(ArgReduceOp))
@pytest.mark.parametrize(
    ("rank", "axis", "keepdims"),
    [(0, None, False), (0, 0, False), (0, 1, False), (1, 0, True), (2, 0, False), (2, None, True), (2, 3, False)],
)
def test_what_arg_reduce_compares(op: ArgReduceOp, rank: int, axis: int | None, keepdims: bool) -> None:
    """Verify `arg_reduce_compares` for `argmax` and `argmin`."""
    np_fn = getattr(np, op.value)
    samples = _grid_samples((rank,), ALLOC_SIZES)
    obeys(
        arg_reduce_compares(rank, axis),
        samples,
        lambda real: np_fn(view(real[0]), axis=axis, keepdims=keepdims),
    )


@pytest.mark.parametrize(("rank", "new_rank"), [(0, None), (2, None), (2, 0), (1, 2), (2, 1)])
def test_what_like_compares(rank: int, new_rank: int | None) -> None:
    """Verify `like_compares` for `zeros_like` with and without `shape=`."""
    ranks = (rank,) if new_rank is None else (rank, new_rank)
    samples = _grid_samples(ranks, ALLOC_SIZES)
    obeys(
        like_compares(),
        samples,
        lambda real: np.zeros_like(view(real[0]), shape=None if new_rank is None else real[1]),
    )


@pytest.mark.parametrize("ranks", [(1, 1), (2, 1), (1, 2, 1), (0, 2)])
def test_what_clip_compares(ranks: tuple[int, ...]) -> None:
    """Verify `clip_compares` with one or two broadcast bounds."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES if sum(ranks) >= 4 else ALLOC_SIZES)

    def _call(real: list[tuple[int, ...]]) -> Any:
        """Invoke `np.clip` with concrete array and optional bound shapes."""
        lo = view(real[1]) if len(real) >= 2 else None
        hi = view(real[2]) if len(real) >= 3 else None
        return np.clip(view(real[0]), lo, hi)

    obeys(clip_compares(ranks), samples, _call)


@pytest.mark.parametrize("ranks", [(1, 1, 1), (2, 1, 2), (0, 2, 1)])
def test_what_where_compares(ranks: tuple[int, int, int]) -> None:
    """Verify `where_compares` across three-operand broadcasting."""
    samples = _grid_samples(ranks, SMALL_ALLOC_SIZES)
    obeys(
        where_compares(ranks),
        samples,
        lambda real: np.where(_bool_view(real[0]), view(real[1]), view(real[2])),
    )


# The rules, decided.


@dataclass(frozen=True)
class Question:
    """A question of the trial, with the NumPy call that answers it and what that call compares."""

    rule: str
    call: str
    inputs: list[tuple[str, ...]]
    answer: sr.Outcome[sr.Shape]
    numpy_call: Callable[[list[tuple[int, ...]]], Any]
    compares: Compares


def broadcast_question(operands: list[tuple[str, ...]]) -> Question:
    return Question(
        "broadcast",
        f"broadcast{tuple(operands)}",
        operands,
        sr.broadcast(*[seen(s) for s in operands]),
        lambda real: np.broadcast_shapes(*real),
        broadcast_compares([len(s) for s in operands]),
    )


def reduce_question(shape: tuple[str, ...], axis: object, keepdims: bool, needs_elements: bool) -> Question:
    function = np.max if needs_elements else np.sum
    return Question(
        "reduce",
        f"np.{function.__name__}(a{shape}, axis={axis}, keepdims={keepdims})",
        [shape],
        sr.reduce(seen(shape), axis, keepdims, needs_elements=needs_elements),  # type: ignore[arg-type]
        lambda real: function(view(real[0]), axis=axis, keepdims=keepdims),  # type: ignore[operator]
        reduce_compares(len(shape), needs_elements),
    )


def index_question(shape: tuple[str, ...], key: object) -> Question:
    return Question(
        "index",
        f"a{shape}[{key}]",
        [shape],
        sr.index(seen(shape), key),  # type: ignore[arg-type]
        lambda real: view(real[0])[key],  # type: ignore[index]
        index_compares(len(shape), key),
    )


def decide(question: Question) -> None:
    """Hold a `Known` or `Refused` answer to NumPy on its deciding set, and count whether it was decided.

    An `Unknown` with cases has them held at a point in every piece: tested
    past the sizes 0 to 3, not decided.
    """
    answer = question.answer
    if isinstance(answer, (Known, Refused)):
        _record(check_decided(answer, question.inputs, question.numpy_call, question.compares))
    elif answer.cases is not None:
        found = deciding_set(question.inputs, None, question.compares)
        if isinstance(found, Decided):
            hold_cases(answer.cases, question.inputs, question.numpy_call, found.points)
            event("cases held at every piece")


def _points_within_element_budget(
    inputs: Sequence[Sequence[str | int]],
    points: Sequence[Mapping[str, int]],
    budget: int = MAX_ALLOC_ELEMENTS,
    squared: bool = False,
) -> bool:
    """Check whether all concrete assignments in `points` stay within the allocation budget.

    Args:
        inputs: Symbolic input shapes.
        points: Deciding-set variable assignments.
        budget: Maximum allowed element count per concrete evaluation.
        squared: If True, bound the product of all operand element counts (for `outer`/`tile`).

    Returns:
        True iff every valid assignment in `points` fits within `budget`.
    """
    for sizes in points:
        actual = [at(shape, dict(sizes), limit=10**9) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        prods = [math.prod(shape) for shape in actual if shape is not None]
        est = math.prod(prods) if squared else sum(prods)
        if est > budget:
            return False
    return True


def decide_alloc(question: Question, *, squared: bool = False) -> None:
    """Decide a question whose NumPy oracle allocates arrays, respecting `MAX_ALLOC_ELEMENTS`.

    Never skips individual points inside a decided set: if any assignment in the
    deciding set exceeds the allocation budget, the whole question is reported as
    not decided rather than partially checked.

    Args:
        question: Rule question paired with its NumPy call and `Compares`.
        squared: Whether the output size scales with the product of operand sizes.
    """
    answer = question.answer
    if isinstance(answer, (Known, Refused)):
        found = deciding_set(question.inputs, answer, question.compares, limit=4_000)
        if isinstance(found, Decided):
            if not _points_within_element_budget(question.inputs, found.points, squared=squared):
                event(DecideEvent.ELEMENT_BUDGET.value)
                return
            hold(answer, question.inputs, question.numpy_call, found.points)
        _record(found)
    elif answer.cases is not None:
        found = deciding_set(question.inputs, None, question.compares, limit=4_000)
        if isinstance(found, Decided) and _points_within_element_budget(
            question.inputs, found.points, squared=squared
        ):
            hold_cases(answer.cases, question.inputs, question.numpy_call, found.points)
            event(DecideEvent.CASES_HELD.value)


def _record(found: Decided | NotDecided) -> None:
    event("decided" if isinstance(found, Decided) else f"not decided: {found.kind}")


@st.composite
def compact_formulas(draw: st.DrawFn) -> str:
    """Generate symbolic size formulas covering constants, shifts, floors, sums, and products.

    Args:
        draw: Hypothesis draw function.

    Returns:
        Formula string parseable by `shaperules.dim`.
    """
    name = draw(st.sampled_from(NAMES))
    other = draw(st.sampled_from(NAMES))
    c = draw(st.integers(1, 2))
    return draw(
        st.sampled_from(
            [
                str(draw(st.integers(0, 3))),
                name,
                name,
                f"{name}+{c}",
                f"{name}-{c}",
                f"2*{name}+1",
                f"({name}+1)//2",
                f"{name}//3+1",
                f"{name}+{other}",
                f"{name}*{other}",
                draw(st.sampled_from(HIDDEN)),
            ]
        )
    )


def compact_shapes(min_rank: int = 0, max_rank: int = 3) -> st.SearchStrategy[tuple[str, ...]]:
    """Build a Hypothesis strategy generating compact symbolic shapes.

    Args:
        min_rank: Minimum shape rank.
        max_rank: Maximum shape rank.

    Returns:
        Strategy yielding tuples of formula strings.
    """
    return st.lists(compact_formulas(), min_size=min_rank, max_size=max_rank).map(tuple)


# Existing decided-rule tests (unchanged).


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3))
def test_broadcast_is_decided(operands: list[tuple[str, ...]]) -> None:
    decide(broadcast_question(operands))


@RUNS
@given(shapes(), axis_arguments, st.booleans(), st.booleans())
def test_reduce_is_decided(shape: tuple[str, ...], axis: object, keepdims: bool, needs_elements: bool) -> None:
    decide(reduce_question(shape, axis, keepdims, needs_elements))


@RUNS
@given(shapes(), keys)
def test_index_is_decided(shape: tuple[str, ...], key: object) -> None:
    decide(index_question(shape, key))


# Multi-axis decided-rule tests.


@EXTENDED_RUNS
@given(st.lists(compact_shapes(max_rank=3), min_size=0, max_size=3), st.one_of(st.none(), st.integers(-3, 3)))
def test_concatenate_is_decided(operands: list[tuple[str, ...]], axis: int | None) -> None:
    """Decide `sr.concatenate` against `np.concatenate` on its deciding set."""
    q = Question(
        OpName.CONCATENATE,
        f"concatenate({operands}, axis={axis})",
        operands,
        sr.concatenate([seen(s) for s in operands], axis),
        lambda real: np.concatenate([view(s) for s in real], axis=axis),
        concatenate_compares([len(s) for s in operands], axis),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(st.lists(compact_shapes(max_rank=3), min_size=0, max_size=3), st.sampled_from(list(StackKind)))
def test_stacks_are_decided(operands: list[tuple[str, ...]], kind: StackKind) -> None:
    """Decide `hstack`, `vstack`, `dstack`, and `column_stack` on their deciding sets."""
    cmp_fn = {
        StackKind.HSTACK: hstack_compares,
        StackKind.VSTACK: vstack_compares,
        StackKind.DSTACK: dstack_compares,
        StackKind.COLUMN_STACK: column_stack_compares,
    }[kind]
    sr_fn = getattr(sr, kind.value)
    np_fn = getattr(np, kind.value)
    q = Question(
        kind.value,
        f"{kind.value}({operands})",
        operands,
        sr_fn([seen(s) for s in operands]),
        lambda real: np_fn([view(s) for s in real]),
        cmp_fn([len(s) for s in operands]),
    )
    decide_alloc(q)


_pad_item = st.one_of(st.integers(0, 2), compact_formulas())
_pad_widths_st = st.one_of(
    st.integers(-1, 2),
    compact_formulas(),
    st.tuples(_pad_item, _pad_item),
    st.lists(st.tuples(_pad_item, _pad_item), min_size=1, max_size=3),
)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=3), _pad_widths_st, st.sampled_from(list(PadMode)))
def test_pad_is_decided(shape: tuple[str, ...], pad_width: object, mode: PadMode) -> None:
    """Decide `sr.pad` (integer and symbolic widths) against `np.pad` on its deciding set."""
    sym_forms = _formulas_in(pad_width)
    inputs = [shape, sym_forms] if sym_forms else [shape]
    q = Question(
        OpName.PAD,
        f"pad({shape}, {pad_width}, mode={mode.value!r})",
        inputs,
        sr.pad(seen(shape), _counts_seen(pad_width), mode.value),  # type: ignore[arg-type]
        lambda real: np.pad(
            view(real[0]),
            _counts_at(pad_width, real[1]) if sym_forms else pad_width,  # type: ignore[call-overload]
            mode=mode.value,
        ),
        pad_compares(len(shape), pad_width, mode),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=2), compact_shapes(max_rank=2))
def test_outer_is_decided(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    """Decide `sr.outer` against `np.outer` using its multi-axis product degree bound."""
    q = Question(
        OpName.OUTER,
        f"outer({a}, {b})",
        [a, b],
        sr.outer(seen(a), seen(b)),
        lambda real: np.outer(view(real[0]), view(real[1])),
        outer_compares(len(a), len(b)),
    )
    decide_alloc(q, squared=True)


_rep_item = st.one_of(st.integers(-1, 2), compact_formulas())
_tile_reps_st = st.one_of(
    st.integers(-1, 3),
    compact_formulas(),
    st.lists(_rep_item, min_size=0, max_size=3).map(tuple),
)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=2), _tile_reps_st)
def test_tile_is_decided(shape: tuple[str, ...], reps: object) -> None:
    """Decide `sr.tile` (integer and symbolic reps) against `np.tile` on its deciding set."""
    sym_forms = _formulas_in(reps)
    inputs = [shape, sym_forms] if sym_forms else [shape]
    q = Question(
        OpName.TILE,
        f"tile({shape}, {reps})",
        inputs,
        sr.tile(seen(shape), _counts_seen(reps)),  # type: ignore[arg-type]
        lambda real: np.tile(view(real[0]), _counts_at(reps, real[1]) if sym_forms else reps),  # type: ignore[arg-type]
        tile_compares(len(shape), reps),
    )
    decide_alloc(q, squared=bool(sym_forms))


_repeat_counts_st = st.one_of(
    st.integers(-1, 3),
    compact_formulas(),
    st.lists(st.one_of(st.integers(0, 2), compact_formulas()), min_size=0, max_size=3),
)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=2), _repeat_counts_st, st.one_of(st.none(), st.integers(-3, 2)))
def test_repeat_is_decided(shape: tuple[str, ...], repeats: object, axis: int | None) -> None:
    """Decide `sr.repeat` (integer and symbolic counts) against `np.repeat` on its deciding set."""
    sym_forms = _formulas_in(repeats)
    inputs = [shape, sym_forms] if sym_forms else [shape]
    q = Question(
        OpName.REPEAT,
        f"repeat({shape}, {repeats}, axis={axis})",
        inputs,
        sr.repeat(seen(shape), _counts_seen(repeats), axis),  # type: ignore[arg-type]
        lambda real: np.repeat(
            view(real[0]),
            _counts_at(repeats, real[1]) if sym_forms else repeats,  # type: ignore[call-overload]
            axis=axis,
        ),
        repeat_compares(len(shape), repeats, axis),
    )
    decide_alloc(q, squared=bool(sym_forms))


# Remaining single-axis decided-rule tests.


@EXTENDED_RUNS
@given(compact_shapes(max_rank=3), compact_shapes(max_rank=3))
def test_matmul_is_decided(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    """Decide `sr.matmul` against `np.matmul` on its deciding set."""
    q = Question(
        OpName.MATMUL,
        f"matmul({a}, {b})",
        [a, b],
        sr.matmul(seen(a), seen(b)),
        lambda real: np.matmul(view(real[0]), view(real[1])),
        matmul_compares(len(a), len(b)),
    )
    decide_alloc(q, squared=True)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=2), compact_shapes(max_rank=2))
def test_dot_is_decided(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    """Decide `sr.dot` against `np.dot` on its deciding set."""
    q = Question(
        OpName.DOT,
        f"dot({a}, {b})",
        [a, b],
        sr.dot(seen(a), seen(b)),
        lambda real: np.dot(view(real[0]), view(real[1])),
        dot_compares(len(a), len(b)),
    )
    decide_alloc(q, squared=True)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=2), compact_shapes(max_rank=2))
def test_inner_is_decided(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    """Decide `sr.inner` against `np.inner` on its deciding set."""
    q = Question(
        OpName.INNER,
        f"inner({a}, {b})",
        [a, b],
        sr.inner(seen(a), seen(b)),
        lambda real: np.inner(view(real[0]), view(real[1])),
        inner_compares(len(a), len(b)),
    )
    decide_alloc(q, squared=True)


_tensordot_axes_st = st.one_of(
    st.integers(-1, 3),
    st.tuples(st.lists(st.integers(-3, 2), max_size=2), st.lists(st.integers(-3, 2), max_size=2)),
    st.tuples(st.integers(-2, 2), st.integers(-2, 2)),
)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=2), compact_shapes(max_rank=2), _tensordot_axes_st)
def test_tensordot_is_decided(a: tuple[str, ...], b: tuple[str, ...], axes: object) -> None:
    """Decide `sr.tensordot` against `np.tensordot` on its deciding set."""
    q = Question(
        OpName.TENSORDOT,
        f"tensordot({a}, {b}, {axes})",
        [a, b],
        sr.tensordot(seen(a), seen(b), axes),  # type: ignore[arg-type]
        lambda real: np.tensordot(view(real[0]), view(real[1]), axes),  # type: ignore[arg-type]
        tensordot_compares(len(a), len(b), axes),
    )
    decide_alloc(q, squared=True)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=3), compact_shapes(max_rank=3), st.integers(-3, 3))
def test_vecdot_is_decided(a: tuple[str, ...], b: tuple[str, ...], axis: int) -> None:
    """Decide `sr.vecdot` against `np.vecdot` on its deciding set."""
    q = Question(
        OpName.VECDOT,
        f"vecdot({a}, {b}, axis={axis})",
        [a, b],
        sr.vecdot(seen(a), seen(b), axis),
        lambda real: np.vecdot(view(real[0]), view(real[1]), axis=axis),
        vecdot_compares(len(a), len(b), axis),
    )
    decide_alloc(q, squared=True)


@EXTENDED_RUNS
@given(st.lists(compact_shapes(max_rank=3), min_size=0, max_size=3), st.integers(-3, 3))
def test_stack_is_decided(operands: list[tuple[str, ...]], axis: int) -> None:
    """Decide `sr.stack` against `np.stack` on its deciding set."""
    q = Question(
        OpName.STACK,
        f"stack({operands}, axis={axis})",
        operands,
        sr.stack([seen(s) for s in operands], axis),
        lambda real: np.stack([view(s) for s in real], axis=axis),
        stack_compares([len(s) for s in operands], axis),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(
    shapes(max_rank=4),
    st.one_of(st.none(), st.lists(st.integers(-4, 4), max_size=4).map(tuple), st.permutations(range(3)).map(tuple)),
)
def test_transpose_is_decided(shape: tuple[str, ...], order: tuple[int, ...] | None) -> None:
    """Decide `sr.transpose` against `np.transpose` on its deciding set."""
    q = Question(
        OpName.TRANSPOSE,
        f"transpose({shape}, {order})",
        [shape],
        sr.transpose(seen(shape), order),
        lambda real: np.transpose(view(real[0]), order),
        transpose_compares(),
    )
    decide(q)


@EXTENDED_RUNS
@given(shapes(max_rank=4), st.integers(-4, 4), st.integers(-4, 4))
def test_swapaxes_is_decided(shape: tuple[str, ...], ax1: int, ax2: int) -> None:
    """Decide `sr.swapaxes` against `np.swapaxes` on its deciding set."""
    q = Question(
        OpName.SWAPAXES,
        f"swapaxes({shape}, {ax1}, {ax2})",
        [shape],
        sr.swapaxes(seen(shape), ax1, ax2),
        lambda real: np.swapaxes(view(real[0]), ax1, ax2),
        swapaxes_compares(),
    )
    decide(q)


_axis_lists_st = st.one_of(st.integers(-4, 4), st.lists(st.integers(-4, 4), max_size=3).map(tuple))


@EXTENDED_RUNS
@given(shapes(max_rank=4), _axis_lists_st, _axis_lists_st)
def test_moveaxis_is_decided(shape: tuple[str, ...], source: object, destination: object) -> None:
    """Decide `sr.moveaxis` against `np.moveaxis` on its deciding set."""
    q = Question(
        OpName.MOVEAXIS,
        f"moveaxis({shape}, {source}, {destination})",
        [shape],
        sr.moveaxis(seen(shape), source, destination),  # type: ignore[arg-type]
        lambda real: np.moveaxis(view(real[0]), source, destination),  # type: ignore[arg-type]
        moveaxis_compares(),
    )
    decide(q)


@EXTENDED_RUNS
@given(shapes(max_rank=3), _axis_lists_st)
def test_expand_dims_is_decided(shape: tuple[str, ...], axis: object) -> None:
    """Decide `sr.expand_dims` against `np.expand_dims` on its deciding set."""
    q = Question(
        OpName.EXPAND_DIMS,
        f"expand_dims({shape}, {axis})",
        [shape],
        sr.expand_dims(seen(shape), axis),  # type: ignore[arg-type]
        lambda real: np.expand_dims(view(real[0]), axis),  # type: ignore[arg-type]
        expand_dims_compares(),
    )
    decide(q)


@EXTENDED_RUNS
@given(shapes(max_rank=3), axis_arguments)
def test_squeeze_is_decided(shape: tuple[str, ...], axis: object) -> None:
    """Decide `sr.squeeze` against `np.squeeze` on its deciding set."""
    q = Question(
        OpName.SQUEEZE,
        f"squeeze({shape}, axis={axis})",
        [shape],
        sr.squeeze(seen(shape), axis),  # type: ignore[arg-type]
        lambda real: np.squeeze(view(real[0]), axis=axis),  # type: ignore[arg-type]
        squeeze_compares(len(shape), axis),  # type: ignore[arg-type]
    )
    decide(q)


@EXTENDED_RUNS
@given(
    compact_shapes(max_rank=3),
    st.integers(-1, 3),
    st.integers(-3, 2),
    st.one_of(st.none(), compact_shapes(max_rank=3)),
    st.one_of(st.none(), compact_shapes(max_rank=3)),
)
def test_diff_is_decided(
    shape: tuple[str, ...],
    n: int,
    axis: int,
    prepend: tuple[str, ...] | None,
    append: tuple[str, ...] | None,
) -> None:
    """Decide `sr.diff` (with optional `prepend`/`append`) against `np.diff`."""
    inputs = [s for s in (shape, prepend, append) if s is not None]

    def _call(real: list[tuple[int, ...]]) -> Any:
        """Invoke `np.diff` with concrete primary, `prepend`, and `append` arrays."""
        it = iter(real)
        arr = view(next(it))
        kw: dict[str, Any] = {}
        if prepend is not None:
            kw["prepend"] = view(next(it))
        if append is not None:
            kw["append"] = view(next(it))
        return np.diff(arr, n=n, axis=axis, **kw)

    q = Question(
        OpName.DIFF,
        f"diff({shape}, n={n}, axis={axis}, prepend={prepend}, append={append})",
        inputs,
        sr.diff(
            seen(shape),
            n,
            axis,
            None if prepend is None else seen(prepend),
            None if append is None else seen(append),
        ),
        _call,
        diff_compares(
            len(shape),
            n,
            axis,
            None if prepend is None else len(prepend),
            None if append is None else len(append),
        ),
    )
    decide_alloc(q)


_kths_st = st.one_of(st.integers(-4, 4), st.lists(st.integers(-4, 4), max_size=3).map(tuple))


@EXTENDED_RUNS
@given(
    st.sampled_from(list(PartitionOp)),
    compact_shapes(max_rank=2),
    _kths_st,
    st.one_of(st.none(), st.integers(-3, 2)),
)
def test_partition_and_argpartition_are_decided(
    op: PartitionOp, shape: tuple[str, ...], kth: Any, axis: int | None
) -> None:
    """Decide `sr.partition` and `sr.argpartition` against NumPy on their deciding sets."""
    cmp = (
        partition_compares(len(shape), kth, axis)
        if op is PartitionOp.PARTITION
        else argpartition_compares(len(shape), kth, axis)
    )
    q = Question(
        op.value,
        f"{op.value}({shape}, {kth}, axis={axis})",
        [shape],
        getattr(sr, op.value)(seen(shape), kth, axis),
        lambda real: getattr(np, op.value)(view(real[0]), kth, axis=axis),
        cmp,
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=2), compact_shapes(max_rank=3))
def test_searchsorted_is_decided(a: tuple[str, ...], v: tuple[str, ...]) -> None:
    """Decide `sr.searchsorted` against `np.searchsorted` on its deciding set."""
    q = Question(
        OpName.SEARCHSORTED,
        f"searchsorted({a}, {v})",
        [a, v],
        sr.searchsorted(seen(a), seen(v)),
        lambda real: np.searchsorted(view(real[0]), view(real[1])),
        searchsorted_compares(),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(shapes(max_rank=3), shapes(max_rank=3))
def test_broadcast_to_is_decided(shape: tuple[str, ...], target: tuple[str, ...]) -> None:
    """Decide `sr.broadcast_to` against `np.broadcast_to` on its deciding set."""
    q = Question(
        OpName.BROADCAST_TO,
        f"broadcast_to({shape}, {target})",
        [shape, target],
        sr.broadcast_to(seen(shape), seen(target)),
        lambda real: np.broadcast_to(view(real[0]), real[1]),
        broadcast_to_compares(len(shape), len(target)),
    )
    decide(q)


@EXTENDED_RUNS
@given(
    st.sampled_from(list(CumulativeOp)),
    compact_shapes(max_rank=3),
    st.one_of(st.none(), st.integers(-3, 3)),
)
def test_cumulative_is_decided(op: CumulativeOp, shape: tuple[str, ...], axis: int | None) -> None:
    """Decide `sr.cumulative` against `np.cumsum` and `np.cumprod` on its deciding set."""
    np_fn = getattr(np, op.value)
    q = Question(
        OpName.CUMULATIVE,
        f"{op.value}({shape}, axis={axis})",
        [shape],
        sr.cumulative(seen(shape), axis),
        lambda real: np_fn(view(real[0]), axis=axis),
        cumulative_compares(len(shape), axis),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(
    st.sampled_from(list(ArgReduceOp)),
    compact_shapes(max_rank=3),
    st.one_of(st.none(), st.integers(-3, 3)),
    st.booleans(),
)
def test_arg_reduce_is_decided(
    op: ArgReduceOp, shape: tuple[str, ...], axis: int | None, keepdims: bool
) -> None:
    """Decide `sr.arg_reduce` against `np.argmax` and `np.argmin` on its deciding set."""
    np_fn = getattr(np, op.value)
    q = Question(
        OpName.ARG_REDUCE,
        f"{op.value}({shape}, axis={axis}, keepdims={keepdims})",
        [shape],
        sr.arg_reduce(seen(shape), axis, keepdims),
        lambda real: np_fn(view(real[0]), axis=axis, keepdims=keepdims),
        arg_reduce_compares(len(shape), axis),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=3), st.one_of(st.none(), compact_shapes(max_rank=3), st.integers(-1, 3)))
def test_like_is_decided(shape: tuple[str, ...], new_shape: object) -> None:
    """Decide `sr.like` against `np.zeros_like` on its deciding set."""
    inputs = [shape, new_shape] if isinstance(new_shape, tuple) else [shape]
    arg = seen(new_shape) if isinstance(new_shape, tuple) else new_shape
    q = Question(
        OpName.LIKE,
        f"zeros_like({shape}, shape={new_shape})",
        inputs,
        sr.like(seen(shape), arg),  # type: ignore[arg-type]
        lambda real: np.zeros_like(
            view(real[0]),
            shape=real[1] if isinstance(new_shape, tuple) else new_shape,  # type: ignore[call-overload]
        ),
        like_compares(),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(
    compact_shapes(max_rank=3),
    st.one_of(st.none(), compact_shapes(max_rank=3)),
    st.one_of(st.none(), compact_shapes(max_rank=3)),
)
def test_clip_is_decided(
    a: tuple[str, ...],
    low: tuple[str, ...] | None,
    high: tuple[str, ...] | None,
) -> None:
    """Decide `sr.clip` against `np.clip` on its deciding set."""
    given_inputs = [s for s in (a, low, high) if s is not None]

    def _call(real: list[tuple[int, ...]]) -> Any:
        """Invoke `np.clip` with concrete array and optional bound views."""
        it = iter(real)
        arr = view(next(it))
        lo = None if low is None else view(next(it))
        hi = None if high is None else view(next(it))
        return np.clip(arr, lo, hi)

    q = Question(
        OpName.CLIP,
        f"clip({a}, {low}, {high})",
        given_inputs,
        sr.clip(seen(a), None if low is None else seen(low), None if high is None else seen(high)),
        _call,
        clip_compares([len(s) for s in given_inputs]),
    )
    decide_alloc(q)


@EXTENDED_RUNS
@given(compact_shapes(max_rank=3), compact_shapes(max_rank=3), compact_shapes(max_rank=3))
def test_where_is_decided(
    condition: tuple[str, ...], x: tuple[str, ...], y: tuple[str, ...]
) -> None:
    """Decide `sr.where` against `np.where` on its deciding set."""
    q = Question(
        OpName.WHERE,
        f"where({condition}, {x}, {y})",
        [condition, x, y],
        sr.where(seen(condition), seen(x), seen(y)),
        lambda real: np.where(_bool_view(real[0]), view(real[1]), view(real[2])),
        where_compares([len(condition), len(x), len(y)]),
    )
    decide_alloc(q)


@st.composite
def trial(draw: st.DrawFn) -> Question:
    """A question to one of the three rules of the trial, drawn as the tests above draw it."""
    rule = draw(st.sampled_from(["broadcast", "reduce", "index"]))
    if rule == "broadcast":
        return broadcast_question(draw(st.lists(shapes(max_rank=3), min_size=0, max_size=3)))
    if rule == "reduce":
        return reduce_question(draw(shapes()), draw(axis_arguments), draw(st.booleans()), draw(st.booleans()))
    return index_question(draw(shapes()), draw(keys))


# The set is not cut short: a claim wrong only past the small sizes is caught.


@RUNS
@given(trial(), st.data())
def test_a_claim_wrong_only_past_the_small_sizes_is_caught(question: Question, data: st.DataObject) -> None:
    """A `Known` answer is made wrong from some size of a name on. The sizes 0 to 3 miss it; the set must not.

    The wrong part is `x//q` with `q` from 4 to 9, or `x*(x-1)*(x-2)*(x-3)`.
    Its divisor and its degree are in the claim, so the set computed for the
    claim reaches far enough. A set cut short of that fails this test.
    """
    answer = question.answer
    names = sorted({n for shape in question.inputs for d in shape for n in sr.dims.names(sr.dim(d))})
    if not isinstance(answer, Known) or not names:
        return
    places = [k for k, d in enumerate(answer.value) if d is not sr.ANY]
    if not places:
        return
    k = data.draw(st.sampled_from(places))
    x = data.draw(st.sampled_from(names))
    extra = data.draw(st.sampled_from([*(f"{x}//{q}" for q in range(4, 10)), f"{x}*({x}-1)*({x}-2)*({x}-3)"]))
    wrong = Known((*answer.value[:k], sr.dims.add(answer.value[k], sr.dim(extra)), *answer.value[k + 1:]))
    check(wrong, question.inputs, question.numpy_call, likely=False)
    found = deciding_set(question.inputs, wrong, question.compares)
    _record(found)
    if isinstance(found, Decided):
        with pytest.raises(AssertionError):
            hold(wrong, question.inputs, question.numpy_call, found.points)


def test_the_example_of_the_issue() -> None:
    """A claim that fits the sizes 0 to 3 and is wrong from 4 on, as a polynomial fitted to `rfft` was."""
    inputs = [("n", "2*m+1")]
    right = sr.reduce(sr.as_shape(inputs[0]), 0)
    assert right == Known((sr.dim("2*m+1"),))
    wrong = Known((sr.dim("2*m+1+m//4"),))
    numpy_call = lambda real: np.sum(view(real[0]), axis=0)  # noqa: E731
    check(wrong, inputs, numpy_call)
    assert isinstance(check_decided(right, inputs, numpy_call, reduce_compares(2, False)), Decided)
    with pytest.raises(AssertionError, match="'m': 4"):
        check_decided(wrong, inputs, numpy_call, reduce_compares(2, False))


def test_obeys_poly_checks_output_degree() -> None:
    """Verify `obeys_poly` rejects missing or axis-counting `output_degree` on ops that multiply axes."""

    def _strip(cmp: Compares) -> Compares:
        """Drop `output_degree` from `cmp`."""
        return Compares(below=cmp.below, divisor=cmp.divisor, equal=cmp.equal, output_degree=None)

    def _count_axes(cmp: Compares) -> Compares:
        """Replace `output_degree` with a buggy callback that counts axes mentioning `name`, ignoring degree."""
        return Compares(
            below=cmp.below,
            divisor=cmp.divisor,
            equal=cmp.equal,
            output_degree=lambda sizes, name: sum(1 for form in sizes.values() if degree(form, name) > 0),
        )

    cases: list[
        tuple[
            Compares,
            list[tuple[tuple[int, ...], ...]],
            Callable[[list[tuple[int, ...]]], Any],
            AxisBasis,
            tuple[int, ...],
        ]
    ] = [
        (
            concatenate_compares((2, 1), axis=None),
            _grid_samples((2, 1), SMALL_ALLOC_SIZES),
            lambda real: np.concatenate([view(s) for s in real], axis=None),
            AxisBasis.CONCAT_FLAT,
            (2, 1),
        ),
        (
            outer_compares(2, 1),
            _grid_samples((2, 1), SMALL_ALLOC_SIZES),
            lambda real: np.outer(view(real[0]), view(real[1])),
            AxisBasis.OUTER,
            (2, 1),
        ),
        (
            tile_compares(1, "r0"),
            _grid_samples((1, 1), ALLOC_SIZES),
            lambda real: np.tile(view(real[0]), real[1][0]),
            AxisBasis.TILE,
            (1, 1),
        ),
        (
            repeat_compares(2, "r0", None),
            _grid_samples((2, 1), SMALL_ALLOC_SIZES),
            lambda real: np.repeat(view(real[0]), real[1][0], axis=None),
            AxisBasis.REPEAT,
            (2, 1),
        ),
        (
            repeat_compares(1, "r0", 0),
            _grid_samples((1, 1), ALLOC_SIZES),
            lambda real: np.repeat(view(real[0]), real[1][0], axis=0),
            AxisBasis.REPEAT,
            (1, 1),
        ),
        (
            partition_compares(2, 0, None),
            _grid_samples((2,), ALLOC_SIZES),
            lambda real: np.partition(view(real[0]), 0, axis=None),
            AxisBasis.FLAT_PROD,
            (2,),
        ),
        (
            argpartition_compares(2, 0, None),
            _grid_samples((2,), ALLOC_SIZES),
            lambda real: np.argpartition(view(real[0]), 0, axis=None),
            AxisBasis.FLAT_PROD,
            (2,),
        ),
        (
            cumulative_compares(2, None),
            _grid_samples((2,), ALLOC_SIZES),
            lambda real: np.cumsum(view(real[0]), axis=None),
            AxisBasis.FLAT_PROD,
            (2,),
        ),
    ]
    for cmp, samples, numpy_call, basis, ranks in cases:
        with pytest.raises(AssertionError, match="output_degree"):
            obeys_poly(_strip(cmp), samples, numpy_call, basis, ranks)
        with pytest.raises(AssertionError, match="output_degree"):
            obeys_poly(_count_axes(cmp), samples, numpy_call, basis, ranks)


def test_multi_axis_output_degree_catches_underestimated_product_claim() -> None:
    """Verify `output_degree` expands the grid enough to catch underestimated multi-axis product claims.

    Without `output_degree`, `outer(("n", "n"), (1,))` vs wrong claim `Known(("n", 1))` has
    operand and claim degree 1 in `n`, giving side `2` (`n` in `{0, 1}`), where `n * n == n`
    holds and the bug escapes. With `outer_compares`, `output_degree` is 2, giving side `3`,
    which catches the wrong claim at `n = 2`. Similarly, for `outer(("n*n", "n"), ("1",))` vs
    `Known(("3*n*n-2*n", 1))`, an axis-counting `output_degree` gives 2 (side `3`, passing at
    `n` in `{0, 1, 2}`), while `outer_compares` gives 3 (side `4`, catching `n = 3`).
    """
    outer_inputs = [("n", "n"), ("1",)]
    outer_wrong = Known((sr.dim("n"), 1))
    outer_call = lambda real: np.outer(view(real[0]), view(real[1]))  # noqa: E731
    # Single-axis Compares (no output_degree) only tests n in {0, 1} and misses the bug.
    naive = deciding_set(outer_inputs, outer_wrong, Compares())
    assert isinstance(naive, Decided) and naive.grids == ({"n": 2},)
    hold(outer_wrong, outer_inputs, outer_call, naive.points)
    # Multi-axis outer_compares tests n in {0, 1, 2} and catches the bug at n = 2.
    multi = deciding_set(outer_inputs, outer_wrong, outer_compares(2, 1))
    assert isinstance(multi, Decided) and multi.grids == ({"n": 3},)
    with pytest.raises(AssertionError, match="'n': 2"):
        hold(outer_wrong, outer_inputs, outer_call, multi.points)

    # An axis-counting callback underestimates `outer((n*n, n), (1,))` as degree 2 instead of 3.
    cubic_inputs = [("n*n", "n"), ("1",)]
    cubic_wrong = Known((sr.dim("3*n*n-2*n"), 1))
    axis_counting = Compares(
        output_degree=lambda sizes, name: sum(1 for form in sizes.values() if degree(form, name) > 0)
    )
    counted = deciding_set(cubic_inputs, cubic_wrong, axis_counting)
    assert isinstance(counted, Decided) and counted.grids == ({"n": 3},)
    hold(cubic_wrong, cubic_inputs, outer_call, counted.points)
    cubic_multi = deciding_set(cubic_inputs, cubic_wrong, outer_compares(2, 1))
    assert isinstance(cubic_multi, Decided) and cubic_multi.grids == ({"n": 4},)
    with pytest.raises(AssertionError, match="'n': 3"):
        hold(cubic_wrong, cubic_inputs, outer_call, cubic_multi.points)

    # Same phenomenon for tile(("n",), "n") with wrong claim ("n",).
    tile_inputs = [("n",), ("n",)]
    tile_wrong = Known((sr.dim("n"),))
    tile_call = lambda real: np.tile(view(real[0]), real[1][0])  # noqa: E731
    tile_multi = deciding_set(tile_inputs, tile_wrong, tile_compares(1, "n"))
    assert isinstance(tile_multi, Decided) and tile_multi.grids == ({"n": 3},)
    with pytest.raises(AssertionError, match="'n': 2"):
        hold(tile_wrong, tile_inputs, tile_call, tile_multi.points)

    # Same phenomenon for concatenate([("n", "n"), ("n",)], axis=None) with wrong claim ("2*n",).
    cat_inputs = [("n", "n"), ("n",)]
    cat_wrong = Known((sr.dim("2*n"),))
    cat_call = lambda real: np.concatenate([view(s) for s in real], axis=None)  # noqa: E731
    cat_multi = deciding_set(cat_inputs, cat_wrong, concatenate_compares([2, 1], axis=None))
    assert isinstance(cat_multi, Decided) and cat_multi.grids == ({"n": 3},)
    with pytest.raises(AssertionError, match="'n': 2"):
        hold(cat_wrong, cat_inputs, cat_call, cat_multi.points)


# What the report of pieces found (`tools/unreached_pieces.py`), each with a test.

FOUND = [
    # A size less a constant is 0 at every size to 3: `k-3` is never 1, nor 2 or more.
    broadcast_question([("k-3", "(k+2)//2")]),
    broadcast_question([("n+1", "k-3"), ("n+1", "k-3")]),
    reduce_question(("m-3", "k*n+1"), -4, True, True),
    # A division grows slowly: `m//4+1` reaches 4, the length index 3 needs, at m = 12.
    index_question(("m//4+1", "k-2"), 3),
    # A slice's bound past 3 on an axis that is a name less 1.
    index_question(("k-1", "n"), slice(-2, None, -2)),
]


@pytest.mark.parametrize("question", FOUND, ids=[q.call for q in FOUND])
def test_what_the_report_found(question: Question) -> None:
    every = deciding_set(question.inputs, None, question.compares)
    assert isinstance(every, Decided)
    small = pieces_at(question.inputs, list(assignments(*question.inputs)), question.compares, limit=12)
    assert pieces_at(question.inputs, every.points, question.compares) - small
    answer = question.answer
    if isinstance(answer, (Known, Refused)):
        assert isinstance(check_decided(answer, question.inputs, question.numpy_call, question.compares), Decided)
    else:
        assert answer.cases is not None
        hold_cases(answer.cases, question.inputs, question.numpy_call, every.points)

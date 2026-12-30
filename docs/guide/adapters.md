# Adapters

`sr.synthesize_adapter` builds the shortest proven view pipeline between a producer shape (with an optional strided `Layout`) and a consumer shape. Every step uses `shaperules`'s library-neutral canonical op names (`transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `reshape`), so clients can map the pipeline onto NumPy, PyTorch, MLX, or another runtime.

```python
>>> import shaperules as sr

>>> attn_split = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
>>> str(attn_split[0])
'reshape((B, T, H, D)); swapaxes(1, 2)'
>>> attn_split[0].view
Known(value=True)

```

## Mixed axes

A pipeline can have the right shape and still join elements that do not belong together. `mixes_axes` tells the two apart: it is True when the pipeline cuts an axis and joins a piece of it with a piece of another axis. No pipeline from `(3, 4)` to `(2, 6)` keeps the meaning of the axes: each one cuts the axis of 4 into 2 and 2, and joins one piece with the axis of 3. A tool that suggests such a pipeline can hide a shape error.

```python
>>> for found in sr.synthesize_adapter((3, 4), expect=(2, 6)):
...     print(found, found.mixes_axes)
reshape((3, 2, 2)); moveaxis(2, 0); reshape((2, 6)) True
reshape((3, 2, 2)); swapaxes(0, 1); reshape((2, 6)) True

```

A cut alone, a join of whole axes and a move of axes mix nothing.

| From | To | First pipeline | `mixes_axes` |
|---|---|---|---|
| `(B, T, H*D)` | `(B, H, T, D)` | `reshape((B, T, H, D)); swapaxes(1, 2)` | False: cut only |
| `(2, 3)` | `(6,)` | `reshape((6,))` | False: join only |
| `(3, 4)` | `(2, 6)` | `reshape((3, 2, 2)); moveaxis(2, 0); reshape((2, 6))` | True |

- A plain `reshape((3, 4))` of `(4, 3)` reads the elements across the border of the two axes, so it mixes them.
- Axes joined whole and cut again at the same place are not mixed: only the result counts.
- An axis proven to have size 1 mixes with nothing.
- False is proven for every size the facts allow. True is given also where the sizes do not show where an axis is cut, as for `(0, 5)` to `(0, 6)`.

## Non-C-order layouts and coalescence

When the producer has a non-C-order `Layout`, the solver follows the coalescence digraph of the refined modes to pick a zero-copy merge order directly.

```python
>>> f_like = sr.Layout(("B", "D", "H"), ("D*H", 1, "D"))
>>> found = sr.synthesize_adapter(("B", "D", "H"), expect=("B", "H*D"), layout=f_like, zero_copy=True)
>>> str(found[0])
'swapaxes(1, 2); reshape((B, D*H))'
>>> found[0].zero_copy
True

```

## Guarded views and `zero_copy`

Three fields say whether a pipeline copies. `guard` is a `Condition` that suffices for a view: wherever it holds, no step copies. `complete` says whether `guard` is exact: when it is True, the pipeline copies wherever `guard` fails. `view` follows from the two. It is `Known(True)` when `guard` is `TRUE`, `Known(False)` when `guard` is `FALSE` and `complete` is True, and `Unknown` otherwise. Passing `zero_copy=True` drops the pipelines proven to copy and keeps every other one.

```python
>>> regroup = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))[0]
>>> str(regroup)
'swapaxes(1, 2); reshape((B, T, D*H))'
>>> regroup.zero_copy is None
True
>>> regroup.guard.holds({"B": 2, "H": 3, "T": 4, "D": 5})
False
>>> regroup.guard.holds({"B": 2, "H": 1, "T": 4, "D": 5})
True
>>> regroup.complete
True

```

`complete` is False when `sr.requires` met too many cases and left some open, or when `synthesize_adapter` spent its shared 4,096-unit view-proof budget across the call's candidate proofs (each walk taking up to 3,072 units). Once spent, remaining undecided pipelines keep `guard` as `FALSE` and `complete` as False while staying sound and keeping `max_candidates=k` equal to the first `k` adapters. The pipeline below is a view wherever `b`, `d`, `f` and `h` are 1, but no such size is proven, so `guard` is `FALSE`. That is not a proven copy: `view` stays `Unknown`, and `zero_copy=True` keeps the pipeline.

```python
>>> many = sr.synthesize_adapter(tuple("abcdefgh"), expect=("a*c*e*g", "b*d*f*h"))[0]
>>> many.zero_copy, str(many.guard), many.complete
(None, 'False', False)

```

Only NumPy's buffers are modelled. For every other library, `view` is `Unknown`, `guard` is `FALSE` and `complete` is False, except for the identity, which has no step and is a proven view. Passing `prove_view=False` gives the same behavior under NumPy: it skips view and layout proofs for non-identity pipelines (while still validating `layout`), so callers that only need shape-valid pipelines avoid layout-proof cost. Under `prove_view=False`, `zero_copy=True` keeps non-identity pipelines because none is proven to copy.

```python
>>> on_torch = sr.library("torch").synthesize_adapter((2, 3, 4), expect=(4, 3, 2))[0]
>>> on_torch.zero_copy, str(on_torch.guard), on_torch.complete
(None, 'False', False)

```

NumPy always reshapes an array with no elements into a view. So `guard` holds where a size is 0, and `Known(False)` is given only where the facts leave no such size.

## Under another library

An object of [`sr.library`](torch.md) has `synthesize_adapter` too, and uses only the steps that its own rules prove. The Array API has no `swapaxes`, so there two axes are exchanged by a `moveaxis` or a `transpose`. torch adds one axis at a time, so there each new axis is an `expand_dims` of its own:

```python
>>> for name in ("numpy", "array-api-strict", "torch"):
...     print(sr.library(name).synthesize_adapter((2, 3), expect=(3, 2, 1, 1))[0])
swapaxes(0, 1); expand_dims((2, 3))
moveaxis(1, 0); expand_dims((2, 3))
swapaxes(0, 1); expand_dims(2); expand_dims(3)

```

## Ranking and guarantees

Valid pipelines are ordered deterministically by:

1. `mixes_axes`, False before True;
2. `view`, `Known(True)` before `Unknown` before `Known(False)`;
3. fewer steps;
4. fewer `reshape` steps;
5. fewer order inversions among pieces of a cut axis or equal-sized source axes;
6. the simpler axis move: none, `swapaxes`, `moveaxis`, `transpose`;
7. canonical step text.

Splitting a composite axis such as `H*W` or `12` has more than one element order with the same shape; the first pipeline follows the target's axis order rather than inverting factors to use a cheaper move, and callers whose data uses another factor order should inspect later candidates.

The first pipeline below is one step longer than the bare `reshape`, but keeps the axes of 4 and 3 apart.

```python
>>> for found in sr.synthesize_adapter(("N*M", 4, 3), expect=("N", "M", 3, 4), max_candidates=3):
...     print(found, found.mixes_axes)
reshape((N, M, 4, 3)); swapaxes(2, 3) False
reshape((M, N, 4, 3)); transpose((1, 0, 3, 2)) False
reshape((N, M, 3, 4)) True

```

`max_candidates=1` gives the first pipeline of the full list and proves little else, so ask for as many as you need (`1` to `1,024`, `adapters.MAX_CANDIDATES`, default `64`). The search stops at a fixed amount of work, never at a time, so an answer does not depend on the machine. For a shape with many equal axes it may leave some pipelines out. The returned `Adapters` tuple has a read-only `truncated` flag: it is True whenever `max_candidates` or an internal search limit cut the list short, and False when the tuple holds every adapter the search can reach, even if its length is `max_candidates`. `Adapter.complete` is about the view guard, not about whether the list was cut short.

A target gives every size: `-1` raises `ValueError`. Where the facts make a size negative, as `b-1` with `b == 0`, no array has the shape and the result is empty. Every returned adapter is verified forward through the active `Dialect`'s shape rules and, when `prove_view=True` for NumPy, through `shaperules.layout` and `sr.requires(..., no_copy=True)`.

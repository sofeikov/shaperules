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

`complete` is False when `sr.requires` met too many cases and left some open. The pipeline below is a view wherever `b`, `d`, `f` and `h` are 1, but no such size is proven, so `guard` is `FALSE`. That is not a proven copy: `view` stays `Unknown`, and `zero_copy=True` keeps the pipeline.

```python
>>> many = sr.synthesize_adapter(tuple("abcdefgh"), expect=("a*c*e*g", "b*d*f*h"))[0]
>>> many.zero_copy, str(many.guard), many.complete
(None, 'False', False)

```

Only NumPy's buffers are modelled. For every other library, `view` is `Unknown`, `guard` is `FALSE` and `complete` is False, except for the identity, which has no step and is a proven view.

```python
>>> on_torch = sr.library("torch").synthesize_adapter((2, 3, 4), expect=(4, 3, 2))[0]
>>> on_torch.zero_copy, str(on_torch.guard), on_torch.complete
(None, 'False', False)

```

NumPy always reshapes an array with no elements into a view. So `guard` holds where a size is 0, and `Known(False)` is given only where the facts leave no such size.

## Ranking and guarantees

Valid pipelines are ordered deterministically by: non-opaque semantic refinement before flat opaque fallback, `Known(True)` before `Unknown` before `Known(False)`, uncoalesced refinement before block-coalesced refinement, fewer steps, fewer `reshape` steps, and canonical step text. Every returned adapter is verified forward through the active `Dialect`'s shape rules and (for NumPy) `shaperules.layout` and `sr.requires(..., no_copy=True)`.

# Graph repairs

`sr.repairs` answers for one call. `sr.repair_graph` answers for a whole `shaperules.chains.Chain`: it propagates shape demands backward over a bounded meet-semilattice, synthesizes in-place `StepEdit`s and optional `EdgeEdit` adapter insertions, and checks every candidate forward through the active `Dialect`'s rules.

```python
>>> import shaperules as sr
>>> from shaperules.chains import Chain, Ref, Step

>>> broken = Chain(
...     inputs={"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
...     steps=[
...         Step("reduce", Ref("x"), axis=-1, keepdims=False),
...         Step("broadcast", Ref(0), Ref("x")),
...         Step("matmul", Ref(1), Ref("w")),
...     ],
... )
>>> found = sr.repair_graph(broken, expect=("B", "H", "T", "K"))
>>> str(found[0])
'node 0 (reduce): keepdims False -> True'
>>> sr.fmt_shape(found[0].shapes[0])
'(B, H, T, 1)'

```

## Non-sink upstream repairs

Because demands flow backward from the sink and failing nodes, `repair_graph` solves upstream `reshape`, `broadcast_to`, `transpose`, `reduce`, `squeeze`, `expand_dims`, and `index` parameters directly at any depth in the graph. The demand on a step never reads the shape the step gives now, so a step that gives the wrong rank is repaired too.

```python
>>> bad_reshape = Chain(
...     inputs={"x": ("B", "T", "D"), "w": ("B", "D", "K")},
...     steps=[
...         Step("reshape", Ref("x"), ("B", "D", "T")),
...         Step("matmul", Ref(0), Ref("w")),
...     ],
... )
>>> str(sr.repair_graph(bad_reshape, expect=("B", "T", "K"))[0])
'node 0 (reshape): newshape (B, D, T) -> (B, T, D)'

```

## Edge-adapter insertions and multi-edit search

When no existing upstream parameter can fix a mismatch, `allow_insert=True` (the default) inserts an `EdgeEdit` built by `sr.synthesize_adapter` on the blamed edge. Pass `max_edits=2` or higher to search for coordinated multi-edit repairs.

```python
>>> mat = Chain(
...     inputs={"x": ("B", "T", "D"), "w": ("K", "D")},
...     steps=[Step("matmul", Ref("x"), Ref("w"))],
... )
>>> str(sr.repair_graph(mat, expect=("B", "T", "K"))[0])
'edge w -> node 0[1]: swapaxes(0, 1)'

```

An edit that writes the same call in another way is never a repair: `axis=-1` for the last axis by its number, or `keepdims=False` where it was left out. A spelling the library refuses is another call. NumPy takes no list of axes in a sum, so `axis=0` repairs `axis=[0]`.

## Conditional repairs

Pass `allow_guarded=True` to also get repairs that run only at some sizes. They come after every repair of the plain call, which keep their order. Each has a `guard`: wherever it and the facts hold, every step of `chain` runs, and `shapes` and `result` are right. A chain that already runs under a guard is offered with no edit.

```python
>>> found = sr.repair_graph(mat, expect=("B", "T", "K"), allow_guarded=True)
>>> for repair in found[:2]:
...     print(repair, "|", sr.fmt_shape(repair.result), "|", repair.guard)
edge w -> node 0[1]: swapaxes(0, 1) | (B, T, K) | True
no edit | (B, T, D) | D == K

```

One edit can give several shapes, each at its own sizes. Each is then a repair of its own, with its own guard. Below, the slice `0:1` keeps one element of an axis that has any, and none of an empty one.

```python
>>> pick = Chain(inputs={"x": ("A", "B")}, steps=[Step("index", Ref("x"), (..., 0))])
>>> for repair in sr.repair_graph(pick, allow_guarded=True):
...     if "slice" in str(repair):
...         print(sr.fmt_shape(repair.result), "|", repair.guard)
(A, 0) | B == 0
(A, 1) | B >= 1

```

A repair is also given once for each shape of a middle step that no single text fits, up to 8 for one result. The first 4 repairs of each edit come before the rest, so one edit does not fill `max_candidates`.

With `max_edits=2` or higher, a conditional repair of two edits is listed only where it adds sizes. It is left out where one of its edits alone is a repair at every size its guard allows.

A guard suffices, but it need not be exact: the same edits may also run at sizes that no guard names, where the cases were too many to follow.

# Graph repairs

`sr.repairs` answers for one call. `sr.repair_graph` answers for a whole `shaperules.chains.Chain`: it propagates shape demands backward over a bounded meet-semilattice, finds in-place `StepEdit`s by solving the wrong argument forward and from those demands, adds optional `EdgeEdit` adapter insertions, and checks every candidate forward through the active `Dialect`'s rules.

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

`repair_graph` edits any step up to the first one that fails, and any argument that sets the shape: sizes, axes, `keepdims`, repetitions, pad widths and basic index keys. It puts names for the unknown sizes in the argument, runs the steps after it, and solves what they ask. The rank may be wrong too.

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

The nearest edits come first: those that change the fewest entries of what you wrote, then those that keep your names. Below, the class token lacks its batch axis. Nothing in the chain says how many tokens there are, and one entry more is nearer than two:

```python
>>> token = Chain(
...     inputs={"c": ("D",), "x": ("B", "T", "D")},
...     steps=[
...         Step("broadcast_to", Ref("c"), (1, "D")),
...         Step("concatenate", [Ref(0), Ref("x")], axis=1),
...     ],
... )
>>> for repair in sr.repair_graph(token, allow_insert=False):
...     print(repair)
node 0 (broadcast_to): target (1, D) -> (B, 1, D)
node 0 (broadcast_to): target (1, D) -> (B, D, D)
node 1 (concatenate): axis 1 -> None

```

For sizes, repetitions and pad widths, an edit that changes over one entry more than the nearest one is not listed. Pass `expect` where you know the result: it rules out most of the others.

## Edge-adapter insertions and multi-edit search

When no existing upstream parameter can fix a mismatch, `allow_insert=True` (the default) inserts an `EdgeEdit` built by `sr.synthesize_adapter` on the blamed edge. Pass `prove_view=False` to skip intermediate layout tracking and view proofs for those adapters under NumPy; non-identity adapters then report `view` as `Unknown`, `guard` as `FALSE`, and `complete` as False. Pass `max_edits=2` (up to `4`, `graph.MAX_EDITS`) to search for coordinated multi-edit repairs; `max_candidates` accepts `1` to `1,024` (`graph.MAX_CANDIDATES`, default `64`), and `Chain` holds up to `256` steps. The steps of the adapters do not count: `repair.chain` may have more, and `sr.requires`, a second `repair_graph` and `pickle` take it. `Chain(...)` still refuses more than `256` steps from you.

```python
>>> mat = Chain(
...     inputs={"x": ("B", "T", "D"), "w": ("K", "D")},
...     steps=[Step("matmul", Ref("x"), Ref("w"))],
... )
>>> str(sr.repair_graph(mat, expect=("B", "T", "K"))[0])
'edge w -> node 0[1]: swapaxes(0, 1)'

```

An operand whose shape holds a run of axes, such as `"*B"`, gets no adapter, since `sr.synthesize_adapter` takes no run. Its producer and its consumer can still be edited. Below, only the chain without a run is repaired:

```python
>>> for lead in ("b", "*B"):
...     shape = (lead, "n", "k")
...     square = Chain(inputs={"x": shape, "y": shape}, steps=[Step("matmul", Ref("x"), Ref("y"))])
...     print(lead, [str(repair) for repair in sr.repair_graph(square, expect=(lead, "n", "n"))])
b ['edge y -> node 0[1]: swapaxes(1, 2)']
*B []

```

The sizes you give, in an input or an argument, are held to the limits of [Supported arguments](../reference/arguments.md). The shape a step gives is not: it may have sizes past `10**15`, and the steps after it are repaired as any other. An edit or adapter that would have to write out such a size is left out, since no rule takes it.

Edits name your own chain: `step`, `consumer` and every `Ref` in an edit are steps and inputs of the chain you gave, also where another edit of the repair adds an adapter. `repair.chain` is the chain with all edits made.

```python
>>> turned = Chain(inputs={"x": ("A", "B"), "w": ("A", "C")}, steps=[Step("matmul", Ref("x"), Ref("w"))])
>>> repair = sr.repair_graph(turned, expect=("C", "B"), max_edits=2)[0]
>>> for edit in repair.edits:
...     print(edit)
node 0 (matmul): args (Ref(to='x'), Ref(to='w')) -> (Ref(to='w'), Ref(to='x'))
edge w -> node 0[0]: swapaxes(0, 1)
>>> [step.rule for step in repair.chain.steps]
[<Rule.SWAPAXES: 'swapaxes'>, <Rule.MATMUL: 'matmul'>]

```

A repair holds no more edits than it needs: none of its edits can be left out, no edit changes an argument it need not change, and no result contains another one.

When a `StepEdit` rewrites `swapaxes`, `transpose`, or `moveaxis` so that it leaves its operand's shape and axis order unchanged, `edit.no_op` is `True` and `str(edit)` ends with `(no-op; remove step)` so callers can remove the step instead of writing a redundant call.

An edit that writes the same call in another way is never a repair: `axis=-1` for the last axis by its number, or `keepdims=False` where it was left out. Two edits that write one call in two ways are listed once, in the way closest to yours. Shapes that the facts make equal count as one shape here. A spelling the library refuses is another call. NumPy takes no list of axes in a sum, so `axis=0` repairs `axis=[0]`.

## Open axes in the expected shape

`sr.ANY` in `expect` takes any size of one axis. `sr.ANY_RUN` takes any number of axes, none included. It may stand first, last or between other axes, once in a shape. The named axes on both sides of it still guide the search. A run with a name, such as `"*S"`, stands for the run of that name only.

```python
>>> str(sr.repair_graph(mat, expect=(sr.ANY_RUN, "T", "K"))[0])
'edge w -> node 0[1]: swapaxes(0, 1)'

```

## Reductions for torch

For torch, name a reduction with `reduce_shape`, not with `reduce`. torch's reductions do not agree on `keepdims`: `torch.sum` takes it, and other functions do not. `reduce` has no function name, so for torch it answers `Unknown` with `keepdims=True`, and `repair_graph` cannot propose that edit.

```python
>>> torch = sr.library("torch")
>>> def centred(reduction):
...     return Chain(inputs={"x": ("B", "N")}, steps=[reduction, Step("broadcast", Ref("x"), Ref(0))])
>>> named = centred(Step("reduce_shape", "sum", Ref("x"), axis=-1, keepdims=False))
>>> str(torch.repair_graph(named, expect=("B", "N"))[0])
'node 0 (reduce_shape): keepdims False -> True'
>>> unnamed = centred(Step("reduce", Ref("x"), axis=-1, keepdims=False))
>>> any("keepdims" in str(repair) for repair in torch.repair_graph(unnamed, expect=("B", "N")))
False

```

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
...     if "(..., 0:1)" in str(repair):
...         print(sr.fmt_shape(repair.result), "|", repair.guard)
(A, 0) | B == 0
(A, 1) | B >= 1

```

A repair is also given once for each shape of a middle step that no single text fits, up to 8 for one result. The first 4 repairs of each edit come before the rest, so one edit does not fill `max_candidates`.

A conditional repair is left out where fewer of its edits, or none, are proven to run at every size its guard allows. To check that, `repair_graph` splits any `"or"` parts inside the guard into up to 32 cases (2 levels deep), with a budget of 512 non-syntactic cases across one call; if either limit is reached, the check keeps the repair rather than spending unbounded time.

A guard suffices, but it need not be exact: the same edits may also run at sizes that no guard names, where the cases were too many to follow.

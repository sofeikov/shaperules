# Preconditions of a chain

The shape rules answer one call at a time. A function is a chain of calls, and its author asks the other question: what must hold of the input sizes for none of those calls to raise? `sr.requires` walks the chain forward along each call's [cases](answers.md#the-cases) and returns the guard under which the whole chain runs, printed as Python.

```python
>>> import shaperules as sr
>>> from shaperules.chains import Chain, Ref, Step

```

## Asking about a chain

A linear layer followed by a bias add and a reduction over the last axis:

```python
>>> chain = Chain(
...     inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
...     steps=[
...         Step("matmul", Ref("x"), Ref("w")),
...         Step("broadcast", Ref(0), Ref("bias")),
...         Step("reduce_shape", "max", Ref(1), axis=-1),
...     ],
... )
>>> pre = sr.requires(chain)
>>> print(pre.guard)
(d == e and g >= 1 and h == 1) or (d == e and h >= 2 and (g == h or g == 1))
>>> pre.complete
True

```

`h == 1` is a path of its own: there `bias`'s `g` stretches over `h`, so `max` over the last axis needs `g >= 1` rather than `h >= 1`. Where `pre.complete` is True, `pre.guard` is exact: evaluated as Python with sizes for the names, it is True if and only if NumPy runs every step of the chain without raising.

A `Chain` holds `inputs`, a mapping from input names to shapes, and `steps`, a sequence of 1 to 256 `Step` calls (`chains.MAX_CHAIN_STEPS`). Each `Step` takes the shape rule's name as a string followed by the positional and keyword arguments that rule takes, with `Ref("name")` for an input and `Ref(i)` for the result of an earlier step (0-based). A `Ref` may appear inside a list or tuple, as in `Step("concatenate", [Ref("a"), Ref(0)], axis=1)`, and a plain shape such as `(3, 1)` is a constant operand.

## Reading the result

`sr.requires` returns a `Precondition`:

- `guard`: the "or" of the paths that reach the end. Wherever `guard` holds, the chain runs without raising. Where `complete` is True, it holds if and only if the chain runs.
- `necessary`: `guard` joined by "or" with each open path's condition. Wherever `necessary` fails, the chain certainly raises. Where `complete` is True, `necessary` equals `guard`.
- `paths`: a tuple of `Path(when, shape)`, each giving a condition that reached the end and the last step's shape under it. Paths whose remaining live shapes agree after a step are merged by "or", so two branches that converge to the same output shape become one `Path`.
- `open`: a tuple of `Open(step, when, reason)`, listing each path that stopped early, which step stopped it, the condition it held there, and why.
- `complete`: True when `open` is empty.

```python
>>> for path in pre.paths:
...     print(path.when, "->", sr.fmt_shape(path.shape))
(d == e and g >= 1 and h == 1) or (d == e and h >= 2 and (g == h or g == 1)) -> (n,)

```

A client that emits a runtime check to reject bad calls raises when `necessary` fails, so it never rejects a call that would succeed. A client that needs a proof that a call will run uses `guard`.

## Facts and expected shapes

Pass `facts=` to state what is already known about the names; `requires` narrows every step and the guard by them. Bound conditions learned from earlier steps are also passed as facts to later steps automatically:

```python
>>> sr.requires(chain, facts=sr.Facts().at_least("h", 2)).guard
AllOf(parts=(...))
>>> print(sr.requires(chain, facts=sr.Facts().at_least("h", 2)).guard)
d == e and (g == h or g == 1)

```

Pass `expect=` to require the last step's shape to equal a given shape. Paths of another rank are dropped, and paths of the same rank gain an equality per axis (`sr.ANY` matches any size at its axis):

```python
>>> sq = Chain(inputs={"x": ("n", "m")}, steps=[Step("squeeze", Ref("x"))])
>>> print(sr.requires(sq, expect=(3,)).guard)
(m == 1 and n == 3) or (m == 3 and n == 1)

```

## No copy

Pass `no_copy=True` to require that no `reshape` or `ravel` in the chain copies its buffer. `requires` then carries a [`Layout`](layouts.md) beside each shape — C-order by default for each input, or the layout given in `Chain(..., layouts=...)` (or directly in `inputs`) — routes view steps (`index` with basic keys, `transpose`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `reshape`, `ravel`) through `shaperules.layout`, and drops every path where `reshape` or `ravel` copies:

```python
>>> flat = Chain(
...     inputs={"x": ("m", "n")},
...     steps=[
...         Step("transpose", Ref("x")),
...         Step("reshape", Ref(0), (-1,)),
...     ],
... )
>>> print(sr.requires(flat).guard)
True
>>> print(sr.requires(flat, no_copy=True).guard)
m <= 1 or n <= 1

```

Every other step makes a new array. Most of NumPy's functions lay it out like their operands (`order="K"`): in C order where every operand is C-contiguous, but `matmul` of a transposed array need not be. `requires` follows such a result in C order only where it knows that the strides of the operands are those of C order, or where the function always gives C order (`dot`, `outer`, `tensordot`, `repeat`, `searchsorted`, `arg_reduce`, `argpartition`, `flatnonzero`). Otherwise, and for `broadcast_to`, `broadcast_arrays`, `argwhere`, `nonzero` and an advanced index after a slice, a later `reshape` or `ravel` of it is left open, unless it is a `reshape` proven to join no two axes, such as `(b, t, k)` to `(b, t, 1, k)`. A new array with at most one axis longer than 1 has no order to give, so `sum(-1)` of a 2-d `matmul` result is in C order whatever its operands are. The strides count also where an operand has no elements: with `y = swapaxes(x, 0, 1)` of 3-d `x`, the sum of `y[..., 0:0]` over its last axis has elements, and NumPy lays them out like `y`, not in C order. So an input with no layout given is taken as a new array, such as `numpy.zeros` makes: for an empty cut of a larger array, give the layout of the cut with `layouts=`.

An advanced index is in C order where the axes it leaves hold a number of elements other than 1. Where they hold one, or there are none, NumPy lays the result out like the index arrays, and `sr.IntArray` does not say how the array of ids is laid out: it may be `ids.T`. So `weights[ids].reshape(-1)` of 1-d `weights` and 2-d `ids` may copy, and so may `table[ids]` where `d` is 1. `requires` gives the sizes at which the order of `ids` does not matter, and leaves the others open:

```python
>>> lookup = Chain(
...     inputs={"table": ("n", "d")},
...     steps=[Step("index", Ref("table"), sr.IntArray(("b", "t"))), Step("reshape", Ref(0), (-1, "d"))],
... )
>>> facts = sr.Facts().at_least("n", 1).at_least("d", 1).at_least("b", 1).at_least("t", 1)
>>> pre = sr.requires(lookup, facts=facts, no_copy=True)
>>> print(pre.guard)
b == 1 or d != 1 or t == 1
>>> pre.complete
False

```

State that `d` is at least 2, and the guard is `True` and complete. An index array with one axis longer than 1 at most, a mask and a list never change the order.

`Step("ravel", Ref(...))` follows NumPy's `np.ravel` in C order, which keeps the buffer only when the array is C-contiguous, whereas `reshape(..., (-1,))` also views a strided 1-d slice:

```python
>>> evens_reshape = Chain(
...     inputs={"x": ("n",)},
...     steps=[
...         Step("index", Ref("x"), slice(None, None, 2)),
...         Step("reshape", Ref(0), (-1,)),
...     ],
... )
>>> evens_ravel = Chain(
...     inputs={"x": ("n",)},
...     steps=[
...         Step("index", Ref("x"), slice(None, None, 2)),
...         Step("ravel", Ref(0)),
...     ],
... )
>>> print(sr.requires(evens_reshape, no_copy=True).guard)
True
>>> print(sr.requires(evens_ravel, no_copy=True).guard)
(n+1)//2 == 0 or (n+1)//2 == 1

```

Pass non-default input layouts with `layouts=`, or directly as `Layout` values in `inputs`:

```python
>>> from shaperules import layout
>>> f_flat = Chain(
...     inputs={"x": ("m", "n")},
...     layouts={"x": layout.f_order(("m", "n"))},
...     steps=[Step("ravel", Ref("x"))],
... )
>>> print(sr.requires(f_flat, no_copy=True).guard)
m == 0 or m == 1 or n == 0 or n == 1

```

NumPy gives a scalar, not an array with no axes, for some results with no axes. A scalar has no buffer to keep, so `requires` drops every path where `reshape` or `ravel` takes one. What NumPy gives where a result has no axes:

- A scalar: `matmul`, `dot`, `inner` and `vecdot`, as in `x @ x` of a 1-d `x`; the reductions, but for those below; `clip` and `searchsorted`; and an index that takes every axis with an integer and has no `...`, as in `x[0]` of a 1-d `x`.
- What the operand is, a scalar or an array: `transpose`, `squeeze`, `moveaxis`, `swapaxes`, and `diff` with `n=0`.
- A scalar or an array, so that a later `reshape` or `ravel` is left open: `broadcast`, which stands for `x + y`, a scalar, and for the shape alone; `function_shape`; and `median`, `nanmedian`, `quantile`, `percentile`, `nanquantile` and `nanpercentile` with `keepdims=True`, which give an array in NumPy 2.5. `reduce` with `keepdims=True` may stand for `median`, so it is left open too, unless `needs_elements=True`.
- An array: every other rule, such as `where`, `tensordot`, and an index with `...`, as in `x[0, ...]`. `expand_dims` of a scalar is a new array.

Layouts model NumPy's memory views alone; calling `sr.library("jax").requires(..., no_copy=True)` or `sr.library("torch").requires(..., no_copy=True)` raises `ValueError`.

## Open paths and the path cap

A path stops and enters `open` in five situations:

- A step answers `Unknown` without `cases` (for example, `reshape` with a symbolic divisor such as `("m", -1)`, an operand holding `ANY`, or a run of axes `*B`).
- A condition of a step, or of `expect`, depends on the length of an unnamed `Mask(shape)` in the chain, which nobody knows before the chain runs. Naming the length (`Mask(shape, length="k")`) makes `k` an input name so the path stays closed, and so does a fact that fixes the length to an integer, to another name or to a formula. A size of your own from `sr.fresh`, such as the target of a `reshape`, is a name like any other: the guard holds it.
- A step produces more than `max_paths` live paths (`256` by default; accepts `1` to `1,024`, `chains.MAX_PATHS`): the pass stops and opens the paths entering that step with the reason `"too many cases"`.
- The conditions of the live paths together hold more than 65,536 comparisons (256 for each of `max_paths`, so a `max_paths` above 256 raises it): the pass stops in the same way, with the reason `"too many comparisons"`. A stack of layers `x @ w + b` stays far below this, since a long condition that several paths share is written once: 16 layers hold about 200. A stack of `x + (x @ w + b)` grows with the square of the layers, and 12 layers hold about 3,000. A stack of `(x @ w + b) + x` in which every size has a name of its own reaches it at 8 layers.
- With `no_copy=True`, a `reshape` or another view has too many cases: the reason is `"too many layout cases"`. Whether NumPy keeps the buffer depends on which axes are 0 or 1 and on which products of sizes are equal. The search for one view's cases stops after 256 steps, and one walk shares a budget of 3,072 work units across all its views (1 unit per search step or expanded case and 4 per Z3 question, charged before cache lookup so results stay deterministic). `max_paths` does not change either limit. Fewer names in the shapes help, and facts that rule out 0 and 1 prune branches early.

```python
>>> open_chain = Chain(
...     inputs={"x": ("n", "k")},
...     steps=[
...         Step("index", Ref("x"), 0),
...         Step("reshape", Ref(0), ("m", -1)),
...     ],
... )
>>> out = sr.requires(open_chain)
>>> out.complete
False
>>> print(out.guard, "|", out.necessary)
False | n >= 1
>>> out.open[0].step, out.open[0].reason
(1, 'reshape: k elements must divide by m')

```

Even when `complete` is False, `necessary` still tells the caller that `n >= 1` is required before step 1 can even run.

## Under another library

`requires` is on every [`Dialect`](torch.md), so `sr.library("jax").requires` and `sr.library("torch").requires` ask each step through that library's rules, bug guards and [limits](clients.md#library-limits). The limits hold each case of an `Unknown` too, and each view under `no_copy=True`: with `sr.library("numpy", max_axes=32)`, an `expand_dims` on a 32-axis array has the guard `False`. A size that is a formula is held to `max_size` by its least value, so a complete guard may hold where a formula passes `max_size`. A rule the library does not hold answers `Unknown` without cases and opens the path at that step.

```python
>>> idx = Chain(inputs={"x": ("n", 4)}, steps=[Step("index", Ref("x"), 5)])
>>> print(sr.requires(idx).guard)
n >= 6
>>> print(sr.library("jax").requires(idx).guard)
n >= 1
>>> sq_axis = Chain(inputs={"x": ("n", 3)}, steps=[Step("squeeze", Ref("x"), 0)])
>>> print(sr.requires(sq_axis).guard)
n == 1
>>> print(sr.library("torch").requires(sq_axis).guard)
True

```

## Reading a signature from a guard

A client that infers shape annotations for unannotated code gives each parameter axis a fresh name and asks for the parts of the guard rather than its text. `Precondition.parts()` returns a `GuardParts` holding the parts common to every path, and `Path.parts()` returns the parts of one path:

- `same`: equivalence classes of names that must have one size (such as `x1 == w0`).
- `solved`: names written as an integer or formula of other names (such as `b -> 2*c`).
- `bounds`: bounds (`n >= 1`, `k <= n`) as `Facts`.
- `divides`: positive divisibility checks (`a % 4 == 0`).
- `other`: everything else (`or`, `!=`, negated divisibility, comparisons of formulas that do not solve for one name).

`same` and `solved` are what a signature uses; `bounds`, `divides` and `other` are what an annotation cannot say. Under `generic=True`, `parts(generic=True)` drops each part of an `"or"` that pins a name to 0 or 1, the reading `Unknown.likely` takes, so `b0 == 1 or b0 == w1` reads as `b0 == w1`. That is a reading, not a proof: the rebuilt condition agrees with the guard wherever no name is 0 or 1.

```python
>>> mlp = Chain(
...     inputs={"x": ("x0", "x1"), "w": ("w0", "w1"), "bias": ("b0",)},
...     steps=[
...         Step("matmul", Ref("x"), Ref("w")),
...         Step("broadcast", Ref(0), Ref("bias")),
...         Step("reduce_shape", "max", Ref(1), axis=-1),
...     ],
... )
>>> inferred = sr.requires(mlp)
>>> [sorted(group) for group in inferred.parts().same]
[['w0', 'x1']]
>>> generic = inferred.paths[0].parts(generic=True)
>>> [sorted(group) for group in generic.same]
[['b0', 'w1'], ['w0', 'x1']]
>>> generic.bounds
Facts(w1 >= 2)
>>> print(generic.other)
True

```

From `generic.same`, a client unifies `x1` with `w0` and `b0` with `w1` to read the signature `x: (x0, w0), w: (w0, w1), bias: (w1,) -> (x0,)`, with `w1 >= 2` left as a runtime check or note.

## Next

- [The three answers](answers.md#the-cases): how a single rule writes its `Unknown.cases`.
- [Repairs](repairs.md): finding small edits that make a single call succeed.
- [API reference](../reference/api.md#preconditions-of-a-chain): `requires`, `Chain`, `Step`, `Ref`, `Precondition`, `Path`, `Open` and `GuardParts`.
- [Cases and preconditions](../internals/cases-and-requires.md#part-2-preconditions-of-a-chain): how the forward pass works, how layouts and `GuardParts` fit in, and how it is checked.

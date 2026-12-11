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
(d == e and h >= 2 and (g == 1 or g == h)) or (d == e and g >= 1 and h == 1)
>>> pre.complete
True

```

`h == 1` is a path of its own: there `bias`'s `g` stretches over `h`, so `max` over the last axis needs `g >= 1` rather than `h >= 1`. Where `pre.complete` is True, `pre.guard` is exact: evaluated as Python with sizes for the names, it is True if and only if NumPy runs every step of the chain without raising.

A `Chain` holds `inputs`, a mapping from input names to shapes, and `steps`, a sequence of `Step` calls. Each `Step` takes the shape rule's name as a string followed by the positional and keyword arguments that rule takes, with `Ref("name")` for an input and `Ref(i)` for the result of an earlier step (0-based). A `Ref` may appear inside a list or tuple, as in `Step("concatenate", [Ref("a"), Ref(0)], axis=1)`, and a plain shape such as `(3, 1)` is a constant operand.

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
(d == e and h >= 2 and (g == 1 or g == h)) or (d == e and g >= 1 and h == 1) -> (n,)

```

A client that emits a runtime check to reject bad calls raises when `necessary` fails, so it never rejects a call that would succeed. A client that needs a proof that a call will run uses `guard`.

## Facts and expected shapes

Pass `facts=` to state what is already known about the names; `requires` narrows every step and the guard by them. Bound conditions learned from earlier steps are also passed as facts to later steps automatically:

```python
>>> sr.requires(chain, facts=sr.Facts().at_least("h", 2)).guard
AllOf(parts=(...))
>>> print(sr.requires(chain, facts=sr.Facts().at_least("h", 2)).guard)
d == e and (g == 1 or g == h)

```

Pass `expect=` to require the last step's shape to equal a given shape. Paths of another rank are dropped, and paths of the same rank gain an equality per axis (`sr.ANY` matches any size at its axis):

```python
>>> sq = Chain(inputs={"x": ("n", "m")}, steps=[Step("squeeze", Ref("x"))])
>>> print(sr.requires(sq, expect=(3,)).guard)
(m == 3 and n == 1) or (n == 3 and m == 1)

```

## Open paths and the path cap

A path stops and enters `open` in three situations:

- A step answers `Unknown` without `cases` (for example, `reshape` with a symbolic divisor such as `("m", -1)`, an operand holding `ANY`, or a run of axes `*B`).
- A step's condition depends on a fresh size minted by an unnamed `Mask(shape)`; naming the length (`Mask(shape, length="k")`) makes `k` an input name so the path stays closed.
- A step produces more than `max_paths` live paths (256 by default): the pass stops and opens the paths entering that step with the reason `"too many cases"`.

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

`requires` is on every [`Dialect`](torch.md), so `sr.library("jax").requires` and `sr.library("torch").requires` ask each step through that library's rules, bug guards and limits. A rule the library does not hold answers `Unknown` without cases and opens the path at that step.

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

## Next

- [The three answers](answers.md#the-cases): how a single rule writes its `Unknown.cases`.
- [Repairs](repairs.md): finding small edits that make a single call succeed.
- [API reference](../reference/api.md#preconditions-of-a-chain): `requires`, `Chain`, `Step`, `Ref`, `Precondition`, `Path` and `Open`.
- [Preconditions of a chain: design](../internals/requires.md): how the forward pass works, what it costs, and what follows.

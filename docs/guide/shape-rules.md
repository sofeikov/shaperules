# Shape rules

A shape rule takes the shapes of the operands of one NumPy operation and answers with the shape of its result. This page goes through every hand-written rule, with the NumPy function it stands for, what it refuses and where it answers `Unknown`. Use the table to jump to a rule.

A function with no rule here can get one found from its calls, which `function_shape` answers from: see [Found rules](found-rules.md). The same rules answer for JAX and torch through [`sr.library`](jax.md), and the element type of each result is on [Element types](dtypes.md).

| Rule | NumPy |
|---|---|
| [`broadcast`](#broadcast) | `np.broadcast_shapes`, the shape of any element-wise operation |
| [`broadcast_pair`](#one-axis-at-a-time) | One axis of a broadcast |
| [`match_pair`](#one-axis-at-a-time) | Two sizes that must be equal, with no stretching |
| [`matmul`](#matmul) | `a @ b`, `np.matmul` |
| [`dot`](#dot) | `np.dot` |
| [`inner`, `outer`](#inner-and-outer) | `np.inner`, `np.outer` |
| [`tensordot`](#tensordot) | `np.tensordot` |
| [`vecdot`](#vecdot) | `np.vecdot` |
| [`reduce`](#reduce) | `np.sum`, `np.prod`, `np.any`, `np.all`, `np.max`, `np.min` |
| [`reduce_shape`](#reduce_shape) | 31 reductions by name: `np.sum`, `np.nanmax`, `np.median`, `np.average`, `np.argmax` and the others |
| [`arg_reduce`](#arg_reduce) | `np.argmax`, `np.argmin` |
| [`cumulative`](#cumulative) | `np.cumsum`, `np.cumprod` |
| [`transpose`](#transpose) | `a.T`, `np.transpose` |
| [`swapaxes`](#swapaxes-and-moveaxis) | `np.swapaxes` |
| [`moveaxis`](#swapaxes-and-moveaxis) | `np.moveaxis` |
| [`squeeze`](#squeeze) | `np.squeeze` |
| [`expand_dims`](#expand_dims) | `np.expand_dims` |
| [`reshape`](#reshape) | `np.reshape` |
| [`concatenate`](#concatenate) | `np.concatenate` |
| [`stack`](#stack) | `np.stack` |
| [`hstack`, `vstack`, `dstack`, `column_stack`](#hstack-vstack-dstack-column_stack) | `np.hstack`, `np.vstack`, `np.dstack`, `np.column_stack` |
| [`broadcast_to`, `broadcast_arrays`](#broadcast_to-and-broadcast_arrays) | `np.broadcast_to`, `np.broadcast_arrays` |
| [`where`, `clip`](#where-and-clip) | `np.where(c, x, y)`, `np.clip` |
| [`like`](#like) | `np.zeros_like`, `np.ones_like`, `np.empty_like`, `np.full_like` |
| [`pad`](#pad) | `np.pad` |
| [`diff`](#diff) | `np.diff` |
| [`tile`, `repeat`](#tile-and-repeat) | `np.tile`, `np.repeat` |
| [`searchsorted`](#searchsorted) | `np.searchsorted` |
| [`partition`, `argpartition`](#partition-and-argpartition) | `np.partition`, `np.argpartition` |
| [`index`](#index) | `a[key]`, with integers, slices, `None`, `...`, arrays and masks |
| [`slice_length`](#slice_length) | The length of one sliced axis |
| [`nonzero`, `flatnonzero`, `argwhere`](#nonzero-flatnonzero-argwhere) | `np.nonzero`, `np.flatnonzero`, `np.argwhere` |

Every rule accepts a shape as a tuple or list of sizes, or as one string such as `"batch, n, 3"`. Every rule returns one of [the three answers](answers.md), and takes what the caller knows about the names as [`facts=`](facts.md). A shape may hold a run of axes of unknown length, `"*B, n, 3"`, which some of the rules take: see [Runs of axes](runs.md).

!!! note "Supported arguments and refusals"

    Each argument is first checked for its form: [Supported arguments](../reference/arguments.md) lists the forms, and any other raises `sr.UnsupportedArgument`. Control arguments in those forms:

    - Control integers are plain Python `int` or signed / small unsigned NumPy integer scalars (`np.int8`–`np.int64`, `np.uint8`–`np.uint32`), bounded to `[-1024, 1024]` for axes, `diff`'s `n` and `tensordot`'s count, `[0, 32]` for `rank`, `[-10**15, 10**15]` for sizes and shapes, and `[-10**9, 10**9]` for counts, widths, `kth`, slice bounds and index items. Input shapes, axis sequences, `Mask`/`IntArray` shapes and index-key tuples are capped at 32 items. Values outside those ranges or caps, `np.uint64`, `np.bool_`, `IntEnum`, `__index__` objects and NumPy arrays raise `sr.UnsupportedArgument`.
    - Several axes of a reduction (`reduce` and `reduce_shape`) under NumPy and JAX are a `tuple` (a `list` raises `sr.UnsupportedArgument`); torch also accepts a `list`.
    - A Python `bool` is not an integer, but a Python `bool` in an index key is a mask, as in NumPy. Boolean flags such as `keepdims` take only a Python `bool` (`True` or `False`).
    - Lists inside an index key are non-empty, flat and homogeneous: all plain Python `int`s in `[-10**9, 10**9]` or all plain Python `bool`s. Nested or empty lists, ragged `pad_width` sequences and mixed int/bool lists raise `sr.UnsupportedArgument`.

    [Refusals](../reference/refusals.md) gives each refusal `kind` and exception. On a call with one fault, `refusal.raises` matches the exception the library raises; on a call with two or more faults at once, the rule returns `Refused` for one of them without promising which fault the library checks first. torch and JAX additionally narrow a few forms where their functions take fewer ([Supported arguments](../reference/arguments.md#under-torch-and-jax)).

The examples print symbolic shapes with a small helper:

```python
>>> import shaperules as sr

>>> def text(answer):
...     """The proven shape of an answer, the way NumPy prints a shape."""
...     return sr.fmt_shape(answer.unwrap())

```

## Broadcasting

Broadcasting is NumPy's rule for combining arrays of different shapes element by element. The shapes are lined up at their last axis. A missing leading axis counts as size 1. Along each axis the sizes that are not 1 must agree, and that size is the size of the result.

### broadcast

[`broadcast(*shapes)`][shaperules.elementwise.broadcast] is `np.broadcast_shapes`. It takes any number of shapes.

```python
>>> sr.broadcast((8, 1, 3), (5, 3))
Known(value=(8, 5, 3))
>>> sr.broadcast((3, 1), (1, 4), (5, 1, 1))
Known(value=(5, 3, 4))
>>> text(sr.broadcast(("batch", 1, 3), ("n", 3)))
'(batch, n, 3)'
>>> sr.broadcast()
Known(value=())

```

A refusal names the axis the shapes disagree at, counted from the end:

```python
>>> print(sr.broadcast((3, 4), (5,)).refusal.message)
shapes (3, 4) (5,) do not broadcast: they disagree at axis -1

```

With names, the answer depends on what can be proven about the sizes of each axis. A size of 1 stretches, so the rule has to consider that a name might be 1.

| Sizes on one axis | Answer | Why |
|---|---|---|
| `n` and `n` | `Known`, `n` | The same name is the same size. |
| `n` and `1` | `Known`, `n` | A 1 stretches to anything. |
| `n + 2` and `n + 3` | `Refused` | Never equal, and neither can be 1. |
| `2*n` and `3` | `Refused` | `2*n` is never 3 and never 1. |
| `n` and `3` | `Unknown`, likely `3` | Valid when `n` is 3 or 1. The result is 3 both times. |
| `n` and `m` | `Unknown`, no likely reading | Valid when they are equal or one of them is 1. |
| `n` and `n - 1` | `Unknown`, likely `Refused` | Never equal. Valid only when `n` is 1 or 2. |

### One axis at a time

[`broadcast_pair(a, b)`][shaperules.elementwise.broadcast_pair] is the rule for a single axis: the size two sizes broadcast to. The rows of the table above are calls to it.

```python
>>> sr.broadcast_pair("n", 1) == sr.Known(sr.dim("n"))
True
>>> sr.broadcast_pair("n + 2", "n + 3").refusal.message
'sizes n+2 and n+3 do not broadcast'
>>> sr.broadcast_pair("n", 3)
Unknown(reason='sizes must be equal or 1: n and 3', likely=Known(value=3))
>>> sr.broadcast_pair("n", "m")
Unknown(reason='sizes must be equal or 1: n and m', likely=None)
>>> sr.broadcast_pair("n", "n - 1").likely.refusal.kind
'broadcast'

```

[`match_pair(a, b)`][shaperules.elementwise.match_pair] is for the places where NumPy does not stretch a 1: the inner sizes of a matrix product, and the axes of a concatenation that are not the one joined. The two sizes must be equal.

```python
>>> sr.match_pair("n", "n") == sr.Known(sr.dim("n"))
True
>>> sr.match_pair(3, 1).refusal.message
'sizes 3 and 1 differ'
>>> sr.match_pair("n", 3)
Unknown(reason='sizes must be equal: n and 3', likely=Known(value=3))

```

These two are the building blocks for a client that writes a rule shaperules does not have.

## matmul

[`matmul(a, b)`][shaperules.elementwise.matmul] is the shape of `a @ b`. The last axis of `a` must equal the last-but-one axis of `b`, with no stretching of a 1. The axes before the last two broadcast.

```python
>>> text(sr.matmul(("batch", "n", 64), (64, 10)))
'(batch, n, 10)'
>>> text(sr.matmul(("batch", 1, "n", "k"), (8, "k", "m")))
'(batch, 8, n, m)'

```

An operand with one axis is a row vector on the left and a column vector on the right, and its axis is dropped from the result:

```python
>>> sr.matmul(("n",), ("n",))
Known(value=())
>>> sr.matmul((3, "n"), ("n",))
Known(value=(3,))
>>> sr.matmul(("n",), ("n", 5))
Known(value=(5,))

```

There are three refusals. NumPy raises `ValueError` for each.

```python
>>> sr.matmul((2, 3), (4, 5)).refusal.kind
'matmul-core'
>>> sr.matmul((2, 3, "n"), (4, "n", 5)).refusal.kind
'matmul-batch'
>>> sr.matmul((), ("n", 5)).refusal.kind
'matmul-scalar'

```

When the inner sizes are two different names the answer is `Unknown`. The shape of the result does not involve them, so where one is an integer the likely reading is still complete. Where they fit only when a name is 0 or 1, as 1 and `n` do, the likely reading is the refusal:

```python
>>> sr.matmul((2, "n"), ("m", 5)).reason
'the inner sizes of the product must be equal: n and m'
>>> sr.matmul((2, 3), ("n", 5)).likely
Known(value=(2, 5))
>>> sr.matmul((2, 1), ("n", 5)).likely.refusal.kind
'matmul-core'

```

## Other products

The element type of every product, `matmul` included, is [`product_dtype`](dtypes.md#product_dtype).

### dot

[`dot(a, b)`][shaperules.products.dot] is the shape of `np.dot`. It sums over the last axis of `a` and the last-but-one of `b`, and keeps every other axis, those of `a` first. Nothing broadcasts:

```python
>>> text(sr.dot(("batch", "n", 64), (5, 64, 10)))
'(batch, n, 5, 10)'
>>> text(sr.dot((3, "n"), ("n",)))
'(3,)'

```

For operands of two axes or fewer it agrees with `matmul`. It differs for three or more, where `matmul` broadcasts the leading axes, and for an operand with no axes, which `dot` multiplies and `matmul` refuses:

```python
>>> sr.matmul((2, 3, 4), (5, 4, 6)).refusal.kind
'matmul-batch'
>>> sr.dot((), ("n", 4)) == sr.Known(sr.shape("n", 4))
True
>>> sr.dot((2, 3), (4,)).refusal.kind
'dot-core'

```

### inner and outer

[`inner(a, b)`][shaperules.products.inner] sums over the last axis of each operand. [`outer(a, b)`][shaperules.products.outer] flattens both, so its result has two axes, and is never refused:

```python
>>> text(sr.inner((2, "n"), (4, 5, "n")))
'(2, 4, 5)'
>>> text(sr.outer((2, "n"), ("m",)))
'(2*n, m)'

```

An operand with a run of axes has a number of elements that is a product over the run's sizes, which is no size shaperules writes. The answer is then `Unknown`, most likely two axes with `ANY` for that operand's:

```python
>>> text(sr.outer(("*B", 3), (4,)).likely)
'(?, 4)'

```

### tensordot

[`tensordot(a, b, axes)`][shaperules.products.tensordot] sums over pairs of axes. `axes` is a count `n`, for the last `n` axes of `a` and the first `n` of `b`, or a pair of lists of axes. The result has the other axes of `a`, then those of `b`:

```python
>>> text(sr.tensordot(("i", "j", "k"), ("j", "k", "l")))
'(i, l)'
>>> text(sr.tensordot((2, "n", "m"), ("m", "n", 5), ([1, 2], [1, 0])))
'(2, 5)'
>>> sr.tensordot((2, 3), (4, 5), 1).refusal.kind
'tensordot-size'
>>> sr.tensordot((2, 3), (3, 4), ([1, 1], [0, 0])).refusal.kind
'tensordot-axes'

```

The pairs are taken together. A name summed against two sizes must be both, which no value is, so NumPy raises whatever it is:

```python
>>> sr.tensordot(("n", "n"), (2, 3), 2).refusal.message
'tensordot: shapes (n, n) and (2, 3) differ at axes -1 and 1, which are summed, once the other summed sizes make n = 2'

```

An axis out of range raises `IndexError` in NumPy, not `AxisError`, and the refusal says so.

### vecdot

[`vecdot(a, b, axis=-1)`][shaperules.products.vecdot] is the dot product of vectors along `axis`. The two sizes there must be equal, and the other axes broadcast:

```python
>>> text(sr.vecdot(("batch", 1, 3), ("n", 3)))
'(batch, n)'
>>> sr.vecdot((), (3,)).refusal.kind
'vecdot-scalar'

```

## Reductions

### reduce

[`reduce(shape, axis=None, keepdims=False)`][shaperules.axes.reduce] is the shape of a reduction, a function that combines the elements along one or more axes into one: `np.sum`, `np.prod`, `np.any`, `np.all`. The axes reduced are removed, or kept with size 1 under `keepdims=True`. `axis` is one axis, a tuple of axes, or `None` for all of them. A negative axis counts from the end.

```python
>>> text(sr.reduce(("batch", "n", 3), axis=1))
'(batch, 3)'
>>> text(sr.reduce(("batch", "n", 3), axis=-1))
'(batch, n)'
>>> text(sr.reduce(("batch", "n", 3), axis=(0, 2)))
'(n,)'
>>> text(sr.reduce(("batch", "n", 3), axis=1, keepdims=True))
'(batch, 1, 3)'
>>> sr.reduce(("batch", "n", 3))
Known(value=())

```

An axis out of range is an `AxisError` in NumPy, and an axis named twice is a `ValueError`:

```python
>>> sr.reduce((4, 5), axis=2).refusal.kind
'axis-out-of-range'
>>> sr.reduce((4, 5), axis=(0, 0)).refusal.kind
'axis-repeated'

```

`np.max`, `np.min` and `np.ptp` have no value for an empty input. NumPy raises `ValueError` when the axes they reduce hold no element. Pass `needs_elements=True` for these:

```python
>>> sr.reduce((0, 3), axis=0, needs_elements=True).refusal.kind
'reduce-empty'
>>> sr.reduce((0, 3), axis=1, needs_elements=True)
Known(value=(0,))
>>> text(sr.reduce(("batch", "n + 1"), axis=1, needs_elements=True))
'(batch,)'

```

The second call reduces the axis of size 3, which holds elements, so NumPy returns an empty result without complaint. In the third, `n + 1` is at least 1 whatever `n` is. A plain `n` may be 0, so the answer is `Unknown` with the shape as its likely reading:

```python
>>> answer = sr.reduce(("batch", "n"), axis=1, needs_elements=True)
>>> answer.reason
'the reduction needs an element: n must not be 0'
>>> sr.fmt_shape(answer.likely.value)
'(batch,)'

```

For an array with no axes, `reduce` follows `np.sum` and `np.max`: a single axis of 0 or -1 is accepted and names nothing, and the same axis inside a tuple is out of range. `np.mean`, `np.std`, `np.var`, `np.median`, `np.average`, `np.nanmedian` and the quantiles differ from `np.sum` on this one point and raise `AxisError` for a single axis of 0 or -1 as well; `reduce_shape` refuses it for each by its name. Pass `scalar_axis=False` to `reduce` for those:

```python
>>> sr.reduce((), axis=0)
Known(value=())
>>> sr.reduce((), axis=0, scalar_axis=False).refusal.raises
'AxisError'

```

For every other input their shapes are the ones `reduce` gives either way.

### reduce_shape

[`reduce_shape(name, shape, axis=None, keepdims=False)`][shaperules.axes.reduce_shape] is the shape of a reduction by the name NumPy gives it. It knows which reductions need an element, which refuse `axis=0` for an array with no axes and which take one axis only, so the caller passes no flags. The shape assumes an element type the reduction accepts: `np.ptp` of a `bool` array and `np.quantile` of a `bool` or complex array raise `TypeError` whatever the shape. [`reduce_dtype`](dtypes.md#reduce_dtype) checks the 16 reductions it covers, including `ptp`; it does not cover `quantile` and returns `Unknown` for it.

```python
>>> sr.reduce_shape("sum", (0, 3), axis=0)
Known(value=(3,))
>>> sr.reduce_shape("max", (0, 3), axis=0).refusal.kind
'reduce-empty'
>>> sr.reduce_shape("sum", (), axis=0)
Known(value=())
>>> sr.reduce_shape("median", (), axis=0).refusal.raises
'AxisError'
>>> sr.reduce_shape("argmax", (4, 5), axis=(0, 1)).refusal.raises
'TypeError'

```

`reduce_shape_names()` lists the names it knows:

```python
>>> len(sr.reduce_shape_names())
31
>>> [name for name in sr.reduce_shape_names() if name.startswith("nan")]
['nanargmax', 'nanargmin', 'nanmax', 'nanmean', 'nanmedian', 'nanmin', 'nanpercentile', 'nanprod', 'nanquantile', 'nanstd', 'nansum', 'nanvar']

```

`quantile`, `percentile`, `nanquantile` and `nanpercentile` are read for one quantile, `q` a number. `np.quantile` and `np.percentile` raise `IndexError` for an empty reduction, where `np.max` raises `ValueError`:

```python
>>> sr.reduce_shape("quantile", (0, 3), axis=0).refusal.raises
'IndexError'
>>> sr.reduce_shape("nanquantile", (0, 3), axis=0)
Known(value=(3,))

```

Some of the names have a case of their own.

`np.average` divides by the number of results, so a result with no elements is a `ZeroDivisionError`:

```python
>>> sr.reduce_shape("average", (0, 3), axis=1).refusal.raises
'ZeroDivisionError'
>>> sr.reduce_shape("mean", (0, 3), axis=1)
Known(value=(0,))

```

`np.nanmean`, `np.nanstd` and `np.nanvar` accept `axis=0` on an array with no axes when it holds floats. For an array of integers, which holds no NaN, NumPy calls `np.mean`, `np.std` or `np.var`, and those raise. The shape does not say which, so the answer is `Unknown`:

```python
>>> answer = sr.reduce_shape("nanmean", (), axis=0)
>>> answer.reason
'nanmean of an array with no axes takes axis=0 for a float array and raises AxisError for an integer one'
>>> answer.likely
Known(value=())

```

`np.median`, `np.quantile` and `np.percentile` over several axes, or over none, raise `ValueError` in NumPy 2.1 to 2.4 when an axis that stays has size 0, and return the empty result in NumPy 2.5. The answer is `Unknown`, and the likely reading is the newer one:

```python
>>> sr.reduce_shape("median", (0, 3), axis=())
Unknown(reason='median over several axes or none, with an empty axis kept, is a ValueError before NumPy 2.5', likely=Known(value=(0, 3)))
>>> sr.reduce_shape("median", (2, 3), axis=())
Known(value=(2, 3))

```

A name that is not in the list gets `Unknown`.

### arg_reduce

[`arg_reduce(shape, axis=None, keepdims=False)`][shaperules.axes.arg_reduce] is the shape of `np.argmax` and `np.argmin`. It takes one axis or `None`, never a tuple, and it needs an element to find.

```python
>>> sr.arg_reduce((4, 5), axis=1)
Known(value=(4,))
>>> sr.arg_reduce((4, 5))
Known(value=())
>>> sr.arg_reduce((4, 5), axis=0, keepdims=True)
Known(value=(1, 5))
>>> sr.arg_reduce((4, 0), axis=1).refusal.kind
'reduce-empty'
>>> sr.arg_reduce((4, 5), axis=(0, 1)).refusal.raises
'TypeError'

```

### cumulative

[`cumulative(shape, axis=None)`][shaperules.axes.cumulative] is the shape of a running total, `np.cumsum` or `np.cumprod`. With an axis the shape is unchanged. With `axis=None` NumPy flattens the array first, so the result has one axis holding every element.

```python
>>> text(sr.cumulative(("batch", "n"), axis=1))
'(batch, n)'
>>> text(sr.cumulative(("batch", "n")))
'(batch*n,)'

```

## Reordering axes

### transpose

[`transpose(shape, axes=None)`][shaperules.axes.transpose] is `a.T` and `np.transpose`. With no `axes` the order is reversed. With `axes`, each entry names the old axis that goes to that place.

```python
>>> text(sr.transpose(("batch", "n", 3)))
'(3, n, batch)'
>>> text(sr.transpose(("batch", "n", 3), (0, 2, 1)))
'(batch, 3, n)'
>>> sr.transpose(("batch", "n", 3), (0, 1)).refusal.kind
'transpose-count'
>>> sr.transpose(("batch", "n", 3), (0, 1, 1)).refusal.kind
'axis-repeated'

```

### swapaxes and moveaxis

[`swapaxes(shape, axis1, axis2)`][shaperules.axes.swapaxes] exchanges two axes. [`moveaxis(shape, source, destination)`][shaperules.axes.moveaxis] moves one axis or several to new places and keeps the others in order.

```python
>>> text(sr.swapaxes(("batch", "n", 3), 1, 2))
'(batch, 3, n)'
>>> text(sr.moveaxis(("batch", "h", "w", "c"), -1, 1))
'(batch, c, h, w)'
>>> text(sr.moveaxis(("a", "b", "c", "d"), (0, 1), (-1, -2)))
'(c, d, b, a)'
>>> sr.moveaxis(("batch", "h", "w", "c"), (0, 1), 1).refusal.kind
'moveaxis-count'

```

When a call has more than one fault—such as an axis named twice alongside another out of range—the rule returns `Refused` for one of them; the contract promises the exact refusal and exception on single-fault calls, not which of two faults a library raises first:

```python
>>> sr.moveaxis((2, 3, 4), (0, 0, 5), (0, 1, 2)).refusal.kind
'axis-out-of-range'
>>> sr.moveaxis((2, 3, 4), (0, 0), (1, 5)).refusal.kind
'axis-repeated'
>>> sr.reduce((3, 4), axis=(0, 0, 5)).refusal.kind
'axis-out-of-range'
>>> sr.transpose((2, 3, 4), (0, 0, 5)).refusal.kind
'axis-repeated'

```

For a shape without a run of axes these three rules never answer `Unknown`: their result depends only on the number of axes, not on any size. A shape with a run, such as `(*B, n)`, is another matter: `transpose` would reorder the run itself, which has no spelling, so it answers `Unknown`, and `swapaxes` and `moveaxis` answer `Unknown` where an axis they name falls in the run or moves with its length (see [Runs of axes](runs.md)).

## Adding and removing axes

### squeeze

[`squeeze(shape, axis=None)`][shaperules.axes.squeeze] is `np.squeeze`. With no `axis` it removes every axis of size 1.

```python
>>> sr.squeeze((1, 3, 1))
Known(value=(3,))
>>> text(sr.squeeze((1, "n + 2", 1)))
'(n+2,)'

```

`n + 2` is never 1, so that axis stays. A plain `n` may be 1, and then the number of axes of the result depends on `n`. The answer is `Unknown`, and the likely reading keeps the axis:

```python
>>> answer = sr.squeeze((1, "n", 3))
>>> answer.reason
'an axis is removed only when its size is 1: n'
>>> sr.fmt_shape(answer.likely.value)
'(n, 3)'

```

With `axis`, each axis named must have size 1. A size that is 1 only where a name is, as `n` is, is likely refused; `n - 1` is 1 at `n = 2`, and is likely removed:

```python
>>> sr.squeeze((1, 3), axis=0)
Known(value=(3,))
>>> print(sr.squeeze((1, 3), axis=1).refusal.message)
squeeze: axis 1 of (1, 3) has size 3, not 1
>>> sr.squeeze(("n", 3), axis=0).likely.refusal.kind
'squeeze-size'
>>> sr.squeeze(("n - 1", 3), axis=0)
Unknown(reason='squeeze: n-1 must be 1', likely=Known(value=(3,)))

```

### expand_dims

[`expand_dims(shape, axis)`][shaperules.axes.expand_dims] is `np.expand_dims`. It inserts axes of size 1. The positions are counted in the result.

```python
>>> text(sr.expand_dims(("n", 3), 0))
'(1, n, 3)'
>>> text(sr.expand_dims(("n", 3), -1))
'(n, 3, 1)'
>>> text(sr.expand_dims(("n", 3), (0, -1)))
'(1, n, 3, 1)'

```

## Regrouping elements

### reshape

[`reshape(shape, newshape)`][shaperules.reshaping.reshape] is `np.reshape`. The new shape must hold the same number of elements. One size of the new shape may be `-1`, and the rule works out its value. NumPy reads any negative size so, `-2` too, and so does the rule; torch and JAX refuse a negative size other than `-1`. A size that may be negative, such as `a - 1`, is read both ways, each where its sign holds: as a size where it is not negative, and as `-1` where it is. Where the two answers differ, the answer is `Unknown`, likely the one where it is not negative, and its cases give both:

```python
>>> answer = sr.reshape(("a",), ("a-1",))
>>> answer.likely.refusal.kind
'reshape-size'
>>> answer.cases.at({"a": 0}), answer.cases.at({"a": 3}).refusal.kind
(Known(value=(0,)), 'reshape-size')

```

```python
>>> text(sr.reshape(("batch", 28, 28), ("batch", 784)))
'(batch, 784)'
>>> text(sr.reshape((2, "n"), ("n", 2)))
'(n, 2)'
>>> text(sr.reshape(("batch", "c", "h", "w"), (-1,)))
'(batch*c*h*w,)'
>>> text(sr.reshape(("2*n",), (2, -1)))
'(2, n)'

```

The new shape can be a string as well, or a single size for a result with one axis:

```python
>>> text(sr.reshape("2, n", "-1, 2"))
'(n, 2)'
>>> sr.reshape((2, 3), 6)
Known(value=(6,))

```

A refusal is proven where the element counts can never match:

```python
>>> print(sr.reshape((6,), (4,)).refusal.message)
reshape: cannot reshape (6,) (6 elements) into (4,)
>>> sr.reshape(("2*n + 1",), (2, -1)).refusal.kind
'reshape-size'
>>> sr.reshape((6,), (-1, -1)).refusal.kind
'reshape-two-unknowns'

```

`2*n + 1` is odd whatever `n` is, so it never splits into two rows.

Three cases answer `Unknown`.

The count may or may not divide. The likely reading has `ANY` where the `-1` was:

```python
>>> answer = sr.reshape(("n",), (2, -1))
>>> answer.reason
'reshape: n elements must divide by 2'
>>> sr.fmt_shape(answer.likely.value)
'(2, ?)'

```

The sizes next to the `-1` may be 0. NumPy cannot give `-1` a value when the other sizes multiply to 0, and raises. So flattening everything after a symbolic `batch` is not a proof:

```python
>>> answer = sr.reshape(("batch", "c", "h", "w"), ("batch", -1))
>>> answer.reason
'reshape: batch must not be 0 for -1 to have a value'
>>> sr.fmt_shape(answer.likely.value)
'(batch, c*h*w)'

```

The counts are equal only when a name is 0. The likely reading is then a refusal:

```python
>>> answer = sr.reshape(("2*n",), ("n",))
>>> answer.reason
'reshape: 2*n elements must be n'
>>> answer.likely.refusal.kind
'reshape-size'

```

### concatenate

[`concatenate(shapes, axis=0)`][shaperules.reshaping.concatenate] is `np.concatenate`. The shapes are passed as one list. The sizes along `axis` are added and every other size must be equal across the arrays, with no stretching.

```python
>>> text(sr.concatenate([("n", 3), ("m", 3), (2, 3)]))
'(m+n+2, 3)'
>>> text(sr.concatenate([("n", 3), ("n", "k")], axis=-1))
'(n, k+3)'

```

With `axis=None` NumPy flattens each array first, and the result has one axis:

```python
>>> text(sr.concatenate([("n", 3), ("m",)], axis=None))
'(m+3*n,)'

```

The refusals:

```python
>>> sr.concatenate([("n", 3), ("m", 4)]).refusal.kind
'join-mismatch'
>>> sr.concatenate([("n", 3), ("m",)]).refusal.kind
'join-rank'
>>> sr.concatenate([(), ()]).refusal.kind
'join-scalar'
>>> sr.concatenate([]).refusal.kind
'join-empty'

```

When a call has more than one fault—such as an out-of-range axis alongside a rank mismatch—the rule returns `Refused` for one of them (single-fault calls match NumPy's exception; multi-fault ordering is not part of the contract):

```python
>>> sr.concatenate([(3,), (3, 4)], 5).refusal.kind
'axis-out-of-range'
>>> sr.concatenate([(3,), ()]).refusal.kind
'join-rank'
>>> sr.concatenate([(2, 3), (2, 4), (2,)]).refusal.axis
1

```

### stack

[`stack(shapes, axis=0)`][shaperules.reshaping.stack] is `np.stack`. All the arrays must have one shape. The result has a new axis whose size is the number of arrays, at position `axis` counted in the result.

```python
>>> text(sr.stack([("n", 3)] * 4))
'(4, n, 3)'
>>> text(sr.stack([("n", 3)] * 4, axis=1))
'(n, 4, 3)'
>>> sr.stack([("n", 3), ("n + 1", 3)]).refusal.kind
'stack-mismatch'
>>> sr.stack([("n", 3), ("m", 3)]).reason
'sizes at axis 0 must be equal: n and m'

```

The axes are taken together, as `tensordot` takes the pairs it sums. Each may fit on its own while no value fits them all: here axis 0 needs `m` to be 2 and axis 1 needs it to be 3, so NumPy raises whatever `m` is. `concatenate` and the stacks built on it refuse the same way over the axes they do not join:

```python
>>> sr.stack([("m", 3), (2, "m")]).refusal.message
'stack: all arrays must have one shape: (m, 3) (2, m); they differ at axis 1 once the other axes make m = 2'
>>> sr.concatenate([("a", "m", 3), ("b", 2, "m")]).refusal.kind
'join-mismatch'

```

### hstack, vstack, dstack, column_stack

The stacks give each array enough axes and then concatenate it. `vstack` makes `(n,)` a row `(1, n)` and joins along the first axis. `dstack` makes `(n,)` into `(1, n, 1)` and `(m, n)` into `(m, n, 1)`, and joins along the third. `column_stack` makes `(n,)` a column `(n, 1)` and joins along the second. `hstack` joins arrays of one axis along it, and others along the second. Their refusals are `concatenate`'s.

```python
>>> text(sr.vstack([("n",), (2, "n")]))
'(3, n)'
>>> text(sr.column_stack([("n",), ("n", 2)]))
'(n, 3)'
>>> text(sr.hstack([("n",), (3,)]))
'(n+3,)'
>>> sr.hstack([(2, 3), (2,)]).refusal.kind
'join-rank'

```

## Other functions

### broadcast_to and broadcast_arrays

[`broadcast_to(shape, target)`][shaperules.elementwise.broadcast_to] stretches one array to a target shape. Only the array's sizes stretch: each must equal the target's or be 1. [`broadcast_arrays(*shapes)`][shaperules.elementwise.broadcast_arrays] is the shape every array returned by `np.broadcast_arrays` has, which is `broadcast`'s.

```python
>>> text(sr.broadcast_to((1, "n"), ("m", "n")))
'(m, n)'
>>> sr.broadcast_to((3,), (1,)).refusal.kind
'broadcast-to'
>>> answer = sr.broadcast_to(("n",), ("m",))
>>> answer.reason
'size n at axis -1 must be m or 1'
>>> doubt = answer.doubts[0]
>>> doubt.kind, doubt.axis, [sr.fmt(size) for size in doubt.sizes]
('broadcast-to', -1, ['n', 'm'])

```

As `broadcast` does, an `Unknown` names each axis in doubt with a `Doubt` of the array's size and the target's, and gives the result with a `Doubt` at that axis in `partial`. Its likely reading is the target, or the refusal where the array's size fits only as a 1, the two sizes never being equal, or only where a name is 0 or 1, as `n` against 0 does.

A negative size in the target is refused, and a size that may be negative, such as `n - 1`, answers `Unknown`, likely the answer where it is not, or refused where it is negative wherever no name is 0 or 1 (such as `1 - n`), as `like` does:

```python
>>> sr.broadcast_to((1,), ("n-1",)).reason
'broadcast_to: the size n-1 in (n-1,) may be negative'

```

### where and clip

[`where(condition, x, y)`][shaperules.elementwise.where] and [`clip(a, a_min, a_max)`][shaperules.elementwise.clip] broadcast their operands. A bound of `clip` may be None, and a number is the shape `()`. The element type of both is `result_type`: of `x` and `y` for `where`, and of the array and the bounds given for `clip`.

```python
>>> text(sr.clip(("n", 3), (), None))
'(n, 3)'
>>> text(sr.where(("n", 1), (), ("m",)))
'(n, m)'
>>> sr.result_type("int8", int).value
'int8'

```

### like

[`like(shape, new_shape=None)`][shaperules.functions.like] is the shape of `np.zeros_like` and the other three: the operand's, or `shape=` when it is given. The element type is the operand's, or `dtype=`. A negative size in `shape=` is refused, and a size that may be negative, such as `n - 1`, answers `Unknown`, likely the shape where it is not, or refused where it is negative wherever no name is 0 or 1 (such as `1 - n`).

```python
>>> text(sr.like(("n", 3)))
'(n, 3)'
>>> sr.like(("n", 3), (2, 2))
Known(value=(2, 2))
>>> sr.like((3,), (-1,)).refusal.kind
'negative-size'
>>> sr.like((3,), ("n - 1",)).reason
'like: the size n-1 in (n-1,) may be negative'

```

### pad

[`pad(shape, pad_width, mode="constant")`][shaperules.functions.pad] adds the widths before and after each axis. `pad_width` is read as NumPy reads it: one width for every side, one pair for every axis, or one pair per axis.

```python
>>> text(sr.pad(("b", "h", "w"), ((0, 0), (1, 1), (1, 1))))
'(b, h+2, w+2)'
>>> text(sr.pad(("n",), 2))
'(n+4,)'
>>> text(sr.pad(("n",), "k"))
'(2*k+n,)'

```

A width may be a size, as code passes one: `np.pad(x, k)` for a count `k`. A width that may be negative, such as `k - 1`, answers `Unknown`, and one negative whatever its names are is refused as a negative integer is. NumPy reads the widths first: a negative width is refused before a mode it does not have and before an empty axis, and one that may be negative leaves those refusals in doubt, `Unknown` and likely refused.

Every mode but `"constant"` and `"empty"` reads the array, so NumPy refuses to pad an axis that holds no element in those modes:

```python
>>> sr.pad((0, 3), 1, mode="edge").refusal.kind
'pad-empty-axis'
>>> sr.pad(("n",), 1, mode="edge").reason
"pad: mode 'edge' refuses to extend axis 0, of size n, when it is 0"

```

### diff

[`diff(shape, n=1, axis=-1, prepend=None, append=None)`][shaperules.functions.diff] makes `axis` `n` shorter, down to 0, after joining `prepend` and `append` to it. One of these with no axes counts as one element.

```python
>>> text(sr.diff(("m", "n + 2"), n=2))
'(m, n)'
>>> text(sr.diff(("m", "n"), prepend=()))
'(m, n)'
>>> sr.diff(("n",)).reason
'diff: axis 0, of size n, is n-1 long only when it is at least 1'

```

### tile and repeat

[`tile(shape, reps)`][shaperules.functions.tile] multiplies each size by its repetition, after padding the shorter of the two with leading 1s. [`repeat(shape, repeats, axis=None)`][shaperules.functions.repeat] repeats along one axis, or over the flattened array. `repeats` is one count, or one count per element along the axis, whose sum is the new size.

```python
>>> text(sr.tile(("n", 3), (2, 1, 2)))
'(2, n, 6)'
>>> text(sr.repeat(("n", 3), 2))
'(6*n,)'
>>> text(sr.repeat(("n", 3), [1, 0, 2], axis=1))
'(n, 3)'
>>> sr.repeat(("n", 3), [1, 2], axis=1).refusal.kind
'repeat-count'

```

A repetition or a count may be a size, as code passes one:

```python
>>> text(sr.tile(("n",), "k"))
'(k*n,)'
>>> text(sr.repeat(("n",), "k", axis=0))
'(k*n,)'

```

A negative repetition in `tile` is refused except on an array with no elements, where NumPy reads no count and returns the empty shape. A negative count in `repeat` is refused on a non-empty axis; on an empty axis NumPy raises `ValueError` from 2.6 on and accepts it before 2.6, so under NumPy and array-api-strict it answers `Unknown` (likely `Refused`, `negative-size`). Under torch, JAX and MLX, a negative count given alone on an empty axis is `Refused` (`negative-size`), while torch and JAX still accept a 1-element sequence such as `[-1]` on an empty axis (`Known`). A size that may be negative, such as `k - 1`, answers `Unknown`, likely the shape where it is not, or refused where it is negative wherever no name is 0 or 1 (such as `1 - n`) and the array or axis is not empty when large.

### searchsorted

[`searchsorted(a, v)`][shaperules.functions.searchsorted] has the shape of `v`, and the element type `int64`. The sorted array must have one axis.

```python
>>> text(sr.searchsorted(("n",), ("batch", 5)))
'(batch, 5)'
>>> sr.searchsorted(("n", 2), (5,)).refusal.kind
'searchsorted-rank'

```

### partition and argpartition

[`partition(shape, kth, axis=-1)`][shaperules.functions.partition] has the shape of the array, or, with `axis=None`, one axis holding every element. Each index of `kth` must fall in the axis, a negative one counted from its end; NumPy checks none of them for an array that holds no element. Where that depends on the sizes the answer is `Unknown`, and the facts can settle it. [`argpartition`][shaperules.functions.argpartition] is the same, except that it reads an array with no axes as one of one element.

```python
>>> text(sr.partition(("n", 5), 2))
'(n, 5)'
>>> text(sr.partition(("n", 5), 2, axis=None))
'(5*n,)'
>>> sr.partition((4, 5), 5).refusal.kind
'kth-out-of-bounds'
>>> refusal = sr.partition((4, 5), 5).refusal
>>> refusal.axis, refusal.sizes
(-1, (5, 5))
>>> sr.partition(("k",), 2).reason
'partition: kth 2 needs k to be at least 3, or the array to be empty'
>>> text(sr.partition(("k",), 2, facts=sr.Facts().at_least("k", 3)))
'(k,)'
>>> text(sr.argpartition((), 0))
'(1,)'

```

## Indexing

### index

[`index(shape, key)`][shaperules.indexing.index] is the shape of `a[key]`. A basic index holds integers, slices of integers, `None` and at most one `...`, alone or in a tuple. [Arrays and masks](#arrays-and-masks-in-an-index) can be added to it.

| Item | Effect on the shape |
|---|---|
| An integer | Removes its axis. The integer must be in bounds. |
| A slice | Keeps its axis with a new size. |
| `None` | Adds an axis of size 1. |
| `...` | Stands for the axes not named. |

```python
>>> sr.index((10, 4), 2)
Known(value=(4,))
>>> sr.index((10, 4), (slice(2, 8, 2), None, 0))
Known(value=(3, 1))
>>> text(sr.index(("batch", "n", 4), (..., 0)))
'(batch, n)'
>>> text(sr.index(("n", 4), (None, ...)))
'(1, n, 4)'

```

NumPy raises `IndexError` for these three refusals, and `ValueError` for a slice whose step is 0:

```python
>>> sr.index((3, 4), 5).refusal.kind
'index-out-of-bounds'
>>> sr.index((3, 4), (0, 0, 0)).refusal.kind
'index-too-many'
>>> sr.index((3, 4), (..., ...)).refusal.kind
'index-ellipsis'
>>> sr.index((3, 4), (slice(None), slice(None, None, 0))).refusal.kind
'slice-step-zero'

```

NumPy checks the integers and the steps in the order the key writes them, so an integer out of bounds before a step of 0 is the refusal: `sr.index((3, 4), (5, slice(None, None, 0)))` is `index-out-of-bounds`. An `index-out-of-bounds` refusal carries the axis and, in `sizes`, the size of the axis and the integer, for a caller that writes its own message:

```python
>>> refusal = sr.index((3, 4), (0, 9)).refusal
>>> refusal.axis, refusal.sizes
(1, (4, 9))

```

An integer index into an axis of symbolic size is proven only when the axis is provably long enough:

```python
>>> sr.index(("n + 3", 4), 2)
Known(value=(4,))
>>> sr.index(("n", 4), -1)
Unknown(reason='index -1 needs n to be at least 1', likely=Known(value=(4,)))

```

### Arrays and masks in an index

An index can also hold arrays, which NumPy calls advanced indexing. The rule does not see an array's values, so it is told what it needs about one:

| Item | Stands for | Effect on the shape |
|---|---|---|
| `IntArray(shape)` | An array of positions along one axis | Removes its axis; the arrays together give the shape they broadcast to. |
| `Mask(shape, length)` | A boolean mask over as many axes as it has | Removes those axes; gives `length` elements. |
| A list | `IntArray` of its shape, or `Mask` when it holds only bools | As above. |
| `True`, `False` | A mask of no axes, selecting one element or none | Adds an axis of size 1 or 0. |

When an index holds an array, its integers count as arrays of no axes too. The arrays, the masks and those integers broadcast together. Their result takes the place of the first of them when they stand next to each other in the key, and goes in front of every other axis when anything separates them:

```python
>>> sr.index((5, 4, 6), (sr.IntArray((2, 3)), slice(None), 0))
Known(value=(2, 3, 4))
>>> sr.index((5, 4, 6), (slice(None), sr.IntArray((2, 3)), [0, 1, 1]))
Known(value=(5, 2, 3))
>>> sr.index((5, 4, 6), (sr.IntArray((2,)), slice(None), [1, 2]))
Known(value=(2, 4))

```

How many elements a mask selects is not known before it is computed. A `Mask` carries that number as a new name of its own, unless it is given or the mask's shape holds a 0, where it is 0. The same `Mask` object gives the same name wherever it is used, and `~mask` selects the rest, so the two pieces of an array split by a mask join back to its length:

```python
>>> n = sr.sym("n")
>>> mask = sr.Mask((n,))
>>> picked = sr.index((n, 4), mask).unwrap()
>>> rest = sr.index((n, 4), ~mask).unwrap()
>>> text(sr.concatenate([picked, rest]))
'(n, 4)'
>>> sr.index((3, 4), [True, False, True])
Known(value=(2, 4))

```

A list written in the key shows its positions, and they are checked as NumPy checks them: one out of bounds is refused, naming the first, and one that needs a named axis to be long enough leaves the answer `Unknown`:

```python
>>> print(sr.index((2,), [5]).refusal.message)
index 5 is out of bounds for axis 0 with size 2
>>> sr.index((5, 4), [0, -1])
Known(value=(2, 4))
>>> sr.index(("n", 4), [0, 2]).reason
'positions on axis 0 need its size n to be at least 1; index 2 needs n to be at least 3'

```

The values of an `IntArray` are not shown. They are taken to be valid positions, so an array of positions is refused only where every position is out of bounds: on an axis of size 0, when the arrays pick an element. Where they may pick none, as an array of shape `(n,)`, the answer is `Unknown` and the refusal is its likely reading. NumPy raises `IndexError` for each refusal:

```python
>>> sr.index((3, 4), sr.Mask((3, 5))).refusal.kind
'index-mask-shape'
>>> sr.index((3, 4), (sr.IntArray((2,)), sr.IntArray((3,)))).refusal.kind
'index-broadcast'
>>> sr.index((0, 4), sr.IntArray((2,))).refusal.kind
'index-out-of-bounds'
>>> sr.index((0, 4), sr.IntArray(("n",))).likely.refusal.kind
'index-out-of-bounds'

```

A mask axis of size 0 matches an axis of any size, as it does in NumPy.

When a key has several faults, the rule returns `Refused` for one of them (single-fault refusals match the library's exception; multi-fault ordering is not part of the contract). Where a size in doubt sits beside a fault that holds at every size, the answer is `Unknown`, with the refusal as its likely reading:

```python
>>> sr.index((2, 2), (-5, sr.Mask((1,)))).refusal.kind
'index-mask-shape'
>>> sr.index((1, 1, 1), (sr.IntArray((3,)), 4, sr.IntArray((2,)))).refusal.kind
'index-out-of-bounds'
>>> sr.index((1, 0), ([5, 0], [0])).refusal.axis
0
>>> answer = sr.index((3, 3), (sr.Mask(("n",)), 7))
>>> answer.likely.refusal.kind
'index-mask-shape'
>>> answer.reason
"the mask's size n on axis 0 must be 0 or the axis's size 3, and where that holds: index 7 is out of bounds for axis 1 with size 3"

```

Where a mask meets an axis of another name, or index arrays meet sizes that may not broadcast, each place is a `Doubt`, as in `broadcast`: a mask's doubt is `index-mask-shape` with the mask's size and the axis's, and the arrays' is `index-broadcast`, at the axis of their broadcast shape counted from the back. The likely reading is the one where every pair of sizes is equal, so the mask fits and the arrays broadcast:

```python
>>> answer = sr.index(("n", 3), sr.Mask(("k",), "j"))
>>> text(answer.likely)
'(j, 3)'
>>> [(d.kind, d.axis, [sr.fmt(s) for s in d.sizes]) for d in answer.doubts]
[('index-mask-shape', 0, ['k', 'n'])]
>>> answer = sr.index(("n", "m"), (sr.IntArray(("k",)), sr.IntArray(("p",))))
>>> text(answer.likely)
'(k,)'
>>> [(d.kind, d.axis, [sr.fmt(s) for s in d.sizes]) for d in answer.doubts]
[('index-broadcast', -1, ['k', 'p'])]

```

A key that holds a string, a float, or a NumPy array with axes raises `TypeError`: an array is written `IntArray(shape)` or `Mask(shape)`, or as a list. A NumPy integer in a key is an integer, and an array with no axes is refused.

### nonzero, flatnonzero, argwhere

[`nonzero(mask)`][shaperules.indexing.nonzero], [`flatnonzero(mask)`][shaperules.indexing.flatnonzero] and [`argwhere(mask)`][shaperules.indexing.argwhere] take a `Mask` standing for the elements that are not zero. `nonzero` is the shape of each of the arrays it returns, one per axis; `np.where` with one argument is the same.

```python
>>> mask = sr.Mask((3, 4), 5)
>>> sr.nonzero(mask), sr.flatnonzero(mask), sr.argwhere(mask)
(Known(value=(5,)), Known(value=(5,)), Known(value=(5, 2)))

```

`nonzero` refuses an array of no axes, kind `nonzero-scalar`, as NumPy does with `ValueError`.

### slice_length

[`slice_length(size, item)`][shaperules.indexing.slice_length] is the number of elements a slice selects from one axis. `index` calls it for each slice in the key. The size is given as `dim` reads one: an integer, a formula as text, or a size object.

For a known size it is `len(range(*item.indices(size)))`:

```python
>>> sr.slice_length(10, slice(2, 8, 2))
Known(value=3)

```

For a symbolic size the answer is `Known` where one formula holds for every value of the names:

```python
>>> n = sr.dim("n")
>>> sr.fmt(sr.slice_length(n, slice(None, None, 2)).unwrap())
'(n+1)//2'
>>> sr.fmt(sr.slice_length(n, slice(None, None, -1)).unwrap())
'n'
>>> sr.fmt(sr.slice_length(sr.dim("n + 5"), slice(3, None)).unwrap())
'n+2'

```

Where the slice has a bound and the axis may be shorter than the bound, no one formula holds. `a[:3]` has 3 elements unless the axis has fewer. The answer is `Unknown`, and the likely reading assumes the axis is long enough:

```python
>>> sr.slice_length(n, slice(None, 3))
Unknown(reason='the slice selects 3 elements only when the axis, of size n, is long enough',
        likely=Known(value=3))
>>> answer = sr.slice_length(n, slice(1, None))
>>> sr.fmt(answer.likely.value)
'n-1'

```

A slice with integer bounds that gives one length at every size is `Known`, as `a[5:2]` is 0 and `a[::-1]` is `n`. Where the length depends on the size, the likely reading is the length on a long axis, and is never negative: `a[5::-1]` is likely 6, `a[-2:5]` likely 0.

```python
>>> sr.index((n,), slice(5, 2))
Known(value=(0,))
>>> sr.fmt(sr.slice_length(n, slice(-1, None, -1)).unwrap())
'n'
>>> sr.slice_length(n, slice(5, None, -1)).likely
Known(value=6)
>>> sr.slice_length(n, slice(-2, 5)).likely
Known(value=0)

```

A slice with a negative step and a bound that is a size returns `Known(0)` when it selects nothing at every size. Otherwise, when the sign of its span settles on a long axis, its likely reading is the length there (for example, `a[k::-1]` is likely `k+1` and `a[:k:-1]` is likely `n-k-1`); when how its bounds compare on a long axis is unsettled (such as `a[k:m:-1]`), `likely` is `None`.

A bound may be a size too, as `a[:k]` with `k` of size `K`, or `a[:n - 1]`. Python clamps it to the axis as it clamps an integer, so `a[:k]` selects `k` elements where `k <= n` and `n` beyond, and the cases say so. A formula that may be negative, as `n - 1` at `n = 0`, counts from the end there, and its likely reading takes the sign it has where no name is 0:

```python
>>> k = sr.dim("k")
>>> answer = sr.slice_length(n, slice(None, k))
>>> sr.fmt(answer.likely.value)
'k'
>>> for case in sr.index((n,), slice(None, k)).cases.expanded():
...     print(case.when, "->", sr.fmt_shape(case.then.value))
k <= n -> (k,)
k >= n+1 -> (n,)
>>> sr.slice_length(n, slice(None, sr.dim("n + 1")))
Known(value=PolyForm(terms=((('n',), 1),)))

```

A step that is a size returns `Known` when `step != 0` is proven and the length simplifies: either the axis is empty, the bounds cross, or polynomial division proves $\lceil \text{span} / |\text{step}| \rceil$ (for example, `slice(None, None, k)` on an axis of `2*k`, `2*k+1`, or `k*m` with `k >= 1`). Otherwise it answers `Unknown`, with `ANY` as its likely reading.

## Axis helpers

[`normalize_axis(axis, rank)`][shaperules.axes.normalize_axis] brings one axis into `range(rank)`, counting a negative axis from the end, where `rank` is the number of axes. [`normalize_axes(axis, rank)`][shaperules.axes.normalize_axes] does the same for an `axis` argument that may be one axis, several, or `None`. Both return a `Refused` for an axis out of range or named twice; an axis outside `[-1024, 1024]` or a rank outside `[0, 32]` raises `sr.UnsupportedArgument` at the gate. They are the checks the rules above use, exported for a client that writes its own rule.

```python
>>> sr.normalize_axis(-1, 3)
2
>>> sr.normalize_axes((-1, 0), 3)
(2, 0)
>>> sr.normalize_axes(None, 3)
(0, 1, 2)
>>> sr.normalize_axis(3, 3).refusal.kind
'axis-out-of-range'

```

## Next

- [API reference](../reference/api.md): each rule's signature and arguments.
- [Refusals](../reference/refusals.md): every refusal, with the exception it names.
- [Repairs](repairs.md): the small edits after which a refused or doubtful call is proven.
- [Layouts](layouts.md): where the elements of a result lie in memory, and whether a call copies.

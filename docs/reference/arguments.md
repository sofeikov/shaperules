# Supported arguments

Every rule checks the form of each argument before it reads any of them. This page lists the forms each kind of argument takes. Every other form is unsupported: the rule raises `sr.UnsupportedArgument`, whatever NumPy, torch or JAX would do with it.

The forms are the ones people write: Python ints, signed and small unsigned NumPy integer scalars, Python bools, tuples, lists, formulas and element types. Reading every object a library happens to accept—or modelling C-integer overflow (including narrow NumPy scalar overflow in `np.tile`, such as `np.tile(x, np.uint8(4))`, which multiplies the size by the count in `uint8`), `np.uint64` wrap-around, NumPy arrays as control arguments, `np.bool_` flags or ragged nested lists—kept giving wrong answers for spellings nobody uses ([#186](https://github.com/sofeikov/shaperules/issues/186), [Core design and proof engine](../internals/design.md#argument-gate-and-multi-fault-refusals)).

## The exception

`sr.UnsupportedArgument` is a `TypeError`. It is about the call to shaperules, not a claim that the library raises, so it is never a `Refused`. Its message names the rule, the argument, the forms that argument takes and the type given, and its attributes `rule` and `argument` name the first two.

```python
>>> import shaperules as sr
>>> sr.repeat((3,), 2.0)
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: repeat: repeats must be a count (an int or signed/small NumPy integer in [-10**9, 10**9], or a size such as 'k'), or a tuple or list of them, not float 2.0
>>> try:
...     sr.reduce((2, 3), axis={0})
... except sr.UnsupportedArgument as error:
...     print(error.rule, error.argument)
reduce axis

```

A value of a supported form that the library refuses is still answered: an axis out of range is `Refused`, as NumPy raises for it, and `argmax` given a tuple of axes is `Refused` too, since NumPy takes one axis there.

```python
>>> sr.reduce((2, 3), axis=5).refusal.kind
'axis-out-of-range'
>>> sr.reduce_shape("argmax", (2, 3), (0,)).refusal.kind
'axis-not-integer'

```

## Integers and bounds

A control integer is a Python `int` or a signed or small unsigned NumPy integer scalar (`np.int8`–`np.int64`, `np.uint8`–`np.uint32`). The types are checked exactly: a `bool`, a `np.bool_`, a `np.uint64` (or any 64-bit unsigned NumPy scalar), an `int` subclass such as an `IntEnum` member, a float, a `Fraction`, a `Decimal`, a NumPy `ndarray` of any rank and an object that has only `__index__` are not integers here.

Control integers are bounded at the gate:

- **Axis-range integers (`[-1024, 1024]`):** `axis`, `axes`, `source`, `destination`, `axis1`, `axis2`, `tensordot`'s `axes`, and `n` of `diff`.
- **Ranks (`[0, 32]`):** `rank` of `normalize_axis` and `normalize_axes`.
- **Size-range integers (`[-10**15, 10**15]`):** sizes, shapes, operands of `broadcast` and `broadcast_arrays`, `newshape` of `reshape`, `target` of `broadcast_to`, `new_shape` of `like`, the sizes of an `IntArray` or a `Mask` given in a key or as `mask`, and the `length` of a `Mask`, and layout strides and offsets passed to the functions of `shaperules.layout` (not `Layout(...)` itself). Literal integer constants, coefficients and floor divisors inside size strings and `PolyForm` formulas are held to the same bound at the gate.
- **Control-argument integers (`[-10**9, 10**9]`):** `repeats`, `reps`, `pad_width`, `kth`, slice bounds (`start`, `stop`, `step`), integer index items, and integer list index items (including literal integer constants, coefficients and floor divisors in formula strings and `PolyForm` formulas passed in those positions).
- **Rank and key-length caps (`<= 32`):** input shapes (including `newshape`, `target`, `new_shape`, `Mask` and `IntArray` shapes) have at most 32 explicit axes (runs such as `"*B"` do not count toward the 32), axis sequences have at most 32 items, and tuple index keys have at most 32 items.
- **Variadic operand cap (`<= 32`):** `broadcast`, `broadcast_arrays`, `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack` and `repairs` accept at most 32 operands.

For the full table of gate, formula, solver, `Facts`, `Cases`, `Chain` and search ceilings (and what overflow edge cases are explicitly out of scope), see [Supported envelope](../internals/limitations.md#supported-envelope).

## Sizes and shapes

A size is a size-range integer, a formula as text (`"n"`, `"2*n + 1"`), a form made by `sr.dim` or `sr.sym`, or `sr.ANY`. Symbol names (`sr.sym`, `sr.Run` and the prefix of `sr.fresh`) are valid dot-separated Python identifiers that are not Python keywords (such as `"n"`, `"batch"`, `"pkg.mod.N"`).

- A shape is a `tuple` or a `list` of at most 32 explicit sizes, with at most one run of axes such as `"*B"`, or the same as text such as `"(n, 3)"`. A `torch.Size` is a shape too. A `range`, a namedtuple, a generator, a set and a NumPy array are not.
- `shapes` of the joins and stacks (`concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`) and the `operands` of `repairs` are a `tuple` or a `list` of at most 32 shapes.
- An operand of `broadcast` and `broadcast_arrays` (at most 32 operands) is a shape or one size-range integer. An operand of `function_shape` is a shape or a size.
- A new shape, `newshape` of `reshape`, `target` of `broadcast_to` and `new_shape` of `like` (or `None` there), is one size, a `tuple` or a `list` of sizes, or text. `reshape` and `broadcast_to` of torch and MLX take no one size, an integer, a form or a text such as `"n"`, and array-api-strict's `reshape` takes neither one size nor a `list`: the rule answers `Refused` there. The text `"(n,)"` is a shape of one axis under every library.
- `a_min` and `a_max` of `clip`, `prepend` and `append` of `diff`, and `expect` of `repairs` and `requires` are a shape or `None`.
- `a` and `b` of `broadcast_pair` and `match_pair`, and `size` of `slice_length`, are one size.

## Axes

Every argument that names axes—`axis`, `axes` of `transpose`, `source` and `destination` of `moveaxis`, and `axis1` and `axis2` of `swapaxes`—is `None`, an axis-range integer, or a `tuple` or a `list` of at most 32 of them. Under NumPy, JAX and array-api-strict, `axis` of `reduce` and `reduce_shape` takes `None`, one axis-range integer, or a `tuple` of at most 32 of them, never a `list`. Whether a function takes `None` or several axes is the library's to decide: the form is supported, and a function that refuses it answers `Refused`.

## Counts, widths and positions

- `repeats` of `repeat` and `reps` of `tile` are a count, or a `tuple` or a `list` of counts. A count is a control-argument integer or a size whose literal constants fit `[-10**9, 10**9]`. array-api-strict's `repeat` takes no NumPy integer as its one count, and the rule answers `Refused` there.
- `pad_width` of `pad` is a width, a non-empty `tuple` or `list` of widths, or a non-empty regular `tuple` or `list` of non-empty width sequences all of the same length (never ragged such as `([1], 1)` and never empty). A width is a control-argument integer or a size whose literal constants fit `[-10**9, 10**9]`.
- `kth` of `partition` and `argpartition` is a control-argument integer, or a `tuple` or a `list` of them.
- `axes` of `tensordot` is an axis-range integer, the count, or a 2-element `tuple` or `list` giving the axes of each operand, each an axis-range integer or a `tuple` or `list` of them.

## Index keys

`key` of `index` (and `layout.index`) is an index item or a `tuple` of at most 32 of them. An item is a control-argument integer, a Python `bool`, `None`, `...`, a `slice`, an `IntArray` or `Mask` of at most 32 axes whose sizes are within `[-10**15, 10**15]`, or a non-empty flat `list` of plain Python `int`s in `[-10**9, 10**9]` or of plain Python `bool`s (never empty, never nested, never mixing ints and bools, and never holding NumPy scalars or arrays). The start, stop and step of a `slice` are `None`, control-argument integers, forms whose literal constants fit `[-10**9, 10**9]`, or `sr.ANY`; `item` of `slice_length` is such a slice. A NumPy array with axes is written `IntArray(shape)` or `Mask(shape)`, and a `range`, a float, a `np.bool_` or a list holding slices or `None` is not an item.

## Flags, names, element types and layouts

- `keepdims` of the reductions, `needs_elements` and `scalar_axis` of `reduce`, and `operator` of `ufunc_dtype` and `ufunc_dtypes` are a Python `bool`, nothing else: not `np.True_`, `0`, `1`, `None` or an array.
- The name of a reduction in `reduce_shape` and `reduce_dtype` is a `Reduction` member or a `str` (never `bytes` or `np.str_`). The name of a product in `product_dtype` is a `Product` member, a `Rule` member, or a `str`. The `name` of `function_shape`, `mode` of `pad`, the function names of the ufunc rules (`ufunc_dtype`, `ufunc_dtypes`, `ufunc_method_dtype`, `ufunc_arity`), and `casting` of `can_cast` are a `str` (never `bytes` such as `b"safe"`).
- `rule` of `repairs` is a `Rule` member, an `AdapterOp` member, a rule's name as a `str`, or the rule itself.
- `chain` of `requires` and `repair_graph` is a `Chain` of 1 to 256 steps, `max_paths` of `requires` is a Python `int` in `1..1024`, `max_edits` of `repair_graph` is a Python `int` in `1..4`, `max_candidates` of `repair_graph` and `synthesize_adapter` is a Python `int` in `1..1024`, and `no_copy` of `requires`, `zero_copy` of `synthesize_adapter`, `allow_insert` and `allow_guarded` of `repair_graph`, and `prove_view` of `synthesize_adapter` and `repair_graph` are Python `bool`s.
- The `mask` of `argwhere`, `nonzero` and `flatnonzero` is a `Mask` of at most 32 axes, its sizes within `[-10**15, 10**15]`. Its `length` is within them too, unless it is the number of elements that another such count leaves out: `~mask` is taken wherever `mask` is.
- Element-type operands (`result_type`, `can_cast`, `ufunc_dtype`, `ufunc_dtypes`, `ufunc_method_dtype`, `reduce_dtype`, `product_dtype`) are a `str` name, a `np.dtype` or `torch.dtype`, a NumPy scalar type, a Python number (`bool`, `int`, `float`, `complex`) or its type (or `object`), or a `ZeroD`. `ZeroD(dtype)` takes only an array element type (`str`, `bool`, `object`, a NumPy or torch dtype, or a NumPy scalar type).
- Every public function of `shaperules.layout` takes `Layout` objects, shapes, strides, axes and index keys through the same gate, and `Layout(...)` validates the exact types of its `shape`, `strides` and `offset` without bounding `strides` or `offset` to `[-10**15, 10**15]`.

## Under torch and JAX

The rules answering for another library, `sr.library("torch")`, `sr.library("jax")`, `sr.library("mlx")` and `sr.library("array-api-strict")`, narrow a few remaining forms where that library's functions take fewer:

```python
>>> import numpy as np
>>> sr.library("jax").reduce((2, 3), axis=[0])
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: reduce: axis must be None, an int or signed/small NumPy integer in [-1024, 1024], or a tuple of at most 32 of them under jax, not list [0]
>>> sr.library("array-api-strict").reduce((2, 3), axis=[0])
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: reduce: axis must be None, an int or signed/small NumPy integer in [-1024, 1024], or a tuple of at most 32 of them under array-api-strict, not list [0]
>>> sr.library("torch").transpose((3,), 0)
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: transpose: axes must be None, or a tuple or list of at most 32 integers (an int or signed/small NumPy integer in [-1024, 1024]) under torch, not int 0
>>> sr.library("mlx").transpose((3,), 0)
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: transpose: axes must be None, or a tuple or list of at most 32 integers (an int or signed/small NumPy integer in [-1024, 1024]) under mlx, not int 0
>>> sr.library("mlx").broadcast(np.int64(2), (2,))
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: broadcast: shapes must be a shape (a tuple or list of at most 32 sizes (ints or signed/small NumPy integers in [-10**15, 10**15], formulas as text such as 'n+1', forms, ANY) and at most one run such as '*B', or text), or an int in [-10**15, 10**15] under mlx, not np.int64(2)
>>> sr.library("torch").reduce_shape("sum", (2, 3), [0])
Known(value=(3,))

```

- Under **NumPy**, **JAX** and **array-api-strict**, `axis` of `reduce` and `reduce_shape` takes `None`, one axis-range integer, or a `tuple` of them—never a `list` (`SeveralAxes.TUPLE` and `SeveralAxes.STATIC`). Under **torch** and **MLX**, `list` is supported.
- Under **torch**, **JAX** and **MLX**, `axes` of `transpose` is `None`, a `tuple` or a `list`, not one integer (`Arguments.int_as_axes`).
- Under **torch** and **MLX**, an operand of `broadcast` and `broadcast_arrays` is a shape or a Python `int`, not a NumPy integer scalar (`Functions.int_as_shape`). Under **MLX**, a Python `int` passes the gate and is then refused as `broadcast-int-shape`.
- Under **torch**, a shape given to `broadcast` holds no NumPy integer either, `(np.int64(2),)`: `torch.broadcast_shapes` raises `AssertionError` for it (`Functions.broadcast_numpy_sizes`). A tensor's own `shape` holds Python `int`s, and `broadcast_arrays`, which stands for a call on tensors, takes both.

## Read by the rule itself and helpers

`facts` (a `Facts` or `None`, `TypeError` otherwise) and `settings` of `function_shape` (compared by value, never read) are checked by the rule itself. The non-rule helpers (`sr.dim`, `sr.shape`, `sr.as_shape`, `sr.sym`, `sr.Run`, `sr.fresh`, `sr.Facts`, `sr.IntArray`, `sr.Mask`) enforce the same exact types: no `__index__` duck typing, no `np.uint64`, no `np.ndarray`, and no `range`, set, dict, generator or namedtuple where a shape goes.

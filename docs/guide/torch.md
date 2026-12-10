# torch

The module functions answer for NumPy. `sr.library("torch")` returns the same rules, under the same names and signatures, answering for torch: its shapes, its element types and the exceptions it raises. torch need not be installed. The rules read what was measured of torch 2.15 on the CPU, and CI holds them against torch on every change.

```python
>>> import shaperules as sr
>>> torch = sr.library("torch")
>>> sr.fmt_shape(torch.matmul((32, "n", 64), (64, 10)).unwrap())
'(32, n, 10)'
>>> torch
shaperules.library('torch')

```

Keep one and call it as you call the module. Asking again returns the same object. torch takes no setting the rules read.

## NumPy's names, torch's answers

Each rule keeps NumPy's name and arguments: `concatenate`, not `cat`; `axis=`, not `dim=`; `expand_dims`, not `unsqueeze`; `clip`, not `clamp`; `repeat`, not `repeat_interleave`. The answer is what torch's counterpart does. Translating torch's spelling to NumPy's is the caller's work, as is reading a NumPy function that torch has under another meaning: torch's `nonzero` is NumPy's `argwhere`, so ask `argwhere`.

## What it answers for

`torch.held` names the rules that answer for torch: 50 of the 58, every rule whose property tests pass with torch as the oracle, the element-type rules, whose tables CI asks of torch again, and the helpers that return a plain value, such as `normalize_axis`. A rule torch does not hold answers `Unknown`, with a reason that says why, never an exception:

```python
>>> print(torch.partition((5,), 2).reason)
partition does not answer for torch: torch has no partition
>>> print(torch.slice_length(5, slice(1, None)).reason)
slice_length is not checked against torch yet

```

- `partition`, `argpartition` and `flatnonzero`: torch has no such function.
- `nonzero`: torch's `nonzero` is NumPy's `argwhere`, and its `nonzero(as_tuple=True)` takes a tensor with no axes, which NumPy refuses.
- `broadcast_pair`, `match_pair`, `slice_length` and `function_shape`: no property test checks them against torch yet. `function_shape` answers from rules found by calling NumPy.

Of NumPy's reductions, torch has no `average`, `ptp`, `nanmax`, `nanmin`, `nanargmax`, `nanargmin`, `nanprod`, `nanstd` or `nanvar`: `reduce_shape` answers `Unknown` for them.

## Where torch differs from NumPy

The answer is torch's wherever the two differ. The main differences, measured call by call on [Other libraries: measured](../internals/other-libraries.md#the-decisions):

- **Indexing.** A slice with a negative step is refused, `ValueError`: torch's tensors take none, and `torch.flip` reverses an axis. An integer beside index arrays is applied first, so it removes its axis and takes no part in where the arrays' result goes. Several `...` are taken, and the answer is then `Unknown`. Whether index arrays stand together is decided by the tensor's axes, so a `...` that stands for no axis does not keep them apart: `(2, 3, 4)[:, i, ..., i]` is `(2, 5)` for `i` of 5 positions, where NumPy gives `(5, 2)`. A tuple key is counted before it is read, so too many indices are refused before a negative step. A list as the whole key, of fewer than 32 items, that holds a sequence, a slice, `...`, `None` or a tensor is read as a tuple, as NumPy read one before 1.23: `x[[[0], [1]]]` is `x[[0], [1]]`, `(1,)` of `(5, 4)`, where NumPy gives `(2, 1, 4)`, and `x[[[], []]]` of a 1-d tensor is too many indices. A list of integers or bools alone is an array of positions or a mask, as in NumPy.
- **A tensor with no axes has one** for every `dim` argument: `dim` 0 or -1 is taken in every function, and the result keeps no axis.
- **`squeeze` of an axis whose size is not 1 leaves it**, where NumPy refuses.
- **`concatenate` drops an operand of shape `(0,)`**, whatever the others' axes, as `torch.cat` does.
- **Reductions.** `max`, `min`, `prod`, `median`, the quantile family, `argmax` and `argmin` take one axis, not a tuple, and `max`, `min`, `median` and `prod` take `keepdims` only beside an axis. `axis=()` is every axis for `sum`, `mean`, `std`, `var` and a few more, and no axis for `any` and `all`; the reductions of one axis refuse it. `median` refuses an empty axis given, and the quantile family an empty tensor over any axis. The nameless `reduce` answers `Unknown` where the reductions differ: ask `reduce_shape` by name.
- **Products.** `dot` and `outer` take vectors only; `tensordot` refuses a negative count of axes, and takes `axes` as an int or a pair of sequences; `vecdot` broadcasts its operands first.
- **Single functions.** `clip` needs a bound; `expand_dims` takes one axis; `pad` pads every axis only in mode `"constant"`, and a negative width crops; `diff` needs an axis, and takes `prepend` and `append` only with the tensor's axes; `searchsorted` takes a batch of sorted arrays. `tile`, `reshape` and `broadcast_to` take a shape as a sequence, never one integer, and `-1` in `broadcast_to`'s target keeps the tensor's size at that axis, as `expand` does.
- **Element types.** torch promotes by category first: an int with a float gives the float's type, so `int64` with `float16` is `float16`, where NumPy gives `float64`, and true division of two ints is `float32`, torch's default. A Python number given by its value is judged as torch judges it. A Python int that fits `int64` wraps into an integer array's type, where NumPy raises; one from 2**64, or below -2**63, is refused, `int-overflow`. torch has refusals by value of its own too, of the kind `int-value`: `power` converts its exponent with a check, so an `int8` array to 128 is refused, and so is a `float16` array to the Python float `1e300`. A value between two of the measured ones that disagree answers `Unknown`, as does the type `int` wherever some value would change the answer. A Python bool beside a tensor is a number of the lowest kind, so `result_type` of a `uint16` tensor and `True` is `uint16`, where torch promotes no type from a `uint16` tensor and a `bool` one; among Python numbers alone it is a `bool` tensor. `reduce_dtype` answers for a reduction with no axis, as its cells were asked: where torch answers otherwise over an axis, `count_nonzero` of `uint16`, `uint32`, `uint64` and the `float8` types, refused with no axis and `int64` over one, is `Unknown`, likely the refusal, and `max` and `min` of a complex tensor, `NotImplementedError` with no axis and `TypeError` over one, name `Exception`.
- **Operators.** torch's functions refuse a Python number in first place where NumPy's take one: `torch.less(1, t)` is a `TypeError`. Its operators take one, since `1 < t` is asked of the tensor, as `t > 1`. `operator=True` on `ufunc_dtype` and `ufunc_dtypes` asks for the operator, from rows asked of torch's operators: `1j / t` of a `float16` tensor is `complex32`, where `t / 1j` and `torch.true_divide` refuse it, and `~t` of a float tensor raises `TypeError` where `torch.bitwise_not` raises `NotImplementedError`, a `RuntimeError`, which is the class its refusal names.
- **Tensors with no axes.** A 0-d tensor, `sr.dtypes.ZeroD("int64")`, is read below every tensor with axes, as a Python number is: only its kind counts, so an `int8` tensor plus a 0-d `int64` tensor is `int8`, and plus a 0-d `float64` tensor `float64`, the 0-d tensor's own type where its kind is the higher. Two 0-d tensors promote as tensors do. Unlike a Python number it is never judged by its value. torch's tables hold a 0-d input for each of its types, for every ufunc, operator and product and for `result_type` of two operands; `result_type` of three or more with a 0-d operand is `Unknown`, since `torch.result_type` takes two. `matmul` refuses a 0-d operand, `matmul-scalar` with `RuntimeError`, and `vecdot` takes it, refusing only the element types it refuses for tensors with axes.

```python
>>> torch.index((5,), slice(None, None, -1)).refusal.kind
'index-negative-step'
>>> torch.squeeze((2, 3), 1)
Known(value=(2, 3))
>>> sr.squeeze((2, 3), 1).refusal.kind
'squeeze-size'
>>> torch.concatenate([(0,), (2, 3)], axis=0)
Known(value=(2, 3))
>>> torch.reduce_shape("sum", (2, 3), ())
Known(value=())
>>> torch.reduce_shape("max", (2, 3), keepdims=True).refusal.kind
'keepdims-no-axis'
>>> torch.broadcast_to((2, 1), (-1, 3))
Known(value=(2, 3))
>>> torch.index((5, 4), [[0], [1]])
Known(value=(1,))
>>> torch.result_type("int64", "float16")
Known(value='float16')
>>> torch.result_type("uint16", True)
Known(value='uint16')
>>> torch.ufunc_dtype("true_divide", "int32", "int32")
Known(value='float32')
>>> torch.ufunc_dtype("add", "int8", 1000)
Known(value='int8')
>>> torch.ufunc_dtype("add", "int8", 2**64).refusal.kind
'int-overflow'
>>> torch.ufunc_dtype("power", "int8", 128).refusal.kind
'int-value'
>>> torch.ufunc_dtype("power", "int8", 128).refusal.raises
'RuntimeError'
>>> torch.ufunc_dtype("add", "int8", int)
Unknown(reason='add with a Python int depends on its value: some give OverflowError; pass the value', likely=Known(value='int8'))
>>> torch.ufunc_dtype("less", 1, "int8").refusal.raises
'TypeError'
>>> torch.ufunc_dtype("less", 1, "int8", operator=True)
Known(value='bool')
>>> torch.ufunc_dtype("add", "int8", sr.dtypes.ZeroD("int64"))
Known(value='int8')
>>> torch.ufunc_dtype("add", sr.dtypes.ZeroD("int8"), sr.dtypes.ZeroD("int64"))
Known(value='int64')
>>> torch.result_type("int8", sr.dtypes.ZeroD("float64"))
Known(value='float64')

```

## The exceptions

A refusal names the class torch raises for the call, not NumPy's. torch has no `AxisError`, raises `RuntimeError` for most of what NumPy calls `ValueError`, and one kind of refusal raises different classes in different functions: an axis out of range is `IndexError` from `concatenate`. Where the measured calls of one rule and kind raised several classes, the refusal names the narrowest class they all derive from, down to `Exception`, so catching the named class always catches what torch raises. A rule and kind never measured name `Exception` too.

```python
>>> torch.concatenate([(2, 3), (2, 3)], axis=2).refusal.raises
'IndexError'
>>> torch.broadcast((3, 4), (5,)).refusal.raises
'RuntimeError'
>>> sr.broadcast((3, 4), (5,)).refusal.raises
'ValueError'

```

[Refusals](../reference/refusals.md) lists every kind, and [Other libraries: measured](../internals/other-libraries.md#exceptions) the classes torch raised for each rule and kind.

## Answers left `Unknown` by design

A few calls answer `Unknown` for known sizes, by torch's own behaviour rather than for want of a rule:

- A key with several `...`, which torch takes: which axes each stands for is not modelled.
- `broadcast_to` with a negative size in a target that holds a 0, where torch makes a tensor of the negative size rather than refusing it: `(0, -1)` of a tensor with no axes.
- The nameless `reduce` over a tuple of axes, `axis=()` or `keepdims` with no axis, where torch's reductions differ. `arg_reduce` stands for `argmax` and `argmin` alone, which take `keepdims` with no axis.
- `reduce_dtype` of `count_nonzero` of a `uint16`, `uint32`, `uint64` or `float8` tensor, which torch refuses with no axis and counts over one.

`torch.bugs` is empty: no call is kept from its rule.

## Not covered

What is not modelled for NumPy is not modelled for torch either ([Limitations](../internals/limitations.md)). Beyond that:

- torch's own functions with no NumPy counterpart, and its arguments that NumPy does not take, have no rule: the rules keep NumPy's names and keywords.
- The rules were measured against torch 2.15 on the CPU, its arrays of `float32`. A later torch is compared weekly, and a difference there is fixed by measuring again.

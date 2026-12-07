# Other libraries: measured

shaperules answers with NumPy's rules. This page says where torch and JAX answer otherwise, measured call by call. It is step 1 of [issue #31], built as Part 3 of [Other libraries: design](other-libraries-design.md) says, and it changes nothing in what shaperules answers.

The libraries are torch, JAX in its 32-bit mode and in its 64-bit mode, and array-api-strict, the Array API standard with nothing else. Each is compared with NumPy, never with a rule of shaperules, so a change to a rule changes nothing here. The second half of the page is generated from `tools/comparison.json`, and the versions it was made with are at its top.

## How it is measured

### The call that stands for a NumPy call

`tools/libraries.py` has one adapter per library. For each NumPy function the comparison calls, the adapter gives the library calls that stand for it, each taking NumPy's arguments: `concatenate(arrays, axis=1)` is `torch.cat(arrays, dim=1)`. That table is what "torch's `concatenate`" means on this page, and [the calls](#the-calls) prints it.

Usually one call stands for a NumPy call. torch's `max` is two, `torch.max` and `torch.amax`, which take different arguments, and both are measured. Some NumPy functions have no counterpart, such as `nanmax` in torch, and some arguments have none, such as `axis=None` for `torch.cat`, `keepdims` for `torch.count_nonzero`, or a `squeeze` with no axis in array-api-strict. Such a call is counted as "no counterpart", apart from the calls that differ.

### Element types

Each library is asked every question that `tools/generate_tables.py` asks NumPy to write `_tables.py`: the result type of every ufunc for every combination of inputs, the reductions, `reduce`, `accumulate` and `reduceat`, the products, and Python ints by value at the probes of `INT_PROBES`. The generator's askers take the library as an argument, and asked of NumPy without one they still write `_tables.py` byte for byte. Three questions are added for the comparison:

- `result_type` of every pair of inputs, with a 0-d array of each type among the inputs, and of every triple;
- `can_cast` of every pair of types;
- the operator forms: `a + b`, `a < b`, `a @ b`, `-a`, `~a`, `abs(a)` and the others, on 1-element arrays and Python numbers on either side.

Each library is asked over its own list of element types, not NumPy's fourteen: a type is in the list when the library can create an array of it. torch adds `bfloat16`, `complex32` and its `float8` types; JAX adds `bfloat16` and its `float8` types. JAX in 32-bit mode accepts a request for a 64-bit type and makes the 32-bit type instead, so there an `int64` input means only that `int64` was asked for.

A cell is compared with NumPy's only where NumPy has every input. A cell where both refuse counts as equal, whatever the exception. The differences are grouped by what changes, NumPy's answer to the library's, since 32-bit JAX alone differs in thousands of cells that say the same thing.

### Shapes

Each rule gets a fixed grid of calls, not draws of Hypothesis, so that the same versions give the same data:

- every shape of rank 0 to 3 with sizes 0 to 3, 85 shapes, as the operand of the rules with one;
- every pair of them for `broadcast`, `broadcast_to`, `matmul`, `dot`, `inner`, `outer` and `vecdot`;
- for the rules with two operands and many arguments (`tensordot`, `where`, the joins), every pair of the 40 shapes with sizes 0 to 2;
- for each rule, a fixed list of axes, keys, counts and widths, written in `tools/compare_libraries.py`;
- named calls, the witnesses of the decisions below.

Every array holds `float32`, a type each library has in both of JAX's modes, so that a refusal on the grid is about the shape. Each call is made on NumPy and on the library, and what is kept is the pair of answers: a shape or an exception class. A cell's outcome is "same shape", "other shape", "refused" (both), "refused where NumPy answers", "answers where NumPy refuses", or "no counterpart". Cells are grouped by kind, a rule, a library call and an outcome, and each kind keeps its count and its smallest call: the fewest axes, then the smallest sizes. In the tables `a(2, 3)` is an array of shape `(2, 3)`, `array([0, 1])` an array of positions, and `mask(3,)` a boolean array of that shape, all `True` unless it is empty.

JAX compiles each operation for each new shape, which would make the grid take most of an hour. Its calls are traced with `jax.eval_shape` instead, which runs the same checks and raises the same exceptions without compiling, and a call that needs a concrete array while tracing, such as a boolean mask, is made eagerly. `--eager` makes every call eagerly. The element types are always asked eagerly, since an operation that traces may still fail to compile for an element type.

The exception classes are kept per rule and per kind of refusal, where NumPy refuses. The kind is the one shaperules gives that refusal (`Refusal.kind`), the only use the comparison makes of the rules, because one kind raises different classes in different rules.

### Regenerating and checking

```sh
python tools/compare_libraries.py
python tools/compare_libraries.py --render
```

measure every library, each in a process of its own, and write `tools/comparison.json`, then this page from it. It needs torch, JAX, array-api-strict and NumPy at the versions of `tools/libraries-pinned.txt`, which are not in the project's lock file (see [Development](../contributing.md#compare-with-torch-and-jax)). `--check` measures again and compares the data with the file, not the page. The `libraries` job of CI runs it on those versions and must match exactly. A weekly job compares the latest versions with the file and is not required: a difference there is news about a library, and the fix is to raise the pins and regenerate.

A test in the default suite renders the generated part from the file and compares it with this page, and needs neither torch nor JAX.

## The decisions

Part 2 of the design gives a library as a set of decisions: what it does where libraries choose differently. These are the values each library takes, as [the named calls](#the-named-calls) show them.

| Decision | NumPy | torch | JAX, both modes | array-api-strict |
|---|---|---|---|---|
| an out-of-range integer | refused | refused | clamped, and refused on an empty axis | refused |
| an out-of-range index array | refused | refused | clamped, and refused on an empty axis | refused |
| a negative step | allowed | refused, even where the result is empty | allowed | allowed |
| an int beside index arrays | an advanced index | applied first, then NumPy's rule for where the advanced axes go: `(3, 2)` for NumPy's `(2, 3)` | an advanced index | refused |
| a mask that does not match | an empty mask fits any axis, any other is refused | refused, an empty mask too | as NumPy | as NumPy |
| several `...` | refused | accepted | refused | refused |
| a boolean scalar beside `None` | `(1, 0, 2)` | as NumPy | `(1, 0, 1)`, a JAX bug | refused |
| `axis=()` in a reduction | no axes | every axis for `sum`, `mean`, `amax` and others, no axes for `any` and `all` | no axes | no axes |
| a 0-d array with axis 0 | depends on the function | taken as rank 1 in every function | refused in every function | as NumPy |
| a tuple of axes | taken | refused by `torch.max`, `prod` and `median`, taken by `torch.amax` | taken | taken |
| an empty axis | refused by `max`, not by `median` or `average` | refused by `max` and `median` | refused by `max` and `median`, not by `average` | as NumPy where it has the function |
| `keepdims` on a 0-d array, the quantile family | `()` | `()` | `(1,)` | no `quantile` |
| `squeeze` of a size other than 1 | refused | ignored | refused | refused |
| a 1-D `(0,)` operand of `concatenate` | joined like any other | dropped, even when every operand is 1-D | as NumPy | as NumPy |
| the order a rule checks in | `stack` checks the shapes first | the axis first | the axis first, with NumPy's class, so the table cannot show it | as NumPy |
| products of one dimension | `dot` and `outer` of any rank | 1-D only | as NumPy | `outer` 1-D only, no `dot` |
| a contracted size of 1 | refused | broadcast | refused | refused |
| several axes at once in `expand_dims` | taken | refused, `unsqueeze` takes one int | taken | taken |
| negative counts | refused | refused, as `RuntimeError` | refused, `tile` only when it compiles; `tile` of an empty array is refused where NumPy answers | as NumPy |

## The swapped property tests

The grid is small. The property tests of `test_shape_rules.py`, `test_runs.py` and `test_advanced_indexing.py` reach larger shapes, runs of axes and keys the grid does not have, so they can also be run with another library as the oracle:

```sh
SHAPERULES_ORACLE=torch SHAPERULES_RECORD=records python -m pytest tests/test_shape_rules.py tests/test_runs.py tests/test_advanced_indexing.py
python tools/compare_libraries.py --records records
```

Every call these tests make goes through `xp` and `empty` in `tests/oracle.py`, and with `SHAPERULES_ORACLE` set, `call` makes it on NumPy and on the library. With `SHAPERULES_RECORD` it returns NumPy's answer, so the test carries on, and records both, keyed by the pytest node id, one file per xdist worker. The tests keep their own element types (`float64`, `int8`), and a refusal whose message is about the element type is recorded as such, apart from the shapes. Without `SHAPERULES_RECORD` the test holds the rule against the library, with any exception taken for a refusal, and fails where they differ. A weekly CI job runs them for torch and both JAX modes and keeps the report.

Hypothesis's draws change with any edit to a test, so this run is for exploring and feeds this page's prose, never `--check`.

## What is not measured

- Element types below a byte (`int4`, `float4_e2m1fn` and the others), quantized types, torch's `bcomplex32`, which it creates but cannot fill, and JAX's `complex32`, which it names but cannot create.
- A default float other than `float32`.
- Ufunc methods other than `reduce`, `accumulate` and `reduceat`, and the `out=`, `where=`, `dtype=` and `casting=` arguments.
- Shapes larger than the grid's, and runs of axes, except by the swapped property tests.
- Python ints by value other than at the probes, and Python numbers other than `1`, `1.0` and `1j` elsewhere.
- Devices, gradients, in-place calls, `Tensor.view` and layouts.
- Versions other than the pinned ones, except weekly.

## Against the design's measurement

Part 1 of the design came from a prototype that drew shapes with Hypothesis. The grid confirms most of it. These are the places where it does not, or where it adds to it:

- **`average` over an empty axis.** Part 1 says JAX gives a shape where NumPy raises. NumPy 2.5.5 gives the shape too, `(3,)` for `average(a(0, 3), axis=0)`, with a `RuntimeWarning`, which the prototype took for a refusal. JAX agrees with NumPy here.
- **Negative counts in JAX.** Part 1 says `tile` and `repeat` raise at negative counts where NumPy accepts them. NumPy refuses them too, `tile(a(2,), -1)` among them. JAX differs only where the result would be empty anyway: `tile(a(0,), -1)` is `(0,)` in NumPy and refused by JAX, and only when it compiles, since tracing lets it through.
- **`repeat` with a list of counts in JAX.** `jnp.repeat` refuses a Python list as such, not the counts in it: an array of the same counts is taken. The adapter passes an array, as it does for torch and array-api-strict, so the comparison is of the counts.
- **An out-of-range index array on an empty axis in JAX** is refused, as an out-of-range integer is, not clamped.
- **torch's exceptions for an axis out of range.** Part 1 says `RuntimeError` in `concatenate`. On the grid it is `IndexError` there, as in `sum`; `sum` raises `RuntimeError` only for a 0-d tensor, and `moveaxis` raises `IndexError` and `RuntimeError`.
- **`x[None, False]` in torch**, not measured in Part 1, is `(1, 0, 2)`, as NumPy.
- **A mask that does not match.** torch refuses every one, as Part 1 says. NumPy and JAX take an empty mask on any axis, so `a(2, 3)[mask(0,)]` is the call where torch differs.
- **The order `stack` checks in.** JAX checks the axis first, as Part 1 says, but raises NumPy's class, `ValueError`, so only the message shows it; the grid, which keeps classes, cannot.
- **array-api-strict**, which Part 1 measured only for element types, refuses an int beside index arrays, `x[None, False]`, several kinds of key NumPy takes, a `vecdot` axis that is not negative, and `outer` of anything but two 1-D arrays.

The element-type counts are not comparable with Part 1's table, since each library is now asked over its own types and the comparison asks `result_type`, `can_cast`, the operators and the ints by value as well. Over the five tables Part 1 counted, unary, binary, reductions, methods and products, torch has 15,266 cells and 7,518 differ, against Part 1's 15,510 and 7,621: the products are now asked on 1-D operands, which torch's `dot` needs. The three differences the issue expected are confirmed: torch divides two int tensors into `float32`, torch refuses every negative step, and 32-bit JAX narrows its operands as well as its results.

## The comparison

<!-- Generated by tools/compare_libraries.py --render from tools/comparison.json: do not edit below. -->

### Versions

| Library | Version | Element types |
|---|---|---|
| NumPy | 2.5.5 | 14 |
| torch | 2.15.0 | 21: adds `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` |
| array-api-strict | 2.6.1 (standard 2025.12) | 13: has no `float16` |

Made with Python 3.12 and NumPy 2.5.5.

### The calls

The call that stands for each NumPy call in each library. A note says how NumPy's arguments are translated. `none` is no counterpart.

| NumPy | torch | array-api-strict |
|---|---|---|
| `np.absolute` | `torch.absolute` | `xp.abs` |
| `np.all` | `torch.all` (dim=axis, keepdim=keepdims) | `xp.all` |
| `np.amax` | `torch.amax` (dim=axis, keepdim=keepdims) | none |
| `np.amin` | `torch.amin` (dim=axis, keepdim=keepdims) | none |
| `np.any` | `torch.any` (dim=axis, keepdim=keepdims) | `xp.any` |
| `np.arccos` | `torch.arccos` | `xp.acos` |
| `np.arccosh` | `torch.arccosh` | `xp.acosh` |
| `np.arcsin` | `torch.arcsin` | `xp.asin` |
| `np.arcsinh` | `torch.arcsinh` | `xp.asinh` |
| `np.arctan` | `torch.arctan` | `xp.atan` |
| `np.arctan2` | `torch.arctan2` | `xp.atan2` |
| `np.arctanh` | `torch.arctanh` | `xp.atanh` |
| `np.argmax` | `torch.argmax` (dim=axis, keepdim=keepdims) | `xp.argmax` |
| `np.argmin` | `torch.argmin` (dim=axis, keepdim=keepdims) | `xp.argmin` |
| `np.average` | none | none |
| `np.bitwise_count` | none | none |
| `np.bitwise_invert` | `torch.bitwise_not` | `xp.bitwise_invert` |
| `np.bitwise_not` | `torch.bitwise_not` | `xp.bitwise_invert` |
| `np.broadcast_arrays` | `torch.broadcast_tensors` | `xp.broadcast_arrays` |
| `np.broadcast_shapes` | `torch.broadcast_shapes` | `xp.broadcast_shapes` |
| `np.broadcast_to` | `torch.broadcast_to` | `xp.broadcast_to` |
| `np.can_cast` | `torch.can_cast` | `xp.can_cast` |
| `np.cbrt` | none | none |
| `np.clip` | `torch.clamp` | `xp.clip` |
| `np.column_stack` | `torch.column_stack` | none |
| `np.concatenate` | `torch.cat` (dim=axis; no dim=None) | `xp.concat` |
| `np.conjugate` | `torch.conj` | `xp.conj` |
| `np.count_nonzero` | `torch.count_nonzero` (dim=axis; no keepdim) | `xp.count_nonzero` |
| `np.cumprod` | `torch.cumprod` (dim=axis; axis=None: of a.flatten(), dim=0) | `xp.cumulative_prod` |
| `np.cumsum` | `torch.cumsum` (dim=axis; axis=None: of a.flatten(), dim=0) | `xp.cumulative_sum` (axis=None: of the array reshaped to (-1,), axis=0) |
| `np.deg2rad` | `torch.deg2rad` | none |
| `np.degrees` | none | none |
| `np.diff` | `torch.diff` (dim=axis) | `xp.diff` |
| `np.divmod` | none | none |
| `np.dot` | `torch.dot` | none |
| `np.dstack` | `torch.dstack` | none |
| `np.exp2` | `torch.exp2` | none |
| `np.expand_dims` | `torch.unsqueeze` (dim=axis) | `xp.expand_dims` |
| `np.fabs` | none | none |
| `np.float_power` | `torch.float_power` | none |
| `np.fmax` | `torch.fmax` | none |
| `np.fmin` | `torch.fmin` | none |
| `np.fmod` | `torch.fmod` | none |
| `np.frexp` | `torch.frexp` | none |
| `np.gcd` | `torch.gcd` | none |
| `np.heaviside` | `torch.heaviside` | none |
| `np.hstack` | `torch.hstack` | none |
| `a[key]` | `a[key]` (index arrays as tensors) | `a[key]` (index arrays as arrays) |
| `np.inner` | `torch.inner` | none |
| `np.invert` | `torch.bitwise_not` | `xp.bitwise_invert` |
| `np.isnat` | none | none |
| `np.lcm` | `torch.lcm` | none |
| `np.ldexp` | `torch.ldexp` | none |
| `np.left_shift` | `torch.bitwise_left_shift` | `xp.bitwise_left_shift` |
| `np.logaddexp2` | `torch.logaddexp2` | none |
| `np.matmul` | `torch.matmul` | `xp.matmul` |
| `np.max` | `torch.max` (dim=axis, keepdim=keepdims; .values); `torch.amax` (dim=axis, keepdim=keepdims) | `xp.max` |
| `np.mean` | `torch.mean` (dim=axis, keepdim=keepdims) | `xp.mean` |
| `np.median` | `torch.median` (dim=axis, keepdim=keepdims; .values) | none |
| `np.min` | `torch.min` (dim=axis, keepdim=keepdims; .values); `torch.amin` (dim=axis, keepdim=keepdims) | `xp.min` |
| `np.mod` | `torch.remainder` | `xp.remainder` |
| `np.modf` | none | none |
| `np.moveaxis` | `torch.moveaxis` | `xp.moveaxis` |
| `np.nanargmax` | none | none |
| `np.nanargmin` | none | none |
| `np.nanmax` | none | none |
| `np.nanmean` | `torch.nanmean` (dim=axis, keepdim=keepdims) | none |
| `np.nanmedian` | `torch.nanmedian` (dim=axis, keepdim=keepdims; .values) | none |
| `np.nanmin` | none | none |
| `np.nanpercentile` | `torch.nanquantile` (q/100, dim=axis, keepdim=keepdims) | none |
| `np.nanprod` | none | none |
| `np.nanquantile` | `torch.nanquantile` (dim=axis, keepdim=keepdims) | none |
| `np.nanstd` | none | none |
| `np.nansum` | `torch.nansum` (dim=axis, keepdim=keepdims) | none |
| `np.nanvar` | none | none |
| `np.outer` | `torch.outer` | `xp.linalg.outer` |
| `np.pad` | `torch.nn.functional.pad` (pad_width as a flat list, last axis first; edge: replicate, wrap: circular) | none |
| `np.percentile` | `torch.quantile` (q/100, dim=axis, keepdim=keepdims) | none |
| `np.power` | `torch.pow` | `xp.pow` |
| `np.prod` | `torch.prod` (dim=axis, keepdim=keepdims) | `xp.prod` |
| `np.ptp` | none | none |
| `np.quantile` | `torch.quantile` (dim=axis, keepdim=keepdims) | none |
| `np.rad2deg` | `torch.rad2deg` | none |
| `np.radians` | none | none |
| `np.repeat` | `torch.repeat_interleave` (dim=axis; a list of counts as a tensor) | `xp.repeat` (a list of counts as an int64 array) |
| `np.reshape` | `torch.reshape` | `xp.reshape` |
| `np.result_type` | `torch.result_type` (two operands only) | `xp.result_type` |
| `np.right_shift` | `torch.bitwise_right_shift` | `xp.bitwise_right_shift` |
| `np.rint` | `torch.round` | `xp.round` |
| `np.searchsorted` | `torch.searchsorted` | `xp.searchsorted` |
| `np.spacing` | none | none |
| `np.squeeze` | `torch.squeeze` (dim=axis) | `xp.squeeze` (an axis is required) |
| `np.stack` | `torch.stack` (dim=axis) | `xp.stack` |
| `np.std` | `torch.std` (dim=axis, keepdim=keepdims, correction=0) | `xp.std` |
| `np.sum` | `torch.sum` (dim=axis, keepdim=keepdims) | `xp.sum` |
| `np.swapaxes` | `torch.swapaxes` | none |
| `np.tensordot` | `torch.tensordot` (dims=axes) | `xp.tensordot` (axes by keyword) |
| `np.tile` | `torch.tile` (reps as a tuple) | `xp.tile` (reps as a tuple) |
| `np.transpose` | `torch.permute` (axes=None: the axes reversed) | `xp.permute_dims` (axes=None: the axes reversed) |
| `np.true_divide` | `torch.true_divide` | `xp.divide` |
| `np.var` | `torch.var` (dim=axis, keepdim=keepdims, correction=0) | `xp.var` |
| `np.vecdot` | `torch.linalg.vecdot` (dim=axis) | `xp.vecdot` |
| `np.vstack` | `torch.vstack` | none |
| `np.where` | `torch.where` | `xp.where` |
| `np.zeros_like` | `torch.zeros_like` (shape=: a.new_zeros(shape)) | `xp.zeros_like` (no shape=) |

The other 62 ufuncs have their NumPy name in every library.

### The named calls

Each row is one call, kept by name. A shape is the result's; a class name is the exception raised.

| Decision | Call | NumPy | torch | array-api-strict |
|---|---|---|---|---|
| an out-of-range integer | `a(2, 3)[5]` | IndexError | IndexError | IndexError |
| an out-of-range integer | `a(2, 3)[-3]` | IndexError | IndexError | IndexError |
| an out-of-range integer | `a(0, 3)[0]` | IndexError | IndexError | IndexError |
| an out-of-range index array | `a(2,)[array([5])]` | IndexError | IndexError | IndexError |
| an out-of-range index array | `a(0, 3)[array([0, 0])]` | IndexError | IndexError | IndexError |
| a negative step | `a(3,)[::-1]` | (3,) | ValueError | (3,) |
| a negative step | `a(0,)[::-1]` | (0,) | ValueError | (0,) |
| an int beside index arrays | `a(2, 3, 4)[0, :, array([0, 1])]` | (2, 3) | (3, 2) | IndexError |
| an int beside index arrays | `a(2, 3, 4)[array([0, 0, 0, 0, 0]), :, 0]` | (5, 3) | (5, 3) | IndexError |
| a mask that does not match | `a(2, 3)[mask(3,)]` | IndexError | IndexError | IndexError |
| a mask that does not match | `a(2, 3)[mask(0,)]` | (0, 3) | IndexError | (0, 3) |
| several `...` | `a(2, 3)[..., ...]` | IndexError | (2, 3) | IndexError |
| a boolean scalar beside `None` | `a(2,)[None, False]` | (1, 0, 2) | (1, 0, 2) | IndexError |
| `axis=()` in a reduction | `sum(a(2, 3), axis=())` | (2, 3) | () | (2, 3) |
| `axis=()` in a reduction | `any(a(2, 3), axis=())` | (2, 3) | (2, 3) | (2, 3) |
| `axis=()` in a reduction | `amax(a(2, 3), axis=())` | (2, 3) | () | no counterpart |
| a 0-d array with axis 0 | `sum(a(), axis=0)` | () | () | () |
| a 0-d array with axis 0 | `sum(a(), axis=(-1,))` | AxisError | () | AxisError |
| a 0-d array with axis 0 | `mean(a(), axis=0)` | AxisError | () | AxisError |
| a 0-d array with axis 0 | `cumsum(a(), axis=0)` | (1,) | () | (1,) |
| a 0-d array with axis 0 | `squeeze(a(), axis=0)` | () | () | () |
| a tuple of axes | `max(a(2, 3), axis=(0, 1))` | () | torch.max: TypeError; torch.amax: () | () |
| a tuple of axes | `prod(a(2, 3), axis=(0, 1))` | () | TypeError | () |
| a tuple of axes | `median(a(2, 3), axis=(0, 1))` | () | TypeError | no counterpart |
| an empty axis | `max(a(0, 3), axis=0)` | ValueError | torch.max: IndexError; torch.amax: IndexError | ValueError |
| an empty axis | `median(a(0, 3), axis=0)` | (3,) | IndexError | no counterpart |
| an empty axis | `average(a(0, 3), axis=0)` | (3,) | no counterpart | no counterpart |
| `keepdims` on a 0-d array | `quantile(a(), 0.5, axis=None, keepdims=True)` | () | () | no counterpart |
| `squeeze` of a size other than 1 | `squeeze(a(2, 3), axis=0)` | ValueError | (2, 3) | ValueError |
| a 1-D `(0,)` operand of `concatenate` | `concatenate([a(0,), a(2, 3)], axis=0)` | ValueError | (2, 3) | ValueError |
| a 1-D `(0,)` operand of `concatenate` | `concatenate([a(0,), a(0,)], axis=1)` | AxisError | (0,) | AxisError |
| the order a rule checks in | `stack([a(2,), a(3,)], axis=5)` | ValueError | IndexError | ValueError |
| products of one dimension | `dot(a(2, 3), a(3,))` | (2,) | RuntimeError | no counterpart |
| products of one dimension | `outer(a(2, 3), a(4,))` | (6, 4) | RuntimeError | ValueError |
| a contracted size of 1 | `tensordot(a(2, 1), a(3, 4), ((1,), (0,)))` | ValueError | (2, 4) | ValueError |
| a contracted size of 1 | `vecdot(a(2, 1), a(3,))` | ValueError | (2,) | ValueError |
| several axes at once | `expand_dims(a(2,), (0, 1))` | (1, 1, 2) | TypeError | (1, 1, 2) |
| negative counts | `tile(a(2,), -1)` | ValueError | RuntimeError | ValueError |
| negative counts | `repeat(a(2,), -1)` | ValueError | RuntimeError | ValueError |
| negative counts | `repeat(a(2,), [1, 2])` | (3,) | (3,) | (3,) |
| negative counts | `diff(a(3,), n=5)` | (0,) | (0,) | (0,) |

### Shapes, by rule

The calls of each rule's grid, and how many differ from NumPy in each library.

| Rule | Calls | torch | array-api-strict |
|---|---|---|---|
| `broadcast` | 7225 | agrees | agrees |
| `broadcast_arrays` | 7225 | agrees | agrees |
| `broadcast_to` | 7225 | agrees | agrees |
| `matmul` | 7225 | agrees | agrees |
| `dot` | 7225 | 1929 differ | no counterpart |
| `inner` | 7225 | agrees | no counterpart |
| `outer` | 7225 | 7209 differ | 7209 differ |
| `vecdot` | 14450 | 3548 differ | 966 differ |
| `tensordot` | 9600 | 3256 differ | agrees |
| `where` | 3200 | agrees | agrees |
| `clip` | 6970 | 85 differ | agrees |
| `cumulative` | 510 | 2 differ | agrees |
| `transpose` | 850 | agrees | agrees |
| `swapaxes` | 1275 | 4 differ | no counterpart |
| `moveaxis` | 765 | 2 differ | agrees |
| `squeeze` | 850 | 325 differ | 0 differ, 85 none |
| `expand_dims` | 1020 | 404 differ | agrees |
| `reshape` | 1190 | agrees | agrees |
| `concatenate` | 10116 | 222 differ, 1686 none | agrees |
| `stack` | 8430 | agrees | agrees |
| `hstack` | 1686 | 72 differ | no counterpart |
| `vstack` | 1686 | agrees | no counterpart |
| `dstack` | 1686 | agrees | no counterpart |
| `column_stack` | 1686 | agrees | no counterpart |
| `index` | 3825 | 456 differ | 1787 differ |
| `tile` | 935 | agrees | agrees |
| `repeat` | 2380 | 93 differ | agrees |
| `pad` | 2380 | 777 differ, 276 none | no counterpart |
| `diff` | 1700 | 4 differ | agrees |
| `searchsorted` | 340 | 4 differ | agrees |
| `like` | 510 | agrees | 0 differ, 425 none |
| `reduce_shape:all` | 2040 | 2 differ | agrees |
| `reduce_shape:amax` | 2040 | 167 differ | no counterpart |
| `reduce_shape:amin` | 2040 | 167 differ | no counterpart |
| `reduce_shape:any` | 2040 | 2 differ | agrees |
| `reduce_shape:argmax` | 2040 | agrees | agrees |
| `reduce_shape:argmin` | 2040 | agrees | agrees |
| `reduce_shape:average` | 2040 | no counterpart | no counterpart |
| `reduce_shape:count_nonzero` | 2040 | 85 differ, 1020 none | agrees |
| `reduce_shape:max` | 2040 | 773 differ | agrees |
| `reduce_shape:mean` | 2040 | 171 differ | agrees |
| `reduce_shape:median` | 2040 | 1031 differ | no counterpart |
| `reduce_shape:min` | 2040 | 773 differ | agrees |
| `reduce_shape:nanargmax` | 2040 | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | 2040 | no counterpart | no counterpart |
| `reduce_shape:nanmax` | 2040 | no counterpart | no counterpart |
| `reduce_shape:nanmean` | 2040 | 167 differ | no counterpart |
| `reduce_shape:nanmedian` | 2040 | 1031 differ | no counterpart |
| `reduce_shape:nanmin` | 2040 | no counterpart | no counterpart |
| `reduce_shape:nanpercentile` | 2040 | 1180 differ | no counterpart |
| `reduce_shape:nanprod` | 2040 | no counterpart | no counterpart |
| `reduce_shape:nanquantile` | 2040 | 1180 differ | no counterpart |
| `reduce_shape:nanstd` | 2040 | no counterpart | no counterpart |
| `reduce_shape:nansum` | 2040 | 167 differ | no counterpart |
| `reduce_shape:nanvar` | 2040 | no counterpart | no counterpart |
| `reduce_shape:percentile` | 2040 | 714 differ | no counterpart |
| `reduce_shape:prod` | 2040 | 903 differ | agrees |
| `reduce_shape:ptp` | 2040 | no counterpart | no counterpart |
| `reduce_shape:quantile` | 2040 | 714 differ | no counterpart |
| `reduce_shape:std` | 2040 | 171 differ | agrees |
| `reduce_shape:sum` | 2040 | 167 differ | agrees |
| `reduce_shape:var` | 2040 | 171 differ | agrees |

#### torch

| Rule | Call | Outcome | Count | Smallest call | NumPy | torch |
|---|---|---|---|---|---|---|
| `dot` | `torch.dot` | refused where NumPy answers | 1929 | `dot(a(), a())` | () | RuntimeError |
| `outer` | `torch.outer` | refused where NumPy answers | 7209 | `outer(a(), a())` | (1, 1) | RuntimeError |
| `vecdot` | `torch.linalg.vecdot` | other shape | 90 | `vecdot(a(0,), a(0, 1), axis=0)` | (1,) | (0,) |
| `vecdot` | `torch.linalg.vecdot` | refused where NumPy answers | 180 | `vecdot(a(0,), a(0, 2), axis=0)` | (2,) | RuntimeError |
| `vecdot` | `torch.linalg.vecdot` | answers where NumPy refuses | 3278 | `vecdot(a(), a(), axis=0)` | ValueError | () |
| `tensordot` | `torch.tensordot` | answers where NumPy refuses | 3256 | `tensordot(a(0,), a(1,), 1)` | ValueError | () |
| `clip` | `torch.clamp` | refused where NumPy answers | 85 | `clip(a(), None, None)` | () | RuntimeError |
| `cumulative` | `torch.cumsum` | other shape | 2 | `cumsum(a(), axis=0)` | (1,) | () |
| `swapaxes` | `torch.swapaxes` | answers where NumPy refuses | 4 | `swapaxes(a(), 0, 0)` | AxisError | () |
| `moveaxis` | `torch.moveaxis` | answers where NumPy refuses | 2 | `moveaxis(a(), 0, -1)` | AxisError | () |
| `squeeze` | `torch.squeeze` | answers where NumPy refuses | 325 | `squeeze(a(), axis=(0,))` | AxisError | () |
| `expand_dims` | `torch.unsqueeze` | refused where NumPy answers | 404 | `expand_dims(a(), ())` | () | TypeError |
| `concatenate` | `torch.cat` | answers where NumPy refuses | 222 | `concatenate([a(0,)], axis=1)` | AxisError | (0,) |
| `concatenate` | `torch.cat` | no counterpart | 1686 | `concatenate([], axis=None)` | ValueError | no counterpart |
| `hstack` | `torch.hstack` | answers where NumPy refuses | 72 | `hstack([a(0,), a(0, 0)])` | ValueError | (0, 0) |
| `index` | `a[key]` | other shape | 18 | `a(1, 0, 2)[0, :, array([0, 1])]` | (2, 0) | (0, 2) |
| `index` | `a[key]` | refused where NumPy answers | 291 | `a(0,)[::-1]` | (0,) | ValueError |
| `index` | `a[key]` | answers where NumPy refuses | 147 | `a()[..., ...]` | IndexError | () |
| `repeat` | `torch.repeat_interleave` | refused where NumPy answers | 93 | `repeat(a(), 0, axis=0)` | (0,) | IndexError |
| `pad` | `torch.nn.functional.pad` | refused where NumPy answers | 762 | `pad(a(), 0, mode='edge')` | () | NotImplementedError |
| `pad` | `torch.nn.functional.pad` | answers where NumPy refuses | 15 | `pad(a(), -1, mode='constant')` | ValueError | () |
| `pad` | `torch.nn.functional.pad` | no counterpart | 276 | `pad(a(), [(0, 1), (1, 0)], mode='edge')` | ValueError | no counterpart |
| `diff` | `torch.diff` | refused where NumPy answers | 4 | `diff(a(), n=0, axis=0)` | () | RuntimeError |
| `searchsorted` | `torch.searchsorted` | answers where NumPy refuses | 4 | `searchsorted(a(2, 0), a(2, 3))` | ValueError | (2, 3) |
| `reduce_shape:all` | `torch.all` | answers where NumPy refuses | 2 | `all(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:amax` | `torch.amax` | other shape | 75 | `amax(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:amax` | `torch.amax` | refused where NumPy answers | 90 | `amax(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:amax` | `torch.amax` | answers where NumPy refuses | 2 | `amax(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:amin` | `torch.amin` | other shape | 75 | `amin(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:amin` | `torch.amin` | refused where NumPy answers | 90 | `amin(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:amin` | `torch.amin` | answers where NumPy refuses | 2 | `amin(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:any` | `torch.any` | answers where NumPy refuses | 2 | `any(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:count_nonzero` | `torch.count_nonzero` | other shape | 84 | `count_nonzero(a(0,), axis=(), keepdims=False)` | (0,) | () |
| `reduce_shape:count_nonzero` | `torch.count_nonzero` | answers where NumPy refuses | 1 | `count_nonzero(a(), axis=(0,), keepdims=False)` | AxisError | () |
| `reduce_shape:count_nonzero` | `torch.count_nonzero` | no counterpart | 1020 | `count_nonzero(a(), axis=0, keepdims=True)` | () | no counterpart |
| `reduce_shape:max` | `torch.amax` | other shape | 75 | `max(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:max` | `torch.amax` | refused where NumPy answers | 90 | `max(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:max` | `torch.amax` | answers where NumPy refuses | 2 | `max(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:max` | `torch.max` | refused where NumPy answers | 606 | `max(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:mean` | `torch.mean` | other shape | 165 | `mean(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:mean` | `torch.mean` | answers where NumPy refuses | 6 | `mean(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:median` | `torch.median` | refused where NumPy answers | 1027 | `median(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:median` | `torch.median` | answers where NumPy refuses | 4 | `median(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:min` | `torch.amin` | other shape | 75 | `min(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:min` | `torch.amin` | refused where NumPy answers | 90 | `min(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:min` | `torch.amin` | answers where NumPy refuses | 2 | `min(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:min` | `torch.min` | refused where NumPy answers | 606 | `min(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanmean` | `torch.nanmean` | other shape | 165 | `nanmean(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:nanmean` | `torch.nanmean` | answers where NumPy refuses | 2 | `nanmean(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:nanmedian` | `torch.nanmedian` | refused where NumPy answers | 1027 | `nanmedian(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanmedian` | `torch.nanmedian` | answers where NumPy refuses | 4 | `nanmedian(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:nanpercentile` | `torch.nanquantile` | refused where NumPy answers | 1176 | `nanpercentile(a(), 50.0, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanpercentile` | `torch.nanquantile` | answers where NumPy refuses | 4 | `nanpercentile(a(), 50.0, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:nanquantile` | `torch.nanquantile` | refused where NumPy answers | 1176 | `nanquantile(a(), 0.5, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanquantile` | `torch.nanquantile` | answers where NumPy refuses | 4 | `nanquantile(a(), 0.5, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:nansum` | `torch.nansum` | other shape | 165 | `nansum(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:nansum` | `torch.nansum` | answers where NumPy refuses | 2 | `nansum(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:percentile` | `torch.quantile` | refused where NumPy answers | 710 | `percentile(a(), 50.0, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:percentile` | `torch.quantile` | answers where NumPy refuses | 4 | `percentile(a(), 50.0, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:prod` | `torch.prod` | refused where NumPy answers | 903 | `prod(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:quantile` | `torch.quantile` | refused where NumPy answers | 710 | `quantile(a(), 0.5, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:quantile` | `torch.quantile` | answers where NumPy refuses | 4 | `quantile(a(), 0.5, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:std` | `torch.std` | other shape | 165 | `std(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:std` | `torch.std` | answers where NumPy refuses | 6 | `std(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:sum` | `torch.sum` | other shape | 165 | `sum(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:sum` | `torch.sum` | answers where NumPy refuses | 2 | `sum(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:var` | `torch.var` | other shape | 165 | `var(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:var` | `torch.var` | answers where NumPy refuses | 6 | `var(a(), axis=0, keepdims=True)` | AxisError | () |

#### array-api-strict

| Rule | Call | Outcome | Count | Smallest call | NumPy | array-api-strict |
|---|---|---|---|---|---|---|
| `outer` | `xp.linalg.outer` | refused where NumPy answers | 7209 | `outer(a(), a())` | (1, 1) | ValueError |
| `vecdot` | `xp.vecdot` | refused where NumPy answers | 924 | `vecdot(a(0,), a(0,), axis=0)` | () | ValueError |
| `vecdot` | `xp.vecdot` | answers where NumPy refuses | 42 | `vecdot(a(), a(1,), axis=-1)` | ValueError | () |
| `squeeze` | `xp.squeeze` | no counterpart | 85 | `squeeze(a(), axis=None)` | () | no counterpart |
| `index` | `a[key]` | refused where NumPy answers | 1787 | `a()[True]` | (1,) | IndexError |
| `like` | `xp.zeros_like` | no counterpart | 425 | `zeros_like(a(), shape=2)` | (2,) | no counterpart |

### Exceptions

The exception classes raised where NumPy refuses, by rule and by the kind shaperules gives NumPy's refusal. `none` is where the library never refuses a call that NumPy refuses with that kind, and `no counterpart` where it has no call for the rule.

| Rule | Refusal kind | NumPy | torch | array-api-strict |
|---|---|---|---|---|
| `broadcast_arrays` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` |
| `broadcast_to` | `broadcast-to` | `ValueError` | `RuntimeError` | `ValueError` |
| `broadcast_to` | `broadcast-to-rank` | `ValueError` | `RuntimeError` | `ValueError` |
| `broadcast` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` |
| `clip` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` |
| `column_stack` | `join-empty` | `ValueError` | `RuntimeError` | no counterpart |
| `column_stack` | `join-mismatch` | `ValueError` | `RuntimeError` | no counterpart |
| `column_stack` | `join-rank` | `ValueError` | `RuntimeError` | no counterpart |
| `concatenate` | `axis-out-of-range` | `AxisError` | `IndexError` | `AxisError` |
| `concatenate` | `join-empty` | `ValueError` | `ValueError` | `ValueError` |
| `concatenate` | `join-mismatch` | `ValueError` | `RuntimeError` | `ValueError` |
| `concatenate` | `join-rank` | `AxisError`, `ValueError` | `IndexError`, `RuntimeError` | `AxisError`, `ValueError` |
| `concatenate` | `join-scalar` | `AxisError`, `ValueError` | `RuntimeError` | `AxisError`, `ValueError` |
| `cumulative` | `axis-out-of-range` | `AxisError` | `IndexError` | `AxisError` |
| `diff` | `axis-out-of-range` | `AxisError` | `IndexError` | `AxisError` |
| `diff` | `diff-order` | `ValueError` | `RuntimeError` | `ValueError` |
| `diff` | `diff-scalar` | `ValueError` | `RuntimeError` | `ValueError` |
| `dot` | `dot-core` | `ValueError` | `RuntimeError` | no counterpart |
| `dstack` | `join-empty` | `ValueError` | `RuntimeError` | no counterpart |
| `dstack` | `join-mismatch` | `ValueError` | `RuntimeError` | no counterpart |
| `expand_dims` | `axis-out-of-range` | `AxisError` | `IndexError`, `TypeError` | `AxisError` |
| `expand_dims` | `axis-repeated` | `ValueError` | `TypeError` | `ValueError` |
| `hstack` | `join-empty` | `ValueError` | `RuntimeError` | no counterpart |
| `hstack` | `join-mismatch` | `ValueError` | `RuntimeError` | no counterpart |
| `hstack` | `join-rank` | `ValueError` | `RuntimeError` | no counterpart |
| `index` | `index-broadcast` | `IndexError` | `IndexError` | `IndexError` |
| `index` | `index-ellipsis` | `IndexError` | none | `IndexError` |
| `index` | `index-mask-shape` | `IndexError` | `IndexError` | `IndexError` |
| `index` | `index-out-of-bounds` | `IndexError` | `IndexError` | `IndexError` |
| `index` | `index-too-many` | `IndexError` | `IndexError`, `ValueError` | `IndexError` |
| `index` | `unclassified` | `IndexError` | `IndexError` | `IndexError` |
| `inner` | `inner-core` | `ValueError` | `RuntimeError` | no counterpart |
| `like` | `negative-size` | `ValueError` | `RuntimeError` | none |
| `matmul` | `matmul-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `matmul` | `matmul-core` | `ValueError` | `RuntimeError` | `ValueError` |
| `matmul` | `matmul-scalar` | `ValueError` | `RuntimeError` | `ValueError` |
| `moveaxis` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `moveaxis` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` |
| `moveaxis` | `moveaxis-count` | `ValueError` | `RuntimeError` | `ValueError` |
| `pad` | `pad-empty-axis` | `ValueError` | `NotImplementedError` | no counterpart |
| `pad` | `pad-width` | `ValueError` | `NotImplementedError`, `RuntimeError` | no counterpart |
| `reduce_shape:all` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `reduce_shape:all` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `reduce_shape:amax` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:amax` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:amax` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:amin` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:amin` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:amin` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:any` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `reduce_shape:any` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `reduce_shape:argmax` | `axis-not-integer` | `TypeError` | `TypeError` | `TypeError` |
| `reduce_shape:argmax` | `axis-out-of-range` | `AxisError` | `IndexError` | `AxisError` |
| `reduce_shape:argmax` | `reduce-empty` | `ValueError` | `IndexError` | `ValueError` |
| `reduce_shape:argmin` | `axis-not-integer` | `TypeError` | `TypeError` | `TypeError` |
| `reduce_shape:argmin` | `axis-out-of-range` | `AxisError` | `IndexError` | `AxisError` |
| `reduce_shape:argmin` | `reduce-empty` | `ValueError` | `IndexError` | `ValueError` |
| `reduce_shape:average` | `average-empty` | `ZeroDivisionError` | no counterpart | no counterpart |
| `reduce_shape:average` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:average` | `axis-repeated` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:count_nonzero` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `reduce_shape:count_nonzero` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `reduce_shape:max` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError`, `TypeError` | `AxisError` |
| `reduce_shape:max` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError`, `TypeError` | `ValueError` |
| `reduce_shape:max` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError`, `TypeError` | `ValueError` |
| `reduce_shape:mean` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `reduce_shape:mean` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `reduce_shape:median` | `axis-out-of-range` | `AxisError` | `IndexError`, `TypeError` | no counterpart |
| `reduce_shape:median` | `axis-repeated` | `ValueError` | `TypeError` | no counterpart |
| `reduce_shape:min` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError`, `TypeError` | `AxisError` |
| `reduce_shape:min` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError`, `TypeError` | `ValueError` |
| `reduce_shape:min` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError`, `TypeError` | `ValueError` |
| `reduce_shape:nanargmax` | `axis-not-integer` | `TypeError` | no counterpart | no counterpart |
| `reduce_shape:nanargmax` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:nanargmax` | `reduce-empty` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanargmax` | `unclassified` | `AxisError`, `TypeError`, `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `axis-not-integer` | `TypeError` | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `reduce-empty` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `unclassified` | `AxisError`, `TypeError`, `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmax` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:nanmax` | `axis-repeated` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmax` | `reduce-empty` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmean` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:nanmean` | `axis-repeated` | `ValueError` | `RuntimeError` | no counterpart |
| `reduce_shape:nanmedian` | `axis-out-of-range` | `AxisError` | `IndexError`, `TypeError` | no counterpart |
| `reduce_shape:nanmedian` | `axis-repeated` | `ValueError` | `TypeError` | no counterpart |
| `reduce_shape:nanmin` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:nanmin` | `axis-repeated` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmin` | `reduce-empty` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanpercentile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError`, `TypeError` | no counterpart |
| `reduce_shape:nanpercentile` | `axis-repeated` | `ValueError` | `TypeError` | no counterpart |
| `reduce_shape:nanprod` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:nanprod` | `axis-repeated` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanquantile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError`, `TypeError` | no counterpart |
| `reduce_shape:nanquantile` | `axis-repeated` | `ValueError` | `TypeError` | no counterpart |
| `reduce_shape:nanstd` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:nanstd` | `axis-repeated` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nansum` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | no counterpart |
| `reduce_shape:nansum` | `axis-repeated` | `ValueError` | `RuntimeError` | no counterpart |
| `reduce_shape:nanvar` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:nanvar` | `axis-repeated` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:percentile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError`, `TypeError` | no counterpart |
| `reduce_shape:percentile` | `axis-repeated` | `ValueError` | `TypeError` | no counterpart |
| `reduce_shape:percentile` | `quantile-empty` | `IndexError` | `RuntimeError`, `TypeError` | no counterpart |
| `reduce_shape:percentile` | `unclassified` | `IndexError` | `TypeError` | no counterpart |
| `reduce_shape:prod` | `axis-out-of-range` | `AxisError` | `IndexError`, `TypeError` | `AxisError` |
| `reduce_shape:prod` | `axis-repeated` | `ValueError` | `TypeError` | `ValueError` |
| `reduce_shape:ptp` | `axis-out-of-range` | `AxisError` | no counterpart | no counterpart |
| `reduce_shape:ptp` | `axis-repeated` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:ptp` | `reduce-empty` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:quantile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError`, `TypeError` | no counterpart |
| `reduce_shape:quantile` | `axis-repeated` | `ValueError` | `TypeError` | no counterpart |
| `reduce_shape:quantile` | `quantile-empty` | `IndexError` | `RuntimeError`, `TypeError` | no counterpart |
| `reduce_shape:quantile` | `unclassified` | `IndexError` | `TypeError` | no counterpart |
| `reduce_shape:std` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `reduce_shape:std` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `reduce_shape:sum` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `reduce_shape:sum` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `reduce_shape:var` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `reduce_shape:var` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `repeat` | `axis-out-of-range` | `AxisError` | `IndexError` | `AxisError` |
| `repeat` | `negative-size` | `ValueError` | `RuntimeError` | `ValueError` |
| `repeat` | `repeat-count` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` |
| `reshape` | `reshape-size` | `ValueError` | `RuntimeError` | `ValueError` |
| `reshape` | `reshape-two-unknowns` | `ValueError` | `RuntimeError` | `ValueError` |
| `searchsorted` | `searchsorted-rank` | `ValueError` | `RuntimeError` | `ValueError` |
| `squeeze` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `AxisError` |
| `squeeze` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `squeeze` | `squeeze-size` | `ValueError` | none | `ValueError` |
| `stack` | `axis-out-of-range` | `AxisError` | `IndexError` | `AxisError` |
| `stack` | `join-empty` | `ValueError` | `RuntimeError` | `ValueError` |
| `stack` | `stack-mismatch` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` |
| `swapaxes` | `axis-out-of-range` | `AxisError` | `IndexError` | no counterpart |
| `tensordot` | `axis-out-of-range` | `IndexError` | `IndexError`, `RuntimeError` | `IndexError` |
| `tensordot` | `tensordot-size` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` |
| `tile` | `negative-size` | `ValueError` | `RuntimeError` | `ValueError` |
| `transpose` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` |
| `transpose` | `transpose-count` | `ValueError` | `RuntimeError` | `ValueError` |
| `vecdot` | `vecdot-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `vecdot` | `vecdot-core` | `ValueError` | `RuntimeError` | `ValueError` |
| `vecdot` | `vecdot-scalar` | `ValueError` | none | `IndexError`, `ValueError` |
| `vstack` | `join-empty` | `ValueError` | `RuntimeError` | no counterpart |
| `vstack` | `join-mismatch` | `ValueError` | `RuntimeError` | no counterpart |
| `vstack` | `join-rank` | `ValueError` | `RuntimeError` | no counterpart |
| `where` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` |

### Element types

Cells compared with NumPy over the inputs both have: cells, cells that differ, cells with no call.

| Table | torch: cells, differ, no call | array-api-strict: cells, differ, no call |
|---|---|---|
| unary | 867, 411, 153 | 736, 403, 224 |
| binary | 12,427, 5,631, 578 | 8,704, 4,544, 2,816 |
| reductions | 238, 91, 14 | 182, 47, 26 |
| methods | 0, 0, 602 | 0, 0, 559 |
| products | 1,734, 1,385, 0 | 1,024, 274, 512 |
| ints | 49,929, 27,169, 0 | 37,422, 16,404, 0 |
| result_type | 961, 394, 0 | 841, 469, 0 |
| result_type3 | 0, 0, 4,913 | 4,096, 3,207, 0 |
| can_cast | 196, 57, 0 | 169, 36, 0 |
| operators | 5,376, 1,911, 0 | 4,745, 2,002, 0 |
| all | 71,728, 37,049, 6,260 | 57,919, 27,386, 4,137 |

#### torch

By what changes: refused where NumPy answers 30,712, narrower 3,008, answers where NumPy refuses 2,219, another type 918, wider 192.

| NumPy | torch | Cells | Tables | Example |
|---|---|---|---|---|
| bool | refused | 9,884 | ints 7,813, binary 1,378, operators 666, unary 22, products 5 | `abs(bool)` |
| float64 | refused | 7,837 | ints 6,163, binary 1,031, products 378, operators 140, unary 78, reductions 31, result_type 16 | `abs(py:float)` |
| int64 | refused | 2,597 | ints 1,966, binary 268, products 179, operators 134, result_type 20, reductions 15, unary 15 | `abs(py:int)` |
| float64 | float32 | 2,560 | ints 1,521, binary 609, operators 237, unary 112, result_type 73, products 8 | `acos(int32)` |
| float16 | refused | 2,277 | ints 2,093, binary 142, products 30, operators 8, unary 4 | `frexp(bool (output 0))` |
| float32 | refused | 2,132 | ints 1,827, binary 205, products 80, operators 18, unary 2 | `frexp(int16 (output 0))` |
| complex128 | refused | 1,680 | ints 814, binary 361, products 354, operators 90, unary 36, result_type 20, reductions 5 | `acos(py:complex)` |
| uint64 | refused | 1,096 | ints 672, binary 222, operators 119, products 53, result_type 18, unary 8, reductions 4 | `abs(uint64)` |
| uint32 | refused | 838 | ints 498, binary 178, operators 95, products 41, result_type 14, unary 8, reductions 4 | `abs(uint32)` |
| int32 | refused | 634 | ints 305, binary 147, operators 82, products 77, result_type 12, unary 11 | `frexp(bool (output 1))` |
| complex128 | False | 610 | ints 250, binary 177, operators 108, result_type 71, products 4 | `add(bool, py:complex)` |
| uint16 | refused | 610 | ints 354, binary 134, operators 71, products 29, result_type 10, unary 8, reductions 4 | `abs(uint16)` |
| refused | uint8 | 573 | ints 573 | `add(uint8, int -9223372036854775808)` |
| refused | int8 | 544 | ints 544 | `add(int8, int -9223372036854775808)` |
| False | refused | 540 | ints 304, binary 124, products 72, operators 29, reductions 5, result_type 4, unary 2 | `rint(complex64)` |
| refused | int16 | 382 | ints 382 | `add(int16, int -9223372036854775808)` |
| float64 | float16 | 274 | binary 176, operators 56, result_type 34, products 8 | `add(int32, float16)` |
| int16 | refused | 239 | ints 173, products 41, binary 15, operators 10 | `fmax(int16, py:int)` |
| refused | int32 | 220 | ints 220 | `add(int32, int -9223372036854775808)` |
| float16 | float32 | 191 | unary 84, ints 54, binary 53 | `acos(bool)` |
| bool | not covered | 142 | binary 142 | `equal(bool, bool)` |
| int8 | refused | 140 | ints 95, binary 25, products 11, operators 9 | `bitwise_left_shift(bool, bool)` |
| float32 | float16 | 138 | binary 88, operators 28, result_type 18, products 4 | `add(int16, float16)` |
| refused | uint16 | 136 | ints 136 | `bitwise_and(uint16, int -9223372036854775808)` |
| uint8 | refused | 112 | ints 82, binary 15, products 11, operators 4 | `fmax(uint8, py:int)` |

55 more changes, of 663 cells, are in `tools/comparison.json`.

#### array-api-strict

By what changes: refused where NumPy answers 27,210, answers where NumPy refuses 132, another type 44.

| NumPy | array-api-strict | Cells | Tables | Example |
|---|---|---|---|---|
| bool | refused | 9,011 | ints 6,327, binary 1,727, operators 908, unary 43, products 4, reductions 2 | `abs(bool)` |
| float64 | refused | 8,954 | ints 5,326, binary 1,528, result_type3 1,171, operators 489, result_type 175, unary 166, products 70, reductions 29 | `abs(py:float)` |
| complex128 | refused | 3,078 | result_type3 1,399, ints 696, binary 471, operators 246, result_type 145, products 86, unary 33, reductions 2 | `acos(py:complex)` |
| int64 | refused | 2,360 | ints 2,075, binary 85, result_type3 73, operators 46, products 42, unary 16, result_type 13, reductions 10 | `abs(py:int)` |
| float32 | refused | 1,410 | ints 780, binary 300, result_type3 150, operators 80, unary 50, result_type 40, products 8, reductions 2 | `acos(int16)` |
| float16 | refused | 898 | ints 744, binary 78, unary 76 | `acos(bool)` |
| False | refused | 596 | result_type3 240, ints 138, binary 108, operators 60, result_type 40, products 8, reductions 2 | `add(bool, complex64)` |
| int32 | refused | 151 | result_type3 48, binary 34, ints 28, operators 24, products 8, result_type 8, unary 1 | `reciprocal(int32)` |
| uint64 | refused | 135 | binary 34, ints 30, result_type3 30, operators 24, products 8, result_type 8, unary 1 | `reciprocal(uint64)` |
| int16 | refused | 125 | binary 34, result_type3 30, operators 24, ints 20, products 8, result_type 8, unary 1 | `reciprocal(int16)` |
| int8 | refused | 117 | binary 43, operators 29, ints 12, result_type3 12, products 8, result_type 8, unary 5 | `conj(bool)` |
| uint32 | refused | 99 | binary 34, operators 24, result_type3 24, products 8, result_type 8, unary 1 | `reciprocal(uint32)` |
| not covered | refused | 96 | ints 96 | `abs(int -2**1024 - 2**970 (about))` |
| uint16 | refused | 93 | binary 34, operators 24, result_type3 18, products 8, result_type 8, unary 1 | `reciprocal(uint16)` |
| uint8 | refused | 87 | binary 34, operators 24, result_type3 12, products 8, result_type 8, unary 1 | `reciprocal(uint8)` |
| True | False | 36 | can_cast 36 | `can_cast(bool, int8)` |
| refused | float32 | 36 | ints 36 | `add(float32, int 2**1024 - 2**970 (about))` |
| refused | float64 | 36 | ints 36 | `add(float64, int 2**1024 - 2**970 (about))` |
| refused | bool | 32 | ints 32 | `equal(float32, int 2**1024 - 2**970 (about))` |
| refused | False | 14 | ints 14 | `add(complex64, int 2**1024 - 2**970 (about))` |
| refused | complex128 | 14 | ints 14 | `add(complex128, int 2**1024 - 2**970 (about))` |
| float16 | int8 | 1 | unary 1 | `rint(int8)` |
| float16 | uint8 | 1 | unary 1 | `rint(uint8)` |
| float32 | int16 | 1 | unary 1 | `rint(int16)` |
| float32 | uint16 | 1 | unary 1 | `rint(uint16)` |

4 more changes, of 4 cells, are in `tools/comparison.json`.

#### The types NumPy does not have

torch, `result_type` of an array of the type with an array of another:

- `bfloat16`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `bfloat16` → bfloat16; with `float16`, `float32` → float32; with `float64` → float64; with `complex64`, `complex32` → False; with `complex128` → complex128; with `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused.
- `complex32`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `float16`, `complex32` → complex32; with `uint16`, `uint32`, `uint64`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float32`, `complex64`, `bfloat16` → False; with `float64`, `complex128` → complex128.
- `float8_e4m3fn`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float8_e4m3fn` → float8_e4m3fn.
- `float8_e5m2`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float8_e5m2` → float8_e5m2.
- `float8_e4m3fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float8_e4m3fnuz` → float8_e4m3fnuz.
- `float8_e5m2fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e8m0fnu` → refused; with `float8_e5m2fnuz` → float8_e5m2fnuz.
- `float8_e8m0fnu`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz` → refused; with `float8_e8m0fnu` → float8_e8m0fnu.

### Every public name

The 102 names of `shaperules.__all__`:

- **Measured** (43): `arg_reduce` (through the grid of `reduce_shape` (`argmax`, `argmin`)), `broadcast`, `broadcast_arrays`, `broadcast_pair` (through the grid of `broadcast`), `broadcast_to`, `can_cast` (through element types), `clip`, `column_stack`, `concatenate`, `cumulative`, `diff`, `dot`, `dstack`, `DTYPES` (through element types), `dtypes` (through element types), `expand_dims`, `hstack`, `index`, `inner`, `like`, `matmul`, `moveaxis`, `outer`, `pad`, `product_dtype` (through element types), `reduce` (through the grid of `reduce_shape` (`sum`, `max`, `mean`)), `reduce_dtype` (through element types), `reduce_shape`, `repeat`, `reshape`, `result_type` (through element types), `searchsorted`, `squeeze`, `stack`, `swapaxes`, `tensordot`, `tile`, `transpose`, `ufunc_dtype` (through element types), `ufunc_dtypes` (through element types), `vecdot`, `vstack`, `where`.
- **Neutral, with no library behaviour** (45): `ANY`, `ANY_RUN`, `AnyDim`, `as_shape`, `Case`, `Cases`, `cases`, `Condition`, `Dim`, `dim`, `DimLike`, `dims`, `Doubt`, `Edit`, `Facts`, `facts`, `Floor`, `fmt`, `fmt_shape`, `Form`, `forms`, `fresh`, `IntArray`, `is_known`, `Known`, `Mask`, `Outcome`, `parse`, `PolyForm`, `Refusal`, `Refused`, `Repair`, `RuleError`, `Run`, `Shape`, `shape`, `ShapeLike`, `ShapeRefused`, `ShapeUnknown`, `Sizes`, `Split`, `substitute`, `substitute_shape`, `sym`, `Unknown`.
- **Not measured** (14): `argwhere`, `flatnonzero`, `FoundRule`, `function_shape`, `functions`, `Layout`, `layout`, `match_pair`, `nonzero`, `normalize_axes`, `normalize_axis`, `reduce_shape_names`, `repairs`, `slice_length`.

<!-- End of the generated part. -->

[issue #31]: https://github.com/sofeikov/shaperules/issues/31

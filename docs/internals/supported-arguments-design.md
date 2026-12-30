# Supported arguments and multi-fault refusals: design

!!! note "Status: built"

    Everything on this page is built. It records the second cut of argument forms after [#186](https://github.com/sofeikov/shaperules/issues/186), the gating of the surfaces #186 left open (`dtypes`, `layout` and the size and fact helpers), and the contract for calls with more than one fault. For the current rules, read [Supported arguments](../reference/arguments.md) and [Refusals](../reference/refusals.md).

## Why a second cut

[#186](https://github.com/sofeikov/shaperules/issues/186) put one exact-type gate in front of every public rule and turned away floats, `IntEnum` members, `__index__` objects, generators, sets, namedtuples, `np.matrix` and masked arrays. Four classes of edge case remained, none of which people write by hand, yet automated probes and coding agents kept uncovering mismatches in them across NumPy, torch and JAX:

- **NumPy arrays, `np.uint64`, `np.bool_` and overflowing integers in control arguments.** Keeping `np.ndarray` (0-d, 1-d, 2-d), `np.uint64`, `np.bool_` and unbounded integers (`2**31`, `2**40`, `2**70`) forced the rules to model NumPy's `C int` and `intp` overflow exceptions, `uint64` wrapping in `repeat` and `tile`, NumPy 2.1 vs 2.3 `np.bool_` differences in `keepdims`, and per-library narrowing for `declared_types` and `Indexing.numpy_bool`.
- **Lists of axes in NumPy reductions, nested or mixed index lists, and ragged pad widths.** Allowing `axis=[0]` under NumPy required modelling C reductions vs Python wrappers and `nanmedian`'s empty-axis split; allowing arbitrarily nested lists mixing ints, bools, `uint64` and 0-d arrays in `index` required emulating `np.asarray`'s full dtype-promotion rules; allowing ragged `pad_width` like `([1], 1)` required emulating NumPy's ragged-array check.
- **Ungated public surfaces.** `dtypes` left `DTYPE`, `DTYPE_NAME` and `CASTING` unchecked (duck-typing `getattr(x, "name")`, accepting `bytes` casting rules like `b"safe"`, constructing `ZeroD(300)` or `ZeroD(10**5000)`, and probing object-only `np.frompyfunc` ufuncs); `layout` was outside `_gate.py` entirely; and `dims.dim`, `dims.as_shape`, `dims.sym`, `Run`, `Facts`, `IntArray` and `Mask` still accepted `__index__` objects, arbitrary iterables (`range`, sets, generators) and non-identifier names such as `"if"` or `"3"`.
- **Multi-fault error ordering.** When a call violates two independent rules at once (`reduce((3, 1), (0, 0, 5))`, `stack([(1, 2), (1, 3)], axis=2**40)`, `a[::0, 9]`), modelling which fault NumPy's C implementation happens to hit first created an $O(N^2)$ surface of cross-version and cross-library mismatches that neither humans nor static analysers depend on.

## What is kept for real users and clients

Every cut was checked against strict runtime clients ([Writing a client](../guide/clients.md)), static analysers and idiomatic NumPy/torch/JAX code. Five things are deliberately kept:

- **Single-fault `refusal.raises`.** Strict clients re-raise `RAISES[answer.refusal.raises]` eagerly so callers' `except ValueError:` / `except IndexError:` blocks agree with the library. Only calls with two or more simultaneous faults drop the ordering guarantee.
- **Signed and small unsigned NumPy integer scalars (`int8`–`int64`, `uint8`–`uint32`).** Real NumPy code passes `np.argmax(...)` or `arr[0]` (`np.int64`) directly as an axis, count or index. Only `np.ndarray`, `np.uint64` and `np.bool_` are cut from control arguments.
- **Practical integer ceilings for axes, sizes and control arguments.** Real 64-bit workloads have multi-billion-element arrays (`> 2**31`), so shape sizes and strides allow `[-10**15, 10**15]` (including literal constants in size strings and `PolyForm` formulas). Axis/`diff.n`/`tensordot`-count arguments use `[-1024, 1024]` (keeping out-of-range axis refusals while excluding `NPY_RAVEL_AXIS = -2**31`), `rank` arguments use `[0, 32]`, and control arguments (`repeats`, `reps`, `pad_width`, `kth`, slice bounds, integer index items and index lists) use `[-10**9, 10**9]`, safely below signed 32-bit overflow.
- **`list` where people write lists.** `transpose(s, [1, 0])`, `moveaxis`, `expand_dims`, `squeeze`, `torch` reductions (`torch.sum(x, [0, 1])`) and flat, non-empty, homogeneous `list[int]` or `list[bool]` in `index` (`a[[0, 2]]`, `a[[True, False]]`) stay supported.
- **Python scalar literals in `dtypes`, including `True`/`False`.** Callers evaluating `x + True` pass literal Python booleans alongside `1` and `1.5`.

## Part 1: Tightened gate forms and integer bounds

All checks live in `shaperules._gate` and raise `sr.UnsupportedArgument` (a `TypeError`), never `Refused`:

1. **Control integers (`_is_scalar_int`).** Exact Python `int` or a NumPy integer scalar other than `np.uint64` and `np.timedelta64`. No `np.ndarray` of any rank, no `np.uint64`, no `bool`, no `np.bool_`, no `int` subclasses, no `__index__` objects.
2. **Value bounds at the gate.**
   - Axis-like kinds (`INTEGER`, `AXES`, `REDUCED_AXES`, `TRANSPOSE_AXES`, `TENSORDOT_AXES`): every integer must lie in `[-1024, 1024]`.
   - Size-like kinds (`SIZE`, `STRIDE`, `SHAPE`, `SHAPE_OR_NONE`, `OPERAND`, `NEW_SHAPE`, `NEW_SHAPE_OR_NONE`, `SHAPES`, `function_shape.operands`): every integer, and every literal constant, coefficient and floor divisor inside size strings and `PolyForm` formulas, must lie in `[-10**15, 10**15]`.
   - Control-argument kinds (`COUNTS`, `KTH`, `PAD_WIDTH`, `INDEX_KEY`, `SLICE`): every integer, and every literal constant, coefficient and floor divisor inside formula strings and `PolyForm` formulas, must lie in `[-10**9, 10**9]`.
   - Rank, key-length and operand ceilings (`MAX_AXES = 32`, `MAX_KEY = 32`, `MAX_OPERANDS = 32`): input shapes, `rank` arguments, axis sequences, `Mask`/`IntArray` shapes, index-key tuples, and variadic shape operands (`broadcast`, `broadcast_arrays`, joins, stacks, `repairs`) are each capped at 32 items.
   - Huge integers refused by the gate are formatted by bit length in `_gate._shown` so formatting never hits Python's `int_max_str_digits` limit.
3. **Booleans (`BOOL`, `KEEPDIMS`, `INDEX_KEY`).** Exact Python `bool` only across all libraries—never `np.bool_` and never a 0-d bool `ndarray`.
4. **Reduction axes (`REDUCED_AXES`).** Under any library whose `several_axes` restricts reductions to tuples or static hashable axes (`SeveralAxes.TUPLE` or `SeveralAxes.STATIC`—both NumPy and JAX), `REDUCED_AXES` accepts `None`, one axis integer, or a `tuple` of them—not a `list`. Under torch (`SeveralAxes.LIST`), `list` stays supported.
5. **Index lists (`INDEX_KEY`).** A `list` in an index key (alone or inside a `tuple`) must be non-empty and flat, holding either only exact Python `int` values in `[-10**9, 10**9]` or only exact Python `bool` values—never nested, never empty, never mixed `bool`+`int`, and never holding NumPy scalars or arrays.
6. **Pad widths (`PAD_WIDTH`).** One size, a non-empty `tuple`/`list` of sizes, or a non-empty `tuple`/`list` of non-empty `tuple`/`list`s of sizes all of the same length (no ragged `([1], 1)`, no empty `()` or `((),)`, no 2-d arrays).
7. **Tensordot axes (`TENSORDOT_AXES`).** One axis integer, or a 2-element `tuple`/`list` whose two items are each an axis integer or a `tuple`/`list` of axis integers (no 1-d or 2-d arrays).
8. **Simplified per-library narrowing.** Because `np.ndarray` and `np.bool_` are unsupported under NumPy too, `narrowing` only narrows `REDUCED_AXES` (NumPy and JAX), `TRANSPOSE_AXES` (torch and JAX: no single int) and `OPERAND` (torch: no NumPy integer scalar in `broadcast`).

## Part 2: Gating `dtypes`, `layout` and the helpers

1. **Element types (`shaperules.dtypes`).**
   - `DTYPE_NAME` checks `type(x) is str`.
   - `CASTING` checks `type(x) is str` (dropping `bytes` casting rules such as `b"safe"`).
   - `DTYPE` checks exact allowed forms: `str`, Python number types `{bool, int, float, complex}`, exact Python scalar values `{bool, int, float, complex}`, `ZeroD`, `np.dtype` instances, `np.generic` subclasses, and `torch.dtype` instances. `canonical()` and `given_name()` stop duck-typing arbitrary objects via `getattr(x, "name")`.
   - `ZeroD.__init__` validates that its `dtype` is a concrete array element type (`str`, the type `bool`, `np.dtype`, a `np.generic` subclass, or `torch.dtype`), raising `UnsupportedArgument` for Python values (`ZeroD(300)`), weak types (`ZeroD(int)`), nested `ZeroD` or arbitrary objects.
   - `dtypes.ufunc_table` and `register_ufunc` support 1 to 4 inputs (`MAX_UFUNC_NIN = 4`, bounding table sizes at $17^4$ cells per output), and `ufunc_table` refuses ufuncs whose loops are all object loops (`np.frompyfunc`), raising `ValueError`.
2. **Layouts (`shaperules.layout`).**
   - Every public function in `shaperules.layout` (`c_order`, `f_order`, `text`, `index`, `transpose`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `c_contiguous`, `f_contiguous`, `reshape`, `ravel`, `overlap`, `in_place`) is gated through `_gate.LAYOUT_TABLE` using a new `LAYOUT` kind (`type(x) is Layout`) and `STRIDE` kind (a size-range scalar integer, `str`, `PolyForm` or `AnyDim`).
   - `Layout.__init__` checks exact sequence/size/stride types.
   - `layout._is_int`'s private `__index__` / 0-d array / `np.bool_` classification is removed.
3. **Helpers and builders (`dims`, `facts`, `IntArray`, `Mask`).**
   - `dims.dim` removes `__index__` duck typing and accepts only exact supported size forms (plain `int` or non-`uint64` NumPy integer scalar, `str`, `PolyForm`, `AnyDim`), rejecting `bool`, `np.bool_`, `int` subclasses, `np.uint64`, `np.ndarray` and `__index__` objects with `TypeError`.
   - `dims.as_shape` accepts only `str`, exact `tuple`, exact `list`, or `torch.Size`—not `set`, `range`, generators, dicts, `bytes` or namedtuples. This automatically gates `IntArray(shape)` and `Mask(shape, length)` as well.
   - `dims.sym` and `dims.Run` enforce `_readable(name)` (non-empty dot-separated Python identifiers that are not Python keywords), rejecting `"if"`, `"None"`, `"3"`, `"a+b"` and user-supplied `"#"`. `dims.fresh(label)` validates `label` with `_readable` and creates internal `label#N` atoms directly via `forms.atom`.
   - `Facts.at_least`, `at_most`, `equal` and `rank_at_least` accept only exact supported scalar integers (no `__index__`, `IntEnum`, `np.uint64` or `ndarray`).

## Part 3: Multi-fault refusal contract

When a call violates one rule, `shaperules` returns `Refused` with that rule's `kind` and the library's exception class in `raises`. When a call violates two or more rules at once, `shaperules` returns `Refused` for one of them and makes no promise about which fault the library checks first (nor which of their exception classes wins).

- `docs/reference/refusals.md` and `docs/guide/shape-rules.md` state this contract plainly.
- `tests/test_fault_pairs.py` continues to hold every single-fault call strictly to NumPy (exact shape or exact `kind` and `raises`), while holding every two-fault call to the contract: if NumPy raises, the rule must refuse (never answer `Known`), and if NumPy succeeds, the rule must agree.

## Part 4: Dead machinery removed and verification

Because the gate enforces bounds and excludes arrays, `np.uint64`, `np.bool_` and ragged/mixed inputs before any rule runs:

- `_read.wide_axes`, `_read.past_intp_in`, `_read.keepdims_read`, `NPY_RAVEL_AXIS` plumbing, `functions._numpy_reps`/`_numpy_tile`/`_numpy_repeat_overflow`, control-argument `int32`/`int64` overflow emulation guards in `_dialect.py`, `functions.py` and `indexing.py`, 64-index-array / 128-key-item tracking in `indexing.py` (`Indexing.max_key`, `Indexing.max_index_arrays`) and 32-axis operand-limit tracking in `_dialect.py` (`Library.operand_axes`) have been removed, while keeping shape-size `int32` checks for MLX (`broadcast`, `like`, `reshape`, `broadcast_to`) and JAX32 (`index` axis sizes, `searchsorted`, and `repeat` count totals) as well as narrow NumPy scalar overflow guards intact.
- `tools/check_profile.py` treats `UnsupportedArgument` on legacy grid entries (`[]`, `([[], []],)`) as out of scope rather than a failure, leaving `tools/comparison.json`'s grid counts untouched.
- Verified with `uv run ruff check .`, `uv run mypy` (strict), `uv run pytest` (full NumPy suite, matrices, doctests and markdown check), and the PR's CI jobs for torch and JAX.

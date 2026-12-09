# Operators and 0-d operands: design

This page is the design for [#58](https://github.com/sofeikov/shaperules/issues/58), the last sub-issue of [#31](https://github.com/sofeikov/shaperules/issues/31): the element-type rules answering for operator forms, `a + 1` rather than `add(a, 1)`, and for operands that are arrays with no axes. Nothing here is built yet. Step 1 of [Other libraries: design](other-libraries-design.md) measured part of both, and `tools/compare_libraries.py` asks it of every library, as [Other libraries: measured](other-libraries.md#element-types) lists: `result_type` with a 0-d array of each type among its inputs (`ZERO_D`, `pair_inputs`), and the operator forms (`BINARY_OPERATORS`, `UNARY_OPERATORS`, the `operators` table) on 1-element arrays and Python numbers on either side. What is missing is what this page measures: a 0-d operand of a ufunc or a product, where the measurement asks only `result_type`; an operator held against its own function, where the measurement asks each library's operators only beside NumPy's; and any rule that answers for either. Then it proposes how the rules are asked and where the answers come from. The questions for review are at the end.

## What was measured

A probe asked NumPy 2.5.5, torch 2.15.0 on the CPU and JAX 0.12.1 in both modes, eagerly, about the 18 binary ufuncs that have a Python operator (`+ - * / // % ** & | ^ << >> < <= > >= == !=`), over 11 element types (`bool`, `uint8`, the four signed ints, the three floats and the two complex types) and the four Python numbers (`True`, `2`, `2.5`, `1j`). For each pair it compares the function of two arrays with the function given an array with no axes, in either place or both, and the function with the operator, with an array or a Python number on either side. A second probe holds torch's 0-d operands against candidate rules over 17 functions, some without operators (`maximum`, `atan2`, `hypot`, `copysign`, `logaddexp`, `fmod`). The scripts are in the session notes of #56, `issue-58-probes/`; the implementation makes the same questions part of the generator.

| Library | A 0-d operand changes a cell | An operator differs from its function |
|---|---|---|
| NumPy | none of 2,178 | 1 of 792 cells with a Python number, none with two arrays |
| torch | 167 of 2,178 with the 0-d operand on either side; none with both 0-d | 265 of 792 cells with a Python number, all with the number on the left; none with two arrays or the number on the right |
| JAX, 32-bit | 13, all `power` with a 0-d integer exponent | none |
| JAX, 64-bit | 15, all `power` with a 0-d integer exponent | none |

NumPy follows NEP 50: an array with no axes promotes as any array of its type, and an operator is its ufunc but for one cell. `ndarray.__pow__` sends the Python int `2` to `square`, so `bool_array ** 2` is `int8` where `np.power(bool_array, 2)` is `int64`. A probe of every type against the exponents `-1`, `0`, `0.5`, `1`, `2`, `3`, their float forms and `True` finds no other: it is that int's value and that type alone.

JAX promotes a 0-d array as an array. Its 13 and 15 cells are `jnp.power` with an integer exponent that is concrete, which JAX turns into `lax.integer_pow`: `power(uint8, 0-d int8)` is `uint8` where two arrays give `int16`, and a `bool` base gives `int32` in both modes. Traced under `jit`, the exponent is not concrete and the cell is the arrays' one, so these cells depend on whether the call is traced.

torch has both, and they are its own:

- **A 0-d operand** is read below every dimensioned operand. In the 167 cells it changes, it gives the type a Python number of its kind gives (`int8` array plus a 0-d `int64` is `int8`, as `int8` plus `2` is). But that is not a rule over the existing cells. Over the 17 functions, it holds in 1,755 of 2,057 cells and fails in 302: functions that refuse a Python number, `maximum` among them, take a 0-d tensor and promote it so; and a 0-d operand of a higher category gives the Python number's answer in some cells and the arrays' in others (`float16` with a 0-d `complex64` is `complex32`, as with `1j`, but `int8` with a 0-d `float64` is `float64`, as with a `float64` array, where `int8` with `2.5` is `float32`). Two 0-d operands promote as arrays.
- **An operator with a Python number on the left** answers where the function does not: `torch.lt(1, t)` is a `TypeError`, `1 < t` is `t > 1`. Of the 265 cells, 264 are the function's cell with the operands swapped and, for a comparison, the comparison reflected. The other is `1j / t` of a `float16` tensor, which torch computes as `reciprocal(t) * 1j` and answers `complex32`, where `true_divide` refuses `complex` with `float16` either way round. With the number on the right, and with two tensors, every operator answers as its function.
- **The unary operators** `-t`, `~t` and `abs(t)` refuse the same types as `neg`, `bitwise_not` and `abs`, but not always with the same class: `~` of a float tensor raises `TypeError`, where `bitwise_not` raises `NotImplementedError`.

A 0-d operand of a product is refused where the product needs an axis: `matmul` of a 0-d array and a vector raises `ValueError` in NumPy and JAX and `RuntimeError` in torch, and `vecdot` raises `ValueError` in NumPy and `IndexError` in JAX. torch's `vecdot` broadcasts its operands first and takes a 0-d operand either way round, giving a 0-d result.

## The proposal

### Asking

- **A 0-d operand** is written `sr.dtypes.ZeroD("int64")`, a frozen value accepted wherever two operands meet: `ufunc_dtype`, `ufunc_dtypes`, `result_type` and `product_dtype`. A reduction has one operand, which a 0-d array does not change. Under NumPy it reads as its type, so every NumPy answer and the golden capture stay the same. `product_dtype` refuses it for `matmul` under every library and for `vecdot` under NumPy and JAX, as it refuses a Python number there (`matmul-scalar`), with each library's class; torch's `vecdot` takes it.
- **An operator form** is asked with a keyword, `ufunc_dtype("less", 1, "int8", operator=True)`, on `ufunc_dtype` and `ufunc_dtypes`, for a ufunc that has an operator, binary or unary; for any other the answer is `Unknown`, naming it. A keyword keeps NumPy's names and adds no second spelling of each ufunc, as `"__lt__"` or `"<"` would.

### Answering

- **Generated, not derived.** torch's 0-d cells follow no rule over the cells it has, so they are generated, as Part 3 of the design planned: the generator asks each binary ufunc, product and `result_type` with a 0-d operand of each type in either place, and keeps a 0-d input code for a type only where it changes a cell. Under the code registry's rule, the codes are appended and NumPy's 14 keep their characters; NumPy's and JAX's tables gain none. A 0-d operand under NumPy or JAX reads as its type, but for JAX's `power` below.
- **Operators: the function, a rule, and the cells it misses.** An operator answers as its function, with two arrays or a Python number on the right. `ElementTypes` gains `operators_reflect: bool`, True for torch: with a Python number on the left, an operator answers as its function where the function takes the number there, and as the function of the operands swapped, the comparison reflected, otherwise. What neither gives is generated per library as a table of operator exceptions, keyed by the operator and its operands' types: torch's `1j / float16` and its unary operators' classes. The generator proves the rest over every operator and type, and `--check` fails when a new version adds a cell no table holds.
- **NumPy's `bool ** 2` is a cell by value, and #57's.** #58 adds the operator rows, typed by element type; #57's asker ([Python ints by value: design](int-values-design.md)) generates the by-value profiles of every row, the operator rows among them, so `**` of `bool` and a Python int is an int profile there: `int64` at 0 and 1, `int8` at 2, `int64` from 3 on, with a probe at 3 that #57 adds to `INT_PROBES` once the operator rows exist. Whichever of the two lands second regenerates.
- **JAX's `power`** with a 0-d integer exponent answers `Unknown` in the 13 and 15 cells where the eager and traced answers differ, a `JAX_BUGS` guard as [#57's design](int-values-design.md) guards `isfinite` and `isinf`, with the traced cell as the likely reading: the rules never answer `Known` where the library may do otherwise.
- **The comparison and CI.** `tools/compare_libraries.py` gains the 0-d ufunc and product questions and the operator held against its function, so the page shows them per library and the `libraries` jobs hold them; `tools/generate_tables.py --check` holds the generated 0-d cells and the operator exceptions on the pinned versions.

### What it changes

- New: `ZeroD`, the `operator` keyword, `ElementTypes.operators_reflect`, 0-d input codes in `torch_types.py`, a table of operator exceptions per library, and a `JAX_BUGS` guard for `power`.
- Regenerated: `torch_types.py`, and the operator rows of each library's tables, and with them whatever #57 regenerates in the same files. Whichever lands second regenerates rather than merging by hand, as #57's design says.
- Unchanged: every answer without `ZeroD` or `operator=True`, the golden capture, NumPy's and JAX's ufunc tables.

## Questions for review

1. **The spelling of a 0-d operand.** `sr.dtypes.ZeroD("int64")`, a value like `Mask` and `IntArray`; or a string form such as `"int64[]"`; or a keyword naming the 0-d operands by place, `zero_d=(1,)`?
2. **The operator form.** The keyword `operator=True`; or the operator's own name, `ufunc_dtype("<", 1, "int8")`; or a rule of its own, `operator_dtype("<", 1, "int8")`, which would also take `@`?
3. **Order with #57.** Both regenerate `torch_types.py`, and #57's profiles of the operator rows need #58's rows. Build #58 after #57 lands, or before?

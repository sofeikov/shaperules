# Python ints by value: design

!!! note "Status: built"

    Built for 0.16.0 ([issue #57]). The page is kept as the record of the measurement and the decisions; Part 1 reads as it was written, before the build. Two numbers have moved since: `INT_PROBES` holds 34 values, not 33, since [#58] added the probe 3, and NumPy's tables hold 73 distinct profiles. For what the rules answer now, read [Python integers by value](../guide/dtypes.md#python-integers-by-value) and, for each library, [JAX](../guide/jax.md) and [torch](../guide/torch.md).

This page is the design for [issue #57], part 9 of [Other libraries: design](other-libraries-design.md): how each library judges a Python int operand by its value. It is built as Part 2 says, with the user's decisions at the end of the page. Part 1 is the measurement the design was made from, and reads as it was written, before the build: then only NumPy was judged by value, through the tables `INT_PROBES`, `INT_PROFILES` and `INT_CELLS` that `tools/generate_tables.py` writes into `_tables.py`, and under torch and JAX `ufunc_dtype`, `ufunc_dtypes`, `result_type` and `product_dtype` answered `Unknown` for a Python int operand, with the answer for a small int as the likely one.

Part 1 measures what the three libraries do. Part 2 proposes how the rules learn it, and the page ends with the decisions left to the user.

## 1. What the libraries do

### How it was measured

Two sources, both on the versions of `tools/libraries-pinned.txt`: NumPy 2.5.5, torch 2.15.0 on the CPU and JAX 0.12.1 in both modes.

- **The ufuncs.** `tools/comparison.json` already holds, for every library, what `tools/generate_tables.py` asks NumPy to write its by-value tables: every ufunc that has a counterpart, every combination of inputs, and each Python int operand at each of the 33 values of `INT_PROBES`, another Python int being 2 and every array a 1-element one. It is the `ints` table of [Other libraries: measured](other-libraries.md). Every count below is read from it.
- **The other rules.** A probe script, not kept, called `result_type`, `where`, `clip`, `tensordot` and a lone int in each library at 23 values from `-(2**1024 - 2**970)` to `2**1024 - 2**970`, beside an array of each of nine types. Part 2 makes these questions of the generator, so the script has no use once it is built.

A "slot" below is one Python int operand of one ufunc in one combination of inputs: `add(int8, INT)` and `add(INT, int8)` are two slots. Its profile is the cell at each probe.

### Three shapes of profile

| | NumPy | torch | JAX, 32-bit | JAX, 64-bit |
|---|---:|---:|---:|---:|
| slots | 1,554 | 2,114 | 2,345 | 2,345 |
| distinct profiles | 45 | 53 | 60 | 71 |
| a window, `OverflowError` outside it, the table's answer inside | 1,161 | 810 | 2,293 | 2,293 |
| the same at every probe | 324 | 1,175 | 32 | 32 |
| changes by value inside the window | 69 | 129 | 20 | 20 |

The windows say where each library stops accepting an int at all:

| Library | Window | Depends on |
|---|---|---|
| NumPy | the range of the type the int is cast to: $[-128, 127]$ beside `int8`, $[0, 2^{64})$ beside `uint64`, below $2^{1024} - 2^{970}$ beside a float | the other operand's type |
| torch | $[-2^{63}, 2^{64})$, what fits an `int64` or a `uint64`, for 810 slots | nothing |
| JAX | its default integer's range, $[-2^{31}, 2^{31})$ in 32-bit mode and $[-2^{63}, 2^{63})$ in 64-bit mode, for 2,291 slots; $[-2^{63}, 2^{64})$ in both modes for the other 2 | the mode only, not the other operand, except for those 2 |

JAX's other 2 windows are `pow` and `power` with the Python int as the base and another Python int, 2, as the exponent. JAX reads that int as torch does, $[-2^{63}, 2^{64})$ in both modes, and wraps it: `jnp.power(2**40, 2)` is `int32` 0 in 32-bit mode, and in 64-bit mode `jnp.power(2**63, 2)` is `int64` where `jnp.add(2**63, 2)` raises `OverflowError`. So "JAX takes any int in its default integer's range" holds for every slot but these.

Inside its window torch and JAX both wrap: `int8` plus 1000 is `int8` holding -23 in both. Neither changes the result type by value inside the window. The 1,175 slots torch answers the same at every probe are all a `TypeError` at every value, such as `torch.sin(1)`, which takes no Python number.

### A Python int beside an array

Beside `int8`:

| Value | NumPy | torch | JAX, 32-bit | JAX, 64-bit |
|---|---|---|---|---|
| 127 | `int8` | `int8` | `int8` | `int8` |
| 1000 | `OverflowError` | `int8`, wrapped | `int8`, wrapped | `int8`, wrapped |
| `2**31` | `OverflowError` | `int8` | `OverflowError` | `int8` |
| `2**63` | `OverflowError` | `int8` | `OverflowError` | `OverflowError` |
| `2**64` | `OverflowError` | `OverflowError` | `OverflowError` | `OverflowError` |
| `-2**63 - 1` | `OverflowError` | `OverflowError` | `OverflowError` | `OverflowError` |

Beside `float32`:

| Value | NumPy | torch | JAX, 32-bit | JAX, 64-bit |
|---|---|---|---|---|
| `2**31` | `float32` | `float32` | `OverflowError` | `float32` |
| `2**63` | `float32` | `float32` | `OverflowError` | `OverflowError` |
| `2**64` | `float32` | `OverflowError` | `OverflowError` | `OverflowError` |
| `2**1000` | `float32` | `OverflowError` | `OverflowError` | `OverflowError` |

Beside `bool`, or beside another Python int, where the int sets the result type (`int64` in NumPy and torch, the default integer in JAX):

| Value | NumPy | torch | JAX, 32-bit | JAX, 64-bit |
|---|---|---|---|---|
| `2**31` | `int64` | `int64` | `OverflowError` | `int64` |
| `2**63` | `OverflowError` | `RuntimeError` | `OverflowError` | `OverflowError` |
| `2**64` | `OverflowError` | `OverflowError` | `OverflowError` | `OverflowError` |

torch reads an int in $[2^{63}, 2^{64})$ as a `uint64`. Beside an array that sets the type it wraps like any other. Beside `bool`, another Python int or a Python complex its own type counts, and torch refuses to promote `bool` with `uint64` (`RuntimeError`). Beside a Python float it does not: `torch.add(2**63, 2.0)` is `float32`. These are 54 of torch's 129 refusals inside the window.

### Changes inside the window

| Library | Slots | What |
|---|---:|---|
| NumPy | 52 | An integer to a negative integer power (`ValueError`), and a unary function of an int past `int64`, which NumPy holds in an object array and has no loop for (`TypeError`). Both are handled today. |
| NumPy | 17 | No refusal, another type: `negative(2**63)` is `uint64`, and an int past `uint64` makes an object array, which is not covered (`#`). Handled today. |
| torch | 54 | $[2^{63}, 2^{64})$ read as `uint64`, beside `bool`, another Python int or a Python complex (`RuntimeError`). |
| torch | 50 | `pow` and `power`. With the int as the exponent, a negative one beside an integer base is refused, and so is one that does not fit the base's type: `pow(int8, 128)`, `pow(float16, 65520)` and `pow(float16, -65519)` raise `RuntimeError`, "value cannot be converted to type int8_t without overflow" ("... type c10::Half ..." for `float16`). Beside torch's partial types, `uint16` to `uint64`, `complex32` and the `float8` types, an exponent other than 0 and 1, or a base other than 1, is refused. |
| torch | 25 | `floor_divide`, `fmod`, `mod` and `remainder` of an integer array by an int that is 0 once wrapped: by 0, by 256 beside `int8`, by `-2**31` beside `int16` (`RuntimeError`, "ZeroDivisionError"). |
| JAX | 20 | `pow` and `power` of an integer base. JAX raises the base to an integer exponent itself: a negative one is refused with `TypeError`, and any non-negative one is taken, past the window too. A float base takes any int: those are 32 of the slots that are the same at every probe. |

torch's wrapped zero divisor is the one refusal that no finite set of probes can hold: `int8 // 512` raises and `int8 // 511` does not. Between two probes that disagree the rules answer `Unknown`, which stays true.

### The exceptions

| Cause | NumPy | torch | JAX |
|---|---|---|---|
| the int does not fit what the library converts it to | `OverflowError`, "Python integer 1000 out of bounds for int8" | `OverflowError` outside $[-2^{63}, 2^{64})$: "int too big to convert" above it, "can't convert negative int to unsigned" below it; `RuntimeError` for a checked conversion inside it | `OverflowError`, "An overflow was encountered while parsing an argument to a jitted computation" |
| an integer to a negative integer power | `ValueError` | `RuntimeError` | `TypeError` |
| a divisor that is 0 once wrapped | not reached: the int must fit first | `RuntimeError` | none: JAX does not raise for a zero divisor |
| $[2^{63}, 2^{64})$ beside `bool`, another Python int or a Python complex | `OverflowError` | `RuntimeError`, "Promotion for uint16, uint32, uint64 types is not supported" | `OverflowError` |

The same cause raises three classes in three libraries, so a refusal by value names the class the library raised, as the element-type refusals of torch and JAX already do (`Refusal.measured`).

### The other rules that take a Python int

| Call | NumPy | torch | JAX |
|---|---|---|---|
| `result_type(array, INT)` | never looks at the value | `OverflowError` outside $[-2^{63}, 2^{64})$; beside `bool`, `RuntimeError` in $[2^{63}, 2^{64})$ | never looks at the value: `result_type(int8, 2**100)` is `int8`, in both modes |
| a lone int, `result_type(INT)` | `int64`, then `uint64` from `2**63`, then an object array from `2**64` | `torch.result_type` takes no lone number; `torch.tensor(INT)` is `int64` in $[-2^{63}, 2^{63})$ and raises `ValueError` outside it, below `-2**63` as from `2**63` | always the default integer, whatever the value; `jnp.asarray(INT)` checks the window |
| `tensordot(array, INT, 0)` and the other products | the int is made an array first, so its type is its value's (`_lone_int` today) | refused at every value: torch's products take no Python number | the window, then the table |
| `where(c, array, INT)` | `OverflowError` where the int does not fit the array's type | `RuntimeError` where it does not fit, with `uint8` taking $[-255, 255]$; a float array any int in $[-2^{63}, 2^{64})$ | the window |
| `clip(array, INT, None)` | `OverflowError` above the type's range only, a lower bound below it is taken | `clamp`: a lower bound above the range and an upper bound below it are refused with `RuntimeError`, and so is a Python float past `float16`'s range beside `float16` | the window |

`where` and `clip` are shape rules here: their docstrings say the element type is `result_type` of the operands, which is right for the type and wrong by value in all three libraries.

### Python floats and complex numbers by value

The tables ask a Python float only at 1.0 and a complex only at 1j, so a second sweep asked every ufunc of every library with each Python float operand at 16 values: 1.0, -0.0, 65504, 65520, ±7e4, 3.4e38, ±3.5e38, ±1e300, ±inf, nan, 5e-324 and 1e-50. It also asked each Python complex operand at 11 values: 1j, 0j, -0j, 1+0j, -1j, 2j, 1+1j, 7e4+0j, 1e300+0j, inf+0j and nan+0j. A slot "changes by value" where some value's cell is not the cell at 1.0, or at 1j for a complex. Part 2 makes these questions of the generator.

| | NumPy | torch | JAX, 32-bit | JAX, 64-bit |
|---|---:|---:|---:|---:|
| Python float and complex slots | 3,108 | 4,228 | 4,690 | 4,690 |
| floats changing by value | 0 | 28 | 0 | 0 |
| complex numbers changing by value | 0 | 12 | 0 | 0 |

torch's 40 are all `pow` and `power`. The 28 floats are all `RuntimeError`. Beside `float16` the exponent is a checked conversion: `pow(float16, 65520)`, `7e4` and `1e300` raise "value cannot be converted to type c10::Half without overflow", where 65504, inf and nan are taken. Beside `bfloat16` the same happens past about 3.39e38. Beside the partial types, `complex32` and the `float8` types, an exponent is taken only at 0.0, -0.0 and 1.0, and a base only at 1.0. `add(float16, 1e300)` is `float16` holding inf.

The 12 complex slots are `pow` and `power` beside `float16`, `bfloat16` and `complex32`, in both places. A complex exponent is taken at 0j, -0j and 1+0j, giving `complex32` (`bcomplex32` beside `bfloat16`), and any other is refused with `NotImplementedError`, so `torch.pow(float16_array, 1j)` raises. A complex base is taken only at 1+0j. NumPy and JAX change no cell for a complex value.

So Python floats and complex numbers are judged by value in torch, and `test_dtypes.py`'s assumption that every float and complex answers as its type holds for NumPy and JAX only. The design measures floats too (Part 2).

### 0-d tensors and operators

A 0-d tensor is never judged by its value. torch's `int8` array plus `torch.tensor(1000)` is `int8`, wrapped, with no error; `torch.where(c, int8_array, torch.tensor(1000))` wraps where the Python int 1000 raises. `jnp.asarray(1000)` is weakly typed and wraps beside `int8` too. NumPy's 0-d array is a typed operand, and `int8` plus `np.array(1000)` is `int64`. The value was judged when the tensor was made, if at all, so 0-d operands ([#58]) need nothing from this page.

The operator `t + 1000` is `torch.add`: `int8` and wrapped, and `t + 2**64` raises `OverflowError`. In JAX `x + 2**40` raises `OverflowError` in 32-bit mode and is `int8` in 64-bit mode, as `jnp.add`.

One operator does depend on the value where its function does not. NumPy's `ndarray.__pow__` sends the exponent 2 to `square`, so `np.ones(3, bool) ** 2` is `int8` while `np.power(bool_array, 2)` and `bool_array ** 3` are `int64`. No other exponent (-1, 0, 1, 3, 0.5, 2.0) and no other type was found to differ. This cell is this page's, not [#58]'s design ([#119](https://github.com/sofeikov/shaperules/pull/119)). #58 adds operator rows with their cells by type. The asker of this page gives every row its by-value profiles, operator rows included, so `**`(bool, INT) is a profile like any other: `int64` at 0 and 1, `int8` at 2, `int64` from 3. It needs one new probe, 3, or the values 3 to 126 would fall between two probes that disagree and answer `Unknown`.

## 2. The design

### Data, not a callable

The issue asks for an `IntValues` hook in each profile. `IntValues` already exists in `records.py`, on `ElementTypes`, and holds no NumPy logic: the probes, the distinct profiles, and for each ufunc one profile per Python int operand. `generated.element_types` builds it for any generated module that has `INT_CELLS`. What NumPy does with an int is all in the data; `dtypes._by_value` only looks a value up among the probes.

So the hook stays a table, generated from each library by the asker that already measured `tools/comparison.json`. No library gets a callable:

- torch is not one rule. "Accepts $[-2^{63}, 2^{64})$ and wraps" holds for 810 of its 2,114 slots. Its 129 others are four families (the table above), and a rule for torch would be a window plus a list of exceptions per function: a table written by hand that `--check` cannot regenerate.
- JAX is nearly one rule, a window, but not for `pow`, and the table holds `pow` with no special case.
- Part 2 of the design keeps code hooks for where an algorithm differs. Here the algorithm is the same in every library: find the value's cell among the probes, and where two probes that agree enclose it, take theirs.

The cost is the gaps between probes. A value between two probes that disagree answers `Unknown`, as in NumPy today. For torch that is its wrapped zero divisors and its `float16` checked conversions, between 32,768 and 65,535 and between $-2^{31}$ and -32,769 (`pow(float16, -65519)` raises where -32,769 is taken). For JAX there are none, since every window edge is a probe.

### What changes

1. **The generator.** `render_types` writes `INT_PROBES`, `INT_PROFILES`, `PROFILE_CHARS` and `INT_CELLS` into `torch_types.py`, `jax32_types.py` and `jax64_types.py`, by calling `tables(..., ints=True)` for a library as the comparison does. `generated.element_types` already reads them, so `types.int_values` stops being `None` and `Library.dtypes.by_value` becomes true.
2. **Two new rows of `IntValues`.** `result_type`: one profile per input for `result_type(input, INT)`, and one for a lone int. The lone int is asked with the call the adapter's `scalar_type` makes, the one `WEAK_DEFAULT` already comes from: `np.asarray`, `torch.tensor` and `jnp.asarray`, since `torch.result_type` takes no lone number. Under JAX that checks the window, where `jnp.result_type(INT)` would answer the default integer for any value. `products`: per product name, one profile per Python int operand, laid out as `cells`. Products get their own mapping because `matmul` and `vecdot` would name both a product and a ufunc. NumPy is generated with them too, and its rows must reproduce `_lone_int`, which they replace; the golden capture is the check that nothing NumPy answers changes.
3. **`dtypes._by_value` decodes with the library.** Today `_value_answer` reads `O` and `V` as NumPy's and decodes every other cell with `NUMPY`. It takes the library, as `_decode` does, and gives a cell its refusal kind by one rule for every library:
    1. a cell equal to the table's own for the combination, the cell of the int 1, is the table's answer, decoded as today;
    2. a cell of types is those types, and `#` is `Unknown`, not covered, as NumPy's `uint64` and object cells are today;
    3. `O` is `int-overflow`;
    4. a refusal of `power`, `pow` or `float_power` at a negative exponent, where the base is an integer, a `bool` or a Python int, is `negative-power`;
    5. `!` is `no-loop`;
    6. any other refusal is a new kind, `int-value`: the library refuses this value for its own reason. Examples are torch's checked conversions, `pow(float16, -2**31)` among them; its wrapped zero divisors; its `uint64` reading; and its partial types, where `pow(float8_e5m2, -1)` and `pow(complex32, -1)` raise `NotImplementedError` because the type has no `pow`, not because the exponent is negative.

    The class is NumPy's as today under NumPy, and the measured one under a library with its own exceptions (`Refusal.measured`). Under this rule NumPy's 45 profiles decode exactly as they do now: its type cells are types, its `O` cells are `int-overflow`, its `V` cells are all an integer base to a negative exponent, and its `!` cells are `no-loop`. `_is_error` and `_combine`, which decide among several Python ints and between a value and the type `int`, test for an error by `O`, `V` and `!`. They test by `codes.REFUSALS` instead, or an `R` cell would not count as an error: under torch `add(2**63, 5)` would answer `Unknown` where it is refused, `int-value`.
4. **Profile characters.** JAX's 64-bit tables need 71 profiles, past the 62 of `PROFILE_CHARS`, and the generator names the rest from U+0100 on (`profile_char`). `_by_value` finds a profile by `profile_chars.index`, which must read those as `tools/compare_libraries.py`'s `_profile_index` does.
5. **`result_type` and `product_dtype`** read the new rows instead of `_lone_int`, and answer a Python int by value under every library that has them. Under JAX `result_type(int8, INT)` is then `int8` for every value, as `jnp.result_type` says. Under torch `result_type` gains refusals it never made: `int-overflow` (`OverflowError`) outside $[-2^{63}, 2^{64})$, as `torch.result_type(int8, 2**64)`, and `int-value` (`RuntimeError`) for $[2^{63}, 2^{64})$ beside `bool`, as `torch.result_type(bool, 2**63)`. The lone int under torch is `int-value` (`ValueError`) outside $[-2^{63}, 2^{63})$, from `torch.tensor`. Under JAX the lone int is read through `jnp.asarray`, so it gains `int-overflow` (`OverflowError`) outside the window: `jnp.asarray(2**31)` raises in 32-bit mode, where `result_type(2**31)` was `int32`.
6. **Python floats and complex numbers by value.** The generator asks every Python float operand at `FLOAT_PROBES`: the 16 values above, with every finite one's negative beside it, so that a negative value such as -1.0 does not fall between -7e4 and -0.0. It writes `FLOAT_PROFILES` and `FLOAT_CELLS` beside the int tables, read into a `FloatValues` record of the same form as `IntValues`. A value is looked up the same way: at a probe, or between two finite probes that agree, and inf, -inf and nan only at themselves. NumPy's and JAX's profiles are each the same at every probe, so only torch's `pow` and `power` answer by value. Complex numbers are asked at `COMPLEX_PROBES`, the 11 values above, and tabulated the same way, but they have no order: a complex value is looked up only at a probe, and any other answers by its profile where that is the same at every probe and `Unknown` otherwise. Only torch's `pow` and `power` beside its three half-width types have such profiles. The decoding rule above applies, and torch's refusals here are `int-value` too, though the operand is a float or complex (question 2).
7. **Messages.** "does not fit the type NumPy casts it to" names the library.
8. **Exceptions.** `tools/generate_raises.py` maps `int-overflow`, `negative-power` and `int-value` for torch and JAX to `AS_MEASURED`, as it does `no-loop`, under `ufunc_dtype`, `ufunc_dtypes`, `product_dtype` and `result_type`. `docs/reference/refusals.md` adds `result_type` to the rules of `int-overflow`. The Raises column of `negative-power` becomes as measured: `ValueError` under NumPy, `RuntimeError` under torch and `TypeError` under JAX. It also gains a row for `int-value`: under torch, `ufunc_dtype`, `ufunc_dtypes` and `result_type`, `RuntimeError` or `ValueError` as measured; NumPy and JAX never raise it.
9. **The probes.** `INT_PROBES` gains 3 once operator rows exist, for `bool ** 2`. NumPy's `_tables.py` is regenerated with it, and its answers stay the same. This was left to [#58], which added the operator rows and the probe with them, and regenerated every library's tables and `tools/comparison.json`: the probes are also the comparison's, and no row built for this page needs 3.

The type `int` with no value keeps NumPy's rule: a profile that is the same at every probe answers, and any other is `Unknown` with the small int's answer as the likely one. Under JAX that is nearly every slot, since almost every slot refuses past the window: `ufunc_dtype("add", "float32", int)` is `Unknown`, likely `float32`. A client that passes the value gets the exact answer.

### How it is held

As NumPy's tables are held to NumPy, in two parts.

- **At the probes.** CI's `libraries` jobs already run `python tools/generate_tables.py --check --library torch`, `jax32` and `jax64`, which ask the library again and fail on any difference from the generated file. Once the files hold the by-value rows, the same check holds every probe of every slot, `result_type`, the products and the Python floats included.
- **Between the probes.** `tests/test_dtypes.py` holds NumPy's at every probe, one either side of it and values between, against NumPy itself: `test_two_python_int_values_are_numpys`, the tests over `INT_VALUES`, and `test_python_float_and_complex_values_are_their_types`, which becomes a test that a float answers as its tables say. A `Known` answer must be the library's, and a `Known` answer for the type `int` must be its answer at every value. As built, the tests that run under each library are `tests/test_by_value.py`, which takes its library from `SHAPERULES_ORACLE` as the property tests do, and CI runs it in the `torch (property tests)` and `JAX (property tests)` jobs rather than the `libraries` jobs, since those already install the library and pytest. JAX is called eagerly there.
- **The classes.** `tools/check_raises.py` asks each by-value refusal again and checks the raised error is an instance of the class named.

### `held` and bugs

No rule enters or leaves `held`. JAX already holds `ufunc_dtype`, `ufunc_dtypes`, `result_type` and `product_dtype`; today they answer `Unknown` for a Python int, and after this they answer. torch's `held` ([#56]) is the same.

One JAX bug needs a guard. `isfinite` and `isinf` of a Python int outside the mode's window raise `OverflowError` traced and in a new process. But they answer `bool` where JAX has cached a program compiled for an int that fits (see [Other libraries: measured](other-libraries.md#element-types)). In 32-bit mode that is every int outside `int32`: `jnp.isfinite(2**31)`, `2**40`, `2**62` and `-2**31 - 1` raise in a new process and answer `bool` after one `jnp.isfinite(5)`. In 64-bit mode it is every int outside `int64`. `isnan` and `signbit` raise every time. The tables hold the traced answer. Under JAX the facade answers `Unknown` for those calls, `isfinite` and `isinf` of an int outside the mode's window (`_dialect.JAX_BUGS`, for `ufunc_dtype` and `ufunc_dtypes`), so that no answer depends on what ran before.

torch compares an array with a wrapped int: `torch.tensor([-24], dtype=torch.int8) == 1000` is `True`. That is a wrong value, not a wrong type, and nothing shaperules answers depends on it. It goes on the measured page, not into the bugs.

### torch's profile and 0-d tensors

- **[#56], in progress in parallel.** It writes `_libraries/torch.py`, torch's `held` and its CI job, and reads torch's types through `generated.load("torch")`. This design changes `torch_types.py`, which is generated, but not torch's profile, so the two need no order. Whichever lands second regenerates `torch_types.py` and `raises.py` with `tools/generate_tables.py` and `tools/generate_raises.py` instead of merging them by hand. torch's ints by value answer once torch is registered.
- **[#58], 0-d tensors and operators.** A 0-d tensor is not judged by value, so it adds no profile of its own. But each 0-d type will be a new input, and the by-value tables are laid out over the inputs: a Python int beside a 0-d tensor is a new slot. Whichever of #57 and #58 lands second regenerates. The operator rows #58 adds get their by-value profiles from the same asker, with no new design. The by-value cells of operator rows, `bool ** 2` among them, are this page's; #58's design and this one say so the same way.

### What stays out

- `where` and `clip` by value. They are shape rules; their docstrings will say that `result_type` gives the type, but not the refusals by value, which each library checks its own way (the table above). A rule for the element type of `where` and `clip` would be an issue of its own.
- Ufuncs registered with `register_ufunc`, which stay `Unknown` for a Python int, as today.

### The pull request

One pull request, after this page is approved: the generator change and the regenerated files of all three libraries, Python floats included, the decoding and the new rows in `dtypes`, the JAX guard, the raises maps, the tests run under each dialect, and the docs (this page, the measured page, `docs/reference/refusals.md` for `int-value`, the CHANGELOG). NumPy's golden capture must not change.

## The decisions

The page ended with seven questions for the user. They were answered as proposed, and the build follows them.

1. **Tables, not a callable.** A table per library, generated, and no code hook.
2. **The new refusal kind is `int-value`**, for a refusal by value that is neither an overflow nor a negative power, of a Python float or complex too.
3. **NumPy is on the new rows.** `result_type` and the products of a Python int read generated rows under every library, and `_lone_int`'s rule is gone; NumPy's golden capture did not change.
4. **The type `int` under JAX stays strict.** NumPy's rule: `Unknown`, with the likely answer, wherever a value past the window raises.
5. **`where` and `clip` get a docstring note only.** No rule by value and no issue.
6. **JAX's cache-dependent `isfinite` and `isinf` are guarded** by `JAX_BUGS`: `Unknown` for an int outside the mode's window.
7. **Python floats and complex numbers are tabulated by value**, as ints are.

[issue #57]: https://github.com/sofeikov/shaperules/issues/57
[#56]: https://github.com/sofeikov/shaperules/issues/56
[#58]: https://github.com/sofeikov/shaperules/issues/58

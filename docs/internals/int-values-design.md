# Python ints by value: design

This page is the design for [issue #57], part 9 of [Other libraries: design](other-libraries-design.md): how each library judges a Python int operand by its value. Nothing on it is built yet. Today only NumPy is judged by value, through the tables `INT_PROBES`, `INT_PROFILES` and `INT_CELLS` that `tools/generate_tables.py` writes into `_tables.py`. Under JAX, and under torch once its profile lands ([#56]), `ufunc_dtype`, `ufunc_dtypes`, `result_type` and `product_dtype` answer `Unknown` for a Python int operand, with the answer for a small int as the likely one.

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
| refusals by value inside the window | 69 | 129 | 20 | 20 |

The windows say where each library stops accepting an int at all:

| Library | Window | Depends on |
|---|---|---|
| NumPy | the range of the type the int is cast to: `[-128, 127]` beside `int8`, `[0, 2**64)` beside `uint64`, below `2**1024 - 2**970` beside a float | the other operand's type |
| torch | `[-2**63, 2**64)`, what fits an `int64` or a `uint64`, for 810 slots | nothing |
| JAX | its default integer's range, `[-2**31, 2**31)` in 32-bit mode and `[-2**63, 2**63)` in 64-bit mode, for 2,291 slots | the mode only, not the other operand |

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

torch reads an int in `[2**63, 2**64)` as a `uint64`. Beside an array that sets the type it wraps like any other, but beside `bool` or another Python number its own type counts, and torch refuses to promote `bool` with `uint64`. These are 54 of torch's 129 refusals inside the window.

### Refusals inside the window

| Library | Slots | What |
|---|---:|---|
| NumPy | 69 | An integer to a negative integer power (`ValueError`), and a unary function of an int past `int64`, which NumPy holds in an object array and has no loop for (`TypeError`). Both are handled today. |
| torch | 54 | `[2**63, 2**64)` read as `uint64`, beside `bool` or a Python number (`RuntimeError`). |
| torch | 50 | `pow` and `power`. With the int as the exponent, a negative one beside an integer base is refused, and so is one that does not fit the base's type: `pow(int8, 128)` and `pow(float16, 65520)` raise `RuntimeError`, "value cannot be converted to type int8_t without overflow". Beside torch's partial types, `uint16` to `uint64`, `complex32` and the `float8` types, an exponent other than 0 and 1, or a base other than 1, is refused. |
| torch | 25 | `floor_divide`, `fmod`, `mod` and `remainder` of an integer array by an int that is 0 once wrapped: by 0, by 256 beside `int8`, by `-2**31` beside `int16` (`RuntimeError`, "ZeroDivisionError"). |
| JAX | 20 | `pow` and `power` of an integer base. JAX raises the base to an integer exponent itself: a negative one is refused with `TypeError`, and any non-negative one is taken, past the window too. A float base takes any int: those are 32 of the slots that are the same at every probe. |

torch's wrapped zero divisor is the one refusal that no finite set of probes can hold: `int8 // 512` raises and `int8 // 511` does not. Between two probes that disagree the rules answer `Unknown`, which stays true.

### The exceptions

| Cause | NumPy | torch | JAX |
|---|---|---|---|
| the int does not fit what the library converts it to | `OverflowError`, "Python integer 1000 out of bounds for int8" | `OverflowError` outside `[-2**63, 2**64)`, "int too big to convert"; `RuntimeError` for a checked conversion inside it | `OverflowError`, "An overflow was encountered while parsing an argument to a jitted computation" |
| an integer to a negative integer power | `ValueError` | `RuntimeError` | `TypeError` |
| a divisor that is 0 once wrapped | not reached: the int must fit first | `RuntimeError` | none: JAX does not raise for a zero divisor |
| `[2**63, 2**64)` beside `bool` or a Python number | `OverflowError` | `RuntimeError`, "Promotion for uint16, uint32, uint64 types is not supported" | `OverflowError` |

The same cause raises three classes in three libraries, so a refusal by value names the class the library raised, as the element-type refusals of torch and JAX already do (`Refusal.measured`).

### The other rules that take a Python int

| Call | NumPy | torch | JAX |
|---|---|---|---|
| `result_type(array, INT)` | never looks at the value | `OverflowError` outside `[-2**63, 2**64)`; beside `bool`, `RuntimeError` in `[2**63, 2**64)` | never looks at the value: `result_type(int8, 2**100)` is `int8`, in both modes |
| a lone int, `result_type(INT)` | `int64`, then `uint64` from `2**63`, then an object array from `2**64` | `torch.result_type` takes no lone number; `torch.tensor(INT)` is `int64` and raises `ValueError` from `2**63` | always the default integer, whatever the value; `jnp.asarray(INT)` checks the window |
| `tensordot(array, INT, 0)` and the other products | the int is made an array first, so its type is its value's (`_lone_int` today) | refused at every value: torch's products take no Python number | the window, then the table |
| `where(c, array, INT)` | `OverflowError` where the int does not fit the array's type | `RuntimeError` where it does not fit, with `uint8` taking `[-255, 255]`; a float array any int in `[-2**63, 2**64)` | the window |
| `clip(array, INT, None)` | `OverflowError` above the type's range only, a lower bound below it is taken | `clamp`: a lower bound above the range and an upper bound below it are refused with `RuntimeError` | the window |

`where` and `clip` are shape rules here: their docstrings say the element type is `result_type` of the operands, which is right for the type and wrong by value in all three libraries.

### 0-d tensors and operators

A 0-d tensor is never judged by its value. torch's `int8` array plus `torch.tensor(1000)` is `int8`, wrapped, with no error; `torch.where(c, int8_array, torch.tensor(1000))` wraps where the Python int 1000 raises. `jnp.asarray(1000)` is weakly typed and wraps beside `int8` too. NumPy's 0-d array is a typed operand, and `int8` plus `np.array(1000)` is `int64`. The value was judged when the tensor was made, if at all, so 0-d operands ([#58]) need nothing from this page.

The operator `t + 1000` is `torch.add`: `int8` and wrapped, and `t + 2**64` raises `OverflowError`. In JAX `x + 2**40` raises `OverflowError` in 32-bit mode and is `int8` in 64-bit mode, as `jnp.add`.

## 2. The design

### Data, not a callable

The issue asks for an `IntValues` hook in each profile. `IntValues` already exists in `records.py`, on `ElementTypes`, and holds no NumPy logic: the probes, the distinct profiles, and for each ufunc one profile per Python int operand. `generated.element_types` builds it for any generated module that has `INT_CELLS`. What NumPy does with an int is all in the data; `dtypes._by_value` only looks a value up among the probes.

So the hook stays a table, generated from each library by the asker that already measured `tools/comparison.json`. No library gets a callable:

- torch is not one rule. "Accepts `[-2**63, 2**64)` and wraps" holds for 810 of its 2,114 slots. Its 129 others are four families (the table above), and a rule for torch would be a window plus a list of exceptions per function: a table written by hand that `--check` cannot regenerate.
- JAX is nearly one rule, a window, but not for `pow`, and the table holds `pow` with no special case.
- Part 2 of the design keeps code hooks for where an algorithm differs. Here the algorithm is the same in every library: find the value's cell among the probes, and where two probes that agree enclose it, take theirs.

The cost is the gaps between probes. A value between two probes that disagree answers `Unknown`, as in NumPy today. For torch that is its wrapped zero divisors and its `float16` checked conversions between 32,768 and 65,535; for JAX there are none, since every window edge is a probe.

### What changes

1. **The generator.** `render_types` writes `INT_PROBES`, `INT_PROFILES`, `PROFILE_CHARS` and `INT_CELLS` into `torch_types.py`, `jax32_types.py` and `jax64_types.py`, by calling `tables(..., ints=True)` for a library as the comparison does. `generated.element_types` already reads them, so `types.int_values` stops being `None` and `Library.dtypes.by_value` becomes true.
2. **Two new rows of `IntValues`.** `result_type`: one profile per input for `result_type(input, INT)`, and one for a lone int. `products`: per product name, one profile per Python int operand, laid out as `cells`. Products get their own mapping because `matmul` and `vecdot` would name both a product and a ufunc. NumPy is generated with them too, and its rows must reproduce `_lone_int`, which they replace; the golden capture is the check that nothing NumPy answers changes.
3. **`dtypes._by_value` decodes with the library.** Today `_value_answer` reads `O` and `V` as NumPy's and decodes every other cell with `NUMPY`. It takes the library, as `_decode` does, and gives a cell its refusal kind by one rule for every library:
    1. a cell equal to the table's own for the combination, the cell of the int 1, is the table's answer, decoded as today;
    2. `O` is `int-overflow`;
    3. any refusal of `power`, `pow` or `float_power` at a negative exponent is `negative-power`;
    4. `!` is `no-loop`;
    5. any other refusal is a new kind, `int-value`: the library refuses this value for its own reason, such as torch's checked conversions, its wrapped zero divisors and its `uint64` reading.

    The class is NumPy's as today under NumPy, and the measured one under a library with its own exceptions (`Refusal.measured`). Under this rule NumPy's 45 profiles decode exactly as they do now: its `O` cells are `int-overflow`, its `V` cells are all `power` at a negative exponent, and its `!` cells are `no-loop`.
4. **Profile characters.** JAX's 64-bit tables need 71 profiles, past the 62 of `PROFILE_CHARS`, and the generator names the rest from U+0100 on (`profile_char`). `_by_value` finds a profile by `profile_chars.index`, which must read those as `tools/compare_libraries.py`'s `_profile_index` does.
5. **`result_type` and `product_dtype`** read the new rows instead of `_lone_int`, and answer a Python int by value under every library that has them. Under JAX `result_type(int8, INT)` is then `int8` for every value, as `jnp.result_type` says.
6. **Messages.** "does not fit the type NumPy casts it to" names the library.
7. **Exceptions.** `tools/generate_raises.py` maps `int-overflow`, `negative-power` and `int-value` for torch and JAX to `AS_MEASURED`, as it does `no-loop`.

The type `int` with no value keeps NumPy's rule: a profile that is the same at every probe answers, and any other is `Unknown` with the small int's answer as the likely one. Under JAX that is nearly every slot, since almost every slot refuses past the window: `ufunc_dtype("add", "float32", int)` is `Unknown`, likely `float32`. A client that passes the value gets the exact answer.

### How it is held

As NumPy's tables are held to NumPy, in two parts.

- **At the probes.** CI's `libraries` jobs already run `python tools/generate_tables.py --check --library torch`, `jax32` and `jax64`, which ask the library again and fail on any difference from the generated file. Once the files hold the by-value rows, the same check holds every probe of every slot, `result_type` and the products included.
- **Between the probes.** `tests/test_dtypes.py` holds NumPy's at every probe, one either side of it and values between, against NumPy itself: `test_two_python_int_values_are_numpys` and the tests over `INT_VALUES`. A `Known` answer must be the library's, and a `Known` answer for the type `int` must be its answer at every value. These run again under each dialect, calling torch or JAX, in the `libraries` jobs. JAX is called eagerly there.
- **The classes.** `tools/check_raises.py` asks each by-value refusal again and checks the raised error is an instance of the class named.

### `held` and bugs

No rule enters or leaves `held`. JAX already holds `ufunc_dtype`, `ufunc_dtypes`, `result_type` and `product_dtype`; today they answer `Unknown` for a Python int, and after this they answer. torch's `held` ([#56]) is the same.

One JAX bug needs a guard. `isfinite` and `isinf` of a Python int past `int64` raise `OverflowError` traced and in a new process, but answer `bool` where JAX has cached a program compiled for an int that fits (see [Other libraries: measured](other-libraries.md#element-types)). The tables hold the traced answer. Under JAX the facade answers `Unknown` for those calls (`_dialect.JAX_BUGS`, for `ufunc_dtype` and `ufunc_dtypes`), so that no answer depends on what ran before.

torch compares an array with a wrapped int: `torch.tensor([-24], dtype=torch.int8) == 1000` is `True`. That is a wrong value, not a wrong type, and nothing shaperules answers depends on it. It goes on the measured page, not into the bugs.

### torch's profile and 0-d tensors

- **[#56], in progress in parallel.** It writes `_libraries/torch.py`, torch's `held` and its CI job, and reads torch's types through `generated.load("torch")`. This design changes `torch_types.py`, which is generated, but not torch's profile, so the two need no order. Whichever lands second regenerates `torch_types.py` and `raises.py` with `tools/generate_tables.py` and `tools/generate_raises.py` instead of merging them by hand. torch's ints by value answer once torch is registered.
- **[#58], 0-d tensors and operators.** A 0-d tensor is not judged by value, so it adds no profile of its own. But each 0-d type will be a new input, and the by-value tables are laid out over the inputs: a Python int beside a 0-d tensor is a new slot. Whichever of #57 and #58 lands second regenerates. The operator rows #58 adds get their by-value profiles from the same asker, with no new design.

### What stays out

- `where` and `clip` by value. They are shape rules; their docstrings will say that `result_type` gives the type, but not the refusals by value, which each library checks its own way (the table above). A rule for the element type of `where` and `clip` would be an issue of its own.
- Python floats and complex numbers by value. No library raises for them in the tables; the probes are ints only.
- Ufuncs registered with `register_ufunc`, which stay `Unknown` for a Python int, as today.

### The pull request

One pull request, after this page is approved: the generator change and the regenerated files of all three libraries, the decoding and the new rows in `dtypes`, the JAX guard, the raises maps, the tests run under each dialect, and the docs (this page, the measured page, `docs/reference/refusals.md` for `int-value`, the CHANGELOG). NumPy's golden capture must not change.

## Open questions for the user

1. **Tables or a callable.** The design generates a table per library and adds no code hook. A callable per library would answer exactly between probes, for torch's wrapped zero divisors, at the price of hand-written rules held only by tests. Tables?
2. **The new refusal kind.** `int-value` for a refusal by value that is neither an overflow nor a negative power: torch's checked conversions, its wrapped zero divisors and its `uint64` reading. The other choices are one kind for each of the three, or folding them into `int-overflow`.
3. **NumPy onto the new rows.** `result_type` and the products of a Python int read generated rows under every library, NumPy's `_lone_int` included, with the golden capture unchanged. Or NumPy keeps its code and only torch and JAX get the rows.
4. **The type `int` under JAX.** NumPy's rule makes JAX answer `Unknown` with a likely answer for nearly every operand given as the type `int`, because a value past its window raises. Keep that, or answer as if the int fits the window?
5. **`where` and `clip`.** A docstring note now and an issue for a by-value rule, or nothing?
6. **JAX's cache-dependent `isfinite` and `isinf`.** Guard them with `JAX_BUGS` so they answer `Unknown`, or answer the traced `OverflowError`?

[issue #57]: https://github.com/sofeikov/shaperules/issues/57
[#56]: https://github.com/sofeikov/shaperules/issues/56
[#58]: https://github.com/sofeikov/shaperules/issues/58

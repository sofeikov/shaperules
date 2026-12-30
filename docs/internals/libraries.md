# Multi-library architecture

The same symbolic rules answer for NumPy, JAX (32-bit and 64-bit), torch, MLX (CPU), and array-api-strict without requiring any of them to be installed. Every library is one frozen profile of decisions plus generated element-type and exception tables, plugged into one shared symbolic engine. For the measured behavior differences, decision matrix, and CI tooling, see [Other libraries: measured](other-libraries.md). For user-facing guides, see [JAX](../guide/jax.md), [torch](../guide/torch.md), [MLX](../guide/mlx.md), and [array-api-strict](../guide/array-api-strict.md).

## Decisions, never sizes

The hard part of every rule is symbolic: proving `Known` for all assignments, splitting into `Unknown.cases`, applying `Facts`, and handling runs of axes. That logic lives once in the engine (`dims`, `cases`, `_cases`, `_assemble`).

A library profile never participates in symbolic reasoning. It answers questions about the fixed parts of a call—function names, integer arguments, and key item types—and returns plain data: an enum member, an int, a frozen record, or a refusal template. It never sees a `Dim` and never returns a `Condition` or an `Outcome`. `tests/test_library.py` enforces this boundary by forbidding library modules from importing `dims`, `cases`, `_cases`, or `_assemble`.

Because the engine reads those decisions, any library that shares a behavior (such as index clamping, `axis=()` meaning every axis, or applying scalar indices before advanced indices) automatically gets the matching proofs, cases, facts, and run handling.

## The `Library` contract

A library is one frozen `Library` object defined in `src/shaperules/_libraries/records.py`. Every field is required with **no defaults**, so adding a new decision point fails `mypy --strict` until every profile explicitly chooses a value. Nothing is silently inherited from NumPy.

```python
@dataclass(frozen=True)
class Library:
    name: str
    versions: Versions
    types: ElementTypes
    promotion: Promotion
    indexing: Indexing
    reductions: Mapping[str, Reduction]
    axes: Axes
    joins: Joins
    products: Products
    functions: Functions
    raises: Mapping[tuple[str, str], str] | None
    fast: FastPaths
```

The concern records hold plain decisions compiled to booleans and ints when the `Library` is built:

| Record | Examples of decisions it holds |
|---|---|
| `Indexing` | `int_needs(position)` (NumPy refuses out of range, JAX clamps to 1, MLX leaves unchecked at 0), `negative_step`, `int_beside_arrays`, `mask_axis`, `several_ellipses`, `empty_axis_positions`, Array API key restrictions (`bool_items`, `sequence_items`, `every_axis`, `arrays_beside_integers`, `mask_alone`, `slice_bounds`). |
| `Reduction` | Per reduction name: `axes`, `empty`, `scalar_axis`, `empty_tuple` (NumPy `NONE` vs. torch `ALL` for `sum`/`mean`/`amax`), `keepdims_scalar_one`, `several_axes_empty_kept`. |
| `Axes` | How 0-d arrays wrap an axis, whether `squeeze` refuses or ignores non-1 sizes, `squeeze_needs_an_axis`, and check ordering. |
| `Joins` | Legacy 1-d `(0,)` dropping (torch `concatenate`), `scalars_first`, and axis-before-shapes ordering. |
| `Products` | Vector-only `dot`/`outer`, `vecdot` broadcasting/padding, contracted size-1 broadcasting, negative `tensordot` counts. |
| `Functions` | `clip` bound requirements, `expand_dims` axis count, `repeat`/`tile` negative counts and 0-d rules, `diff` on 0-d, `searchsorted` batches, `pad` modes and negative widths, `like_shape`. |

Decisions are parameterized by mechanism rather than by library name. For example, `int_needs(position) -> int` handles NumPy (`position + 1` or `-position`), JAX clamping (`1`), and MLX unchecked indexing (`0`) without adding a per-library enum member.

Where two versions of NumPy disagree, a decision takes `Decision.DEPENDS`. The engine turns that into `Unknown` with the newer version's behavior as `likely`.

### How rules reach the active library

- **Context variable:** `_context.LIBRARY` is a private `ContextVar` beside `facts`' `ACTIVE`, defaulting to NumPy. Module-level functions stay NumPy's with no signature changes, and nested calls (`hstack` calling `concatenate`, `reduce_shape` calling `reduce`) see the active library automatically.
- **Read once at the top:** Each rule reads `current()` once at entry and passes the relevant concern record to its helpers.
- **Lazy cases:** `Unknown.cases` executes after a rule returns, so every lazy piece binds the concern record via `functools.partial`. A sentinel test in `tests/test_library.py` makes `_context.LIBRARY` raise during case evaluation to catch missed bindings.
- **Fast paths and caches:** `_fast.py` checks `FastPaths` guards so concrete fast paths run only where the active library agrees (for example, skipping negative steps under torch and leaving keys to the general path under array-api-strict). Ufunc lookup caches are keyed per library.

## The `Dialect` facade

`sr.library(name, **settings)` in `src/shaperules/_dialect.py` returns a `Dialect` object exposing every public rule under NumPy's name and signature. Each rule attribute is a `staticmethod` wrapper typed with `ParamSpec`, so mypy preserves full signatures.

| Call | Library and mode |
|---|---|
| `sr.library("numpy")` | NumPy 2 (identical to top-level module functions) |
| `sr.library("jax")` | JAX 32-bit default mode |
| `sr.library("jax", x64=True)` | JAX 64-bit mode |
| `sr.library("torch")` | torch (CPU semantics) |
| `sr.library("mlx")` | MLX (CPU device semantics) |
| `sr.library("array-api-strict")` | Array API standard (2025.12 defaults) |

Every call also accepts optional `max_axes` and `max_size` limits (both `None` by default). When a rule returns a `Known` shape or size past a limit, the facade turns it into `Refused` (`too-many-axes` or `size-too-large`).

A `Dialect` carries three properties beyond its `Library` profile:

- **`held`:** The set of rules verified against that library in CI. Any rule not in `held` answers `Unknown` with a reason naming the library, so static clients never hit `AttributeError`. Plain helpers that return a value instead of an `Outcome` (such as `normalize_axis`) must always be held.
- **`dtypes`:** A `LibraryDtypes` namespace mirroring `shaperules.dtypes` (`DTYPE_INFO`, `WEAK_DEFAULT`, `promote`, and so on) over that library's tables.
- **`bugs`:** Targeted guards (`JAX_BUGS`, `MLX_BUGS`, `TORCH_BUGS`, `ARRAY_API_STRICT_BUGS`) for genuine library bugs. A bug never becomes a decision point in `Library`. Each guard runs after the rule with the bound call arguments and the rule's answer, returning `Unknown` for affected inputs (for example, JAX's boolean scalar beside `None`, statistic `pad` modes on empty axes, negative counts in multi-count `repeat`, repeated `moveaxis` destinations, `isfinite`/`isinf` cache-dependent ints outside the default integer range, and `power` with an integer 0-d exponent).

Names and keywords always stay NumPy's (`concatenate`, `axis=`). Translating `torch.cat` or `dim=` belongs in the client. Where NumPy and a library share a name with different semantics, the rule follows that library's function (for example, torch's `reduce_shape("max")` models `torch.max`, while `"amax"` models `torch.amax`).

## Element types per library

Each library keeps its own type list instead of being gated by NumPy's fourteen types. torch adds `bfloat16`, `complex32`, and `float8` types; JAX adds `bfloat16` and `float8` types from `ml_dtypes`; array-api-strict omits `float16`.

- **Global code registry:** `src/shaperules/_libraries/codes.py` assigns one character code per element type and is only ever appended to. NumPy's fourteen types keep NumPy's original characters, so `src/shaperules/_tables.py` stays byte-stable.
- **Generated tables:** `tools/generate_tables.py` writes each library's `*_types.py` module (`numpy_types.py`, `torch_types.py`, `jax32_types.py`, `jax64_types.py`, `mlx_types.py`, `array_api_strict_types.py`) holding its type metadata, aliases (such as JAX 32-bit narrowing `int64` requests to `int32`), weak Python-number rules, `can_cast` tables under each casting rule, pairwise promotion table, and ufunc, reduction, and product tables. `generated.py` constructs `ElementTypes` from each file.
- **Proven n-ary promotion folds:** No library has a hand-written promotion lattice. `Library.promotion` selects an n-ary fold over the generated pairwise table: `KIND_ORDERED` (complex, float, integers, bool) for NumPy, JAX, MLX, and array-api-strict, or `LEFT_FOLD` for torch. The generator verifies that fold against the library's own multi-operand promotion before writing the table. For large type sets where checking every subset is impractical, it checks every subset whose pairs all promote, every subset up to size 6 with a refused pair, and every larger subset where the fold predicts a type.
- **Per-library dtype limits:** MLX's `result_type` takes no Python numbers (`numbers_promoted=False`), and array-api-strict's takes none alone (`numbers_alone_promoted=False`).

## Python numbers by value

Python integers, floats, and complex numbers can change the result type or raise based on their **value**. Value-dependent behavior is stored as generated probe tables—never as hand-written Python callables—because real libraries do not follow a single clean formula:

- **NumPy** checks whether the int fits the target type's range (e.g. `[-128, 127]` beside `int8`, `[0, 2**64)` beside `uint64`) and handles negative integer powers and unary ints past `int64`.
- **torch** mostly uses `[-2**63, 2**64)` and wraps inside that window, yet adds four separate exception families: reading `[2**63, 2**64)` as `uint64` beside `bool`, `int`, or `complex`; checked conversions and partial-type refusals in `pow`/`power` (for ints, floats, and complex numbers); wrapped zero divisors in `floor_divide`/`fmod`/`mod`/`remainder`; and refusing Python numbers in many functions.
- **JAX** checks its default integer's range (`[-2**31, 2**31)` in 32-bit mode, `[-2**63, 2**63)` in 64-bit mode) and wraps inside it, except in `pow`/`power`, which accepts `[-2**63, 2**64)` with two Python ints and treats float bases specially.
- **MLX** requires a Python int to fit the array's type.

`tools/generate_tables.py` probes every Python-number slot at `INT_PROBES` (34 values covering every type boundary and `3` for `bool ** 2`), `FLOAT_PROBES` (23 values), and `COMPLEX_PROBES` (11 values). It writes deduplicated profiles into `IntValues`, `FloatValues`, and `ComplexValues` records covering ufuncs, `result_type` (including a lone int), and `products`.

When a library has more than 62 distinct profiles (as NumPy 2.5 with 73, JAX 32-bit with 68, and JAX 64-bit with 81 do), profile IDs continue from Unicode U+0100 upward.

| Library | Element types | Int profiles | Float profiles | Complex profiles |
|---|---:|---:|---:|---:|
| NumPy | 14 | 73 | 13 | 7 |
| torch | 21 | 62 | 26 | 12 |
| JAX, 32-bit | 19 | 68 | 30 | 8 |
| JAX, 64-bit | 23 | 81 | 33 | 9 |
| MLX | 14 | 48 | 15 | 8 |
| array-api-strict | 13 | 39 | 8 | 5 |

Lookup uses one algorithm for every library:

- At a probe value, return that probe's cell.
- For an ordered value (`int` or finite `float`) strictly between two probes, return their shared cell if both probes agree, and `Unknown` if they differ (for example, torch's wrapped zero divisors or `float16` checked conversions between probes).
- For an unordered `complex` value off the probes, return the profile's constant answer if all probes agree, and `Unknown` otherwise.
- For the bare type `int` without a value, return the constant answer if all probes agree, and `Unknown` (with the small-int cell as `likely`) otherwise.

A cell decodes to one unified refusal kind:

1. Equal to the base table cell (at `1`): decode as the base table does.
2. Type code(s): return those types; `#` returns `Unknown` (outside the covered types).
3. `O`: `int-overflow`.
4. Refusal of `power`, `pow`, or `float_power` at a negative exponent over an integer, `bool`, or Python int base: `negative-power`.
5. `!`: `no-loop`.
6. Any other value-dependent refusal (such as torch's checked conversions, wrapped zero divisors, `uint64` promotion refusals, or float/complex `pow` refusals): `int-value`.

## Operators and 0-d operands

Two extensions cover Python operators (`a + 1`) and 0-d array operands (`np.array(3)` or `torch.tensor(3)`):

- **0-d operands (`sr.dtypes.ZeroD`):** `ZeroD("int64")` represents a 0-d array, accepted by `ufunc_dtype`, `ufunc_dtypes`, `result_type`, and `product_dtype`. It is not a NumPy scalar (such as `np.float32(1)`). Under NumPy and JAX, a 0-d array promotes as a normal array (except JAX's `power` with an integer 0-d exponent, which differs between eager and traced calls and is guarded as `Unknown` in `JAX_BUGS`). Under torch, 0-d operands follow no simple rule over the base table, so `torch_types.py` carries explicit `0d:<dtype>` input columns across ufuncs, products, operators, and by-value tables, plus `RESULT_TYPE_PAIRS` for two-operand `result_type` calls. Three or more operands with a 0-d tensor return `Unknown` under torch because `torch.result_type` accepts two and `torch.cat` rejects 0-d inputs. `matmul` and `vecdot` refuse 0-d operands where the library refuses them (`matmul-scalar`, `vecdot-scalar`), while torch's `vecdot` broadcasts and accepts them.
- **Operator forms (`operator=True`):** Passing `operator=True` to `ufunc_dtype` or `ufunc_dtypes` reads the operator's own generated row (`OPERATORS`, plus `INT_OPERATORS`, `FLOAT_OPERATORS`, and `COMPLEX_OPERATORS`) instead of deriving answers at runtime from the function's row. Each generated module also records `OPERATORS_REFLECT` (True only for torch, where a Python number on the left reflects to the swapped call) and `OPERATORS_APART` (cells where the operator differs from both the function and the reflected function, such as torch's `1j / float16`, `~` on floats/complex raising `TypeError` instead of `NotImplementedError`, and `float8` scalar multiplies). `tests/test_element_types.py` verifies every operator row against those invariants.

Under NumPy 2.1 and 2.2, `**` also inspected float and 0-d exponents (`bool ** 2.0` returned `int8` before 2.3 and `float64` from 2.3 onward). `ufunc_dtype("power", ..., operator=True)` returns `Unknown` (likely the newer answer) where those versions disagree, and NumPy's `bool ** 2` integer case is captured directly as a probe cell via `INT_PROBES` containing `3`.

## Exceptions per library

Inside the engine, refusals keep NumPy's exception class names so internal checks remain simple. At the `Dialect` boundary, `shaperules._raises.relabel` replaces `refusal.raises` using generated maps in `src/shaperules/_libraries/raises.py` (built by `tools/generate_raises.py` from `tools/comparison.json` and the generated tables).

- Keys are `(rule, refusal_kind)`, except `reduce_shape`, which keys by `reduce_shape:<name>` so each reduction maps to its own exception class.
- When one `(rule, kind)` raises multiple classes across calls, the map stores their narrowest common base class down to `Exception`. `WIDENED`, beside the maps, lists the pairs where that base is a class other than `Exception`, so that `sr.diverge` does not take it for the class raised.
- Element-type and value-dependent refusals (`no-loop`, `int-overflow`, `negative-power`, `int-value`) vary per cell rather than per rule. The map marks them `AS_MEASURED`, and `relabel` preserves the cell's measured class stored in `Refusal.measured` (which stays out of `repr` and `==`).
- Lazy `Unknown.cases` are relabeled by wrapping the lazy callable rather than forcing evaluation.

## The soundness guarantee

Three independent checks keep every profile honest:

1. **Fixed grid (`tools/check_profile.py`):** Runs every call in the comparison grid through the `Dialect` facade and against the real library, failing if a `Known` or `Refused` disagrees with the library's shape or exception class, or if a bug guard matches no grid call.
2. **Oracle property and table tests in CI (`held`):** A shape rule enters `held` only once its property tests pass with `SHAPERULES_ORACLE=<lib>` in CI. An element-type rule enters once `tools/generate_tables.py --check --library <lib>` and `tools/check_raises.py --types-only` pass. `tests/test_by_value.py` additionally checks Python numbers between probes, 0-d operands, and operators eagerly.
3. **Golden capture (`tests/test_golden.py`):** `tests/golden/numpy.json.gz` records the full answer (repr, refusal fields, doubts, partial, and cases) of every public NumPy rule on fixed grids, guarding against unintended changes to NumPy's outputs.

## Design alternatives rejected

- **Subclassing abstract classes:** Most library differences are data, not control flow, and inheritance (`TorchIndexing(NumpyIndexing)`) silently inherits unmeasured NumPy defaults. Frozen records with no defaults make missing choices a type error.
- **Machine-searched profiles:** Searching decision values against the grid creates ties, requires heuristic scoring for `Unknown`, and can falsely mark unexercised rules as held. Profiles are written by hand and checked by the grid and property tests.
- **A `dialect=` keyword on every rule:** There are too many public rules and internal rule-to-rule calls. `_context.LIBRARY` keeps signatures clean while propagating automatically.
- **Using the Array API standard as the internal interface:** The standard omits `bfloat16`, lacks several operations, and does not capture real library divergences. Instead, `array-api-strict` is one profile on the same `Library` interface.

# Other libraries: design

This page is the design for [issue #31]: the same rules for torch and JAX,
first by measuring where they differ from NumPy, then by a dialect for
each. Nothing on it is built yet. The measurement it rests on was run
before writing it. A probe asked torch 2.15.0, JAX 0.12.1 (32-bit and
64-bit) and array-api-strict 2.6.1 every question the table generator asks
NumPy 2.5.5. The shape-rule property tests were run with torch and JAX
called beside NumPy at every call. A reviewer then checked the claims below
against the raw data and by direct calls.

Part 1 is what the measurement found. Parts 2 and 3 are the design of the
two steps. Part 4 lists the decisions left to the maintainer.

The probe is a prototype of step 1 and is not in the repository; step 1
brings it in as the files Part 2 names. Run as
the NumPy backend, its element-type half reproduces
`src/shaperules/_tables.py` exactly, so it asks the same questions.

## 1. What the measurement found

### The premise needs a correction

The issue says that broadcasting, the matrix product, reductions and basic
indexing follow NumPy in both libraries. That holds for broadcasting and
`matmul` only, in shape and in which calls are refused. It does not hold for
reductions in either library, or for basic indexing in either.

### Shapes

These are the kinds of difference found. The counts the prototype logged
overlap between runs, and some rows came from a harness bug fixed partway
through, so they are not given here. Step 1 measures again on a fixed grid
(Part 2).

| Rule | torch | JAX |
|---|---|---|
| `broadcast`, `broadcast_arrays`, `matmul`, `inner`, `where`, `stack`, `transpose`, `reshape`, `clip` | agrees | agrees |
| reductions | `dim=()` reduces every axis for `sum`, `mean`, `std`, `amax`, `count_nonzero` and others, but not for `any` and `all`. A 0-d tensor takes axis 0 or -1 for every reduction. `prod`, `median` and `quantile` take no tuple of dims. `torch.max` is not `torch.amax`: it refuses a tuple. Nine NumPy reductions have no counterpart. | A 0-d array with axis 0 or -1 is refused for every reduction NumPy allows it for. `median` of an empty axis is refused. The quantile family with `keepdims=True` on 0-d gives `(1,)`, not `()`. `average` over an empty axis gives a shape, where NumPy raises. |
| `index`, basic | Every negative step is refused, even where NumPy's result is empty. Several `...` are accepted. | An out-of-range integer is clamped, not refused, except on an empty axis. |
| `index`, advanced | An int next to an index array counts as basic, whether a Python int or a 0-d index tensor, so the advanced axes go elsewhere: `(2,3,4)[0, :, [0,1]]` is `(2, 3)` in NumPy and `(3, 2)` in torch. A mask that does not match is always refused. | Out-of-range index arrays are clamped. `x[None, False]` gives the wrong shape (a JAX bug). |
| `squeeze` | A size other than 1 is ignored, not refused. | 0-d with an axis is refused. |
| `concatenate`, `hstack` | A 1-D `(0,)` tensor is skipped (a legacy rule). No `axis=None`. | agrees |
| `dot`, `outer` | 1-D only | agrees |
| `tensordot`, `vecdot` | A contracted size of 1 broadcasts. `vecdot` broadcasts before it takes the axis. | agrees |
| `expand_dims` | `unsqueeze` takes one int. | agrees |
| `tile`, `repeat`, `pad` | `repeat` differs at negative counts and on 0-d; `pad` (`F.pad`) differs in what its argument means. | `tile` and `repeat` raise at negative counts where NumPy accepts them. `repeat` refuses a list of counts and takes an out-of-range axis on 0-d. `pad` of a 0-d array with `[(0,)]` is refused. |
| `cumsum`, `diff`, `searchsorted`, `swapaxes`, `moveaxis`, `broadcast_to` | Each differs at 0-d, at an empty axis, or in what its arguments mean. | `cumsum` on 0-d is refused. |

Whether runs of axes add anything was not measured. The prototype mixed the
results of `test_runs.py` with those of `test_shape_rules.py`, which share
ten test names.

### Exceptions

A `Refused` names the exception NumPy raises. Neither library raises the
same one, and neither has `AxisError`:

- torch raises `RuntimeError` for most of what NumPy calls `ValueError`.
- JAX keeps `ValueError` for most. For errors found while tracing
  (`matmul`, `transpose`, `reshape`) it raises `TypeError`.
- An axis out of range raises a different class from one function to the
  next. torch raises `IndexError` in `sum`, `RuntimeError` in
  `concatenate` and `TypeError` in `expand_dims`; `moveaxis` raises all
  three. JAX raises `IndexError` in `swapaxes` and `ValueError` in `sum`.
  Their only common base is `Exception`.

### Element types

These are the cells compared against NumPy, all tables together. A cell
where both libraries refuse counts as equal, whatever the exception.

| Library | Cells | Differ | What most of the difference is |
|---|---|---|---|
| torch | 15,510 | 7,621 | Python numbers refused by about half the functions. `uint16`, `uint32` and `uint64` refused in any promotion and missing many kernels. Products that need equal types. An int with a float gives the float's type. Ints go to `float32`. |
| JAX, 32-bit | 15,932 | 6,959 | 5,577 are width only, 64 bits to 32 |
| JAX, 64-bit | 15,932 | 2,121 | An int with a float gives the float's type. 8 to 32-bit ints go to `float32`. `cumsum` keeps the width. `arctan2` and its relatives accept complex. |
| array-api-strict | 12,249 | 6,758 | Refusals, and no `float16`. Where it answers, it agrees with NumPy in 3,352 of 3,360 cells. The other 8 come from standing `round` in for `rint`. |

The three differences the issue expected:

1. **torch divides two integer tensors into `float32`.** NumPy gives
   `float64`. Confirmed, and it is not only division: every int-to-float
   function does the same (331 cells), and 137 more give `float32` where
   NumPy gives `float16`. JAX 64-bit is not "always `float64`" either. It
   gives `float32` for 8 to 32-bit ints and `float64` for 64-bit ones.
2. **torch refuses a slice with a negative step.** Confirmed, every one.
3. **JAX works in 32 bits by default.** Confirmed, and it narrows the
   operands as well as the result: an array asked for as `int64` is
   `int32`. So in 32-bit JAX the `int64` rows only mean "`int64` was asked
   for". Narrowed inputs give narrowed outputs:
   32-bit(a, b) = narrow(64-bit(narrow(a), narrow(b))) in all but 36 of
   15,932 cells. The 36 are `jnp.dot` with a Python number.

Python ints by value act three ways:

- NumPy raises when the int does not fit the array's type.
- torch accepts any int in [-2⁶³, 2⁶⁴) and wraps it, so `int8` plus 1000 is
  `int8`.
- JAX accepts any int in its default integer's range, whatever the array,
  and raises outside it, even with a `float32` array.

Not measured:

- Python operators, such as `t + 1`, which torch accepts where `torch.add`
  with a number in first place does not;
- 0-d tensors as operands;
- ufunc methods;
- `bfloat16`;
- a default float other than `float32`;
- 2-D products;
- older versions.

## 2. Step 1: measure

One pull request, with no change under `src/`. It has two halves with
different jobs. The **comparison** is exhaustive and deterministic and
makes the page. The **swapped property tests** are a tool for exploring,
and their result is not a check.

### The library adapter: `tools/libraries.py`

The adapter has one factory per library: `numpy()`, `torch()`, `jax(x64)`
and `array_api_strict()`. Each imports its library inside the factory, so
that importing `tests/oracle.py` in the default suite does not need torch.
Like the generator, it is loaded by path: `tools/` is not a package.

The object a factory returns holds:

- `name`, `version`.
- `array(shape, dtype)`: an array to call with.
- `calls(numpy_name)`: the library calls that stand for a NumPy call, as a
  list. Usually there is one. torch's `max` is two, `torch.max` and
  `torch.amax`, and each is measured, because they take different
  arguments. Names and keywords are translated here: `cat`, `dim=`,
  `keepdim=`, `unsqueeze`, `permute`, the `.values` of torch's `median`.
  That is about 60 entries for torch and 3 for JAX. An empty list means
  there is no counterpart.
- `dtype_name(result)`, `shape_of(result)`, and `classify(error)`, which
  replaces the `except` ladder in the generator.

The adapter's table is what "torch's `reduce`" means, so the page prints it,
as [Checked against NumPy] prints NumPy's calls.

### The comparison: `tools/compare_libraries.py`

It compares **NumPy against the library, call by call**. It never compares
a rule against the library, so a change to a rule changes nothing in it.

**Element types.** The generator's askers (`operand`, `cell`,
`method_cell`, `product_cells`, `int_profile`, `tables`) take a library
that defaults to NumPy. `render()` stays NumPy's, and the script still
writes the same `_tables.py`. Three questions are added for the comparison
only:

- `result_type` of pairs and of triples, and `can_cast` of pairs. NumPy's
  answers to these are computed in `dtypes.py`, not tabulated.
- The operator form (`a + b`, `a < b`) of each binary ufunc that has one.
  A client sees operators more often than functions.

These questions are exhaustive, so their answers do not depend on a draw.

**Shapes.** Each rule gets a fixed grid of calls, not Hypothesis draws:

- every shape of rank 0 to 3 with sizes 0 to 3;
- for each function, a fixed list of axis, key and count arguments;
- the cases of the prototype's minimal examples, kept as named rows.

Each call is made on NumPy and on the library. What is kept is the pair of
answers: a shape, or an exception class. Cells are grouped by kind, and a
kind has a fixed definition: (rule, library call, NumPy's answer class,
the library's answer class). The answer classes are "same shape", "other
shape", "refused", and "refused where NumPy answers" or the reverse. Each
kind keeps its smallest example and its count. The exception classes are
kept per (rule, `refusal.kind`), not per kind alone, because one kind
raises different classes in different rules.

Each library and each JAX mode runs in a process of its own, since
`jax_enable_x64` is global to a process. Shapes are measured under both
JAX modes, and the page says whether they differ.

**Output.** `tools/comparison.json` holds, per library and version, the
differing cells, the calls with no counterpart, the shape kinds, and the
exception classes. It also records the NumPy, Python and Hypothesis
versions it was made with. `--render` writes the generated part of the
page. Element-type differences are grouped by what changes (NumPy's answer
to the library's answer), or 32-bit JAX alone would list five thousand
cells.

`--check` regenerates on the installed versions and compares data, not
Markdown. Since the grid is fixed, the same versions give the same data.

### The swapped property tests

`tests/oracle.py` gains the library as a parameter. `test_shape_rules.py`,
`test_runs.py` and `test_advanced_indexing.py` call it through `xp`, about
75 sites. The other users of the oracle (`test_cases.py`, `deciding.py`,
`test_facts.py`, `test_deciding.py`, `test_found.py`) stay on NumPy. The
switch is `SHAPERULES_ORACLE`, and it is read in those three files only.
The tests keep their own element types (`float64`, `int8`). A refusal that
comes from the element type is recorded as such, not as a shape difference.

`SHAPERULES_RECORD=<dir>` makes `call()` record NumPy's answer and the
library's answer and carry on, keyed by the pytest node id. Each xdist
worker writes its own file. The output is the list of rules whose property
test fails under each library. That is what the issue asked for, and it
finds what the grid's shapes are too small to show. Its draws change with
any edit to a test, so it feeds the page's prose, never `--check`.

### The page: `docs/internals/other-libraries.md`

The page opens with written prose:

- the method;
- the call that stands for each NumPy call;
- what was not measured;
- every name in `sr.__all__`, classed as neutral (no library behaviour,
  such as `dim` or `fmt_shape`), measured, or not measured.

A generated region between two markers follows. The page is checked in,
like `_tables.py`, and has three constraints:

- It has no `>>>` lines, because the default suite runs the docs as
  doctests without torch.
- It goes into the nav under "Under the hood", after "Checked against
  NumPy", or `mkdocs --strict` fails.
- A test in the default suite renders the region from
  `tools/comparison.json` and compares it with the page.

### CI

A `libraries` job runs in an environment of its own, with torch from the
CPU index. Nothing goes into `pyproject.toml` or `uv.lock`: torch in a
dependency group would enter the lock for every platform, with the CUDA
packages from PyPI on Linux. The NumPy matrix already installs its
versions per job in the same way.

- **pinned**: the versions `tools/comparison.json` was made with, listed in
  `tools/libraries-pinned.txt`. These are torch, JAX, array-api-strict,
  NumPy and Python, with `JAX_PLATFORMS=cpu`. `--check` must match
  exactly, and the job is required. It runs on pull requests that touch
  `tools/` or `tests/oracle.py`, and on main.
- **latest**: compared against the pinned entry, and not required. A
  difference here is news about torch or JAX, and the fix is to raise the
  pin and regenerate. It runs weekly.
- **explore**: the swapped property tests, weekly, not required. Its report
  is an artifact of the run.

Runtime is not known yet. The prototype's timings (JAX 37 minutes, torch 74
seconds, at 200 examples) come from runs in which tests failed early, so
they are a floor. JAX compiles each operation for each new shape. The grid
should be sized against a measured run before the job is made required.

## 3. Step 2: a dialect (sized by step 1)

Step 2 gets a design of its own once step 1's list exists. What step 1
already fixes is its shape.

### How a client picks one

`sr.dialect("torch")` and `sr.dialect("jax", x64=False)` return an object of
one class, `Dialect`, which carries every public rule under NumPy's name and
signature. The module functions stay NumPy's.

A rule the dialect has not been held to stays an attribute. It answers
`Unknown`, with a reason naming the library, and `dialect.measured` lists
the names that were held. A missing attribute would crash numty: it runs
inside mypy and calls `slice_length` and `normalize_axis` directly.

For mypy, each attribute is a `staticmethod` wrapper typed with a
`ParamSpec`, so signatures survive. There is one class for every dialect,
so no overloads per library are needed.

### Inside

The object passes the dialect to the shared rule through a private
`ContextVar`, as `facts=` does with `_context.ACTIVE`, so no rule is
written twice. A variable that is set only for the length of the call is
not enough. `Unknown.cases` is built when it is first read, after the call
has returned. The lazy parts are where the dialects differ: the slice and
integer splits in `indexing.py`, `squeeze`, and `reshape`. So the cases
capture the context they were made in (`contextvars.copy_context()`), and
the mapping of `raises` is applied when they are built, not by forcing
them in the wrapper.

### Names, and what they mean

The names and keywords stay NumPy's (`concatenate`, `axis=`). Translating
`torch.cat` and `dim=` is the client's job, as the issue says. The meaning
is the library's. Since one NumPy name can stand for two library calls
with two meanings, the branches are keyed by the function's name:

- `reduce_shape("sum", s, axis=())` under torch is every axis.
- `reduce_shape("any", ...)` keeps NumPy's meaning.
- The nameless `reduce` answers only where every reduction of the library
  agrees, and `Unknown` elsewhere.

### `Refusal.raises`

`raises` names the exception the dialect's library raises. It is filled
from step 1's table by (rule, `refusal.kind`). Where one rule and kind
raise several classes, `raises` names their narrowest common base, down to
`"Exception"`. A refusal is never turned into `Unknown` for that, since the
call still certainly raises. The 83 places that build a refusal stay as
they are.

### Element types

Every dialect keeps the 14 types and 17 inputs, so the tables keep one
layout and `dtypes.py` swaps only the table module. A type the library
lacks or half supports shows in its cells, as `!` or `#`. torch's `uint16`
to `uint64` need no special case.

### JAX's 64-bit switch

One dialect with a setting, backed by two generated tables. The narrowing
rule fits all but 36 cells, but generating both costs one file and claims
nothing. The setting also moves `WEAK_DEFAULT` and the range of a Python
int.

### What changes in `src/`

- The 22 reads of `_tables` in `dtypes.py`.
- The promotion functions, which are code, not tables.
- The cache `_UFUNC_ANSWERS`, whose key must take the dialect.
- The integer fast path of `index` (`_fast.py`), which answers before any
  rule runs and would give torch NumPy's negative-step slice. The
  `broadcast` and `matmul` fast paths agree with both libraries.
- `_REDUCTIONS` in `axes.py`.
- The branches the shape table above lists.

numty reads `dtypes.DTYPE_INFO`, `WEAK_DEFAULT` and `promote*` directly. So
a dialect carries its own under `dialect.dtypes`, and the module names keep
their NumPy meaning.

## 4. Decisions for the maintainer

Each has the answer I would take.

1. **The issue's Q1 to Q4, Q6 and Q7.** As the issue proposes, with the
   refinements above:
   - an object per library that keeps every name;
   - NumPy's names, with the library's meaning, keyed by function;
   - the same 14 types in every dialect;
   - one JAX dialect with a setting and two generated tables;
   - a CI job of its own, with pinned required and latest not.
2. **The Array API standard (Q5): a column on the page, not a dialect and
   not the reference.** Where array-api-strict answers, it agrees with
   NumPy. For JAX, the differences lie almost all where it refuses: 84
   cells inside it at 64 bits. torch differs inside it too, in 1,583 of
   the 3,360 cells. These are mostly the unsigned types and products with
   no promotion. Each difference on the page is marked inside or outside
   the standard.
3. **Operators, 0-d tensors and `bfloat16` in step 1.** Operators: measured
   (Part 2), since a type checker sees `a + 1` more than `torch.add`. 0-d
   tensors promote like Python numbers in torch: measured as an extra input
   kind on the page, without adding it to the tables until step 2 decides.
   `bfloat16` is the most common type in torch and JAX code that NumPy does
   not have. I would list it on the page as not covered and leave it to
   step 2, since adding a fifteenth type changes the layout of every table.
4. **Python ints by value.** Each library acts its own way and none matches
   NumPy. Step 1 measures them as for NumPy. The first dialect would answer
   `Unknown` for a Python int operand until it has a table of its own.
5. **Whether torch earns a dialect.** JAX 64-bit is close to NumPy: a
   generated table, clamped indices and the 0-d axis rule. torch is not.
   Its differences include:
   - negative steps and the placement of advanced axes;
   - `dim=()`, per function;
   - `squeeze`, and `concatenate`'s skipped `(0,)`;
   - products with no promotion;
   - Python numbers that half its functions refuse.

   Step 1 gives the count. The order I would take is JAX first, torch
   after.
6. **Where the issue ends.** Step 1 closes with the page and the job. Step
   2 gets a new issue, written from the page.

[Checked against NumPy]: checked-against-numpy.md
[issue #31]: https://github.com/sofeikov/shaperules/issues/31

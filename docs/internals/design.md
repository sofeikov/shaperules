# Core design and proof engine

This page explains the core choices behind shaperules: why every rule returns one of three answers, what a proof means here, how sizes are represented, how the proof engine combines fast algebra with Z3, how the argument gate works, and why element types come from tables. The [guide](../guide/answers.md) shows how to use these features. Five companion pages cover the other subsystems: [Multi-library architecture](libraries.md), [Runs of axes](runs.md), [Cases and preconditions](cases-and-requires.md), [Layouts](layouts.md), and [Graph repair and adapters](graph-repair.md).

```python
>>> import shaperules as sr

```

## Why three answers

A shape rule over concrete integers has two outcomes: the call succeeds with a shape, or the library raises. With symbolic names in the shapes, a third outcome is common: the result depends on the values of the names.

`(n,)` and `(m,)` broadcast when `n` equals `m`, or when either is 1, and raise otherwise. A rule forced to choose only "works" or "raises" has only bad options. Saying "works" misleads a runtime caller whenever `n` and `m` differ. Saying "raises" rejects valid programs. Raising its own exception blurs "the library refuses this" with "the rule cannot tell".

Different clients also want different things from that undecided case:

- A runtime client, such as a lazy array layer, must agree with the library exactly. It can fall back to the library, so "I do not know" is safe and useful.
- A static type checker cannot call the library. If it stops at every doubt, it stops almost immediately. It needs a best reading for diagnostics and downstream checking.

So every rule returns one of three separate answers:

| Answer | Standing |
|---|---|
| `Known` | A proof of the result for every admissible assignment. |
| `Refused` | A proof that the library raises for every admissible assignment. |
| `Unknown` | No proof. Carries a reason and a separate likely reading. |

Strict clients act on `Known` and `Refused` and ignore `likely`. Static clients read all three. Both share one set of rules. [Writing a client](../guide/clients.md) shows both patterns side by side.

## What a proof means

`Known` and `Refused` are claims about every admissible assignment of the names. An assignment maps each name to a non-negative integer. Without [Facts](../guide/facts.md), nothing else is assumed:

- A name can be 0. Arrays can have empty axes.
- A name can be 1, which stretches during broadcasting.
- Two different names can hold the same value.

Those three cases turn many plausible `Known` answers into `Unknown`:

```python
>>> sr.index(("n",), 0).reason
'index 0 needs n to be at least 1'

>>> sr.broadcast(("n",), (3,)).reason
'sizes at axis -1 must be equal or 1: n and 3'

>>> sr.stack([("n",), ("m",)]).reason
'sizes at axis 0 must be equal: n and m'

```

The rule is simple: a rule may always return `Unknown`, and it must never return `Known` or `Refused` when even one admissible assignment disagrees. A conservative answer is safe; a false proof is a bug.

The same discipline applies to size predicates. Two sizes are provably unequal only when no admissible assignment makes them equal. `2*n` and `n` look different, but both equal 0 when `n = 0`:

```python
>>> from shaperules import dims

>>> dims.unequal(sr.dim("2*n"), sr.dim("n"))
False
>>> dims.unequal(sr.dim("2*n"), sr.dim("2*n + 1"))
True

```

The rules still prove strong results using lower bounds, divisibility, pairwise `Facts.not_equal`, and the Z3 proof layer described below:

```python
>>> sr.index(("n + 1",), 0)
Known(value=())
>>> sr.broadcast(("2*n",), (3,)).refusal.kind
'broadcast'
>>> sr.reshape(("2*n + 1",), (2, -1)).refusal.kind
'reshape-size'

```

### The exception is part of the proof

A `Refused` answer names the exception class the library raises, and the tests check that class. Strict clients rely on this so callers catching `IndexError` or `ValueError` still catch the right exception.

When a library raises different exception classes for different assignments, the refusal names their narrowest common base class. `stack` has such a case, documented in the [refusals reference](../reference/refusals.md#axes).

The message text is not part of the proof. shaperules writes messages in terms of the symbolic shapes it received, because a library's own message expects concrete integers.

### The likely reading

`Unknown.likely` holds what follows once the doubt is set aside: the call is assumed valid, and no name is assumed 0, 1, or equal to another name. It is a `Known`, a `Refused`, or `None` when there is no single best reading. Keeping `likely` inside `Unknown` prevents callers from mistaking a guess for a proof; callers reach it through `Unknown.likely` or `best()`.

## Sizes and their forms

A symbolic size that is not a plain integer is stored as a polynomial with integer coefficients, `PolyForm`. Its atoms are named variables and floored divisions by positive integer constants, `Floor(inner, div)`.

| Kind of size | Example | Where the rules produce it |
|---|---|---|
| A sum | `2*n + m - 1` | concatenation adds sizes |
| A product | `2*h*w` | reshape multiplies axes together |
| A sum of products | `h*w + 2*h + 2*w + 4` | element count of a padded image |
| A division | `(n + 1) // 2 + 3` | a slice with a step divides and rounds down |

One representation covers all of these, so every rule can consume any size produced by another rule.

### One spelling

Arithmetic keeps each `PolyForm` in one canonical form: products are expanded, like terms are collected, zero coefficients are dropped, terms are sorted, and constant expressions collapse to `int`.

```python
>>> sr.dim("m + n + 1") == sr.dim("1 + n + m")
True
>>> sr.dim("(n + k)*m") == sr.dim("m*n + k*m")
True
>>> sr.dim("n*2 - n - n")
0

```

Canonical spelling makes structural equality cheap and safe: for `+`, `-`, and `*`, a tuple comparison proves equality with no solver call.

A floored division is normalized as far as pure arithmetic can take it: whole multiples of the divisor move outside the `Floor`, common factors between the dividend and divisor cancel, and nested divisions collapse into one. The remaining dividend keeps coefficients between 1 and `div - 1`, so every atom is non-negative and equals 0 when all names are 0.

```python
>>> sr.dim("(n + 2) // 2") == sr.dim("n // 2 + 1")
True
>>> sr.dim("(2*n + m) // 2") == sr.dim("n + m // 2")
True

```

Beyond those rewrites, `Floor` stays an opaque atom for `==`. Two sizes that agree for every assignment can therefore compare unequal structurally with `==`, while `dims.equal` and the rules prove them equal via Z3:

```python
>>> sr.dim("n//2 + (n + 1)//2") == sr.dim("n")
False
>>> dims.equal(sr.dim("n//2 + (n + 1)//2"), sr.dim("n"))
True

```

### Formula bounds and no approximation

To avoid runaway expansion and solver hangs, `shaperules.forms` enforces hard structural caps: `MAX_TERMS = 64`, `MAX_DEPTH = 16` nested floor levels, `MAX_ATOMS = 256`, `MAX_DEGREE = 16`, and `MAX_COEFF_BITS = 256` (with `_MAX_BITS = 512` at the Z3 boundary). Any size that exceeds these bounds becomes `ANY`, the size nothing is known about. An approximate or truncated formula could look proven while being wrong; `ANY` claims nothing, not even equality with itself.

### Two layers

`shaperules.forms` is the low-level layer. It defines `PolyForm`, `Floor`, and canonical arithmetic without `ANY` or coercion. `shaperules.dims` builds on `forms`, adding `ANY`, `Run`, parsing, formatting, and the Z3-backed proof predicates. Shape rules use `dims`.

## Three-tier proof engine and Z3

Rather than maintaining separate incomplete solvers across modules, shaperules runs a three-tier proof architecture with Z3 (`z3-solver>=5.5.0`) as a unified fallback oracle:

1. **Tier 0 (nanoseconds):** `src/shaperules/_fast.py` handles concrete integer shapes directly and never touches Z3.
2. **Tier 1 (microseconds):** Pure-Python `PolyForm` canonical equality (`==`), sign and interval checks (`bounds`, `provably_ne`), single-variable elimination and pairwise `not_equal` propagation in `Facts`, and single-axis solving in `match_shapes` decide the common symbolic cases.
3. **Tier 2 (milliseconds, resource-bounded):** `src/shaperules/_smt.py` runs only when Tier 1 cannot prove an answer and the call would otherwise stay inconclusive.

All `import z3` usage is isolated inside `src/shaperules/_smt.py`. It loads `z3` lazily on the first Tier 2 query so importing `shaperules` stays fast and never pays Z3 startup cost on concrete calls. Before calling Z3, `src/shaperules/_witness.py` tries small deterministic assignments (up to `_MAX_NAMES = 128` free names) that satisfy every stated fact: most claims have no proof, and a single counterexample settles them in ~0.1 ms without touching Z3.

Soundness invariant: if Z3 hits its resource limit and returns `z3.unknown`, `_smt.py` returns `None`, and the caller keeps `Unknown`. Z3 never creates a false `Known` or `Refused`.

### Determinism and bounded solver time

A proof answer depends on the question alone—never on prior calls, fact-insertion order, or machine load:

- **Fresh `z3.Context` per query:** Reusing a context lets earlier terms steer the search; a fresh context costs under 1 ms and keeps results reproducible.
- **Canonicalized facts:** `_canonical` sorts stated facts and drops duplicates before Z3 or `functools.lru_cache` sees them.
- **`z3.SimpleSolver` only:** Avoids `z3.Solver` tactic pipelines that stop on wall-clock timeouts.
- **Exact real algebra disabled:** `smt.arith.nl.nra` and `smt.arith.nl.nra_check_assignment` are turned off because polynomial resultants bypass `rlimit`.
- **Resource limit (`rlimit`):** Every solver sets `DEFAULT_RLIMIT = 100_000` (counting solver steps, never wall-clock time).
- **Bounded integers and products:** Names carry `_LARGEST = 2**256` as an assumption (not a fact), so solutions are valid and contradictions only count when the assumption is unused. Formula/bit caps (`forms.MAX_TERMS`, `MAX_DEPTH`, `MAX_ATOMS`, `MAX_DEGREE`, `MAX_COEFF_BITS`, and `_MAX_BITS = 512`) and disabling Gröbner bases alongside split products keep work bounded.

### Exact translation to Z3

- **Variables and `ANY`:** Every named size maps to `z3.Int(f"v:{name}")` with `>= 0`. Every `ANY` allocates a distinct `z3.Int(f"a:{i}")` with `>= 0`, so two `ANY` values never alias and named variables never collide with `ANY` slots.
- **`PolyForm` and `Floor`:** Sums and products translate term by term (long products in balanced groups). Each `Floor(inner, div)` translates to Z3 integer division `inner / div`. In SMT-LIB2 integer theory, division by a positive constant `div > 0` is Euclidean division ($x = q \cdot \text{div} + r$, $0 \le r < \text{div}$), which matches Python's floor division `//` for positive, zero, and negative dividends alike.
- **`Facts`:** `stated_to_z3` translates `Facts._stated` directly (`>=`, `<=`, `==`, `!=`, and `%`), skipping `rank>=` facts on runs. Reading `_stated` preserves coupled constraints that derived per-variable intervals lose.
- **`Condition`:** `condition_to_z3` translates `Compare`, `Divides`, `AllOf`, and `AnyOf` iteratively into Z3 boolean formulas.

### Integration and pairwise `Facts.not_equal`

`Facts.not_equal(name, value)` accepts both integers and a second variable name. Two names are normalized lexicographically and stored as `(a, "!=", atom(b))` with `a < b` in `_stated`, and mirrored in `Facts._neq`. Inside `_derive`, `_propagate_neq` pushes pinned integers into `_excluded`, propagates across equality classes, and raises `Contradiction` on `n != n`. Because `stated_to_z3` already handles `!=` between variables, Tier 2 gets pairwise inequalities automatically. `Compare.as_facts()` also maps `n != m` directly into `Facts`.

Each subsystem calls `_smt.py` only after Tier 1 is inconclusive:

| Subsystem | What Tier 2 decides |
|---|---|
| `Facts._derive` | Detects exact contradictions in coupled linear systems, arbitrary-length inequality cycles, and nonlinear equations; discovers uniquely pinned names. |
| `dims` predicates | Backs `equal`, `unequal`, `can_be`, `at_least`, `at_most`, `never_negative`, and `never_positive` for floor-division identities, quadratic signs, and transitive `Facts` chains. |
| `cases` and `reshape` | Resolves divisibility checks (`_divides`, plus deterministic finite residue checks) and dead-branch pruning in `AllOf.under` / `AnyOf.under`, letting `reshape(("n", "n + 1"), (2, -1))` prove its quotient. |
| `match_shapes` | Solves multi-variable and nonlinear waiting axes (with and without `facts`), pinning every name that takes one value across all models and refusing unsatisfiable systems. |
| Cross-axis rules | `joint_unsat` in `_assemble.py` encodes `meet`, `broadcast`, and `broadcast_to` constraints jointly with operand non-negativity and `Facts` for `broadcast`, `broadcast_arrays`, `where`, `clip`, `broadcast_to`, `matmul`, `vecdot`, `tensordot`, `concatenate`, and `stack`. |

To guarantee that proofs without `facts` still hold with `facts`, `joint_unsat` always includes constraints for every axis whose sizes differ as written—even axes already settled by `facts`—and skips Z3 unless constraints share a name, contain a negative term sharing a name, or carry relational/divisibility/exclusion facts. In `matmul` and `vecdot`, `joint_unsat` preserves the core-vs-batch refusal distinction: `Refused("matmul-core")` or `Refused("vecdot-core")` is returned only when the core axis itself never holds, `Refused("matmul-batch")` or `Refused("vecdot-batch")` when the core axis is `Known` and batch axes conflict, and `Unknown(..., likely=Refused(...))` when the core can hold on some assignment and only the joint system is unsatisfiable. Running `joint_unsat(..., assume_large=True)` (constraining free names to `>= 2`) sharpens `Unknown.likely` to `Refused` when a conflict holds for all large sizes.

```python
>>> dims.never_negative(sr.dim("n*n - 3*n + 2"))
True
>>> dims.unequal("n", "m", sr.Facts().not_equal("n", "m"))
True
>>> sr.fmt_shape(sr.reshape(("n", "n + 1"), (2, -1)).value)
'(2, (n*n+n)//2)'
>>> sr.broadcast(("n", "n + 2"), (2, 2)).refusal.kind
'broadcast'
>>> sr.Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "3*a+2*b").equal("v", 12).bounds("a")
(2, 2)
>>> sr.match_shapes({"x": ("a+b", "a-b")}, {"x": (10, 2)})
Known(value=Bindings(dims={'a': 6, 'b': 4}, runs={}))

```

## How a shape answer is put together

Most rules decide axis by axis using two helpers:

- `match_pair`: the size several sizes must all equal (inner sizes of `matmul`, fixed axes of `concatenate`).
- `broadcast_pair`: the size several sizes broadcast to, where 1 stretches.

Each helper returns an `Outcome` for one axis. The rule combines per-axis answers into the shape answer:

- If any axis is `Refused`, the call is `Refused`.
- Otherwise, if any axis is `Unknown`, the answer is `Unknown` with all doubts listed. Its `likely` joins the per-axis likely sizes only when every doubtful axis has one.
- Otherwise, every axis is proven and the answer is `Known`.

```python
>>> answer = sr.broadcast(("n", "k", 3), (4, "m", 3))
>>> print(answer.reason)
sizes at axis -3 must be equal or 1: n and 4; sizes at axis -2 must be equal or 1: k and m
>>> answer.likely is None
True

```

Axis -3 has a likely size (4), while axis -2 has none because `k` and `m` are distinct names. The combined answer therefore has `likely=None`.

## Argument gate and multi-fault refusals

Every public rule—including `layout` and `dtypes` helpers—passes through `src/shaperules/_gate.py` before reading any operand. The gate enforces exact supported types and practical integer ceilings, raising `sr.UnsupportedArgument` (a `TypeError`, never `Refused`) for anything outside the contract:

- **Exact types:** Control integers accept only plain Python `int` or signed and small unsigned NumPy integer scalars (`int8`–`int64`, `uint8`–`uint32`), never `bool`, `np.bool_`, `np.uint64`, `IntEnum`, `__index__` objects, or `ndarray`. Flags accept only plain Python `bool`. Sequences and symbol names are checked strictly, with no `.name` or iterable duck typing.
- **Practical ceilings:** Axes, `diff.n`, and `tensordot` counts lie in `[-1024, 1024]`; `rank` arguments lie in `[0, 32]`; control arguments (`repeats`, `reps`, `pad_width`, `kth`, slice bounds, integer index items, and index lists) lie in `[-10**9, 10**9]`; shape sizes, literals in size strings, and strides lie in `[-10**15, 10**15]`. Input ranks and index-key lengths are capped at 32, and `ufunc_table`/`register_ufunc` support 1 to 4 inputs (`MAX_UFUNC_NIN = 4`).
- **Narrow per-library forms:** A few argument forms differ by library (for example, NumPy and JAX reductions reject `list` axes, while torch accepts them; torch and JAX reject a single int for `transpose`; torch rejects NumPy scalar operands in `broadcast`).

Keeping arrays, `uint64`, `np.bool_`, ragged lists, and extreme control integers out of the rules eliminates C-overflow emulation and wrapper quirks that real code does not write.

When a call violates a single rule, shaperules returns `Refused` with that rule's `kind` and the library's exception class in `raises`. When a call violates two or more rules at once, shaperules returns `Refused` for one of them without promising which fault the library checks first. The full contract is in [Supported arguments](../reference/arguments.md) and [Refusals](../reference/refusals.md).

## Tables for what a ufunc returns

Element-type promotion is read from generated pairwise tables and folded with a library's n-ary strategy. For NumPy, the fold sorts operands by kind (complex, float, integers, bool), which reproduces `np.result_type` on every combination of the fourteen element types. Why an order-dependent left fold fails for NumPy is explained in [Checked against NumPy](checked-against-numpy.md#promotion-is-not-a-pairwise-fold).

Ufunc, reduction, and product result types are also tabulated rather than re-implemented from loop-selection logic:

```python
>>> sr.ufunc_dtype("sqrt", "int8").value
'float16'
>>> sr.ufunc_dtype("sqrt", "int32").value
'float64'
>>> sr.ufunc_dtype("true_divide", "int8", "int8").value
'float64'
>>> sr.ufunc_dtype("absolute", "complex64").value
'float32'
>>> sr.ufunc_dtype("negative", "bool").refusal.kind
'no-loop'

```

`tools/generate_tables.py` queries the installed library once ahead of time and writes compact single-character tables (`src/shaperules/_tables.py` for NumPy's ufuncs, reductions, and products, and `src/shaperules/_libraries/*_types.py` for each library's element types). Two safeguards keep tables trustworthy:

- Tests regenerate each table against the library under test and fail on any cell difference.
- Any ufunc or element type outside the table returns `Unknown`, never a guess.

[Multi-library architecture](libraries.md) describes how per-library tables, Python numbers by value, operators, and 0-d operands work across NumPy, JAX, torch, MLX, and array-api-strict.

## No array-library dependencies

The package depends on `z3-solver` and on no array library (NumPy, JAX, torch, and MLX are not required). It installs alongside any NumPy 2 or with no array library at all. NumPy and torch dtypes and NumPy integer scalars are recognized by type metadata without importing those libraries. The trade-off is that shaperules describes each library from outside, so the oracle tests in CI hold every rule and table against the real libraries.

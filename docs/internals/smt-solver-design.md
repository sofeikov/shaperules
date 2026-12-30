# Z3-backed SMT proof layer: design

This design replaces the fragmented 1-variable and fixed-depth solvers in `shaperules` with a unified SMT proof layer in `src/shaperules/_smt.py`, backed by `z3-solver` as a required dependency ([issue #263](https://github.com/sofeikov/shaperules/issues/263)). It specifies the two-tier architecture (fast symbolic algebra first, Z3 fallback on undecided checks), the exact translation of `PolyForm`, `Facts`, and `Condition` to Z3, integration into `Facts`, `dims`, `cases`, `match_shapes`, and cross-axis shape rules, and the packaging and documentation changes required for `z3-solver`.

## 1. Why Z3 instead of custom mini-solvers

Four modules currently maintain separate incomplete solvers:

- **`_solve_unit` (`src/shaperules/facts.py`):** Eliminates only variables with coefficient `1` or `-1` that appear once. Non-unit systems (`2*a + 3*b == 13, 3*a + 2*b == 12`) stay unsolved, and inconsistent systems (`2*a + 3*b == 13, 4*a + 6*b == 24`) miss `Contradiction`.
- **`_swaps` (`src/shaperules/facts.py`):** Substitutes `name <= size` bounds only up to `depth=2`. Chains of length 3 or more (`a <= b <= c <= d`) fail to prove `d - a >= 0`.
- **`_step` (`src/shaperules/matching.py`):** Solves only 1-variable linear axes one at a time. Multi-variable systems, powers (`a*a == 9`), and `Facts`-pinned names stay `Unknown`.
- **`forced` (`src/shaperules/_assemble.py`):** Runs a 1-variable loop for `concatenate`, `stack`, and `tensordot` only. `broadcast`, `broadcast_to`, `matmul`, and `vecdot` run no cross-axis check at all.

Beyond `#263`, the open roadmap includes polynomial divisibility and quadratic signs (`#264`), divisor-aware slices (`#265`), multi-dimensional `layout.overlap` and `layout.in_place` (`#266`, `#239`), `Facts.not_equal` between names (`#267`), cross-library divergence witnesses (`#240`), CEGIS rule synthesis (`#238`), and graph repair (`#241`). Writing a separate custom solver for each of these builds a large, brittle maintenance burden. One ~300-line translation to Z3 handles all of them with a single battle-tested decision engine.

`z3-solver` (currently `5.5.0.0`, 16–50 MB) publishes `py3-none-*` ABI-independent `ctypes` wheels for Linux (`x86_64`, `aarch64`, `riscv64`), macOS (`arm64`, `x86_64`), and Windows (`win32`, `amd64`, `arm64`). Those wheels install on Python 3.11 through 3.14 without compilation. `shaperules` still requires no NumPy, PyTorch, JAX, or MLX.

The table below shows verified reproducers on `main` and their target answers with `_smt.py`:

| Call | Current answer | Target answer |
|---|---|---|
| `Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "3*a+2*b").equal("v", 12)` | `bounds("a") == (0, 4)`, `bounds("b") == (0, 4)` | `bounds("a") == (2, 2)`, `bounds("b") == (3, 3)` |
| `Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "4*a+6*b").equal("v", 24)` | No error raised | Raises `Contradiction` |
| `dims.never_negative("d - a", facts=Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d"))` | `False` | `True` |
| `dims.equal("n//2 + (n + 1)//2", "n")` | `False` | `True` |
| `dims.never_negative("n*n - 3*n + 2")` | `False` | `True` |
| `dims.unequal("n*n", "2*n + 1")` | `False` | `True` |
| `sr.reshape(("n", "n + 1"), (2, -1))` | `Unknown` | `Known((2, (n*n+n)//2))` |
| `sr.match_shapes({"x": ("a+b", "a-b")}, {"x": (10, 2)})` | `Unknown` | `Known(Bindings({'a': 6, 'b': 4}))` |
| `sr.match_shapes({"x": ("a*a",)}, {"x": (9,)})` | `Unknown` | `Known(Bindings({'a': 3}))` |
| `sr.match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=Facts().equal("a", 2))` | `Unknown` | `Known(Bindings({'a': 2, 'b': 3}))` |
| `sr.broadcast(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3)))` | `Refused("broadcast", ...)` |
| `sr.broadcast_to(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3)))` | `Refused("broadcast-to", ...)` |
| `sr.matmul(("n", 2, "n"), (3, 4, 5))` | `Unknown(..., likely=Known((3, 2, 5)))` | `Unknown(..., likely=Refused("matmul-core"))` (Issue #150: core holds at `n = 4`) |
| `sr.matmul(("n", "n", 2, 4), (2, 3, 4, 5), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3, 2, 5)))` | `Refused("matmul-batch", ...)` |
| `sr.matmul(("n-5", 2, "n"), (3, 4, 5))` | `Unknown(..., likely=Refused("matmul-core"))` | `Refused("matmul-core", ...)` |
| `sr.broadcast(("n", "n + 2"), (2, 2))` | `Unknown` | `Refused("broadcast", ...)` |
| `sr.tensordot(("a+b", "a-b"), (10, 3), axes=2)` | `Unknown` | `Refused("tensordot-size", ...)` |

## 2. Two-tier execution model

Z3 does not replace `PolyForm`, `_fast.py`, or `Cases`. It sits behind them as a sound proof oracle:

1. **Tier 0 (nanoseconds):** `_fast.py` handles concrete integer shapes directly. It never calls Z3.
2. **Tier 1 (microseconds):** `PolyForm` canonical equality (`==`), interval arithmetic (`_interval`), and single-variable `_derive` propagation decide the common cases in pure Python.
3. **Tier 2 (milliseconds, resource-bounded):** `src/shaperules/_smt.py` runs only when Tier 1 cannot prove an answer (when a rule or predicate would otherwise return `Unknown` or inconclusive).

Soundness invariant: if Z3 returns `z3.unknown` (for example on a hard nonlinear query that hits the resource limit), `_smt.py` returns `None`, and the caller keeps `Unknown`. Z3 never produces a false `Known` or `Refused`.

Performance rules:

- **Lazy import:** `_smt.py` imports `z3` inside a cached loader on the first Tier 2 query, so `import shaperules` stays fast (< 20 ms) when only concrete or simple symbolic calls run.
- **Resource limit (`rlimit`), never a clock:** Every solver sets `rlimit` (`DEFAULT_RLIMIT = 100_000`). It counts solver steps, so the answer does not depend on the machine's load. It is no bound on time by itself: most queries take 1 to 5 ms, a hard one about 0.1 s, and one with long coefficients about 1 s a pass. Section 2.1 gives what keeps those numbers true.
- **Sizes tried first:** Most questions have no proof, and one assignment that breaks the claim shows it. Before Z3 is asked, `src/shaperules/_witness.py` tries about ten small assignments, and one more for each name (up to `_MAX_NAMES = 128` free names), that keep to every fact as stated. For example, `b*c == b*g` fails at `b = 2`, `c = 3`, `g = 5`, so the answer is "not proven" after about 0.1 ms. The assignments depend on the question alone, and an assignment only ever shows that a proof does not exist, so no answer rests on them that Z3 could contradict. In the searches of [#356](https://github.com/sofeikov/shaperules/issues/356) and [#357](https://github.com/sofeikov/shaperules/issues/357) this settles more than nine questions in ten.
- **Memoization:** `Facts` and `PolyForm` are immutable and hashable, so `_smt.py` caches small proof queries with `functools.lru_cache` to avoid repeating identical solver calls inside loops and `Cases` expansion.

### 2.1 The same question gets the same answer, in bounded time

The answer to a query depends on the question alone. It does not depend on earlier calls, on the order the facts were stated in, or on the machine's load ([#279](https://github.com/sofeikov/shaperules/issues/279)). Four rules give that:

- **A context for each query.** In a shared `z3.Context`, earlier queries number the terms, and the numbers steer the search. A hard query then ends within `rlimit` after three unrelated calls and not after five. A new context costs under 1 ms.
- **Sorted facts.** Equal `Facts` can be stated in any order, so `_canonical` sorts them and drops repeats before Z3 or the cache sees them.
- **The SMT core alone (`z3.SimpleSolver`).** `z3.Solver` first runs a chain of tactics, and some of them stop on a wall-clock timeout. On a busy machine the same query can then answer `unknown`.
- **No exact real algebra (`smt.arith.nl.nra` and `smt.arith.nl.nra_check_assignment` are off).** That step computes resultants of polynomials, and `rlimit` does not count the work. Some systems of two quadratic equations in two names did not finish in 8 seconds, so no limit on the size of a system makes it safe.

`rlimit` does not bound the time of one query by itself, since it counts the steps of the search and not the work inside a step ([#321](https://github.com/sofeikov/shaperules/issues/321)). Profiles of queries that ran for a minute or did not end showed that work in three forms:

- **Long integers.** An operation on two integers counts once, whatever their length. The integers of the question can be long themselves: two equations, each on a product of two linear forms in five names with 60-digit coefficients, did not end in 50 s. And where a name has no upper bound, Z3 can put a product into the next one, and the integers double in length each time. For `(a+b-1)` to the power 5 they had 10,000 digits after about 1,300 learned clauses, and one step of the simplex then took seconds.
- **Long products.** Z3 looks at each way to split a product in two. A product of `k` factors has about `2**k` splits, and none of them is counted. `(n-1)` to the power 24 did not end in 12 s for that reason.
- **Gröbner bases.** The polynomials and their coefficients get longer with each simplification.

Six rules keep all three small. None of them reads a clock:

- **No size over `2**256` (`_LARGEST`).** Z3 gets that bound on each name as an assumption, not as a fact. A solution it finds is a solution of the question. A contradiction counts only where Z3 did not use an assumption for it. For example, `n >= 2**300` contradicts the assumption, and a pass that assumes it answers `unknown`.
- **Fewer steps for a long question (`_FULL_BITS = 2048`).** Z3 gets at most `rlimit * 2048 / bits` steps in a pass, where `bits` is the length of all integers of the question together: coefficients, constants and the divisors of floor divisions. For example, 30 terms with 200-bit coefficients have 6000 bits, so no pass gets more than a third of `rlimit`. A question of up to about 680 bits, as nearly all questions about shapes are, keeps every limit in full.
- **No integer over 512 bits (`_MAX_BITS`).** With longer ones even a pass of a few steps could take 10 s, so they never reach Z3. A fact that holds one is left out, and a question that holds one is undecided.
- **Short products (`_MAX_SPLITS = 2**13`).** The products of one formula may have that many splits in all: a formula of two terms may have 12 factors in each, and one of 64 terms 7. A longer product reaches Z3 in groups, with a new variable for each group. With a limit of 8, `n` to the power 9 is sent as `p*n`, with `p` equal to `n` to the power 8. The question stays the same.
- **No search for the bounds of products in a long pass (`smt.arith.nl.optimize_bounds` is off).** That step makes most of the long integers.
- **Short runs of the Gröbner basis (`smt.arith.nl.grobner_max_simplified` is 50).** The long passes of a query with a grouped product build no basis at all, since a basis puts the groups back together.

A query has up to six passes, and the next one runs where the last answers `unknown`. The first three are short: each gets a twentieth of `rlimit` and assumes no bound. In so few steps no integer gets long. The first runs as described, the second without branching, and the third without Gröbner bases. The last three repeat them with the bound on each name: the first of them with the full `rlimit`, and the other two with three times that. The first pass alone decides about 98 of 100 queries of the test suite. Of 16,000 random hard queries, of degree up to 30, the longest took 9.4 s and 99 of 100 took under 1 s. Of 1,600 random queries with integers of up to 2000 bits, the longest took 9.1 s. The slowest queries found have many coefficients of 100 to 350 bits: of 500 such queries, one took 16 s and 19 took over 5 s. In a later set of 939, one system of equations with 8386 bits took 97 s, over its passes with and without the facts. These limits come from measurements on Z3 5.5.0, the oldest release shaperules takes: Z3 gives no promise for the time of one step.

A question that the three short passes leave open is asked again in fewer names (section 2.2), with the short passes and the first long one. Only what is still open then gets the three long passes as it was written. Where pinned names are looked for (`solve_unique`), the long passes come first, since the names found depend on the solutions found. So a question makes at most ten checks, and at most 8.3 times `rlimit` steps in place of 7.15.

Two exact checks in Python settle common cases that the passes leave open: a sum of squares is never negative (`n*n + m*m - 2*n*m >= 0`), and a stated `n != m` proves `n*n != m*m`, since `n*n - m*m == (n - m)*(n + m)`.

Some questions stay undecided. For example, `n*n == m*m` with `n != m` has no solution, and `Facts` does not raise `Contradiction` for it.

### 2.2 The facts are put into the question

Z3 does not see by itself that `b*d == 8*b*(d//8)` where 8 divides `d`, since the names `b` and `d` meet in a product. The exact real algebra that is off (section 2.1) decided some of these, and so did a tactic of `z3.Solver` that puts equalities into the question. `_rewritten` does that step in Python, exactly and with no clock ([#349](https://github.com/sofeikov/shaperules/issues/349)). It takes one name after the other out of the facts:

- **A name that is equal to a formula becomes the formula.** `d == h*k` puts `h*k` for `d`, in the other facts and in the question. Equalities that are left over stay facts: with `d == g*m` too, `h*k == g*m` stays. A formula that may be negative, as `b*c - 1` may, is stated to be at least 0, since the name was a size.
- **A name that an integer divides becomes that integer times a new name.** With `8 | n` and `12 | n`, `n` becomes `24*k`. The divisions then fold in `forms.floor_div`: `(24*k)//8` is `3*k`. The new name holds a space, which no name of a user does.
- **A name that a quadratic equation gives one size becomes that size.** `n*n + n == 10302` gives 101, by a square root in integers. The equation may hold one floored division, as `n*(n-1)//2 == 4950` does: `_sizes` tries each remainder. The equations of `match_shapes` count as facts here, so `h*w == 50176` with `h + w == 448` first loses `h`, and then `w` is 224.

Then both sides of a comparison lose the factor that they share. No atom is negative, so `b*x <= b*y` is `b == 0 or x <= y`, and `b*x != b*y` is `b != 0 and x != y`. Both are exact, so a refusal still needs a proof that `b` is not 0.

For example, take `b*h*k == b*g*m` with `d == h*k` and `d == g*m`. The facts become `h*k == g*m`, and the question becomes `b == 0 or h*k == g*m`. Z3 proves it in the first pass.

The new question has a solution where the old one has: each step only leaves out a name whose value the others give, and no fact is dropped. So a proof, a refusal and a solution of the new question all hold for the old one, and `_Question.size` works out the names that were left out. Each step uses up an equality or a divisor, so equalities in a circle end. The facts are sorted first, so the order in which they were stated does not count.

The result stays short: a formula of more than 64 terms (`forms.MAX_TERMS`), 16 floor levels (`forms.MAX_DEPTH`), 256 atoms (`forms.MAX_ATOMS` / `_MAX_ATOMS`), degree 16 (`forms.MAX_DEGREE`), or a coefficient/divisor over 256 bits (`forms.MAX_COEFF_BITS`; `_MAX_BITS = 512` at the Z3 boundary) stops this step, and the names then stay as they are. Model minimization (`find_minimal_model`) caps binary search at 32 Z3 queries per pass (`_MAX_MINIMIZE_STEPS`). The rules of section 2.1 for integers and products count for the new question too. Formulas that are put into each other give higher products and longer integers, and `rlimit` does not count that work. So two rules are stricter for the new question:

- **Not asked over 2048 bits (`_FULL_BITS`).** With seven facts of degree up to 11 and integers of about 330 bits, the first short pass took 15.6 s on the rewritten question and 0.06 s on the one as written.
- **No Gröbner basis beside a split product, in the short passes too.** On a question of 927 bits with facts of high degree, the first short pass took 7.8 s with one. The whole question now takes 0.15 s.

Some kinds of questions about products stay open:

- **A product of bounds**, as `m*a <= n*h` with `m <= n` and `a <= h`, or `4*(h//2)*(w//2) <= h*w`. This needs a new name for each difference, as `n = m + r`.
- **A difference of two quadratic formulas under a floor**, as `n*(n+1)//2 != m*(m+1)//2` with `n != m`.
- **A quadratic equation with two sizes that fit**, or one in two names that no other equation joins. Z3 gets these as they are.

## 3. Core module: `src/shaperules/_smt.py`

All `import z3` usage is isolated inside `src/shaperules/_smt.py`. Every function exposes strict Python types at its boundary, and `pyproject.toml` adds a `mypy` override for `z3.*`.

### 3.1 Exact translation from `shaperules` to Z3

- **Variables and domain:** Every named size `name` maps to one `z3.Int(name)` constrained by `x >= 0`. Each `ANY` (`AnyDim`) maps to a fresh `z3.Int(f"__any_{i}")` with `>= 0` so two `ANY` sizes never alias.
- **`PolyForm` and `Floor`:** A `PolyForm` translates term by term into a sum of products of `z3.Int` atoms, and a long product in groups (section 2.1). Each `Floor(inner, div)` translates to `to_z3(inner) / div`. In SMT-LIB2 integer theory, division by a positive integer constant `div > 0` is Euclidean division: $x = q \cdot \text{div} + r$ with $0 \le r < \text{div}$. For `div > 0`, that equals floor division $\lfloor x / \text{div} \rfloor$ for all integers $x$ (positive, zero, and negative), matching Python's `//` exactly. For example, `n//2 + (n + 1)//2 == n` translates to `n / 2 + (n + 1) / 2 == n`, whose negation is `unsat`, proving `dims.equal("n//2 + (n + 1)//2", "n") == True`.
- **`Facts`:** `facts_to_z3(facts)` translates `facts._stated` directly (skipping `rank>=` facts on `Run`s):
  - `(who, ">=", b)` $\to$ `x >= b`
  - `(who, "<=", b)` $\to$ `x <= to_z3(b)`
  - `(who, "==", b)` $\to$ `x == to_z3(b)`
  - `(who, "!=", b)` $\to$ `x != b`
  - `(who, "%", d)` $\to$ `x % d == 0`
  - Because translation reads `_stated` directly rather than derived intervals, Z3 sees the exact joint constraint system without approximation loss. For example, `Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d")` emits `a <= b`, `b <= c`, `c <= d`, which immediately proves `d - a >= 0`.
- **`Condition`:** `condition_to_z3(cond)` translates `Compare` (`==`, `!=`, `<=`, `>=`), `Divides` (`size % d == 0` or `!= 0`), `AllOf` (`z3.And`), and `AnyOf` (`z3.Or`).

### 3.2 Query primitives

```python
SmtStatus = Literal["sat", "unsat", "unknown"]

def is_sat(
    constraints: Sequence[Any],
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None: ...

def prove(
    assumptions: Sequence[Any],
    goal: Any,
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None: ...

def find_model(
    constraints: Sequence[Any],
    names: Sequence[str],
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> dict[str, int] | None: ...

def unique_values(
    constraints: Sequence[Any],
    names: Sequence[str],
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> tuple[SmtStatus, dict[str, int]]: ...
```

- **`is_sat(constraints)`:** Returns `True` (`sat`), `False` (`unsat`), or `None` (`unknown`).
- **`prove(assumptions, goal)`:** Checks `is_sat([*assumptions, z3.Not(goal)])`. Returns `True` when the negation is `unsat` (goal proven), `False` when a counterexample model exists, or `None` on `unknown`. For example, `prove([n >= 0], n * n - 3 * n + 2 >= 0)` returns `True` because the negation is `unsat` over integers.
- **`find_model(constraints, names)`:** Returns one concrete non-negative assignment `{name: int}` when `sat`, or `None` otherwise.
- **`unique_values(constraints, names)`:** Finds every name in `names` that takes the same integer value across all models of `constraints`:
  1. Run `s.check()` on one incremental `z3.Solver` instance. Return `("unsat", {})` or `("unknown", {})` if not `sat`.
  2. Read model $M_0$ for all `names`, and initialize candidate set `candidates = set(names)`.
  3. While `candidates` is non-empty, pop `x` from `candidates`, `s.push()`, add `env[x] != M_0[x]`, and run `s.check()`:
     - If `unsat`, `x` is uniquely pinned to `M_0[x]`: record `pinned[x] = M_0[x]` and `s.pop()`.
     - If `sat`, read model $M_1$, remove `x` **and every other candidate `y` with `M_1[y] != M_0[y]`** (model-based filtering cuts extra solver calls), then `s.pop()`.
     - If `unknown`, leave `x` unpinned and `s.pop()`.
  - Concrete example: on `a*a == 9` (`a >= 0`), Z3 finds $M_0 = \{a: 3\}$, checks `a != 3` (`unsat`), and returns `("sat", {"a": 3})`. On `a + b == 5` (`a, b >= 0`), Z3 finds $M_0 = \{a: 0, b: 5\}$, checks `a != 0`, gets $M_1 = \{a: 1, b: 4\}$, filters out both `a` and `b` in one step, and returns `("sat", {})`.

## 4. Integration with `Facts`, `dims`, and `cases`

### 4.1 `Facts` (`src/shaperules/facts.py`)

Keep the fast `_derive` interval and `_fixed` substitution loop in place so simple bounds and `Facts.simplify` stay microsecond-fast and preserve canonical naming. Add a Tier 2 Z3 pass in `_derive` only when `stated` contains equations, relational `within` bounds, or multiple discrete constraints:

1. **Exact contradiction check:** Run `is_sat(facts_to_z3(self))`. If `False`, raise `Contradiction`. This catches inconsistent linear systems (`2*a + 3*b == 13, 4*a + 6*b == 24`), arbitrary-length negative cycles (`a <= b - 1, b <= c - 1, c <= d - 1, d <= a`), and nonlinear contradictions (`a*a == 5`).
2. **Pin discovery:** When equations or `within` cycles exist (names appearing in `equations` or in a strongly connected component of `within`), call `unique_values` on those names. Write newly pinned integers into `low`/`high`/`_fixed` so `Facts.bounds` and `Facts.simplify` expose them directly (solving `2*a + 3*b == 13, 3*a + 2*b == 12` to `a = 2, b = 3`).
3. **Preserve `#224`:** `Facts.bounds` still keeps the tighter of original and substituted intervals, and `Facts.bounds(expr)` stays fast (interval + `_swaps`) while exact relational predicates delegate to `_smt.prove` below.

### 4.2 `dims` predicates and `cases` (`src/shaperules/dims.py`, `src/shaperules/cases.py`)

Each boolean proof predicate runs its existing Tier 1 algebraic check first and falls back to `_smt.prove` only when Tier 1 returns inconclusive:

| Function | Tier 2 Z3 goal (under `facts_to_z3(known)` and `x >= 0`) | Concrete win |
|---|---|---|
| `dims.equal(a, b, facts)` | `to_z3(a) == to_z3(b)` | `equal("n//2 + (n+1)//2", "n")` $\to$ `True` |
| `dims.unequal(a, b, facts)` | `to_z3(a) != to_z3(b)` | `unequal("n*n", "2*n + 1")` $\to$ `True` |
| `dims.can_be(v, target, facts)` | `is_sat(..., to_z3(v) == target)` | Exact check under arbitrary `Facts` |
| `dims.at_least(v, bound, facts)` | `to_z3(v) >= bound` | `at_least("d - a", 0, a <= b <= c <= d)` |
| `dims.at_most(v, bound, facts)` | `to_z3(v) <= bound` | Tight upper bounds under chains/equations |
| `dims.never_negative(v, facts)` | `to_z3(v) >= 0` | `never_negative("n*n - 3*n + 2")` $\to$ `True` |
| `dims.never_positive(v, facts)` | `to_z3(v) <= 0` | Mirror of `never_negative` |
| `cases._divides(size, d, facts)` | `to_z3(size) % d == 0` (and `!= 0`) | `reshape(("n", "n+1"), (2, -1))` $\to$ `Known` |
| `AllOf.under` / `AnyOf.under` | `prove(facts, condition_to_z3(self))` | Exact dead-branch pruning in `Cases.under` and `sr.requires` |

Guard against unnecessary Z3 calls: skip Tier 2 when an operand is `ANY`, or in `equal`/`unequal` when two distinct plain names (`n` vs `m`) have no `Facts` mentioning them (two unconstrained names can always be equal or unequal, so the answer is `False` in $O(1)$ without touching Z3).

## 5. Integration with `match_shapes` (`src/shaperules/matching.py`)

`match_shapes` keeps its fast single-axis pass and existing refusal order (`match-rank` $\to$ direct literals, runs, and 1-variable linear formulas), then uses `_smt.unique_values` when `waiting` remains non-empty:

1. **Waiting pass without `facts`:** Translate every remaining waiting axis `item.size == item.actual` (after substituting bound `sizes`) to Z3 constraints and call `unique_values(constraints, free_names)`:
   - If `status == "unsat"`, return `Refused("match-size", ...)` (or `"match-divisible"` / `"match-negative"` for single-axis failures already caught by `_step`), citing the waiting axes.
   - If `pinned` binds new pattern names, record them in `sizes` (with `origin` listing the participating axes, such as `"x axis 0, x axis 1"`) and resume `_step` to evaluate and verify every remaining axis.
   - Concrete examples solved automatically: `("a+b", "a-b")` vs `(10, 2)` $\to$ `a=6, b=4`; `("a*a",)` vs `(9,)` $\to$ `a=3`; `("a*b", "a+b")` vs `(12, 7)` stays `Unknown` (both `(3, 4)` and `(4, 3)` satisfy it), while adding `Facts().at_most("a", "b")` uniquely pins `a=3, b=4`.
2. **`Facts`-assisted pass:** If `waiting` is still non-empty and `facts is not None`:
   - First run `_broken(facts, sizes, origin, runs, run_origin)` on already-bound names so direct axis violations report their exact axis origin.
   - Call `unique_values([*waiting_z3, *facts_to_z3(facts)], free_pattern_names)`.
   - If `status == "unsat"`, return `Refused("match-facts", ...)`.
   - Bind only names present in `patterns` (never add unrelated names from `facts` to `Bindings.dims`), resume `_step`, and run the final `_broken` check.
   - Example: `match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=Facts().equal("a", 2))` returns `Known(Bindings({'a': 2, 'b': 3}))`.
3. **Existing test update:** Update `tests/test_matching.py:174` where `sr.match_shapes({"x": ("n*n",)}, {"x": (9,)})` currently asserts `Unknown` to assert `Known(Bindings({"n": 3}))`. Keep `("a*b",)` and `("n//2",)` as `Unknown`.

## 6. Cross-axis joint solving (`_assemble.py`, `elementwise.py`, `products.py`, `reshaping.py`)

### 6.1 Direct disjunctive encoding in `joint_unsat` (`src/shaperules/_assemble.py`)

With Z3, cross-axis checking no longer needs a separate linear-only solver or a two-phase substitution workaround. Every axis constraint encodes directly as a Z3 boolean formula:

```python
def joint_unsat(
    constraints: Sequence[tuple[int, Dim, Dim, Literal["meet", "broadcast", "broadcast_to"]]],
    *,
    sizes: Sequence[Dim] = (),
    facts: Facts | None = None,
    assume_large: bool = False,
) -> bool: ...
```

- **Constraint encoding:**
  - `"meet"`: `to_z3(a) == to_z3(b)`
  - `"broadcast"`: `z3.Or(to_z3(a) == to_z3(b), to_z3(a) == 1, to_z3(b) == 1)` (or `to_z3(a) == to_z3(b)` when `assume_large=True` and `1 not in (a, b)`)
  - `"broadcast_to"`: `z3.Or(to_z3(have) == to_z3(want), to_z3(have) == 1)` (or `to_z3(have) == to_z3(want)` when `assume_large=True` and `have != 1`)
- **Operand non-negativity and `Facts`:** Add `to_z3(s) >= 0` for every non-`ANY` operand size `s` (important for formulas such as `n - 1` so Z3 never considers invalid negative axis sizes), plus `facts_to_z3(facts)` when `facts` is active. When `assume_large=True`, also add `x >= 2` for every free name not bounded below `2` by `facts`, matching `shaperules`'s likely-reading convention.
- **Verdict:** Call `is_sat(all_z3_constraints)`. If `False` (`unsat`), no valid size assignment exists across all axes simultaneously, so the rule returns `Refused`!

Concrete examples solved by one `joint_unsat` call:

- `sr.broadcast(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` $\to$ `unsat` $\to$ `Refused("broadcast", ...)`.
- `sr.broadcast(("n", "n + 2"), (2, 2))` (no `Facts`) $\to$ `unsat` $\to$ `Refused("broadcast", ...)`.
- `sr.broadcast(("n", "n + 1", "n + 2"), (2, 2, 2))` (purely disjunctive contradiction) $\to$ `unsat` $\to$ `Refused("broadcast", ...)`.
- `sr.matmul(("n", 2, "n"), (3, 4, 5))` (no `Facts`) $\to$ `Unknown(..., likely=Refused("matmul-core"))` (core can hold at `n = 4`, where batch fails instead; Issue #150 preserves the refusal-kind distinction).
- `sr.matmul(("n", "n", 2, 4), (2, 3, 4, 5), facts=Facts().at_least("n", 2))` $\to$ `Refused("matmul-batch", ...)` (core is `Known`).
- `sr.matmul(("n-5", 2, "n"), (3, 4, 5))` $\to$ `Refused("matmul-core", ...)` (core alone is `unsat` under `n - 5 >= 0`).
- `sr.tensordot(("a+b", "a-b"), (10, 3), axes=2)` $\to$ `unsat` $\to$ `Refused("tensordot-size", ...)`.

What a rule asks must not depend on the facts, so that a proof without facts stands with them ([#295](https://github.com/sofeikov/shaperules/issues/295)):

- The constraints are those of every axis whose sizes differ as written, also of an axis that the facts settle. The facts then only add to the question, and where Z3 answers `unknown`, the fallback to `stated=()` is the question asked without facts. For example, with `m == 3`, `sr.tensordot(("n-5", "m", "n+m"), (3, 7), 2)` still asks about the pair `m` and 3. Without that pair, `n+m` against 7 fits at `m = 0`.
- `matmul` and `vecdot` ask about the sizes summed over by themselves also where the facts refuse the leading axes (`elementwise.fit_at_once`). For example, `sr.vecdot((0, 0, 0), (0, "n-1", "k+n"))` is `Refused("vecdot-core")` with and without `n % 3 == 0`.

Fast-path gate, in two steps:

- A rule calls `joint_unsat` only while its answer is in doubt. An answer that is already `Known` or `Refused` asks nothing. Refused leading axes do not settle `matmul` or `vecdot` while the sizes summed over are in doubt, so the rule still asks about those sizes.
- `joint_unsat` then skips Z3 unless it finds something that ties the sizes together. It asks when two constraints share a name, when the only constraint shares a name with a size that has a negative term (`n-5`), or when the facts say more than integer bounds and values (a divisor, an excluded value, a relation between names). The constraints of axes that the facts settle count here too.

So this check costs no Z3 call for concrete shapes, for `("n",)` against `("m",)`, or for `("n", "k")` against `("m", "l")`. The predicates of `dims` that decide each axis have their own gate.

### 6.2 Multi-library exception-class soundness

Verified exception classes in `src/shaperules/_libraries/raises.py` across all six supported libraries:

| Rule | Refusal kind | NumPy / MLX / array-api-strict | torch | JAX (`jax32` / `jax64`) |
|---|---|---|---|---|
| `broadcast`, `where`, `broadcast_arrays` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` |
| `clip` | `broadcast` | `ValueError` | `RuntimeError` | `Exception` |
| `broadcast_to` | `broadcast-to` / `broadcast-to-rank` | `ValueError` | `RuntimeError` | `ValueError` |
| `matmul` | `matmul-core` | `ValueError` | `RuntimeError` | `Exception` |
| `matmul` | `matmul-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `vecdot` | `vecdot-core` / `vecdot-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `tensordot` | `tensordot-size` | `ValueError` | `RuntimeError` | `Exception` |
| `concatenate`, `stack` family | `join-mismatch` / `stack-mismatch` | `ValueError` | `RuntimeError` | `TypeError` (`join-mismatch`), `ValueError` (`stack-mismatch`) |

In JAX, `matmul-core` maps to `"Exception"` (covering both `TypeError` and `ValueError`), while `matmul-batch` maps to `"ValueError"`. Following Issue #150, `matmul` and `vecdot` return `Refused("matmul-core")` / `Refused("vecdot-core")` only when the core axis itself never holds (under `sizes >= 0` and `facts`), return `Refused("matmul-batch")` / `Refused("vecdot-batch")` when the core axis is `Known` and the batch axes conflict, and keep `Unknown(..., likely=Refused(core))` when core can hold on some assignment and only core plus batch is unsatisfiable. In `broadcast`, `broadcast_to`, `concatenate`, `stack`, and `tensordot`, every axis conflict shares the same refusal kind and exception class across all libraries.

### 6.3 Likely-reading sharpening for broadcast rules

On `broadcast(("n", "n"), (2, 3))` without facts, `n = 1` succeeds so `joint_unsat(..., assume_large=False)` is `False` (outcome stays `Unknown`). Running `joint_unsat(..., assume_large=True)` returns `True` (`unsat` when `n >= 2`), sharpening `Unknown.likely` to `Refused("broadcast", ...)`. This matches `tensordot(("n", "n"), (2, 3), 2)` under `contracted_one_broadcasts=True` (`tests/test_library.py:1314-1324`) and agrees with the property test oracle at large sizes.

## 7. Packaging, CI, and documentation updates

Making `z3-solver` a required dependency touches these project files:

- **`pyproject.toml` and `uv.lock`:** Set `dependencies = ["z3-solver>=5.5.0"]` (on 5.1 to 5.4.0 and some 4.x releases a query of high degree does not return, see section 2.1), update project `description` (remove "no dependencies", state "without installing NumPy, PyTorch, JAX, or MLX"), and add `[[tool.mypy.overrides]]` with `module = ["z3", "z3.*"]` and `ignore_missing_imports = true`.
- **CI workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`):**
  - `src/shaperules/_smt.py` is automatically covered by `src/shaperules` in `profile_reads` and `properties` `reads`. No new CI job or matrix entry is added.
  - The `wheel` job ("no NumPy installed") stays intact and still asserts `'numpy' not in sys.modules`; `uv pip install dist/*.whl` installs `z3-solver` automatically.
  - Update the comment on the `wheel` job (currently says "pure Python with no dependencies") to "no NumPy installed".
- **Documentation and Pyodide playground:**
  - Update `README.md`, `docs/index.md`, `docs/get-started.md`, `docs/internals/design.md`, `docs/internals/checked-against-numpy.md`, and `docs/internals/limitations.md` to reflect `z3-solver` as the sole runtime dependency (no NumPy/PyTorch/JAX/MLX required) and remove now-solved limitations (`n//2 + (n+1)//2 == n`, `n*n != 2*n + 1`).
  - Remove the Pyodide browser playground (`docs/playground.md`, `docs/javascripts/shaperules-live.js`, and the live Pyodide widget/Run buttons in `docs/index.md` and `mkdocs.yml`) since `z3-solver` ships native `libz3` wheels.

## 8. Open design decisions

Four decisions are open for review before implementation starts in this pull request:

1. **Deterministic resource limit (`rlimit`):** Use `rlimit = 100_000` instead of wall-clock `timeout` so CI and Hypothesis runs never flake on loaded runners. `rlimit` alone is not enough for that: see section 2.1.
2. **Pyodide playground removal timing:** Remove `docs/playground.md` and `docs/javascripts/shaperules-live.js` in this pull request alongside adding `z3-solver`, or keep the docs/playground cleanup in a dedicated commit at the end of this PR?
3. **Scope boundary for this pull request:** Land `_smt.py`, `pyproject.toml` (`z3-solver`), `Facts`/`dims`/`cases` Z3 fallback, `match_shapes`, and cross-axis `joint_unsat` (covering `#263` plus the `#264` polynomial/quadratic wins that come free from Z3) in this PR. Leave `layout.overlap`/`in_place` (`#266`), `_slices.py` (`#265`), `Facts.not_equal(a, b)` (`#267`), and new public APIs (`witness()`, `Condition.implies()`) for follow-up PRs built on `_smt.py`. Confirm this scope.
4. **Sharpening `Unknown.likely` on broadcast rules:** Confirm setting `Unknown.likely = Refused(...)` when `joint_unsat(..., assume_large=True)` is `True` on `broadcast`, `broadcast_to`, `matmul`, and `vecdot`.

## 9. Verification plan

- **New `tests/test_smt.py`:** Unit tests and Hypothesis property tests verifying `to_z3`, `facts_to_z3`, `condition_to_z3`, `prove`, `is_sat`, `find_model`, and `unique_values` against exhaustive evaluation on small non-negative assignments (including negative dividends in `Floor`, `ANY` non-aliasing, and `rlimit` fallback to `None`).
- **Rule and `Facts` tests:** Add targeted tests for every reproducer in Section 1 across `tests/test_facts.py`, `tests/test_dims.py`, `tests/test_matching.py`, `tests/test_shape_rules.py`, `tests/test_cases.py`, `tests/test_library.py`, and `tests/test_deciding.py`.
- **Performance check:** Measure wall-clock duration of `uv run pytest` locally and compare CI `test` / `JAX` / `torch` / `MLX` / `array-api-strict` job durations against `main` (recording before/after CI timings in the PR body) to confirm Tier 1 keeps Z3 off hot paths.
- **Local checks:** Run `uv run ruff check .`, `uv run mypy`, `uv run pytest -n 0 -q tests/test_markdown.py`, and `uv run pytest`.

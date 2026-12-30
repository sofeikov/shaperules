# Cases and preconditions

This page explains two connected subsystems. Part 1 covers `Unknown.cases`: how a single rule records the exact conditions under which each branch of its answer holds. Part 2 covers `sr.requires`: how those cases compose forward across a chain of calls to derive a Python precondition guard. For usage guides, see [The three answers](../guide/answers.md#the-cases) and [Preconditions of a chain](../guide/requires.md).

```python
>>> import shaperules as sr
>>> from shaperules.chains import Chain, Ref, Step

```

## Part 1: Cases of an `Unknown`

When a rule answers `Unknown`, it often knows the exact split of sizes behind the doubt. `broadcast(("n",), (3,))` produces `(3,)` when `n == 3 or n == 1` and raises `ValueError` otherwise. `Unknown.cases` stores that partition as data.

At each undecided place in the result, `Cases` holds a `Split`: a tuple of `Case(when, then)` entries where `when` is a `Condition` and `then` is the result at that place, a `Refusal`, or an open `Unknown` where the outcome is undecided or version-dependent. Exactly one case of each split holds at every admissible assignment.

```python
>>> answer = sr.index(("n",), slice(None, 5))
>>> for case in answer.cases.expanded():
...     print(case.when, "->", sr.fmt_shape(case.then.value))
n >= 5 -> (5,)
n <= 4 -> (n,)

```

`cases` sits beside `reason`, `likely`, `doubts`, and `partial`, and is excluded from `repr` and `==` so existing displays and comparisons stay unchanged.

### The condition algebra

A `Condition` is built from four immutable nodes in `shaperules.cases`:

- `Compare(left, op, right)`: compares two sizes with `==`, `!=`, `<=`, or `>=`.
- `Divides(divisor, size)`: tests whether an integer divisor divides a size (`size % divisor == 0` or `!= 0`).
- `AllOf(parts)` and `AnyOf(parts)`: conjunction (`and`) and disjunction (`or`). `TRUE` is the empty `AllOf`, and `FALSE` is the empty `AnyOf`.

`Cases` also represents what `Facts` does not keep: disjunctions (`n == 1 or n == 3`), non-divisibility (`n % 2 != 0`), and inequalities over compound formulas (`n + 1 != 2*m`). `Facts` does keep `n != c`, `n != m`, divisibility (`n % c == 0`), and `name == formula`.

The language is closed under negation, which every "otherwise" branch uses: `==` flips to `!=`, `x >= y` flips to `x <= y - 1`, divisibility negates, and `AllOf`/`AnyOf` swap by De Morgan's laws.

Builders (`compare`, `divides`, `all_of`, `any_of`, `negate`) normalize conditions on construction:

- Single-name integer comparisons rewrite to `n op c` (for example, `2*n + 1 >= 3` becomes `n >= 1`, and `n <= 0` becomes `n == 0` because names are non-negative).
- Tautologies and contradictions collapse to `TRUE` and `FALSE`.
- Single-name comparisons joined by `AllOf` merge to the fewest equivalent clauses (`n != 0 and n != 1` becomes `n >= 2`).
- `AnyOf` containing a condition and its negation collapses to `TRUE`.

Conditions print as valid Python so `str(cond)` evaluates to `cond.holds(sizes)`. Parentheses are inserted where Python precedence requires them. `str`, `hash`, `~`, `&`, `|`, `==`, `holds`, `names`, `under`, `substitute`, and `Cases.under` (along with `condition_to_z3` and `_sides` in `_smt.py`) run iteratively with an explicit stack rather than by recursion, so deeply nested chains work safely; `repr` and `copy.deepcopy` remain bounded by Python's recursion limit. Names that are not valid Python identifiers (such as `k#1` from `fresh`, keywords, or `__debug__`) print inside backticks.

Conditions support four operations used by clients and `sr.requires`:

- `under(facts)`: returns `True`, `False`, or `None` when `Facts` do not decide the condition (calling Tier 2 Z3 via `_smt.prove_condition` when Tier 1 is inconclusive).
- `as_facts()`: converts a pure conjunction of bounds, `name != c`, `name != name`, divisibility, and `name == formula` into `Facts`, or returns `None` otherwise.
- `facts_part(facts)`: extracts the subset of conjuncts representable as `Facts`, leaving disjunctions and compound inequalities out rather than returning `None`.
- `pins()` and `substitute(pins)`: extract integer equalities (`name == c`) and substitute them into a condition while allowing intermediate negative formulas before simplification.

### Design choices

- **Complete partitions only:** A rule writes `cases` only when it can cover every assignment. There is no separate `complete` flag on `Cases`; `cases is None` means no complete split is available (for example, `ANY`, runs of axes, irreducible symbolic divisors such as `n // m`, or a result open at every assignment).
- **Factored splits per place:** `Cases.parts` stores one `Split` per undecided axis instead of multiplying out combinations eagerly. Five undecided broadcast axes stay five splits of two or three cases rather than $3^5$ expanded rows. `Cases.valid` joins each place's valid condition with `and` (treating both refusals and open `Unknown` cases as non-valid). `Cases.expanded()` computes the Cartesian product on demand and raises `ValueError` past `cases.MAX_EXPANDED` (4,096 combinations).
- **Relation to `likely`:** `likely` remains the separate field read by static clients. It usually matches one case, except where `reshape` with `-1` leaves `(2, ANY)` as `likely` while the case holds `(2, n//2)`, or on slices where `likely` uses the long-axis formula and is not checked across all sizes.
- **Narrowing by `Facts`:** `Cases.under(facts)` drops cases ruled out by `facts`, simplifies surviving conditions, and collapses a split to one answer if every remaining case yields the same result (including checking equal values at boundary points). `squeeze` derives its `facts=` handling directly through `Cases.under(facts)`; rules such as `broadcast`, `index`, and `reshape` also keep direct `Facts` checks to catch cross-size conflicts that individual conjuncts cannot express alone.

### Which rules write cases

- **Broadcasts (`broadcast`, `where`, `clip`, `broadcast_arrays`, `broadcast_to`):** Per axis through `stretch_split` and `stretch_to_split`, naming the first non-1 size (or the target size) and pinning matched names in the result.
- **Products (`matmul`, `dot`, `inner`, `vecdot`, `tensordot`):** Inner/summed axes through `meet_split` (or `stretch_split` when contracted 1s broadcast) before batch axes.
- **Joins (`concatenate`, `stack`, `hstack`, `vstack`, `column_stack`, `dstack`):** Non-joined columns through `meet_split`; the joined axis is the sum.
- **Reductions needing an element (`reduce(..., needs_elements=True)`, `arg_reduce`, `reduce_shape` where `empty != Empty.FINE`):** Via `nonempty_split` requiring reduced axes (or result/operand axes as the function dictates) to be at least 1. Under NumPy, multi-axis `quantile`/`percentile` omit cases when a kept axis may be empty because NumPy 2.1–2.4 and 2.5 disagree.
- **Sequence/window functions (`diff`, `tile`, `repeat`, `pad`, `partition`, `argpartition`):** Axis lengths vs. `n`, non-negative counts/widths (with an open `Unknown` case on empty axes under `Decision.DEPENDS`), sequence-length checks for `repeat`, empty-axis checks for statistical `pad` modes, torch negative-width cropping, and `kth` bounds on non-empty arrays.
- **Basic `index`:** Integer indices split at `i + 1` (or `-i`). Slices clamp both ends to the axis length, creating stretches where the length is a constant or one linear floor formula $\lceil \text{span} / \text{step} \rceil$; adjacent stretches with the same formula merge.
- **Advanced `index` (`IntArray`, `Mask`, lists):** Mask axis matches (`0 or have` under NumPy/JAX; `have` under torch), array/mask broadcasting via `stretch_split`, and non-empty axis/position checks when elements are selected (left `None` under NumPy when a kept axis may be 0 and NumPy versions disagree).
- **`squeeze`:** Splits each size that may be 1 into `size == 1` and `size != 1`.
- **`reshape`:** Compares element counts when `-1` is absent. With `-1`, covers exact quotients (other sizes multiplying to at least 1), integer products `k` (`count % k == 0`), and symbolic products sharing a primitive factor `base` with the element count (`base >= 1 and q % k == 0`). Irreducible symbolic divisors (like `("n",)` to `("m", -1)`) omit cases.
- **Layouts (`c_contiguous`, `f_contiguous`, `ravel`, `layout.reshape`, `layout.index`, `layout.squeeze`):** Split on sizes that may be 0 or 1, product comparisons, slice first elements, and C-order stride checks. For `layout.reshape` and `layout.ravel`, copying branches use `Refused(kind="reshape-copies")` so `sr.requires(..., no_copy=True)` drops copies alongside raising calls.

### What they cost

Building `Cases` costs more than running the rule itself: a broadcast of `(n, m)` with `(3, 4)` takes roughly 16 µs without cases and 45 µs with them, and case size grows quadratically with the number of distinct-named operands. An `Unknown` therefore stores a lazy builder closure and materializes `cases` only when accessed (pickling materializes them).

When `facts=` is passed (outside `shaperules.layout`, which stays lazy), a rule builds cases immediately so it can collapse a single surviving branch to `Known` or `Refused`; the same broadcast takes roughly 80 µs with `facts=`. Integer fast paths and answers already proven before case generation pay zero cost.

## Part 2: Preconditions of a chain

The rules answer one call at a time. `sr.requires` answers the function-level question: what condition on the input names guarantees that every call in a straight-line chain succeeds?

```python
>>> chain = Chain(
...     inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
...     steps=(
...         Step("matmul", Ref("x"), Ref("w")),
...         Step("broadcast", Ref(0), Ref("bias")),
...         Step("reduce_shape", "max", Ref(1), axis=-1),
...     ),
... )
>>> pre = sr.requires(chain)
>>> print(pre.guard)
(d == e and g >= 1 and h == 1) or (d == e and h >= 2 and (g == h or g == 1))
>>> pre.complete
True

```

Here `h == 1` forms its own branch: `bias`'s `g` stretches over `h`, so `max` over the last axis requires `g >= 1` rather than `h >= 1`.

### Why forward evaluation works

Every intermediate shape produced along a chain is already a formula over the input names. Each call's `cases` therefore produce conditions directly over those inputs:

```python
>>> def show(answer):
...     for case in answer.cases.expanded():
...         then = sr.fmt_shape(case.then.value) if isinstance(case.then, sr.Known) else case.then.refusal.kind
...         print(case.when, "->", then)
>>> show(sr.index(("n", "m"), slice(1, None)))
n >= 1 -> (n-1, m)
n == 0 -> (0, m)
>>> show(sr.broadcast(("n-1", "m"), ("k", 1)))
n != 2 and (k == n-1 or k == 1) -> (n-1, m)
n == 2 -> (k, m)
k != n-1 and k != 1 and n != 2 -> broadcast

```

Three invariants keep the forward pass exact:

- Each path carries its own concrete branch shapes, never `Unknown.likely`.
- When a path condition pins a name (`n == 2`), `requires` substitutes that integer into the path condition and into every shape the path holds (via `forms.substitute`, allowing intermediate negative formulas before simplification).
- A fresh name minted by an unnamed `Mask(shape)` is not an input name, so any path whose condition mentions it becomes open. Naming the length (`Mask(shape, length="k")`) keeps the path closed.

### Data model

Only `requires` is exported at the package top level (`sr.requires`). The data types live in `shaperules.chains`:

- **`Ref(to)`:** References an input by name (`str`) or an earlier step by 0-based index (`int`).
- **`Step(rule, *args, **kwargs)`:** Names a shape rule as a string and passes its arguments, with `Ref` wherever a shape goes (including inside lists/tuples). Plain shapes act as constant operands.
- **`Chain(inputs, steps, layouts=...)`:** Holds named input shapes, optional input `Layout`s, and the sequence of steps.
- **`Path(when, shape)`:** A condition that reached the end and the final step's shape under it.
- **`Open(step, when, reason)`:** A path that stopped early at `step`, with the condition it held and why.
- **`Precondition(guard, necessary, paths, open, complete)`:**
  - `guard` is the `or` of all completed paths. Wherever `guard` holds, the chain succeeds. When `complete` is True, it is exact (if and only if).
  - `necessary` is `guard` joined by `or` with every open path's condition. Wherever `necessary` fails, the chain certainly raises. Callers that reject bad inputs at runtime should check `necessary` so they never reject a valid call; callers needing a proof use `guard`.

`sr.requires(chain, facts=..., expect=..., max_paths=256, *, no_copy=False)` also accepts caller `facts`, a target final shape `expect`, the path cap `max_paths`, and `no_copy` (NumPy only).

### The forward pass

Starting from a single path `(TRUE, inputs)`:

1. For each step and active path, evaluate the step's rule on the path's shapes under `facts` extended by `path.when.facts_part(facts)`.
2. `Known` advances the path with the resulting shape. `Refused` drops the path.
3. `Unknown` with `cases` forks one path per non-refusal entry in `cases.expanded()`, joins conditions with `all_of`, substitutes any integer pins into both the condition and every held shape, and drops paths whose condition simplifies to `FALSE` or triggers `Contradiction`.
4. `Unknown` without `cases` splits a path whose condition holds an "or" into its ways, up to 8, where that gives at least one of them an answer (`_by_way`): after a broadcast of `n` and `2*b`, neither `n == 1 or 2*b == n` nor its facts settle `reshape(n, -1)`, and each of the two alone does. Otherwise it moves the path to `open`. A broadcast itself does not split, or a path would double at each of its axes. Where the walk then runs out of room (step 6), it is made again without such splits.
5. After each step, paths whose **still-live** shapes (shapes read by later steps plus the final result) are equal merge into one path with their conditions joined by `or`. When a joined condition holds more than 32 comparisons, common parts are factored out (`A and (B or C)`) so repeated layers stay compact.
6. The pass stops and marks active paths `open` if live paths exceed `max_paths` (`"too many cases"`), if total comparisons exceed `256 * max(max_paths, 256)` (`"too many comparisons"`), or if a `no_copy=True` layout walk hits its 256-step per-layout cap or shared 3,072-unit budget (`"too many layout cases"`, see [Layouts](layouts.md)).

The condition of a path grows by a few parts at each step, so `_Known.narrowed` puts only the new parts in their places among the sorted parts of the condition. For example, `n != 1 and (a == n or a == 1)` gains `(b == n or b == 1)`, and neither its other parts nor the facts of the path are worked out again. The whole condition is joined and substituted anew only where a new part fixes a name to an integer, or says something new of a name that the condition already fixes or bounds. A sum of $s$ vectors, each with its own size, has up to $s$ paths at each step, so it still asks the rule about $s^2/2$ times.

Carrying the full `Condition` beside `facts_part` keeps disjunctions (`b == 1 or b == 2*c`) exact while bound conjuncts (including `n != m`, divisibility, and equalities) still unlock proofs for downstream calls.

After the pass, `_tidy_guard` applies two sound Boolean rewrites until fixed point to shrink branch artifacts without attempting global minimization:

- `(A and X) or (A and not X and B)` simplifies to `(A and X) or (A and B)`.
- `A or (A and B)` simplifies to `A`.

### Layout tracking (`no_copy=True`)

When `no_copy=True`, each path tracks a layout state beside each shape:

- Inputs default to C order unless `Chain(..., layouts=...)` (or a `Layout` in `inputs`) provides one.
- View steps (`index` with basic keys, `transpose`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `reshape`, `ravel`) run through `shaperules.layout`. Any copying branch (`Refused(kind="reshape-copies")`) is dropped.
- Rules in `_C_ORDER_RULES` (and `dot`/`inner` with axes) always produce C-order outputs; other creating ops produce C order when every operand's strides are known to match C order (`chains._c_laid`, which never relies on a size-0 axis) or at most one axis may exceed size 1 (`chains._one_long`). `diff` with `n=0` preserves its operand's layout.
- Empty arrays have subtle stride behavior in NumPy: `reshape`, `ravel`, and `expand_dims` (`_RESHAPES`) keep old strides when the shape is unchanged, assign C-order strides when proven new, and otherwise mark `_Laid.unsure`; a slice with step other than 1 does the same when it may be empty. A `reshape` or `ravel` of a proven-empty array is always a view, even when its layout is otherwise unknown.
- An `IntArray` carries no layout: `chains._index_ordered` writes a condition `unless` describing when the advanced index result stays C-order regardless of the index arrays' strides. Creating ops propagate `unless` with `and`, and a path splits on it only when a downstream `reshape`/`ravel` actually depends on the order.
- Results that NumPy returns as scalars rather than 0-d arrays (`_SCALAR_RULES`) hold `_Scalar`; `reshape` or `ravel` of a scalar copies and is dropped, while `_SCALAR_KEEPING` ops preserve scalars.

Because layouts model NumPy's buffer semantics alone, `no_copy=True` under any other `Dialect` raises `ValueError`.

### `GuardParts` for annotation inference

`Precondition.parts()` (common to all paths) and `Path.parts(generic=...)` (for one path) split a condition into structured pieces for clients inferring shape annotations:

- `same`: equivalence classes of names that must be equal (`x1 == w0`).
- `solved`: names expressed as an integer or formula of other names (`b -> 2*c`).
- `bounds`: bound constraints as `Facts`.
- `divides`: positive `Divides` checks.
- `other`: remaining disjunctions, `!=`, negated divisibility, and non-solvable comparisons.

Passing `generic=True` drops disjuncts that pin a name to 0 or 1 (matching `Unknown.likely`'s convention), which is a diagnostic reading rather than a proof.

### Dialect support, scope, and verification

`Dialect.requires` evaluates every step through that dialect's own rules, bug guards, and limits (including checking view/case shapes against `max_axes`/`max_size`), so `sr.library("jax").requires` and `sr.library("torch").requires` reflect library-specific guards automatically. Rules not held by the dialect open the path.

Out of scope for `sr.requires`: branches and loops (callers evaluate each branch with its test as `facts`), runtime data values, fresh sizes from unnamed `Mask`s, shapes containing runs of axes, and element-type tracking (though a type refusal inside a step still drops the path).

`tests/test_cases.py` checks every rule that writes cases against NumPy at all small assignments (with and without `facts=`), verifying that exactly one case per split holds, its printed Python expression agrees with `holds`, and NumPy matches the selected shape or exception. `tests/test_requires.py` checks generated chains end-to-end against NumPy for exactness of `guard` when `complete` is True, soundness of `guard` and `necessary` when incomplete, `expect=`, and `no_copy=True` against `np.shares_memory`.

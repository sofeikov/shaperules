# Performance

A run-time client asks a question for every call it records, so the cost of one question matters. A rule over integer sizes takes a fast path: when every size of every operand is a plain `int`, the answer is built directly, with no formulas and no answer per axis. `broadcast`, `matmul` and `index` have one. `ufunc_dtype` keeps its answer for operands written as names, so a repeated question is one lookup.

The fast path answers only what is valid. A call NumPy refuses, a size that is a name, or a size that is not a plain `int` (a NumPy integer, a bool) goes the general way, which gives the same answer for every input the fast path answers. `tests/test_fast_path.py` holds the two to each other. A shape with a [run of axes](runs.md) always goes the general way.

## Timings

Taken with `tools/benchmark.py` on an Apple M1 Pro, Python 3.13, NumPy 2.5, when 0.6.0 added the fast path, and not taken again since: the columns are the version before it and that one. Each time is the best of 5 runs of 20,000 calls.

| Question | 0.5.1 | 0.6.0 | The other way |
|---|---|---|---|
| `sr.broadcast((1000, 500), (500,))` | 5.24 µs | 0.79 µs | `np.broadcast_shapes`: 0.82 µs |
| `sr.broadcast` of two equal shapes | 6.26 µs | 0.54 µs | a tuple comparison: 0.02 µs |
| `sr.ufunc_dtype("add", "float64", "int16")` | 1.78 µs | 0.28 µs | `np.add.resolve_dtypes`: 0.51 µs |
| `sr.index((1000, 500), (slice(1, -1), slice(None)))` | 3.02 µs | 0.89 µs | |
| `sr.reduce_shape("sum", (1000, 500), 1, False)` | 1.40 µs | 1.56 µs | |
| `sr.matmul((1000, 500), (500, 3))` | 4.63 µs | 0.66 µs | |
| `sr.broadcast((n, 500), (n, 1))`, `n` a name | 7.04 µs | 7.84 µs | |

A question about names takes the general path and costs about what it did. So does `reduce_shape`, which has no fast path yet. A rule outside the fast path pays about 0.1 µs for its `facts=` keyword, given or not.

The [cases](cases-and-requires.md) of an `Unknown` are written the first time they are read, since they can cost far more than the rule: a broadcast of `(n, m)` with `(3, 4)` takes about 16 µs, and 45 µs with its cases read. A rule given facts, other than those of `shaperules.layout`, writes them at once, to answer with the case the facts leave, and an `Unknown` from `broadcast`, `index`, `squeeze` or `reshape` then costs several times what it did: that broadcast takes about 80 µs with `facts=`. See [Cases and preconditions](cases-and-requires.md#what-they-cost).

The cases are written even when the facts settle nothing, since the facts can leave one case where the rule, which reads them too, answers `Unknown`. The conditions of the cases are built in time linear in their size, but their size grows with the operands: a broadcast of $k$ operands of one axis each, every size a different name, has pairwise checks and conditions over all pairs of operands, so its cost grows at least as $k^2$. Up to the gate ceiling of 32 operands (`_gate.MAX_OPERANDS`), `broadcast` stays in Python without calling Z3 and finishes in a few milliseconds. Facts that chain the names, such as `a0 <= a1`, `a1 <= a2` and so on, keep it in Python too: see comparisons of two names below.

To take the table again:

```sh
uv run python tools/benchmark.py
```

The timings vary by a few tenths of a microsecond from run to run. The common Tier 1 paths are pure Python; Z3 runs only when Tier 1 cannot decide.

## Repairs

[`repairs`](../guide/repairs.md) is a search, not a question: it tries the call once for each way of editing it, and a client asks for it only when a call fails. Most of the calls it tries put two sizes at one place that need not fit, and `src/shaperules/_rows.py` turns those away before the rule is asked. A `Known` holds at every size that the facts allow, so a call that fails at one choice of sizes has none. Each operand and each edit of one is read once at a few such choices, the *points*: one where the facts leave every name unbounded, no size could be negative and no shape has a run, up to eight otherwise, and at least six with a run. At a point the shapes are integers, and which pairs of edited operands fail is found for all pairs at once, by comparing sets of bits. This holds alike for names that facts bound or equate, for formulas, for runs of axes, which get a length at each point, and for any number of operands.

A point is used only where every size of the call is at least 0. A name that the facts neither bound above nor equate is a large number that keeps to its lower bound and its divisor, except where a size would then be negative, as `5-n` is: the names of such a size take small values that keep it from that. So the search stays right should a rule prove an answer from the fact that no size is negative.

The other names take their sizes in groups, each of the names that the facts tie to each other. Where no sizes are found for a group, as for `n == h*w` with `n == 50176`, only the calls that need its names are left to the rule, and `n` still has its one size. A group that no operand names is not looked at, so facts about other sizes of a model neither slow a search nor change its repairs.

Under facts some sizes differ at no point and yet are not proven to fit, such as two names that are at most 1. Where that is so, the rule is first asked about the sizes that meet at each single axis, once for each set of sizes, since a call is proven only where each of its axes is. And calls whose operands the facts make equal are asked about once, where no repair comes of the others.

The timings are taken on an Intel Core i5-14600KF, Python 3.14, NumPy 2.6, after 0.26.0, with the change that added the points ([#517](https://github.com/sofeikov/shaperules/issues/517)), in CPU time, each the best of 5 runs of 20 calls:

| Search | Calls tried | Rule asked | Time |
|---|---|---|---|
| `sr.repairs(sr.broadcast, [("n",), ("n", "k")])` | 15 | 7 | 0.31 ms |
| `sr.repairs(sr.matmul, [("n", "k"), ("n", "k")])` | 25 | 9 | 0.45 ms |
| `sr.repairs(sr.broadcast, [("b", "n"), ("b", "n", "k")])` | 50 | 7 | 0.42 ms |
| `sr.repairs(sr.matmul, [("a", "b", "n", "k")] * 2)` | 324 | 18 | 1.1 ms |
| `sr.repairs(sr.broadcast, [("a", "n", "k")] * 3)` | 271 | 19 | 0.84 ms |

Integer sizes take the fast path of the rule: `sr.repairs(sr.matmul, [(2, 3), (2, 3)])` takes 0.17 ms.

An operand of $r$ axes has about $r^2$ edits, mostly moves of one axis, and a repair edits two operands, so the candidate space grows as $r^4$ for two operands and $o^2 r^4$ for $o$ (capped at 32 operands at the gate). The search stops after the first 50,000 candidates, fewest edits first (`repairs._MAX_CANDIDATES_EXAMINED`). A candidate that a point breaks counts too, so the limit bounds the calls to prove and the memory: two `broadcast` operands of 16 names and 16 ones each reach it with 725 questions to the rule, in 0.12 s. Only the candidates in which an operand that stays as written already clashes with another are not counted. Of these too, `broadcast` counts the pairs of edits where the clash is between an edited operand and a single other one: nearly all pairs are such where most sizes are 1, and three operands of 32 axes, each 8 names and 24 ones, stop at 1,160 repairs in 0.18 s. The search costs little more than its proofs, on the same machine:

| Search | Rule asked | Time |
|---|---|---|
| Three `broadcast` operands of 4 names, each name at most 4,096 | 6 | 0.7 ms |
| Two `broadcast` operands of 8 names, each at most 8 | 24 | 3.4 ms |
| Two `matmul` operands of 10 names | 30 | 4.5 ms |
| Two `broadcast` operands of a run and 10 names | 0 | 10 ms |
| Two `broadcast` operands of 8 names, each at most 1 | 52 | 0.11 s |
| The same with 16 names | 135 | 0.75 s |

Most of the slowest searches known take a few seconds. Two operands of 32 names, each at most 1, take 4 s, since each pair of names that may meet is one proof under 32 facts. Three operands of 32 axes, each 4 names and 28 ones, find 27,181 repairs in 3.5 s, and two operands of 8 formulas of three names, each at most 1 (`a//2`, `(a+1)//2`, …), find 1,017 repairs in 4 s: each repair is one proof. Facts to which few sizes keep, such as `p == a*a*a + b*b*b + c*c*c` with `p == 1042`, cost Z3's time for each proof, 1.4 s for two operands of 5 axes. The slowest is 32 `stack` operands of 31 axes over 49 names that the facts make equal: it reaches the limit in 27 s and 370 MB.

## Cases.expanded

[`Cases.expanded`](cases-and-requires.md) multiplies the places out, so its cases are as many as the product of the shapes at each place: a broadcast of two shapes of $r$ names each has $2^r$ shapes. To prevent exponential hangs, `Cases.expanded()` raises `ValueError` once multiplying out the places would exceed `cases.MAX_EXPANDED` (4,096 combinations), so up to $r = 12$ (4,096 shapes) expands while $r = 13$ (8,192 shapes) refuses immediately; inspect `.splits` or narrow with `.under(facts)` instead.

## Comparing a chain

[`diverge_chain`](../guide/diverge.md#comparing-a-chain) asks, at each step, whether each pair of cases of the two libraries can hold on each path. The conditions of the paths grow with the chain, so the cost of a step is the number of these cells times the size of their conditions. Four things keep both small:

- **Sizes carried from step to step.** Each set of sizes that Z3 finds where a cell holds is kept for the rest of the call, with others close to it. At the next steps, a cell that holds at one of them is possible, and a claim that fails at one has no proof, so Z3 is not asked. Only a cell that holds at none of them goes to Z3.
- **Cases that exclude each other.** Exactly one case of an answer holds. Where both libraries split at the same conditions, a case of one library meets only the equal case of the other, and the other pairs are not tried. They do not count towards the most cells of a step either, so a call that splits alike in both libraries, such as `index` by three slices, is compared case by case.
- **Parts met before.** The cells of a path share most of their parts. What the facts make of a part, and its shorter form, are worked out once for each call.
- **The least sizes only where they are shown.** A regime that diverges states the least sizes at which it does. For a cell that agrees, the first sizes found are enough.

The sizes and the parts live as long as the call, so an answer does not depend on the calls before it. A chain whose shapes match by name, such as a stack of `matmul` calls, has one path that always holds, and no sizes are drawn for it. `diverge._MOST_WORK` bounds the comparisons that the cells of one call state in all, and not the work on the facts of each path or in Z3, so 48 slices with their own names still take minutes; past it the paths still open are `UNPROVEN` with the reason `"too many comparisons"`, and `complete` is `False`.

`requires` and `index` use such sizes too. From 8 stated facts on (`_points.MANY_FACTS`), few sizes drawn at random keep to all the facts, so `_points.around` asks Z3 for one set of sizes that does, and tries others close to it.

## Scaling limits and caches

- **Witness sampling (`Facts`):** Fast witness generation samples up to 128 free names (`_witness._MAX_NAMES`), and `Facts` holds at most 128 unique stated facts (`facts.MAX_FACTS`) with up to 8 alternate substitution maps. Larger nonlinear or coupled systems skip witness sampling and fall back to Z3.
- **Bounds put in for names (`Facts`):** `n <= m - k` and `m <= k` give `n <= 0`, which shows only once `k` is put in for `m`. A `Facts` tries each `name <= size` fact in place of a name, two in turn, for every bound stated and for every question to `Facts.bounds`. With $k$ facts of $k$ terms each that is about $k^3$ sizes, and none of them is built: what a swap changes in the greatest value is read from the few terms the two sizes hold with opposite signs, and a second swap is tried only where such a term, the name itself or a tighter bound makes it matter. 60 facts of 60 terms, stated one after another, take under 1 s and about 50 MB, and 128 facts of 64 terms, the most a `Facts` and a size hold, take about 2 s. A name in a product still has its sizes built, except where two swaps leave a term with no greatest value. The terms read for one `Facts`, and for one question to it, stop at `facts._SWAP_WORK` ($2^{18}$), which 30 facts of 30 terms of both signs stay under; past it a bound may be weaker, never wrong, and Z3 still looks for a contradiction.
- **Comparisons of two names (`_order`):** Most facts and conditions compare two names that differ by an integer: `n <= 4`, `a == b`, `a <= b - 1`. A fact with a coefficient or a floor, such as `a <= 2*b`, is no such comparison: a broadcast of 32 operands that a chain of those ties together still takes over 10 s. `shaperules._order` decides these exactly, before Z3 is asked: each one says $x - y \le c$, and sizes exist unless the comparisons go round in a circle to less than they start from. It keeps one solution and changes only the sizes that a new comparison reaches. A question that takes over 20,000 units of work (`_order._MAX_WORK`), or that holds a product, a floor or a remainder which the comparisons leave open, goes to Z3.
- **Facts of other names:** A question is asked with the facts that its names reach through other facts. With `a <= b` and `c <= d`, a question about `a` reads only the first. The rest are left out only where they are known not to contradict each other, and a question that stays open is asked again with all of them.
- **Excluded-value propagation (`Facts`):** Propagating `not_equal` exclusions across linear equations caps interior excluded values per variable (while still propagating boundary exclusions and checking consistency with Z3) so redundant or cyclic linear systems terminate in milliseconds.
- **Limited `Dialect` cache (`sr.library`):** Default unlimited library dialects stay cached for the life of the process. Dialects with `max_axes` or `max_size` set use a bounded 64-entry LRU cache so varying limits keep process memory bounded.
- **Sketches of a step (`repair_graph`):** Each step that the first failure depends on is walked forward with holes in its argument, once for each rank it may give ([Sketches](graph-repair.md#33-sketches-steps-with-holes)). This finds more than the demands alone and costs about 2.5 times their time: over 3,934 short chains with one wrong argument the median call takes 14 ms instead of 4 ms, and the slowest 1 s instead of 0.2 s. Broadcasting doubles the paths with each hole that may be 1, so past 6 holes each is taken as 2 or more. On long chains the walks grow with the square of the steps, so a search walks from the steps nearest to the failure, over 4,096 steps in all, and leaves the others to the demands. A `reshape` or `broadcast_to` that asks for every size ends the search backward: 255 steps that reshape to and fro take 0.5 s, against 0.4 s for the demands alone. The most axes cost more: a `reduce` or `moveaxis` over 32 axes takes 1 to 1.5 s.
- **Multi-edit graph repair (`repair_graph`):** With `max_edits=2`, once a smaller repair is already proven, the search skips drafts that break an earlier working step. Even with that pruning, `repair_graph(max_edits=2, allow_guarded=True)` on large graphs (such as a 27-step transformer block) still takes several seconds because walking conditional paths with `sr.requires` is expensive. A draft keeps the steps and shapes that differ from the user's chain, not all of them ([Blame propagation, drafts, and guarded repairs](graph-repair.md#34-blame-propagation-drafts-and-guarded-repairs)), so memory grows much slower than steps times drafts: about 115 MB for the whole process at 45 steps and 160 MB at 75, with guards and `max_edits=2`. It is not bounded: chains near the 256-step limit can take over 300 MB, and minutes.

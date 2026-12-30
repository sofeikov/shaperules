# Cases: design

This page records how the cases of an `Unknown` are built, why, and what comes after the trial. It is for a reader changing a rule that writes cases, or adding them to one that does not. How a client uses them is in the guide, under [The three answers](../guide/answers.md#the-cases).

```python
>>> import shaperules as sr

```

## What the cases are

An `Unknown` says in words what its answer depends on, and gives one likely reading. The rule that wrote it knows more. `broadcast(("n",), (3,))` is `(3,)` when `n` is 3 or 1 and a `ValueError` otherwise. Before the cases, that was written into `reason` and lost.

`Unknown.cases` keeps it as data. At each place in the result that depends on the sizes there is a `Split`, a list of `Case`s. A case is a `Condition` on the names and the answer where it holds: the sizes at that place, a refusal, or an open `Unknown` where the outcome is undecided or version-dependent. Exactly one case of each place holds at every assignment.

```python
>>> answer = sr.index(("n",), slice(None, 5))
>>> for case in answer.cases.expanded():
...     print(case.when, "->", sr.fmt_shape(case.then.value))
n >= 5 -> (5,)
n <= 4 -> (n,)

```

`cases` sits beside `reason`, `likely`, `doubts` and `partial`, and nothing a client read before changes. It is left out of the repr and of `==`, so an answer prints and compares as it did. A rule called without facts gives the answer it gave before, field for field. Given facts, a rule can now answer with the one case the facts leave (see Q5 below).

## The conditions

A condition is made of:

- `Compare(left, op, right)`: two sizes compared with `==`, `!=`, `<=` or `>=`;
- `Divides(divisor, size)`: an integer divides a size, `size % divisor == 0`, or does not;
- `AllOf(parts)` and `AnyOf(parts)`: "and" and "or". `TRUE` is the empty `AllOf` and `FALSE` the empty `AnyOf`.

`Cases` also needs what `Facts` does not keep: disjunctions (`n == 1 or n == 3`), non-divisibility (`n % 2 != 0`), and inequalities over compound formulas (`n + 1 != 2*m`). `Facts` does keep `n != c`, `n != m`, divisibility (`n % c == 0`), and `name == formula`. `squeeze(("n", 3))` is `(3,)` when `n == 1` and `(n, 3)` when `n != 1`. Divisibility is what `reshape` with `-1` needs.

The language is closed under negation, which every "otherwise" case uses: the opposite of `x == y` is `x != y`, of `x >= y` is `x <= y - 1`, of "divides" is "does not divide", and "and" and "or" swap.

The builders, `compare`, `divides`, `all_of`, `any_of` and `negate`, keep a condition simplified. A comparison of one name with an integer is spelled `n op c`: `2*n + 1 >= 3` is `n >= 1`, and `n <= 0` is `n == 0`, since a name is never negative. What holds for every assignment is `TRUE` or `FALSE`. Comparisons of one name joined by "and" are merged into the fewest that say the same: `n != 0 and n != 1` is `n >= 2`. "Or" with a condition and its opposite is `TRUE`.

A condition prints as Python. `str(condition)`, evaluated with a value for each name, gives `condition.holds(sizes)`. A property test holds the two together, and holds each condition against its negation, over random conditions and every small assignment. Parentheses go where Python would read the text otherwise: `(n == 3 or n == 1) and m >= 1`, `(n+1) % 2 == 0`. Conditions joined by `&` and `|` in turn nest as deep as they were joined, so `str`, `hash`, `~`, `&`, `|`, `==`, `holds`, `names`, `under`, `substitute`, and `Cases.under` (along with `condition_to_z3` and `_sides` in `_smt.py`) run in a loop with an explicit stack rather than by recursion, and the hash of each `AllOf` and `AnyOf` is made once from its parts' own: one nested thousands deep works across all of these operations ([#164](https://github.com/sofeikov/shaperules/issues/164), [#319](https://github.com/sofeikov/shaperules/issues/319)). `repr` and `copy.deepcopy` recurse through the dataclass and Python's `copy` module, so they remain bounded by Python's recursion limit. A name Python does not read as one, such as `k#1` from `fresh`, a keyword, or `__debug__`, which Python reads as a constant, is written between backticks, `` `k#1` == 3 ``: Python refuses that text, where `k#1 == 3` would be read as `k`, the rest a comment ([#151](https://github.com/sofeikov/shaperules/issues/151)), and `__debug__ == 1` would be True at every size ([#164](https://github.com/sofeikov/shaperules/issues/164)).

Three things a client does with a condition:

- **print it** as a guard: `str(cases.valid)`;
- **ask the facts**: `condition.under(facts)` is True, False, or None when the facts do not settle it;
- **turn it into facts** for the branch it guards: `condition.as_facts()`, for bounds, `name != c`, `name != name`, divisibility, `name == formula` and those joined by "and", else None.

## The questions and the answers taken

The issue asked five questions and proposed an answer to each. These are the answers taken, and where the trial changed one.

**1. What a condition can say.** Comparisons of two sizes (`==`, `!=`, `<=`, `>=`) and "divides", joined by "and" and "or", as proposed. "Divides" takes an integer divisor only. `reshape` of `n` elements into `(m, -1)` would need `n // m`, which is not a size formula, so it writes no cases.

**2. All the cases, or only when it works.** All of them, each with its answer. The proposal added a flag saying the list covers every assignment. The trial dropped the flag. A rule writes the cases only when it can write every one of them, so the flag would always be True; `cases is None` is the flag. A rule leaves the cases out where a size is `ANY`, where a shape holds a run of axes, and where a divisor is a formula.

**3. Many places in one call.** Each place keeps its own cases, and the places are joined by "and", as proposed. `Cases.parts` is the result in axis order: a size where nothing depends on the names, a `Split` where something does. A broadcast with five axes in doubt has five splits of two or three cases. Multiplied out, it would have up to 3^5 cases.

The answer at an assignment is the shape `parts` spell with each split's holding case put in. When that case is a refusal or an open `Unknown`, the answer is that of the first such place. `Cases.valid` joins each place's valid condition with "and", treating both refusals and open `Unknown` cases as non-valid. `Cases.expanded()` multiplies the places out for a caller that wants one list: a case per choice of shapes, and one per refusal or open `Unknown` under the condition that the places before it are valid. When every assignment of a result is open (`Case(TRUE, Unknown)`), `cases` is left as None.

**4. Where `likely` stands.** It stays as it was, the field a static client reads. Outside slices it is one of the cases: a property test finds, for `broadcast`, `index` with integers, `squeeze` and `reshape`, a case whose answer is the likely one. Two exceptions:

- `reshape` with `-1` reads `(2, ANY)` as likely where the case is `(2, n//2)`. The case is the full answer, and `likely` is left as it was.
- The likely reading of a slice is the length on a long axis (never a negative formula): `a[-1:2]` on an axis of `2*k + 1` is likely `0`, even though the axis has length `1` at `k = 0`. The oracle does not check `likely` for slices. The cases of a slice are checked everywhere.

**5. Facts through the cases.** The question was whether `facts=` could be applied in one place, by dropping the cases the facts rule out, in place of each rule reading the facts itself. The trial tried it two ways.

`squeeze` takes its facts only through the cases. Each "size is 1" is a `Compare`, `under(facts)` settles it or leaves it, and the rule calls no other check. The facts are those set for the call, so a rule that calls `squeeze`, as `layout.squeeze` does, passes its own. It answers as before wherever the old code decided, and it now also decides where the facts pin a size to 1:

```python
>>> one = sr.Facts().at_least("n", 1).at_most("n", 1)
>>> sr.squeeze(("n", 3), facts=one)
Known(value=(3,))

```

The other three rules read their facts as before, and then narrow their cases by them: `Cases.under(facts)` drops each case the facts rule out, and takes out of a condition what the facts settle. A place with one case left is that case. Where that leaves one answer, the rule answers with it.

Dropping cases decides things the rules' own checks do not, and misses a few they find. A probe drew 8000 calls of each rule with facts, as the property tests draw them, and compared each rule's own reading of the facts with the cases narrowed by the facts:

| Rule | `Unknown` with cases | Both decide | Only the cases | Only the rule |
|---|---|---|---|---|
| `broadcast` | 2496 | 260 | 48 | 7 |
| `index` | 2008 | 436 | 190 | 5 |
| `reshape` | 1986 | 393 | 58 | 0 |

Where both decide, they agree. The cases decide more because a condition with a name the facts pin is decided outright: `n % 2 == 0` with `n` at 4, `rest >= 1` with `rest` a product that the facts make 0, and the backward slices with bounds, which the rule has no formula for.

The rule decides more in two ways:

- **Answers that agree at a boundary.** `a[3:]` on an axis of `m + 2` is `m - 1` where `m >= 1` and 0 where `m == 0`. With `m <= 1`, both cases are left and both give 0. `Cases.under` closes this: when every case left is a bound, it checks the answers under the facts and each case's own condition, and takes the one answer they share. What is left are cases whose conditions are not bounds, such as `n*(k//2) >= 1`.
- **Sizes that never meet.** The cases of a broadcast axis compare each size with the first one that is not 1. The rule also compares later sizes with each other, and two that the facts keep apart and that cannot be 1 refuse the axis. Each condition alone stays open under the facts; only together are they false. The facts would have to be checked against the whole "and", not one comparison at a time.

So `facts=` can go through the cases. Done everywhere, it would give up those few proofs unless `Cases.under` learns to check an "and" as a whole. The trial keeps both readings in the three rules and one reading in `squeeze`.

## How each rule writes its cases

- **`broadcast`**, one axis at a time. With an integer `c` other than 1 among the sizes, the axis is `c` when every other size is `c` or 1, and NumPy raises otherwise. Without one, the result is the first size that is not 1, when every size after it is 1 or equal to it. One case per size that can come first, and one refusal. A name the case pins is put into the answer: under `n == 3`, `n` is 3.
- **`broadcast_to`** ([#179](https://github.com/sofeikov/shaperules/issues/179)): one axis at a time over the axes the array reaches, through `stretch_to_split`. Only the array's size stretches: the axis is the target's size where the array's is equal to it or 1, and refused otherwise. A target size that may be negative leaves `cases` as None until facts prove it non-negative.
- **`matmul`, `dot`, `inner`, `vecdot` and `tensordot`** ([#178](https://github.com/sofeikov/shaperules/issues/178)): each pair of summed or inner sizes must be equal, through `meet_split` (or broadcast under a library where a summed 1 stretches, as in torch's `tensordot` and `vecdot`), checked before the leading axes of `matmul` and `vecdot`, which broadcast through `stretch_split`. Where a later refusal already holds (batch axes that never broadcast, or an axis out of range after a summed pair in doubt), it follows the earlier split so each assignment gets the refusal NumPy raises first.
- **`concatenate`, `stack`, `hstack`, `vstack`, `column_stack` and `dstack`** ([#179](https://github.com/sofeikov/shaperules/issues/179)): each column off the joined axis (every column for `stack`) must be equal through `meet_split`, and the joined axis is the sum of the sizes. Where a later refusal already holds (an operand of another rank in `concatenate`, or an axis out of range in `stack`), it follows the earlier splits.
- **Reductions that need an element** (`reduce(..., needs_elements=True)`, `arg_reduce`, and every reduction of `reduce_shape` whose `Reduction.empty` is not `Empty.FINE`, [#180](https://github.com/sofeikov/shaperules/issues/180)): through `nonempty_split`, every reduced axis (or every result axis for `average`, or every operand axis for torch's `quantile` family) is at least 1, else NumPy raises (`reduce-empty`, `quantile-empty`, `average-empty` or `reduce-empty-array`). Under NumPy, `quantile` and `percentile` over several axes leave `cases` as None where a kept axis may be empty, since NumPy 2.1 to 2.4 and 2.5 disagree there.
- **`diff`, `tile`, `repeat` and `pad`** ([#180](https://github.com/sofeikov/shaperules/issues/180)): `diff` shortens its axis to `size - n` where `size >= n` and 0 otherwise (combining with the join cases when `prepend` or `append` is given); `tile` and `repeat` require each count to be non-negative (or its axis empty where the library allows a negative count on an empty axis; under `Decision.DEPENDS` a negative count on an empty axis is an open `Unknown` case, leaving `Cases.valid` as the non-negative guard and keeping `cases` as None only when the axis is already proven empty), and `repeat` by a sequence checks its length against the axis first; `pad` checks non-negative widths before reading-mode empty axes (which need `size >= 1` or widths `(0, 0)`), and torch's negative-width cropping checks that the axis is at least 0 long after each width alone and after both.
- **`index` with an integer** `i`: the size is at least `i + 1` (or `-i`), and there is no axis; or it is not, and NumPy raises `IndexError`.
- **`index` with a slice.** Python clamps each end of a slice to the axis, and which way it clamps changes at a few sizes set by the bounds. Between two of those sizes, each end is a constant or the size plus a constant, so the length is a constant or one formula in the size, $\lceil \text{span} / \text{step} \rceil$. Each stretch of sizes is a case, and neighbours with one formula are joined, as are a formula that is one integer on its stretch and the integer beside it, and a formula that also gives the integer of the stretch beside it (`a[:-1:2]` is `n//2` at size 0 too). Backward slices are the same with the ends swapped.
- **`index` with an `IntArray` or a `Mask`** ([#185](https://github.com/sofeikov/shaperules/issues/185)): each axis of a `Mask` must match the axis it covers (`want == 0 or want == have` under NumPy and JAX; `want == have` under torch); the index arrays and mask lengths broadcast together through `stretch_split` with refusal `index-broadcast`; and each `IntArray` or list of positions requires its axis to hold enough elements (`size >= 1` for an `IntArray`, `size >= needed` for written positions) unless the index arrays pick no element (`picked == 0`) or, under a library whose empty-axis or written-position check is `Decision.ACCEPT` (JAX, and torch for written positions), a kept axis of the result is 0. Under NumPy (`Decision.DEPENDS`), where a kept axis may be 0 and NumPy 2.1–2.2 and 2.3+ disagree, `cases` is left as None until facts rule out an empty kept axis.
- **`squeeze`**: `size == 1` and `size != 1` for each size that may be 1. With no axis given the axis goes or stays; with an axis given it goes or NumPy raises.
- **`partition` and `argpartition`**, added after the trial ([#66](https://github.com/sofeikov/shaperules/issues/66)): the result is the array's shape where the axis is long enough for every index of `kth`, or where the array holds no element, since NumPy skips the check there; otherwise NumPy raises `ValueError`, `kth-out-of-bounds`.
- **`reshape`**: without `-1`, the counts are equal or NumPy raises. With `-1` and an exact quotient, the other sizes multiply to at least 1 or NumPy raises. With `-1` and an integer product `k` of the other sizes, `k` divides the count and the hole is `count // k`, or NumPy raises. With `-1` and names in the other sizes whose primitive part `base` divides the element count ([#185](https://github.com/sofeikov/shaperules/issues/185)), cancelling `base` leaves `q / k` for an integer `k >= 2`, giving `base >= 1 and q % k == 0` with hole `q // k` (`b*s >= 1 and d % 4 == 0` for `(b, s, d)` into `(b, s, 4, -1)`), or `Refused` outright when `k` never divides `q`.

## What they cost

Writing the cases costs more than the rule. A broadcast of `(n, m)` with `(3, 4)` takes about 16 µs, and 45 µs with its cases; four operands of one named size each take about 28 µs, and 0.16 ms with the cases, which grow with the square of the number of operands. Most callers never read them.

So an `Unknown` holds what writes its cases, and writes them the first time `cases` is read; a pickle holds the cases themselves. Without facts, a rule in the trial costs about 1 µs more than before. They are written with no facts set, as the rule would have written them, wherever they are read.

Given facts, a rule writes its cases at once, since it reads them to answer (the rules of `shaperules.layout` do not read them, so they still write them on the first read): the same broadcast takes about 80 µs with `facts=`, where it took 22 µs before the cases. Only a call that ends `Unknown` pays it; the integer fast paths and the answers proven before the cases are reached are unchanged.

## How it is checked

The oracle that checks every rule against NumPy checks the cases too. For every `Unknown` with cases, at every assignment of small sizes, and every one the facts allow when a test draws facts:

- exactly one case of each place holds;
- its printed condition, evaluated as Python, gives the same;
- NumPy does what the cases say: the shape, or the exception.

That is stricter than `likely`, which is checked only where no name is 0, 1 or equal to another, and not for slices. The property tests for `broadcast`, `where`, `clip`, `broadcast_arrays`, `broadcast_to`, `matmul`, `dot`, `inner`, `vecdot`, `tensordot`, `concatenate`, `stack`, `hstack`, `vstack`, `column_stack`, `dstack`, `reduce`, `arg_reduce`, `reduce_shape`, `diff`, `tile`, `repeat`, `pad`, `index`, `squeeze`, `reshape` and `partition` run it, without facts and with them. Separate property tests hold `cases.under(facts)` against NumPy for the rules that write cases. The table of the issue that asked for the cases is a test, with each printed condition evaluated as Python against NumPy.

## Next

- **`ANY`.** A size nothing is known about has no condition. A place with `ANY` could keep the cases of its other sizes and say it is not complete, which is where the flag of Q2 would come back.
- **Runs of axes.** A run's place in the result is fixed, so the cases of the sizes around it can be written. They are not checked against NumPy yet, so they are left out.
- **Irreducible symbolic divisors.** `reshape` of `("n",)` into `("m", -1)` has no common symbolic factor leaving an integer divisor, so `n // m` is not a size formula and writes no cases.

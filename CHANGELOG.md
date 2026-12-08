# Changelog

All notable changes to shaperules are recorded in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.12.0 (2026-12-08)

### Added

- `sr.library(name)`, the rules answering for one library ([#54](https://github.com/sofeikov/shaperules/issues/54)). It returns a `Dialect`, one object whose attributes are every public rule under NumPy's name and signature, each setting the library for the length of its call; mypy sees each with its own signature. A client keeps one per library and calls it as it calls the module. A rule the library does not hold answers `Unknown`, with a reason that names it, rather than raising `AttributeError`, and the eight rules that return a plain value, `normalize_axis`, `normalize_axes`, `reduce_shape_names`, `repairs`, `ufunc_names`, `ufunc_arity`, `reduction_names` and `product_names`, must be held by every library. Only `sr.library("numpy")` is available yet: it holds every rule and gives the module's answer on every call of the golden capture. The module functions stay NumPy's.
- A `Dialect` answers for its library in the names of exceptions and element types too ([#54](https://github.com/sofeikov/shaperules/issues/54)). Each refusal it gives, those in the cases of an `Unknown` included, names the exception the library raises, from the library's map (`reduce_shape` under the reduction's own name, `reduce_shape:sum`). `dtypes` is the library's element types under the names `shaperules.dtypes` gives NumPy's (`DTYPE_INFO`, `WEAK_DEFAULT`, `promote`, `promote_all`, `promote_weak`, ...), which cannot be changed, since the rules read the same tables, and `ufunc_names`, `ufunc_arity`, `ufunc_method_dtype`, `reduction_names` and `product_names` are rules of the `Dialect`, answering from the library's tables. NumPy's answers are unchanged.

### Internal

- The rules of `dtypes` read the library's element types, a new `ElementTypes` record on `Library` (part of [#52](https://github.com/sofeikov/shaperules/issues/52)): its type list with each type's kind and size, the types it makes as another, the type of a Python number alone, the promotion of two, `can_cast`, an array beside a Python number, and its ufunc, reduction and product tables, every one generated from the library. One registry, `_libraries/codes.py`, gives every type one character and is only appended to: NumPy's fourteen keep NumPy's, so `_tables.py` is the same byte for byte, and `bfloat16`, `complex32` and the `float8` types follow. NumPy's promotion of two, `can_cast` and its rule for Python numbers are now read from `_libraries/numpy_types.py`, generated from `np.result_type` and `np.can_cast`, in place of the hand-written lattice of `promote` and `promote_weak`; before it writes, `tools/generate_tables.py` checks the kind-ordered fold against `np.result_type` on all 16,369 sets of two or more types and on 1,080 mixes with Python numbers. No answer changes, and the golden capture is the same. `Library.dtypes` gives a library's types the names numty reads from `shaperules.dtypes` (`DTYPE_INFO`, `DTYPES`, `NAME_OF_KIND_SIZE`, `WEAK_DEFAULT`, `canonical`, `kind_bits_name`, `promote`, `promote_all`, `promote_weak`), which stay NumPy's. Under another library a promotion it refuses is `Refused` as the new kind `no-promotion` (`docs/reference/refusals.md`), a cell where it raises is refused, a type it makes as another reads as that one, a ufunc registered with `register_ufunc` answers only over NumPy's types, and a Python int operand is `Unknown`, likely the table's answer, until its ints are tabulated by value ([#57](https://github.com/sofeikov/shaperules/issues/57)). The cache of `ufunc_dtype` is kept per library. `canonical` and the module's `promote` functions, which numty calls, keep their own direct paths over plain dictionaries. Timings, best of 9 × 100,000 calls, before and after: `canonical` of a name, a scalar type, a dtype and `float` 80/78, 153/151, 1195/1195 and 52/52 ns; `kind_bits_name` 81/82; `promote` 246/64; `promote_all` of three 555/513; `promote_weak` 81/62; `result_type` of three types 1258/1001, of a type and a float 983/845, of a lone int 300/314 and of the type `int` 752/710; `can_cast` 728/342; `ufunc_dtype` of names 254/176, of dtypes 6836/6629, with an int 4095/3261; `ufunc_dtypes` of `divmod` 1657/1451; `reduce_dtype` 904/598; `ufunc_method_dtype` 891/598; `product_dtype` 2419/1993, with an int 2119/1780. A lone Python int is the one slower call, by the 15 ns it takes to read the library.
- Each library's exceptions, by rule and refusal kind ([#53](https://github.com/sofeikov/shaperules/issues/53)). `tools/generate_raises.py` writes `src/shaperules/_libraries/raises.py` from the measurement in `tools/comparison.json`: for torch 2.15 and for JAX 0.12 in each mode, the class the library raised where it and NumPy refused the same call, keyed by the rule and the kind shaperules gives the refusal, and where several classes were raised the narrowest they all derive from, down to `Exception`. `arg_reduce` and `reduce`, measured through `reduce_shape`'s grid, get the common base over the reductions each stands for: `argmax` and `argmin`, and every other reduction the library has. torch's map holds 120 pairs and each of JAX's 146; neither names `AxisError`. `Library` gains `raises`, one of those maps, or None for NumPy, whose names the rules already give. `shaperules._raises.relabel(answer, library, rule)` renames every refusal in an answer by the map, for the library facade to call once the rule has returned, with `rule` the public name, or for `reduce_shape` the key `reduce_shape:` and the reduction's name: a `Refused`, the likely reading of an `Unknown` and of each of its doubts, and the refusals among its cases, which are relabelled when first read and not written for it. A pair the map lacks names `Exception`, and a refusal stays a refusal. Inside, the rules keep NumPy's names, so no answer changes and the golden capture is the same. `tools/check_raises.py` makes every call of the comparison's grid that NumPy refuses on each library again and relabels the rules' refusal: torch raised the class named on all 98,305 calls it refused, and JAX on all 111,953 in each mode. The entries for `arg_reduce` and `reduce` hold on the same calls of the reductions they stand for: 3,168 and 14,639 calls on torch, 3,168 and 18,206 on JAX. Where only the common base holds, the class named is `Exception`: on 28,305 of torch's calls, mostly an axis out of range in the reductions, and 22,035 of JAX's.

## 0.11.0 (2026-12-08)

### Internal

- The products read the library's `Products` record (part of [#51](https://github.com/sofeikov/shaperules/issues/51)), which gains four decisions the measurement of torch found: `vecdot` broadcasting first, `dot` and `outer` taking only vectors, and `tensordot` refusing a negative count. `tensordot` also reads whether a size of 1 summed broadcasts against the other operand's and, with an axis named twice and one out of range, which it meets first, whose NumPy-version branch is the record's `DEPENDS`. No answer changes, and the golden capture is the same. The rules follow every value the record can hold, those NumPy never takes included: a summed 1 broadcasting, so `tensordot(a(2, 1), a(3, 4), ((1,), (0,)))` is `(2, 4)`; the pairs of axes walked in order, each in range and then its sizes, before a repeat is seen; `vecdot` broadcasting the operands whole and summing the axis of the result, with two vectors summed as `vdot` sums them, whatever the axis; `dot` and `outer` refusing an operand that does not have one axis, as the new kinds `dot-vectors` and `outer-vectors`; and a negative count refused. Under those values the rules gave torch 2.15's answer on every call of a grid: `dot`, `outer`, `vecdot` at axes -3 to 2 and `tensordot` with counts -1 to 2, on every pair of shapes of up to three axes of sizes 0 to 2, and `tensordot` with ten lists of axes, repeats and axes out of range among them, on shapes of up to two axes and a few of three. `tensordot` given a bare int for an operand's axes, which torch's signature refuses, is left to the adapter that calls torch.
- `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `clip` and `expand_dims` read the library's new `Functions` record (part of [#51](https://github.com/sofeikov/shaperules/issues/51)), whose ten decisions are those the measurement of torch and JAX found. No answer changes, and the golden capture is the same. The rules follow every value the record can hold, those NumPy never takes included: `clip` with both bounds None refused, as the new kind `clip-bounds`; `expand_dims` refusing a sequence of axes as `axis-not-integer`; `repeat` on an array with no axes refusing every axis, or ignoring it; `repeat` and `tile` refusing a negative count even where the array or axis is empty; `diff` refusing an array with no axes whatever `n` is, at 0 and below too; `searchsorted` taking a batch of sorted arrays with as many axes as the values, whose axes before the last must be the values', refused otherwise as the new kind `searchsorted-batch`; and `pad` refusing every mode but `"constant"`, as the new kind `pad-mode`, cropping an axis by a negative width in that mode, checking a negative width only where it falls on an axis, or taking only pairs of widths. Under the torch and JAX values the rules gave torch 2.15's and JAX 0.12's answer on every call of the comparison's grid for these functions, apart from the modes and widths that have no counterpart in `F.pad`.
- `promote_all` is the fold of `promote` over the types sorted by kind, complex first, then float, the integers and bool, in place of a hand-written formula (part of [#51](https://github.com/sofeikov/shaperules/issues/51)). A test shows it equal to `np.result_type` on all 16,383 sets of the fourteen types, in either order, so no answer changes and the golden capture is the same. `result_type` reads the fold from the library's new `promotion` decision: `KIND_ORDERED`, NumPy's and JAX's, or `LEFT_FOLD`, torch's, which folds in the order given. The promotion of two it folds stays NumPy's until each library has its own ([#52](https://github.com/sofeikov/shaperules/issues/52)), so under `LEFT_FOLD` `int8`, `uint8` and `float16` give `float32`, where torch's own promotion gives `float16`. `promote_all` itself stays NumPy's whatever the library.

## 0.10.0 (2026-12-08)

### Added

- `partition` and `argpartition`, the shapes of `numpy.partition` and `numpy.argpartition` ([#66](https://github.com/sofeikov/shaperules/issues/66)). The result has the array's shape, or one axis of every element with `axis=None`. Each index of `kth` is checked against the length of the axis, a negative one after adding it, and the check is skipped for an array that holds no element, as NumPy skips it: `partition(("k",), 2)` is `Unknown`, with cases, and `Known` given `Facts().at_least("k", 3)`. `kth` is read as NumPy reads it into `intp`: an integer of any kind, a sequence of them, a float or an empty list a `TypeError`. A bool is refused by NumPy 2.3 and later and read as an integer by 2.1 and 2.2, so it is `Unknown` where the two differ, with the refusal as the likely reading. `argpartition` reads an array with no axes as one of one element, where `partition` raises `AxisError`. The kinds of refusal are `kth-out-of-bounds`, `kth-not-integer`, `kth-bool` and `kth-nested`.

### Fixed

- An axis given as a NumPy integer, or as an integer array with no axes, is read as one axis wherever a rule takes an axis, as NumPy reads it with `operator.index` ([#65](https://github.com/sofeikov/shaperules/issues/65)). `reduce`, `reduce_shape`, `squeeze`, `expand_dims`, `moveaxis`, `normalize_axes` and `tensordot` raised `TypeError` for `np.int64(1)`, and `arg_reduce` and `reduce_shape("argmax", ...)` refused it as `axis-not-integer`, a false proof that NumPy raises. `tensordot` with an unsigned NumPy integer count gives NumPy's answer, in which the negated count wraps around. A bool is still refused. The property tests draw each axis as an `int` or as `np.int64`, `np.intp`, `np.int32` or `np.uint8`.

### Internal

- `concatenate` reads the library's `Joins` record (part of [#51](https://github.com/sofeikov/shaperules/issues/51)): whether an operand of shape `(0,)` is joined, as NumPy joins it, or left out, as torch leaves it out. `hstack`, `vstack`, `dstack` and `column_stack` join through it, so `hstack` follows too, while `diff` keeps NumPy's join of its `prepend` and `append`, since torch's `diff` refuses a `(0,)` there. No answer changes, and the golden capture is the same. The rule follows the value NumPy never takes: each `(0,)` is left out before the ranks and the axis are checked, as torch gives `(0, 0)` for `hstack([a(0,), a(0, 0)])`, and none left gives `(0,)`, as torch gives for `concatenate([a(0,)], axis=1)`. An operand whose size or run may make it `(0,)` is read both ways, for up to three such operands; where the readings differ, or there are more, the answer is `Unknown`, most likely the reading that joins them. When the one operand in doubt has a named size, such as `(n,)`, the cases split on that size being 0.
- The axis rules read the library's `Axes` record (part of [#51](https://github.com/sofeikov/shaperules/issues/51)). How an array with no axes takes an axis argument is read in `reduce`, `reduce_shape`, `arg_reduce`, `cumulative`, `squeeze`, `swapaxes` and `moveaxis`, the rules where torch and JAX were measured to differ from NumPy there. `squeeze` reads what it does with an axis named whose size is not 1, and `layout.squeeze` drops the axes it drops, and `stack` reads whether it checks the shapes or the axis first. No answer changes, and the golden capture is the same. The rules follow every value the record can hold, those NumPy never takes included: torch's array with no axes read as having one, in every one of those rules and inside a tuple too, JAX's refusal of every axis there, `squeeze` keeping an axis whose size is not 1, and `stack` refusing an axis out of range before it compares the shapes.
- `index` reads its decisions from the library's `Indexing` record (part of [#51](https://github.com/sofeikov/shaperules/issues/51)): the bound an integer needs, the refusal of a negative step and of several `...`, where an integer beside index arrays goes, whether a mask of size 0 fits any axis, and index arrays on an empty axis, whose NumPy-version branch becomes the record's `DEPENDS`. No answer changes, and the golden capture is the same. The rule follows every value the record can hold, those NumPy never takes included: an integer clamped as JAX does, which `(n, 3)[5]` makes depend on `n` being 0, integers applied before the arrays as torch does, a mask that must match its axis, and several `...` answered `Unknown`. The fast path hands a negative step on to the rules when the library refuses one, its only branch where libraries differ (a library's integer bound is at most NumPy's, so the fast path takes no integer the library refuses), and `tests/test_fast_path.py` holds it to the rules under such a library too.
- `reduce_shape` reads each reduction's decisions from the library's `Reduction` record instead of its own table of eight kinds and its list of NumPy 2.1 to 2.4's quirk (part of [#51](https://github.com/sofeikov/shaperules/issues/51)). No answer changes, and the golden capture is the same. The rule follows every value a record can hold, those NumPy never takes included: `axis=()` reducing every axis, `keepdims=True` on an array with no axes giving `(1,)`, and refusing several axes when a kept one is empty, as the new kind `reduce-empty-kept`. `tests/test_library.py` changes each field of each of NumPy's records in turn and reads the change back from the rule's answers.

## 0.9.0 (2026-12-07)

### Internal

- NumPy as the first library, the foundation (part of [#51](https://github.com/sofeikov/shaperules/issues/51)). `shaperules._libraries` holds the contract a library fills in, frozen records of decisions with no defaults (`Indexing`, `Reduction`, `Axes`, `Joins`, `Products`), and NumPy's profile, whose every decision `tests/test_library.py` checks against the rules' own answers. `_context.LIBRARY` carries the library a rule answers for and defaults to NumPy. No rule reads it yet, so no answer changes, and the golden capture is the same. Tests also hold that the cases of an `Unknown` are written without reading the library and that no library module imports the engine.

### Tests

- A golden capture records the full answer of every public rule, messages, doubts, partial readings and cases included, on about 258,000 fixed calls, and `tests/test_golden.py` fails on any difference. `tools/golden.py` writes it again when a change is meant. Part of the move to other libraries ([#31](https://github.com/sofeikov/shaperules/issues/31)).
- torch and JAX, measured against NumPy (step 1 of #31). `tools/libraries.py` says what each NumPy call is in torch, JAX in both modes and array-api-strict, and `tools/compare_libraries.py` asks each library the table generator's questions over its own element types, `bfloat16` and the `float8` types among them, and makes every call of a fixed grid of shapes on NumPy and on the library. The data is `tools/comparison.json`, the new page *Other libraries: measured* is generated from it, and a CI job measures again on pinned versions. `SHAPERULES_ORACLE` runs the shape property tests with a library beside NumPy, for exploring. No rule changes.

## 0.8.1 (2026-12-07)

### Changed

- `concatenate` and `stack` refuse shapes that each hold the same run with a different number of other axes, as `join-rank` and `stack-mismatch`, the refusals they give over known ranks. The ranks differ at every length of the run, so NumPy raises whatever it holds; `concatenate([("*Ts", "k"), ("*Ts",)], -1)` was `Unknown`. Shapes with different runs, or a run in some and none in others, can still have one rank and stay `Unknown`, and so does `concatenate` with `axis=None`, which flattens first.

### Tests

- Every Markdown file, the documentation, `README.md` and `CHANGELOG.md`, is written one line per paragraph and per bullet. The pages that were wrapped at 80 columns are joined, with the built site the same text as before, and `tests/test_markdown.py` fails on a wrapped line. `tools/markdown_lines.py` joins the lines of a wrapped file.

## 0.8.0 (2026-12-07)

### Added

- Found rules: a shape rule found by calling the function. `functions.find_rule(function, ranks, settings=, dtypes=)` calls a function on arrays of zeros of every mix of small sizes, takes two sizes that are equal wherever it returns as required equal, describes where it raises by which sizes are 0, 1, or 2 and more, and fits each axis of each result with a polynomial of degree 2 at most, with fractions for coefficients and floored divisions of one size by 2 and 3. The rule is then held to the function at 48 mixes of sizes up to 20 that the fit never saw, and `RuleNotFound` is raised where anything fails. It finds `(n*k, m*j)` for `np.kron`, `m//2 + 1` for the last axis of `np.fft.rfft` and `(n*n + n)//2` for `np.triu_indices`, and no rule for `np.convolve` with `mode="same"`, which needs the larger of two sizes. Run on `matmul`, `concatenate`, `pad`, `tile`, `outer` and `repeat`, it finds the formulas of their hand-written rules. This needs NumPy.
- `FoundRule`, the rule as data (strings, integers and the settings), and `functions.register(name, rule)` under a dotted name, beside `register_ufunc`. `function_shape(name, *operands, settings=)` answers from it without NumPy: always `Unknown`, since a fit is evidence and not a proof, with the formula as the likely reading, or a `Refused` of the new kind `found` where the sizes are among those the function raised for.
- Rules found for `numpy.kron`, `numpy.take` (`axis=0`), `numpy.meshgrid`, `numpy.append` (`axis=0`) and `numpy.convolve` ship in a generated file, `_found.py`, written by `tools/find_rules.py`; a test finds each again on the NumPy under test. See the new page *Found rules*.
- `layout.in_place(target, operand, facts=None)`: whether a loop in C order over the target, reading the operand's element and then writing the target's at each step, reads an element an earlier step wrote. Without one it gives NumPy's result for `target[...] = f(operand)`. `u[:-1] = u[1:] + 1` is `Known(True)` and `u[1:] = u[:-1] + 1` is `Known(False)`. The operand is broadcast to the target's shape as an assignment does, and an operand that never broadcasts is `Refused`. `Known(True)` is proven when the loop has at most one step, the two share no element, each step reads its own element, the reader keeps ahead of a target whose addresses rise in C order (or behind one whose addresses fall), or, with equal strides, each axis that decides the order puts the reader first. `Known(False)` names a step that reads what an earlier step wrote. Otherwise `Unknown`, with `False` as the likely reading, the safe one for a client deciding whether to fuse. The guide page *Layouts* has the examples; *Layouts: design* has the proofs and what they miss.

### Changed

- `layout.overlap` finds a shared element in more pairs. The index of an element in a layout is split with the leading terms when no term holds a stride (`m + 2` holds `m + 1` once), keeps what is left of the sign the later strides can make up, and gives axes of length 1 index 0. Every index is still checked against the bounds. On the tests' random pairs no `Known` answer changes, and about one `Unknown` in thirteen becomes `Known(True)`.

### Tests

- Deciding sets, as a trial. For `broadcast`, `index` with integers and slices, and `reduce`, the tests compute from each question a finite set of assignments such that a `Known` or `Refused` answer that agrees with NumPy on all of them agrees with NumPy at every assignment. The set comes from the degrees and divisors of the sizes and of the answer, and from what the NumPy call compares, which is written as one line per call and tested on its own at sizes up to 1000. A run of 20,000 questions per rule found no answer that disagrees. The cases of an `Unknown` are held at an assignment in every piece. The new page *From tested to proven* has the proof and what it leaves out, and `tools/unreached_pieces.py` reports the pieces the sizes 0 to 3 never enter. This changes tests and documentation only.

## 0.7.0 (2026-12-07)

### Added

- Runs of axes, as a trial. `("*B", "n", 3)` is some axes, then `n`, then 3: `B` names a tuple of sizes of any length, zero included, the same wherever it appears. A run is `Run("B")` in a shape, or `"*B"` in one written as text, and `ANY_RUN` (`"*?"`) is a run nothing is known about. `fmt_shape` prints `(*B, n, 3)` and `as_shape` reads it back. A shape holds one run at most. `broadcast`, `matmul`, `reduce`, `reduce_shape`, `arg_reduce`, `index` with `...`, `swapaxes`, `moveaxis`, `expand_dims`, `stack` and `concatenate` prove what holds at every length of the run: an axis is settled when it falls in the sizes written before the run, counted from the front, or after it, counted from the back. `broadcast(("*B", "n"), ("*B", 1))` is `Known (*B, n)` and `broadcast(("*B",), ("*B", "k"))` is `Unknown` with axis -1 in doubt. Every other rule answers `Unknown` for a run. See the new pages *Runs of axes* and *Runs of axes: design*.
- `repairs(rule, operands, expect=None)`: the small edits of a call's operands after which the rule answers `Known`, each with its result. The edits are adding an axis of size 1, swapping two axes, moving an axis, dropping an axis of size 1, and, for `matmul`, exchanging the two operands. Each operand gets at most one, and a repair holds at most two. Every repair is a proof, as a `Known` is, so a call that is in doubt is repaired as well as one that is refused. `expect=` keeps the repairs with that result. `broadcast(("n",), ("n", "k"))` with `expect=("n", "k")` is repaired by `a[..., None]`, and the three silent returns of sofeikov/numty#411 each get their repair from the declared return. `repairs` answers for `broadcast`, `matmul`, `concatenate` and `stack`. An edit is data (`Edit(kind, operand, axes)`), and a client writes it in its own words. See the new page *Repairs*.
- `layout.overlap(a, b, facts=None)`: whether two layouts over one buffer share an element, as `np.shares_memory` says. `Known(False)` when the ranges of offsets are apart (`u[:3]`, `u[3:]`) or the difference of the first offsets is not a multiple of a divisor common to the strides (`u[::2]`, `u[1::2]`, and the columns `a[:, 0]`, `a[:, 1]`). `Known(True)` when the first element of one is at an index of the other in bounds for every assignment. Otherwise `Unknown`, with `True` as the likely reading, the safe one for a client deciding whether to copy. The guide page *Layouts* has the examples; *Layouts: design* has the proofs and what they miss.
- `Facts.rank_at_least(run, c)`: the run has at least `c` axes, which makes `broadcast(("*B",), (1,))` a proof. `Facts.rank_low(run)` reads it, and `Facts.holds(sizes, runs=...)` checks the length of each run given.
- In `shaperules.dims`: `Sizes`, the type of a shape with no run; `ranked(shape)`, which reads one and raises `RunNotModelled` (a `ValueError`) for a run; `run_at`, `run_names`, `any_run`, `same_run`, `rank_low` and `listed`. `substitute_shape(shape, sizes, runs=...)` puts in each run's sizes, and `fmt` prints a run. `Run`, `ANY_RUN` and `Sizes` are exported at the top level.
- The cases of an `Unknown`, as a trial. `Unknown.cases` says as data what the answer depends on: at each place in the result that depends on the sizes, a list of conditions on the names, each with the answer where it holds, the sizes or a refusal. `broadcast(("n",), (3,))` is `(3,)` where `n == 3 or n == 1`, and a `ValueError` where `n != 1 and n != 3`. `cases.valid` is the condition under which NumPy does not raise, and prints as Python, for a client to write as a guard. `cases.at(sizes)`, `cases.expanded()` and `cases.under(facts)` read them; a condition has `holds`, `under(facts)` and `as_facts()`. `broadcast` (and `where`, `clip` and `broadcast_arrays`), `index` with integers and slices, `squeeze` and `reshape` write them; every other rule, and these where a size is `ANY` or a shape holds a run, leave `cases` as None. The new module `shaperules.cases` (`sr.cases`) holds the conditions and their builders; `Case`, `Cases`, `Condition` and `Split` are exported at the top level. See the new section *The cases* of *The three answers*, and the new page *Cases: design*.

### Changed

- **Breaking:** `Shape` is `tuple[Dim | Run, ...]`, so a `Known` shape holds a `Run` when one was passed in. A client that passes runs, and walks a shape taking every entry for a size, checks `isinstance(d, Run)` first. A client that passes none gets the shapes it got before. `Sizes` is the type of a shape with no run, and `IntArray.shape`, `Mask.shape` and `Layout.shape` are `Sizes`; `Layout`, `c_order`, `f_order`, `IntArray` and `Mask` raise `RunNotModelled` for a run.
- `dim` and `dims.parse`, given a `Run` or `"*B"`, say that a run is not a size and is written in a shape.
- Given facts, `broadcast`, `index` and `reshape` answer `Known` or `Refused` where the facts leave one of their cases, as `reshape(("n",), (2, -1))` with `n` at 4, which was `Unknown`. Without facts every rule answers as before.
- `squeeze` reads its facts through its cases, and drops an axis the facts pin to 1, as it keeps one they keep from 1.
- `Unknown` has the new property `cases`, written the first time it is read. It is not in the repr and not compared by `==`. Given facts, a rule in the trial writes its cases at once, so an `Unknown` it answers with facts costs several times what it did: a broadcast of `(n, m)` with `(3, 4)` takes about 110 µs, where it took 22 µs.

### Fixed

- A shape written as text whose last size ends in a parenthesis, as `"0, m*(m//2)"`, lost that parenthesis and was refused. `as_shape` now strips one pair of parentheses around the whole text, and only that.

## 0.6.0 (2026-12-04)

### Added

- Shape rules for the products other than `matmul`: `dot`, `inner`, `outer`, `tensordot` and `vecdot`, in the new module `shaperules.products`. `dot` differs from `matmul` for operands of three or more axes, which it does not broadcast, and for an operand with no axes, which it multiplies.
- `product_dtype(name, a, b)`: the element type of `matmul`, `dot`, `vecdot`, `inner`, `outer` and `tensordot`, from a new table generated from NumPy (`_tables.PRODUCTS`). A Python number is not weak in these: `np.dot` of an int8 array and a Python int is int64. `ufunc_dtype` still answers for element-wise ufuncs only.
- Shape rules for the functions a run-time client met without one: `pad`, `like` (`zeros_like`, `ones_like`, `empty_like`, `full_like`), `clip`, `hstack`, `vstack`, `dstack`, `column_stack`, `broadcast_to`, `broadcast_arrays`, `searchsorted`, `diff`, `tile`, `repeat` and `where` of three operands. The new ones that are not about broadcasting or joining are in the new module `shaperules.functions`.
- Ufuncs outside NumPy, such as `scipy.special.erf`: `dtypes.ufunc_table(ufunc)` asks a live ufunc what it returns for every mix of the element types covered (it needs NumPy, the package does not), and `dtypes.register_ufunc("scipy.special.erf", table)` makes `ufunc_dtype`, `ufunc_dtypes`, `ufunc_arity`, `ufunc_names` and `ufunc_method_dtype` answer for it. Names are dotted; the registry is one for the process. `UfuncTable` holds only strings and integers.
- Indexing by arrays and masks: `index` takes `IntArray(shape)`, an array of positions, and `Mask(shape, length)`, a boolean mask whose number of selected elements is a new name unless it is given. The advanced axes go where NumPy puts them, in place or in front. `~mask` selects the rest, so the two pieces of a split join back. `nonzero`, `flatnonzero` and `argwhere` take a `Mask`. New refusals: `index-mask-shape`, `index-broadcast`, `nonzero-scalar`.
- Facts about names: `Facts().at_least("n", 1).at_most("k", "n")` states integer bounds and `name <= size`, and every shape rule takes it as `facts=`. A `Known` or `Refused` then holds for every assignment the facts allow, so `a[0]`, `np.max` and `a.reshape(batch, -1)` are proven for a name stated to be at least 1. The bounds the facts imply are worked out when they are stated, and facts that contradict each other raise `ValueError`. `dims.at_least`, `at_most`, `can_be`, `equal`, `unequal` and the new `dims.bounds` take `facts=` too. New guide page: *Facts about names*.
- Layouts, in the new module `shaperules.layout`: a `Layout` is a shape, strides and an offset, counted in elements and written as sizes. Rules follow it through basic indexing, `transpose`, `swapaxes`, `moveaxis`, `expand_dims` and `squeeze`. `c_contiguous` and `f_contiguous` say what NumPy's flags say, and `reshape` and `ravel` say whether NumPy keeps the buffer or copies, following NumPy's own procedure. A layout claims where each element lies, and nothing about strides NumPy never uses. New pages: *Layouts* in the guide and *Layouts: design*.
- Python numbers by value: `ufunc_dtype`, `ufunc_dtypes`, `result_type` and `product_dtype` take `300`, `1.5` or `True` where they took the type. A Python int that NumPy raises for is `Refused`: `int-overflow` (`OverflowError`) when it does not fit the type NumPy casts it to, as in `np.uint8(1) + 300`, and `negative-power` (`ValueError`) for an integer to a negative integer power. The answers are read from new tables of what NumPy does at the edges of every type (`_tables.INT_PROBES`, `INT_PROFILES`, `INT_CELLS`).

### Changed

- **Breaking:** one form for every size that is a formula. `PolyForm` is a polynomial with integer coefficients whose variables are names and floored divisions (`Floor`); it replaces `LinForm`, `MonoForm` and `DivForm`. Sums of products, which were `ANY`, now have a form: `n*m + 1`, `(n + 1)*m` (printed `m*n+m`), `(h + 2)*(w + 2)`, `m*(n//2)`. Polynomials equal for every assignment have one spelling, so `(n + k)*m == m*n + k*m`. Two sizes are proven to differ when their difference keeps one sign, `exact_div` divides by a sum where the quotient is a polynomial, and `reshape` follows: `(n + 1, m)` into `(m, n + 1)` is `Known`, and flattening it gives `(m*n+m,)`. A division in a product prints in parentheses, `3*(n//2)`, and a division's dividend is kept with positive coefficients, so `(-n)//2 + n` is `n//2`. A size of more than 64 terms (`forms.MAX_TERMS`) is `ANY`. `forms.from_repr` still reads the spellings of the old forms. In `shaperules.forms`, `add`, `sub`, `neg`, `scale`, `mul`, `floor_div`, `exact_div`, `substitute`, `const`, `atom`, `constant`, `as_constant` and `as_name` replace `lin_add`, `lin_scale`, `mono_normalize`, `as_product`, `from_product` and the old `mul` and `exact_div`. `dims.parse` keeps the last 1024 formulas it read.

- **Breaking:** the type `int` among the operands of `ufunc_dtype`, `ufunc_dtypes` and `product_dtype`, and `int` alone in `result_type`, answer `Unknown` where some Python int would change the answer, with the answer for a small int as `likely`. `ufunc_dtype("add", "uint8", int)` was `Known("uint8")`, which `np.uint8(1) + 300` breaks. A client with the value passes it; one with the type alone reads `likely`. Where no value changes the answer, as for `ufunc_dtype("less", "uint8", int)`, it is still `Known`. `result_type` beside an array type is unchanged: `np.result_type` does not look at values there.

- A list or a bool in an index is read as an advanced index, where it raised `TypeError`. A NumPy array still raises: it is written `IntArray(shape)` or `Mask(shape)`.

- A fast path for integer shapes in `broadcast`, `matmul` and `index`, and a memo of `ufunc_dtype`'s answers for operands written as names. Each question in the table of the new page *Performance* takes under 1 µs, down from 1.8 to 6.3 µs. `tools/benchmark.py` takes the table again. The answers are unchanged: `tests/test_fast_path.py` holds the fast path to the general one.

## 0.5.1 (2026-12-02)

### Changed

- `reshape` refuses a request whose other sizes multiply to a whole multiple of the element count: `p` elements into `(2 * p, -1)`. It answered `Unknown`. NumPy raises for every `p`.

## 0.5.0 (2026-12-02)

### Added

- `dtypes.ufunc_method_dtype(name, dtype)`: the element type of `ufunc.reduce`, `ufunc.accumulate` and `ufunc.reduceat`, from a table generated from NumPy. `np.add.reduce` of int8 is int64, where `np.add` of two int8 arrays is int8; `np.less.reduce` of an int array raises.

## 0.4.0 (2026-12-02)

### Added

- `reduce_shape` knows six more reductions: `quantile`, `percentile`, `nanquantile` and `nanpercentile` (for one quantile, `q` a number), and `nanargmax` and `nanargmin`. `quantile` and `percentile` raise `IndexError` for an empty reduction, the new kind `quantile-empty`.
- `dtypes.ufunc_arity(name)`: how many inputs and outputs a ufunc has.
- `reshape` reads two shapes of one rank that differ at exactly one axis, where the sizes are never equal, as a refusal in its likely reading: `(n + 1, m)` into `(n, m)`. The element counts there are sums of products, which the formula algebra cannot compare.
- CI runs numty's test suite against the checkout.

### Changed

- `median` shares its `Unknown` for several axes with an empty axis kept (a `ValueError` before NumPy 2.5) with the four quantile reductions.

### Removed

- `forms.from_repr` no longer accepts `_LinForm`, `_DivForm` and `_MonoForm`, the names numty had for these classes before they were public. numty writes the public names.

## 0.3.0 (2026-12-02)

### Added

- `Unknown.doubts` and `Unknown.partial`, and the type `Doubt`. A rule that answers `Unknown` because sizes met and it could not say whether they fit lists each such place: the sizes, the axis, the kind of refusal it would be, and the likely reading of that one place. `partial` is the shape of the result with a `Doubt` at each undecided axis. For a caller with a policy of its own for an undecided axis, as numty has. Given by `broadcast`, `broadcast_pair`, `match_pair`, `matmul`, `concatenate` and `stack`. Both fields are left out of the repr.
- `Refusal.sizes`: the two sizes that never fit, for `broadcast`, `mismatch`, `matmul-core`, `matmul-batch`, `join-mismatch` and `stack-mismatch`. `Refusal.axis` is set for the four of these that are about one axis.

### Changed

- Of several axes that do not broadcast, `broadcast` and `matmul` report the one nearest the last axis. They reported the first.

## 0.2.0 (2026-12-01)

### Added

- `reduce_shape(name, shape, axis, keepdims)`: the shape of a reduction by its NumPy name, for 25 reductions. It knows what each one refuses, so the caller passes no flags: `max`, `min`, `ptp` and their `nan` forms need an element; `mean`, `std`, `var`, `median`, `nanmedian` and `average` refuse `axis=0` for an array with no axes; `argmax` and `argmin` take one axis; `average` raises `ZeroDivisionError` for a result with no elements. `reduce_shape_names()` lists the names. Each name is held against its own NumPy function, for a float array and an integer one.
- `Refusal.axis`: the axis at fault, for the refusals about one axis (`axis-out-of-range`, `axis-repeated`, `squeeze-size`). A caller that writes its own message reads it there.
- The refusal kind `average-empty`, raising `ZeroDivisionError`.

## 0.1.1 (2026-12-01)

### Changed

- The package description, the line PyPI shows under the name, says what the library does. No code changed.

## 0.1.0 (2026-12-01)

The first version. The rules were extracted from [numty](https://github.com/sofeikov/numty).

### Added

- Sizes: plain integers, formulas over names, and `ANY` for a size nothing is known about. Formulas are kept in one of three canonical forms, `LinForm`, `DivForm` and `MonoForm`.
- `dim`, `shape`, `as_shape`, `sym`, `fresh`, `parse`, `fmt`, `fmt_shape`, `is_known`, `substitute` and `substitute_shape`, and the arithmetic and comparisons of `shaperules.dims`.
- The three answers `Known`, `Refused` and `Unknown`, with `unwrap` and `best`. A `Refusal` has a stable `kind`, a `message` and the name of the exception NumPy raises. `unwrap` raises `ShapeRefused` or `ShapeUnknown`.
- Shape rules: `broadcast`, `broadcast_pair`, `match_pair`, `matmul`, `reduce` (with `needs_elements=True` for `max`, `min` and `ptp`, and `scalar_axis=False` for `mean`, `std`, `var`, `median` and `average`), `arg_reduce`, `cumulative`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `reshape` (with `-1`), `concatenate`, `stack`, `index` for basic indexing, and `slice_length`.
- The axis helpers `normalize_axis` and `normalize_axes`.
- Element types: `result_type`, with Python `int`, `float` and `complex` as NEP 50 weak scalars, `can_cast`, `ufunc_dtype` and `ufunc_dtypes` for every element-wise NumPy ufunc of one or two inputs, and `reduce_dtype` for sixteen reductions. Fourteen element types are covered, `bool` to `complex128`.
- Tables of ufunc and reduction result types, generated from NumPy by `tools/generate_tables.py`. They describe NumPy 2.1 and later.
- Tests that hold every shape rule against real NumPy calls for every assignment of small sizes to the names, and compare every element-type answer with NumPy.
- Documentation at <https://sofeikov.github.io/shaperules/>, with every example run by the test suite.

### Not in this version

- A Python integer that does not fit the array's type, which raises `OverflowError` in NumPy.
- Shapes of unknown rank.
- Indexing by arrays or masks.
- `einsum`, `numpy.linalg`, `numpy.fft` and the array constructors.
- Sums of products in the formula algebra: `n*m + 1` is `ANY`.

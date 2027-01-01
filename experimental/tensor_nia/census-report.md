# Artifact 1: Empirical Z3 Query Census and 4-Tactic Baseline Report

## Executive Summary

We instrumented [`src/shaperules/_smt.py`](../../src/shaperules/_smt.py) non-invasively via [`smt_census.py`](smt_census.py) and [`smt_classifier.py`](smt_classifier.py) across **28 SMT-exercising NumPy test files** (1,984 passing tests) and **67 targeted nonlinear stress scenarios** covering `Chain` + `requires(..., no_copy=True)`, `layout`, `synthesize_adapter`, `repair_graph`, `diverge`, `matching`, `Facts`, `dims`, and `cases` (0 capture errors, 0 stress exceptions, 0 changes to `src/shaperules/`).

- **Harvest scale:** **18,365 questions put to Z3** (one question can run several solver passes), **14,743 unique logical queries**, **7,097 unique nonlinear queries** (**5,840 organic API** queries excluding synthetic `direct_smt` unit tests), **1,151 standalone `.smt2` benchmarks** generated (511 in `hard/`), and **761 queries** benchmarked across 4 Z3 5.5.0 configurations (3,044 solver runs, 0 soundness conflicts).
- **Finding 1 — Pure `QF_MDO` is half of the captured organic nonlinear queries:** Pure multiplicative-divisibility-order arithmetic accounts for **50.3% of all organic nonlinear queries** (2,936 / 5,840), **83.3% of `chains`**, **95.6% of `adapters`**, **64.1% of `graph`**, **38.9% of organic nonlinear `unknown`s** (167 / 429), and **50.6% of organic nonlinear Z3 wall time** (20.0 s / 39.5 s). The queries come from the library's own test suite and 67 hand-written stress scenarios, not from user programs. In the queries from the tests alone the share is **44.7%** (2,308 / 5,161).
- **Finding 2 — Expanded `PolyForm`s disguise 80% of hard `Cyclic_NIA` queries (skewed by one reshape test):** Out of **192 hard `Cyclic_NIA` queries**, **154 (80.2%)** are tagged `disguised_factored_product` (**140** from `chains`; **152** is the `chains` count across all **170** hard disguised queries: 140 `Cyclic_NIA` + 12 `Mixed_Poly_Single_NL`). **177 / 511 (34.6%)** hard queries are in the `QF_MDO` class. The procedure of [qf-mdo-spec.md](qf-mdo-spec.md) decides this class, and the Artifact 3 solver settles all 177. Stock `z3_default` already settles 169 of the 177 within one second. The factored-product pre-pass, a **sound abstraction with a Z3 fallback**, targets another **170 / 511 (33.3%)**, for **347 / 511 (67.9%)** targeted combined. "Targets" means that some condition of the query factors, not that the pre-pass settles the query. One test (`test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete`) contributes **206 of the 511** hard queries and **150 of the 170** disguised ones; without that test, the remaining **305** hard queries split into **121 (39.7%)** in the `QF_MDO` class and **20 (6.6%)** disguised, or **141 / 305 (46.2%)** targeted combined.
- **Finding 3 — Bit-blasting (`nla2bv`) is slower and cannot replace structural solving:** On the 761 benchmarked queries (1,000 ms hard timeout), `z3_nla2bv_16` returned **194 `sat`**, **0 `unsat`**, **279 `unknown`**, and **288 `timeout`** (8 hard-killed), with median **145.8 ms** (1,005.1 ms on `hard/`) and **346.4 s total**. That is 3.9x the **89.5 s** of `z3_default`, and 19x the **18.3 s** of `shaperules_simple`, which gives up early (Z3's solver for nonlinear real arithmetic is switched off, and its `rlimit` is 100,000) and leaves 399 of the 761 queries open. The 0 `unsat` is by design: finding no solution in a 16-bit range does not prove that there is none. Real `shaperules` `QF_MDO` queries include multiplicative chains whose smallest non-trivial witness is $2^{121{,}393}$ (a 121,394-bit integer).
- **Finding 4 — `_LARGEST = 2**256` blocking `unsat` is not a real bottleneck:** Only **3 unique queries** out of 14,743 ever triggered `hit_largest_unsat_core=True`—**0 organic API queries** (two were explicit `n >= 2**256 + 1` tests in `test_smt.py`, and one was a synthetic `direct_smt` query that later resolved `unsat`). Likewise, **0 of the 68 queries where both `z3_default` and `z3_qfnia` timed out** have finite-domain upper bounds.

## 1. Corpus Overview and Fragment Distribution

Every Z3 call in `src/shaperules/` routes through four sites in `src/shaperules/_smt.py` (`_Question.decide`, `_PassCache.check`, `layout_overlap_smt`, and `layout_in_place_smt`, all calling `_smt._check`). [`smt_classifier.py`](smt_classifier.py) inlines `_Env.split` product-splitting variables (`p:k == prod`), normalizes comparisons to canonical polynomials `diff op 0`, recognizes exact $\pm 1$ integer encodings of strict multiplicative inequalities (`a*b - c*d + 1 <= 0` emitted when `cases.py` negates `>=`), and checks the `QF_LIA`–`QF_MDO` variable-coupling graph.

### All Captured Queries (14,743 Unique / 18,365 Questions)

| Bucket | Unique | % of NL | Total Questions | Unknown (uniq) | LargestCore | FiniteDom | Power > 1 | NL in Floor | NL in Mod | Disguised Factored | Max ms | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QF_LIA` | 7,646 | — | 9,501 | 5 | 2 | 3,147 | 0 | 0 | 0 | 0 | 506.1 | 17,274.1 |
| `QF_MDO` | 3,062 | 43.1% | 4,142 | 168 | 0 | 233 | 513 | 0 | 159 | 0 | 683.0 | 20,241.1 |
| `Stratified_LIA_MDO` | 258 | 3.6% | 303 | 0 | 0 | 14 | 119 | 0 | 28 | 0 | 71.3 | 1,128.7 |
| `Layout_Bilinear` | 289 | 4.1% | 290 | 57 | 0 | 0 | 56 | 0 | 0 | 19 | 73.4 | 3,418.4 |
| `Mixed_Poly_Single_NL` | 2,052 | 28.9% | 2,361 | 68 | 0 | 49 | 732 | 387 | 131 | 379 | 422.1 | 10,036.9 |
| `Cyclic_NIA` | 1,436 | 20.2% | 1,768 | 174 | 1 | 36 | 739 | 319 | 63 | 527 | 533.8 | 19,109.0 |
| **Nonlinear Subtotal** | **7,097** | **100%** | **8,864** | **467** | **1** | **332** | **2,159** | **706** | **381** | **925** | **683.0** | **53,934.1** |

Three additional `unknown` queries came from synthetic unit tests passing `rlimit < 1000` (such as `test_rlimit_returns_inconclusive`) and are excluded from `Unknown (uniq)` and `hard/`.

### Organic API Queries Only (Excluding `direct_smt` Unit Tests: 12,733 Unique / 5,840 Nonlinear)

| Bucket | Unique | % of Organic NL | Total Questions | Unknown (uniq) | % of Organic NL Unknowns | FiniteDom | Power > 1 | Disguised Factored | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QF_LIA` | 6,893 | — | 7,872 | 2 | — | 3,043 | 0 | 0 | 15,253.3 |
| `QF_MDO` | 2,936 | **50.3%** | 3,939 | **167** | **38.9%** | 226 | 485 | 0 | **19,996.4** |
| `Stratified_LIA_MDO` | 235 | 4.0% | 266 | 0 | 0.0% | 14 | 112 | 0 | 1,076.1 |
| `Layout_Bilinear` | 142 | 2.4% | 142 | 40 | 9.3% | 0 | 55 | 5 | 2,251.1 |
| `Mixed_Poly_Single_NL` | 1,472 | 25.2% | 1,600 | 60 | 14.0% | 47 | 560 | **352** | 6,418.9 |
| `Cyclic_NIA` | 1,055 | 18.1% | 1,112 | 162 | 37.8% | 28 | 592 | **426** | 9,771.4 |
| **Organic NL Subtotal** | **5,840** | **100%** | **7,059** | **429** | **100%** | **315** | **1,804** | **783** | **39,513.9** |

```mermaid
flowchart LR
    Total["12,733 Organic Unique Queries"] --> LIA["QF_LIA: 6,893 (54.1%)"]
    Total --> NL["Organic Nonlinear: 5,840 (45.9%)"]
    NL --> MDO["QF_MDO: 2,936 (50.3% of NL, 167 unk)"]
    NL --> Strat["Stratified_LIA_MDO: 235 (4.0%, 0 unk)"]
    NL --> Mix["Mixed_Poly_Single_NL: 1,472 (25.2%, 60 unk)"]
    NL --> Cyc["Cyclic_NIA: 1,055 (18.1%, 162 unk)"]
    NL --> Bil["Layout_Bilinear: 142 (2.4%, 40 unk)"]
    Mix --> MixFac["352 disguised factored products"]
    Cyc --> CycFac["426 disguised factored products (154 of 192 hard Cyclic_NIA)"]
```

## 2. Provenance by Caller Module and Entry Point

| Caller Module | Total Unique | Nonlinear Unique | `QF_MDO` | `QF_MDO` % of NL | `Stratified` | `Layout_Bilinear` | `Mixed_Single` | `Cyclic_NIA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `chains` (`sr.requires`) | 1,501 | 1,348 | **1,123** | **83.3%** | 0 | 0 | 53 | 172 |
| `adapters` (`synthesize_adapter`) | 539 | 436 | **417** | **95.6%** | 0 | 0 | 15 | 4 |
| `graph` (`repair_graph`) | 1,016 | 619 | **397** | **64.1%** | 12 | 0 | 174 | 36 |
| `facts` | 2,888 | 935 | 411 | 44.0% | 8 | 0 | 326 | 190 |
| `dims` | 1,376 | 859 | 183 | 21.3% | 29 | 0 | 594 | 53 |
| `cases` | 3,596 | 690 | 189 | 27.4% | 127 | 0 | 109 | 265 |
| `layout` | 881 | 463 | 162 | 35.0% | 0 | **142** | 148 | 11 |
| `_assemble` (`joint_unsat`) | 573 | 408 | 18 | 4.4% | 24 | 0 | 51 | 315 |
| `matching` (`match_shapes`) | 334 | 183 | 128 | 69.9% | 35 | 0 | 18 | 2 |
| `diverge` (`find_minimal_model`) | 130 | 35 | 23 | 65.7% | 0 | 0 | 5 | 7 |
| `repairs` | 86 | 0 | 0 | — | 0 | 0 | 0 | 0 |
| `direct_smt` (unit tests) | 2,017 | 1,257 | 126 | 10.0% | 23 | 147 | 580 | 381 |

Key entry-point observations:

- **`_points._all_alike`** (called by `Cases.under` in `layout.reshape` and `requires(..., no_copy=True)` with `_LAYOUT_RLIMIT = 2000`) emitted **1,181 nonlinear queries**, of which **909 (77.0%) are pure `QF_MDO`**, and generated **153 of all 177 hard `QF_MDO` queries (86.4%)**.
- **`_smt.prove_poly`** emitted **1,947 nonlinear queries** (`977 QF_MDO`, `852 Mixed_Poly_Single_NL`).
- **`_smt.joint_unsat`** emitted **839 nonlinear queries** (`561 Cyclic_NIA`, `164 QF_MDO`, `79 Mixed_Poly_Single_NL`, `35 Stratified_LIA_MDO`), largely from broadcast disjunctions in `_assemble.py`.
- **`_smt.prove_layouts_disjoint` and `prove_in_place_safe`** accounted for all **289 `Layout_Bilinear`** queries (`152` and `137`), whereas `layout_overlap_smt` (`99 / 149` `QF_LIA`) and `layout_in_place_smt` (`118 / 121` `QF_LIA`) were mostly linear (`217 / 270` `QF_LIA` and `53 / 270` nonlinear, because only their strides are fixed integers while shapes, offsets, and `Facts` can still be polynomials).
- **`_smt._rewritten` bucket transitions:** Variable substitution and `d | n -> n = d * k` rewriting collapsed **67 `QF_MDO`**, **47 `Mixed_Poly_Single_NL`**, **5 `Stratified_LIA_MDO`**, and **3 `Cyclic_NIA`** queries directly down to `QF_LIA`, and turned **7 `Cyclic_NIA`** queries into `Mixed_Poly_Single_NL`.

## 3. Structural Features and Edge Cases Breaking Multilinearity

Counts across all 7,097 unique nonlinear queries:

| Subtag | Unique NL Queries | Share of NL | Meaning |
|---|---:|---:|---|
| `quadratic_only` | 4,655 | 65.6% | Maximum total degree is 2. |
| `has_floor` | 2,533 | 35.7% | Contains constant-divisor `Floor(inner, d)` atoms. |
| `has_power_gt1` | 2,159 | 30.4% | Repeated variable factors (`n*n`, `n^3`, `n^4`) break strict multilinearity; 513 stay inside `QF_MDO`. |
| `has_mod` | 1,347 | 19.0% | Constant-divisor `expr % d` divisibility checks. |
| `has_disjunction` | 1,226 | 17.3% | Broadcast splits, `Cases` `AnyOf`, or `_lex_lt` in `prove_in_place_safe`. |
| `strict_offset_pm1` | 1,203 | 16.9% | Strict inequalities encoded as `M1 - M2 + 1 <= 0` or `M1 - M2 - 1 >= 0`. |
| `disguised_factored_product` | 925 | 13.0% | Expanded `PolyForm` sums that factor into monomials and linear/bilinear terms. |
| `nonlinear_in_floor` | 706 | 9.9% | Nonlinear expression inside `Floor`, e.g. `(h*w)//16` or `n*(n-1)//2`. |
| `nonlinear_in_mod` | 381 | 5.4% | Nonlinear expression inside `%`, e.g. `(n*n + n) % 2` or `(a*b) % 4`. |
| `univariate_nl` | 334 | 4.7% | Nonlinear terms mention only one variable. |
| `finite_domain_nl` | 332 | 4.7% | All variables have propagated finite upper bounds from top-level conjuncts. |
| `has_product_split` | 26 | 0.4% | `_Env.split` introduced `p:k` variables for high-rank products (up to degree 16). |
| `nonconst_divmod` | 0 | 0.0% | Confirmed: `shaperules` never emits symbolic divisors in `div` or `mod`. |

## 4. Head-to-Head Z3 Tactic Baseline (Z3 5.5.0, 1,000 ms Hard Timeout)

We benchmarked **761 queries** (all **511 `hard/`** queries plus up to **50 non-hard** queries per nonlinear bucket) across 4 Z3 configurations using kill-safe persistent workers (issuing `ctx.interrupt()` at 1,100 ms and `SIGKILL` at 1,600 ms if `nlsat` or big-int arithmetic ignores Z3's timeout):

- **`shaperules_simple`**: `z3.SimpleSolver` with `_smt._BASE` (`smt.arith.nl.nra = false`, `rlimit = 100_000`).
- **`z3_default`**: stock `z3.Solver()`.
- **`z3_qfnia`**: `z3.Tactic("qfnia").solver()`.
- **`z3_nla2bv_16`**: `Then("simplify", With("nla2bv", nla2bv_bv_size=16), "smt")`.

### Overall (761 Queries) and Hard Subset (511 Queries)

| Scope | Tactic | `sat` | `unsat` | `unknown` | `timeout` (killed) | Median ms | p95 ms | Total ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **All 761** | `shaperules_simple` | 277 | 85 | 398 | 1 (0) | **4.60** | **86.47** | **18,259.9** |
| **All 761** | `z3_default` | **446** | **247** | 0 | 68 (1) | 9.27 | 1,011.48 | 89,513.1 |
| **All 761** | `z3_qfnia` | 443 | 247 | 0 | 71 (1) | 8.45 | 1,010.83 | 91,396.8 |
| **All 761** | `z3_nla2bv_16` | 194 | 0 | 279 | 288 (8) | 145.78 | 1,018.25 | 346,447.3 |
| **Hard 511** | `shaperules_simple` | 127 | 27 | 356 | 1 (0) | **10.15** | **105.81** | **17,180.8** |
| **Hard 511** | `z3_default` | **277** | **170** | 0 | 64 (1) | 13.82 | 1,013.97 | 83,116.1 |
| **Hard 511** | `z3_qfnia` | 274 | 170 | 0 | 67 (1) | 12.30 | 1,013.75 | 85,241.8 |
| **Hard 511** | `z3_nla2bv_16` | 115 | 0 | 125 | 271 (8) | 1,005.13 | 1,020.73 | 319,879.8 |

### Hard Subset by Bucket (511 Queries)

| Bucket (Hard $n$) | `shaperules_simple` (sat / unsat / unk+to, med ms) | `z3_default` (sat / unsat / to, med ms) | `z3_qfnia` (sat / unsat / to, med ms) | `z3_nla2bv_16` (sat / unsat / unk / to, med ms) |
|---|---:|---:|---:|---:|
| **`QF_MDO` ($n = 177$)** | 65 / 6 / 106 (7.0 ms) | 100 / 69 / **8** (10.5 ms) | 100 / 69 / **8** (9.7 ms) | 50 / 0 / 20 / 107 (**1,006.7 ms**) |
| **`Cyclic_NIA` ($n = 192$)** | 40 / 11 / 141 (21.6 ms) | 115 / 52 / **25** (21.6 ms) | 115 / 52 / **25** (21.8 ms) | 39 / 0 / 44 / 109 (**1,009.6 ms**) |
| **`Mixed_Poly_Single_NL` ($n = 79$)** | 3 / 7 / 69 (4.7 ms) | 22 / 41 / **16** (10.4 ms) | 21 / 41 / **17** (8.3 ms) | 6 / 0 / 54 / 19 (5.1 ms) |
| **`Layout_Bilinear` ($n = 57$)** | 16 / 1 / 40 (12.8 ms) | 36 / 6 / **15** (20.9 ms) | 34 / 6 / **17** (20.3 ms) | 16 / 0 / 5 / 36 (**1,006.9 ms**) |
| **`QF_LIA` ($n = 5$)** | 3 / 1 / 1 (0.7 ms) | 4 / 1 / **0** (5.2 ms) | 4 / 1 / **0** (1.1 ms) | 4 / 0 / 1 / 0 (2.1 ms) |
| **`Stratified_LIA_MDO` ($n = 1$)** | 0 / 1 / 0 (1.4 ms) | 0 / 1 / **0** (1.4 ms) | 0 / 1 / **0** (0.2 ms) | 0 / 0 / 1 / 0 (0.2 ms) |

Across all 68 queries where **both** `z3_default` and `z3_qfnia` timed out (`Cyclic_NIA`: 26, `Mixed_Poly_Single_NL`: 17, `Layout_Bilinear`: 17, `QF_MDO`: 8 in the `summary.json` snapshot), **0** were finite-domain bounded and **15** were `disguised_factored_product`. All 68 are committed under [`benchmarks/queries/z3_timeouts/`](benchmarks/queries/z3_timeouts/). (After updating [`smt_classifier.py`](smt_classifier.py) to skip trivial non-negative nonlinear inequalities such as `m*m >= 0` and `n*n + 1 >= 0`, re-classifying those 68 committed `.smt2` files moves 11 single-nonlinear-equation `z3_timeouts/` files—including the four `3m = k^2 - 2` files `20`, `29`, `44`, `49` and seven `n^2 >= -1` files `10`, `11`, `13`, `36`, `40`, `42`, `47`—from `Cyclic_NIA` to `Mixed_Poly_Single_NL`, giving `Cyclic_NIA`: 15, `Mixed_Poly_Single_NL`: 28, `Layout_Bilinear`: 17, `QF_MDO`: 8 on the committed showcase; `summary.json` retains the original census snapshot.)

These are timeouts of one run with one seed, and outside `QF_MDO` some of them depend on it. With seeds 1 and 2, stock `z3.Solver()` settles 13 of the 60 queries outside `QF_MDO` within one second (among them [`39_cyclic_nia_cc5e2fabf3.smt2`](benchmarks/queries/z3_timeouts/39_cyclic_nia_cc5e2fabf3.smt2), `sat` in about 0.1 s with seed 2), and it settles [`27_layout_bilinear_283a2d80cd.smt2`](benchmarks/queries/z3_timeouts/27_layout_bilinear_283a2d80cd.smt2) with the default seed too. It settles none of the 8 `QF_MDO` queries with either seed.

## 5. Concrete Case Studies

Every example below is committed directly in [`benchmarks/queries/`](benchmarks/README.md) so you can inspect the exact SMT-LIB2 formulas:

1. **Multiplicative Fibonacci chain (`QF_MDO`, all 4 Z3 tactics fail):** [`01_qf_mdo_b44d688757.smt2`](benchmarks/queries/z3_timeouts/01_qf_mdo_b44d688757.smt2) (`tests/test_facts.py::test_a_chain_of_26_product_equalities_bounds_work`) asserts $x_k = x_{k+1} \cdot x_{k+2}$ for $k = 0 \dots 25$ with $x_3 \ge 1$ and $x_1 \neq 1$. Its smallest non-trivial integer model has $x_0 = 2^{F_{26}} = 2^{121{,}393}$ (a 121,394-bit integer, achieved at $x_{27} = 2, x_{26} = 1$), which is out of reach for a bit-blaster of any practical width, and all four configurations fail on it. In prime-exponent space it is a 26-row linear system that Z3's `QF_LIA` solver settles in about 2 ms.
2. **Prime-parity and divisibility `unsat` (`QF_MDO`, `z3_default` & `z3_qfnia` time out):** [`24_qf_mdo_12ae8366b9.smt2`](benchmarks/queries/z3_timeouts/24_qf_mdo_12ae8366b9.smt2) (`a*b == c*d, 4 | a, 4 | b, 4 ∤ c, 8 ∤ d, c >= 1, d >= 1`) and [`52_qf_mdo_a1f7229d35.smt2`](benchmarks/queries/z3_timeouts/52_qf_mdo_a1f7229d35.smt2) (`x*x == 2*y*y, y >= 1`). Both time out in `z3_default` and `z3_qfnia` (> 1,000 ms), yet are 1-line contradictions in 2-adic exponent space ($v_2(a) + v_2(b) \ge 4$ vs. $v_2(c) + v_2(d) \le 3$, and $2 v_2(x) = 1 + 2 v_2(y)$).
3. **Trivial `QF_MDO` `unsat` missed under `_LAYOUT_RLIMIT = 2000`:** [`03_qf_mdo_737b96d238.smt2`](benchmarks/queries/representative/03_qf_mdo_737b96d238.smt2) (`tests/test_layout.py::test_facts_do_not_make_a_reshape_write_its_cases`) asserts $n^4 = w^4$, $n \ge 2$, $w \ge 2$, and $n < w$ (`n - w <= -1`). Log-space sees $4 u_n = 4 u_w \land u_n < u_w$ immediately (`unsat`), while `_all_alike` burned 64.7 ms and returned `unknown`. Stock `z3_default` also proves it `unsat`, in 14.9 ms.
4. **Expanded products hiding factor structure:** [`39_cyclic_nia_cc5e2fabf3.smt2`](benchmarks/queries/z3_timeouts/39_cyclic_nia_cc5e2fabf3.smt2) (`tests/test_requires.py::test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete`) asserts $2 a b x y + 2 a^2 x y = a b c^2$ with $y > a b c$ and $a, b, c, x \ge 2$ (the three stock configurations time out at 1,000 ms and `shaperules_simple` answers `unknown` after 35.7 ms; factoring reveals $2 a x y (a + b) = a b c^2$, which stays non-stratified because $a$ and $b$ appear in both the sum and the product, so factoring acts as a sound abstraction with a Z3 fallback; the formula is `sat` at $a = b = x = 2, c = 36, y = 162$). Similarly, [`01_mixed_poly_single_nl_c0a016f57a.smt2`](benchmarks/queries/representative/01_mixed_poly_single_nl_c0a016f57a.smt2) (`stress::chain_conv_pool_flatten_linear`) expands $B C (\lfloor(H+1)/2\rfloor - 1)(\lfloor(W+1)/2\rfloor - 1) \ge 1$ under $B, C \ge 2, H, W \ge 4$ into a 4-term signed sum, causing `shaperules` to spend 126.5 ms and return `unknown` on a trivially positive 4-factor product. Stock `z3_default` proves this one `unsat` in 1.6 ms.
5. **High-rank symbolic-stride `Layout_Bilinear` overlap:** [`14_layout_bilinear_042bbf29df.smt2`](benchmarks/queries/z3_timeouts/14_layout_bilinear_042bbf29df.smt2) (`tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms`) encodes a 16-axis strided in-place check (48 variables, degree-16 strides) where both `z3_default` and `z3_qfnia` time out.

## 6. Conclusions for Next Artifacts

1. **Prioritize a structural `QF_MDO` solver (zero-splitting + prime-exponent LIA / Hilbert basis + exact log-LP) over bit-blasting:** The procedure is complete for the `QF_MDO` class on paper. That class holds 50.3% of all organic nonlinear queries (83.3% of `chains`, 95.6% of `adapters`), **177 / 511 (34.6%)** of all hard queries (**121 / 305 = 39.7%** excluding `test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete`), 167 organic `QF_MDO` `unknown`s, and all 8 `QF_MDO` Z3 timeouts, and the procedure can prove `unsat`, which `nla2bv` cannot do here. The Artifact 3 solver ([`qf_mdo_solver.py`](qf_mdo_solver.py)) settles all 177 hard queries with a median of 4.4 ms.
2. **Pair it with a lightweight factored-product pre-pass as a sound abstraction with a Z3 fallback:** Factoring common monomials and 2-factor bilinear forms targets **170 / 511 (33.3%)** hard queries (154 of 192 hard `Cyclic_NIA` queries, 140 from `chains`, plus 16 of 79 hard `Mixed_Poly_Single_NL` queries, 12 from `chains`)—bringing combined targeted share to **347 / 511 (67.9%)** across all hard queries, or **141 / 305 (46.2%)** (**121** in the `QF_MDO` class + **20** disguised) excluding the 206-query skewed reshape test.
3. **Keep `Layout_Bilinear` as a separate algebraic track:** Its 40 organic `unknown`s (14 Z3 timeouts) are linear in bounded index variables with symbolic strides, distinct from `QF_MDO`.
4. **Move forward on Lean 4 Riesz refinement (`Deciding.lean`):** The dominance of `QF_MDO` in `chains`, `adapters`, and `layout.reshape` validates extending `deciding_set_sound` to `reshape` and pure multiplicative product equalities.

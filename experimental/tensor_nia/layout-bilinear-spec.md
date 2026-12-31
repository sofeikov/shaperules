# Artifact 2G: Decidability Analysis, Formal Specification, and Structural Solver for `Layout_Bilinear`

This document defines the exact syntax, empirical benchmark catalog, formal decidability boundary, and sound structural decision procedure for `Layout_Bilinear` queries emitted by [`src/shaperules/_smt.py`](../../src/shaperules/_smt.py) (`prove_layouts_disjoint` and `prove_in_place_safe`). The executable solver lives in [`layout_bilinear_solver.py`](layout_bilinear_solver.py) and is tested against unit, Hypothesis differential-soundness, and full corpus suites in [`tests/test_layout_bilinear.py`](../../tests/test_layout_bilinear.py).

## Executive Summary

- **Corpus scope (21 committed `.smt2` benchmarks):** The Artifact 1 showcase contains **21** distinct `Layout_Bilinear` queries: **4** in [`benchmarks/queries/representative/`](benchmarks/queries/representative/) and **17** in [`benchmarks/queries/z3_timeouts/`](benchmarks/queries/z3_timeouts/) (**14** organic `layout` timeouts matching [census-report.md](census-report.md) Section 6 plus **3** `direct_smt` timeouts from `tests/test_formal_layout.py`, totaling the 17 `Layout_Bilinear` timeouts reported in Section 4).
- **Decidability boundary:** Unrestricted `Layout_Bilinear` is **$\Sigma_1^0$-complete (undecidable)**, even for a single 1-D overlap query of shape `(2,)` with polynomial strides of degree at most 4, zero `Facts`, and zero disjunctions (Theorem 2), and more generally for strides of degree $\ge 3$ or offsets of degree $\ge 4$. This page does not settle a single address equality with strides of degree $\le 2$, offsets of degree $\le 3$, linear `Facts`, and linear box bounds (several equalities at once are already undecidable, Theorem 2, item 3). That case contains every cubic Diophantine equation, so a decision procedure for it would also solve all cubic equations over $\mathbb{N}$, and we know of no such procedure. We have no proof that it is undecidable either. Every concrete dimension assignment collapses the formula to decidable `QF_LIA` (Theorem 1), and four sound algebraic rule families settle the 21 committed queries in milliseconds (intended to run as a fallback after `shaperules`'s existing fast path, not in place of it).
- **Empirical result (21 / 21 resolved, 0 soundness conflicts):** [`solve_layout_bilinear`](layout_bilinear_solver.py) resolves **all 21 / 21 committed `Layout_Bilinear` benchmarks** (**11 `sat`**, **10 `unsat`**, **0 `unknown`**, **0 soundness conflicts**) in **875.2 ms total** (median **22.4 ms** per file across 3 runs on arm64 macOS, Z3 5.5.0), resolving **17 / 17 Z3 5.5.0 timeouts** (**14 / 14** organic + **3 / 3** `direct_smt`) where both `z3_default` and `z3_qfnia` exceeded 1,000 ms each (> 17.3 s total timeout budget). The solver was developed with these 21 files, so this is not a test on unseen queries. The timeouts are from one census run with one seed. With the default seed, one of the 17 does not repeat: stock Z3 5.5.0 answers `sat` on [`27_layout_bilinear_283a2d80cd.smt2`](benchmarks/queries/z3_timeouts/27_layout_bilinear_283a2d80cd.smt2) in about 35 ms when it runs alone (10 of 10 runs). With seed 1 or 2, stock Z3 also settles three more of them within 0.2 s (files 12, 51 and 65).

## 1. Exact Syntax, `shaperules._smt` AST Patterns, and Fiber Collapse

A `Layout_Bilinear` query $\Phi(\vec{n}, \vec{\iota})$ partitions its integer variables (after inlining `_Env.split` product-splitting equalities `p:k == prod`) into two disjoint sets: dimension and parameter variables $\vec{n} = (n_1, \dots, n_p)$ (`VarKind.DIM`, `QUOTIENT`, `ANY`, `OTHER`) and layout index variables $\vec{\iota} = (\iota_1, \dots, \iota_q)$ (`VarKind.LAYOUT_IDX`, named `v: i:k`, `v: j:k`, `i:k`, `j:k`, `wi:k`, or `wj:k`).

A quantifier-free integer formula $\Phi(\vec{n}, \vec{\iota})$ belongs to `Layout_Bilinear` if it conjoins four components:

1. **Dimension constraints $\Delta(\vec{n})$:** Boolean combinations of integer comparisons and constant-divisor `Floor`/`Mod` atoms mentioning only $\vec{n}$ (typically lower bounds $n_a \ge c$, divisibilities, or linear equalities; queries with nonlinear dimension atoms carry `Subtag.LAYOUT_WITH_NL_DIMS`).
2. **Bounded index box $\mathcal{B}(\vec{n}, \vec{\iota})$:** For each index variable $\iota_r$, symbolic bounds $L_r(\vec{n}) \le \iota_r < D_r(\vec{n})$ (with $L_r = 0$ in `shaperules._smt`, and $D_r(\vec{n})$ a linear, constant-divisor `Floor`, or product expression in $\vec{n}$).
3. **Bilinear address constraints:** Top-level equalities (and optional disequalities) strictly linear (degree $\le 1$) in $\vec{\iota}$ with symbolic strides $s_r(\vec{n})$ and offset difference $\delta(\vec{n})$ depending only on $\vec{n}$, and with no index variable inside any `Floor` or `Mod` atom:

$$\delta(\vec{n}) + \sum_{r=1}^{q} s_r(\vec{n})\, \iota_r = 0 \qquad (\text{and optional } \delta'(\vec{n}) + \sum_{r=1}^{q} s'_r(\vec{n})\, \iota_r \neq 0).$$

4. **Optional strict lexicographic order $\vec{i} <_{\text{lex}} \vec{j}$:** Emitted by `_smt._lex_lt` for `prove_in_place_safe` over matched axis pairs $((i_0, j_0), \dots, (i_{d-1}, j_{d-1}))$:

$$\vec{i} <_{\text{lex}} \vec{j} \;\equiv\; \bigvee_{k=0}^{d-1} \left( \bigwedge_{m=0}^{k-1} (i_m = j_m) \;\land\; (i_k < j_k) \right).$$

**Exact emission patterns in `src/shaperules/_smt.py`:**

- **`prove_layouts_disjoint(a, b, stated)`:** Drops length-1 axes and zero-stride axes (adding `dim >= 1` for dropped zero-stride axes), creates space-prefixed index variables `v: i:k` and `v: j:k`, asserts non-negativity via `env.domain()`, adds `ik < dim_A,k` and `jk < dim_B,l`, and asserts `addr_A == addr_B`. High-rank C-order strides trigger `_Env.split` product variables `p:0, p:1, p:2`.
- **`prove_in_place_safe(target, reader, stated, check_double_write)`:** Uses shared shape $S$, creates paired `v: i:k` and `v: j:k` for every non-unit axis, asserts `i <lex j`, and issues up to two checks: **RAW** (`t_i == r_j`) and optional **WAW / double-write** (`t_i == t_j` and `r_i != r_j`).
- **`layout_overlap_smt` and `layout_in_place_smt`:** Emit `i:k`/`j:k` and `wi:k`/`wj:k` for concrete integer strides, making address terms linear in the indices; the resulting query is `QF_LIA` only when shapes, offsets, and `Facts` are linear (in the census, 53 of the 270 unique queries from these two entry points are nonlinear).

**Concrete example:** Checking disjointness of even and odd rows of an $(n, m)$ C-order buffer (`z3_timeouts/61_layout_bilinear_8dff23cfee.smt2`) emits $\Delta = \{m \ge 4, n \ge 4\}$, index box $0 \le i_0 < \lfloor (n+1)/2 \rfloor$, $0 \le j_0 < \lfloor n/2 \rfloor$, $0 \le i_1, j_1 < m$, and bilinear address equality $(i_1 - j_1) + (2 i_0 - 2 j_0 - 1) m = 0$.

### Theorem 1 (Fiber Collapse Property and $\Sigma_1^0$ Membership)

For any fixed integer assignment $\vec{n}_0 \in \mathbb{Z}^p$ to the dimension variables, every stride $s_r(\vec{n}_0)$, offset $\delta(\vec{n}_0)$, and box bound $D_r(\vec{n}_0)$ evaluates to an explicit integer constant (including all `_Env.split` products `p:k` depending on $\vec{n}$). Therefore:

1. The specialized fiber formula $\Phi(\vec{n}_0, \vec{\iota})$ belongs to pure quantifier-free linear integer arithmetic (`QF_LIA`), which is decidable.
2. Satisfiability of arbitrary `Layout_Bilinear` formulas is recursively enumerable ($\Sigma_1^0$): dovetailing over $\vec{n}_0 \in \mathbb{Z}^p$ and deciding each `QF_LIA` fiber halts with an exact integer witness whenever $\Phi$ is satisfiable.

**Concrete example:** In the 48-variable, degree-16 Z3 timeout [`z3_timeouts/14_layout_bilinear_042bbf29df.smt2`](benchmarks/queries/z3_timeouts/14_layout_bilinear_042bbf29df.smt2), instantiating $x_0 = 3$ and $x_1 = \dots = x_{15} = 2$ evaluates `p:0 = 8192`, `p:1 = 4`, `p:2 = 8192`, and collapses the degree-16 address equation to a linear equation solved by `QF_LIA` in 3.4 ms with verified witness $i = (0, \dots, 0), j = (1, 0, \dots, 0)$.

## 2. Complete Empirical Audit of All 21 Committed `Layout_Bilinear` `.smt2` Files

All 21 committed `Layout_Bilinear` files fall into five clean structural families:

- **Family 1 — High-rank C-order slice shifted by $+S_0$ (6 files: 1 representative + 5 Z3 timeouts):** Rank 8 or rank 16 with `0 <= i_0, j_0 < x_0 - 1`, `0 <= i_k, j_k < x_k`, strides $S_k = \prod_{m>k} x_m$, and offset difference $+S_0$. All 6 are **`sat`** (writing `x[1:]` while reading `x[:-1]` aliases at $i_0 = 0, j_0 = 1$, $i_k = j_k = 0$ for $k \ge 1$, requiring $x_0 \ge 3$).
- **Family 2 — Cubic base-$(m+1)$ paired picks (6 files: 2 representative + 4 Z3 timeouts):** Strides are powers of $B = m + 1$ ($1, B, B^2$, or $m B$) with cubic offset differences in $m$. Four are **`sat`** (catalog rows 2, 4, 11, 14; small $m \in \{2, 3, 4\}$) and two are **`unsat`** (catalog rows 12, 13; peeling by $B = m + 1$ twice forces $i_0 = j_0, i_1 = j_1, i_2 = m - 1$, contradicting $\vec{i} <_{\text{lex}} \vec{j}$).
- **Family 3 — 2-D base-$n$ paired picks (2 files: both Z3 timeouts):** Equation $(1 + i_0) + (m - 3 - i_1) n = 0$ with $0 \le i_0, j_0 < n$, $0 \le i_1, j_1 < m - 1$, and $\vec{i} <_{\text{lex}} \vec{j}$. Both are **`unsat`**: $n \mid (1 + i_0)$ with $1 \le 1 + i_0 \le n$ forces $i_0 = n - 1$, quotient forces $i_1 = m - 2$, leaving no valid $j >_{\text{lex}} i$.
- **Family 4 — Mod-3 + base-$(n+2)$ two-picks overlap (3 files: all Z3 timeouts):** Quadratic offset in $n$ with stride $3(n+2)$ and unit-stride $j_1 \in [0, 3)$. All 3 are **`unsat`**: reducing mod 3 uniquely forces $j_1 = 2$, dividing by 3 yields remainder $1 + i_1$ (with $1 \le 1 + i_1 \le n < n + 2$) or $-4$ (with $n + 2 \ge 8 > 4$), both impossible modulo $n + 2$.
- **Family 5 — Symbolic-factor divisibility, interleaved floor-bounded rows, and multi-view overlap (4 files: 1 representative + 3 `direct_smt` Z3 timeouts):** One **`sat`** view overlap (`i = j = 0`), one **`unsat`** symbolic-factor divisibility (`n | 5` under `n >= 6`), and two **`unsat`** interleaved row queries (peeling by $m$ forces $i_1 = j_1$, leaving $2(i_0 - j_0) = 1$).

### Complete 21-File Catalog

| # | File | Caller / Entry | Vars (dim / idx / splits) | Lex | Key Structure (Box & Address Equation) | Ground Truth | Mathematical Reason |
|---:|---|---|---:|---:|---|---|---|
| 1 | [`representative/12_layout_bilinear_8fe6a5a63b.smt2`](benchmarks/queries/representative/12_layout_bilinear_8fe6a5a63b.smt2) | `layout` / `prove_in_place_safe` | 8 / 16 / 0 | 8 | Rank-8 C-order, $i_0, j_0 < x_0 - 1$, $S_0 + \sum (i_k - j_k) S_k = 0$ | **`sat`** | $x_0 = 3, x_{1..7} = 1, i_0 = 0, j_0 = 1$ (RAW hazard) |
| 2 | [`representative/13_layout_bilinear_418830130c.smt2`](benchmarks/queries/representative/13_layout_bilinear_418830130c.smt2) | `layout` / `prove_layouts_disjoint` | 1 / 5 / 0 | 0 | $B = m + 1$, $(2m - 2) B^2 - B + i_1 B + i_2 = (i_0 + j_0) B^2 + j_2$ | **`sat`** | $m = 2, i = (1, 1, 0), j_0 = 1, j_2 = 0$ |
| 3 | [`representative/14_layout_bilinear_f81171941d.smt2`](benchmarks/queries/representative/14_layout_bilinear_f81171941d.smt2) | `layout` / `prove_layouts_disjoint` | 3 / 6 / 0 | 0 | $k \ge 6, n \ge 4$, $i_2, j_2 < k n$, $(i_2 - j_2) + (2i_0 + i_1 - 2j_0 - j_1) k n = 0$ | **`sat`** | $m = 1, k = 6, n = 4, i = j = (0, 0, 0)$ |
| 4 | [`representative/15_layout_bilinear_c28e7cf3e5.smt2`](benchmarks/queries/representative/15_layout_bilinear_c28e7cf3e5.smt2) | `layout` / `prove_in_place_safe` | 2 / 6 / 0 | 3 | $B = m + 1$, $(k - i_0) m B = B^2 + (i_1 + j_1) B + i_2 + j_2 + 1$ | **`sat`** | $k = 2, m = 4, i = (0, 1, 0), j = (0, 1, 4)$ |
| 5 | [`z3_timeouts/12_layout_bilinear_ceeb25a687.smt2`](benchmarks/queries/z3_timeouts/12_layout_bilinear_ceeb25a687.smt2) | `layout` / `prove_in_place_safe` | 2 / 4 / 0 | 2 | $i_0, j_0 < n, i_1, j_1 < m - 1$, $(1 + i_0) + (m - 3 - i_1) n = 0$ | **`unsat`** | Peel by $n$: $i_0 = n - 1 \Rightarrow i_1 = m - 2$, no $j >_{\text{lex}} i$ |
| 6 | [`z3_timeouts/14_layout_bilinear_042bbf29df.smt2`](benchmarks/queries/z3_timeouts/14_layout_bilinear_042bbf29df.smt2) | `layout` / `prove_in_place_safe` | 16 / 32 / 3 | 16 | Rank-16 C-order, $x_k \ge 2$, $i_0, j_0 < x_0 - 1$, shift $+S_0$ | **`sat`** | $x_0 = 3, x_{1..15} = 2, i_0 = 0, j_0 = 1$ (RAW hazard) |
| 7 | [`z3_timeouts/15_layout_bilinear_7aa03f378a.smt2`](benchmarks/queries/z3_timeouts/15_layout_bilinear_7aa03f378a.smt2) | `layout` / `prove_layouts_disjoint` | 16 / 32 / 3 | 0 | Rank-16 C-order, $x_k \ge 2$, $i_0, j_0 < x_0 - 1$, shift $+S_0$ | **`sat`** | $x_0 = 3, x_{1..15} = 2, i_0 = 0, j_0 = 1$ |
| 8 | [`z3_timeouts/18_layout_bilinear_7cc5f0107c.smt2`](benchmarks/queries/z3_timeouts/18_layout_bilinear_7cc5f0107c.smt2) | `layout` / `prove_in_place_safe` | 3 / 4 / 0 | 2 | Same as #5 plus $k, m, n \ge 6$ | **`unsat`** | Peel by $n$: $i_0 = n - 1 \Rightarrow i_1 = m - 2$, contradicts $\vec{i} <_{\text{lex}} \vec{j}$ |
| 9 | [`z3_timeouts/19_layout_bilinear_f6340831a8.smt2`](benchmarks/queries/z3_timeouts/19_layout_bilinear_f6340831a8.smt2) | `layout` / `prove_in_place_safe` | 16 / 32 / 3 | 16 | Rank-16 C-order, no $x_k \ge 2$, $i_0, j_0 < x_0 - 1$, shift $+S_0$ | **`sat`** | $x_0 = 3, x_{1..15} = 1, i_0 = 0, j_0 = 1$ (RAW hazard) |
| 10 | [`z3_timeouts/21_layout_bilinear_490a874563.smt2`](benchmarks/queries/z3_timeouts/21_layout_bilinear_490a874563.smt2) | `layout` / `prove_layouts_disjoint` | 8 / 16 / 0 | 0 | Rank-8 C-order, $x_k \ge 2$, $i_0, j_0 < x_0 - 1$, shift $+S_0$ | **`sat`** | $x_0 = 3, x_{1..7} = 2, i_0 = 0, j_0 = 1$ |
| 11 | [`z3_timeouts/27_layout_bilinear_283a2d80cd.smt2`](benchmarks/queries/z3_timeouts/27_layout_bilinear_283a2d80cd.smt2) | `layout` / `prove_in_place_safe` | 1 / 6 / 0 | 3 | $B = m + 1$, $(i_0 + j_0 - m + 2) B^2 + (i_1 - j_1) B + (i_2 - j_2) = 0$ | **`sat`** | $m = 3, i = (0, 0, 0), j = (1, 0, 0)$ |
| 12 | [`z3_timeouts/30_layout_bilinear_bea78509e3.smt2`](benchmarks/queries/z3_timeouts/30_layout_bilinear_bea78509e3.smt2) | `layout` / `prove_in_place_safe` | 1 / 6 / 0 | 3 | $B = m + 1$, $(m - 1 - i_2) B^2 + (i_1 - j_1) B + (i_0 - j_0) = 0$ | **`unsat`** | Peel by $B$ twice: $i_0 = j_0, i_1 = j_1, i_2 = m - 1$, contradicts $\vec{i} <_{\text{lex}} \vec{j}$ |
| 13 | [`z3_timeouts/48_layout_bilinear_bfc6483c29.smt2`](benchmarks/queries/z3_timeouts/48_layout_bilinear_bfc6483c29.smt2) | `layout` / `prove_in_place_safe` | 2 / 6 / 0 | 3 | Same as #12 plus $k \ge 3, m \ge 1$ | **`unsat`** | Peel by $B = m + 1$ twice: $i_0 = j_0, i_1 = j_1, i_2 = m - 1$, contradicts $\vec{i} <_{\text{lex}} \vec{j}$ |
| 14 | [`z3_timeouts/51_layout_bilinear_732288666b.smt2`](benchmarks/queries/z3_timeouts/51_layout_bilinear_732288666b.smt2) | `layout` / `prove_in_place_safe` | 2 / 6 / 0 | 3 | $m \ge 2$, $B = m + 1$, $(i_2 + j_2 - n) B^2 + (i_1 - j_1) B + (i_0 - j_0) = 0$ | **`sat`** | $m = 2, n = 1, i = (0, 0, 0), j = (0, 0, 1)$ |
| 15 | [`z3_timeouts/54_layout_bilinear_acb814c774.smt2`](benchmarks/queries/z3_timeouts/54_layout_bilinear_acb814c774.smt2) | `layout` / `prove_layouts_disjoint` | 3 / 4 / 0 | 0 | $k, m, n \ge 6$, $i_0, i_1 < n, j_0 < 2, j_1 < 3$, $17 - 3 n^2 + 3(n + 2)(i_0 - j_0) + 3 i_1 - j_1 = 0$ | **`unsat`** | Mod 3 pins $j_1 = 2$; mod $(n + 2)$ gives $1 + i_1 \equiv 0$, impossible on $0 \le i_1 < n$ |
| 16 | [`z3_timeouts/55_layout_bilinear_a33fa4c938.smt2`](benchmarks/queries/z3_timeouts/55_layout_bilinear_a33fa4c938.smt2) | `layout` / `prove_layouts_disjoint` | 3 / 3 / 0 | 0 | $k, m, n \ge 6$, $i_0 < n, j_0 < 2, j_1 < 3$, $8 + 3 n - 3 n^2 + 3(n + 2)(i_0 - j_0) - j_1 = 0$ | **`unsat`** | Mod 3 pins $j_1 = 2$; mod $(n + 2)$ gives $(n + 2) \mid (-4)$ under $n + 2 \ge 8$ |
| 17 | [`z3_timeouts/57_layout_bilinear_f5a32d773c.smt2`](benchmarks/queries/z3_timeouts/57_layout_bilinear_f5a32d773c.smt2) | `layout` / `prove_layouts_disjoint` | 1 / 4 / 0 | 0 | Same as #15 without $k, m, n \ge 6$ | **`unsat`** | Mod 3 pins $j_1 = 2$; mod $(n + 2)$ gives $1 \le 1 + i_1 \le n < n + 2$ for all $n \ge 1$ |
| 18 | [`z3_timeouts/59_layout_bilinear_5a9132214f.smt2`](benchmarks/queries/z3_timeouts/59_layout_bilinear_5a9132214f.smt2) | `direct_smt` / `prove_in_place_safe` | 3 / 2 / 0 | 1 | $k \ge 6, n \ge 6, i_0 < j_0 < k$, $(i_0 m - j_0 + 1) n - 5 = 0$ | **`unsat`** | Common symbolic factor $n \mid 5$ impossible under $n \ge 6$ |
| 19 | [`z3_timeouts/61_layout_bilinear_8dff23cfee.smt2`](benchmarks/queries/z3_timeouts/61_layout_bilinear_8dff23cfee.smt2) | `direct_smt` / `prove_layouts_disjoint` | 2 / 4 / 0 | 0 | $m, n \ge 4$, $i_0 < \lfloor (n+1)/2 \rfloor, j_0 < \lfloor n/2 \rfloor, i_1, j_1 < m$, $(i_1 - j_1) + (2 i_0 - 2 j_0 - 1) m = 0$ | **`unsat`** | Peel by $m$ forces $i_1 = j_1$; quotient $2(i_0 - j_0) = 1$ fails mod 2 |
| 20 | [`z3_timeouts/65_layout_bilinear_903dff5d93.smt2`](benchmarks/queries/z3_timeouts/65_layout_bilinear_903dff5d93.smt2) | `direct_smt` / `prove_layouts_disjoint` | 2 / 4 / 0 | 0 | Same as #19 without $m, n \ge 4$ | **`unsat`** | $0 \le i_1 < m$ implies $m \ge 1$; peel by $m$ forces $i_1 = j_1$ and $2(i_0 - j_0) = 1$ |
| 21 | [`z3_timeouts/66_layout_bilinear_73cddcaf3f.smt2`](benchmarks/queries/z3_timeouts/66_layout_bilinear_73cddcaf3f.smt2) | `layout` / `prove_layouts_disjoint` | 16 / 32 / 3 | 0 | Rank-16 C-order, no $x_k \ge 2$, $i_0, j_0 < x_0 - 1$, shift $+S_0$ | **`sat`** | $x_0 = 3, x_{1..15} = 1, i_0 = 0, j_0 = 1$ |

## 3. Formal Decidability Boundary

### 3.1 Undecidability of Unrestricted `Layout_Bilinear`

#### Theorem 2 (Undecidability of Unrestricted `Layout_Bilinear`)

Satisfiability of `Layout_Bilinear` queries is **undecidable** ($\Sigma_1^0$-complete), even when restricted to a single 1-D overlap query (`prove_layouts_disjoint`) with shape `(2,)`, empty `Facts` ($\Delta(\vec{n}) = \bigwedge_a (n_a \ge 0)$), zero disjunctions, strictly positive symbolic stride of degree at most 4, and non-negative symbolic offset of degree at most 4 (total query degree at most 5). The same undecidability holds for a single 1-D `prove_in_place_safe` query with **zero offsets** and stride degree at most 4.

**Proof:** No algorithm decides whether a polynomial equation $P(\vec{u}) = 0$ with integer coefficients has a solution over $\vec{u} \in \mathbb{Z}_{\ge 0}^r$ (Davis, Putnam and Robinson, 1961; Matiyasevich, 1970). Every such equation reduces to one of degree at most 4 (Skolem, 1934; Davis, *Hilbert's Tenth Problem is Unsolvable*, 1973, Theorem 7.5), as follows. Give a new name to each partial product of each monomial of $P$, so that every monomial of degree $\ge 2$ has a name. This gives equations $a_t b_t = c_t$, and one last equation says that $P$, now an affine form in the names, is $0$. In each equation $a_t$ and $b_t$ are variables or $0$, and $c_t$ is an affine form: an integer constant plus an integer combination of variables. Let $Q(\vec{n}) = \sum_{t=1}^{m} (a_t b_t - c_t)^2 \in \mathbb{Z}[\vec{n}]$, where $\vec{n}$ lists all variables, old and new. Then $Q$ has degree at most 4, $Q(\vec{n}) \ge 0$ for all $\vec{n} \in \mathbb{Z}^p$, and $Q(\vec{n}) = 0$ for some $\vec{n} \in \mathbb{Z}_{\ge 0}^p$ if and only if $P$ has a solution.

1. **1-D overlap reduction (zero `Facts`, zero disjunctions):** Define two 1-D layouts over $\vec{n} \in \mathbb{Z}_{\ge 0}^p$ with common shape $(2,)$ ($0 \le i_0, j_0 < 2$), common stride $s(\vec{n}) = Q(\vec{n}) + 1 \ge 1$, offset $\text{off}_A(\vec{n}) = Q(\vec{n}) \ge 0$, and offset $\text{off}_B = 0$. The address equality $\phi_A(i_0) = \phi_B(j_0)$ rearranges to:

$$(j_0 - i_0)\,(Q(\vec{n}) + 1) = Q(\vec{n}).$$

Since $i_0, j_0 \in \{0, 1\}$, the difference $j_0 - i_0$ lies in $\{-1, 0, 1\}$. If $j_0 - i_0 = -1$, the left side is $-(Q(\vec{n}) + 1) < 0 \le Q(\vec{n})$. If $j_0 - i_0 = 1$, the left side is $Q(\vec{n}) + 1 > Q(\vec{n})$. Thus any solution must have $j_0 = i_0$, which reduces the equation identically to $Q(\vec{n}) = 0$. Conversely, any $\vec{n} \in \mathbb{Z}_{\ge 0}^p$ with $Q(\vec{n}) = 0$ satisfies the query at $i_0 = j_0 = 0$. Hence $\Phi$ is satisfiable if and only if $Q(\vec{n}) = 0$ has a solution in $\mathbb{Z}_{\ge 0}^p$.

2. **1-D `in_place` reduction (zero offsets):** Define shape $(2,)$ with $0 \le i_0 < j_0 < 2$ (which forces $i_0 = 0, j_0 = 1$), $\text{off}_T = \text{off}_R = 0$, $s_T = 1$, and $s_R(\vec{n}) = Q(\vec{n})$. Then $\phi_T(i_0) = \phi_R(j_0)$ simplifies directly to $0 = Q(\vec{n})$.

3. **Additional undecidable extensions:** Allowing arbitrary nonlinear dimension facts (`Subtag.LAYOUT_WITH_NL_DIMS`) or multiple coupled bilinear equations directly embeds arbitrary systems of equations $x_k y_k = z_k$ together with linear equations over $\mathbb{Z}_{\ge 0}$, and every polynomial equation can be written as such a system. Even with linear `Facts` and linear box bounds $0 \le i \le z$, strides of degree $\ge 3$ (with degree-2 offsets) are already undecidable: for $x, y, z \ge 1$ and $0 \le i \le z$, the term $T = x^2 + (y^2 z - 2 x y) i$ satisfies $T(0) = x^2 \ge 1$ and $T(z) = (x - y z)^2 \ge 0$, so $T \ge 0$ on the box and $T = 0$ if and only if $i = z$ and $x = y z$; summing such terms, each with its own index $i$, encodes any system of $x_k = y_k z_k$ over positive integers. (A product box $0 \le i \le y z$ lowers the stride degree to $2$ via $x^2 + (y z - 2 x) i$.) To reach every polynomial equation this way, write each unknown as $u - 1$ with $u \ge 1$, name the partial products (a name may be used twice, as in $x_k = y_k y_k$), and collect what remains in one affine equation $A(\vec{n}) = 0$. State that equation as a linear `Fact`, or add $A(\vec{n})^2$ to the offset, whose degree stays 2. Constant strides are enough when the offsets carry the polynomial. For shape $(2,)$ and stride $1$ on both sides, write $2 P(\vec{n}) = \text{off}_A(\vec{n}) - \text{off}_B(\vec{n})$, where both offsets have non-negative coefficients. The address equality says $2 P(\vec{n}) = j_0 - i_0 \in \{-1, 0, 1\}$, which holds if and only if $P(\vec{n}) = 0$ and $i_0 = j_0$. With $P = Q$ this gives undecidability for offsets of degree 4, and with $P$ of degree 3 it writes every cubic equation with offsets of degree 3. $\blacksquare$

**Concrete example:** Instantiating the overlap gadget with $P(n) = n - 2$ yields $(j_0 - i_0)((n - 2)^2 + 1) = (n - 2)^2$, which is `sat` uniquely at $n = 2, i_0 = j_0$ (solved by Rule L1). Replacing $P(n)$ by $n^2 + 1$ yields an `unsat` instance because $P(n)^2 \ge 1$ for all $n \ge 0$ (`test_hilbert_tenth_reduction_gadget_soundness` checks that the solver never answers `sat` on it; the solver answers `unknown`).

### 3.2 Four Families of Sufficient Conditions

The four rule families below give sufficient conditions for an answer. When the condition of a rule fails, the rule says nothing about the query. Each of the 21 committed files is settled by one of them. The census counted 289 `Layout_Bilinear` queries in all, and this page makes no claim about the others.

**Relation to known tests.** Asking whether two addresses can be equal over a box of indices is the array dependence problem of parallelizing compilers, here with symbolic strides. The `unsat` rules are symbolic forms of known tests. Rule L2a is the GCD test, and Rule L2b is the GCD test with a symbolic divisor. Rules L3b and L3c compare extreme values over the box, as Banerjee's inequalities do without and with a direction vector (Banerjee, 1988), and as the range test does (Blume and Eigenmann, 1994). Rule L3a is delinearization (Maslov, 1992; Maslov and Pugh, 1994; Grosser et al., 2015).

Let $\Omega_\Delta$ denote the set of assignments satisfying the entailed top-level `QF_LIA` constraints (including box non-emptiness $D_r(\vec{n}) \ge 1$).

#### Subfragment 1: Constant-Multiple and Symbolic-Factor Congruence Separation (Rule L2)

- **Theorem 3a (Constant GCD Obstruction — Sound; Decidable at Fixed $\vec{n}_0$ over Unconstrained Integer Indices):** Let $g = \gcd\{\,|c| : c \text{ is a coefficient of some stride } s_r(\vec{n})\,\}$. If $g > 1$ and $\Delta_{\text{lin}}(\vec{n}) \land (\delta(\vec{n}) \equiv 0 \pmod g)$ is unsatisfiable (in particular when all non-constant coefficients of $\delta$ are multiples of $g$ and $\delta(0) \not\equiv 0 \pmod g$), then $\Phi$ is `unsat`. This is a **sound obstruction**, not a decision procedure for symbolic strides: for example, $2(Q(\vec{n}) + 1) i + 2 Q(\vec{n}) = 0$ with unconstrained $i \in \mathbb{Z}$ and non-negative sum-of-squares $Q(\vec{n}) \ge 0$ has $g = 2$ dividing both stride and offset, yet has a solution if and only if $Q(\vec{n}) = 0$ (Theorem 2). For a fixed $\vec{n} = \vec{n}_0$ (or for constant strides under linear facts and linear offsets) with unconstrained indices $\vec{\iota} \in \mathbb{Z}^q$, Bézout's identity uses the evaluated stride GCD $g(\vec{n}_0) = \gcd_r |s_r(\vec{n}_0)|$ (not the polynomial-coefficient GCD $g$): a solution exists if and only if $g(\vec{n}_0) \mid \delta(\vec{n}_0)$ (or $\delta(\vec{n}_0) = 0$ when $g(\vec{n}_0) = 0$). For instance, stride $2n$ with $\delta = 2$ at $n_0 = 2$ has $g = 2 \mid \delta$ while $g(2) = 4 \nmid 2$, so $4i + 2 = 0$ has no integer solution.
- **Theorem 3b (Symbolic Common-Factor Divisibility — Sound):** Suppose a polynomial $F(\vec{n}) \in \mathbb{Z}[\vec{n}]$ satisfies $F(\vec{n}) \ge 1$ over $\Omega_\Delta$ and divides every stride polynomial $s_r(\vec{n})$ identically in $\mathbb{Z}[\vec{n}]$. Let $\delta(\vec{n}) = Q(\vec{n}) F(\vec{n}) + R(\vec{n})$ be exact polynomial division in $\mathbb{Z}[\vec{n}]$. Then every solution satisfies $F(\vec{n}) \mid R(\vec{n})$. Consequently, if $\Omega_\Delta$ proves $0 < R(\vec{n}) < F(\vec{n})$ or $-F(\vec{n}) < R(\vec{n}) < 0$, then $\Phi$ is `unsat`.

**Concrete example:** In `z3_timeouts/59_layout_bilinear_5a9132214f.smt2`, the equation $(i_0 m - j_0 + 1) n - 5 = 0$ has common symbolic stride factor $F(\vec{n}) = n$ and remainder $R = -5$. Under $n \ge 6$, $-n < -5 < 0$ holds universally, so $n \nmid (-5)$ certifies `unsat` in 7.1 ms.

#### Subfragment 2: Box-Interval Disjointness and Symbolic Mixed-Radix Injection / Monotonicity (Rules L3b & L3c)

Write any pure-variable polynomial $P(\vec{n})$ over certified constant lower bounds $n_a \ge \ell_a$ as $\tilde{P}(\vec{y}) = P(\vec{y} + \vec{\ell})$ for $\vec{y} \in \mathbb{Z}_{\ge 0}^p$. If every coefficient of $\tilde{P}(\vec{y})$ is non-negative (**shifted positive-cone certificate**), or if $P$ is linear and $\Delta_{\text{lin}} \land (P < 0)$ is `QF_LIA`-unsatisfiable, then $P(\vec{n}) \ge 0$ holds soundly on $\Omega_\Delta$ at any polynomial degree.

- **Theorem 4a (Box-Interval Disjointness — Sound):** For a bilinear equality $E(\vec{n}, \vec{\iota}) = \delta(\vec{n}) + \sum_r s_r(\vec{n}) \iota_r = 0$ where each index satisfies $L_r(\vec{n}) \le \iota_r \le U_r(\vec{n})$ and each stride has certified global sign ($s_r \ge 0$ or $s_r \le 0$), define $E^{\min}(\vec{n}) = \delta + \sum_{s_r \ge 0} s_r L_r + \sum_{s_r \le 0} s_r U_r$ and $E^{\max}(\vec{n}) = \delta + \sum_{s_r \ge 0} s_r U_r + \sum_{s_r \le 0} s_r L_r$. If $E^{\min}(\vec{n}) \ge 1$ or $E^{\max}(\vec{n}) \le -1$ is certified on $\Omega_\Delta$, then $E(\vec{n}, \vec{\iota}) \neq 0$ everywhere on the box, so $\Phi$ is `unsat`.
- **Theorem 4b (Lexicographic Monotonicity for `in_place` RAW — Sound):** Suppose $\Phi$ asserts $\vec{i} <_{\text{lex}} \vec{j}$ over shared bounds $0 \le i_k, j_k \le U_k(\vec{n})$ ($k = 0, \dots, d-1$) and address equality $\phi_T(\vec{i}) = \phi_R(\vec{j})$. If $s_{R,m}(\vec{n}) \ge s_{T,m}(\vec{n}) \ge 0$ for all $m$ and for every $k \in \{0, \dots, d-1\}$ the gap satisfies:

$$(\text{off}_R - \text{off}_T) + s_{R,k} - \sum_{m=k+1}^{d-1} U_m\, s_{T,m} \;\ge\; 1,$$

then for the first coordinate $k$ with $i_k < j_k$, every prefix term $i_m (s_{R,m} - s_{T,m}) \ge 0$, the pivot contributes $(j_k - i_k) s_{R,k} + i_k (s_{R,k} - s_{T,k}) \ge s_{R,k}$, and the tail contributes $\ge -\sum_{m>k} U_m s_{T,m}$, proving $\phi_R(\vec{j}) - \phi_T(\vec{i}) \ge 1 > 0$ (`unsat`). By negating the equation $E \mapsto -E$, the exact same condition symmetrically certifies the reversed-stride dual $s_{R,m} \le s_{T,m} \le 0$ with $(\text{off}_T - \text{off}_R) + (-s_{R,k}) - \sum_{m>k} U_m (-s_{T,m}) \ge 1$. Note the strict direction: writing faster than reading ($s_T > s_R \ge 0$, e.g. $s_T = 2, s_R = 1$) overtakes the reader at $i = 1 < j = 2$ and IS an unsafe RAW hazard (`sat`).
- **Theorem 4c (Arbitrary-Permutation Mixed-Radix Injection — Sound):** When $\text{off}_T = \text{off}_R$ and $s_{T,k} = s_{R,k}$ for all $k$ (including identical-layout RAW and WAW double-write checks $\phi_T(\vec{i}) = \phi_T(\vec{j})$), if there exists ANY axis permutation $\pi$ of $\{0, \dots, d-1\}$ with certified stride signs such that $|s_{\pi(k)}| - \sum_{m=k+1}^{d-1} U_{\pi(m)} |s_{\pi(m)}| \ge 1$ for every $k$, then $\phi_T(\vec{i}) = \phi_T(\vec{j})$ implies $\vec{i} = \vec{j}$ by induction on $k$ from outermost to innermost, contradicting $\vec{i} <_{\text{lex}} \vec{j}$ (`unsat`). This certifies transposed and F-order layouts in addition to C-order layouts.

**Concrete example:** Splitting a rank-8 C-order tensor $(2 x_0, x_1, \dots, x_7)$ into halves $[0, \prod x_m - 1]$ and $[\prod x_m, 2\prod x_m - 1]$ gives $E^{\max} = \sum_{k=0}^{7} (x_k - 1) \prod_{m>k} x_m - \prod_{m=0}^{7} x_m = -1$ by exact polynomial telescoping; the box rule alone certifies disjointness in about 2.1 ms despite degree 8 (~19.0 ms end-to-end in `solve_layout_bilinear`, including parsing and lower-bound certification). Likewise, identical 2-D F-order `in_place` with strides $(1, n)$ satisfies $|s_1| - (n - 1)|s_0| = n - (n - 1) = 1 \ge 1$ under $\pi = (1, 0)$, proving injectivity and `in_place` safety immediately.

#### Subfragment 3: Iterated Constant-Modular and Symbolic Euclidean Mixed-Radix Peeling (Rule L3a)

- **Theorem 5 (Soundness of Iterated Quotient-Remainder Peeling; Completeness on Strictly Nested Mixed-Radix Systems):** Let $E(\vec{n}, \vec{\iota}) = 0$ be a top-level bilinear equation and $\mathcal{L}$ be an entailed `QF_LIA` context.
  - **Constant-modular step:** If $g \ge 2$ divides every nonlinear monomial coefficient of $E$, write $E = g \cdot Q + R_{\text{lin}}$ with $R_{\text{lin}}$ purely linear. Then $E = 0$ entails $\exists k \in \mathbb{Z}.\; (R_{\text{lin}} = g k \land Q + k = 0)$. If $\mathcal{L} \land (R_{\text{lin}} = g k)$ is `QF_LIA`-unsatisfiable, $\Phi$ is `unsat`; if `QF_LIA` certifies a unique integer $k^*$, both $R_{\text{lin}} = g k^*$ and the strictly simpler equation $Q + k^* = 0$ hold identically.
  - **Symbolic Euclidean step:** For a linear base $B(\vec{n}) = a v + L(\vec{n}_{-v})$ (monic via the telescoping identity $v^d = (v + L)\sum_{j=0}^{d-1} v^{d-1-j}(-L)^j + (-L)^d$, or non-monic such as $3 m$ when exact integer long division succeeds) or a unit-coefficient monomial $B = \prod v_a^{e_a}$ certified to satisfy $B(\vec{n}) \ge 1$ over $\mathcal{L}$, exact integer polynomial division yields $E = B \cdot Q + R$ in $\mathbb{Z}[\vec{n}, \vec{\iota}]$ with no fractions. For concrete integers $k$, `QF_LIA` certifies tight bounds $k_{\min}, k_{\max}$ (`R <= (k_min - 1)*B` unsat and `R >= (k_max + 1)*B` unsat) and filters to $K_{\text{valid}} = \{k \in [k_{\min}, k_{\max}] \mid \mathcal{L} \land (R = k B) \text{ not unsat}\}$. Since $B \ge 1$, every solution satisfies $\bigvee_{k \in K_{\text{valid}}} (R = k B \land Q + k = 0)$. Thus $K_{\text{valid}} = \emptyset$ certifies `unsat`, $|K_{\text{valid}}| = 1$ deterministically reduces $E$ to $Q + k^* = 0$ (adding $R = k^* B$ to $\mathcal{L}$ when both $R$ and $B$ are linear, or adding $R = 0$ when $k^* = 0$ and $R$ is linear), and small $|K_{\text{valid}}| \le 3$ case-splits soundly for linear $B$ and $R$ (returning `unsat` only when every branch returns `unsat`). When $B$ is a nonlinear monomial with $k^* \neq 0$, $R = k^* B$ is nonlinear and cannot be added to `QF_LIA`, so that case is **sound for `unsat` only**. When a single bilinear equation with linear dimension/box constraints reduces in finitely many steps using only **linear** bases $B(\vec{n})$ (or monomial bases with certified $k^* = 0$) and linear remainders $R$ to a linear leaf, the final `QF_LIA` check is complete; in the prototype, any `SAT` model obtained from a satisfiable leaf is returned only after exact ground verification against every original assertion (never solely on the strength of the leaf check).

**Concrete example (`z3_timeouts/54_layout_bilinear_acb814c774.smt2`):** Start with $E = (17 - 3 n^2) + (3 n + 6)(i_0 - j_0) + 3 i_1 - j_1 = 0$ under $0 \le i_0, i_1 < n, 0 \le j_0 < 2, 0 \le j_1 < 3$. Step 1 (constant mod $g = 3$): $R_{\text{lin}} = 2 - j_1 = 3 k$ has unique solution $k^* = 0$ ($j_1 = 2$), reducing $E$ to $Q_1 = (5 - n^2) + (n + 2)(i_0 - j_0) + i_1 = 0$. Step 2 (symbolic base $B = n + 2 \ge 3$): exact division gives $Q_1 = (n + 2)(2 - n + i_0 - j_0) + (1 + i_1)$. Because $1 \le 1 + i_1 \le n < n + 2$, `QF_LIA` proves $k_{\min} = 1 > 0 = k_{\max}$, so $K_{\text{valid}} = \emptyset$ and the query is certified `unsat` in 2 peel steps.

#### Subfragment 4: Small-Dimension `QF_LIA` Fiber Instantiation Probe (Rule L1)

- **Theorem 6 (Soundness of Verified Fiber Probing; Decidability for Finitely Bounded Dimension Boxes):** For any candidate concrete dimension assignment $\vec{n}_0$, evaluating `_Env.split` definitions `p:k` to a fixed point and substituting $(\vec{n}_0, \vec{p}_0)$ into all original assertions yields a pure `QF_LIA` fiber (Theorem 1). Any candidate model $\vec{m}$ from the `QF_LIA` solver is accepted if and only if ground substitution of $\vec{m}$ into every original assertion simplifies identically to `True`. Hence Rule L1 is **100% sound for `SAT`** (zero false positives are possible). Theoretically, when every dimension variable has both a finite lower bound and a finite upper bound, exhaustive enumeration over the finite dimension box decides the query. The prototype Rule L1 probes a fixed budget of at most 36 dimension points without reading upper bounds or turning exhausted probes into `unsat`, so the prototype is **sound for `SAT` and incomplete** on bounded-dimension queries.

### Decidability Frontier Summary

| Subfragment | Structure | Decidability | Soundness / Completeness of Prototype |
|---|---|---|---|
| Concrete / bounded-dim `Layout_Bilinear` | Fixed $\vec{n}$ or finite lower and upper bounds on all $\vec{n}$ | **Decidable** (finite union of `QF_LIA` fibers) | Sound for `SAT`; incomplete (fixed 36-fiber budget, Rule L1) |
| Constant-GCD modular separation | $g \mid s_r(\vec{n})$ for all $r$ | **Sound obstruction** for symbolic strides (decidable at fixed $\vec{n}_0$, or for constant strides under linear facts, when the indices are unconstrained, with $g(\vec{n}_0) = \gcd_r \lvert s_r(\vec{n}_0) \rvert$) | Sound for `UNSAT` (Rule L2a) |
| Symbolic-factor divisibility | $F(\vec{n}) \mid s_r(\vec{n})$, $0 < \lvert R(\vec{n}) \rvert < F(\vec{n})$ | **Sound obstruction**; its premise is decidable for linear $F, R$ under linear $\Delta$ | Sound for `UNSAT` (Rule L2b) |
| Disjoint box envelopes & monotone `in_place` | Sign-definite strides with telescoping gap $\ge 1$ | **Sound obstruction**; its premise is decidable for linear gaps, and the cone certificate is a sufficient check for gaps of higher degree | Sound for `UNSAT` (Rules L3b, L3c) |
| Strictly nested mixed-radix peeling | Exact division by **linear** base $B(\vec{n}) \ge 1$ (or monomial $B$ with $k^* = 0$) and linear remainder $R$ with bounded carry set $K_{\text{valid}}$, reducing to a linear leaf under linear dimension and box constraints | **Decidable** for fixed-depth linear-base, linear-remainder chains with a linear leaf and linear dimension and box constraints | Sound for `UNSAT` and verified leaf `SAT`; incomplete for nonlinear bases, nonlinear leaves/constraints, or deeper/wider chains (Rule L3a) |
| Unrestricted `Layout_Bilinear` | Strides of degree $\ge 3$ or offsets of degree $\ge 4$, product box bounds with degree-$\ge 2$ strides, several address equalities at once, or nonlinear $\Delta(\vec{n})$ | **Undecidable** ($\Sigma_1^0$-complete, Theorem 2). Not settled here, for one address equality under linear `Facts`: strides of degree $\le 2$ with offsets of degree $\le 3$ and linear box bounds, which contain every cubic Diophantine equation; and product box bounds with strides of degree $\le 1$ and offsets of degree $\le 3$ | Sound (returns `unknown` when no rule applies) |

## 4. Prototype Solver Architecture (`layout_bilinear_solver.py`)

[`solve_layout_bilinear(assertions, z3=None)`](layout_bilinear_solver.py) implements a deterministic, strictly typed decision pipeline using `StrEnum` tags (`LayoutVerdict`, `LayoutRule`, `QueryKind`, `SignBound`, `PairCmpKind`) and zero raw string constants:

```mermaid
flowchart TD
    In["Z3 assertions for Layout_Bilinear"] --> Parse["Parse: inline p:k splits, split dim vs idx vars, extract bounds and lex order"]
    Parse --> LinOnly{"Pure QF_LIA?"}
    LinOnly -- "Yes" --> Direct["DIRECT_QF_LIA -> verified SAT / UNSAT"]
    LinOnly -- "No" --> LinSub["Step 0: Check linear subset in QF_LIA"]
    LinSub -- "UNSAT" --> LinU["LINEAR_CONTRADICTION (UNSAT)"]
    LinSub -- "SAT (base model)" --> CertLB["Certify dim lower bounds via QF_LIA"]
    CertLB --> FastAlg["Fast algebraic UNSAT rules: L2a GCD, L2b Symbolic Factor, L3b Box Disjoint, L3c Monotone in_place"]
    FastAlg -- "Proved" --> AlgU["Sound UNSAT"]
    FastAlg -- "Open" --> L1Fast["Rule L1 fast pass: 5 concrete dim QF_LIA fibers + exact model verification"]
    L1Fast -- "Verified model" --> Sat1["SMALL_DIM_QF_LIA_PROBE (SAT)"]
    L1Fast -- "No hit" --> Peel["Rule L3a: Iterated mod-g + symbolic Euclidean mixed-radix peeling (bounded carry splits)"]
    Peel -- "All branches UNSAT" --> PeelU["MODULAR_AND_MIXED_RADIX_PEEL (UNSAT)"]
    Peel -- "Verified leaf SAT" --> PeelS["MODULAR_AND_MIXED_RADIX_PEEL (SAT)"]
    Peel -- "Open" --> L1Ext["Rule L1 extended pass: up to 36 dim fibers (grid + single-axis bumps + Z3 dim models)"]
    L1Ext -- "Verified model" --> Sat2["SMALL_DIM_QF_LIA_PROBE (SAT)"]
    L1Ext -- "No hit" --> Unk["INCONCLUSIVE (UNKNOWN)"]
```

**Soundness invariants enforced in code:**

- **Zero unassumed bounds:** Non-negativity (`v >= 0`) is never assumed unless explicitly entailed by `linear_z3_assertions` and certified by `QF_LIA`; lower-bound search uses model-guided binary search with no fixed constant cap.
- **Dimension-only floor/mod lifting and integer-only guard:** Dimension-only constant-divisor `div`/`mod` terms are replaced by deduplicated fresh quotient variables `q` constrained by `d * q <= e <= d * q + d - 1` so Rules L2 and L3 apply to floor-bounded offsets and shapes. Inputs containing `Real` variables or non-`Int` uninterpreted symbols are rejected conservatively with `UNKNOWN`, and all internal peel variables use `z3.FreshInt` checked against existing variable names to prevent symbol clashes.
- **Overflow-safe polynomial arithmetic:** Every polynomial addition/multiplication checks for `None` (expansion overflow) before applying any `UNSAT` rule; equations containing `OpaqueAtom` or unlifted index `FloorAtom`/`ModAtom` are never peeled.
- **Exact division self-certification:** `_poly_divmod_monic_linear` and `_poly_divmod_linear` verify `B * Q + R == P` identically before returning `(Q, R)`.
- **Zero-trust `SAT` verification:** `_verify_full_model` substitutes concrete integer values for every original variable (including `p:k` split variables) into the original unparsed `assertions` and requires `z3.is_true(z3.simplify(...))`, both for Rule L1 fibers and for satisfiable Rule L3a linear leaves.
- **Two-stage Rule L1 scheduling:** Running 5 fast probes before Rule L3a resolves all 11 `sat` corpus benchmarks on probes 1–3 while preventing `unsat` benchmarks from burning 30 wasted probes before peeling.

## 5. Empirical Benchmark Results Across All 21 Committed Queries

We benchmarked [`solve_layout_bilinear`](layout_bilinear_solver.py) across all 21 committed `Layout_Bilinear` `.smt2` files (median of 3 runs per file after warm-up on arm64 macOS, Z3 5.5.0) and cross-checked every verdict against the Artifact 1 4-tactic baseline recorded in [`benchmarks/summary.json`](benchmarks/summary.json) (1,000 ms timeout per query):

### Head-to-Head Summary (21 Committed `Layout_Bilinear` Benchmarks)

| Scope | Solver | `sat` | `unsat` | `unknown` | `timeout` | Soundness Conflicts | Total ms |
|---|---|---:|---:|---:|---:|---:|---:|
| **All 21 committed** | `shaperules_simple` | 0 | 2 | 19 | 0 | 0 | 632.6 |
| **All 21 committed** | `z3_default` | 4 | 0 | 0 | 17 | 0 | 17,463.5 |
| **All 21 committed** | `z3_qfnia` | 3 | 0 | 0 | 18 | 0 | 18,370.3 |
| **All 21 committed** | `z3_nla2bv_16` | 4 | 0 | 2 | 15 | 0 | 17,082.5 |
| **All 21 committed** | **`solve_layout_bilinear`** | **11** | **10** | **0** | **0** | **0** | **875.2** |
| **17 Z3 timeouts** | `shaperules_simple` | 0 | 2 | 15 | 0 | 0 | 533.5 |
| **17 Z3 timeouts** | `z3_default` | 0 | 0 | 0 | 17 | 0 | 17,345.4 |
| **17 Z3 timeouts** | `z3_qfnia` | 0 | 0 | 0 | 17 | 0 | 17,321.7 |
| **17 Z3 timeouts** | `z3_nla2bv_16` | 1 | 0 | 2 | 14 | 0 | 15,015.1 |
| **17 Z3 timeouts** | **`solve_layout_bilinear`** | **7** | **10** | **0** | **0** | **0** | **771.4** |

### Per-File Benchmark Results (All 21 Committed Files)

| # | File | `shaperules_simple` | `z3_default` | `z3_qfnia` | `solve_layout_bilinear` | Winning Rule | Probes / Peels | Time (ms) |
|---:|---|---|---|---|---|---|---:|---:|
| 1 | `representative/12_layout_bilinear_8fe6a5a63b.smt2` | `unknown` (35.5) | `sat` (82.1) | `timeout` (1014.0) | **`sat`** | `small_dim_qf_lia_probe` | 3 / 0 | 56.2 |
| 2 | `representative/13_layout_bilinear_418830130c.smt2` | `unknown` (10.4) | `sat` (6.2) | `sat` (8.8) | **`sat`** | `small_dim_qf_lia_probe` | 1 / 0 | 13.3 |
| 3 | `representative/14_layout_bilinear_f81171941d.smt2` | `unknown` (40.4) | `sat` (10.7) | `sat` (5.6) | **`sat`** | `small_dim_qf_lia_probe` | 1 / 0 | 14.9 |
| 4 | `representative/15_layout_bilinear_c28e7cf3e5.smt2` | `unknown` (12.8) | `sat` (19.2) | `sat` (20.2) | **`sat`** | `small_dim_qf_lia_probe` | 1 / 0 | 19.4 |
| 5 | `z3_timeouts/12_layout_bilinear_ceeb25a687.smt2` | `unknown` (7.6) | `timeout` (1014.4) | `timeout` (1015.4) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 1 | 19.7 |
| 6 | `z3_timeouts/14_layout_bilinear_042bbf29df.smt2` | `unknown` (41.1) | `timeout` (1030.7) | `timeout` (1054.7) | **`sat`** | `small_dim_qf_lia_probe` | 1 / 0 | 124.4 |
| 7 | `z3_timeouts/15_layout_bilinear_7aa03f378a.smt2` | `unknown` (86.8) | `timeout` (1052.0) | `timeout` (1034.9) | **`sat`** | `small_dim_qf_lia_probe` | 2 / 0 | 108.8 |
| 8 | `z3_timeouts/18_layout_bilinear_7cc5f0107c.smt2` | `unknown` (6.8) | `timeout` (1015.2) | `timeout` (1009.6) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 1 | 22.8 |
| 9 | `z3_timeouts/19_layout_bilinear_f6340831a8.smt2` | `unknown` (56.7) | `timeout` (1029.4) | `timeout` (1041.4) | **`sat`** | `small_dim_qf_lia_probe` | 3 / 0 | 140.5 |
| 10 | `z3_timeouts/21_layout_bilinear_490a874563.smt2` | `unknown` (72.9) | `timeout` (1030.4) | `timeout` (1016.6) | **`sat`** | `small_dim_qf_lia_probe` | 2 / 0 | 45.5 |
| 11 | `z3_timeouts/27_layout_bilinear_283a2d80cd.smt2` | `unknown` (34.9) | `timeout` (1024.4) | `timeout` (1014.2) | **`sat`** | `small_dim_qf_lia_probe` | 3 / 0 | 20.1 |
| 12 | `z3_timeouts/30_layout_bilinear_bea78509e3.smt2` | `unknown` (27.1) | `timeout` (1016.6) | `timeout` (1020.0) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 2 | 27.4 |
| 13 | `z3_timeouts/48_layout_bilinear_bfc6483c29.smt2` | `unknown` (61.5) | `timeout` (1012.5) | `timeout` (1006.0) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 2 | 31.5 |
| 14 | `z3_timeouts/51_layout_bilinear_732288666b.smt2` | `unknown` (5.4) | `timeout` (1004.7) | `timeout` (1013.8) | **`sat`** | `small_dim_qf_lia_probe` | 2 / 0 | 20.6 |
| 15 | `z3_timeouts/54_layout_bilinear_acb814c774.smt2` | `unknown` (51.5) | `timeout` (1047.1) | `timeout` (1023.9) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 2 | 23.3 |
| 16 | `z3_timeouts/55_layout_bilinear_a33fa4c938.smt2` | `unknown` (25.1) | `timeout` (1019.4) | `timeout` (1013.3) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 2 | 22.4 |
| 17 | `z3_timeouts/57_layout_bilinear_f5a32d773c.smt2` | `unknown` (5.2) | `timeout` (1008.0) | `timeout` (1007.9) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 2 | 18.1 |
| 18 | `z3_timeouts/59_layout_bilinear_5a9132214f.smt2` | `unknown` (1.3) | `timeout` (1009.1) | `timeout` (1009.3) | **`unsat`** | `symbolic_factor_divisibility` | 0 / 0 | 7.1 |
| 19 | `z3_timeouts/61_layout_bilinear_8dff23cfee.smt2` | `unsat` (7.1) | `timeout` (1007.6) | `timeout` (1019.1) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 1 | 22.0 |
| 20 | `z3_timeouts/65_layout_bilinear_903dff5d93.smt2` | `unsat` (2.0) | `timeout` (1006.8) | `timeout` (1005.7) | **`unsat`** | `modular_and_mixed_radix_peel` | 5 / 1 | 19.8 |
| 21 | `z3_timeouts/66_layout_bilinear_73cddcaf3f.smt2` | `unknown` (40.5) | `timeout` (1017.1) | `timeout` (1015.9) | **`sat`** | `small_dim_qf_lia_probe` | 2 / 0 | 97.4 |

Every `sat` verdict above was verified by exact ground substitution against all original assertions, every `unsat` verdict agreed with concrete `QF_LIA` dimension fibers, 110 randomized Hypothesis solver differential-soundness examples (60 overlap + 50 `in_place`) plus 50 Hypothesis polynomial-division identity examples passed with **0 soundness conflicts**, and direct boundary-`SAT` negative tests verify that no individual `UNSAT` rule (`L2a`, `L2b`, `L3a`, `L3b`, `L3c`) fires on tight satisfiable boundary instances.

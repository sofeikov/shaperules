# Problem Statement: Decidable Fragments of Tensor-Shape Nonlinear Arithmetic

## 1. Motivation

`shaperules` relies on Z3 (`src/shaperules/_smt.py`) to discharge symbolic size and layout constraints across `requires`, `layout`, `synthesize_adapter`, `repair_graph`, `diverge`, `matching`, `Facts`, `cases`, and `dims`. Linear rules stay inside quantifier-free linear integer arithmetic (`QF_LIA`), which is decidable. Once symbolic dimensions are multiplied—for example `b * s >= 1`, reshape element-count equalities $\prod a_i = \prod b_j$, stride-product comparisons in `layout.reshape`, or symbolic-stride address equations $\text{off}_A + \sum_k i_k s_{A,k}(\vec{n}) = \text{off}_B + \sum_l j_l s_{B,l}(\vec{n})$—queries enter quantifier-free nonlinear integer arithmetic (`QF_NIA`).

General `QF_NIA` is undecidable. `shaperules._smt` disables Z3's real algebraic solver (`smt.arith.nl.nra = false`) because `rlimit` does not account for CAD work, runs up to six `SimpleSolver` passes with finite `rlimit`s, and assumes `size <= 2**256` on bounded passes (which can witness `sat` but must discard any `unsat` whose `unsat_core()` touches the bound). As a result, Z3 can return `unknown` or hit latency spikes on multi-step `requires(..., no_copy=True)` chains, `layout.reshape` case trees, and product chains in `Facts`.

Tensor-shape operations do not generate arbitrary Diophantine equations. Our goal is to characterize the exact algebraic fragments that `shaperules` emits, prove where decidability holds and where undecidability starts, and build exact, fast decision procedures and Lean 4 proofs for the fragments that matter most in practice.

## 2. Two Mathematical Realities Before Building Anything

### 2.1 Why "Presburger + multilinear product equalities" is undecidable

A natural first idea is to define tensor-shape arithmetic as Presburger arithmetic over $\mathbb{Z}_{\ge 0}$ extended with multilinear product equalities ($\prod x_i = \prod y_j$) and constant `div`/`mod`, and then prove a computable small-model upper bound $B(\phi)$ so that bounded bit-blasting (`QF_BV`) becomes a complete decision procedure.

That combined fragment has **no computable small-model bound $B(\phi)$**, because it is already Turing-equivalent to Hilbert's 10th Problem (Matiyasevich–Robinson–Davis–Putnam, 1970). Even restricting Presburger arithmetic all the way down to unary successor ($y = x + 1$) plus binary product equalities ($u \cdot v = w$) encodes arbitrary integer addition $a + b = c$ for $c \ge 1$ via Julia Robinson's identity:

$$(a c + 1)(b c + 1) = c^2 (a b + 1) + 1 \iff (a + b) c = c^2.$$

Writing every intermediate step explicitly uses only binary products and $+1$: $p = a c$, $p_1 = p + 1$, $q = b c$, $q_1 = q + 1$, $r = a b$, $r_1 = r + 1$, $c' = c$, $s = c \cdot c'$, $t = s \cdot r_1$, $t_1 = t + 1$, $p_1 \cdot q_1 = t_1$, and $c = c_0 + 1$. With both $+$ and $\cdot$ over $\mathbb{Z}_{\ge 0}$, any polynomial equation $P(\vec{x}) = 0$ can be Tseitin-flattened into a conjunction of linear equalities and binary multilinear products. Minimal witness sizes therefore grow faster than any computable function.

The exact trigger for undecidability is **cyclic `* -> + -> *` alternation**: feeding the output of a multiplication into an addition (even $+1$) and multiplying the result again.

### 2.2 Why naive value bit-blasting fails even on decidable multiplicative fragments

Even when addition is removed completely, naive bit-blasting over dimension values (`QF_BV` / Z3 `nla2bv`) is the wrong weapon for multiplicative constraints:

- **Exponential gap between exponent bounds and value bounds:** In a system of multiplicative equations $\prod x_i^{a_{ri}} = c_r$, each prime's exponent vector $(v_p(x_1), \dots, v_p(x_n))$ solves a linear Diophantine system $A v_p = v_p(\vec{c})$. Minimal *exponents* satisfy small linear bounds, but the corresponding integer *values* $x_i = \prod p^{v_p(x_i)}$ are exponential in those exponents.
- **Concrete `shaperules` witness:** In `tests/test_facts.py::test_a_chain_of_26_product_equalities_bounds_work` (captured as [`benchmarks/queries/z3_timeouts/01_qf_mdo_b44d688757.smt2`](benchmarks/queries/z3_timeouts/01_qf_mdo_b44d688757.smt2)), 26 quadratic equalities $x_k = x_{k+1} \cdot x_{k+2}$ with $x_3 \ge 1, x_1 \neq 1$ have minimal non-trivial solution $x_0 = 2^{F_{27}} = 2^{196{,}418}$ (a 196,418-bit integer). No fixed-width bit-blaster can touch it, yet in prime-exponent space it is a 26-row linear system $v_2(x_k) = v_2(x_{k+1}) + v_2(x_{k+2})$ solvable in under 0.1 ms.
- **Empirical confirmation:** On our 761-query benchmark ([census-report.md](census-report.md)), Z3's `nla2bv` at 16 bits solved 0 `unsat` queries, timed out on 288 queries (8 hard-killed), and ran 19x slower than `shaperules_simple` (346.4 s vs. 18.3 s).

## 3. Decidable Fragments and Core Theorem Statements

Once we separate cyclic `* -> + -> *` coupling from the structured tensor-shape fragments, three clean, provable results emerge.

### Theorem 1: Decidability and Small-Model Bound for `QF_MDO`

Define **Quantifier-Free Multiplicative-Divisibility-Order arithmetic (`QF_MDO`)** as Boolean combinations over $\mathbb{Z}_{\ge 0}$ of:

- multiplicative comparisons $c_1 \prod_i x_i^{a_i} \mathrel{\text{op}} c_2 \prod_j y_j^{b_j}$ for $\text{op} \in \{=, \neq, <, \le, >, \ge\}$ and $c_1, c_2 \in \mathbb{Z}_{\ge 0}$ (including exact $\pm 1$ integer encodings of strict inequalities such as $c_1 M_1 - c_2 M_2 + 1 \le 0 \iff c_1 M_1 < c_2 M_2$),
- constant bounds $x_i \mathrel{\text{op}} k$, and
- constant divisibility and non-divisibility of monomials, $d \mid (c \prod_i x_i^{a_i})$ and $d \nmid (c \prod_i x_i^{a_i})$ for $d \in \mathbb{Z}_{>0}$.

**Theorem 1 (`QF_MDO` decidability).** Satisfiability of `QF_MDO` is decidable, admits an explicit elementary small-model bound, and can be decided directly without floating-point arithmetic or Baker's theorem.

**Proof sketch (for formalization in Artifact 2A):**

1. **Zero-splitting:** Split (or SAT-encode) each variable into $x_i = 0$ vs. $x_i \ge 1$. Setting $x_i = 0$ collapses every monomial containing $x_i$ to $0$. On each remaining disjunct, all variables are positive ($x_i \ge 1$), and $L \neq R$ splits into $(L < R) \lor (L > R)$.
2. **Prime-exponent Hilbert basis:** Let $P_{\text{const}}$ be the finite set of primes dividing any constant or modulus in the conjunction. Every multiplicative equality $\prod_i x_i^{a_{ri}} = c_r$ holds over $\mathbb{Z}_{>0}$ iff $A v_p = v_p(\vec{c})$ for every prime $p$. Constant divisibilities and non-divisibilities add linear bounds on $v_p$ for $p \in P_{\text{const}}$. By the Hilbert Basis Theorem for linear Diophantine systems over $\mathbb{N}$, the solution set of the equalities and $P_{\text{const}}$-divisibilities is a finite union of monomial parametrizations $x_i = x_i^{(0)} \prod_{j=1}^s m_j^{(g_j)_i}$, where $\{g_1, \dots, g_s\}$ is the finite Hilbert basis of $\ker_{\mathbb{N}}(A)$ and each $m_j \in \mathbb{Z}_{>0}$ varies independently (coprime to primes carrying upper exponent bounds from non-divisibilities). For a single bipartite reshape equality $\prod_{i=1}^p x_i = \prod_{j=1}^q y_j$, $\{g_j\}$ is simply the $p \times q$ elementary matrix basis ($x_i = \prod_j m_{ij}, y_j = \prod_i m_{ij}$).
3. **Exact rational-RHS log-LP:** Substituting the parametrization into every multiplicative inequality yields linear inequalities $\sum_{j=1}^s \alpha_{kj} \log m_j \le \log r_k$ (or $<$) with integer matrix $\alpha$ and rational $r_k \in \mathbb{Q}_{>0}$. Every Fourier-Motzkin or Simplex combination multiplies rows by rationals and compares linear combinations of $\log r_k$, whose sign is decided in **exact integer arithmetic** by comparing $\prod r_k^{\text{num}_+}$ against $\prod r_k^{\text{num}_-}$.
4. **Tight faces, bounded coordinates, and recession-cone rounding:** Any non-strict inequality that holds with equality across the entire log-polyhedron $P_\lambda$ is promoted to a multiplicative equality and folded into $A$ (reducing dimension and recursing). Every coordinate $\lambda_j$ bounded above on $P_\lambda$ has an exact computable rational-root upper bound $m_j \le \lfloor (\prod r_k^{w_k D})^{1/D} \rfloor$ and takes finitely many integer values. On the remaining unbounded coordinates $J_{\text{unb}}$, convexity yields a single recession ray $r \in \text{rec}(P_\lambda)$ with $r_j > 0$ for all $j \in J_{\text{unb}}$, and a strictly interior rational point $\lambda^*$ with an elementary rational lower bound on every slack $\epsilon_k = \frac{1}{D}\log(P_k / Q_k) \ge \frac{1}{2 D Q_k}$. Shifting $\lambda^* \mapsto \lambda^* + T r$ sends every unbounded $\lambda^*_j + T r_j \to \infty$, where the log-gap between admissible integers shrinks as $O(M e^{-T r_j}) \to 0$, guaranteeing an explicit computable integer witness $\vec{m}$ once $T$ exceeds the elementary threshold.

### Theorem 2: Stratified `QF_LIA` $\to$ `QF_MDO` Coupling and Factored-Product Normalization

When a formula contains both additive/floor linear atoms (`QF_LIA`) and pure multiplicative atoms (`QF_MDO`), form the connected components of the additive `QF_LIA` atoms (excluding simple variable bounds/comparisons) and close the multiplicative variables under two-variable comparisons.

- **Single-variable interface (`Stratified_LIA_MDO`):** If every additive component intersects the multiplicative variable closure in at most one variable (as when `h1 == (h + 1) // 2` and `w1 == (w + 1) // 2` feed into `b * h1 * w1 == b * L`), then Presburger quantifier elimination over each additive component projects it to an independent unary Presburger predicate (a finite union of intervals and arithmetic progressions) on its single interface variable, preventing `* -> + -> *` cycles.
- **Disguised factored products:** In `shaperules`, `PolyForm` eagerly distributes products of linear/floor expressions into expanded sums (for example expanding $B \cdot C \cdot (\lfloor(H+1)/2\rfloor - 1) \cdot (\lfloor(W+1)/2\rfloor - 1)$ into $B C + B C q_H q_W - B C q_H - B C q_W$, or expanding $2 a (a + b) x y$ into $2 a^2 x y + 2 a b x y$). Factoring common monomials and bilinear factors before SMT recovers the stratified or `QF_MDO` structure directly.

### Theorem 3: Riesz Refinement Parametrization for Lean 4 "From Tested to Proven"

In [`docs/internals/deciding.md`](../../docs/internals/deciding.md) and [`proofs/ShaperulesProofs/Deciding.lean`](../../proofs/ShaperulesProofs/Deciding.lean), the deciding-set theorem proves agreement with NumPy across all non-negative integer assignments by testing a finite grid, plus recursive elimination of solved linear equalities (`name == h`). It currently leaves `reshape` and ~3% of `broadcast` questions (`a*b == c*d`) undecided because no single variable can be eliminated linearly.

**Theorem 3 (Riesz refinement / Schreier decomposition over $\mathbb{N}_{>0}$).** For all $p, q \ge 1$ and positive integers $x_1, \dots, x_p, y_1, \dots, y_q \in \mathbb{N}_{>0}$, $\prod_{i=1}^p x_i = \prod_{j=1}^q y_j$ holds if and only if there exists a $p \times q$ matrix of positive integers $(m_{ij})$ such that $x_i = \prod_{j=1}^q m_{ij}$ for all $i$ and $y_j = \prod_{i=1}^p m_{ij}$ for all $j$.

Because substituting $x_i = \prod_j m_{ij}$ and $y_j = \prod_i m_{ij}$ preserves the `increasing` invariant of `PolyForm`, and the zero-product locus ($\prod x_i = \prod y_j = 0$) splits into coordinate hyperplanes ($x_i = 0 \land y_j = 0$) with strictly fewer variables, Theorem 3 lifts `deciding_set_sound` directly to `reshape` and multiplicative `broadcast` equalities. Its proof requires only `Nat.gcd` and `Nat.mul_div_cancel` in pure Lean 4 `Init` (no Mathlib dependency).

## 4. Five-Artifact Research Roadmap

| Artifact | Concrete Output | Primary Question Answered |
|---|---|---|
| **Artifact 1** *(Complete)* | AST classifier ([smt_classifier.py](smt_classifier.py)), non-invasive census hook & stress suite ([smt_census.py](smt_census.py)), curated `.smt2` corpus ([benchmarks/](benchmarks/README.md)), and empirical report ([census-report.md](census-report.md)). | What fragments does `shaperules` actually emit, where does Z3 return `unknown` or time out, and how does `nla2bv` perform? |
| **Artifact 2A** | Formal specification and soundness proof of the `QF_MDO` decision algorithm (zero-splitting + Hilbert basis / prime-exponent LIA + exact log-LP) and the factored-product pre-pass. | What is the exact minimal algorithm that resolves `QF_MDO` and `disguised_factored_product` queries cleanly? |
| **Artifact 2B** | Machine-checked Lean 4 proof of Theorem 3 in `proofs/ShaperulesProofs/` (pure `Init`), cross-checked via `#print axioms`. | Can we extend the finite deciding-set theorem to `reshape` and `a*b == c*d` with zero added axioms? |
| **Artifact 3** | Prototype `QF_MDO` + factored-product solver (standalone Python/Z3 tactic and optional `_smt.py` tier), differentially verified against Z3 and Hypothesis/NumPy across all 761 benchmarked queries. | How many of the 511 hard queries (and 68 Z3 timeouts) does the structural solver decide, and at what latency? |
| **Artifact 4** | Extended `tests/deciding.py`, `tests/test_deciding.py`, and `proofs/Main.lean` (`shaperules_bounds`) covering `reshape` and multiplicative `broadcast`. | Does the Lean-verified deciding set close the ~3% undecided `broadcast` gap and prove `reshape` against NumPy? |
| **Artifact 5** | Standalone SMT-LIB2 benchmark package and head-to-head tactic RFC for upstream Z3 (framed around `QF_MDO` / multiplicative-order solving rather than undecidable Presburger+products). | Is the speed/completeness gain on the `.smt2` corpus strong enough to justify a C++ Z3 tactic contribution? |

## 5. How Artifact 1 Refined the Roadmap

Artifact 1's empirical numbers ([census-report.md](census-report.md)) immediately resolved two open design bets before writing a single line of solver code:

- **Drop bit-blasting as the primary tactic:** `z3_nla2bv_16` was 19x slower than `shaperules_simple` (median 1,005 ms on `hard/`), returned 0 `unsat`s, and only 4.7% of nonlinear queries (0 of the 68 Z3-hardest queries) even have finite-domain upper bounds. Moreover, `_LARGEST = 2**256` rejected 0 organic `unsat`s via `unsat_core()`.
- **Focus Artifact 2A + 3 on two concrete wins covering 67.9% of hard queries:** (1) a direct `QF_MDO` solver (covering 50.3% of all organic nonlinear queries, 83.3% of `chains`, 95.6% of `adapters`, and 177 hard queries including all 8 `QF_MDO` Z3 timeouts), and (2) a factored-product pre-pass recovering common monomials and bilinear factors from expanded `PolyForm`s (covering 170 hard queries, including 154 of 192 hard `Cyclic_NIA` queries from `chains`).

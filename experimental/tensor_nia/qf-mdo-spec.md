# Artifact 2A: Formal Specification and Soundness Proof for `QF_MDO` and the Factored-Product Pre-Pass

This document specifies the exact syntax, decision algorithm, soundness and completeness proofs, elementary small-model witness bound, and factored-product pre-pass for deciding `QF_MDO` and `disguised_factored_product` queries emitted by `shaperules._smt`. Every mathematical structure defined here is mirrored in the executable specification module [`qf_mdo_ir.py`](qf_mdo_ir.py) and tested in [`tests/test_qf_mdo_spec.py`](../../tests/test_qf_mdo_spec.py).

## 1. Exact Grammar and Semantics of `QF_MDO`

Variables $x_1, \dots, x_n$ range over non-negative integers $\mathbb{Z}_{\ge 0}$.

- **Monomial term:** $t ::= c \cdot \prod_{i=1}^n x_i^{e_i}$ with integer coefficient $c \in \mathbb{Z}_{\ge 0}$ and non-negative exponents $e_i \in \mathbb{Z}_{\ge 0}$ (with the empty product equal to $1$, so constants $c$ and single variables $x_i$ are monomial terms).
- **Atomic predicate:** Either a **product comparison** $t_1 \mathrel{\text{op}} t_2$ for $\text{op} \in \{=, \neq, <, \le, >, \ge\}$, or a **monomial constant divisibility** $d \mid t$ or $d \nmid t$ for a positive integer modulus $d \in \mathbb{Z}_{>0}$.
- **Formula:** Any quantifier-free Boolean combination ($\land, \lor, \neg$) of atomic predicates.

**Normalization from Z3 ASTs (from [`smt_classifier.py`](smt_classifier.py)):**

1. Inline all `_Env.split` product-splitting definitions `p:k == prod` so each product appears as a single monomial.
2. Push negations inward to negation normal form (NNF): relational operators flip (`not (a <= b)` becomes `a > b`), and negated divisibility `not (t % d == 0)` becomes $d \nmid t$.
3. Normalize every pure-variable polynomial difference $c_1 M_1 - c_2 M_2 + k \mathrel{\text{op}} 0$ with $c_1, c_2 > 0$: when $k = 0$, rewrite to $c_1 M_1 \mathrel{\text{op}} c_2 M_2$; when $k = 1$ and $\text{op} \in \{\le, >\}$, rewrite to $c_1 M_1 < c_2 M_2$ or $c_1 M_1 \ge c_2 M_2$; when $k = -1$ and $\text{op} \in \{\ge, <\}$, rewrite to $c_1 M_1 > c_2 M_2$ or $c_1 M_1 \le c_2 M_2$. This handles the exact $\pm 1$ strict-inequality encodings emitted by `shaperules.cases` (155 of the 177 hard `QF_MDO` queries in [census-report.md](census-report.md)).
4. Single-monomial comparisons $c M + k \mathrel{\text{op}} 0$ rewrite to $c M \mathrel{\text{op}} (-k)$ when $-k \ge 0$, or simplify immediately by non-negativity ($c M \ge 0$) when $-k < 0$.

For example, the `shaperules.layout` constraint `(<= (+ |v:n| (* (- 1) |v:w|)) (- 1))` normalizes to $1 \cdot n < 1 \cdot w$, and `(= (mod (* |v:a| |v:b|) 4) 0)` normalizes to $4 \mid (1 \cdot a b)$.

Because `QF_MDO` literals are closed under negation, any `QF_MDO` formula $\phi$ is equisatisfiable with a finite disjunction of conjunctions of literals (handled via DPLL(T) in Artifact 3). The remainder of this specification decides a **conjunction of `QF_MDO` literals** $\Phi$.

## 2. The Three-Tier `QF_MDO` Decision Algorithm

The algorithm is structured in four phases: deterministic zero/positivity propagation and zero-splitting (Phase 0), two fast Hilbert-basis-free decision tiers (Tiers 1 and 2) that decide almost every real `shaperules` query in under a millisecond, and an exact coupled solver (Tier 3) that guarantees completeness on every remaining `QF_MDO` conjunction.

```mermaid
flowchart TD
    In["Conjunction of QF_MDO literals over Z>=0"] --> P0["Phase 0: Zero/positivity propagation and zero-splitting"]
    P0 --> Pos["Positive conjunctive system over Z>0 (equalities, inequalities, prime-local div/nondiv)"]
    Pos --> T1["Tier 1: Exact rational-RHS log-LP relaxation on x"]
    T1 -- "Infeasible" --> U1["UNSAT (sound)"]
    T1 -- "Tight non-strict ineqs" --> Promote["Promote tight inequalities to equalities A and re-run"]
    T1 -- "Feasible" --> T2["Tier 2: Prime-exponent QF_LIA per p in P_const"]
    T2 -- "Any S_p empty" --> U2["UNSAT (sound)"]
    T2 -- "No order ineqs (pure Skolem)" --> Sk["Homogeneous QF_LIA for disequalities -> exact SAT / UNSAT"]
    T2 -- "Coupled order + equalities/div" --> T3["Tier 3: Hilbert basis G + minimal H_p + log-LP on m_j"]
    T3 -- "All branches infeasible" --> U3["UNSAT (sound)"]
    T3 -- "Bounded coords J_bdd non-empty" --> Branch["Branch finite m_j <= floor(e^U_j) and recurse"]
    T3 -- "All coords unbounded" --> Round["K-shifted coprime witness m_j == 1 mod M_j -> SAT (exact model)"]
```

### Phase 0: Deterministic Zero/Positivity Propagation and Zero-Splitting

Because $\log 0 = -\infty$ and $v_p(0) = +\infty$, positive variables must be separated from zero variables. Before branching, propagate forced signs to a fixed point:

- **Forced positive ($x_i \ge 1$):** Any variable occurring in a monomial $t = c \prod x_i^{e_i}$ with $c > 0$ that satisfies $t \ge k$ ($k \ge 1$), $t > k$ ($k \ge 0$), $t = k$ ($k \ge 1$), $t > t_2$ (since $t_2 \ge 0$), $t = t_2$ where $t_2$ is proven $\ge 1$, or $d \nmid t$ (since $d \mid 0$ always holds) is forced to $x_i \ge 1$.
- **Forced zero ($x_i = 0$):** Any variable satisfying $x_i = 0$, $x_i \le 0$, or $x_i < 1$ is forced to $0$. If $t = 0$ (with $c > 0$) and all variables in $t$ except $x_i$ are proven $\ge 1$, then $x_i = 0$ is forced.
- **Branching on remaining ambiguous variables:** For each remaining variable $x_i$ with unknown sign, split on $x_i = 0$ vs. $x_i \ge 1$. Substituting $x_i = 0$ collapses every monomial containing $x_i$ to $0$ and triggers another propagation round. On almost all `shaperules` layout/reshape queries, lower bounds (`>= 1` or `>= 2`) leave zero ambiguous variables.

On each surviving branch, every remaining variable satisfies $x_1, \dots, x_m \in \mathbb{Z}_{>0}$, every constant-only literal has been evaluated (pruning any false branch immediately), and every remaining literal takes one of four forms:

1. **Multiplicative equality:** $\prod_{i=1}^m x_i^{a_{ri}} = q_r$ ($r = 1, \dots, R$), with $a_{ri} \in \mathbb{Z}$ and $q_r \in \mathbb{Q}_{>0}$ (obtained from $c_1 \prod x_i^{e_i} = c_2 \prod x_i^{f_i}$ by setting $a_{ri} = e_i - f_i$ and $q_r = c_2 / c_1$).
2. **Multiplicative inequality:** $\prod_{i=1}^m x_i^{b_{ki}} \le \rho_k$ ($k \in I_{\le}$) or $\prod_{i=1}^m x_i^{b_{ki}} < \rho_k$ ($k \in I_{<}$), with $b_{ki} \in \mathbb{Z}$ and $\rho_k \in \mathbb{Q}_{>0}$ (including $x_i^{-1} \le 1$ for $x_i \ge 1$, $x_i^{-1} \le 1/L$ for $x_i \ge L$, and $x_i \le U$ for $x_i \le U$).
3. **Multiplicative disequality:** $\prod_{i=1}^m x_i^{d_{si}} \neq \tau_s$ ($s = 1, \dots, D_{\neq}$), which in Tier 3 splits into $(< \tau_s) \lor (> \tau_s)$, while Tier 2 can decide pure-Skolem disequalities directly without splitting.
4. **Prime-local divisibility and non-divisibility:** Factor every modulus $d = \prod_{p \mid d} p^{\delta_p}$:
   - Positive divisibility $d \mid c \prod x_i^{e_i}$ splits into a **conjunction** over all $p \mid d$ with $\delta_p > v_p(c)$: $\sum_{i=1}^m e_i v_p(x_i) \ge \delta_p - v_p(c)$.
   - Negative divisibility $d \nmid c \prod x_i^{e_i}$ splits into a **disjunction** over all $p \mid d$ with $\delta_p > v_p(c)$: $\bigvee_{p} \left(\sum_{i=1}^m e_i v_p(x_i) \le \delta_p - v_p(c) - 1\right)$ (and immediately fails if $\delta_p \le v_p(c)$ for every $p \mid d$).

After branching each composite non-divisibility onto one witness prime $p$, let $P_{\text{const}}$ be the finite set of all primes dividing any numerator or denominator of $q_r$ or appearing in any prime-local divisibility/non-divisibility literal, and let $P_{\text{upper}} \subseteq P_{\text{const}}$ be the subset carrying at least one upper bound $U_p v_p \le u_p$.

### Exact Arithmetic in $\Lambda_{\mathbb{Q}} = \text{span}_{\mathbb{Q}}\{\log p : p \text{ prime}\}$

Every logarithmic right-hand side $\log(N / M)$ with $N, M \in \mathbb{Z}_{>0}$ lies in the ordered $\mathbb{Q}$-vector space $\Lambda_{\mathbb{Q}}$ spanned by $\{\log p : p \text{ prime}\}$. Represent any element $\beta = \sum_{p \in S} e_p \log p \in \Lambda_{\mathbb{Q}}$ as a finite map `dict[int, Fraction]` from primes $p$ to nonzero rational coefficients $e_p$ (`LogRational` in [`qf_mdo_ir.py`](qf_mdo_ir.py)):

- **Addition and rational scaling:** Pointwise addition and scalar multiplication on the prime-exponent map.
- **Exact zero test:** By the Fundamental Theorem of Arithmetic, $\{\log p : p \text{ prime}\}$ is $\mathbb{Q}$-linearly independent, so $\beta = 0 \iff \forall p,\, e_p = 0$.
- **Exact sign test ($\beta \mathrel{\{<, =, >\}} 0$):** Let $D = \text{lcm}_{p \in S}(\text{denom}(e_p)) \in \mathbb{Z}_{>0}$ and $k_p = D \cdot e_p \in \mathbb{Z}$. Then $\beta > 0 \iff \prod_{k_p > 0} p^{k_p} > \prod_{k_p < 0} p^{-k_p}$ (exact big-integer comparison; zero floating-point rounding and zero Baker's theorem required).
- **Exact integer exponential bounds:** For $\beta = \frac{1}{D}\log(N / Q) \ge 0$, $\lfloor e^\beta \rfloor$ is the largest integer $u \ge 1$ with $u^D Q \le N$, and $\lceil e^\beta \rceil$ is the smallest integer $u \ge 1$ with $u^D Q \ge N$, both computed exactly by integer binary search.

For example, comparing $\frac{1}{2}\log 2$ and $\frac{1}{3}\log 3$ forms $\beta = \frac{1}{2}\log 2 - \frac{1}{3}\log 3$ with $D = 6$, $k_2 = 3, k_3 = -2$, and checks $2^3 = 8 < 9 = 3^2$, proving $\frac{1}{2}\log 2 < \frac{1}{3}\log 3$ exactly.

### Tier 1: Fast Direct Log-LP Relaxation (No Hilbert Basis)

Set $u_i = \log x_i \ge 0$ and solve the exact linear program over $\Lambda_{\mathbb{Q}}$:

$$A u = \log \vec{q}, \qquad B_{\le} u \le \log \vec{\rho}_{\le}, \qquad B_{<} u < \log \vec{\rho}_{<}, \qquad u \ge 0.$$

Feasibility of mixed strict and non-strict inequalities is decided exactly by maximizing a slack variable $\delta \in [0, 1]$ under $B_{<} u + \delta \log 2 \le \log \vec{\rho}_{<}$ (feasible iff $\delta^* > 0$).

- If infeasible, return **`UNSAT`** immediately.
- For each non-strict inequality $b_k \cdot u \le \log \rho_k$ (and each $u_i \ge 0$) with $b_k$ not in the row space of $A$, check whether $\max (\log \rho_k - b_k \cdot u) = 0$. If so, the inequality is **implicitly tight** across the entire feasible region: promote $\prod_i x_i^{b_{ki}} = \rho_k$ into $A$ (strictly increasing $\text{rank}(A)$ and decreasing the affine dimension) and repeat Tier 1.

### Tier 2: Prime-Exponent `QF_LIA` Feasibility and Pure-Skolem Fast Path

For each prime $p \in P_{\text{const}}$, form the prime-local linear Diophantine system over $v_p \in \mathbb{N}^m$:

$$S_p \;=\; \left\{\, v \in \mathbb{N}^m \;\middle|\; A v = v_p(\vec{q}),\; L_p v \ge \ell_p,\; U_p v \le u_p \,\right\}.$$

- Check satisfiability of each $S_p$ via `QF_LIA` (decidable). If **any** $S_p = \emptyset$, return **`UNSAT`** immediately.
- **Pure-Skolem fast path:** If the branch has no nontrivial ordering inequalities (only equalities, divisibilities/non-divisibilities, $x_i \ge 1$, and disequalities $\prod x_i^{d_{si}} \neq \tau_s$), decide each disequality $s$ directly in `QF_LIA`:
  - Either some $p \in P_{\text{const}}$ admits a witness $v_p \in S_p$ with $d_s \cdot v_p \neq v_p(\tau_s)$ (meaning $\tau_s$ already differs at a prime in $P_{\text{const}}$), OR
  - There is a homogeneous witness $w_s \in \ker_{\mathbb{N}}(A)$ with $d_s \cdot w_s \neq 0$ (which we assign to a fresh prime $p_s \notin P_{\text{const}}$; note $p_s \notin P_{\text{upper}}$ so $U_p$ imposes no restriction on $p_s$!).
  - Because distinct disequalities can use distinct fresh primes $p_1, \dots, p_{D_{\neq}} \notin P_{\text{const}}$ (or witness at $p \in P_{\text{const}}$ when $v_p(\tau_s) \neq 0$ is already forced), the pure-Skolem branch is **`SAT` if and only if** every $S_p$ is non-empty and every disequality $s$ has either a $P_{\text{const}}$-witness or a homogeneous witness (choosing one shared $v_p \in S_p$ satisfying all $P_{\text{const}}$-only disequalities simultaneously via a single `QF_LIA` check per $p \in P_{\text{const}}$). Notice that the exponent-space witness never materializes giant integers like $2^{196{,}418}$.

### Tier 3: Coupled Exact Decision Procedure (Hilbert Basis + Log-LP + Rounding)

Tier 3 runs only when Tiers 1 and 2 are feasible and nontrivial ordering inequalities remain. First split each disequality $t_1 \neq t_2$ into $(t_1 < t_2) \lor (t_1 > t_2)$.

1. **Compute the minimal generators:**
   - Compute the finite Hilbert basis $G = \{g_1, \dots, g_s\} \subset \ker_{\mathbb{N}}(A) \setminus \{0\}$ of $\ker_{\mathbb{N}}(A)$. (Special fast path: for a single bipartite reshape equality $\prod_{i=1}^p x_i = \prod_{j=1}^q y_j$, $G$ is the closed-form $p \times q$ elementary matrix basis $E_{ij}$ of size $s = p q$.)
   - For each $p \in P_{\text{const}}$, compute the finite set $H_p \subset S_p$ of componentwise-minimal solutions to $S_p$.
   - For each $p \in P_{\text{upper}}$, let $F_p = \{i : \text{some row of } U_p \text{ has } (U_p)_{li} > 0\}$. For each generator $g_j \in G$, define its forbidden modulus $M_j = \prod \{p \in P_{\text{upper}} : \text{supp}(g_j) \cap F_p \neq \emptyset\}$ (with empty product $M_j = 1$).
2. **Enumerate base solutions $\vec{x}^{(0)} = \prod_{p \in P_{\text{const}}} p^{h_p}$** for $(h_p)_{p \in P_{\text{const}}} \in \prod_{p \in P_{\text{const}}} H_p$. If $s = 0$, directly check all inequalities on $\vec{x}^{(0)}$ and return `SAT` if any passes, else `UNSAT`.
3. **Substitute the parametrization** $x_i = x_i^{(0)} \prod_{j=1}^s m_j^{(g_j)_i}$ into every inequality, obtaining the linear system $P_\lambda = \{\, \lambda \in \mathbb{R}_{\ge 0}^s \mid \alpha_k \cdot \lambda \le \log r_k\ (k \in I_{\le}),\; \alpha_k \cdot \lambda < \log r_k\ (k \in I_{<}) \,\}$ over $\lambda_j = \log m_j \ge 0$, where $\alpha_{kj} = \sum_{i=1}^m b_{ki} (g_j)_i \in \mathbb{Z}$ and $r_k = \rho_k \prod_{i=1}^m (x_i^{(0)})^{-b_{ki}} \in \mathbb{Q}_{>0}$. Drop trivial tautologies ($\alpha_k = 0$ with $r_k \ge 1$ for $\le$ or $r_k > 1$ for $<$) and prune trivial contradictions ($\alpha_k = 0$ failing the constant test).
4. **Check feasibility and promote tight faces:**
   - Test feasibility of $P_\lambda$ via exact $\Lambda_{\mathbb{Q}}$-LP. If infeasible, prune this $\vec{x}^{(0)}$ branch.
   - Check every remaining non-strict inequality $k \in I_{\le}$ (and every coordinate lower bound $\lambda_j \ge 0$) for implicit tightness across $P_\lambda$. If any non-trivial inequality $\alpha_k \cdot \lambda = \log r_k$ is tight everywhere on $P_\lambda$, fold the corresponding multiplicative equality $\prod_j m_j^{\alpha_{kj}} = r_k$ (or $m_j = 1$ when $\lambda_j = 0$) into the equality matrix and recurse on the strictly lower-dimensional system.
5. **Partition coordinates into bounded $J_{\text{bdd}}$ and unbounded $J_{\text{unb}}$:**
   - For each $j \in \{1, \dots, s\}$, maximize $\lambda_j$ over $\overline{P}_\lambda$ via exact $\Lambda_{\mathbb{Q}}$-LP.
   - If $\lambda_j$ has a finite maximum $U_j \in \Lambda_{\mathbb{Q}}$, put $j \in J_{\text{bdd}}$ with exact integer upper bound $\overline{m}_j = \lfloor e^{U_j} \rfloor$.
   - Otherwise, put $j \in J_{\text{unb}}$ and extract an integer recession ray $r^{(j)} \in \mathbb{Z}_{\ge 0}^s$ with $\alpha \cdot r^{(j)} \le 0$ and $r^{(j)}_j \ge 1$.
6. **Branch bounded coordinates:** If $J_{\text{bdd}} \neq \emptyset$, branch on the finitely many integer assignments $m_j \in \{1, \dots, \overline{m}_j\}$ satisfying $\gcd(m_j, M_j) = 1$ for all $j \in J_{\text{bdd}}$, substitute those constants into the remaining inequalities, and recurse on the strictly smaller variable set $J_{\text{unb}}$ (repeating Steps 3–6).
7. **Construct an exact integer witness on unbounded coordinates:** Once $J_{\text{bdd}} = \emptyset$ and no non-strict inequality is implicitly tight:
   - By convexity, average one strictly satisfying point per remaining inequality and per coordinate $\lambda_j > 0$ to obtain a single strictly interior rational-log point $\lambda^* = (\lambda^*_1, \dots, \lambda^*_s) \in \Lambda_{\mathbb{Q}}^s$ with $\lambda^*_j = \frac{1}{d'_j} \log(N_j / Q_j) > 0$ ($N_j > Q_j \in \mathbb{Z}_{>0}$, $d'_j \in \mathbb{Z}_{>0}$) and positive slack $\epsilon_k = \log r_k - \alpha_k \cdot \lambda^* = \frac{1}{d_k} \log(A_k / B_k) > 0$ ($A_k > B_k \in \mathbb{Z}_{>0}$, $d_k \in \mathbb{Z}_{>0}$) for every $k \in I_{\le} \cup I_{<}$.
   - Set $r = \sum_{j=1}^s r^{(j)} \in \mathbb{Z}_{>0}^s$ (so $r_j \ge 1$ for every $j$ and $\alpha_k \cdot r \le 0$ for every $k$).
   - Compute the positive-coefficient modulus weight $W = \max_k \sum_{j:\, \alpha_{kj} > 0} \alpha_{kj} M_j$ and the elementary shift factor $K = \max(1,\; W \cdot \max_k (d_k (B_k + 1))) \in \mathbb{Z}_{>0}$.
   - For each $j \in \{1, \dots, s\}$, compute $u_j = \lceil K^{r_j} (N_j / Q_j)^{1/d'_j} \rceil$ by exact integer $d'_j$-th root binary search, and let $m_j$ be the unique integer in $[u_j,\, u_j + M_j - 1]$ satisfying $m_j \equiv 1 \pmod{M_j}$ (so $m_j = u_j$ when $M_j = 1$).
   - Return **`SAT`** with witness $x_i = x_i^{(0)} \prod_{j=1}^s m_j^{(g_j)_i}$.

## 3. Soundness, Completeness, Termination, and Small-Model Bound Proofs

### Lemma 3.1 (Exact Prime-Exponent Parametrization)

Let $\Phi_{\text{eq,div}}^+$ be the equality and prime-local divisibility/non-divisibility constraints of a positive conjunctive branch over $x_1, \dots, x_m \in \mathbb{Z}_{>0}$. A vector $\vec{x} \in \mathbb{Z}_{>0}^m$ satisfies $\Phi_{\text{eq,div}}^+$ if and only if there exist $(h_p)_{p \in P_{\text{const}}} \in \prod_{p \in P_{\text{const}}} H_p$ and integers $m_1, \dots, m_s \in \mathbb{Z}_{>0}$ with $\gcd(m_j, M_j) = 1$ such that $x_i = \left(\prod_{p \in P_{\text{const}}} p^{(h_p)_i}\right) \prod_{j=1}^s m_j^{(g_j)_i}$ for all $i$.

*Proof.* ($\Leftarrow$) For any prime $p \notin P_{\text{const}}$, $v_p(\vec{x}) = \sum_{j=1}^s v_p(m_j) g_j \in \ker_{\mathbb{N}}(A)$, so $A v_p(\vec{x}) = 0 = v_p(\vec{q})$. For any prime $p \in P_{\text{const}}$, $v_p(\vec{x}) = h_p + \sum_{j=1}^s v_p(m_j) g_j$. Whenever $p \mid M_j$, the coprimality condition $\gcd(m_j, M_j) = 1$ forces $v_p(m_j) = 0$. Whenever $p \nmid M_j$, by definition of $M_j$ we have $\text{supp}(g_j) \cap F_p = \emptyset$, so $U_p g_j = 0$, $L_p g_j \ge 0$ (since $L_p, g_j \ge 0$), and $A g_j = 0$; hence $g_j \in \text{rec}_{\mathbb{N}}(S_p)$. Because $h_p \in S_p$, it follows that $v_p(\vec{x}) \in S_p$.

($\Rightarrow$) Conversely, suppose $\vec{x} \in \mathbb{Z}_{>0}^m$ satisfies $\Phi_{\text{eq,div}}^+$. For each $p \in P_{\text{const}}$, $v_p(\vec{x}) \in S_p$, so by the integer Minkowski–Weyl theorem (Pottier 1991; Schrijver Theorem 16.4) $v_p(\vec{x}) = h_p + w_p$ for some $h_p \in H_p$ and $w_p \in \text{rec}_{\mathbb{N}}(S_p) \subseteq \ker_{\mathbb{N}}(A)$. Write $w_p = \sum_{j=1}^s c_{p,j} g_j$ with $c_{p,j} \in \mathbb{N}$. Because $U_p$ and every $g_j$ are entrywise non-negative, $U_p w_p = 0$ implies $\text{supp}(w_p) \cap F_p = \emptyset$, hence $c_{p,j} = 0$ for every $j$ with $p \mid M_j$. For each $p \notin P_{\text{const}}$, $v_p(\vec{x}) \in \ker_{\mathbb{N}}(A)$, so $v_p(\vec{x}) = \sum_{j=1}^s c_{p,j} g_j$ with $c_{p,j} \in \mathbb{N}$ (only finitely many nonzero). Setting $m_j = \prod_{\text{all } p} p^{c_{p,j}} \in \mathbb{Z}_{>0}$ gives $\gcd(m_j, M_j) = 1$ and matches $v_p(x_i)$ at every prime $p$, so $x_i = x_i^{(0)} \prod_j m_j^{(g_j)_i}$ by unique prime factorization. $\square$

### Lemma 3.2 (Exact Coprime-Residue Rounding)

Under the hypotheses of Tier 3 Step 7 (strictly interior $\lambda^* \in \Lambda_{\mathbb{Q}}^s$ with $\lambda^*_j = \frac{1}{d'_j}\log(N_j/Q_j) > 0$, recession ray $r \in \mathbb{Z}_{>0}^s$ with $\alpha_k \cdot r \le 0$, and positive slacks $\epsilon_k = \frac{1}{d_k}\log(A_k/B_k) > 0$), the integers $m_j$ constructed in Step 7 satisfy $\gcd(m_j, M_j) = 1$, $m_j \ge 2$, and $\alpha_k \cdot \log \vec{m} < \log r_k$ for every $k \in I_{\le} \cup I_{<}$.

*Proof.* Set $y_j = K^{r_j} (N_j / Q_j)^{1/d'_j}$. Since $N_j > Q_j \ge 1$ and $r_j \ge 1$, we have $y_j > K^{r_j} \ge K \ge 1$, so $u_j = \lceil y_j \rceil \ge 2$. Any $M_j$ consecutive integers contain a unique representative $m_j \equiv 1 \pmod{M_j}$, which satisfies $\gcd(m_j, M_j) = 1$, $m_j \ge u_j \ge 2$, and $0 \le m_j - y_j < M_j$. Dividing by $y_j$ and using $\log(1 + t) \le t$ for $t \ge 0$ gives:

$$0 \;\le\; \log m_j - \log y_j \;=\; \log\!\left(1 + \frac{m_j - y_j}{y_j}\right) \;<\; \frac{M_j}{y_j} \;<\; \frac{M_j}{K}.$$

Note that $\log y_j = \lambda^*_j + r_j \log K$. For every inequality $k$, using $\alpha_k \cdot r \le 0$, $\log K \ge 0$, and $\alpha_{kj}(\log m_j - \log y_j) \le 0$ whenever $\alpha_{kj} \le 0$:

$$\alpha_k \cdot \log \vec{m} \;=\; \alpha_k \cdot \lambda^* + (\log K)(\alpha_k \cdot r) + \sum_{j=1}^s \alpha_{kj}(\log m_j - \log y_j) \;\le\; \alpha_k \cdot \lambda^* + \sum_{j:\, \alpha_{kj} > 0} \alpha_{kj} (\log m_j - \log y_j).$$

If $W = 0$ (no positive $\alpha_{kj}$), then $\alpha_k \cdot \log \vec{m} \le \alpha_k \cdot \lambda^* < \log r_k$ immediately. Otherwise, the strict bound on $\log m_j - \log y_j$ yields:

$$\sum_{j:\, \alpha_{kj} > 0} \alpha_{kj} (\log m_j - \log y_j) \;<\; \frac{W}{K} \;\le\; \frac{1}{\max_\ell (d_\ell (B_\ell + 1))} \;\le\; \frac{1}{d_k (B_k + 1)}.$$

Because $A_k \ge B_k + 1$ and $\log(1 + t) \ge \frac{t}{1 + t}$ for all $t > 0$, we have $\epsilon_k = \frac{1}{d_k}\log(A_k / B_k) \ge \frac{1}{d_k}\log(1 + 1/B_k) \ge \frac{1}{d_k(B_k + 1)}$. Therefore $\alpha_k \cdot \log \vec{m} < \alpha_k \cdot \lambda^* + \epsilon_k = \log r_k$. $\square$

### Theorem 3.3 (Soundness, Completeness, Termination, and Elementary Small-Model Bound)

For every `QF_MDO` formula $\phi$, the 3-tier decision procedure terminates and returns `SAT` if and only if $\phi$ has a satisfying assignment in $\mathbb{Z}_{\ge 0}^n$. Moreover, every satisfiable `QF_MDO` formula has a satisfying assignment whose coordinates are bounded above by an explicit elementary computable function $B(\phi)$.

*Proof.* **Soundness:** Every `SAT` returned by Tier 2 (exponent-space witness) or Tier 3 (by Lemmas 3.1 and 3.2) exhibits an explicit assignment satisfying every literal of one disjunct of $\phi$. Every `UNSAT` prune is sound: zero-splitting and composite non-divisibility branching are exact case splits; any integer solution satisfies the real log-LP relaxation (Tier 1), every prime-local system $S_p$ (Tier 2), every implicitly tight face equality, and every finite upper bound $\overline{m}_j = \lfloor e^{U_j} \rfloor$ on bounded coordinates $J_{\text{bdd}}$.

**Completeness:** Suppose $\sigma \in \mathbb{Z}_{\ge 0}^n$ satisfies $\phi$. Then $\sigma$ satisfies at least one DNF disjunct, one zero-split branch, one witness-prime choice per composite non-divisibility, and one ordering branch per disequality. On that branch, Tier 1 and Tier 2 are feasible (witnessed by $\log \sigma$ and $v_p(\sigma)$). By Lemma 3.1, $\sigma$ corresponds to some base point $\vec{x}^{(0)} \in \prod H_p$ and coprime integers $\vec{m}$, so $P_\lambda$ is feasible at $\log \vec{m}$, every implicitly tight face holds at $\vec{m}$, and every bounded coordinate satisfies $m_j \le \overline{m}_j$. Hence the recursive branch matching $\sigma|_{J_{\text{bdd}}}$ reaches Step 7 with $P_\lambda$ non-empty and strictly interior, where Lemma 3.2 constructs a valid witness and returns `SAT`.

**Termination:** Each formula has finitely many DNF disjuncts, at most $2^n$ zero-splits, and finitely many composite non-divisibility prime choices. Within Tier 3, $H_p$ and $G$ are finite, every tight-face promotion strictly decreases $\dim(P_\lambda) \le s$ (because tautologies with $\alpha_k = 0$ are dropped beforehand), and every bounded-coordinate step strictly decreases the number of free coordinates $s$ with finitely many values $1 \le m_j \le \overline{m}_j$ per coordinate. Thus the recursion tree is finite.

**Elementary small-model bound $B(\phi)$:** By Pottier (1991) and Papadimitriou (1981), every element of $H_p$ and $G$ has $\ell_1$-norm bounded singly exponentially in the bit-size of $(A, L_p, U_p, v_p(\vec{q}))$. At each recursion level (depth $\le s$), every vertex of $P_\lambda$ is determined by Cramer's rule on an $s \times s$ submatrix of $\alpha$, bounding $d'_j$, $d_k$, $\log N_j$, $\log Q_j$, $\log B_k$, and $\overline{m}_j$ by elementary functions of the matrix minors and input constants. Substituting into $K \le W \cdot \max_k (d_k (B_k + 1))$ and $m_j \le u_j + M_j$ gives an explicit elementary computable upper bound $B(\phi)$ on $\max_i x_i$. $\square$

## 4. Factored-Product Pre-Pass Specification

In Artifact 1 ([census-report.md](census-report.md)), **170 of the 511 hard queries** (including **154 of 192 hard `Cyclic_NIA` queries**) are `disguised_factored_product` formulas created when `shaperules.forms.PolyForm` distributes products of linear/floor factors into signed sums. The pre-pass recovers those products before SMT solving.

### 4.1 Certified Polynomial Factorization Rules (`factor_polynomial`)

Given a canonical polynomial $P = \sum_k c_k M_k$ (over `Atom = VarAtom | FloorAtom | ModAtom`), apply three exact, polynomial-time algebraic factorizations over $\mathbb{Z}[\text{Atoms}]$:

- **Rule F1 (Integer content and monomial GCD extraction):** Extract $g = \gcd_k(|c_k|)$ (taking the sign of the leading term) and the common monomial $M_{\text{gcd}} = \prod_a a^{\min_k \text{mult}_a(M_k)}$, writing $P = g \cdot M_{\text{gcd}} \cdot Q$.
  - *Example:* $2 a^2 x y + 2 a b x y = 2 a x y \cdot (a + b)$.
- **Rule F2 (Exact 2-atom bilinear factorization):** If $Q$ has four terms $a u v + b u + c v + d$ over two distinct atoms $(u, v)$ with $a \neq 0$, $d \neq 0$, and $a d = b c$, let $g_1 = \gcd(|a|, |b|) > 0$, $\alpha = a / g_1$, $\beta = b / g_1$. Since $\gcd(|\alpha|, |\beta|) = 1$ and $\alpha d = \beta c$, Euclid's Lemma guarantees exact integer division $k = c / \alpha = d / \beta \in \mathbb{Z}$, yielding the exact factorization $Q = (g_1 u + k)(\alpha v + \beta)$.
  - *Example:* $B C + B C q_H q_W - B C q_H - B C q_W = B C \cdot (q_H - 1)(q_W - 1)$.
- **Rule F3 (Degree-2 symmetric difference factorization):** If $Q = c_2 u^2 + c_1 u - c_2 v^2 - c_1 v$ for two distinct atoms $(u, v)$ and $c_2 \neq 0$, factor $Q = (u - v)(c_2 u + c_2 v + c_1)$.
  - *Example:* $b m^2 + b m - b n^2 - b n = b \cdot (m - n)(m + n + 1)$.

Every rule satisfies the exact polynomial identity $\text{expand}(\text{factor\_polynomial}(P)) = P$ over $\mathbb{Z}[\text{Atoms}]$, checked directly in [`qf_mdo_ir.py`](qf_mdo_ir.py). For a comparison $L - R \mathrel{\text{op}} 0$, factor both the whole polynomial $L - R$ (and $L - R \mp 1$ for strict inequalities against $1$) and its positive-vs-negative split $P_+ \mathrel{\text{op}} P_-$.

### 4.2 Canonical Factor Lifting and Sound `QF_MDO` Over-Approximation

Let $\mathcal{L}$ be the set of distinct non-monomial linear factors $L$ extracted across all nonlinear atoms of a query $\Phi$. Assign **one canonical fresh integer variable $f_L$ per distinct $L \in \mathcal{L}$** (sharing $f_L$ across every atom where $L$ appears, such as `a + b` occurring in three atoms of `09_cyclic_nia_2b1832cc90.smt2`).

1. **Zero-product cancellation (exact):** Whenever an equality atom factors as $g \cdot \prod_{r} F_r = 0$ ($g \neq 0$), rewrite it to $\bigvee_r (F_r = 0)$. If the linear/floor context proves $F_r \neq 0$ for every factor (for example $b \ge 1$, $m \neq n$, and $m + n + 1 \ge 1$), return **`UNSAT`** immediately.
2. **Sound implied `QF_MDO` constraints on $f_L$ (Dominance Lemma):** For each lifted linear factor $L = \sum_{i=1}^t c_i a_i + c_0$:
   - **Lower bound:** Query the linear/floor subset $\Phi_{\text{LIA}}$ (via cheap interval bounds or `QF_LIA`) for a proven lower bound $\ell_L \in \mathbb{Z}_{\ge 0}$ with $\Phi_{\text{LIA}} \models L \ge \ell_L$. Only lift $L$ into the `QF_MDO` abstraction when $\ell_L \ge 0$ is proven (so $f_L \in \mathbb{Z}_{\ge 0}$ is sound), asserting $f_L \ge \ell_L$.
   - **Positive-sum dominance:** Whenever every $c_i > 0$, $c_0 \ge 0$, and every $a_i$ is a plain variable $v_i \in \mathbb{Z}_{\ge 0}$:
     - assert $f_L \ge c_i v_i$ for every $i = 1, \dots, t$;
     - assert the **strict** inequality $f_L > c_i v_i$ whenever $c_0 \ge 1$ OR some $v_j$ ($j \neq i$) is proven $\ge 1$ under $\Phi_{\text{LIA}}$;
     - assert $d \mid f_L$ whenever $d \mid c_0$ and $d \mid c_i v_i$ for every $i$.
3. **Decision rule (Sound Abstraction + Exact Fallback):** Form the pure `QF_MDO` formula $\Phi_{\text{abs}}$ consisting of all `QF_MDO` atoms of $\Phi$ (after replacing each lifted $L$ by $f_L$), plus the sound implied `QF_MDO` constraints on each $f_L$ above:
   - **Sound `UNSAT`:** If the `QF_MDO` solver proves $\Phi_{\text{abs}}$ is `UNSAT`, then $\Phi$ is **`UNSAT`** (Theorem 4.1).
   - **Sound `SAT`:** If the `QF_MDO` solver returns a model $\tau \models \Phi_{\text{abs}}$ and evaluating the original formula $\Phi$ at $\sigma = \tau|_V$ succeeds ($\sigma \models \Phi$), then $\Phi$ is **`SAT`**.
   - **Equisatisfiable fallback:** Otherwise, pass the equisatisfiable factored formula $\Phi_{\text{fac}} \land \bigwedge_{L \in \mathcal{L}} (f_L = L)$ to Z3.

### Theorem 4.1 (Soundness of Factored-Product `QF_MDO` Abstraction)

If $\Phi_{\text{abs}}$ is unsatisfiable over $\mathbb{Z}_{\ge 0}$, then $\Phi$ is unsatisfiable over $\mathbb{Z}_{\ge 0}$.

*Proof.* Suppose $\sigma: V \to \mathbb{Z}_{\ge 0}$ satisfies $\Phi$. Then $\sigma$ satisfies $\Phi_{\text{LIA}}$, so for every lifted factor $L \in \mathcal{L}$, $\sigma(L) \ge \ell_L \ge 0$. Define the extended assignment $\tilde{\sigma}$ on $V \cup \{f_L : L \in \mathcal{L}\}$ by $\tilde{\sigma}(v) = \sigma(v)$ and $\tilde{\sigma}(f_L) = \sigma(L) \in \mathbb{Z}_{\ge 0}$. Because every factorization rule preserves polynomial identity over $\mathbb{Z}$, each factored atom evaluates identically under $\tilde{\sigma}$ and $\sigma$. Every positive-sum dominance inequality holds because $\sigma(v_j) \ge 0$ (and $\ge 1$ when strictness is asserted), and divisibility holds by linearity of $d \mid \cdot$. Hence $\tilde{\sigma} \models \Phi_{\text{abs}}$, contradicting unsatisfiability of $\Phi_{\text{abs}}$. $\square$

## 5. Worked Traces on Real Artifact 1 `.smt2` Queries

1. **26-equation multiplicative Fibonacci chain ([`01_qf_mdo_b44d688757.smt2`](benchmarks/queries/z3_timeouts/01_qf_mdo_b44d688757.smt2), all 4 Z3 tactics fail):**
   - Phase 0 propagates $x_3 \ge 1 \implies x_4, \dots, x_{27} \ge 1 \implies x_0, x_1, x_2 \ge 1$ (zero ambiguous variables; 1 branch).
   - No ordering inequalities besides $x_i \ge 1$, and one disequality $x_1 \neq 1$. $P_{\text{const}} = \emptyset$.
   - Tier 2 (pure-Skolem fast path) asks `QF_LIA` for $w \in \mathbb{N}^{28}$ with $w_k = w_{k+1} + w_{k+2}$ ($k = 0 \dots 25$) and $w_1 \neq 0$, finding $w_{27} = 0, w_{26} = 1, w_k = F_{26-k}$ in < 0.1 ms $\implies$ **`SAT`** without ever materializing $2^{196{,}418}$.
2. **Prime-parity and divisibility `UNSAT` ([`24_qf_mdo_12ae8366b9.smt2`](benchmarks/queries/z3_timeouts/24_qf_mdo_12ae8366b9.smt2) and [`52_qf_mdo_a1f7229d35.smt2`](benchmarks/queries/z3_timeouts/52_qf_mdo_a1f7229d35.smt2), `z3_default` & `z3_qfnia` time out):**
   - On `a*b == c*d, 4|a, 4|b, 4∤c, 8∤d, c >= 1, d >= 1`: Phase 0 proves all four variables positive ($c, d \ge 1 \implies a, b \ge 1$). $P_{\text{const}} = \{2\}$. Tier 2 forms $S_2$: $v_2(a) + v_2(b) = v_2(c) + v_2(d)$ with $v_2(a) \ge 2, v_2(b) \ge 2, v_2(c) \le 1, v_2(d) \le 2$, forcing $4 \le 3$ $\implies$ **`UNSAT`**.
   - On `x*x == 2*y*y, y >= 1`: Phase 0 proves $x \ge 1$. $P_{\text{const}} = \{2\}$. Tier 2 forms $S_2$: $2 v_2(x) - 2 v_2(y) = 1$ over $\mathbb{N}$ $\implies$ **`UNSAT`**.
3. **Layout reshape power-order contradiction ([`03_qf_mdo_737b96d238.smt2`](benchmarks/queries/representative/03_qf_mdo_737b96d238.smt2), `shaperules` `_all_alike` returned `unknown` in 64.7 ms):**
   - Phase 0 normalizes `n - w <= -1` to $n < w$ and sees $n, w \ge 2, \text{other} \ge 1$.
   - Tier 1 log-LP asserts $4 u_n - 4 u_w = 0$ and $u_n - u_w < 0$, which is immediately infeasible $\implies$ **`UNSAT`**.
4. **Expanded products with shared sum factor `a + b` ([`09_cyclic_nia_2b1832cc90.smt2`](benchmarks/queries/representative/09_cyclic_nia_2b1832cc90.smt2) and [`10_cyclic_nia_e799504868.smt2`](benchmarks/queries/representative/10_cyclic_nia_e799504868.smt2), `shaperules` returned `unknown`):**
   - On `09_cyclic_nia_2b1832cc90`: Rule F1 factors `2*a*b*x*y + 2*a^2*x*y == a*b*c^2` to `2*a*x*y*(a+b) == a*b*c^2` and `c - a*y - b*y >= 1` to `y*(a+b) < c`. Canonical lifting introduces $f_{a+b} \ge 4$. Tier 1 log-LP combines $x = c$, $b \ge 2$, and $\log 2 + u_a + u_x + u_y + u_{f} = u_a + u_b + 2 u_c$ to derive $u_y + u_f = u_b + u_c - \log 2 \ge u_c$, contradicting $u_y + u_f < u_c$ $\implies$ **`UNSAT`**.
   - On `10_cyclic_nia_e799504868`: Rule F1 factors `2*a*x*y*(a+b) == a*b*c^2`, Dominance Lemma adds $f_{a+b} > b$ (since $a \ge 2$), and combining with $2 a x = c$ gives $u_y + u_f = u_a + u_b + u_c \implies u_y < u_a + u_c$, contradicting $y > a c$ $\implies$ **`UNSAT`**.
5. **Bilinear floor product and symmetric quadratic difference ([`01_mixed_poly_single_nl_c0a016f57a.smt2`](benchmarks/queries/representative/01_mixed_poly_single_nl_c0a016f57a.smt2) and [`22_mixed_poly_single_nl_6aab37de24.smt2`](benchmarks/queries/representative/22_mixed_poly_single_nl_6aab37de24.smt2), `shaperules` returned `unknown` in 126 ms and 245 ms):**
   - On `01_mixed_poly_single_nl_c0a016f57a`: Rules F1 + F2 factor $B C + B C q_H q_W - B C q_H - B C q_W < 1$ to $B C (q_H - 1)(q_W - 1) < 1$. From $H, W \ge 4$, `QF_LIA` proves $q_H - 1 \ge 1, q_W - 1 \ge 1$, so lifting $f_H, f_W \ge 1$ alongside $B, C \ge 2$ yields $B C f_H f_W \ge 4 > 1$ in Tier 1 $\implies$ **`UNSAT`**.
   - On `22_mixed_poly_single_nl_6aab37de24`: Rules F1 + F3 factor $b m^2 + b m - b n^2 - b n = 0$ to $b (m - n)(m + n + 1) = 0$. Zero-product cancellation checks $b \ge 1$, $m \neq n$, and $m + n + 1 \ge 1$ $\implies$ **`UNSAT`**.

## 6. Handoff Contract to Artifact 3

Artifact 3 implements the prototype solver directly against the IR and verifier types in [`qf_mdo_ir.py`](qf_mdo_ir.py):

- **Input:** Any Z3 assertion list accepted by `lower_to_mdo_ir` (pure `QF_MDO`) or polynomials factored via `factor_polynomial` and lifted with `dominance_constraints_for_factor` (factored-product pre-pass over mixed nonlinear polynomials).
- **Required verification invariants:** Every `SAT` witness returned by Artifact 3 must pass exact Python/Z3 substitution verification on the original assertions; every `UNSAT` verdict must match stock Z3 (`z3_default`/`z3_qfnia`) with zero soundness conflicts across all 761 benchmarked Artifact 1 queries and Hypothesis property tests.
- **Target acceptance criteria:** Resolve 100% of the 177 hard `QF_MDO` queries (including all 8 `QF_MDO` queries where Z3 5.5.0 timed out) and measure exact resolution rates and latency gains across the 170 hard `disguised_factored_product` queries.

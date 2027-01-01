# Artifact 2A: Formal Specification and Soundness Proof for `QF_MDO` and the Factored-Product Pre-Pass

This document specifies the exact syntax, decision algorithm, soundness and completeness proofs, computable small-model bound, and factored-product pre-pass for deciding `QF_MDO` and `disguised_factored_product` queries emitted by `shaperules._smt`. The executable module [`qf_mdo_ir.py`](qf_mdo_ir.py) (tested in [`tests/test_qf_mdo_spec.py`](../../tests/test_qf_mdo_spec.py)) implements `QF_MDO` AST lowering and normalization, Phase 0 zero/positivity propagation (it lists the variables whose sign stays open and does not split on them), prime-power divisibility decomposition, exact $\Lambda_{\mathbb{Q}}$ arithmetic (`LogRational`), certified polynomial factorization (Rules F1–F3) with Dominance Lemma constraints, and Lemma 3.2 coprime-residue witness rounding. The solver of Section 6 ([`qf_mdo_solver.py`](qf_mdo_solver.py) and [`factored_product_solver.py`](factored_product_solver.py)) implements the rest: exact $\Lambda_{\mathbb{Q}}$-LP solving and tight-face promotion (Tier 1), the prime-exponent systems $S_p$ and the pure-Skolem disequality check (Tier 2), the Hilbert basis $G$, the minimal base sets $H_p$ and the search of Tier 3 (Lemma 3.1 and Theorem 3.3), and the factored-product pre-pass. The proofs are on paper and not machine-checked.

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

Because `QF_MDO` literals are closed under negation, any `QF_MDO` formula $\phi$ is equisatisfiable with a finite disjunction of conjunctions of literals (Section 6 describes how the solver avoids writing the disjunction out). The remainder of this specification decides a **conjunction of `QF_MDO` literals** $\Phi$.

**Known results.** Reading multiplication through prime exponents goes back to Skolem (1930) and Mostowski (1952), for multiplication without order. For products and order, Krynicki and Zdanowski (*Theories of arithmetics in finite models*, J. Symbolic Logic 70, 2005, Theorem 5.7) prove that the existential theory of $(\mathbb{N}, \times, \le)$ with no numerals other than 0 and 1 is decidable, with an explicit elementary bound on a solution. `QF_MDO` adds other numerals and divisibility by constants, and the proofs below cover them. We do not claim that this version is new.

## 2. The Three-Tier `QF_MDO` Decision Algorithm

The algorithm is structured in four phases: deterministic zero/positivity propagation and zero-splitting (Phase 0), two fast Hilbert-basis-free decision tiers (Tiers 1 and 2) that are meant to settle most queries early, and an exact coupled solver (Tier 3) that guarantees completeness on every remaining `QF_MDO` conjunction.

```mermaid
flowchart TD
    In["Conjunction of QF_MDO literals over Z>=0"] --> P0["Phase 0: Zero/positivity propagation and zero-splitting"]
    P0 --> Pos["Positive conjunctive system over Z>0 (equalities, inequalities, prime-local div/nondiv)"]
    Pos --> T1["Tier 1: Exact rational-RHS log-LP relaxation on x"]
    T1 -- "Infeasible" --> U1["UNSAT (sound)"]
    T1 -- "Tight non-strict ineqs" --> Promote["Promote tight inequalities to equalities A and re-run"]
    T1 -- "Feasible" --> T2["Tier 2: Prime-exponent QF_LIA per p in P_const"]
    T2 -- "Any S_p empty" --> U2["UNSAT (sound)"]
    T2 -- "No order ineqs (pure Skolem)" --> Sk["Joint P_const + homogeneous QF_LIA for disequalities -> exact SAT / UNSAT"]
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

After branching each composite non-divisibility onto one witness prime $p$, let $P_{\text{const}}$ be the finite set of all primes dividing any numerator or denominator of $q_r$, $\tau_s$, or $\rho_k$, or appearing in any prime-local divisibility/non-divisibility literal, and let $P_{\text{upper}} \subseteq P_{\text{const}}$ be the subset carrying at least one upper bound $U_p v_p \le u_p$.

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

The linear program is exact although $\Lambda_{\mathbb{Q}}$ is an ordered vector space over $\mathbb{Q}$ and not a field. All matrix entries are rational. Fourier–Motzkin elimination only adds rows, multiplies them by positive rationals, and tests the signs of right-hand sides, and these are elements of $\Lambda_{\mathbb{Q}}$. Back-substitution then gives a solution with all coordinates in $\Lambda_{\mathbb{Q}}$. To keep the matrix rational with the slack variable, take $\delta' = \delta \log 2 \in [0, \log 2]$ as the unknown. Every maximum below is taken over the closed system, in which each $<$ is read as $\le$. This changes no least upper bound as long as the strict system has a solution.

- If infeasible, return **`UNSAT`** immediately.
- For each non-strict inequality $b_k \cdot u \le \log \rho_k$ (and each $u_i \ge 0$) with $b_k$ not in the row space of $A$, check whether $\max (\log \rho_k - b_k \cdot u) = 0$. If so, the inequality is **implicitly tight** across the entire feasible region: promote $\prod_i x_i^{b_{ki}} = \rho_k$ into $A$ (with every prime dividing the numerator or denominator of $\rho_k$ included in $P_{\text{const}}$, strictly increasing $\text{rank}(A)$ and decreasing the affine dimension) and repeat Tier 1.

### Tier 2: Prime-Exponent `QF_LIA` Feasibility and Pure-Skolem Fast Path

For each prime $p \in P_{\text{const}}$, form the prime-local linear Diophantine system over $v_p \in \mathbb{N}^m$:

$$S_p \;=\; \left\{\, v \in \mathbb{N}^m \;\middle|\; A v = v_p(\vec{q}),\; L_p v \ge \ell_p,\; U_p v \le u_p \,\right\}.$$

- Check satisfiability of each $S_p$ via `QF_LIA` (decidable). If **any** $S_p = \emptyset$, return **`UNSAT`** immediately.
- **Pure-Skolem fast path:** If the branch has no nontrivial ordering inequalities (only equalities, divisibilities/non-divisibilities, $x_i \ge 1$, and disequalities $\prod_{i=1}^m x_i^{d_{si}} \neq \tau_s$ for $s \in D_{\neq}$), first partition $D_{\neq}$ via one `QF_LIA` query per $s$ into $D_{\text{hom}} = \{s \in D_{\neq} : \exists w_s \in \ker_{\mathbb{N}}(A),\; d_s \cdot w_s \neq 0\}$ and $D_{\text{const}} = D_{\neq} \setminus D_{\text{hom}}$:
  - Every $s \in D_{\text{hom}}$ has a homogeneous witness $w_s \in \ker_{\mathbb{N}}(A)$ with $d_s \cdot w_s \neq 0$, which can be assigned independently to its own fresh prime $p_s \notin P_{\text{const}}$ (where $v_{p_s}(\tau_s) = 0$ because $P_{\text{const}}$ includes all primes of every $\tau_s$, and where $L_{p_s}, U_{p_s}$ are empty).
  - Every $s \in D_{\text{const}}$ satisfies $d_s \cdot w = 0 = v_p(\tau_s)$ at every prime $p \notin P_{\text{const}}$, so $D_{\text{const}}$ can only be witnessed jointly across $P_{\text{const}}$. Run a **single joint `QF_LIA` query** over all exponent vectors $(v_p)_{p \in P_{\text{const}}}$ together: $\bigwedge_{p \in P_{\text{const}}} (v_p \in S_p) \;\land\; \bigwedge_{s \in D_{\text{const}}} \bigvee_{p \in P_{\text{const}}} \big(d_s \cdot v_p \neq v_p(\tau_s)\big)$ (under the standard empty-disjunction convention, if $P_{\text{const}} = \emptyset$ then the query holds iff $D_{\text{const}} = \emptyset$).
  - The pure-Skolem branch is **`SAT` if and only if** every $S_p$ ($p \in P_{\text{const}}$) is non-empty and this single joint `QF_LIA` query is satisfiable. Notice that the exponent-space witness $(v_p)_{p \in P_{\text{const}}}$ plus $(p_s, w_s)_{s \in D_{\text{hom}}}$ never materializes giant integers like $2^{196{,}418}$.

### Tier 3: Coupled Exact Decision Procedure (Hilbert Basis + Log-LP + Rounding)

Tier 3 runs only when Tiers 1 and 2 are feasible and nontrivial ordering inequalities remain. First split each disequality $t_1 \neq t_2$ into $(t_1 < t_2) \lor (t_1 > t_2)$.

1. **Compute the minimal generators:**
   - Compute the finite Hilbert basis $G = \{g_1, \dots, g_s\} \subset \ker_{\mathbb{N}}(A) \setminus \{0\}$ of $\ker_{\mathbb{N}}(A)$. (Special fast path: for a single bipartite reshape equality $\prod_{i=1}^p x_i = \prod_{j=1}^q y_j$, $G$ is the closed-form $p \times q$ elementary matrix basis $E_{ij}$ of size $s = p q$.)
   - For each $p \in P_{\text{upper}}$, let $F_p = \{i : \text{some row of } U_p \text{ has } (U_p)_{li} > 0\}$ (and $F_p = \emptyset$ for $p \in P_{\text{const}} \setminus P_{\text{upper}}$). For each generator $g_j \in G$, define its forbidden modulus $M_j = \prod \{p \in P_{\text{upper}} : \text{supp}(g_j) \cap F_p \neq \emptyset\}$ (with empty product $M_j = 1$).
   - For each $p \in P_{\text{const}}$, define the recession partial order $h \sqsubseteq_p v \iff v - h \in \text{rec}_{\mathbb{N}}(S_p) = \{w \in \ker_{\mathbb{N}}(A) : w_i = 0 \text{ for all } i \in F_p\}$, and compute the finite set $H_p \subset S_p$ of $\sqsubseteq_p$-minimal solutions to $S_p$—equivalently, for each of the finitely many $F_p$-coordinate tuples $\vec{a}$ allowed by $U_p \vec{a} \le u_p$, collect all componentwise-minimal solutions in the slice $S_p(\vec{a}) = \{v \in S_p : v|_{F_p} = \vec{a}\}$, setting $H_p = \bigsqcup_{\vec{a}} \text{Min}_{\le}(S_p(\vec{a}))$.
2. **Enumerate $\sqsubseteq_p$-minimal (slice-minimal) base solutions $\vec{x}^{(0)} = \prod_{p \in P_{\text{const}}} p^{h_p}$** for $(h_p)_{p \in P_{\text{const}}} \in \prod_{p \in P_{\text{const}}} H_p$. If $s = 0$, directly check all inequalities on $\vec{x}^{(0)}$ and return `SAT` if any passes, else `UNSAT`.
3. **Substitute the parametrization:** Initialize $J_{\text{free}} = \{1, \dots, s\}$ and current base $\vec{x}^{(0)'} = \vec{x}^{(0)}$. Substitute $x_i = x_i^{(0)'} \prod_{j \in J_{\text{free}}} m_j^{(g_j)_i}$ into every inequality, obtaining the linear system $P'_\lambda = \{\, \lambda \in \mathbb{R}_{\ge 0}^{|J_{\text{free}}|} \mid \sum_{j \in J_{\text{free}}} \alpha_{kj} \lambda_j \le \log r'_k\ (k \in I_{\le}),\; \sum_{j \in J_{\text{free}}} \alpha_{kj} \lambda_j < \log r'_k\ (k \in I_{<}) \,\}$ over $\lambda_j = \log m_j \ge 0$ ($j \in J_{\text{free}}$), where $\alpha_{kj} = \sum_{i=1}^m b_{ki} (g_j)_i \in \mathbb{Z}$ and $r'_k = \rho_k \prod_{i=1}^m (x_i^{(0)'})^{-b_{ki}} \in \mathbb{Q}_{>0}$. Drop trivial tautologies ($\alpha_k|_{J_{\text{free}}} = 0$ with $r'_k \ge 1$ for $\le$ or $r'_k > 1$ for $<$) and prune trivial contradictions ($\alpha_k|_{J_{\text{free}}} = 0$ failing the constant test). If $J_{\text{free}} = \emptyset$ and no contradiction occurred, return **`SAT`** with witness $\vec{x}^{(0)'}$.
4. **Check feasibility and promote tight faces:**
   - Test feasibility of $P'_\lambda$ via exact $\Lambda_{\mathbb{Q}}$-LP. If infeasible, prune this branch.
   - Check every remaining non-strict inequality $k \in I_{\le}$ (with $\alpha_k|_{J_{\text{free}}} \neq 0$) and every coordinate lower bound $\lambda_j \ge 0$ ($j \in J_{\text{free}}$) for implicit tightness across $P'_\lambda$:
     - **Tight original inequality ($k \in I_{\le}$):** Because $\alpha_{kj} = b_k \cdot g_j \neq 0$ for some $g_j \in \ker_{\mathbb{N}}(A)$, we have $b_k \notin \text{rowspace}(A)$, and $\sum_{j \in J_{\text{free}}} \alpha_{kj} \lambda_j = \log r'_k$ is identically the original multiplicative equality $\prod_{i=1}^m x_i^{b_{ki}} = \rho_k$. Fold $(b_k, \rho_k)$ into the equality matrix $A$ (adding any primes dividing the numerator or denominator of $\rho_k$ to $P_{\text{const}}$, strictly increasing $\text{rank}(A)$) and restart Tier 3 at Step 1 with all of $L_p$ and $U_p$ preserved. The sets $F_p$ therefore stay the same, while Step 1 computes new generators and, from them, new moduli $M_j$.
     - **Tight coordinate lower bound ($\lambda_j = 0$, i.e. $m_j = 1$):** Remove $j$ from $J_{\text{free}}$ (leaving $\vec{x}^{(0)'}$ unchanged since $1^{(g_j)_i} = 1$, strictly decreasing $|J_{\text{free}}|$) and loop to Step 3.
5. **Partition free coordinates into bounded $J_{\text{bdd}}$ and unbounded $J_{\text{unb}}$:**
   - For each $j \in J_{\text{free}}$, maximize $\lambda_j$ over $\overline{P'_\lambda}$ via exact $\Lambda_{\mathbb{Q}}$-LP.
   - If $\lambda_j$ has a finite maximum $U_j \in \Lambda_{\mathbb{Q}}$, put $j \in J_{\text{bdd}}$ with exact integer upper bound $\overline{m}_j = \lfloor e^{U_j} \rfloor$.
   - Otherwise, put $j \in J_{\text{unb}}$ and extract an integer recession ray $r^{(j)} \in \mathbb{Z}_{\ge 0}^{|J_{\text{free}}|}$ with $\alpha|_{J_{\text{free}}} \cdot r^{(j)} \le 0$ and $r^{(j)}_j \ge 1$.
6. **Branch bounded coordinates:** If $J_{\text{bdd}} \neq \emptyset$, branch on the finitely many integer assignments $(c_j)_{j \in J_{\text{bdd}}}$ with $1 \le c_j \le \overline{m}_j$ and $\gcd(c_j, M_j) = 1$. Absorb them into the base $x_i^{(0)''} = x_i^{(0)'} \prod_{j \in J_{\text{bdd}}} c_j^{(g_j)_i}$ (preserving all $L_p, U_p$ bounds since $\gcd(c_j, M_j) = 1$), remove $J_{\text{bdd}}$ from $J_{\text{free}}$ (strictly decreasing $|J_{\text{free}}|$), and loop to Step 3.
7. **Construct an exact integer witness on unbounded coordinates:** Once $J_{\text{bdd}} = \emptyset$ and no non-strict inequality is implicitly tight:
   - By convexity, average one strictly satisfying point per remaining inequality and per coordinate $\lambda_j > 0$ ($j \in J_{\text{free}}$) to obtain a single strictly interior rational-log point $\lambda^* \in \Lambda_{\mathbb{Q}}^{|J_{\text{free}}|}$ with $\lambda^*_j = \frac{1}{d'_j} \log(N_j / Q_j) > 0$ ($N_j > Q_j \in \mathbb{Z}_{>0}$, $d'_j \in \mathbb{Z}_{>0}$) and positive slack $\epsilon_k = \log r'_k - \sum_{j \in J_{\text{free}}} \alpha_{kj} \lambda^*_j = \frac{1}{d_k} \log(A_k / B_k) > 0$ ($A_k > B_k \in \mathbb{Z}_{>0}$, $d_k \in \mathbb{Z}_{>0}$) for every remaining $k \in I_{\le} \cup I_{<}$.
   - Set $r = \sum_{j \in J_{\text{free}}} r^{(j)} \in \mathbb{Z}_{>0}^{|J_{\text{free}}|}$ (so $r_j \ge 1$ for every $j \in J_{\text{free}}$ and $\alpha_k|_{J_{\text{free}}} \cdot r \le 0$ for every $k$).
   - Compute the positive-coefficient modulus weight $W = \max(\{0\} \cup \{\sum_{j \in J_{\text{free}}:\, \alpha_{kj} > 0} \alpha_{kj} M_j\})$ and the shift factor $K = \max(1,\; W \cdot \max_k (d_k (B_k + 1))) \in \mathbb{Z}_{>0}$.
   - For each $j \in J_{\text{free}}$, compute $u_j = \lceil K^{r_j} (N_j / Q_j)^{1/d'_j} \rceil$ by exact integer $d'_j$-th root binary search, and let $m_j$ be the unique integer in $[u_j,\, u_j + M_j - 1]$ satisfying $m_j \equiv 1 \pmod{M_j}$ (so $m_j = u_j$ when $M_j = 1$).
   - Return **`SAT`** with witness $x_i = x_i^{(0)'} \prod_{j \in J_{\text{free}}} m_j^{(g_j)_i}$.

## 3. Soundness, Completeness, Termination, and Small-Model Bound Proofs

### Lemma 3.1 (Exact Prime-Exponent Parametrization)

Let $\Phi_{\text{eq,div}}^+$ be the equality and prime-local divisibility/non-divisibility constraints of a positive conjunctive branch over $x_1, \dots, x_m \in \mathbb{Z}_{>0}$, and for each $p \in P_{\text{const}}$ let $H_p = \text{Min}_{\sqsubseteq_p}(S_p) = \bigsqcup_{\vec{a}} \text{Min}_{\le}(S_p(\vec{a}))$ be the finite set of $\sqsubseteq_p$-minimal solutions of $S_p$ (where $h \sqsubseteq_p v \iff v - h \in \text{rec}_{\mathbb{N}}(S_p) = \{w \in \ker_{\mathbb{N}}(A) : w_i = 0 \text{ for all } i \in F_p\}$). A vector $\vec{x} \in \mathbb{Z}_{>0}^m$ satisfies $\Phi_{\text{eq,div}}^+$ if and only if there exist $(h_p)_{p \in P_{\text{const}}} \in \prod_{p \in P_{\text{const}}} H_p$ and integers $m_1, \dots, m_s \in \mathbb{Z}_{>0}$ with $\gcd(m_j, M_j) = 1$ such that $x_i = \left(\prod_{p \in P_{\text{const}}} p^{(h_p)_i}\right) \prod_{j=1}^s m_j^{(g_j)_i}$ for all $i$.

*Proof.* First verify finiteness and the exact decomposition $S_p = H_p + \text{rec}_{\mathbb{N}}(S_p)$ for each $p \in P_{\text{const}}$. Because $L_p \ge 0$ and $U_p \ge 0$ are entrywise non-negative, $\text{rec}_{\mathbb{N}}(S_p) = \{w \in \mathbb{N}^m : A w = 0,\; L_p w \ge 0,\; U_p w \le 0\} = \{w \in \ker_{\mathbb{N}}(A) : w_i = 0 \text{ for all } i \in F_p\}$. Hence $\sqsubseteq_p$ is a well-founded partial order on $S_p$ ($h \sqsubset_p v \implies \|h\|_1 < \|v\|_1$). Moreover, each $i \in F_p$ has some row $l$ with $(U_p)_{li} \ge 1$, forcing $v_i \le \lfloor (u_p)_l / (U_p)_{li} \rfloor$, so $v|_{F_p}$ takes only finitely many values $\vec{a}$ satisfying $U_p \vec{a} \le u_p$. Inside each slice $S_p(\vec{a}) = \{v \in S_p : v|_{F_p} = \vec{a}\}$, $h \sqsubseteq_p v$ holds iff $h \le v$ componentwise (since $A(v - h) = 0$ and $(v - h)|_{F_p} = 0$ hold automatically across the slice); thus $H_p = \bigsqcup_{\vec{a}} \text{Min}_{\le}(S_p(\vec{a}))$ is finite by Dickson's Lemma. For any $v \in S_p$, choosing $h \in \{h' \in S_p : h' \sqsubseteq_p v\}$ of minimum $\ell_1$-norm gives $h \in H_p$ and $v - h \in \text{rec}_{\mathbb{N}}(S_p)$.

($\Leftarrow$) For any prime $p \notin P_{\text{const}}$, $v_p(\vec{x}) = \sum_{j=1}^s v_p(m_j) g_j \in \ker_{\mathbb{N}}(A)$, so $A v_p(\vec{x}) = 0 = v_p(\vec{q})$. For any prime $p \in P_{\text{const}}$, $v_p(\vec{x}) = h_p + \sum_{j=1}^s v_p(m_j) g_j$. Whenever $p \mid M_j$, the coprimality condition $\gcd(m_j, M_j) = 1$ forces $v_p(m_j) = 0$. Whenever $p \nmid M_j$, by definition of $M_j$ we have $\text{supp}(g_j) \cap F_p = \emptyset$, so $U_p g_j = 0$, $L_p g_j \ge 0$ (since $L_p, g_j \ge 0$), and $A g_j = 0$; hence $g_j \in \text{rec}_{\mathbb{N}}(S_p)$. Because $h_p \in S_p$, it follows that $v_p(\vec{x}) \in S_p$.

($\Rightarrow$) Conversely, suppose $\vec{x} \in \mathbb{Z}_{>0}^m$ satisfies $\Phi_{\text{eq,div}}^+$. For each $p \in P_{\text{const}}$, $v_p(\vec{x}) \in S_p$, so picking a $\sqsubseteq_p$-minimal element $h_p \in H_p$ below $v_p(\vec{x})$ yields $v_p(\vec{x}) = h_p + w_p$ with $w_p \in \text{rec}_{\mathbb{N}}(S_p) \subseteq \ker_{\mathbb{N}}(A)$. Write $w_p = \sum_{j=1}^s c_{p,j} g_j$ with $c_{p,j} \in \mathbb{N}$. Because $U_p$ and every $g_j$ are entrywise non-negative, $w_p \in \text{rec}_{\mathbb{N}}(S_p)$ implies $\text{supp}(w_p) \cap F_p = \emptyset$, hence $c_{p,j} = 0$ for every $j$ with $p \mid M_j$. For each $p \notin P_{\text{const}}$, $v_p(\vec{x}) \in \ker_{\mathbb{N}}(A)$, so $v_p(\vec{x}) = \sum_{j=1}^s c_{p,j} g_j$ with $c_{p,j} \in \mathbb{N}$ (only finitely many nonzero). Setting $m_j = \prod_{\text{all } p} p^{c_{p,j}} \in \mathbb{Z}_{>0}$ gives $\gcd(m_j, M_j) = 1$ and matches $v_p(x_i)$ at every prime $p$, so $x_i = x_i^{(0)} \prod_j m_j^{(g_j)_i}$ by unique prime factorization. $\square$

**Correction:** An earlier draft defined $H_p$ as the *componentwise-minimal* solutions of $S_p$, which loses completeness whenever $F_p$ carries a non-pin upper bound ($0 \le v_p(x_i) \le u$ with $u \ge 1$). For example, the pure `QF_MDO` formula $a \cdot b = c \cdot d \land 4 \nmid a \land 3 \nmid a \land 8 \le a \le 10$ is `SAT` only at $a = 10$ (witness $(a, b, c, d) = (10, 1, 10, 1)$, where $v_2(a) = 1$ and $v_3(a) = 0$), yet the only componentwise-minimal element of $S_2$ is $(0, 0, 0, 0)$ (and of $S_3$ is $(0, 0, 0, 0)$); since $a \in F_2 \cap F_3$ forces $6 \mid M_j$ on every generator touching $a$, taking only $h_2 = h_3 = (0, 0, 0, 0)$ forces $\gcd(a, 6) = 1$, leaving no integer in $[8, 10]$ and falsely returning `UNSAT`. Defining $H_p$ via the recession partial order $\sqsubseteq_p$ (equivalently taking componentwise-minimal solutions in every admissible $F_p$-slice $S_p(\vec{a})$) includes the $v_2(a) = 1$ slice bases $h_2 \in \{(1, 0, 1, 0), (1, 0, 0, 1)\}$ and restores full completeness.

### Lemma 3.2 (Exact Coprime-Residue Rounding)

Under the hypotheses of Tier 3 Step 7 (strictly interior $\lambda^* \in \Lambda_{\mathbb{Q}}^s$ with $\lambda^*_j = \frac{1}{d'_j}\log(N_j/Q_j) > 0$, recession ray $r \in \mathbb{Z}_{>0}^s$ with $\alpha_k \cdot r \le 0$, and positive slacks $\epsilon_k = \frac{1}{d_k}\log(A_k/B_k) > 0$), the integers $m_j$ constructed in Step 7 satisfy $\gcd(m_j, M_j) = 1$, $m_j \ge 2$, and $\alpha_k \cdot \log \vec{m} < \log r'_k$ for every $k \in I_{\le} \cup I_{<}$.

*Proof.* Set $y_j = K^{r_j} (N_j / Q_j)^{1/d'_j}$. Since $N_j > Q_j \ge 1$ and $r_j \ge 1$, we have $y_j > K^{r_j} \ge K \ge 1$, so $u_j = \lceil y_j \rceil \ge 2$. Any $M_j$ consecutive integers contain a unique representative $m_j \equiv 1 \pmod{M_j}$, which satisfies $\gcd(m_j, M_j) = 1$, $m_j \ge u_j \ge 2$, and $0 \le m_j - y_j < M_j$. Dividing by $y_j$ and using $\log(1 + t) \le t$ for $t \ge 0$ gives:

$$0 \;\le\; \log m_j - \log y_j \;=\; \log\!\left(1 + \frac{m_j - y_j}{y_j}\right) \;<\; \frac{M_j}{y_j} \;<\; \frac{M_j}{K}.$$

Note that $\log y_j = \lambda^*_j + r_j \log K$. For every inequality $k$, using $\alpha_k \cdot r \le 0$, $\log K \ge 0$, and $\alpha_{kj}(\log m_j - \log y_j) \le 0$ whenever $\alpha_{kj} \le 0$:

$$\alpha_k \cdot \log \vec{m} \;=\; \alpha_k \cdot \lambda^* + (\log K)(\alpha_k \cdot r) + \sum_{j=1}^s \alpha_{kj}(\log m_j - \log y_j) \;\le\; \alpha_k \cdot \lambda^* + \sum_{j:\, \alpha_{kj} > 0} \alpha_{kj} (\log m_j - \log y_j).$$

If $W = 0$ (no positive $\alpha_{kj}$), then $\alpha_k \cdot \log \vec{m} \le \alpha_k \cdot \lambda^* < \log r'_k$ immediately. Otherwise, the strict bound on $\log m_j - \log y_j$ yields:

$$\sum_{j:\, \alpha_{kj} > 0} \alpha_{kj} (\log m_j - \log y_j) \;<\; \frac{W}{K} \;\le\; \frac{1}{\max_\ell (d_\ell (B_\ell + 1))} \;\le\; \frac{1}{d_k (B_k + 1)}.$$

Because $A_k \ge B_k + 1$ and $\log(1 + t) \ge \frac{t}{1 + t}$ for all $t > 0$, we have $\epsilon_k = \frac{1}{d_k}\log(A_k / B_k) \ge \frac{1}{d_k}\log(1 + 1/B_k) \ge \frac{1}{d_k(B_k + 1)}$. Therefore $\alpha_k \cdot \log \vec{m} < \alpha_k \cdot \lambda^* + \epsilon_k = \log r'_k$. $\square$

### Theorem 3.3 (Soundness, Completeness, Termination, and Computable Small-Model Bound)

For every `QF_MDO` formula $\phi$, the 3-tier decision procedure terminates and returns `SAT` if and only if $\phi$ has a satisfying assignment in $\mathbb{Z}_{\ge 0}^n$. Moreover, every satisfiable `QF_MDO` formula has a satisfying assignment whose coordinates are bounded above by a computable function $B(\phi)$.

*Proof.* **Soundness:** Every `SAT` returned by Tier 2 defines an explicit positive integer assignment $\vec{x}$ with $v_p(\vec{x}) = v_p \in S_p$ for $p \in P_{\text{const}}$, $v_{p_s}(\vec{x}) = w_s \in \ker_{\mathbb{N}}(A)$ at distinct fresh primes $p_s \notin P_{\text{const}}$ for each $s \in D_{\text{hom}}$, and $v_p(\vec{x}) = 0$ elsewhere; every equality and divisibility holds, every $s \in D_{\text{const}}$ is witnessed at some $p \in P_{\text{const}}$ by the joint `QF_LIA` query, and every $s \in D_{\text{hom}}$ is witnessed at $p_s$ because $d_s \cdot w_s \neq 0 = v_{p_s}(\tau_s)$. Every `SAT` returned by Tier 3 (by Lemmas 3.1 and 3.2, with fixed coordinates $c_j$ satisfying $\gcd(c_j, M_j) = 1$ absorbed into $\vec{x}^{(0)'}$ and tight-face restarts preserving all of $L_p$ and $U_p$) exhibits an explicit assignment satisfying every literal of one disjunct of $\phi$. Every `UNSAT` prune is sound: zero-splitting and composite non-divisibility branching are exact case splits; any integer solution satisfies the real log-LP relaxation (Tier 1), every prime-local system $S_p$ and the joint `QF_LIA` disequality condition on $D_{\text{const}}$ (Tier 2, since any $s \in D_{\text{const}}$ has $d_s \cdot v_p(\vec{x}) = 0 = v_p(\tau_s)$ at every $p \notin P_{\text{const}}$, forcing disagreement at some $p \in P_{\text{const}}$), every implicitly tight face equality $\prod x_i^{b_{ki}} = \rho_k$, and every finite upper bound $\overline{m}_j = \lfloor e^{U_j} \rfloor$ on bounded coordinates $J_{\text{bdd}}$.

**Completeness:** Suppose $\sigma \in \mathbb{Z}_{\ge 0}^n$ satisfies $\phi$. Then $\sigma$ satisfies at least one DNF disjunct, one zero-split branch, and one witness-prime choice per composite non-divisibility. On that branch, Tier 1 is feasible (witnessed by $\log \sigma$) and Tier 2 has $v_p(\sigma) \in S_p$ for every $p \in P_{\text{const}}$. If the branch is pure-Skolem, then $(v_p(\sigma))_{p \in P_{\text{const}}}$ witnesses the joint `QF_LIA` query on $D_{\text{const}}$ (since every $s \in D_{\text{const}}$ satisfies $d_s \cdot v_p(\sigma) = 0 = v_p(\tau_s)$ for all $p \notin P_{\text{const}}$ and must therefore disagree with $v_p(\tau_s)$ at some $p \in P_{\text{const}}$), so Tier 2 returns `SAT`. Otherwise, $\sigma$ matches one ordering branch per disequality, and by Lemma 3.1 $\sigma$ corresponds to some base point $\vec{x}^{(0)} \in \prod H_p$ and coprime integers $\vec{m}$; every implicitly tight original inequality $\prod x_i^{b_{ki}} = \rho_k$ holds at $\sigma$ (so restarting Tier 3 with $A \cup \{b_k\}$ preserves $\sigma$), every tight $\lambda_j = 0$ forces $m_j = 1$, and every bounded coordinate satisfies $1 \le m_j \le \overline{m}_j$ with $\gcd(m_j, M_j) = 1$. Hence the recursive branch matching $\sigma$ reaches Step 2 ($s = 0$), Step 3 ($J_{\text{free}} = \emptyset$), or Step 7 with $P'_\lambda$ non-empty and strictly interior, where Lemma 3.2 constructs a valid witness and returns `SAT`.

**Termination:** Each formula has finitely many DNF disjuncts, at most $2^n$ zero-splits, and finitely many composite non-divisibility prime choices. Within Tier 3, $H_p$ and $G$ are finite, and the lexicographic measure $\mu = (m - \text{rank}(A),\, |J_{\text{free}}|) \in \{0, \dots, m\} \times \mathbb{N}$ strictly decreases on every recursive step: promoting a tight original inequality $(b_k, \rho_k)$ into $A$ increases $\text{rank}(A)$ by $1$ (strictly lowering $m - \text{rank}(A)$ even if the new Hilbert basis $G'$ is larger), while eliminating a tight coordinate $\lambda_j = 0$ or branching bounded coordinates $J_{\text{bdd}} \neq \emptyset$ leaves $A$ unchanged and strictly lowers $|J_{\text{free}}|$ with finite branching factor ($\prod_{j \in J_{\text{bdd}}} \overline{m}_j$). Because every node has finite branching and well-founded lexicographic measure, the recursion tree is finite.

**Computable small-model bound $B(\phi)$:** The procedure stops on every formula, and on a satisfiable one it gives a satisfying assignment. So the largest coordinate of that assignment is a computable bound. This needs every finite set in the procedure to be listed by a program, and finiteness alone does not give that. $G$ and the slice-minimal elements in $H_p$ are minimal solutions of linear systems over $\mathbb{N}$, once each inequality has its own slack variable (each admissible slice tuple satisfies $0 \le a_i \le \|u_p\|_\infty$, so there are finitely many slices). Pottier (1991) bounds the $\ell_1$-norm of *every* minimal solution of such a system, singly exponentially in its bit-size, so a program can list them all. Two results that are often cited here are not enough: Papadimitriou (1981) bounds only one small solution, and Schrijver (1986), Theorem 16.4, gives a finite Hilbert basis without a size bound.

This page does not claim that $B$ is elementary (bounded by a fixed number of exponentials). Pottier's bound and Cramer's rule control the numbers inside one round of Tier 3. An elementary bound would also need an estimate of how much the numbers grow from round to round, and the number of rounds depends on $\phi$. $\square$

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

Let $\mathcal{L}$ be the set of distinct non-monomial linear factors $L$ extracted across all nonlinear atoms of a query $\Phi$. Here $\Phi$ is a conjunction of literals; a query with disjunctions is first split into such cases. Assign **one canonical fresh integer variable $f_L$ per distinct $L \in \mathcal{L}$** (sharing $f_L$ across every atom where $L$ appears, such as `a + b` occurring in three atoms of `09_cyclic_nia_2b1832cc90.smt2`).

1. **Zero-product cancellation (exact):** Whenever an equality atom factors as $g \cdot \prod_{r} F_r = 0$ ($g \neq 0$), rewrite it to $\bigvee_r (F_r = 0)$ and split into one case per factor, so that each case is again a conjunction of literals. If the linear/floor context proves $F_r \neq 0$ for every factor (for example $b \ge 1$, $m \neq n$, and $m + n + 1 \ge 1$), the atom is false. Because $\Phi$ is a conjunction, return **`UNSAT`** immediately. Inside a disjunction, only that disjunct is false.
2. **Sound implied `QF_MDO` constraints on $f_L$ (Dominance Lemma):** For each lifted linear factor $L = \sum_{i=1}^t c_i a_i + c_0$:
   - **Lower bound:** Query the linear/floor literals $\Phi_{\text{LIA}}$ of $\Phi$ (via cheap interval bounds or `QF_LIA`) for a proven lower bound $\ell_L \in \mathbb{Z}_{\ge 0}$ with $\Phi_{\text{LIA}} \models L \ge \ell_L$. Only lift $L$ into the `QF_MDO` abstraction when $\ell_L \ge 0$ is proven (so $f_L \in \mathbb{Z}_{\ge 0}$ is sound), asserting $f_L \ge \ell_L$.
   - **Positive-sum dominance:** Whenever every $c_i > 0$, $c_0 \ge 0$, and every $a_i$ is a plain variable $v_i \in \mathbb{Z}_{\ge 0}$:
     - assert $f_L \ge c_i v_i$ for every $i = 1, \dots, t$;
     - assert the **strict** inequality $f_L > c_i v_i$ whenever $c_0 \ge 1$ OR some $v_j$ ($j \neq i$) is proven $\ge 1$ under $\Phi_{\text{LIA}}$;
     - assert $d \mid f_L$ whenever $d \mid c_0$ and $d \mid c_i$ for every $i$ (or $\Phi_{\text{LIA}} \models d \mid c_i v_i$ where $d \nmid c_i$).
3. **Decision rule (Sound Abstraction + Exact Fallback):** Form the pure `QF_MDO` formula $\Phi_{\text{abs}}$ consisting of all `QF_MDO` atoms of $\Phi$ (after replacing each lifted $L$ by $f_L$), plus the sound implied `QF_MDO` constraints on each $f_L$ above:
   - **Sound `UNSAT`:** If the `QF_MDO` solver proves $\Phi_{\text{abs}}$ is `UNSAT`, then $\Phi$ is **`UNSAT`** (Theorem 4.1).
   - **Sound `SAT`:** If the `QF_MDO` solver returns a model $\tau \models \Phi_{\text{abs}}$ and evaluating the original formula $\Phi$ at $\sigma = \tau|_V$ succeeds ($\sigma \models \Phi$), then $\Phi$ is **`SAT`**.
   - **Equisatisfiable fallback:** Otherwise, pass the equisatisfiable factored formula $\Phi_{\text{fac}} \land \bigwedge_{L \in \mathcal{L}} (f_L = L)$ to Z3.

### Theorem 4.1 (Soundness of Factored-Product `QF_MDO` Abstraction)

Let $\Phi$ be a conjunction of literals. If $\Phi_{\text{abs}}$ is unsatisfiable over $\mathbb{Z}_{\ge 0}$, then $\Phi$ is unsatisfiable over $\mathbb{Z}_{\ge 0}$.

*Proof.* Suppose $\sigma: V \to \mathbb{Z}_{\ge 0}$ satisfies $\Phi$. Then $\sigma$ satisfies $\Phi_{\text{LIA}}$, so for every lifted factor $L \in \mathcal{L}$, $\sigma(L) \ge \ell_L \ge 0$. Define the extended assignment $\tilde{\sigma}$ on $V \cup \{f_L : L \in \mathcal{L}\}$ by $\tilde{\sigma}(v) = \sigma(v)$ and $\tilde{\sigma}(f_L) = \sigma(L) \in \mathbb{Z}_{\ge 0}$. Because every factorization rule preserves polynomial identity over $\mathbb{Z}$, each factored atom evaluates identically under $\tilde{\sigma}$ and $\sigma$. Every positive-sum dominance inequality holds because $\sigma(v_j) \ge 0$ (and $\ge 1$ when strictness is asserted), and divisibility holds by linearity of $d \mid \cdot$. Hence $\tilde{\sigma} \models \Phi_{\text{abs}}$, contradicting unsatisfiability of $\Phi_{\text{abs}}$. $\square$

### 4.3 Further Rows and Case Rules of the Solver

[`factored_product_solver.py`](factored_product_solver.py) adds the rows and case rules of this section to the abstraction. Each row holds in every solution of the query once the name of each factor has the value of that factor, and each list of cases is complete. So Theorem 4.1 also covers an abstraction that uses them. A row is stated for the whole query only when its hypotheses come from top-level conjuncts. A fact from a literal inside a disjunction stays in its branch.

**Dominance with a common multiple.** Let $mX = c_0 + \sum_i c_i v_i$ with integers $c_0 \ge 0$, $c_i \ge 1$ and $v_i \ge 0$. Then $mX \ge c_j v_j$ for each $j$, and $mX \ge c_0$. The inequality is strict when the other terms add up to at least 1. For example, $f = a + b$ with $a \ge 2$ gives $f > b$.

*Proof.* The difference is a sum of terms that are not negative. $\square$

**Dominance for a difference.** Let $f = c\,u - \sum_i c_i v_i - c_0$ with $f \ge 0$, $c, c_i \ge 1$, $c_0 \ge 0$ and $v_i \ge 0$. Then $c\,u = f + \sum_i c_i v_i + c_0$, and the dominance rows and the ratio row hold for $c\,u$ with $f$ as one of the terms. For example, $f = q - 1 \ge 1$ gives $q > f$.

*Proof.* Move the negative terms to the other side. Then no term is negative. $\square$

**Upper ratio row.** Let $mX = c_0 + \sum_{i=1}^n c_i v_i$ with $n \ge 1$, $c_0 \ge 0$, $c_i \ge 1$ and $v_i \ge l_i \ge 1$. Then $m \left(\prod_i l_i\right) X \le \left(c_0 + \sum_i c_i l_i\right) \prod_i v_i$. For example, $b \ge 2$ gives $2(1+b) \le 3b$.

*Proof.* Divide $mX$ by $V = \prod_i v_i$. The quotient is $c_0/V + \sum_i c_i / \prod_{j \ne i} v_j$. No term grows when a $v_j$ grows, so the quotient is greatest at $v = l$. Multiply by the positive denominators. $\square$

**Divisibility of a sum.** Let $L = c_0 + \sum_i c_i v_i$ and $d_i \mid v_i$, where $d_i = 1$ is always possible. With $g = \gcd_i(c_i d_i)$, $L \equiv c_0 \pmod g$. The signs of the names do not matter. For example, $4 \mid v$ gives $3v + 2 \equiv 2 \pmod{12}$.

*Proof.* $g$ divides each $c_i v_i$. $\square$

**Residues as prime powers.** Let $t \equiv r \pmod M$ with $0 \le r < M$. Let $p^e$ be the power of a prime $p$ in $M$, and $v = v_p(r)$ with $v_p(0) = \infty$. If $v \ge e$, then $p^e \mid t$. If $v < e$, then $p^v \mid t$ and $p^{v+1} \nmid t$. For example, $t \equiv 2 \pmod{12}$ gives $2 \mid t$, $4 \nmid t$ and $3 \nmid t$. These facts are in general weaker than the congruence.

*Proof.* $p^e \mid t - r$. In the first case $p^e \mid r$, so $p^e \mid t$. In the second case $p^v$ divides $r$ and $t - r$, so it divides $t$. If $p^{v+1}$ divided $t$, it would divide $r$ too. $\square$

**Floor rows.** Let $f = \lfloor t/d \rfloor$ with $d \ge 1$, and let $l \le t \bmod d \le h$ hold in every solution, with $0 \le l \le h \le d-1$. Then $d f + l \le t \le d f + h$. For example, $q = \lfloor m/2 \rfloor$ gives $2q \le m \le 2q + 1$.

*Proof.* $t = d f + (t \bmod d)$ for each integer $t$, also for a negative one. $\square$

**Hidden constant.** For $a \ne 0$ with $a \mid bc$, $a\,uv + b\,u + c\,v + \frac{bc}{a} = \frac{1}{a}(a u + c)(a v + b)$. A literal with the first three terms and another constant is therefore a comparison of the product with a constant. For example, $uv - u - v = 3$ says $(u-1)(v-1) = 4$. In general, let $T + s = \sigma P$ as polynomials, with $\sigma \in \{1, -1\}$ and $P$ a product of factors that are proven not negative. Then $T + k \bowtie 0$ is equivalent to $\sigma P \bowtie s - k$ for each relation $\bowtie$.

*Proof.* Substitute $T = \sigma P - s$. The factorization is checked as an identity of polynomials, so each choice of $s$ is sound. $\square$

**Product against a constant.** Let $g = \prod_i x_i^{e_i}$ with $x_i \ge 0$, and let $P$ have integer values.

1. If $gP = c$ with $c \ne 0$, then $x_i \ge 1$ for all $i$, $P$ has the sign of $c$, and $g\,|P| = |c|$.
2. If $gP \ge c$ with $c \ge 1$, then $x_i \ge 1$ for all $i$ and $P \ge 1$. For $gP \le -c$ the same holds with $-P$.

For example, $n^2 = nq - 1$ with $n \ge 0$ says $n(q - n) = 1$, so $n = 1$ and $q = 2$.

*Proof.* The product is not 0, so no factor is 0. Hence $x_i \ge 1$ and $g \ge 1$, and $P$ has the sign of $gP$. $\square$

**Divisor cases.** If $\prod_i x_i^{e_i}\,P = c \ne 0$, then $x_1^{e_1} \mid c$, then $x_2^{e_2} \mid c / x_1^{e_1}$, and so on. The names may be negative here, so each root is taken with both signs. The list of cases is finite and complete. When it is longer than a fixed limit, the rule is not applied.

**Linear cofactor.** Let $Y(ax + b) = R(x)$ with $a \ne 0$, $n = \deg R$ and $r = a^n R(-b/a)$. If $r \ne 0$, then $ax + b$ divides $r$, which leaves finitely many $x$. For example, $y(x + 1) = x^2 + 4$ gives $x + 1 \mid 5$.

*Proof.* Division with remainder gives $a^n R(x) = (ax + b) Q(x) + r$ with an integer polynomial $Q$, so $(ax + b)(a^n Y - Q(x)) = r$. $\square$

**Difference of quadratics.** Let $a u^2 + b u - a v^2 - c v + d = 0$ with $a \ne 0$, and let $r = b^2 - c^2 - 4ad$. With $S = 2a(u - v) + b - c$ and $T = 2a(u + v) + b + c$, $ST = r$. If $r \ne 0$, then $S \mid r$, and $4au = S + T - 2b$ and $4av = T - S - 2c$ give finitely many pairs $(u, v)$. For example, $u^2 - v^2 = 3$ leaves $u = \pm 2$, $v = \pm 1$.

*Proof.* Multiply by $4a$ and complete both squares: $(2au + b)^2 - (2av + c)^2 = r$. $\square$

**Replacement of names.** Let $v = t$ be a conjunct of the query and $t$ a term without $v$. Then $v = t \land F(v)$ has the same solutions as $v = t \land F(t)$. So $v$ leaves the query, and its value is computed from $t$. If $v \bmod d = r$ is a conjunct, then $v = d \lfloor v/d \rfloor + r$, and this term may replace $v$ in the other literals while the conjunct stays. The search with replaced names can lose a fact that the original names show, so a query that stays open is solved once more without replacements.

## 5. Worked Traces on Real Artifact 1 `.smt2` Queries

1. **26-equation multiplicative Fibonacci chain ([`01_qf_mdo_b44d688757.smt2`](benchmarks/queries/z3_timeouts/01_qf_mdo_b44d688757.smt2), all 4 Z3 tactics fail):**
   - Phase 0 propagates $x_3 \ge 1 \implies x_4, \dots, x_{27} \ge 1 \implies x_0, x_1, x_2 \ge 1$ (zero ambiguous variables; 1 branch).
   - No ordering inequalities besides $x_i \ge 1$, and one disequality $x_1 \neq 1$. $P_{\text{const}} = \emptyset$.
   - Tier 2 (pure-Skolem fast path) asks `QF_LIA` for $w \in \mathbb{N}^{28}$ with $w_k = w_{k+1} + w_{k+2}$ ($k = 0 \dots 25$) and $w_1 \neq 0$, finding $w_{27} = 0, w_{26} = 1, w_k = F_{27-k}$ (giving $w_0 = F_{27} = 196{,}418$; or $w_{27} = 1, w_{26} = 0, w_k = F_{26-k}$ for $k \le 26$, giving the smaller witness $2^{121{,}393}$) in about 2 ms in Z3's `QF_LIA` $\implies$ **`SAT`** without ever materializing $2^{196{,}418}$.
2. **Prime-parity and divisibility `UNSAT` ([`24_qf_mdo_12ae8366b9.smt2`](benchmarks/queries/z3_timeouts/24_qf_mdo_12ae8366b9.smt2) and [`52_qf_mdo_a1f7229d35.smt2`](benchmarks/queries/z3_timeouts/52_qf_mdo_a1f7229d35.smt2), `z3_default` & `z3_qfnia` time out):**
   - On `a*b == c*d, 4|a, 4|b, 4∤c, 8∤d, c >= 1, d >= 1`: Phase 0 proves all four variables positive ($c, d \ge 1 \implies a, b \ge 1$). $P_{\text{const}} = \{2\}$. Tier 2 forms $S_2$: $v_2(a) + v_2(b) = v_2(c) + v_2(d)$ with $v_2(a) \ge 2, v_2(b) \ge 2, v_2(c) \le 1, v_2(d) \le 2$, forcing $4 \le 3$ $\implies$ **`UNSAT`**.
   - On `x*x == 2*y*y, y >= 1`: Phase 0 proves $x \ge 1$. $P_{\text{const}} = \{2\}$. Tier 2 forms $S_2$: $2 v_2(x) - 2 v_2(y) = 1$ over $\mathbb{N}$ $\implies$ **`UNSAT`**.
3. **Layout reshape power-order contradiction ([`03_qf_mdo_737b96d238.smt2`](benchmarks/queries/representative/03_qf_mdo_737b96d238.smt2), `shaperules` `_all_alike` returned `unknown` in 64.7 ms; stock `z3_default` proves it `unsat` in 14.9 ms):**
   - Phase 0 normalizes `n - w <= -1` to $n < w$ and sees $n, w \ge 2, \text{other} \ge 1$.
   - Tier 1 log-LP asserts $4 u_n - 4 u_w = 0$ and $u_n - u_w < 0$, which is immediately infeasible $\implies$ **`UNSAT`**.
4. **Expanded products with shared sum factor `a + b` ([`09_cyclic_nia_2b1832cc90.smt2`](benchmarks/queries/representative/09_cyclic_nia_2b1832cc90.smt2) and [`10_cyclic_nia_e799504868.smt2`](benchmarks/queries/representative/10_cyclic_nia_e799504868.smt2), `shaperules` returned `unknown`; stock `z3_default` proves them `unsat` in 89.7 ms and 44.9 ms):**
   - On `09_cyclic_nia_2b1832cc90`: Rule F1 factors `2*a*b*x*y + 2*a^2*x*y == a*b*c^2` to `2*a*x*y*(a+b) == a*b*c^2` and `c - a*y - b*y >= 1` to `y*(a+b) < c`. Canonical lifting introduces $f_{a+b} \ge 4$. Tier 1 log-LP combines $x = c$, $b \ge 2$, and $\log 2 + u_a + u_x + u_y + u_{f} = u_a + u_b + 2 u_c$ to derive $u_y + u_f = u_b + u_c - \log 2 \ge u_c$, contradicting $u_y + u_f < u_c$ $\implies$ **`UNSAT`**.
   - On `10_cyclic_nia_e799504868`: Rule F1 factors `2*a*x*y*(a+b) == a*b*c^2`, Dominance Lemma adds $f_{a+b} > b$ (since $a \ge 2$), and combining with $2 a x = c$ gives $u_y + u_f = u_a + u_b + u_c \implies u_y < u_a + u_c$, contradicting $y > a c$ $\implies$ **`UNSAT`**.
5. **Bilinear floor product and symmetric quadratic difference ([`01_mixed_poly_single_nl_c0a016f57a.smt2`](benchmarks/queries/representative/01_mixed_poly_single_nl_c0a016f57a.smt2) and [`22_mixed_poly_single_nl_6aab37de24.smt2`](benchmarks/queries/representative/22_mixed_poly_single_nl_6aab37de24.smt2), `shaperules` returned `unknown` in 126 ms and 245 ms; stock `z3_default` proves them `unsat` in 1.6 ms and 18.4 ms):**
   - On `01_mixed_poly_single_nl_c0a016f57a`: Rules F1 + F2 factor $B C + B C q_H q_W - B C q_H - B C q_W < 1$ to $B C (q_H - 1)(q_W - 1) < 1$. From $H, W \ge 4$, `QF_LIA` proves $q_H - 1 \ge 1, q_W - 1 \ge 1$, so lifting $f_H, f_W \ge 1$ alongside $B, C \ge 2$ yields $B C f_H f_W \ge 4 > 1$ in Tier 1 $\implies$ **`UNSAT`**.
   - On `22_mixed_poly_single_nl_6aab37de24`: Rules F1 + F3 factor $b m^2 + b m - b n^2 - b n = 0$ to $b (m - n)(m + n + 1) = 0$. Zero-product cancellation checks $b \ge 1$, $m \neq n$, and $m + n + 1 \ge 1$ $\implies$ **`UNSAT`**.

## 6. The Artifact 3 Solver

[`qf_mdo_solver.py`](qf_mdo_solver.py) and [`factored_product_solver.py`](factored_product_solver.py) implement this specification as a standalone program. `src/shaperules` does not use it.

### 6.1 What it accepts and answers

`solve_qf_mdo` takes a list of Z3 assertions with any Boolean structure over the atoms of Section 1. Definitions `p:k == product` are inlined. The answer is one of three:

- **`sat`**, always with a model. The model is checked on the original assertions with exact integers before it is returned.
- **`unsat`**, a proof by the case splits and refutations of Sections 2 and 3. It needs a non-negative lower bound for each name that a refutation uses, because the class is over $\mathbb{Z}_{\ge 0}$.
- **`unknown`**, when the query is outside the fragment or a limit is reached. The answer says which.

For example, `a*b == c*d`, `4 | a`, `4 | b`, `4 ∤ c`, `8 ∤ d`, `c >= 1`, `d >= 1` is `unsat` in Tier 2, and `x*y == 6`, `x != 1`, `x != 6` is `sat` with $x = 3, y = 2$.

### 6.2 How it differs from Sections 2 and 4

- **Boolean structure.** The atoms that hold in every solution are solved first. A propositional solver (Z3) then proposes sets of literals, the conjunction procedure solves each set, and a refuted set is reduced to a smaller conflict and excluded. This replaces the disjunctive normal form, which can be exponentially long.
- **Simplification.** Before Tier 1, equalities substitute names, and bounds of integer monomials are rounded with integer roots. For example, `x*x <= 5` and `x*x >= 5` become `x <= 2` and `x >= 3`.
- **Tight rows.** Tier 1 finds a point strictly inside every order row, or a Farkas certificate. The certificate refutes the system or names the rows that hold with equality in every solution.
- **Side conditions.** Disequalities and non-divisibilities by composite moduli are not split at the start. The search looks for a model that satisfies them, and splits only a condition that it can neither satisfy nor refute.
- **Small shifts.** Before the shift $K$ of Lemma 3.2 the search tries much smaller ones and checks each candidate exactly, because the $K$ of the lemma can have millions of bits.
- **Rows for integers.** A linear program over logarithms does not see that the names are integers. Three kinds of rows add such facts. (1) If $p^{b_p} \mid t$ for several primes $p$ and $t \ge 1$, then $t \ge \prod_p p^{b_p}$, because the product of these powers divides $t$. (2) If $l < r \le U$ for positive integers $l$ and $r$, then $l/r \le 1 - 1/r \le (U-1)/U$, so $U l \le (U-1) r$. (3) Bounds of names go through the order rows and are rounded to integers, where $l < r$ says $l + 1 \le r$. For example, $a < b$ and $b \le 50$ give $50a \le 49b$.
- **Factored pre-pass.** It adds the rows and case rules of Section 4.3. When the model of the abstraction does not satisfy the query, the values of the names inside factors are fixed and the rest is solved again. After eight models the query goes to the fallback, or stays open.

### 6.3 Limits

The limits of `MdoLimits` count steps and bits and never time, so an answer does not depend on the machine. Work on long integers and on large systems counts by its size, so that one step stands for up to about 40 microseconds. This does not bound the time exactly. In our runs, queries that use up the default million steps end within about 25 seconds. The procedure is complete on paper, and the program is complete up to these limits:

- A constant with two prime factors above about $2^{38}$ is not factored, and the query stays open.
- Exponents above 16 in one power, products above the degree 4,096, and numerals above 4,000 digits are not read.
- Some small queries use up the steps. For example, `720720 | x0*x1*x2*x3` with `720720 < x0*x1*x2*x3 < 2*720720` ends as `unknown` after some seconds, where a short argument refutes it.
- Residues other than zero (`x % 4 == 1`, `x % 4 > 0`), Boolean variables, integer if-then-else and symbolic moduli are outside the fragment.
- Each name needs a non-negative lower bound that an assertion states directly.
- `unsat` trusts Z3 for two kinds of questions: that a linear integer system has no solution (exponent systems, and the linear bounds of the pre-pass), and that the propositional formula has no further assignment. The rest is computed in Python with exact integers.
- The proofs are on paper. The rows of the pre-pass leave some queries open: it is sound and not complete.

### 6.4 Measurements

The table compares the solver with stock `z3_default` (one second per query) on the hard queries of the census ([census-report.md](census-report.md)). The solver runs without the Z3 fallback. The texts of 6 of the 170 hard factored-product queries are not committed, and new runs of the tests did not produce them again, so they are not measured.

| Queries | Solver | Number | `sat` | `unsat` | Open | Median ms | p95 ms | Max ms | Total s |
|---|---|---|---|---|---|---|---|---|---|
| Hard `QF_MDO` | `solve_qf_mdo` | 177 | 104 | 73 | 0 | 4.4 | 7.8 | 18.1 | 0.81 |
| Hard `QF_MDO` | stock Z3 | 177 | 100 | 69 | 8 | 10.9 | 332.1 | 1,044.3 | 11.82 |
| Hard factored product | `solve_factored` | 164 | 116 | 43 | 5 | 17.4 | 44.5 | 492.9 | 5.38 |
| Hard factored product | stock Z3 | 164 | 112 | 38 | 14 | 19.4 | 1,008.0 | 1,013.7 | 20.65 |

- No answer contradicts stock Z3.
- Of the 8 hard `QF_MDO` queries that stock Z3 leaves open, the solver settles all 8. Of the 14 factored-product queries that it leaves open, the pre-pass settles 11. The pre-pass leaves 2 open that stock Z3 settles.
- One test contributes most of the factored-product queries ([census-report.md](census-report.md)), so this rate says little about other programs. On 1,387 factored-product queries of every difficulty, captured in new runs of the tests, the pre-pass settles 1,312 (94.6%) and stock Z3 1,353 (97.5%). On the 4,439 captured `QF_MDO` queries the solver settles all of them, and stock Z3 4,400.

So the gain for `QF_MDO` is completeness, a checked model, and a short time that does not vary much. It is not a large number of new answers, because stock Z3 with one second settles most of these queries too.

The command below makes the table for the committed queries. With the full corpus ([benchmarks/README.md](benchmarks/README.md)) in a directory, give it that directory.

```sh
uv run python -m experimental.tensor_nia.solver_benchmark experimental/tensor_nia/benchmarks/queries
```

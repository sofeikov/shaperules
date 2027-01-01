# Algebraic graph repair and tensor-adapter synthesis

This page describes the algebra behind the two graph-level synthesis tools in shaperules: zero-copy tensor-adapter synthesis (`sr.synthesize_adapter` in `shaperules.adapters`) and whole-DAG shape repair (`sr.repair_graph` in `shaperules.graph`, backed by `shaperules._demand`). Both follow one invariant: algebraic synthesis proposes candidates, and the forward rule engine proves them ($\text{Synthesize} \implies \text{ForwardProve}$). For usage examples, see [Adapters](../guide/adapters.md) and [Graph repairs](../guide/graph-repairs.md).

## 1. Shared algebraic foundations

Both tools operate over the same symbolic objects:

**Symbolic sizes and admissible assignments under `Facts`.** Let $\mathcal{D}$ be the set of symbolic sizes (`PolyForm` over non-negative integer atoms and floored divisions, plus non-negative integer literals, without `ANY`). Sizes form a commutative semiring $(\mathcal{D}, +, \cdot, 0, 1)$. A `Facts` object $F$ restricts variable assignments to an admissible set $\Omega_F \subseteq \mathbb{Z}_{\ge 0}^k$ satisfying every equality, bound, exclusion, and divisibility constraint in $F$. Two sizes $a, b \in \mathcal{D}$ are equivalent under $F$ when they agree on every admissible assignment:

$$a \equiv_F b \iff \forall \mathbf{v} \in \Omega_F,\; a(\mathbf{v}) = b(\mathbf{v}).$$

Exact divisibility under $F$ is $b \mid_F a$, meaning $a(\mathbf{v})$ is a multiple of $b(\mathbf{v})$ on all of $\Omega_F$. In code, `dims.equal(a, b, F)` and `dims.exact_div` are sound decision procedures for $\equiv_F$ and $\mid_F$: a `True` or non-`None` result proves the relation on all of $\Omega_F$, while `False` or `None` means "not proven". The solvers also use `at_least`, `at_most`, `can_be`, and `never_negative`.

*Example:* With `Facts().equal("c", "2*h").at_least("h", 1)`, every assignment in $\Omega_F$ has `c == 2*h >= 2`, so $c \equiv_F 2h$, $h \mid_F c$, and $\text{at\_least}_F(c, 2)$ holds.

**Shapes and volumes.** A ranked symbolic shape of rank $r \ge 0$ is a tuple $S = (d_0, \dots, d_{r-1}) \in \mathcal{D}^r$. Its element count (volume) is the commutative product:

$$\operatorname{vol}(S) = \prod_{i=0}^{r-1} d_i \in \mathcal{D}, \qquad \operatorname{vol}(()) = 1.$$

Here `()` is a 0-d scalar holding 1 element, while an empty array has a `0` axis and volume `0`. Defining $\operatorname{vol}(()) = 1$ keeps volume multiplicative ($\operatorname{vol}(S_1 \mathbin{\Vert} S_2) = \operatorname{vol}(S_1) \cdot \operatorname{vol}(S_2)$) and ensures `reshape`, `squeeze`, and `expand_dims` between `(1,)` and `()` conserve element count.

**Strided layouts as affine coordinate maps.** A `Layout` $L = (S, \sigma, o)$ pairs shape $S = (d_0, \dots, d_{r-1})$ with signed strides $\sigma = (\sigma_0, \dots, \sigma_{r-1}) \in \mathcal{Z}^r$ and offset $o \in \mathcal{Z}$, mapping each index tuple $x \in \mathcal{B}(S) = \prod_{i=0}^{r-1} \{0, \dots, d_i - 1\}$ to a buffer offset:

$$\phi_L(x_0, \dots, x_{r-1}) = o + \sum_{i=0}^{r-1} x_i \sigma_i.$$

As recorded in [Layouts](layouts.md), a layout claims only the addresses $\phi_L(x)$ for $x \in \mathcal{B}(S)$: axes with $d_i \equiv_F 1$ fix $x_i = 0$ so $\sigma_i$ does not matter, and any $d_k \equiv_F 0$ makes $\mathcal{B}(S) = \emptyset$.

**Computation DAGs (`Chain`).** A `Chain` $G = (I, V, E)$ holds named input shapes $I = \{k \mapsto S_k\}$ (with optional input layouts $L_k$) and topologically ordered steps $V = (v_0, \dots, v_{n-1})$. Each step $v_i$ calls a rule $f_i$ on operands referencing $I \cup \{v_0, \dots, v_{i-1}\}$ with static parameters $\theta_i \in \Theta_{f_i}$. Its forward transfer function is $\vec{f}_i(S_{e_{i,1}}, \dots, S_{e_{i,m_i}}; \theta_i) \in \text{Outcome}[\text{Shape}]$.

**Trusted proof kernel.** Algebraic solvers may over-approximate when proposing candidates. Every returned `Adapter` or `GraphRepair` is verified forward through shaperules's exact rules (under the active `Dialect`), `shaperules.layout`, and `sr.requires(..., no_copy=True)` under $F$. The layout an `EdgeEdit` starts from is tracked through the repaired chain with the rules of `no_copy=True` and left open where they do not know it. Soundness never depends on completeness of the search.

## 2. Strided layout morphism algebra (`synthesize_adapter`)

An **adapter** sits between a producer (with shape and optional strided `Layout` $L_{\text{src}} = (S, \sigma, o)$) and a consumer expecting shape $T = (t_0, \dots, t_{q-1})$. It bridges the shape mismatch with value-preserving, volume-preserving view ops without copying when possible. The algebra models general **strided row-major (C-order) memory layouts**, independently of any runtime's API syntax. Because `Layout` does not model runs of axes, `synthesize_adapter` refuses shapes containing runs.

### 2.1 View primitives as coordinate-map morphisms

Each canonical operation in `AdapterOp = {transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` acts on modes $(d_i, \sigma_i)$ through four elementary morphisms:

1. **Split (mode refinement):** Replaces one mode $(d, \sigma)$ with $d \equiv_F a \cdot b$ by two adjacent modes $((a, b\sigma), (b, \sigma))$. Every $x \in [0, a b)$ writes uniquely as $x = q b + r$ with $q \in [0, a)$ and $r \in [0, b)$, so $x \sigma = q(b\sigma) + r\sigma$. Split is unconditionally zero-copy for any stride $\sigma$, including negative or zero strides.
2. **Permute:** Reorders modes $(d_i, \sigma_i)_{i=0}^{r-1} \mapsto (d_{\pi(i)}, \sigma_{\pi(i)})_{i=0}^{r-1}$ for $\pi \in S_r$. Permuting $\mathcal{B}(S)$ preserves the buffer image of $\phi_L$ and is unconditionally zero-copy.
3. **Unit insert / delete (`expand_dims` / `squeeze`):** Inserts $(1, 0)$ at any axis position, or removes a mode $(d_i, \sigma_i)$ with $d_i \equiv_F 1$. Because $x_i = 0$ on $\mathcal{B}(S)$, both preserve $\phi_L$ identically and are unconditionally zero-copy.
4. **Merge (mode coarsening):** Replaces two adjacent modes $(d_u, \sigma_u), (d_v, \sigma_v)$ with $(d_u d_v, \sigma_v)$ in row-major (C-order) traversal, where the inner coordinate $x_v$ varies fastest. As shown in [Layouts](layouts.md), $x_u \sigma_u + x_v \sigma_v = (x_u d_v + x_v) \sigma_v$ for all $(x_u, x_v) \in [0, d_u) \times [0, d_v)$ **if and only if** the coalescence condition holds:

$$C(u, v) \;\equiv\; (\sigma_u = d_v \sigma_v) \;\lor\; (d_u \le 1) \;\lor\; (d_v \le 1) \;\lor\; \bigvee_{k=0}^{r-1} (d_k = 0).$$

*Example:* A C-order matrix `Layout((m, n), (n, 1))` satisfies $\sigma_0 = d_1 \sigma_1$ ($n = n \cdot 1$) and merges to `(m*n,)` zero-copy; its transpose `Layout((m, n), (1, m))` has $1 \neq n \cdot m$, so merging copies unless $m \le 1$ or $n \le 1$.

### 2.2 Coalescence normal form and the coalescence digraph

**Block coalescence.** Strip modes with $d_i \equiv_F 1$ (keeping one size-1 mode if all modes are 1). Merge adjacent modes $(i, i+1)$ whenever $\sigma_i \equiv_F d_{i+1} \sigma_{i+1}$ into a contiguous super-mode $(M_b, s_b)$ with $M_b = \prod_{k \in b} d_k$ and $s_b = \sigma_{\text{last}(b)}$. The resulting layout $L^{\text{coal}}$ is the **coalesced normal form** of $L$: any non-empty C-order layout collapses to $(\operatorname{vol}(S), 1)$, while transposed or sliced layouts keep their maximal contiguous blocks.

**Coalescence digraph.** Given atomic modes $\mathcal{A} = \{(a_1, \tau_1), \dots, (a_m, \tau_m)\}$ with no $a_k \equiv_F 1$, define the directed **coalescence digraph** $\mathcal{G}_{\text{coal}}(\mathcal{A}) = (\mathcal{A}, E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?})$ over distinct atoms $u \neq v$:

$$(u \to v) \in E_{\text{coal}}^{+} \iff \tau_u \equiv_F a_v \tau_v,$$

$$(u \to v) \in E_{\text{coal}}^{?} \iff (u \to v) \notin E_{\text{coal}}^{+} \;\land\; \neg \text{proven\_false}_F\big((\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)\big).$$

Each conditional edge $(u \to v) \in E_{\text{coal}}^{?}$ carries the guard $\kappa(u, v) \equiv (\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)$. When $\tau_u$ and $a_v \tau_v$ are proven unequal and $\text{at\_least}_F(a_u, 2) \land \text{at\_least}_F(a_v, 2)$, no edge $u \to v$ exists: merging $u$ before $v$ copies on non-empty tensors.

*Example:* For `Layout((B, D, H), (D*H, 1, D))`, $\tau_H = D = D \cdot \tau_D$ adds a proven edge $(H \to D) \in E_{\text{coal}}^{+}$, while $(D \to H)$ is only in $E_{\text{coal}}^{?}$, so `(H, D)` is the unique unconditional zero-copy merge order.

**Lemma (Zero-copy merge characterization).** *Suppose target axis $t_j = \prod_{p=1}^{\ell} a_{k_p}$ merges atomic modes $(k_1, \dots, k_\ell)$ in that order, with no shape dimension proven $0$. Then the merge is:*

1. *unconditionally zero-copy under $F$ if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+}$ for all $1 \le p < \ell$;*
2. *guarded zero-copy if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ for all $1 \le p < \ell$, with guard $\big(\bigwedge_{p=1}^{\ell-1} \kappa(k_p, k_{p+1})\big) \lor \bigvee_i (d_i = 0)$ (refined by `requires(..., no_copy=True)`);*
3. *a proven copy if some consecutive pair $(k_p, k_{p+1})$ has no edge in $\mathcal{G}_{\text{coal}}(\mathcal{A})$ and $\text{at\_least}_F(d_i, 1)$ holds for all $i$.*

Finding a zero-copy merge order for a target group $G_j$ therefore reduces to finding a directed Hamiltonian path in the induced subgraph $\mathcal{G}_{\text{coal}}(\mathcal{A})|_{G_j}$.

### 2.3 The Three-Phase Canonical Factorization Theorem

**Theorem (Three-Phase View Factorization).** *Every finite composition of `{transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` from source layout $L_{\text{src}} = (S, \sigma, o)$ to target shape $T$ with $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ is behaviorally equivalent (same coordinate map $\phi_{L_{\text{tgt}}}$ and equal or strictly weaker copy requirements) to a three-phase pipeline:*

$$L_{\text{src}} \xrightarrow{\;\text{Phase 1: Drop 1s + Split into atoms }\mathcal{A}\;} L_{\text{atoms}} \xrightarrow{\;\text{Phase 2: Permute }\pi \in S_m\;} L_{\text{aligned}} \xrightarrow{\;\text{Phase 3: Merge atoms + Insert 1s}\;} L_{\text{tgt}}.$$

*Proof sketch.* Three commutation laws reduce any view pipeline to this normal form:

1. **Unit axes commute out:** Deleting a size-1 mode (`squeeze`) commutes left past splits, permutations, and merges; inserting a size-1 mode (`expand_dims`) commutes right past permutations and merges.
2. **Splits commute left past permutations:** Permuting by $\pi$ and splitting axis $j$ into $(a, b)$ produces the same modes $((a, b\sigma_{\pi(j)}), (b, \sigma_{\pi(j)}))$ as splitting axis $\pi(j)$ first and applying the lifted permutation $\tilde{\pi}$.
3. **Common refinement eliminates intermediate merges:** Splitting both sides of an intermediate merge-then-split to their common factors before permuting either removes a false copy or preserves the exact stride relation. $\square$

*Example:* For `(B*H, T, D) -> (B, T, H*D)`, Phase 1 splits `B*H` into `(B, H)`, Phase 2 swaps axes 1 and 2 to `(B, T, H, D)`, and Phase 3 merges `(H, D)` into `H*D`.

### 2.4 Common multiplicative refinement and `mixes_axes`

To build the factorization, `adapters.py` computes a common multiplicative refinement over $(\mathcal{D}, \cdot, 1)$ under $F$, keeping track of source-to-target axis correspondence:

1. **Normalize under $F$:** Substitute equalities from $F$ binding a name to another name, constant, or monomial, and drop axes with $d_i \equiv_F 1$ from $S$ (giving $S'$) and $t_j \equiv_F 1$ from $T$ (giving $T'$).
2. **Factor modes into `PolyForm` atoms:** Treat plain integers as constant `PolyForm`s and apply uniform content-primitive factorization to every mode $p \in S' \cup T'$:

   $$p = c \cdot \left(\prod_k x_k^{e_k}\right) \cdot \tilde{p},$$

   where $c \in \mathbb{Z}_{\ge 1}$ is the integer GCD content, $\prod_k x_k^{e_k}$ is the monomial content, and $\tilde{p}$ is the primitive polynomial residual. Cross-axis divisibility between distinct primitive residuals uses `forms.exact_div`.

3. **Integer-content refinement:** Only when integer contents $c$ do not match 1-to-1 across matching symbolic factors, refine them by pairwise $\gcd$ (matching `(6)` against `(2, 3)` without needlessly splitting `(6, n) -> (n, 6)`).
4. **Partition atoms into target axes:** Each $t_j \in T'$ claims a disjoint subset $G_j \subseteq \mathcal{A}$ whose product equals $t_j$ under $F$, refining either the original source axes $S'$ directly (handling `(B, T, H*D) -> (B, H, T, D)`) or contiguous blocks of adjacent literal sizes (handling `(B, 4, 3, T) -> (B, 2, T, 6)`). Blocks of symbolic sizes are tried only when nothing else is found.

**`Adapter.mixes_axes`.** This field reports whether the net effect of a pipeline cuts a source axis and joins part of it with part of another source axis. `_mixes_axes` tracks each source axis through the steps in row-major order: a piece moves whole when it divides the target axis's remaining size and splits when the remaining size divides the piece. A pipeline mixes axes when a result axis combines pieces from two source axes and at least one of them is not whole. `False` is a proof over all admissible sizes; ambiguous or empty-shape pairs such as `(0, 5) -> (0, 6)` return `True`.

*Example:* `(3, 4) -> (2, 6)` has no axis-preserving pipeline because `4` splits into `2` and `2`, and one piece joins `3`.

**Flat-reshape fallback.** When $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ and no other pipeline passes the shape proof, `synthesize_adapter` emits `reshape(T)` directly and verifies it like any other candidate. Negative sizes (including `-1`) are refused with `ValueError`, and a size that $F$ makes negative, as `b-1` with `b == 0`, gives an empty `Adapters`: no array has that shape.

**Whole-block reshape.** A block of all axes follows no axis, so step 4 does not cut it. Where every size is literal, the source is contiguous and `reshape(T)` mixes no axes, as for `(2, 2, 4) -> (4, 2, 1, 2)`, the first pass adds it: step 3 leaves matching sizes uncut, so no partition finds it.

### 2.5 Ordering, lowering, and worked examples

Given a partition $(G_0, \dots, G_{q'-1})$ of $\mathcal{A}$:

1. **Intra-group ordering:** Order each group $G_j$ along a directed Hamiltonian path in $E_{\text{coal}}^{+}$ first (unconditional zero-copy), else in $E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ (guarded zero-copy), else in canonical index order (proven copy). Search stops after `_MAX_PATH_NODES = 1000` partial paths and skips graphs with two sources or two sinks.
2. **Split-axis chunk ordering:** Try orders of the pieces of a split axis that preserve contiguous joins first (treating stride-0 modes as interchangeable), up to `_MAX_CHUNK_ORDERS = 36` per partition.
3. **Partition enumeration:** Depth-first search runs in four passes (axis-preserving views, axis-preserving, views, then all), visiting target axes ordered by their factors so permuting target axes never loses a view at a cap. The last two passes add only pipelines that mix axes, unless a name may be 0 or 1 alone: `n*n` is then `n`, and a pipeline they find may keep the axes.
4. **Global permutation $\pi$:** Concatenating ordered groups gives $\tilde{\mathcal{A}} = G_0^{\text{ord}} \mathbin{\Vert} \dots \mathbin{\Vert} G_{q'-1}^{\text{ord}}$, fixing $\pi \in S_m$ without $m!$ search.
5. **Lowering to `AdapterStep`:** Phase 1 emits one `reshape(S_atoms)` only when a source axis splits. Phase 2 emits the cheapest op allowed by the active library (`None`, `swapaxes`, `moveaxis`, or `transpose`). Phase 3 emits one `reshape(T)` if any group has two or more atoms; when $\pi = \text{id}$, Phases 1 and 3 collapse into a single op. Without a trailing `reshape`, unit axes stay in place and excess units use `squeeze` or `expand_dims` (one step per axis where a library like torch accepts only one axis).

| Source $L_{\text{src}}$ (strides) | Target $T$ | Coalescence / Refinement | Canonical steps (`AdapterStep`) | `view` / `guard` |
|---|---|---|---|---|
| `(B, T, H*D)` C-order `(T*H*D, H*D, 1)` | `(B, H, T, D)` | Splits `H*D -> (H, D)` with strides `(D, 1)`; $\pi = (0, 2, 1, 3)$ | `reshape((B, T, H, D)); swapaxes(1, 2)` | `Known(True)` |
| `(B, H, T, D)` C-order `(H*T*D, T*D, D, 1)` | `(B, T, H*D)` | Atoms `(B, H, T, D)`, $\pi = (0, 2, 1, 3)$, merge `(H, D)` needs $H \to D$ ($\tau_H = T D$ vs $D \cdot 1$) | `swapaxes(1, 2); reshape((B, T, H*D))` | `Unknown`, guard $B = 0 \lor H = 0 \lor T \le 1 \lor D = 0 \lor H = 1 \lor D = 1$ |
| `Layout((B, D, H), (D*H, 1, D))` | `(B, H*D)` | $\tau_H = D = D \cdot \tau_D \implies (H \to D) \in E_{\text{coal}}^{+}$; path orders `(H, D)` | `swapaxes(1, 2); reshape((B, H*D))` | `Known(True)` |
| `(B, 4, 3, T)` C-order `(12*T, 3*T, T, 1)` | `(B, 2, T, 6)` | Coalesces `(4, 3) -> (12, T)`; refines `12 -> (2, 6)` with strides `(6*T, T)`; $\pi = (0, 1, 3, 2)$ | `reshape((B, 2, 6, T)); swapaxes(2, 3)` | `Known(True)` |

### 2.6 Proof verification, `complete`, and best-first ranking

Every lowered pipeline passes two verification layers (sharing a 4,096-unit view-proof budget across candidates in one `synthesize_adapter` call, with each walk capped at 3,072 units):

1. **Shape proof (dialect-aware):** Walk every step forward through the active `Dialect`'s shape rules under `facts`, dropping any pipeline where a step is not `Known` or the final shape does not equal `expect` under `facts`.
2. **Layout proof (strided row-major model):** When `prove_view=True` for NumPy, walk the pipeline through `shaperules.layout` from `layout` (plus `_kept_layout` for joins whose every edge lies in $E_{\text{coal}}^{+}$). When a `Reshaped` step answers `Unknown`, call `sr.requires(..., facts=facts, expect=expect, no_copy=True)`. `Adapter` stores both `guard` and `complete`: `TRUE` gives `Known(True)`, `FALSE` with `complete=True` gives `Known(False)`, and anything else (including budget exhaustion) stays `Unknown`. When `prove_view=False` or for non-NumPy dialects, non-identity pipelines return `guard=FALSE`, `complete=False`, and `view=Unknown` (the identity remains a proven view).

Valid adapters sort deterministically by:

$$\text{order}(A) = (\text{mixes\_axes},\; \text{view\_class},\; \lvert A.\text{steps} \rvert,\; \text{reshapes}(A),\; \text{inversions}(A),\; \text{move}(A),\; \text{canonical}(A.\text{steps})),$$

where `view_class` orders `Known(True)` (0), `Unknown` (1), `Known(False)` (2), `inversions` counts reversed pairs of pieces from the same cut axis or equal-sized separate axes, and `move` orders no move (0), `swapaxes` (1), `moveaxis` (2), `transpose` (3). Candidates sit in a best-first heap under lower bounds of their key (using a concrete witness assignment to lower-bound `view_class`), so proofs run only as needed and `max_candidates=k` always returns the exact prefix of the full list. A lower bound of `Known(False)` is itself the proof of a copy, so it takes nothing from the budget. `truncated` tries the pipelines that are left until one passes the shape proof, and with `zero_copy=True` the layout proof too.

## 3. Bidirectional abstract interpretation (`repair_graph`)

Whole-DAG shape repair runs bidirectional abstract interpretation on a `Chain`. A forward pass computes proven shapes on valid prefixes and unaffected branches. A backward pass propagates **shape demands** (weakest shape preconditions) from `expect` and failing nodes across a bounded meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$, letting local algebraic solvers repair any node or edge in the DAG. The edit after which the chain runs needs no demand: it is found by walking the suspect step forward with holes in its argument ([Sketches](#33-sketches-steps-with-holes)).

### 3.1 The shape-demand meet-semilattice

A bounded meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$ is a partially ordered set of constraints where every pair has a unique greatest lower bound: $A \sqsubseteq B$ means $\gamma(A) \subseteq \gamma(B)$, $\sqcap$ is commutative, associative, and idempotent, $\top$ allows every shape, and $\bot$ allows none ($\gamma(\bot) = \emptyset$).

**Axis-slot semilattice $\mathcal{S}$.** An axis constraint is one of $\{\bot_{\text{slot}}, \operatorname{Exact}(d), \operatorname{Bcast}(d), \operatorname{AtLeast}(k), \operatorname{AtMost}(k), \top_{\text{slot}}\}$ ($d \in \mathcal{D}$, $k \in \mathbb{Z}_{\ge 0}$), with concretization:

- $\gamma_{\text{slot}}(\top_{\text{slot}}) = \mathcal{D}$;
- $\gamma_{\text{slot}}(\operatorname{AtLeast}(k)) = \{x \in \mathcal{D} \mid \text{at\_least}_F(x, k)\}$;
- $\gamma_{\text{slot}}(\operatorname{AtMost}(k)) = \{x \in \mathcal{D} \mid \text{at\_most}_F(x, k)\}$;
- $\gamma_{\text{slot}}(\operatorname{Bcast}(d)) = \{x \in \mathcal{D} \mid x \equiv_F 1 \lor x \equiv_F d\}$ (normalized with $\operatorname{Bcast}(1) = \operatorname{Exact}(1)$);
- $\gamma_{\text{slot}}(\operatorname{Exact}(d)) = \{x \in \mathcal{D} \mid x \equiv_F d\}$;
- $\gamma_{\text{slot}}(\bot_{\text{slot}}) = \emptyset$.

| $s_1 \sqcap_{\text{slot}} s_2$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
|---|---|---|---|---|
| $\top_{\text{slot}}$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
| $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(\max(k_1, k_2))$ | $\operatorname{Exact}(d_2)$ if $k_1 \ge 2 \land \text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $k_1 \ge 2 \land \text{at\_most}_F(d_2, k_1-1)$; else $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ if $\text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $\text{at\_most}_F(d_2, k_1 - 1)$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Bcast}(d_1)$ | $\operatorname{Bcast}(d_1)$ | (symmetric) | $\operatorname{Bcast}(d_1)$ if $d_1 \equiv_F d_2$; $\operatorname{Exact}(1)$ if $d_1 \not\equiv_F d_2$ and both can be $1$; else $\bot_{\text{slot}}$ | $\operatorname{Exact}(d_2)$ if $d_2 \equiv_F 1 \lor d_2 \equiv_F d_1$; $\bot_{\text{slot}}$ if proven apart and $d_2 \not\equiv_F 1$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Exact}(d_1)$ | $\operatorname{Exact}(d_1)$ | (symmetric) | (symmetric) | $\operatorname{Exact}(d_1)$ if $d_1 \equiv_F d_2$; $\bot_{\text{slot}}$ if $\text{unequal}_F(d_1, d_2)$; else keep symbolic check |

**Shape-demand semilattice $\mathcal{L}$.** A `ShapeDemand` is a triple $(P, \nu, r_{\min})$: a rank pattern $P \in \{\top_{\text{rank}}, \bot_{\text{rank}}, \operatorname{Fixed}(s_0, \dots, s_{r-1}), \operatorname{Suffix}(s_0, \dots, s_{k-1})\}$, a volume invariant $\nu \in \mathcal{D} \cup \{\top_{\text{vol}}\}$, and a minimum rank $r_{\min} \in \mathbb{Z}_{\ge 0}$. Steps that take operands of more than one rank (such as torch's `reduce` on 0-d or 1-d inputs, or any axis-mapping step whose output rank is open) produce finite joins (`PatternKind.ANY_OF`), keeping up to 12 distinct options before widening. Meeting $D_1 \sqcap D_2$ intersects components, aligns `Fixed` and `Suffix` from the right, and cross-tightens a single open slot in `Fixed` against `Numel(N)` via `dims.exact_div`.

**Galois soundness invariant.** For every rule $f$, the backward adjoint $\overleftarrow{f}_j$ takes $S_{\neq j}$ (never the operand's own potentially broken shape $S_j$) and is a sound over-approximation:

$$\forall S_1, \dots, S_m, \forall \theta \in \Theta_f:\quad \vec{f}(S_1, \dots, S_m; \theta) = \text{Known}(R) \land R \in \gamma(D_{\text{out}}) \implies S_j \in \gamma\big(\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta)\big).$$

### 3.2 Seven algebraic op families

The shape rules group into seven families in `src/shaperules/_demand.py`. Axis-mapping ops (group actions, reductions, `squeeze`, `expand_dims`, basic `index`, `cumulative`, `partition`, `argpartition`, `diff`, `pad`, `tile`, `repeat`) share `_axiswise_backward`, which queries the active library's forward rule on fresh symbolic names and inverts the resulting axis formulas directly—so library quirks need no duplicate table.

**Open ranks.** A `matmul` or a broadcast asks for the last sizes of its operand and leaves the rank open. `_open_rank_backward` then asks the rule at each operand rank $0, \dots, m$ by itself, where $m$ is one more than the largest rank in the chain (less where a join of 12 options or the limit of 32 axes leaves no room for it), and joins the answers, the ranks seen in the chain first. All ranks past $m$ share one more option, the tail, which keeps the whole demand where the rule returns its operand, and else the volume and the least rank. Every rank is in one of these parts and each part is over-approximated, so $m$ changes how sharp the demand is, and no $m$ makes it refuse an operand that gives the output.

The tail rests on one property of the rules: from some rank $r_0$ on (`_named_rank`), a rule does the same at every rank, and one that refuses $r_0 + 1$ axes refuses all larger ranks. A rule reads the rank only to place the axes it names and to compare it with the length of a parameter. Where the axes named reach $a$ axes in from the front and $b$ from the back, an operand of $a + b$ axes has all of them and none is reached from both sides. Below that, a refusal says nothing about larger ranks: `reduce` over `(3, -2, -3)` refuses 5 and 6 axes, where two of the axes meet, and takes 4 and 7. So $r_0$ is the larger of $a + b$ and the longest parameter. Where $r_0 + 1$ is refused, as by `transpose` with `axes` or `pad` with one pair per axis, the ranks up to $r_0$ are all there are and the join has no tail.

A join of ranks reaches `concatenate` and `stack` as one demand per rank. Where their proven operands agree with one of these, the others are no output of theirs and are left out; where they agree with none, one operand is at fault and each demand stands on its own.

| Family | Rules | Backward adjoint $\overleftarrow{f}(D_{\text{out}})$ | Local solver $\text{solve}_f(S_{\text{in}}, D_{\text{out}})$ |
|---|---|---|---|
| **Group actions** | `transpose`, `swapaxes`, `moveaxis` | Invert rule axis map: $\pi^{-1}$ on `Fixed` slots, at each rank if `Suffix` | Augmenting-path bipartite matchings of $S_{\text{in}}$ against $D_{\text{out}}$ (proven edges first) |
| **Broadcast monoid** | `broadcast`, `where`, `clip`, `broadcast_to`, `broadcast_arrays` | Right-aligned inverse against sibling $B$: `Bcast(t)` if $B_j \equiv_F t$, `Exact(t)` if $B_j \equiv_F 1$ | For `broadcast_to`, solve `target` directly from $D_{\text{out}}$ |
| **Contractions** | `matmul`, `dot`, `inner`, `tensordot`, `vecdot`, `outer` | Fix contracted axis to sibling size, slice free axes, invert batch dims | Exchange operands (`matmul`, `dot`, `inner`, `tensordot`) or solve `axes` |
| **Projections & injections** | `reduce`, `reduce_shape`, `arg_reduce`, `squeeze`, `expand_dims`, `index` | Invert rule axis map: $\top_{\text{slot}}$ or `AtLeast(1)` at dropped axes, `Exact(1)` at squeezed axes | DP subsequence alignment in $O(\lvert S_{\text{in}} \rvert \cdot \lvert D_{\text{out}} \rvert)$; toggles `keepdims`, solves `axis`, swaps `i` $\leftrightarrow$ `slice(i, i+1)` / `None` |
| **Volume-preserving** | `reshape`, `ravel` | Push `Numel(vol(D_out))` when all slots are `Exact` | Solve `newshape` directly using `exact_div` or one `-1`, then axis permutations |
| **Affine / additive axes** | `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`, `diff`, `pad`, `tile`, `repeat` | Exact match off-axis (meeting known siblings first); exact inverse on `axis` | For `concatenate` and `stack`, match off-axis dims to solve `axis` in $O(r)$; none for the others, whose arguments only a sketch gives |
| **Shape-preserving** | `cumulative`, `partition`, `argpartition`, `like`, `searchsorted` | Identity $D_{\text{in}} = D_{\text{out}}$ (`Numel(t_0)` when `axis=None`) | None: a sketch lists `axis` and `kth` |

### 3.3 Sketches: steps with holes

A demand says what the rest of the chain asks of a step, and it loses whatever a later step leaves open: `concatenate` says nothing about the size of its axis, so no demand tells that a class token needs a 1 there. A **sketch** (`src/shaperules/_sketch.py`) asks nothing backward. It is the suspect step with something else in its argument, walked forward through the steps that read it. What may stand in an argument depends on what the argument is, never on the rule (`SORTS`), so one table of parameter names covers every rule, among them `pad`, `tile`, `repeat`, `diff`, `cumulative` and `partition`, which have no local solver.

**Finite arguments** (axes, orders of axes, flags, keys, `diff.n`, `kth`) are listed: each other value they can have, axes counted from the end where you count so, up to one new axis more than you wrote, and for a key those one item away from yours or with a `None` moved. Every one listed is run. A step without an argument it needs is left to the local solvers.

**Sizes, repetitions and widths** (`newshape`, `target`, `reps`, `repeats`, `pad_width`) get a hole for each number, a fresh name $h_0, \dots, h_{m-1}$. As a step may give a result of another rank, one sketch is made for each rank in the chain and for those near the number of sizes written, where the demand on the step allows that rank. Then:

1. *Walk.* The chain from that step on is walked as `requires` walks it, under *generic* facts: yours, and every name at 2 or more where they allow it. This leaves out the paths that hold only at sizes 0 and 1. Each path that reaches the end holds under a condition over the holes.
2. *Solve.* The equations of the condition are solved one hole at a time: an equation with one hole left gives it, to the first power and by exact division, or fails. An equation that several holes share, such as the element count of a `reshape`, gives one of them, each in turn, once the others take a **hint**: the sizes you wrote laid over the holes in their order, the widths as `pad` reads them, or the sizes of the operand. So where a later `reshape` joins several axes of a `pad` with more than one wrong width, the equation holds all of them, and the widths meant may not be found.
3. *Prove.* Each solution is a candidate and no more. It is run forward under your own facts, not the generic ones, as every other edit is.

For `reshape(q, (B, T, H))` before `transpose` and a `matmul` with `(B, H, D, S)`, the sketch of rank 4 is `(#0, #1, #2, #3)`. The walk asks `#2 == H`, `#3 == D`, `#0 == B` and `#0*#1*#2*#3 == B*T*H*D`, and these give `(B, T, H, D)`.

Solutions for sizes, repetitions and widths are kept up to one changed entry more than the nearest that is proven (`SLACK`). An edit farther from your call than that is not listed. Two choices keep to what a user means: a `-1` you wrote in `newshape` stays where the rule proves the shape with one, and no width is proposed that may be negative, which torch would take as a cut, unless one of yours may be.

Only a step that the failure depends on is sketched. A `reshape` or `broadcast_to` that asks for every size gives them whatever it reads, so an edit that reaches the failing step only through such a step changes nothing there. That keeps long chains cheap: with 255 steps that reshape to and fro, only the last one is walked.

A sketch gives only an edit after which the chain runs. The demands and local solvers of the last section still give the edits that need another one after them, those that run only under a guard, and all edits of a step for which no sketch is proven. Where one is, the solvers' own proven edits of that step are not listed, whatever `max_edits` is. A chain past a limit of the sketches ([Caps](#5-complexity-and-deterministic-caps)) is so left with the solvers' repairs, not with none.

The table counts, over the 11 programs of `tests/test_sketch.py` with each argument broken in every way listed there, how often the original step is among the repairs without adapters:

| | Broken chains | Any repair, demands only | Original listed, demands only | Original first, demands only | Any repair, with sketches | Original listed, with sketches | Original first, with sketches |
|---|---|---|---|---|---|---|---|
| No `expect` | 129 | 77 | 62 | 52 | 129 | 129 | 107 |
| With `expect` | 146 | 110 | 109 | 104 | 146 | 146 | 135 |

### 3.4 Blame propagation, drafts, and guarded repairs

Given a `Chain`, optional `expect`, and facts $F$:

1. **Forward and reverse passes:** Evaluate steps topologically to record `Known` shapes and the first failing index $f_{\text{fail}}$ (plus shapes of steps independent of $v_{f_{\text{fail}}}$). Seed $D_{v_{n-1}}$ from `expect` (expanding runs up to one more than the chain's max rank plus a `Suffix` tail) and local precondition demands at $v_{f_{\text{fail}}}$. Walk backward combining consumer demands with $\sqcap$ and pruning on $\bot$.
2. **Diamond self-interference:** When node $v$ feeds two or more operands of a downstream node $w$, `_has_self_interference` relaxes $w$'s adjoint to a sibling-free over-approximation for the node demand while keeping the sibling known for single-edge adapter demands.
3. **Unified draft search (`max_edits >= 1`):** Edits reference the user's original step indices through immutable drafts (virtual edge adapters never renumber steps). A single best-first loop expands drafts up to `max_edits` and `max_states`, replacing any non-minimal repair by its smallest proven subset and deduplicating equivalent normalized calls. Each step up to the first one that fails gets the edits its sketches give, then those of the local solvers where they are needed. Once some draft is proven, the drafts with an edit already get no sketches, since a walk costs more than a demand.
4. **What a draft is, and how it runs:** A draft is the tuple of steps that differ from the user's chain, and its run holds only the shapes that differ from that chain's. Let $c$ be the shapes that the steps up to $i$ have in a draft and not in the user's chain, cut to those that a step after $i$ reads (the last step is read by `expect`). A rule's answer depends only on the call and on the shapes it reads, so two drafts with the same $(i, c)$ and no edit after $i$ go on alike: same shapes, same first failure, same standing. `_Search.run` looks up how the chain goes on by that pair, once for each edited step, and `_Search.follow` finds it by asking again only the steps that read a changed shape, and those the user's chain fails on. No run is kept for a draft. The walks of guarded repairs are shared in the same way.
5. **Edge-adapter insertion (`EdgeEdit`, `allow_insert=True` by default):** Instantiates target shapes solving $D_e$ (from slots and from axis permutations of $S_u$) and runs `synthesize_adapter(S_u, T_e, layout=L_u, facts=facts, prove_view=prove_view)` last—only for the top-ranked repairs until `max_candidates` are found. When `prove_view=True` under NumPy, $L_u$ follows `chains._given_by` using the `no_copy=True` layout rules; when `prove_view=False`, layout tracking is skipped for non-input steps.
6. **Guarded repairs (`allow_guarded=False` by default):** When `allow_guarded=True`, drafts are walked after the main search (capped by `max_walks`) using `chains._step_paths`, producing one conditional `GraphRepair` per `(guard, step trails)` path while keeping plain proven repairs first in the same order.

## 4. Module layout and ranking contract

To avoid the function-vs-module import collision of `shaperules.repairs`, synthesis lives in separate modules:

- `src/shaperules/_demand.py`: `SlotDemand`, `ShapeDemand`, `meet`, backward adjoints, and local solvers for all seven op families.
- `src/shaperules/_step_edits.py`: the local solvers that `_demand.py` calls for one step.
- `src/shaperules/_sketch.py`: `Sketch`, the arguments a step may have (`listed`, `sketches`), the solution of the holes (`solved`), and `changed_entries`, the distance between two arguments.
- `src/shaperules/adapters.py`: `AdapterOp`, `AdapterStep`, `Adapter` (`view`, `guard`, `complete`, `mixes_axes`, `zero_copy`), and `synthesize_adapter`.
- `src/shaperules/graph.py`: `StepEdit`, `EdgeEdit`, `GraphRepair`, and `repair_graph`.
- `src/shaperules/__init__.py` and `src/shaperules/_dialect.py`: re-export the public names and expose `Dialect.synthesize_adapter` and `Dialect.repair_graph` delegating to the active library's rules.

Valid `GraphRepair` results sort deterministically by:

1. proof class (rules-proven, then path-proven, then conditional);
2. turn (the first 4 conditional repairs per candidate, then the rest);
3. fewer edits (`0` first for valid graphs);
4. `StepEdit` before `EdgeEdit`;
5. edits that keep the shape asked for by `reshape` or `broadcast_to`, then those that keep the axes before those that mix them (`mixes_axes`);
6. nearness to your call (below);
7. for an `EdgeEdit`, the `view` class and the inversions;
8. input-name preservation in `result`;
9. minimal node disturbance (fewer lost names, smaller rank change, no extra size-1 axes);
10. earliest edited step index and canonical edit text.

**Nearness.** A fault is a slip, so the call meant is the one closest to the call written. In this order: no axes you gave turned to `None`, which flattens or drops them all; fewer entries of an argument changed, added or left out, where two entries exchanged count as one, and so do all axes put in another order and the two operands exchanged; fewer of the names you wrote left out; and fewer sizes from nowhere, those met nowhere else in the chain or written once more in an argument that has them already. So a class token `(1, D)` becomes `(B, 1, D)`, one entry more, before `(B, D, D)`, and `concatenate` over a wrong axis gets another axis before `None`. An entry added and an entry changed count the same. Where nothing later in the list tells such edits apart, the text decides: for a `reduce` over a wrong axis, `(1, 2)` comes before `2`.

## 5. Complexity and deterministic caps

| Stage | Distinct dims | Symmetry worst case | Deterministic cap |
|---|---|---|---|
| Layout coalescence and atom factoring | $O(r \cdot \text{terms})$ | $O(r \cdot \text{terms})$ | `forms.MAX_TERMS` |
| Atom partitioning into target groups | $O(m \cdot q)$ | Exponential in $m$ | Per pass: 256 partitions, 20,000 partial, 512 new pipelines |
| Coalescence-graph ordering | $O(\ell^2)$ | $O(\ell!)$ if degenerate | 1,000 partial paths; first proven, else guarded, else canonical |
| Order of split-axis pieces | $O(1)$ | $O(\ell!)$ per split axis | 36 orders per partition |
| Proofs of adapters | One per adapter returned | One per candidate | `max_candidates = 64`, plus 128 beyond returned; 4,096-unit view-proof budget |
| Forward + backward lattice pass | $O(\lvert V \rvert \cdot r_{\max})$ | $O(\lvert V \rvert \cdot r_{\max})$ | One linear pass per state |
| Local solver (permutation / subsequence) | $O(r^2)$ | Polynomial per listed result | `max_local_solutions = 32` (12 after first edit) |
| Listed arguments of a sketch | $O(r^2)$ for one or two axes, $O(r)$ keys per item | $O(r!)$ orders, $2^r$ sets of axes | Every order up to 5 axes (`_MAX_ORDERED_RANK`), more by the local solver; every set of 3 axes or more only where there are at most 100 of that length (`_MAX_SETS`), else those with one axis added, left out or changed; 1,024 keys (`_MAX_KEYS`) |
| Holes of a sketch | One walk per rank tried | Paths double with each hole that may be 1 | The steps nearest to the failure, as long as they and the steps after each of them come to 4,096 in a search (`_MAX_WALKED`); 16 holes for the sizes of a result (`_MAX_RANK`), each taken as 2 or more past 6 (`_MAX_UNIT_HOLES`); 256 paths per walk |
| Solving a sketch | $O(m \cdot \text{hints})$ | Exponential in the shared equations | 24 ways to lay your sizes over the holes (`_MAX_HINTS`), 2,048 tries (`_MAX_TRIED`), 64 steps kept (`_MAX_SOLUTIONS`) |
| Adapter targets | $O(r^2)$ | $O(r^2)$ | 256 shapes inspected, 12 kept per kind (8 after first edit) |
| Search over drafts | $O((b \cdot \lvert V \rvert)^k)$ | Pruned by $\bot$ meets | `max_edits` (default `1`), `max_states = 512`, `max_walks = 256` (32 for $k > 1$) |

A search keeps the edited steps of each draft it meets, the rules' answers by call and operand shapes, up to 1,024 shared answers of each kind (`_MAX_KEPT`: how the chain goes on after an edit, and the paths of a draft), and the shape of every step for each repair it finds. It keeps no shapes for the other drafts, which are most of them. Its memory still has no fixed bound: more steps and more edits make more drafts.

A cap of a sketch ends that sketch only. What it can cost is an edit: a sum over three of ten axes where you wrote one comes from the local solver or not at all, and so does a size that must be 1 in a result of 7 axes or more. Where no edit of a step is proven, the local solvers are asked, so a cap alone does not take a repair they find. By choice rather than by a cap, an index by arrays gets no other key, and a step whose operand has a run of axes gets no other axes from a sketch.

All caps stop deterministically in canonical order. With typical distinct dimensions and $n = \lvert V \rvert$ steps of max rank $r$, single-edit `repair_graph` runs in $O(n r^2 + M n r)$ for $M$ surviving candidates, plus the walks of the sketches: one per rank tried for each step that the failure depends on, over all steps after it, so $O(n^2)$ steps up to the limit above, and `synthesize_adapter` runs in $O(r \cdot \text{terms} + m^2)$ (plus `requires` guard cost only when a reshape is `Unknown`).

## 6. How it is checked

All four test modules run against NumPy in the standard test suite:

- `tests/test_adapters.py`: Draws symbolic shape pairs, random view chains producing non-trivial `Layout`s, and consistent `Facts`. Checks exact shape `expect`, `np.shares_memory` against `view` and `guard`/`complete`, `mixes_axes` against concrete element positions on `np.arange`, `max_candidates=k` prefix consistency, and permutation invariance.
- `tests/test_demand.py`: Checks commutativity, associativity, idempotence, and cross-tightening of `meet`, Galois soundness across all seven op families, and independence of each adjoint from the operand's own shape across every library. For demands of open rank, enumerates calls of every axis-mapping rule in every library to hold the property the tail rests on, and checks operands of more and of fewer axes than the ranks asked about.
- `tests/test_graph_repairs.py`: Executes every returned `GraphRepair` step by step on NumPy arrays (including `allow_guarded=True` chains), verifies that plain repairs come first in the same order, checks mutation completeness for 1- and 2-edit faults, and asserts minimality and non-overlapping edits. It also compares the run of every draft of a search with a plain walk that asks each step in turn, and bounds the number of items a search holds on a 48-step guarded chain.
- `tests/test_sketch.py`: Checks the arguments listed, the solution of the holes and the ranking. Breaks one argument at a time of 11 programs that between them hold most rules, and asserts that the original step is among the repairs of every one, and first in more than 90% with `expect` and 80% without. A property test breaks random chains, asserts that each has a repair (but for a wrong `pad` with a `reshape` after it, as above), and runs the repairs in NumPy.

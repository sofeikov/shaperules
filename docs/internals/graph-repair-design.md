# Algebraic graph repair and tensor-adapter synthesis: design

[issue #241]: https://github.com/sofeikov/shaperules/issues/241

This page specifies an algebraic design for the two graph-level synthesis problems in [issue #241]: whole-DAG shape repair (`repair_graph`) and zero-copy tensor-adapter synthesis (`synthesize_adapter`). Both build directly on `shaperules`'s existing symbolic stack (`PolyForm`, `Facts`, `Condition`, `Layout`, `Chain`, and `requires`). Both follow one invariant: algebraic synthesis proposes candidates, and the forward rule engine proves them ($\text{Synthesize} \implies \text{ForwardProve}$).

## 1. Shared algebraic foundations

Both parts of this design work over the same symbolic objects in `shaperules`.

**Symbolic sizes and admissible assignments under `Facts`.** Let $\mathcal{D}$ be the set of symbolic sizes (`PolyForm` over non-negative integer atoms and floored divisions, plus non-negative integer literals, without `ANY`). Sizes form a commutative semiring $(\mathcal{D}, +, \cdot, 0, 1)$. A `Facts` object $F$ restricts the variable assignments to an admissible set $\Omega_F \subseteq \mathbb{Z}_{\ge 0}^k$ that satisfies every equality, bound, exclusion, and divisibility rule in $F$. Two sizes $a, b \in \mathcal{D}$ are equivalent under $F$ when they evaluate to the same integer on every admissible assignment:

$$a \equiv_F b \iff \forall \mathbf{v} \in \Omega_F,\; a(\mathbf{v}) = b(\mathbf{v}).$$

Reasoning under $F$ treats equivalent expressions as the same size (the quotient $\mathcal{D}/{\equiv_F}$). Likewise, exact divisibility under $F$ is $b \mid_F a$, meaning $a(\mathbf{v})$ is a multiple of $b(\mathbf{v})$ on all of $\Omega_F$. In code, `dims.equal(a, b, F)` and `dims.exact_div` are **sound** decision procedures for $\equiv_F$ and $\mid_F$: a `True` or non-`None` result proves the relation on all of $\Omega_F$, while `False` or `None` means "not proven". We also use the sound predicates $\text{at\_least}_F(d, k)$, $\text{at\_most}_F(d, k)$, $\text{can\_be}_F(d, k)$, and $\text{never\_negative}_F(d - d')$ from `shaperules.dims` and `shaperules.facts`.

*Example:* With `Facts().equal("c", "2*h").at_least("h", 1)`, every assignment in $\Omega_F$ has `c == 2*h >= 2`, so `c` $\equiv_F$ `2*h`, `h` $\mid_F$ `c`, and $\text{at\_least}_F(\text{c}, 2)$ holds.

**Shapes and volumes.** A ranked symbolic shape of rank $r \ge 0$ is a tuple $S = (d_0, \dots, d_{r-1}) \in \mathcal{D}^r$. Its element count (volume) is the commutative product:

$$\operatorname{vol}(S) = \prod_{i=0}^{r-1} d_i \in \mathcal{D}, \qquad \operatorname{vol}(()) = 1.$$

Here `()` is a 0-d scalar that holds 1 element, not an empty array. An empty array has a `0` axis, such as `(0,)` or `(0, 3)`, and has volume `0`. Defining $\operatorname{vol}(()) = 1$ keeps volume multiplicative ($\operatorname{vol}(S_1 \mathbin{\Vert} S_2) = \operatorname{vol}(S_1) \cdot \operatorname{vol}(S_2)$) and ensures `reshape`, `squeeze`, and `expand_dims` between `(1,)` and `()` conserve element count.

**Strided layouts as affine coordinate maps.** A `Layout` $L = (S, \sigma, o)$ of rank $r$ pairs $S = (d_0, \dots, d_{r-1})$ with signed strides $\sigma = (\sigma_0, \dots, \sigma_{r-1}) \in \mathcal{Z}^r$ (polynomials with possibly negative coefficients) and offset $o \in \mathcal{Z}$. It maps each index tuple $x \in \mathcal{B}(S) = \prod_{i=0}^{r-1} \{0, \dots, d_i - 1\}$ to a buffer offset:

$$\phi_L(x_0, \dots, x_{r-1}) = o + \sum_{i=0}^{r-1} x_i \sigma_i.$$

As recorded in [Layouts](layouts.md), a layout claims only the addresses $\phi_L(x)$ for $x \in \mathcal{B}(S)$: axes with $d_i \equiv_F 1$ fix $x_i = 0$ so $\sigma_i$ does not matter, and any $d_k \equiv_F 0$ makes $\mathcal{B}(S) = \emptyset$.

**Computation DAGs (`Chain`).** A `Chain` $G = (I, V, E)$ holds named input shapes $I = \{k \mapsto S_k\}$ (with optional input layouts $L_k$) and topologically ordered steps $V = (v_0, \dots, v_{n-1})$. Each step $v_i$ calls rule $f_i \in \text{\_SHAPE\_RULES}$ on operands referencing $I \cup \{v_0, \dots, v_{i-1}\}$ with static parameters $\theta_i \in \Theta_{f_i}$. Its forward transfer function is $\vec{f}_i(S_{e_{i,1}}, \dots, S_{e_{i,m_i}}; \theta_i) \in \text{Outcome}[\text{Shape}]$.

**Trusted proof kernel.** Algebraic solvers may over-approximate when generating candidates. Every returned `Adapter` or `GraphRepair` is checked forward through `shaperules`'s exact rules (under the active `Dialect`), `shaperules.layout`, and `sr.requires(..., no_copy=True)` under $F$. The layout an `EdgeEdit` starts from is followed through the repaired chain with the rules of `no_copy=True`, and is left open where they do not know it. Soundness never relies on completeness of the algebraic search.

## 2. Part I: Strided layout morphism algebra (`synthesize_adapter`)

An **adapter** sits between a **producer** (an existing tensor or upstream op whose output has shape and layout $L_{\text{src}} = (S, \sigma, o)$) and a **consumer** (a downstream op or interface that expects shape $T = (t_0, \dots, t_{q-1})$). It bridges that shape mismatch with value-preserving view ops, without changing elements and ideally without copying the buffer. Synthesizing an adapter under facts $F$ factors a coordinate-preserving map $L_{\text{src}} \to L_{\text{tgt}}$ over canonical view ops. The algebra models general **strided row-major (C-order) memory layouts** (as used by NumPy, PyTorch, and MLX), independently of any single runtime's API syntax.

### 2.1 View primitives as coordinate-map morphisms

Each canonical operation in `AdapterOp = {transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` acts on modes $(d_i, \sigma_i)$ through four elementary layout morphisms:

1. **Split (mode refinement):** Replaces one mode $(d, \sigma)$ with $d \equiv_F a \cdot b$ by two adjacent modes $((a, b\sigma), (b, \sigma))$. Every $x \in [0, a b)$ writes uniquely as $x = q b + r$ with $q \in [0, a)$ and $r \in [0, b)$, so $x \sigma = q(b\sigma) + r\sigma$. Split is **unconditionally zero-copy** for any stride $\sigma$, including negative or zero strides.
2. **Permute:** Reorders modes $(d_i, \sigma_i)_{i=0}^{r-1} \mapsto (d_{\pi(i)}, \sigma_{\pi(i)})_{i=0}^{r-1}$ for $\pi \in S_r$. Permuting $\mathcal{B}(S)$ preserves the buffer image of $\phi_L$ and is **unconditionally zero-copy**.
3. **Unit insert / delete (`expand_dims` / `squeeze`):** Inserts $(1, 0)$ at any axis position, or removes a mode $(d_i, \sigma_i)$ with $d_i \equiv_F 1$. Because $x_i = 0$ on $\mathcal{B}(S)$, both preserve $\phi_L$ identically and are **unconditionally zero-copy**.
4. **Merge (mode coarsening):** Replaces two adjacent modes $(d_u, \sigma_u), (d_v, \sigma_v)$ with $(d_u d_v, \sigma_v)$ in row-major (C-order) traversal, where the inner coordinate $x_v$ varies fastest. As shown in [Layouts](layouts.md), the offset $x_u \sigma_u + x_v \sigma_v$ equals $(x_u d_v + x_v) \sigma_v$ for all $(x_u, x_v) \in [0, d_u) \times [0, d_v)$ **if and only if** the **coalescence condition** holds:

$$C(u, v) \;\equiv\; (\sigma_u = d_v \sigma_v) \;\lor\; (d_u \le 1) \;\lor\; (d_v \le 1) \;\lor\; \bigvee_{k=0}^{r-1} (d_k = 0).$$

*Example:* A C-order matrix `Layout((m, n), (n, 1))` satisfies $\sigma_0 = d_1 \sigma_1$ ($n = n \cdot 1$) and merges to `(m*n,)` zero-copy; its transpose `Layout((m, n), (1, m))` has $1 \neq n \cdot m$, so merging copies unless $m \le 1$ or $n \le 1$.

When `broadcast_to` is enabled (Section 7, Decision 4), a fifth primitive **broadcast** replaces $(1, *)$ with $(d, 0)$, which is also zero-copy under strided layouts.

### 2.2 Coalescence normal form and the coalescence digraph

Given a layout $L = (S, \sigma, o)$ and facts $F$:

**Block coalescence.** Strip modes with $d_i \equiv_F 1$ (if all modes are $1$, keep one size-$1$ mode). Merge adjacent modes $(i, i+1)$ whenever $\sigma_i \equiv_F d_{i+1} \sigma_{i+1}$ into a contiguous super-mode $(M_b, s_b)$ with $M_b = \prod_{k \in b} d_k$ and $s_b = \sigma_{\text{last}(b)}$. The resulting layout $L^{\text{coal}}$ is the **coalesced normal form** of $L$. It collapses contiguous sub-tensors into single modes without losing any view property: any non-empty C-order layout collapses to $(\operatorname{vol}(S), 1)$, while transposed or sliced layouts keep their maximal contiguous blocks.

**Refined atomic modes and the coalescence digraph.** Suppose $L$ (or a split refinement of $L$) decomposes into atomic modes $\mathcal{A} = \{(a_1, \tau_1), \dots, (a_m, \tau_m)\}$ with no $a_k \equiv_F 1$. Define the directed **coalescence digraph** $\mathcal{G}_{\text{coal}}(\mathcal{A}) = (\mathcal{A}, E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?})$ over distinct atoms $u \neq v$:

$$(u \to v) \in E_{\text{coal}}^{+} \iff \tau_u \equiv_F a_v \tau_v,$$

$$(u \to v) \in E_{\text{coal}}^{?} \iff (u \to v) \notin E_{\text{coal}}^{+} \;\land\; \neg \text{proven\_false}_F\big((\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)\big).$$

Each conditional edge $(u \to v) \in E_{\text{coal}}^{?}$ carries the local guard $\kappa(u, v) \equiv (\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)$. When $\tau_u$ and $a_v \tau_v$ are proven unequal and $\text{at\_least}_F(a_u, 2) \land \text{at\_least}_F(a_v, 2)$, no edge $u \to v$ exists: merging $u$ before $v$ copies on non-empty tensors.

*Example:* For `Layout((B, D, H), (D*H, 1, D))`, $\tau_H = D = D \cdot \tau_D$ creates a proven edge $(H \to D) \in E_{\text{coal}}^{+}$, while $(D \to H)$ is only in $E_{\text{coal}}^{?}$ (when $D \le 1$ or $H \le 1$), so `(H, D)` is the unique unconditional zero-copy merge order.

**Lemma (Zero-copy merge characterization).** *Suppose target axis $t_j = \prod_{p=1}^{\ell} a_{k_p}$ merges atomic modes $(k_1, \dots, k_\ell)$ in that order, with no shape dimension proven $0$. Then the merge is:*

1. *unconditionally zero-copy under $F$ if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+}$ for all $1 \le p < \ell$;*
2. *guarded zero-copy if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ for all $1 \le p < \ell$, with guard $\big(\bigwedge_{p=1}^{\ell-1} \kappa(k_p, k_{p+1})\big) \lor \bigvee_i (d_i = 0)$ (refined by `requires(..., no_copy=True)`);*
3. *a proven copy if some consecutive pair $(k_p, k_{p+1})$ has no edge in $\mathcal{G}_{\text{coal}}(\mathcal{A})$ and $\text{at\_least}_F(d_i, 1)$ holds for all $i$.*

This works identically for any strided layout (C-order, F-order, or transposed). Finding a zero-copy merge order for a target group $G_j$ reduces to finding a directed Hamiltonian path in the induced subgraph $\mathcal{G}_{\text{coal}}(\mathcal{A})|_{G_j}$.

### 2.3 The Three-Phase Canonical Factorization Theorem

**Theorem (Three-Phase View Factorization).** *Every finite composition of `{transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` from source layout $L_{\text{src}} = (S, \sigma, o)$ to target shape $T$ with $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ is behaviorally equivalent (producing the same coordinate map $\phi_{L_{\text{tgt}}}$ and equal or strictly weaker copy requirements) to a pipeline in three canonical phases:*

$$L_{\text{src}} \xrightarrow{\;\text{Phase 1: Drop 1s + Split into atoms }\mathcal{A}\;} L_{\text{atoms}} \xrightarrow{\;\text{Phase 2: Permute }\pi \in S_m\;} L_{\text{aligned}} \xrightarrow{\;\text{Phase 3: Merge atoms + Insert 1s}\;} L_{\text{tgt}}.$$

*Proof sketch.* Three commutation laws reduce any view pipeline to this normal form:

1. **Unit axes commute out:** Deleting a size-$1$ mode (`squeeze`) commutes left past splits, permutations, and merges; inserting a size-$1$ mode (`expand_dims`) commutes right past permutations and merges.
2. **Splits commute left past permutations:** Permuting by $\pi$ and splitting axis $j$ into $(a, b)$ produces the same modes $((a, b\sigma_{\pi(j)}), (b, \sigma_{\pi(j)}))$ as splitting axis $\pi(j)$ first and applying the lifted permutation $\tilde{\pi}$.
3. **Common refinement eliminates intermediate merges:** If an intermediate `reshape` merges modes $(u, v)$ and a later `reshape` splits the product across another boundary, splitting both to their common factors before permuting either removes a false copy (when $(u, v)$ did not coalesce) or preserves the exact stride relation (when $\sigma_u = d_v \sigma_v$). $\square$

*Example:* For `(B*H, T, D) -> (B, T, H*D)`, Phase 1 splits `B*H` into `(B, H)`, Phase 2 swaps axes `1` and `2` to `(B, T, H, D)`, and Phase 3 merges `(H, D)` into `H*D`.

### 2.4 Common multiplicative refinement over `PolyForm` and `Facts`

To build the Three-Phase Factorization, we compute a **common multiplicative refinement** between source modes and target modes over $(\mathcal{D}, \cdot, 1)$ under $F$. The refinement keeps the correspondence between source axes and target axes, so each pipeline can say what it does to the axes:

1. **Normalize under $F$:** Substitute equalities from $F$ that bind one name to another or to a constant or monomial, and drop axes with $d_i \equiv_F 1$ from $S$ (giving $S'$) and $t_j \equiv_F 1$ from $T$ (giving $T'$).
2. **Factor modes into `PolyForm` atoms:** Treat plain integers as constant `PolyForm`s (no separate integer branch is needed). Apply one uniform content-primitive factorization to every mode $p \in S' \cup T'$:

   $$p = c \cdot \left(\prod_k x_k^{e_k}\right) \cdot \tilde{p},$$

   where $c \in \mathbb{Z}_{\ge 1}$ is the GCD of all coefficients (integer content), $\prod_k x_k^{e_k}$ is the monomial content, and $\tilde{p}$ is the primitive polynomial residual ($\tilde{p} = 1$ for plain integers and monomials). Check cross-axis divisibility between distinct primitive residuals $\tilde{p}$ via `forms.exact_div`.

3. **Integer-content refinement:** Only when integer contents $c$ do not match 1-to-1 across matching symbolic factors, refine them by pairwise $\gcd$ (for example, matching `(6)` against `(2, 3)`, or `(4, 3)` against `(2, 6)` inside a coalesced block). Keeping $c$ intact first avoids needlessly splitting coarse sizes like `6` in `(6, n) -> (n, 6)`.
4. **Partition atoms into target axes:** Each $t_j \in T'$ claims a disjoint subset $G_j \subseteq \mathcal{A}$ whose product equals $t_j$ under $F$:
   - **From the source axes:** $\mathcal{A}$ refines the original source axes $S'$ directly. This handles `(B, T, H*D) -> (B, H, T, D)` and `(B, H, T, D) -> (B, T, H*D)`.
   - **From contiguous blocks:** $\mathcal{A}$ also refines the modes in which adjacent literal sizes are joined, as $L_{\text{src}}^{\text{coal}}$ joins them. This handles contiguous block re-factoring such as `(B, 4, 3, T) -> (B, 2, T, 6)`. The whole tensor is never read as one block. Blocks of symbolic sizes are tried only when nothing else is found.

**Mixed axes.** `Adapter.mixes_axes` says whether a pipeline cuts an axis and joins a piece of it with a piece of another axis. It is a fact about the steps, not about how the search found them. `_mixes_axes` follows each source axis through the steps as a list of pieces. A `reshape` reads all pieces in row-major order and shares them among the new axes: a piece goes to an axis whole where its size divides what the axis still needs, and is cut where the size still needed divides the piece. At the end, an axis is whole when its pieces lie beside each other, in their order, in one axis. The pipeline mixes axes when an axis of the result holds pieces of two source axes and one of the two is not whole.

- Only the net effect counts. `(4, 3) -> (12,) -> (4, 3)` mixes nothing, since the second step cuts where the first one joined.
- An axis proven to be 1 has no piece, so it is never cut or joined.
- A plain `reshape((3, 4))` of `(4, 3)` cuts at 3 and at 4, neither of which divides the other. Its elements cross the border of the two axes, so it mixes them.
- `False` is a proof for every size that $F$ allows. Where neither size is proven to divide the other, as for names that no fact relates or for `(0, 5) -> (0, 6)`, the answer is `True`.

*Example:* `(3, 4) -> (2, 6)` has no pipeline that keeps the axes: 4 is cut into 2 and 2, and one of the two joins 3.

**Flat-reshape fallback:** When $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ holds and no other pipeline passes the shape proof, emit `reshape(T)` directly and prove it as the others. A target gives every size: `-1` is refused with `ValueError`, as every negative size is, since the shape rule of `reshape` already works it out for a caller who wants a flat reshape.

**Scope of volume-conserving size changes.** Three cases arise when sizes change while $\operatorname{vol}(S) = \operatorname{vol}(T)$:

- Dropping and re-adding a size-$1$ axis (such as `(B, 1, D) -> (B, D, 1)`) conserves every element and is handled cleanly by Phases 1 and 3.
- Equal-volume view reshapes—concrete `(3, 2) -> (2, 3)` (`swapaxes`, never the bare `reshape`), polynomial identities `(n*n - 1,) -> (n - 1, n + 1)` (factored via `forms.exact_div`, with the forward proof enforcing `n >= 1`), or empty shapes `(0, 5) -> (0, 6)` (the zero-copy fallback)—all satisfy the view model.
- Non-view pairs that discard and re-add elements (such as `diff` then `pad` taking `n -> n - 1 -> n`, or `reduce` then `broadcast_to`) alter data values. They are outside `synthesize_adapter` and are handled by `repair_graph` using each op's backward adjoint.

Ranking by what a pipeline does to the axes is critical. On `(N*M, 4, 3) -> (N, M, 3, 4)`, a bare `reshape((N, M, 3, 4))` is shorter than `reshape((N, M, 4, 3)); swapaxes(2, 3)` and as zero-copy, yet it **scrambles the axes** 4 and 3. Ranking pipelines that keep the axes first ensures that the second one comes first.

### 2.5 Constructive ordering, canonical op lowering, and worked examples

Given a partition $(G_0, \dots, G_{q'-1})$ of the refined atoms $\mathcal{A}$:

1. **Constructive intra-group ordering:** For each target axis $t_j$ with atom set $G_j$, inspect the induced coalescence subgraph $\mathcal{G}_{\text{coal}}(\mathcal{A})|_{G_j}$:
   - Order $G_j$ along a directed Hamiltonian path in $E_{\text{coal}}^{+}$ first (unconditional zero-copy);
   - Else order along a directed Hamiltonian path in $E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ (guarded zero-copy);
   - Else fall back to canonical index order (proven copy).

   The search for a path stops after `_MAX_PATH_NODES = 1000` partial paths. It does not start when two atoms have no edge in, or two have no edge out: only the first atom of a path can lack the one and only the last the other.
2. **Order of the pieces of a split axis:** Each order of the atoms that one source axis is cut into gives another layout, and only some of them keep a view. For a view, a target axis that joins atoms of several modes takes the innermost atom of the first mode, the modes between whole, and the outermost atom of the last mode. The search derives these places from the edges between the source modes and tries every order of the atoms left free. Modes of stride 0 are interchangeable: any atom of one can stand beside any atom of another. Without the demand for a view, the order of the target axes comes first and then the other orders, up to `_MAX_CHUNK_ORDERS = 36` for each partition.
3. **Order of the partitions:** One depth-first enumeration fills the target axes one after the other. It runs in passes: partitions that keep the axes and give a view, partitions that keep the axes, partitions that give a view, and all partitions. It takes the target axes in the order of their factors, not of their places. A budget therefore cuts it off at the same partitions however the target is permuted, so swapping two target axes does not lose a view.
4. **Global permutation $\pi$:** Concatenating the ordered groups gives the aligned atom sequence $\tilde{\mathcal{A}} = G_0^{\text{ord}} \mathbin{\Vert} \dots \mathbin{\Vert} G_{q'-1}^{\text{ord}}$, which fixes $\pi \in S_m$ directly with no $m!$ search. When repeated dims allow several matchings (such as `(n, n) -> (n, n)`), each one is a candidate, with the identity first.
5. **Lowering to canonical view ops (`AdapterStep`):** Lower the three phases into `shaperules`'s library-neutral op IR (`AdapterStep`, using the same op names as `Chain`—rendering `np.`, `torch.`, `jnp.`, or `mx.` syntax belongs in a thin client formatter, not in the solver):
   - **Phase 1:** If any source axis splits (or block-coalesces and splits), emit one `reshape(S_atoms)`. A block that is cut back into the axes it joins is not split, so no step reshapes to the shape the array already has.
   - **Phase 2:** Lower $\pi$ to the cheapest single op: `None` for $\pi = \text{id}$, `swapaxes(i, j)` for a single swap, `moveaxis(s, d)` for a single axis move, or `transpose(pi)` otherwise. The search asks the active library's own `swapaxes` rule about a small call first. Where the rule does not prove it, as for the Array API, which has no such function, a swap is lowered as a `moveaxis` or a `transpose`.
   - **Phase 3:** If any group has two atoms or more, emit one `reshape(T)`, which also places the unit axes. When $\pi = \text{id}$, collapse Phases 1 and 3 into a single `reshape(T)` (or an empty identity).
   - **Unit axes:** Without a `reshape(T)` at the end, unit axes stay in the array and move with the others: $\pi$ is taken over them too. Phase 1 makes the unit axes of $T$ when it is there. Otherwise the unit axes of $S$ become those of $T$, and only the ones in excess need a `squeeze` before the move or an `expand_dims` after it. Where the library's rule does not prove an `expand_dims` with several axes, as for torch, each new axis gets a step of its own, from the first on. So `(1, A, B) -> (B, 1, A)` is `moveaxis(2, 0)`. Unit axes are interchangeable, so $\pi$ is not unique. `_axis_move` compares the two orders with one name for every unit axis, and so finds a swap or a move wherever one gives the shape: `(1, A, 1) -> (A, 1, 1)` is `swapaxes(0, 1)`. Where the unit axes have some freedom (some are in excess, Phase 1 makes them or Phase 3 drops them), `_one_move_away` tries every swap and every move.

**Four worked examples:**

| Source $L_{\text{src}}$ (strides) | Target $T$ | Coalescence / Refinement | Canonical steps (`AdapterStep`) | `view` / `guard` |
|---|---|---|---|---|
| `(B, T, H*D)` C-order `(T*H*D, H*D, 1)` | `(B, H, T, D)` | Splits `H*D -> (H, D)` with strides `(D, 1)`; $\pi = (0, 2, 1, 3)$ | `reshape((B, T, H, D)); swapaxes(1, 2)` | `Known(True)` |
| `(B, H, T, D)` C-order `(H*T*D, T*D, D, 1)` | `(B, T, H*D)` | Atoms `(B, H, T, D)`, $\pi = (0, 2, 1, 3)$, merge `(H, D)` needs $H \to D$ ($\tau_H = T D$ vs $D \cdot 1$) | `swapaxes(1, 2); reshape((B, T, H*D))` | `Unknown`, guard $B = 0 \lor H = 0 \lor T \le 1 \lor D = 0 \lor H = 1 \lor D = 1$ |
| `Layout((B, D, H), (D*H, 1, D))` | `(B, H*D)` | $\tau_H = D = D \cdot \tau_D \implies (H \to D) \in E_{\text{coal}}^{+}$; path orders `(H, D)` | `swapaxes(1, 2); reshape((B, H*D))` | `Known(True)` |
| `(B, 4, 3, T)` C-order `(12*T, 3*T, T, 1)` | `(B, 2, T, 6)` | Coalesces `(4, 3) -> (12, T)`; refines `12 -> (2, 6)` with strides `(6*T, T)`; $\pi = (0, 1, 3, 2)$ | `reshape((B, 2, 6, T)); swapaxes(2, 3)` | `Known(True)` |

### 2.6 Ranking contract and proof verification

Every lowered pipeline is checked in two clean layers:

1. **Shape proof (dialect-aware):** Walk every step forward through the active `Dialect`'s shape rules under `facts`. Drop any pipeline where a step is not `Known` or the final shape does not equal `target` under `facts`.
2. **Layout proof (strided row-major model):** Walk the pipeline through `shaperules.layout` from `initial_layout`. If a `Reshaped` step answers `Unknown`, call `sr.requires(_adapter_chain(steps, source, initial_layout), facts=facts, expect=target, no_copy=True)` to obtain a `Precondition`. Its `guard` is sufficient for a view, and exact only where its `complete` is True, so `Adapter` carries both fields. `view` follows from the two in one place: `TRUE` gives `Known(True)`, `FALSE` with `complete` gives `Known(False)`, and everything else gives `Unknown`. A guard of `FALSE` with paths left open is not a proven copy. For example, `(a, b, c, d, e, f, g, h) -> (a*c*e*g, b*d*f*h)` is a view where `b`, `d`, `f` and `h` are 1, but `requires` stops at too many cases. Dialects other than NumPy have no buffer model here: the guard is `FALSE`, `complete` is False and `view` is `Unknown`, except for the identity. They still get the same shape-proven pipelines from the 3-phase algebra.

   One case is proven here and not by `layout.reshape`. A join in which every axis is proven to continue the next one ($E_{\text{coal}}^{+}$, part 1 of the lemma in 2.2) keeps the buffer at every size. `layout.reshape` matches the axes from the front by their products, and gives up where a size may be 1 or not. `_kept_layout` checks the step itself, from the layout before it and the new shape, and gives the layout of the view.

Valid adapters are sorted deterministically by:

$$\text{order}(A) = (\text{mixes\_axes},\; \text{view\_class},\; \lvert A.\text{steps} \rvert,\; \text{reshapes}(A),\; \text{inversions}(A),\; \text{move}(A),\; \text{canonical}(A.\text{steps})),$$

where `mixes_axes` is the field of 2.4 (`False` first), `view_class` is `0` (`Known(True)`), `1` (`Unknown`), `2` (`Known(False)`), `inversions` counts pairs of pieces of the same cut source axis or equal-sized separate source axes reversed in the output, `move` is `0` without an axis move, `1` for `swapaxes`, `2` for `moveaxis` and `3` for `transpose`, and `canonical` is the text of the steps. The order says nothing about how a pipeline was found.

**Best-first search.** A proof can take most of a second, so candidates are proven only as they are needed. Each one waits in a heap under a lower bound of its key. All parts of the key but `view_class` are read from the steps. The lower bound of `view_class` comes from a **witness**, one assignment of sizes that $F$ allows: a pipeline that copies there is not a view at every size. A candidate is proven when it comes to the top of the heap, goes back under its true key, and is returned when it comes to the top again. A pass of the enumeration starts only when no candidate at hand is sure to come before all it can add. The lower bound of a pass says whether it keeps the axes, and nothing about views: the passes that look for views read them from proven strides, and a proof can find more where a size may be 0 or 1. For `(B, 2, 2) -> (2, 2*B)` with $B \le 1$, `swapaxes(0, 1); reshape((2, 2*B))` is a proven view that only the later pass finds. The result is one stream, and `max_candidates` says how much of it to take: a smaller number gives a prefix of the same list for less work. `("C*H*W", "C*H*W", "N") -> ("N", "C*H*W", "C*H*W")` with `max_candidates=1` takes one proof.

## 3. Part II: Bidirectional abstract interpretation on a shape-demand semilattice (`repair_graph`)

Whole-DAG shape repair runs **bidirectional abstract interpretation**. A forward pass computes proven shapes on valid prefixes and unaffected branches. A backward pass propagates **shape demands** (weakest shape preconditions) from the sink and failing nodes across a meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$, so local algebraic solvers can repair any node or edge in the DAG.

### 3.1 The shape-demand meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$

A **bounded meet-semilattice** $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$ is a partially ordered set of abstract constraints where every pair of constraints has a unique combined constraint (their greatest lower bound):

- **Order ($\sqsubseteq$):** $A \sqsubseteq B$ means $A$ is at least as strict as $B$, so every shape allowed by $A$ is allowed by $B$ ($\gamma(A) \subseteq \gamma(B)$).
- **Meet ($\sqcap$):** $A \sqcap B$ is the combined constraint ("both $A$ and $B$ hold"); it is commutative, associative, and idempotent.
- **Top ($\top$):** The weakest element (no constraint; $\gamma(\top)$ contains every shape, and $A \sqcap \top = A$).
- **Bottom ($\bot$):** The contradiction element (no shape satisfies it; $\gamma(\bot) = \emptyset$, and $A \sqcap \bot = \bot$).

*Example:* $\operatorname{Exact}(8) \sqsubseteq \operatorname{Bcast}(8) \sqsubseteq \top_{\text{slot}}$, $\operatorname{Bcast}(8) \sqcap \operatorname{AtLeast}(2) = \operatorname{Exact}(8)$, and $\operatorname{Exact}(8) \sqcap \operatorname{Exact}(4) = \bot_{\text{slot}}$.

**Axis-slot semilattice $\mathcal{S}$.** An axis constraint is an element of $\mathcal{S} = \{\bot_{\text{slot}}, \operatorname{Exact}(d), \operatorname{Bcast}(d), \operatorname{AtLeast}(k), \operatorname{AtMost}(k), \top_{\text{slot}}\}$ ($d \in \mathcal{D}$, $k \in \mathbb{Z}_{\ge 0}$), with concretization $\gamma_{\text{slot}} : \mathcal{S} \to \mathcal{P}(\mathcal{D})$:

- $\gamma_{\text{slot}}(\top_{\text{slot}}) = \mathcal{D}$ (any size);
- $\gamma_{\text{slot}}(\operatorname{AtLeast}(k)) = \{x \in \mathcal{D} \mid \text{at\_least}_F(x, k)\}$;
- $\gamma_{\text{slot}}(\operatorname{AtMost}(k)) = \{x \in \mathcal{D} \mid \text{at\_most}_F(x, k)\}$ (`diff(x, n=2)` gives an axis of size 0 from any size up to 2);
- $\gamma_{\text{slot}}(\operatorname{Bcast}(d)) = \{x \in \mathcal{D} \mid x \equiv_F 1 \lor x \equiv_F d\}$ (normalized with $\operatorname{Bcast}(1) = \operatorname{Exact}(1)$; in `broadcast(x, y)` against sibling `1`, `x` is unconstrained so it gets $\top_{\text{slot}}$, while `broadcast_to(x, 1)` gives $\operatorname{Exact}(1)$);
- $\gamma_{\text{slot}}(\operatorname{Exact}(d)) = \{x \in \mathcal{D} \mid x \equiv_F d\}$;
- $\gamma_{\text{slot}}(\bot_{\text{slot}}) = \emptyset$.

The slot meet $s_1 \sqcap_{\text{slot}} s_2$ is commutative, associative, and idempotent:

| $s_1 \sqcap_{\text{slot}} s_2$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
|---|---|---|---|---|
| $\top_{\text{slot}}$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
| $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(\max(k_1, k_2))$ | $\operatorname{Exact}(d_2)$ if $k_1 \ge 2 \land \text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $k_1 \ge 2 \land \text{at\_most}_F(d_2, k_1-1)$; else $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ if $\text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $\text{at\_most}_F(d_2, k_1 - 1)$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Bcast}(d_1)$ | $\operatorname{Bcast}(d_1)$ | (symmetric) | $\operatorname{Bcast}(d_1)$ if $d_1 \equiv_F d_2$; $\operatorname{Exact}(1)$ if $d_1 \not\equiv_F d_2$ and both can be $1$; else $\bot_{\text{slot}}$ | $\operatorname{Exact}(d_2)$ if $d_2 \equiv_F 1 \lor d_2 \equiv_F d_1$; $\bot_{\text{slot}}$ if proven apart and $d_2 \not\equiv_F 1$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Exact}(d_1)$ | $\operatorname{Exact}(d_1)$ | (symmetric) | (symmetric) | $\operatorname{Exact}(d_1)$ if $d_1 \equiv_F d_2$; $\bot_{\text{slot}}$ if $\text{unequal}_F(d_1, d_2)$; else keep symbolic check |

$\operatorname{AtMost}$ meets the others as $\operatorname{AtLeast}$ does, with the order turned round. $\operatorname{AtLeast}(k_1) \sqcap_{\text{slot}} \operatorname{AtMost}(k_2)$ is $\bot_{\text{slot}}$ if $k_1 > k_2$ and $\operatorname{Exact}(k_1)$ if they are equal. Otherwise the result would be an interval, which $\mathcal{S}$ does not hold, so it is one of the two.

**Shape-demand semilattice $\mathcal{L}$.** A shape demand $D \in \mathcal{L}$ is a triple $(P, \nu, r_{\min})$:

- $P$ is a **rank pattern**: $\top_{\text{rank}}$ (any rank/axes), $\bot_{\text{rank}}$ (unsatisfiable), $\operatorname{Fixed}(s_0, \dots, s_{r-1})$ (exact rank $r$ with slots $s_i \in \mathcal{S}$), or $\operatorname{Suffix}(s_0, \dots, s_{k-1})$ (rank $\ge 0$ whose last $k$ axes, left-padded with $1$ as right-aligned broadcasting does, match $s_0, \dots, s_{k-1}$);
- $\nu \in \mathcal{D} \cup \{\top_{\text{vol}}\}$ is a **volume invariant** $\operatorname{Numel}(N)$ requiring $\operatorname{vol}(S) \equiv_F N$;
- $r_{\min} \in \mathbb{Z}_{\ge 0}$ is a **minimum rank** constraint $\lvert S \rvert \ge r_{\min}$.

**Shape-level meet $D_1 \sqcap D_2$.** Meeting two demands intersects each component and cross-tightens:

1. **Rank-pattern meet $P_1 \sqcap P_2$:**
   - $\operatorname{Fixed}(s_0, \dots, s_{r_1-1}) \sqcap \operatorname{Fixed}(s'_0, \dots, s'_{r_2-1}) = \bot$ if $r_1 \neq r_2$, else $\operatorname{Fixed}(s_0 \sqcap_{\text{slot}} s'_0, \dots, s_{r-1} \sqcap_{\text{slot}} s'_{r-1})$.
   - $\operatorname{Fixed}(s_0, \dots, s_{r-1}) \sqcap \operatorname{Suffix}(t_0, \dots, t_{k-1})$ aligns from the right: for $j \in \{0, \dots, k-1\}$, $t_j$ meets $s_{r - k + j}$ if $r - k + j \ge 0$, or requires $1 \in \gamma_{\text{slot}}(t_j)$ when $r - k + j < 0$ (missing leading axes broadcast as $1$).
   - $\operatorname{Suffix}(s_0, \dots, s_{k_1-1}) \sqcap \operatorname{Suffix}(t_0, \dots, t_{k_2-1})$ aligns the shared tail via $\sqcap_{\text{slot}}$ and keeps the longer prefix.
2. **Volume meet $\nu_1 \sqcap \nu_2$:** $\operatorname{Numel}(N_1) \sqcap \operatorname{Numel}(N_2) = \bot$ if $\text{unequal}_F(N_1, N_2)$, else $\operatorname{Numel}(N_1)$.
3. **Cross-tightening ($\text{Fixed} \leftrightarrow \text{Numel}$):** If $P = \operatorname{Fixed}(s_0, \dots, s_{r-1})$ has $r - 1$ axes set to $\operatorname{Exact}(d_i)$ ($d_i \not\equiv_F 0$) and one open axis $s_j \in \{\top_{\text{slot}}, \operatorname{AtLeast}(k)\}$, and $\nu = \operatorname{Numel}(N)$ has quotient $q = N /_F \prod_{i \neq j} d_i$ from `dims.exact_div`, update $s_j \leftarrow s_j \sqcap_{\text{slot}} \operatorname{Exact}(q)$. If all $r$ axes are $\operatorname{Exact}(d_i)$, check $\prod_i d_i$ against $\nu$ and return $\bot$ if unequal.

**Joins.** One step may take operands of several ranks. torch's `reduce(x, axis=0)` gives `()` from `(n,)` and from `()`. Its demand is a finite join $D_1 \sqcup \dots \sqcup D_m$ (`PatternKind.ANY_OF`), which accepts what any of its options accepts. The options stay apart, likeliest first, so each one can still be solved for and turned into a target shape. A meet with a join is the join of the meets. An option that another one covers is dropped. More than 12 options are widened to one demand that accepts them all.

*Example:* Meeting $\operatorname{Fixed}(\operatorname{Exact}(B), \top_{\text{slot}}) \sqcap \operatorname{Suffix}(\operatorname{Bcast}(T))$ gives $\operatorname{Fixed}(\operatorname{Exact}(B), \operatorname{Bcast}(T))$; meeting $\operatorname{Fixed}(\operatorname{Exact}(B), \top_{\text{slot}}) \sqcap (\top_{\text{rank}}, \operatorname{Numel}(B \cdot D))$ cross-tightens the open axis to $\operatorname{Exact}(D)$.

**Galois soundness invariant.** For every rule $f$, the backward adjoint $\overleftarrow{f}_j$ on operand $j$ must be a **sound over-approximation**:

$$\forall S_1, \dots, S_m, \forall \theta \in \Theta_f:\quad \vec{f}(S_1, \dots, S_m; \theta) = \text{Known}(R) \land R \in \gamma(D_{\text{out}}) \implies S_j \in \gamma\big(\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta)\big).$$

*Example:* For `reshape(x, (B, D))` under $D_{\text{out}} = \operatorname{Fixed}(\operatorname{Exact}(B), \operatorname{Exact}(D))$, the adjoint returns $(\top_{\text{rank}}, \operatorname{Numel}(B \cdot D))$, which accepts `(B*D,)`, `(B, D)`, and `(D, B)` so no valid upstream shape is dropped.

The adjoint takes $S_{\neq j}$, not $S_j$. The shape operand $j$ has now is what the repair may change, and in a broken chain it is often wrong. The code binds the step's arguments by name and puts a marker in the place of operand $j$, so no adjoint can read its shape. A sibling whose shape is not known gets a marker too, and may then have any shape.

*Example:* In `[reshape(x, (2, 12)), reduce(0, axis=-1)]` with `expect=(2, 3)`, the demand on step `0` is $\operatorname{Fixed}(\operatorname{Exact}(2), \operatorname{Exact}(3), \top_{\text{slot}})$. The rank 3 comes from the rank of the output and the one axis reduced, not from the rank 2 that step `0` has.

Backward propagation uses two modes:

- **Fixed-parameter adjoint $\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta)$:** Keeps node $v$'s parameter $\theta$ fixed and pushes $D_{\text{out}}$ to operand $j$ so an upstream node can satisfy it.
- **Existential adjoint $\overleftarrow{f}_j^{\exists}(D_{\text{out}}, S_{\neq j}) = \bigsqcup_{\theta' \in \Theta_f} \overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta')$:** Used in multi-edit search when node $v$ itself may also change.

### 3.2 Algebraic op families: backward adjoints and local solvers

Nearly all 41 rules in `_SHAPE_RULES` group into **7 algebraic families**. Each family supplies its backward adjoint $\overleftarrow{f}$ and its local parameter solver $\text{solve}_f(S_{\text{in}}, D_{\text{out}})$:

| Family | Rules in `_SHAPE_RULES` | Backward adjoint $\overleftarrow{f}(D_{\text{out}})$ | Local solver $\text{solve}_f(S_{\text{in}}, D_{\text{out}})$ |
|---|---|---|---|
| **Group actions** | `transpose`, `swapaxes`, `moveaxis` | Ask the rule for the axis map: $\pi^{-1}$ on `Fixed` slots (or $\top_{\text{rank}}$ with $\nu$ preserved if `Suffix`) | Perfect matchings of $S_{\text{in}}$ with $D_{\text{out}}$, polynomial for each one listed — any rank |
| **Broadcast monoid** | `broadcast`, `where`, `clip`, `broadcast_to`, `broadcast_arrays` | Suffix-aligned inverse against sibling $B$: $\operatorname{Bcast}(t)$ if $B_j \equiv_F 1$, else $\top_{\text{slot}}$ if $B_j \equiv_F t$; with a sibling of unknown shape, $\operatorname{Bcast}(t)$ on every axis | For `broadcast_to`: solve `target` from $D_{\text{out}}$ at any DAG depth |
| **Contractions** | `matmul`, `dot`, `inner`, `tensordot`, `vecdot`, `outer` | Fix contracted axis to sibling's contracted size, slice free axes from $D_{\text{out}}$, invert batch dims | Exchange operands (`matmul`, `dot`, `inner`, `tensordot`), or solve `axes` (`tensordot`) |
| **Projections & injections** | `reduce`, `reduce_shape`, `arg_reduce`, `squeeze`, `expand_dims`, `index` | Ask the rule for the axis map: $\top_{\text{slot}}$ / $\operatorname{AtLeast}(1)$ at dropped axes, $\operatorname{Exact}(1)$ at squeezed axes; $\top$ for `index` | DP subsequence alignment of $S_{\text{in}}$ against $D_{\text{out}}$ in $O(\lvert S_{\text{in}} \rvert \cdot \lvert D_{\text{out}} \rvert)$ — any rank; toggles `keepdims`, solves `axis`, swaps `i` $\leftrightarrow$ `slice(i, i+1)` / `None` in `index` |
| **Volume-preserving** | `reshape`, `ravel` | Push $\operatorname{Numel}(\operatorname{vol}(D_{\text{out}}))$ upstream when $D_{\text{out}}$ is `Fixed` with exact slots | Solve `newshape` from $S_{\text{in}}$ and $D_{\text{out}}$ (filling one $\top_{\text{slot}}$, or one entry as written, with the exact quotient or `-1`) at any DAG depth; then new orders of the axes |
| **Affine / additive axes** | `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`, `diff`, `pad`, `tile`, `repeat` | Exact match off-axis; exact inverse on `axis` ($t_a - \sum_{i \neq j} S_i[a]$ for `concatenate`, $t_a + n - p_a - q_a$ for `diff` with `prepend` $p$ and `append` $q$, $t_a - l_a - r_a$, $t_a /_F \text{rep}$) | Match off-axis dims to solve `axis` in $O(r)$; solve `pad_width` or `repeats` where single-axis |
| **Shape-preserving** | `cumulative`, `partition`, `argpartition`, `like`, `searchsorted` | Identity $D_{\text{in}} = D_{\text{out}}$; with `axis=None`, which flattens the operand first, $\operatorname{Numel}(t_0)$ | Solve `axis` / `kth` bounds when out of range |

**One place solves the axis maps.** The group actions, the reductions, `squeeze`, `expand_dims`, `cumulative`, `partition`, `argpartition`, `diff`, `pad`, `tile` and `repeat` all map axes of the operand to axes of the output. `_axiswise_backward` handles all of them, in three steps:

1. **Ranks.** The operand's rank comes from the rank of $D_{\text{out}}$ and the number of axes the parameters name. Rank 0 is always tried too, since some libraries read an operand with no axes as one with one.
2. **The map.** For each rank $r$, the forward rule itself is called, for the active library, on an operand of $r$ fresh names $a_0, \dots, a_{r-1}$. Its answer holds for every size. Each output axis is then a formula $c \cdot a_i + e$, and an `Unknown` answer with cases gives one map for each case. `diff(x, n=2)` of rank 1 has two: $(a_0 - 2)$ where $a_0 \ge 2$, and $(0)$ where $a_0 \le 1$. Where the rule refuses, the rank is dropped. Where it does not answer, the axes stay open.
3. **The inverse.** $D_{\text{out}}$ is solved for each $a_i$: $\operatorname{Exact}(d)$ on $c \cdot a_i + e$ gives $\operatorname{Exact}((d - e) /_F c)$. The demand is the join over the ranks and the cases.

**An output of open rank.** $D_{\text{out}}$ often gives no rank. `_unranked_backward` then asks the rule for its map at each rank up to two more than the parameters name. Where every map is the identity, $D_{\text{out}}$ passes unchanged. Otherwise the volume and the least rank pass. The maps give the factor of the volume: `tile(x, (2, 1))` has the map $(2 a_0, a_1)$ and so the factor 2, and `diff` has none. A bare volume $\operatorname{Numel}(N)$ that a step does not keep is asked again for an output of one axis, where it is the size $N$. So `pad(x, 1)` before a step that flattens to 6 elements asks for $\operatorname{Fixed}(\operatorname{Exact}(4))$, or for more than one axis.

So the adjoint has no table of what each library does. That torch squeezes only an axis of size 1, that JAX drops `keepdims` for an operand with no axes, and that NumPy's `diff` does not read its ends at `n=0`, all come from the rule. An answer is kept in a cache by library, arguments and rank.

A step whose parameters fit no operand at any rank is itself at fault. Its demand is then $\top$, or the rank and the volume for a permutation, so that an edit upstream can still be found together with an edit of this step.

Core backward formulas:

**1. Group actions (`transpose`, `swapaxes`, `moveaxis`).** Given normalized permutation $\pi \in S_r$:

$$\overleftarrow{\pi}\big(\operatorname{Fixed}(t_0, \dots, t_{r-1}), \nu\big) = \big(\operatorname{Fixed}(t_{\pi^{-1}(0)}, \dots, t_{\pi^{-1}(r-1)}),\, \nu\big),$$

and $\overleftarrow{\pi}(\operatorname{Suffix}(\dots), \nu, r_{\min}) = (\top_{\text{rank}}, \nu,\, r_{\min})$ otherwise. To solve $\theta'$ locally from $S_{\text{in}}$ and $D_{\text{out}} = \operatorname{Fixed}(t_0, \dots, t_{r-1})$, build the bipartite graph $E_{\text{match}} = \{(i, j) \mid d_i \in \gamma_{\text{slot}}(t_j)\}$ and find perfect matchings $\pi$ (`swapaxes` takes 2-cycles; `moveaxis` takes single shifts; `transpose` takes general matchings).

The matchings are listed without dead ends. The search keeps one perfect matching at every step and enters a choice only where an augmenting path repairs it. So it stops at once where no matching exists, and its work grows with the number of matchings listed, up to 32, and not with $r!$. It runs twice: first on the edges that are proven, $d_i \equiv_F t_j$, then on all edges that may fit, so a proven order is never crowded out. Axes of equal size with equal edges are interchangeable. One order of them stands for all until every new result shape is listed. *Example:* `(1, ..., 1, 2, 3)` of rank 11 against `(2, 3, ..., 3)` has $10!$ orders, and gives 32 of them in about 100 slot comparisons.

**2. Broadcast monoid (`broadcast`, `broadcast_to`).** Align `a`, sibling `B`, and $D_{\text{out}}$ from the right. At back-offset $k \ge 1$ with sibling size $b = B[-k]$ ($1$ if $k > \lvert B \rvert$) and target slot $t = D_{\text{out}}[-k] = \operatorname{Exact}(d)$:

$$\text{slot}_a[-k] = \begin{cases} \operatorname{Bcast}(d) & \text{if } b \equiv_F d \text{ (or } b \text{ may be } 1 \text{ or } d\text{)}, \\ \operatorname{Exact}(d) & \text{if } b \equiv_F 1, \\ \bot_{\text{slot}} & \text{if } \text{unequal}_F(b, d) \land \text{unequal}_F(b, 1). \end{cases}$$

Any leading prefix where $b$ already satisfies $t$ collapses into a `Suffix` demand, because a missing leading axis of `a` broadcasts as $1$. When a sibling's shape is not known, it may stretch any axis and add leading ones, so the demand is $\operatorname{Suffix}$ with $\operatorname{Bcast}(d)$ for each $\operatorname{Exact}(d)$ of $D_{\text{out}}$. Where every sibling has only axes of size 1, the output has the volume of the operand, so $\nu$ passes too. An output with no axes asks for an operand with no axes. For `broadcast_to(a, target)`, the backward adjoint is $\operatorname{Suffix}(\operatorname{Bcast}(\text{target}_0), \dots, \operatorname{Bcast}(\text{target}_{r-1}))$, and the local solver writes `target'` directly from $D_{\text{out}}$ at any node in the DAG.

**3. Contractions (`matmul`).** For operands of rank $\ge 2$, split each shape into $(\text{batch}, \text{row}, \text{col})$. Given right operand $B = (*B_{\text{batch}}, k_B, n)$ and $D_{\text{out}}$ with tail $(t_{-2}, t_{-1})$:

$$\overleftarrow{\text{matmul}}_0(D_{\text{out}}, B) = \operatorname{Suffix}\big(D_{\text{batch}} \text{ inverted against } B_{\text{batch}},\; t_{-2},\; \operatorname{Exact}(k_B)\big),$$

and symmetrically for operand $1$ (with 1-D vector promotion rules dropping $t_{-2}$ or $t_{-1}$). The slots count from the right in both. Where $D_{\text{out}} = \operatorname{Suffix}(t_{-1})$ says nothing of the rows, $t_{-2}$ is $\top_{\text{slot}}$ for operand $0$. Even when $D_{\text{sink}} = \top$, `matmul` injects $\operatorname{Exact}(k_B)$ onto the upstream inner axis.

**4. Projections and injections (`reduce`, `squeeze`, `expand_dims`, `index`).** For a reduction over axes $A$ with `keepdims=False`:

$$\overleftarrow{\text{reduce}}(D_{\text{out}}, A, \text{keepdims=False}) = \operatorname{Fixed}\big(\text{insert } \sigma_{\text{drop}} \text{ at } i \in A \text{ into } D_{\text{out}}\big),$$

where $\sigma_{\text{drop}} = \operatorname{AtLeast}(1)$ for reductions that refuse empty axes (`max`, `min`, `argmax`), and $\top_{\text{slot}}$ otherwise (`sum`, `prod`). Dynamic programming aligns $D_{\text{out}}$ as a subsequence of $S_{\text{in}}$ in $O(\lvert S_{\text{in}} \rvert \cdot \lvert D_{\text{out}} \rvert)$ to solve `(axis, keepdims)` at any rank, with no $2^r$ cutoff.

**5. Volume-preserving (`reshape`, `ravel`).** For `reshape(x, newshape)`:

$$\overleftarrow{\text{reshape}}(D_{\text{out}}) = \begin{cases} \big(\top_{\text{rank}},\, \operatorname{Numel}(\operatorname{vol}(D_{\text{out}})),\, r_{\min}=0\big) & \text{if } D_{\text{out}} = \operatorname{Fixed}(\dots) \text{ has all } \operatorname{Exact}(d_j) \text{ slots}, \\ \top_{\mathcal{L}} & \text{otherwise.} \end{cases}$$

At any node in the DAG, the local solver compares $\operatorname{vol}(S_{\text{in}})$ to $D_{\text{out}}$ and builds `newshape` directly, filling one open slot with `-1` or the exact quotient via `dims.exact_div`.

**6. Affine / additive axis ops (`concatenate`, `stack`, `diff`, `pad`, `tile`, `repeat`).** Off-axis dims copy directly from $D_{\text{out}}$. On `axis=a` with $t_a = \operatorname{Exact}(d)$: `concatenate` requires $\operatorname{Exact}(d - \sum_{k \neq j} X_k[a])$ (with `axis=None`, the volume of operand $j$ is what the volumes of the others leave of $d$), `diff` requires $\operatorname{Exact}(d + n - p - q)$, where $p$ and $q$ are the lengths `prepend` and `append` add, `pad` requires $\operatorname{Exact}(d_i - l_i - r_i)$, and `tile` / `repeat` require $\operatorname{Exact}(d_i /_F \text{rep}_i)$ via `dims.exact_div`.

For `concatenate` and `stack`, $D_{\text{out}}$ first meets what each known sibling asks of the output: its rank, and its size at every axis but the joined one. *Example:* `stack([y, x])` with `y` of shape `(5, 2, 3)` and $D_{\text{out}} = \operatorname{Fixed}(\operatorname{Exact}(2), \top_{\text{slot}}, \operatorname{Exact}(2), \operatorname{Exact}(3))$ asks `x` for `(5, 2, 3)`. Where they do not agree, no shape of operand $j$ fits, and $D_{\text{out}}$ or a sibling is at fault. The demand is then the join of what each one asks alone, so that multi-edit search can mend the other. torch leaves an operand of shape `(0,)` out of `concatenate`, so $\operatorname{Fixed}(\operatorname{Exact}(0))$ joins the demand where the output allows it, and a sibling that may be `(0,)` asks for nothing.

### 3.3 Whole-DAG blame propagation, diamond fan-outs, and self-interference

Given a `Chain` $G = (I, V, E)$, optional `expect`, and facts $F$:

1. **Forward pass:** Evaluate steps $v_0, \dots, v_{n-1}$ in topological order. Record each `Known` shape $S_v$, and let $f_{\text{fail}}$ be the index of the first step that is not `Known` (or $n$ if all steps are `Known`). Then record the shapes of the later steps that do not depend on $v_{f_{\text{fail}}}$, since the backward pass reads them as siblings.
2. **Single-blame exactness lemma:** *Editing a single node $v$ (or edge $e = (u \to v)$) leaves every node $w \notin \operatorname{Reach}^{+}(v)$ with its exact original shape $S_w$.* Thus single-edit repairs only visit nodes $0 \dots f_{\text{fail}}$, and operands from outside $\operatorname{Reach}^{+}(v)$ stay constant during the backward pass for $v$.
3. **Seeding demands:** Set $D_{v_{n-1}} = \operatorname{Fixed}(\text{expect})$ if given, else $\top_{\mathcal{L}}$. At the failing node $v_{f_{\text{fail}}}$, also seed local precondition demands onto its operands (such as `Exact(k_w)` from `w` onto a failing `matmul` left operand even when `expect=None`). An `expect` with a run, such as `(B, ANY_RUN, D)`, gives a join with one $\operatorname{Fixed}$ demand for each rank, from the number of axes beside the run to one more than the largest rank in the chain: `(B, D)`, `(B, ?, D)`, `(B, ?, ?, D)`. In a shape of one rank the axes before the run have a place, so they guide the repair of an earlier step too. The last member of the join is $\operatorname{Suffix}(D)$ for all larger ranks, so the demand stays sound. A run at the front gives that $\operatorname{Suffix}$ alone. A run with a name is an axis like the others.
4. **Reverse topological pass and diamond meets:** Walk backward from $n - 1$ to $0$. At any node $u$ with consumers $w_1, \dots, w_c$:

$$D_u = \prod_{k=1}^{c} D_{u \leftarrow w_k} \qquad (\text{meet in } \mathcal{L}).$$

If $D_u = \bot$, prune $u$ and any strictly upstream path that passes only through $u$.

5. **Diamond self-interference:** If node $v$ reaches two or more operands of a downstream node $w$ (for instance `broadcast(v, transpose(v))`), changing $v$ changes both operands at once. Mark any such node $w$ as self-interfering and replace its fixed-sibling adjoint with its sibling-free over-approximation (keeping rank, volume, and intrinsic constraints). A step that takes one producer twice has two demands on each of those operands. The demand on the node counts neither as known. The demand on one edge counts the other as known, since an adapter on one edge leaves the other as it is. Forward verification still checks the full edited chain, so soundness and completeness both hold.

**Three end-to-end DAG traces:**

- **Trace 1 — Upstream `keepdims=False` (Attention):** `inputs={"x": (B, H, T, D), "w": (B, H, D, K)}`, steps `[reduce(x, axis=-1, keepdims=False), broadcast(0, x), matmul(1, w)]`, `expect=(B, H, T, K)`. Forward gives $S_0 = (B, H, T)$ and fails at `1`. Backward gives $D_2 = \operatorname{Fixed}(B, H, T, K)$, $D_1 = \operatorname{Suffix}(\operatorname{Bcast}(B), \operatorname{Bcast}(H), \operatorname{Exact}(T), \operatorname{Exact}(D))$, and $D_0 = \operatorname{Suffix}(\operatorname{Bcast}(B), \operatorname{Bcast}(H), \operatorname{Bcast}(T), \operatorname{Bcast}(D))$. At node `0`, DP subsequence alignment matches `(B, H, T, 1)` to $D_0$ and returns `keepdims=True`.
- **Trace 2 — Non-sink upstream `reshape`:** `inputs={"x": (B, T, D), "w": (B, D, K)}`, steps `[reshape(x, (B, D, T)), matmul(0, w)]`, `expect=(B, T, K)`. Forward fails at `1` (`T != D`). Backward gives $D_1 = \operatorname{Fixed}(B, T, K)$ and $D_0 = \operatorname{Suffix}(\operatorname{Bcast}(B), \operatorname{Exact}(T), \operatorname{Exact}(D))$. At node `0`, the local `reshape` solver verifies $\operatorname{vol}(S_x) \equiv B T D$ and directly solves `newshape=(B, T, D)`.
- **Trace 3 — Diamond fan-out meet:** Node `0` feeds both `1: broadcast(0, (B, 1, H, W))` and `2: matmul(0, (H, K))`. Consumer `1` sends $D_{0 \leftarrow 1} = \operatorname{Suffix}(\operatorname{Bcast}(B), \top_{\text{slot}}, \operatorname{Bcast}(H), \operatorname{Bcast}(W))$, while consumer `2` sends $D_{0 \leftarrow 2} = \operatorname{Suffix}(\operatorname{Exact}(H))$ from `matmul`. Meeting $D_{0 \leftarrow 1} \sqcap D_{0 \leftarrow 2}$ either narrows to one consistent target shape or collapses to $\bot$ before any forward evaluation runs.

### 3.4 Unifying parameter edits, edge adapters, and multi-edit search

Because every edge $e = (u \to v)$ holds both its proven shape $S_u$ and its backward demand $D_e$:

- **Edge-adapter insertion (`EdgeEdit`):** When $S_u$ is not proven to be in $\gamma(D_e)$, instantiate target shape(s) $T_e$ solving $D_e$ and call **Part I (`synthesize_adapter(S_u, T_e, layout=L_u, facts=facts)`)**. Inserting the adapter along edge $e$ turns `matmul((B, T, D), (K, D))` into `swapaxes(w, -2, -1); matmul(x, 0)`, making single-call `sr.repairs` a special case of `repair_graph`.
- **Layout of the operand:** $L_u$ is the layout of an input as the chain gives it, or C order. For the result of a step it is what NumPy gives after the edits before that step, the adapters chosen for them among these: `chains._given_by` walks the steps that $u$ reads with the rules of `no_copy=True`. One thing differs: a `reshape` or `ravel` of the user may copy, and its result is then a new array in C order. So $L_u$ depends on the choices made before, and `_Search.chosen` picks the adapters in the order of the steps. For example, the sum of two arrays in C order is in C order, and an adapter `swapaxes` on one of them leaves the layout of the sum unknown. A layout that is not known gets one unknown stride for each axis. A cut or another order of the axes is still a proven view, and a join is `Unknown`, with the reason the layout is not known. A NumPy scalar, such as `x @ x` of 1-d `x`, has no buffer, so each adapter of it copies. Libraries other than NumPy have no layouts here, and the walk is not made.
- **Adapter targets:** Two sources give the shapes $T_e$, up to 12 from each. The first is what $D_e$ writes out: the sizes of its slots, the sizes of $S_u$ with a 1 in each slot left over, and one open slot filled with the exact quotient. A $\operatorname{Bcast}(d)$ slot so gets the 1 as well as $d$: `(N,)` under $(\operatorname{Bcast}(N), \operatorname{Bcast}(D))$ gives `(N, 1)`. The second is $S_u$ with its axes in another order: swaps of two axes, then moves of one, then the rest, from the first 256 orders. It serves where $D_e$ names too few sizes, as for `k` of `matmul(q, k)` when the next product leaves the other sizes open. Where $D_e$ writes out no shape at all, $S_u$ with one axis of size 1 put in or taken out is offered as well. An edge whose shape is proven to fit $D_e$ gets targets like any other: $D_e$ is an over-approximation, so the chain may still fail or give another shape behind it. Every target must have the volume of $S_u$ and pass the forward check.
- **Drafts:** The search edits the user's chain without a change of its indices. A draft is a tuple with one node for each user step. An adapter adds no step: its consumer reads a virtual operand that has the target shape. Every edit therefore names steps of the user's chain, and `_with_edits(chain, edits)` is the one place that builds the repaired chain. The search only needs the target shape, so `synthesize_adapter` runs last, for the repairs in the order of their rank and only until `max_candidates` are found.
- **One search for any `max_edits`:** A best-first search expands drafts by edit count. `max_edits=1` is the same loop with one level. A draft gets edits at its first step that is not proven, or before it. A draft that the rules prove is a repair and is not expanded. All others are, up to `max_states`. While the budget leaves one more edit, a node may also get an edit that $D_v$ refuses, for the next edit to mend, and an edge may get what the step itself asks of it, $\overleftarrow{f}_v(\top)$. These come after the others of the same cost. The last edit of the budget must mend the chain by itself, so the rest of the chain is run on its result before it is kept. Rule answers, demands and local solutions are stored by step and operand shapes. Drafts that share a prefix do not run it again.
- **Minimal repairs:** No repair contains another one. A part of a repair is some of its edits, where a `StepEdit` of two arguments counts as two: `keepdims=False, axis=0` contains `keepdims=False`. A proven draft for which a part is proven is replaced by the smallest such parts. A conditional repair of several edits is kept unless its guard is known to imply the guards of its parts. All parts are compared, not only those on the path the search took, and a part that the search did not make is listed itself. An adapter without the edit before it may read another shape and give another result, so its steps are run as written too.
- **One call, one repair:** Two repairs with equal guards, equal shapes at every step and equal calls after normalization (below) are one repair in two spellings. The one closest to the user's chain is kept: fewest changed arguments, then the user's own way to count axes. *Example:* `keepdims=True` alone is kept, and `keepdims=True, axis=3` for the written `axis=-1` of rank 4 is not.
- **Optional guarded repairs (`allow_guarded=True`):** Where the `Known`-only forward check fails, walk the edited chain as `sr.requires(edited_chain, facts=facts, expect=expect)` does. That walk answers with one path for each combination of a condition and the shapes under it, so each path is one repair: its condition is the guard, and its shapes are the shapes. A guard joined over all paths would not fit the shapes of any one. The paths are exactly those of `requires`, which merges paths once the shapes still needed agree. Beside each path the walk (`chains._step_paths`) carries its trails: the shape of every step, each trail under its own condition. For example, `x[..., 0:1]` of `(A, B)` is `(A, 1)` where `B >= 1` and `(A, 0)` where `B == 0`: two repairs. A path the facts contradict is dropped, and a path they prove has the guard `TRUE`. A step whose arguments no rule takes fails the candidate.
- **Trails do not multiply:** When two paths merge, a trail whose shapes are proven right under the condition of another takes it in. For example, a broadcast of `(n, h)` with `(g,)` gives `(n, h)` where `h != 1` and `(n, g)` where `h == 1`. A product with an `(h, k)` matrix then runs only where the last size is `h`, so `(n, h)` is right on both sides. A stack of such layers has two paths at any depth, not two for each layer. Where no single shape is proven to fit, as when a sum drops the axis with two possible sizes, the path keeps one trail for each, up to 8. Each trail is one repair. Trails past the limit are dropped, which narrows the guards but leaves each one right.
- **The unedited chain and edits that change nothing:** With `allow_guarded=True` the chain as written is checked first, and each guard it runs under is a repair with no edit. Once a candidate is verified, each edited step is compared with the step it replaces, over the same operands, after both calls are normalized: defaults written out, axes counted from the front, a transpose as its permutation, a `reshape` or `broadcast_to` as the shape it gives. If the two are one call, the edit changes nothing, and the repair is the one without it. The comparison is made under the facts of each path, since an edit can change nothing there alone: `reshape(x, (A, -1))` for `reshape(x, (A, B))` where `A >= 1`. It is made among all the other edits of the candidate, since another edit can make a difference of two spellings: axes 0 and -1 are one axis of a vector and two of a matrix. A spelling the active library refuses is never the same call as one it accepts: `axis=0` repairs NumPy's `sum(x, axis=[0])`.
- **Conditional repairs do not steer the search:** They are read from the drafts the search met, after it has ended. So the search expands the same drafts with and without `allow_guarded`, and the repairs of the plain call come first by construction. To follow a draft path by path costs far more than to expand it, so `max_walks` caps the number of drafts followed. An order of the axes that no demand asks for, or only an exchange where no size is asked for, mostly runs where many sizes are equal. Of these only the 2 likeliest are followed, each as the one edit, and none where some repair is proven. *Example:* `k` of shape `(B, H, S, E)` in `matmul(q, k)` gets `swapaxes(2, 3)` where `D == E`. For example, `sum(x, axis=None)` then `reshape((2, B))` on `(3, C)` runs with `axis=0` alone where `C == 2*B`. With `(2, -1)` as well it runs at every even `C`, so both are listed.

## 4. Proposed API and module structure

To avoid the `import shaperules.repairs` function-vs-module collision noted in [Preconditions of a chain](requires.md), module layout and public exports stay separate:

- `src/shaperules/_demand.py`: internal shape-demand semilattice (`SlotDemand`, `ShapeDemand`), `meet`, backward adjoints $\overleftarrow{f}$, and local solvers $\text{solve}_f$.
- `src/shaperules/adapters.py`: `AdapterOp`, `AdapterStep`, `Adapter`, and `synthesize_adapter`.
- `src/shaperules/graph.py`: `StepEdit`, `EdgeEdit`, `GraphRepair`, and `repair_graph`.
- `src/shaperules/__init__.py` & `Dialect`: re-exports the public types and functions, with `Dialect.repair_graph` and `Dialect.synthesize_adapter` delegating to each dialect's rules.

Illustrative public signatures:

```python
class AdapterOp(StrEnum):
    TRANSPOSE = "transpose"
    SWAPAXES = "swapaxes"
    MOVEAXIS = "moveaxis"
    SQUEEZE = "squeeze"
    EXPAND_DIMS = "expand_dims"
    RESHAPE = "reshape"

@dataclass(frozen=True, slots=True)
class Adapter:
    steps: tuple[AdapterStep, ...]
    result: Shape
    view: Outcome[bool]
    guard: Condition = TRUE
    complete: bool = True  # whether guard is exact
    mixes_axes: bool = False  # whether a piece of a cut axis is joined with another axis

def synthesize_adapter(
    source: ShapeLike | str,
    expect: ShapeLike | str,
    *,
    facts: Facts | None = None,
    layout: Layout | None = None,
    zero_copy: bool = False,
    max_candidates: int = 64,
) -> tuple[Adapter, ...]: ...

@dataclass(frozen=True, slots=True)
class EdgeEdit:
    consumer: int
    arg_index: int | str | tuple[int | str, ...]  # position or keyword; (arg, index in the list) for joins
    source_ref: Ref
    adapter: Adapter

@dataclass(frozen=True, slots=True)
class GraphRepair:
    edits: tuple[StepEdit | EdgeEdit, ...]
    chain: Chain
    shapes: Mapping[str | int, Shape]
    result: Shape
    guard: Condition = TRUE

def repair_graph(
    chain: Chain,
    *,
    expect: ShapeLike | str | None = None,
    facts: Facts | None = None,
    max_edits: int = 1,
    allow_insert: bool = True,
    allow_guarded: bool = False,
    max_candidates: int = 64,
) -> tuple[GraphRepair, ...]: ...
```

**Graph repair ranking contract:** Valid repairs sort deterministically by:

1. **Proof** (repairs the rules prove, then repairs proven from a path of the cases, then conditional ones), so `allow_guarded=True` only adds repairs after those of the plain call;
2. **Turn** (the first 4 conditional repairs of each candidate, then the rest), so one candidate with many paths does not fill `max_candidates`;
3. **Edit count** $\lvert \text{edits} \rvert$ (`0` first for valid graphs);
4. **Edit kind** (`StepEdit` before `EdgeEdit` at equal count, with `EdgeEdit` sub-ranked by `adapter.mixes_axes`, False first, then by `adapter.view` class: proven view $\prec$ guarded view $\prec$ copy, then by fewer adapter order inversions);
5. **Name preservation** (keeping all input dim names in `result` first);
6. **Minimal node disturbance** (fewer lost names relative to what the original step kept—or its input when it failed—and smaller rank change at edited nodes, plus no extra size-$1$ axes);
7. **Upstream causal order** (earliest edited step index first, then canonical string order).

## 5. Complexity, pruning, and caps

When symbolic dims are distinct, both algorithms run in low-degree polynomial time at any tensor rank:

| Stage | Complexity (distinct dims) | Symmetry worst case (e.g. `(n, n, ..., n)`) | Deterministic cap / bound |
|---|---|---|---|
| Layout coalescence & atom factoring | $O(r \cdot \text{terms})$ | $O(r \cdot \text{terms})$ | Bounded by `forms.MAX_TERMS` |
| Atom partitioning into target groups | $O(m \cdot q)$ | Exponential in $m$ for identical atoms | In each of the passes: 256 partitions, 20,000 partial ones, 512 new pipelines |
| Coalescence-graph ordering | $O(\ell^2)$ for unique path; $O(\ell!)$ if degenerate | Bounded per group | 1000 partial paths; stop at first proven Hamiltonian path, else guarded, else canonical |
| Order of the pieces of split axes | $O(1)$ | $O(\ell!)$ for each split axis | 36 orders for each partition, those that keep a view first |
| Proofs of adapters | One for each adapter returned | One for each candidate | `max_candidates = 64`, and at most 128 beyond the adapters returned |
| Forward + backward lattice pass | $O(\lvert V \rvert \cdot r_{\max})$ | $O(\lvert V \rvert \cdot r_{\max})$ | Single linear pass per state |
| Local solver (permutation / subsequence) | $O(r^2)$ | Polynomial in $r$ for each result listed | `max_local_solutions = 32` per node, 12 after the first edit |
| Adapter targets | $O(r^2)$ | $O(r^2)$ | 256 shapes looked at and 12 kept of each kind, 8 after the first edit |
| Search over drafts | $O((b \cdot \lvert V \rvert)^k)$ for $k = \text{max\_edits}$ | Controlled by demand pruning ($\bot$) | `max_edits` (default `1`), `max_states = 512`, `max_walks` of 256 for one edit and 32 for more, for `allow_guarded` |

**End-to-end complexity.** For a generic DAG $G = (I, V, E)$ with $n = \lvert V \rvert$ steps, $\lvert E \rvert$ edges, max rank $r$, and edit budget $k = \text{max\_edits}$:

- **`repair_graph` ($k = 1$), typical case (distinct dims, no self-interfering diamonds):** One forward pass $O(n r)$, one reverse pass $O((n + \lvert E \rvert) r)$, $O(r^2)$ local solving per node, and $O(M n r)$ forward checks for the $M$ surviving candidates (typically $M = O(1)$), giving $O(n r^2 + M n r)$ end-to-end (at most $O(n^2 r)$ when each node yields $O(1)$ candidates).
- **`repair_graph` ($k = 1$), worst case (identical dims such as `(n, ..., n)` and self-interfering diamonds):** There are up to $r!$ matchings. With deterministic caps (`max_local_solutions = L`, `max_candidates = C`), runtime is strictly polynomial at $O((L + C) \cdot n (n + \lvert E \rvert) r)$, or $O((L + C) n^2 r)$ for bounded-arity ops.
- **`repair_graph` ($k > 1$), end-to-end:** Uncapped search is $O((b n)^k)$ for branching factor $b$. Capped at `max_states = S`, runtime is bounded by $O(S (n + \lvert E \rvert + L n) r)$.
- **`synthesize_adapter`, end-to-end:** For distinct dims and $m$ atoms, runtime is $O(r \cdot \text{terms} + m^2)$. Uncapped worst case is $O(m!)$. With at most $R$ partitions and $W$ orders of each, and `max_candidates = C`, the search is bounded by $O(R W m^2)$ and the proofs by $O((C + 128) r)$, plus `requires` guard cost only when a reshape is `Unknown` (capped by `requires`'s `max_paths`).

All caps stop deterministically in canonical order.

## 6. Verification strategy

Every test in Milestones 1–4 runs against NumPy in CI's existing `test` job (adding zero JAX/torch calls and zero new CI jobs, per [Development](../contributing.md) and [Other libraries: measured](other-libraries.md)):

1. **Adapter soundness & arbitrary-layout tests (`tests/test_adapters.py`):**
   - Hypothesis draws symbolic shape pairs, random view chains producing non-trivial strided `Layout`s, and consistent `Facts`.
   - On every small concrete assignment satisfying `Facts`: running the emitted steps produces exact shape `target`; whenever `adapter.view == Known(True)` (or `adapter.guard.holds(sizes)`), `np.shares_memory(x, y)` holds on non-empty arrays; whenever `adapter.view == Known(False)` (or `adapter.complete` and `not adapter.guard.holds(sizes)`), `not np.shares_memory(x, y)` holds on non-empty arrays. An empty array is always a view, by its chain of `base`s, since `np.shares_memory` is False without elements.
   - On concrete shapes, with transposed and broadcast layouts, each pipeline runs on `np.arange`. The place of each element says, without the code under test, whether axes were mixed. This is compared with `mixes_axes`.
   - `max_candidates=k` gives the first $k$ of a longer list, the list is in the documented order, and no order of the target axes loses a proven view.
   - Regression tests cover split-then-permute (`(B, T, H*D) -> (B, H, T, D)`), non-C-order coalescence (`Layout((B, D, H), (D*H, 1, D)) -> (B, H*D)`), and block re-factoring (`(B, 4, 3, T) -> (B, 2, T, 6)`).
2. **Lattice laws & Galois soundness tests (`tests/test_demand.py`):**
   - Hypothesis checks commutativity, associativity, idempotence, and cross-tightening soundness of `meet` on sampled shapes.
   - **Galois soundness invariant:** Across all 7 op families, for random operands $S_1, \dots, S_m$, parameters $\theta$, and demand $D_{\text{out}}$, whenever $\vec{f}(S_1, \dots, S_m; \theta) = \text{Known}(R)$ and $R \in \gamma(D_{\text{out}})$, assert $S_j \in \gamma(\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta))$.
   - **Independence of the operand's own shape:** The same is drawn for every rule with an adjoint and every library, with a wrong shape or none for operand $j$ and with siblings left unknown. The demand must still accept the right operand.
3. **Whole-DAG soundness & mutation completeness (`tests/test_graph_repairs.py`):**
   - Execute every returned `GraphRepair` step-by-step on NumPy arrays across small assignments satisfying `Facts`, checking every intermediate shape and the sink.
   - Hypothesis draws short chains without a look at the shapes, some with malformed arguments, and calls `repair_graph(..., allow_guarded=True)`. At every size from 0 to 3 where a repair's guard and the facts hold, the repaired chain is run with integer sizes and compared with `shapes` and `result`. The repairs of the plain call must come first, in the same order.
   - Inject 1 or 2 upstream bugs into valid multi-op pipelines (dropped `keepdims=True`, wrong `axis`, non-sink `reshape`, rank-8 `transpose`, missing `swapaxes` edge, dropped `None` in `index`, diamond graphs) and assert the original pipeline (or an equivalent) appears among the top repairs.
   - Hypothesis draws a chain that runs, over names or over integers, and spoils one or two of its calls: a wrong `axis`, `keepdims`, order or `newshape`, or a missing `swapaxes` or `expand_dims`. `repair_graph` must find a repair with at most that many edits.
   - For every repair of every drawn chain: the edits made on the user's chain give `chain`, each edit names only the user's steps, no step or edge is edited twice, and no smaller set of the edits is proven or listed.

## 7. Open design decisions

These five decisions should be settled before Milestone 1 starts:

1. **Semantic vs. opaque reshape visibility in `synthesize_adapter`:** *Decision:* The flat `reshape(T)` that follows no axis is emitted only when no other pipeline passes the shape proof. A `reshape` that reads a block of literal sizes in another way can be listed, with `mixes_axes=True` and after every pipeline that keeps the axes.
2. **Edge-adapter insertions in `repair_graph` by default:** Should `repair_graph` enable `allow_insert=True` by default (ranking `StepEdit` ahead of `EdgeEdit` at equal edit count) or require opting in? *Proposed default:* `allow_insert=True`, because missing transposes or reshapes before `matmul` are common failures and `StepEdit` wins ties.
3. **Guarded repairs in v1 vs. Milestone 5:** Should `repair_graph` expose `allow_guarded: bool = False` in Milestone 3/4, or stay strictly `Known`-only until Milestone 5? *Proposed default:* stay `Known`-only through Milestone 4 and add `allow_guarded` in Milestone 5.
4. **Stride-0 `broadcast_to` in `synthesize_adapter`:** Should `synthesize_adapter` stay volume-preserving (`allow_broadcast=False` default) and add `allow_broadcast=True` (using `(1, *) -> (d, 0)`) in Milestone 5, keeping multi-input `concatenate` synthesis separate? *Proposed default:* yes.
5. **Runs of axes (`*B`):** `synthesize_adapter` currently refuses runs because `Layout` does not model runs. Should shape-only pass-through of a shared leading run `(*B, H, T, D) -> (*B, T, H*D)` be added in Milestone 5 or kept out of scope?

## 8. Implementation milestones

Each milestone is one focused, reviewable pull request:

- **Milestone 0 (this PR): Design record.** Finalize the math, APIs, and Section 7 decisions.
- **Milestone 1: Strided layout morphism algebra (`shaperules.adapters`).** Implement `PolyForm` + `Facts` refinement, coalescence normal form, coalescence digraph $\mathcal{G}_{\text{coal}}$, Three-Phase Factorization, canonical op lowering, `sr.synthesize_adapter`, and `tests/test_adapters.py`.
- **Milestone 2: Shape-demand semilattice and algebraic op families (`shaperules._demand`).** Implement `SlotDemand`, `ShapeDemand`, `meet` with cross-tightening, backward adjoints, and local solvers for all 7 op families, verified by `tests/test_demand.py`.
- **Milestone 3: Bidirectional single-edit whole-DAG repair (`shaperules.graph`).** Implement forward/backward demand propagation, diamond meets, self-interference relaxation, `sr.repair_graph` (`max_edits=1`, `StepEdit`), and `tests/test_graph_repairs.py`.
- **Milestone 4: Unified edge-adapter insertions and multi-edit search.** Connect `synthesize_adapter` into `repair_graph` via `EdgeEdit` and add bounded best-first `max_edits >= 1` search.
- **Milestone 5: Dialects, guards, guides, and closure of [issue #241].** Wire `Dialect.repair_graph` and `Dialect.synthesize_adapter` (`torch`, `jax`, `mlx`, `array-api-strict`), add `allow_guarded=True` via `sr.requires`, resolve Milestone 5 scope (`broadcast_to` / runs), write guides and API docs, and close [issue #241].

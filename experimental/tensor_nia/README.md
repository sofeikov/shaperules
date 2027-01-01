# Tensor-shape nonlinear integer arithmetic (`experimental/tensor_nia`)

This folder holds the problem statement, mathematical boundaries, empirical query census, reproducible capture/benchmark tooling, and curated SMT-LIB2 benchmark suite for deciding nonlinear integer constraints in `shaperules`.

## What we are trying to achieve

`shaperules` discharges symbolic shape and layout constraints through Z3 in `src/shaperules/_smt.py`. Once dimensions are multiplied (as in `reshape`, `layout.reshape`, `c_contiguous`, `synthesize_adapter`, `requires(..., no_copy=True)`, and symbolic-stride `layout.overlap`/`in_place`), queries leave decidable linear arithmetic (`QF_LIA`) and enter quantifier-free nonlinear integer arithmetic (`QF_NIA`), where Z3 can return `unknown` or hit latency spikes.

This research track asks how far we can push exact, complete decision procedures and machine-checked finite-assignment proofs for the structured nonlinear fragments that tensor-shape operations actually generate:

- Formalize the exact decidability frontier of tensor-shape arithmetic (separating provably decidable multiplicative and stratified fragments from Hilbert's 10th Problem).
- Eliminate false `unknown`s and solver slowdowns in `requires`, `layout`, `synthesize_adapter`, `repair_graph`, `Facts`, and `dims` without hurting fast-path latency or soundness.
- Extend `shaperules`'s machine-checked Lean 4 "From Tested to Proven" proofs (`proofs/ShaperulesProofs/Deciding.lean`) to `reshape` and pure multiplicative product equalities.
- Evaluate whether a dedicated decision tactic and SMT-LIB2 benchmark corpus are strong enough to contribute upstream to Z3.

## Reading guide

- [problem-statement.md](problem-statement.md): Full problem statement, Hilbert's 10th undecidability proof for Presburger + products, why naive bit-blasting fails on multiplicative chains, exact theorem statements for `QF_MDO`, stratified coupling, and Lean 4 Riesz refinement, plus the 5-artifact roadmap.
- [census-report.md](census-report.md): Complete Artifact 1 empirical report over 18,365 questions put to Z3 (14,743 unique queries; 7,097 nonlinear) harvested from 1,984 NumPy tests and 67 stress scenarios, including organic vs. synthetic splits, caller-module breakdown, edge-case catalog, 4-tactic Z3 baseline results, and five concrete `.smt2` case studies.
- [qf-mdo-spec.md](qf-mdo-spec.md): Complete Artifact 2A formal specification and soundness/completeness/termination/small-model-bound proofs for the 3-tier `QF_MDO` decision algorithm (zero-splitting, exact $\Lambda_{\mathbb{Q}}$ log-LP, prime-exponent `QF_LIA` + pure-Skolem fast path, Hilbert basis + coprime-residue rounding) and the factored-product pre-pass, plus five worked traces on real Artifact 1 `.smt2` queries. Its last section describes the Artifact 3 solver, its limits, and its results on the hard queries of the census.
- [stratified-spec.md](stratified-spec.md): Complete Artifact 2F formal specification and soundness/completeness/termination proofs for `Stratified_LIA_MDO` with nonzero-residue congruences $x \equiv r \pmod m$ (prime-power splitting into prime-pinning + finite-unit-group $(\mathbb{Z}/p^a\mathbb{Z})^\times$ constraints, slice-minimal Hilbert basis $H_p$, and Congruence Rounding Lemma) plus the `H_p` soundness correction in [qf-mdo-spec.md](qf-mdo-spec.md).
- [layout-bilinear-spec.md](layout-bilinear-spec.md): Complete Artifact 2G decidability analysis and structural decision procedure specification for `Layout_Bilinear` (fiber collapse, Hilbert-10th undecidability of general 1-D overlap and zero-offset `in_place`, sound certificate rules for monotone-stride, box-disjoint, common-factor, and mixed-radix queries, positive-cone certificates, and Rules L1–L3).
- [benchmarks/README.md](benchmarks/README.md): Guide to the committed `.smt2` benchmark showcase (96 high-signal queries, including all 68 Z3 5.5.0 timeouts) and full machine-readable `benchmarks/summary.json`.

## Code and tests

- [smt_classifier.py](smt_classifier.py): Z3 AST syntactic fragment classifier (`QF_LIA`, `QF_MDO`, `Stratified_LIA_MDO`, `Layout_Bilinear`, `Mixed_Poly_Single_NL`, `Cyclic_NIA`), orthogonal feature tagger (`disguised_factored_product`, `strict_offset_pm1`, `finite_domain_nl`, `has_power_gt1`, `nonlinear_in_floor`, `nonlinear_in_mod`), and canonical SMT-LIB2 serializer.
- [smt_census.py](smt_census.py): Non-invasive runtime capture hook over `shaperules._smt` (zero changes to `src/shaperules/`), pytest plugin, 67-scenario nonlinear stress suite, `.smt2` corpus exporter, and kill-safe 4-tactic Z3 benchmarker.
- [qf_mdo_ir.py](qf_mdo_ir.py): Executable Artifact 2A specification module implementing exact `LogRational` arithmetic, canonical `QF_MDO` IR and Z3 lowering (`lower_to_mdo_ir`), Phase 0 zero/positivity propagation (without splitting on the variables left open), prime-power divisibility decomposition, certified polynomial factorization (`factor_polynomial`, Rules F1–F3), Dominance Lemma bounds, and exact Lemma 3.2 coprime-residue witness rounding (`compute_rounding_witness`).
- [stratified_ir.py](stratified_ir.py): Executable Artifact 2F specification module implementing `Stratified_LIA_MDO` component extraction (`extract_stratified_components`), prime-power congruence decomposition (`CongruenceDecomposition`, `merge_unary_congruences`, `compute_generator_moduli`), finite unit-group residue solving (`solve_unit_group_residues`, `verify_unit_group_residues`), and CRT congruence witness rounding (`compute_congruence_rounding_witness`), verified by [../../tests/test_stratified_spec.py](../../tests/test_stratified_spec.py).
- [layout_bilinear_solver.py](layout_bilinear_solver.py): Executable Artifact 2G structural solver (`solve_layout_bilinear`, `LayoutVerdict`, `LayoutRule`, `LayoutBilinearResult`) deciding all 21 committed `Layout_Bilinear` `.smt2` queries (11 `sat`, 10 `unsat`, 0 `unknown`), verified by [../../tests/test_layout_bilinear.py](../../tests/test_layout_bilinear.py).
- [qf_mdo_solver.py](qf_mdo_solver.py): Artifact 3 solver for `QF_MDO` (`solve_qf_mdo`, `solve_conjunction`, `MdoVerdict`, `MdoLimits`). It takes Z3 assertions with any Boolean structure and answers `sat` with a checked model, `unsat`, or `unknown` when a limit is reached or a query is outside the fragment. The parts are [qf_mdo_reduce.py](qf_mdo_reduce.py) (simplification), [qf_mdo_positive.py](qf_mdo_positive.py) (Tiers 1 and 2), [qf_mdo_cells.py](qf_mdo_cells.py) (Tier 3), [qf_mdo_system.py](qf_mdo_system.py) (systems over positive integers and their exact arithmetic), [log_lp.py](log_lp.py) (exact linear programs over logarithms, with certificates), and [minimal_solutions.py](minimal_solutions.py) (Hilbert bases and minimal solutions).
- [factored_product_solver.py](factored_product_solver.py): Artifact 3 pre-pass for expanded products of sums (`solve_factored`, `factor_query`), with an optional Z3 fallback (`stock_z3`).
- [solver_benchmark.py](solver_benchmark.py): Runs both solvers on saved queries and compares them with stock Z3.
- [../../proofs/ShaperulesProofs/RieszRefinement.lean](../../proofs/ShaperulesProofs/RieszRefinement.lean): Machine-checked Lean 4 Artifact 2B proof (pure `Init`, zero Mathlib, standard axioms only) of Riesz refinement over `Nat_{>0}` and all of `Nat`, monomial-substitution preservation of `increasing` and `ObeysAssumption`, and end-to-end two-grid deciding-set soundness (`deciding_set_sound_with_riesz`) for questions with one unsettled disjoint-variable product equality where a single `Known` or `Refused` answer holds at every size (for example, multiplicative `broadcast` where another axis forces refusal; plain `reshape` with distinct names has no single answer valid everywhere and still needs a by-cases theorem).
- [../../proofs/ShaperulesProofs/Deciding.lean](../../proofs/ShaperulesProofs/Deciding.lean): Machine-checked Lean 4 Artifact 2C `PolyAxisExpr` extension (`lemma2_poly_axis_expr`, `lemma3_one_line_poly`, `deciding_set_poly_sound`, `computeSidePoly_sound`, `computeSidePolyExprs_sound`), `Main.lean` CLI (`poly_axis_deg`, `side_poly`), and multi-axis `Compares.output_degree` deciding-set coverage in `tests/deciding.py`, `tests/test_deciding.py`, and `tests/test_proof_bounds.py` for `concatenate`, `hstack`, `vstack`, `dstack`, `column_stack`, `pad`, `outer`, `tile`, `repeat`, and remaining single-axis ops.
- [../../proofs/ShaperulesProofs/RieszExtensions.lean](../../proofs/ShaperulesProofs/RieszExtensions.lean): Machine-checked Lean 4 Artifact 2D proof (pure `Init`, zero Mathlib, standard axioms only) of shared-factor cancellation (`shared_factor_cancel_iff`, `deciding_set_sound_shared_factor`), quadratic Hilbert basis (`hilbert_square_nat`, `deciding_set_sound_with_square`), linear substitution covers (`linearSolve_cover_inc`), concrete two-disjoint-equality elimination (`deciding_set_sound_two_riesz`, no shared names), and general tree elimination (`deciding_set_sound_multi_elim`, requiring caller-supplied `ElimTree`, covers, and grids; equalities sharing names such as `a*b = c*d` with `a*c = b*d` have no ready-made cover and need a supplied cover).
- [../../proofs/ShaperulesProofs/ReshapeDivisibility.lean](../../proofs/ShaperulesProofs/ReshapeDivisibility.lean): Machine-checked Lean 4 Artifact 2E proof (pure `Init`, zero Mathlib, standard axioms only) of non-constant divisibility and `reshape(..., -1)` deciding-set soundness (`reshape_neg1_divisible_iff_riesz`, `lemma2_dvd_periodic`, `lemma3_div_settled_one_line`, `reshape_neg1_known_sound`, `refused_const_div_sound`, `refused_mod_obstruction_sound`, `refused_size_bound_sound` for `denom <= 0` or `0 < numer < denom`, and `refused_symbolic_div_sound`).
- [../../tests/test_smt_census.py](../../tests/test_smt_census.py): Unit tests for the AST classifier, capture hook, `.smt2` parseability, and Markdown formatting.
- [../../tests/test_qf_mdo_spec.py](../../tests/test_qf_mdo_spec.py): Unit, Hypothesis property, and benchmark-corpus tests verifying `LogRational`, `lower_to_mdo_ir`, Phase 0 sign propagation, prime-power divisibility decomposition, `factor_polynomial`, Dominance Lemma soundness, and Lemma 3.2 coprime-residue rounding.
- [../../tests/test_qf_mdo_solver.py](../../tests/test_qf_mdo_solver.py), [../../tests/test_qf_mdo_core.py](../../tests/test_qf_mdo_core.py), [../../tests/test_factored_product_solver.py](../../tests/test_factored_product_solver.py), [../../tests/test_log_lp.py](../../tests/test_log_lp.py), [../../tests/test_minimal_solutions.py](../../tests/test_minimal_solutions.py), and [../../tests/test_solver_benchmark.py](../../tests/test_solver_benchmark.py): Tests of the Artifact 3 solver. They compare it with [../../tests/mdo_oracle.py](../../tests/mdo_oracle.py), a slow second decider that shares no code with it.

## Artifact status

| Artifact | Scope | Status |
|---|---|---|
| Artifact 1 | Empirical Z3 query census, AST classifier, SMT-LIB2 corpus, and 4-tactic Z3 baseline | Complete (in this folder) |
| Artifact 2A | Exact `QF_MDO` decision algorithm and soundness proof + factored-product pre-pass spec + executable IR | Complete (in this folder) |
| Artifact 2B | Lean 4 Riesz refinement proof in `proofs/ShaperulesProofs/` (pure `Init`, no Mathlib) | Complete (`proofs/ShaperulesProofs/RieszRefinement.lean`) |
| Artifact 2C | Lean 4 generalized multi-axis `AxisFormula` (sums and products) covering `concatenate`, `pad`, `outer`, `tile`, `repeat`, and remaining single-axis ops ([#528](https://github.com/sofeikov/shaperules/issues/528)) | Complete ([`proofs/ShaperulesProofs/Deciding.lean`](../../proofs/ShaperulesProofs/Deciding.lean)) |
| Artifact 2D | Lean 4 multi-equality and shared/repeated-variable Riesz elimination (`a*b == a*c`, `a*a == b*c`, two disjoint equalities, and caller-supplied `ElimTree` covers) ([#529](https://github.com/sofeikov/shaperules/issues/529)) | Partial for chained equalities ([`proofs/ShaperulesProofs/RieszExtensions.lean`](../../proofs/ShaperulesProofs/RieszExtensions.lean)): `deciding_set_sound_two_riesz` covers two disjoint equalities; `deciding_set_sound_multi_elim` reaches chains like `a*b = c*d = e*f` when the caller supplies the tree, covers, and grids, while equalities sharing names (such as `a*b = c*d` with `a*c = b*d`) still need a supplied cover |
| Artifact 2E | Lean 4 non-constant divisibility in `Compares` and `Deciding.lean` for `reshape(..., -1)` ([#530](https://github.com/sofeikov/shaperules/issues/530)) | Covered for known outputs, constant-divisor refusals, modular obstructions, size-bound refusals (`denom <= 0` or `0 < numer < denom` with increasing `denom - numer`, e.g. `(n,)->(-1, 2*n)`, `(n+1,)->(-1, n+2)`, `(3,)->(-1, k+4)`, `(n, k)->(-1, 2*n*k)`), and Riesz symbolic-divisor pullback ([`proofs/ShaperulesProofs/ReshapeDivisibility.lean`](../../proofs/ShaperulesProofs/ReshapeDivisibility.lean)); refusals whose `denom - numer` is not `increasing` (including constant-ratio refusals such as `(3, n) -> (-1, 2*n)`, where `denom - numer` is `-n`) or that split across mechanisms by piece remain open |
| Artifact 2F | SMT completeness proof for `Stratified_LIA_MDO` with nonzero-residue congruences $x \equiv r \pmod m$ ([#531](https://github.com/sofeikov/shaperules/issues/531)) | Complete ([`stratified-spec.md`](stratified-spec.md)) |
| Artifact 2G | SMT decidability analysis and structural decision procedure for `Layout_Bilinear` (40 organic `unknown`s, 14 Z3 timeouts) ([#532](https://github.com/sofeikov/shaperules/issues/532)) | Complete ([`layout-bilinear-spec.md`](layout-bilinear-spec.md)) |
| Artifact 3 | Standalone `QF_MDO` + factored-product solver prototype and differential verification | Complete ([`qf_mdo_solver.py`](qf_mdo_solver.py), [`factored_product_solver.py`](factored_product_solver.py)): it settles all 177 hard `QF_MDO` queries, and 159 of the 164 hard factored-product queries whose text is available. `src/shaperules` does not use it |
| Artifact 4 | Extended `tests/deciding.py` deciding sets for `reshape`, pure product equalities, and generalized ops | Planned |
| Artifact 5 | Upstream Z3 tactic RFC and SMT-LIB2 benchmark evaluation | Planned |

## Completeness frontier

Two distinct completeness targets govern this track:

- **Lean 4 deciding sets (rules vs. NumPy):** Single-axis ops (`broadcast`, `index`, `reduce`, `matmul`, `dot`, `inner`, `tensordot`, `vecdot`, `stack`, `transpose`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `arg_reduce`, `like`, `broadcast_to`, `clip`, `where`, `searchsorted`, plus `cumulative`, `partition`, and `argpartition` with an integer `axis`, and `diff` without `prepend`/`append`) fit `Deciding.lean` and have their `Compares` definitions and decided tests in `tests/test_deciding.py`. `RieszRefinement.lean` proves Riesz refinement and two-grid pullback (`deciding_set_sound_with_riesz`) for one unsettled equality `prodVarsForm xs = prodVarsForm ys` where both sides are products of distinct bare names with coefficient 1 and one single `Known` or `Refused` answer holds at every size (for example, multiplicative `broadcast` where another axis forces refusal). Plain `reshape` with distinct names (which has no single answer valid at every size and needs a by-cases theorem) and product equalities with constants, coefficients, sums, or floors (such as `(n, m) -> (2, 3)` or `(n, m) -> (2, k)`) remain open for Artifact 4. Artifacts 2C–2E ([#528](https://github.com/sofeikov/shaperules/issues/528), [#529](https://github.com/sofeikov/shaperules/issues/529), [#530](https://github.com/sofeikov/shaperules/issues/530)) cover, with the limits given in the table above, multi-axis sum/product ops (`concatenate`, `hstack`, `vstack`, `dstack`, `column_stack`, `pad`, `outer`, `tile`, `repeat`, `cumulative`/`partition`/`argpartition` with `axis=None`, and `diff` with `prepend`/`append`), chained/shared-variable product equalities, and `reshape(..., -1)`. Variable-rank runs (`*B`) and arbitrary `Facts` remain separate open scope.
- **SMT solver (`src/shaperules/_smt.py`):** [qf-mdo-spec.md](qf-mdo-spec.md) proves on paper that the `QF_MDO` procedure is complete and that the factored-product pre-pass is sound. Together they concern 67.9% of the hard queries: 34.6% are in the `QF_MDO` class, and in another 33.3% some condition factors. The Artifact 3 solver runs both as a separate program, and `src/shaperules` does not call it. It settles all 177 hard `QF_MDO` queries with a median of 4.4 ms (stock `z3_default` settles 169 of them within one second), and 159 of 164 hard factored-product queries (stock `z3_default` settles 150). [qf-mdo-spec.md](qf-mdo-spec.md#6-the-artifact-3-solver) has the details and the limits. Artifacts 2F–2G ([#531](https://github.com/sofeikov/shaperules/issues/531), [#532](https://github.com/sofeikov/shaperules/issues/532)) extend theoretical and empirical coverage to `Stratified_LIA_MDO` and `Layout_Bilinear`. `Cyclic_NIA`, which allows `* -> + -> *` cycles, can express every Diophantine equation, so the class as a whole is undecidable (Hilbert's 10th Problem). A single query in it can still be easy.

## Quickstart

Run the classifier, capture-hook, Artifact 2A specification, and benchmark-integrity tests:

```sh
uv run pytest -n 0 -q tests/test_smt_census.py tests/test_qf_mdo_spec.py
```

Run the tests of the Artifact 3 solver:

```sh
uv run pytest -q tests/test_qf_mdo_solver.py tests/test_qf_mdo_core.py tests/test_factored_product_solver.py tests/test_log_lp.py tests/test_minimal_solutions.py tests/test_mdo_oracle.py tests/test_solver_benchmark.py
```

Settle a query with it:

```python
import z3
from experimental.tensor_nia.qf_mdo_solver import solve_qf_mdo

a, b, c, d = z3.Ints("a b c d")
parity = [a * b == c * d, a % 4 == 0, b % 4 == 0, c % 4 != 0, d % 8 != 0, c >= 1, d >= 1, a >= 0, b >= 0]
print(solve_qf_mdo(parity).verdict)  # unsat
```

Compare it with stock Z3 on the committed queries:

```sh
uv run python -m experimental.tensor_nia.solver_benchmark experimental/tensor_nia/benchmarks/queries
```

Regenerate the full census (28 NumPy test files + 67 stress scenarios + full `.smt2` export + 4-tactic Z3 benchmark) into a temporary directory:

```sh
uv run python -m experimental.tensor_nia.smt_census all --out /tmp/smt_census_out --timeout-ms 1000 --slow-ms 50.0
```

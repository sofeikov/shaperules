# Lean 4 proofs for shaperules

This package formalizes the deciding-set theorem (`docs/internals/deciding.md`) and the strided layout morphism laws (`docs/internals/graph-repair-design.md` §2.1–2.3) in pure Lean 4 `Init` with no Mathlib dependency.

## What is proved

- `ShaperulesProofs/Deciding.lean`: mutual inductive AST for `PolyForm` and `Floor` atoms, `evalForm`, `periodForm` (`Q(f)`), `degreeForm`, `constant`, `increasing`, `threshold`, `neverEqual_sound`, `solve_sound`, univariate integer polynomial vanishing (`poly_factor`, `poly_eq_zero_of_roots`, `poly_eq_of_agree`, `poly_roots_length_le`), Lemma 1 (`lemma1_increasing`, `lemma1_threshold_stable`), Lemma 2 (`lemma2_form`, `lemma2_poly_shift`, `lemma2_axis_formula`), finite pigeonhole (`good_indices_length`), Lemma 3 (`lemma3_one_line`), grid induction (`grid_sound`), Main Theorem (`deciding_set_sound`), and `computeSide` matching `tests/deciding.py:_side`.
- `ShaperulesProofs/Deciding.lean` (Artifact 2C multi-axis `PolyAxisExpr` extension): recursive polynomial output-axis AST (`PolyAxisExpr`, `evalPolyAxisExpr`, `polyAxisInBounds`, `polyAxisDegree`) embedding `AxisFormula` and `ObeysAssumption` (`obeysPolyAssumption_of_obeysAssumption`), periodic polynomial shift (`lemma2_poly_axis_expr`), line and grid soundness (`lemma3_one_line_poly`, `deciding_set_poly_sound`), and executable degree-aware bounds (`computeSidePoly`, `computeSidePolyExprs`, `computeSidePoly_zero_eq_computeSide`, `computeSidePoly_sound`, `computeSidePolyExprs_sound`).
- `ShaperulesProofs/RieszRefinement.lean`: Riesz / Schreier multiplicative refinement over `Nat_{>0}` and all of `Nat` (`riesz_2x2_pos`, `riesz_2x2_nat`, `riesz_refinement_pos`, `riesz_refinement_zero`, `riesz_refinement_nat`), zero-locus hyperplane decomposition (`prod_eq_zero_iff_exists_pair_zero`), matrix product Fubini identity (`listProd_rowProds_eq_listProd_colProds`), monomial substitution preserving `evalForm`, `increasing`, `wfForm`, and `ObeysAssumption` (`evalForm_substMonoForm`, `increasing_substMonoForm`, `claimForms_substAnswer_wf`, `obeysAssumption_substMono`), canonical `p x q` substitution `rieszSubst` settling product equalities (`rieszSubst_settles_prod`, `riesz_settles_compared_pair`) and surjecting onto all solutions (`rieszSubst_surjective`, `rieszSubst_surjective_pos`), zero-set pullback (`riesz_zero_set_sound`), and end-to-end two-grid soundness (`deciding_set_sound_with_riesz`) lifting `Deciding.deciding_set_sound` to questions with one unsettled disjoint-variable product equality where one single `Known` or `Refused` answer holds everywhere (such as multiplicative `broadcast` where another axis forces refusal; plain `reshape` with distinct names needs a separate by-cases theorem).
- `ShaperulesProofs/RieszExtensions.lean`: shared-factor product cancellation (`shared_factor_cancel_iff`, `shared_factor_mul_cancel_iff`, `shared_factor_zero_set_sound`, `deciding_set_sound_shared_factor`), quadratic Hilbert basis over `Nat_{>0}` and `Nat` (`hilbert_square_pos`, `hilbert_square_nat`, `squareSubst_settles`, `squareSubst_surjective`, `deciding_set_sound_with_square`), linear-equality polynomial substitution with domain guards (`obeysAssumption_substPolyForm_dom`, `linearSolve_zero_set_sound_inc`, `linearSolve_cover_inc`), concrete two-disjoint-equality elimination (`deciding_set_sound_two_riesz`, no shared names), and general `ElimTree` elimination (`deciding_set_sound_multi_elim`, over caller-supplied trees, covers, and grids; equalities sharing names such as `a*b = c*d` with `a*c = b*d` need a supplied cover).
- `ShaperulesProofs/ViewFactorization.lean`: affine coordinate map `phi`, box non-emptiness iff (`box_nonempty_iff_no_zero`), unconditional split soundness for any signed stride (`split_preserves_phi`, `split_inv_preserves_phi`, `split_preserves_vol`), permutation soundness (`swap_adjacent_preserves_phi`, `perm_preserves_phi_image`, `perm_preserves_vol`), unit-axis insertion/deletion soundness (`insert_unit_preserves_phi`, `delete_unit_preserves_phi`), full iff Coalescence Lemma (`coalescence_fixed_stride_iff` and existential `coalescence_iff`), and Three-Phase commutation laws (unit axes commute out, splits commute left past permutations, and common refinement preserves `phi` with equal or strictly weaker coalescence conditions, plus witness `common_refinement_strictly_weaker_example`).
- `Main.lean`: builds the `shaperules_bounds` executable so `tests/test_proof_bounds.py` can differentially cross-check `tests/deciding.py` against the Lean implementation.
- `CheckAxioms.lean`: runs `#print axioms` on every main theorem and confirms only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) appear.

## What is assumed

- In `Deciding.lean`, the trusted oracle assumption is `ObeysAssumption` for single-axis rules (on each piece determined by `Compares`, NumPy either raises one fixed exception class or returns one fixed rank whose axes are affine-floor formulas `(a * s[i] + b) // q` with `q = divisorOf i`) and `ObeysPolyAssumption` for the multi-axis `PolyAxisExpr` theorems (`lemma3_one_line_poly`, `deciding_set_poly_sound`, `computeSidePoly_sound`, `computeSidePolyExprs_sound`: on each piece, every output axis is a `PolyAxisExpr` whose degree in `x` is at most `outDeg x`).
- Every `Floor` atom in an `increasing` form has a positive divisor and a non-negative canonical dividend (matching `shaperules.forms`'s invariant).
- In `ViewFactorization.lean`, the design doc's §2.1.4 coalescence iff requires choosing the merged stride `sigma_u` (not `sigma_v`) when `d_v = 1` and `d_u >= 2`; `coalescence_fixed_stride_iff` proves the exact condition for keeping `sigma_v`, and `coalescence_iff` proves the full §2.1.4 iff with an existential merged stride.
- In `deciding_set_sound`, recursive elimination of solved equality hyperplanes is supplied as the inductive hypothesis `h_on_Z`, matching the induction on variable count in `docs/internals/deciding.md`.

## Build and verify

```sh
cd proofs
lake build
lake env lean CheckAxioms.lean
```

From the repository root, cross-check `tests/deciding.py` against the compiled binary:

```sh
SHAPERULES_PROOFS_BIN=proofs/.lake/build/bin/shaperules_bounds uv run pytest tests/test_proof_bounds.py
```

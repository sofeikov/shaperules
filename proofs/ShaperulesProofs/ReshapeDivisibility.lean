import ShaperulesProofs.Deciding
import ShaperulesProofs.RieszRefinement

/-!
# Non-Constant Divisibility in `Compares` and `Deciding` for `reshape(..., -1)`

Formalizes deciding-set soundness for symbolic `reshape(..., -1)` in pure Lean 4 `Init`
(no Mathlib):

- **Extended comparison and oracle model:**
  - `DivCheck`, `DivCompares`, `isDivisible`, `sameDivPiece`, `ReshapeAxisFormula`,
    `evalReshapeAxisFormula`, `ObeysDivAssumption`, `agreesDiv`.
  - `reshapeNeg1Outcome`, a model of NumPy's `reshape(..., -1)` with unbounded integers, and proof
    `reshapeNeg1Outcome_obeysDivAssumption`.
- **Exact algebraic lemmas for `reshape(..., -1)`:**
  - `listProd_dvd_iff_exists_mul`, `reshape_neg1_divisible_iff_riesz`, `col0_eq_quotient`,
    `reshape_neg1_unique_quotient`, `reshape_neg1_zero_numer_pos_denom`,
    `reshape_neg1_zero_denom_iff`, `reshape_neg1_not_divisible_iff_rem`.
- **Polynomial algebra and finite-grid identity/positivity/periodicity lemmas:**
  - `addForm`, `scaleMonoForm`, `mulForm` on `PolyForm` with exact evaluation, well-formedness,
    period divisibility, and degree bounds.
  - `pos_on_valid_of_grid`: checking `0 < evalForm ρ f` on a finite grid settles positivity
    for all valid assignments.
  - `polyForm_eq_on_valid_of_grid`: checking `evalForm ρ f = evalForm ρ g` on a finite grid
    settles polynomial identity for all valid assignments.
  - `lemma2_dvd_periodic`: along `x = x0 + M * t` with `periodForm f * D ∣ M`, divisibility
    `D ∣ evalForm ρ f` is invariant in `t`.
  - `poly_dvd_of_consec` and `exists_good_non_dvd_index`: forward-difference divisibility
    theorem over `Int` and finite-block pigeonhole for avoiding unsettled equality roots.
- **Soundness theorems for `reshape(..., -1)`:**
  - `reshape_neg1_known_sound` and `reshape_neg1_oracle_known_sound`: finite-grid soundness
    for `Known` answers (proving `0 < denom`, `qForm * denom = numer`, and full agreement at
    every assignment `ρ : Env`).
  - `refused_const_div_sound`: constant-divisor periodic refusal soundness via `lemma2_form`.
  - `refused_mod_obstruction_sound`: symbolic-divisor refusal via finite-grid modular
    obstruction (`g ∣ denom` and `g ∤ numer`).
  - `size_bound_obstructed_of_grid` and `refused_size_bound_sound`: finite-grid size-bound
    refusal soundness when every valid assignment satisfies `denom ≤ 0 ∨ 0 < numer < denom`
    (covering `(n,) -> (-1, 2*n)`, `(n+1,) -> (-1, n+2)`, `(3,) -> (-1, k+4)`, and
    `(n, k) -> (-1, 2*n*k)`).
  - `refused_symbolic_div_sound`: symbolic-divisor refusal via Riesz pullback
    `rieszSubst xs (mVar :: ys) (base + 1)` on the divisible locus plus ordered finite main
    grid (`grid_sound_ordered`) on the non-divisible locus (for a real `reshape(..., -1)` oracle,
    applies only when `xs = []` with domain forcing `denom ≥ 2`, because with `increasing` domain
    forms and non-empty `xs` a valid point where `denom` divides `numer` always exists, e.g.
    `(n,) -> (-1, k)` with `k ≥ 2` succeeds at `n = k = 2`).
- **Concrete checked examples** covering Riesz matrix factorization, `Known` symbolic reshape,
  constant-divisor refusal, modular-obstruction refusal, zero-denominator boundaries, remainder
  witnesses, `() -> (-1, k)` (`k ≥ 2`) symbolic-divisor refusal, and size-bound refusals
  `(n,) -> (-1, 2*n)` and `(n + 1,) -> (-1, n + 2)`.
-/

namespace ShaperulesProofs.ReshapeDivisibility

open ShaperulesProofs.Deciding
open ShaperulesProofs.RieszRefinement

/-! ## Elementary `Int` Divisibility and Quotient Helpers -/

theorem int_ediv_mul_of_dvd {n d : Int} (hd : 0 < d) (hdvd : d ∣ n) :
    n.ediv d * d = n := by
  obtain ⟨k, rfl⟩ := hdvd
  have hne : d ≠ 0 := by omega
  have hdiv : (d * k).ediv d = k := Int.mul_ediv_cancel_left k hne
  rw [hdiv, Int.mul_comm]

theorem int_mul_ediv_of_pos {q d : Int} (hd : 0 < d) :
    (q * d).ediv d = q :=
  Int.mul_ediv_cancel q (by omega : d ≠ 0)

theorem int_not_dvd_of_pos_lt {a b : Int} (ha : 0 < a) (hlt : a < b) : ¬ (b ∣ a) := by
  rintro ⟨k, hk⟩
  have hb : 0 < b := by omega
  have hk_pos : 1 ≤ k := by
    by_cases hle : k ≤ 0
    · have hnonpos : b * k ≤ 0 := by
        have := Int.mul_le_mul_of_nonneg_left hle (by omega : (0 : Int) ≤ b)
        simpa using this
      omega
    · omega
  have hge : b ≤ b * k := by
    have := Int.mul_le_mul_of_nonneg_left hk_pos (by omega : (0 : Int) ≤ b)
    simpa using this
  omega

theorem int_dvd_add_mul_iff {d a k : Int} : d ∣ a + d * k ↔ d ∣ a := by
  constructor
  · intro h
    have hsub := Int.dvd_sub h (Int.dvd_mul_right d k)
    have heq : a + d * k - d * k = a := by omega
    rwa [heq] at hsub
  · intro h
    exact Int.dvd_add h (Int.dvd_mul_right d k)

/-! ## Extended Comparison & Oracle Model (`DivCompares`, `sameDivPiece`, `ObeysDivAssumption`) -/

/-- A non-constant divisibility check between two size entries in `sizes`. -/
structure DivCheck where
  /-- Index of the numerator size (e.g., total source element count) in `sizes`. -/
  numer : Nat
  /-- Index of the denominator size (e.g., product of known target dims) in `sizes`. -/
  denom : Nat
  deriving Repr, BEq

/-- Extended `Compares` adding non-constant divisibility checks `denom > 0 ∧ denom ∣ numer`. -/
structure DivCompares where
  /-- Underlying threshold, constant-divisor, and equality comparisons from `Deciding.Compares`. -/
  base : Compares
  /-- Non-constant divisibility checks `(numerIdx, denomIdx)`. -/
  divisible : List DivCheck

/-- Exact non-constant divisibility predicate: denominator is strictly positive and divides numerator. -/
def isDivisible (sizes : List PolyForm) (dc : DivCheck) (ρ : Env) : Prop :=
  let n := evalForm ρ (sizes.getD dc.numer .zero)
  let d := evalForm ρ (sizes.getD dc.denom .zero)
  0 < d ∧ d ∣ n

/--
Extended piece equivalence: two assignments lie in the same piece when every comparison in
`dcmp.base` evaluates identically and every `dc ∈ dcmp.divisible` has the same denominator
positivity (`0 < denom`) and exact divisibility (`isDivisible`) truth values.
-/
def sameDivPiece (dcmp : DivCompares) (sizes : List PolyForm) (ρ1 ρ2 : Env) : Prop :=
  samePiece dcmp.base sizes ρ1 ρ2 ∧
  (∀ dc ∈ dcmp.divisible,
    (0 < evalForm ρ1 (sizes.getD dc.denom .zero) ↔
     0 < evalForm ρ2 (sizes.getD dc.denom .zero)) ∧
    (isDivisible sizes dc ρ1 ↔ isDivisible sizes dc ρ2))

theorem sameDivPiece_refl (dcmp : DivCompares) (sizes : List PolyForm) (ρ : Env) :
    sameDivPiece dcmp sizes ρ ρ :=
  ⟨⟨fun _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩, fun _ _ => ⟨Iff.rfl, Iff.rfl⟩⟩

theorem sameDivPiece_symm {dcmp : DivCompares} {sizes : List PolyForm} {ρ1 ρ2 : Env}
    (h : sameDivPiece dcmp sizes ρ1 ρ2) : sameDivPiece dcmp sizes ρ2 ρ1 :=
  ⟨⟨fun bc hbc => (h.1.1 bc hbc).symm, fun ab hab => (h.1.2 ab hab).symm⟩,
   fun dc hdc => ⟨(h.2 dc hdc).1.symm, (h.2 dc hdc).2.symm⟩⟩

theorem sameDivPiece_trans {dcmp : DivCompares} {sizes : List PolyForm} {ρ1 ρ2 ρ3 : Env}
    (h12 : sameDivPiece dcmp sizes ρ1 ρ2) (h23 : sameDivPiece dcmp sizes ρ2 ρ3) :
    sameDivPiece dcmp sizes ρ1 ρ3 :=
  ⟨⟨fun bc hbc => (h12.1.1 bc hbc).trans (h23.1.1 bc hbc),
    fun ab hab => (h12.1.2 ab hab).trans (h23.1.2 ab hab)⟩,
   fun dc hdc => ⟨(h12.2 dc hdc).1.trans (h23.2 dc hdc).1,
                  (h12.2 dc hdc).2.trans (h23.2 dc hdc).2⟩⟩

/--
An output axis formula for `reshape(..., -1)`: either a standard affine-floor `AxisFormula`
from `Deciding` or an exact quotient `sizes[dc.numer] / sizes[dc.denom]` for `dc ∈ dcmp.divisible`.
-/
inductive ReshapeAxisFormula where
  | affine (af : AxisFormula)
  | quotient (dc : DivCheck)

/-- Evaluate a `ReshapeAxisFormula` at assignment `ρ`. -/
def evalReshapeAxisFormula (dcmp : DivCompares) (sizes : List PolyForm) (ρ : Env) :
    ReshapeAxisFormula → Int
  | .affine af => evalAxisFormula dcmp.base sizes ρ af
  | .quotient dc =>
    (evalForm ρ (sizes.getD dc.numer .zero)).ediv (evalForm ρ (sizes.getD dc.denom .zero))

/--
Extended trusted assumption on NumPy for `reshape(..., -1)`:
on every piece of `sameDivPiece`, either the oracle raises one fixed exception class on all
valid points of the piece, or it returns one fixed rank whose axes are `ReshapeAxisFormula`s
where every `.affine` axis refers to a valid index in `sizes` and every `.quotient dc` axis
belongs to `dcmp.divisible` and is exact (`isDivisible sizes dc ρ`) on all valid points of
the piece.
-/
def ObeysDivAssumption (oracle : Env → Outcome) (dcmp : DivCompares)
    (sizes domain : List PolyForm) : Prop :=
  ∀ ρ0 : Env,
    (∃ exc : Nat, ∀ ρ : Env, sameDivPiece dcmp sizes ρ0 ρ → isValid domain ρ →
      oracle ρ = .raised exc) ∨
    (∃ fs : List ReshapeAxisFormula,
      (∀ rf ∈ fs, match rf with
        | .affine af => ∀ i, af.src = some i → i < sizes.length
        | .quotient dc =>
          dc ∈ dcmp.divisible ∧ dc.numer < sizes.length ∧ dc.denom < sizes.length ∧
          ∀ ρ : Env, sameDivPiece dcmp sizes ρ0 ρ → isValid domain ρ → isDivisible sizes dc ρ) ∧
      ∀ ρ : Env, sameDivPiece dcmp sizes ρ0 ρ → isValid domain ρ →
        oracle ρ = .shape (fs.map (evalReshapeAxisFormula dcmp sizes ρ)))

/-- Agreement between a `reshape`-capable oracle and a rule's `Answer` at assignment `ρ`. -/
def agreesDiv (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer) (ρ : Env) : Prop :=
  agrees oracle domain answer ρ

theorem agreesDiv_iff_agrees (oracle : Env → Outcome) (domain : List PolyForm)
    (answer : Answer) (ρ : Env) :
    agreesDiv oracle domain answer ρ ↔ agrees oracle domain answer ρ :=
  Iff.rfl

/-- Every base `ObeysAssumption` embeds into `ObeysDivAssumption` with `divisible = []`. -/
theorem obeysDivAssumption_of_obeysAssumption
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm)
    (h : ObeysAssumption oracle cmp sizes domain) :
    ObeysDivAssumption oracle ⟨cmp, []⟩ sizes domain := by
  intro ρ0
  cases h ρ0 with
  | inl hr =>
    obtain ⟨exc, hexc⟩ := hr
    exact Or.inl ⟨exc, fun ρ hsp hv => hexc ρ hsp.1 hv⟩
  | inr hs =>
    obtain ⟨fs, hbounds, hfs⟩ := hs
    refine Or.inr ⟨fs.map ReshapeAxisFormula.affine, ?_, ?_⟩
    · intro rf hrf
      obtain ⟨af, haf, rfl⟩ := List.mem_map.mp hrf
      exact hbounds af haf
    · intro ρ hsp hv
      rw [hfs ρ hsp.1 hv, List.map_map]
      rfl

/-! ### A Model of NumPy's `reshape(..., -1)` -/

/--
Model of NumPy's `reshape(..., -1)`, written by hand in Lean over unbounded integers. NumPy itself
is not part of the proof, and it also raises where sizes pass 64 bits, for example for
`(0, 5) -> (-1, 2^32, 2^31)`, where this model returns a shape. The outcome is for a call with
numerator size at `dc.numer`,
known-target product at `dc.denom`, known target axis indices `knownBefore` and `knownAfter`
around the `-1` hole, and `ValueError` exception id `valErr`:
- When `0 < denom` and `denom ∣ numer` (including `numer = 0 ∧ denom > 0`, giving hole axis `0`),
  returns `.shape (before ++ [numer / denom] ++ after)`.
- Otherwise (`denom = 0` — whether `numer = 0` or `numer > 0` — or `¬ (denom ∣ numer)`),
  returns `.raised valErr`.
-/
noncomputable def reshapeNeg1Outcome (sizes : List PolyForm) (dc : DivCheck)
    (knownBefore knownAfter : List Nat) (valErr : Nat) (ρ : Env) : Outcome :=
  let n := evalForm ρ (sizes.getD dc.numer .zero)
  let d := evalForm ρ (sizes.getD dc.denom .zero)
  if _ : 0 < d ∧ d ∣ n then
    let b := knownBefore.map (fun i => evalForm ρ (sizes.getD i .zero))
    let a := knownAfter.map (fun i => evalForm ρ (sizes.getD i .zero))
    .shape (b ++ [n.ediv d] ++ a)
  else
    .raised valErr

/-- The model `reshapeNeg1Outcome` satisfies `ObeysDivAssumption`. -/
theorem reshapeNeg1Outcome_obeysDivAssumption
    (sizes domain : List PolyForm) (dc : DivCheck)
    (knownBefore knownAfter : List Nat) (valErr : Nat)
    (h_num : dc.numer < sizes.length) (h_den : dc.denom < sizes.length)
    (h_bef : ∀ i ∈ knownBefore, i < sizes.length)
    (h_aft : ∀ i ∈ knownAfter, i < sizes.length) :
    ObeysDivAssumption (reshapeNeg1Outcome sizes dc knownBefore knownAfter valErr)
      ⟨⟨[], [], []⟩, [dc]⟩ sizes domain := by
  let dcmp : DivCompares := ⟨⟨[], [], []⟩, [dc]⟩
  intro ρ0
  by_cases hdiv0 : isDivisible sizes dc ρ0
  · right
    let fs : List ReshapeAxisFormula :=
      knownBefore.map (fun i => .affine ⟨some i, 1, 0⟩) ++
      [.quotient dc] ++
      knownAfter.map (fun i => .affine ⟨some i, 1, 0⟩)
    refine ⟨fs, ?_, ?_⟩
    · intro rf hrf
      cases List.mem_append.mp hrf with
      | inl h1 =>
        cases List.mem_append.mp h1 with
        | inl hb =>
          obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hb
          intro j hj
          cases hj
          exact h_bef i hi
        | inr hq =>
          have heq : rf = .quotient dc := List.mem_singleton.mp hq
          subst heq
          refine ⟨List.mem_singleton.mpr rfl, h_num, h_den, ?_⟩
          intro ρ hsp _
          exact (hsp.2 dc (List.mem_singleton.mpr rfl)).2.mp hdiv0
      | inr ha =>
        obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ha
        intro j hj
        cases hj
        exact h_aft i hi
    · intro ρ hsp _
      have hdiv : isDivisible sizes dc ρ :=
        (hsp.2 dc (List.mem_singleton.mpr rfl)).2.mp hdiv0
      have hcond : 0 < evalForm ρ (sizes.getD dc.denom .zero) ∧
          evalForm ρ (sizes.getD dc.denom .zero) ∣ evalForm ρ (sizes.getD dc.numer .zero) := hdiv
      unfold reshapeNeg1Outcome
      rw [dif_pos hcond]
      have hmap_aff : ∀ idxs : List Nat,
          (idxs.map (fun i => ReshapeAxisFormula.affine ⟨some i, 1, 0⟩)).map
            (evalReshapeAxisFormula dcmp sizes ρ) =
          idxs.map (fun i => evalForm ρ (sizes.getD i .zero)) := by
        intro idxs
        induction idxs with
        | nil => rfl
        | cons i is ih =>
          simp only [List.map_cons, evalReshapeAxisFormula, evalAxisFormula,
            Compares.divisorOf, List.find?, Int.one_mul, Int.add_zero, ih]
          change (evalForm ρ (sizes.getD i .zero)) / (1 : Int) :: _ = _
          rw [Int.ediv_one]
      simp only [fs, List.map_append, List.map_cons, List.map_nil, hmap_aff,
        evalReshapeAxisFormula]
  · left
    refine ⟨valErr, fun ρ hsp _ => ?_⟩
    have hndiv : ¬ isDivisible sizes dc ρ :=
      fun h => hdiv0 ((hsp.2 dc (List.mem_singleton.mpr rfl)).2.mpr h)
    unfold isDivisible at hndiv
    unfold reshapeNeg1Outcome
    rw [dif_neg hndiv]

/-! ## Exact Algebraic Lemmas for `reshape(..., -1)` -/

/-- Column-0 product of a matrix `M` (defaults empty rows to `1`). -/
def col0Prod (M : List (List Nat)) : Nat :=
  listProd (M.map (fun r => r.headD 1))

theorem colProds_succ_eq_cons (q : Nat) (M : List (List Nat))
    (hrows : ∀ r ∈ M, r.length = q + 1) :
    colProds (q + 1) M = col0Prod M :: colProds q (M.map List.tail) := by
  induction M with
  | nil =>
    simp [colProds, col0Prod, listProd, List.replicate_succ]
  | cons r rs ih =>
    have hr : r.length = q + 1 := hrows r (List.mem_cons_self _ _)
    have hrs : ∀ r' ∈ rs, r'.length = q + 1 := fun r' hr' => hrows r' (List.mem_cons_of_mem _ hr')
    cases r with
    | nil => simp at hr
    | cons a as =>
      simp only [colProds, ih hrs, mulZip, col0Prod, List.map_cons, List.headD_cons,
        List.tail_cons, listProd_cons]

/-- Divisibility of list products is equivalent to existence of a quotient axis `m`. -/
theorem listProd_dvd_iff_exists_mul (xs ys : List Nat) :
    listProd ys ∣ listProd xs ↔ ∃ m : Nat, listProd xs = listProd (m :: ys) := by
  constructor
  · rintro ⟨m, hm⟩
    exact ⟨m, by simpa [listProd, Nat.mul_comm] using hm⟩
  · rintro ⟨m, hm⟩
    exact ⟨m, by simpa [listProd, Nat.mul_comm] using hm⟩

/--
When `0 < listProd ys`, the inferred `-1` axis `m` in `listProd xs = listProd (m :: ys)`
is unique and equals `listProd xs / listProd ys`.
-/
theorem reshape_neg1_unique_quotient (xs ys : List Nat) (hpos : 0 < listProd ys)
    {m : Nat} (hm : listProd xs = listProd (m :: ys)) :
    m = listProd xs / listProd ys := by
  simp only [listProd_cons] at hm
  rw [hm, Nat.mul_div_cancel _ hpos]

/--
Exact Riesz characterization of `reshape(..., -1)` divisibility:
for `0 < listProd ys`, `listProd ys ∣ listProd xs` holds if and only if there exists an
`xs.length x (ys.length + 1)` matrix `M` with row products `xs` and trailing column products `ys`.
-/
theorem reshape_neg1_divisible_iff_riesz (xs ys : List Nat) (_hpos : 0 < listProd ys) :
    listProd ys ∣ listProd xs ↔
      ∃ M : List (List Nat),
        M.length = xs.length ∧
        (∀ r ∈ M, r.length = ys.length + 1) ∧
        rowProds M = xs ∧
        (colProds (ys.length + 1) M).tail = ys ∧
        col0Prod M = listProd xs / listProd ys := by
  constructor
  · intro hdvd
    let m := listProd xs / listProd ys
    have hm : listProd xs = listProd (m :: ys) := by
      simp only [listProd_cons, m]
      rw [Nat.mul_comm]
      exact (Nat.mul_div_cancel' hdvd).symm
    obtain ⟨M, hlen, hrows, hrowp, hcolp⟩ := (riesz_refinement_nat xs (m :: ys)).mp hm
    simp only [List.length_cons] at hrows hcolp
    have hsplit := colProds_succ_eq_cons ys.length M hrows
    rw [hsplit] at hcolp
    have hcons := List.cons.inj hcolp
    refine ⟨M, hlen, hrows, hrowp, ?_, hcons.1⟩
    rw [hsplit, List.tail_cons, hcons.2]
  · rintro ⟨M, _, hrows, hrowp, htail, _⟩
    have hsplit := colProds_succ_eq_cons ys.length M hrows
    have htail_eq : colProds ys.length (M.map List.tail) = ys := by
      rw [hsplit, List.tail_cons] at htail
      exact htail
    have hfub := listProd_rowProds_eq_listProd_colProds (ys.length + 1) M hrows
    rw [hrowp, hsplit, htail_eq, listProd_cons] at hfub
    exact ⟨col0Prod M, by rw [Nat.mul_comm]; exact hfub⟩

/--
For any `xs.length x (ys.length + 1)` Riesz matrix `M` with `rowProds M = xs` and
`(colProds (ys.length + 1) M).tail = ys` (with `0 < listProd ys`), column 0's product equals
the exact inferred `-1` axis `listProd xs / listProd ys`.
-/
theorem col0_eq_quotient (xs ys : List Nat) (hpos : 0 < listProd ys)
    (M : List (List Nat)) (hrows : ∀ r ∈ M, r.length = ys.length + 1)
    (hrowp : rowProds M = xs) (htail : (colProds (ys.length + 1) M).tail = ys) :
    col0Prod M = listProd xs / listProd ys := by
  have hsplit := colProds_succ_eq_cons ys.length M hrows
  have htail_eq : colProds ys.length (M.map List.tail) = ys := by
    rw [hsplit, List.tail_cons] at htail
    exact htail
  have hfub := listProd_rowProds_eq_listProd_colProds (ys.length + 1) M hrows
  rw [hrowp, hsplit, htail_eq] at hfub
  exact reshape_neg1_unique_quotient xs ys hpos hfub

/-- Zero-numerator, positive-denominator case: `0` is the unique valid `-1` axis. -/
theorem reshape_neg1_zero_numer_pos_denom (xs ys : List Nat)
    (hx0 : listProd xs = 0) (hypos : 0 < listProd ys) :
    listProd ys ∣ listProd xs ∧
    listProd xs / listProd ys = 0 ∧
    (∀ m : Nat, listProd xs = listProd (m :: ys) ↔ m = 0) := by
  refine ⟨by rw [hx0]; exact Nat.dvd_zero _, by rw [hx0, Nat.zero_div], ?_⟩
  intro m
  simp only [hx0, listProd_cons]
  constructor
  · intro h
    cases Nat.mul_eq_zero.mp h.symm with
    | inl hm => exact hm
    | inr hy => omega
  · intro hm
    subst hm
    simp

/--
Exact characterization of the `denom = 0` boundary for `reshape(..., -1)`:
`listProd ys = 0` iff `0 ∈ ys`, splitting into:
- ambiguous zero-volume (`listProd xs = 0`, where every `m : Nat` satisfies `∏ xs = m * ∏ ys`),
- mismatched nonzero-volume (`0 < listProd xs`, where no `m : Nat` satisfies `∏ xs = m * ∏ ys`).
In both cases NumPy raises `ValueError`.
-/
theorem reshape_neg1_zero_denom_iff (xs ys : List Nat) :
    listProd ys = 0 ↔
      0 ∈ ys ∧
      ((listProd xs = 0 ∧ ∀ m : Nat, listProd xs = listProd (m :: ys)) ∨
       (0 < listProd xs ∧ ∀ m : Nat, listProd xs ≠ listProd (m :: ys))) := by
  constructor
  · intro hy0
    refine ⟨(listProd_eq_zero_iff ys).mp hy0, ?_⟩
    by_cases hx0 : listProd xs = 0
    · left
      exact ⟨hx0, fun m => by simp [listProd_cons, hx0, hy0]⟩
    · right
      refine ⟨Nat.pos_of_ne_zero hx0, fun m h => ?_⟩
      simp [listProd_cons, hy0] at h
      exact hx0 h
  · rintro ⟨hy, _⟩
    exact (listProd_eq_zero_iff ys).mpr hy

/--
Exact remainder characterization of non-divisibility:
when `0 < listProd ys`, `¬ (listProd ys ∣ listProd xs)` holds iff
`listProd xs = q * listProd ys + r` with `0 < r < listProd ys`.
-/
theorem reshape_neg1_not_divisible_iff_rem (xs ys : List Nat) (hpos : 0 < listProd ys) :
    ¬ (listProd ys ∣ listProd xs) ↔
      ∃ q r : Nat, listProd xs = q * listProd ys + r ∧ 0 < r ∧ r < listProd ys := by
  constructor
  · intro hndvd
    refine ⟨listProd xs / listProd ys, listProd xs % listProd ys, ?_, ?_, Nat.mod_lt _ hpos⟩
    · rw [Nat.mul_comm]
      exact (Nat.div_add_mod (listProd xs) (listProd ys)).symm
    · apply Nat.pos_of_ne_zero
      intro hrem0
      exact hndvd (Nat.dvd_of_mod_eq_zero hrem0)
  · rintro ⟨q, r, heq, hrpos, hrlt⟩ hdvd
    have hmod0 : listProd xs % listProd ys = 0 := Nat.mod_eq_zero_of_dvd hdvd
    have hmodr : listProd xs % listProd ys = r := by
      rw [heq, Nat.mul_comm q (listProd ys), Nat.mul_add_mod, Nat.mod_eq_of_lt hrlt]
    omega

/-! ## Polynomial Arithmetic on `PolyForm` (`addForm`, `scaleMonoForm`, `mulForm`) -/

/-- Sum of two `PolyForm`s (term concatenation). -/
def addForm : PolyForm → PolyForm → PolyForm
  | .zero, q => q
  | .term m c rest, q => .term m c (addForm rest q)

/-- Multiply every term of a `PolyForm` by `c * m`. -/
def scaleMonoForm (m : Mono) (c : Int) : PolyForm → PolyForm
  | .zero => .zero
  | .term m' c' rest => .term (appendMono m m') (c * c') (scaleMonoForm m c rest)

/-- Product of two `PolyForm`s. -/
def mulForm : PolyForm → PolyForm → PolyForm
  | .zero, _ => .zero
  | .term m c rest, q => addForm (scaleMonoForm m c q) (mulForm rest q)

theorem evalForm_addForm (ρ : Env) : ∀ (p q : PolyForm),
    evalForm ρ (addForm p q) = evalForm ρ p + evalForm ρ q
  | .zero, _ => by simp [addForm, evalForm]
  | .term m c rest, q => by
    simp only [addForm, evalForm, evalForm_addForm ρ rest q]
    omega

theorem evalForm_scaleMonoForm (ρ : Env) (m : Mono) (c : Int) : ∀ (q : PolyForm),
    evalForm ρ (scaleMonoForm m c q) = (c * evalMono ρ m) * evalForm ρ q
  | .zero => by simp [scaleMonoForm, evalForm]
  | .term m' c' rest => by
    simp only [scaleMonoForm, evalForm, evalMono_appendMono, evalForm_scaleMonoForm ρ m c rest]
    rw [Int.mul_add]
    have hterm : c * c' * (evalMono ρ m * evalMono ρ m') =
        c * evalMono ρ m * (c' * evalMono ρ m') := by
      simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    omega

theorem evalForm_mulForm (ρ : Env) : ∀ (p q : PolyForm),
    evalForm ρ (mulForm p q) = evalForm ρ p * evalForm ρ q
  | .zero, _ => by simp [mulForm, evalForm]
  | .term m c rest, q => by
    simp only [mulForm, evalForm_addForm, evalForm_scaleMonoForm, evalForm_mulForm ρ rest q,
      evalForm, Int.add_mul]

theorem wfForm_addForm : ∀ {p q : PolyForm}, wfForm p → wfForm q → wfForm (addForm p q)
  | .zero, _, _, hq => hq
  | .term _ _ _, _, ⟨hm, hr⟩, hq => ⟨hm, wfForm_addForm hr hq⟩

theorem wfForm_scaleMonoForm {m : Mono} (hm : wfMono m) (c : Int) :
    ∀ {q : PolyForm}, wfForm q → wfForm (scaleMonoForm m c q)
  | .zero, _ => trivial
  | .term _ _ _, ⟨hm', hr⟩ => ⟨wfMono_appendMono hm hm', wfForm_scaleMonoForm hm c hr⟩

theorem wfForm_mulForm : ∀ {p q : PolyForm}, wfForm p → wfForm q → wfForm (mulForm p q)
  | .zero, _, _, _ => trivial
  | .term _ c _, _, ⟨hm, hr⟩, hq =>
    wfForm_addForm (wfForm_scaleMonoForm hm c hq) (wfForm_mulForm hr hq)

theorem periodMono_appendMono_dvd {M : Nat} : ∀ {m1 m2 : Mono},
    periodMono m1 ∣ M → periodMono m2 ∣ M → periodMono (appendMono m1 m2) ∣ M
  | .one, _, _, h2 => h2
  | .cons a r, m2, h1, h2 => by
    simp only [appendMono, periodMono] at h1 ⊢
    exact Nat.lcm_dvd (Nat.dvd_trans (Nat.dvd_lcm_left _ _) h1)
      (periodMono_appendMono_dvd (Nat.dvd_trans (Nat.dvd_lcm_right _ _) h1) h2)

theorem periodForm_addForm_dvd {M : Nat} : ∀ {p q : PolyForm},
    periodForm p ∣ M → periodForm q ∣ M → periodForm (addForm p q) ∣ M
  | .zero, _, _, hq => hq
  | .term _ _ _, _, hp, hq => by
    simp only [addForm, periodForm] at hp ⊢
    exact Nat.lcm_dvd (Nat.dvd_trans (Nat.dvd_lcm_left _ _) hp)
      (periodForm_addForm_dvd (Nat.dvd_trans (Nat.dvd_lcm_right _ _) hp) hq)

theorem periodForm_scaleMonoForm_dvd {M : Nat} {m : Mono} (hm : periodMono m ∣ M) (c : Int) :
    ∀ {q : PolyForm}, periodForm q ∣ M → periodForm (scaleMonoForm m c q) ∣ M
  | .zero, _ => Nat.one_dvd M
  | .term _ _ _, hq => by
    simp only [scaleMonoForm, periodForm] at hq ⊢
    exact Nat.lcm_dvd (periodMono_appendMono_dvd hm (Nat.dvd_trans (Nat.dvd_lcm_left _ _) hq))
      (periodForm_scaleMonoForm_dvd hm c (Nat.dvd_trans (Nat.dvd_lcm_right _ _) hq))

theorem periodForm_mulForm_dvd {M : Nat} : ∀ {p q : PolyForm},
    periodForm p ∣ M → periodForm q ∣ M → periodForm (mulForm p q) ∣ M
  | .zero, _, _, _ => Nat.one_dvd M
  | .term _ c _, _, hp, hq => by
    simp only [mulForm, periodForm] at hp ⊢
    exact periodForm_addForm_dvd
      (periodForm_scaleMonoForm_dvd (Nat.dvd_trans (Nat.dvd_lcm_left _ _) hp) c hq)
      (periodForm_mulForm_dvd (Nat.dvd_trans (Nat.dvd_lcm_right _ _) hp) hq)

theorem degreeMono_appendMono (x : Nat) : ∀ (m1 m2 : Mono),
    degreeMono x (appendMono m1 m2) = degreeMono x m1 + degreeMono x m2
  | .one, _ => by simp [appendMono, degreeMono]
  | .cons a r, m2 => by
    simp only [appendMono, degreeMono, degreeMono_appendMono x r m2, Nat.add_assoc]

theorem degreeForm_addForm_le (x : Nat) : ∀ (p q : PolyForm),
    degreeForm x (addForm p q) ≤ max (degreeForm x p) (degreeForm x q)
  | .zero, _ => by simp [addForm, degreeForm]
  | .term _ _ rest, q => by
    have ih := degreeForm_addForm_le x rest q
    simp only [addForm, degreeForm]
    omega

theorem degreeForm_scaleMonoForm_le (x : Nat) (m : Mono) (c : Int) : ∀ (q : PolyForm),
    degreeForm x (scaleMonoForm m c q) ≤ degreeMono x m + degreeForm x q
  | .zero => by simp [scaleMonoForm, degreeForm]
  | .term m' _ rest => by
    have ih := degreeForm_scaleMonoForm_le x m c rest
    simp only [scaleMonoForm, degreeForm, degreeMono_appendMono]
    omega

theorem degreeForm_mulForm_le (x : Nat) : ∀ (p q : PolyForm),
    degreeForm x (mulForm p q) ≤ degreeForm x p + degreeForm x q
  | .zero, _ => by simp [mulForm, degreeForm]
  | .term m c rest, q => by
    have hadd := degreeForm_addForm_le x (scaleMonoForm m c q) (mulForm rest q)
    have hsc := degreeForm_scaleMonoForm_le x m c q
    have ih := degreeForm_mulForm_le x rest q
    simp only [mulForm, degreeForm]
    omega

/-! ## Finite-Grid Positivity, Polynomial Identity, and Periodicity Theorems -/

/--
Finite-grid positivity theorem:
if `f` and every form in `domain` are `increasing`, and `B x` exceeds both `threshold f 1`
and `threshold h 0` for all `h ∈ domain`, then checking `0 < evalForm ρ f` on the finite
grid `∀ x ∈ vars, ρ x < B x` (at valid points) proves `0 < evalForm ρ f` at EVERY valid `ρ : Env`.
-/
theorem pos_on_valid_of_grid
    (domain : List PolyForm) (f : PolyForm) (vars : List Nat) (B : Nat → Nat)
    (h_dom_inc : ∀ h ∈ domain, increasing h)
    (h_f_inc : increasing f)
    (h_B_f : ∀ x ∈ vars, threshold f 1 < B x)
    (h_B_dom : ∀ x ∈ vars, ∀ h ∈ domain, threshold h 0 < B x)
    (h_grid : ∀ ρ : Env, (∀ x ∈ vars, ρ x < B x) → isValid domain ρ → 0 < evalForm ρ f) :
    ∀ ρ : Env, isValid domain ρ → 0 < evalForm ρ f := by
  apply grid_sound vars B (fun ρ => isValid domain ρ → 0 < evalForm ρ f)
  · intro x hx ρ hbound n hvalid_n
    by_cases hlt : n < B x
    · exact hbound n hlt hvalid_n
    · let t0 := B x - 1
      have hBpos : 0 < B x := Nat.zero_lt_of_lt (h_B_f x hx)
      have ht0_lt : t0 < B x := by omega
      have ht0_f : threshold f 1 ≤ t0 := by have := h_B_f x hx; omega
      have hn_f : threshold f 1 ≤ n := by have := h_B_f x hx; omega
      have hvalid_t0 : isValid domain (update ρ x t0) := by
        intro h hh
        have ht0_h : threshold h 0 ≤ t0 := by have := h_B_dom x hx h hh; omega
        have hn_h : threshold h 0 ≤ n := by have := h_B_dom x hx h hh; omega
        have hst := lemma1_threshold_stable ρ x h 0 (h_dom_inc h hh) ht0_h hn_h
        have hge := hvalid_n h hh
        have hnot_n : ¬ (evalForm (update ρ x n) h < 0) := by omega
        have hnot_t0 : ¬ (evalForm (update ρ x t0) h < 0) := fun hlt0 => hnot_n (hst.mp hlt0)
        omega
      have hpos_t0 := hbound t0 ht0_lt hvalid_t0
      have hst_f := lemma1_threshold_stable ρ x f 1 h_f_inc ht0_f hn_f
      have hnot_t0 : ¬ (evalForm (update ρ x t0) f < 1) := by omega
      have hnot_n : ¬ (evalForm (update ρ x n) f < 1) := fun hlt1 => hnot_t0 (hst_f.mpr hlt1)
      omega
  · exact h_grid

/--
Finite-grid polynomial identity theorem:
if `f` and `g` are well-formed `PolyForm`s, every form in `domain` is `increasing`, and for
every `x ∈ vars` we have `T x ≥ threshold h 0`, `M x > 0` divisible by `periodForm f` and
`periodForm g`, and `d x ≥ max (degreeForm x f) (degreeForm x g)`, then agreement
`evalForm ρ f = evalForm ρ g` on the finite grid `∀ x ∈ vars, ρ x < T x + M x * (d x + 1)`
(at valid points) proves `evalForm ρ f = evalForm ρ g` at EVERY valid `ρ : Env`.
-/
theorem polyForm_eq_on_valid_of_grid
    (domain : List PolyForm) (f g : PolyForm) (vars : List Nat)
    (T M d : Nat → Nat)
    (h_dom_inc : ∀ h ∈ domain, increasing h)
    (h_f_wf : wfForm f) (h_g_wf : wfForm g)
    (h_M_pos : ∀ x ∈ vars, 0 < M x)
    (h_T_dom : ∀ x ∈ vars, ∀ h ∈ domain, threshold h 0 ≤ T x)
    (h_M_f : ∀ x ∈ vars, periodForm f ∣ M x)
    (h_M_g : ∀ x ∈ vars, periodForm g ∣ M x)
    (h_d_f : ∀ x ∈ vars, degreeForm x f ≤ d x)
    (h_d_g : ∀ x ∈ vars, degreeForm x g ≤ d x)
    (h_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < T x + M x * (d x + 1)) →
      isValid domain ρ → evalForm ρ f = evalForm ρ g) :
    ∀ ρ : Env, isValid domain ρ → evalForm ρ f = evalForm ρ g := by
  let B := fun x => T x + M x * (d x + 1)
  apply grid_sound vars B (fun ρ => isValid domain ρ → evalForm ρ f = evalForm ρ g)
  · intro x hx ρ hbound n hvalid_n
    by_cases hnT : n < T x
    · have hMpos := h_M_pos x hx
      have hlt : n < B x := by
        dsimp only [B]
        have : 1 ≤ M x * (d x + 1) := Nat.mul_pos hMpos (Nat.succ_pos _)
        omega
      exact hbound n hlt hvalid_n
    · have hnT' : T x ≤ n := Nat.le_of_not_lt hnT
      have hMpos := h_M_pos x hx
      let r := (n - T x) % M x
      let x0 := T x + r
      let tn := (n - T x) / M x
      have hr_lt : r < M x := Nat.mod_lt _ hMpos
      have hx0_ge : T x ≤ x0 := Nat.le_add_right _ _
      have hn_eq : x0 + M x * tn = n := by
        have hdiv := Nat.div_add_mod (n - T x) (M x)
        dsimp only [x0, r, tn]
        omega
      have hvalid_all : ∀ t : Nat, isValid domain (update ρ x (x0 + M x * t)) := by
        intro t h hh
        have hth := h_T_dom x hx h hh
        have ht_ge : threshold h 0 ≤ x0 + M x * t := Nat.le_trans hth (by omega)
        have hn_ge : threshold h 0 ≤ n := Nat.le_trans hth hnT'
        have hst := lemma1_threshold_stable ρ x h 0 (h_dom_inc h hh) ht_ge hn_ge
        have hge := hvalid_n h hh
        have hnot_n : ¬ (evalForm (update ρ x n) h < 0) := by omega
        have hnot_t : ¬ (evalForm (update ρ x (x0 + M x * t)) h < 0) := fun hlt => hnot_n (hst.mp hlt)
        omega
      obtain ⟨pf, hpf_len, hpf_eval⟩ :=
        lemma2_poly_shift ρ x (M x) x0 hMpos f h_f_wf (h_M_f x hx)
      obtain ⟨pg, hpg_len, hpg_eval⟩ :=
        lemma2_poly_shift ρ x (M x) x0 hMpos g h_g_wf (h_M_g x hx)
      have hpf_d : pf.length ≤ d x + 1 := Nat.le_trans hpf_len (by have := h_d_f x hx; omega)
      have hpg_d : pg.length ≤ d x + 1 := Nat.le_trans hpg_len (by have := h_d_g x hx; omega)
      let pts : List Int := (List.range (d x + 1)).map (fun t : Nat => (t : Int))
      have hpts_nd : pts.Nodup := List.Pairwise.map (fun t : Nat => (t : Int))
        (fun _ _ hne heq => hne (Int.ofNat.inj heq)) (List.nodup_range (n := d x + 1))
      have hpts_len : d x + 1 ≤ pts.length := by simp [pts]
      have hagree : ∀ z ∈ pts, polyEval pf z = polyEval pg z := by
        intro z hz
        obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hz
        have ht_lt : t < d x + 1 := List.mem_range.mp ht
        have hlt_B : x0 + M x * t < B x := by
          dsimp only [B]
          have hm1 : M x * (t + 1) ≤ M x * (d x + 1) := Nat.mul_le_mul_left (M x) ht_lt
          rw [Nat.mul_succ] at hm1
          omega
        rw [← hpf_eval t, ← hpg_eval t]
        exact hbound (x0 + M x * t) hlt_B (hvalid_all t)
      have heq := poly_eq_of_agree pf pg (d x) pts hpts_nd hpf_d hpg_d hpts_len hagree (tn : Int)
      rw [← hn_eq, hpf_eval tn, hpg_eval tn, heq]
  · exact h_grid

/--
Periodicity of constant-divisor divisibility (via `Deciding.lemma2_form`):
when `periodForm f * D ∣ M` with `0 < D`, divisibility `(D : Int) ∣ evalForm ρ f` has the
exact same truth value at `x0 + M * t1` and `x0 + M * t2` for all `t1, t2 : Nat`.
-/
theorem lemma2_dvd_periodic (ρ : Env) (x M x0 D : Nat) (hM : 0 < M) (_hD : 0 < D)
    (f : PolyForm) (hwf : wfForm f) (hdvd : periodForm f * D ∣ M) (t1 t2 : Nat) :
    ((D : Int) ∣ evalForm (update ρ x (x0 + M * t1)) f) ↔
    ((D : Int) ∣ evalForm (update ρ x (x0 + M * t2)) f) := by
  let r := x0 % M
  let t0 := x0 / M
  have hpf : 0 < periodForm f := periodForm_pos f hwf
  have hpf_dvd : periodForm f ∣ M := Nat.dvd_trans (Nat.dvd_mul_right _ D) hdvd
  obtain ⟨q, _, hqeval⟩ := lemma2_form ρ x M r hM f hwf hpf_dvd
  obtain ⟨k, hk⟩ := hdvd
  have hquot : M / periodForm f = D * k := by
    rw [hk, Nat.mul_assoc, Nat.mul_div_cancel_left _ hpf]
  have hstep : ∀ t : Nat,
      ((D : Int) ∣ evalForm (update ρ x (x0 + M * t)) f) ↔
      ((D : Int) ∣ evalForm (update ρ x r) f) := by
    intro t
    have hidx : x0 + M * t = M * (t + t0) + r := by
      have hx0 : M * t0 + r = x0 := Nat.div_add_mod x0 M
      rw [Nat.mul_add]
      omega
    rw [hidx, hqeval (t + t0), hquot, Int.natCast_mul, Int.mul_assoc]
    exact int_dvd_add_mul_iff
  exact (hstep t1).trans (hstep t2).symm

/--
Finite-grid test for constant-divisor divisibility (positive or negative):
if `periodForm f * D ∣ M x` with `0 < D`, then whether `(D : Int) ∣ evalForm ρ f` holds at
ALL valid `ρ` (or fails at ALL valid `ρ`) is decided by the finite grid `∀ x ∈ vars, ρ x < T x + M x`.
-/
theorem const_dvd_on_valid_of_grid
    (domain : List PolyForm) (f : PolyForm) (D : Nat) (vars : List Nat) (T M : Nat → Nat)
    (hD : 0 < D) (h_dom_inc : ∀ h ∈ domain, increasing h) (h_f_wf : wfForm f)
    (h_M_pos : ∀ x ∈ vars, 0 < M x)
    (h_T_dom : ∀ x ∈ vars, ∀ h ∈ domain, threshold h 0 ≤ T x)
    (h_M_f : ∀ x ∈ vars, periodForm f * D ∣ M x)
    (b : Bool)
    (h_grid : ∀ ρ : Env, (∀ x ∈ vars, ρ x < T x + M x) → isValid domain ρ →
      (if b then (D : Int) ∣ evalForm ρ f else ¬ ((D : Int) ∣ evalForm ρ f))) :
    ∀ ρ : Env, isValid domain ρ →
      (if b then (D : Int) ∣ evalForm ρ f else ¬ ((D : Int) ∣ evalForm ρ f)) := by
  let B := fun x => T x + M x
  apply grid_sound vars B
    (fun ρ => isValid domain ρ → if b then (D : Int) ∣ evalForm ρ f else ¬ ((D : Int) ∣ evalForm ρ f))
  · intro x hx ρ hbound n hvalid_n
    by_cases hnT : n < T x
    · exact hbound n (by dsimp only [B]; omega) hvalid_n
    · have hnT' : T x ≤ n := Nat.le_of_not_lt hnT
      have hMpos := h_M_pos x hx
      let r := (n - T x) % M x
      let x0 := T x + r
      let tn := (n - T x) / M x
      have hr_lt : r < M x := Nat.mod_lt _ hMpos
      have hx0_lt : x0 < B x := by dsimp only [B, x0]; omega
      have hn_eq : x0 + M x * tn = n := by
        have hdiv := Nat.div_add_mod (n - T x) (M x)
        dsimp only [x0, r, tn]
        omega
      have hx0_ge : T x ≤ x0 := Nat.le_add_right _ _
      have hvalid_x0 : isValid domain (update ρ x x0) := by
        intro h hh
        have hth := h_T_dom x hx h hh
        have hst := lemma1_threshold_stable ρ x h 0 (h_dom_inc h hh)
          (Nat.le_trans hth hx0_ge) (Nat.le_trans hth hnT')
        have hge := hvalid_n h hh
        have hnot_n : ¬ (evalForm (update ρ x n) h < 0) := by omega
        have hnot_0 : ¬ (evalForm (update ρ x x0) h < 0) := fun hlt => hnot_n (hst.mp hlt)
        omega
      have hx0_res := hbound x0 hx0_lt hvalid_x0
      have hper := lemma2_dvd_periodic ρ x (M x) x0 D hMpos hD f h_f_wf (h_M_f x hx) 0 tn
      simp only [Nat.mul_zero, Nat.add_zero, hn_eq] at hper
      cases b
      · simp only [Bool.false_eq_true, ite_false] at hx0_res ⊢
        exact fun h => hx0_res (hper.mpr h)
      · simp only [ite_true] at hx0_res ⊢
        exact hper.mp hx0_res
  · exact h_grid

/-! ## Forward-Difference Divisibility Theorem and Block Pigeonhole -/

/-- Forward difference of a `Poly` drops length by at least 1. -/
theorem poly_diff_exists (p : Poly) :
    ∃ q : Poly, q.length ≤ p.length - 1 ∧
      ∀ x : Int, polyEval p (x + 1) - polyEval p x = polyEval q x := by
  induction p with
  | nil => exact ⟨[], by simp, fun _ => by simp [polyEval]⟩
  | cons a rest ih =>
    cases rest with
    | nil => exact ⟨[], by simp, fun _ => by simp [polyEval]⟩
    | cons b bs =>
      obtain ⟨q, hqlen, hqeval⟩ := ih
      let res := polyAdd (polyShift 1 (b :: bs)) (0 :: q)
      refine ⟨res, ?_, ?_⟩
      · have h1 := polyAdd_length_le (polyShift 1 (b :: bs)) (0 :: q)
        have h2 := polyShift_length_le 1 (b :: bs)
        dsimp only [res]
        simp only [List.length_cons] at hqlen h1 h2 ⊢
        omega
      · intro x
        have hq := hqeval x
        have hsh := polyEval_shift 1 (b :: bs) x
        have hmul : x * polyEval q x = x * polyEval (b :: bs) (x + 1) - x * polyEval (b :: bs) x := by
          rw [← hq, Int.mul_sub]
        simp only [res, polyEval_add, hsh]
        change a + (x + 1) * polyEval (b :: bs) (x + 1) - (a + x * polyEval (b :: bs) x) =
          polyEval (b :: bs) (x + 1) + (0 + x * polyEval q x)
        rw [Int.add_mul, Int.one_mul, hmul]
        omega

/--
Forward-difference divisibility theorem over `Int`:
if `p` has degree `≤ k` (`p.length ≤ k + 1`) and `d` divides `p(0), p(1), ..., p(k)`,
then `d` divides `p(z)` for EVERY `z : Int`.
-/
theorem poly_dvd_of_consec (d : Int) :
    ∀ (k : Nat) (p : Poly), p.length ≤ k + 1 →
      (∀ t : Nat, t < k + 1 → d ∣ polyEval p (t : Int)) →
      ∀ z : Int, d ∣ polyEval p z
  | 0, p, hlen, hconsec => by
    cases p with
    | nil => intro _; simp only [polyEval]; exact Int.dvd_zero d
    | cons a rest =>
      cases rest with
      | nil =>
        intro z
        have h0 := hconsec 0 (by omega)
        simpa [polyEval] using h0
      | cons _ _ =>
        simp at hlen
  | k + 1, p, hlen, hconsec => by
    obtain ⟨q, hqlen, hqeval⟩ := poly_diff_exists p
    have hq_k : q.length ≤ k + 1 := by omega
    have hq_consec : ∀ t : Nat, t < k + 1 → d ∣ polyEval q (t : Int) := by
      intro t ht
      rw [← hqeval (t : Int)]
      have h1 := hconsec (t + 1) (by omega)
      have h0 := hconsec t (by omega)
      have hcast : ((t + 1 : Nat) : Int) = (t : Int) + 1 := by omega
      rw [hcast] at h1
      exact Int.dvd_sub h1 h0
    have hq_all : ∀ z : Int, d ∣ polyEval q z := poly_dvd_of_consec d k q hq_k hq_consec
    have h_nat : ∀ n : Nat, d ∣ polyEval p (n : Int) := by
      intro n
      induction n with
      | zero => exact hconsec 0 (by omega)
      | succ m ihm =>
        have hcast : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega
        have heq : polyEval p ((m + 1 : Nat) : Int) = polyEval p (m : Int) + polyEval q (m : Int) := by
          have := hqeval (m : Int)
          rw [hcast]
          omega
        rw [heq]
        exact Int.dvd_add ihm (hq_all (m : Int))
    have h_neg : ∀ m : Nat, d ∣ polyEval p (Int.negSucc m) := by
      intro m
      induction m with
      | zero =>
        have hq0 := hqeval (-1)
        have heq : polyEval p (Int.negSucc 0) = polyEval p 0 - polyEval q (-1) := by
          change polyEval p (-1) = polyEval p 0 - polyEval q (-1)
          have h1 : (-1 : Int) + 1 = 0 := rfl
          rw [h1] at hq0
          omega
        rw [heq]
        exact Int.dvd_sub (h_nat 0) (hq_all (-1))
      | succ m ihm =>
        have hqm := hqeval (Int.negSucc (m + 1))
        have hstep : Int.negSucc (m + 1) + 1 = Int.negSucc m := by
          rw [Int.negSucc_eq, Int.negSucc_eq]; omega
        rw [hstep] at hqm
        have heq : polyEval p (Int.negSucc (m + 1)) =
            polyEval p (Int.negSucc m) - polyEval q (Int.negSucc (m + 1)) := by omega
        rw [heq]
        exact Int.dvd_sub ihm (hq_all (Int.negSucc (m + 1)))
    intro z
    cases z with
    | ofNat n => exact h_nat n
    | negSucc m => exact h_neg m

/--
Block pigeonhole for non-divisibility avoiding roots of `badPolys`:
if `p` has length `≤ k + 1` and fails to be divisible by `d` somewhere on `Int`, and `badPolys`
is a list of non-identically-zero polynomials with total degree `≤ E`, then there exists an
index `t < (k + 1) * (E + 1)` with `¬ (d ∣ polyEval p t)` and no `q ∈ badPolys` vanishing at `t`.
-/
theorem exists_good_non_dvd_index (k E : Nat) (d : Int) (p : Poly)
    (hp : p.length ≤ k + 1) (hndvd : ∃ z : Int, ¬ (d ∣ polyEval p z))
    (badPolys : List (Poly × Nat))
    (hdeg : ∀ q ∈ badPolys, q.1.length ≤ q.2 + 1)
    (hnonzero : ∀ q ∈ badPolys, ∃ z : Int, polyEval q.1 z ≠ 0)
    (hsum : (badPolys.map (·.2)).sum ≤ E) :
    ∃ t : Nat, t < (k + 1) * (E + 1) ∧
      ¬ (d ∣ polyEval p (t : Int)) ∧
      badPolys.all (fun q => polyEval q.1 (t : Int) != 0) = true := by
  have hblock : ∀ j : Nat, ∃ u : Nat, u < k + 1 ∧ ¬ (d ∣ polyEval p ((j * (k + 1) + u : Nat) : Int)) := by
    intro j
    apply Classical.byContradiction
    intro hno
    have hall_u : ∀ u : Nat, u < k + 1 → d ∣ polyEval (polyShift ((j * (k + 1) : Nat) : Int) p) (u : Int) := by
      intro u hu
      rw [polyEval_shift, ← Int.natCast_add, Nat.add_comm]
      exact Classical.byContradiction (fun hnd => hno ⟨u, hu, hnd⟩)
    have hsh_len : (polyShift ((j * (k + 1) : Nat) : Int) p).length ≤ k + 1 :=
      Nat.le_trans (polyShift_length_le _ p) hp
    have hall_z := poly_dvd_of_consec d k _ hsh_len hall_u
    obtain ⟨z, hz⟩ := hndvd
    have hzz := hall_z (z - ((j * (k + 1) : Nat) : Int))
    rw [polyEval_shift] at hzz
    have heq : z - ((j * (k + 1) : Nat) : Int) + ((j * (k + 1) : Nat) : Int) = z := by omega
    rw [heq] at hzz
    exact hz hzz
  let pick : Nat → Nat := fun j => j * (k + 1) + Classical.choose (hblock j)
  let cand : List Nat := (List.range (E + 1)).map pick
  have hpick_inj : ∀ j1 j2 : Nat, pick j1 = pick j2 → j1 = j2 := by
    intro j1 j2 heq
    have hu1 : Classical.choose (hblock j1) < k + 1 := (Classical.choose_spec (hblock j1)).1
    have hu2 : Classical.choose (hblock j2) < k + 1 := (Classical.choose_spec (hblock j2)).1
    have hdiv1 : pick j1 / (k + 1) = j1 := by
      let u1 := Classical.choose (hblock j1)
      change (j1 * (k + 1) + u1) / (k + 1) = j1
      rw [Nat.mul_comm j1 (k + 1), Nat.mul_add_div (Nat.succ_pos k), Nat.div_eq_of_lt hu1, Nat.add_zero]
    have hdiv2 : pick j2 / (k + 1) = j2 := by
      let u2 := Classical.choose (hblock j2)
      change (j2 * (k + 1) + u2) / (k + 1) = j2
      rw [Nat.mul_comm j2 (k + 1), Nat.mul_add_div (Nat.succ_pos k), Nat.div_eq_of_lt hu2, Nat.add_zero]
    rw [← hdiv1, ← hdiv2, heq]
  have hcand_nd : cand.Nodup :=
    List.Pairwise.map pick (fun _ _ hne heq => hne (hpick_inj _ _ heq)) (List.nodup_range (n := E + 1))
  have hbad_le : ∀ (qs : List (Poly × Nat)),
      (∀ q ∈ qs, q.1.length ≤ q.2 + 1) →
      (∀ q ∈ qs, ∃ z : Int, polyEval q.1 z ≠ 0) →
      (cand.filter (fun t : Nat => qs.any (fun q => polyEval q.1 (t : Int) == 0))).length ≤
        (qs.map (·.2)).sum := by
    intro qs
    induction qs with
    | nil => intro _ _; simp
    | cons q qs ih =>
      intro hdq hnq
      have hq_deg := hdq q (List.mem_cons_self _ _)
      have hq_nz := hnq q (List.mem_cons_self _ _)
      have hqs_ih := ih
        (fun q' h => hdq q' (List.mem_cons_of_mem _ h))
        (fun q' h => hnq q' (List.mem_cons_of_mem _ h))
      let badQ := cand.filter (fun t : Nat => polyEval q.1 (t : Int) == 0)
      let badQs := cand.filter (fun t : Nat => qs.any (fun q' => polyEval q'.1 (t : Int) == 0))
      have hbadQ_le : badQ.length ≤ q.2 := by
        let pts : List Int := badQ.map (fun t : Nat => (t : Int))
        have hnd_pts : pts.Nodup := List.Pairwise.map (fun t : Nat => (t : Int))
          (fun _ _ hne heq => hne (Int.ofNat.inj heq)) (hcand_nd.filter _)
        have hroots : ∀ r ∈ pts, polyEval q.1 r = 0 := by
          intro r hr
          obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hr
          exact beq_iff_eq.mp (List.mem_filter.mp ht).2
        have hlen := poly_roots_length_le q.1 q.2 pts hnd_pts hq_deg hroots hq_nz
        have hpts_len : pts.length = badQ.length := List.length_map _ _
        omega
      have hunion :
          (cand.filter (fun t : Nat => (q :: qs).any (fun q' => polyEval q'.1 (t : Int) == 0))).length ≤
            badQ.length + badQs.length := by
        have hsub : ∀ (xs : List Nat) (p1 p2 : Nat → Bool),
            (xs.filter (fun t => p1 t || p2 t)).length ≤
              (xs.filter p1).length + (xs.filter p2).length := by
          intro xs p1 p2
          induction xs with
          | nil => simp
          | cons a as iha =>
            cases h1 : p1 a <;> cases h2 : p2 a <;> simp [List.filter, h1, h2] <;> omega
        exact hsub cand
          (fun t : Nat => polyEval q.1 (t : Int) == 0)
          (fun t : Nat => qs.any (fun q' => polyEval q'.1 (t : Int) == 0))
      have hsum_cons : ((q :: qs).map (·.2)).sum = q.2 + (qs.map (·.2)).sum := rfl
      have hqs_le : badQs.length ≤ (qs.map (·.2)).sum := hqs_ih
      omega
  let good : List Nat := cand.filter (fun t : Nat => badPolys.all (fun q => polyEval q.1 (t : Int) != 0))
  have hall_eq : ∀ (qs : List (Poly × Nat)) (t : Nat),
      qs.all (fun q => polyEval q.1 (t : Int) != 0) =
      !(qs.any (fun q => polyEval q.1 (t : Int) == 0)) := by
    intro qs t
    induction qs with
    | nil => rfl
    | cons q qs ih =>
      simp only [List.all_cons, List.any_cons, Bool.not_or, ih]
      cases h : (polyEval q.1 (t : Int) == 0) <;> simp [bne, h]
  have heq_good : good = cand.filter (fun t : Nat => !(badPolys.any (fun q => polyEval q.1 (t : Int) == 0))) := by
    apply List.filter_congr
    intro t _
    exact hall_eq badPolys t
  have hcompl := filter_compl_length cand (fun t : Nat => badPolys.any (fun q => polyEval q.1 (t : Int) == 0))
  have hcand_len : cand.length = E + 1 := by simp [cand]
  have hbad := hbad_le badPolys hdeg hnonzero
  have hgood_pos : 0 < good.length := by
    rw [heq_good]
    omega
  cases hg : good with
  | nil => rw [hg] at hgood_pos; simp at hgood_pos
  | cons t_star _ =>
    have ht_mem : t_star ∈ good := hg ▸ List.mem_cons_self _ _
    have ⟨ht_cand, ht_all⟩ := List.mem_filter.mp ht_mem
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht_cand
    have hj_lt : j < E + 1 := List.mem_range.mp hj
    have hspec := Classical.choose_spec (hblock j)
    refine ⟨pick j, ?_, hspec.2, ht_all⟩
    dsimp only [pick]
    have hmul : (j + 1) * (k + 1) ≤ (E + 1) * (k + 1) := Nat.mul_le_mul_right (k + 1) hj_lt
    rw [Nat.succ_mul] at hmul
    rw [Nat.mul_comm (k + 1) (E + 1)]
    omega

/-! ## Core Extended One-Line Lemma (`lemma3_div_settled_one_line`) & Ordered Grid Induction -/

/--
Ordered grid induction: when lifting variable `x` in `vars = pre ++ x :: rest`, all remaining
variables `y ∈ rest` are still guaranteed to lie inside their grid bounds `< B y`.
-/
theorem grid_sound_ordered (vars : List Nat) (B : Nat → Nat) (P : Env → Prop)
    (h_line : ∀ pre x rest, vars = pre ++ x :: rest → ∀ ρ : Env,
      (∀ y ∈ rest, ρ y < B y) →
      (∀ v < B x, P (update ρ x v)) → ∀ v : Nat, P (update ρ x v))
    (h_grid : ∀ ρ : Env, (∀ x ∈ vars, ρ x < B x) → P ρ) :
    ∀ ρ : Env, P ρ := by
  have aux : ∀ (pre suf : List Nat), vars = pre ++ suf →
      (∀ ρ : Env, (∀ y ∈ suf, ρ y < B y) → P ρ) → ∀ ρ : Env, P ρ := by
    intro pre suf
    induction suf generalizing pre with
    | nil =>
      intro _ hbase ρ
      exact hbase ρ (fun _ h => (List.not_mem_nil _ h).elim)
    | cons x rest ih =>
      intro hvars hbase
      have h_partial : ∀ ρ : Env, (∀ y ∈ rest, ρ y < B y) → P ρ := by
        intro ρ hrest
        have hself : update ρ x (ρ x) = ρ := by
          funext y; by_cases hy : y = x <;> simp [update, hy]
        rw [← hself]
        apply h_line pre x rest hvars ρ hrest
        intro v hv
        apply hbase (update ρ x v)
        intro y hy
        cases List.mem_cons.mp hy with
        | inl hyx => subst hyx; simpa using hv
        | inr hyr =>
          by_cases hyx : y = x
          · subst hyx; simpa using hv
          · simpa [hyx] using hrest y hyr
      have hvars' : vars = (pre ++ [x]) ++ rest := by
        rw [hvars, List.append_assoc, List.singleton_append]
      exact ih (pre ++ [x]) hvars' h_partial
  exact aux [] vars rfl h_grid

/--
Extended one-line lemma for `ObeysDivAssumption` when divisibility is settled on valid points
along residue classes past `T` (and for `Known` answers, every `.quotient dc` evaluates to a
known polynomial `qOf dc`).
-/
theorem lemma3_div_settled_one_line
    (oracle : Env → Outcome) (dcmp : DivCompares) (sizes domain : List PolyForm) (answer : Answer)
    (x : Nat) (lp : LineParams dcmp.base sizes domain answer x)
    (h_assume : ObeysDivAssumption oracle dcmp sizes domain)
    (ρ : Env)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_div_stable : ∀ (x0 t1 t2 : Nat), lp.T ≤ x0 →
      isValid domain (update ρ x (x0 + lp.M * t1)) →
      isValid domain (update ρ x (x0 + lp.M * t2)) →
      ∀ dc ∈ dcmp.divisible,
        (0 < evalForm (update ρ x (x0 + lp.M * t1)) (sizes.getD dc.denom .zero) ↔
         0 < evalForm (update ρ x (x0 + lp.M * t2)) (sizes.getD dc.denom .zero)) ∧
        (isDivisible sizes dc (update ρ x (x0 + lp.M * t1)) ↔
         isDivisible sizes dc (update ρ x (x0 + lp.M * t2))))
    (qOf : DivCheck → PolyForm)
    (h_quot_known : isKnown answer = true → ∀ dc ∈ dcmp.divisible,
      wfForm (qOf dc) ∧ periodForm (qOf dc) ∣ lp.M ∧ degreeForm x (qOf dc) ≤ lp.d ∧
      ∀ σ : Env, isValid domain σ →
        (evalForm σ (sizes.getD dc.numer .zero)).ediv (evalForm σ (sizes.getD dc.denom .zero)) =
          evalForm σ (qOf dc))
    (h_on_Z : ∀ n : Nat, inZeroSet sizes lp.unsettled (update ρ x n) →
      agreesDiv oracle domain answer (update ρ x n))
    (h_on_bound : ∀ n : Nat, n < lp.T + lp.M * (lp.d + 1 + lp.E) →
      agreesDiv oracle domain answer (update ρ x n)) :
    ∀ n : Nat, agreesDiv oracle domain answer (update ρ x n) := by
  intro n
  by_cases hnT : n < lp.T
  · exact h_on_bound n (by omega)
  by_cases hnZ : inZeroSet sizes lp.unsettled (update ρ x n)
  · exact h_on_Z n hnZ
  have hnT' : lp.T ≤ n := Nat.le_of_not_lt hnT
  let r := (n - lp.T) % lp.M
  let x0 := lp.T + r
  let tn := (n - lp.T) / lp.M
  have hM_pos := lp.hM_pos
  have hr_lt : r < lp.M := Nat.mod_lt _ hM_pos
  have hx0_ge_T : lp.T ≤ x0 := Nat.le_add_right _ _
  have hn_eq : x0 + lp.M * tn = n := by
    have hdiv := Nat.div_add_mod (n - lp.T) lp.M
    dsimp only [x0, r, tn]
    omega
  intro hvalid_n
  have hvalid_all : ∀ t : Nat, isValid domain (update ρ x (x0 + lp.M * t)) := by
    intro t f hf
    have hi := lp.h_domain_inc f hf
    have hth := lp.h_T_domain f hf
    have hst := lemma1_threshold_stable ρ x f 0 hi
      (Nat.le_trans hth (Nat.le_trans hx0_ge_T (Nat.le_add_right x0 (lp.M * t)))) (Nat.le_trans hth hnT')
    have hge := hvalid_n f hf
    have hnot_n : ¬ (evalForm (update ρ x n) f < 0) := by omega
    have hnot_t : ¬ (evalForm (update ρ x (x0 + lp.M * t)) f < 0) := fun hlt => hnot_n (hst.mp hlt)
    omega
  have h_size_wf : ∀ i : Nat, wfForm (sizes.getD i .zero) := by
    intro i
    by_cases hi : i < sizes.length
    · exact wfForm_of_increasing (lp.h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi]))
    · rw [h_wf_out i (Nat.le_of_not_lt hi)]; trivial
  have h_size_dvd : ∀ i : Nat, periodForm (sizes.getD i .zero) ∣ lp.M := by
    intro i
    by_cases hi : i < sizes.length
    · exact Nat.dvd_trans (Nat.dvd_mul_right _ _) (lp.h_M_sizes i hi)
    · rw [h_wf_out i (Nat.le_of_not_lt hi)]; simp [periodForm]
  have h_unsettled_all_nz : ∀ ab ∈ lp.unsettled,
      ∃ p : Poly, p.length ≤ degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) + 1 ∧
        (∀ t : Nat, evalForm (update ρ x (x0 + lp.M * t))
            (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) = polyEval p t) ∧
        (∃ z : Int, polyEval p z ≠ 0) := by
    intro ab hab
    obtain ⟨p, hplen, hpeval⟩ := lemma2_poly_shift ρ x lp.M x0 hM_pos _
      (wfForm_subForm (h_size_wf ab.1) (h_size_wf ab.2))
      (periodForm_subForm_dvd (h_size_dvd ab.1) (h_size_dvd ab.2))
    refine ⟨p, hplen, hpeval, ⟨(tn : Int), ?_⟩⟩
    intro hz
    have he := hpeval tn
    rw [hz, hn_eq, evalForm_subForm] at he
    exact hnZ ⟨ab, hab, by omega⟩
  let badPolys : List (Poly × Nat) := lp.unsettled.map (fun ab =>
    if h : ab ∈ lp.unsettled then
      (Classical.choose (h_unsettled_all_nz ab h),
       degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)))
    else ([], 0))
  have h_bp_deg : ∀ q ∈ badPolys, q.1.length ≤ q.2 + 1 := by
    intro q hq
    obtain ⟨ab, hab, rfl⟩ := List.mem_map.mp hq
    simp only [dif_pos hab]
    exact (Classical.choose_spec (h_unsettled_all_nz ab hab)).1
  have h_bp_nz : ∀ q ∈ badPolys, ∃ z : Int, polyEval q.1 z ≠ 0 := by
    intro q hq
    obtain ⟨ab, hab, rfl⟩ := List.mem_map.mp hq
    simp only [dif_pos hab]
    exact (Classical.choose_spec (h_unsettled_all_nz ab hab)).2.2
  have h_bp_sum : (badPolys.map (·.2)).sum ≤ lp.E := by
    have heq : badPolys.map (·.2) = lp.unsettled.map (fun ab =>
        degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero))) := by
      simp only [badPolys, List.map_map]
      apply List.map_congr_left
      intro ab hab
      simp [dif_pos hab]
    rw [heq]
    exact lp.h_E_sum
  obtain ⟨hgood_nd, hgood_len⟩ := good_indices_length lp.d lp.E badPolys h_bp_deg h_bp_nz h_bp_sum
  let good : List Nat := (List.range (lp.d + 1 + lp.E)).filter
    (fun t => badPolys.all (fun q => polyEval q.1 (t : Int) != 0))
  have h_same_piece : ∀ t ∈ good,
      sameDivPiece dcmp sizes (update ρ x (x0 + lp.M * tn)) (update ρ x (x0 + lp.M * t)) := by
    intro t ht
    refine ⟨⟨?_, ?_⟩, h_div_stable x0 tn t hx0_ge_T (hvalid_all tn) (hvalid_all t)⟩
    · intro bc hbc
      have hth := lp.h_T_below bc hbc
      have hinc : increasing (sizes.getD bc.1 .zero) := by
        by_cases hi : bc.1 < sizes.length
        · exact lp.h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi])
        · rw [h_wf_out bc.1 (by omega)]; trivial
      exact lemma1_threshold_stable ρ x (sizes.getD bc.1 .zero) bc.2 hinc
        (by omega) (by omega)
    · intro ab hab
      by_cases hu : ab ∈ lp.unsettled
      · have hspec := Classical.choose_spec (h_unsettled_all_nz ab hu)
        have h_tn_ne : evalForm (update ρ x (x0 + lp.M * tn)) (sizes.getD ab.1 .zero) ≠
            evalForm (update ρ x (x0 + lp.M * tn)) (sizes.getD ab.2 .zero) := fun heq =>
          hnZ ⟨ab, hu, by rwa [hn_eq] at heq⟩
        have h_t_ne : evalForm (update ρ x (x0 + lp.M * t)) (sizes.getD ab.1 .zero) ≠
            evalForm (update ρ x (x0 + lp.M * t)) (sizes.getD ab.2 .zero) := by
          have hall := (List.mem_filter.mp ht).2
          have hmem : (Classical.choose (h_unsettled_all_nz ab hu),
              degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero))) ∈ badPolys :=
            List.mem_map.mpr ⟨ab, hu, by simp [dif_pos hu]⟩
          have hne0 := (List.all_eq_true.mp hall) _ hmem
          simp only [bne_iff_ne, ne_eq] at hne0
          intro heq
          apply hne0
          have := hspec.2.1 t
          rw [evalForm_subForm, heq, Int.sub_self] at this
          exact this.symm
        exact ⟨fun h => (h_tn_ne h).elim, fun h => (h_t_ne h).elim⟩
      · cases lp.h_settled ab hab hu with
        | inl hall => exact ⟨fun _ => hall _, fun _ => hall _⟩
        | inr hne => exact ⟨fun h => (hne _ h).elim, fun h => (hne _ h).elim⟩
  have h_good_agrees : ∀ t ∈ good, agreesDiv oracle domain answer (update ρ x (x0 + lp.M * t)) := by
    intro t ht
    have htr : t < lp.d + 1 + lp.E := List.mem_range.mp (List.mem_filter.mp ht).1
    have h1 : x0 + lp.M * t < lp.T + lp.M * (lp.d + 1 + lp.E) := by
      have hm1 : lp.M * (t + 1) ≤ lp.M * (lp.d + 1 + lp.E) := Nat.mul_le_mul_left lp.M htr
      rw [Nat.mul_succ] at hm1
      omega
    exact h_on_bound (x0 + lp.M * t) h1
  have hgood_nonempty : ∃ t_star, t_star ∈ good := by
    have hlen' : lp.d + 1 ≤ good.length := hgood_len
    cases hg : good with
    | nil => rw [hg] at hlen'; simp at hlen'
    | cons t _ => exact ⟨t, List.mem_cons_self _ _⟩
  obtain ⟨t_star, ht_star⟩ := hgood_nonempty
  rw [← hn_eq]
  cases h_assume (update ρ x (x0 + lp.M * tn)) with
  | inl hraised =>
    obtain ⟨exc, hexc⟩ := hraised
    have h_tn_eq : oracle (update ρ x (x0 + lp.M * tn)) = .raised exc :=
      hexc _ (sameDivPiece_refl dcmp sizes _) (hvalid_all tn)
    have h_ts_eq : oracle (update ρ x (x0 + lp.M * t_star)) = .raised exc :=
      hexc _ (h_same_piece t_star ht_star) (hvalid_all t_star)
    have h_ts_ag := h_good_agrees t_star ht_star (hvalid_all t_star)
    cases answer with
    | refused e =>
      simp only [agreesDiv, agrees] at h_ts_ag ⊢
      rw [h_ts_eq] at h_ts_ag
      rw [h_tn_eq]
      exact h_ts_ag
    | known claim =>
      obtain ⟨dims, hsh, _⟩ := h_ts_ag
      rw [h_ts_eq] at hsh
      contradiction
  | inr hshaped =>
    obtain ⟨fs, hfs_bounds, hfs⟩ := hshaped
    have h_tn_eq : oracle (update ρ x (x0 + lp.M * tn)) =
        .shape (fs.map (evalReshapeAxisFormula dcmp sizes (update ρ x (x0 + lp.M * tn)))) :=
      hfs _ (sameDivPiece_refl dcmp sizes _) (hvalid_all tn)
    cases answer with
    | refused e =>
      have h_ts_ag := h_good_agrees t_star ht_star (hvalid_all t_star)
      have h_ts_eq := hfs _ (h_same_piece t_star ht_star) (hvalid_all t_star)
      rw [h_ts_eq] at h_ts_ag
      contradiction
    | known claim =>
      have h_ts_ag := h_good_agrees t_star ht_star (hvalid_all t_star)
      have h_ts_eq := hfs _ (h_same_piece t_star ht_star) (hvalid_all t_star)
      obtain ⟨dims_s, hsh_s, hlen_s, _⟩ := h_ts_ag
      rw [h_ts_eq] at hsh_s
      have hdims_s_eq := Outcome.shape.inj hsh_s
      subst hdims_s_eq
      refine ⟨fs.map (evalReshapeAxisFormula dcmp sizes (update ρ x (x0 + lp.M * tn))), h_tn_eq, ?_, ?_⟩
      · simpa using hlen_s
      · intro k hk
        cases hck : claim[k] with
        | none => trivial
        | some f =>
          have hk_fs : k < fs.length := by
            have : fs.length = claim.length := by rw [← hlen_s, List.length_map]
            omega
          let rf := fs[k]
          have h_lhs_poly : ∃ p1 : Poly, p1.length ≤ lp.d + 1 ∧
              ∀ t : Nat, evalReshapeAxisFormula dcmp sizes (update ρ x (x0 + lp.M * t)) rf = polyEval p1 t := by
            cases hrf : rf with
            | affine af =>
              cases hsrc : af.src with
              | none =>
                refine ⟨[af.bias], by simp, ?_⟩
                intro t; simp [evalReshapeAxisFormula, evalAxisFormula, hsrc, polyEval]
              | some i =>
                have hi : i < sizes.length := by
                  have hb := hfs_bounds rf (List.getElem_mem hk_fs)
                  rw [hrf] at hb
                  exact hb i hsrc
                have hwf_i := h_size_wf i
                have hdvd_i : dcmp.base.divisorOf i * periodForm (sizes.getD i .zero) ∣ lp.M := by
                  rw [Nat.mul_comm]; exact lp.h_M_sizes i hi
                have hdeg_i : degreeForm x (sizes.getD i .zero) ≤ lp.d := lp.h_d_sizes rfl i hi
                obtain ⟨p1, hp1len, hp1eval⟩ := lemma2_axis_formula ρ x lp.M x0 hM_pos
                  (sizes.getD i .zero) hwf_i af.coeff af.bias (dcmp.base.divisorOf i)
                  (dcmp.base.divisorOf_pos i) hdvd_i
                refine ⟨p1, Nat.le_trans hp1len (by omega), ?_⟩
                intro t; simpa [evalReshapeAxisFormula, evalAxisFormula, hsrc] using hp1eval t
            | quotient dc =>
              have hdc_mem : dc ∈ dcmp.divisible := by
                have hb := hfs_bounds rf (List.getElem_mem hk_fs)
                rw [hrf] at hb
                exact hb.1
              obtain ⟨hq_wf, hq_per, hq_deg, hq_eval⟩ := h_quot_known rfl dc hdc_mem
              obtain ⟨p1, hp1len, hp1eval⟩ :=
                lemma2_poly_shift ρ x lp.M x0 hM_pos (qOf dc) hq_wf hq_per
              refine ⟨p1, Nat.le_trans hp1len (by omega), ?_⟩
              intro t
              simp only [evalReshapeAxisFormula]
              rw [hq_eval (update ρ x (x0 + lp.M * t)) (hvalid_all t), hp1eval t]
          have hf_mem : f ∈ claimForms (.known claim) := by
            unfold claimForms
            exact List.mem_filterMap.mpr ⟨some f, hck ▸ List.getElem_mem hk, rfl⟩
          obtain ⟨p2, hp2len, hp2eval⟩ := lemma2_poly_shift ρ x lp.M x0 hM_pos f
            (lp.h_claim_wf f hf_mem) (lp.h_M_claim f hf_mem)
          have hp2len' : p2.length ≤ lp.d + 1 := Nat.le_trans hp2len (by
            have := lp.h_d_claim f hf_mem; omega)
          obtain ⟨p1, hp1len, hp1eval⟩ := h_lhs_poly
          let pts : List Int := good.map (fun t : Nat => (t : Int))
          have hpts_nd : pts.Nodup := List.Pairwise.map (fun t : Nat => (t : Int))
            (fun _ _ hne heq => hne (Int.ofNat.inj heq)) hgood_nd
          have hpts_len : lp.d + 1 ≤ pts.length := by simpa [pts] using hgood_len
          have hagree_pts : ∀ z ∈ pts, polyEval p1 z = polyEval p2 z := by
            intro z hz
            obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hz
            have h_t_ag := h_good_agrees t ht (hvalid_all t)
            have h_t_eq := hfs _ (h_same_piece t ht) (hvalid_all t)
            obtain ⟨dims_t, hsh_t, _, hmatch_t⟩ := h_t_ag
            rw [h_t_eq] at hsh_t
            have := hmatch_t k hk
            rw [hck] at this
            have hdt := Outcome.shape.inj hsh_t
            subst hdt
            have hgetD : (fs.map (evalReshapeAxisFormula dcmp sizes (update ρ x (x0 + lp.M * t)))).getD k 0 =
                evalReshapeAxisFormula dcmp sizes (update ρ x (x0 + lp.M * t)) rf := by
              simp [List.getD, hk_fs, rf]
            rw [hgetD] at this
            rw [← hp1eval t, ← hp2eval t, this]
          have hall_eq := poly_eq_of_agree p1 p2 lp.d pts hpts_nd hp1len hp2len' hpts_len hagree_pts (tn : Int)
          have hgetD_n : (fs.map (evalReshapeAxisFormula dcmp sizes (update ρ x (x0 + lp.M * tn)))).getD k 0 =
              evalReshapeAxisFormula dcmp sizes (update ρ x (x0 + lp.M * tn)) rf := by
            simp [List.getD, hk_fs, rf]
          dsimp only
          rw [hgetD_n, hp1eval tn, hp2eval tn, hall_eq]

/-! ## Soundness for `Known` Answers on `reshape(..., -1)` -/

/--
Finite-grid soundness for `Known` answers on `reshape(..., -1)` under `ObeysDivAssumption`:
given a quotient `PolyForm` witness `qOf dc` for each `dc ∈ dcmp.divisible`, checking on the
finite grid `∀ x ∈ vars, ρ x < B x`:
1. `agreesDiv oracle domain (.known claim) ρ`, and
2. at every valid grid point `ρ`, `0 < evalForm ρ denom` and `evalForm ρ (mulForm (qOf dc) denom) = evalForm ρ numer`,
proves that `0 < denom`, `denom ∣ numer`, `numer / denom = qOf dc` hold at EVERY valid `ρ : Env`
(via `pos_on_valid_of_grid` and `polyForm_eq_on_valid_of_grid`), and therefore
`agreesDiv oracle domain (.known claim) ρ` holds at EVERY `ρ : Env`.
-/
theorem reshape_neg1_known_sound
    (oracle : Env → Outcome) (dcmp : DivCompares) (sizes domain : List PolyForm)
    (claim : List (Option PolyForm)) (vars : List Nat)
    (lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.known claim) x)
    (qOf : DivCheck → PolyForm)
    (h_assume : ObeysDivAssumption oracle dcmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_dc_bounds : ∀ dc ∈ dcmp.divisible, dc.numer < sizes.length ∧ dc.denom < sizes.length)
    (h_q_wf : ∀ dc ∈ dcmp.divisible, wfForm (qOf dc))
    (h_q_per : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible, periodForm (qOf dc) ∣ (lp x).M)
    (h_q_deg : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      degreeForm x (qOf dc) + degreeForm x (sizes.getD dc.denom .zero) ≤ (lp x).d)
    (h_T_denom : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      threshold (sizes.getD dc.denom .zero) 1 ≤ (lp x).T)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agreesDiv oracle domain (.known claim) ρ)
    (h_grid_div : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      isValid domain ρ →
      ∀ dc ∈ dcmp.divisible,
        0 < evalForm ρ (sizes.getD dc.denom .zero) ∧
        evalForm ρ (mulForm (qOf dc) (sizes.getD dc.denom .zero)) =
          evalForm ρ (sizes.getD dc.numer .zero))
    (h_grid_agrees : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agreesDiv oracle domain (.known claim) ρ) :
    ∀ ρ : Env, agreesDiv oracle domain (.known claim) ρ := by
  let B := fun x => (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)
  -- Step 1: Prove `0 < denom` for all valid `ρ` and all `dc ∈ dcmp.divisible`.
  have h_pos_all : ∀ dc ∈ dcmp.divisible, ∀ ρ : Env, isValid domain ρ →
      0 < evalForm ρ (sizes.getD dc.denom .zero) := by
    intro dc hdc
    have hden_lt : dc.denom < sizes.length := (h_dc_bounds dc hdc).2
    have hden_inc : increasing (sizes.getD dc.denom .zero) :=
      (lp 0).h_sizes_inc _ (by simp [List.getD, hden_lt, List.getElem_mem hden_lt])
    apply pos_on_valid_of_grid domain (sizes.getD dc.denom .zero) vars B
      (lp 0).h_domain_inc hden_inc
    · intro x hx
      have hT := h_T_denom x hx dc hdc
      have hM := (lp x).hM_pos
      have hprod : 1 ≤ (lp x).M * ((lp x).d + 1 + (lp x).E) := Nat.mul_pos hM (by omega)
      dsimp only [B]; omega
    · intro x hx h hh
      have hT := (lp x).h_T_domain h hh
      have hM := (lp x).hM_pos
      have hprod : 1 ≤ (lp x).M * ((lp x).d + 1 + (lp x).E) := Nat.mul_pos hM (by omega)
      dsimp only [B]; omega
    · intro ρ hρ hv
      exact (h_grid_div ρ hρ hv dc hdc).1
  -- Step 2: Prove `mulForm (qOf dc) denom = numer` for all valid `ρ` and all `dc ∈ dcmp.divisible`.
  have h_id_all : ∀ dc ∈ dcmp.divisible, ∀ ρ : Env, isValid domain ρ →
      evalForm ρ (mulForm (qOf dc) (sizes.getD dc.denom .zero)) =
        evalForm ρ (sizes.getD dc.numer .zero) := by
    intro dc hdc
    have ⟨hnum_lt, hden_lt⟩ := h_dc_bounds dc hdc
    have hnum_wf : wfForm (sizes.getD dc.numer .zero) :=
      wfForm_of_increasing ((lp 0).h_sizes_inc _ (by simp [List.getD, hnum_lt, List.getElem_mem hnum_lt]))
    have hden_wf : wfForm (sizes.getD dc.denom .zero) :=
      wfForm_of_increasing ((lp 0).h_sizes_inc _ (by simp [List.getD, hden_lt, List.getElem_mem hden_lt]))
    apply polyForm_eq_on_valid_of_grid domain
      (mulForm (qOf dc) (sizes.getD dc.denom .zero)) (sizes.getD dc.numer .zero)
      vars (fun x => (lp x).T) (fun x => (lp x).M) (fun x => (lp x).d)
      (lp 0).h_domain_inc (wfForm_mulForm (h_q_wf dc hdc) hden_wf) hnum_wf
      (fun x _ => (lp x).hM_pos)
      (fun x _ h hh => (lp x).h_T_domain h hh)
    · intro x hx
      have hden_per : periodForm (sizes.getD dc.denom .zero) ∣ (lp x).M :=
        Nat.dvd_trans (Nat.dvd_mul_right _ _) ((lp x).h_M_sizes dc.denom hden_lt)
      exact periodForm_mulForm_dvd (h_q_per x hx dc hdc) hden_per
    · intro x _
      exact Nat.dvd_trans (Nat.dvd_mul_right _ _) ((lp x).h_M_sizes dc.numer hnum_lt)
    · intro x hx
      exact Nat.le_trans (degreeForm_mulForm_le x (qOf dc) (sizes.getD dc.denom .zero))
        (h_q_deg x hx dc hdc)
    · intro x _
      exact (lp x).h_d_sizes rfl dc.numer hnum_lt
    · intro ρ hρ hv
      have hρB : ∀ x ∈ vars, ρ x < B x := by
        intro x hx
        have hlt := hρ x hx
        have hmono : (lp x).M * ((lp x).d + 1) ≤ (lp x).M * ((lp x).d + 1 + (lp x).E) :=
          Nat.mul_le_mul_left (lp x).M (by omega)
        dsimp only [B]; omega
      exact (h_grid_div ρ hρB hv dc hdc).2
  -- Step 3: Deduce `isDivisible` and exact quotient `numer / denom = qOf dc` on all valid `ρ`.
  have h_div_all : ∀ dc ∈ dcmp.divisible, ∀ ρ : Env, isValid domain ρ →
      isDivisible sizes dc ρ ∧
      (evalForm ρ (sizes.getD dc.numer .zero)).ediv (evalForm ρ (sizes.getD dc.denom .zero)) =
        evalForm ρ (qOf dc) := by
    intro dc hdc ρ hv
    have hpos := h_pos_all dc hdc ρ hv
    have hid := h_id_all dc hdc ρ hv
    rw [evalForm_mulForm] at hid
    refine ⟨⟨hpos, ⟨evalForm ρ (qOf dc), by rw [Int.mul_comm, hid]⟩⟩, ?_⟩
    rw [← hid, int_mul_ediv_of_pos hpos]
  -- Step 4: Lift `agreesDiv` from the finite grid to all `ρ : Env`.
  apply grid_sound vars B (agreesDiv oracle domain (.known claim))
  · intro x hx ρ hbound
    exact lemma3_div_settled_one_line oracle dcmp sizes domain (.known claim) x (lp x)
      h_assume ρ h_wf_out
      (fun x0 t1 t2 _ hv1 hv2 dc hdc =>
        ⟨⟨fun _ => h_pos_all dc hdc _ hv2, fun _ => h_pos_all dc hdc _ hv1⟩,
         ⟨fun _ => (h_div_all dc hdc _ hv2).1, fun _ => (h_div_all dc hdc _ hv1).1⟩⟩)
      qOf
      (fun _ dc hdc =>
        ⟨h_q_wf dc hdc, h_q_per x hx dc hdc,
         Nat.le_trans (Nat.le_add_right _ _) (h_q_deg x hx dc hdc),
         fun σ hv => (h_div_all dc hdc σ hv).2⟩)
      (fun n hnZ => h_on_Z x hx (update ρ x n) hnZ)
      hbound
  · exact h_grid_agrees

/--
Specialized corollary for the model `reshapeNeg1Outcome`:
checking ONLY `agreesDiv` on the finite grid (where the `-1` hole axis at position
`knownBefore.length` is claimed to be `some qForm`) automatically implies `0 < denom` and
`qForm * denom = numer` at every valid grid point, proving `agreesDiv` at EVERY `ρ : Env`!
-/
theorem reshape_neg1_oracle_known_sound
    (sizes domain : List PolyForm) (dc : DivCheck)
    (knownBefore knownAfter : List Nat) (valErr : Nat)
    (beforeClaim afterClaim : List (Option PolyForm)) (qForm : PolyForm)
    (vars : List Nat)
    (h_num : dc.numer < sizes.length) (h_den : dc.denom < sizes.length)
    (h_bef : ∀ i ∈ knownBefore, i < sizes.length)
    (h_aft : ∀ i ∈ knownAfter, i < sizes.length)
    (h_bef_len : beforeClaim.length = knownBefore.length)
    (lp : ∀ x : Nat, LineParams ⟨[], [], []⟩ sizes domain
      (.known (beforeClaim ++ [some qForm] ++ afterClaim)) x)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_q_deg : ∀ x ∈ vars,
      degreeForm x qForm + degreeForm x (sizes.getD dc.denom .zero) ≤ (lp x).d)
    (h_T_denom : ∀ x ∈ vars, threshold (sizes.getD dc.denom .zero) 1 ≤ (lp x).T)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ →
      agreesDiv (reshapeNeg1Outcome sizes dc knownBefore knownAfter valErr)
        domain (.known (beforeClaim ++ [some qForm] ++ afterClaim)) ρ)
    (h_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agreesDiv (reshapeNeg1Outcome sizes dc knownBefore knownAfter valErr)
        domain (.known (beforeClaim ++ [some qForm] ++ afterClaim)) ρ) :
    ∀ ρ : Env,
      agreesDiv (reshapeNeg1Outcome sizes dc knownBefore knownAfter valErr)
        domain (.known (beforeClaim ++ [some qForm] ++ afterClaim)) ρ := by
  let claim := beforeClaim ++ [some qForm] ++ afterClaim
  let dcmp : DivCompares := ⟨⟨[], [], []⟩, [dc]⟩
  have hq_mem : qForm ∈ claimForms (.known claim) := by
    unfold claimForms
    refine List.mem_filterMap.mpr ⟨some qForm, ?_, rfl⟩
    simp [claim]
  have hq_wf : wfForm qForm := (lp 0).h_claim_wf qForm hq_mem
  have h_assume := reshapeNeg1Outcome_obeysDivAssumption sizes domain dc knownBefore knownAfter
    valErr h_num h_den h_bef h_aft
  apply reshape_neg1_known_sound (reshapeNeg1Outcome sizes dc knownBefore knownAfter valErr)
    dcmp sizes domain claim vars lp (fun _ => qForm) h_assume h_wf_out
  · intro dc' hdc'
    have heq : dc' = dc := List.mem_singleton.mp hdc'
    subst heq; exact ⟨h_num, h_den⟩
  · intro _ _; exact hq_wf
  · intro x _ _ _; exact (lp x).h_M_claim qForm hq_mem
  · intro x hx dc' hdc'
    have heq : dc' = dc := List.mem_singleton.mp hdc'
    subst heq; exact h_q_deg x hx
  · intro x hx dc' hdc'
    have heq : dc' = dc := List.mem_singleton.mp hdc'
    subst heq; exact h_T_denom x hx
  · exact h_on_Z
  · intro ρ hρ hv dc' hdc'
    have hdc_eq : dc' = dc := List.mem_singleton.mp hdc'
    rw [hdc_eq]
    obtain ⟨dims, hsh, _, hmatch⟩ := h_grid ρ hρ hv
    unfold reshapeNeg1Outcome at hsh
    by_cases hcond : 0 < evalForm ρ (sizes.getD dc.denom .zero) ∧
        evalForm ρ (sizes.getD dc.denom .zero) ∣ evalForm ρ (sizes.getD dc.numer .zero)
    · rw [dif_pos hcond] at hsh
      have hdims := Outcome.shape.inj hsh
      have hk : knownBefore.length < claim.length := by simp [claim, h_bef_len]
      have hm := hmatch knownBefore.length hk
      have hclaim_k : claim[knownBefore.length] = some qForm := by
        simp only [claim, List.append_assoc]
        rw [List.getElem_append_right (by rw [h_bef_len]; exact Nat.le_refl _)]
        simp [h_bef_len]
      rw [hclaim_k] at hm
      have hdims_k : dims.getD knownBefore.length 0 =
          (evalForm ρ (sizes.getD dc.numer .zero)).ediv (evalForm ρ (sizes.getD dc.denom .zero)) := by
        rw [← hdims]
        have hget_mid : ∀ (b a : List Int) (q : Int), (b ++ [q] ++ a).getD b.length 0 = q := by
          intro b a q
          induction b with
          | nil => rfl
          | cons _ bs ih => simpa [List.getD] using ih
        have hblen : (knownBefore.map (fun i => evalForm ρ (sizes.getD i .zero))).length = knownBefore.length :=
          List.length_map _ _
        rw [← hblen]
        exact hget_mid _ _ _
      rw [hdims_k] at hm
      refine ⟨hcond.1, ?_⟩
      rw [evalForm_mulForm, ← hm, int_ediv_mul_of_dvd hcond.1 hcond.2]
    · rw [dif_neg hcond] at hsh
      contradiction
  · exact h_grid

/-! ## Soundness for `Refused` Answers on `reshape(..., -1)` -/

/-! ### 1. Constant-Divisor Periodic Refusal (`refused_const_div_sound`) -/

/--
Constant-divisor periodic refusal soundness:
when every `dc ∈ dcmp.divisible` evaluates its denominator to a constant `constDenom dc : Nat`
(either `0`, or positive `D` satisfying `periodForm numer * D ∣ (lp x).M`), divisibility is
`(lp x).M`-periodic along every variable `x ∈ vars` (by `lemma2_dvd_periodic`), so checking
`agreesDiv` on the finite grid `∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)`
proves `Refused exc` for ALL `ρ : Env`.
-/
theorem refused_const_div_sound
    (oracle : Env → Outcome) (dcmp : DivCompares) (sizes domain : List PolyForm)
    (exc : Nat) (vars : List Nat)
    (lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused exc) x)
    (constDenom : DivCheck → Nat)
    (h_assume : ObeysDivAssumption oracle dcmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_const_denom : ∀ dc ∈ dcmp.divisible, ∀ ρ : Env,
      evalForm ρ (sizes.getD dc.denom .zero) = (constDenom dc : Int))
    (h_num_bounds : ∀ dc ∈ dcmp.divisible, dc.numer < sizes.length)
    (h_M_div : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      0 < constDenom dc → periodForm (sizes.getD dc.numer .zero) * constDenom dc ∣ (lp x).M)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agreesDiv oracle domain (.refused exc) ρ)
    (h_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agreesDiv oracle domain (.refused exc) ρ) :
    ∀ ρ : Env, agreesDiv oracle domain (.refused exc) ρ := by
  let B := fun x => (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)
  apply grid_sound vars B (agreesDiv oracle domain (.refused exc))
  · intro x hx ρ hbound
    exact lemma3_div_settled_one_line oracle dcmp sizes domain (.refused exc) x (lp x)
      h_assume ρ h_wf_out
      (fun x0 t1 t2 _ _ _ dc hdc => by
        have hd1 := h_const_denom dc hdc (update ρ x (x0 + (lp x).M * t1))
        have hd2 := h_const_denom dc hdc (update ρ x (x0 + (lp x).M * t2))
        refine ⟨by rw [hd1, hd2], ?_⟩
        unfold isDivisible
        rw [hd1, hd2]
        by_cases hD : constDenom dc = 0
        · simp [hD]
        · have hDpos : 0 < constDenom dc := Nat.pos_of_ne_zero hD
          have hnum_lt := h_num_bounds dc hdc
          have hnum_wf : wfForm (sizes.getD dc.numer .zero) :=
            wfForm_of_increasing ((lp x).h_sizes_inc _
              (by simp [List.getD, hnum_lt, List.getElem_mem hnum_lt]))
          have hper := lemma2_dvd_periodic ρ x (lp x).M x0 (constDenom dc) (lp x).hM_pos hDpos
            (sizes.getD dc.numer .zero) hnum_wf (h_M_div x hx dc hdc hDpos) t1 t2
          exact ⟨fun h => ⟨h.1, hper.mp h.2⟩, fun h => ⟨h.1, hper.mpr h.2⟩⟩)
      (fun _ => .zero)
      (fun hk => by simp [isKnown] at hk)
      (fun n hnZ => h_on_Z x hx (update ρ x n) hnZ)
      hbound
  · exact h_grid

/-! ### 2. Modular-Obstruction Symbolic-Divisor Refusal (`refused_mod_obstruction_sound`) -/

/--
Modular-obstruction refusal soundness for symbolic denominators (e.g. `reshape((2*n + 1,), (-1, 2*k))`):
if for every `dc ∈ dcmp.divisible` there exists a positive modulus `modOf dc` such that
`periodForm denom * modOf dc ∣ (lp x).M` and `periodForm numer * modOf dc ∣ (lp x).M`, and on the
finite grid every valid point satisfies `modOf dc ∣ denom` and `¬ (modOf dc ∣ numer)`, then
`¬ isDivisible sizes dc ρ` holds at EVERY valid `ρ : Env`, settling `dc` to false and proving
`Refused exc` for ALL `ρ : Env`.
-/
theorem refused_mod_obstruction_sound
    (oracle : Env → Outcome) (dcmp : DivCompares) (sizes domain : List PolyForm)
    (exc : Nat) (vars : List Nat)
    (lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused exc) x)
    (modOf : DivCheck → Nat)
    (h_assume : ObeysDivAssumption oracle dcmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_dc_bounds : ∀ dc ∈ dcmp.divisible, dc.numer < sizes.length ∧ dc.denom < sizes.length)
    (h_mod_pos : ∀ dc ∈ dcmp.divisible, 0 < modOf dc)
    (h_T_denom : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      threshold (sizes.getD dc.denom .zero) 1 ≤ (lp x).T)
    (h_M_num : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      periodForm (sizes.getD dc.numer .zero) * modOf dc ∣ (lp x).M)
    (h_M_den : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      periodForm (sizes.getD dc.denom .zero) * modOf dc ∣ (lp x).M)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agreesDiv oracle domain (.refused exc) ρ)
    (h_grid_obstr : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      isValid domain ρ →
      ∀ dc ∈ dcmp.divisible,
        ((modOf dc : Int) ∣ evalForm ρ (sizes.getD dc.denom .zero)) ∧
        ¬ ((modOf dc : Int) ∣ evalForm ρ (sizes.getD dc.numer .zero)))
    (h_grid_agrees : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agreesDiv oracle domain (.refused exc) ρ) :
    ∀ ρ : Env, agreesDiv oracle domain (.refused exc) ρ := by
  let B := fun x => (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)
  have h_TM_le_B : ∀ x ∈ vars, (lp x).T + (lp x).M ≤ B x := by
    intro x _
    have h1 : (lp x).M * 1 ≤ (lp x).M * ((lp x).d + 1 + (lp x).E) :=
      Nat.mul_le_mul_left (lp x).M (by omega)
    rw [Nat.mul_one] at h1
    dsimp only [B]; omega
  -- Prove `¬ isDivisible sizes dc ρ` for all valid `ρ` via `const_dvd_on_valid_of_grid`.
  have h_never_div : ∀ dc ∈ dcmp.divisible, ∀ ρ : Env, isValid domain ρ →
      ¬ isDivisible sizes dc ρ := by
    intro dc hdc ρ hv hdiv
    have ⟨hnum_lt, hden_lt⟩ := h_dc_bounds dc hdc
    have hnum_wf : wfForm (sizes.getD dc.numer .zero) :=
      wfForm_of_increasing ((lp 0).h_sizes_inc _ (by simp [List.getD, hnum_lt, List.getElem_mem hnum_lt]))
    have hden_wf : wfForm (sizes.getD dc.denom .zero) :=
      wfForm_of_increasing ((lp 0).h_sizes_inc _ (by simp [List.getD, hden_lt, List.getElem_mem hden_lt]))
    have hden_dvd : (modOf dc : Int) ∣ evalForm ρ (sizes.getD dc.denom .zero) := by
      have h := const_dvd_on_valid_of_grid domain (sizes.getD dc.denom .zero) (modOf dc) vars
        (fun x => (lp x).T) (fun x => (lp x).M) (h_mod_pos dc hdc) (lp 0).h_domain_inc hden_wf
        (fun x _ => (lp x).hM_pos) (fun x _ h hh => (lp x).h_T_domain h hh)
        (fun x hx => h_M_den x hx dc hdc) true
        (fun σ hσ hvs => (h_grid_obstr σ (fun x hx => Nat.lt_of_lt_of_le (hσ x hx) (h_TM_le_B x hx)) hvs dc hdc).1)
        ρ hv
      simpa using h
    have hnum_ndvd : ¬ ((modOf dc : Int) ∣ evalForm ρ (sizes.getD dc.numer .zero)) := by
      have h := const_dvd_on_valid_of_grid domain (sizes.getD dc.numer .zero) (modOf dc) vars
        (fun x => (lp x).T) (fun x => (lp x).M) (h_mod_pos dc hdc) (lp 0).h_domain_inc hnum_wf
        (fun x _ => (lp x).hM_pos) (fun x _ h hh => (lp x).h_T_domain h hh)
        (fun x hx => h_M_num x hx dc hdc) false
        (fun σ hσ hvs => (h_grid_obstr σ (fun x hx => Nat.lt_of_lt_of_le (hσ x hx) (h_TM_le_B x hx)) hvs dc hdc).2)
        ρ hv
      simpa using h
    exact hnum_ndvd (Int.dvd_trans hden_dvd hdiv.2)
  apply grid_sound vars B (agreesDiv oracle domain (.refused exc))
  · intro x hx ρ hbound
    exact lemma3_div_settled_one_line oracle dcmp sizes domain (.refused exc) x (lp x)
      h_assume ρ h_wf_out
      (fun x0 t1 t2 hx0 hv1 hv2 dc hdc => by
        have hden_lt := (h_dc_bounds dc hdc).2
        have hden_inc : increasing (sizes.getD dc.denom .zero) :=
          (lp x).h_sizes_inc _ (by simp [List.getD, hden_lt, List.getElem_mem hden_lt])
        have hT := h_T_denom x hx dc hdc
        have hst := lemma1_threshold_stable ρ x (sizes.getD dc.denom .zero) 1 hden_inc
          (Nat.le_trans hT (Nat.le_trans hx0 (Nat.le_add_right x0 ((lp x).M * t1))))
          (Nat.le_trans hT (Nat.le_trans hx0 (Nat.le_add_right x0 ((lp x).M * t2))))
        refine ⟨by omega, ?_⟩
        exact ⟨fun h => (h_never_div dc hdc _ hv1 h).elim,
               fun h => (h_never_div dc hdc _ hv2 h).elim⟩)
      (fun _ => .zero)
      (fun hk => by simp [isKnown] at hk)
      (fun n hnZ => h_on_Z x hx (update ρ x n) hnZ)
      hbound
  · exact h_grid_agrees

/-! ### 2b. Size-Bound Refusal (`refused_size_bound_sound`) -/

/-- If `denom ≤ 0` or `0 < numer < denom`, then `dc` is not divisible. -/
theorem size_bound_not_divisible (sizes : List PolyForm) (dc : DivCheck) (ρ : Env)
    (h : evalForm ρ (sizes.getD dc.denom .zero) ≤ 0 ∨
      (0 < evalForm ρ (sizes.getD dc.numer .zero) ∧
       evalForm ρ (sizes.getD dc.numer .zero) < evalForm ρ (sizes.getD dc.denom .zero))) :
    ¬ isDivisible sizes dc ρ := by
  intro ⟨hpos, hdvd⟩
  rcases h with hle0 | ⟨hnum_pos, hlt⟩
  · omega
  · have hle := Int.le_of_dvd hnum_pos hdvd
    omega

/--
Finite-grid size-bound obstruction theorem:
given increasing forms `numer`, `denom`, and `diffForm` (with `evalForm ρ diffForm = denom - numer`),
if `denom ≤ 0 ∨ (0 < numer ∧ 0 < diffForm)` holds at every valid assignment on the finite grid
`∀ x ∈ vars, ρ x < B x` (where `T x + 1 ≤ B x` and `T x` exceeds all domain thresholds at `0` and
all three form thresholds at `1`), then `denom ≤ 0 ∨ (0 < numer ∧ numer < denom)` holds at EVERY
valid assignment `ρ : Env`.
-/
theorem size_bound_obstructed_of_grid
    (domain : List PolyForm) (numer denom diffForm : PolyForm)
    (vars : List Nat) (T B : Nat → Nat)
    (h_domain_inc : ∀ f ∈ domain, increasing f)
    (h_num_inc : increasing numer)
    (h_den_inc : increasing denom)
    (h_diff_inc : increasing diffForm)
    (h_diff_eq : ∀ ρ : Env, evalForm ρ diffForm = evalForm ρ denom - evalForm ρ numer)
    (h_T_domain : ∀ x ∈ vars, ∀ f ∈ domain, threshold f 0 ≤ T x)
    (h_T_num : ∀ x ∈ vars, threshold numer 1 ≤ T x)
    (h_T_den : ∀ x ∈ vars, threshold denom 1 ≤ T x)
    (h_T_diff : ∀ x ∈ vars, threshold diffForm 1 ≤ T x)
    (h_TB : ∀ x ∈ vars, T x + 1 ≤ B x)
    (h_grid : ∀ ρ : Env, (∀ x ∈ vars, ρ x < B x) → isValid domain ρ →
      evalForm ρ denom ≤ 0 ∨ (0 < evalForm ρ numer ∧ 0 < evalForm ρ diffForm)) :
    ∀ ρ : Env, isValid domain ρ →
      evalForm ρ denom ≤ 0 ∨ (0 < evalForm ρ numer ∧ evalForm ρ numer < evalForm ρ denom) := by
  have h_all : ∀ ρ : Env, isValid domain ρ →
      evalForm ρ denom ≤ 0 ∨ (0 < evalForm ρ numer ∧ 0 < evalForm ρ diffForm) := by
    apply grid_sound vars B (fun ρ => isValid domain ρ →
      evalForm ρ denom ≤ 0 ∨ (0 < evalForm ρ numer ∧ 0 < evalForm ρ diffForm))
    · intro x hx ρ hline n hvn
      by_cases hlt : n < B x
      · exact hline n hlt hvn
      · have hn_ge_T : T x ≤ n := by have := h_TB x hx; omega
        have hT_lt_B : T x < B x := by have := h_TB x hx; omega
        have hvT : isValid domain (update ρ x (T x)) := by
          intro f hf
          have hst := lemma1_threshold_stable ρ x f 0 (h_domain_inc f hf)
            (h_T_domain x hx f hf) (Nat.le_trans (h_T_domain x hx f hf) hn_ge_T)
          have hge := hvn f hf
          have hnot : ¬ (evalForm (update ρ x n) f < 0) := by omega
          have hnotT : ¬ (evalForm (update ρ x (T x)) f < 0) := fun h => hnot (hst.mp h)
          omega
        have hbase := hline (T x) hT_lt_B hvT
        have hst_den := lemma1_threshold_stable ρ x denom 1 h_den_inc
          (h_T_den x hx) (Nat.le_trans (h_T_den x hx) hn_ge_T)
        have hst_num := lemma1_threshold_stable ρ x numer 1 h_num_inc
          (h_T_num x hx) (Nat.le_trans (h_T_num x hx) hn_ge_T)
        have hst_diff := lemma1_threshold_stable ρ x diffForm 1 h_diff_inc
          (h_T_diff x hx) (Nat.le_trans (h_T_diff x hx) hn_ge_T)
        rcases hbase with hden_le | ⟨hnum_pos, hdiff_pos⟩
        · left
          have hlt1 : evalForm (update ρ x (T x)) denom < 1 := by omega
          have hlt1n := hst_den.mp hlt1
          omega
        · right
          have hnot_num : ¬ (evalForm (update ρ x (T x)) numer < 1) := by omega
          have hnot_diff : ¬ (evalForm (update ρ x (T x)) diffForm < 1) := by omega
          have hnum_n : ¬ (evalForm (update ρ x n) numer < 1) := fun h => hnot_num (hst_num.mpr h)
          have hdiff_n : ¬ (evalForm (update ρ x n) diffForm < 1) := fun h => hnot_diff (hst_diff.mpr h)
          omega
    · exact h_grid
  intro ρ hv
  rcases h_all ρ hv with hle | ⟨hnum_pos, hdiff_pos⟩
  · exact Or.inl hle
  · right
    have hd := h_diff_eq ρ
    exact ⟨hnum_pos, by omega⟩

/--
Size-bound refusal soundness for `reshape(..., -1)` (covering cases such as `(n,) -> (-1, 2*n)`,
`(n+1,) -> (-1, n+2)`, `(3,) -> (-1, k+4)`, and `(n, k) -> (-1, 2*n*k)`):
if for every `dc ∈ dcmp.divisible` there exists an increasing difference form `diffOf dc` with
`evalForm ρ (diffOf dc) = denom - numer`, `(lp x).T` exceeds the threshold at `1` of `numer`,
`denom`, and `diffOf dc`, and on the finite grid every valid point satisfies
`denom ≤ 0 ∨ (0 < numer ∧ 0 < diffOf dc)` and `agreesDiv`, then `¬ isDivisible sizes dc ρ` holds
at EVERY valid `ρ : Env`, settling `dc` to false and proving `Refused exc` for ALL `ρ : Env`.
-/
theorem refused_size_bound_sound
    (oracle : Env → Outcome) (dcmp : DivCompares) (sizes domain : List PolyForm)
    (exc : Nat) (vars : List Nat)
    (lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused exc) x)
    (diffOf : DivCheck → PolyForm)
    (h_assume : ObeysDivAssumption oracle dcmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_dc_bounds : ∀ dc ∈ dcmp.divisible, dc.numer < sizes.length ∧ dc.denom < sizes.length)
    (h_diff_inc : ∀ dc ∈ dcmp.divisible, increasing (diffOf dc))
    (h_diff_eq : ∀ dc ∈ dcmp.divisible, ∀ ρ : Env,
      evalForm ρ (diffOf dc) =
        evalForm ρ (sizes.getD dc.denom .zero) - evalForm ρ (sizes.getD dc.numer .zero))
    (h_T_num : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      threshold (sizes.getD dc.numer .zero) 1 ≤ (lp x).T)
    (h_T_den : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      threshold (sizes.getD dc.denom .zero) 1 ≤ (lp x).T)
    (h_T_diff : ∀ x ∈ vars, ∀ dc ∈ dcmp.divisible,
      threshold (diffOf dc) 1 ≤ (lp x).T)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agreesDiv oracle domain (.refused exc) ρ)
    (h_grid_obstr : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      isValid domain ρ →
      ∀ dc ∈ dcmp.divisible,
        evalForm ρ (sizes.getD dc.denom .zero) ≤ 0 ∨
        (0 < evalForm ρ (sizes.getD dc.numer .zero) ∧ 0 < evalForm ρ (diffOf dc)))
    (h_grid_agrees : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agreesDiv oracle domain (.refused exc) ρ) :
    ∀ ρ : Env, agreesDiv oracle domain (.refused exc) ρ := by
  let B := fun x => (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)
  have h_T1_le_B : ∀ x ∈ vars, (lp x).T + 1 ≤ B x := by
    intro x _
    have hM := (lp x).hM_pos
    have h1 : 1 ≤ (lp x).M * ((lp x).d + 1 + (lp x).E) := by
      have hm1 : 1 * 1 ≤ (lp x).M * ((lp x).d + 1 + (lp x).E) :=
        Nat.mul_le_mul hM (by omega)
      omega
    dsimp only [B]; omega
  have h_never_div : ∀ dc ∈ dcmp.divisible, ∀ ρ : Env, isValid domain ρ →
      ¬ isDivisible sizes dc ρ := by
    intro dc hdc ρ hv
    have ⟨hnum_lt, hden_lt⟩ := h_dc_bounds dc hdc
    have hnum_inc : increasing (sizes.getD dc.numer .zero) :=
      (lp 0).h_sizes_inc _ (by simp [List.getD, hnum_lt, List.getElem_mem hnum_lt])
    have hden_inc : increasing (sizes.getD dc.denom .zero) :=
      (lp 0).h_sizes_inc _ (by simp [List.getD, hden_lt, List.getElem_mem hden_lt])
    have hobstr := size_bound_obstructed_of_grid domain
      (sizes.getD dc.numer .zero) (sizes.getD dc.denom .zero) (diffOf dc)
      vars (fun x => (lp x).T) B
      (lp 0).h_domain_inc hnum_inc hden_inc (h_diff_inc dc hdc) (h_diff_eq dc hdc)
      (fun x _ f hf => (lp x).h_T_domain f hf)
      (fun x hx => h_T_num x hx dc hdc)
      (fun x hx => h_T_den x hx dc hdc)
      (fun x hx => h_T_diff x hx dc hdc)
      h_T1_le_B
      (fun σ hσ hvs => h_grid_obstr σ hσ hvs dc hdc)
      ρ hv
    exact size_bound_not_divisible sizes dc ρ hobstr
  apply grid_sound vars B (agreesDiv oracle domain (.refused exc))
  · intro x hx ρ hbound
    exact lemma3_div_settled_one_line oracle dcmp sizes domain (.refused exc) x (lp x)
      h_assume ρ h_wf_out
      (fun x0 t1 t2 hx0 hv1 hv2 dc hdc => by
        have hden_lt := (h_dc_bounds dc hdc).2
        have hden_inc : increasing (sizes.getD dc.denom .zero) :=
          (lp x).h_sizes_inc _ (by simp [List.getD, hden_lt, List.getElem_mem hden_lt])
        have hT := h_T_den x hx dc hdc
        have hst := lemma1_threshold_stable ρ x (sizes.getD dc.denom .zero) 1 hden_inc
          (Nat.le_trans hT (Nat.le_trans hx0 (Nat.le_add_right x0 ((lp x).M * t1))))
          (Nat.le_trans hT (Nat.le_trans hx0 (Nat.le_add_right x0 ((lp x).M * t2))))
        refine ⟨by omega, ?_⟩
        exact ⟨fun h => (h_never_div dc hdc _ hv1 h).elim,
               fun h => (h_never_div dc hdc _ hv2 h).elim⟩)
      (fun _ => .zero)
      (fun hk => by simp [isKnown] at hk)
      (fun n hnZ => h_on_Z x hx (update ρ x n) hnZ)
      hbound
  · exact h_grid_agrees

/-! ### 3. Symbolic-Divisor Refusal via Riesz Pullback (`refused_symbolic_div_sound`) -/

/-! #### Monomial-substitution preservation for `DivCompares` and `ObeysDivAssumption` -/

theorem isDivisible_substMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x))
    (sizes : List PolyForm) (dc : DivCheck) (τ : Env) :
    isDivisible (sizes.map (substMonoForm σ)) dc τ ↔ isDivisible sizes dc (pullEnv σ τ) := by
  simp only [isDivisible, getD_map_substMonoForm, evalForm_substMonoForm σ hσ]

theorem sameDivPiece_substMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x))
    (dcmp : DivCompares) (sizes : List PolyForm) (τ1 τ2 : Env) :
    sameDivPiece dcmp (sizes.map (substMonoForm σ)) τ1 τ2 ↔
      sameDivPiece dcmp sizes (pullEnv σ τ1) (pullEnv σ τ2) := by
  simp only [sameDivPiece, samePiece_substMono σ hσ, getD_map_substMonoForm,
    evalForm_substMonoForm σ hσ, isDivisible_substMono σ hσ]

/-- Valid monomial substitutions preserve `ObeysDivAssumption`. -/
theorem obeysDivAssumption_substMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x))
    (oracle : Env → Outcome) (dcmp : DivCompares) (sizes domain : List PolyForm)
    (h_assume : ObeysDivAssumption oracle dcmp sizes domain) :
    ObeysDivAssumption (pullOracle σ oracle) dcmp
      (sizes.map (substMonoForm σ)) (domain.map (substMonoForm σ)) := by
  intro τ0
  cases h_assume (pullEnv σ τ0) with
  | inl hraised =>
    obtain ⟨exc, hexc⟩ := hraised
    left
    refine ⟨exc, fun τ hsp hv => ?_⟩
    exact hexc (pullEnv σ τ) ((sameDivPiece_substMono σ hσ dcmp sizes τ0 τ).mp hsp)
      ((isValid_substMono σ hσ domain τ).mp hv)
  | inr hshaped =>
    obtain ⟨fs, hbounds, hfs⟩ := hshaped
    right
    refine ⟨fs, ?_, ?_⟩
    · intro rf hrf
      have hb := hbounds rf hrf
      cases rf with
      | affine af =>
        intro i hi
        rw [List.length_map]
        exact hb i hi
      | quotient dc =>
        refine ⟨hb.1, by rw [List.length_map]; exact hb.2.1,
          by rw [List.length_map]; exact hb.2.2.1, ?_⟩
        intro τ hsp hv
        rw [isDivisible_substMono σ hσ]
        exact hb.2.2.2 (pullEnv σ τ) ((sameDivPiece_substMono σ hσ dcmp sizes τ0 τ).mp hsp)
          ((isValid_substMono σ hσ domain τ).mp hv)
    · intro τ hsp hv
      have horig := hfs (pullEnv σ τ) ((sameDivPiece_substMono σ hσ dcmp sizes τ0 τ).mp hsp)
        ((isValid_substMono σ hσ domain τ).mp hv)
      have hmap : fs.map (evalReshapeAxisFormula dcmp (sizes.map (substMonoForm σ)) τ) =
          fs.map (evalReshapeAxisFormula dcmp sizes (pullEnv σ τ)) := by
        apply List.map_congr_left
        intro rf _
        cases rf with
        | affine af =>
          simp only [evalReshapeAxisFormula, evalAxisFormula]
          cases af.src with
          | none => rfl
          | some i => simp only [getD_map_substMonoForm, evalForm_substMonoForm σ hσ]
        | quotient dc =>
          simp only [evalReshapeAxisFormula, getD_map_substMonoForm, evalForm_substMonoForm σ hσ]
      simpa [pullOracle, hmap] using horig

/-! #### Helper lemmas for `prodVarsForm` and Riesz pullback of the divisible locus -/

theorem allNonnegForm_prodVarsForm (vs : List Nat) : allNonnegForm (prodVarsForm vs) := by
  cases vs with
  | nil => exact ⟨by omega, trivial⟩
  | cons x xs => exact ⟨by omega, trivial, validMono_prodVarsMono xs, trivial⟩

theorem increasing_prodVarsForm (vs : List Nat) : increasing (prodVarsForm vs) :=
  increasing_of_allNonneg _ (allNonnegForm_prodVarsForm vs)

theorem mentionsMono_prodVarsMono_false {v : Nat} {vs : List Nat} (hv : v ∉ vs) :
    mentionsMono v (prodVarsMono vs) = false := by
  induction vs with
  | nil => rfl
  | cons x xs ih =>
    have hne : x ≠ v := fun h => hv (h ▸ List.mem_cons_self _ _)
    have hxs : v ∉ xs := fun h => hv (List.mem_cons_of_mem _ h)
    simp [prodVarsMono, mentionsMono, mentionsAtom, beq_eq_false_iff_ne.mpr hne, ih hxs]

theorem mentionsForm_prodVarsForm_false {v : Nat} {vs : List Nat} (hv : v ∉ vs) :
    mentionsForm v (prodVarsForm vs) = false := by
  simp [prodVarsForm, mentionsForm, mentionsMono_prodVarsMono_false hv]

theorem listProd_map_le_of_le (xs : List Nat) (ρ B : Nat → Nat)
    (h : ∀ x ∈ xs, ρ x ≤ B x) :
    listProd (xs.map ρ) ≤ listProd (xs.map B) := by
  induction xs with
  | nil => simp [listProd]
  | cons x rest ih =>
    simp only [List.map_cons, listProd_cons]
    exact Nat.mul_le_mul (h x (List.mem_cons_self _ _))
      (ih (fun z hz => h z (List.mem_cons_of_mem _ hz)))

theorem le_listProd_update_of_mem_nodup {ys : List Nat} (hnd : ys.Nodup) {v : Nat} (hv : v ∈ ys)
    (ρ : Env) {n : Nat} (hpos : 0 < listProd (ys.map (update ρ v n))) (u : Nat) :
    u ≤ listProd (ys.map (update ρ v u)) := by
  induction ys with
  | nil => cases hv
  | cons y rest ih =>
    have ⟨hy_not, hrest_nd⟩ := List.nodup_cons.mp hnd
    simp only [List.map_cons, listProd_cons] at hpos ⊢
    rcases List.mem_cons.mp hv with rfl | hmem
    · simp only [update_self] at hpos ⊢
      have hmap_eq : rest.map (update ρ v u) = rest.map (update ρ v n) := by
        apply List.map_congr_left
        intro z hz
        have hne : z ≠ v := fun h => hy_not (h ▸ hz)
        simp [update, hne]
      rw [hmap_eq]
      have hrpos : 0 < listProd (rest.map (update ρ v n)) := Nat.pos_of_mul_pos_left hpos
      have hmul := Nat.mul_le_mul_left u hrpos
      simpa using hmul
    · have hne : y ≠ v := fun h => hy_not (h ▸ hmem)
      simp only [update_ne _ _ hne] at hpos ⊢
      have hypos : 0 < ρ y := Nat.pos_of_mul_pos_right hpos
      have hrpos : 0 < listProd (rest.map (update ρ v n)) := Nat.pos_of_mul_pos_left hpos
      have hle := ih hrest_nd hmem hrpos
      calc
        u = 1 * u := (Nat.one_mul u).symm
        _ ≤ ρ y * listProd (rest.map (update ρ v u)) := Nat.mul_le_mul hypos hle

/--
Under `σ = rieszSubst xs (mVar :: ys) rBase` (where `(xs ++ (mVar :: ys)).Nodup`),
`substMonoForm σ (prodVarsForm ys)` divides `substMonoForm σ (prodVarsForm xs)` IDENTICALLY
at every environment `τ : Env`, with exact quotient equal to column 0's monomial
`prodVarsForm (colVars rBase xs.length (ys.length + 1) 0)` whenever `0 < denom`!
-/
theorem rieszSubst_neg1_settles_dvd
    (xs ys : List Nat) (mVar rBase : Nat)
    (hnd : (xs ++ (mVar :: ys)).Nodup) (τ : Env) :
    let σ := rieszSubst xs (mVar :: ys) rBase
    let col0 := prodVarsForm (colVars rBase xs.length (ys.length + 1) 0)
    evalForm τ (substMonoForm σ (prodVarsForm xs)) =
      evalForm τ col0 * evalForm τ (substMonoForm σ (prodVarsForm ys)) ∧
    (evalForm τ (substMonoForm σ (prodVarsForm ys)) ∣
      evalForm τ (substMonoForm σ (prodVarsForm xs))) := by
  intro σ col0
  have hσ := rieszSubst_validMono xs (mVar :: ys) rBase
  have hset := rieszSubst_settles_prod xs (mVar :: ys) hnd rBase τ
  have hmVar_at : σ mVar = prodVarsMono (colVars rBase xs.length (ys.length + 1) 0) :=
    rieszSubst_at_ys (xs := xs) (ys := mVar :: ys) hnd rBase (j := 0) (Nat.zero_lt_succ _)
  have hcol0_eq : evalForm τ col0 = ((pullEnv σ τ mVar : Nat) : Int) := by
    rw [int_ofNat_pullEnv σ hσ τ mVar, hmVar_at]
    simp [col0, prodVarsForm, evalForm]
  have hmul : evalForm τ (substMonoForm σ (prodVarsForm (mVar :: ys))) =
      evalForm τ col0 * evalForm τ (substMonoForm σ (prodVarsForm ys)) := by
    rw [evalForm_substMonoForm σ hσ τ, evalForm_substMonoForm σ hσ τ]
    rw [evalForm_prodVarsForm _ (mVar :: ys), evalForm_prodVarsForm _ ys]
    simp only [List.map_cons, listProd_cons, Int.natCast_mul]
    rw [← hcol0_eq]
  rw [hset, hmul]
  exact ⟨rfl, ⟨evalForm τ col0, Int.mul_comm _ _⟩⟩

/--
Whenever `0 < evalForm τ (substMonoForm σ denom)` under `σ = rieszSubst xs (mVar :: ys) rBase`,
the inferred `-1` quotient equals the pure column-0 monomial `col0`.
-/
theorem rieszSubst_neg1_quotient_eq_col0
    (xs ys : List Nat) (mVar rBase : Nat)
    (hnd : (xs ++ (mVar :: ys)).Nodup) (τ : Env)
    (hpos : 0 < evalForm τ (substMonoForm (rieszSubst xs (mVar :: ys) rBase) (prodVarsForm ys))) :
    (evalForm τ (substMonoForm (rieszSubst xs (mVar :: ys) rBase) (prodVarsForm xs))).ediv
      (evalForm τ (substMonoForm (rieszSubst xs (mVar :: ys) rBase) (prodVarsForm ys))) =
    evalForm τ (prodVarsForm (colVars rBase xs.length (ys.length + 1) 0)) := by
  have h := (rieszSubst_neg1_settles_dvd xs ys mVar rBase hnd τ).1
  rw [h, int_mul_ediv_of_pos hpos]

/--
Divisible-locus pullback via Riesz refinement:
if the Riesz-parameterized question under `σ = rieszSubst xs (base :: ys) (base + 1)` agrees
with `Refused exc` at every `τ : Env`, then the original question agrees with `Refused exc`
at EVERY `ρ : Env` satisfying `isDivisible sizes dc ρ`.
-/
theorem riesz_divisible_locus_sound
    (oracle : Env → Outcome) (sizes domain : List PolyForm) (exc : Nat)
    (dc : DivCheck) (xs ys : List Nat) (base : Nat)
    (h_num : sizes.getD dc.numer .zero = prodVarsForm xs)
    (h_den : sizes.getD dc.denom .zero = prodVarsForm ys)
    (h_xs_lt : ∀ x ∈ xs, x < base)
    (h_ys_lt : ∀ y ∈ ys, y < base)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_param : ∀ τ : Env,
      agreesDiv (pullOracle (rieszSubst xs (base :: ys) (base + 1)) oracle)
        (domain.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1))))
        (.refused exc) τ) :
    ∀ ρ : Env, isDivisible sizes dc ρ → agreesDiv oracle domain (.refused exc) ρ := by
  let σ := rieszSubst xs (base :: ys) (base + 1)
  have hσ := rieszSubst_validMono xs (base :: ys) (base + 1)
  intro ρ hdiv
  unfold isDivisible at hdiv
  rw [h_num, h_den, evalForm_prodVarsForm, evalForm_prodVarsForm] at hdiv
  have hdvd_nat : listProd (ys.map ρ) ∣ listProd (xs.map ρ) := Int.ofNat_dvd.mp hdiv.2
  obtain ⟨m, hm⟩ := (listProd_dvd_iff_exists_mul (xs.map ρ) (ys.map ρ)).mp hdvd_nat
  let ρ' := update ρ base m
  have hxs_map : xs.map ρ' = xs.map ρ := by
    apply List.map_congr_left
    intro x hx
    have hlt := h_xs_lt x hx
    simp [ρ', update, Nat.ne_of_lt hlt]
  have hys_map : ys.map ρ' = ys.map ρ := by
    apply List.map_congr_left
    intro y hy
    have hlt := h_ys_lt y hy
    simp [ρ', update, Nat.ne_of_lt hlt]
  have heq' : listProd (xs.map ρ') = listProd ((base :: ys).map ρ') := by
    simp only [List.map_cons, ρ', update_self, hxs_map, hys_map]
    exact hm
  obtain ⟨τ, hτ⟩ := rieszSubst_surjective xs (base :: ys) (base + 1) ρ' heq'
  have hτ_base : ∀ z < base, pullEnv σ τ z = ρ z := by
    intro z hz
    have h1 := hτ z (by omega)
    have h2 : ρ' z = ρ z := by simp [ρ', update, Nat.ne_of_lt hz]
    exact h1.trans h2
  have hag_pull : agrees oracle domain (.refused exc) (pullEnv σ τ) :=
    (agrees_substMono σ hσ oracle domain (.refused exc) τ).mp (h_param τ)
  exact (agrees_congr_lt hτ_base (h_oracle_ext _ _ hτ_base) h_dom_lt
    (fun _ h => by cases h)).mp hag_pull

/-- Numerical grid bounds for the Riesz-parameterized `reshape(..., -1)` refusal problem. -/
structure RieszDivRefusedBounds (dcmp : DivCompares) (sizes domain : List PolyForm)
    (dc : DivCheck) (xs ys : List Nat) (base x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  E : Nat
  hM_pos : 0 < M
  h_T_below : ∀ bc ∈ dcmp.base.below,
    threshold ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD bc.1 .zero) bc.2 ≤ T
  h_T_denom : threshold ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD dc.denom .zero) 1 ≤ T
  h_T_domain : ∀ f ∈ domain.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1))), threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < sizes.length →
    periodForm ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD i .zero) *
      dcmp.base.divisorOf i ∣ M
  unsettled : List (Nat × Nat)
  h_settled : ∀ ab ∈ dcmp.base.equal, ab ∉ unsettled →
    (∀ τ : Env,
      evalForm τ ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD ab.1 .zero) =
      evalForm τ ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD ab.2 .zero)) ∨
    (∀ τ : Env,
      evalForm τ ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD ab.1 .zero) ≠
      evalForm τ ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD ab.2 .zero))
  h_E_sum : (unsettled.map (fun ab =>
    degreeForm x (subForm
      ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD ab.1 .zero)
      ((sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))).getD ab.2 .zero)))).sum ≤ E

/--
End-to-end symbolic-divisor refusal soundness for `reshape(..., -1)`:
given a `DivCompares` question with sole divisibility check `dc` comparing
`numer = prodVarsForm xs` against `denom = prodVarsForm ys` (disjoint variable lists `< base`),
agreement with `Refused exc` on:
1. the finite Riesz-parameterized grid under `σ = rieszSubst xs (base :: ys) (base + 1)`
   (settling `denom ∣ numer` identically on the entire divisible locus), and
2. the finite ordered main grid on `vars = ys ++ xs ++ ws` (where `xs` uses the forward-difference
   non-divisibility bound `T + M * ((deg_x(numer) + 1) * (E + 1))`, `ws` uses `T + M * (1 + E)`,
   and `ys` uses `max T (listProd (xs.map B) + 1) + M * (1 + E)`),
implies `agreesDiv oracle domain (.refused exc) ρ` at EVERY assignment `ρ : Env`.

Scope note: for a real `reshape(..., -1)` oracle, this theorem applies only when `xs = []`
(scalar numerator `1` with domain forcing `denom ≥ 2`, such as `() -> (-1, k)` with `k ≥ 2`).
Because `reshape(..., -1)` succeeds whenever `denom` divides `numer` and the domain forms are
`increasing`, a valid point where `denom` divides `numer` always exists whenever `xs` is
non-empty (for example, `(n,) -> (-1, k)` with `k ≥ 2` succeeds at `n = k = 2`), so no additional
constraint can force refusal across the entire divisible locus for a real `reshape(..., -1)`
oracle.
-/
theorem refused_symbolic_div_sound
    (oracle : Env → Outcome) (dcmp : DivCompares) (sizes domain : List PolyForm)
    (exc : Nat) (dc : DivCheck)
    (xs ys ws rieszVars : List Nat) (base : Nat)
    (h_div_list : dcmp.divisible = [dc])
    (h_den_lt : dc.denom < sizes.length)
    (h_num_eq : sizes.getD dc.numer .zero = prodVarsForm xs)
    (h_den_eq : sizes.getD dc.denom .zero = prodVarsForm ys)
    (h_nd_all : (ys ++ xs ++ ws).Nodup)
    (h_xs_lt : ∀ x ∈ xs, x < base)
    (h_ys_lt : ∀ y ∈ ys, y < base)
    (lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused exc) x)
    (h_T_denom : ∀ x ∈ ys ++ xs ++ ws, threshold (sizes.getD dc.denom .zero) 1 ≤ (lp x).T)
    (rdb : ∀ x : Nat, RieszDivRefusedBounds dcmp sizes domain dc xs ys base x)
    (h_assume : ObeysDivAssumption oracle dcmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_riesz_on_Z : ∀ x ∈ rieszVars, ∀ τ : Env,
      inZeroSet (sizes.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1)))) (rdb x).unsettled τ →
      agreesDiv (pullOracle (rieszSubst xs (base :: ys) (base + 1)) oracle)
        (domain.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1))))
        (.refused exc) τ)
    (h_riesz_grid : ∀ τ : Env,
      (∀ x ∈ rieszVars, τ x < (rdb x).T + (rdb x).M * ((rdb x).d + 1 + (rdb x).E)) →
      agreesDiv (pullOracle (rieszSubst xs (base :: ys) (base + 1)) oracle)
        (domain.map (substMonoForm (rieszSubst xs (base :: ys) (base + 1))))
        (.refused exc) τ)
    (h_main_on_Z : ∀ x ∈ ys ++ xs ++ ws, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agreesDiv oracle domain (.refused exc) ρ)
    (B : Nat → Nat)
    (h_B_xs : ∀ x ∈ xs,
      (lp x).T + (lp x).M * ((degreeForm x (sizes.getD dc.numer .zero) + 1) * ((lp x).E + 1)) ≤ B x)
    (h_B_ws : ∀ w ∈ ws,
      (lp w).T + (lp w).M * (1 + (lp w).E) ≤ B w)
    (h_B_ys : ∀ y ∈ ys,
      max (lp y).T (listProd (xs.map B) + 1) + (lp y).M * (1 + (lp y).E) ≤ B y)
    (h_main_grid : ∀ ρ : Env,
      (∀ x ∈ ys ++ xs ++ ws, ρ x < B x) →
      agreesDiv oracle domain (.refused exc) ρ) :
    ∀ ρ : Env, agreesDiv oracle domain (.refused exc) ρ := by
  let σ := rieszSubst xs (base :: ys) (base + 1)
  have hσ := rieszSubst_validMono xs (base :: ys) (base + 1)
  -- Helper: extract pairwise Nodup / disjointness from `(ys ++ xs ++ ws).Nodup`.
  have h_nd_ys_xs : (ys ++ xs).Nodup := by
    have haux : ∀ {a b : List Nat}, (a ++ b).Nodup → a.Nodup := by
      intro a b h
      induction a with
      | nil => exact List.nodup_nil
      | cons h0 t ih =>
        have ⟨hnot, hrest⟩ := List.nodup_cons.mp h
        exact List.nodup_cons.mpr ⟨fun hm => hnot (List.mem_append_left b hm), ih hrest⟩
    exact haux h_nd_all
  have h_ys_nd : ys.Nodup := by
    have haux : ∀ {a b : List Nat}, (a ++ b).Nodup → a.Nodup := by
      intro a b h
      induction a with
      | nil => exact List.nodup_nil
      | cons h0 t ih =>
        have ⟨hnot, hrest⟩ := List.nodup_cons.mp h
        exact List.nodup_cons.mpr ⟨fun hm => hnot (List.mem_append_left b hm), ih hrest⟩
    exact haux h_nd_ys_xs
  have h_xs_nd : xs.Nodup := by
    have haux : ∀ {a b : List Nat}, (a ++ b).Nodup → b.Nodup := by
      intro a b h
      induction a with
      | nil => exact h
      | cons _ t ih => exact ih (List.nodup_cons.mp h).2
    exact haux h_nd_ys_xs
  have h_ys_xs_disj : ∀ y ∈ ys, y ∉ xs := by
    have haux : ∀ {a b : List Nat}, (a ++ b).Nodup → ∀ y ∈ a, y ∉ b := by
      intro a b h
      induction a with
      | nil => intro _ hy; cases hy
      | cons h0 t ih =>
        have ⟨hnot, hrest⟩ := List.nodup_cons.mp h
        intro y hy hyb
        cases List.mem_cons.mp hy with
        | inl heq => subst heq; exact hnot (List.mem_append_right t hyb)
        | inr ht => exact ih hrest y ht hyb
    exact haux h_nd_ys_xs
  have h_ws_disj_ys_xs : ∀ w ∈ ws, w ∉ ys ++ xs := by
    have haux : ∀ {a b : List Nat}, (a ++ b).Nodup → ∀ w ∈ b, w ∉ a := by
      intro a b h
      induction a with
      | nil => intro _ _ hw; cases hw
      | cons h0 t ih =>
        have ⟨hnot, hrest⟩ := List.nodup_cons.mp h
        intro w hw hwa
        cases List.mem_cons.mp hwa with
        | inl heq => subst heq; exact hnot (List.mem_append_right t hw)
        | inr ht => exact ih hrest w hw ht
    exact haux h_nd_all
  have h_nd_riesz : (xs ++ (base :: ys)).Nodup := by
    have hbase_not_ys : base ∉ ys := fun h => Nat.lt_irrefl base (h_ys_lt base h)
    have hby_nd : (base :: ys).Nodup := List.nodup_cons.mpr ⟨hbase_not_ys, h_ys_nd⟩
    have haux : ∀ {a b : List Nat}, a.Nodup → b.Nodup → (∀ x ∈ a, x ∉ b) → (a ++ b).Nodup := by
      intro a b ha hb hdisj
      induction a with
      | nil => exact hb
      | cons h0 t ih =>
        have ⟨hnot, ht⟩ := List.nodup_cons.mp ha
        refine List.nodup_cons.mpr ⟨?_, ih ht (fun x hx => hdisj x (List.mem_cons_of_mem _ hx))⟩
        intro hm
        cases List.mem_append.mp hm with
        | inl h1 => exact hnot h1
        | inr h2 => exact hdisj h0 (List.mem_cons_self _ _) h2
    refine haux h_xs_nd hby_nd (fun x hx hm => ?_)
    cases List.mem_cons.mp hm with
    | inl hxb => exact Nat.lt_irrefl base (hxb ▸ h_xs_lt x hx)
    | inr hxy => exact h_ys_xs_disj x hxy hx
  -- Step 1: Prove agreement on the entire Riesz-parameterized space (settling the divisible locus!).
  let sizes' := sizes.map (substMonoForm σ)
  let domain' := domain.map (substMonoForm σ)
  let oracle' := pullOracle σ oracle
  have h_assume_r := obeysDivAssumption_substMono σ hσ oracle dcmp sizes domain h_assume
  have h_wf_out_r : ∀ i : Nat, i ≥ sizes'.length → sizes'.getD i .zero = .zero := by
    intro i hi
    rw [List.length_map] at hi
    rw [getD_map_substMonoForm, h_wf_out i hi]
    rfl
  let lp_r : ∀ x : Nat, LineParams dcmp.base sizes' domain' (.refused exc) x := fun x =>
    { T := (rdb x).T
      M := (rdb x).M
      d := (rdb x).d
      E := (rdb x).E
      hM_pos := (rdb x).hM_pos
      h_domain_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((lp 0).h_domain_inc f hf)
      h_sizes_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((lp 0).h_sizes_inc f hf)
      h_claim_wf := fun _ h => by cases h
      h_T_below := (rdb x).h_T_below
      h_T_domain := (rdb x).h_T_domain
      h_M_sizes := fun i hi => (rdb x).h_M_sizes i (by simpa [sizes'] using hi)
      h_M_claim := fun _ h => by cases h
      h_d_sizes := fun hk => by simp [isKnown] at hk
      h_d_claim := fun _ h => by cases h
      unsettled := (rdb x).unsettled
      h_settled := (rdb x).h_settled
      h_E_sum := (rdb x).h_E_sum }
  have h_param_all : ∀ τ : Env, agreesDiv oracle' domain' (.refused exc) τ := by
    apply grid_sound rieszVars (fun x => (rdb x).T + (rdb x).M * ((rdb x).d + 1 + (rdb x).E))
      (agreesDiv oracle' domain' (.refused exc))
    · intro x hx τ hbound
      exact lemma3_div_settled_one_line oracle' dcmp sizes' domain' (.refused exc) x (lp_r x)
        h_assume_r τ h_wf_out_r
        (fun x0 t1 t2 hx0 _ _ dc' hdc' => by
          rw [h_div_list] at hdc'
          have hdc_eq : dc' = dc := List.mem_singleton.mp hdc'
          rw [hdc_eq]
          have hden_inc : increasing (sizes'.getD dc.denom .zero) := by
            rw [getD_map_substMonoForm, h_den_eq]
            exact increasing_substMonoForm σ hσ _ (increasing_prodVarsForm ys)
          have hT := (rdb x).h_T_denom
          have hst := lemma1_threshold_stable τ x (sizes'.getD dc.denom .zero) 1 hden_inc
            (Nat.le_trans hT (Nat.le_trans hx0 (Nat.le_add_right x0 ((rdb x).M * t1))))
            (Nat.le_trans hT (Nat.le_trans hx0 (Nat.le_add_right x0 ((rdb x).M * t2))))
          have hpos_iff :
              0 < evalForm (update τ x (x0 + (rdb x).M * t1)) (sizes'.getD dc.denom .zero) ↔
              0 < evalForm (update τ x (x0 + (rdb x).M * t2)) (sizes'.getD dc.denom .zero) := by
            omega
          have hdvd1 :
              evalForm (update τ x (x0 + (rdb x).M * t1)) (sizes'.getD dc.denom .zero) ∣
              evalForm (update τ x (x0 + (rdb x).M * t1)) (sizes'.getD dc.numer .zero) := by
            rw [getD_map_substMonoForm, getD_map_substMonoForm, h_num_eq, h_den_eq]
            exact (rieszSubst_neg1_settles_dvd xs ys base (base + 1) h_nd_riesz _).2
          have hdvd2 :
              evalForm (update τ x (x0 + (rdb x).M * t2)) (sizes'.getD dc.denom .zero) ∣
              evalForm (update τ x (x0 + (rdb x).M * t2)) (sizes'.getD dc.numer .zero) := by
            rw [getD_map_substMonoForm, getD_map_substMonoForm, h_num_eq, h_den_eq]
            exact (rieszSubst_neg1_settles_dvd xs ys base (base + 1) h_nd_riesz _).2
          exact ⟨hpos_iff, ⟨fun h => ⟨hpos_iff.mp h.1, hdvd2⟩, fun h => ⟨hpos_iff.mpr h.1, hdvd1⟩⟩⟩)
        (fun _ => .zero)
        (fun hk => by simp [isKnown] at hk)
        (fun n hnZ => h_riesz_on_Z x hx (update τ x n) hnZ)
        hbound
    · exact h_riesz_grid
  -- Step 2: Pull back `h_param_all` to every divisible point `ρ`!
  have h_on_div : ∀ ρ : Env, isDivisible sizes dc ρ → agreesDiv oracle domain (.refused exc) ρ :=
    riesz_divisible_locus_sound oracle sizes domain exc dc xs ys base
      h_num_eq h_den_eq h_xs_lt h_ys_lt h_oracle_ext h_dom_lt h_param_all
  -- Step 3: Lift from the finite ordered main grid on `ys ++ xs ++ ws` to ALL `ρ : Env`!
  apply grid_sound_ordered (ys ++ xs ++ ws) B (agreesDiv oracle domain (.refused exc))
  · intro pre v rest hsplit ρ hrest hbound n
    have hv_mem : v ∈ ys ++ xs ++ ws := by rw [hsplit]; exact List.mem_append_right pre (List.mem_cons_self _ _)
    by_cases hnB : n < B v
    · exact hbound n hnB
    by_cases hnZ : inZeroSet sizes (lp v).unsettled (update ρ v n)
    · exact h_main_on_Z v hv_mem (update ρ v n) hnZ
    by_cases hnDiv : isDivisible sizes dc (update ρ v n)
    · exact h_on_div (update ρ v n) hnDiv
    intro hvalid_n
    -- Shared helper: given a threshold `Teff ≥ (lp v).T` and `n ≥ Teff`, build `x0, tn`,
    -- `badPolys`, and prove `oracle (update ρ v n) = .raised exc` once we have any witness `t_star`
    -- with `x0 + M * t_star < B v`, `sameDivPiece` holding, and avoiding `badPolys`.
    have h_size_wf : ∀ i : Nat, wfForm (sizes.getD i .zero) := by
      intro i
      by_cases hi : i < sizes.length
      · exact wfForm_of_increasing ((lp v).h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi]))
      · rw [h_wf_out i (Nat.le_of_not_lt hi)]; trivial
    have h_size_dvd : ∀ i : Nat, periodForm (sizes.getD i .zero) ∣ (lp v).M := by
      intro i
      by_cases hi : i < sizes.length
      · exact Nat.dvd_trans (Nat.dvd_mul_right _ _) ((lp v).h_M_sizes i hi)
      · rw [h_wf_out i (Nat.le_of_not_lt hi)]; simp [periodForm]
    have h_conclude : ∀ (Teff : Nat), (lp v).T ≤ Teff → Teff ≤ n →
        (let r := (n - Teff) % (lp v).M
         let x0 := Teff + r
         let tn := (n - Teff) / (lp v).M
         ∃ t_star : Nat,
           x0 + (lp v).M * t_star < B v ∧
           (∀ ab ∈ (lp v).unsettled,
             evalForm (update ρ v (x0 + (lp v).M * t_star)) (sizes.getD ab.1 .zero) ≠
             evalForm (update ρ v (x0 + (lp v).M * t_star)) (sizes.getD ab.2 .zero)) ∧
           (0 < evalForm (update ρ v (x0 + (lp v).M * tn)) (sizes.getD dc.denom .zero) ↔
            0 < evalForm (update ρ v (x0 + (lp v).M * t_star)) (sizes.getD dc.denom .zero)) ∧
           ¬ isDivisible sizes dc (update ρ v (x0 + (lp v).M * t_star))) →
        oracle (update ρ v n) = .raised exc := by
      intro Teff hTeff_ge hTeff_le h_wit
      let r := (n - Teff) % (lp v).M
      let x0 := Teff + r
      let tn := (n - Teff) / (lp v).M
      have hM_pos := (lp v).hM_pos
      have hn_eq : x0 + (lp v).M * tn = n := by
        have hdiv := Nat.div_add_mod (n - Teff) (lp v).M
        dsimp only [x0, r, tn]; omega
      obtain ⟨t_star, hts_lt, hts_ne, hts_pos_iff, hts_ndiv⟩ := h_wit
      have hx0_ge : (lp v).T ≤ x0 := Nat.le_trans hTeff_ge (Nat.le_add_right _ _)
      have hvalid_ts : isValid domain (update ρ v (x0 + (lp v).M * t_star)) := by
        intro f hf
        have hth := (lp v).h_T_domain f hf
        have hst := lemma1_threshold_stable ρ v f 0 ((lp v).h_domain_inc f hf)
          (Nat.le_trans hth (Nat.le_trans hx0_ge (Nat.le_add_right x0 ((lp v).M * t_star))))
          (Nat.le_trans hth (Nat.le_trans hTeff_ge hTeff_le))
        have hge := hvalid_n f hf
        have hnot_n : ¬ (evalForm (update ρ v n) f < 0) := by omega
        have hnot_ts : ¬ (evalForm (update ρ v (x0 + (lp v).M * t_star)) f < 0) := fun h => hnot_n (hst.mp h)
        omega
      have hsp : sameDivPiece dcmp sizes (update ρ v (x0 + (lp v).M * tn))
          (update ρ v (x0 + (lp v).M * t_star)) := by
        refine ⟨⟨?_, ?_⟩, ?_⟩
        · intro bc hbc
          have hth := (lp v).h_T_below bc hbc
          have hinc : increasing (sizes.getD bc.1 .zero) := by
            by_cases hi : bc.1 < sizes.length
            · exact (lp v).h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi])
            · rw [h_wf_out bc.1 (by omega)]; trivial
          exact lemma1_threshold_stable ρ v (sizes.getD bc.1 .zero) bc.2 hinc
            (Nat.le_trans hth (Nat.le_trans hx0_ge (Nat.le_add_right x0 ((lp v).M * tn))))
            (Nat.le_trans hth (Nat.le_trans hx0_ge (Nat.le_add_right x0 ((lp v).M * t_star))))
        · intro ab hab
          by_cases hu : ab ∈ (lp v).unsettled
          · have h_tn_ne : evalForm (update ρ v (x0 + (lp v).M * tn)) (sizes.getD ab.1 .zero) ≠
                evalForm (update ρ v (x0 + (lp v).M * tn)) (sizes.getD ab.2 .zero) := fun h =>
              hnZ ⟨ab, hu, by rwa [hn_eq] at h⟩
            exact ⟨fun h => (h_tn_ne h).elim, fun h => (hts_ne ab hu h).elim⟩
          · cases (lp v).h_settled ab hab hu with
            | inl hall => exact ⟨fun _ => hall _, fun _ => hall _⟩
            | inr hne => exact ⟨fun h => (hne _ h).elim, fun h => (hne _ h).elim⟩
        · intro dc' hdc'
          rw [h_div_list] at hdc'
          have hdc_eq : dc' = dc := List.mem_singleton.mp hdc'
          rw [hdc_eq]
          refine ⟨hts_pos_iff, ?_⟩
          have htn_ndiv : ¬ isDivisible sizes dc (update ρ v (x0 + (lp v).M * tn)) := by
            rwa [hn_eq]
          exact ⟨fun h => (htn_ndiv h).elim, fun h => (hts_ndiv h).elim⟩
      have hts_ag : oracle (update ρ v (x0 + (lp v).M * t_star)) = .raised exc :=
        hbound (x0 + (lp v).M * t_star) hts_lt hvalid_ts
      rw [← hn_eq]
      cases h_assume (update ρ v (x0 + (lp v).M * tn)) with
      | inl hraised =>
        obtain ⟨e, he⟩ := hraised
        have he_ts := he _ hsp hvalid_ts
        have he_tn := he _ (sameDivPiece_refl dcmp sizes _) (by rwa [hn_eq])
        rw [hts_ag] at he_ts
        have heq : exc = e := Outcome.raised.inj he_ts
        rw [he_tn, heq]
      | inr hshaped =>
        obtain ⟨fs, _, hfs⟩ := hshaped
        have hfs_ts := hfs _ hsp hvalid_ts
        rw [hts_ag] at hfs_ts
        contradiction
    -- Helper: build `badPolys` for a given `Teff` with `Teff ≤ n`.
    have h_build_bad : ∀ (Teff : Nat), Teff ≤ n →
        let x0 := Teff + (n - Teff) % (lp v).M
        ∃ badPolys : List (Poly × Nat),
          (∀ q ∈ badPolys, q.1.length ≤ q.2 + 1) ∧
          (∀ q ∈ badPolys, ∃ z : Int, polyEval q.1 z ≠ 0) ∧
          (badPolys.map (·.2)).sum ≤ (lp v).E ∧
          (∀ t : Nat, badPolys.all (fun q => polyEval q.1 (t : Int) != 0) = true →
            ∀ ab ∈ (lp v).unsettled,
              evalForm (update ρ v (x0 + (lp v).M * t)) (sizes.getD ab.1 .zero) ≠
              evalForm (update ρ v (x0 + (lp v).M * t)) (sizes.getD ab.2 .zero)) := by
      intro Teff hTeff_le x0
      let tn := (n - Teff) / (lp v).M
      have hn_eq : x0 + (lp v).M * tn = n := by
        have hdiv := Nat.div_add_mod (n - Teff) (lp v).M
        dsimp only [x0, tn]; omega
      have h_all_nz : ∀ ab ∈ (lp v).unsettled,
          ∃ p : Poly, p.length ≤ degreeForm v (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) + 1 ∧
            (∀ t : Nat, evalForm (update ρ v (x0 + (lp v).M * t))
                (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) = polyEval p t) ∧
            (∃ z : Int, polyEval p z ≠ 0) := by
        intro ab hab
        obtain ⟨p, hplen, hpeval⟩ := lemma2_poly_shift ρ v (lp v).M x0 (lp v).hM_pos _
          (wfForm_subForm (h_size_wf ab.1) (h_size_wf ab.2))
          (periodForm_subForm_dvd (h_size_dvd ab.1) (h_size_dvd ab.2))
        refine ⟨p, hplen, hpeval, ⟨(tn : Int), ?_⟩⟩
        intro hz
        have he := hpeval tn
        rw [hz, hn_eq, evalForm_subForm] at he
        exact hnZ ⟨ab, hab, by omega⟩
      let badPolys : List (Poly × Nat) := (lp v).unsettled.map (fun ab =>
        if h : ab ∈ (lp v).unsettled then
          (Classical.choose (h_all_nz ab h),
           degreeForm v (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)))
        else ([], 0))
      refine ⟨badPolys, ?_, ?_, ?_, ?_⟩
      · intro q hq
        obtain ⟨ab, hab, rfl⟩ := List.mem_map.mp hq
        simp only [dif_pos hab]
        exact (Classical.choose_spec (h_all_nz ab hab)).1
      · intro q hq
        obtain ⟨ab, hab, rfl⟩ := List.mem_map.mp hq
        simp only [dif_pos hab]
        exact (Classical.choose_spec (h_all_nz ab hab)).2.2
      · have heq : badPolys.map (·.2) = (lp v).unsettled.map (fun ab =>
            degreeForm v (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero))) := by
          simp only [badPolys, List.map_map]
          apply List.map_congr_left
          intro ab hab
          simp [dif_pos hab]
        rw [heq]; exact (lp v).h_E_sum
      · intro t hall ab hab heq
        have hspec := Classical.choose_spec (h_all_nz ab hab)
        have hmem : (Classical.choose (h_all_nz ab hab),
            degreeForm v (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero))) ∈ badPolys :=
          List.mem_map.mpr ⟨ab, hab, by simp [dif_pos hab]⟩
        have hne0 := (List.all_eq_true.mp hall) _ hmem
        simp only [bne_iff_ne, ne_eq] at hne0
        apply hne0
        have := hspec.2.1 t
        rw [evalForm_subForm, heq, Int.sub_self] at this
        exact this.symm
    -- Now split on which group `v` belongs to (`ys`, `xs`, or `ws`)!
    have hden_inc : increasing (sizes.getD dc.denom .zero) :=
      (lp v).h_sizes_inc _ (by simp [List.getD, h_den_lt, List.getElem_mem h_den_lt])
    have hT_den := h_T_denom v hv_mem
    cases List.mem_append.mp hv_mem with
    | inr hv_ws =>
      -- Group `ws`: `v ∉ xs` and `v ∉ ys`, so both `numer` and `denom` are constant along `v`!
      have hv_not_ys_xs := h_ws_disj_ys_xs v hv_ws
      have hv_not_ys : v ∉ ys := fun h => hv_not_ys_xs (List.mem_append_left xs h)
      have hv_not_xs : v ∉ xs := fun h => hv_not_ys_xs (List.mem_append_right ys h)
      have hB_ge := h_B_ws v hv_ws
      have hTeff_le : (lp v).T ≤ n := by omega
      apply h_conclude (lp v).T (Nat.le_refl _) hTeff_le
      obtain ⟨badPolys, hdeg, hnz, hsum, hgood_ne⟩ := h_build_bad (lp v).T hTeff_le
      obtain ⟨_, hgood_len⟩ := good_indices_length 0 (lp v).E badPolys hdeg hnz hsum
      let good : List Nat := (List.range (0 + 1 + (lp v).E)).filter
        (fun t : Nat => badPolys.all (fun q => polyEval q.1 (t : Int) != 0))
      cases hg : good with
      | nil => change 0 + 1 ≤ good.length at hgood_len; rw [hg] at hgood_len; simp at hgood_len
      | cons t_star _ =>
        have ht_mem : t_star ∈ good := hg ▸ List.mem_cons_self _ _
        have ⟨ht_rng, ht_all⟩ := List.mem_filter.mp ht_mem
        have ht_lt : t_star < 1 + (lp v).E := by simpa using List.mem_range.mp ht_rng
        let r := (n - (lp v).T) % (lp v).M
        let x0 := (lp v).T + r
        have hr_lt : r < (lp v).M := Nat.mod_lt _ (lp v).hM_pos
        have hts_lt : x0 + (lp v).M * t_star < B v := by
          have hm1 : (lp v).M * (t_star + 1) ≤ (lp v).M * (1 + (lp v).E) :=
            Nat.mul_le_mul_left (lp v).M ht_lt
          rw [Nat.mul_succ] at hm1
          dsimp only [x0]; omega
        have hnum_const : ∀ u : Nat,
            evalForm (update ρ v u) (sizes.getD dc.numer .zero) =
            evalForm (update ρ v n) (sizes.getD dc.numer .zero) := by
          intro u
          rw [h_num_eq]
          have h1 := evalForm_update_not_mentions ρ v u (prodVarsForm xs) (mentionsForm_prodVarsForm_false hv_not_xs)
          have h2 := evalForm_update_not_mentions ρ v n (prodVarsForm xs) (mentionsForm_prodVarsForm_false hv_not_xs)
          rw [h1, h2]
        have hden_const : ∀ u : Nat,
            evalForm (update ρ v u) (sizes.getD dc.denom .zero) =
            evalForm (update ρ v n) (sizes.getD dc.denom .zero) := by
          intro u
          rw [h_den_eq]
          have h1 := evalForm_update_not_mentions ρ v u (prodVarsForm ys) (mentionsForm_prodVarsForm_false hv_not_ys)
          have h2 := evalForm_update_not_mentions ρ v n (prodVarsForm ys) (mentionsForm_prodVarsForm_false hv_not_ys)
          rw [h1, h2]
        refine ⟨t_star, hts_lt, hgood_ne t_star ht_all, by simp only [hden_const], ?_⟩
        · unfold isDivisible at hnDiv ⊢
          rw [hnum_const, hden_const]
          exact hnDiv
    | inl hv_ys_xs =>
      cases List.mem_append.mp hv_ys_xs with
      | inr hv_xs =>
        -- Group `xs`: `v ∉ ys`, so `denom` is constant along `v`!
        have hv_not_ys : v ∉ ys := fun h => h_ys_xs_disj v h hv_xs
        have hB_ge := h_B_xs v hv_xs
        have hTeff_le : (lp v).T ≤ n := by omega
        apply h_conclude (lp v).T (Nat.le_refl _) hTeff_le
        obtain ⟨badPolys, hdeg, hnz, hsum, hgood_ne⟩ := h_build_bad (lp v).T hTeff_le
        let r := (n - (lp v).T) % (lp v).M
        let x0 := (lp v).T + r
        let tn := (n - (lp v).T) / (lp v).M
        have hr_lt : r < (lp v).M := Nat.mod_lt _ (lp v).hM_pos
        have hn_eq : x0 + (lp v).M * tn = n := by
          have hdiv := Nat.div_add_mod (n - (lp v).T) (lp v).M
          dsimp only [x0, r, tn]; omega
        have hden_const : ∀ u : Nat,
            evalForm (update ρ v u) (sizes.getD dc.denom .zero) =
            evalForm (update ρ v n) (sizes.getD dc.denom .zero) := by
          intro u
          rw [h_den_eq]
          have h1 := evalForm_update_not_mentions ρ v u (prodVarsForm ys) (mentionsForm_prodVarsForm_false hv_not_ys)
          have h2 := evalForm_update_not_mentions ρ v n (prodVarsForm ys) (mentionsForm_prodVarsForm_false hv_not_ys)
          rw [h1, h2]
        by_cases hden_pos : 0 < evalForm (update ρ v n) (sizes.getD dc.denom .zero)
        · -- `0 < denom` and `¬ (denom ∣ numer)`: use `exists_good_non_dvd_index`!
          have hndvd_n : ¬ (evalForm (update ρ v n) (sizes.getD dc.denom .zero) ∣
              evalForm (update ρ v n) (sizes.getD dc.numer .zero)) := fun hd => hnDiv ⟨hden_pos, hd⟩
          obtain ⟨pnum, hpnum_len, hpnum_eval⟩ := lemma2_poly_shift ρ v (lp v).M x0 (lp v).hM_pos
            (sizes.getD dc.numer .zero) (h_size_wf dc.numer) (h_size_dvd dc.numer)
          have hpnum_ndvd : ∃ z : Int, ¬ (evalForm (update ρ v n) (sizes.getD dc.denom .zero) ∣ polyEval pnum z) :=
            ⟨(tn : Int), by rw [← hpnum_eval tn, hn_eq]; exact hndvd_n⟩
          obtain ⟨t_star, hts_rng, hts_ndvd, hts_all⟩ :=
            exists_good_non_dvd_index (degreeForm v (sizes.getD dc.numer .zero)) (lp v).E
              (evalForm (update ρ v n) (sizes.getD dc.denom .zero)) pnum hpnum_len hpnum_ndvd
              badPolys hdeg hnz hsum
          have hts_lt : x0 + (lp v).M * t_star < B v := by
            have hm1 : (lp v).M * (t_star + 1) ≤
                (lp v).M * ((degreeForm v (sizes.getD dc.numer .zero) + 1) * ((lp v).E + 1)) :=
              Nat.mul_le_mul_left (lp v).M hts_rng
            rw [Nat.mul_succ] at hm1
            dsimp only [x0]; omega
          refine ⟨t_star, hts_lt, hgood_ne t_star hts_all, by simp only [hden_const], ?_⟩
          intro hdiv_ts
          apply hts_ndvd
          rw [← hpnum_eval t_star, ← hden_const (x0 + (lp v).M * t_star)]
          exact hdiv_ts.2
        · -- `denom = 0`: `0 < denom` is false for EVERY `t`!
          obtain ⟨_, hgood_len⟩ := good_indices_length 0 (lp v).E badPolys hdeg hnz hsum
          let good : List Nat := (List.range (0 + 1 + (lp v).E)).filter
            (fun t : Nat => badPolys.all (fun q => polyEval q.1 (t : Int) != 0))
          cases hg : good with
          | nil => change 0 + 1 ≤ good.length at hgood_len; rw [hg] at hgood_len; simp at hgood_len
          | cons t_star _ =>
            have ht_mem : t_star ∈ good := hg ▸ List.mem_cons_self _ _
            have ⟨ht_rng, ht_all⟩ := List.mem_filter.mp ht_mem
            have ht_lt : t_star < 1 + (lp v).E := by simpa using List.mem_range.mp ht_rng
            have hbound_le : 1 + (lp v).E ≤
                (degreeForm v (sizes.getD dc.numer .zero) + 1) * ((lp v).E + 1) := by
              have h1 : 1 * ((lp v).E + 1) ≤
                  (degreeForm v (sizes.getD dc.numer .zero) + 1) * ((lp v).E + 1) :=
                Nat.mul_le_mul_right ((lp v).E + 1) (Nat.succ_pos _)
              omega
            have hts_lt : x0 + (lp v).M * t_star < B v := by
              have hm1 : (lp v).M * (t_star + 1) ≤
                  (lp v).M * ((degreeForm v (sizes.getD dc.numer .zero) + 1) * ((lp v).E + 1)) :=
                Nat.mul_le_mul_left (lp v).M (by omega)
              rw [Nat.mul_succ] at hm1
              dsimp only [x0]; omega
            refine ⟨t_star, hts_lt, hgood_ne t_star ht_all, by simp only [hden_const], ?_⟩
            intro hdiv_ts
            unfold isDivisible at hdiv_ts
            rw [hden_const] at hdiv_ts
            exact hden_pos hdiv_ts.1
      | inl hv_ys =>
        -- Group `ys`: every `x ∈ xs` is in `rest`, so `ρ x < B x`, hence `numer ≤ listProd (xs.map B)`!
        have hv_not_xs : v ∉ xs := h_ys_xs_disj v hv_ys
        have hxs_in_rest : ∀ x ∈ xs, x ∈ rest := by
          intro x hx
          have hmem_all : x ∈ pre ++ v :: rest := by
            rw [← hsplit]
            exact List.mem_append_left ws (List.mem_append_right ys hx)
          -- Show `x ∉ pre` and `x ≠ v` using `(ys ++ xs ++ ws).Nodup` and `v ∈ ys`!
          have h_pre_sub_ys : ∀ z ∈ pre, z ∈ ys := by
            -- Since `ys ++ (xs ++ ws) = pre ++ v :: rest` and `v ∈ ys`, `pre` is a prefix of `ys`!
            have haux : ∀ (a b p r : List Nat), (a ++ b).Nodup → v ∈ a →
                a ++ b = p ++ v :: r → ∀ z ∈ p, z ∈ a := by
              intro a b p r hnd_ab hva heq
              induction a generalizing p with
              | nil => cases hva
              | cons a0 as iha =>
                cases p with
                | nil => intro _ hz; cases hz
                | cons p0 ps =>
                  have hcons := List.cons.inj heq
                  have hp0 : a0 = p0 := hcons.1
                  have htail := hcons.2
                  subst hp0
                  have ⟨ha0_not, hrest_nd⟩ := List.nodup_cons.mp hnd_ab
                  have hv_in_as : v ∈ as := by
                    cases List.mem_cons.mp hva with
                    | inl hva0 =>
                      have hv_in_tail : a0 ∈ ps.append (v :: r) :=
                        hva0 ▸ List.mem_append_right ps (List.mem_cons_self _ _)
                      rw [← htail] at hv_in_tail
                      exact (ha0_not hv_in_tail).elim
                    | inr hvas => exact hvas
                  intro z hz
                  cases List.mem_cons.mp hz with
                  | inl hza => subst hza; exact List.mem_cons_self _ _
                  | inr hzps => exact List.mem_cons_of_mem _ (iha ps hrest_nd hv_in_as htail z hzps)
            have heq_assoc : ys ++ (xs ++ ws) = pre ++ v :: rest := by
              rw [← List.append_assoc, hsplit]
            have hnd_assoc : (ys ++ (xs ++ ws)).Nodup := by
              rwa [← List.append_assoc]
            exact haux ys (xs ++ ws) pre rest hnd_assoc hv_ys heq_assoc
          cases List.mem_append.mp hmem_all with
          | inl hx_pre => exact (h_ys_xs_disj x (h_pre_sub_ys x hx_pre) hx).elim
          | inr hx_vr =>
            cases List.mem_cons.mp hx_vr with
            | inl hxv => exact (hv_not_xs (hxv ▸ hx)).elim
            | inr hxr => exact hxr
        let Nmax := listProd (xs.map B)
        let Teff := max (lp v).T (Nmax + 1)
        have hB_ge := h_B_ys v hv_ys
        have hTeff_le : Teff ≤ n := by dsimp only [Teff, Nmax]; omega
        apply h_conclude Teff (Nat.le_max_left _ _) hTeff_le
        obtain ⟨badPolys, hdeg, hnz, hsum, hgood_ne⟩ := h_build_bad Teff hTeff_le
        obtain ⟨_, hgood_len⟩ := good_indices_length 0 (lp v).E badPolys hdeg hnz hsum
        let good : List Nat := (List.range (0 + 1 + (lp v).E)).filter
          (fun t : Nat => badPolys.all (fun q => polyEval q.1 (t : Int) != 0))
        cases hg : good with
        | nil => change 0 + 1 ≤ good.length at hgood_len; rw [hg] at hgood_len; simp at hgood_len
        | cons t_star _ =>
          have ht_mem : t_star ∈ good := hg ▸ List.mem_cons_self _ _
          have ⟨ht_rng, ht_all⟩ := List.mem_filter.mp ht_mem
          have ht_lt : t_star < 1 + (lp v).E := by simpa using List.mem_range.mp ht_rng
          let r := (n - Teff) % (lp v).M
          let x0 := Teff + r
          let tn := (n - Teff) / (lp v).M
          have hr_lt : r < (lp v).M := Nat.mod_lt _ (lp v).hM_pos
          have hx0_ge_Teff : Teff ≤ x0 := Nat.le_add_right _ _
          have hn_eq : x0 + (lp v).M * tn = n := by
            have hdiv := Nat.div_add_mod (n - Teff) (lp v).M
            dsimp only [x0, r, tn]; omega
          have hts_lt : x0 + (lp v).M * t_star < B v := by
            have hm1 : (lp v).M * (t_star + 1) ≤ (lp v).M * (1 + (lp v).E) :=
              Nat.mul_le_mul_left (lp v).M ht_lt
            rw [Nat.mul_succ] at hm1
            dsimp only [x0, Teff, Nmax] at hB_ge ⊢
            omega
          have hst_den := lemma1_threshold_stable ρ v (sizes.getD dc.denom .zero) 1 hden_inc
            (Nat.le_trans hT_den (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_trans hx0_ge_Teff (Nat.le_add_right x0 ((lp v).M * tn)))))
            (Nat.le_trans hT_den (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_trans hx0_ge_Teff (Nat.le_add_right x0 ((lp v).M * t_star)))))
          have hpos_iff :
              0 < evalForm (update ρ v (x0 + (lp v).M * tn)) (sizes.getD dc.denom .zero) ↔
              0 < evalForm (update ρ v (x0 + (lp v).M * t_star)) (sizes.getD dc.denom .zero) := by
            omega
          refine ⟨t_star, hts_lt, hgood_ne t_star ht_all, hpos_iff, ?_⟩
          intro hdiv_ts
          have hden_pos_n : 0 < evalForm (update ρ v n) (sizes.getD dc.denom .zero) := by
            rw [← hn_eq]; exact hpos_iff.mpr hdiv_ts.1
          -- Since `¬ isDivisible` at `n` and `0 < denom` at `n`, `numer` cannot be `0`!
          have hnum_const : ∀ u : Nat,
              evalForm (update ρ v u) (sizes.getD dc.numer .zero) = (listProd (xs.map ρ) : Int) := by
            intro u
            rw [h_num_eq, evalForm_update_not_mentions ρ v u (prodVarsForm xs)
              (mentionsForm_prodVarsForm_false hv_not_xs), evalForm_prodVarsForm]
          have hnum_pos_nat : 0 < listProd (xs.map ρ) := by
            by_cases h0 : listProd (xs.map ρ) = 0
            · exfalso
              apply hnDiv
              refine ⟨hden_pos_n, ?_⟩
              rw [hnum_const n, h0]
              exact Int.dvd_zero _
            · exact Nat.pos_of_ne_zero h0
          have hnum_le_Nmax : listProd (xs.map ρ) ≤ Nmax :=
            listProd_map_le_of_le xs ρ B (fun x hx => Nat.le_of_lt (hrest x (hxs_in_rest x hx)))
          have hden_pos_nat : 0 < listProd (ys.map (update ρ v n)) := by
            rw [h_den_eq, evalForm_prodVarsForm] at hden_pos_n
            omega
          have hden_ge_ts : x0 + (lp v).M * t_star ≤
              listProd (ys.map (update ρ v (x0 + (lp v).M * t_star))) :=
            le_listProd_update_of_mem_nodup h_ys_nd hv_ys ρ hden_pos_nat (x0 + (lp v).M * t_star)
          have hden_gt_num : (listProd (xs.map ρ) : Int) <
              evalForm (update ρ v (x0 + (lp v).M * t_star)) (sizes.getD dc.denom .zero) := by
            rw [h_den_eq, evalForm_prodVarsForm]
            have hge1 : Nmax + 1 ≤ x0 + (lp v).M * t_star := by
              have : Nmax + 1 ≤ Teff := Nat.le_max_right _ _
              dsimp only [x0]; omega
            omega
          have hndvd_ts : ¬ (evalForm (update ρ v (x0 + (lp v).M * t_star)) (sizes.getD dc.denom .zero) ∣
              evalForm (update ρ v (x0 + (lp v).M * t_star)) (sizes.getD dc.numer .zero)) := by
            rw [hnum_const (x0 + (lp v).M * t_star)]
            exact int_not_dvd_of_pos_lt (by omega) hden_gt_num
          exact hndvd_ts hdiv_ts.2
  · exact h_main_grid

/-! ## Concrete Checked Examples -/

/--
Example 1 (Riesz matrix factorization for `reshape((6, 10), (-1, 4))`):
`4 ∣ 6 * 10` with exact inferred `-1` axis `m = 15 = col0Prod [[3, 2], [5, 2]]`.
-/
example :
    listProd [4] ∣ listProd [6, 10] ∧
    col0Prod [[3, 2], [5, 2]] = listProd [6, 10] / listProd [4] ∧
    col0Prod [[3, 2], [5, 2]] = 15 := by
  have hdiv : listProd [4] ∣ listProd [6, 10] :=
    (reshape_neg1_divisible_iff_riesz [6, 10] [4] (by decide)).mpr
      ⟨[[3, 2], [5, 2]], rfl, by decide, rfl, rfl, rfl⟩
  have hq : col0Prod [[3, 2], [5, 2]] = listProd [6, 10] / listProd [4] :=
    col0_eq_quotient [6, 10] [4] (by decide) [[3, 2], [5, 2]] (by decide) rfl rfl
  exact ⟨hdiv, hq, rfl⟩

/--
Example 2 (`reshape((2, n, k), (-1, k))` with `k ≥ 1`):
`Known (2*n, k)` proved sound for ALL `n, k : Nat` from the finite deciding grid via
`reshape_neg1_oracle_known_sound`.
-/
example :
    let vN : PolyForm := .term (.cons (.var 0) .one) 1 .zero
    let vK : PolyForm := .term (.cons (.var 1) .one) 1 .zero
    let numer : PolyForm := .term (.cons (.var 0) (.cons (.var 1) .one)) 2 .zero
    let qForm : PolyForm := .term (.cons (.var 0) .one) 2 .zero
    let domain : List PolyForm := [vN, .term (.cons (.var 1) .one) 1 (.term .one (-1) .zero)]
    let sizes : List PolyForm := [numer, vK]
    ∀ ρ : Env,
      agreesDiv (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1)
        domain (.known [some qForm, some vK]) ρ := by
  intro vN vK numer qForm domain sizes
  let lp : ∀ x : Nat, LineParams ⟨[], [], []⟩ sizes domain (.known [some qForm, some vK]) x :=
    fun x =>
    { T := 1
      M := 1
      d := 2
      E := 0
      hM_pos := by decide
      h_domain_inc := by
        intro f hf
        simp only [domain, vN, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> exact ⟨by omega, trivial, trivial, trivial⟩
      h_sizes_inc := by
        intro f hf
        simp only [sizes, numer, vK, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl
        · exact ⟨by omega, trivial, ⟨trivial, trivial⟩, trivial⟩
        · exact ⟨by omega, trivial, trivial, trivial⟩
      h_claim_wf := by
        intro f hf
        simp only [claimForms, qForm, vK, List.filterMap, id_eq, List.mem_cons,
          List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> exact ⟨⟨trivial, trivial⟩, trivial⟩
      h_T_below := fun _ h => by cases h
      h_T_domain := by
        intro f hf
        simp only [domain, vN, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> decide
      h_M_sizes := by
        intro i hi
        have hi2 : i = 0 ∨ i = 1 := by simp [sizes] at hi; omega
        rcases hi2 with rfl | rfl <;> decide
      h_M_claim := by
        intro f hf
        simp only [claimForms, qForm, vK, List.filterMap, id_eq, List.mem_cons,
          List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> decide
      h_d_sizes := by
        intro _ i hi
        have hi2 : i = 0 ∨ i = 1 := by simp [sizes] at hi; omega
        rcases hi2 with rfl | rfl
        · simp [sizes, List.getD, numer, degreeForm, degreeMono, degreeAtom]
          split <;> split <;> omega
        · simp [sizes, List.getD, vK, degreeForm, degreeMono, degreeAtom]
          split <;> omega
      h_d_claim := by
        intro f hf
        simp only [claimForms, qForm, vK, List.filterMap, id_eq, List.mem_cons,
          List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl
        · simp [qForm, degreeForm, degreeMono, degreeAtom]; split <;> omega
        · simp [vK, degreeForm, degreeMono, degreeAtom]; split <;> omega
      unsettled := []
      h_settled := fun _ h => by cases h
      h_E_sum := by simp }
  exact reshape_neg1_oracle_known_sound sizes domain ⟨0, 1⟩ [] [1] 1 [] [some vK] qForm [0, 1]
    (by decide) (by decide) (fun _ h => by cases h)
    (fun i hi => by simp [List.mem_singleton] at hi; subst hi; decide)
    rfl lp
    (fun i hi => by
      simp [List.getD, List.getElem?_eq_none hi])
    (fun x hx => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> decide)
    (fun x hx => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> decide)
    (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
    (fun ρ _ hv => by
      have hk1 : 1 ≤ (ρ 1 : Int) := by
        have h := hv (.term (.cons (.var 1) .one) 1 (.term .one (-1) .zero)) (by simp [domain])
        simp [evalForm, evalMono, evalAtom] at h
        omega
      have hcond : 0 < evalForm ρ (sizes.getD 1 .zero) ∧
          evalForm ρ (sizes.getD 1 .zero) ∣ evalForm ρ (sizes.getD 0 .zero) := by
        simp only [sizes, List.getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
          Option.getD_some, numer, vK, evalForm, evalMono, evalAtom, Int.mul_one, Int.add_zero,
          Int.one_mul]
        refine ⟨by omega, ⟨2 * (ρ 0 : Int), ?_⟩⟩
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      dsimp only
      unfold reshapeNeg1Outcome
      rw [dif_pos hcond]
      refine ⟨_, rfl, rfl, fun k hk => ?_⟩
      have hk2 : k = 0 ∨ k = 1 := by simp at hk; omega
      rcases hk2 with rfl | rfl
      · simp only [List.getElem_cons_zero, List.nil_append, List.singleton_append,
          List.getD, List.getElem?_cons_zero, Option.getD_some]
        simp only [sizes, List.getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
          Option.getD_some, numer, vK, qForm, evalForm, evalMono, evalAtom, Int.mul_one,
          Int.add_zero, Int.one_mul]
        have hmul : 2 * ((ρ 0 : Int) * (ρ 1 : Int)) = (2 * (ρ 0 : Int)) * (ρ 1 : Int) := by
          rw [Int.mul_assoc]
        rw [hmul, int_mul_ediv_of_pos (by omega)]
        simp
      · simp [List.getD, sizes, vK])

/--
Example 3 (`reshape((2*n + 1,), (-1, 2))`):
`Refused ValueError` proved sound for ALL `n : Nat` via `refused_const_div_sound`
by checking only `n ∈ {0, 1}`!
-/
example :
    let numer : PolyForm := .term (.cons (.var 0) .one) 2 (.term .one 1 .zero)
    let denom : PolyForm := .term .one 2 .zero
    let sizes : List PolyForm := [numer, denom]
    let domain : List PolyForm := [.term (.cons (.var 0) .one) 1 .zero]
    ∀ ρ : Env,
      agreesDiv (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1) domain (.refused 1) ρ := by
  intro numer denom sizes domain
  let dcmp : DivCompares := ⟨⟨[], [], []⟩, [⟨0, 1⟩]⟩
  let lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused 1) x := fun _ =>
    { T := 0
      M := 2
      d := 0
      E := 0
      hM_pos := by decide
      h_domain_inc := by
        intro f hf
        simp only [domain, List.mem_singleton] at hf
        subst hf; exact ⟨by omega, trivial, trivial, trivial⟩
      h_sizes_inc := by
        intro f hf
        simp only [sizes, numer, denom, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl
        · exact ⟨by omega, trivial, trivial, trivial⟩
        · trivial
      h_claim_wf := fun _ h => by cases h
      h_T_below := fun _ h => by cases h
      h_T_domain := by
        intro f hf
        simp only [domain, List.mem_singleton] at hf
        subst hf; decide
      h_M_sizes := by
        intro i hi
        have hi2 : i = 0 ∨ i = 1 := by simp [sizes] at hi; omega
        rcases hi2 with rfl | rfl <;> decide
      h_M_claim := fun _ h => by cases h
      h_d_sizes := fun hk => by simp [isKnown] at hk
      h_d_claim := fun _ h => by cases h
      unsettled := []
      h_settled := fun _ h => by cases h
      h_E_sum := by simp }
  exact refused_const_div_sound (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1)
    dcmp sizes domain 1 [0] lp (fun _ => 2)
    (reshapeNeg1Outcome_obeysDivAssumption sizes domain ⟨0, 1⟩ [] [1] 1
      (by decide) (by decide) (fun _ h => by cases h)
      (fun i hi => by simp [List.mem_singleton] at hi; subst hi; decide))
    (fun i hi => by
      simp [List.getD, List.getElem?_eq_none hi])
    (fun dc hdc ρ => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; simp [sizes, List.getD, denom, evalForm, evalMono])
    (fun dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; decide)
    (fun _ _ dc hdc _ => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; dsimp only [lp]; decide)
    (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
    (fun ρ hρ _ => by
      have h0 : ρ 0 < 2 := hρ 0 (List.mem_singleton.mpr rfl)
      have hcases : ρ 0 = 0 ∨ ρ 0 = 1 := by omega
      rcases hcases with h | h <;>
        (dsimp only; unfold reshapeNeg1Outcome;
         have hndvd : ¬ (0 < evalForm ρ (sizes.getD 1 .zero) ∧
             evalForm ρ (sizes.getD 1 .zero) ∣ evalForm ρ (sizes.getD 0 .zero)) := by
           rintro ⟨_, ⟨k, hk⟩⟩
           simp [sizes, List.getD, numer, denom, evalForm, evalMono, evalAtom, h] at hk
           omega
         rw [dif_neg hndvd]))

/--
Example 4 (`reshape((2*n + 1,), (-1, 2*k))` with symbolic denominator):
`Refused ValueError` proved sound for ALL `n, k : Nat` via `refused_mod_obstruction_sound`
with modulus `g = 2`!
-/
example :
    let numer : PolyForm := .term (.cons (.var 0) .one) 2 (.term .one 1 .zero)
    let denom : PolyForm := .term (.cons (.var 1) .one) 2 .zero
    let sizes : List PolyForm := [numer, denom]
    let domain : List PolyForm :=
      [.term (.cons (.var 0) .one) 1 .zero, .term (.cons (.var 1) .one) 1 .zero]
    ∀ ρ : Env,
      agreesDiv (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1) domain (.refused 1) ρ := by
  intro numer denom sizes domain
  let dcmp : DivCompares := ⟨⟨[], [], []⟩, [⟨0, 1⟩]⟩
  let lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused 1) x := fun _ =>
    { T := 1
      M := 2
      d := 0
      E := 0
      hM_pos := by decide
      h_domain_inc := by
        intro f hf
        simp only [domain, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> exact ⟨by omega, trivial, trivial, trivial⟩
      h_sizes_inc := by
        intro f hf
        simp only [sizes, numer, denom, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> exact ⟨by omega, trivial, trivial, trivial⟩
      h_claim_wf := fun _ h => by cases h
      h_T_below := fun _ h => by cases h
      h_T_domain := by
        intro f hf
        simp only [domain, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> decide
      h_M_sizes := by
        intro i hi
        have hi2 : i = 0 ∨ i = 1 := by simp [sizes] at hi; omega
        rcases hi2 with rfl | rfl <;> decide
      h_M_claim := fun _ h => by cases h
      h_d_sizes := fun hk => by simp [isKnown] at hk
      h_d_claim := fun _ h => by cases h
      unsettled := []
      h_settled := fun _ h => by cases h
      h_E_sum := by simp }
  exact refused_mod_obstruction_sound (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1)
    dcmp sizes domain 1 [0, 1] lp (fun _ => 2)
    (reshapeNeg1Outcome_obeysDivAssumption sizes domain ⟨0, 1⟩ [] [1] 1
      (by decide) (by decide) (fun _ h => by cases h)
      (fun i hi => by simp [List.mem_singleton] at hi; subst hi; decide))
    (fun i hi => by
      simp [List.getD, List.getElem?_eq_none hi])
    (fun dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; exact ⟨by decide, by decide⟩)
    (fun _ _ => by dsimp only; decide)
    (fun _ _ dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; dsimp only [lp]; decide)
    (fun _ _ dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; dsimp only [lp]; decide)
    (fun _ _ dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; dsimp only [lp]; decide)
    (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
    (fun ρ hρ _ dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq
      have h0 : ρ 0 < 3 := hρ 0 (by decide)
      have h1 : ρ 1 < 3 := hρ 1 (by decide)
      have hc0 : ρ 0 = 0 ∨ ρ 0 = 1 ∨ ρ 0 = 2 := by omega
      have hc1 : ρ 1 = 0 ∨ ρ 1 = 1 ∨ ρ 1 = 2 := by omega
      rcases hc0 with h0 | h0 | h0 <;> rcases hc1 with h1 | h1 | h1 <;>
        (simp only [sizes, List.getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
           Option.getD_some, numer, denom, evalForm, evalMono, evalAtom, h0, h1, Int.mul_one,
           Int.add_zero];
         constructor
         · first | exact ⟨0, rfl⟩ | exact ⟨1, rfl⟩ | exact ⟨2, rfl⟩
         · rintro ⟨k, hk⟩; omega))
    (fun ρ hρ _ => by
      have h0 : ρ 0 < 3 := hρ 0 (by decide)
      have h1 : ρ 1 < 3 := hρ 1 (by decide)
      have hc0 : ρ 0 = 0 ∨ ρ 0 = 1 ∨ ρ 0 = 2 := by omega
      have hc1 : ρ 1 = 0 ∨ ρ 1 = 1 ∨ ρ 1 = 2 := by omega
      rcases hc0 with h0 | h0 | h0 <;> rcases hc1 with h1 | h1 | h1 <;>
        (dsimp only; unfold reshapeNeg1Outcome;
         have hndvd : ¬ (0 < evalForm ρ (sizes.getD 1 .zero) ∧
             evalForm ρ (sizes.getD 1 .zero) ∣ evalForm ρ (sizes.getD 0 .zero)) := by
           rintro ⟨hpos, ⟨k, hk⟩⟩
           simp [sizes, List.getD, numer, denom, evalForm, evalMono, evalAtom, h0, h1] at hpos hk
           try omega
         rw [dif_neg hndvd]))

/--
Example 5 (zero-denominator boundary and remainder characterization):
- `reshape((0, 3), (-1, 0))` hits the ambiguous zero-volume branch (`∀ m, 0 = m * 0`);
- `reshape((5,), (-1, 0))` hits the mismatched nonzero-volume branch (`∀ m, 5 ≠ m * 0`);
- `reshape((15,), (-1, 4))` fails divisibility with exact remainder `15 = 3 * 4 + 3` (`0 < 3 < 4`).
-/
example :
    (listProd [0] = 0 ∧ (0 ∈ [0] ∧ listProd [0, 3] = 0 ∧ ∀ m : Nat, listProd [0, 3] = listProd (m :: [0]))) ∧
    (listProd [0] = 0 ∧ (0 ∈ [0] ∧ 0 < listProd [5] ∧ ∀ m : Nat, listProd [5] ≠ listProd (m :: [0]))) ∧
    (¬ (listProd [4] ∣ listProd [15])) := by
  refine ⟨⟨rfl, by decide, rfl, fun m => by simp [listProd]⟩,
    ⟨rfl, by decide, by decide, fun m => by simp [listProd]⟩, ?_⟩
  exact (reshape_neg1_not_divisible_iff_rem [15] [4] (by decide)).mpr
    ⟨3, 3, rfl, by decide, by decide⟩

/--
Example 6 (`reshape((), (-1, k))` with `k ≥ 2` via `refused_symbolic_div_sound`):
for scalar numerator `xs = []` (`prodVarsForm [] = 1`), symbolic denominator `ys = [0]` (`k`),
domain `k - 2 ≥ 0` (`k ≥ 2`), and the model `reshapeNeg1Outcome` as the oracle:
on the divisible locus `k ∣ 1`, `rieszSubst [] [1, 0] 2` substitutes `k ↦ 1`, making `k - 2 = -1 < 0`
(vacuously valid everywhere on the Riesz grid), and checking the finite main grid `k < 3` proves
`Refused ValueError` for ALL `k : Nat`.
-/
example :
    let sizes : List PolyForm := [prodVarsForm [], prodVarsForm [0]]
    let domain : List PolyForm := [.term (.cons (.var 0) .one) 1 (.term .one (-2) .zero)]
    ∀ ρ : Env,
      agreesDiv (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1) domain (.refused 1) ρ := by
  intro sizes domain
  let dcmp : DivCompares := ⟨⟨[], [], []⟩, [⟨0, 1⟩]⟩
  let lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused 1) x := fun _ =>
    { T := 2
      M := 1
      d := 0
      E := 0
      hM_pos := by decide
      h_domain_inc := by
        intro f hf
        simp only [domain, List.mem_singleton] at hf
        subst hf
        exact ⟨by omega, trivial, trivial, trivial⟩
      h_sizes_inc := by
        intro f hf
        simp only [sizes, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> exact increasing_prodVarsForm _
      h_claim_wf := fun _ h => by cases h
      h_T_below := fun _ h => by cases h
      h_T_domain := by
        intro f hf
        simp only [domain, List.mem_singleton] at hf
        subst hf
        decide
      h_M_sizes := by
        intro i hi
        have hi2 : i = 0 ∨ i = 1 := by simp [sizes] at hi; omega
        rcases hi2 with rfl | rfl <;> decide
      h_M_claim := fun _ h => by cases h
      h_d_sizes := fun hk => by simp [isKnown] at hk
      h_d_claim := fun _ h => by cases h
      unsettled := []
      h_settled := fun _ h => by cases h
      h_E_sum := by simp }
  let rdb : ∀ x : Nat, RieszDivRefusedBounds dcmp sizes domain ⟨0, 1⟩ [] [0] 1 x := fun _ =>
    { T := 2
      M := 1
      d := 0
      E := 0
      hM_pos := by decide
      h_T_below := fun _ h => by cases h
      h_T_denom := by decide
      h_T_domain := by
        intro f hf
        simp only [domain, List.map_cons, List.map_nil, List.mem_singleton] at hf
        subst hf
        decide
      h_M_sizes := by
        intro i hi
        have hi2 : i = 0 ∨ i = 1 := by simp [sizes] at hi; omega
        rcases hi2 with rfl | rfl <;> decide
      unsettled := []
      h_settled := fun _ h => by cases h
      h_E_sum := by simp }
  let B : Nat → Nat := fun _ => 3
  exact refused_symbolic_div_sound (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1)
    dcmp sizes domain 1 ⟨0, 1⟩ [] [0] [] [] 1
    rfl (by decide) rfl rfl (by decide)
    (fun _ hx => by cases hx)
    (fun y hy => by simp at hy; subst hy; decide)
    lp
    (fun _ _ => by dsimp only [lp]; decide)
    rdb
    (reshapeNeg1Outcome_obeysDivAssumption sizes domain ⟨0, 1⟩ [] [1] 1
      (by decide) (by decide) (fun _ h => by cases h)
      (fun i hi => by simp [List.mem_singleton] at hi; subst hi; decide))
    (fun i hi => by simp [List.getD, List.getElem?_eq_none hi])
    (fun ρ1 ρ2 h12 => by
      have h0 : ρ1 0 = ρ2 0 := h12 0 (by decide)
      unfold reshapeNeg1Outcome
      simp [sizes, List.getD, prodVarsForm, evalForm, evalMono, evalAtom, h0])
    (fun f hf => by
      simp only [domain, List.mem_singleton] at hf
      subst hf
      exact ⟨⟨by change 0 < 1; decide, trivial⟩, ⟨trivial, trivial⟩⟩)
    (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
    (fun τ _ hv => by
      have hdom := hv _ (List.mem_map.mpr ⟨_, List.mem_singleton.mpr rfl, rfl⟩)
      rw [evalForm_substMonoForm _ (rieszSubst_validMono [] [1, 0] 2)] at hdom
      have h0 : rieszSubst [] [1, 0] 2 0 = .one := rfl
      simp [evalForm, evalMono, evalAtom, pullEnv, h0] at hdom)
    (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
    B
    (fun _ hx => by cases hx)
    (fun _ hw => by cases hw)
    (fun y hy => by simp at hy; subst hy; dsimp only [lp, B, listProd]; decide)
    (fun ρ hρ hv => by
      have h0 : ρ 0 < 3 := hρ 0 (by decide)
      have hge : 0 ≤ evalForm ρ (.term (.cons (.var 0) .one) 1 (.term .one (-2) .zero)) :=
        hv _ (List.mem_singleton.mpr rfl)
      simp [evalForm, evalMono, evalAtom] at hge
      have heq2 : ρ 0 = 2 := by omega
      dsimp only
      unfold reshapeNeg1Outcome
      have hndvd : ¬ (0 < evalForm ρ (sizes.getD 1 .zero) ∧
          evalForm ρ (sizes.getD 1 .zero) ∣ evalForm ρ (sizes.getD 0 .zero)) := by
        rintro ⟨_, ⟨k, hk⟩⟩
        simp [sizes, List.getD, prodVarsForm, evalForm, evalMono, evalAtom, heq2] at hk
        omega
      rw [dif_neg hndvd])

/--
Example 7 (size-bound refusal via `refused_size_bound_sound`):
`reshape((n,), (-1, 2*n))` is `Refused ValueError` for ALL `n : Nat` because at `n = 0` the
denominator is `0`, and for `n ≥ 1` we have `0 < n < 2*n` (with increasing difference `2*n - n = n`).
-/
example :
    let numer : PolyForm := .term (.cons (.var 0) .one) 1 .zero
    let denom : PolyForm := .term (.cons (.var 0) .one) 2 .zero
    let sizes : List PolyForm := [numer, denom]
    let domain : List PolyForm := [numer]
    ∀ ρ : Env,
      agreesDiv (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1) domain (.refused 1) ρ := by
  intro numer denom sizes domain
  let dcmp : DivCompares := ⟨⟨[], [], []⟩, [⟨0, 1⟩]⟩
  let lp : ∀ x : Nat, LineParams dcmp.base sizes domain (.refused 1) x := fun _ =>
    { T := 1
      M := 1
      d := 0
      E := 0
      hM_pos := by decide
      h_domain_inc := by
        intro f hf
        simp only [domain, List.mem_singleton] at hf
        subst hf; exact ⟨by omega, trivial, trivial, trivial⟩
      h_sizes_inc := by
        intro f hf
        simp only [sizes, numer, denom, List.mem_cons, List.not_mem_nil, or_false] at hf
        rcases hf with rfl | rfl <;> exact ⟨by omega, trivial, trivial, trivial⟩
      h_claim_wf := fun _ h => by cases h
      h_T_below := fun _ h => by cases h
      h_T_domain := by
        intro f hf
        simp only [domain, List.mem_singleton] at hf
        subst hf; decide
      h_M_sizes := by
        intro i hi
        have hi2 : i = 0 ∨ i = 1 := by simp [sizes] at hi; omega
        rcases hi2 with rfl | rfl <;> decide
      h_M_claim := fun _ h => by cases h
      h_d_sizes := fun hk => by simp [isKnown] at hk
      h_d_claim := fun _ h => by cases h
      unsettled := []
      h_settled := fun _ h => by cases h
      h_E_sum := by simp }
  exact refused_size_bound_sound (reshapeNeg1Outcome sizes ⟨0, 1⟩ [] [1] 1)
    dcmp sizes domain 1 [0] lp (fun _ => numer)
    (reshapeNeg1Outcome_obeysDivAssumption sizes domain ⟨0, 1⟩ [] [1] 1
      (by decide) (by decide) (fun _ h => by cases h)
      (fun i hi => by simp [List.mem_singleton] at hi; subst hi; decide))
    (fun i hi => by simp [List.getD, List.getElem?_eq_none hi])
    (fun dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; exact ⟨by decide, by decide⟩)
    (fun _ _ => ⟨by omega, trivial, trivial, trivial⟩)
    (fun dc hdc ρ => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq
      simp [sizes, List.getD, numer, denom, evalForm, evalMono, evalAtom]
      omega)
    (fun _ _ dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; dsimp only [lp]; decide)
    (fun _ _ dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq; dsimp only [lp]; decide)
    (fun _ _ _ _ => by dsimp only [lp]; decide)
    (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
    (fun ρ hρ _ dc hdc => by
      have heq : dc = ⟨0, 1⟩ := List.mem_singleton.mp hdc
      subst heq
      have h0 : ρ 0 < 2 := hρ 0 (List.mem_singleton.mpr rfl)
      have hc : ρ 0 = 0 ∨ ρ 0 = 1 := by omega
      rcases hc with h | h
      · left; simp [sizes, List.getD, denom, evalForm, evalMono, evalAtom, h]
      · right; simp [sizes, List.getD, numer, evalForm, evalMono, evalAtom, h])
    (fun ρ hρ _ => by
      have h0 : ρ 0 < 2 := hρ 0 (List.mem_singleton.mpr rfl)
      have hc : ρ 0 = 0 ∨ ρ 0 = 1 := by omega
      rcases hc with h | h <;>
        (dsimp only; unfold reshapeNeg1Outcome;
         have hndvd : ¬ (0 < evalForm ρ (sizes.getD 1 .zero) ∧
             evalForm ρ (sizes.getD 1 .zero) ∣ evalForm ρ (sizes.getD 0 .zero)) := by
           rintro ⟨hpos, ⟨k, hk⟩⟩
           simp [sizes, List.getD, numer, denom, evalForm, evalMono, evalAtom, h] at hpos hk
           try omega
         rw [dif_neg hndvd]))

end ShaperulesProofs.ReshapeDivisibility

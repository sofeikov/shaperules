import ShaperulesProofs.Deciding

/-!
# Riesz Refinement and Multiplicative Parametrization for Deciding Sets

Formalizes Theorem 3 of `experimental/tensor_nia/problem-statement.md` in pure Lean 4 `Init`
(zero Mathlib dependency) and connects it directly to `ShaperulesProofs.Deciding`:

- **Pure multiplicative Riesz / Schreier refinement:**
  - `riesz_2x2_pos` and `riesz_2x2_nat`: exact `2 x 2` factorization of `a * b = c * d` using
    only `Nat.gcd` and `Nat.mul_div_cancel'` (directly covering multiplicative `broadcast`).
  - `riesz_refinement_pos`: for all positive `xs, ys : List Nat`, `listProd xs = listProd ys`
    iff there exists a strictly positive `xs.length x ys.length` matrix `M` whose row products
    equal `xs` and whose column products equal `ys`.
  - `riesz_refinement_nat`: unconditional extension to all of `Nat` (including zeros and empty
    lists), so a single `p x q` matrix substitution covers both positive and zero solutions.
  - `prod_eq_zero_iff_exists_pair_zero`: zero-locus hyperplane decomposition
    `listProd xs = 0 ∧ listProd ys = 0 ↔ ∃ x ∈ xs, ∃ y ∈ ys, x = 0 ∧ y = 0`.
- **Deciding-set pullback bridge (`ShaperulesProofs.Deciding`):**
  - Monomial substitution `substMonoForm` on `PolyForm`, proved to preserve `evalForm`
    (via `pullEnv`), `validMono`, `allNonnegForm`, `increasing`, `wfForm`, `isValid`,
    `samePiece`, `ObeysAssumption`, and `agrees`.
  - `rieszSubst`: canonical `p x q` variable-product substitution for disjoint distinct lists
    `xs`, `ys` below `base`, proved to turn `prodVarsForm xs = prodVarsForm ys` into an
    algebraic identity (`rieszSubst_settles_prod`) and to surject onto every assignment
    satisfying `listProd (xs.map ρ) = listProd (ys.map ρ)` (`rieszSubst_surjective`).
  - `riesz_zero_set_sound` and `deciding_set_sound_with_riesz`: end-to-end soundness lifting
    `Deciding.deciding_set_sound` to questions with one unsettled disjoint-variable multiplicative
    equality `prodVarsForm xs = prodVarsForm ys` where a single `Known` or `Refused` answer holds
    at every size (for example, `broadcast((a*b, 2), (c*d, 3))`, where another axis forces refusal).
    Plain `reshape((a, b), (c, d))` with distinct variable names has no single `Known` or `Refused`
    answer valid everywhere and needs a separate by-cases theorem using `riesz_zero_set_sound` on
    the equality locus and off-equality grid points for refusal.
-/

namespace ShaperulesProofs.RieszRefinement

open ShaperulesProofs.Deciding

/-! ## List products and matrix row/column products -/

/-- Product of a list of natural numbers (empty product is `1`). -/
def listProd : List Nat → Nat
  | [] => 1
  | x :: xs => x * listProd xs

/-- Componentwise product of two lists of natural numbers. -/
def mulZip : List Nat → List Nat → List Nat
  | a :: as, b :: bs => (a * b) :: mulZip as bs
  | _, _ => []

/-- Row products of a matrix represented as a list of rows. -/
def rowProds (M : List (List Nat)) : List Nat :=
  M.map listProd

/-- Column products of a matrix with `q` columns (empty matrix has column products `[1, ..., 1]`). -/
def colProds (q : Nat) : List (List Nat) → List Nat
  | [] => List.replicate q 1
  | r :: rs => mulZip r (colProds q rs)

@[simp] theorem listProd_nil : listProd [] = 1 := rfl

@[simp] theorem listProd_cons (x : Nat) (xs : List Nat) :
    listProd (x :: xs) = x * listProd xs := rfl

theorem listProd_append (xs ys : List Nat) :
    listProd (xs ++ ys) = listProd xs * listProd ys := by
  induction xs with
  | nil => simp [listProd]
  | cons x xs ih =>
    simp [listProd, ih, Nat.mul_assoc]

theorem listProd_replicate_one (n : Nat) : listProd (List.replicate n 1) = 1 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [List.replicate, listProd, ih]

theorem listProd_eq_zero_iff (xs : List Nat) : listProd xs = 0 ↔ 0 ∈ xs := by
  induction xs with
  | nil => simp [listProd]
  | cons x xs ih =>
    simp only [listProd, Nat.mul_eq_zero, List.mem_cons, ih]
    constructor
    · intro h
      cases h with
      | inl hx => exact Or.inl hx.symm
      | inr hxs => exact Or.inr hxs
    · intro h
      cases h with
      | inl hx => exact Or.inl hx.symm
      | inr hxs => exact Or.inr hxs

theorem listProd_pos_iff (xs : List Nat) : 0 < listProd xs ↔ ∀ x ∈ xs, 0 < x := by
  induction xs with
  | nil => simp [listProd]
  | cons x xs ih =>
    simp only [listProd, List.mem_cons]
    constructor
    · intro hpos y hy
      have hx : 0 < x := Nat.pos_of_mul_pos_right hpos
      have hxs : 0 < listProd xs := Nat.pos_of_mul_pos_left hpos
      cases hy with
      | inl heq => subst heq; exact hx
      | inr hmem => exact ih.mp hxs y hmem
    · intro hall
      exact Nat.mul_pos (hall x (Or.inl rfl)) (ih.mpr (fun y hy => hall y (Or.inr hy)))

private theorem nat_mul_eq_one {a b : Nat} (h : a * b = 1) : a = 1 ∧ b = 1 := by
  cases a with
  | zero => simp at h
  | succ a' =>
    cases a' with
    | zero => simp at h; exact ⟨rfl, h⟩
    | succ a'' =>
      cases b with
      | zero => simp at h
      | succ b' =>
        simp [Nat.succ_mul, Nat.mul_succ] at h
        omega

theorem eq_replicate_one_of_listProd_eq_one (xs : List Nat) (h : listProd xs = 1) :
    xs = List.replicate xs.length 1 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [listProd] at h
    have ⟨hx, hxs⟩ := nat_mul_eq_one h
    rw [hx]
    change 1 :: xs = 1 :: List.replicate xs.length 1
    exact congrArg (1 :: ·) (ih hxs)

/-- Zero-locus hyperplane decomposition: two products are both zero iff some pair of factors is zero. -/
theorem prod_eq_zero_iff_exists_pair_zero (xs ys : List Nat) :
    (listProd xs = 0 ∧ listProd ys = 0) ↔ ∃ x ∈ xs, ∃ y ∈ ys, x = 0 ∧ y = 0 := by
  rw [listProd_eq_zero_iff, listProd_eq_zero_iff]
  constructor
  · rintro ⟨hx, hy⟩
    exact ⟨0, hx, 0, hy, rfl, rfl⟩
  · rintro ⟨x, hx, y, hy, rfl, rfl⟩
    exact ⟨hx, hy⟩

theorem mulZip_length {xs ys : List Nat} (h : xs.length = ys.length) :
    (mulZip xs ys).length = xs.length := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp [mulZip, ih h]

theorem mulZip_replicate_one_right (xs : List Nat) :
    mulZip xs (List.replicate xs.length 1) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.replicate, mulZip, ih]

theorem mulZip_replicate_one_left (xs : List Nat) :
    mulZip (List.replicate xs.length 1) xs = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.replicate, mulZip, ih]

theorem mulZip_assoc (xs ys zs : List Nat) :
    mulZip (mulZip xs ys) zs = mulZip xs (mulZip ys zs) := by
  induction xs generalizing ys zs with
  | nil => simp [mulZip]
  | cons x xs ih =>
    cases ys with
    | nil => simp [mulZip]
    | cons y ys =>
      cases zs with
      | nil => simp [mulZip]
      | cons z zs => simp [mulZip, Nat.mul_assoc, ih]

theorem mulZip_append {a1 a2 b1 b2 : List Nat} (h : a1.length = b1.length) :
    mulZip (a1 ++ a2) (b1 ++ b2) = mulZip a1 b1 ++ mulZip a2 b2 := by
  induction a1 generalizing b1 with
  | nil =>
    cases b1 with
    | nil => rfl
    | cons _ _ => simp at h
  | cons a as ih =>
    cases b1 with
    | nil => simp at h
    | cons b bs =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp [mulZip, ih h]

theorem listProd_mulZip {xs ys : List Nat} (h : xs.length = ys.length) :
    listProd (mulZip xs ys) = listProd xs * listProd ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp only [mulZip, listProd, ih h]
      calc
        x * y * (listProd xs * listProd ys)
            = x * (y * (listProd xs * listProd ys)) := Nat.mul_assoc _ _ _
        _ = x * (listProd xs * (y * listProd ys)) := by rw [Nat.mul_left_comm y]
        _ = x * listProd xs * (y * listProd ys) := (Nat.mul_assoc _ _ _).symm

theorem colProds_length (q : Nat) (M : List (List Nat)) (h : ∀ r ∈ M, r.length = q) :
    (colProds q M).length = q := by
  induction M with
  | nil => simp [colProds]
  | cons r rs ih =>
    have hr : r.length = q := h r (List.mem_cons_self _ _)
    have hrs : (colProds q rs).length = q := ih (fun r' hr' => h r' (List.mem_cons_of_mem _ hr'))
    simp only [colProds]
    rw [mulZip_length (hr.trans hrs.symm), hr]

theorem colProds_append (q : Nat) (A B : List (List Nat))
    (hA : ∀ r ∈ A, r.length = q) (hB : ∀ r ∈ B, r.length = q) :
    colProds q (A ++ B) = mulZip (colProds q A) (colProds q B) := by
  induction A with
  | nil =>
    simp only [List.nil_append, colProds]
    have hlen : (colProds q B).length = q := colProds_length q B hB
    have hmul := mulZip_replicate_one_left (colProds q B)
    rw [hlen] at hmul
    exact hmul.symm
  | cons r rs ih =>
    have hrs : ∀ r' ∈ rs, r'.length = q := fun r' hr' => hA r' (List.mem_cons_of_mem _ hr')
    change mulZip r (colProds q (rs ++ B)) = mulZip (mulZip r (colProds q rs)) (colProds q B)
    rw [ih hrs, mulZip_assoc]

/-- Fubini's theorem for finite matrix products: product of row products equals product of column products. -/
theorem listProd_rowProds_eq_listProd_colProds (q : Nat) (M : List (List Nat))
    (h : ∀ r ∈ M, r.length = q) :
    listProd (rowProds M) = listProd (colProds q M) := by
  induction M with
  | nil => simp [rowProds, colProds, listProd_replicate_one]
  | cons r rs ih =>
    have hr : r.length = q := h r (List.mem_cons_self _ _)
    have hrs : ∀ r' ∈ rs, r'.length = q := fun r' hr' => h r' (List.mem_cons_of_mem _ hr')
    have hclen : (colProds q rs).length = q := colProds_length q rs hrs
    simp only [rowProds, List.map_cons, listProd_cons, colProds]
    rw [listProd_mulZip (hr.trans hclen.symm), ← ih hrs]
    rfl

/-! ## Elementary `Nat.gcd` Lemmas and `2 x 2` Riesz Refinement -/

theorem gcd_div_gcd_eq_one {a c : Nat} (hg : 0 < Nat.gcd a c) :
    Nat.gcd (a / Nat.gcd a c) (c / Nat.gcd a c) = 1 := by
  let g := Nat.gcd a c
  let k := Nat.gcd (a / g) (c / g)
  have hka : k ∣ a / g := Nat.gcd_dvd_left _ _
  have hkc : k ∣ c / g := Nat.gcd_dvd_right _ _
  have hga : g * (a / g) = a := Nat.mul_div_cancel' (Nat.gcd_dvd_left a c)
  have hgc : g * (c / g) = c := Nat.mul_div_cancel' (Nat.gcd_dvd_right a c)
  have hgk_a : g * k ∣ a := by
    rw [← hga]
    exact Nat.mul_dvd_mul_left g hka
  have hgk_c : g * k ∣ c := by
    rw [← hgc]
    exact Nat.mul_dvd_mul_left g hkc
  have hgk_g : g * k ∣ g := Nat.dvd_gcd hgk_a hgk_c
  obtain ⟨t, ht⟩ := hgk_g
  have hkt : k * t = 1 := by
    apply Nat.eq_of_mul_eq_mul_left hg
    rw [Nat.mul_one, ← Nat.mul_assoc]
    exact ht.symm
  exact (nat_mul_eq_one hkt).1

theorem dvd_of_gcd_eq_one_of_dvd_mul_left {c a b : Nat}
    (hcop : Nat.gcd a c = 1) (hdvd : c ∣ a * b) : c ∣ b := by
  have h1 : c ∣ Nat.gcd (a * b) (c * b) := Nat.dvd_gcd hdvd (Nat.dvd_mul_right c b)
  rw [Nat.gcd_mul_right, hcop, Nat.one_mul] at h1
  exact h1

/--
`2 x 2` Riesz / Schreier refinement over `Nat_{>0}`:
if `a * b = c * d` with `a, b, c, d > 0`, there exist `m00, m01, m10, m11 > 0`
such that `m00 * m01 = a`, `m10 * m11 = b`, `m00 * m10 = c`, and `m01 * m11 = d`.
-/
theorem riesz_2x2_pos {a b c d : Nat}
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (_hd : 0 < d)
    (heq : a * b = c * d) :
    ∃ m00 m01 m10 m11 : Nat,
      0 < m00 ∧ 0 < m01 ∧ 0 < m10 ∧ 0 < m11 ∧
      m00 * m01 = a ∧ m10 * m11 = b ∧ m00 * m10 = c ∧ m01 * m11 = d := by
  let g := Nat.gcd a c
  have hg : 0 < g := Nat.gcd_pos_of_pos_left c ha
  let a' := a / g
  let c' := c / g
  have hga : g * a' = a := Nat.mul_div_cancel' (Nat.gcd_dvd_left a c)
  have hgc : g * c' = c := Nat.mul_div_cancel' (Nat.gcd_dvd_right a c)
  have ha' : 0 < a' := Nat.pos_of_mul_pos_left (hga.symm ▸ ha)
  have hc' : 0 < c' := Nat.pos_of_mul_pos_left (hgc.symm ▸ hc)
  have hcop : Nat.gcd a' c' = 1 := gcd_div_gcd_eq_one hg
  have hred : a' * b = c' * d := by
    apply Nat.eq_of_mul_eq_mul_left hg
    rw [← Nat.mul_assoc, hga, ← Nat.mul_assoc, hgc]
    exact heq
  have hc'_dvd_b : c' ∣ b := dvd_of_gcd_eq_one_of_dvd_mul_left hcop ⟨d, hred⟩
  let m11 := b / c'
  have hm10_m11 : c' * m11 = b := Nat.mul_div_cancel' hc'_dvd_b
  have hm11 : 0 < m11 := Nat.pos_of_mul_pos_left (hm10_m11.symm ▸ hb)
  have hm01_m11 : a' * m11 = d := by
    apply Nat.eq_of_mul_eq_mul_left hc'
    calc
      c' * (a' * m11) = a' * (c' * m11) := Nat.mul_left_comm _ _ _
      _ = a' * b := by rw [hm10_m11]
      _ = c' * d := hred
  exact ⟨g, a', c', m11, hg, ha', hc', hm11, hga, hm10_m11, hgc, hm01_m11⟩

/--
`2 x 2` Riesz refinement over all of `Nat` (including zero values):
`a * b = c * d` iff there exist `m00, m01, m10, m11 : Nat` with
`m00 * m01 = a`, `m10 * m11 = b`, `m00 * m10 = c`, and `m01 * m11 = d`.
-/
theorem riesz_2x2_nat (a b c d : Nat) :
    a * b = c * d ↔
      ∃ m00 m01 m10 m11 : Nat,
        m00 * m01 = a ∧ m10 * m11 = b ∧ m00 * m10 = c ∧ m01 * m11 = d := by
  constructor
  · intro heq
    by_cases ha : a = 0
    · subst ha
      simp only [Nat.zero_mul] at heq
      cases Nat.mul_eq_zero.mp heq.symm with
      | inl hc =>
        subst hc
        exact ⟨0, d, b, 1, by simp, by simp, by simp, by simp⟩
      | inr hd =>
        subst hd
        exact ⟨c, 0, 1, b, by simp, by simp, by simp, by simp⟩
    · by_cases hb : b = 0
      · subst hb
        simp only [Nat.mul_zero] at heq
        cases Nat.mul_eq_zero.mp heq.symm with
        | inl hc =>
          subst hc
          exact ⟨a, 1, 0, d, by simp, by simp, by simp, by simp⟩
        | inr hd =>
          subst hd
          exact ⟨1, a, c, 0, by simp, by simp, by simp, by simp⟩
      · have hap : 0 < a := Nat.pos_of_ne_zero ha
        have hbp : 0 < b := Nat.pos_of_ne_zero hb
        have hcdp : 0 < c * d := heq ▸ Nat.mul_pos hap hbp
        have hcp : 0 < c := Nat.pos_of_mul_pos_right hcdp
        have hdp : 0 < d := Nat.pos_of_mul_pos_left hcdp
        obtain ⟨m00, m01, m10, m11, _, _, _, _, h1, h2, h3, h4⟩ :=
          riesz_2x2_pos hap hbp hcp hdp heq
        exact ⟨m00, m01, m10, m11, h1, h2, h3, h4⟩
  · rintro ⟨m00, m01, m10, m11, rfl, rfl, rfl, rfl⟩
    calc
      m00 * m01 * (m10 * m11) = m00 * (m01 * (m10 * m11)) := Nat.mul_assoc _ _ _
      _ = m00 * (m10 * (m01 * m11)) := by rw [Nat.mul_left_comm m01]
      _ = m00 * m10 * (m01 * m11) := (Nat.mul_assoc _ _ _).symm

/-! ## General `p x q` Riesz Refinement over `Nat_{>0}` and `Nat` -/

/-- `2 x q` positive row-splitting helper proved by induction on `ys`. -/
theorem riesz_two_rows_pos (ys : List Nat) (hys : ∀ y ∈ ys, 0 < y) :
    ∀ a b : Nat, 0 < a → 0 < b → a * b = listProd ys →
      ∃ u v : List Nat,
        u.length = ys.length ∧ v.length = ys.length ∧
        (∀ x ∈ u, 0 < x) ∧ (∀ x ∈ v, 0 < x) ∧
        listProd u = a ∧ listProd v = b ∧ mulZip u v = ys := by
  induction ys with
  | nil =>
    intro a b _ _ heq
    simp only [listProd_nil] at heq
    exact ⟨[], [], rfl, rfl, by simp, by simp, (nat_mul_eq_one heq).1.symm,
      (nat_mul_eq_one heq).2.symm, rfl⟩
  | cons y ys' ih =>
    intro a b ha hb heq
    have hy : 0 < y := hys y (List.mem_cons_self _ _)
    have hys' : ∀ z ∈ ys', 0 < z := fun z hz => hys z (List.mem_cons_of_mem _ hz)
    have hprod' : 0 < listProd ys' := (listProd_pos_iff ys').mpr hys'
    simp only [listProd_cons] at heq
    obtain ⟨m00, m01, m10, m11, hm00, hm01, hm10, hm11, ha_eq, hb_eq, hy_eq, hrest_eq⟩ :=
      riesz_2x2_pos ha hb hy hprod' heq
    obtain ⟨u', v', hu_len, hv_len, hu_pos, hv_pos, hu_prod, hv_prod, huv_zip⟩ :=
      ih hys' m01 m11 hm01 hm11 hrest_eq
    refine ⟨m00 :: u', m10 :: v', by simp [hu_len], by simp [hv_len], ?_, ?_, ?_, ?_, ?_⟩
    · intro z hz
      cases List.mem_cons.mp hz with
      | inl h => subst h; exact hm00
      | inr h => exact hu_pos z h
    · intro z hz
      cases List.mem_cons.mp hz with
      | inl h => subst h; exact hm10
      | inr h => exact hv_pos z h
    · simp [listProd_cons, hu_prod, ha_eq]
    · simp [listProd_cons, hv_prod, hb_eq]
    · simp [mulZip, hy_eq, huv_zip]

/--
Theorem 3 (Riesz / Schreier refinement over `Nat_{>0}`):
for positive lists `xs, ys : List Nat`, `listProd xs = listProd ys` holds if and only if
there exists an `xs.length x ys.length` matrix `M` of strictly positive integers whose
row products equal `xs` and whose column products equal `ys`.
-/
theorem riesz_refinement_pos (xs ys : List Nat)
    (hxs : ∀ x ∈ xs, 0 < x) (hys : ∀ y ∈ ys, 0 < y) :
    listProd xs = listProd ys ↔
      ∃ M : List (List Nat),
        M.length = xs.length ∧
        (∀ r ∈ M, r.length = ys.length ∧ ∀ m ∈ r, 0 < m) ∧
        rowProds M = xs ∧
        colProds ys.length M = ys := by
  constructor
  · intro heq
    induction xs generalizing ys with
    | nil =>
      simp only [listProd_nil] at heq
      refine ⟨[], rfl, by simp, rfl, ?_⟩
      simp only [colProds]
      exact (eq_replicate_one_of_listProd_eq_one ys heq.symm).symm
    | cons x xs' ih =>
      have hx : 0 < x := hxs x (List.mem_cons_self _ _)
      have hxs' : ∀ z ∈ xs', 0 < z := fun z hz => hxs z (List.mem_cons_of_mem _ hz)
      have hprod' : 0 < listProd xs' := (listProd_pos_iff xs').mpr hxs'
      simp only [listProd_cons] at heq
      obtain ⟨u, v, hu_len, hv_len, hu_pos, hv_pos, hu_prod, hv_prod, huv_zip⟩ :=
        riesz_two_rows_pos ys hys x (listProd xs') hx hprod' heq
      obtain ⟨M', hM'_len, hM'_rows, hM'_rowp, hM'_colp⟩ := ih v hxs' hv_pos hv_prod.symm
      refine ⟨u :: M', by simp [hM'_len], ?_, ?_, ?_⟩
      · intro r hr
        cases List.mem_cons.mp hr with
        | inl h => subst h; exact ⟨hu_len, hu_pos⟩
        | inr h =>
          have hrow := hM'_rows r h
          exact ⟨hrow.1.trans hv_len, hrow.2⟩
      · change listProd u :: rowProds M' = x :: xs'
        rw [hu_prod, hM'_rowp]
      · simp only [colProds]
        rw [← hv_len, hM'_colp, huv_zip]
  · rintro ⟨M, _, hrows, hrowp, hcolp⟩
    rw [← hrowp, ← hcolp]
    exact listProd_rowProds_eq_listProd_colProds ys.length M (fun r hr => (hrows r hr).1)

/-- Row with a single value `x` at column `k` and `1` everywhere else (`k + 1 + m` columns). -/
private def singleAt (k m x : Nat) : List Nat :=
  List.replicate k 1 ++ x :: List.replicate m 1

private theorem singleAt_length (k m x : Nat) : (singleAt k m x).length = k + 1 + m := by
  simp [singleAt]
  omega

private theorem listProd_singleAt (k m x : Nat) : listProd (singleAt k m x) = x := by
  simp [singleAt, listProd_append, listProd_replicate_one]

private theorem mulZip_singleAt (k m x y : Nat) :
    mulZip (singleAt k m x) (singleAt k m y) = singleAt k m (x * y) := by
  unfold singleAt
  rw [mulZip_append (by simp)]
  have h1 : mulZip (List.replicate k 1) (List.replicate k 1) = List.replicate k 1 := by
    have := mulZip_replicate_one_right (List.replicate k 1)
    simpa using this
  have h2 : mulZip (List.replicate m 1) (List.replicate m 1) = List.replicate m 1 := by
    have := mulZip_replicate_one_right (List.replicate m 1)
    simpa using this
  simp [mulZip, h1, h2]

private theorem replicate_add (k n : Nat) (v : Nat) :
    List.replicate (k + n) v = List.replicate k v ++ List.replicate n v := by
  induction k with
  | zero => simp [List.replicate]
  | succ k ih =>
    have h : k + 1 + n = (k + n) + 1 := by omega
    rw [h, List.replicate_succ, List.replicate_succ, List.cons_append, ih]

private theorem colProds_map_singleAt (k m : Nat) (zs : List Nat) :
    colProds (k + 1 + m) (zs.map (singleAt k m)) = singleAt k m (listProd zs) := by
  induction zs with
  | nil =>
    simp only [List.map_nil, colProds, listProd_nil, singleAt]
    have hadd : k + 1 + m = k + (1 + m) := by omega
    rw [hadd, replicate_add, Nat.add_comm 1 m, List.replicate_succ]
  | cons z zs ih =>
    simp only [List.map_cons, colProds, ih, listProd_cons, mulZip_singleAt]

private theorem map_listProd_singleAt (k m : Nat) (zs : List Nat) :
    zs.map (listProd ∘ singleAt k m) = zs := by
  induction zs with
  | nil => rfl
  | cons z zs ih => simp [Function.comp, listProd_singleAt, ih]

private theorem mulZip_singleAt_zero_right (pre suf : List Nat) (p : Nat) :
    mulZip (singleAt pre.length suf.length p) (pre ++ 0 :: suf) = pre ++ 0 :: suf := by
  unfold singleAt
  rw [mulZip_append (by simp)]
  simp [mulZip, mulZip_replicate_one_left]

private theorem mulZip_zero_singleAt_left (pre suf : List Nat) (p : Nat) :
    mulZip (pre ++ 0 :: suf) (singleAt pre.length suf.length p) = pre ++ 0 :: suf := by
  unfold singleAt
  rw [mulZip_append (by simp)]
  simp [mulZip, mulZip_replicate_one_right]

private theorem split_at_zero {xs : List Nat} (h : 0 ∈ xs) :
    ∃ pre suf : List Nat, xs = pre ++ 0 :: suf := by
  induction xs with
  | nil => cases h
  | cons x xs ih =>
    cases List.mem_cons.mp h with
    | inl hx =>
      subst hx
      exact ⟨[], xs, rfl⟩
    | inr hxs =>
      obtain ⟨pre, suf, rfl⟩ := ih hxs
      exact ⟨x :: pre, suf, rfl⟩

/-- Zero-product Riesz refinement: whenever `listProd xs = 0` and `listProd ys = 0`, an explicit `p x q` matrix exists. -/
theorem riesz_refinement_zero (xs ys : List Nat)
    (hx0 : listProd xs = 0) (hy0 : listProd ys = 0) :
    ∃ M : List (List Nat),
      M.length = xs.length ∧
      (∀ r ∈ M, r.length = ys.length) ∧
      rowProds M = xs ∧
      colProds ys.length M = ys := by
  obtain ⟨pre1, suf1, hxs⟩ := split_at_zero ((listProd_eq_zero_iff xs).mp hx0)
  obtain ⟨pre2, suf2, hys⟩ := split_at_zero ((listProd_eq_zero_iff ys).mp hy0)
  let k := pre2.length
  let m := suf2.length
  have hylen : ys.length = k + 1 + m := by
    rw [hys]; simp [k, m]; omega
  let A := pre1.map (singleAt k m)
  let B := [ys]
  let C := suf1.map (singleAt k m)
  let M := A ++ B ++ C
  have hA_rows : ∀ r ∈ A, r.length = ys.length := by
    intro r hr
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp hr
    rw [singleAt_length, hylen]
  have hB_rows : ∀ r ∈ B, r.length = ys.length := by
    intro r hr
    have heq : r = ys := List.mem_singleton.mp hr
    rw [heq]
  have hC_rows : ∀ r ∈ C, r.length = ys.length := by
    intro r hr
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp hr
    rw [singleAt_length, hylen]
  have hAB_rows : ∀ r ∈ A ++ B, r.length = ys.length := by
    intro r hr
    cases List.mem_append.mp hr with
    | inl h => exact hA_rows r h
    | inr h => exact hB_rows r h
  refine ⟨M, ?_, ?_, ?_, ?_⟩
  · simp [M, A, B, C, hxs]
  · intro r hr
    cases List.mem_append.mp hr with
    | inl h => exact hAB_rows r h
    | inr h => exact hC_rows r h
  · simp only [M, rowProds, List.map_append, A, B, C, List.map_map, List.map_cons, List.map_nil]
    rw [map_listProd_singleAt k m pre1, map_listProd_singleAt k m suf1, hy0, hxs]
    simp
  · simp only [M]
    rw [colProds_append ys.length (A ++ B) C hAB_rows hC_rows]
    rw [colProds_append ys.length A B hA_rows hB_rows]
    have hcolA : colProds ys.length A = singleAt k m (listProd pre1) := by
      rw [hylen]; exact colProds_map_singleAt k m pre1
    have hcolC : colProds ys.length C = singleAt k m (listProd suf1) := by
      rw [hylen]; exact colProds_map_singleAt k m suf1
    have hcolB : colProds ys.length B = ys := by
      simp only [B, colProds]
      exact mulZip_replicate_one_right ys
    rw [hcolA, hcolB, hcolC, hys]
    rw [mulZip_singleAt_zero_right pre2 suf2 (listProd pre1)]
    exact mulZip_zero_singleAt_left pre2 suf2 (listProd suf1)

/--
Unconditional Riesz refinement over all of `Nat` (including zeros and empty lists):
`listProd xs = listProd ys` iff there exists an `xs.length x ys.length` matrix `M : List (List Nat)`
with `rowProds M = xs` and `colProds ys.length M = ys`.
-/
theorem riesz_refinement_nat (xs ys : List Nat) :
    listProd xs = listProd ys ↔
      ∃ M : List (List Nat),
        M.length = xs.length ∧
        (∀ r ∈ M, r.length = ys.length) ∧
        rowProds M = xs ∧
        colProds ys.length M = ys := by
  constructor
  · intro heq
    by_cases h0 : listProd xs = 0
    · exact riesz_refinement_zero xs ys h0 (heq ▸ h0)
    · have hpos_x : 0 < listProd xs := Nat.pos_of_ne_zero h0
      have hpos_y : 0 < listProd ys := heq ▸ hpos_x
      obtain ⟨M, hlen, hrows, hrowp, hcolp⟩ :=
        (riesz_refinement_pos xs ys ((listProd_pos_iff xs).mp hpos_x) ((listProd_pos_iff ys).mp hpos_y)).mp heq
      exact ⟨M, hlen, fun r hr => (hrows r hr).1, hrowp, hcolp⟩
  · rintro ⟨M, _, hrows, hrowp, hcolp⟩
    rw [← hrowp, ← hcolp]
    exact listProd_rowProds_eq_listProd_colProds ys.length M hrows

/-! ## Monomial Substitution on `PolyForm` and Pullback Bridge to `Deciding` -/

/-- Multiply two monomials by concatenation. -/
def appendMono : Mono → Mono → Mono
  | .one, m2 => m2
  | .cons a r, m2 => .cons a (appendMono r m2)

theorem evalMono_appendMono (ρ : Env) : ∀ (m1 m2 : Mono),
    evalMono ρ (appendMono m1 m2) = evalMono ρ m1 * evalMono ρ m2
  | .one, m2 => by simp [appendMono, evalMono]
  | .cons a r, m2 => by simp [appendMono, evalMono, evalMono_appendMono ρ r m2, Int.mul_assoc]

theorem validMono_appendMono : ∀ {m1 m2 : Mono}, validMono m1 → validMono m2 →
    validMono (appendMono m1 m2)
  | .one, _, _, h2 => h2
  | .cons _ _, _, h1, h2 => ⟨h1.1, validMono_appendMono h1.2 h2⟩

theorem wfMono_appendMono : ∀ {m1 m2 : Mono}, wfMono m1 → wfMono m2 →
    wfMono (appendMono m1 m2)
  | .one, _, _, h2 => h2
  | .cons _ _, _, h1, h2 => ⟨h1.1, wfMono_appendMono h1.2 h2⟩

/-! Simultaneous monomial substitution on `Atom`, `Mono`, and `PolyForm`. -/
mutual
  def substMonoAtom (σ : Nat → Mono) : Atom → Mono
    | .var x => σ x
    | .floor inner d => .cons (.floor (substMonoForm σ inner) d) .one

  def substMonoMono (σ : Nat → Mono) : Mono → Mono
    | .one => .one
    | .cons a rest => appendMono (substMonoAtom σ a) (substMonoMono σ rest)

  def substMonoForm (σ : Nat → Mono) : PolyForm → PolyForm
    | .zero => .zero
    | .term m c rest => .term (substMonoMono σ m) c (substMonoForm σ rest)
end

/-- Environment induced by evaluating a valid monomial substitution `σ` at `ρ`. -/
def pullEnv (σ : Nat → Mono) (ρ : Env) : Env :=
  fun x => (evalMono ρ (σ x)).toNat

/-- Pull an oracle back along a monomial substitution `σ`. -/
def pullOracle (σ : Nat → Mono) (oracle : Env → Outcome) : Env → Outcome :=
  fun ρ => oracle (pullEnv σ ρ)

/-- Apply a monomial substitution `σ` to every `PolyForm` inside a rule's `Answer`. -/
def substAnswer (σ : Nat → Mono) : Answer → Answer
  | .refused exc => .refused exc
  | .known claim => .known (claim.map (Option.map (substMonoForm σ)))

theorem int_ofNat_pullEnv (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) (ρ : Env) (x : Nat) :
    ((pullEnv σ ρ x : Nat) : Int) = evalMono ρ (σ x) :=
  Int.toNat_of_nonneg (evalMono_nonneg ρ (hσ x))

mutual
  theorem evalMono_substMonoAtom (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) (ρ : Env) :
      ∀ (a : Atom), evalMono ρ (substMonoAtom σ a) = evalAtom (pullEnv σ ρ) a
    | .var x => by
      simp only [substMonoAtom, evalAtom]
      exact (int_ofNat_pullEnv σ hσ ρ x).symm
    | .floor inner d => by
      simp only [substMonoAtom, evalMono, evalAtom, Int.mul_one]
      rw [evalForm_substMonoForm σ hσ ρ inner]

  theorem evalMono_substMonoMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) (ρ : Env) :
      ∀ (m : Mono), evalMono ρ (substMonoMono σ m) = evalMono (pullEnv σ ρ) m
    | .one => rfl
    | .cons a rest => by
      simp only [substMonoMono, evalMono, evalMono_appendMono]
      rw [evalMono_substMonoAtom σ hσ ρ a, evalMono_substMonoMono σ hσ ρ rest]

  theorem evalForm_substMonoForm (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) (ρ : Env) :
      ∀ (f : PolyForm), evalForm ρ (substMonoForm σ f) = evalForm (pullEnv σ ρ) f
    | .zero => rfl
    | .term m c rest => by
      simp only [substMonoForm, evalForm]
      rw [evalMono_substMonoMono σ hσ ρ m, evalForm_substMonoForm σ hσ ρ rest]
end

mutual
  theorem validMono_substMonoAtom (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) :
      ∀ {a : Atom}, validAtom a → validMono (substMonoAtom σ a)
    | .var x, _ => hσ x
    | .floor _ _, ⟨hd, hi⟩ => ⟨⟨hd, allNonnegForm_substMonoForm σ hσ hi⟩, trivial⟩

  theorem validMono_substMonoMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) :
      ∀ {m : Mono}, validMono m → validMono (substMonoMono σ m)
    | .one, _ => trivial
    | .cons _ _, ⟨ha, hr⟩ =>
      validMono_appendMono (validMono_substMonoAtom σ hσ ha) (validMono_substMonoMono σ hσ hr)

  theorem allNonnegForm_substMonoForm (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) :
      ∀ {f : PolyForm}, allNonnegForm f → allNonnegForm (substMonoForm σ f)
    | .zero, _ => trivial
    | .term .one _ _, ⟨hc, hr⟩ => ⟨hc, allNonnegForm_substMonoForm σ hσ hr⟩
    | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
      have hm : validMono (substMonoMono σ (.cons a r)) :=
        validMono_substMonoMono σ hσ ⟨ha, hmr⟩
      have hrest := allNonnegForm_substMonoForm σ hσ hr
      simp only [substMonoForm]
      cases hsub : substMonoMono σ (.cons a r) with
      | one => exact ⟨by omega, hrest⟩
      | cons a' r' =>
        rw [hsub] at hm
        exact ⟨hc, hm.1, hm.2, hrest⟩
end

/-- Valid monomial substitutions preserve `increasing` on every `PolyForm`. -/
theorem increasing_substMonoForm (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x)) :
    ∀ (f : PolyForm), increasing f → increasing (substMonoForm σ f)
  | .zero, _ => trivial
  | .term .one _ rest, hr => increasing_substMonoForm σ hσ rest hr
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
    have hm : validMono (substMonoMono σ (.cons a r)) :=
      validMono_substMonoMono σ hσ ⟨ha, hmr⟩
    have hrest := increasing_substMonoForm σ hσ rest hr
    simp only [substMonoForm]
    cases hsub : substMonoMono σ (.cons a r) with
    | one => exact hrest
    | cons a' r' =>
      rw [hsub] at hm
      exact ⟨hc, hm.1, hm.2, hrest⟩

mutual
  theorem wfMono_substMonoAtom (σ : Nat → Mono) (hσ : ∀ x, wfMono (σ x)) :
      ∀ {a : Atom}, wfAtom a → wfMono (substMonoAtom σ a)
    | .var x, _ => hσ x
    | .floor _ _, ⟨hd, hw⟩ => ⟨⟨hd, wfForm_substMonoForm σ hσ hw⟩, trivial⟩

  theorem wfMono_substMonoMono (σ : Nat → Mono) (hσ : ∀ x, wfMono (σ x)) :
      ∀ {m : Mono}, wfMono m → wfMono (substMonoMono σ m)
    | .one, _ => trivial
    | .cons _ _, ⟨ha, hr⟩ =>
      wfMono_appendMono (wfMono_substMonoAtom σ hσ ha) (wfMono_substMonoMono σ hσ hr)

  theorem wfForm_substMonoForm (σ : Nat → Mono) (hσ : ∀ x, wfMono (σ x)) :
      ∀ {f : PolyForm}, wfForm f → wfForm (substMonoForm σ f)
    | .zero, _ => trivial
    | .term _ _ _, ⟨hm, hr⟩ =>
      ⟨wfMono_substMonoMono σ hσ hm, wfForm_substMonoForm σ hσ hr⟩
end

theorem claimForms_substAnswer_wf (σ : Nat → Mono) (hσ : ∀ x, wfMono (σ x))
    (answer : Answer) (h : ∀ f ∈ claimForms answer, wfForm f) :
    ∀ f ∈ claimForms (substAnswer σ answer), wfForm f := by
  cases answer with
  | refused _ =>
    intro f hf
    cases hf
  | known claim =>
    intro f hf
    unfold substAnswer claimForms at hf
    obtain ⟨opt, hopt, hsome⟩ := List.mem_filterMap.mp hf
    obtain ⟨origOpt, horig, rfl⟩ := List.mem_map.mp hopt
    cases origOpt with
    | none => simp at hsome
    | some g =>
      simp only [Option.map, id_eq, Option.some.injEq] at hsome
      subst hsome
      have hg : g ∈ claimForms (.known claim) := by
        unfold claimForms
        exact List.mem_filterMap.mpr ⟨some g, horig, rfl⟩
      exact wfForm_substMonoForm σ hσ (h g hg)

theorem getD_map_substMonoForm (σ : Nat → Mono) (sizes : List PolyForm) (i : Nat) :
    (sizes.map (substMonoForm σ)).getD i .zero = substMonoForm σ (sizes.getD i .zero) := by
  induction sizes generalizing i with
  | nil => simp [List.getD, substMonoForm]
  | cons s ss ih =>
    cases i with
    | zero => simp [List.getD]
    | succ k => simpa [List.getD] using ih k

theorem isValid_substMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x))
    (domain : List PolyForm) (ρ : Env) :
    isValid (domain.map (substMonoForm σ)) ρ ↔ isValid domain (pullEnv σ ρ) := by
  constructor
  · intro hv f hf
    have h := hv (substMonoForm σ f) (List.mem_map.mpr ⟨f, hf, rfl⟩)
    rwa [evalForm_substMonoForm σ hσ ρ f] at h
  · intro hv g hg
    obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
    rw [evalForm_substMonoForm σ hσ ρ f]
    exact hv f hf

theorem samePiece_substMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x))
    (cmp : Compares) (sizes : List PolyForm) (ρ1 ρ2 : Env) :
    samePiece cmp (sizes.map (substMonoForm σ)) ρ1 ρ2 ↔
      samePiece cmp sizes (pullEnv σ ρ1) (pullEnv σ ρ2) := by
  simp only [samePiece, getD_map_substMonoForm, evalForm_substMonoForm σ hσ]

/-- Valid monomial substitutions preserve the trusted NumPy assumption `ObeysAssumption`. -/
theorem obeysAssumption_substMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x))
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm)
    (h_assume : ObeysAssumption oracle cmp sizes domain) :
    ObeysAssumption (pullOracle σ oracle) cmp
      (sizes.map (substMonoForm σ)) (domain.map (substMonoForm σ)) := by
  intro ρ0
  cases h_assume (pullEnv σ ρ0) with
  | inl hraised =>
    obtain ⟨exc, hexc⟩ := hraised
    left
    refine ⟨exc, fun ρ hsp hv => ?_⟩
    exact hexc (pullEnv σ ρ) ((samePiece_substMono σ hσ cmp sizes ρ0 ρ).mp hsp)
      ((isValid_substMono σ hσ domain ρ).mp hv)
  | inr hshaped =>
    obtain ⟨fs, hbounds, hfs⟩ := hshaped
    right
    refine ⟨fs, ?_, ?_⟩
    · intro af haf i hi
      rw [List.length_map]
      exact hbounds af haf i hi
    · intro ρ hsp hv
      have horig := hfs (pullEnv σ ρ) ((samePiece_substMono σ hσ cmp sizes ρ0 ρ).mp hsp)
        ((isValid_substMono σ hσ domain ρ).mp hv)
      have hmap : fs.map (evalAxisFormula cmp (sizes.map (substMonoForm σ)) ρ) =
          fs.map (evalAxisFormula cmp sizes (pullEnv σ ρ)) := by
        apply List.map_congr_left
        intro af _
        unfold evalAxisFormula
        cases af.src with
        | none => rfl
        | some i =>
          simp only [getD_map_substMonoForm, evalForm_substMonoForm σ hσ]
      simpa [pullOracle, hmap] using horig

theorem agrees_substMono (σ : Nat → Mono) (hσ : ∀ x, validMono (σ x))
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer) (ρ : Env) :
    agrees (pullOracle σ oracle) (domain.map (substMonoForm σ)) (substAnswer σ answer) ρ ↔
      agrees oracle domain answer (pullEnv σ ρ) := by
  unfold agrees
  rw [isValid_substMono σ hσ domain ρ]
  cases answer with
  | refused exc =>
    simp [substAnswer, pullOracle]
  | known claim =>
    simp only [substAnswer, pullOracle]
    constructor
    · intro h hv
      obtain ⟨dims, hsh, hlen, hmatch⟩ := h hv
      refine ⟨dims, hsh, by simpa using hlen, ?_⟩
      intro k hk
      have hk' : k < (claim.map (Option.map (substMonoForm σ))).length := by simpa using hk
      have hm := hmatch k hk'
      simp only [List.getElem_map] at hm
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        simpa [Option.map, evalForm_substMonoForm σ hσ ρ f] using hm
    · intro h hv
      obtain ⟨dims, hsh, hlen, hmatch⟩ := h hv
      refine ⟨dims, hsh, by simpa using hlen, ?_⟩
      intro k hk'
      have hk : k < claim.length := by simpa using hk'
      have hm := hmatch k hk
      simp only [List.getElem_map]
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        simpa [Option.map, evalForm_substMonoForm σ hσ ρ f] using hm

/-! ## Variable-Bound Extensionality (`varsLt`) -/

mutual
  /-- Every variable occurring in `a` has index strictly below `base`. -/
  def varsLtAtom (base : Nat) : Atom → Prop
    | .var x => x < base
    | .floor inner _ => varsLtForm base inner

  def varsLtMono (base : Nat) : Mono → Prop
    | .one => True
    | .cons a rest => varsLtAtom base a ∧ varsLtMono base rest

  def varsLtForm (base : Nat) : PolyForm → Prop
    | .zero => True
    | .term m _ rest => varsLtMono base m ∧ varsLtForm base rest
end

mutual
  theorem evalAtom_congr_lt {base : Nat} {ρ1 ρ2 : Env}
      (heq : ∀ z < base, ρ1 z = ρ2 z) :
      ∀ {a : Atom}, varsLtAtom base a → evalAtom ρ1 a = evalAtom ρ2 a
    | .var x, hx => by simp [evalAtom, heq x hx]
    | .floor inner d, hi => by simp [evalAtom, evalForm_congr_lt heq hi]

  theorem evalMono_congr_lt {base : Nat} {ρ1 ρ2 : Env}
      (heq : ∀ z < base, ρ1 z = ρ2 z) :
      ∀ {m : Mono}, varsLtMono base m → evalMono ρ1 m = evalMono ρ2 m
    | .one, _ => rfl
    | .cons a rest, ⟨ha, hr⟩ => by
      simp [evalMono, evalAtom_congr_lt heq ha, evalMono_congr_lt heq hr]

  theorem evalForm_congr_lt {base : Nat} {ρ1 ρ2 : Env}
      (heq : ∀ z < base, ρ1 z = ρ2 z) :
      ∀ {f : PolyForm}, varsLtForm base f → evalForm ρ1 f = evalForm ρ2 f
    | .zero, _ => rfl
    | .term m c rest, ⟨hm, hr⟩ => by
      simp [evalForm, evalMono_congr_lt heq hm, evalForm_congr_lt heq hr]
end

theorem agrees_congr_lt {base : Nat} {oracle : Env → Outcome}
    {domain : List PolyForm} {answer : Answer} {ρ1 ρ2 : Env}
    (heq : ∀ z < base, ρ1 z = ρ2 z)
    (horacle : oracle ρ1 = oracle ρ2)
    (hdom : ∀ f ∈ domain, varsLtForm base f)
    (hclaim : ∀ f ∈ claimForms answer, varsLtForm base f) :
    agrees oracle domain answer ρ1 ↔ agrees oracle domain answer ρ2 := by
  have hvalid : isValid domain ρ1 ↔ isValid domain ρ2 := by
    constructor <;> intro hv f hf
    · rw [← evalForm_congr_lt heq (hdom f hf)]; exact hv f hf
    · rw [evalForm_congr_lt heq (hdom f hf)]; exact hv f hf
  unfold agrees
  rw [hvalid, horacle]
  cases answer with
  | refused _ => rfl
  | known claim =>
    have hclaim_eq : ∀ (k : Nat) (hk : k < claim.length) (f : PolyForm),
        claim[k] = some f → evalForm ρ1 f = evalForm ρ2 f := by
      intro k hk f hck
      have hmem : f ∈ claimForms (.known claim) := by
        unfold claimForms
        exact List.mem_filterMap.mpr ⟨some f, hck ▸ List.getElem_mem hk, rfl⟩
      exact evalForm_congr_lt heq (hclaim f hmem)
    constructor <;> intro h hv
    · obtain ⟨dims, hsh, hlen, hmatch⟩ := h hv
      refine ⟨dims, hsh, hlen, fun k hk => ?_⟩
      have hm := hmatch k hk
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        rw [hm, hclaim_eq k hk f hck]
    · obtain ⟨dims, hsh, hlen, hmatch⟩ := h hv
      refine ⟨dims, hsh, hlen, fun k hk => ?_⟩
      have hm := hmatch k hk
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        rw [hm, ← hclaim_eq k hk f hck]

/-! ## Canonical Riesz Substitution (`rieszSubst`) and Deciding-Set Soundness -/

/-- Monomial equal to the product of variables in `vs`. -/
def prodVarsMono : List Nat → Mono
  | [] => .one
  | x :: xs => .cons (.var x) (prodVarsMono xs)

/-- `PolyForm` equal to the product of variables in `vs`. -/
def prodVarsForm (vs : List Nat) : PolyForm :=
  .term (prodVarsMono vs) 1 .zero

theorem validMono_prodVarsMono (vs : List Nat) : validMono (prodVarsMono vs) := by
  induction vs with
  | nil => trivial
  | cons _ xs ih => exact ⟨trivial, ih⟩

theorem evalMono_prodVarsMono (ρ : Env) (vs : List Nat) :
    evalMono ρ (prodVarsMono vs) = (listProd (vs.map ρ) : Int) := by
  induction vs with
  | nil => simp [prodVarsMono, evalMono, listProd]
  | cons x xs ih =>
    simp [prodVarsMono, evalMono, evalAtom, listProd, ih, Int.natCast_mul]

theorem evalForm_prodVarsForm (ρ : Env) (vs : List Nat) :
    evalForm ρ (prodVarsForm vs) = (listProd (vs.map ρ) : Int) := by
  simp [prodVarsForm, evalForm, evalMono_prodVarsMono]

/-- Fresh variable indices for row `i` of a `p x q` Riesz matrix starting at `base`. -/
def rowVars (base q i : Nat) : List Nat :=
  (List.range q).map (fun j => base + i * q + j)

/-- Fresh variable indices for column `j` of a `p x q` Riesz matrix starting at `base`. -/
def colVars (base p q j : Nat) : List Nat :=
  (List.range p).map (fun i => base + i * q + j)

/-- Lookup index of `z` in `vs` (`some i` when `vs[i] = z`, `none` if `z ∉ vs`). -/
def findIdx? : List Nat → Nat → Option Nat
  | [], _ => none
  | v :: vs, z =>
    if v = z then some 0
    else (findIdx? vs z).map (· + 1)

theorem findIdx?_none_iff (vs : List Nat) (z : Nat) :
    findIdx? vs z = none ↔ z ∉ vs := by
  induction vs with
  | nil => simp [findIdx?]
  | cons v vs ih =>
    by_cases hv : v = z
    · subst hv; simp [findIdx?]
    · simp only [findIdx?, hv, if_false, Option.map_eq_none', List.mem_cons, not_or]
      exact ⟨fun h => ⟨Ne.symm hv, ih.mp h⟩, fun h => ih.mpr h.2⟩

theorem findIdx?_some_of_getElem {vs : List Nat} (hnd : vs.Nodup) {i : Nat} (hi : i < vs.length) :
    findIdx? vs vs[i] = some i := by
  induction vs generalizing i with
  | nil => simp at hi
  | cons v vs ih =>
    have ⟨hv_not_in, hvs_nd⟩ := List.nodup_cons.mp hnd
    cases i with
    | zero => simp [findIdx?]
    | succ k =>
      have hk : k < vs.length := Nat.lt_of_succ_lt_succ hi
      have hne : v ≠ vs[k] := fun h => hv_not_in (h ▸ List.getElem_mem hk)
      simp only [List.getElem_cons_succ, findIdx?, hne, if_false]
      rw [ih hvs_nd hk]
      rfl

theorem findIdx?_some_spec {vs : List Nat} {z i : Nat} (h : findIdx? vs z = some i) :
    ∃ hi : i < vs.length, vs[i] = z := by
  induction vs generalizing i with
  | nil => simp [findIdx?] at h
  | cons v vs ih =>
    by_cases hv : v = z
    · simp only [findIdx?, hv, if_true, Option.some.injEq] at h
      subst h
      exact ⟨by simp, hv⟩
    · simp only [findIdx?, hv, if_false, Option.map_eq_some'] at h
      obtain ⟨k, hk, rfl⟩ := h
      obtain ⟨hkl, hkeq⟩ := ih hk
      exact ⟨Nat.succ_lt_succ hkl, hkeq⟩

/--
Canonical Riesz monomial substitution for disjoint distinct variable lists `xs` (`p` vars)
and `ys` (`q` vars), allocating `p * q` fresh variables `base + i * q + j`.
-/
def rieszSubst (xs ys : List Nat) (base : Nat) (z : Nat) : Mono :=
  match findIdx? xs z with
  | some i => prodVarsMono (rowVars base ys.length i)
  | none =>
    match findIdx? ys z with
    | some j => prodVarsMono (colVars base xs.length ys.length j)
    | none => .cons (.var z) .one

theorem rieszSubst_validMono (xs ys : List Nat) (base : Nat) (z : Nat) :
    validMono (rieszSubst xs ys base z) := by
  unfold rieszSubst
  cases findIdx? xs z with
  | some i => exact validMono_prodVarsMono _
  | none =>
    cases findIdx? ys z with
    | some j => exact validMono_prodVarsMono _
    | none => exact ⟨trivial, trivial⟩

private theorem nodup_append_elim {α : Type} {xs ys : List α} (h : (xs ++ ys).Nodup) :
    xs.Nodup ∧ ys.Nodup ∧ ∀ x ∈ xs, x ∉ ys := by
  induction xs with
  | nil => exact ⟨List.nodup_nil, h, fun _ hx => (List.not_mem_nil _ hx).elim⟩
  | cons a as ih =>
    have ⟨ha_not, hrest⟩ := List.nodup_cons.mp h
    have ⟨has_nd, hys_nd, hdisj⟩ := ih hrest
    refine ⟨List.nodup_cons.mpr ⟨fun hmem => ha_not (List.mem_append_left ys hmem), has_nd⟩, hys_nd, ?_⟩
    intro x hx hxy
    cases List.mem_cons.mp hx with
    | inl hxa =>
      subst hxa
      exact ha_not (List.mem_append_right as hxy)
    | inr hxas => exact hdisj x hxas hxy

theorem rieszSubst_at_xs {xs ys : List Nat} (hnd : (xs ++ ys).Nodup) (base : Nat)
    {i : Nat} (hi : i < xs.length) :
    rieszSubst xs ys base xs[i] = prodVarsMono (rowVars base ys.length i) := by
  have hxs_nd : xs.Nodup := (nodup_append_elim hnd).1
  unfold rieszSubst
  rw [findIdx?_some_of_getElem hxs_nd hi]

theorem rieszSubst_at_ys {xs ys : List Nat} (hnd : (xs ++ ys).Nodup) (base : Nat)
    {j : Nat} (hj : j < ys.length) :
    rieszSubst xs ys base ys[j] = prodVarsMono (colVars base xs.length ys.length j) := by
  have ⟨_, hys_nd, hdisj⟩ := nodup_append_elim hnd
  have hnot_xs : ys[j] ∉ xs := fun hx => hdisj ys[j] hx (List.getElem_mem hj)
  unfold rieszSubst
  rw [(findIdx?_none_iff xs ys[j]).mpr hnot_xs, findIdx?_some_of_getElem hys_nd hj]

/-- Helper: extracting a list's entries via `List.range` reconstructs the list. -/
private theorem map_range_getD (xs : List Nat) (d : Nat) :
    (List.range xs.length).map (fun i => xs.getD i d) = xs := by
  apply List.ext_getElem
  · simp
  · intro i hi1 hi2
    simp [List.getD, hi2]

private theorem getD_mulZip {xs ys : List Nat} {j : Nat}
    (hx : j < xs.length) (hy : j < ys.length) :
    (mulZip xs ys).getD j 1 = xs.getD j 1 * ys.getD j 1 := by
  induction xs generalizing ys j with
  | nil => simp at hx
  | cons a as ih =>
    cases ys with
    | nil => simp at hy
    | cons b bs =>
      cases j with
      | zero => simp [mulZip, List.getD]
      | succ k =>
        simp only [List.length_cons] at hx hy
        simpa [mulZip, List.getD] using ih (Nat.lt_of_succ_lt_succ hx) (Nat.lt_of_succ_lt_succ hy)

private theorem getD_colProds (q : Nat) (M : List (List Nat)) (j : Nat) (hj : j < q)
    (hrows : ∀ r ∈ M, r.length = q) :
    (colProds q M).getD j 1 = listProd (M.map (fun r => r.getD j 1)) := by
  induction M with
  | nil =>
    simp [colProds, List.getD, hj]
  | cons r rs ih =>
    have hr : r.length = q := hrows r (List.mem_cons_self _ _)
    have hrs : ∀ r' ∈ rs, r'.length = q := fun r' hr' => hrows r' (List.mem_cons_of_mem _ hr')
    have hclen : (colProds q rs).length = q := colProds_length q rs hrs
    simp only [colProds, List.map_cons, listProd_cons]
    rw [getD_mulZip (by omega) (by omega), ih hrs]

/--
Key algebraic identity: after applying `rieszSubst`, `prodVarsForm xs` and `prodVarsForm ys`
evaluate identically at EVERY environment `τ : Env` (settling the multiplicative equality).
-/
theorem rieszSubst_settles_prod (xs ys : List Nat) (hnd : (xs ++ ys).Nodup) (base : Nat) (τ : Env) :
    evalForm τ (substMonoForm (rieszSubst xs ys base) (prodVarsForm xs)) =
      evalForm τ (substMonoForm (rieszSubst xs ys base) (prodVarsForm ys)) := by
  let σ := rieszSubst xs ys base
  have hσ := rieszSubst_validMono xs ys base
  rw [evalForm_substMonoForm σ hσ τ, evalForm_substMonoForm σ hσ τ]
  rw [evalForm_prodVarsForm, evalForm_prodVarsForm]
  congr 1
  let p := xs.length
  let q := ys.length
  let M : List (List Nat) :=
    (List.range p).map (fun i => (List.range q).map (fun j => τ (base + i * q + j)))
  have hM_rows : ∀ r ∈ M, r.length = q := by
    intro r hr
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp hr
    simp
  have hxs_eq : xs.map (pullEnv σ τ) = rowProds M := by
    apply List.ext_getElem
    · simp [rowProds, M, p]
    · intro i hi1 hi2
      have hi : i < xs.length := by simpa using hi1
      simp only [List.getElem_map, rowProds, M, List.getElem_range]
      unfold pullEnv
      rw [show σ xs[i] = prodVarsMono (rowVars base q i) from rieszSubst_at_xs hnd base hi]
      rw [evalMono_prodVarsMono, Int.toNat_ofNat]
      simp only [rowVars, List.map_map]
      rfl
  have hys_eq : ys.map (pullEnv σ τ) = colProds q M := by
    apply List.ext_getElem
    · rw [List.length_map, colProds_length q M hM_rows]
    · intro j hj1 hj2
      have hj : j < q := by simpa [q] using hj1
      have hget : (colProds q M)[j] = (colProds q M).getD j 1 := by
        simp [List.getD, hj2]
      rw [hget, getD_colProds q M j hj hM_rows]
      simp only [List.getElem_map]
      unfold pullEnv
      rw [show σ ys[j] = prodVarsMono (colVars base p q j) from rieszSubst_at_ys hnd base hj]
      rw [evalMono_prodVarsMono, Int.toNat_ofNat]
      congr 1
      apply List.ext_getElem
      · simp [colVars, M, p]
      · intro i hi1 hi2
        have hi : i < p := by simpa [colVars] using hi1
        simp [colVars, M, List.getD, hj]
  rw [hxs_eq, hys_eq]
  exact listProd_rowProds_eq_listProd_colProds q M hM_rows

/--
`rieszSubst` settles any compared pair `(a, b)` whose sizes are `prodVarsForm xs` and `prodVarsForm ys`.
-/
theorem riesz_settles_compared_pair (sizes : List PolyForm) (a b : Nat)
    (xs ys : List Nat) (hnd : (xs ++ ys).Nodup) (base : Nat)
    (h_size_a : sizes.getD a .zero = prodVarsForm xs)
    (h_size_b : sizes.getD b .zero = prodVarsForm ys) (τ : Env) :
    evalForm τ ((sizes.map (substMonoForm (rieszSubst xs ys base))).getD a .zero) =
      evalForm τ ((sizes.map (substMonoForm (rieszSubst xs ys base))).getD b .zero) := by
  rw [getD_map_substMonoForm, getD_map_substMonoForm, h_size_a, h_size_b]
  exact rieszSubst_settles_prod xs ys hnd base τ

/-- Construct a witness environment `τ` realizing a matrix `M` in variables `base + i * q + j`. -/
def rieszWitnessEnv (ρ : Env) (base q : Nat) (M : List (List Nat)) (z : Nat) : Nat :=
  if z < base then ρ z
  else
    let off := z - base
    (M.getD (off / q) []).getD (off % q) 1

private theorem rieszWitnessEnv_entry (ρ : Env) (base q : Nat) (M : List (List Nat))
    {i j : Nat} (hj : j < q) :
    rieszWitnessEnv ρ base q M (base + i * q + j) = (M.getD i []).getD j 1 := by
  have hnotlt : ¬ (base + i * q + j < base) := by omega
  have hoff : base + i * q + j - base = i * q + j := by omega
  have hdiv : (i * q + j) / q = i := by
    rw [Nat.mul_comm i q, Nat.mul_add_div (Nat.zero_lt_of_lt hj), Nat.div_eq_of_lt hj, Nat.add_zero]
  have hmod : (i * q + j) % q = j := by
    rw [Nat.mul_comm i q, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  simp only [rieszWitnessEnv, hnotlt, if_false, hoff, hdiv, hmod]

private theorem rieszWitnessEnv_agrees (xs ys : List Nat) (base : Nat) (ρ : Env)
    (M : List (List Nat)) (hM_len : M.length = xs.length)
    (hM_rows : ∀ r ∈ M, r.length = ys.length)
    (hrowp : rowProds M = xs.map ρ) (hcolp : colProds ys.length M = ys.map ρ) :
    ∀ z < base, pullEnv (rieszSubst xs ys base) (rieszWitnessEnv ρ base ys.length M) z = ρ z := by
  let q := ys.length
  let τ := rieszWitnessEnv ρ base q M
  intro z hz
  unfold pullEnv rieszSubst
  cases hfx : findIdx? xs z with
  | some i =>
    obtain ⟨hi, hxi⟩ := findIdx?_some_spec hfx
    rw [evalMono_prodVarsMono, Int.toNat_ofNat]
    have hrow_map : (rowVars base q i).map τ = M.getD i [] := by
      have hiM : i < M.length := by omega
      have hri_len : (M.getD i []).length = q := by
        have hmem : M[i] ∈ M := List.getElem_mem hiM
        simpa [List.getD, hiM] using hM_rows M[i] hmem
      apply List.ext_getElem
      · simp only [rowVars, List.length_map, List.length_range, hri_len]
      · intro j hj1 hj2
        have hj : j < q := by simpa [rowVars] using hj1
        simp only [rowVars, List.getElem_map, List.getElem_range]
        dsimp only [τ]
        rw [rieszWitnessEnv_entry ρ base q M hj]
        have hget : (M.getD i [])[j]? = some (M.getD i [])[j] := List.getElem?_eq_getElem hj2
        simp only [List.getD, List.get?_eq_getElem?] at hget ⊢
        rw [hget]
        rfl
    rw [hrow_map]
    have hiM : i < M.length := by omega
    have hget_row : (rowProds M).getD i 1 = listProd (M.getD i []) := by
      simp [rowProds, List.getD, hiM]
    rw [← hget_row, hrowp]
    simp [List.getD, hi, hxi]
  | none =>
    cases hfy : findIdx? ys z with
    | some j =>
      obtain ⟨hj, hyj⟩ := findIdx?_some_spec hfy
      rw [evalMono_prodVarsMono, Int.toNat_ofNat]
      have hcol_map : (colVars base xs.length q j).map τ = M.map (fun r => r.getD j 1) := by
        apply List.ext_getElem
        · simp [colVars, hM_len]
        · intro i hi1 hi2
          have hi : i < M.length := by simpa using hi2
          simp only [colVars, List.getElem_map, List.getElem_range]
          dsimp only [τ]
          rw [rieszWitnessEnv_entry ρ base q M hj]
          simp [List.getD, hi]
      rw [hcol_map, ← getD_colProds q M j hj hM_rows, hcolp]
      simp [List.getD, hj, hyj]
    | none =>
      simp [evalMono, evalAtom, τ, rieszWitnessEnv, hz]

/--
Surjectivity of `rieszSubst` over all of `Nat`: every environment `ρ` satisfying
`listProd (xs.map ρ) = listProd (ys.map ρ)` arises (on all variables `< base`) as
`pullEnv (rieszSubst xs ys base) τ` for an explicit `τ : Env`.
-/
theorem rieszSubst_surjective (xs ys : List Nat) (base : Nat)
    (ρ : Env) (heq : listProd (xs.map ρ) = listProd (ys.map ρ)) :
    ∃ τ : Env, ∀ z < base, pullEnv (rieszSubst xs ys base) τ z = ρ z := by
  obtain ⟨M, hM_len, hM_rows, hrowp, hcolp⟩ := (riesz_refinement_nat (xs.map ρ) (ys.map ρ)).mp heq
  simp only [List.length_map] at hM_len hM_rows hcolp
  exact ⟨rieszWitnessEnv ρ base ys.length M,
    rieszWitnessEnv_agrees xs ys base ρ M hM_len hM_rows hrowp hcolp⟩

/--
Positive surjectivity of `rieszSubst`: when every variable in `xs` and `ys` is strictly positive,
the witness environment `τ` assigns strictly positive values to every fresh matrix variable `m_{i,j}`.
-/
theorem rieszSubst_surjective_pos (xs ys : List Nat) (base : Nat) (ρ : Env)
    (hxs : ∀ x ∈ xs, 0 < ρ x) (hys : ∀ y ∈ ys, 0 < ρ y)
    (heq : listProd (xs.map ρ) = listProd (ys.map ρ)) :
    ∃ τ : Env,
      (∀ z < base, pullEnv (rieszSubst xs ys base) τ z = ρ z) ∧
      (∀ i < xs.length, ∀ j < ys.length, 0 < τ (base + i * ys.length + j)) := by
  have hxs_map : ∀ v ∈ xs.map ρ, 0 < v := by
    intro v hv; obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hv; exact hxs x hx
  have hys_map : ∀ v ∈ ys.map ρ, 0 < v := by
    intro v hv; obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hv; exact hys y hy
  obtain ⟨M, hM_len, hM_rows, hrowp, hcolp⟩ :=
    (riesz_refinement_pos (xs.map ρ) (ys.map ρ) hxs_map hys_map).mp heq
  simp only [List.length_map] at hM_len hM_rows hcolp
  let q := ys.length
  refine ⟨rieszWitnessEnv ρ base q M,
    rieszWitnessEnv_agrees xs ys base ρ M hM_len (fun r hr => (hM_rows r hr).1) hrowp hcolp,
    fun i hi j hj => ?_⟩
  rw [rieszWitnessEnv_entry ρ base q M hj]
  have hiM : i < M.length := by omega
  have hmem_row : M[i] ∈ M := List.getElem_mem hiM
  have hrow_spec := hM_rows M[i] hmem_row
  have hj_row : j < M[i].length := by omega
  have hmem_el : M[i][j] ∈ M[i] := List.getElem_mem hj_row
  have hpos : 0 < M[i][j] := hrow_spec.2 M[i][j] hmem_el
  have hget_i : M.getD i [] = M[i] := by simp [List.getD, hiM]
  have hget_j : M[i].getD j 1 = M[i][j] := by simp [List.getD, hj_row]
  rw [hget_i, hget_j]
  exact hpos

/--
Zero-set pullback theorem for Riesz refinement:
if the Riesz-parameterized question agrees at every assignment `τ : Env`, then the original
question agrees at every assignment `ρ : Env` satisfying `prodVarsForm xs = prodVarsForm ys`.
-/
theorem riesz_zero_set_sound
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer)
    (xs ys : List Nat) (base : Nat)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms answer, varsLtForm base f)
    (h_param : ∀ τ : Env,
      agrees (pullOracle (rieszSubst xs ys base) oracle)
        (domain.map (substMonoForm (rieszSubst xs ys base)))
        (substAnswer (rieszSubst xs ys base) answer) τ) :
    ∀ ρ : Env, evalForm ρ (prodVarsForm xs) = evalForm ρ (prodVarsForm ys) →
      agrees oracle domain answer ρ := by
  intro ρ heq
  rw [evalForm_prodVarsForm, evalForm_prodVarsForm] at heq
  have hnat : listProd (xs.map ρ) = listProd (ys.map ρ) := Int.ofNat.inj heq
  obtain ⟨τ, hτ⟩ := rieszSubst_surjective xs ys base ρ hnat
  have hag_pull : agrees oracle domain answer (pullEnv (rieszSubst xs ys base) τ) :=
    (agrees_substMono (rieszSubst xs ys base) (rieszSubst_validMono xs ys base)
      oracle domain answer τ).mp (h_param τ)
  exact (agrees_congr_lt hτ (h_oracle_ext _ _ hτ) h_dom_lt h_claim_lt).mp hag_pull

/--
Numerical grid bounds `(T, M, d)` for a Riesz-parameterized question (where `E = 0`).

These fields match `Deciding.LineParams` and quantify over every size in `sizes` and `domain`,
including sizes that do not mention `x`. That makes the bounds conservatively larger than what
Python's `tests/deciding.py:_side` computes (since `_side` skips sizes that do not mention `x`),
so a grid built by "substitute, then call `_side`" is not covered directly by `RieszGridBounds`
and requires a `mentionsForm x`-guarded bridge corollary (for example through
`Deciding.computeSidePoly_sound`) before Artifact 4 relies on that route.
-/
structure RieszGridBounds (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (xs ys : List Nat) (base x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  hM_pos : 0 < M
  h_T_below : ∀ bc ∈ cmp.below,
    threshold ((sizes.map (substMonoForm (rieszSubst xs ys base))).getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ domain.map (substMonoForm (rieszSubst xs ys base)), threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < sizes.length →
    periodForm ((sizes.map (substMonoForm (rieszSubst xs ys base))).getD i .zero) * cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms (substAnswer (rieszSubst xs ys base) answer), periodForm f ∣ M
  h_d_sizes : isKnown answer = true → ∀ i : Nat, i < sizes.length →
    degreeForm x ((sizes.map (substMonoForm (rieszSubst xs ys base))).getD i .zero) ≤ d
  h_d_claim : ∀ f ∈ claimForms (substAnswer (rieszSubst xs ys base) answer), degreeForm x f ≤ d

/--
End-to-end deciding-set theorem with Riesz refinement elimination:
given a question whose sole unsettled compared pair `(a, b)` is the multiplicative equality
`prodVarsForm xs = prodVarsForm ys` over disjoint distinct variable names (`(xs ++ ys).Nodup`)
and where one single `Known` or `Refused` answer holds at every size (for example,
`broadcast((a*b, 2), (c*d, 3))`, where another axis forces refusal), this theorem automatically
verifies that the Riesz-parameterized question preserves `increasing`, `wfForm`, `ObeysAssumption`,
and settles EVERY compared pair in `cmp.equal` (including `(a, b)`), so agreement on:
1. the finite main grid (`h_main_grid`), and
2. the finite Riesz-parameterized grid (`h_riesz_grid`, with `E = 0`)
implies agreement at EVERY assignment `ρ : Env`.

Scope note: this theorem does not settle plain `reshape((a, b), (c, d))` with distinct variable
names. NumPy returns a shape at all ones and raises at `a = 2, b = c = d = 1`, so no single
`Known` or `Refused` answer agrees at both points and the two grid hypotheses cannot both hold.
Plain `reshape` needs a separate by-cases theorem: use `riesz_zero_set_sound` with the `Known`
answer on `prodVarsForm xs = prodVarsForm ys`, and prove `Refused` off the equality from grid
points where the products differ.
-/
theorem deciding_set_sound_with_riesz
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (vars rieszVars : List Nat)
    (xs ys : List Nat) (hnd : (xs ++ ys).Nodup) (base : Nat)
    (a b : Nat)
    (h_size_a : sizes.getD a .zero = prodVarsForm xs)
    (h_size_b : sizes.getD b .zero = prodVarsForm ys)
    (lp : ∀ x : Nat, LineParams cmp sizes domain answer x)
    (h_unsettled : ∀ x : Nat, (lp x).unsettled = [(a, b)])
    (rgb : ∀ x : Nat, RieszGridBounds cmp sizes domain answer xs ys base x)
    (h_assume : ObeysAssumption oracle cmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms answer, varsLtForm base f)
    (h_main_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agrees oracle domain answer ρ)
    (h_riesz_grid : ∀ τ : Env,
      (∀ x ∈ rieszVars, τ x < (rgb x).T + (rgb x).M * ((rgb x).d + 1 + 0)) →
      agrees (pullOracle (rieszSubst xs ys base) oracle)
        (domain.map (substMonoForm (rieszSubst xs ys base)))
        (substAnswer (rieszSubst xs ys base) answer) τ) :
    ∀ ρ : Env, agrees oracle domain answer ρ := by
  let σ := rieszSubst xs ys base
  have hσ := rieszSubst_validMono xs ys base
  have hσ_wf : ∀ z, wfMono (σ z) := fun z => wfMono_of_validMono (hσ z)
  have h_assume_r := obeysAssumption_substMono σ hσ oracle cmp sizes domain h_assume
  have h_wf_out_r : ∀ i : Nat, i ≥ (sizes.map (substMonoForm σ)).length →
      (sizes.map (substMonoForm σ)).getD i .zero = .zero := by
    intro i hi
    rw [List.length_map] at hi
    rw [getD_map_substMonoForm, h_wf_out i hi]
    rfl
  have h_isKnown : isKnown (substAnswer σ answer) = isKnown answer := by
    cases answer <;> rfl
  let lp_riesz : ∀ x : Nat,
      LineParams cmp (sizes.map (substMonoForm σ)) (domain.map (substMonoForm σ))
        (substAnswer σ answer) x := fun x =>
    { T := (rgb x).T
      M := (rgb x).M
      d := (rgb x).d
      E := 0
      hM_pos := (rgb x).hM_pos
      h_domain_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((lp 0).h_domain_inc f hf)
      h_sizes_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((lp 0).h_sizes_inc f hf)
      h_claim_wf := claimForms_substAnswer_wf σ hσ_wf answer (lp 0).h_claim_wf
      h_T_below := (rgb x).h_T_below
      h_T_domain := (rgb x).h_T_domain
      h_M_sizes := fun i hi => (rgb x).h_M_sizes i (by simpa using hi)
      h_M_claim := (rgb x).h_M_claim
      h_d_sizes := fun hk i hi => (rgb x).h_d_sizes (h_isKnown ▸ hk) i (by simpa using hi)
      h_d_claim := (rgb x).h_d_claim
      unsettled := []
      h_settled := fun ab hab _ => by
        by_cases h_ab : ab = (a, b)
        · subst h_ab
          left
          exact riesz_settles_compared_pair sizes a b xs ys hnd base h_size_a h_size_b
        · have hnot : ab ∉ (lp 0).unsettled := by
            rw [h_unsettled 0]
            exact fun hmem => h_ab (List.mem_singleton.mp hmem)
          cases (lp 0).h_settled ab hab hnot with
          | inl hall =>
            left
            intro τ
            rw [getD_map_substMonoForm, getD_map_substMonoForm,
              evalForm_substMonoForm σ hσ, evalForm_substMonoForm σ hσ]
            exact hall (pullEnv σ τ)
          | inr hne =>
            right
            intro τ
            rw [getD_map_substMonoForm, getD_map_substMonoForm,
              evalForm_substMonoForm σ hσ, evalForm_substMonoForm σ hσ]
            exact hne (pullEnv σ τ)
      h_E_sum := by simp }
  have h_param_all : ∀ τ : Env,
      agrees (pullOracle σ oracle) (domain.map (substMonoForm σ)) (substAnswer σ answer) τ :=
    deciding_set_sound (pullOracle σ oracle) cmp
      (sizes.map (substMonoForm σ)) (domain.map (substMonoForm σ)) (substAnswer σ answer)
      rieszVars lp_riesz h_assume_r h_wf_out_r
      (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
      h_riesz_grid
  have h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agrees oracle domain answer ρ := by
    intro x _ ρ hZ
    obtain ⟨ab, hab, heq⟩ := hZ
    rw [h_unsettled x] at hab
    have hab_eq : ab = (a, b) := List.mem_singleton.mp hab
    subst hab_eq
    rw [h_size_a, h_size_b] at heq
    exact riesz_zero_set_sound oracle domain answer xs ys base
      h_oracle_ext h_dom_lt h_claim_lt h_param_all ρ heq
  exact deciding_set_sound oracle cmp sizes domain answer vars lp h_assume h_wf_out h_on_Z h_main_grid

/-! ## Concrete Checked Examples -/

/-- Concrete `2 x 2` example (`6 * 10 = 15 * 4` factored via `[[3, 2], [5, 2]]`). -/
example : 6 * 10 = 15 * 4 := by
  exact (riesz_2x2_nat 6 10 15 4).mpr ⟨3, 2, 5, 2, rfl, rfl, rfl, rfl⟩

/-- Concrete `2 x 3` reshape example (`6 * 10 = 2 * 3 * 10` factored via `[[2, 3, 1], [1, 1, 10]]`). -/
example : listProd [6, 10] = listProd [2, 3, 10] := by
  exact (riesz_refinement_nat [6, 10] [2, 3, 10]).mpr
    ⟨[[2, 3, 1], [1, 1, 10]], rfl, by decide, rfl, rfl⟩

end ShaperulesProofs.RieszRefinement

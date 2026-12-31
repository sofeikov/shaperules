/-!
# Deciding Sets for Symbolic Shape Rules

Formalizes `docs/internals/deciding.md` and `tests/deciding.py` in pure Lean 4 `Init` (no Mathlib):
- Mutual inductive AST for `PolyForm` with `Floor` atoms, matching `shaperules.forms`.
- `eval`, `period` (`Q(f)`), `degree`, `constant`, `increasing`, `threshold`, `hasFloor`, `neverEqual`.
  The function `solve` of `tests/deciding.py` is not defined here; `solve_sound` proves the step it takes.
- **Lemma 1 (Thresholds):** for increasing `f`, either `f` is independent of `x` on the line or
  `f(x) - c0 >= x / Q(f)`, so `x >= Q(f) * max(0, c - c0)` stabilizes `f < c`.
- **Lemma 2 (Periods):** along `x = M * t + r` with `Q(f) | M`, `f` evaluates as
  `f(r) + (M / Q(f)) * p(t)` where `p` is a polynomial over `Int` of degree `<= deg_x(f)`.
- **Polynomial vanishing:** a polynomial over `Int` of degree `<= d` vanishing at `d + 1`
  distinct points vanishes identically.
- **Lemma 3 (One line):** along any residue class modulo `M` past `T`, agreeing at `d + 1`
  non-exceptional points among the first `d + 1 + E` suffices for the entire residue class.
- **Main Theorem (Deciding Set):** induction over variables proving that agreement on the
  finite grid implies agreement at every assignment in `Nat^k`, given the hypothesis `h_on_Z`:
  agreement wherever a compared pair that is not settled is equal. The recursion over solved
  equalities, which gives `h_on_Z`, is not in this file. `deciding_set_sound_multi_elim` in
  `RieszExtensions.lean` proves it for an elimination tree given by the caller, and
  `docs/internals/deciding.md` has the written proof for the trees that `tests/deciding.py` builds.
- Verified `side` bound computation matching `tests/deciding.py:_side`.
-/

namespace ShaperulesProofs.Deciding

/-! ## Environment helper -/

/-- Variable assignment mapping variable indices to non-negative integers. -/
abbrev Env := Nat → Nat

/-- Update variable `x` to value `v` in environment `ρ`. -/
def update (ρ : Env) (x : Nat) (v : Nat) : Env :=
  fun y => if y = x then v else ρ y

@[simp] theorem update_self (ρ : Env) (x v : Nat) : update ρ x v x = v := by
  simp [update]

@[simp] theorem update_ne (ρ : Env) {x y : Nat} (v : Nat) (h : y ≠ x) :
    update ρ x v y = ρ y := by
  simp [update, h]

theorem update_update_self (ρ : Env) (x v1 v2 : Nat) :
    update (update ρ x v1) x v2 = update ρ x v2 := by
  funext y
  by_cases h : y = x <;> simp [update, h]

/-! ## Univariate integer polynomials (Horner form) -/

/-- Polynomial over `Int` represented as coefficient list `[a₀, a₁, ..., a_d]`. -/
abbrev Poly := List Int

def polyEval : Poly → Int → Int
  | [], _ => 0
  | a :: rest, x => a + x * polyEval rest x

def polyAdd : Poly → Poly → Poly
  | [], q => q
  | p, [] => p
  | a :: ps, b :: qs => (a + b) :: polyAdd ps qs

def polyNeg : Poly → Poly
  | [] => []
  | a :: ps => (-a) :: polyNeg ps

def polySub (p q : Poly) : Poly :=
  polyAdd p (polyNeg q)

def polyScale (k : Int) : Poly → Poly
  | [] => []
  | a :: ps => (k * a) :: polyScale k ps

def polyMul : Poly → Poly → Poly
  | [], _ => []
  | _, [] => []
  | a :: ps, b :: qs => polyAdd (polyScale a (b :: qs)) (match polyMul ps (b :: qs) with
    | [] => []
    | r => 0 :: r)

/-- Shift polynomial `p(t)` to `p(t + s)`. -/
def polyShift (s : Int) : Poly → Poly
  | [] => []
  | a :: ps => polyAdd [a] (polyMul [s, 1] (polyShift s ps))

@[simp] theorem polyEval_nil (x : Int) : polyEval [] x = 0 := rfl

theorem polyEval_add (p q : Poly) (x : Int) :
    polyEval (polyAdd p q) x = polyEval p x + polyEval q x := by
  induction p generalizing q with
  | nil => simp [polyAdd, polyEval]
  | cons a ps ih =>
    cases q with
    | nil => simp [polyAdd, polyEval]
    | cons b qs =>
      simp only [polyAdd, polyEval, ih]
      rw [Int.mul_add]
      omega

theorem polyEval_neg (p : Poly) (x : Int) :
    polyEval (polyNeg p) x = -polyEval p x := by
  induction p with
  | nil => simp [polyNeg, polyEval]
  | cons a ps ih =>
    simp only [polyNeg, polyEval, ih, Int.mul_neg]
    omega

theorem polyEval_sub (p q : Poly) (x : Int) :
    polyEval (polySub p q) x = polyEval p x - polyEval q x := by
  simp [polySub, polyEval_add, polyEval_neg, Int.sub_eq_add_neg]

theorem polyEval_scale (k : Int) (p : Poly) (x : Int) :
    polyEval (polyScale k p) x = k * polyEval p x := by
  induction p with
  | nil => simp [polyScale, polyEval]
  | cons a ps ih =>
    simp only [polyScale, polyEval, ih, Int.mul_add, Int.mul_left_comm]

theorem polyEval_mul (p q : Poly) (x : Int) :
    polyEval (polyMul p q) x = polyEval p x * polyEval q x := by
  induction p with
  | nil => simp [polyMul, polyEval]
  | cons a ps ih =>
    cases q with
    | nil => simp [polyMul, polyEval]
    | cons b qs =>
      simp only [polyMul, polyEval_add, polyEval_scale, polyEval]
      cases hm : polyMul ps (b :: qs) with
      | nil =>
        have h0 : polyEval ps x * (b + x * polyEval qs x) = 0 := by
          have := ih; rw [hm] at this; simpa [polyEval] using this.symm
        have hsc : polyEval (polyScale a (b :: qs)) x = a * (b + x * polyEval qs x) := by
          simpa [polyEval] using polyEval_scale a (b :: qs) x
        rw [polyEval_nil, Int.add_zero]
        have heq_s : a * b + x * (a * polyEval qs x) = a * (b + x * polyEval qs x) := by
          rw [Int.mul_add, Int.mul_left_comm]
        rw [heq_s, Int.add_mul, Int.mul_assoc, h0, Int.mul_zero, Int.add_zero]
      | cons r rs =>
        have hr : r + x * polyEval rs x = polyEval ps x * (b + x * polyEval qs x) := by
          have := ih; rw [hm] at this; simpa [polyEval] using this
        have heq_s : a * b + x * (a * polyEval qs x) = a * (b + x * polyEval qs x) := by
          rw [Int.mul_add, Int.mul_left_comm]
        have htail : polyEval (0 :: r :: rs) x = x * (r + x * polyEval rs x) := by
          simp [polyEval]
        rw [heq_s, htail, hr, Int.add_mul, Int.mul_assoc]

theorem polyEval_shift (s : Int) (p : Poly) (x : Int) :
    polyEval (polyShift s p) x = polyEval p (x + s) := by
  induction p with
  | nil => simp [polyShift, polyEval]
  | cons a ps ih =>
    simp only [polyShift, polyEval_add, polyEval_mul, polyEval, ih, Int.mul_zero, Int.add_zero,
      Int.mul_one]
    rw [Int.add_comm x s]

theorem polyAdd_length_le (p q : Poly) : (polyAdd p q).length ≤ max p.length q.length := by
  induction p generalizing q with
  | nil => simp [polyAdd]
  | cons a ps ih =>
    cases q with
    | nil => simp [polyAdd]
    | cons b qs =>
      simp only [polyAdd, List.length_cons]
      have h := ih qs
      omega

theorem polyNeg_length (p : Poly) : (polyNeg p).length = p.length := by
  induction p with
  | nil => rfl
  | cons _ ps ih => simp [polyNeg, ih]

theorem polySub_length_le (p q : Poly) : (polySub p q).length ≤ max p.length q.length := by
  have h := polyAdd_length_le p (polyNeg q)
  rw [polyNeg_length] at h
  exact h

theorem polyScale_length (k : Int) (p : Poly) : (polyScale k p).length = p.length := by
  induction p with
  | nil => rfl
  | cons _ ps ih => simp [polyScale, ih]

theorem polyMul_length_le (p q : Poly) : (polyMul p q).length ≤ p.length + q.length := by
  induction p with
  | nil => simp [polyMul]
  | cons a ps ih =>
    cases q with
    | nil => simp [polyMul]
    | cons b qs =>
      simp only [polyMul, List.length_cons]
      have h1 := polyAdd_length_le (polyScale a (b :: qs)) (match polyMul ps (b :: qs) with
        | [] => []
        | r => 0 :: r)
      rw [polyScale_length] at h1
      cases hm : polyMul ps (b :: qs) with
      | nil =>
        simp only [hm, List.length_nil] at h1 ⊢
        simp only [List.length_cons] at h1
        omega
      | cons r rs =>
        simp only [hm, List.length_cons] at h1 ih ⊢
        omega

theorem polyMul_length_le_pred (p q : Poly) : (polyMul p q).length ≤
    match p, q with
    | [], _ => 0
    | _, [] => 0
    | _, _ => p.length + q.length - 1 := by
  induction p with
  | nil => simp [polyMul]
  | cons a ps ih =>
    cases q with
    | nil => simp [polyMul]
    | cons b qs =>
      cases hm : polyMul ps (b :: qs) with
      | nil =>
        simp only [polyMul, hm]
        have h := polyAdd_length_le (polyScale a (b :: qs)) []
        rw [polyScale_length] at h
        simp only [List.length_cons, List.length_nil] at h ⊢
        omega
      | cons r rs =>
        simp only [polyMul, hm]
        have h := polyAdd_length_le (polyScale a (b :: qs)) (0 :: r :: rs)
        rw [polyScale_length] at h
        rw [hm] at ih
        cases ps with
        | nil => simp [polyMul] at hm
        | cons a2 ps2 =>
          simp only [List.length_cons] at h ih ⊢
          omega

theorem polyShift_length_le (s : Int) (p : Poly) : (polyShift s p).length ≤ p.length := by
  induction p with
  | nil => simp [polyShift]
  | cons a ps ih =>
    cases ps with
    | nil => simp [polyShift, polyAdd, polyMul, polyScale]
    | cons b qs =>
      have h1 := polyAdd_length_le [a] (polyMul [s, 1] (polyShift s (b :: qs)))
      have h2 := polyMul_length_le_pred [s, 1] (polyShift s (b :: qs))
      cases hsh : polyShift s (b :: qs) with
      | nil =>
        change (polyAdd [a] (polyMul [s, 1] (polyShift s (b :: qs)))).length ≤ (a :: b :: qs).length
        rw [hsh]
        simp [polyMul, polyAdd]
      | cons c cs =>
        rw [hsh] at h1 h2 ih
        change (polyAdd [a] (polyMul [s, 1] (polyShift s (b :: qs)))).length ≤ (a :: b :: qs).length
        rw [hsh]
        simp only [List.length_cons, List.length_nil] at h1 h2 ih ⊢
        omega

/-- Factor theorem over `Int`: `p(x) - p(r) = (x - r) * q(x)` with `q.length ≤ p.length - 1`. -/
theorem poly_factor (p : Poly) (r : Int) :
    ∃ q : Poly, q.length ≤ p.length - 1 ∧
      ∀ x : Int, polyEval p x - polyEval p r = (x - r) * polyEval q x := by
  induction p with
  | nil => exact ⟨[], by simp, by intro x; simp [polyEval]⟩
  | cons a rest ih =>
    obtain ⟨q, hqlen, hqeval⟩ := ih
    cases rest with
    | nil =>
      refine ⟨[], by simp, ?_⟩
      intro x; simp [polyEval]
    | cons b bs =>
      refine ⟨polyEval (b :: bs) r :: q, ?_, ?_⟩
      · simp only [List.length_cons] at hqlen ⊢; omega
      · intro x
        have hstep := hqeval x
        simp only [polyEval]
        calc
          a + x * polyEval (b :: bs) x - (a + r * polyEval (b :: bs) r)
              = (x - r) * polyEval (b :: bs) r + x * (polyEval (b :: bs) x - polyEval (b :: bs) r) := by
                  rw [Int.sub_mul, Int.mul_sub]
                  omega
          _ = (x - r) * polyEval (b :: bs) r + x * ((x - r) * polyEval q x) := by
                  rw [hstep]
          _ = (x - r) * (polyEval (b :: bs) r + x * polyEval q x) := by
                  rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm x (x - r), Int.mul_assoc]

/--
Polynomial vanishing theorem over `Int`:
a polynomial with `p.length ≤ pts.length` (i.e. degree `< pts.length`) that vanishes on
a duplicate-free list `pts` vanishes identically on all of `Int`.
-/
theorem poly_eq_zero_of_roots (p : Poly) (pts : List Int)
    (hnd : pts.Nodup) (hlen : p.length ≤ pts.length)
    (hroots : ∀ r ∈ pts, polyEval p r = 0) :
    ∀ x : Int, polyEval p x = 0 := by
  induction pts generalizing p with
  | nil =>
    cases p with
    | nil => intro x; rfl
    | cons _ _ => simp at hlen
  | cons r rs ih =>
    have ⟨hr_not_in, hrs_nd⟩ := List.nodup_cons.mp hnd
    have hpr : polyEval p r = 0 := hroots r (List.mem_cons_self _ _)
    cases p with
    | nil => intro x; rfl
    | cons a rest =>
      obtain ⟨q, hqlen, hqeval⟩ := poly_factor (a :: rest) r
      simp only [List.length_cons, Nat.add_sub_cancel] at hqlen
      have hqlen' : q.length ≤ rs.length := by
        simp only [List.length_cons] at hlen
        exact Nat.le_trans hqlen (Nat.le_of_succ_le_succ hlen)
      have hqroots : ∀ s ∈ rs, polyEval q s = 0 := by
        intro s hs
        have hps : polyEval (a :: rest) s = 0 := hroots s (List.mem_cons_of_mem r hs)
        have hf := hqeval s
        rw [hps, hpr, Int.sub_zero] at hf
        have hne : s - r ≠ 0 := by
          intro hzero
          have : s = r := by omega
          exact hr_not_in (this ▸ hs)
        exact (Int.mul_eq_zero.mp hf.symm).resolve_left hne
      have hqzero := ih q hrs_nd hqlen' hqroots
      intro x
      have hf := hqeval x
      rw [hpr, Int.sub_zero, hqzero x, Int.mul_zero] at hf
      exact hf

/-- Corollary: a polynomial of degree `≤ d` (`p.length ≤ d + 1`) vanishing at `d + 1` distinct points is identically zero. -/
theorem poly_eq_zero_of_deg_roots (p : Poly) (d : Nat) (pts : List Int)
    (hnd : pts.Nodup) (hdeg : p.length ≤ d + 1) (hpts : d + 1 ≤ pts.length)
    (hroots : ∀ r ∈ pts, polyEval p r = 0) :
    ∀ x : Int, polyEval p x = 0 :=
  poly_eq_zero_of_roots p pts hnd (Nat.le_trans hdeg hpts) hroots

/-- Two polynomials of degree `≤ d` that agree on `d + 1` distinct points agree everywhere. -/
theorem poly_eq_of_agree (p q : Poly) (d : Nat) (pts : List Int)
    (hnd : pts.Nodup) (hp : p.length ≤ d + 1) (hq : q.length ≤ d + 1) (hpts : d + 1 ≤ pts.length)
    (hagree : ∀ r ∈ pts, polyEval p r = polyEval q r) :
    ∀ x : Int, polyEval p x = polyEval q x := by
  have hsub_len : (polySub p q).length ≤ d + 1 := by
    have h := polySub_length_le p q; omega
  have hroots : ∀ r ∈ pts, polyEval (polySub p q) r = 0 := by
    intro r hr
    rw [polyEval_sub, hagree r hr, Int.sub_self]
  have hzero := poly_eq_zero_of_deg_roots (polySub p q) d pts hnd hsub_len hpts hroots
  intro x
  have hx := hzero x
  rw [polyEval_sub] at hx
  omega

/-- Contrapositive: a non-identically-zero polynomial of degree `≤ d` has at most `d` distinct roots. -/
theorem poly_roots_length_le (p : Poly) (d : Nat) (pts : List Int)
    (hnd : pts.Nodup) (hdeg : p.length ≤ d + 1)
    (hroots : ∀ r ∈ pts, polyEval p r = 0)
    (hne : ∃ x : Int, polyEval p x ≠ 0) :
    pts.length ≤ d := by
  by_cases hgt : d + 1 ≤ pts.length
  · have hzero := poly_eq_zero_of_deg_roots p d pts hnd hdeg hgt hroots
    obtain ⟨x, hx⟩ := hne
    exact (hx (hzero x)).elim
  · omega

/-! ## PolyForm AST (isomorphic to `shaperules.forms.PolyForm`) -/

mutual
  /-- An atom: variable index `x` or floored division `floor(inner, d)` with `d ≥ 1`. -/
  inductive Atom : Type where
    | var (x : Nat)
    | floor (inner : PolyForm) (d : Nat)
    deriving Repr, BEq

  /-- A monomial: product of atoms (`one` represents `1`). -/
  inductive Mono : Type where
    | one
    | cons (a : Atom) (rest : Mono)
    deriving Repr, BEq

  /-- A polynomial form: sum of `c * m` terms (`zero` represents `0`). -/
  inductive PolyForm : Type where
    | zero
    | term (m : Mono) (c : Int) (rest : PolyForm)
    deriving Repr, BEq
end

/-! ### Evaluation (using floor division `Int.ediv`, matching Python `//` for `d > 0`) -/

mutual
  def evalAtom (ρ : Env) : Atom → Int
    | .var x => (ρ x : Int)
    | .floor inner d => (evalForm ρ inner).ediv (d : Int)

  def evalMono (ρ : Env) : Mono → Int
    | .one => 1
    | .cons a rest => evalAtom ρ a * evalMono ρ rest

  def evalForm (ρ : Env) : PolyForm → Int
    | .zero => 0
    | .term m c rest => c * evalMono ρ m + evalForm ρ rest
end

/-! ### Constant term `c₀` -/

def constant : PolyForm → Int
  | .zero => 0
  | .term .one c rest => c + constant rest
  | .term (.cons _ _) _ rest => constant rest

/-! ### Period `Q(f)` (matching `tests/deciding.py:period`) -/

mutual
  def periodAtom : Atom → Nat
    | .var _ => 1
    | .floor inner d => d * periodForm inner

  def periodMono : Mono → Nat
    | .one => 1
    | .cons a rest => Nat.lcm (periodAtom a) (periodMono rest)

  def periodForm : PolyForm → Nat
    | .zero => 1
    | .term m _ rest => Nat.lcm (periodMono m) (periodForm rest)
end

/-! ### Degree in variable `x` (matching `tests/deciding.py:degree`) -/

mutual
  def degreeAtom (x : Nat) : Atom → Nat
    | .var y => if y = x then 1 else 0
    | .floor inner _ => degreeForm x inner

  def degreeMono (x : Nat) : Mono → Nat
    | .one => 0
    | .cons a rest => degreeAtom x a + degreeMono x rest

  def degreeForm (x : Nat) : PolyForm → Nat
    | .zero => 0
    | .term m _ rest => max (degreeMono x m) (degreeForm x rest)
end

/-! ### Variable mentions (matching `tests/deciding.py:mentions` / `names_of`) -/

mutual
  def mentionsAtom (x : Nat) : Atom → Bool
    | .var y => y == x
    | .floor inner _ => mentionsForm x inner

  def mentionsMono (x : Nat) : Mono → Bool
    | .one => false
    | .cons a rest => mentionsAtom x a || mentionsMono x rest

  def mentionsForm (x : Nat) : PolyForm → Bool
    | .zero => false
    | .term m _ rest => mentionsMono x m || mentionsForm x rest
end

/-! ### Positive / increasing predicates (matching `shaperules.forms` canonical floors and `tests/deciding.py:increasing`) -/

mutual
  /-- Every `Floor` has positive divisor and non-negative canonical dividend (all coeffs `> 0`, constant `≥ 0`). -/
  def validAtom : Atom → Prop
    | .var _ => True
    | .floor inner d => d ≥ 1 ∧ allNonnegForm inner

  def validMono : Mono → Prop
    | .one => True
    | .cons a rest => validAtom a ∧ validMono rest

  /-- Every term has non-negative coefficient (constant `≥ 0`, non-constant `> 0`). -/
  def allNonnegForm : PolyForm → Prop
    | .zero => True
    | .term .one c rest => c ≥ 0 ∧ allNonnegForm rest
    | .term (.cons a r) c rest => c > 0 ∧ validAtom a ∧ validMono r ∧ allNonnegForm rest
end

/-- Increasing form: every non-constant term has positive coefficient and every floor dividend is canonical non-negative. -/
def increasing : PolyForm → Prop
  | .zero => True
  | .term .one _ rest => increasing rest
  | .term (.cons a r) c rest => c > 0 ∧ validAtom a ∧ validMono r ∧ increasing rest

/-! Well-formed form: every `Floor` atom has divisor `d ≥ 1`. -/
mutual
  def wfAtom : Atom → Prop
    | .var _ => True
    | .floor inner d => d ≥ 1 ∧ wfForm inner

  def wfMono : Mono → Prop
    | .one => True
    | .cons a rest => wfAtom a ∧ wfMono rest

  def wfForm : PolyForm → Prop
    | .zero => True
    | .term m _ rest => wfMono m ∧ wfForm rest
end

/-! ### Threshold `T = Q(f) * max(0, c - c₀)` (matching `tests/deciding.py:threshold`) -/

def threshold (f : PolyForm) (c : Int) : Nat :=
  periodForm f * (max 0 (c - constant f)).toNat

/-! ### Helper arithmetic lemmas for `period > 0` and divisibility -/

theorem nat_lcm_pos {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < Nat.lcm a b := by
  exact Nat.pos_of_ne_zero (fun hz => by
    have h1 : a ∣ 0 := hz ▸ Nat.dvd_lcm_left a b
    have h2 : Nat.gcd a b * 0 = a * b := by
      unfold Nat.lcm at hz
      have hdiv : Nat.gcd a b ∣ a * b := Nat.dvd_trans (Nat.gcd_dvd_left a b) (Nat.dvd_mul_right a b)
      have hmul := Nat.mul_div_cancel' hdiv
      rw [hz, Nat.mul_zero] at hmul
      exact hmul
    rw [Nat.mul_zero] at h2
    have := Nat.mul_eq_zero.mp h2.symm
    omega)

mutual
  theorem periodAtom_pos : ∀ (a : Atom), wfAtom a → 0 < periodAtom a
    | .var _, _ => by simp [periodAtom]
    | .floor inner d, ⟨hd, hw⟩ => by
      simp only [periodAtom]
      exact Nat.mul_pos hd (periodForm_pos inner hw)

  theorem periodMono_pos : ∀ (m : Mono), wfMono m → 0 < periodMono m
    | .one, _ => by simp [periodMono]
    | .cons a rest, ⟨ha, hr⟩ => by
      simp only [periodMono]
      exact nat_lcm_pos (periodAtom_pos a ha) (periodMono_pos rest hr)

  theorem periodForm_pos : ∀ (f : PolyForm), wfForm f → 0 < periodForm f
    | .zero, _ => by simp [periodForm]
    | .term m _ rest, ⟨hm, hr⟩ => by
      simp only [periodForm]
      exact nat_lcm_pos (periodMono_pos m hm) (periodForm_pos rest hr)
end

mutual
  theorem wfAtom_of_validAtom : ∀ {a : Atom}, validAtom a → wfAtom a
    | .var _, _ => trivial
    | .floor _ _, ⟨hd, hi⟩ => ⟨hd, wfForm_of_allNonneg hi⟩

  theorem wfMono_of_validMono : ∀ {m : Mono}, validMono m → wfMono m
    | .one, _ => trivial
    | .cons _ _, ⟨ha, hr⟩ => ⟨wfAtom_of_validAtom ha, wfMono_of_validMono hr⟩

  theorem wfForm_of_allNonneg : ∀ {f : PolyForm}, allNonnegForm f → wfForm f
    | .zero, _ => trivial
    | .term .one _ _, ⟨_, hr⟩ => ⟨trivial, wfForm_of_allNonneg hr⟩
    | .term (.cons _ _) _ _, ⟨_, ha, hmr, hr⟩ =>
      ⟨⟨wfAtom_of_validAtom ha, wfMono_of_validMono hmr⟩, wfForm_of_allNonneg hr⟩
end

theorem wfForm_of_increasing : ∀ {f : PolyForm}, increasing f → wfForm f
  | .zero, _ => trivial
  | .term .one _ _, hr => ⟨trivial, wfForm_of_increasing hr⟩
  | .term (.cons _ _) _ _, ⟨_, ha, hmr, hr⟩ =>
    ⟨⟨wfAtom_of_validAtom ha, wfMono_of_validMono hmr⟩, wfForm_of_increasing hr⟩

/-! ### Non-negativity of valid atoms and monomials -/

mutual
  theorem evalAtom_nonneg (ρ : Env) : ∀ {a : Atom}, validAtom a → 0 ≤ evalAtom ρ a
    | .var x, _ => by simp [evalAtom]; exact Int.ofNat_zero_le (ρ x)
    | .floor inner d, ⟨hd, hi⟩ => by
      simp only [evalAtom]
      exact Int.ediv_nonneg (evalForm_nonneg ρ hi) (by omega)

  theorem evalMono_nonneg (ρ : Env) : ∀ {m : Mono}, validMono m → 0 ≤ evalMono ρ m
    | .one, _ => by simp [evalMono]
    | .cons a rest, ⟨ha, hr⟩ => by
      simp only [evalMono]
      exact Int.mul_nonneg (evalAtom_nonneg ρ ha) (evalMono_nonneg ρ hr)

  theorem evalForm_nonneg (ρ : Env) : ∀ {f : PolyForm}, allNonnegForm f → 0 ≤ evalForm ρ f
    | .zero, _ => by simp [evalForm]
    | .term .one c rest, ⟨hc, hr⟩ => by
      simp only [evalForm, evalMono, Int.mul_one]
      have := evalForm_nonneg ρ hr
      omega
    | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
      simp only [evalForm]
      have hterm := Int.mul_nonneg (by omega : 0 ≤ c) (evalMono_nonneg ρ (m := .cons a r) ⟨ha, hmr⟩)
      have hrest := evalForm_nonneg ρ hr
      omega
end

theorem evalForm_ge_constant (ρ : Env) : ∀ (f : PolyForm), increasing f → constant f ≤ evalForm ρ f
  | .zero, _ => by simp [constant, evalForm]
  | .term .one c rest, hr => by
    simp only [constant, evalForm, evalMono, Int.mul_one]
    have := evalForm_ge_constant ρ rest hr
    omega
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
    simp only [constant, evalForm]
    have hterm := Int.mul_nonneg (by omega : 0 ≤ c) (evalMono_nonneg ρ (m := .cons a r) ⟨ha, hmr⟩)
    have hrest := evalForm_ge_constant ρ rest hr
    omega

/-! ### Helper: `div_mono_of_dvd` -/

/-- Helper: `n / q ≤ n / p` when `0 < p` and `p ∣ q`. -/
theorem nat_div_le_of_dvd {n p q : Nat} (hp : 0 < p) (hdvd : p ∣ q) : n / q ≤ n / p := by
  by_cases hq : q = 0
  · simp [hq]
  · have hle : p ≤ q := Nat.le_of_dvd (Nat.pos_of_ne_zero hq) hdvd
    exact (Nat.le_div_iff_mul_le hp).mpr <| by
      calc (n / q) * p ≤ (n / q) * q := Nat.mul_le_mul_left _ hle
        _ ≤ n := Nat.div_mul_le_self n q

theorem int_ediv_ofNat (n d : Nat) : ((n : Int).ediv (d : Int)) = ((n / d : Nat) : Int) := rfl

/-! ## Lemma 1: Thresholds -/

/--
Helper: `f` is constant along variable `x` with background environment `ρ`.
-/
def isConstAlong (ρ : Env) (x : Nat) (g : Env → Int) : Prop :=
  ∀ a b : Nat, g (update ρ x a) = g (update ρ x b)

theorem constant_nonneg_of_allNonneg : ∀ (f : PolyForm), allNonnegForm f → 0 ≤ constant f
  | .zero, _ => by simp [constant]
  | .term .one c rest, ⟨hc, hr⟩ => by
    simp only [constant]
    have := constant_nonneg_of_allNonneg rest hr
    omega
  | .term (.cons _ _) _ rest, ⟨_, _, _, hr⟩ =>
    constant_nonneg_of_allNonneg rest hr

theorem increasing_of_allNonneg : ∀ (f : PolyForm), allNonnegForm f → increasing f
  | .zero, _ => trivial
  | .term .one _ rest, ⟨_, hr⟩ => increasing_of_allNonneg rest hr
  | .term (.cons _ _) _ rest, ⟨hc, ha, hmr, hr⟩ =>
    ⟨hc, ha, hmr, increasing_of_allNonneg rest hr⟩

mutual
  theorem lemma1_atom (ρ : Env) (x : Nat) : ∀ (a : Atom), validAtom a →
      isConstAlong ρ x (fun σ => evalAtom σ a) ∨
      ∀ n : Nat, (n / periodAtom a : Nat) ≤ evalAtom (update ρ x n) a
    | .var y, _ => by
      by_cases hy : y = x
      · subst hy
        right
        intro n
        simp [evalAtom, periodAtom]
      · left
        intro a b
        simp [evalAtom, hy]
    | .floor inner d, ⟨hd, hi⟩ => by
      cases lemma1_form ρ x inner hi with
      | inl hc =>
        left
        intro a b
        simp [evalAtom, hc a b]
      | inr hgrow =>
        right
        intro n
        have hstep := hgrow n
        have hc0 : 0 ≤ constant inner := constant_nonneg_of_allNonneg inner hi
        simp only [evalAtom, periodAtom]
        have hdiv : ((n / periodForm inner : Nat) : Int) ≤ evalForm (update ρ x n) inner := by omega
        have hmono := Int.ediv_le_ediv (by omega : (0 : Int) < (d : Int)) hdiv
        have hlhs : ((n / periodForm inner : Nat) : Int) / (d : Int) =
            ((n / (d * periodForm inner) : Nat) : Int) := by
          change (((n / periodForm inner) / d : Nat) : Int) = ((n / (d * periodForm inner) : Nat) : Int)
          rw [Nat.div_div_eq_div_mul, Nat.mul_comm]
        rwa [hlhs] at hmono

  theorem lemma1_mono (ρ : Env) (x : Nat) : ∀ (m : Mono), validMono m →
      isConstAlong ρ x (fun σ => evalMono σ m) ∨
      ∀ n : Nat, (n / periodMono m : Nat) ≤ evalMono (update ρ x n) m
    | .one, _ => Or.inl (fun _ _ => rfl)
    | .cons a rest, ⟨ha, hr⟩ => by
      have hpa := periodAtom_pos a (wfAtom_of_validAtom ha)
      have hpr := periodMono_pos rest (wfMono_of_validMono hr)
      cases lemma1_atom ρ x a ha with
      | inl hca =>
        by_cases ha0 : evalAtom (update ρ x 0) a = 0
        · left
          intro u v
          have hu : evalAtom (update ρ x u) a = 0 := (hca u 0).trans ha0
          have hv : evalAtom (update ρ x v) a = 0 := (hca v 0).trans ha0
          simp [evalMono, hu, hv]
        · have hage : 1 ≤ evalAtom (update ρ x 0) a := by
            have := evalAtom_nonneg (update ρ x 0) ha
            omega
          cases lemma1_mono ρ x rest hr with
          | inl hcr =>
            left
            intro u v
            simp [evalMono, hca u v, hcr u v]
          | inr hgr =>
            right
            intro n
            have han : 1 ≤ evalAtom (update ρ x n) a := by
              have h := hca n 0; dsimp only at h; rwa [h]
            have hrn := hgr n
            have hdiv : n / Nat.lcm (periodAtom a) (periodMono rest) ≤ n / periodMono rest :=
              nat_div_le_of_dvd hpr (Nat.dvd_lcm_right (periodAtom a) (periodMono rest))
            have hmul : evalMono (update ρ x n) rest ≤
                evalAtom (update ρ x n) a * evalMono (update ρ x n) rest := by
              have h := Int.mul_le_mul_of_nonneg_right han (evalMono_nonneg (update ρ x n) hr)
              rwa [Int.one_mul] at h
            simp only [evalMono, periodMono]
            exact Int.le_trans (Int.ofNat_le.mpr hdiv) (Int.le_trans hrn hmul)
      | inr hga =>
        cases lemma1_mono ρ x rest hr with
        | inl hcr =>
          by_cases hr0 : evalMono (update ρ x 0) rest = 0
          · left
            intro u v
            have hu : evalMono (update ρ x u) rest = 0 := (hcr u 0).trans hr0
            have hv : evalMono (update ρ x v) rest = 0 := (hcr v 0).trans hr0
            simp [evalMono, hu, hv]
          · have hrge : 1 ≤ evalMono (update ρ x 0) rest := by
              have := evalMono_nonneg (update ρ x 0) hr
              omega
            right
            intro n
            have hrn : 1 ≤ evalMono (update ρ x n) rest := by
              have h := hcr n 0; dsimp only at h; rwa [h]
            have han := hga n
            have hdiv : n / Nat.lcm (periodAtom a) (periodMono rest) ≤ n / periodAtom a :=
              nat_div_le_of_dvd hpa (Nat.dvd_lcm_left (periodAtom a) (periodMono rest))
            have hmul : evalAtom (update ρ x n) a ≤
                evalAtom (update ρ x n) a * evalMono (update ρ x n) rest := by
              have h := Int.mul_le_mul_of_nonneg_left hrn (evalAtom_nonneg (update ρ x n) ha)
              rwa [Int.mul_one] at h
            simp only [evalMono, periodMono]
            exact Int.le_trans (Int.ofNat_le.mpr hdiv) (Int.le_trans han hmul)
        | inr hgr =>
          right
          intro n
          simp only [evalMono, periodMono]
          by_cases hlt : n < Nat.lcm (periodAtom a) (periodMono rest)
          · have hz : n / Nat.lcm (periodAtom a) (periodMono rest) = 0 := Nat.div_eq_of_lt hlt
            rw [hz]
            exact Int.mul_nonneg (evalAtom_nonneg (update ρ x n) ha) (evalMono_nonneg (update ρ x n) hr)
          · have hge : Nat.lcm (periodAtom a) (periodMono rest) ≤ n := Nat.le_of_not_lt hlt
            have hpr_le : periodMono rest ≤ Nat.lcm (periodAtom a) (periodMono rest) :=
              Nat.le_of_dvd (nat_lcm_pos hpa hpr) (Nat.dvd_lcm_right _ _)
            have hr1 : 1 ≤ n / periodMono rest :=
              (Nat.le_div_iff_mul_le hpr).mpr (by rw [Nat.one_mul]; exact Nat.le_trans hpr_le hge)
            have hrn : 1 ≤ evalMono (update ρ x n) rest := by
              have := hgr n; omega
            have han := hga n
            have hdiv := nat_div_le_of_dvd hpa (Nat.dvd_lcm_left (periodAtom a) (periodMono rest)) (n := n)
            have hmul : evalAtom (update ρ x n) a * 1 ≤
                evalAtom (update ρ x n) a * evalMono (update ρ x n) rest :=
              Int.mul_le_mul_of_nonneg_left hrn (evalAtom_nonneg (update ρ x n) ha)
            omega

  theorem lemma1_form (ρ : Env) (x : Nat) : ∀ (f : PolyForm), allNonnegForm f →
      isConstAlong ρ x (fun σ => evalForm σ f) ∨
      ∀ n : Nat, (n / periodForm f : Nat) ≤ evalForm (update ρ x n) f - constant f
    | .zero, _ => Or.inl (fun _ _ => rfl)
    | .term .one c rest, ⟨_, hr⟩ => by
      cases lemma1_form ρ x rest hr with
      | inl hcr =>
        left; intro a b; simp [evalForm, evalMono, hcr a b]
      | inr hgr =>
        right; intro n
        have := hgr n
        simp only [evalForm, evalMono, constant, periodForm, periodMono, Int.mul_one,
          Nat.lcm_one_left] at this ⊢
        omega
    | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
      have hpm := periodMono_pos (.cons a r) (wfMono_of_validMono ⟨ha, hmr⟩)
      have hpf := periodForm_pos rest (wfForm_of_allNonneg hr)
      cases lemma1_mono ρ x (.cons a r) ⟨ha, hmr⟩ with
      | inl hcm =>
        cases lemma1_form ρ x rest hr with
        | inl hcr =>
          left; intro u v; simp [evalForm, hcm u v, hcr u v]
        | inr hgr =>
          right; intro n
          have hterm : 0 ≤ c * evalMono (update ρ x n) (.cons a r) :=
            Int.mul_nonneg (by omega) (evalMono_nonneg (update ρ x n) ⟨ha, hmr⟩)
          have hdiv := nat_div_le_of_dvd hpf (Nat.dvd_lcm_right (periodMono (.cons a r)) (periodForm rest)) (n := n)
          have := hgr n
          simp only [evalForm, constant, periodForm]
          omega
      | inr hgm =>
        right; intro n
        have hmn := hgm n
        have hterm : evalMono (update ρ x n) (.cons a r) ≤
            c * evalMono (update ρ x n) (.cons a r) := by
          have h1 : 1 ≤ c := by omega
          have hnn := evalMono_nonneg (update ρ x n) (m := .cons a r) ⟨ha, hmr⟩
          have := Int.mul_le_mul_of_nonneg_right h1 hnn
          omega
        have hrest_ge : constant rest ≤ evalForm (update ρ x n) rest :=
          evalForm_ge_constant (update ρ x n) rest (increasing_of_allNonneg rest hr)
        have hdiv := nat_div_le_of_dvd hpm (Nat.dvd_lcm_left (periodMono (.cons a r)) (periodForm rest)) (n := n)
        simp only [evalForm, constant, periodForm]
        omega
end

/-- Lemma 1 (Thresholds) for general `increasing` forms (allowing a negative constant term `c₀`). -/
theorem lemma1_increasing (ρ : Env) (x : Nat) : ∀ (f : PolyForm), increasing f →
    isConstAlong ρ x (fun σ => evalForm σ f) ∨
    ∀ n : Nat, (n / periodForm f : Nat) ≤ evalForm (update ρ x n) f - constant f
  | .zero, _ => Or.inl (fun _ _ => rfl)
  | .term .one c rest, hr => by
    cases lemma1_increasing ρ x rest hr with
    | inl hcr =>
      left; intro a b; simp [evalForm, evalMono, hcr a b]
    | inr hgr =>
      right; intro n
      have := hgr n
      simp only [evalForm, evalMono, constant, periodForm, periodMono, Int.mul_one,
        Nat.lcm_one_left] at this ⊢
      omega
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
    have hpm := periodMono_pos (.cons a r) (wfMono_of_validMono ⟨ha, hmr⟩)
    have hpf := periodForm_pos rest (wfForm_of_increasing hr)
    cases lemma1_mono ρ x (.cons a r) ⟨ha, hmr⟩ with
    | inl hcm =>
      cases lemma1_increasing ρ x rest hr with
      | inl hcr =>
        left; intro u v; simp [evalForm, hcm u v, hcr u v]
      | inr hgr =>
        right; intro n
        have hterm : 0 ≤ c * evalMono (update ρ x n) (.cons a r) :=
          Int.mul_nonneg (by omega) (evalMono_nonneg (update ρ x n) ⟨ha, hmr⟩)
        have hdiv := nat_div_le_of_dvd hpf (Nat.dvd_lcm_right (periodMono (.cons a r)) (periodForm rest)) (n := n)
        have := hgr n
        simp only [evalForm, constant, periodForm]
        omega
    | inr hgm =>
      right; intro n
      have hmn := hgm n
      have hterm : evalMono (update ρ x n) (.cons a r) ≤
          c * evalMono (update ρ x n) (.cons a r) := by
        have h1 : 1 ≤ c := by omega
        have hnn := evalMono_nonneg (update ρ x n) (m := .cons a r) ⟨ha, hmr⟩
        have := Int.mul_le_mul_of_nonneg_right h1 hnn
        omega
      have hrest_ge : constant rest ≤ evalForm (update ρ x n) rest :=
        evalForm_ge_constant (update ρ x n) rest hr
      have hdiv : n / Nat.lcm (periodMono (.cons a r)) (periodForm rest) ≤ n / periodMono (.cons a r) :=
        nat_div_le_of_dvd hpm (Nat.dvd_lcm_left (periodMono (.cons a r)) (periodForm rest))
      simp only [evalForm, constant, periodForm]
      have hsub : ((n / Nat.lcm (periodMono (.cons a r)) (periodForm rest) : Nat) : Int) ≤
          evalMono (update ρ x n) (.cons a r) :=
        Int.le_trans (Int.ofNat_le.mpr hdiv) hmn
      omega

/-- Corollary of Lemma 1: past `threshold f c`, the truth value of `f < c` never changes along `x`. -/
theorem lemma1_threshold_stable (ρ : Env) (x : Nat) (f : PolyForm) (c : Int)
    (hi : increasing f) {a b : Nat} (ha : threshold f c ≤ a) (hb : threshold f c ≤ b) :
    (evalForm (update ρ x a) f < c) ↔ (evalForm (update ρ x b) f < c) := by
  cases lemma1_increasing ρ x f hi with
  | inl hc =>
    have h := hc a b; dsimp only at h; rw [h]
  | inr hgrow =>
    have hq : 0 < periodForm f := periodForm_pos f (wfForm_of_increasing hi)
    have hnot_lt : ∀ n, threshold f c ≤ n → ¬ (evalForm (update ρ x n) f < c) := by
      intro n hn
      unfold threshold at hn
      have hdiv : (max 0 (c - constant f)).toNat ≤ n / periodForm f := by
        exact (Nat.le_div_iff_mul_le hq).mpr (by rw [Nat.mul_comm] at hn; exact hn)
      have hg := hgrow n
      omega
    exact ⟨fun h => (hnot_lt a ha h).elim, fun h => (hnot_lt b hb h).elim⟩

/-! ## Lemma 2: Periods -/

/-- Exact quotient identity when `q ∣ M`: `M = q * (M / q)`. -/
theorem nat_mul_div_of_dvd {M q : Nat} (h : q ∣ M) : q * (M / q) = M :=
  Nat.mul_div_cancel' h

/-- Clean version requiring `0 < q`. -/
theorem nat_div_dvd_div_of_dvd_pos {M p q : Nat} (hp : 0 < p) (hq : 0 < q)
    (hpq : p ∣ q) (hqM : q ∣ M) :
    (M / q) ∣ (M / p) := by
  obtain ⟨k, hk⟩ := hpq
  obtain ⟨m, hm⟩ := hqM
  refine ⟨k, ?_⟩
  have h1 : M / q = m := by rw [hm, Nat.mul_div_cancel_left _ hq]
  have h2 : M / p = k * m := by
    rw [hm, hk, Nat.mul_assoc, Nat.mul_div_cancel_left _ hp]
  rw [h1, h2]
  exact Nat.mul_comm k m

/-- Helper: `Int.ediv (v0 + d * k) d = v0.ediv d + k` for `d > 0`. -/
theorem int_add_mul_ediv_left (v0 : Int) {d : Nat} (hd : 0 < d) (k : Int) :
    (v0 + (d : Int) * k).ediv (d : Int) = v0.ediv (d : Int) + k := by
  have hd_ne : (d : Int) ≠ 0 := by omega
  change (v0 + (d : Int) * k) / (d : Int) = v0 / (d : Int) + k
  rw [Int.mul_comm (d : Int) k, Int.add_mul_ediv_right _ _ hd_ne]

/-!
Lemma 2 (Periods), strengthened form:
along any arithmetic progression `x = M * t + r` with `period(f) ∣ M`, `f` evaluates as
`f(r) + (M / period(f)) * q(t)` where `q` is a polynomial over `Int` with `q.length ≤ deg_x(f) + 1`.
-/
mutual
  theorem lemma2_atom (ρ : Env) (x : Nat) (M r : Nat) (hM : 0 < M) :
      ∀ (a : Atom), wfAtom a → periodAtom a ∣ M →
      ∃ q : Poly, q.length ≤ degreeAtom x a + 1 ∧
        ∀ t : Nat,
          evalAtom (update ρ x (M * t + r)) a =
            evalAtom (update ρ x r) a + ((M / periodAtom a : Nat) : Int) * polyEval q t
    | .var y, _, _ => by
      by_cases hy : y = x
      · subst hy
        refine ⟨[0, 1], by simp [degreeAtom], ?_⟩
        intro t
        simp [evalAtom, periodAtom, polyEval]
        omega
      · refine ⟨[], by simp [degreeAtom], ?_⟩
        intro t
        simp [evalAtom, hy, polyEval]
    | .floor inner d, ⟨hd, hwf⟩, hdvd => by
      simp only [periodAtom] at hdvd
      have hpi : 0 < periodForm inner := periodForm_pos inner hwf
      have hdi : periodForm inner ∣ M := Nat.dvd_trans (Nat.dvd_mul_left _ d) hdvd
      obtain ⟨q, hqlen, hqeval⟩ := lemma2_form ρ x M r hM inner hwf hdi
      have hd_quot : d ∣ (M / periodForm inner) := by
        obtain ⟨m, hm⟩ := hdvd
        have : M / periodForm inner = d * m := by
          rw [hm, Nat.mul_right_comm, Nat.mul_div_cancel _ hpi]
        exact ⟨m, this⟩
      have hquot_eq : M / periodForm inner = d * (M / (d * periodForm inner)) := by
        obtain ⟨m, hm⟩ := hdvd
        have h1 : M / (d * periodForm inner) = m := by
          rw [hm, Nat.mul_div_cancel_left _ (Nat.mul_pos hd hpi)]
        have h2 : M / periodForm inner = d * m := by
          rw [hm, Nat.mul_right_comm, Nat.mul_div_cancel _ hpi]
        rw [h1, h2]
      refine ⟨q, by simpa [degreeAtom] using hqlen, ?_⟩
      intro t
      have hstep := hqeval t
      rw [hquot_eq, Int.natCast_mul, Int.mul_assoc] at hstep
      simp only [evalAtom, periodAtom]
      rw [hstep, int_add_mul_ediv_left _ hd]

  theorem lemma2_mono (ρ : Env) (x : Nat) (M r : Nat) (hM : 0 < M) :
      ∀ (m : Mono), wfMono m → periodMono m ∣ M →
      ∃ q : Poly, q.length ≤ degreeMono x m + 1 ∧
        ∀ t : Nat,
          evalMono (update ρ x (M * t + r)) m =
            evalMono (update ρ x r) m + ((M / periodMono m : Nat) : Int) * polyEval q t
    | .one, _, _ => ⟨[], by simp [degreeMono], fun _ => by simp [evalMono, polyEval]⟩
    | .cons a rest, ⟨ha, hr⟩, hdvd => by
      simp only [periodMono] at hdvd
      have hpa := periodAtom_pos a ha
      have hpr := periodMono_pos rest hr
      have hpm : 0 < Nat.lcm (periodAtom a) (periodMono rest) := nat_lcm_pos hpa hpr
      have hdvd_a : periodAtom a ∣ M := Nat.dvd_trans (Nat.dvd_lcm_left _ _) hdvd
      have hdvd_r : periodMono rest ∣ M := Nat.dvd_trans (Nat.dvd_lcm_right _ _) hdvd
      obtain ⟨qa, hqa_len, hqa⟩ := lemma2_atom ρ x M r hM a ha hdvd_a
      obtain ⟨qr, hqr_len, hqr⟩ := lemma2_mono ρ x M r hM rest hr hdvd_r
      obtain ⟨ua, hua⟩ := nat_div_dvd_div_of_dvd_pos hpa hpm (Nat.dvd_lcm_left _ _) hdvd
      obtain ⟨ur, hur⟩ := nat_div_dvd_div_of_dvd_pos hpr hpm (Nat.dvd_lcm_right _ _) hdvd
      let va := evalAtom (update ρ x r) a
      let vr := evalMono (update ρ x r) rest
      let K := (M / Nat.lcm (periodAtom a) (periodMono rest) : Nat)
      let p1 := polyScale (vr * (ua : Int)) qa
      let p2 := polyScale (va * (ur : Int)) qr
      let p3 := polyScale ((K : Int) * (ua : Int) * (ur : Int)) (polyMul qa qr)
      refine ⟨polyAdd (polyAdd p1 p2) p3, ?_, ?_⟩
      · have h1 := polyAdd_length_le (polyAdd p1 p2) p3
        have h2 := polyAdd_length_le p1 p2
        have h3 := polyMul_length_le_pred qa qr
        have hp1 : p1.length ≤ degreeAtom x a + 1 := by simp [p1, polyScale_length]; exact hqa_len
        have hp2 : p2.length ≤ degreeMono x rest + 1 := by simp [p2, polyScale_length]; exact hqr_len
        have hp3 : p3.length ≤ degreeAtom x a + degreeMono x rest + 1 := by
          simp only [p3, polyScale_length]
          cases qa with
          | nil => simp [polyMul]
          | cons _ _ =>
            cases qr with
            | nil => simp [polyMul]
            | cons _ _ =>
              simp only [List.length_cons] at h3 hqa_len hqr_len ⊢
              omega
        simp only [degreeMono]
        omega
      · intro t
        simp only [evalMono, periodMono]
        rw [hqa t, hqr t, hua, hur]
        simp only [polyEval_add, polyEval_scale, polyEval_mul, p1, p2, p3, Int.natCast_mul]
        calc
          (va + (K : Int) * (ua : Int) * polyEval qa t) *
              (vr + (K : Int) * (ur : Int) * polyEval qr t)
              = va * vr +
                (K : Int) * (vr * (ua : Int) * polyEval qa t +
                  va * (ur : Int) * polyEval qr t +
                  (K : Int) * (ua : Int) * (ur : Int) * (polyEval qa t * polyEval qr t)) := by
                  rw [Int.add_mul, Int.mul_add, Int.mul_add]
                  rw [Int.mul_add, Int.mul_add]
                  -- rearrange via ring-like associativity/commutativity:
                  have e1 : (K : Int) * (ua : Int) * polyEval qa t * vr =
                      (K : Int) * (vr * (ua : Int) * polyEval qa t) := by
                    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
                  have e2 : va * ((K : Int) * (ur : Int) * polyEval qr t) =
                      (K : Int) * (va * (ur : Int) * polyEval qr t) := by
                    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
                  have e3 : (K : Int) * (ua : Int) * polyEval qa t *
                      ((K : Int) * (ur : Int) * polyEval qr t) =
                      (K : Int) * ((K : Int) * (ua : Int) * (ur : Int) *
                        (polyEval qa t * polyEval qr t)) := by
                    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
                  omega

  theorem lemma2_form (ρ : Env) (x : Nat) (M r : Nat) (hM : 0 < M) :
      ∀ (f : PolyForm), wfForm f → periodForm f ∣ M →
      ∃ q : Poly, q.length ≤ degreeForm x f + 1 ∧
        ∀ t : Nat,
          evalForm (update ρ x (M * t + r)) f =
            evalForm (update ρ x r) f + ((M / periodForm f : Nat) : Int) * polyEval q t
    | .zero, _, _ => ⟨[], by simp [degreeForm], fun _ => by simp [evalForm, polyEval]⟩
    | .term m c rest, ⟨hm, hrest⟩, hdvd => by
      simp only [periodForm] at hdvd
      have hpm := periodMono_pos m hm
      have hpr := periodForm_pos rest hrest
      have hpf : 0 < Nat.lcm (periodMono m) (periodForm rest) := nat_lcm_pos hpm hpr
      have hdvd_m : periodMono m ∣ M := Nat.dvd_trans (Nat.dvd_lcm_left _ _) hdvd
      have hdvd_r : periodForm rest ∣ M := Nat.dvd_trans (Nat.dvd_lcm_right _ _) hdvd
      obtain ⟨qm, hqm_len, hqm⟩ := lemma2_mono ρ x M r hM m hm hdvd_m
      obtain ⟨qr, hqr_len, hqr⟩ := lemma2_form ρ x M r hM rest hrest hdvd_r
      obtain ⟨um, hum⟩ := nat_div_dvd_div_of_dvd_pos hpm hpf (Nat.dvd_lcm_left _ _) hdvd
      obtain ⟨ur, hur⟩ := nat_div_dvd_div_of_dvd_pos hpr hpf (Nat.dvd_lcm_right _ _) hdvd
      let p1 := polyScale (c * (um : Int)) qm
      let p2 := polyScale (ur : Int) qr
      refine ⟨polyAdd p1 p2, ?_, ?_⟩
      · have h1 := polyAdd_length_le p1 p2
        have hp1 : p1.length ≤ degreeMono x m + 1 := by simp [p1, polyScale_length]; exact hqm_len
        have hp2 : p2.length ≤ degreeForm x rest + 1 := by simp [p2, polyScale_length]; exact hqr_len
        simp only [degreeForm]
        omega
      · intro t
        simp only [evalForm, periodForm]
        rw [hqm t, hqr t, hum, hur]
        simp only [polyEval_add, polyEval_scale, p1, p2, Int.natCast_mul]
        rw [Int.mul_add, Int.mul_add]
        have e1 : c * (((M / Nat.lcm (periodMono m) (periodForm rest) : Nat) : Int) * (um : Int) * polyEval qm t) =
            ((M / Nat.lcm (periodMono m) (periodForm rest) : Nat) : Int) * (c * (um : Int) * polyEval qm t) := by
          simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
        have e2 : ((M / Nat.lcm (periodMono m) (periodForm rest) : Nat) : Int) * (ur : Int) * polyEval qr t =
            ((M / Nat.lcm (periodMono m) (periodForm rest) : Nat) : Int) * ((ur : Int) * polyEval qr t) := by
          rw [Int.mul_assoc]
        omega
end

/-- Corollary of Lemma 2: along `x = x₀ + M * t` with `period(f) ∣ M`, `f` is a polynomial in `t` of degree `≤ deg_x(f)`. -/
theorem lemma2_poly_shift (ρ : Env) (x : Nat) (M x0 : Nat) (hM : 0 < M)
    (f : PolyForm) (hwf : wfForm f) (hdvd : periodForm f ∣ M) :
    ∃ p : Poly, p.length ≤ degreeForm x f + 1 ∧
      ∀ t : Nat, evalForm (update ρ x (x0 + M * t)) f = polyEval p t := by
  let r := x0 % M
  let t0 := x0 / M
  obtain ⟨q, hqlen, hqeval⟩ := lemma2_form ρ x M r hM f hwf hdvd
  let base := polyAdd [evalForm (update ρ x r) f] (polyScale ((M / periodForm f : Nat) : Int) q)
  refine ⟨polyShift (t0 : Int) base, ?_, ?_⟩
  · have hsh := polyShift_length_le (t0 : Int) base
    have hb : base.length ≤ max 1 q.length := by
      have h := polyAdd_length_le [evalForm (update ρ x r) f] (polyScale ((M / periodForm f : Nat) : Int) q)
      rw [polyScale_length] at h
      exact h
    omega
  · intro t
    have hidx : x0 + M * t = M * (t + t0) + r := by
      have hx0 : M * t0 + r = x0 := Nat.div_add_mod x0 M
      rw [Nat.mul_add]
      omega
    rw [hidx, hqeval (t + t0), polyEval_shift]
    simp only [base, polyEval_add, polyEval_scale, polyEval, Int.mul_zero, Int.add_zero]
    rw [Int.natCast_add]

/-- Corollary of Lemma 2 for NumPy's affine-floor output formula `(a * s + b) // q` when `q * Q(s) ∣ M`. -/
theorem lemma2_axis_formula (ρ : Env) (x : Nat) (M x0 : Nat) (hM : 0 < M)
    (s : PolyForm) (hwf : wfForm s) (a b : Int) (q : Nat) (hq : 0 < q)
    (hdvd : q * periodForm s ∣ M) :
    ∃ p : Poly, p.length ≤ degreeForm x s + 1 ∧
      ∀ t : Nat,
        (a * evalForm (update ρ x (x0 + M * t)) s + b).ediv (q : Int) = polyEval p t := by
  let r := x0 % M
  let t0 := x0 / M
  have hps : 0 < periodForm s := periodForm_pos s hwf
  have hsi : periodForm s ∣ M := Nat.dvd_trans (Nat.dvd_mul_left _ q) hdvd
  obtain ⟨qs, hqslen, hqseval⟩ := lemma2_form ρ x M r hM s hwf hsi
  have hquot_eq : M / periodForm s = q * (M / (q * periodForm s)) := by
    obtain ⟨m, hm⟩ := hdvd
    have h1 : M / (q * periodForm s) = m := by
      rw [hm, Nat.mul_div_cancel_left _ (Nat.mul_pos hq hps)]
    have h2 : M / periodForm s = q * m := by
      rw [hm, Nat.mul_right_comm, Nat.mul_div_cancel _ hps]
    rw [h1, h2]
  let c0 := (a * evalForm (update ρ x r) s + b).ediv (q : Int)
  let step := a * ((M / (q * periodForm s) : Nat) : Int)
  let base := polyAdd [c0] (polyScale step qs)
  refine ⟨polyShift (t0 : Int) base, ?_, ?_⟩
  · have hsh := polyShift_length_le (t0 : Int) base
    have hb : base.length ≤ max 1 qs.length := by
      have h := polyAdd_length_le [c0] (polyScale step qs)
      rw [polyScale_length] at h
      exact h
    omega
  · intro t
    have hidx : x0 + M * t = M * (t + t0) + r := by
      have hx0 : M * t0 + r = x0 := Nat.div_add_mod x0 M
      rw [Nat.mul_add]
      omega
    rw [hidx, hqseval (t + t0), hquot_eq, Int.natCast_mul]
    have hlin : a * (evalForm (update ρ x r) s + (q : Int) * ((M / (q * periodForm s) : Nat) : Int) * polyEval qs ↑(t + t0)) + b =
        (a * evalForm (update ρ x r) s + b) + (q : Int) * (step * polyEval qs ↑(t + t0)) := by
      rw [Int.mul_add]
      simp only [step, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      omega
    rw [hlin, int_add_mul_ediv_left _ hq, polyEval_shift]
    simp only [base, polyEval_add, polyEval_scale, polyEval, Int.mul_zero, Int.add_zero, c0,
      Int.natCast_add]

/-! ## `neverEqual` and `solve` soundness (matching `tests/deciding.py`) -/

mutual
  def hasFloorAtom : Atom → Bool
    | .var _ => false
    | .floor _ _ => true

  def hasFloorMono : Mono → Bool
    | .one => false
    | .cons a rest => hasFloorAtom a || hasFloorMono rest

  def hasFloorForm : PolyForm → Bool
    | .zero => false
    | .term m _ rest => hasFloorMono m || hasFloorForm rest
end

def nonconstGcd : PolyForm → Nat
  | .zero => 0
  | .term .one _ rest => nonconstGcd rest
  | .term (.cons _ _) c rest => Nat.gcd c.natAbs (nonconstGcd rest)

/-- Matches `tests/deciding.py:never_equal`. -/
def neverEqual (f : PolyForm) : Bool :=
  !hasFloorForm f &&
  let step := nonconstGcd f
  step != 0 && (constant f).emod (step : Int) != 0

theorem dvd_nonconst_sum (ρ : Env) : ∀ (f : PolyForm),
    ((nonconstGcd f : Nat) : Int) ∣ (evalForm ρ f - constant f)
  | .zero => by simp [nonconstGcd, evalForm, constant]
  | .term .one c rest => by
    simp only [nonconstGcd, evalForm, evalMono, constant, Int.mul_one]
    have h := dvd_nonconst_sum ρ rest
    have heq : c + evalForm ρ rest - (c + constant rest) = evalForm ρ rest - constant rest := by omega
    rwa [heq]
  | .term (.cons a r) c rest => by
    simp only [nonconstGcd, evalForm, constant]
    have h1 : ((Nat.gcd c.natAbs (nonconstGcd rest) : Nat) : Int) ∣ c := by
      have hg : Nat.gcd c.natAbs (nonconstGcd rest) ∣ c.natAbs := Nat.gcd_dvd_left _ _
      exact Int.dvd_trans (Int.ofNat_dvd.mpr hg) (Int.natAbs_dvd_self)
    have h2 : ((Nat.gcd c.natAbs (nonconstGcd rest) : Nat) : Int) ∣ (evalForm ρ rest - constant rest) :=
      Int.dvd_trans (Int.ofNat_dvd.mpr (Nat.gcd_dvd_right _ _)) (dvd_nonconst_sum ρ rest)
    have h3 : ((Nat.gcd c.natAbs (nonconstGcd rest) : Nat) : Int) ∣ c * evalMono ρ (.cons a r) :=
      Int.dvd_trans h1 (Int.dvd_mul_right c _)
    have heq : c * evalMono ρ (.cons a r) + evalForm ρ rest - constant rest =
        c * evalMono ρ (.cons a r) + (evalForm ρ rest - constant rest) := by omega
    rw [heq]
    exact Int.dvd_add h3 h2

theorem neverEqual_sound (f : PolyForm) (h : neverEqual f = true) (ρ : Env) :
    evalForm ρ f ≠ 0 := by
  have h_and : (!hasFloorForm f && (nonconstGcd f != 0 && (constant f).emod (nonconstGcd f : Int) != 0)) = true := h
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at h_and
  have hmod_ne : (constant f).emod (nonconstGcd f : Int) ≠ 0 := h_and.2.2
  intro hz
  have hdvd := dvd_nonconst_sum ρ f
  rw [hz, Int.zero_sub] at hdvd
  have hdvdc : ((nonconstGcd f : Nat) : Int) ∣ constant f := (Int.dvd_neg).mp hdvd
  exact hmod_ne (Int.emod_eq_zero_of_dvd hdvdc)

/-- Negate all coefficients of a `PolyForm`. -/
def negForm : PolyForm → PolyForm
  | .zero => .zero
  | .term m c rest => .term m (-c) (negForm rest)

theorem evalForm_negForm (ρ : Env) : ∀ (f : PolyForm),
    evalForm ρ (negForm f) = -evalForm ρ f
  | .zero => by simp [negForm, evalForm]
  | .term m c rest => by
    simp only [negForm, evalForm, evalForm_negForm ρ rest, Int.neg_mul]
    omega

/-- Subtraction of two `PolyForm`s (for representing equality differences). -/
def subForm (a b : PolyForm) : PolyForm :=
  let rec append : PolyForm → PolyForm → PolyForm
    | .zero, q => q
    | .term m c rest, q => .term m c (append rest q)
  append a (negForm b)

theorem evalForm_append (ρ : Env) : ∀ (p q : PolyForm),
    evalForm ρ (subForm.append p q) = evalForm ρ p + evalForm ρ q
  | .zero, _ => by simp [subForm.append, evalForm]
  | .term m c rest, q => by
    simp only [subForm.append, evalForm, evalForm_append ρ rest q]
    omega

theorem wfForm_negForm : ∀ (f : PolyForm), wfForm f → wfForm (negForm f)
  | .zero, _ => trivial
  | .term _ _ rest, ⟨hm, hr⟩ => ⟨hm, wfForm_negForm rest hr⟩

theorem wfForm_append : ∀ (p q : PolyForm), wfForm p → wfForm q → wfForm (subForm.append p q)
  | .zero, _, _, hq => hq
  | .term _ _ rest, q, ⟨hm, hr⟩, hq => ⟨hm, wfForm_append rest q hr hq⟩

theorem wfForm_subForm {a b : PolyForm} (ha : wfForm a) (hb : wfForm b) :
    wfForm (subForm a b) :=
  wfForm_append a (negForm b) ha (wfForm_negForm b hb)

theorem periodForm_negForm : ∀ (f : PolyForm), periodForm (negForm f) = periodForm f
  | .zero => rfl
  | .term _ _ rest => by simp [negForm, periodForm, periodForm_negForm rest]

theorem periodForm_append_dvd (M : Nat) : ∀ (p q : PolyForm),
    periodForm p ∣ M → periodForm q ∣ M → periodForm (subForm.append p q) ∣ M
  | .zero, _, _, hq => hq
  | .term m _ rest, q, hp, hq => by
    simp only [subForm.append, periodForm] at hp ⊢
    exact Nat.lcm_dvd (Nat.dvd_trans (Nat.dvd_lcm_left _ _) hp)
      (periodForm_append_dvd M rest q (Nat.dvd_trans (Nat.dvd_lcm_right _ _) hp) hq)

theorem periodForm_subForm_dvd {M : Nat} {a b : PolyForm}
    (ha : periodForm a ∣ M) (hb : periodForm b ∣ M) :
    periodForm (subForm a b) ∣ M :=
  periodForm_append_dvd M a (negForm b) ha (by rwa [periodForm_negForm])

theorem evalForm_subForm (ρ : Env) (a b : PolyForm) :
    evalForm ρ (subForm a b) = evalForm ρ a - evalForm ρ b := by
  unfold subForm
  rw [evalForm_append, evalForm_negForm, Int.sub_eq_add_neg]

/-! ## Finite Pigeonhole for Lemma 3 -/

/-- Filter `xs` keeping elements satisfying predicate `p`. -/
def countBad (xs : List Nat) (p : Nat → Bool) : Nat :=
  (xs.filter p).length

theorem filter_compl_length (xs : List Nat) (p : Nat → Bool) :
    (xs.filter (fun x => !p x)).length + (xs.filter p).length = xs.length := by
  induction xs with
  | nil => simp
  | cons a as ih =>
    cases hp : p a <;> simp [List.filter, hp] <;> omega

/--
For any finite list of non-identically-zero polynomials `(p_i, d_i)` with `deg p_i ≤ d_i` and
`Σ d_i ≤ E`, the elements of `List.range (d + 1 + E)` where NO `p_i` vanishes form a
duplicate-free list of length at least `d + 1`.
-/
theorem good_indices_length (d E : Nat) (polys : List (Poly × Nat))
    (hdeg : ∀ q ∈ polys, q.1.length ≤ q.2 + 1)
    (hnonzero : ∀ q ∈ polys, ∃ x : Int, polyEval q.1 x ≠ 0)
    (hsum : (polys.map (·.2)).sum ≤ E) :
    let good : List Nat :=
      (List.range (d + 1 + E)).filter (fun t => polys.all (fun q => polyEval q.1 (t : Int) != 0))
    good.Nodup ∧ d + 1 ≤ good.length := by
  have hbad_le : ∀ (qs : List (Poly × Nat)),
      (∀ q ∈ qs, q.1.length ≤ q.2 + 1) →
      (∀ q ∈ qs, ∃ x : Int, polyEval q.1 x ≠ 0) →
      ((List.range (d + 1 + E)).filter (fun t : Nat => qs.any (fun q => polyEval q.1 (t : Int) == 0))).length ≤
        (qs.map (·.2)).sum := by
    intro qs
    induction qs with
    | nil =>
      intro _ _; simp
    | cons q qs ih =>
      intro hdq hnq
      have hq_deg := hdq q (List.mem_cons_self _ _)
      have hq_nz := hnq q (List.mem_cons_self _ _)
      have hqs_ih := ih
        (fun q' h => hdq q' (List.mem_cons_of_mem _ h))
        (fun q' h => hnq q' (List.mem_cons_of_mem _ h))
      let badQ : List Nat := (List.range (d + 1 + E)).filter (fun t : Nat => polyEval q.1 (t : Int) == 0)
      let badQs : List Nat := (List.range (d + 1 + E)).filter (fun t : Nat => qs.any (fun q' => polyEval q'.1 (t : Int) == 0))
      have hbadQ_le : badQ.length ≤ q.2 := by
        let pts : List Int := badQ.map (fun t : Nat => (t : Int))
        have hnd_range : (List.range (d + 1 + E)).Nodup := List.nodup_range (n := d + 1 + E)
        have hnd_badQ : badQ.Nodup := hnd_range.filter _
        have hnd_pts : pts.Nodup := List.Pairwise.map (fun t : Nat => (t : Int))
          (fun _ _ hne heq => hne (Int.ofNat.inj heq)) hnd_badQ
        have hroots : ∀ r ∈ pts, polyEval q.1 r = 0 := by
          intro r hr
          obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hr
          have hb := (List.mem_filter.mp ht).2
          exact beq_iff_eq.mp hb
        have hlen := poly_roots_length_le q.1 q.2 pts hnd_pts hq_deg hroots hq_nz
        have hpts_len : pts.length = badQ.length := List.length_map _ _
        omega
      have hunion :
          ((List.range (d + 1 + E)).filter (fun t : Nat => (q :: qs).any (fun q' => polyEval q'.1 (t : Int) == 0))).length ≤
            badQ.length + badQs.length := by
        have hsub : ∀ (xs : List Nat) (p1 p2 : Nat → Bool),
            (xs.filter (fun t => p1 t || p2 t)).length ≤
              (xs.filter p1).length + (xs.filter p2).length := by
          intro xs p1 p2
          induction xs with
          | nil => simp
          | cons a as iha =>
            cases h1 : p1 a <;> cases h2 : p2 a <;> simp [List.filter, h1, h2] <;> omega
        exact hsub (List.range (d + 1 + E))
          (fun t : Nat => polyEval q.1 (t : Int) == 0)
          (fun t : Nat => qs.any (fun q' => polyEval q'.1 (t : Int) == 0))
      have hsum_cons : ((q :: qs).map (·.2)).sum = q.2 + (qs.map (·.2)).sum := rfl
      have hqs_le : badQs.length ≤ (qs.map (·.2)).sum := hqs_ih
      omega
  intro good
  have hnd : good.Nodup := (List.nodup_range (n := d + 1 + E)).filter _
  refine ⟨hnd, ?_⟩
  have hcompl := filter_compl_length (List.range (d + 1 + E))
    (fun t : Nat => polys.any (fun q => polyEval q.1 (t : Int) == 0))
  have hall_eq : ∀ (qs : List (Poly × Nat)) (t : Nat),
      qs.all (fun q => polyEval q.1 (t : Int) != 0) =
      !(qs.any (fun q => polyEval q.1 (t : Int) == 0)) := by
    intro qs t
    induction qs with
    | nil => rfl
    | cons q qs ih =>
      simp only [List.all_cons, List.any_cons, Bool.not_or, ih]
      cases h : (polyEval q.1 (t : Int) == 0) <;> simp [bne, h]
  have heq_good : good = (List.range (d + 1 + E)).filter
      (fun t : Nat => !(polys.any (fun q => polyEval q.1 (t : Int) == 0))) := by
    apply List.filter_congr
    intro t _
    exact hall_eq polys t
  rw [heq_good]
  have hb := hbad_le polys hdeg hnonzero
  rw [List.length_range] at hcompl
  omega

/-! ## Questions, `Compares`, Assumption, `side`, and Main Theorem -/

/-- What the oracle (NumPy) compares on operand sizes: the trusted assumption. -/
structure Compares where
  /-- Threshold comparisons `(axisIdx, c)` asking `s[axisIdx] < c`. -/
  below : List (Nat × Int)
  /-- Axis divisors `(axisIdx, q)` with `q ≥ 1` (slice steps; default 1). -/
  divisor : List (Nat × Nat)
  /-- Pairs of axes `(a, b)` compared for equality `s[a] = s[b]`. -/
  equal : List (Nat × Nat)

def Compares.divisorOf (cmp : Compares) (axis : Nat) : Nat :=
  match cmp.divisor.find? (fun p => p.1 == axis) with
  | some (_, q) => if q = 0 then 1 else q
  | none => 1

theorem Compares.divisorOf_pos (cmp : Compares) (axis : Nat) : 0 < cmp.divisorOf axis := by
  unfold Compares.divisorOf
  cases cmp.divisor.find? (fun p => p.1 == axis) with
  | none => simp
  | some p =>
    by_cases h : p.2 = 0 <;> simp [h] <;> omega

/-- An oracle outcome: either an exception class id or a concrete output shape. -/
inductive Outcome where
  | raised (exc : Nat)
  | shape (dims : List Int)
  deriving Repr, BEq

/-- A rule's answer: `known` (list of optional `PolyForm`s, `none` = `ANY`) or `refused`. -/
inductive Answer where
  | known (claim : List (Option PolyForm))
  | refused (exc : Nat)
  deriving Repr

/-- An affine-floor output formula `(a * s[src] + b) // q` (constant when `src = none`). -/
structure AxisFormula where
  src : Option Nat
  coeff : Int
  bias : Int

def evalAxisFormula (cmp : Compares) (sizes : List PolyForm) (ρ : Env) (af : AxisFormula) : Int :=
  match af.src with
  | none => af.bias
  | some i =>
    let s := sizes.getD i .zero
    (af.coeff * evalForm ρ s + af.bias).ediv (cmp.divisorOf i : Int)

/-- Two assignments lie in the same piece when every comparison in `cmp` evaluates identically. -/
def samePiece (cmp : Compares) (sizes : List PolyForm) (ρ1 ρ2 : Env) : Prop :=
  (∀ bc ∈ cmp.below,
    (evalForm ρ1 (sizes.getD bc.1 .zero) < bc.2) ↔
    (evalForm ρ2 (sizes.getD bc.1 .zero) < bc.2)) ∧
  (∀ ab ∈ cmp.equal,
    (evalForm ρ1 (sizes.getD ab.1 .zero) = evalForm ρ1 (sizes.getD ab.2 .zero)) ↔
    (evalForm ρ2 (sizes.getD ab.1 .zero) = evalForm ρ2 (sizes.getD ab.2 .zero)))

/-- Valid assignment: every size in `domain` is non-negative. -/
def isValid (domain : List PolyForm) (ρ : Env) : Prop :=
  ∀ f ∈ domain, 0 ≤ evalForm ρ f

/--
The trusted assumption on NumPy:
on any piece (equivalence class of `samePiece`), the oracle either raises one fixed exception
class on all valid points of the piece, or returns one fixed rank whose every axis is a
fixed `AxisFormula` `(a * s[i] + b) // divisorOf i` (or a constant).
-/
def ObeysAssumption (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) : Prop :=
  ∀ ρ0 : Env,
    (∃ exc : Nat, ∀ ρ : Env, samePiece cmp sizes ρ0 ρ → isValid domain ρ → oracle ρ = .raised exc) ∨
    (∃ fs : List AxisFormula,
      (∀ af ∈ fs, ∀ i, af.src = some i → i < sizes.length) ∧
      ∀ ρ : Env, samePiece cmp sizes ρ0 ρ → isValid domain ρ →
        oracle ρ = .shape (fs.map (evalAxisFormula cmp sizes ρ)))

/-- Agreement between an oracle outcome and a rule's `Answer` at assignment `ρ`. -/
def agrees (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer) (ρ : Env) : Prop :=
  isValid domain ρ →
  match answer with
  | .refused exc => oracle ρ = .raised exc
  | .known claim =>
    ∃ dims : List Int, oracle ρ = .shape dims ∧
      dims.length = claim.length ∧
      ∀ k : Nat, ∀ hk : k < claim.length,
        match claim[k] with
        | none => True
        | some f => dims.getD k 0 = evalForm ρ f

/-! ### Verified `side` computation (matching `tests/deciding.py:_side`) -/

def claimForms : Answer → List PolyForm
  | .refused _ => []
  | .known claim => claim.filterMap id

def isKnown : Answer → Bool
  | .known _ => true
  | .refused _ => false

/--
`side = T + M * (d + 1 + E)` for variable `x`, matching `tests/deciding.py:_side` line-for-line.
-/
def computeSide (sizes : List PolyForm) (domain : List PolyForm) (answer : Answer)
    (cmp : Compares) (x : Nat) (zeros : Nat) : Nat :=
  let (t1, m1, d1) := sizes.enum.foldl (fun (acc : Nat × Nat × Nat) (pair : Nat × PolyForm) =>
    let (t, m, d) := acc
    let (axis, f) := pair
    if mentionsForm x f then
      let m' := Nat.lcm m (periodForm f * cmp.divisorOf axis)
      let t' := (cmp.below.filter (fun bc => bc.1 == axis)).foldl
        (fun tb bc => max tb (threshold f bc.2)) t
      let d' := if isKnown answer then max d (degreeForm x f) else d
      (t', m', d')
    else
      acc) (0, 1, 0)
  let t2 := domain.foldl (fun tb f =>
    if mentionsForm x f then max tb (threshold f 0) else tb) t1
  let (m2, d2) := (claimForms answer).foldl (fun (acc : Nat × Nat) f =>
    let (m, d) := acc
    if mentionsForm x f then
      (Nat.lcm m (periodForm f), max d (degreeForm x f))
    else
      acc) (m1, d1)
  t2 + m2 * (d2 + 1 + zeros)

/-! ### Helper: `evalForm` is independent of `x` when `¬ mentionsForm x f` -/

mutual
  theorem evalAtom_update_not_mentions (ρ : Env) (x v : Nat) :
      ∀ (a : Atom), mentionsAtom x a = false → evalAtom (update ρ x v) a = evalAtom ρ a
    | .var y, h => by
      simp only [mentionsAtom, beq_eq_false_iff_ne] at h
      simp [evalAtom, h]
    | .floor inner d, h => by
      simp only [mentionsAtom] at h
      simp [evalAtom, evalForm_update_not_mentions ρ x v inner h]

  theorem evalMono_update_not_mentions (ρ : Env) (x v : Nat) :
      ∀ (m : Mono), mentionsMono x m = false → evalMono (update ρ x v) m = evalMono ρ m
    | .one, _ => rfl
    | .cons a rest, h => by
      simp only [mentionsMono, Bool.or_eq_false_iff] at h
      simp [evalMono, evalAtom_update_not_mentions ρ x v a h.1,
        evalMono_update_not_mentions ρ x v rest h.2]

  theorem evalForm_update_not_mentions (ρ : Env) (x v : Nat) :
      ∀ (f : PolyForm), mentionsForm x f = false → evalForm (update ρ x v) f = evalForm ρ f
    | .zero, _ => rfl
    | .term m c rest, h => by
      simp only [mentionsForm, Bool.or_eq_false_iff] at h
      simp [evalForm, evalMono_update_not_mentions ρ x v m h.1,
        evalForm_update_not_mentions ρ x v rest h.2]
end

/-! ### Line parameters & Lemma 3 (One line) -/

/-- Bundles the exact inequalities guaranteed by `T`, `M`, `d`, `E` along variable `x`. -/
structure LineParams (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  E : Nat
  hM_pos : 0 < M
  h_domain_inc : ∀ f ∈ domain, increasing f
  h_sizes_inc : ∀ f ∈ sizes, increasing f
  h_claim_wf : ∀ f ∈ claimForms answer, wfForm f
  h_T_below : ∀ bc ∈ cmp.below, threshold (sizes.getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ domain, threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, (i < sizes.length) →
    periodForm (sizes.getD i .zero) * cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms answer, periodForm f ∣ M
  h_d_sizes : isKnown answer = true → ∀ i : Nat, i < sizes.length →
    degreeForm x (sizes.getD i .zero) ≤ d
  h_d_claim : ∀ f ∈ claimForms answer, degreeForm x f ≤ d
  /-- Every non-settled compared pair is in `unsettled` and has degree sum `≤ E`. -/
  unsettled : List (Nat × Nat)
  h_settled : ∀ ab ∈ cmp.equal, ab ∉ unsettled →
    (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) = evalForm ρ (sizes.getD ab.2 .zero)) ∨
    (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) ≠ evalForm ρ (sizes.getD ab.2 .zero))
  h_E_sum : (unsettled.map (fun ab =>
    degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)))).sum ≤ E

/-- Whether `ρ` lies in the zero-set `Z` of some unsettled compared pair. -/
def inZeroSet (sizes : List PolyForm) (unsettled : List (Nat × Nat)) (ρ : Env) : Prop :=
  ∃ ab ∈ unsettled, evalForm ρ (sizes.getD ab.1 .zero) = evalForm ρ (sizes.getD ab.2 .zero)

/--
Helper: for `p : List (Poly × Nat)` representing the unsettled pairs that are NOT identically zero
on the residue class `x_t = x0 + M * t`, every pair in `unsettled` agrees on equality status
between any two non-exceptional `t1, t2`.
-/
theorem lemma3_one_line
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (x : Nat) (lp : LineParams cmp sizes domain answer x)
    (h_assume : ObeysAssumption oracle cmp sizes domain)
    (ρ : Env)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_on_Z : ∀ n : Nat, inZeroSet sizes lp.unsettled (update ρ x n) →
      agrees oracle domain answer (update ρ x n))
    (h_on_bound : ∀ n : Nat, n < lp.T + lp.M * (lp.d + 1 + lp.E) →
      agrees oracle domain answer (update ρ x n)) :
    ∀ n : Nat, agrees oracle domain answer (update ρ x n) := by
  intro n
  -- Values below T are directly inside the bound.
  by_cases hnT : n < lp.T
  · exact h_on_bound n (by omega)
  -- Values on the zero-set Z are covered by h_on_Z.
  by_cases hnZ : inZeroSet sizes lp.unsettled (update ρ x n)
  · exact h_on_Z n hnZ
  -- Otherwise n ≥ T and n is outside Z. Pick x0 ∈ [T, T + M) with x0 % M = n % M.
  have hnT : lp.T ≤ n := Nat.le_of_not_lt hnT
  let r := (n - lp.T) % lp.M
  let x0 := lp.T + r
  let tn := (n - lp.T) / lp.M
  have hM_pos := lp.hM_pos
  have hr_lt : r < lp.M := Nat.mod_lt _ hM_pos
  have hx0_ge_T : lp.T ≤ x0 := Nat.le_add_right _ _
  have hx0_lt : x0 < lp.T + lp.M := by omega
  have hn_eq : x0 + lp.M * tn = n := by
    have hdiv := Nat.div_add_mod (n - lp.T) lp.M
    dsimp only [x0, r, tn]
    omega
  -- Check validity along the class x0 + M * t: by Lemma 1, validity is constant on all t!
  have h_valid_const : ∀ t1 t2 : Nat,
      isValid domain (update ρ x (x0 + lp.M * t1)) ↔
      isValid domain (update ρ x (x0 + lp.M * t2)) := by
    intro t1 t2
    constructor <;> intro hv f hf
    · have hi := lp.h_domain_inc f hf
      have hth := lp.h_T_domain f hf
      have h1ge : threshold f 0 ≤ x0 + lp.M * t1 := Nat.le_trans hth (Nat.le_trans hx0_ge_T (Nat.le_add_right _ _))
      have h2ge : threshold f 0 ≤ x0 + lp.M * t2 := Nat.le_trans hth (Nat.le_trans hx0_ge_T (Nat.le_add_right _ _))
      have hst := lemma1_threshold_stable ρ x f 0 hi h1ge h2ge
      have h1 := hv f hf
      have hnot : ¬ (evalForm (update ρ x (x0 + lp.M * t1)) f < 0) := by omega
      have hnot2 : ¬ (evalForm (update ρ x (x0 + lp.M * t2)) f < 0) := fun h => hnot (hst.mpr h)
      omega
    · have hi := lp.h_domain_inc f hf
      have hth := lp.h_T_domain f hf
      have h1ge : threshold f 0 ≤ x0 + lp.M * t1 := Nat.le_trans hth (Nat.le_trans hx0_ge_T (Nat.le_add_right _ _))
      have h2ge : threshold f 0 ≤ x0 + lp.M * t2 := Nat.le_trans hth (Nat.le_trans hx0_ge_T (Nat.le_add_right _ _))
      have hst := lemma1_threshold_stable ρ x f 0 hi h1ge h2ge
      have h2 := hv f hf
      have hnot : ¬ (evalForm (update ρ x (x0 + lp.M * t2)) f < 0) := by omega
      have hnot1 : ¬ (evalForm (update ρ x (x0 + lp.M * t1)) f < 0) := fun h => hnot (hst.mp h)
      omega
  -- If n is not valid, agrees holds vacuously!
  intro hvalid_n
  have hvalid_all : ∀ t : Nat, isValid domain (update ρ x (x0 + lp.M * t)) := fun t =>
    (h_valid_const tn t).mp (by rwa [hn_eq])
  -- Helper: get polynomial representation of any size difference on the class.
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
  -- Build polynomial for each unsettled pair difference.
  have h_diff_poly : ∀ ab ∈ lp.unsettled,
      ∃ p : Poly, p.length ≤ degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) + 1 ∧
        ∀ t : Nat, evalForm (update ρ x (x0 + lp.M * t))
            (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) = polyEval p t := by
    intro ab _
    exact lemma2_poly_shift ρ x lp.M x0 hM_pos _
      (wfForm_subForm (h_size_wf ab.1) (h_size_wf ab.2))
      (periodForm_subForm_dvd (h_size_dvd ab.1) (h_size_dvd ab.2))
  -- Pick bad polynomials for unsettled pairs that are NOT identically zero on the class.
  -- Since n is not in Z, in fact NONE of the unsettled pairs can be identically zero on the class!
  have h_unsettled_all_nz : ∀ ab ∈ lp.unsettled,
      ∃ p : Poly, p.length ≤ degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) + 1 ∧
        (∀ t : Nat, evalForm (update ρ x (x0 + lp.M * t))
            (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)) = polyEval p t) ∧
        (∃ z : Int, polyEval p z ≠ 0) := by
    intro ab hab
    obtain ⟨p, hplen, hpeval⟩ := h_diff_poly ab hab
    refine ⟨p, hplen, hpeval, ⟨(tn : Int), ?_⟩⟩
    intro hz
    have he := hpeval tn
    rw [hz, hn_eq, evalForm_subForm] at he
    exact hnZ ⟨ab, hab, by omega⟩
  -- Collect the list of (p, deg) pairs using Classical.choose.
  let badPolys : List (Poly × Nat) := lp.unsettled.map (fun ab =>
    if h : ab ∈ lp.unsettled then
      let p := Classical.choose (h_unsettled_all_nz ab h)
      (p, degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero)))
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
  -- Apply finite pigeonhole to obtain ≥ d + 1 good indices in [0, d + 1 + E).
  obtain ⟨hgood_nd, hgood_len⟩ := good_indices_length lp.d lp.E badPolys h_bp_deg h_bp_nz h_bp_sum
  let good : List Nat := (List.range (lp.d + 1 + lp.E)).filter
    (fun t => badPolys.all (fun q => polyEval q.1 (t : Int) != 0))
  -- Every good t lies in the exact same piece as tn!
  have h_same_piece : ∀ t ∈ good,
      samePiece cmp sizes (update ρ x (x0 + lp.M * tn)) (update ρ x (x0 + lp.M * t)) := by
    intro t ht
    constructor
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
              degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero))) ∈ badPolys := by
            apply List.mem_map.mpr
            exact ⟨ab, hu, by simp [dif_pos hu]⟩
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
  -- Every good t is strictly below T + M * (d + 1 + E), so agrees holds at every good t!
  have h_good_agrees : ∀ t ∈ good, agrees oracle domain answer (update ρ x (x0 + lp.M * t)) := by
    intro t ht
    have htr : t < lp.d + 1 + lp.E := List.mem_range.mp (List.mem_filter.mp ht).1
    have h1 : x0 + lp.M * t < lp.T + lp.M * (lp.d + 1 + lp.E) := by
      have hm1 : lp.M * (t + 1) ≤ lp.M * (lp.d + 1 + lp.E) := Nat.mul_le_mul_left lp.M htr
      rw [Nat.mul_succ] at hm1
      omega
    exact h_on_bound (x0 + lp.M * t) h1
  -- Obtain at least one good point t_star (since good.length ≥ d + 1 ≥ 1).
  have hgood_nonempty : ∃ t_star, t_star ∈ good := by
    have hlen' : lp.d + 1 ≤ good.length := hgood_len
    cases hg : good with
    | nil =>
      rw [hg] at hlen'
      simp at hlen'
    | cons t ts => exact ⟨t, List.mem_cons_self _ _⟩
  obtain ⟨t_star, ht_star⟩ := hgood_nonempty
  -- Apply the trusted NumPy assumption to the piece of (x0 + M * tn).
  rw [← hn_eq]
  cases h_assume (update ρ x (x0 + lp.M * tn)) with
  | inl hraised =>
    obtain ⟨exc, hexc⟩ := hraised
    have h_tn_eq : oracle (update ρ x (x0 + lp.M * tn)) = .raised exc :=
      hexc _ (⟨fun _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩) (by rwa [hn_eq])
    have h_ts_eq : oracle (update ρ x (x0 + lp.M * t_star)) = .raised exc :=
      hexc _ (h_same_piece t_star ht_star) (hvalid_all t_star)
    have h_ts_ag := h_good_agrees t_star ht_star (hvalid_all t_star)
    cases answer with
    | refused e =>
      simp only [agrees] at h_ts_ag ⊢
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
        .shape (fs.map (evalAxisFormula cmp sizes (update ρ x (x0 + lp.M * tn)))) :=
      hfs _ (⟨fun _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩) (by rwa [hn_eq])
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
      refine ⟨fs.map (evalAxisFormula cmp sizes (update ρ x (x0 + lp.M * tn))), h_tn_eq, ?_, ?_⟩
      · simpa using hlen_s
      · intro k hk
        cases hck : claim[k] with
        | none => trivial
        | some f =>
          -- Both sides are polynomials in t of degree ≤ d that agree on all t ∈ good (≥ d + 1 distinct points)!
          have hk_fs : k < fs.length := by
            have : fs.length = claim.length := by
              rw [← hlen_s, List.length_map]
            omega
          let af := fs[k]
          -- Get polynomial for lhs = evalAxisFormula cmp sizes (x0 + M * t) af
          have h_lhs_poly : ∃ p1 : Poly, p1.length ≤ lp.d + 1 ∧
              ∀ t : Nat, evalAxisFormula cmp sizes (update ρ x (x0 + lp.M * t)) af = polyEval p1 t := by
            cases hsrc : af.src with
            | none =>
              refine ⟨[af.bias], by simp, ?_⟩
              intro t; simp [evalAxisFormula, hsrc, polyEval]
            | some i =>
              have hi : i < sizes.length := hfs_bounds af (List.getElem_mem hk_fs) i hsrc
              have hwf_i := h_size_wf i
              have hdvd_i : cmp.divisorOf i * periodForm (sizes.getD i .zero) ∣ lp.M := by
                rw [Nat.mul_comm]; exact lp.h_M_sizes i hi
              have hdeg_i : degreeForm x (sizes.getD i .zero) ≤ lp.d :=
                lp.h_d_sizes rfl i hi
              obtain ⟨p1, hp1len, hp1eval⟩ := lemma2_axis_formula ρ x lp.M x0 hM_pos
                (sizes.getD i .zero) hwf_i af.coeff af.bias (cmp.divisorOf i)
                (cmp.divisorOf_pos i) hdvd_i
              refine ⟨p1, Nat.le_trans hp1len (by omega), ?_⟩
              intro t; simpa [evalAxisFormula, hsrc] using hp1eval t
          -- Get polynomial for rhs = evalForm (x0 + M * t) f
          have hf_mem : f ∈ claimForms (.known claim) := by
            unfold claimForms
            apply List.mem_filterMap.mpr
            exact ⟨some f, hck ▸ List.getElem_mem hk, rfl⟩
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
            have hgetD : (fs.map (evalAxisFormula cmp sizes (update ρ x (x0 + lp.M * t)))).getD k 0 =
                evalAxisFormula cmp sizes (update ρ x (x0 + lp.M * t)) af := by
              simp [List.getD, hk_fs, af]
            rw [hgetD] at this
            rw [← hp1eval t, ← hp2eval t, this]
          have hall_eq := poly_eq_of_agree p1 p2 lp.d pts hpts_nd hp1len hp2len' hpts_len hagree_pts (tn : Int)
          have hgetD_n : (fs.map (evalAxisFormula cmp sizes (update ρ x (x0 + lp.M * tn)))).getD k 0 =
              evalAxisFormula cmp sizes (update ρ x (x0 + lp.M * tn)) af := by
            simp [List.getD, hk_fs, af]
          dsimp only
          rw [hgetD_n, hp1eval tn, hp2eval tn, hall_eq]

/-! ## Main Theorem: Deciding Set Soundness -/

/--
Grid induction (matching `docs/internals/deciding.md` "The proof"):
if for every variable `x ∈ vars`, agreeing for `x < B x` along any line of `x` implies agreeing
for all `x : Nat`, then agreeing on the finite grid `∀ x ∈ vars, ρ x < B x` implies agreeing
on ALL assignments `ρ : Env`.
-/
theorem grid_sound (vars : List Nat) (B : Nat → Nat) (P : Env → Prop)
    (h_line : ∀ x ∈ vars, ∀ ρ : Env,
      (∀ v < B x, P (update ρ x v)) → ∀ v : Nat, P (update ρ x v))
    (h_grid : ∀ ρ : Env, (∀ x ∈ vars, ρ x < B x) → P ρ) :
    ∀ ρ : Env, P ρ := by
  induction vars generalizing P with
  | nil =>
    intro ρ
    exact h_grid ρ (fun _ h => (List.not_mem_nil _ h).elim)
  | cons x xs ih =>
    have h_partial : ∀ ρ : Env, (∀ y ∈ xs, ρ y < B y) → P ρ := by
      intro ρ hxs
      have hself : update ρ x (ρ x) = ρ := by
        funext y; by_cases hy : y = x <;> simp [update, hy]
      rw [← hself]
      apply h_line x (List.mem_cons_self _ _) ρ
      intro v hv
      apply h_grid (update ρ x v)
      intro y hy
      cases List.mem_cons.mp hy with
      | inl hyx => subst hyx; simpa using hv
      | inr hys =>
        by_cases hyx : y = x
        · subst hyx; simpa using hv
        · simpa [hyx] using hxs y hys
    have h_line_xs : ∀ y ∈ xs, ∀ ρ : Env,
        (∀ v < B y, P (update ρ y v)) → ∀ v : Nat, P (update ρ y v) :=
      fun y hy => h_line y (List.mem_cons_of_mem _ hy)
    exact ih P h_line_xs h_partial

/--
Soundness of linear elimination (`tests/deciding.py:solve`):
if `diff = c * var(y) + rest` with `c = 1` or `c = -1` and `rest` does not mention `y`,
then `diff = 0` holds at `ρ` if and only if `ρ y = eval ρ h`, where `h = -rest` (for `c = 1`)
or `h = rest` (for `c = -1`).
-/
theorem solve_sound (diff rest : PolyForm) (y : Nat) (c : Int) (ρ : Env)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval : evalForm ρ diff = c * (ρ y : Int) + evalForm ρ rest)
    (h_unit : c = 1 ∨ c = -1) :
    let h := if c = 1 then negForm rest else rest
    (evalForm ρ diff = 0) ↔ ((ρ y : Int) = evalForm (update ρ y 0) h) := by
  have hrest_eq : evalForm (update ρ y 0) rest = evalForm ρ rest :=
    evalForm_update_not_mentions ρ y 0 rest h_no_mention
  intro h
  cases h_unit with
  | inl hc1 =>
    subst hc1
    simp only [h, if_true, evalForm_negForm, hrest_eq, h_eval, Int.one_mul]
    omega
  | inr hcm1 =>
    subst hcm1
    simp only [h, if_neg (by decide : (-1 : Int) ≠ 1), hrest_eq, h_eval]
    omega

/--
Main Theorem (Deciding Set Soundness):
for any question with variables `vars`, grid bounds `B`, line parameters for every variable `x ∈ vars`,
and agreement on the zero-set `Z` given as the hypothesis `h_on_Z` (the written proof gets it by
induction on the number of variables, over the solved equalities),
agreement on the finite grid `∀ x ∈ vars, ρ x < B x` (where `B x = T + M * (d + 1 + E)`)
implies agreement at EVERY assignment `ρ : Env`.
-/
theorem deciding_set_sound
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (vars : List Nat)
    (lp : ∀ x : Nat, LineParams cmp sizes domain answer x)
    (h_assume : ObeysAssumption oracle cmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agrees oracle domain answer ρ)
    (h_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agrees oracle domain answer ρ) :
    ∀ ρ : Env, agrees oracle domain answer ρ := by
  let B := fun x => (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)
  exact grid_sound vars B (agrees oracle domain answer)
    (fun x hx ρ hbound =>
      lemma3_one_line oracle cmp sizes domain answer x (lp x) h_assume ρ h_wf_out
        (fun n hnZ => h_on_Z x hx (update ρ x n) hnZ)
        hbound)
    h_grid

/--
Unfolds `computeSide`: it is `T + M * (d + 1 + zeros)`, with `T`, `M` and `d` the results of the
folds below. The statement does not mention `LineParams`.
-/
theorem computeSide_eq_grid_bound
    (sizes domain : List PolyForm) (answer : Answer) (cmp : Compares) (x zeros : Nat) :
    computeSide sizes domain answer cmp x zeros =
      let (t1, m1, d1) := sizes.enum.foldl (fun (acc : Nat × Nat × Nat) (pair : Nat × PolyForm) =>
        let (t, m, d) := acc
        let (axis, f) := pair
        if mentionsForm x f then
          let m' := Nat.lcm m (periodForm f * cmp.divisorOf axis)
          let t' := (cmp.below.filter (fun bc => bc.1 == axis)).foldl
            (fun tb bc => max tb (threshold f bc.2)) t
          let d' := if isKnown answer then max d (degreeForm x f) else d
          (t', m', d')
        else
          acc) (0, 1, 0)
      let t2 := domain.foldl (fun tb f =>
        if mentionsForm x f then max tb (threshold f 0) else tb) t1
      let (m2, d2) := (claimForms answer).foldl (fun (acc : Nat × Nat) f =>
        let (m, d) := acc
        if mentionsForm x f then
          (Nat.lcm m (periodForm f), max d (degreeForm x f))
        else
          acc) (m1, d1)
      t2 + m2 * (d2 + 1 + zeros) := rfl

/-! ## Generalized Multi-Axis Output Expressions (`PolyAxisExpr`) -/

/--
Generalized multi-axis output expression over operand sizes:
- `const c`: integer constant `c`,
- `axisFloor i a b`: single-axis affine-floor `(a * s[i] + b) // divisorOf i`,
- `add e1 e2`: sum of two output expressions (`concatenate`, `hstack`, `vstack`, `dstack`,
  `column_stack`, `pad`, `diff` with `prepend`/`append`, `repeat` by counts),
- `mul e1 e2`: product of two output expressions (`outer`, `tile`, `repeat`, and
  `concatenate`/`cumulative`/`partition`/`argpartition` with `axis=None`).
-/
inductive PolyAxisExpr : Type where
  | const (c : Int)
  | axisFloor (axis : Nat) (coeff : Int) (bias : Int)
  | add (e1 e2 : PolyAxisExpr)
  | mul (e1 e2 : PolyAxisExpr)
  deriving Repr, BEq

/-- Evaluate a `PolyAxisExpr` against operand size forms `sizes` under assignment `ρ`. -/
def evalPolyAxisExpr (cmp : Compares) (sizes : List PolyForm) (ρ : Env) : PolyAxisExpr → Int
  | .const c => c
  | .axisFloor i a b =>
    let s := sizes.getD i .zero
    (a * evalForm ρ s + b).ediv (cmp.divisorOf i : Int)
  | .add e1 e2 => evalPolyAxisExpr cmp sizes ρ e1 + evalPolyAxisExpr cmp sizes ρ e2
  | .mul e1 e2 => evalPolyAxisExpr cmp sizes ρ e1 * evalPolyAxisExpr cmp sizes ρ e2

/-- Every axis index referenced by a `PolyAxisExpr` lies in `[0, n)`. -/
def polyAxisInBounds (n : Nat) : PolyAxisExpr → Prop
  | .const _ => True
  | .axisFloor i _ _ => i < n
  | .add e1 e2 => polyAxisInBounds n e1 ∧ polyAxisInBounds n e2
  | .mul e1 e2 => polyAxisInBounds n e1 ∧ polyAxisInBounds n e2

/--
Degree upper bound of a `PolyAxisExpr` in variable `x` given operand size forms `sizes`:
constants have degree `0`, `axisFloor i` has degree `degreeForm x sizes[i]`,
sums take `max`, and products take `+`.
-/
def polyAxisDegree (sizes : List PolyForm) (x : Nat) : PolyAxisExpr → Nat
  | .const _ => 0
  | .axisFloor i _ _ => degreeForm x (sizes.getD i .zero)
  | .add e1 e2 => max (polyAxisDegree sizes x e1) (polyAxisDegree sizes x e2)
  | .mul e1 e2 => polyAxisDegree sizes x e1 + polyAxisDegree sizes x e2

/-- Maximum single-axis degree in `x` across `sizes`. -/
def maxAxisDegree (sizes : List PolyForm) (x : Nat) : Nat :=
  sizes.foldl (fun d f => max d (degreeForm x f)) 0

/-- Maximum `polyAxisDegree` in `x` across a list of `PolyAxisExpr`s. -/
def maxPolyAxisDegree (sizes : List PolyForm) (exprs : List PolyAxisExpr) (x : Nat) : Nat :=
  exprs.foldl (fun d e => max d (polyAxisDegree sizes x e)) 0

/-- Embed a legacy single-axis `AxisFormula` into `PolyAxisExpr`. -/
def AxisFormula.toPolyAxisExpr (af : AxisFormula) : PolyAxisExpr :=
  match af.src with
  | none => .const af.bias
  | some i => .axisFloor i af.coeff af.bias

theorem evalPolyAxisExpr_of_axisFormula (cmp : Compares) (sizes : List PolyForm)
    (ρ : Env) (af : AxisFormula) :
    evalPolyAxisExpr cmp sizes ρ af.toPolyAxisExpr = evalAxisFormula cmp sizes ρ af := by
  cases h : af.src <;> simp [AxisFormula.toPolyAxisExpr, evalPolyAxisExpr, evalAxisFormula, h]

theorem polyAxisInBounds_of_axisFormula (n : Nat) (af : AxisFormula)
    (h : ∀ i, af.src = some i → i < n) :
    polyAxisInBounds n af.toPolyAxisExpr := by
  cases hs : af.src with
  | none => simp [AxisFormula.toPolyAxisExpr, polyAxisInBounds, hs]
  | some i =>
    simp only [AxisFormula.toPolyAxisExpr, hs, polyAxisInBounds]
    exact h i hs

theorem polyAxisDegree_of_axisFormula (sizes : List PolyForm) (x : Nat) (af : AxisFormula) :
    polyAxisDegree sizes x af.toPolyAxisExpr =
      match af.src with
      | none => 0
      | some i => degreeForm x (sizes.getD i .zero) := by
  cases hs : af.src <;> simp [AxisFormula.toPolyAxisExpr, polyAxisDegree, hs]

/-! ### Helper lemmas for `mentionsForm`, `degreeForm`, `getD`, and `foldl` bounds -/

mutual
  theorem degreeAtom_eq_zero_of_not_mentions (x : Nat) :
      ∀ (a : Atom), mentionsAtom x a = false → degreeAtom x a = 0
    | .var y, h => by
      simp only [mentionsAtom, beq_eq_false_iff_ne] at h
      simp [degreeAtom, h]
    | .floor inner _, h => by
      simp only [mentionsAtom] at h
      exact degreeForm_eq_zero_of_not_mentions x inner h

  theorem degreeMono_eq_zero_of_not_mentions (x : Nat) :
      ∀ (m : Mono), mentionsMono x m = false → degreeMono x m = 0
    | .one, _ => rfl
    | .cons a rest, h => by
      simp only [mentionsMono, Bool.or_eq_false_iff] at h
      simp [degreeMono, degreeAtom_eq_zero_of_not_mentions x a h.1,
        degreeMono_eq_zero_of_not_mentions x rest h.2]

  theorem degreeForm_eq_zero_of_not_mentions (x : Nat) :
      ∀ (f : PolyForm), mentionsForm x f = false → degreeForm x f = 0
    | .zero, _ => rfl
    | .term m _ rest, h => by
      simp only [mentionsForm, Bool.or_eq_false_iff] at h
      simp [degreeForm, degreeMono_eq_zero_of_not_mentions x m h.1,
        degreeForm_eq_zero_of_not_mentions x rest h.2]
end

theorem degreeForm_negForm (x : Nat) : ∀ (f : PolyForm),
    degreeForm x (negForm f) = degreeForm x f
  | .zero => rfl
  | .term _ _ rest => by simp [negForm, degreeForm, degreeForm_negForm x rest]

theorem degreeForm_append (x : Nat) : ∀ (p q : PolyForm),
    degreeForm x (subForm.append p q) = max (degreeForm x p) (degreeForm x q)
  | .zero, q => by simp [subForm.append, degreeForm]
  | .term _ _ rest, q => by
    simp only [subForm.append, degreeForm, degreeForm_append x rest q]
    omega

theorem degreeForm_subForm (x : Nat) (a b : PolyForm) :
    degreeForm x (subForm a b) = max (degreeForm x a) (degreeForm x b) := by
  unfold subForm
  rw [degreeForm_append, degreeForm_negForm]

theorem getD_zero_of_ge (sizes : List PolyForm) {i : Nat} (hi : sizes.length ≤ i) :
    sizes.getD i .zero = .zero := by
  simp [List.getD, List.getElem?_eq_none hi]

private theorem foldl_max_ge_init {α : Type} (g : α → Nat) :
    ∀ (xs : List α) (init : Nat), init ≤ xs.foldl (fun acc y => max acc (g y)) init
  | [], _ => Nat.le_refl _
  | a :: as, init => by
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left init (g a)) (foldl_max_ge_init g as (max init (g a)))

private theorem foldl_max_ge_mem {α : Type} (g : α → Nat) :
    ∀ (xs : List α) (init : Nat) {a : α}, a ∈ xs →
      g a ≤ xs.foldl (fun acc y => max acc (g y)) init
  | [], _, _, h => (List.not_mem_nil _ h).elim
  | b :: bs, init, a, h => by
    simp only [List.foldl_cons]
    cases List.mem_cons.mp h with
    | inl hab =>
      subst hab
      exact Nat.le_trans (Nat.le_max_right init (g a)) (foldl_max_ge_init g bs (max init (g a)))
    | inr hbs =>
      exact foldl_max_ge_mem g bs (max init (g b)) hbs

private theorem foldl_max_le {α : Type} (g : α → Nat) (bound : Nat) :
    ∀ (xs : List α) (init : Nat), init ≤ bound → (∀ a ∈ xs, g a ≤ bound) →
      xs.foldl (fun acc y => max acc (g y)) init ≤ bound
  | [], _, hinit, _ => hinit
  | a :: as, init, hinit, hall => by
    simp only [List.foldl_cons]
    apply foldl_max_le g bound as (max init (g a))
    · have ha := hall a (List.mem_cons_self _ _)
      omega
    · intro b hb
      exact hall b (List.mem_cons_of_mem _ hb)

theorem degreeForm_le_maxAxisDegree (sizes : List PolyForm) (x : Nat) {f : PolyForm} (hf : f ∈ sizes) :
    degreeForm x f ≤ maxAxisDegree sizes x :=
  foldl_max_ge_mem (degreeForm x) sizes 0 hf

theorem polyAxisDegree_le_maxPolyAxisDegree (sizes : List PolyForm) (exprs : List PolyAxisExpr)
    (x : Nat) {e : PolyAxisExpr} (he : e ∈ exprs) :
    polyAxisDegree sizes x e ≤ maxPolyAxisDegree sizes exprs x :=
  foldl_max_ge_mem (polyAxisDegree sizes x) exprs 0 he

/-! ### Generalized Lemma 2 for `PolyAxisExpr` -/

/-- Mention-guarded Corollary of Lemma 2: if `f` does not mention `x`, it is constant along `x`
without requiring `periodForm f ∣ M`. -/
theorem lemma2_poly_shift_of_mentions (ρ : Env) (x : Nat) (M x0 : Nat) (hM : 0 < M)
    (f : PolyForm) (hwf : wfForm f) (hdvd : mentionsForm x f = true → periodForm f ∣ M) :
    ∃ p : Poly, p.length ≤ degreeForm x f + 1 ∧
      ∀ t : Nat, evalForm (update ρ x (x0 + M * t)) f = polyEval p t := by
  cases hm : mentionsForm x f with
  | false =>
    refine ⟨[evalForm ρ f], by simp, ?_⟩
    intro t
    simp [polyEval, evalForm_update_not_mentions ρ x (x0 + M * t) f hm]
  | true =>
    exact lemma2_poly_shift ρ x M x0 hM f hwf (hdvd hm)

/--
Lemma 2 generalized to multi-axis polynomial output expressions (`PolyAxisExpr`):
along `x = x0 + M * t`, if every referenced operand size `s[i]` is well-formed and
(whenever `s[i]` mentions `x`) satisfies `divisorOf i * periodForm s[i] ∣ M`, then
`evalPolyAxisExpr cmp sizes (update ρ x (x0 + M * t)) e` is a univariate integer
polynomial in `t` of degree at most `polyAxisDegree sizes x e`.
-/
theorem lemma2_poly_axis_expr (ρ : Env) (x : Nat) (M x0 : Nat) (hM : 0 < M)
    (cmp : Compares) (sizes : List PolyForm)
    (h_wf : ∀ i : Nat, i < sizes.length → wfForm (sizes.getD i .zero))
    (h_dvd : ∀ i : Nat, i < sizes.length →
      mentionsForm x (sizes.getD i .zero) = true →
      cmp.divisorOf i * periodForm (sizes.getD i .zero) ∣ M) :
    ∀ (e : PolyAxisExpr), polyAxisInBounds sizes.length e →
    ∃ p : Poly, p.length ≤ polyAxisDegree sizes x e + 1 ∧
      ∀ t : Nat, evalPolyAxisExpr cmp sizes (update ρ x (x0 + M * t)) e = polyEval p t
  | .const c, _ =>
    ⟨[c], by simp [polyAxisDegree], fun _ => by simp [evalPolyAxisExpr, polyEval]⟩
  | .axisFloor i a b, hi => by
    cases hm : mentionsForm x (sizes.getD i .zero) with
    | false =>
      let c0 := (a * evalForm ρ (sizes.getD i .zero) + b).ediv (cmp.divisorOf i : Int)
      refine ⟨[c0], by simp [polyAxisDegree], ?_⟩
      intro t
      simp only [evalPolyAxisExpr, polyEval, Int.mul_zero, Int.add_zero, c0]
      rw [evalForm_update_not_mentions ρ x (x0 + M * t) (sizes.getD i .zero) hm]
    | true =>
      obtain ⟨p, hplen, hpeval⟩ := lemma2_axis_formula ρ x M x0 hM
        (sizes.getD i .zero) (h_wf i hi) a b (cmp.divisorOf i) (cmp.divisorOf_pos i)
        (h_dvd i hi hm)
      refine ⟨p, by simpa [polyAxisDegree] using hplen, ?_⟩
      intro t
      simpa [evalPolyAxisExpr] using hpeval t
  | .add e1 e2, ⟨h1, h2⟩ => by
    obtain ⟨p1, hp1len, hp1eval⟩ := lemma2_poly_axis_expr ρ x M x0 hM cmp sizes h_wf h_dvd e1 h1
    obtain ⟨p2, hp2len, hp2eval⟩ := lemma2_poly_axis_expr ρ x M x0 hM cmp sizes h_wf h_dvd e2 h2
    refine ⟨polyAdd p1 p2, ?_, ?_⟩
    · have hlen := polyAdd_length_le p1 p2
      simp only [polyAxisDegree]
      omega
    · intro t
      simp only [evalPolyAxisExpr, polyEval_add, hp1eval t, hp2eval t]
  | .mul e1 e2, ⟨h1, h2⟩ => by
    obtain ⟨p1, hp1len, hp1eval⟩ := lemma2_poly_axis_expr ρ x M x0 hM cmp sizes h_wf h_dvd e1 h1
    obtain ⟨p2, hp2len, hp2eval⟩ := lemma2_poly_axis_expr ρ x M x0 hM cmp sizes h_wf h_dvd e2 h2
    refine ⟨polyMul p1 p2, ?_, ?_⟩
    · have hlen := polyMul_length_le_pred p1 p2
      simp only [polyAxisDegree]
      cases p1 with
      | nil => simp [polyMul]
      | cons _ _ =>
        cases p2 with
        | nil => simp [polyMul]
        | cons _ _ =>
          simp only [List.length_cons] at hlen hp1len hp2len ⊢
          omega
    · intro t
      simp only [evalPolyAxisExpr, polyEval_mul, hp1eval t, hp2eval t]

/-! ### Generalized Trusted Assumption (`ObeysPolyAssumption`) -/

/--
Generalized trusted assumption on the oracle (NumPy):
on any piece (equivalence class of `samePiece`), the oracle either raises one fixed exception
class on all valid points of the piece, or returns one fixed rank whose every output axis is
a `PolyAxisExpr` over the operand sizes whose degree in every variable `x` is at most `outDeg x`.
-/
def ObeysPolyAssumption (oracle : Env → Outcome) (cmp : Compares)
    (sizes domain : List PolyForm) (outDeg : Nat → Nat) : Prop :=
  ∀ ρ0 : Env,
    (∃ exc : Nat, ∀ ρ : Env, samePiece cmp sizes ρ0 ρ → isValid domain ρ → oracle ρ = .raised exc) ∨
    (∃ fs : List PolyAxisExpr,
      (∀ e ∈ fs, polyAxisInBounds sizes.length e) ∧
      (∀ e ∈ fs, ∀ x : Nat, polyAxisDegree sizes x e ≤ outDeg x) ∧
      ∀ ρ : Env, samePiece cmp sizes ρ0 ρ → isValid domain ρ →
        oracle ρ = .shape (fs.map (evalPolyAxisExpr cmp sizes ρ)))

/-- Monotonicity of `ObeysPolyAssumption` in the output degree bound. -/
theorem obeysPolyAssumption_mono {oracle : Env → Outcome} {cmp : Compares}
    {sizes domain : List PolyForm} {outDeg1 outDeg2 : Nat → Nat}
    (hle : ∀ x : Nat, outDeg1 x ≤ outDeg2 x)
    (h : ObeysPolyAssumption oracle cmp sizes domain outDeg1) :
    ObeysPolyAssumption oracle cmp sizes domain outDeg2 := by
  intro ρ0
  cases h ρ0 with
  | inl hraised => exact Or.inl hraised
  | inr hshaped =>
    obtain ⟨fs, hbounds, hdeg, hshape⟩ := hshaped
    exact Or.inr ⟨fs, hbounds, fun e he x => Nat.le_trans (hdeg e he x) (hle x), hshape⟩

/-- Legacy single-axis `ObeysAssumption` embeds cleanly into `ObeysPolyAssumption` with
output degree bound `maxAxisDegree sizes`. -/
theorem obeysPolyAssumption_of_obeysAssumption
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm)
    (h : ObeysAssumption oracle cmp sizes domain) :
    ObeysPolyAssumption oracle cmp sizes domain (maxAxisDegree sizes) := by
  intro ρ0
  cases h ρ0 with
  | inl hraised => exact Or.inl hraised
  | inr hshaped =>
    obtain ⟨fs, hbounds, hshape⟩ := hshaped
    refine Or.inr ⟨fs.map AxisFormula.toPolyAxisExpr, ?_, ?_, ?_⟩
    · intro e he
      obtain ⟨af, haf, rfl⟩ := List.mem_map.mp he
      exact polyAxisInBounds_of_axisFormula sizes.length af (hbounds af haf)
    · intro e he x
      obtain ⟨af, haf, rfl⟩ := List.mem_map.mp he
      rw [polyAxisDegree_of_axisFormula]
      cases hs : af.src with
      | none => exact Nat.zero_le _
      | some i =>
        have hi : i < sizes.length := hbounds af haf i hs
        have hmem : sizes.getD i .zero ∈ sizes := by
          simp [List.getD, hi, List.getElem_mem hi]
        exact degreeForm_le_maxAxisDegree sizes x hmem
    · intro ρ hsp hval
      rw [hshape ρ hsp hval, List.map_map]
      congr 1
      apply List.map_congr_left
      intro af _
      exact (evalPolyAxisExpr_of_axisFormula cmp sizes ρ af).symm

/-! ### Generalized Line Parameters, Lemma 3, and Deciding-Set Soundness -/

/-- Scale the indeterminate of a polynomial: `(polyCompScale p c)(s) = p(c * s)`. -/
def polyCompScaleAux (c pow : Int) : Poly → Poly
  | [] => []
  | a :: rest => (a * pow) :: polyCompScaleAux c (pow * c) rest

/-- Substitute `c * s` for the indeterminate in polynomial `p`. -/
def polyCompScale (p : Poly) (c : Int) : Poly :=
  polyCompScaleAux c 1 p

theorem polyEval_polyCompScaleAux (c pow : Int) : ∀ (p : Poly) (s : Int),
    polyEval (polyCompScaleAux c pow p) s = pow * polyEval p (c * s)
  | [], _ => by simp [polyCompScaleAux, polyEval]
  | a :: rest, s => by
    simp only [polyCompScaleAux, polyEval, polyEval_polyCompScaleAux c (pow * c) rest s]
    calc a * pow + s * (pow * c * polyEval rest (c * s))
        = pow * a + pow * (c * s * polyEval rest (c * s)) := by
          have h1 : a * pow = pow * a := Int.mul_comm a pow
          have h2 : s * (pow * c * polyEval rest (c * s)) =
              pow * (c * s * polyEval rest (c * s)) := by
            rw [← Int.mul_assoc, ← Int.mul_assoc, ← Int.mul_assoc]
            have h3 : s * pow * c = pow * (c * s) := by
              rw [Int.mul_comm s pow, Int.mul_assoc, Int.mul_comm s c]
            rw [h3]
          omega
      _ = pow * (a + c * s * polyEval rest (c * s)) := (Int.mul_add _ _ _).symm

theorem polyEval_polyCompScale (p : Poly) (c s : Int) :
    polyEval (polyCompScale p c) s = polyEval p (c * s) := by
  unfold polyCompScale
  rw [polyEval_polyCompScaleAux, Int.one_mul]

theorem polyCompScaleAux_getD (c pow : Int) : ∀ (p : Poly) (k : Nat),
    (polyCompScaleAux c pow p).getD k 0 = p.getD k 0 * (pow * c ^ k)
  | [], k => by
    simp [polyCompScaleAux, List.getD]
  | a :: rest, 0 => by
    simp [polyCompScaleAux, List.getD, Int.pow_zero]
  | a :: rest, k + 1 => by
    have ih := polyCompScaleAux_getD c (pow * c) rest k
    have hstep : (polyCompScaleAux c pow (a :: rest)).getD (k + 1) 0 =
        (polyCompScaleAux c (pow * c) rest).getD k 0 := rfl
    have hstep2 : (a :: rest).getD (k + 1) 0 = rest.getD k 0 := rfl
    rw [hstep, hstep2, ih]
    have hpow : pow * c * c ^ k = pow * c ^ (k + 1) := by
      rw [Int.mul_assoc, Int.pow_succ, Int.mul_comm (c ^ k) c]
    rw [hpow]

theorem polyCompScale_getD (p : Poly) (c : Int) (k : Nat) :
    (polyCompScale p c).getD k 0 = p.getD k 0 * c ^ k := by
  unfold polyCompScale
  rw [polyCompScaleAux_getD, Int.one_mul]

theorem polyNeg_getD : ∀ (q : Poly) (k : Nat), (polyNeg q).getD k 0 = -(q.getD k 0)
  | [], k => by simp [polyNeg, List.getD]
  | b :: bs, 0 => by simp [polyNeg, List.getD]
  | b :: bs, k + 1 => by
    have h1 : (polyNeg (b :: bs)).getD (k + 1) 0 = (polyNeg bs).getD k 0 := rfl
    have h2 : (b :: bs).getD (k + 1) 0 = bs.getD k 0 := rfl
    rw [h1, h2, polyNeg_getD bs k]

theorem polyAdd_getD : ∀ (p q : Poly) (k : Nat),
    (polyAdd p q).getD k 0 = p.getD k 0 + q.getD k 0
  | [], q, k => by simp [polyAdd, List.getD]
  | a :: as, [], k => by simp [polyAdd, List.getD]
  | a :: as, b :: bs, 0 => by simp [polyAdd, List.getD]
  | a :: as, b :: bs, k + 1 => by
    have h1 : (polyAdd (a :: as) (b :: bs)).getD (k + 1) 0 = (polyAdd as bs).getD k 0 := rfl
    have h2 : (a :: as).getD (k + 1) 0 = as.getD k 0 := rfl
    have h3 : (b :: bs).getD (k + 1) 0 = bs.getD k 0 := rfl
    rw [h1, h2, h3, polyAdd_getD as bs k]

theorem polySub_getD (p q : Poly) (k : Nat) :
    (polySub p q).getD k 0 = p.getD k 0 - q.getD k 0 := by
  unfold polySub
  rw [polyAdd_getD, polyNeg_getD]
  omega

/-- Helper: integer points `[1, 2, ..., n]` as a duplicate-free `List Int`. -/
theorem posIntPts_nodup (n : Nat) : ((List.range n).map (fun k : Nat => ((k + 1 : Nat) : Int))).Nodup := by
  have haux : ∀ l : List Nat, l.Nodup → (l.map (fun k : Nat => ((k + 1 : Nat) : Int))).Nodup := by
    intro l hnd
    induction l with
    | nil => exact List.nodup_nil
    | cons a t ih =>
      have ⟨hna, hnt⟩ := List.nodup_cons.mp hnd
      refine List.nodup_cons.mpr ⟨?_, ih hnt⟩
      intro hm
      obtain ⟨b, hb, hba⟩ := List.mem_map.mp hm
      dsimp only at hba
      have heq : b = a := by omega
      exact hna (heq ▸ hb)
  exact haux (List.range n) (List.nodup_range n)

/-- A polynomial that vanishes at every integer has every coefficient equal to `0`. -/
theorem poly_coeffs_zero_of_eval_zero : ∀ (p : Poly),
    (∀ z : Int, polyEval p z = 0) → ∀ k : Nat, p.getD k 0 = 0
  | [], _, k => by simp [List.getD]
  | a :: rest, hz, k => by
    have ha0 : a = 0 := by
      have h0 := hz 0
      simp [polyEval] at h0
      exact h0
    have hrest_nz : ∀ z : Int, z ≠ 0 → polyEval rest z = 0 := by
      intro z hzne
      have h1 := hz z
      simp only [polyEval, ha0, Int.zero_add] at h1
      exact (Int.mul_eq_zero.mp h1).resolve_left hzne
    have hrest_all : ∀ z : Int, polyEval rest z = 0 := by
      let pts : List Int := (List.range rest.length).map (fun i : Nat => ((i + 1 : Nat) : Int))
      apply poly_eq_zero_of_roots rest pts (posIntPts_nodup rest.length)
      · simp [pts]
      · intro r hr
        obtain ⟨i, _, rfl⟩ := List.mem_map.mp hr
        exact hrest_nz _ (by omega)
    cases k with
    | zero => simpa [List.getD] using ha0
    | succ k' =>
      have ih := poly_coeffs_zero_of_eval_zero rest hrest_all k'
      simpa [List.getD] using ih

theorem polyEval_take_of_tail_zero : ∀ (p : Poly) (m : Nat),
    (∀ k : Nat, m ≤ k → p.getD k 0 = 0) →
    ∀ z : Int, polyEval (p.take m) z = polyEval p z
  | [], _, _, _ => by simp [polyEval]
  | a :: rest, 0, htail, z => by
    have ha0 : a = 0 := by simpa [List.getD] using htail 0 (Nat.zero_le 0)
    have hrest : ∀ k : Nat, 0 ≤ k → rest.getD k 0 = 0 := fun k _ => by
      simpa [List.getD] using htail (k + 1) (Nat.zero_le _)
    have ih := polyEval_take_of_tail_zero rest 0 hrest z
    simp only [List.take_zero, polyEval] at ih ⊢
    rw [ha0, ← ih, Int.mul_zero, Int.add_zero]
  | a :: rest, m + 1, htail, z => by
    have hrest : ∀ k : Nat, m ≤ k → rest.getD k 0 = 0 := fun k hk => by
      simpa [List.getD] using htail (k + 1) (Nat.succ_le_succ hk)
    have ih := polyEval_take_of_tail_zero rest m hrest z
    simp only [List.take_succ_cons, polyEval, ih]

theorem int_pow_ne_zero {c : Int} (hc : c ≠ 0) : ∀ k : Nat, c ^ k ≠ 0
  | 0 => by rw [Int.pow_zero]; decide
  | k + 1 => by
    rw [Int.pow_succ]
    intro h
    cases Int.mul_eq_zero.mp h with
    | inl h1 => exact int_pow_ne_zero hc k h1
    | inr h2 => exact hc h2

theorem intPts_nodup (n : Nat) : ((List.range n).map (fun k : Nat => (k : Int))).Nodup := by
  have haux : ∀ l : List Nat, l.Nodup → (l.map (fun k : Nat => (k : Int))).Nodup := by
    intro l hnd
    induction l with
    | nil => exact List.nodup_nil
    | cons a t ih =>
      have ⟨hna, hnt⟩ := List.nodup_cons.mp hnd
      refine List.nodup_cons.mpr ⟨?_, ih hnt⟩
      intro hm
      obtain ⟨b, hb, hba⟩ := List.mem_map.mp hm
      dsimp only at hba
      have heq : b = a := by omega
      exact hna (heq ▸ hb)
  exact haux (List.range n) (List.nodup_range n)

/--
If a polynomial `p(t)` agrees along `x = x0 + M * t` with ANY well-formed `PolyForm` `df`,
then `p` has an equivalent polynomial `p'` of degree at most `degreeForm x df`
(`p'.length ≤ degreeForm x df + 1`). This lets `LineParamsPoly` and `computeSidePoly_sound`
use any cancelled difference form `df` (matching Python's `_side`) without requiring `subForm`.
-/
theorem poly_degree_le_of_equiv_form
    (ρ : Env) (x M x0 : Nat) (hM : 0 < M)
    (p : Poly) (df : PolyForm) (hwf : wfForm df)
    (heq : ∀ t : Nat, evalForm (update ρ x (x0 + M * t)) df = polyEval p t) :
    ∃ p' : Poly, p'.length ≤ degreeForm x df + 1 ∧ ∀ t : Nat, polyEval p' t = polyEval p t := by
  let Q := periodForm df
  have hQ_pos : 0 < Q := periodForm_pos df hwf
  have hMQ_pos : 0 < M * Q := Nat.mul_pos hM hQ_pos
  obtain ⟨q, hqlen, hqeval⟩ := lemma2_poly_shift ρ x (M * Q) x0 hMQ_pos df hwf (Nat.dvd_mul_left Q M)
  let ps := polyCompScale p (Q : Int)
  have h_agree_nat : ∀ s : Nat, polyEval ps (s : Int) = polyEval q (s : Int) := by
    intro s
    have hmul : x0 + M * (Q * s) = x0 + M * Q * s := by rw [Nat.mul_assoc]
    have h1 := heq (Q * s)
    rw [hmul, hqeval s] at h1
    have h2 : polyEval ps (s : Int) = polyEval p ((Q : Int) * (s : Int)) :=
      polyEval_polyCompScale p (Q : Int) (s : Int)
    have hcast : ((Q * s : Nat) : Int) = (Q : Int) * (s : Int) := Int.natCast_mul Q s
    rw [hcast] at h1
    rw [h2, ← h1]
  let D := max ps.length q.length
  let pts : List Int := (List.range (D + 1)).map (fun k : Nat => (k : Int))
  have h_agree_all : ∀ z : Int, polyEval ps z = polyEval q z := by
    apply poly_eq_of_agree ps q D pts (intPts_nodup (D + 1))
    · simp only [D]; omega
    · simp only [D]; omega
    · simp [pts]
    · intro r hr
      obtain ⟨s, _, rfl⟩ := List.mem_map.mp hr
      exact h_agree_nat s
  have h_sub_zero : ∀ z : Int, polyEval (polySub ps q) z = 0 := by
    intro z
    rw [polyEval_sub, h_agree_all z, Int.sub_self]
  have h_tail_zero : ∀ k : Nat, q.length ≤ k → p.getD k 0 = 0 := by
    intro k hk
    have hcz := poly_coeffs_zero_of_eval_zero (polySub ps q) h_sub_zero k
    rw [polySub_getD, polyCompScale_getD] at hcz
    have hqk : q.getD k 0 = 0 := by
      simp [List.getD, List.getElem?_eq_none hk]
    rw [hqk, Int.sub_zero] at hcz
    have hQne : (Q : Int) ≠ 0 := by omega
    exact (Int.mul_eq_zero.mp hcz).resolve_right (int_pow_ne_zero hQne k)
  refine ⟨p.take q.length, ?_, fun t => polyEval_take_of_tail_zero p q.length h_tail_zero t⟩
  have htl : (p.take q.length).length ≤ q.length := List.length_take_le _ _
  omega

/-- Bundles the exact inequalities guaranteed by `T`, `M`, `d`, `E` along variable `x`
for multi-axis polynomial output expressions bounded in degree by `outDeg`. -/
structure LineParamsPoly (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (outDeg : Nat → Nat) (x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  E : Nat
  hM_pos : 0 < M
  h_domain_inc : ∀ f ∈ domain, increasing f
  h_sizes_inc : ∀ f ∈ sizes, increasing f
  h_claim_wf : ∀ f ∈ claimForms answer, wfForm f
  h_T_below : ∀ bc ∈ cmp.below,
    mentionsForm x (sizes.getD bc.1 .zero) = true →
    threshold (sizes.getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ domain, mentionsForm x f = true → threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < sizes.length →
    mentionsForm x (sizes.getD i .zero) = true →
    periodForm (sizes.getD i .zero) * cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms answer, mentionsForm x f = true → periodForm f ∣ M
  h_d_out : isKnown answer = true → outDeg x ≤ d
  h_d_claim : ∀ f ∈ claimForms answer, degreeForm x f ≤ d
  /-- Every non-settled compared pair is in `unsettled`, has an equivalent well-formed difference
  form whose degree in `x` is bounded by `diffDeg`, and their sum is `≤ E`. -/
  unsettled : List (Nat × Nat)
  h_settled : ∀ ab ∈ cmp.equal, ab ∉ unsettled →
    (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) = evalForm ρ (sizes.getD ab.2 .zero)) ∨
    (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) ≠ evalForm ρ (sizes.getD ab.2 .zero))
  diffDeg : Nat × Nat → Nat
  h_diff_bound : ∀ ab ∈ unsettled, ∃ df : PolyForm, wfForm df ∧
    (∀ ρ : Env, evalForm ρ df =
      evalForm ρ (sizes.getD ab.1 .zero) - evalForm ρ (sizes.getD ab.2 .zero)) ∧
    degreeForm x df ≤ diffDeg ab
  h_E_sum : (unsettled.map diffDeg).sum ≤ E

/-- Convert legacy single-axis `LineParams` into `LineParamsPoly` with `maxAxisDegree sizes`. -/
def LineParams.toPoly {cmp : Compares} {sizes domain : List PolyForm} {answer : Answer} {x : Nat}
    (lp : LineParams cmp sizes domain answer x) :
    LineParamsPoly cmp sizes domain answer (maxAxisDegree sizes) x where
  T := lp.T
  M := lp.M
  d := lp.d
  E := lp.E
  hM_pos := lp.hM_pos
  h_domain_inc := lp.h_domain_inc
  h_sizes_inc := lp.h_sizes_inc
  h_claim_wf := lp.h_claim_wf
  h_T_below := fun bc hbc _ => lp.h_T_below bc hbc
  h_T_domain := fun f hf _ => lp.h_T_domain f hf
  h_M_sizes := fun i hi _ => lp.h_M_sizes i hi
  h_M_claim := fun f hf _ => lp.h_M_claim f hf
  h_d_out := fun hk => by
    apply foldl_max_le (degreeForm x) lp.d sizes 0 (Nat.zero_le _)
    intro f hf
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hf
    simpa [List.getD, hi] using lp.h_d_sizes hk i hi
  h_d_claim := lp.h_d_claim
  unsettled := lp.unsettled
  h_settled := lp.h_settled
  diffDeg := fun ab => degreeForm x (subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero))
  h_diff_bound := fun ab _ => by
    refine ⟨subForm (sizes.getD ab.1 .zero) (sizes.getD ab.2 .zero), ?_, ?_, Nat.le_refl _⟩
    · apply wfForm_subForm
      · by_cases hi : ab.1 < sizes.length
        · exact wfForm_of_increasing (lp.h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi]))
        · rw [getD_zero_of_ge sizes (Nat.le_of_not_lt hi)]; trivial
      · by_cases hi : ab.2 < sizes.length
        · exact wfForm_of_increasing (lp.h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi]))
        · rw [getD_zero_of_ge sizes (Nat.le_of_not_lt hi)]; trivial
    · intro ρ
      exact evalForm_subForm ρ _ _
  h_E_sum := lp.h_E_sum

/--
Generalized Lemma 3 (One line) for multi-axis polynomial output expressions (`PolyAxisExpr`):
along any line of variable `x`, agreement on the zero-set `Z` of unsettled pairs and on all
`n < T + M * (d + 1 + E)` implies agreement for every `n : Nat`.
-/
theorem lemma3_one_line_poly
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (outDeg : Nat → Nat) (x : Nat) (lp : LineParamsPoly cmp sizes domain answer outDeg x)
    (h_assume : ObeysPolyAssumption oracle cmp sizes domain outDeg)
    (ρ : Env)
    (h_on_Z : ∀ n : Nat, inZeroSet sizes lp.unsettled (update ρ x n) →
      agrees oracle domain answer (update ρ x n))
    (h_on_bound : ∀ n : Nat, n < lp.T + lp.M * (lp.d + 1 + lp.E) →
      agrees oracle domain answer (update ρ x n)) :
    ∀ n : Nat, agrees oracle domain answer (update ρ x n) := by
  intro n
  by_cases hnT : n < lp.T
  · exact h_on_bound n (by omega)
  by_cases hnZ : inZeroSet sizes lp.unsettled (update ρ x n)
  · exact h_on_Z n hnZ
  have hnT : lp.T ≤ n := Nat.le_of_not_lt hnT
  let r := (n - lp.T) % lp.M
  let x0 := lp.T + r
  let tn := (n - lp.T) / lp.M
  have hM_pos := lp.hM_pos
  have hr_lt : r < lp.M := Nat.mod_lt _ hM_pos
  have hx0_ge_T : lp.T ≤ x0 := Nat.le_add_right _ _
  have hx0_lt : x0 < lp.T + lp.M := by omega
  have hn_eq : x0 + lp.M * tn = n := by
    have hdiv := Nat.div_add_mod (n - lp.T) lp.M
    dsimp only [x0, r, tn]
    omega
  -- Validity is constant along the arithmetic progression x0 + M * t.
  have h_valid_const : ∀ t1 t2 : Nat,
      isValid domain (update ρ x (x0 + lp.M * t1)) ↔
      isValid domain (update ρ x (x0 + lp.M * t2)) := by
    intro t1 t2
    have h_iff_f : ∀ f ∈ domain,
        (0 ≤ evalForm (update ρ x (x0 + lp.M * t1)) f) ↔
        (0 ≤ evalForm (update ρ x (x0 + lp.M * t2)) f) := by
      intro f hf
      cases hm : mentionsForm x f with
      | false =>
        rw [evalForm_update_not_mentions ρ x _ f hm, evalForm_update_not_mentions ρ x _ f hm]
      | true =>
        have hi := lp.h_domain_inc f hf
        have hth := lp.h_T_domain f hf hm
        have h1ge : threshold f 0 ≤ x0 + lp.M * t1 :=
          Nat.le_trans hth (Nat.le_trans hx0_ge_T (Nat.le_add_right _ _))
        have h2ge : threshold f 0 ≤ x0 + lp.M * t2 :=
          Nat.le_trans hth (Nat.le_trans hx0_ge_T (Nat.le_add_right _ _))
        have hst := lemma1_threshold_stable ρ x f 0 hi h1ge h2ge
        constructor <;> intro hle
        · have hnot : ¬ (evalForm (update ρ x (x0 + lp.M * t1)) f < 0) := by omega
          have hnot2 : ¬ (evalForm (update ρ x (x0 + lp.M * t2)) f < 0) := fun h => hnot (hst.mpr h)
          omega
        · have hnot : ¬ (evalForm (update ρ x (x0 + lp.M * t2)) f < 0) := by omega
          have hnot1 : ¬ (evalForm (update ρ x (x0 + lp.M * t1)) f < 0) := fun h => hnot (hst.mp h)
          omega
    constructor <;> intro hv f hf
    · exact (h_iff_f f hf).mp (hv f hf)
    · exact (h_iff_f f hf).mpr (hv f hf)
  intro hvalid_n
  have hvalid_all : ∀ t : Nat, isValid domain (update ρ x (x0 + lp.M * t)) := fun t =>
    (h_valid_const tn t).mp (by rwa [hn_eq])
  have h_size_wf : ∀ i : Nat, wfForm (sizes.getD i .zero) := by
    intro i
    by_cases hi : i < sizes.length
    · exact wfForm_of_increasing (lp.h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi]))
    · rw [getD_zero_of_ge sizes (Nat.le_of_not_lt hi)]; trivial
  have h_size_dvd : ∀ i : Nat, mentionsForm x (sizes.getD i .zero) = true →
      periodForm (sizes.getD i .zero) ∣ lp.M := by
    intro i hm
    by_cases hi : i < sizes.length
    · exact Nat.dvd_trans (Nat.dvd_mul_right _ _) (lp.h_M_sizes i hi hm)
    · rw [getD_zero_of_ge sizes (Nat.le_of_not_lt hi)] at hm
      simp [mentionsForm] at hm
  -- Build polynomial for each unsettled pair difference via mention-guarded Lemma 2
  -- and reduce its degree to `lp.diffDeg ab` via any equivalent difference form `df`.
  have h_diff_poly : ∀ ab ∈ lp.unsettled,
      ∃ p : Poly, p.length ≤ lp.diffDeg ab + 1 ∧
        ∀ t : Nat, evalForm (update ρ x (x0 + lp.M * t)) (sizes.getD ab.1 .zero) -
            evalForm (update ρ x (x0 + lp.M * t)) (sizes.getD ab.2 .zero) = polyEval p t := by
    intro ab hab
    obtain ⟨pa, _, hpaeval⟩ := lemma2_poly_shift_of_mentions ρ x lp.M x0 hM_pos
      (sizes.getD ab.1 .zero) (h_size_wf ab.1) (h_size_dvd ab.1)
    obtain ⟨pb, _, hpbeval⟩ := lemma2_poly_shift_of_mentions ρ x lp.M x0 hM_pos
      (sizes.getD ab.2 .zero) (h_size_wf ab.2) (h_size_dvd ab.2)
    obtain ⟨df, hdf_wf, hdf_eval, hdf_deg⟩ := lp.h_diff_bound ab hab
    have hraw : ∀ t : Nat, evalForm (update ρ x (x0 + lp.M * t)) df = polyEval (polySub pa pb) t := by
      intro t
      rw [hdf_eval, hpaeval t, hpbeval t, polyEval_sub]
    obtain ⟨p', hp'len, hp'eval⟩ := poly_degree_le_of_equiv_form ρ x lp.M x0 hM_pos
      (polySub pa pb) df hdf_wf hraw
    refine ⟨p', by omega, ?_⟩
    intro t
    rw [hp'eval t, ← hraw t, hdf_eval]
  have h_unsettled_all_nz : ∀ ab ∈ lp.unsettled,
      ∃ p : Poly, p.length ≤ lp.diffDeg ab + 1 ∧
        (∀ t : Nat, evalForm (update ρ x (x0 + lp.M * t)) (sizes.getD ab.1 .zero) -
            evalForm (update ρ x (x0 + lp.M * t)) (sizes.getD ab.2 .zero) = polyEval p t) ∧
        (∃ z : Int, polyEval p z ≠ 0) := by
    intro ab hab
    obtain ⟨p, hplen, hpeval⟩ := h_diff_poly ab hab
    refine ⟨p, hplen, hpeval, ⟨(tn : Int), ?_⟩⟩
    intro hz
    have he := hpeval tn
    rw [hz, hn_eq] at he
    exact hnZ ⟨ab, hab, by omega⟩
  let badPolys : List (Poly × Nat) := lp.unsettled.map (fun ab =>
    if h : ab ∈ lp.unsettled then
      let p := Classical.choose (h_unsettled_all_nz ab h)
      (p, lp.diffDeg ab)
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
    have heq : badPolys.map (·.2) = lp.unsettled.map lp.diffDeg := by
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
      samePiece cmp sizes (update ρ x (x0 + lp.M * tn)) (update ρ x (x0 + lp.M * t)) := by
    intro t ht
    constructor
    · intro bc hbc
      cases hm : mentionsForm x (sizes.getD bc.1 .zero) with
      | false =>
        rw [evalForm_update_not_mentions ρ x _ _ hm, evalForm_update_not_mentions ρ x _ _ hm]
      | true =>
        have hth := lp.h_T_below bc hbc hm
        have hinc : increasing (sizes.getD bc.1 .zero) := by
          by_cases hi : bc.1 < sizes.length
          · exact lp.h_sizes_inc _ (by simp [List.getD, hi, List.getElem_mem hi])
          · rw [getD_zero_of_ge sizes (Nat.le_of_not_lt hi)]; trivial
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
          have hmem : (Classical.choose (h_unsettled_all_nz ab hu), lp.diffDeg ab) ∈ badPolys := by
            apply List.mem_map.mpr
            exact ⟨ab, hu, by simp [dif_pos hu]⟩
          have hne0 := (List.all_eq_true.mp hall) _ hmem
          simp only [bne_iff_ne, ne_eq] at hne0
          intro heq
          apply hne0
          have := hspec.2.1 t
          rw [heq, Int.sub_self] at this
          exact this.symm
        exact ⟨fun h => (h_tn_ne h).elim, fun h => (h_t_ne h).elim⟩
      · cases lp.h_settled ab hab hu with
        | inl hall => exact ⟨fun _ => hall _, fun _ => hall _⟩
        | inr hne => exact ⟨fun h => (hne _ h).elim, fun h => (hne _ h).elim⟩
  have h_good_agrees : ∀ t ∈ good, agrees oracle domain answer (update ρ x (x0 + lp.M * t)) := by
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
    | nil =>
      rw [hg] at hlen'
      simp at hlen'
    | cons t _ => exact ⟨t, List.mem_cons_self _ _⟩
  obtain ⟨t_star, ht_star⟩ := hgood_nonempty
  rw [← hn_eq]
  cases h_assume (update ρ x (x0 + lp.M * tn)) with
  | inl hraised =>
    obtain ⟨exc, hexc⟩ := hraised
    have h_tn_eq : oracle (update ρ x (x0 + lp.M * tn)) = .raised exc :=
      hexc _ (⟨fun _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩) (by rwa [hn_eq])
    have h_ts_eq : oracle (update ρ x (x0 + lp.M * t_star)) = .raised exc :=
      hexc _ (h_same_piece t_star ht_star) (hvalid_all t_star)
    have h_ts_ag := h_good_agrees t_star ht_star (hvalid_all t_star)
    cases answer with
    | refused e =>
      simp only [agrees] at h_ts_ag ⊢
      rw [h_ts_eq] at h_ts_ag
      rw [h_tn_eq]
      exact h_ts_ag
    | known claim =>
      obtain ⟨dims, hsh, _⟩ := h_ts_ag
      rw [h_ts_eq] at hsh
      contradiction
  | inr hshaped =>
    obtain ⟨fs, hfs_bounds, hfs_deg, hfs⟩ := hshaped
    have h_tn_eq : oracle (update ρ x (x0 + lp.M * tn)) =
        .shape (fs.map (evalPolyAxisExpr cmp sizes (update ρ x (x0 + lp.M * tn)))) :=
      hfs _ (⟨fun _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩) (by rwa [hn_eq])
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
      refine ⟨fs.map (evalPolyAxisExpr cmp sizes (update ρ x (x0 + lp.M * tn))), h_tn_eq, ?_, ?_⟩
      · simpa using hlen_s
      · intro k hk
        cases hck : claim[k] with
        | none => trivial
        | some f =>
          have hk_fs : k < fs.length := by
            have : fs.length = claim.length := by
              rw [← hlen_s, List.length_map]
            omega
          let e := fs[k]
          have he_mem : e ∈ fs := List.getElem_mem hk_fs
          have h_dvd_mul : ∀ i : Nat, i < sizes.length →
              mentionsForm x (sizes.getD i .zero) = true →
              cmp.divisorOf i * periodForm (sizes.getD i .zero) ∣ lp.M := by
            intro i hi hm
            rw [Nat.mul_comm]
            exact lp.h_M_sizes i hi hm
          obtain ⟨p1, hp1len, hp1eval⟩ := lemma2_poly_axis_expr ρ x lp.M x0 hM_pos cmp sizes
            (fun i _ => h_size_wf i) h_dvd_mul e (hfs_bounds e he_mem)
          have hp1len' : p1.length ≤ lp.d + 1 := by
            have hdeg_e := hfs_deg e he_mem x
            have hd_out := lp.h_d_out rfl
            omega
          have hf_mem : f ∈ claimForms (.known claim) := by
            unfold claimForms
            apply List.mem_filterMap.mpr
            exact ⟨some f, hck ▸ List.getElem_mem hk, rfl⟩
          obtain ⟨p2, hp2len, hp2eval⟩ := lemma2_poly_shift_of_mentions ρ x lp.M x0 hM_pos f
            (lp.h_claim_wf f hf_mem) (lp.h_M_claim f hf_mem)
          have hp2len' : p2.length ≤ lp.d + 1 := Nat.le_trans hp2len (by
            have := lp.h_d_claim f hf_mem; omega)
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
            have hgetD : (fs.map (evalPolyAxisExpr cmp sizes (update ρ x (x0 + lp.M * t)))).getD k 0 =
                evalPolyAxisExpr cmp sizes (update ρ x (x0 + lp.M * t)) e := by
              simp [List.getD, hk_fs, e]
            rw [hgetD] at this
            rw [← hp1eval t, ← hp2eval t, this]
          have hall_eq := poly_eq_of_agree p1 p2 lp.d pts hpts_nd hp1len' hp2len' hpts_len hagree_pts (tn : Int)
          have hgetD_n : (fs.map (evalPolyAxisExpr cmp sizes (update ρ x (x0 + lp.M * tn)))).getD k 0 =
              evalPolyAxisExpr cmp sizes (update ρ x (x0 + lp.M * tn)) e := by
            simp [List.getD, hk_fs, e]
          dsimp only
          rw [hgetD_n, hp1eval tn, hp2eval tn, hall_eq]

/--
Generalized Main Theorem (Deciding Set Soundness for Multi-Axis Polynomial Output Expressions):
for any question with variables `vars`, output degree bound `outDeg`, `LineParamsPoly` for every
variable `x ∈ vars`, and the zero-set `Z` already verified, agreement on the finite grid
`∀ x ∈ vars, ρ x < T + M * (d + 1 + E)` implies agreement at EVERY assignment `ρ : Env`.
-/
theorem deciding_set_poly_sound
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (outDeg : Nat → Nat) (vars : List Nat)
    (lp : ∀ x : Nat, LineParamsPoly cmp sizes domain answer outDeg x)
    (h_assume : ObeysPolyAssumption oracle cmp sizes domain outDeg)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agrees oracle domain answer ρ)
    (h_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agrees oracle domain answer ρ) :
    ∀ ρ : Env, agrees oracle domain answer ρ := by
  let B := fun x => (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)
  exact grid_sound vars B (agrees oracle domain answer)
    (fun x hx ρ hbound =>
      lemma3_one_line_poly oracle cmp sizes domain answer outDeg x (lp x) h_assume ρ
        (fun n hnZ => h_on_Z x hx (update ρ x n) hnZ)
        hbound)
    h_grid

/-! ### Generalized `computeSidePoly` and end-to-end soundness -/

/-- Compute the `(T, M, d)` components of `computeSidePoly` for variable `x`. -/
def computeSidePolyComponents (sizes domain : List PolyForm) (answer : Answer)
    (cmp : Compares) (x outDeg : Nat) : Nat × Nat × Nat :=
  let (t1, m1, d1) := sizes.enum.foldl (fun (acc : Nat × Nat × Nat) (pair : Nat × PolyForm) =>
    let (t, m, d) := acc
    let (axis, f) := pair
    if mentionsForm x f then
      let m' := Nat.lcm m (periodForm f * cmp.divisorOf axis)
      let t' := (cmp.below.filter (fun bc => bc.1 == axis)).foldl
        (fun tb bc => max tb (threshold f bc.2)) t
      let d' := if isKnown answer then max d (degreeForm x f) else d
      (t', m', d')
    else
      acc) (0, 1, if isKnown answer then outDeg else 0)
  let t2 := domain.foldl (fun tb f =>
    if mentionsForm x f then max tb (threshold f 0) else tb) t1
  let (m2, d2) := (claimForms answer).foldl (fun (acc : Nat × Nat) f =>
    let (m, d) := acc
    if mentionsForm x f then
      (Nat.lcm m (periodForm f), max d (degreeForm x f))
    else
      acc) (m1, d1)
  (t2, m2, d2)

/--
Generalized `side = T + M * (d + 1 + E)` for variable `x`, taking an explicit output degree
bound `outDeg` (matching `tests/deciding.py:_side` with `Compares.output_degree`).
-/
def computeSidePoly (sizes domain : List PolyForm) (answer : Answer)
    (cmp : Compares) (x zeros outDeg : Nat) : Nat :=
  let (t, m, d) := computeSidePolyComponents sizes domain answer cmp x outDeg
  t + m * (d + 1 + zeros)

/-- Generalized `side` bound computed directly from a list of output `PolyAxisExpr`s. -/
def computeSidePolyExprs (sizes domain : List PolyForm) (answer : Answer)
    (cmp : Compares) (outExprs : List PolyAxisExpr) (x zeros : Nat) : Nat :=
  computeSidePoly sizes domain answer cmp x zeros (maxPolyAxisDegree sizes outExprs x)

/-- With `outDeg = 0`, `computeSidePoly` reduces literally to `computeSide`. -/
theorem computeSidePoly_zero_eq_computeSide
    (sizes domain : List PolyForm) (answer : Answer) (cmp : Compares) (x zeros : Nat) :
    computeSidePoly sizes domain answer cmp x zeros 0 =
      computeSide sizes domain answer cmp x zeros := by
  cases answer <;> rfl

private theorem mem_enumFrom_of_lt {α : Type} :
    ∀ (xs : List α) (start i : Nat) (hi : i < xs.length),
      (start + i, xs[i]) ∈ xs.enumFrom start
  | [], _, _, hi => (Nat.not_lt_zero _ hi).elim
  | a :: as, start, 0, _ => by
    simp [List.enumFrom]
  | a :: as, start, i + 1, hi => by
    simp only [List.enumFrom, List.mem_cons]
    right
    have hrec := mem_enumFrom_of_lt as (start + 1) i (Nat.lt_of_succ_lt_succ hi)
    have hadd : start + 1 + i = start + (i + 1) := by omega
    rw [hadd] at hrec
    exact hrec

private theorem mem_enum_of_lt {α : Type} (xs : List α) {i : Nat} (hi : i < xs.length) :
    (i, xs[i]) ∈ xs.enum := by
  simpa [List.enum] using mem_enumFrom_of_lt xs 0 i hi

private theorem mem_of_mem_enumFrom {α : Type} :
    ∀ (xs : List α) (start : Nat) {p : Nat × α}, p ∈ xs.enumFrom start → p.2 ∈ xs
  | [], _, _, h => by simp [List.enumFrom] at h
  | a :: as, start, p, h => by
    simp only [List.enumFrom, List.mem_cons] at h
    cases h with
    | inl heq => subst heq; exact List.mem_cons_self _ _
    | inr htail => exact List.mem_cons_of_mem _ (mem_of_mem_enumFrom as (start + 1) htail)

private theorem mem_of_mem_enum {α : Type} {xs : List α} {p : Nat × α} (h : p ∈ xs.enum) :
    p.2 ∈ xs :=
  mem_of_mem_enumFrom xs 0 h

private theorem sizes_foldl_invariants (cmp : Compares) (answer : Answer) (x : Nat) :
    ∀ (pairs : List (Nat × PolyForm)) (t0 m0 d0 : Nat),
      0 < m0 →
      (∀ p ∈ pairs, increasing p.2) →
      let res := pairs.foldl (fun (acc : Nat × Nat × Nat) (pair : Nat × PolyForm) =>
        let (t, m, d) := acc
        let (axis, f) := pair
        if mentionsForm x f then
          let m' := Nat.lcm m (periodForm f * cmp.divisorOf axis)
          let t' := (cmp.below.filter (fun bc => bc.1 == axis)).foldl
            (fun tb bc => max tb (threshold f bc.2)) t
          let d' := if isKnown answer then max d (degreeForm x f) else d
          (t', m', d')
        else
          acc) (t0, m0, d0)
      t0 ≤ res.1 ∧
      0 < res.2.1 ∧
      m0 ∣ res.2.1 ∧
      d0 ≤ res.2.2 ∧
      (∀ p ∈ pairs, mentionsForm x p.2 = true →
        periodForm p.2 * cmp.divisorOf p.1 ∣ res.2.1 ∧
        (∀ bc ∈ cmp.below, bc.1 = p.1 → threshold p.2 bc.2 ≤ res.1))
  | [], t0, m0, d0, hm0, _ =>
    ⟨Nat.le_refl _, hm0, Nat.dvd_refl _, Nat.le_refl _, fun _ h => (List.not_mem_nil _ h).elim⟩
  | (axis, f) :: rest, t0, m0, d0, hm0, hinc => by
    have hf_inc : increasing f := hinc (axis, f) (List.mem_cons_self _ _)
    have hrest_inc : ∀ p ∈ rest, increasing p.2 := fun p hp => hinc p (List.mem_cons_of_mem _ hp)
    simp only [List.foldl_cons]
    cases hm : mentionsForm x f with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have ih := sizes_foldl_invariants cmp answer x rest t0 m0 d0 hm0 hrest_inc
      refine ⟨ih.1, ih.2.1, ih.2.2.1, ih.2.2.2.1, ?_⟩
      intro p hp hpm
      cases List.mem_cons.mp hp with
      | inl heq =>
        subst heq
        simp [hm] at hpm
      | inr htail =>
        exact ih.2.2.2.2 p htail hpm
    | true =>
      simp only [↓reduceIte]
      let m1 := Nat.lcm m0 (periodForm f * cmp.divisorOf axis)
      let t1 := (cmp.below.filter (fun bc => bc.1 == axis)).foldl
        (fun tb bc => max tb (threshold f bc.2)) t0
      let d1 := if isKnown answer then max d0 (degreeForm x f) else d0
      have hpf : 0 < periodForm f := periodForm_pos f (wfForm_of_increasing hf_inc)
      have hm1_pos : 0 < m1 := nat_lcm_pos hm0 (Nat.mul_pos hpf (cmp.divisorOf_pos axis))
      have ht0_le_t1 : t0 ≤ t1 := foldl_max_ge_init (fun bc : Nat × Int => threshold f bc.2) _ t0
      have hd0_le_d1 : d0 ≤ d1 := by
        dsimp only [d1]
        cases isKnown answer <;> simp [Nat.le_max_left]
      have ih := sizes_foldl_invariants cmp answer x rest t1 m1 d1 hm1_pos hrest_inc
      refine ⟨Nat.le_trans ht0_le_t1 ih.1, ih.2.1,
        Nat.dvd_trans (Nat.dvd_lcm_left _ _) ih.2.2.1,
        Nat.le_trans hd0_le_d1 ih.2.2.2.1, ?_⟩
      intro p hp hpm
      cases List.mem_cons.mp hp with
      | inl heq =>
        subst heq
        constructor
        · exact Nat.dvd_trans (Nat.dvd_lcm_right _ _) ih.2.2.1
        · intro bc hbc hax
          have hmem_filt : bc ∈ cmp.below.filter (fun p => p.1 == axis) :=
            List.mem_filter.mpr ⟨hbc, beq_iff_eq.mpr hax⟩
          have hth_le_t1 : threshold f bc.2 ≤ t1 :=
            foldl_max_ge_mem (fun p : Nat × Int => threshold f p.2) _ t0 hmem_filt
          exact Nat.le_trans hth_le_t1 ih.1
      | inr htail =>
        exact ih.2.2.2.2 p htail hpm

private theorem domain_foldl_invariants (x : Nat) :
    ∀ (dom : List PolyForm) (t0 : Nat),
      let res := dom.foldl (fun tb f =>
        if mentionsForm x f then max tb (threshold f 0) else tb) t0
      t0 ≤ res ∧ (∀ f ∈ dom, mentionsForm x f = true → threshold f 0 ≤ res)
  | [], t0 => ⟨Nat.le_refl _, fun _ h => (List.not_mem_nil _ h).elim⟩
  | f :: rest, t0 => by
    simp only [List.foldl_cons]
    cases hm : mentionsForm x f with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have ih := domain_foldl_invariants x rest t0
      refine ⟨ih.1, ?_⟩
      intro g hg hgm
      cases List.mem_cons.mp hg with
      | inl heq => subst heq; simp [hm] at hgm
      | inr htail => exact ih.2 g htail hgm
    | true =>
      simp only [↓reduceIte]
      have ih := domain_foldl_invariants x rest (max t0 (threshold f 0))
      refine ⟨Nat.le_trans (Nat.le_max_left _ _) ih.1, ?_⟩
      intro g hg hgm
      cases List.mem_cons.mp hg with
      | inl heq => subst heq; exact Nat.le_trans (Nat.le_max_right _ _) ih.1
      | inr htail => exact ih.2 g htail hgm

private theorem claim_foldl_invariants (x : Nat) :
    ∀ (claims : List PolyForm) (m0 d0 : Nat),
      0 < m0 →
      (∀ f ∈ claims, wfForm f) →
      let res := claims.foldl (fun (acc : Nat × Nat) f =>
        let (m, d) := acc
        if mentionsForm x f then
          (Nat.lcm m (periodForm f), max d (degreeForm x f))
        else
          acc) (m0, d0)
      0 < res.1 ∧
      m0 ∣ res.1 ∧
      d0 ≤ res.2 ∧
      (∀ f ∈ claims, mentionsForm x f = true → periodForm f ∣ res.1) ∧
      (∀ f ∈ claims, degreeForm x f ≤ res.2)
  | [], m0, d0, hm0, _ =>
    ⟨hm0, Nat.dvd_refl _, Nat.le_refl _,
      fun _ h => (List.not_mem_nil _ h).elim,
      fun _ h => (List.not_mem_nil _ h).elim⟩
  | f :: rest, m0, d0, hm0, hwf => by
    have hf_wf : wfForm f := hwf f (List.mem_cons_self _ _)
    have hrest_wf : ∀ g ∈ rest, wfForm g := fun g hg => hwf g (List.mem_cons_of_mem _ hg)
    simp only [List.foldl_cons]
    cases hm : mentionsForm x f with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have ih := claim_foldl_invariants x rest m0 d0 hm0 hrest_wf
      refine ⟨ih.1, ih.2.1, ih.2.2.1, ?_, ?_⟩
      · intro g hg hgm
        cases List.mem_cons.mp hg with
        | inl heq => subst heq; simp [hm] at hgm
        | inr htail => exact ih.2.2.2.1 g htail hgm
      · intro g hg
        cases List.mem_cons.mp hg with
        | inl heq =>
          subst heq
          rw [degreeForm_eq_zero_of_not_mentions x g hm]
          exact Nat.zero_le _
        | inr htail => exact ih.2.2.2.2 g htail
    | true =>
      simp only [↓reduceIte]
      let m1 := Nat.lcm m0 (periodForm f)
      let d1 := max d0 (degreeForm x f)
      have hm1_pos : 0 < m1 := nat_lcm_pos hm0 (periodForm_pos f hf_wf)
      have ih := claim_foldl_invariants x rest m1 d1 hm1_pos hrest_wf
      refine ⟨ih.1,
        Nat.dvd_trans (Nat.dvd_lcm_left _ _) ih.2.1,
        Nat.le_trans (Nat.le_max_left _ _) ih.2.2.1, ?_, ?_⟩
      · intro g hg hgm
        cases List.mem_cons.mp hg with
        | inl heq => subst heq; exact Nat.dvd_trans (Nat.dvd_lcm_right _ _) ih.2.1
        | inr htail => exact ih.2.2.2.1 g htail hgm
      · intro g hg
        cases List.mem_cons.mp hg with
        | inl heq => subst heq; exact Nat.le_trans (Nat.le_max_right _ _) ih.2.2.1
        | inr htail => exact ih.2.2.2.2 g htail

/-- Build a verified `LineParamsPoly` directly from `computeSidePolyComponents`. -/
def lineParamsOfComputeSidePoly
    (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (outDeg : Nat → Nat) (x zeros : Nat) (unsettled : List (Nat × Nat))
    (diffDeg : Nat × Nat → Nat)
    (h_domain_inc : ∀ f ∈ domain, increasing f)
    (h_sizes_inc : ∀ f ∈ sizes, increasing f)
    (h_claim_wf : ∀ f ∈ claimForms answer, wfForm f)
    (h_settled : ∀ ab ∈ cmp.equal, ab ∉ unsettled →
      (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) = evalForm ρ (sizes.getD ab.2 .zero)) ∨
      (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) ≠ evalForm ρ (sizes.getD ab.2 .zero)))
    (h_diff_bound : ∀ ab ∈ unsettled, ∃ df : PolyForm, wfForm df ∧
      (∀ ρ : Env, evalForm ρ df =
        evalForm ρ (sizes.getD ab.1 .zero) - evalForm ρ (sizes.getD ab.2 .zero)) ∧
      degreeForm x df ≤ diffDeg ab)
    (h_E_sum : (unsettled.map diffDeg).sum ≤ zeros) :
    LineParamsPoly cmp sizes domain answer outDeg x :=
  let s_res := sizes.enum.foldl (fun (acc : Nat × Nat × Nat) (pair : Nat × PolyForm) =>
    let (t, m, d) := acc
    let (axis, f) := pair
    if mentionsForm x f then
      let m' := Nat.lcm m (periodForm f * cmp.divisorOf axis)
      let t' := (cmp.below.filter (fun bc => bc.1 == axis)).foldl
        (fun tb bc => max tb (threshold f bc.2)) t
      let d' := if isKnown answer then max d (degreeForm x f) else d
      (t', m', d')
    else
      acc) (0, 1, if isKnown answer then outDeg x else 0)
  have hs_inv := sizes_foldl_invariants cmp answer x sizes.enum 0 1
    (if isKnown answer then outDeg x else 0) (by decide)
    (fun p hp => h_sizes_inc p.2 (mem_of_mem_enum hp))
  have hd_inv := domain_foldl_invariants x domain s_res.1
  have hc_inv := claim_foldl_invariants x (claimForms answer) s_res.2.1 s_res.2.2
    hs_inv.2.1 h_claim_wf
  let comp := computeSidePolyComponents sizes domain answer cmp x (outDeg x)
  { T := comp.1
    M := comp.2.1
    d := comp.2.2
    E := zeros
    hM_pos := hc_inv.1
    h_domain_inc := h_domain_inc
    h_sizes_inc := h_sizes_inc
    h_claim_wf := h_claim_wf
    h_T_below := fun bc hbc hm => by
      by_cases hi : bc.1 < sizes.length
      · have hget : sizes.getD bc.1 .zero = sizes[bc.1] := by simp [List.getD, hi]
        rw [hget] at hm ⊢
        have hmem := mem_enum_of_lt sizes hi
        have hth := (hs_inv.2.2.2.2 (bc.1, sizes[bc.1]) hmem hm).2 bc hbc rfl
        exact Nat.le_trans hth hd_inv.1
      · rw [getD_zero_of_ge sizes (Nat.le_of_not_lt hi)] at hm
        simp [mentionsForm] at hm
    h_T_domain := fun f hf hm => hd_inv.2 f hf hm
    h_M_sizes := fun i hi hm => by
      have hget : sizes.getD i .zero = sizes[i] := by simp [List.getD, hi]
      rw [hget] at hm ⊢
      have hmem := mem_enum_of_lt sizes hi
      have hdvd1 := (hs_inv.2.2.2.2 (i, sizes[i]) hmem hm).1
      exact Nat.dvd_trans hdvd1 hc_inv.2.1
    h_M_claim := fun f hf hm => hc_inv.2.2.2.1 f hf hm
    h_d_out := fun hk => by
      have h1 : (if isKnown answer then outDeg x else 0) ≤ s_res.2.2 := hs_inv.2.2.2.1
      rw [hk] at h1
      simp only [↓reduceIte] at h1
      exact Nat.le_trans h1 hc_inv.2.2.1
    h_d_claim := fun f hf => hc_inv.2.2.2.2 f hf
    unsettled := unsettled
    h_settled := h_settled
    diffDeg := diffDeg
    h_diff_bound := h_diff_bound
    h_E_sum := h_E_sum }

/--
End-to-end soundness of `computeSidePoly`: agreeing on the zero-set `Z` and on the finite grid
bounded directly by `computeSidePoly sizes domain answer cmp x (zeros x) (outDeg x)` implies
agreement at EVERY assignment `ρ : Env`. Each unsettled pair `(a, b)` may use ANY well-formed
`PolyForm` `df` that evaluates to `sizes[a] - sizes[b]` (including Python's cancelled difference,
so cancelled terms like `(n + m) - (n + 2) = m - 2` contribute degree `0` in `n`).
-/
theorem computeSidePoly_sound
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (outDeg : Nat → Nat) (vars : List Nat)
    (unsettled : Nat → List (Nat × Nat)) (zeros : Nat → Nat)
    (diffDeg : Nat → Nat × Nat → Nat)
    (h_assume : ObeysPolyAssumption oracle cmp sizes domain outDeg)
    (h_domain_inc : ∀ f ∈ domain, increasing f)
    (h_sizes_inc : ∀ f ∈ sizes, increasing f)
    (h_claim_wf : ∀ f ∈ claimForms answer, wfForm f)
    (h_settled : ∀ x : Nat, ∀ ab ∈ cmp.equal, ab ∉ unsettled x →
      (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) = evalForm ρ (sizes.getD ab.2 .zero)) ∨
      (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) ≠ evalForm ρ (sizes.getD ab.2 .zero)))
    (h_diff_bound : ∀ x : Nat, ∀ ab ∈ unsettled x, ∃ df : PolyForm, wfForm df ∧
      (∀ ρ : Env, evalForm ρ df =
        evalForm ρ (sizes.getD ab.1 .zero) - evalForm ρ (sizes.getD ab.2 .zero)) ∧
      degreeForm x df ≤ diffDeg x ab)
    (h_E_sum : ∀ x : Nat, ((unsettled x).map (diffDeg x)).sum ≤ zeros x)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (unsettled x) ρ → agrees oracle domain answer ρ)
    (h_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < computeSidePoly sizes domain answer cmp x (zeros x) (outDeg x)) →
      agrees oracle domain answer ρ) :
    ∀ ρ : Env, agrees oracle domain answer ρ :=
  deciding_set_poly_sound oracle cmp sizes domain answer outDeg vars
    (fun x => lineParamsOfComputeSidePoly cmp sizes domain answer outDeg x (zeros x) (unsettled x)
      (diffDeg x) h_domain_inc h_sizes_inc h_claim_wf (h_settled x) (h_diff_bound x) (h_E_sum x))
    h_assume h_on_Z h_grid

/--
End-to-end soundness of `computeSidePolyExprs` when the oracle's output axes are bounded in
degree by a fixed list of `PolyAxisExpr` templates `outExprs`.
-/
theorem computeSidePolyExprs_sound
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (outExprs : List PolyAxisExpr) (vars : List Nat)
    (unsettled : Nat → List (Nat × Nat)) (zeros : Nat → Nat)
    (diffDeg : Nat → Nat × Nat → Nat)
    (h_assume : ObeysPolyAssumption oracle cmp sizes domain (maxPolyAxisDegree sizes outExprs))
    (h_domain_inc : ∀ f ∈ domain, increasing f)
    (h_sizes_inc : ∀ f ∈ sizes, increasing f)
    (h_claim_wf : ∀ f ∈ claimForms answer, wfForm f)
    (h_settled : ∀ x : Nat, ∀ ab ∈ cmp.equal, ab ∉ unsettled x →
      (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) = evalForm ρ (sizes.getD ab.2 .zero)) ∨
      (∀ ρ : Env, evalForm ρ (sizes.getD ab.1 .zero) ≠ evalForm ρ (sizes.getD ab.2 .zero)))
    (h_diff_bound : ∀ x : Nat, ∀ ab ∈ unsettled x, ∃ df : PolyForm, wfForm df ∧
      (∀ ρ : Env, evalForm ρ df =
        evalForm ρ (sizes.getD ab.1 .zero) - evalForm ρ (sizes.getD ab.2 .zero)) ∧
      degreeForm x df ≤ diffDeg x ab)
    (h_E_sum : ∀ x : Nat, ((unsettled x).map (diffDeg x)).sum ≤ zeros x)
    (h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (unsettled x) ρ → agrees oracle domain answer ρ)
    (h_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < computeSidePolyExprs sizes domain answer cmp outExprs x (zeros x)) →
      agrees oracle domain answer ρ) :
    ∀ ρ : Env, agrees oracle domain answer ρ :=
  computeSidePoly_sound oracle cmp sizes domain answer (maxPolyAxisDegree sizes outExprs)
    vars unsettled zeros diffDeg h_assume h_domain_inc h_sizes_inc h_claim_wf h_settled
    h_diff_bound h_E_sum h_on_Z h_grid

end ShaperulesProofs.Deciding


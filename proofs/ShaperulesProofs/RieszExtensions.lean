import ShaperulesProofs.Deciding
import ShaperulesProofs.RieszRefinement

/-!
# Riesz Refinement Extensions for Deciding Sets

Extends `ShaperulesProofs.Deciding` and `ShaperulesProofs.RieszRefinement` in pure Lean 4 `Init`
(zero Mathlib dependency) to close Artifact 2D (GitHub issue #529):

- **Zero substitution & shared-variable cancellation:**
  - `shared_factor_cancel_iff` and `shared_factor_mul_cancel_iff`: exact decomposition of
    `listProd (cs ++ xs) = listProd (cs ++ ys)` (including `a * b = a * c`) into the zero-factor
    locus `∃ c ∈ cs, c = 0` or the cancelled product equality `listProd xs = listProd ys`.
  - `substZeroForm`: zero substitution (`z ↦ 0`) on `PolyForm`, proved to preserve `evalForm`,
    `allNonnegForm`, `increasing`, `wfForm`, `ObeysAssumption`, and `agrees`, and to settle any
    shared-factor equality by sending both sides to `0`.
  - `deciding_set_sound_shared_factor`: end-to-end deciding-set soundness decomposing a shared-factor
    equality into `cs.length` zero-substitution grids plus one Riesz-parameterized grid.
- **Repeated-variable quadratic power Hilbert basis (`a * a = b * c`):**
  - `hilbert_square_pos` and `hilbert_square_nat`: pure `Nat.gcd` proof (no prime factorization)
    that `a * a = b * c ↔ ∃ u v w, a = u * v * w ∧ b = u * u * w ∧ c = v * v * w`.
  - `squareSubst`, `squareSubst_settles`, `squareSubst_surjective`, `deciding_set_sound_with_square`:
    monomial substitution settling `a * a = b * c`, preserving `increasing` and `ObeysAssumption`,
    surjecting onto all solutions over `Nat`, and lifting `Deciding.deciding_set_sound`.
- **Linear polynomial substitution (`solve` bridge) & multi-equality elimination:**
  - `substPolyForm`: exact polynomial substitution `y ↦ h` (for `allNonnegForm h`) preserving
    `evalForm`, `allNonnegForm`, `increasing`, `wfForm`, `ObeysAssumption`, and `agrees`, and
    connecting `Deciding.solve_sound` to settledness.
  - `ElimTree` and `deciding_set_sound_multi_elim`: inductive elimination over any list of
    unsettled equalities (mixing linear `solve`, `rieszSubst`, `substZeroForm`, `squareSubst`,
    and `neverEqual` steps) via induction on `U.length` and `Deciding.deciding_set_sound`.
  - `deciding_set_sound_two_riesz`: concrete 4-grid chained two-equality Riesz corollary for
    two disjoint product equalities `(a1, b1)` and `(a2, b2)` eliminated sequentially.
-/

namespace ShaperulesProofs.RieszExtensions

open ShaperulesProofs.Deciding
open ShaperulesProofs.RieszRefinement

/-! ## General Helper Lemmas -/

private theorem nodup_append_elim {α : Type} {xs ys : List α} (h : (xs ++ ys).Nodup) :
    xs.Nodup ∧ ys.Nodup ∧ ∀ x ∈ xs, x ∉ ys := by
  induction xs with
  | nil => exact ⟨List.nodup_nil, h, fun _ hx => (List.not_mem_nil _ hx).elim⟩
  | cons a as ih =>
    have ⟨ha_not, hrest⟩ := List.nodup_cons.mp h
    have ⟨has_nd, hys_nd, hdisj⟩ := ih hrest
    refine ⟨List.nodup_cons.mpr ⟨fun hmem => ha_not (List.mem_append_left ys hmem), has_nd⟩,
      hys_nd, ?_⟩
    intro x hx hxy
    cases List.mem_cons.mp hx with
    | inl hxa =>
      subst hxa
      exact ha_not (List.mem_append_right as hxy)
    | inr hxas => exact hdisj x hxas hxy

theorem update_eq_self_of_eq (ρ : Env) {z v : Nat} (h : ρ z = v) : update ρ z v = ρ := by
  funext y
  by_cases hy : y = z
  · subst hy; simp [update, h]
  · simp [update, hy]

theorem isKnown_substAnswer (σ : Nat → Mono) (answer : Answer) :
    isKnown (substAnswer σ answer) = isKnown answer := by
  cases answer <;> rfl

theorem mentionsForm_negForm (y : Nat) : ∀ (f : PolyForm),
    mentionsForm y (negForm f) = mentionsForm y f
  | .zero => rfl
  | .term _ _ rest => by simp [negForm, mentionsForm, mentionsForm_negForm y rest]

/-! ## Part 1: Zero Substitution on `PolyForm` and Shared-Variable Cancellation -/

/--
Exact decomposition of shared-factor product equality `listProd (cs ++ xs) = listProd (cs ++ ys)`
over `Nat`: either some shared factor `c ∈ cs` is zero, or `listProd xs = listProd ys`.
-/
theorem shared_factor_cancel_iff (cs xs ys : List Nat) :
    listProd (cs ++ xs) = listProd (cs ++ ys) ↔
      (∃ c ∈ cs, c = 0) ∨ listProd xs = listProd ys := by
  rw [listProd_append, listProd_append]
  constructor
  · intro heq
    by_cases h0 : listProd cs = 0
    · left
      exact ⟨0, (listProd_eq_zero_iff cs).mp h0, rfl⟩
    · right
      exact Nat.eq_of_mul_eq_mul_left (Nat.pos_of_ne_zero h0) heq
  · intro h
    cases h with
    | inl hc =>
      obtain ⟨c, hmem, rfl⟩ := hc
      have hcs0 : listProd cs = 0 := (listProd_eq_zero_iff cs).mpr hmem
      rw [hcs0, Nat.zero_mul, Nat.zero_mul]
    | inr hxy =>
      rw [hxy]

/-- Binary shared-factor cancellation corollary (`a * b = a * c ↔ a = 0 ∨ b = c`). -/
theorem shared_factor_mul_cancel_iff (a b c : Nat) :
    a * b = a * c ↔ a = 0 ∨ b = c := by
  have h := shared_factor_cancel_iff [a] [b] [c]
  simpa [listProd] using h

/-- Variable-product form of shared-factor cancellation over an environment `ρ : Env`. -/
theorem shared_factor_vars_iff (cs xs ys : List Nat) (ρ : Env) :
    evalForm ρ (prodVarsForm (cs ++ xs)) = evalForm ρ (prodVarsForm (cs ++ ys)) ↔
      (∃ c ∈ cs, ρ c = 0) ∨ evalForm ρ (prodVarsForm xs) = evalForm ρ (prodVarsForm ys) := by
  rw [evalForm_prodVarsForm, evalForm_prodVarsForm, evalForm_prodVarsForm, evalForm_prodVarsForm]
  constructor
  · intro h
    have hnat : listProd ((cs ++ xs).map ρ) = listProd ((cs ++ ys).map ρ) := Int.ofNat.inj h
    rw [List.map_append, List.map_append] at hnat
    cases (shared_factor_cancel_iff (cs.map ρ) (xs.map ρ) (ys.map ρ)).mp hnat with
    | inl hz =>
      obtain ⟨_, hv, rfl⟩ := hz
      obtain ⟨c, hc, hρc⟩ := List.mem_map.mp hv
      exact Or.inl ⟨c, hc, hρc⟩
    | inr hxy =>
      exact Or.inr (congrArg (fun n : Nat => (n : Int)) hxy)
  · intro h
    have hnat : listProd ((cs ++ xs).map ρ) = listProd ((cs ++ ys).map ρ) := by
      rw [List.map_append, List.map_append]
      apply (shared_factor_cancel_iff (cs.map ρ) (xs.map ρ) (ys.map ρ)).mpr
      cases h with
      | inl hc =>
        obtain ⟨c, hmem, hρc⟩ := hc
        exact Or.inl ⟨0, List.mem_map.mpr ⟨c, hmem, hρc⟩, rfl⟩
      | inr hxy =>
        exact Or.inr (Int.ofNat.inj hxy)
    exact congrArg (fun n : Nat => (n : Int)) hnat

/-! ### Zero Substitution (`z ↦ 0`) on `Atom`, `Mono`, and `PolyForm` -/

mutual
  /-- Substitute `var z ↦ 0` in an `Atom`; returns `none` iff the atom is `var z` itself. -/
  def substZeroAtom (z : Nat) : Atom → Option Atom
    | .var y => if y = z then none else some (.var y)
    | .floor inner d => some (.floor (substZeroForm z inner) d)

  /-- Substitute `var z ↦ 0` in a `Mono`; returns `none` iff the monomial vanishes identically. -/
  def substZeroMono (z : Nat) : Mono → Option Mono
    | .one => some .one
    | .cons a rest =>
      match substZeroAtom z a, substZeroMono z rest with
      | some a', some rest' => some (.cons a' rest')
      | _, _ => none

  /-- Substitute `var z ↦ 0` in a `PolyForm`, dropping terms whose monomial vanishes. -/
  def substZeroForm (z : Nat) : PolyForm → PolyForm
    | .zero => .zero
    | .term m c rest =>
      match substZeroMono z m with
      | none => substZeroForm z rest
      | some m' => .term m' c (substZeroForm z rest)
end

/-- Pull an oracle back along `z ↦ 0`. -/
def pullZeroOracle (z : Nat) (oracle : Env → Outcome) : Env → Outcome :=
  fun ρ => oracle (update ρ z 0)

/-- Apply zero substitution `z ↦ 0` to every `PolyForm` inside a rule's `Answer`. -/
def substZeroAnswer (z : Nat) : Answer → Answer
  | .refused exc => .refused exc
  | .known claim => .known (claim.map (Option.map (substZeroForm z)))

def evalOptAtom (ρ : Env) : Option Atom → Int
  | none => 0
  | some a => evalAtom ρ a

def evalOptMono (ρ : Env) : Option Mono → Int
  | none => 0
  | some m => evalMono ρ m

mutual
  theorem evalOptAtom_substZeroAtom (z : Nat) (ρ : Env) :
      ∀ (a : Atom), evalOptAtom ρ (substZeroAtom z a) = evalAtom (update ρ z 0) a
    | .var y => by
      by_cases hy : y = z
      · subst hy; simp [substZeroAtom, evalOptAtom, evalAtom]
      · simp [substZeroAtom, hy, evalOptAtom, evalAtom]
    | .floor inner d => by
      simp only [substZeroAtom, evalOptAtom, evalAtom]
      rw [evalForm_substZeroForm z ρ inner]

  theorem evalOptMono_substZeroMono (z : Nat) (ρ : Env) :
      ∀ (m : Mono), evalOptMono ρ (substZeroMono z m) = evalMono (update ρ z 0) m
    | .one => rfl
    | .cons a rest => by
      have ha := evalOptAtom_substZeroAtom z ρ a
      have hr := evalOptMono_substZeroMono z ρ rest
      simp only [substZeroMono, evalMono]
      cases hsa : substZeroAtom z a <;> cases hsr : substZeroMono z rest
      · rw [hsa] at ha; simp [evalOptAtom] at ha; simp [evalOptMono, ← ha]
      · rw [hsa] at ha; simp [evalOptAtom] at ha; simp [evalOptMono, ← ha]
      · rw [hsr] at hr; simp [evalOptMono] at hr; simp [evalOptMono, ← hr]
      · rw [hsa] at ha; rw [hsr] at hr
        simp [evalOptAtom, evalOptMono] at ha hr
        simp [evalOptMono, evalMono, ha, hr]

  theorem evalForm_substZeroForm (z : Nat) (ρ : Env) :
      ∀ (f : PolyForm), evalForm ρ (substZeroForm z f) = evalForm (update ρ z 0) f
    | .zero => rfl
    | .term m c rest => by
      have hm := evalOptMono_substZeroMono z ρ m
      have hr := evalForm_substZeroForm z ρ rest
      simp only [substZeroForm, evalForm]
      cases hsm : substZeroMono z m with
      | none =>
        rw [hsm] at hm
        simp [evalOptMono] at hm
        rw [← hm, Int.mul_zero, Int.zero_add, hr]
      | some m' =>
        rw [hsm] at hm
        simp [evalOptMono] at hm
        simp [evalForm, hm, hr]
end

mutual
  theorem validAtom_substZeroAtom (z : Nat) :
      ∀ {a a' : Atom}, validAtom a → substZeroAtom z a = some a' → validAtom a'
    | .var y, a', _, h => by
      by_cases hy : y = z
      · simp [substZeroAtom, hy] at h
      · simp only [substZeroAtom, hy, if_false, Option.some.injEq] at h
        subst h; trivial
    | .floor inner d, a', ⟨hd, hi⟩, h => by
      simp only [substZeroAtom, Option.some.injEq] at h
      subst h
      exact ⟨hd, allNonnegForm_substZeroForm z hi⟩

  theorem validMono_substZeroMono (z : Nat) :
      ∀ {m m' : Mono}, validMono m → substZeroMono z m = some m' → validMono m'
    | .one, m', _, h => by
      simp only [substZeroMono, Option.some.injEq] at h
      subst h; trivial
    | .cons a rest, m', ⟨ha, hr⟩, h => by
      simp only [substZeroMono] at h
      cases hsa : substZeroAtom z a with
      | none => rw [hsa] at h; cases h
      | some a' =>
        cases hsr : substZeroMono z rest with
        | none => rw [hsa, hsr] at h; cases h
        | some rest' =>
          rw [hsa, hsr] at h
          simp only [Option.some.injEq] at h
          subst h
          exact ⟨validAtom_substZeroAtom z ha hsa, validMono_substZeroMono z hr hsr⟩

  theorem allNonnegForm_substZeroForm (z : Nat) :
      ∀ {f : PolyForm}, allNonnegForm f → allNonnegForm (substZeroForm z f)
    | .zero, _ => trivial
    | .term .one c rest, ⟨hc, hr⟩ => by
      simp only [substZeroForm, substZeroMono]
      exact ⟨hc, allNonnegForm_substZeroForm z hr⟩
    | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
      simp only [substZeroForm]
      cases hsm : substZeroMono z (.cons a r) with
      | none => exact allNonnegForm_substZeroForm z hr
      | some m' =>
        have hcons : ∃ a' r', m' = .cons a' r' := by
          simp only [substZeroMono] at hsm
          cases hsa : substZeroAtom z a with
          | none => rw [hsa] at hsm; cases hsm
          | some a' =>
            cases hsr : substZeroMono z r with
            | none => rw [hsa, hsr] at hsm; cases hsm
            | some r' =>
              rw [hsa, hsr] at hsm
              exact ⟨a', r', (Option.some.inj hsm).symm⟩
        obtain ⟨a', r', rfl⟩ := hcons
        have hm' := validMono_substZeroMono z (m := .cons a r) ⟨ha, hmr⟩ hsm
        exact ⟨hc, hm'.1, hm'.2, allNonnegForm_substZeroForm z hr⟩
end

/-- Zero substitution `z ↦ 0` preserves `increasing` on every `PolyForm`. -/
theorem increasing_substZeroForm (z : Nat) :
    ∀ (f : PolyForm), increasing f → increasing (substZeroForm z f)
  | .zero, _ => trivial
  | .term .one _ rest, hr => by
    simp only [substZeroForm, substZeroMono]
    exact increasing_substZeroForm z rest hr
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
    simp only [substZeroForm]
    cases hsm : substZeroMono z (.cons a r) with
    | none => exact increasing_substZeroForm z rest hr
    | some m' =>
      have hcons : ∃ a' r', m' = .cons a' r' := by
        simp only [substZeroMono] at hsm
        cases hsa : substZeroAtom z a with
        | none => rw [hsa] at hsm; cases hsm
        | some a' =>
          cases hsr : substZeroMono z r with
          | none => rw [hsa, hsr] at hsm; cases hsm
          | some r' =>
            rw [hsa, hsr] at hsm
            exact ⟨a', r', (Option.some.inj hsm).symm⟩
      obtain ⟨a', r', rfl⟩ := hcons
      have hm' := validMono_substZeroMono z (m := .cons a r) ⟨ha, hmr⟩ hsm
      exact ⟨hc, hm'.1, hm'.2, increasing_substZeroForm z rest hr⟩

mutual
  theorem wfAtom_substZeroAtom (z : Nat) :
      ∀ {a a' : Atom}, wfAtom a → substZeroAtom z a = some a' → wfAtom a'
    | .var y, a', _, h => by
      by_cases hy : y = z
      · simp [substZeroAtom, hy] at h
      · simp only [substZeroAtom, hy, if_false, Option.some.injEq] at h
        subst h; trivial
    | .floor inner d, a', ⟨hd, hw⟩, h => by
      simp only [substZeroAtom, Option.some.injEq] at h
      subst h
      exact ⟨hd, wfForm_substZeroForm z hw⟩

  theorem wfMono_substZeroMono (z : Nat) :
      ∀ {m m' : Mono}, wfMono m → substZeroMono z m = some m' → wfMono m'
    | .one, m', _, h => by
      simp only [substZeroMono, Option.some.injEq] at h
      subst h; trivial
    | .cons a rest, m', ⟨ha, hr⟩, h => by
      simp only [substZeroMono] at h
      cases hsa : substZeroAtom z a with
      | none => rw [hsa] at h; cases h
      | some a' =>
        cases hsr : substZeroMono z rest with
        | none => rw [hsa, hsr] at h; cases h
        | some rest' =>
          rw [hsa, hsr] at h
          simp only [Option.some.injEq] at h
          subst h
          exact ⟨wfAtom_substZeroAtom z ha hsa, wfMono_substZeroMono z hr hsr⟩

  theorem wfForm_substZeroForm (z : Nat) :
      ∀ {f : PolyForm}, wfForm f → wfForm (substZeroForm z f)
    | .zero, _ => trivial
    | .term m _ rest, ⟨hm, hr⟩ => by
      simp only [substZeroForm]
      cases hsm : substZeroMono z m with
      | none => exact wfForm_substZeroForm z hr
      | some m' => exact ⟨wfMono_substZeroMono z hm hsm, wfForm_substZeroForm z hr⟩
end

theorem claimForms_substZeroAnswer_wf (z : Nat) (answer : Answer)
    (h : ∀ f ∈ claimForms answer, wfForm f) :
    ∀ f ∈ claimForms (substZeroAnswer z answer), wfForm f := by
  cases answer with
  | refused _ =>
    intro f hf; cases hf
  | known claim =>
    intro f hf
    unfold substZeroAnswer claimForms at hf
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
      exact wfForm_substZeroForm z (h g hg)

theorem getD_map_substZeroForm (z : Nat) (sizes : List PolyForm) (i : Nat) :
    (sizes.map (substZeroForm z)).getD i .zero = substZeroForm z (sizes.getD i .zero) := by
  induction sizes generalizing i with
  | nil => simp [List.getD, substZeroForm]
  | cons s ss ih =>
    cases i with
    | zero => simp [List.getD]
    | succ k => simpa [List.getD] using ih k

theorem isValid_substZero (z : Nat) (domain : List PolyForm) (ρ : Env) :
    isValid (domain.map (substZeroForm z)) ρ ↔ isValid domain (update ρ z 0) := by
  constructor
  · intro hv f hf
    have h := hv (substZeroForm z f) (List.mem_map.mpr ⟨f, hf, rfl⟩)
    rwa [evalForm_substZeroForm z ρ f] at h
  · intro hv g hg
    obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
    rw [evalForm_substZeroForm z ρ f]
    exact hv f hf

theorem samePiece_substZero (z : Nat) (cmp : Compares) (sizes : List PolyForm) (ρ1 ρ2 : Env) :
    samePiece cmp (sizes.map (substZeroForm z)) ρ1 ρ2 ↔
      samePiece cmp sizes (update ρ1 z 0) (update ρ2 z 0) := by
  simp only [samePiece, getD_map_substZeroForm, evalForm_substZeroForm z]

/-- Zero substitution `z ↦ 0` preserves the trusted NumPy assumption `ObeysAssumption`. -/
theorem obeysAssumption_substZero (z : Nat) (oracle : Env → Outcome)
    (cmp : Compares) (sizes domain : List PolyForm)
    (h_assume : ObeysAssumption oracle cmp sizes domain) :
    ObeysAssumption (pullZeroOracle z oracle) cmp
      (sizes.map (substZeroForm z)) (domain.map (substZeroForm z)) := by
  intro ρ0
  cases h_assume (update ρ0 z 0) with
  | inl hraised =>
    obtain ⟨exc, hexc⟩ := hraised
    left
    refine ⟨exc, fun ρ hsp hv => ?_⟩
    exact hexc (update ρ z 0) ((samePiece_substZero z cmp sizes ρ0 ρ).mp hsp)
      ((isValid_substZero z domain ρ).mp hv)
  | inr hshaped =>
    obtain ⟨fs, hbounds, hfs⟩ := hshaped
    right
    refine ⟨fs, ?_, ?_⟩
    · intro af haf i hi
      rw [List.length_map]
      exact hbounds af haf i hi
    · intro ρ hsp hv
      have horig := hfs (update ρ z 0) ((samePiece_substZero z cmp sizes ρ0 ρ).mp hsp)
        ((isValid_substZero z domain ρ).mp hv)
      have hmap : fs.map (evalAxisFormula cmp (sizes.map (substZeroForm z)) ρ) =
          fs.map (evalAxisFormula cmp sizes (update ρ z 0)) := by
        apply List.map_congr_left
        intro af _
        unfold evalAxisFormula
        cases af.src with
        | none => rfl
        | some i =>
          simp only [getD_map_substZeroForm, evalForm_substZeroForm z]
      simpa [pullZeroOracle, hmap] using horig

theorem agrees_substZero (z : Nat) (oracle : Env → Outcome)
    (domain : List PolyForm) (answer : Answer) (ρ : Env) :
    agrees (pullZeroOracle z oracle) (domain.map (substZeroForm z)) (substZeroAnswer z answer) ρ ↔
      agrees oracle domain answer (update ρ z 0) := by
  unfold agrees
  rw [isValid_substZero z domain ρ]
  cases answer with
  | refused exc =>
    simp [substZeroAnswer, pullZeroOracle]
  | known claim =>
    simp only [substZeroAnswer, pullZeroOracle]
    constructor
    · intro h hv
      obtain ⟨dims, hsh, hlen, hmatch⟩ := h hv
      refine ⟨dims, hsh, by simpa using hlen, ?_⟩
      intro k hk
      have hk' : k < (claim.map (Option.map (substZeroForm z))).length := by simpa using hk
      have hm := hmatch k hk'
      simp only [List.getElem_map] at hm
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        simpa [Option.map, evalForm_substZeroForm z ρ f] using hm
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
        simpa [Option.map, evalForm_substZeroForm z ρ f] using hm

/-- Substituting `c ↦ 0` for any `c ∈ cs` sends `prodVarsForm (cs ++ xs)` to `0` everywhere. -/
theorem substZero_prodVarsForm_eq_zero {c : Nat} {vs : List Nat} (hc : c ∈ vs) (τ : Env) :
    evalForm τ (substZeroForm c (prodVarsForm vs)) = 0 := by
  rw [evalForm_substZeroForm, evalForm_prodVarsForm]
  have hmem0 : (0 : Nat) ∈ vs.map (update τ c 0) :=
    List.mem_map.mpr ⟨c, hc, update_self τ c 0⟩
  have hz : listProd (vs.map (update τ c 0)) = 0 := (listProd_eq_zero_iff _).mpr hmem0
  simp [hz]

/-- Zero substitution for `c ∈ cs` settles the shared-factor equality `prodVarsForm (cs ++ xs) = prodVarsForm (cs ++ ys)`. -/
theorem substZero_settles_shared_prod (cs xs ys : List Nat) {c : Nat} (hc : c ∈ cs) (τ : Env) :
    evalForm τ (substZeroForm c (prodVarsForm (cs ++ xs))) =
      evalForm τ (substZeroForm c (prodVarsForm (cs ++ ys))) := by
  rw [substZero_prodVarsForm_eq_zero (List.mem_append_left xs hc) τ,
    substZero_prodVarsForm_eq_zero (List.mem_append_left ys hc) τ]

/-- Riesz substitution on `(xs, ys)` also settles `prodVarsForm (cs ++ xs) = prodVarsForm (cs ++ ys)` for any shared prefix `cs`. -/
theorem rieszSubst_settles_shared_prod (cs xs ys : List Nat) (hnd : (xs ++ ys).Nodup)
    (base : Nat) (τ : Env) :
    evalForm τ (substMonoForm (rieszSubst xs ys base) (prodVarsForm (cs ++ xs))) =
      evalForm τ (substMonoForm (rieszSubst xs ys base) (prodVarsForm (cs ++ ys))) := by
  let σ := rieszSubst xs ys base
  have hσ := rieszSubst_validMono xs ys base
  rw [evalForm_substMonoForm σ hσ τ, evalForm_substMonoForm σ hσ τ]
  rw [evalForm_prodVarsForm, evalForm_prodVarsForm]
  rw [List.map_append, List.map_append, listProd_append, listProd_append]
  have hxy : evalForm τ (substMonoForm σ (prodVarsForm xs)) =
      evalForm τ (substMonoForm σ (prodVarsForm ys)) :=
    rieszSubst_settles_prod xs ys hnd base τ
  rw [evalForm_substMonoForm σ hσ τ, evalForm_substMonoForm σ hσ τ,
    evalForm_prodVarsForm, evalForm_prodVarsForm] at hxy
  have hxy_nat : listProd (xs.map (pullEnv σ τ)) = listProd (ys.map (pullEnv σ τ)) :=
    Int.ofNat.inj hxy
  rw [hxy_nat]

/-- Zero-set pullback for shared-factor cancellation: covering every zero-factor branch `c ↦ 0`
and the cancelled Riesz branch `xs = ys` covers the full locus `prodVarsForm (cs ++ xs) = prodVarsForm (cs ++ ys)`. -/
theorem shared_factor_zero_set_sound
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer)
    (cs xs ys : List Nat) (base : Nat)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms answer, varsLtForm base f)
    (h_zero_branches : ∀ c ∈ cs, ∀ τ : Env,
      agrees (pullZeroOracle c oracle) (domain.map (substZeroForm c)) (substZeroAnswer c answer) τ)
    (h_riesz_branch : ∀ τ : Env,
      agrees (pullOracle (rieszSubst xs ys base) oracle)
        (domain.map (substMonoForm (rieszSubst xs ys base)))
        (substAnswer (rieszSubst xs ys base) answer) τ) :
    ∀ ρ : Env, evalForm ρ (prodVarsForm (cs ++ xs)) = evalForm ρ (prodVarsForm (cs ++ ys)) →
      agrees oracle domain answer ρ := by
  intro ρ heq
  cases (shared_factor_vars_iff cs xs ys ρ).mp heq with
  | inl hc =>
    obtain ⟨c, hmem, hρc⟩ := hc
    have hag := (agrees_substZero c oracle domain answer ρ).mp (h_zero_branches c hmem ρ)
    rwa [update_eq_self_of_eq ρ hρc] at hag
  | inr hxy =>
    exact riesz_zero_set_sound oracle domain answer xs ys base
      h_oracle_ext h_dom_lt h_claim_lt h_riesz_branch ρ hxy

/-- Numerical grid bounds `(T, M, d)` for a zero-substituted question `c ↦ 0` (with `E = 0`). -/
structure ZeroGridBounds (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (c x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  hM_pos : 0 < M
  h_T_below : ∀ bc ∈ cmp.below,
    threshold ((sizes.map (substZeroForm c)).getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ domain.map (substZeroForm c), threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < sizes.length →
    periodForm ((sizes.map (substZeroForm c)).getD i .zero) * cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms (substZeroAnswer c answer), periodForm f ∣ M
  h_d_sizes : isKnown answer = true → ∀ i : Nat, i < sizes.length →
    degreeForm x ((sizes.map (substZeroForm c)).getD i .zero) ≤ d
  h_d_claim : ∀ f ∈ claimForms (substZeroAnswer c answer), degreeForm x f ≤ d

/--
End-to-end deciding-set theorem for shared-variable cancellation (`listProd (cs ++ xs) = listProd (cs ++ ys)`,
including `a * b = a * c`):
agreement on the main grid, one finite zero-substitution grid per shared factor `c ∈ cs` (each with `E = 0`),
and one finite Riesz-parameterized grid for `xs = ys` (with `E = 0`) implies agreement for all `ρ : Env`.
-/
theorem deciding_set_sound_shared_factor
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (vars rieszVars : List Nat) (zeroVars : Nat → List Nat)
    (cs xs ys : List Nat) (hnd : (xs ++ ys).Nodup) (base : Nat)
    (a b : Nat)
    (h_size_a : sizes.getD a .zero = prodVarsForm (cs ++ xs))
    (h_size_b : sizes.getD b .zero = prodVarsForm (cs ++ ys))
    (lp : ∀ x : Nat, LineParams cmp sizes domain answer x)
    (h_unsettled : ∀ x : Nat, (lp x).unsettled = [(a, b)])
    (zgb : ∀ c ∈ cs, ∀ x : Nat, ZeroGridBounds cmp sizes domain answer c x)
    (rgb : ∀ x : Nat, RieszGridBounds cmp sizes domain answer xs ys base x)
    (h_assume : ObeysAssumption oracle cmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms answer, varsLtForm base f)
    (h_main_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agrees oracle domain answer ρ)
    (h_zero_grids : ∀ c (hc : c ∈ cs), ∀ τ : Env,
      (∀ x ∈ zeroVars c, τ x < (zgb c hc x).T + (zgb c hc x).M * ((zgb c hc x).d + 1 + 0)) →
      agrees (pullZeroOracle c oracle) (domain.map (substZeroForm c)) (substZeroAnswer c answer) τ)
    (h_riesz_grid : ∀ τ : Env,
      (∀ x ∈ rieszVars, τ x < (rgb x).T + (rgb x).M * ((rgb x).d + 1 + 0)) →
      agrees (pullOracle (rieszSubst xs ys base) oracle)
        (domain.map (substMonoForm (rieszSubst xs ys base)))
        (substAnswer (rieszSubst xs ys base) answer) τ) :
    ∀ ρ : Env, agrees oracle domain answer ρ := by
  -- 1. Discharge every zero-factor branch `c ↦ 0` for `c ∈ cs`.
  have h_zero_all : ∀ c ∈ cs, ∀ τ : Env,
      agrees (pullZeroOracle c oracle) (domain.map (substZeroForm c)) (substZeroAnswer c answer) τ := by
    intro c hc
    have h_assume_z := obeysAssumption_substZero c oracle cmp sizes domain h_assume
    have h_wf_out_z : ∀ i : Nat, i ≥ (sizes.map (substZeroForm c)).length →
        (sizes.map (substZeroForm c)).getD i .zero = .zero := by
      intro i hi
      rw [List.length_map] at hi
      rw [getD_map_substZeroForm, h_wf_out i hi]
      rfl
    have h_isKnown_z : isKnown (substZeroAnswer c answer) = isKnown answer := by
      cases answer <;> rfl
    let lp_z : ∀ x : Nat,
        LineParams cmp (sizes.map (substZeroForm c)) (domain.map (substZeroForm c))
          (substZeroAnswer c answer) x := fun x =>
      { T := (zgb c hc x).T
        M := (zgb c hc x).M
        d := (zgb c hc x).d
        E := 0
        hM_pos := (zgb c hc x).hM_pos
        h_domain_inc := fun g hg => by
          obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
          exact increasing_substZeroForm c f ((lp 0).h_domain_inc f hf)
        h_sizes_inc := fun g hg => by
          obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
          exact increasing_substZeroForm c f ((lp 0).h_sizes_inc f hf)
        h_claim_wf := claimForms_substZeroAnswer_wf c answer (lp 0).h_claim_wf
        h_T_below := (zgb c hc x).h_T_below
        h_T_domain := (zgb c hc x).h_T_domain
        h_M_sizes := fun i hi => (zgb c hc x).h_M_sizes i (by simpa using hi)
        h_M_claim := (zgb c hc x).h_M_claim
        h_d_sizes := fun hk i hi => (zgb c hc x).h_d_sizes (h_isKnown_z ▸ hk) i (by simpa using hi)
        h_d_claim := (zgb c hc x).h_d_claim
        unsettled := []
        h_settled := fun ab hab _ => by
          by_cases h_ab : ab = (a, b)
          · subst h_ab
            left
            intro τ
            rw [getD_map_substZeroForm, getD_map_substZeroForm, h_size_a, h_size_b]
            exact substZero_settles_shared_prod cs xs ys hc τ
          · have hnot : ab ∉ (lp 0).unsettled := by
              rw [h_unsettled 0]
              exact fun hmem => h_ab (List.mem_singleton.mp hmem)
            cases (lp 0).h_settled ab hab hnot with
            | inl hall =>
              left
              intro τ
              rw [getD_map_substZeroForm, getD_map_substZeroForm,
                evalForm_substZeroForm, evalForm_substZeroForm]
              exact hall (update τ c 0)
            | inr hne =>
              right
              intro τ
              rw [getD_map_substZeroForm, getD_map_substZeroForm,
                evalForm_substZeroForm, evalForm_substZeroForm]
              exact hne (update τ c 0)
        h_E_sum := by simp }
    exact deciding_set_sound (pullZeroOracle c oracle) cmp
      (sizes.map (substZeroForm c)) (domain.map (substZeroForm c)) (substZeroAnswer c answer)
      (zeroVars c) lp_z h_assume_z h_wf_out_z
      (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
      (h_zero_grids c hc)
  -- 2. Discharge the positive-cancellation Riesz branch `xs = ys`.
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
  let lp_r : ∀ x : Nat,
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
      h_d_sizes := fun hk i hi => (rgb x).h_d_sizes (isKnown_substAnswer σ answer ▸ hk) i (by simpa using hi)
      h_d_claim := (rgb x).h_d_claim
      unsettled := []
      h_settled := fun ab hab _ => by
        by_cases h_ab : ab = (a, b)
        · subst h_ab
          left
          intro τ
          rw [getD_map_substMonoForm, getD_map_substMonoForm, h_size_a, h_size_b]
          exact rieszSubst_settles_shared_prod cs xs ys hnd base τ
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
  have h_riesz_all : ∀ τ : Env,
      agrees (pullOracle σ oracle) (domain.map (substMonoForm σ)) (substAnswer σ answer) τ :=
    deciding_set_sound (pullOracle σ oracle) cmp
      (sizes.map (substMonoForm σ)) (domain.map (substMonoForm σ)) (substAnswer σ answer)
      rieszVars lp_r h_assume_r h_wf_out_r
      (fun _ _ _ hZ => by obtain ⟨_, hab, _⟩ := hZ; cases hab)
      h_riesz_grid
  -- 3. Combine with the main grid via `Deciding.deciding_set_sound`.
  have h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agrees oracle domain answer ρ := by
    intro x _ ρ hZ
    obtain ⟨ab, hab, heq⟩ := hZ
    rw [h_unsettled x] at hab
    have hab_eq : ab = (a, b) := List.mem_singleton.mp hab
    subst hab_eq
    rw [h_size_a, h_size_b] at heq
    exact shared_factor_zero_set_sound oracle domain answer cs xs ys base
      h_oracle_ext h_dom_lt h_claim_lt h_zero_all h_riesz_all ρ heq
  exact deciding_set_sound oracle cmp sizes domain answer vars lp h_assume h_wf_out h_on_Z h_main_grid

/-! ## Part 2: Repeated-Variable Quadratic Power Hilbert Basis (`a * a = b * c`) -/

/--
Quadratic Hilbert basis over `Nat_{>0}` using only `Nat.gcd`:
for `a, b, c > 0`, `a * a = b * c` iff there exist `u, v, w > 0` with
`a = u * v * w`, `b = u * u * w`, and `c = v * v * w`.
-/
theorem hilbert_square_pos {a b c : Nat} (ha : 0 < a) (hb : 0 < b) (_hc : 0 < c) :
    a * a = b * c ↔
      ∃ u v w : Nat, 0 < u ∧ 0 < v ∧ 0 < w ∧
        a = u * v * w ∧ b = u * u * w ∧ c = v * v * w := by
  constructor
  · intro heq
    let g := Nat.gcd a b
    have hg : 0 < g := Nat.gcd_pos_of_pos_left b ha
    let a' := a / g
    let b' := b / g
    have hga : g * a' = a := Nat.mul_div_cancel' (Nat.gcd_dvd_left a b)
    have hgb : g * b' = b := Nat.mul_div_cancel' (Nat.gcd_dvd_right a b)
    have ha' : 0 < a' := Nat.pos_of_mul_pos_left (hga.symm ▸ ha)
    have hb' : 0 < b' := Nat.pos_of_mul_pos_left (hgb.symm ▸ hb)
    have hcop : Nat.gcd a' b' = 1 := gcd_div_gcd_eq_one hg
    have hred : g * (a' * a') = b' * c := by
      apply Nat.eq_of_mul_eq_mul_left hg
      calc
        g * (g * (a' * a')) = (g * a') * (g * a') := by
          simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
        _ = a * a := by rw [hga]
        _ = b * c := heq
        _ = g * (b' * c) := by rw [← hgb, Nat.mul_assoc]
    have hb'_dvd_aa_g : b' ∣ a' * (a' * g) := by
      refine ⟨c, ?_⟩
      calc
        a' * (a' * g) = g * (a' * a') := by
          simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
        _ = b' * c := hred
    have hb'_dvd_ag : b' ∣ a' * g :=
      dvd_of_gcd_eq_one_of_dvd_mul_left hcop hb'_dvd_aa_g
    have hb'_dvd_g : b' ∣ g :=
      dvd_of_gcd_eq_one_of_dvd_mul_left hcop hb'_dvd_ag
    let w := g / b'
    have hb'w : b' * w = g := Nat.mul_div_cancel' hb'_dvd_g
    have hw : 0 < w := Nat.pos_of_mul_pos_left (hb'w.symm ▸ hg)
    have ha_eq : a = b' * a' * w := by
      calc
        a = g * a' := hga.symm
        _ = (b' * w) * a' := by rw [hb'w]
        _ = b' * a' * w := by simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    have hb_eq : b = b' * b' * w := by
      calc
        b = g * b' := hgb.symm
        _ = (b' * w) * b' := by rw [hb'w]
        _ = b' * b' * w := by simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    have hc_eq : c = a' * a' * w := by
      apply Nat.eq_of_mul_eq_mul_left hb'
      calc
        b' * c = g * (a' * a') := hred.symm
        _ = (b' * w) * (a' * a') := by rw [hb'w]
        _ = b' * (a' * a' * w) := by simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    exact ⟨b', a', w, hb', ha', hw, ha_eq, hb_eq, hc_eq⟩
  · rintro ⟨u, v, w, _, _, _, rfl, rfl, rfl⟩
    simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

/--
Unconditional quadratic Hilbert basis over all of `Nat` (including zeros):
`a * a = b * c` iff there exist `u, v, w : Nat` with
`a = u * v * w`, `b = u * u * w`, and `c = v * v * w`.
-/
theorem hilbert_square_nat (a b c : Nat) :
    a * a = b * c ↔
      ∃ u v w : Nat, a = u * v * w ∧ b = u * u * w ∧ c = v * v * w := by
  constructor
  · intro heq
    by_cases ha : a = 0
    · subst ha
      simp only [Nat.zero_mul] at heq
      cases Nat.mul_eq_zero.mp heq.symm with
      | inl hb =>
        subst hb
        exact ⟨0, 1, c, by simp, by simp, by simp⟩
      | inr hc =>
        subst hc
        exact ⟨1, 0, b, by simp, by simp, by simp⟩
    · have hap : 0 < a := Nat.pos_of_ne_zero ha
      have hbcp : 0 < b * c := heq ▸ Nat.mul_pos hap hap
      have hbp : 0 < b := Nat.pos_of_mul_pos_right hbcp
      have hcp : 0 < c := Nat.pos_of_mul_pos_left hbcp
      obtain ⟨u, v, w, _, _, _, ha_eq, hb_eq, hc_eq⟩ :=
        (hilbert_square_pos hap hbp hcp).mp heq
      exact ⟨u, v, w, ha_eq, hb_eq, hc_eq⟩
  · rintro ⟨u, v, w, rfl, rfl, rfl⟩
    simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

/--
Canonical Hilbert-basis monomial substitution for the repeated-variable quadratic equality
`xa * xa = xb * xc`, allocating three fresh variables `u = base`, `v = base + 1`, `w = base + 2`:
`xa ↦ u * v * w`, `xb ↦ u * u * w`, `xc ↦ v * v * w`, and identity on all other variables.
-/
def squareSubst (xa xb xc base : Nat) (z : Nat) : Mono :=
  if z = xa then prodVarsMono [base, base + 1, base + 2]
  else if z = xb then prodVarsMono [base, base, base + 2]
  else if z = xc then prodVarsMono [base + 1, base + 1, base + 2]
  else .cons (.var z) .one

theorem squareSubst_validMono (xa xb xc base z : Nat) :
    validMono (squareSubst xa xb xc base z) := by
  unfold squareSubst
  split
  · exact validMono_prodVarsMono _
  · split
    · exact validMono_prodVarsMono _
    · split
      · exact validMono_prodVarsMono _
      · exact ⟨trivial, trivial⟩

/-- `squareSubst` preserves `increasing` on every `PolyForm`. -/
theorem increasing_squareSubst (xa xb xc base : Nat) (f : PolyForm) (hi : increasing f) :
    increasing (substMonoForm (squareSubst xa xb xc base) f) :=
  increasing_substMonoForm (squareSubst xa xb xc base) (squareSubst_validMono xa xb xc base) f hi

/-- `squareSubst` preserves the trusted NumPy assumption `ObeysAssumption`. -/
theorem obeysAssumption_squareSubst (xa xb xc base : Nat)
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm)
    (h_assume : ObeysAssumption oracle cmp sizes domain) :
    ObeysAssumption (pullOracle (squareSubst xa xb xc base) oracle) cmp
      (sizes.map (substMonoForm (squareSubst xa xb xc base)))
      (domain.map (substMonoForm (squareSubst xa xb xc base))) :=
  obeysAssumption_substMono (squareSubst xa xb xc base) (squareSubst_validMono xa xb xc base)
    oracle cmp sizes domain h_assume

/--
`squareSubst` turns `prodVarsForm [xa, xa] = prodVarsForm [xb, xc]` into an algebraic identity
holding at every environment `τ : Env`.
-/
theorem squareSubst_settles (xa xb xc base : Nat)
    (hab : xa ≠ xb) (hac : xa ≠ xc) (hbc : xb ≠ xc) (τ : Env) :
    evalForm τ (substMonoForm (squareSubst xa xb xc base) (prodVarsForm [xa, xa])) =
      evalForm τ (substMonoForm (squareSubst xa xb xc base) (prodVarsForm [xb, xc])) := by
  let σ := squareSubst xa xb xc base
  have hσ := squareSubst_validMono xa xb xc base
  rw [evalForm_substMonoForm σ hσ τ, evalForm_substMonoForm σ hσ τ]
  rw [evalForm_prodVarsForm, evalForm_prodVarsForm]
  congr 1
  simp only [List.map_cons, List.map_nil, listProd_cons, listProd_nil, Nat.mul_one]
  have hba : xb ≠ xa := Ne.symm hab
  have hca : xc ≠ xa := Ne.symm hac
  have hcb : xc ≠ xb := Ne.symm hbc
  have hxa : pullEnv σ τ xa = τ base * τ (base + 1) * τ (base + 2) := by
    unfold pullEnv σ squareSubst
    rw [if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
    simp [listProd, Nat.mul_assoc]
  have hxb : pullEnv σ τ xb = τ base * τ base * τ (base + 2) := by
    unfold pullEnv σ squareSubst
    rw [if_neg hba, if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
    simp [listProd, Nat.mul_assoc]
  have hxc : pullEnv σ τ xc = τ (base + 1) * τ (base + 1) * τ (base + 2) := by
    unfold pullEnv σ squareSubst
    rw [if_neg hca, if_neg hcb, if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
    simp [listProd, Nat.mul_assoc]
  rw [hxa, hxb, hxc]
  exact (hilbert_square_nat _ _ _).mpr ⟨τ base, τ (base + 1), τ (base + 2), rfl, rfl, rfl⟩

/-- Witness environment for `squareSubst` realizing `(u, v, w)` at `(base, base + 1, base + 2)`. -/
def squareWitnessEnv (ρ : Env) (base u v w : Nat) (z : Nat) : Nat :=
  if z = base then u
  else if z = base + 1 then v
  else if z = base + 2 then w
  else ρ z

/--
Surjectivity of `squareSubst` over all of `Nat`: every assignment `ρ` satisfying
`ρ xa * ρ xa = ρ xb * ρ xc` arises (on all variables `< base`) as `pullEnv (squareSubst ...) τ`.
-/
theorem squareSubst_surjective (xa xb xc base : Nat)
    (hab : xa ≠ xb) (hac : xa ≠ xc) (hbc : xb ≠ xc)
    (ρ : Env) (heq : ρ xa * ρ xa = ρ xb * ρ xc) :
    ∃ τ : Env, ∀ z < base, pullEnv (squareSubst xa xb xc base) τ z = ρ z := by
  obtain ⟨u, v, w, ha_eq, hb_eq, hc_eq⟩ := (hilbert_square_nat (ρ xa) (ρ xb) (ρ xc)).mp heq
  let τ := squareWitnessEnv ρ base u v w
  refine ⟨τ, fun z hz => ?_⟩
  have hτu : τ base = u := by simp [τ, squareWitnessEnv]
  have hτv : τ (base + 1) = v := by
    have h1 : base + 1 ≠ base := by omega
    simp [τ, squareWitnessEnv, h1]
  have hτw : τ (base + 2) = w := by
    have h1 : base + 2 ≠ base := by omega
    have h2 : base + 2 ≠ base + 1 := by omega
    simp [τ, squareWitnessEnv, h1, h2]
  have hba : xb ≠ xa := Ne.symm hab
  have hca : xc ≠ xa := Ne.symm hac
  have hcb : xc ≠ xb := Ne.symm hbc
  unfold pullEnv squareSubst
  by_cases hzx : z = xa
  · subst hzx
    rw [if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
    simp [listProd, hτu, hτv, hτw, ha_eq, Nat.mul_assoc]
  · by_cases hzb : z = xb
    · subst hzb
      rw [if_neg hba, if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
      simp [listProd, hτu, hτw, hb_eq, Nat.mul_assoc]
    · by_cases hzc : z = xc
      · subst hzc
        rw [if_neg hca, if_neg hcb, if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
        simp [listProd, hτv, hτw, hc_eq, Nat.mul_assoc]
      · have h0 : z ≠ base := by omega
        have h1 : z ≠ base + 1 := by omega
        have h2 : z ≠ base + 2 := by omega
        simp [hzx, hzb, hzc, evalMono, evalAtom, τ, squareWitnessEnv, h0, h1, h2]

/-- Positive surjectivity of `squareSubst`: positive solutions lift to strictly positive `(u, v, w)`. -/
theorem squareSubst_surjective_pos (xa xb xc base : Nat)
    (hab : xa ≠ xb) (hac : xa ≠ xc) (hbc : xb ≠ xc)
    (ρ : Env) (ha : 0 < ρ xa) (hb : 0 < ρ xb) (hc : 0 < ρ xc)
    (heq : ρ xa * ρ xa = ρ xb * ρ xc) :
    ∃ τ : Env,
      (∀ z < base, pullEnv (squareSubst xa xb xc base) τ z = ρ z) ∧
      0 < τ base ∧ 0 < τ (base + 1) ∧ 0 < τ (base + 2) := by
  obtain ⟨u, v, w, hu, hv, hw, ha_eq, hb_eq, hc_eq⟩ := (hilbert_square_pos ha hb hc).mp heq
  let τ := squareWitnessEnv ρ base u v w
  have hτu : τ base = u := by simp [τ, squareWitnessEnv]
  have hτv : τ (base + 1) = v := by
    have h1 : base + 1 ≠ base := by omega
    simp [τ, squareWitnessEnv, h1]
  have hτw : τ (base + 2) = w := by
    have h1 : base + 2 ≠ base := by omega
    have h2 : base + 2 ≠ base + 1 := by omega
    simp [τ, squareWitnessEnv, h1, h2]
  have hba : xb ≠ xa := Ne.symm hab
  have hca : xc ≠ xa := Ne.symm hac
  have hcb : xc ≠ xb := Ne.symm hbc
  refine ⟨τ, fun z hz => ?_, by rwa [hτu], by rwa [hτv], by rwa [hτw]⟩
  unfold pullEnv squareSubst
  by_cases hzx : z = xa
  · subst hzx
    rw [if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
    simp [listProd, hτu, hτv, hτw, ha_eq, Nat.mul_assoc]
  · by_cases hzb : z = xb
    · subst hzb
      rw [if_neg hba, if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
      simp [listProd, hτu, hτw, hb_eq, Nat.mul_assoc]
    · by_cases hzc : z = xc
      · subst hzc
        rw [if_neg hca, if_neg hcb, if_pos rfl, evalMono_prodVarsMono, Int.toNat_ofNat]
        simp [listProd, hτv, hτw, hc_eq, Nat.mul_assoc]
      · have h0 : z ≠ base := by omega
        have h1 : z ≠ base + 1 := by omega
        have h2 : z ≠ base + 2 := by omega
        simp [hzx, hzb, hzc, evalMono, evalAtom, τ, squareWitnessEnv, h0, h1, h2]

/-- Zero-set pullback theorem for `squareSubst`. -/
theorem square_zero_set_sound
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer)
    (xa xb xc base : Nat) (hab : xa ≠ xb) (hac : xa ≠ xc) (hbc : xb ≠ xc)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms answer, varsLtForm base f)
    (h_param : ∀ τ : Env,
      agrees (pullOracle (squareSubst xa xb xc base) oracle)
        (domain.map (substMonoForm (squareSubst xa xb xc base)))
        (substAnswer (squareSubst xa xb xc base) answer) τ) :
    ∀ ρ : Env, evalForm ρ (prodVarsForm [xa, xa]) = evalForm ρ (prodVarsForm [xb, xc]) →
      agrees oracle domain answer ρ := by
  intro ρ heq
  rw [evalForm_prodVarsForm, evalForm_prodVarsForm] at heq
  have hnat : ρ xa * ρ xa = ρ xb * ρ xc := by
    have h := Int.ofNat.inj heq
    simpa [listProd] using h
  obtain ⟨τ, hτ⟩ := squareSubst_surjective xa xb xc base hab hac hbc ρ hnat
  have hag_pull : agrees oracle domain answer (pullEnv (squareSubst xa xb xc base) τ) :=
    (agrees_substMono (squareSubst xa xb xc base) (squareSubst_validMono xa xb xc base)
      oracle domain answer τ).mp (h_param τ)
  exact (agrees_congr_lt hτ (h_oracle_ext _ _ hτ) h_dom_lt h_claim_lt).mp hag_pull

/-- Numerical grid bounds `(T, M, d)` for a `squareSubst`-parameterized question (with `E = 0`). -/
structure SquareGridBounds (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (xa xb xc base x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  hM_pos : 0 < M
  h_T_below : ∀ bc ∈ cmp.below,
    threshold ((sizes.map (substMonoForm (squareSubst xa xb xc base))).getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ domain.map (substMonoForm (squareSubst xa xb xc base)), threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < sizes.length →
    periodForm ((sizes.map (substMonoForm (squareSubst xa xb xc base))).getD i .zero) *
      cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms (substAnswer (squareSubst xa xb xc base) answer), periodForm f ∣ M
  h_d_sizes : isKnown answer = true → ∀ i : Nat, i < sizes.length →
    degreeForm x ((sizes.map (substMonoForm (squareSubst xa xb xc base))).getD i .zero) ≤ d
  h_d_claim : ∀ f ∈ claimForms (substAnswer (squareSubst xa xb xc base) answer), degreeForm x f ≤ d

/--
End-to-end deciding-set theorem for repeated-variable quadratic equalities `xa * xa = xb * xc`:
agreement on the finite main grid plus the finite `squareSubst`-parameterized grid (`E = 0`)
implies agreement at every assignment `ρ : Env`.
-/
theorem deciding_set_sound_with_square
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm) (answer : Answer)
    (vars squareVars : List Nat)
    (xa xb xc base : Nat) (hab : xa ≠ xb) (hac : xa ≠ xc) (hbc : xb ≠ xc)
    (a b : Nat)
    (h_size_a : sizes.getD a .zero = prodVarsForm [xa, xa])
    (h_size_b : sizes.getD b .zero = prodVarsForm [xb, xc])
    (lp : ∀ x : Nat, LineParams cmp sizes domain answer x)
    (h_unsettled : ∀ x : Nat, (lp x).unsettled = [(a, b)])
    (sgb : ∀ x : Nat, SquareGridBounds cmp sizes domain answer xa xb xc base x)
    (h_assume : ObeysAssumption oracle cmp sizes domain)
    (h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → oracle ρ1 = oracle ρ2)
    (h_dom_lt : ∀ f ∈ domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms answer, varsLtForm base f)
    (h_main_grid : ∀ ρ : Env,
      (∀ x ∈ vars, ρ x < (lp x).T + (lp x).M * ((lp x).d + 1 + (lp x).E)) →
      agrees oracle domain answer ρ)
    (h_square_grid : ∀ τ : Env,
      (∀ x ∈ squareVars, τ x < (sgb x).T + (sgb x).M * ((sgb x).d + 1 + 0)) →
      agrees (pullOracle (squareSubst xa xb xc base) oracle)
        (domain.map (substMonoForm (squareSubst xa xb xc base)))
        (substAnswer (squareSubst xa xb xc base) answer) τ) :
    ∀ ρ : Env, agrees oracle domain answer ρ := by
  let σ := squareSubst xa xb xc base
  have hσ := squareSubst_validMono xa xb xc base
  have hσ_wf : ∀ z, wfMono (σ z) := fun z => wfMono_of_validMono (hσ z)
  have h_assume_s := obeysAssumption_substMono σ hσ oracle cmp sizes domain h_assume
  have h_wf_out_s : ∀ i : Nat, i ≥ (sizes.map (substMonoForm σ)).length →
      (sizes.map (substMonoForm σ)).getD i .zero = .zero := by
    intro i hi
    rw [List.length_map] at hi
    rw [getD_map_substMonoForm, h_wf_out i hi]
    rfl
  let lp_sq : ∀ x : Nat,
      LineParams cmp (sizes.map (substMonoForm σ)) (domain.map (substMonoForm σ))
        (substAnswer σ answer) x := fun x =>
    { T := (sgb x).T
      M := (sgb x).M
      d := (sgb x).d
      E := 0
      hM_pos := (sgb x).hM_pos
      h_domain_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((lp 0).h_domain_inc f hf)
      h_sizes_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((lp 0).h_sizes_inc f hf)
      h_claim_wf := claimForms_substAnswer_wf σ hσ_wf answer (lp 0).h_claim_wf
      h_T_below := (sgb x).h_T_below
      h_T_domain := (sgb x).h_T_domain
      h_M_sizes := fun i hi => (sgb x).h_M_sizes i (by simpa using hi)
      h_M_claim := (sgb x).h_M_claim
      h_d_sizes := fun hk i hi =>
        (sgb x).h_d_sizes (isKnown_substAnswer σ answer ▸ hk) i (by simpa using hi)
      h_d_claim := (sgb x).h_d_claim
      unsettled := []
      h_settled := fun ab hab' _ => by
        by_cases h_ab : ab = (a, b)
        · subst h_ab
          left
          intro τ
          rw [getD_map_substMonoForm, getD_map_substMonoForm, h_size_a, h_size_b]
          exact squareSubst_settles xa xb xc base hab hac hbc τ
        · have hnot : ab ∉ (lp 0).unsettled := by
            rw [h_unsettled 0]
            exact fun hmem => h_ab (List.mem_singleton.mp hmem)
          cases (lp 0).h_settled ab hab' hnot with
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
  have h_sq_all : ∀ τ : Env,
      agrees (pullOracle σ oracle) (domain.map (substMonoForm σ)) (substAnswer σ answer) τ :=
    deciding_set_sound (pullOracle σ oracle) cmp
      (sizes.map (substMonoForm σ)) (domain.map (substMonoForm σ)) (substAnswer σ answer)
      squareVars lp_sq h_assume_s h_wf_out_s
      (fun _ _ _ hZ => by obtain ⟨_, hab', _⟩ := hZ; cases hab')
      h_square_grid
  have h_on_Z : ∀ x ∈ vars, ∀ ρ : Env,
      inZeroSet sizes (lp x).unsettled ρ → agrees oracle domain answer ρ := by
    intro x _ ρ hZ
    obtain ⟨ab, hab', heq⟩ := hZ
    rw [h_unsettled x] at hab'
    have hab_eq : ab = (a, b) := List.mem_singleton.mp hab'
    subst hab_eq
    rw [h_size_a, h_size_b] at heq
    exact square_zero_set_sound oracle domain answer xa xb xc base hab hac hbc
      h_oracle_ext h_dom_lt h_claim_lt h_sq_all ρ heq
  exact deciding_set_sound oracle cmp sizes domain answer vars lp h_assume h_wf_out h_on_Z h_main_grid

/-! ## Part 3: Polynomial Substitution (`solve` Bridge) and Multi-Equality Elimination -/

/-! ### Polynomial Substitution `y ↦ h` on `PolyForm` -/

/-- Add two `PolyForm`s by concatenating term lists. -/
def addForm : PolyForm → PolyForm → PolyForm
  | .zero, q => q
  | .term m c rest, q => .term m c (addForm rest q)

/-- Scale a `PolyForm` by `k : Int`, dropping zeroed terms. -/
def scaleForm (k : Int) : PolyForm → PolyForm
  | .zero => .zero
  | .term m c rest =>
    if k * c = 0 then scaleForm k rest
    else .term m (k * c) (scaleForm k rest)

/-- Multiply a `PolyForm` by a monomial `m`, dropping zero-coefficient terms. -/
def mulMonoForm (m : Mono) : PolyForm → PolyForm
  | .zero => .zero
  | .term m' c rest =>
    if c = 0 then mulMonoForm m rest
    else .term (appendMono m m') c (mulMonoForm m rest)

/-- Multiply two `PolyForm`s. -/
def mulForm : PolyForm → PolyForm → PolyForm
  | .zero, _ => .zero
  | .term m c rest, q => addForm (scaleForm c (mulMonoForm m q)) (mulForm rest q)

theorem evalForm_addForm (ρ : Env) : ∀ (p q : PolyForm),
    evalForm ρ (addForm p q) = evalForm ρ p + evalForm ρ q
  | .zero, _ => by simp [addForm, evalForm]
  | .term m c rest, q => by
    simp only [addForm, evalForm, evalForm_addForm ρ rest q]
    omega

theorem evalForm_scaleForm (ρ : Env) (k : Int) : ∀ (f : PolyForm),
    evalForm ρ (scaleForm k f) = k * evalForm ρ f
  | .zero => by simp [scaleForm, evalForm]
  | .term m c rest => by
    simp only [scaleForm, evalForm]
    by_cases hkc : k * c = 0
    · simp only [hkc, if_true, evalForm_scaleForm ρ k rest]
      rw [Int.mul_add, ← Int.mul_assoc, hkc, Int.zero_mul, Int.zero_add]
    · simp only [hkc, if_false, evalForm, evalForm_scaleForm ρ k rest]
      rw [Int.mul_add, Int.mul_assoc]

theorem evalForm_mulMonoForm (ρ : Env) (m : Mono) : ∀ (f : PolyForm),
    evalForm ρ (mulMonoForm m f) = evalMono ρ m * evalForm ρ f
  | .zero => by simp [mulMonoForm, evalForm]
  | .term m' c rest => by
    simp only [mulMonoForm, evalForm]
    by_cases hc : c = 0
    · subst hc
      simp [evalForm_mulMonoForm ρ m rest]
    · simp only [hc, if_false, evalForm, evalMono_appendMono, evalForm_mulMonoForm ρ m rest]
      rw [Int.mul_add]
      have h1 : c * (evalMono ρ m * evalMono ρ m') = evalMono ρ m * (c * evalMono ρ m') := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      rw [h1]

theorem evalForm_mulForm (ρ : Env) : ∀ (p q : PolyForm),
    evalForm ρ (mulForm p q) = evalForm ρ p * evalForm ρ q
  | .zero, _ => by simp [mulForm, evalForm]
  | .term m c rest, q => by
    simp only [mulForm, evalForm, evalForm_addForm, evalForm_scaleForm, evalForm_mulMonoForm,
      evalForm_mulForm ρ rest q]
    rw [Int.add_mul, Int.mul_assoc]

theorem allNonnegForm_addForm : ∀ {p q : PolyForm},
    allNonnegForm p → allNonnegForm q → allNonnegForm (addForm p q)
  | .zero, _, _, hq => hq
  | .term .one _ _, _, ⟨hc, hp⟩, hq => ⟨hc, allNonnegForm_addForm hp hq⟩
  | .term (.cons _ _) _ _, _, ⟨hc, ha, hr, hp⟩, hq => ⟨hc, ha, hr, allNonnegForm_addForm hp hq⟩

theorem increasing_addForm : ∀ (p q : PolyForm),
    increasing p → increasing q → increasing (addForm p q)
  | .zero, _, _, hq => hq
  | .term .one _ rest, q, hp, hq => increasing_addForm rest q hp hq
  | .term (.cons _ _) _ rest, q, ⟨hc, ha, hr, hp⟩, hq =>
    ⟨hc, ha, hr, increasing_addForm rest q hp hq⟩

theorem wfForm_addForm : ∀ {p q : PolyForm}, wfForm p → wfForm q → wfForm (addForm p q)
  | .zero, _, _, hq => hq
  | .term _ _ _, _, ⟨hm, hp⟩, hq => ⟨hm, wfForm_addForm hp hq⟩

theorem allNonnegForm_scaleForm {k : Int} (hk : 0 ≤ k) : ∀ {f : PolyForm},
    allNonnegForm f → allNonnegForm (scaleForm k f)
  | .zero, _ => trivial
  | .term .one c rest, ⟨hc, hr⟩ => by
    simp only [scaleForm]
    by_cases hkc : k * c = 0
    · simp only [hkc, if_true]; exact allNonnegForm_scaleForm hk hr
    · simp only [hkc, if_false]
      exact ⟨Int.mul_nonneg hk hc, allNonnegForm_scaleForm hk hr⟩
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
    simp only [scaleForm]
    by_cases hkc : k * c = 0
    · simp only [hkc, if_true]; exact allNonnegForm_scaleForm hk hr
    · simp only [hkc, if_false]
      have hkpos : 0 < k := by
        by_cases hk0 : k = 0
        · subst hk0; simp at hkc
        · omega
      exact ⟨Int.mul_pos hkpos hc, ha, hmr, allNonnegForm_scaleForm hk hr⟩

theorem wfForm_scaleForm (k : Int) : ∀ {f : PolyForm}, wfForm f → wfForm (scaleForm k f)
  | .zero, _ => trivial
  | .term _ c rest, ⟨hm, hr⟩ => by
    simp only [scaleForm]
    by_cases hkc : k * c = 0
    · simp only [hkc, if_true]; exact wfForm_scaleForm k hr
    · simp only [hkc, if_false]; exact ⟨hm, wfForm_scaleForm k hr⟩

theorem allNonnegForm_mulMonoForm {m : Mono} (hm : validMono m) : ∀ {f : PolyForm},
    allNonnegForm f → allNonnegForm (mulMonoForm m f)
  | .zero, _ => trivial
  | .term .one c rest, ⟨hc, hr⟩ => by
    simp only [mulMonoForm]
    by_cases hc0 : c = 0
    · simp only [hc0, if_true]; exact allNonnegForm_mulMonoForm hm hr
    · simp only [hc0, if_false]
      cases m with
      | one => exact ⟨hc, allNonnegForm_mulMonoForm hm hr⟩
      | cons a r =>
        have hvm := validMono_appendMono hm (m2 := .one) trivial
        exact ⟨by omega, hvm.1, hvm.2, allNonnegForm_mulMonoForm hm hr⟩
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ => by
    simp only [mulMonoForm]
    have hc0 : c ≠ 0 := by omega
    simp only [hc0, if_false]
    cases m with
    | one => exact ⟨hc, ha, hmr, allNonnegForm_mulMonoForm hm hr⟩
    | cons a' r' =>
      have hvm := validMono_appendMono hm (m2 := .cons a r) ⟨ha, hmr⟩
      exact ⟨hc, hvm.1, hvm.2, allNonnegForm_mulMonoForm hm hr⟩

theorem wfForm_mulMonoForm {m : Mono} (hm : wfMono m) : ∀ {f : PolyForm},
    wfForm f → wfForm (mulMonoForm m f)
  | .zero, _ => trivial
  | .term m' c rest, ⟨hm', hr⟩ => by
    simp only [mulMonoForm]
    by_cases hc0 : c = 0
    · simp only [hc0, if_true]; exact wfForm_mulMonoForm hm hr
    · simp only [hc0, if_false]
      exact ⟨wfMono_appendMono hm hm', wfForm_mulMonoForm hm hr⟩

theorem allNonnegForm_mulForm : ∀ {p q : PolyForm},
    allNonnegForm p → allNonnegForm q → allNonnegForm (mulForm p q)
  | .zero, _, _, _ => trivial
  | .term .one c _, _, ⟨hc, hp⟩, hq =>
    allNonnegForm_addForm
      (allNonnegForm_scaleForm hc (allNonnegForm_mulMonoForm (m := .one) trivial hq))
      (allNonnegForm_mulForm hp hq)
  | .term (.cons a r) c _, _, ⟨hc, ha, hmr, hp⟩, hq =>
    allNonnegForm_addForm
      (allNonnegForm_scaleForm (by omega) (allNonnegForm_mulMonoForm (m := .cons a r) ⟨ha, hmr⟩ hq))
      (allNonnegForm_mulForm hp hq)

theorem wfForm_mulForm : ∀ {p q : PolyForm}, wfForm p → wfForm q → wfForm (mulForm p q)
  | .zero, _, _, _ => trivial
  | .term _ c _, _, ⟨hm, hp⟩, hq =>
    wfForm_addForm
      (wfForm_scaleForm c (wfForm_mulMonoForm hm hq))
      (wfForm_mulForm hp hq)

/-! Simultaneous single-variable polynomial substitution `y ↦ h` on `Atom`, `Mono`, and `PolyForm`. -/
mutual
  def substPolyAtom (y : Nat) (h : PolyForm) : Atom → PolyForm
    | .var z => if z = y then h else .term (.cons (.var z) .one) 1 .zero
    | .floor inner d => .term (.cons (.floor (substPolyForm y h inner) d) .one) 1 .zero

  def substPolyMono (y : Nat) (h : PolyForm) : Mono → PolyForm
    | .one => .term .one 1 .zero
    | .cons a rest => mulForm (substPolyAtom y h a) (substPolyMono y h rest)

  def substPolyForm (y : Nat) (h : PolyForm) : PolyForm → PolyForm
    | .zero => .zero
    | .term m c rest =>
      match m with
      | .one => .term .one c (substPolyForm y h rest)
      | .cons a r =>
        addForm (scaleForm c (mulForm (substPolyAtom y h a) (substPolyMono y h r)))
          (substPolyForm y h rest)
end

/-- Environment induced by evaluating a non-negative polynomial substitution `y ↦ h` at `ρ`. -/
def pullPolyEnv (y : Nat) (h : PolyForm) (ρ : Env) : Env :=
  update ρ y (evalForm ρ h).toNat

/-- Pull an oracle back along `y ↦ h`. -/
def pullPolyOracle (y : Nat) (h : PolyForm) (oracle : Env → Outcome) : Env → Outcome :=
  fun ρ => oracle (pullPolyEnv y h ρ)

/-- Apply polynomial substitution `y ↦ h` to every `PolyForm` inside a rule's `Answer`. -/
def substPolyAnswer (y : Nat) (h : PolyForm) : Answer → Answer
  | .refused exc => .refused exc
  | .known claim => .known (claim.map (Option.map (substPolyForm y h)))

mutual
  theorem evalForm_substPolyAtom (y : Nat) (h : PolyForm) (hh : allNonnegForm h) (ρ : Env) :
      ∀ (a : Atom), evalForm ρ (substPolyAtom y h a) = evalAtom (pullPolyEnv y h ρ) a
    | .var z => by
      by_cases hz : z = y
      · subst hz
        simp only [substPolyAtom, if_true, evalAtom, pullPolyEnv, update_self]
        exact (Int.toNat_of_nonneg (evalForm_nonneg ρ hh)).symm
      · simp [substPolyAtom, hz, evalForm, evalMono, evalAtom, pullPolyEnv]
    | .floor inner d => by
      simp only [substPolyAtom, evalForm, evalMono, evalAtom, Int.one_mul, Int.mul_one, Int.add_zero]
      rw [evalForm_substPolyForm y h hh ρ inner]

  theorem evalForm_substPolyMono (y : Nat) (h : PolyForm) (hh : allNonnegForm h) (ρ : Env) :
      ∀ (m : Mono), evalForm ρ (substPolyMono y h m) = evalMono (pullPolyEnv y h ρ) m
    | .one => by simp [substPolyMono, evalForm, evalMono]
    | .cons a rest => by
      simp only [substPolyMono, evalForm_mulForm, evalMono]
      rw [evalForm_substPolyAtom y h hh ρ a, evalForm_substPolyMono y h hh ρ rest]

  theorem evalForm_substPolyForm (y : Nat) (h : PolyForm) (hh : allNonnegForm h) (ρ : Env) :
      ∀ (f : PolyForm), evalForm ρ (substPolyForm y h f) = evalForm (pullPolyEnv y h ρ) f
    | .zero => rfl
    | .term .one c rest => by
      simp only [substPolyForm, evalForm, evalMono, Int.mul_one]
      rw [evalForm_substPolyForm y h hh ρ rest]
    | .term (.cons a r) c rest => by
      simp only [substPolyForm, evalForm_addForm, evalForm_scaleForm, evalForm_mulForm, evalForm, evalMono]
      rw [evalForm_substPolyAtom y h hh ρ a, evalForm_substPolyMono y h hh ρ r,
        evalForm_substPolyForm y h hh ρ rest]
end

mutual
  theorem allNonnegForm_substPolyAtom (y : Nat) (h : PolyForm) (hh : allNonnegForm h) :
      ∀ {a : Atom}, validAtom a → allNonnegForm (substPolyAtom y h a)
    | .var z, _ => by
      by_cases hz : z = y
      · simp [substPolyAtom, hz, hh]
      · simp only [substPolyAtom, hz, if_false]
        exact ⟨by omega, trivial, trivial, trivial⟩
    | .floor inner d, ⟨hd, hi⟩ => by
      simp only [substPolyAtom]
      exact ⟨by omega, ⟨hd, allNonnegForm_substPolyForm y h hh hi⟩, trivial, trivial⟩

  theorem allNonnegForm_substPolyMono (y : Nat) (h : PolyForm) (hh : allNonnegForm h) :
      ∀ {m : Mono}, validMono m → allNonnegForm (substPolyMono y h m)
    | .one, _ => ⟨by omega, trivial⟩
    | .cons a rest, ⟨ha, hr⟩ =>
      allNonnegForm_mulForm (allNonnegForm_substPolyAtom y h hh ha)
        (allNonnegForm_substPolyMono y h hh hr)

  theorem allNonnegForm_substPolyForm (y : Nat) (h : PolyForm) (hh : allNonnegForm h) :
      ∀ {f : PolyForm}, allNonnegForm f → allNonnegForm (substPolyForm y h f)
    | .zero, _ => trivial
    | .term .one c rest, ⟨hc, hr⟩ => ⟨hc, allNonnegForm_substPolyForm y h hh hr⟩
    | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ =>
      allNonnegForm_addForm
        (allNonnegForm_scaleForm (by omega)
          (allNonnegForm_mulForm (allNonnegForm_substPolyAtom y h hh ha)
            (allNonnegForm_substPolyMono y h hh hmr)))
        (allNonnegForm_substPolyForm y h hh hr)
end

/-- Non-negative polynomial substitution `y ↦ h` preserves `increasing` on every `PolyForm`. -/
theorem increasing_substPolyForm (y : Nat) (h : PolyForm) (hh : allNonnegForm h) :
    ∀ (f : PolyForm), increasing f → increasing (substPolyForm y h f)
  | .zero, _ => trivial
  | .term .one _ rest, hr => increasing_substPolyForm y h hh rest hr
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩ =>
    increasing_addForm _ _
      (increasing_of_allNonneg _
        (allNonnegForm_scaleForm (by omega)
          (allNonnegForm_mulForm (allNonnegForm_substPolyAtom y h hh ha)
            (allNonnegForm_substPolyMono y h hh hmr))))
      (increasing_substPolyForm y h hh rest hr)

mutual
  theorem wfForm_substPolyAtom (y : Nat) (h : PolyForm) (hh : wfForm h) :
      ∀ {a : Atom}, wfAtom a → wfForm (substPolyAtom y h a)
    | .var z, _ => by
      by_cases hz : z = y
      · simp [substPolyAtom, hz, hh]
      · simp only [substPolyAtom, hz, if_false]; exact ⟨⟨trivial, trivial⟩, trivial⟩
    | .floor inner d, ⟨hd, hw⟩ => by
      simp only [substPolyAtom]
      exact ⟨⟨⟨hd, wfForm_substPolyForm y h hh hw⟩, trivial⟩, trivial⟩

  theorem wfForm_substPolyMono (y : Nat) (h : PolyForm) (hh : wfForm h) :
      ∀ {m : Mono}, wfMono m → wfForm (substPolyMono y h m)
    | .one, _ => ⟨trivial, trivial⟩
    | .cons _ _, ⟨ha, hr⟩ =>
      wfForm_mulForm (wfForm_substPolyAtom y h hh ha) (wfForm_substPolyMono y h hh hr)

  theorem wfForm_substPolyForm (y : Nat) (h : PolyForm) (hh : wfForm h) :
      ∀ {f : PolyForm}, wfForm f → wfForm (substPolyForm y h f)
    | .zero, _ => trivial
    | .term .one _ _, ⟨_, hr⟩ => ⟨trivial, wfForm_substPolyForm y h hh hr⟩
    | .term (.cons _ _) c _, ⟨⟨ha, hmr⟩, hr⟩ =>
      wfForm_addForm
        (wfForm_scaleForm c
          (wfForm_mulForm (wfForm_substPolyAtom y h hh ha) (wfForm_substPolyMono y h hh hmr)))
        (wfForm_substPolyForm y h hh hr)
end

theorem claimForms_substPolyAnswer_wf (y : Nat) (h : PolyForm) (hh : wfForm h)
    (answer : Answer) (hwf : ∀ f ∈ claimForms answer, wfForm f) :
    ∀ f ∈ claimForms (substPolyAnswer y h answer), wfForm f := by
  cases answer with
  | refused _ =>
    intro f hf; cases hf
  | known claim =>
    intro f hf
    unfold substPolyAnswer claimForms at hf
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
      exact wfForm_substPolyForm y h hh (hwf g hg)

theorem getD_map_substPolyForm (y : Nat) (h : PolyForm) (sizes : List PolyForm) (i : Nat) :
    (sizes.map (substPolyForm y h)).getD i .zero = substPolyForm y h (sizes.getD i .zero) := by
  induction sizes generalizing i with
  | nil => simp [List.getD, substPolyForm]
  | cons s ss ih =>
    cases i with
    | zero => simp [List.getD]
    | succ k => simpa [List.getD] using ih k

theorem isValid_substPoly (y : Nat) (h : PolyForm) (hh : allNonnegForm h)
    (domain : List PolyForm) (ρ : Env) :
    isValid (domain.map (substPolyForm y h)) ρ ↔ isValid domain (pullPolyEnv y h ρ) := by
  constructor
  · intro hv f hf
    have hf' := hv (substPolyForm y h f) (List.mem_map.mpr ⟨f, hf, rfl⟩)
    rwa [evalForm_substPolyForm y h hh ρ f] at hf'
  · intro hv g hg
    obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
    rw [evalForm_substPolyForm y h hh ρ f]
    exact hv f hf

theorem samePiece_substPoly (y : Nat) (h : PolyForm) (hh : allNonnegForm h)
    (cmp : Compares) (sizes : List PolyForm) (ρ1 ρ2 : Env) :
    samePiece cmp (sizes.map (substPolyForm y h)) ρ1 ρ2 ↔
      samePiece cmp sizes (pullPolyEnv y h ρ1) (pullPolyEnv y h ρ2) := by
  simp only [samePiece, getD_map_substPolyForm, evalForm_substPolyForm y h hh]

/-- Non-negative polynomial substitution `y ↦ h` preserves `ObeysAssumption`. -/
theorem obeysAssumption_substPolyForm (y : Nat) (h : PolyForm) (hh : allNonnegForm h)
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm)
    (h_assume : ObeysAssumption oracle cmp sizes domain) :
    ObeysAssumption (pullPolyOracle y h oracle) cmp
      (sizes.map (substPolyForm y h)) (domain.map (substPolyForm y h)) := by
  intro ρ0
  cases h_assume (pullPolyEnv y h ρ0) with
  | inl hraised =>
    obtain ⟨exc, hexc⟩ := hraised
    left
    refine ⟨exc, fun ρ hsp hv => ?_⟩
    exact hexc (pullPolyEnv y h ρ) ((samePiece_substPoly y h hh cmp sizes ρ0 ρ).mp hsp)
      ((isValid_substPoly y h hh domain ρ).mp hv)
  | inr hshaped =>
    obtain ⟨fs, hbounds, hfs⟩ := hshaped
    right
    refine ⟨fs, ?_, ?_⟩
    · intro af haf i hi
      rw [List.length_map]
      exact hbounds af haf i hi
    · intro ρ hsp hv
      have horig := hfs (pullPolyEnv y h ρ) ((samePiece_substPoly y h hh cmp sizes ρ0 ρ).mp hsp)
        ((isValid_substPoly y h hh domain ρ).mp hv)
      have hmap : fs.map (evalAxisFormula cmp (sizes.map (substPolyForm y h)) ρ) =
          fs.map (evalAxisFormula cmp sizes (pullPolyEnv y h ρ)) := by
        apply List.map_congr_left
        intro af _
        unfold evalAxisFormula
        cases af.src with
        | none => rfl
        | some i =>
          simp only [getD_map_substPolyForm, evalForm_substPolyForm y h hh]
      simpa [pullPolyOracle, hmap] using horig

theorem agrees_substPolyForm (y : Nat) (h : PolyForm) (hh : allNonnegForm h)
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer) (ρ : Env) :
    agrees (pullPolyOracle y h oracle) (domain.map (substPolyForm y h))
      (substPolyAnswer y h answer) ρ ↔
      agrees oracle domain answer (pullPolyEnv y h ρ) := by
  unfold agrees
  rw [isValid_substPoly y h hh domain ρ]
  cases answer with
  | refused exc =>
    simp [substPolyAnswer, pullPolyOracle]
  | known claim =>
    simp only [substPolyAnswer, pullPolyOracle]
    constructor
    · intro h' hv
      obtain ⟨dims, hsh, hlen, hmatch⟩ := h' hv
      refine ⟨dims, hsh, by simpa using hlen, ?_⟩
      intro k hk
      have hk' : k < (claim.map (Option.map (substPolyForm y h))).length := by simpa using hk
      have hm := hmatch k hk'
      simp only [List.getElem_map] at hm
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        simpa [Option.map, evalForm_substPolyForm y h hh ρ f] using hm
    · intro h' hv
      obtain ⟨dims, hsh, hlen, hmatch⟩ := h' hv
      refine ⟨dims, hsh, by simpa using hlen, ?_⟩
      intro k hk'
      have hk : k < claim.length := by simpa using hk'
      have hm := hmatch k hk
      simp only [List.getElem_map]
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        simpa [Option.map, evalForm_substPolyForm y h hh ρ f] using hm

/--
Linear `solve` settling theorem (bridging `Deciding.solve_sound` to `substPolyForm`):
if `subForm s1 s2 = c * var(y) + rest` with `c = ±1`, `y ∉ rest`, and `h := if c = 1 then negForm rest else rest`
satisfies `allNonnegForm h`, then `substPolyForm y h` settles `s1 = s2` everywhere!
-/
theorem linearSolve_settles_pair (s1 s2 rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval : ∀ ρ : Env, evalForm ρ (subForm s1 s2) = c * (ρ y : Int) + evalForm ρ rest)
    (h_unit : c = 1 ∨ c = -1)
    (hh : allNonnegForm (if c = 1 then negForm rest else rest)) (τ : Env) :
    let h := if c = 1 then negForm rest else rest
    evalForm τ (substPolyForm y h s1) = evalForm τ (substPolyForm y h s2) := by
  intro h
  have hh' : allNonnegForm h := hh
  have hment_h : mentionsForm y h = false := by
    dsimp only [h]
    split
    · rw [mentionsForm_negForm]; exact h_no_mention
    · exact h_no_mention
  rw [evalForm_substPolyForm y h hh' τ s1, evalForm_substPolyForm y h hh' τ s2]
  let ρ := pullPolyEnv y h τ
  have hρy : (ρ y : Int) = evalForm (update ρ y 0) h := by
    have h1 : (ρ y : Int) = evalForm τ h := by
      simp only [ρ, pullPolyEnv, update_self]
      exact Int.toNat_of_nonneg (evalForm_nonneg τ hh')
    have h2 : evalForm (update ρ y 0) h = evalForm τ h := by
      have heq_upd : update ρ y 0 = update τ y 0 := by
        simp only [ρ, pullPolyEnv, update_update_self]
      rw [heq_upd]
      exact evalForm_update_not_mentions τ y 0 h hment_h
    rw [h1, h2]
  have hdiff0 : evalForm ρ (subForm s1 s2) = 0 :=
    (solve_sound (subForm s1 s2) rest y c ρ h_no_mention (h_eval ρ) h_unit).mpr hρy
  rw [evalForm_subForm] at hdiff0
  exact Int.eq_of_sub_eq_zero hdiff0

/-- Linear `solve` zero-set pullback theorem: every `ρ` with `s1 = s2` fixes `pullPolyEnv y h ρ = ρ`. -/
theorem linearSolve_zero_set_sound
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer)
    (s1 s2 rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval : ∀ ρ : Env, evalForm ρ (subForm s1 s2) = c * (ρ y : Int) + evalForm ρ rest)
    (h_unit : c = 1 ∨ c = -1)
    (hh : allNonnegForm (if c = 1 then negForm rest else rest))
    (h_param : ∀ τ : Env,
      let h := if c = 1 then negForm rest else rest
      agrees (pullPolyOracle y h oracle) (domain.map (substPolyForm y h))
        (substPolyAnswer y h answer) τ) :
    ∀ ρ : Env, evalForm ρ s1 = evalForm ρ s2 → agrees oracle domain answer ρ := by
  let h := if c = 1 then negForm rest else rest
  have hh' : allNonnegForm h := hh
  have hment_h : mentionsForm y h = false := by
    dsimp only [h]
    split
    · rw [mentionsForm_negForm]; exact h_no_mention
    · exact h_no_mention
  intro ρ heq
  have hdiff0 : evalForm ρ (subForm s1 s2) = 0 := by rw [evalForm_subForm]; omega
  have hρy : (ρ y : Int) = evalForm (update ρ y 0) h :=
    (solve_sound (subForm s1 s2) rest y c ρ h_no_mention (h_eval ρ) h_unit).mp hdiff0
  rw [evalForm_update_not_mentions ρ y 0 h hment_h] at hρy
  have hpull : pullPolyEnv y h ρ = ρ := by
    unfold pullPolyEnv
    rw [← hρy, Int.toNat_ofNat]
    exact update_eq_self_of_eq ρ rfl
  have hag := (agrees_substPolyForm y h hh' oracle domain answer ρ).mp (h_param ρ)
  rwa [hpull] at hag

/-! ### Generalization to Arbitrary `increasing h` (Negative Constants + `h ≥ 0` in Domain) -/

/-- Integer-valued variable assignment (matching algebraic evaluation before domain restriction). -/
abbrev EnvInt := Nat → Int

/-- Embed a `Nat` environment into `EnvInt`. -/
def ofEnv (ρ : Env) : EnvInt := fun z => (ρ z : Int)

/-- Update variable `x` to integer value `v` in `ρ : EnvInt`. -/
def updateInt (ρ : EnvInt) (x : Nat) (v : Int) : EnvInt :=
  fun y => if y = x then v else ρ y

mutual
  def evalAtomInt (ρ : EnvInt) : Atom → Int
    | .var x => ρ x
    | .floor inner d => (evalFormInt ρ inner).ediv (d : Int)

  def evalMonoInt (ρ : EnvInt) : Mono → Int
    | .one => 1
    | .cons a rest => evalAtomInt ρ a * evalMonoInt ρ rest

  def evalFormInt (ρ : EnvInt) : PolyForm → Int
    | .zero => 0
    | .term m c rest => c * evalMonoInt ρ m + evalFormInt ρ rest
end

mutual
  theorem evalAtomInt_ofEnv (ρ : Env) : ∀ (a : Atom), evalAtomInt (ofEnv ρ) a = evalAtom ρ a
    | .var _ => rfl
    | .floor inner _ => by simp [evalAtomInt, evalAtom, evalFormInt_ofEnv ρ inner]

  theorem evalMonoInt_ofEnv (ρ : Env) : ∀ (m : Mono), evalMonoInt (ofEnv ρ) m = evalMono ρ m
    | .one => rfl
    | .cons a rest => by simp [evalMonoInt, evalMono, evalAtomInt_ofEnv ρ a, evalMonoInt_ofEnv ρ rest]

  theorem evalFormInt_ofEnv (ρ : Env) : ∀ (f : PolyForm), evalFormInt (ofEnv ρ) f = evalForm ρ f
    | .zero => rfl
    | .term m _ rest => by
      simp [evalFormInt, evalForm, evalMonoInt_ofEnv ρ m, evalFormInt_ofEnv ρ rest]
end

theorem evalFormInt_negForm (ρ : EnvInt) : ∀ (f : PolyForm),
    evalFormInt ρ (negForm f) = -evalFormInt ρ f
  | .zero => by simp [negForm, evalFormInt]
  | .term _ _ rest => by
    simp only [negForm, evalFormInt, evalFormInt_negForm ρ rest, Int.neg_mul]
    omega

theorem evalFormInt_append (ρ : EnvInt) : ∀ (p q : PolyForm),
    evalFormInt ρ (subForm.append p q) = evalFormInt ρ p + evalFormInt ρ q
  | .zero, _ => by simp [subForm.append, evalFormInt]
  | .term _ _ rest, q => by
    simp only [subForm.append, evalFormInt, evalFormInt_append ρ rest q]
    omega

theorem evalFormInt_subForm (ρ : EnvInt) (a b : PolyForm) :
    evalFormInt ρ (subForm a b) = evalFormInt ρ a - evalFormInt ρ b := by
  unfold subForm
  rw [evalFormInt_append, evalFormInt_negForm, Int.sub_eq_add_neg]

mutual
  theorem evalAtomInt_update_not_mentions (ρ : EnvInt) (x : Nat) (v : Int) :
      ∀ (a : Atom), mentionsAtom x a = false → evalAtomInt (updateInt ρ x v) a = evalAtomInt ρ a
    | .var y, h => by
      simp only [mentionsAtom, beq_eq_false_iff_ne] at h
      simp [evalAtomInt, updateInt, h]
    | .floor inner _, h => by
      simp only [mentionsAtom] at h
      simp [evalAtomInt, evalFormInt_update_not_mentions ρ x v inner h]

  theorem evalMonoInt_update_not_mentions (ρ : EnvInt) (x : Nat) (v : Int) :
      ∀ (m : Mono), mentionsMono x m = false → evalMonoInt (updateInt ρ x v) m = evalMonoInt ρ m
    | .one, _ => rfl
    | .cons a rest, h => by
      simp only [mentionsMono, Bool.or_eq_false_iff] at h
      simp [evalMonoInt, evalAtomInt_update_not_mentions ρ x v a h.1,
        evalMonoInt_update_not_mentions ρ x v rest h.2]

  theorem evalFormInt_update_not_mentions (ρ : EnvInt) (x : Nat) (v : Int) :
      ∀ (f : PolyForm), mentionsForm x f = false → evalFormInt (updateInt ρ x v) f = evalFormInt ρ f
    | .zero, _ => rfl
    | .term m _ rest, h => by
      simp only [mentionsForm, Bool.or_eq_false_iff] at h
      simp [evalFormInt, evalMonoInt_update_not_mentions ρ x v m h.1,
        evalFormInt_update_not_mentions ρ x v rest h.2]
end

mutual
  /-- Unconditional integer evaluation of `substPolyAtom` (allows negative-constant `h`). -/
  theorem evalForm_substPolyAtom_int (y : Nat) (h : PolyForm) (ρ : Env) :
      ∀ (a : Atom),
        evalForm ρ (substPolyAtom y h a) = evalAtomInt (updateInt (ofEnv ρ) y (evalForm ρ h)) a
    | .var z => by
      by_cases hz : z = y
      · subst hz; simp [substPolyAtom, evalAtomInt, updateInt]
      · simp [substPolyAtom, hz, evalForm, evalMono, evalAtom, evalAtomInt, updateInt, ofEnv]
    | .floor inner _ => by
      simp only [substPolyAtom, evalForm, evalMono, evalAtom, evalAtomInt,
        Int.one_mul, Int.mul_one, Int.add_zero]
      rw [evalForm_substPolyForm_int y h ρ inner]

  /-- Unconditional integer evaluation of `substPolyMono` (allows negative-constant `h`). -/
  theorem evalForm_substPolyMono_int (y : Nat) (h : PolyForm) (ρ : Env) :
      ∀ (m : Mono),
        evalForm ρ (substPolyMono y h m) = evalMonoInt (updateInt (ofEnv ρ) y (evalForm ρ h)) m
    | .one => by simp [substPolyMono, evalForm, evalMono, evalMonoInt]
    | .cons a rest => by
      simp only [substPolyMono, evalForm_mulForm, evalMonoInt]
      rw [evalForm_substPolyAtom_int y h ρ a, evalForm_substPolyMono_int y h ρ rest]

  /-- Unconditional integer evaluation of `substPolyForm` (allows negative-constant `h`). -/
  theorem evalForm_substPolyForm_int (y : Nat) (h : PolyForm) (ρ : Env) :
      ∀ (f : PolyForm),
        evalForm ρ (substPolyForm y h f) = evalFormInt (updateInt (ofEnv ρ) y (evalForm ρ h)) f
    | .zero => rfl
    | .term .one _ rest => by
      simp only [substPolyForm, evalForm, evalMono, evalFormInt, evalMonoInt, Int.mul_one]
      rw [evalForm_substPolyForm_int y h ρ rest]
    | .term (.cons a r) _ rest => by
      simp only [substPolyForm, evalForm_addForm, evalForm_scaleForm, evalForm_mulForm,
        evalFormInt, evalMonoInt]
      rw [evalForm_substPolyAtom_int y h ρ a, evalForm_substPolyMono_int y h ρ r,
        evalForm_substPolyForm_int y h ρ rest]
end

/--
Evaluation of `substPolyForm y h f` at any environment `ρ` where `0 ≤ evalForm ρ h`
(matching `tests/deciding.py` adding `h ≥ 0` to `domain`, with no `allNonnegForm h` requirement).
-/
theorem evalForm_substPolyForm_of_nonneg (y : Nat) (h : PolyForm) (ρ : Env)
    (hnn : 0 ≤ evalForm ρ h) (f : PolyForm) :
    evalForm ρ (substPolyForm y h f) = evalForm (pullPolyEnv y h ρ) f := by
  have henv : updateInt (ofEnv ρ) y (evalForm ρ h) = ofEnv (pullPolyEnv y h ρ) := by
    funext z
    by_cases hz : z = y
    · subst hz
      simp only [updateInt, if_true, ofEnv, pullPolyEnv, update_self]
      exact (Int.toNat_of_nonneg hnn).symm
    · simp [updateInt, hz, ofEnv, pullPolyEnv]
  rw [evalForm_substPolyForm_int y h ρ f, henv, evalFormInt_ofEnv]

/--
Unconditional settling theorem for linear `solve` (`y ↦ h`), allowing negative-constant `h`
(such as `n = k - 1` or `k = n + m - 1`): holds at EVERY `τ : Env`, even where `evalForm τ h < 0`.
-/
theorem linearSolve_settles_pair_int (s1 s2 rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval_int : ∀ ρ : EnvInt, evalFormInt ρ (subForm s1 s2) = c * ρ y + evalFormInt ρ rest)
    (h_unit : c = 1 ∨ c = -1) (τ : Env) :
    let h := if c = 1 then negForm rest else rest
    evalForm τ (substPolyForm y h s1) = evalForm τ (substPolyForm y h s2) := by
  intro h
  rw [evalForm_substPolyForm_int y h τ s1, evalForm_substPolyForm_int y h τ s2]
  let ρ := updateInt (ofEnv τ) y (evalForm τ h)
  have hsub := h_eval_int ρ
  rw [evalFormInt_subForm] at hsub
  have hrest : evalFormInt ρ rest = evalForm τ rest := by
    dsimp only [ρ]
    rw [evalFormInt_update_not_mentions (ofEnv τ) y (evalForm τ h) rest h_no_mention,
      evalFormInt_ofEnv]
  have hρy : ρ y = evalForm τ h := by simp [ρ, updateInt]
  rw [hρy, hrest] at hsub
  have hzero : c * evalForm τ h + evalForm τ rest = 0 := by
    cases h_unit with
    | inl hc1 =>
      subst hc1
      simp only [h, if_true, evalForm_negForm, Int.one_mul]
      omega
    | inr hcm1 =>
      subst hcm1
      simp only [h, if_neg (by decide : (-1 : Int) ≠ 1)]
      omega
  have hdiff : evalFormInt ρ s1 - evalFormInt ρ s2 = 0 := by rw [hsub, hzero]
  exact Int.eq_of_sub_eq_zero hdiff

theorem samePiece_symm {cmp : Compares} {sizes : List PolyForm} {ρ1 ρ2 : Env}
    (h : samePiece cmp sizes ρ1 ρ2) : samePiece cmp sizes ρ2 ρ1 :=
  ⟨fun bc hbc => (h.1 bc hbc).symm, fun ab hab => (h.2 ab hab).symm⟩

theorem samePiece_trans {cmp : Compares} {sizes : List PolyForm} {ρ1 ρ2 ρ3 : Env}
    (h12 : samePiece cmp sizes ρ1 ρ2) (h23 : samePiece cmp sizes ρ2 ρ3) :
    samePiece cmp sizes ρ1 ρ3 :=
  ⟨fun bc hbc => (h12.1 bc hbc).trans (h23.1 bc hbc),
   fun ab hab => (h12.2 ab hab).trans (h23.2 ab hab)⟩

theorem isValid_substPoly_dom (y : Nat) (h : PolyForm) (domain : List PolyForm) (ρ : Env) :
    isValid (h :: domain.map (substPolyForm y h)) ρ ↔
      0 ≤ evalForm ρ h ∧ isValid domain (pullPolyEnv y h ρ) := by
  constructor
  · intro hv
    have hnn : 0 ≤ evalForm ρ h := hv h (List.mem_cons_self _ _)
    refine ⟨hnn, fun f hf => ?_⟩
    have hf' := hv (substPolyForm y h f) (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨f, hf, rfl⟩))
    rwa [evalForm_substPolyForm_of_nonneg y h ρ hnn f] at hf'
  · rintro ⟨hnn, hv⟩ g hg
    cases List.mem_cons.mp hg with
    | inl hgh => subst hgh; exact hnn
    | inr hgm =>
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hgm
      rw [evalForm_substPolyForm_of_nonneg y h ρ hnn f]
      exact hv f hf

theorem samePiece_substPoly_of_nonneg (y : Nat) (h : PolyForm) (cmp : Compares)
    (sizes : List PolyForm) {ρ1 ρ2 : Env}
    (hnn1 : 0 ≤ evalForm ρ1 h) (hnn2 : 0 ≤ evalForm ρ2 h) :
    samePiece cmp (sizes.map (substPolyForm y h)) ρ1 ρ2 ↔
      samePiece cmp sizes (pullPolyEnv y h ρ1) (pullPolyEnv y h ρ2) := by
  simp only [samePiece, getD_map_substPolyForm,
    evalForm_substPolyForm_of_nonneg y h ρ1 hnn1,
    evalForm_substPolyForm_of_nonneg y h ρ2 hnn2]

/--
Domain-guarded polynomial substitution (`domain' = h :: domain.map (substPolyForm y h)`) preserves
`ObeysAssumption` for ANY `h : PolyForm` (including `increasing h` with negative constant, matching
`tests/deciding.py` adding `h ≥ 0` to `domain`).
-/
theorem obeysAssumption_substPolyForm_dom (y : Nat) (h : PolyForm)
    (oracle : Env → Outcome) (cmp : Compares) (sizes domain : List PolyForm)
    (h_assume : ObeysAssumption oracle cmp sizes domain) :
    ObeysAssumption (pullPolyOracle y h oracle) cmp
      (sizes.map (substPolyForm y h)) (h :: domain.map (substPolyForm y h)) := by
  intro ρ0
  by_cases hex : ∃ ρ1 : Env,
      samePiece cmp (sizes.map (substPolyForm y h)) ρ0 ρ1 ∧
      isValid (h :: domain.map (substPolyForm y h)) ρ1
  · obtain ⟨ρ1, hsp01, hv1⟩ := hex
    have hnn1 : 0 ≤ evalForm ρ1 h := (isValid_substPoly_dom y h domain ρ1).mp hv1 |>.1
    cases h_assume (pullPolyEnv y h ρ1) with
    | inl hraised =>
      obtain ⟨exc, hexc⟩ := hraised
      left
      refine ⟨exc, fun ρ hsp0ρ hvρ => ?_⟩
      have ⟨hnnρ, hvρ_orig⟩ := (isValid_substPoly_dom y h domain ρ).mp hvρ
      have hsp1ρ : samePiece cmp (sizes.map (substPolyForm y h)) ρ1 ρ :=
        samePiece_trans (samePiece_symm hsp01) hsp0ρ
      exact hexc (pullPolyEnv y h ρ)
        ((samePiece_substPoly_of_nonneg y h cmp sizes hnn1 hnnρ).mp hsp1ρ) hvρ_orig
    | inr hshaped =>
      obtain ⟨fs, hbounds, hfs⟩ := hshaped
      right
      refine ⟨fs, ?_, ?_⟩
      · intro af haf i hi
        rw [List.length_map]
        exact hbounds af haf i hi
      · intro ρ hsp0ρ hvρ
        have ⟨hnnρ, hvρ_orig⟩ := (isValid_substPoly_dom y h domain ρ).mp hvρ
        have hsp1ρ : samePiece cmp (sizes.map (substPolyForm y h)) ρ1 ρ :=
          samePiece_trans (samePiece_symm hsp01) hsp0ρ
        have horig := hfs (pullPolyEnv y h ρ)
          ((samePiece_substPoly_of_nonneg y h cmp sizes hnn1 hnnρ).mp hsp1ρ) hvρ_orig
        have hmap : fs.map (evalAxisFormula cmp (sizes.map (substPolyForm y h)) ρ) =
            fs.map (evalAxisFormula cmp sizes (pullPolyEnv y h ρ)) := by
          apply List.map_congr_left
          intro af _
          unfold evalAxisFormula
          cases af.src with
          | none => rfl
          | some i =>
            simp only [getD_map_substPolyForm, evalForm_substPolyForm_of_nonneg y h ρ hnnρ]
        simpa [pullPolyOracle, hmap] using horig
  · left
    exact ⟨0, fun ρ hsp hv => (hex ⟨ρ, hsp, hv⟩).elim⟩

/-- Agreement equivalence for domain-guarded `substPolyForm y h` at any `ρ` with `0 ≤ evalForm ρ h`. -/
theorem agrees_substPolyForm_dom (y : Nat) (h : PolyForm)
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer)
    (ρ : Env) (hnn : 0 ≤ evalForm ρ h) :
    agrees (pullPolyOracle y h oracle) (h :: domain.map (substPolyForm y h))
      (substPolyAnswer y h answer) ρ ↔
      agrees oracle domain answer (pullPolyEnv y h ρ) := by
  unfold agrees
  rw [isValid_substPoly_dom y h domain ρ]
  cases answer with
  | refused exc =>
    simp [substPolyAnswer, pullPolyOracle, hnn]
  | known claim =>
    simp only [substPolyAnswer, pullPolyOracle]
    constructor
    · intro h' hv
      obtain ⟨dims, hsh, hlen, hmatch⟩ := h' ⟨hnn, hv⟩
      refine ⟨dims, hsh, by simpa using hlen, ?_⟩
      intro k hk
      have hk' : k < (claim.map (Option.map (substPolyForm y h))).length := by simpa using hk
      have hm := hmatch k hk'
      simp only [List.getElem_map] at hm
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        simpa [Option.map, evalForm_substPolyForm_of_nonneg y h ρ hnn f] using hm
    · intro h' hv
      obtain ⟨dims, hsh, hlen, hmatch⟩ := h' hv.2
      refine ⟨dims, hsh, by simpa using hlen, ?_⟩
      intro k hk'
      have hk : k < claim.length := by simpa using hk'
      have hm := hmatch k hk
      simp only [List.getElem_map]
      cases hck : claim[k] with
      | none => trivial
      | some f =>
        rw [hck] at hm
        simpa [Option.map, evalForm_substPolyForm_of_nonneg y h ρ hnn f] using hm

/--
Generalized linear `solve` zero-set pullback theorem matching `tests/deciding.py:solve`:
works for ANY `h` (including `increasing h` with negative constant, e.g. `n = k - 1` or
`k = n + m - 1`) with `h ≥ 0` added to the child question's `domain`.
-/
theorem linearSolve_zero_set_sound_inc
    (oracle : Env → Outcome) (domain : List PolyForm) (answer : Answer)
    (s1 s2 rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval : ∀ ρ : Env, evalForm ρ (subForm s1 s2) = c * (ρ y : Int) + evalForm ρ rest)
    (h_unit : c = 1 ∨ c = -1)
    (h_param : ∀ τ : Env,
      let h := if c = 1 then negForm rest else rest
      agrees (pullPolyOracle y h oracle) (h :: domain.map (substPolyForm y h))
        (substPolyAnswer y h answer) τ) :
    ∀ ρ : Env, evalForm ρ s1 = evalForm ρ s2 → agrees oracle domain answer ρ := by
  let h := if c = 1 then negForm rest else rest
  have hment_h : mentionsForm y h = false := by
    dsimp only [h]
    split
    · rw [mentionsForm_negForm]; exact h_no_mention
    · exact h_no_mention
  intro ρ heq
  have hdiff0 : evalForm ρ (subForm s1 s2) = 0 := by rw [evalForm_subForm]; omega
  have hρy : (ρ y : Int) = evalForm (update ρ y 0) h :=
    (solve_sound (subForm s1 s2) rest y c ρ h_no_mention (h_eval ρ) h_unit).mp hdiff0
  rw [evalForm_update_not_mentions ρ y 0 h hment_h] at hρy
  have hnn : 0 ≤ evalForm ρ h := by rw [← hρy]; exact Int.ofNat_zero_le (ρ y)
  have hpull : pullPolyEnv y h ρ = ρ := by
    unfold pullPolyEnv
    rw [← hρy, Int.toNat_ofNat]
    exact update_eq_self_of_eq ρ rfl
  have hag := (agrees_substPolyForm_dom y h oracle domain answer ρ hnn).mp (h_param ρ)
  rwa [hpull] at hag

/-! ### Preservation of `increasing` for Linear Occurrences under Arbitrary `increasing h` -/

theorem increasing_scaleForm_pos {k : Int} (hk : 0 < k) : ∀ (f : PolyForm),
    increasing f → increasing (scaleForm k f)
  | .zero, _ => trivial
  | .term .one c rest, hr => by
    simp only [scaleForm]
    by_cases hkc : k * c = 0
    · simp only [hkc, if_true]; exact increasing_scaleForm_pos hk rest hr
    · simp only [hkc, if_false]; exact increasing_scaleForm_pos hk rest hr
  | .term (.cons _ _) c rest, ⟨hc, ha, hmr, hr⟩ => by
    simp only [scaleForm]
    have hpos : 0 < k * c := Int.mul_pos hk hc
    have hne : k * c ≠ 0 := by omega
    simp only [hne, if_false]
    exact ⟨hpos, ha, hmr, increasing_scaleForm_pos hk rest hr⟩

theorem increasing_mulForm_one : ∀ (p : PolyForm),
    increasing p → increasing (mulForm p (.term .one 1 .zero))
  | .zero, _ => trivial
  | .term .one c rest, hp => by
    have h1 : increasing (scaleForm c (mulMonoForm .one (.term .one 1 .zero))) := by
      simp only [mulMonoForm, show (1 : Int) ≠ 0 by decide, if_false, appendMono, scaleForm, Int.mul_one]
      by_cases hc : c = 0 <;> simp [hc, increasing]
    exact increasing_addForm _ _ h1 (increasing_mulForm_one rest hp)
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hp⟩ => by
    have h1 : increasing (scaleForm c (mulMonoForm (.cons a r) (.term .one 1 .zero))) := by
      simp only [mulMonoForm, show (1 : Int) ≠ 0 by decide, if_false, appendMono, scaleForm]
      have hne : c * 1 ≠ 0 := by omega
      simp only [hne, if_false]
      have hvm := validMono_appendMono (m1 := .cons a r) (m2 := .one) ⟨ha, hmr⟩ trivial
      exact ⟨by omega, hvm.1, hvm.2, trivial⟩
    exact increasing_addForm _ _ h1 (increasing_mulForm_one rest hp)

mutual
  theorem allNonnegForm_substPolyAtom_not_mentions (y : Nat) (h : PolyForm) :
      ∀ {a : Atom}, mentionsAtom y a = false → validAtom a → allNonnegForm (substPolyAtom y h a)
    | .var z, hm, _ => by
      simp only [mentionsAtom, beq_eq_false_iff_ne] at hm
      simp only [substPolyAtom, hm, if_false]
      exact ⟨by omega, trivial, trivial, trivial⟩
    | .floor _ _, hm, ⟨hd, hi⟩ => by
      simp only [mentionsAtom] at hm
      simp only [substPolyAtom]
      exact ⟨by omega, ⟨hd, allNonnegForm_substPolyForm_not_mentions y h hm hi⟩, trivial, trivial⟩

  theorem allNonnegForm_substPolyMono_not_mentions (y : Nat) (h : PolyForm) :
      ∀ {m : Mono}, mentionsMono y m = false → validMono m → allNonnegForm (substPolyMono y h m)
    | .one, _, _ => ⟨by omega, trivial⟩
    | .cons _ _, hm, ⟨ha, hr⟩ => by
      simp only [mentionsMono, Bool.or_eq_false_iff] at hm
      exact allNonnegForm_mulForm
        (allNonnegForm_substPolyAtom_not_mentions y h hm.1 ha)
        (allNonnegForm_substPolyMono_not_mentions y h hm.2 hr)

  theorem allNonnegForm_substPolyForm_not_mentions (y : Nat) (h : PolyForm) :
      ∀ {f : PolyForm}, mentionsForm y f = false → allNonnegForm f →
        allNonnegForm (substPolyForm y h f)
    | .zero, _, _ => trivial
    | .term .one _ _, hm, ⟨hc, hr⟩ => by
      simp only [mentionsForm, Bool.or_eq_false_iff] at hm
      exact ⟨hc, allNonnegForm_substPolyForm_not_mentions y h hm.2 hr⟩
    | .term (.cons _ _) _ _, hm, ⟨hc, ha, hmr, hr⟩ => by
      simp only [mentionsForm, mentionsMono, Bool.or_eq_false_iff] at hm
      exact allNonnegForm_addForm
        (allNonnegForm_scaleForm (by omega)
          (allNonnegForm_mulForm
            (allNonnegForm_substPolyAtom_not_mentions y h hm.1.1 ha)
            (allNonnegForm_substPolyMono_not_mentions y h hm.1.2 hmr)))
        (allNonnegForm_substPolyForm_not_mentions y h hm.2 hr)
end

/-- A monomial is linear in `y` when it either does not mention `y` or is the lone variable `y`. -/
def linearInMono (y : Nat) (m : Mono) : Prop :=
  mentionsMono y m = false ∨ m = .cons (.var y) .one

/-- A `PolyForm` is linear in `y` when every monomial is `linearInMono y`. -/
def linearInForm (y : Nat) : PolyForm → Prop
  | .zero => True
  | .term m _ rest => linearInMono y m ∧ linearInForm y rest

/--
Substituting ANY `increasing h` (including negative constants such as `k - 1` or `n + m - 1`)
into an `increasing` form `f` that is linear in `y` preserves `increasing`.
-/
theorem increasing_substPolyForm_linear (y : Nat) (h : PolyForm) (hh : increasing h) :
    ∀ (f : PolyForm), increasing f → linearInForm y f → increasing (substPolyForm y h f)
  | .zero, _, _ => trivial
  | .term .one _ rest, hr, ⟨_, hlin⟩ =>
    increasing_substPolyForm_linear y h hh rest hr hlin
  | .term (.cons a r) c rest, ⟨hc, ha, hmr, hr⟩, ⟨hml, hlin⟩ => by
    have hrest := increasing_substPolyForm_linear y h hh rest hr hlin
    simp only [substPolyForm]
    cases hml with
    | inl hnm =>
      simp only [mentionsMono, Bool.or_eq_false_iff] at hnm
      have hterm := allNonnegForm_scaleForm (k := c) (by omega)
        (allNonnegForm_mulForm
          (allNonnegForm_substPolyAtom_not_mentions y h hnm.1 ha)
          (allNonnegForm_substPolyMono_not_mentions y h hnm.2 hmr))
      exact increasing_addForm _ _ (increasing_of_allNonneg _ hterm) hrest
    | inr hvar =>
      cases hvar
      simp only [substPolyAtom, if_true, substPolyMono]
      have hterm := increasing_scaleForm_pos hc _ (increasing_mulForm_one h hh)
      exact increasing_addForm _ _ hterm hrest

/-! ### Multi-Equality Elimination Framework (`ElimTree` and `deciding_set_sound_multi_elim`) -/

/-- A bundled deciding-set verification question. -/
structure Question where
  oracle : Env → Outcome
  cmp : Compares
  sizes : List PolyForm
  domain : List PolyForm
  answer : Answer
  vars : List Nat
  h_assume : ObeysAssumption oracle cmp sizes domain
  h_wf_out : ∀ i : Nat, i ≥ sizes.length → sizes.getD i .zero = .zero

/-- A `Question` equipped with `LineParams` whose unsettled compared pairs are `U`. -/
structure QuestionGrid (Q : Question) (U : List (Nat × Nat)) where
  lp : ∀ x : Nat, LineParams Q.cmp Q.sizes Q.domain Q.answer x
  h_unsettled : ∀ x : Nat, (lp x).unsettled = U

/-- Agreement on the single finite grid defined by a `QuestionGrid`. -/
def agreesOnGrid {Q : Question} {U : List (Nat × Nat)} (G : QuestionGrid Q U) : Prop :=
  ∀ ρ : Env,
    (∀ x ∈ Q.vars, ρ x < (G.lp x).T + (G.lp x).M * ((G.lp x).d + 1 + (G.lp x).E)) →
    agrees Q.oracle Q.domain Q.answer ρ

/--
One child sub-question produced by eliminating an unsettled equality on `Q`,
strictly shrinking the unsettled equality list (`unsettled'.length < U.length`).
-/
structure ChildBranch (Q : Question) (U : List (Nat × Nat)) where
  child : Question
  unsettled' : List (Nat × Nat)
  h_shorter : unsettled'.length < U.length

/--
Soundness condition for a finite list of child branches covering the zero-set `s[ab.1] = s[ab.2]`:
every environment `ρ` on the zero-set pulls back to some child branch `b ∈ bs` and `τ : Env`
such that child agreement at `τ` implies parent agreement at `ρ`.
-/
def coversZeroSet (Q : Question) (U : List (Nat × Nat)) (ab : Nat × Nat)
    (bs : List (ChildBranch Q U)) : Prop :=
  ∀ ρ : Env,
    evalForm ρ (Q.sizes.getD ab.1 .zero) = evalForm ρ (Q.sizes.getD ab.2 .zero) →
    ∃ b ∈ bs, ∃ τ : Env,
      (agrees b.child.oracle b.child.domain b.child.answer τ →
        agrees Q.oracle Q.domain Q.answer ρ)

/--
A finite multi-equality elimination tree for `Q` with unsettled equalities `U`.
Each node checks one finite grid (`grid`) and covers every unsettled equality `ab ∈ U` by
finitely many child sub-questions (mixing linear `solve`, `rieszSubst`, `substZeroForm`,
`squareSubst`, `neverEqual`, or arbitrary sound pullbacks), each settling `ab` (`ab ∉ b.unsettled'`)
and strictly reducing `U.length`.
-/
inductive ElimTree : (Q : Question) → (U : List (Nat × Nat)) → Type where
  | mk {Q : Question} {U : List (Nat × Nat)}
      (grid : QuestionGrid Q U)
      (step : ∀ ab ∈ U, List (ChildBranch Q U))
      (h_settled : ∀ ab (hab : ab ∈ U), ∀ b ∈ step ab hab, ab ∉ b.unsettled')
      (h_cover : ∀ ab (hab : ab ∈ U), coversZeroSet Q U ab (step ab hab))
      (sub : ∀ ab (hab : ab ∈ U), ∀ b ∈ step ab hab, ElimTree b.child b.unsettled') :
      ElimTree Q U

/-- Leaf constructor for a question with no remaining unsettled equalities (`U = []`). -/
def ElimTree.leaf {Q : Question} (grid : QuestionGrid Q []) : ElimTree Q [] :=
  .mk grid
    (fun _ h => (List.not_mem_nil _ h).elim)
    (fun _ h => (List.not_mem_nil _ h).elim)
    (fun _ h => (List.not_mem_nil _ h).elim)
    (fun _ h => (List.not_mem_nil _ h).elim)

/-- Agreement holds on every finite grid in an `ElimTree`. -/
def ElimTree.allGridsAgree {Q : Question} {U : List (Nat × Nat)} : ElimTree Q U → Prop
  | .mk grid step _ _ sub =>
    agreesOnGrid grid ∧
    ∀ ab (hab : ab ∈ U), ∀ b (hb : b ∈ step ab hab),
      (sub ab hab b hb).allGridsAgree
termination_by U.length
decreasing_by exact b.h_shorter

/--
Multi-equality deciding-set soundness (`deciding_set_sound_multi_elim`):
for any question `Q` and any list `U` of unsettled equalities (mixing arbitrary linear `solve`,
`rieszSubst`, `substZeroForm`, `squareSubst`, and `neverEqual` eliminations), if every elimination
step settles its equality and covers its zero-set branch, then agreement on the finite collection
of grids in the `ElimTree` implies agreement at EVERY assignment `ρ : Env`.
-/
theorem deciding_set_sound_multi_elim {Q : Question} {U : List (Nat × Nat)}
    (tree : ElimTree Q U) (h_grids : tree.allGridsAgree) :
    ∀ ρ : Env, agrees Q.oracle Q.domain Q.answer ρ := by
  match tree with
  | .mk grid step _ h_cover sub =>
    rw [ElimTree.allGridsAgree] at h_grids
    obtain ⟨h_root_grid, h_sub_grids⟩ := h_grids
    have h_on_Z : ∀ x ∈ Q.vars, ∀ ρ : Env,
        inZeroSet Q.sizes (grid.lp x).unsettled ρ →
        agrees Q.oracle Q.domain Q.answer ρ := by
      intro x _ ρ hZ
      obtain ⟨ab, hab, heq⟩ := hZ
      rw [grid.h_unsettled x] at hab
      obtain ⟨b, hb, τ, hpull⟩ := h_cover ab hab ρ heq
      have h_child_all :=
        deciding_set_sound_multi_elim (sub ab hab b hb) (h_sub_grids ab hab b hb)
      exact hpull (h_child_all τ)
    exact deciding_set_sound Q.oracle Q.cmp Q.sizes Q.domain Q.answer Q.vars
      grid.lp Q.h_assume Q.h_wf_out h_on_Z h_root_grid
termination_by U.length
decreasing_by exact b.h_shorter

/-! ### Reusable Question Transformers and Elimination-Step Covers -/

/-- Transform a `Question` by a valid monomial substitution `σ` (used by `rieszSubst` and `squareSubst`). -/
def substMonoQuestion (Q : Question) (σ : Nat → Mono) (hσ : ∀ z, validMono (σ z))
    (newVars : List Nat) : Question where
  oracle := pullOracle σ Q.oracle
  cmp := Q.cmp
  sizes := Q.sizes.map (substMonoForm σ)
  domain := Q.domain.map (substMonoForm σ)
  answer := substAnswer σ Q.answer
  vars := newVars
  h_assume := obeysAssumption_substMono σ hσ Q.oracle Q.cmp Q.sizes Q.domain Q.h_assume
  h_wf_out := fun i hi => by
    rw [List.length_map] at hi
    rw [getD_map_substMonoForm, Q.h_wf_out i hi]
    rfl

/-- Transform a `Question` by a zero substitution `c ↦ 0`. -/
def substZeroQuestion (Q : Question) (c : Nat) (newVars : List Nat) : Question where
  oracle := pullZeroOracle c Q.oracle
  cmp := Q.cmp
  sizes := Q.sizes.map (substZeroForm c)
  domain := Q.domain.map (substZeroForm c)
  answer := substZeroAnswer c Q.answer
  vars := newVars
  h_assume := obeysAssumption_substZero c Q.oracle Q.cmp Q.sizes Q.domain Q.h_assume
  h_wf_out := fun i hi => by
    rw [List.length_map] at hi
    rw [getD_map_substZeroForm, Q.h_wf_out i hi]
    rfl

/-- Transform a `Question` by a non-negative linear/polynomial substitution `y ↦ h`. -/
def substPolyQuestion (Q : Question) (y : Nat) (h : PolyForm) (hh : allNonnegForm h)
    (newVars : List Nat) : Question where
  oracle := pullPolyOracle y h Q.oracle
  cmp := Q.cmp
  sizes := Q.sizes.map (substPolyForm y h)
  domain := Q.domain.map (substPolyForm y h)
  answer := substPolyAnswer y h Q.answer
  vars := newVars
  h_assume := obeysAssumption_substPolyForm y h hh Q.oracle Q.cmp Q.sizes Q.domain Q.h_assume
  h_wf_out := fun i hi => by
    rw [List.length_map] at hi
    rw [getD_map_substPolyForm, Q.h_wf_out i hi]
    rfl

/--
Transform a `Question` by an arbitrary `increasing h` linear substitution `y ↦ h` (allowing negative
constants such as `n = k - 1` or `k = n + m - 1`), adding `h ≥ 0` to `domain` just as
`tests/deciding.py` does.
-/
def substPolyQuestionDom (Q : Question) (y : Nat) (h : PolyForm) (newVars : List Nat) : Question where
  oracle := pullPolyOracle y h Q.oracle
  cmp := Q.cmp
  sizes := Q.sizes.map (substPolyForm y h)
  domain := h :: Q.domain.map (substPolyForm y h)
  answer := substPolyAnswer y h Q.answer
  vars := newVars
  h_assume := obeysAssumption_substPolyForm_dom y h Q.oracle Q.cmp Q.sizes Q.domain Q.h_assume
  h_wf_out := fun i hi => by
    rw [List.length_map] at hi
    rw [getD_map_substPolyForm, Q.h_wf_out i hi]
    rfl

/-- Empty-branch cover via `Deciding.neverEqual_sound`. -/
theorem neverEqual_cover (Q : Question) (U : List (Nat × Nat)) (ab : Nat × Nat)
    (hne : neverEqual (subForm (Q.sizes.getD ab.1 .zero) (Q.sizes.getD ab.2 .zero)) = true) :
    coversZeroSet Q U ab [] := by
  intro ρ heq
  have hnz := neverEqual_sound _ hne ρ
  rw [evalForm_subForm] at hnz
  exact (hnz (by omega)).elim

/-- Single-branch cover for linear `solve` elimination (`y ↦ h`, non-negative `h`) using `Deciding.solve_sound`. -/
theorem linearSolve_cover (Q : Question) (U : List (Nat × Nat)) (ab : Nat × Nat)
    (rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval : ∀ ρ : Env,
      evalForm ρ (subForm (Q.sizes.getD ab.1 .zero) (Q.sizes.getD ab.2 .zero)) =
        c * (ρ y : Int) + evalForm ρ rest)
    (h_unit : c = 1 ∨ c = -1)
    (hh : allNonnegForm (if c = 1 then negForm rest else rest))
    (newVars : List Nat) (U' : List (Nat × Nat))
    (h_shorter : U'.length < U.length) :
    let h := if c = 1 then negForm rest else rest
    let br : ChildBranch Q U :=
      ⟨substPolyQuestion Q y h hh newVars, U', h_shorter⟩
    coversZeroSet Q U ab [br] := by
  intro h br ρ heq
  refine ⟨br, List.mem_cons_self _ _, ρ, fun hag => ?_⟩
  have hment_h : mentionsForm y h = false := by
    dsimp only [h]
    split
    · rw [mentionsForm_negForm]; exact h_no_mention
    · exact h_no_mention
  have hdiff0 : evalForm ρ (subForm (Q.sizes.getD ab.1 .zero) (Q.sizes.getD ab.2 .zero)) = 0 := by
    rw [evalForm_subForm]; omega
  have hρy : (ρ y : Int) = evalForm (update ρ y 0) h :=
    (solve_sound _ rest y c ρ h_no_mention (h_eval ρ) h_unit).mp hdiff0
  rw [evalForm_update_not_mentions ρ y 0 h hment_h] at hρy
  have hpull : pullPolyEnv y h ρ = ρ := by
    unfold pullPolyEnv
    rw [← hρy, Int.toNat_ofNat]
    exact update_eq_self_of_eq ρ rfl
  have hag' := (agrees_substPolyForm y h hh Q.oracle Q.domain Q.answer ρ).mp hag
  rwa [hpull] at hag'

/--
Generalized single-branch cover for linear `solve` elimination (`y ↦ h`, allowing any `increasing h`
with negative constant, e.g. `n = k - 1` or `k = n + m - 1`) adding `h ≥ 0` to `domain`, matching
`tests/deciding.py:solve`.
-/
theorem linearSolve_cover_inc (Q : Question) (U : List (Nat × Nat)) (ab : Nat × Nat)
    (rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval : ∀ ρ : Env,
      evalForm ρ (subForm (Q.sizes.getD ab.1 .zero) (Q.sizes.getD ab.2 .zero)) =
        c * (ρ y : Int) + evalForm ρ rest)
    (h_unit : c = 1 ∨ c = -1)
    (newVars : List Nat) (U' : List (Nat × Nat))
    (h_shorter : U'.length < U.length) :
    let h := if c = 1 then negForm rest else rest
    let br : ChildBranch Q U :=
      ⟨substPolyQuestionDom Q y h newVars, U', h_shorter⟩
    coversZeroSet Q U ab [br] := by
  intro h br ρ heq
  refine ⟨br, List.mem_cons_self _ _, ρ, fun hag => ?_⟩
  have hment_h : mentionsForm y h = false := by
    dsimp only [h]
    split
    · rw [mentionsForm_negForm]; exact h_no_mention
    · exact h_no_mention
  have hdiff0 : evalForm ρ (subForm (Q.sizes.getD ab.1 .zero) (Q.sizes.getD ab.2 .zero)) = 0 := by
    rw [evalForm_subForm]; omega
  have hρy : (ρ y : Int) = evalForm (update ρ y 0) h :=
    (solve_sound _ rest y c ρ h_no_mention (h_eval ρ) h_unit).mp hdiff0
  rw [evalForm_update_not_mentions ρ y 0 h hment_h] at hρy
  have hnn : 0 ≤ evalForm ρ h := by rw [← hρy]; exact Int.ofNat_zero_le (ρ y)
  have hpull : pullPolyEnv y h ρ = ρ := by
    unfold pullPolyEnv
    rw [← hρy, Int.toNat_ofNat]
    exact update_eq_self_of_eq ρ rfl
  have hag' := (agrees_substPolyForm_dom y h Q.oracle Q.domain Q.answer ρ hnn).mp hag
  rwa [hpull] at hag'

/-- Single-branch cover for a Riesz multiplicative elimination `prodVarsForm xs = prodVarsForm ys`. -/
theorem riesz_cover (Q : Question) (U : List (Nat × Nat)) (ab : Nat × Nat)
    (xs ys : List Nat) (base : Nat)
    (h_size_a : Q.sizes.getD ab.1 .zero = prodVarsForm xs)
    (h_size_b : Q.sizes.getD ab.2 .zero = prodVarsForm ys)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → Q.oracle ρ1 = Q.oracle ρ2)
    (h_dom_lt : ∀ f ∈ Q.domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms Q.answer, varsLtForm base f)
    (newVars : List Nat) (U' : List (Nat × Nat))
    (h_shorter : U'.length < U.length) :
    let br : ChildBranch Q U :=
      ⟨substMonoQuestion Q (rieszSubst xs ys base) (rieszSubst_validMono xs ys base) newVars,
        U', h_shorter⟩
    coversZeroSet Q U ab [br] := by
  intro br ρ heq
  rw [h_size_a, h_size_b, evalForm_prodVarsForm, evalForm_prodVarsForm] at heq
  have hnat : listProd (xs.map ρ) = listProd (ys.map ρ) := Int.ofNat.inj heq
  obtain ⟨τ, hτ⟩ := rieszSubst_surjective xs ys base ρ hnat
  refine ⟨br, List.mem_cons_self _ _, τ, fun hag => ?_⟩
  have hag_pull := (agrees_substMono (rieszSubst xs ys base) (rieszSubst_validMono xs ys base)
    Q.oracle Q.domain Q.answer τ).mp hag
  exact (agrees_congr_lt hτ (h_oracle_ext _ _ hτ) h_dom_lt h_claim_lt).mp hag_pull

/-- Multi-branch cover (`cs.length + 1` branches) for shared-factor cancellation `prodVarsForm (cs ++ xs) = prodVarsForm (cs ++ ys)`. -/
theorem sharedFactor_cover (Q : Question) (U : List (Nat × Nat)) (ab : Nat × Nat)
    (cs xs ys : List Nat) (base : Nat)
    (h_size_a : Q.sizes.getD ab.1 .zero = prodVarsForm (cs ++ xs))
    (h_size_b : Q.sizes.getD ab.2 .zero = prodVarsForm (cs ++ ys))
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → Q.oracle ρ1 = Q.oracle ρ2)
    (h_dom_lt : ∀ f ∈ Q.domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms Q.answer, varsLtForm base f)
    (zeroVars : Nat → List Nat) (rieszVars : List Nat) (U' : List (Nat × Nat))
    (h_shorter : U'.length < U.length) :
    let zeroBranches : List (ChildBranch Q U) :=
      cs.map (fun c => ⟨substZeroQuestion Q c (zeroVars c), U', h_shorter⟩)
    let rieszBr : ChildBranch Q U :=
      ⟨substMonoQuestion Q (rieszSubst xs ys base) (rieszSubst_validMono xs ys base) rieszVars,
        U', h_shorter⟩
    coversZeroSet Q U ab (rieszBr :: zeroBranches) := by
  intro zeroBranches rieszBr ρ heq
  rw [h_size_a, h_size_b] at heq
  cases (shared_factor_vars_iff cs xs ys ρ).mp heq with
  | inl hc =>
    obtain ⟨c, hmem, hρc⟩ := hc
    refine ⟨⟨substZeroQuestion Q c (zeroVars c), U', h_shorter⟩,
      List.mem_cons_of_mem _ (List.mem_map.mpr ⟨c, hmem, rfl⟩), ρ, fun hag => ?_⟩
    have hag' := (agrees_substZero c Q.oracle Q.domain Q.answer ρ).mp hag
    rwa [update_eq_self_of_eq ρ hρc] at hag'
  | inr hxy =>
    rw [evalForm_prodVarsForm, evalForm_prodVarsForm] at hxy
    have hnat : listProd (xs.map ρ) = listProd (ys.map ρ) := Int.ofNat.inj hxy
    obtain ⟨τ, hτ⟩ := rieszSubst_surjective xs ys base ρ hnat
    refine ⟨rieszBr, List.mem_cons_self _ _, τ, fun hag => ?_⟩
    have hag_pull := (agrees_substMono (rieszSubst xs ys base) (rieszSubst_validMono xs ys base)
      Q.oracle Q.domain Q.answer τ).mp hag
    exact (agrees_congr_lt hτ (h_oracle_ext _ _ hτ) h_dom_lt h_claim_lt).mp hag_pull

/-- Single-branch cover for a quadratic square elimination `xa * xa = xb * xc`. -/
theorem square_cover (Q : Question) (U : List (Nat × Nat)) (ab : Nat × Nat)
    (xa xb xc base : Nat) (hab : xa ≠ xb) (hac : xa ≠ xc) (hbc : xb ≠ xc)
    (h_size_a : Q.sizes.getD ab.1 .zero = prodVarsForm [xa, xa])
    (h_size_b : Q.sizes.getD ab.2 .zero = prodVarsForm [xb, xc])
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base, ρ1 z = ρ2 z) → Q.oracle ρ1 = Q.oracle ρ2)
    (h_dom_lt : ∀ f ∈ Q.domain, varsLtForm base f)
    (h_claim_lt : ∀ f ∈ claimForms Q.answer, varsLtForm base f)
    (newVars : List Nat) (U' : List (Nat × Nat))
    (h_shorter : U'.length < U.length) :
    let br : ChildBranch Q U :=
      ⟨substMonoQuestion Q (squareSubst xa xb xc base) (squareSubst_validMono xa xb xc base) newVars,
        U', h_shorter⟩
    coversZeroSet Q U ab [br] := by
  intro br ρ heq
  rw [h_size_a, h_size_b, evalForm_prodVarsForm, evalForm_prodVarsForm] at heq
  have hnat : ρ xa * ρ xa = ρ xb * ρ xc := by
    have h := Int.ofNat.inj heq
    simpa [listProd] using h
  obtain ⟨τ, hτ⟩ := squareSubst_surjective xa xb xc base hab hac hbc ρ hnat
  refine ⟨br, List.mem_cons_self _ _, τ, fun hag => ?_⟩
  have hag_pull := (agrees_substMono (squareSubst xa xb xc base) (squareSubst_validMono xa xb xc base)
    Q.oracle Q.domain Q.answer τ).mp hag
  exact (agrees_congr_lt hτ (h_oracle_ext _ _ hτ) h_dom_lt h_claim_lt).mp hag_pull

/-! ## Part 4: Concrete Chained Two-Equality Riesz Corollary (`deciding_set_sound_two_riesz`) -/

private theorem varsLtMono_appendMono {base : Nat} :
    ∀ {m1 m2 : Mono}, varsLtMono base m1 → varsLtMono base m2 → varsLtMono base (appendMono m1 m2)
  | .one, _, _, h2 => h2
  | .cons _ _, _, h1, h2 => ⟨h1.1, varsLtMono_appendMono h1.2 h2⟩

private theorem varsLtMono_prodVarsMono {base : Nat} :
    ∀ {vs : List Nat}, (∀ v ∈ vs, v < base) → varsLtMono base (prodVarsMono vs)
  | [], _ => trivial
  | v :: _, hv =>
    ⟨hv v (List.mem_cons_self _ _),
      varsLtMono_prodVarsMono (fun u hu => hv u (List.mem_cons_of_mem _ hu))⟩

mutual
  private theorem varsLtAtom_mono {b1 b2 : Nat} (hb : b1 ≤ b2) :
      ∀ {a : Atom}, varsLtAtom b1 a → varsLtAtom b2 a
    | .var _, hz => Nat.lt_of_lt_of_le hz hb
    | .floor _ _, hi => varsLtForm_mono hb hi

  private theorem varsLtMono_mono {b1 b2 : Nat} (hb : b1 ≤ b2) :
      ∀ {m : Mono}, varsLtMono b1 m → varsLtMono b2 m
    | .one, _ => trivial
    | .cons _ _, ⟨ha, hr⟩ => ⟨varsLtAtom_mono hb ha, varsLtMono_mono hb hr⟩

  private theorem varsLtForm_mono {b1 b2 : Nat} (hb : b1 ≤ b2) :
      ∀ {f : PolyForm}, varsLtForm b1 f → varsLtForm b2 f
    | .zero, _ => trivial
    | .term _ _ _, ⟨hm, hr⟩ => ⟨varsLtMono_mono hb hm, varsLtForm_mono hb hr⟩
end

mutual
  private theorem varsLtMono_substMonoAtom {b1 b2 : Nat} (σ : Nat → Mono)
      (hσ : ∀ z < b1, varsLtMono b2 (σ z)) :
      ∀ {a : Atom}, varsLtAtom b1 a → varsLtMono b2 (substMonoAtom σ a)
    | .var z, hz => hσ z hz
    | .floor _ _, hi => ⟨varsLtForm_substMonoForm σ hσ hi, trivial⟩

  private theorem varsLtMono_substMonoMono {b1 b2 : Nat} (σ : Nat → Mono)
      (hσ : ∀ z < b1, varsLtMono b2 (σ z)) :
      ∀ {m : Mono}, varsLtMono b1 m → varsLtMono b2 (substMonoMono σ m)
    | .one, _ => trivial
    | .cons _ _, ⟨ha, hr⟩ =>
      varsLtMono_appendMono (varsLtMono_substMonoAtom σ hσ ha) (varsLtMono_substMonoMono σ hσ hr)

  private theorem varsLtForm_substMonoForm {b1 b2 : Nat} (σ : Nat → Mono)
      (hσ : ∀ z < b1, varsLtMono b2 (σ z)) :
      ∀ {f : PolyForm}, varsLtForm b1 f → varsLtForm b2 (substMonoForm σ f)
    | .zero, _ => trivial
    | .term _ _ _, ⟨hm, hr⟩ =>
      ⟨varsLtMono_substMonoMono σ hσ hm, varsLtForm_substMonoForm σ hσ hr⟩
end

private theorem varsLtMono_rieszSubst (xs ys : List Nat) {b1 b2 : Nat}
    (hb : b1 + xs.length * ys.length ≤ b2) {z : Nat} (hz : z < b1) :
    varsLtMono b2 (rieszSubst xs ys b1 z) := by
  unfold rieszSubst
  cases hfx : findIdx? xs z with
  | some i =>
    obtain ⟨hi, _⟩ := findIdx?_some_spec hfx
    apply varsLtMono_prodVarsMono
    intro v hv
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hv
    have hjlt : j < ys.length := List.mem_range.mp hj
    have hmul : (i + 1) * ys.length ≤ xs.length * ys.length := Nat.mul_le_mul_right _ hi
    rw [Nat.succ_mul] at hmul
    omega
  | none =>
    cases hfy : findIdx? ys z with
    | some j =>
      obtain ⟨hj, _⟩ := findIdx?_some_spec hfy
      apply varsLtMono_prodVarsMono
      intro v hv
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
      have hilt : i < xs.length := List.mem_range.mp hi
      have hmul : (i + 1) * ys.length ≤ xs.length * ys.length := Nat.mul_le_mul_right _ hilt
      rw [Nat.succ_mul] at hmul
      omega
    | none =>
      exact ⟨Nat.lt_of_lt_of_le hz (Nat.le_trans (Nat.le_add_right _ _) hb), trivial⟩

private theorem substMonoForm_prodVarsForm_disjoint (xs1 ys1 zs : List Nat) (base : Nat)
    (hdisj : ∀ v ∈ zs, v ∉ xs1 ∧ v ∉ ys1) :
    substMonoForm (rieszSubst xs1 ys1 base) (prodVarsForm zs) = prodVarsForm zs := by
  have hmono : substMonoMono (rieszSubst xs1 ys1 base) (prodVarsMono zs) = prodVarsMono zs := by
    induction zs with
    | nil => rfl
    | cons v vs ih =>
      have ⟨hvx, hvy⟩ := hdisj v (List.mem_cons_self _ _)
      have hfx : findIdx? xs1 v = none := (findIdx?_none_iff xs1 v).mpr hvx
      have hfy : findIdx? ys1 v = none := (findIdx?_none_iff ys1 v).mpr hvy
      have ih' := ih (fun u hu => hdisj u (List.mem_cons_of_mem _ hu))
      simp [prodVarsMono, substMonoMono, substMonoAtom, rieszSubst, hfx, hfy, appendMono, ih']
  simp [prodVarsForm, substMonoForm, hmono]

/--
Chained two-equality Riesz corollary (`deciding_set_sound_two_riesz`):
given a question `Q` whose unsettled compared pairs are two disjoint product equalities
`(a1, b1)` (`prodVarsForm xs1 = prodVarsForm ys1`) and `(a2, b2)` (`prodVarsForm xs2 = prodVarsForm ys2`)
with `(xs1 ++ ys1 ++ xs2 ++ ys2).Nodup`, sequential Riesz elimination builds an exact 4-grid
`ElimTree` (`Main`, `Q1`, `Q2`, and `Q12` — with `Q2`'s `(a1, b1)` branch reusing `Q12`!)
discharged by `deciding_set_sound_multi_elim`.
-/
theorem deciding_set_sound_two_riesz
    (Q : Question)
    (a1 b1 a2 b2 : Nat)
    (h_ne_pairs : (a1, b1) ≠ (a2, b2))
    (xs1 ys1 xs2 ys2 : List Nat)
    (hnd : ((xs1 ++ ys1) ++ (xs2 ++ ys2)).Nodup)
    (base1 base2 : Nat)
    (h_base2 : base1 + xs1.length * ys1.length ≤ base2)
    (h_vars2_lt : ∀ v ∈ xs2 ++ ys2, v < base1)
    (h_size_a1 : Q.sizes.getD a1 .zero = prodVarsForm xs1)
    (h_size_b1 : Q.sizes.getD b1 .zero = prodVarsForm ys1)
    (h_size_a2 : Q.sizes.getD a2 .zero = prodVarsForm xs2)
    (h_size_b2 : Q.sizes.getD b2 .zero = prodVarsForm ys2)
    (h_oracle_ext : ∀ ρ1 ρ2 : Env, (∀ z < base1, ρ1 z = ρ2 z) → Q.oracle ρ1 = Q.oracle ρ2)
    (h_dom_lt : ∀ f ∈ Q.domain, varsLtForm base1 f)
    (h_claim_lt : ∀ f ∈ claimForms Q.answer, varsLtForm base1 f)
    (vars1 vars2 vars12 : List Nat)
    (G_main : QuestionGrid Q [(a1, b1), (a2, b2)])
    (G1 : QuestionGrid
      (substMonoQuestion Q (rieszSubst xs1 ys1 base1) (rieszSubst_validMono xs1 ys1 base1) vars1)
      [(a2, b2)])
    (G2 : QuestionGrid
      (substMonoQuestion Q (rieszSubst xs2 ys2 base2) (rieszSubst_validMono xs2 ys2 base2) vars2)
      [(a1, b1)])
    (G12 : QuestionGrid
      (substMonoQuestion
        (substMonoQuestion Q (rieszSubst xs1 ys1 base1) (rieszSubst_validMono xs1 ys1 base1) vars1)
        (rieszSubst xs2 ys2 base2) (rieszSubst_validMono xs2 ys2 base2) vars12)
      [])
    (h_grid_main : agreesOnGrid G_main)
    (h_grid_1 : agreesOnGrid G1)
    (h_grid_2 : agreesOnGrid G2)
    (h_grid_12 : agreesOnGrid G12) :
    ∀ ρ : Env, agrees Q.oracle Q.domain Q.answer ρ := by
  let σ1 := rieszSubst xs1 ys1 base1
  let σ2 := rieszSubst xs2 ys2 base2
  have hσ1 := rieszSubst_validMono xs1 ys1 base1
  have hσ2 := rieszSubst_validMono xs2 ys2 base2
  have ⟨hnd1, hnd2, hdisj12⟩ := nodup_append_elim hnd
  have hdisj2_from_1 : ∀ v ∈ xs2 ++ ys2, v ∉ xs1 ∧ v ∉ ys1 := by
    intro v hv
    constructor <;> intro hmem
    · exact hdisj12 v (List.mem_append_left ys1 hmem) hv
    · exact hdisj12 v (List.mem_append_right xs1 hmem) hv
  have hdisj_xs2 : ∀ v ∈ xs2, v ∉ xs1 ∧ v ∉ ys1 :=
    fun v hv => hdisj2_from_1 v (List.mem_append_left ys2 hv)
  have hdisj_ys2 : ∀ v ∈ ys2, v ∉ xs1 ∧ v ∉ ys1 :=
    fun v hv => hdisj2_from_1 v (List.mem_append_right xs2 hv)
  let Q1 := substMonoQuestion Q σ1 hσ1 vars1
  let Q2 := substMonoQuestion Q σ2 hσ2 vars2
  let Q12 := substMonoQuestion Q1 σ2 hσ2 vars12
  -- Q1 preserves `sizes[a2]` and `sizes[b2]` verbatim because `xs2, ys2` are disjoint from `xs1, ys1`.
  have hQ1_a2 : Q1.sizes.getD a2 .zero = prodVarsForm xs2 := by
    show (Q.sizes.map (substMonoForm σ1)).getD a2 .zero = prodVarsForm xs2
    rw [getD_map_substMonoForm, h_size_a2]
    exact substMonoForm_prodVarsForm_disjoint xs1 ys1 xs2 base1 hdisj_xs2
  have hQ1_b2 : Q1.sizes.getD b2 .zero = prodVarsForm ys2 := by
    show (Q.sizes.map (substMonoForm σ1)).getD b2 .zero = prodVarsForm ys2
    rw [getD_map_substMonoForm, h_size_b2]
    exact substMonoForm_prodVarsForm_disjoint xs1 ys1 ys2 base1 hdisj_ys2
  -- Q1's oracle, domain, and claim only depend on variables `< base2`.
  have h_pull1_ext : ∀ τ1 τ2 : Env, (∀ z < base2, τ1 z = τ2 z) →
      ∀ z < base1, pullEnv σ1 τ1 z = pullEnv σ1 τ2 z := by
    intro τ1 τ2 heq z hz
    unfold pullEnv
    have hlt := varsLtMono_rieszSubst xs1 ys1 h_base2 hz
    rw [evalMono_congr_lt heq hlt]
  have hQ1_oracle_ext : ∀ τ1 τ2 : Env, (∀ z < base2, τ1 z = τ2 z) → Q1.oracle τ1 = Q1.oracle τ2 := by
    intro τ1 τ2 heq
    exact h_oracle_ext _ _ (h_pull1_ext τ1 τ2 heq)
  have hQ1_dom_lt : ∀ f ∈ Q1.domain, varsLtForm base2 f := by
    intro f hf
    obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hf
    exact varsLtForm_substMonoForm σ1 (fun z hz => varsLtMono_rieszSubst xs1 ys1 h_base2 hz) (h_dom_lt g hg)
  have hQ1_claim_lt : ∀ f ∈ claimForms Q1.answer, varsLtForm base2 f := by
    intro f hf
    cases h_ans : Q.answer with
    | refused _ =>
      simp only [Q1, substMonoQuestion, h_ans, substAnswer, claimForms] at hf
      cases hf
    | known claim =>
      simp only [Q1, substMonoQuestion, h_ans, substAnswer, claimForms] at hf
      obtain ⟨opt, hopt, hsome⟩ := List.mem_filterMap.mp hf
      obtain ⟨origOpt, horig, rfl⟩ := List.mem_map.mp hopt
      cases origOpt with
      | none => simp at hsome
      | some g =>
        simp only [Option.map, id_eq, Option.some.injEq] at hsome
        subst hsome
        have hg : g ∈ claimForms Q.answer := by
          rw [h_ans]; unfold claimForms
          exact List.mem_filterMap.mpr ⟨some g, horig, rfl⟩
        exact varsLtForm_substMonoForm σ1 (fun z hz => varsLtMono_rieszSubst xs1 ys1 h_base2 hz)
          (h_claim_lt g hg)
  -- Leaf tree for Q12 (`U = []`).
  let tree12 : ElimTree Q12 [] := ElimTree.leaf G12
  -- Tree for Q1 (`U = [(a2, b2)]`), covering `(a2, b2)` by `Q12`.
  let br1_to_12 : ChildBranch Q1 [(a2, b2)] := ⟨Q12, [], by simp⟩
  have hcov1 : coversZeroSet Q1 [(a2, b2)] (a2, b2) [br1_to_12] :=
    riesz_cover Q1 [(a2, b2)] (a2, b2) xs2 ys2 base2 hQ1_a2 hQ1_b2
      hQ1_oracle_ext hQ1_dom_lt hQ1_claim_lt vars12 [] (by simp)
  let tree1 : ElimTree Q1 [(a2, b2)] :=
    .mk G1
      (fun _ _ => [br1_to_12])
      (fun _ _ b hb => by
        have h : b = br1_to_12 := List.mem_singleton.mp hb
        subst h; simp [br1_to_12])
      (fun ab hab => by
        have h : ab = (a2, b2) := List.mem_singleton.mp hab
        subst h; exact hcov1)
      (fun _ _ b hb => by
        have h : b = br1_to_12 := List.mem_singleton.mp hb
        subst h; exact tree12)
  -- Tree for Q2 (`U = [(a1, b1)]`), covering `(a1, b1)` by reusing `Q12` (exact 4-grid lattice!).
  let br2_to_12 : ChildBranch Q2 [(a1, b1)] := ⟨Q12, [], by simp⟩
  have hcov2 : coversZeroSet Q2 [(a1, b1)] (a1, b1) [br2_to_12] := by
    intro τ heq2
    refine ⟨br2_to_12, List.mem_cons_self _ _, ?_⟩
    -- Let `ρ' = pullEnv σ2 τ`; it satisfies BOTH `xs1 = ys1` (from `heq2`) AND `xs2 = ys2` (settled by `σ2`).
    let ρ' := pullEnv σ2 τ
    have heq_a1b1 : evalForm ρ' (prodVarsForm xs1) = evalForm ρ' (prodVarsForm ys1) := by
      have h1 : evalForm τ (Q2.sizes.getD a1 .zero) = evalForm ρ' (prodVarsForm xs1) := by
        show evalForm τ ((Q.sizes.map (substMonoForm σ2)).getD a1 .zero) = _
        rw [getD_map_substMonoForm, h_size_a1, evalForm_substMonoForm σ2 hσ2 τ]
      have h2 : evalForm τ (Q2.sizes.getD b1 .zero) = evalForm ρ' (prodVarsForm ys1) := by
        show evalForm τ ((Q.sizes.map (substMonoForm σ2)).getD b1 .zero) = _
        rw [getD_map_substMonoForm, h_size_b1, evalForm_substMonoForm σ2 hσ2 τ]
      rw [← h1, ← h2]
      exact heq2
    have hnat1 : listProd (xs1.map ρ') = listProd (ys1.map ρ') := by
      rw [evalForm_prodVarsForm, evalForm_prodVarsForm] at heq_a1b1
      exact Int.ofNat.inj heq_a1b1
    obtain ⟨τ1, hτ1⟩ := rieszSubst_surjective xs1 ys1 base1 ρ' hnat1
    -- Because `xs2, ys2` are `< base1` and disjoint from `xs1, ys1`, `τ1` agrees with `ρ'` on `xs2 ++ ys2`.
    have hτ1_on_2 : ∀ v ∈ xs2 ++ ys2, τ1 v = ρ' v := by
      intro v hv
      have hlt : v < base1 := h_vars2_lt v hv
      have ⟨hvx, hvy⟩ := hdisj2_from_1 v hv
      have hfx : findIdx? xs1 v = none := (findIdx?_none_iff xs1 v).mpr hvx
      have hfy : findIdx? ys1 v = none := (findIdx?_none_iff ys1 v).mpr hvy
      have heq_v := hτ1 v hlt
      simpa [pullEnv, σ1, rieszSubst, hfx, hfy, evalMono, evalAtom] using heq_v
    have hnat2_ρ' : listProd (xs2.map ρ') = listProd (ys2.map ρ') := by
      have hset := rieszSubst_settles_prod xs2 ys2 hnd2 base2 τ
      rw [evalForm_substMonoForm σ2 hσ2 τ, evalForm_substMonoForm σ2 hσ2 τ,
        evalForm_prodVarsForm, evalForm_prodVarsForm] at hset
      exact Int.ofNat.inj hset
    have hnat2_τ1 : listProd (xs2.map τ1) = listProd (ys2.map τ1) := by
      have hmx : xs2.map τ1 = xs2.map ρ' :=
        List.map_congr_left (fun v hv => hτ1_on_2 v (List.mem_append_left ys2 hv))
      have hmy : ys2.map τ1 = ys2.map ρ' :=
        List.map_congr_left (fun v hv => hτ1_on_2 v (List.mem_append_right xs2 hv))
      rw [hmx, hmy, hnat2_ρ']
    obtain ⟨τ12, hτ12⟩ := rieszSubst_surjective xs2 ys2 base2 τ1 hnat2_τ1
    refine ⟨τ12, fun hag12 => ?_⟩
    have hag1 : agrees Q1.oracle Q1.domain Q1.answer (pullEnv σ2 τ12) :=
      (agrees_substMono σ2 hσ2 Q1.oracle Q1.domain Q1.answer τ12).mp hag12
    have hag_Q : agrees Q.oracle Q.domain Q.answer (pullEnv σ1 (pullEnv σ2 τ12)) :=
      (agrees_substMono σ1 hσ1 Q.oracle Q.domain Q.answer (pullEnv σ2 τ12)).mp hag1
    have hsame_lt : ∀ z < base1, pullEnv σ1 (pullEnv σ2 τ12) z = ρ' z := fun z hz => by
      rw [h_pull1_ext (pullEnv σ2 τ12) τ1 hτ12 z hz, hτ1 z hz]
    have hag_ρ' : agrees Q.oracle Q.domain Q.answer ρ' :=
      (agrees_congr_lt hsame_lt (h_oracle_ext _ _ hsame_lt) h_dom_lt h_claim_lt).mp hag_Q
    exact (agrees_substMono σ2 hσ2 Q.oracle Q.domain Q.answer τ).mpr hag_ρ'
  let tree2 : ElimTree Q2 [(a1, b1)] :=
    .mk G2
      (fun _ _ => [br2_to_12])
      (fun _ _ b hb => by
        have h : b = br2_to_12 := List.mem_singleton.mp hb
        subst h; simp [br2_to_12])
      (fun ab hab => by
        have h : ab = (a1, b1) := List.mem_singleton.mp hab
        subst h; exact hcov2)
      (fun _ _ b hb => by
        have h : b = br2_to_12 := List.mem_singleton.mp hb
        subst h; exact tree12)
  -- Root tree for Q (`U = [(a1, b1), (a2, b2)]`).
  let U0 : List (Nat × Nat) := [(a1, b1), (a2, b2)]
  have h1_not_2 : (a1, b1) ∉ ([(a2, b2)] : List (Nat × Nat)) := by
    simp [h_ne_pairs]
  have h2_not_1 : (a2, b2) ∉ ([(a1, b1)] : List (Nat × Nat)) := by
    simp [Ne.symm h_ne_pairs]
  let br0_to_1 : ChildBranch Q U0 := ⟨Q1, [(a2, b2)], by simp [U0]⟩
  let br0_to_2 : ChildBranch Q U0 := ⟨Q2, [(a1, b1)], by simp [U0]⟩
  have hcov0_1 : coversZeroSet Q U0 (a1, b1) [br0_to_1] :=
    riesz_cover Q U0 (a1, b1) xs1 ys1 base1 h_size_a1 h_size_b1
      h_oracle_ext h_dom_lt h_claim_lt vars1 [(a2, b2)] (by simp [U0])
  have hb1_le_b2 : base1 ≤ base2 := Nat.le_trans (Nat.le_add_right _ _) h_base2
  have h_oracle_ext2 : ∀ ρ1 ρ2 : Env, (∀ z < base2, ρ1 z = ρ2 z) → Q.oracle ρ1 = Q.oracle ρ2 :=
    fun ρ1 ρ2 heq => h_oracle_ext ρ1 ρ2 (fun z hz => heq z (Nat.lt_of_lt_of_le hz hb1_le_b2))
  have h_dom_lt2 : ∀ f ∈ Q.domain, varsLtForm base2 f :=
    fun f hf => varsLtForm_mono hb1_le_b2 (h_dom_lt f hf)
  have h_claim_lt2 : ∀ f ∈ claimForms Q.answer, varsLtForm base2 f :=
    fun f hf => varsLtForm_mono hb1_le_b2 (h_claim_lt f hf)
  have hcov0_2 : coversZeroSet Q U0 (a2, b2) [br0_to_2] :=
    riesz_cover Q U0 (a2, b2) xs2 ys2 base2 h_size_a2 h_size_b2
      h_oracle_ext2 h_dom_lt2 h_claim_lt2 vars2 [(a1, b1)] (by simp [U0])
  let step0 : ∀ ab ∈ U0, List (ChildBranch Q U0) :=
    fun ab _ => if ab = (a1, b1) then [br0_to_1] else [br0_to_2]
  let sub0 : ∀ ab (hab : ab ∈ U0), ∀ b ∈ step0 ab hab, ElimTree b.child b.unsettled' :=
    fun ab hab b hb => by
      by_cases h1 : ab = (a1, b1)
      · have hbr : b = br0_to_1 := by simpa [step0, h1] using hb
        subst hbr
        exact tree1
      · have hbr : b = br0_to_2 := by simpa [step0, h1] using hb
        subst hbr
        exact tree2
  let tree0 : ElimTree Q U0 :=
    .mk G_main step0
      (fun ab hab b hb => by
        by_cases h1 : ab = (a1, b1)
        · have hbr : b = br0_to_1 := by simpa [step0, h1] using hb
          subst h1; subst hbr; exact h1_not_2
        · have h2 : ab = (a2, b2) := by simpa [U0, h1] using hab
          have hbr : b = br0_to_2 := by simpa [step0, h1] using hb
          subst h2; subst hbr; exact h2_not_1)
      (fun ab hab => by
        by_cases h1 : ab = (a1, b1)
        · subst h1; simpa [step0] using hcov0_1
        · have h2 : ab = (a2, b2) := by simpa [U0, h1] using hab
          subst h2; simpa [step0, h1] using hcov0_2)
      sub0
  have h_tree12_agree : tree12.allGridsAgree := by
    dsimp only [tree12, ElimTree.leaf]
    rw [ElimTree.allGridsAgree]
    exact ⟨h_grid_12, fun _ h => (List.not_mem_nil _ h).elim⟩
  have h_tree1_agree : tree1.allGridsAgree := by
    dsimp only [tree1]
    rw [ElimTree.allGridsAgree]
    refine ⟨h_grid_1, fun _ _ b hb => ?_⟩
    have h : b = br1_to_12 := List.mem_singleton.mp hb
    subst h
    exact h_tree12_agree
  have h_tree2_agree : tree2.allGridsAgree := by
    dsimp only [tree2]
    rw [ElimTree.allGridsAgree]
    refine ⟨h_grid_2, fun _ _ b hb => ?_⟩
    have h : b = br2_to_12 := List.mem_singleton.mp hb
    subst h
    exact h_tree12_agree
  have h_tree0_agree : tree0.allGridsAgree := by
    dsimp only [tree0]
    rw [ElimTree.allGridsAgree]
    refine ⟨h_grid_main, fun ab hab b hb => ?_⟩
    by_cases h1 : ab = (a1, b1)
    · have hbr : b = br0_to_1 := by simpa [step0, h1] using hb
      subst hbr
      simpa [sub0, h1] using h_tree1_agree
    · have hbr : b = br0_to_2 := by simpa [step0, h1] using hb
      subst hbr
      simpa [sub0, h1] using h_tree2_agree
  exact deciding_set_sound_multi_elim tree0 h_tree0_agree

/-! ### Constructive Grid-Lift Builders & Sequential Two-Riesz Settling Theorems -/

/-- Numerical grid bounds `(T, M, d, E)` for a monomial-substituted question `substMonoQuestion Q σ hσ newVars`
with remaining unsettled equalities `U'`. -/
structure MonoGridBounds (Q : Question) (σ : Nat → Mono) (U' : List (Nat × Nat)) (x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  E : Nat
  hM_pos : 0 < M
  h_T_below : ∀ bc ∈ Q.cmp.below,
    threshold ((Q.sizes.map (substMonoForm σ)).getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ Q.domain.map (substMonoForm σ), threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < Q.sizes.length →
    periodForm ((Q.sizes.map (substMonoForm σ)).getD i .zero) * Q.cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms (substAnswer σ Q.answer), periodForm f ∣ M
  h_d_sizes : isKnown Q.answer = true → ∀ i : Nat, i < Q.sizes.length →
    degreeForm x ((Q.sizes.map (substMonoForm σ)).getD i .zero) ≤ d
  h_d_claim : ∀ f ∈ claimForms (substAnswer σ Q.answer), degreeForm x f ≤ d
  h_E_sum : (U'.map (fun p =>
    degreeForm x (subForm ((Q.sizes.map (substMonoForm σ)).getD p.1 .zero)
      ((Q.sizes.map (substMonoForm σ)).getD p.2 .zero)))).sum ≤ E

/--
Constructs a child `QuestionGrid` after a valid monomial substitution `σ` (such as `rieszSubst` or
`squareSubst`) purely from numerical bounds `MonoGridBounds`, automatically proving `increasing`,
`wfForm`, and settledness of the eliminated pair `ab` (and all previously settled pairs).
-/
def mkSubstMonoGrid {Q : Question} {U : List (Nat × Nat)} (G : QuestionGrid Q U)
    (σ : Nat → Mono) (hσ : ∀ z, validMono (σ z)) (newVars : List Nat)
    (ab : Nat × Nat) (U' : List (Nat × Nat))
    (h_settles : ∀ τ : Env,
      evalForm τ (substMonoForm σ (Q.sizes.getD ab.1 .zero)) =
        evalForm τ (substMonoForm σ (Q.sizes.getD ab.2 .zero)))
    (h_rem : ∀ p ∈ U, p ∉ U' → p = ab)
    (mgb : ∀ x : Nat, MonoGridBounds Q σ U' x) :
    QuestionGrid (substMonoQuestion Q σ hσ newVars) U' where
  lp := fun x =>
    { T := (mgb x).T
      M := (mgb x).M
      d := (mgb x).d
      E := (mgb x).E
      hM_pos := (mgb x).hM_pos
      h_domain_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((G.lp 0).h_domain_inc f hf)
      h_sizes_inc := fun g hg => by
        obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
        exact increasing_substMonoForm σ hσ f ((G.lp 0).h_sizes_inc f hf)
      h_claim_wf :=
        claimForms_substAnswer_wf σ (fun z => wfMono_of_validMono (hσ z)) Q.answer (G.lp 0).h_claim_wf
      h_T_below := (mgb x).h_T_below
      h_T_domain := (mgb x).h_T_domain
      h_M_sizes := fun i hi => (mgb x).h_M_sizes i (by simpa [substMonoQuestion] using hi)
      h_M_claim := (mgb x).h_M_claim
      h_d_sizes := fun hk i hi =>
        (mgb x).h_d_sizes (isKnown_substAnswer σ Q.answer ▸ hk) i (by simpa [substMonoQuestion] using hi)
      h_d_claim := (mgb x).h_d_claim
      unsettled := U'
      h_settled := fun p hp hp_not => by
        by_cases hpU : p ∈ U
        · have hpeq : p = ab := h_rem p hpU hp_not
          subst hpeq
          left
          intro τ
          show evalForm τ ((Q.sizes.map (substMonoForm σ)).getD p.1 .zero) =
            evalForm τ ((Q.sizes.map (substMonoForm σ)).getD p.2 .zero)
          rw [getD_map_substMonoForm, getD_map_substMonoForm]
          exact h_settles τ
        · have hnot0 : p ∉ (G.lp 0).unsettled := by rwa [G.h_unsettled 0]
          cases (G.lp 0).h_settled p hp hnot0 with
          | inl hall =>
            left
            intro τ
            show evalForm τ ((Q.sizes.map (substMonoForm σ)).getD p.1 .zero) =
              evalForm τ ((Q.sizes.map (substMonoForm σ)).getD p.2 .zero)
            rw [getD_map_substMonoForm, getD_map_substMonoForm,
              evalForm_substMonoForm σ hσ, evalForm_substMonoForm σ hσ]
            exact hall (pullEnv σ τ)
          | inr hne =>
            right
            intro τ
            show evalForm τ ((Q.sizes.map (substMonoForm σ)).getD p.1 .zero) ≠
              evalForm τ ((Q.sizes.map (substMonoForm σ)).getD p.2 .zero)
            rw [getD_map_substMonoForm, getD_map_substMonoForm,
              evalForm_substMonoForm σ hσ, evalForm_substMonoForm σ hσ]
            exact hne (pullEnv σ τ)
      h_E_sum := (mgb x).h_E_sum }
  h_unsettled := fun _ => rfl

/-- Numerical grid bounds `(T, M, d, E)` for a linear-substituted question `substPolyQuestion Q y h hh newVars`. -/
structure LinearGridBounds (Q : Question) (y : Nat) (h : PolyForm)
    (U' : List (Nat × Nat)) (x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  E : Nat
  hM_pos : 0 < M
  h_T_below : ∀ bc ∈ Q.cmp.below,
    threshold ((Q.sizes.map (substPolyForm y h)).getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ Q.domain.map (substPolyForm y h), threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < Q.sizes.length →
    periodForm ((Q.sizes.map (substPolyForm y h)).getD i .zero) * Q.cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms (substPolyAnswer y h Q.answer), periodForm f ∣ M
  h_d_sizes : isKnown Q.answer = true → ∀ i : Nat, i < Q.sizes.length →
    degreeForm x ((Q.sizes.map (substPolyForm y h)).getD i .zero) ≤ d
  h_d_claim : ∀ f ∈ claimForms (substPolyAnswer y h Q.answer), degreeForm x f ≤ d
  h_E_sum : (U'.map (fun p =>
    degreeForm x (subForm ((Q.sizes.map (substPolyForm y h)).getD p.1 .zero)
      ((Q.sizes.map (substPolyForm y h)).getD p.2 .zero)))).sum ≤ E

/--
Constructs a child `QuestionGrid` after a linear `solve` substitution `y ↦ h` purely from numerical
bounds `LinearGridBounds`, automatically proving `increasing`, `wfForm`, and settledness of `ab`.
-/
def mkLinearSolveGrid {Q : Question} {U : List (Nat × Nat)} (G : QuestionGrid Q U)
    (ab : Nat × Nat) (rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval : ∀ ρ : Env,
      evalForm ρ (subForm (Q.sizes.getD ab.1 .zero) (Q.sizes.getD ab.2 .zero)) =
        c * (ρ y : Int) + evalForm ρ rest)
    (h_unit : c = 1 ∨ c = -1)
    (hh : allNonnegForm (if c = 1 then negForm rest else rest))
    (newVars : List Nat) (U' : List (Nat × Nat))
    (h_rem : ∀ p ∈ U, p ∉ U' → p = ab)
    (lgb : ∀ x : Nat, LinearGridBounds Q y (if c = 1 then negForm rest else rest) U' x) :
    let h := if c = 1 then negForm rest else rest
    QuestionGrid (substPolyQuestion Q y h hh newVars) U' :=
  let h := if c = 1 then negForm rest else rest
  have h_isKnown : isKnown (substPolyAnswer y h Q.answer) = isKnown Q.answer := by
    cases Q.answer <;> rfl
  { lp := fun x =>
      { T := (lgb x).T
        M := (lgb x).M
        d := (lgb x).d
        E := (lgb x).E
        hM_pos := (lgb x).hM_pos
        h_domain_inc := fun g hg => by
          obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
          exact increasing_substPolyForm y h hh f ((G.lp 0).h_domain_inc f hf)
        h_sizes_inc := fun g hg => by
          obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
          exact increasing_substPolyForm y h hh f ((G.lp 0).h_sizes_inc f hf)
        h_claim_wf :=
          claimForms_substPolyAnswer_wf y h (wfForm_of_allNonneg hh) Q.answer (G.lp 0).h_claim_wf
        h_T_below := (lgb x).h_T_below
        h_T_domain := (lgb x).h_T_domain
        h_M_sizes := fun i hi => (lgb x).h_M_sizes i (by simpa [substPolyQuestion] using hi)
        h_M_claim := (lgb x).h_M_claim
        h_d_sizes := fun hk i hi =>
          (lgb x).h_d_sizes (h_isKnown ▸ hk) i (by simpa [substPolyQuestion] using hi)
        h_d_claim := (lgb x).h_d_claim
        unsettled := U'
        h_settled := fun p hp hp_not => by
          by_cases hpU : p ∈ U
          · have hpeq : p = ab := h_rem p hpU hp_not
            subst hpeq
            left
            intro τ
            show evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.1 .zero) =
              evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.2 .zero)
            rw [getD_map_substPolyForm, getD_map_substPolyForm]
            exact linearSolve_settles_pair (Q.sizes.getD p.1 .zero) (Q.sizes.getD p.2 .zero)
              rest y c h_no_mention h_eval h_unit hh τ
          · have hnot0 : p ∉ (G.lp 0).unsettled := by rwa [G.h_unsettled 0]
            cases (G.lp 0).h_settled p hp hnot0 with
            | inl hall =>
              left
              intro τ
              show evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.1 .zero) =
                evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.2 .zero)
              rw [getD_map_substPolyForm, getD_map_substPolyForm,
                evalForm_substPolyForm y h hh, evalForm_substPolyForm y h hh]
              exact hall (pullPolyEnv y h τ)
            | inr hne =>
              right
              intro τ
              show evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.1 .zero) ≠
                evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.2 .zero)
              rw [getD_map_substPolyForm, getD_map_substPolyForm,
                evalForm_substPolyForm y h hh, evalForm_substPolyForm y h hh]
              exact hne (pullPolyEnv y h τ)
        h_E_sum := (lgb x).h_E_sum }
    h_unsettled := fun _ => rfl }

/--
Numerical grid bounds `(T, M, d, E)` for a domain-guarded linear-substituted question
`substPolyQuestionDom Q y h newVars` (with `h` added to `domain`, matching `tests/deciding.py`).
-/
structure LinearDomGridBounds (Q : Question) (y : Nat) (h : PolyForm)
    (U' : List (Nat × Nat)) (x : Nat) where
  T : Nat
  M : Nat
  d : Nat
  E : Nat
  hM_pos : 0 < M
  h_T_below : ∀ bc ∈ Q.cmp.below,
    threshold ((Q.sizes.map (substPolyForm y h)).getD bc.1 .zero) bc.2 ≤ T
  h_T_domain : ∀ f ∈ h :: Q.domain.map (substPolyForm y h), threshold f 0 ≤ T
  h_M_sizes : ∀ i : Nat, i < Q.sizes.length →
    periodForm ((Q.sizes.map (substPolyForm y h)).getD i .zero) * Q.cmp.divisorOf i ∣ M
  h_M_claim : ∀ f ∈ claimForms (substPolyAnswer y h Q.answer), periodForm f ∣ M
  h_d_sizes : isKnown Q.answer = true → ∀ i : Nat, i < Q.sizes.length →
    degreeForm x ((Q.sizes.map (substPolyForm y h)).getD i .zero) ≤ d
  h_d_claim : ∀ f ∈ claimForms (substPolyAnswer y h Q.answer), degreeForm x f ≤ d
  h_E_sum : (U'.map (fun p =>
    degreeForm x (subForm ((Q.sizes.map (substPolyForm y h)).getD p.1 .zero)
      ((Q.sizes.map (substPolyForm y h)).getD p.2 .zero)))).sum ≤ E

/--
Constructs a child `QuestionGrid` for a domain-guarded linear `solve` step `y ↦ h` with arbitrary
`increasing h` (including negative constants such as `n = k - 1` or `k = n + m - 1`), mirroring
`tests/deciding.py:_collect` adding `h ≥ 0` to `domain` and checking `increasing` on substituted forms.
-/
def mkLinearSolveGrid_inc {Q : Question} {U : List (Nat × Nat)} (G : QuestionGrid Q U)
    (ab : Nat × Nat) (rest : PolyForm) (y : Nat) (c : Int)
    (h_no_mention : mentionsForm y rest = false)
    (h_eval_int : ∀ ρ : EnvInt,
      evalFormInt ρ (subForm (Q.sizes.getD ab.1 .zero) (Q.sizes.getD ab.2 .zero)) =
        c * ρ y + evalFormInt ρ rest)
    (h_unit : c = 1 ∨ c = -1)
    (hh_inc : increasing (if c = 1 then negForm rest else rest))
    (h_dom_inc_sub : ∀ f ∈ Q.domain,
      increasing (substPolyForm y (if c = 1 then negForm rest else rest) f))
    (h_sizes_inc_sub : ∀ f ∈ Q.sizes,
      increasing (substPolyForm y (if c = 1 then negForm rest else rest) f))
    (newVars : List Nat) (U' : List (Nat × Nat))
    (h_rem : ∀ p ∈ U, p ∉ U' → p = ab)
    (h_prev_settled : ∀ p ∈ Q.cmp.equal, p ∉ U →
      (∀ τ : Env,
        evalForm τ ((Q.sizes.map (substPolyForm y (if c = 1 then negForm rest else rest))).getD p.1 .zero) =
          evalForm τ ((Q.sizes.map (substPolyForm y (if c = 1 then negForm rest else rest))).getD p.2 .zero)) ∨
      (∀ τ : Env,
        evalForm τ ((Q.sizes.map (substPolyForm y (if c = 1 then negForm rest else rest))).getD p.1 .zero) ≠
          evalForm τ ((Q.sizes.map (substPolyForm y (if c = 1 then negForm rest else rest))).getD p.2 .zero)))
    (lgb : ∀ x : Nat, LinearDomGridBounds Q y (if c = 1 then negForm rest else rest) U' x) :
    let h := if c = 1 then negForm rest else rest
    QuestionGrid (substPolyQuestionDom Q y h newVars) U' :=
  let h := if c = 1 then negForm rest else rest
  have h_isKnown : isKnown (substPolyAnswer y h Q.answer) = isKnown Q.answer := by
    cases Q.answer <;> rfl
  { lp := fun x =>
      { T := (lgb x).T
        M := (lgb x).M
        d := (lgb x).d
        E := (lgb x).E
        hM_pos := (lgb x).hM_pos
        h_domain_inc := fun g hg => by
          cases List.mem_cons.mp hg with
          | inl hgh => subst hgh; exact hh_inc
          | inr hgm =>
            obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hgm
            exact h_dom_inc_sub f hf
        h_sizes_inc := fun g hg => by
          obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hg
          exact h_sizes_inc_sub f hf
        h_claim_wf :=
          claimForms_substPolyAnswer_wf y h (wfForm_of_increasing hh_inc) Q.answer (G.lp 0).h_claim_wf
        h_T_below := (lgb x).h_T_below
        h_T_domain := (lgb x).h_T_domain
        h_M_sizes := fun i hi => (lgb x).h_M_sizes i (by simpa [substPolyQuestionDom] using hi)
        h_M_claim := (lgb x).h_M_claim
        h_d_sizes := fun hk i hi =>
          (lgb x).h_d_sizes (h_isKnown ▸ hk) i (by simpa [substPolyQuestionDom] using hi)
        h_d_claim := (lgb x).h_d_claim
        unsettled := U'
        h_settled := fun p hp hp_not => by
          by_cases hpU : p ∈ U
          · have hpeq : p = ab := h_rem p hpU hp_not
            subst hpeq
            left
            intro τ
            show evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.1 .zero) =
              evalForm τ ((Q.sizes.map (substPolyForm y h)).getD p.2 .zero)
            rw [getD_map_substPolyForm, getD_map_substPolyForm]
            exact linearSolve_settles_pair_int (Q.sizes.getD p.1 .zero) (Q.sizes.getD p.2 .zero)
              rest y c h_no_mention h_eval_int h_unit τ
          · exact h_prev_settled p hp hpU
        h_E_sum := (lgb x).h_E_sum }
    h_unsettled := fun _ => rfl }

/-- Sequential composition of two disjoint Riesz substitutions preserves settledness of the first equality `(a1, b1)`. -/
theorem two_riesz_settles_first
    (sizes : List PolyForm) (a1 b1 : Nat)
    (xs1 ys1 xs2 ys2 : List Nat) (hnd1 : (xs1 ++ ys1).Nodup) (base1 base2 : Nat)
    (h_size_a1 : sizes.getD a1 .zero = prodVarsForm xs1)
    (h_size_b1 : sizes.getD b1 .zero = prodVarsForm ys1) (τ : Env) :
    let σ1 := rieszSubst xs1 ys1 base1
    let σ2 := rieszSubst xs2 ys2 base2
    evalForm τ (((sizes.map (substMonoForm σ1)).map (substMonoForm σ2)).getD a1 .zero) =
      evalForm τ (((sizes.map (substMonoForm σ1)).map (substMonoForm σ2)).getD b1 .zero) := by
  intro σ1 σ2
  have hσ2 := rieszSubst_validMono xs2 ys2 base2
  rw [getD_map_substMonoForm σ2, getD_map_substMonoForm σ2,
    evalForm_substMonoForm σ2 hσ2 τ, evalForm_substMonoForm σ2 hσ2 τ]
  exact riesz_settles_compared_pair sizes a1 b1 xs1 ys1 hnd1 base1 h_size_a1 h_size_b1 (pullEnv σ2 τ)

/-- Sequential composition of two disjoint Riesz substitutions settles the second equality `(a2, b2)`. -/
theorem two_riesz_settles_second
    (sizes : List PolyForm) (a2 b2 : Nat)
    (xs1 ys1 xs2 ys2 : List Nat) (hnd : ((xs1 ++ ys1) ++ (xs2 ++ ys2)).Nodup) (base1 base2 : Nat)
    (h_size_a2 : sizes.getD a2 .zero = prodVarsForm xs2)
    (h_size_b2 : sizes.getD b2 .zero = prodVarsForm ys2) (τ : Env) :
    let σ1 := rieszSubst xs1 ys1 base1
    let σ2 := rieszSubst xs2 ys2 base2
    evalForm τ (((sizes.map (substMonoForm σ1)).map (substMonoForm σ2)).getD a2 .zero) =
      evalForm τ (((sizes.map (substMonoForm σ1)).map (substMonoForm σ2)).getD b2 .zero) := by
  intro σ1 σ2
  have ⟨_, hnd2, hdisj12⟩ := nodup_append_elim hnd
  have hdisj_xs2 : ∀ v ∈ xs2, v ∉ xs1 ∧ v ∉ ys1 := by
    intro v hv
    constructor <;> intro hm
    · exact hdisj12 v (List.mem_append_left ys1 hm) (List.mem_append_left ys2 hv)
    · exact hdisj12 v (List.mem_append_right xs1 hm) (List.mem_append_left ys2 hv)
  have hdisj_ys2 : ∀ v ∈ ys2, v ∉ xs1 ∧ v ∉ ys1 := by
    intro v hv
    constructor <;> intro hm
    · exact hdisj12 v (List.mem_append_left ys1 hm) (List.mem_append_right xs2 hv)
    · exact hdisj12 v (List.mem_append_right xs1 hm) (List.mem_append_right xs2 hv)
  have ha2' : (sizes.map (substMonoForm σ1)).getD a2 .zero = prodVarsForm xs2 := by
    rw [getD_map_substMonoForm, h_size_a2]
    exact substMonoForm_prodVarsForm_disjoint xs1 ys1 xs2 base1 hdisj_xs2
  have hb2' : (sizes.map (substMonoForm σ1)).getD b2 .zero = prodVarsForm ys2 := by
    rw [getD_map_substMonoForm, h_size_b2]
    exact substMonoForm_prodVarsForm_disjoint xs1 ys1 ys2 base1 hdisj_ys2
  exact riesz_settles_compared_pair (sizes.map (substMonoForm σ1)) a2 b2 xs2 ys2 hnd2 base2
    ha2' hb2' τ

/-! ## Concrete Checked Examples -/

/-- Concrete repeated-variable quadratic example (reverse direction): `6 * 6 = 4 * 9` via `u = 2, v = 3, w = 1`. -/
example : 6 * 6 = 4 * 9 :=
  (hilbert_square_nat 6 4 9).mpr ⟨2, 3, 1, rfl, rfl, rfl⟩

/-- Concrete repeated-variable quadratic example (forward direction): `6 * 6 = 4 * 9` produces positive `(u, v, w)`. -/
example : ∃ u v w : Nat, 0 < u ∧ 0 < v ∧ 0 < w ∧ 6 = u * v * w ∧ 4 = u * u * w ∧ 9 = v * v * w :=
  (hilbert_square_pos (by decide) (by decide) (by decide)).mp rfl

/-- Concrete positive quadratic example with nontrivial common factor: `12 * 12 = 8 * 18` via `u = 2, v = 3, w = 2`. -/
example : 12 * 12 = 8 * 18 :=
  (hilbert_square_pos (by decide) (by decide) (by decide)).mpr
    ⟨2, 3, 2, by decide, by decide, by decide, rfl, rfl, rfl⟩

/-- Concrete `squareSubst` evaluation check (`u = 2, v = 3, w = 2` gives `12 * 12 = 8 * 18 = 144`). -/
example :
    let τ : Env := fun z => if z = 3 then 2 else if z = 4 then 3 else if z = 5 then 2 else 0
    evalForm τ (substMonoForm (squareSubst 0 1 2 3) (prodVarsForm [0, 0])) =
      evalForm τ (substMonoForm (squareSubst 0 1 2 3) (prodVarsForm [1, 2])) :=
  squareSubst_settles 0 1 2 3 (by decide) (by decide) (by decide) _

/-- Concrete zero quadratic example: `0 * 0 = 0 * 5` via `u = 0, v = 1, w = 5`. -/
example : 0 * 0 = 0 * 5 :=
  (hilbert_square_nat 0 0 5).mpr ⟨0, 1, 5, rfl, rfl, rfl⟩

/-- Concrete shared-factor cancellation example (forward direction): `5 * b = 5 * c → b = c`. -/
example (b c : Nat) (h : 5 * b = 5 * c) : b = c :=
  ((shared_factor_mul_cancel_iff 5 b c).mp h).resolve_left (by decide)

/-- Concrete shared-factor cancellation example (zero shared factor): `0 * 3 = 0 * 7` via `c = 0`. -/
example : listProd ([0] ++ [3]) = listProd ([0] ++ [7]) :=
  (shared_factor_cancel_iff [0] [3] [7]).mpr (Or.inl ⟨0, List.mem_cons_self _ _, rfl⟩)

/--
Concrete negative-constant linear `solve` example (`n + m = k + 1`, solved for `k := n + m - 1`):
`h = n + m - 1` is `increasing` (not `allNonnegForm`), settles `n + m = k + 1` at EVERY `τ : Env`
(including `τ(n) = τ(m) = 0`), and preserves `increasing` on linear forms such as `2 * k + 3`.
-/
example (τ : Env) :
    let s1 : PolyForm := .term (.cons (.var 0) .one) 1 (.term (.cons (.var 1) .one) 1 .zero)
    let s2 : PolyForm := .term (.cons (.var 2) .one) 1 (.term .one 1 .zero)
    let rest : PolyForm :=
      .term (.cons (.var 0) .one) 1 (.term (.cons (.var 1) .one) 1 (.term .one (-1) .zero))
    evalForm τ (substPolyForm 2 rest s1) = evalForm τ (substPolyForm 2 rest s2) ∧
    increasing (substPolyForm 2 rest (.term (.cons (.var 2) .one) 2 (.term .one 3 .zero))) := by
  let s1 : PolyForm := .term (.cons (.var 0) .one) 1 (.term (.cons (.var 1) .one) 1 .zero)
  let s2 : PolyForm := .term (.cons (.var 2) .one) 1 (.term .one 1 .zero)
  let rest : PolyForm :=
    .term (.cons (.var 0) .one) 1 (.term (.cons (.var 1) .one) 1 (.term .one (-1) .zero))
  constructor
  · have hset := linearSolve_settles_pair_int s1 s2 rest 2 (-1)
      (by decide)
      (fun ρ => by
        simp only [s1, s2, rest, subForm, subForm.append, negForm, evalFormInt, evalMonoInt, evalAtomInt]
        omega)
      (Or.inr rfl) τ
    simpa using hset
  · have hh_inc : increasing rest := ⟨by decide, trivial, trivial, ⟨by decide, trivial, trivial, trivial⟩⟩
    have hf_inc : increasing (.term (.cons (.var 2) .one) 2 (.term .one 3 .zero)) :=
      ⟨by decide, trivial, trivial, trivial⟩
    have hlin : linearInForm 2 (.term (.cons (.var 2) .one) 2 (.term .one 3 .zero)) :=
      ⟨Or.inr rfl, ⟨Or.inl rfl, trivial⟩⟩
    exact increasing_substPolyForm_linear 2 rest hh_inc _ hf_inc hlin

end ShaperulesProofs.RieszExtensions

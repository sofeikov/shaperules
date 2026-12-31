/-!
# Strided Layout Morphisms and Three-Phase View Factorization

Formalizes Section 2.1-2.3 of `docs/internals/graph-repair-design.md`:
- Affine coordinate map `phi o modes idx = o + sum_k idx[k] * modes[k].stride` on box `B(S)`.
- Unconditional split soundness for arbitrary signed strides `sigma : Int`.
- Permutation soundness (adjacent swaps and arbitrary list permutations).
- Unit-axis insertion and deletion soundness for arbitrary strides.
- Full iff Coalescence Lemma (both fixed-stride `sigma_v` and existential merged stride).
- Three-Phase commutation laws: unit axes commute out, splits commute left past permutations,
  and common refinement preserves `phi` with equal or weaker coalescence requirements.
-/

namespace ShaperulesProofs.ViewFactorization

/-- A layout mode `(dim, stride)` with non-negative dimension and signed stride. -/
abbrev Mode := Nat × Int

/-- Box membership: `idx` has the same length as `modes` and each coordinate is in `[0, dim)`. -/
def inBox : List Mode → List Nat → Prop
  | [], [] => True
  | (d, _) :: ms, x :: xs => x < d ∧ inBox ms xs
  | _, _ => False

/-- Whether any mode in `modes` has dimension `0` (making the box empty). -/
def hasZeroDim (modes : List Mode) : Prop :=
  ∃ m ∈ modes, m.1 = 0

/-- Volume (element count) of a mode list; empty list has volume `1`. -/
def vol : List Mode → Nat
  | [] => 1
  | (d, _) :: ms => d * vol ms

/-- Linear combination of indices and strides (without offset). -/
def addrDot : List Mode → List Nat → Int
  | (_, s) :: ms, x :: xs => (x : Int) * s + addrDot ms xs
  | _, _ => 0

/-- Affine coordinate map `phi_L(x) = o + sum_k x_k * sigma_k`. -/
def phi (offset : Int) (modes : List Mode) (idx : List Nat) : Int :=
  offset + addrDot modes idx

/-! ## Basic box, volume, and affine map lemmas -/

theorem vol_append (a b : List Mode) : vol (a ++ b) = vol a * vol b := by
  induction a with
  | nil => simp [vol]
  | cons m ms ih =>
    cases m
    simp [vol, ih, Nat.mul_assoc]

theorem inBox_length {modes : List Mode} {idx : List Nat} (h : inBox modes idx) :
    idx.length = modes.length := by
  induction modes generalizing idx with
  | nil =>
    cases idx with
    | nil => rfl
    | cons _ _ => exact h.elim
  | cons m ms ih =>
    cases m
    cases idx with
    | nil => exact h.elim
    | cons x xs =>
      simp [inBox] at h
      simp [ih h.2]

theorem inBox_append {m1 m2 : List Mode} {x1 x2 : List Nat}
    (h1 : inBox m1 x1) (h2 : inBox m2 x2) :
    inBox (m1 ++ m2) (x1 ++ x2) := by
  induction m1 generalizing x1 with
  | nil =>
    cases x1 with
    | nil => simpa using h2
    | cons _ _ => exact h1.elim
  | cons m ms ih =>
    cases m
    cases x1 with
    | nil => exact h1.elim
    | cons x xs =>
      exact ⟨h1.1, ih h1.2⟩

theorem addrDot_append {m1 m2 : List Mode} {x1 x2 : List Nat}
    (hlen : x1.length = m1.length) :
    addrDot (m1 ++ m2) (x1 ++ x2) = addrDot m1 x1 + addrDot m2 x2 := by
  induction m1 generalizing x1 with
  | nil =>
    cases x1 with
    | nil => simp [addrDot]
    | cons _ _ => simp at hlen
  | cons m ms ih =>
    cases m
    cases x1 with
    | nil => simp at hlen
    | cons x xs =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      simp [addrDot, ih hlen, Int.add_assoc]

theorem phi_append_middle (o : Int) (pre mid suf : List Mode) (xp xm xs : List Nat)
    (hp : inBox pre xp) (hm : inBox mid xm) :
    phi o (pre ++ mid ++ suf) (xp ++ xm ++ xs) =
      o + addrDot pre xp + addrDot mid xm + addrDot suf xs := by
  have hlp := inBox_length hp
  have hlm := inBox_length hm
  have hlp_m : (xp ++ xm).length = (pre ++ mid).length := by
    simp [hlp, hlm]
  simp only [phi, List.append_assoc]
  rw [addrDot_append hlp, addrDot_append hlm]
  omega

theorem hasZeroDim_append (a b : List Mode) :
    hasZeroDim (a ++ b) ↔ hasZeroDim a ∨ hasZeroDim b := by
  unfold hasZeroDim
  constructor
  · rintro ⟨m, hm, hz⟩
    rw [List.mem_append] at hm
    cases hm with
    | inl ha => exact Or.inl ⟨m, ha, hz⟩
    | inr hb => exact Or.inr ⟨m, hb, hz⟩
  · rintro (⟨m, ha, hz⟩ | ⟨m, hb, hz⟩)
    · exact ⟨m, List.mem_append_left b ha, hz⟩
    · exact ⟨m, List.mem_append_right a hb, hz⟩

theorem box_nonempty_of_no_zero {modes : List Mode} (h : ¬ hasZeroDim modes) :
    ∃ idx, inBox modes idx := by
  induction modes with
  | nil => exact ⟨[], trivial⟩
  | cons m ms ih =>
    cases m with
    | mk d s =>
      have hd : d ≠ 0 := fun hz => h ⟨(d, s), List.mem_cons_self _ _, hz⟩
      have hms : ¬ hasZeroDim ms := fun ⟨m', hm', hz⟩ =>
        h ⟨m', List.mem_cons_of_mem _ hm', hz⟩
      obtain ⟨xs, hxs⟩ := ih hms
      exact ⟨0 :: xs, Nat.pos_of_ne_zero hd, hxs⟩

theorem no_zero_of_box_nonempty {modes : List Mode} {idx : List Nat} (h : inBox modes idx) :
    ¬ hasZeroDim modes := by
  induction modes generalizing idx with
  | nil =>
    rintro ⟨_, hm, _⟩
    exact List.not_mem_nil _ hm
  | cons m ms ih =>
    cases m with
    | mk d s =>
      cases idx with
      | nil => exact h.elim
      | cons x xs =>
        rintro ⟨m', hm', hz⟩
        cases List.mem_cons.mp hm' with
        | inl heq =>
          subst heq
          have : x < 0 := hz ▸ h.1
          omega
        | inr htail =>
          exact ih h.2 ⟨m', htail, hz⟩

theorem box_nonempty_iff_no_zero (modes : List Mode) :
    (∃ idx, inBox modes idx) ↔ ¬ hasZeroDim modes :=
  ⟨fun ⟨_, h⟩ => no_zero_of_box_nonempty h, box_nonempty_of_no_zero⟩

/-! ## Elementary View Morphisms (§2.1) -/

/-! ### 1. Split (mode refinement) -/

/-- Index bijection for splitting `(a * b)` into `(a, b)`: forward map `x ↦ (x / b, x % b)`. -/
theorem split_idx_bounds {a b x : Nat} (hx : x < a * b) :
    x / b < a ∧ x % b < b := by
  have hb : 0 < b := by
    cases b with
    | zero => simp at hx
    | succ n => omega
  exact ⟨Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm]), Nat.mod_lt x hb⟩

/-- Inverse map `(q, r) ↦ q * b + r` lands in `[0, a * b)`. -/
theorem split_inv_bounds {a b q r : Nat} (hq : q < a) (hr : r < b) :
    q * b + r < a * b := by
  have h1 : q * b + r < q * b + b := Nat.add_lt_add_left hr _
  have h2 : q * b + b = (q + 1) * b := by rw [Nat.succ_mul]
  have h3 : (q + 1) * b ≤ a * b := Nat.mul_le_mul_right b hq
  omega

/-- Round-trip identity `x / b * b + x % b = x`. -/
theorem split_roundtrip_fwd {a b x : Nat} (_hx : x < a * b) :
    (x / b) * b + (x % b) = x := by
  have h := Nat.div_add_mod x b
  rw [Nat.mul_comm] at h
  exact h

/-- Round-trip identity for `(q, r) ↦ q * b + r ↦ (q, r)`. -/
theorem split_roundtrip_inv {b q r : Nat} (hr : r < b) :
    (q * b + r) / b = q ∧ (q * b + r) % b = r := by
  have hb : 0 < b := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  constructor
  · rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt hr, Nat.zero_add]
  · rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]

/-- Split preserves volume unconditionally. -/
theorem split_preserves_vol (pre suf : List Mode) (a b : Nat) (s : Int) :
    vol (pre ++ [(a, (b : Int) * s), (b, s)] ++ suf) =
      vol (pre ++ [(a * b, s)] ++ suf) := by
  simp [vol_append, vol, Nat.mul_assoc]

/-- Split unconditionally preserves `phi` for ANY signed stride `s : Int` (including 0 or negative). -/
theorem split_preserves_phi (o : Int) (pre suf : List Mode) (a b : Nat) (s : Int)
    (xp xs : List Nat) (x : Nat)
    (hp : inBox pre xp) (hx : x < a * b) :
    phi o (pre ++ [(a, (b : Int) * s), (b, s)] ++ suf) (xp ++ [x / b, x % b] ++ xs) =
      phi o (pre ++ [(a * b, s)] ++ suf) (xp ++ [x] ++ xs) := by
  have ⟨hq, hr⟩ := split_idx_bounds hx
  have hmid1 : inBox [(a, (b : Int) * s), (b, s)] [x / b, x % b] := ⟨hq, hr, trivial⟩
  have hmid2 : inBox [(a * b, s)] [x] := ⟨hx, trivial⟩
  rw [phi_append_middle o pre [(a, (b : Int) * s), (b, s)] suf xp [x / b, x % b] xs hp hmid1]
  rw [phi_append_middle o pre [(a * b, s)] suf xp [x] xs hp hmid2]
  have hdecomp : ((x / b : Nat) : Int) * ((b : Int) * s) + ((x % b : Nat) : Int) * s =
      (x : Int) * s := by
    have hnat : ((x / b * b + x % b : Nat) : Int) = (x : Int) := by
      exact congrArg (Int.ofNat) (split_roundtrip_fwd hx)
    rw [Int.natCast_add, Int.natCast_mul] at hnat
    calc
      ((x / b : Nat) : Int) * ((b : Int) * s) + ((x % b : Nat) : Int) * s
          = (((x / b : Nat) : Int) * (b : Int) + ((x % b : Nat) : Int)) * s := by
              rw [Int.add_mul, Int.mul_assoc]
      _ = (x : Int) * s := by rw [hnat]
  simp only [addrDot, Int.add_zero]
  omega

/-- Reverse split direction: `(q, r) ↦ q * b + r` preserves `phi` unconditionally. -/
theorem split_inv_preserves_phi (o : Int) (pre suf : List Mode) (a b : Nat) (s : Int)
    (xp xs : List Nat) (q r : Nat)
    (hp : inBox pre xp) (hq : q < a) (hr : r < b) :
    phi o (pre ++ [(a * b, s)] ++ suf) (xp ++ [q * b + r] ++ xs) =
      phi o (pre ++ [(a, (b : Int) * s), (b, s)] ++ suf) (xp ++ [q, r] ++ xs) := by
  have hx := split_inv_bounds hq hr
  have ⟨hdiv, hmod⟩ := split_roundtrip_inv (q := q) hr
  have h := split_preserves_phi o pre suf a b s xp xs (q * b + r) hp hx
  rw [hdiv, hmod] at h
  exact h.symm

/-! ### 2. Permute -/

/-- Swapping two adjacent modes preserves `phi` when their index coordinates swap too. -/
theorem swap_adjacent_preserves_phi (o : Int) (pre suf : List Mode)
    (d1 d2 : Nat) (s1 s2 : Int) (xp xs : List Nat) (x1 x2 : Nat)
    (hp : inBox pre xp) (hx1 : x1 < d1) (hx2 : x2 < d2) :
    phi o (pre ++ [(d2, s2), (d1, s1)] ++ suf) (xp ++ [x2, x1] ++ xs) =
      phi o (pre ++ [(d1, s1), (d2, s2)] ++ suf) (xp ++ [x1, x2] ++ xs) := by
  have hmid1 : inBox [(d2, s2), (d1, s1)] [x2, x1] := ⟨hx2, hx1, trivial⟩
  have hmid2 : inBox [(d1, s1), (d2, s2)] [x1, x2] := ⟨hx1, hx2, trivial⟩
  rw [phi_append_middle o pre [(d2, s2), (d1, s1)] suf xp [x2, x1] xs hp hmid1]
  rw [phi_append_middle o pre [(d1, s1), (d2, s2)] suf xp [x1, x2] xs hp hmid2]
  simp only [addrDot, Int.add_zero]
  omega

/-- Adjacent swap preserves volume. -/
theorem swap_adjacent_preserves_vol (pre suf : List Mode) (d1 d2 : Nat) (s1 s2 : Int) :
    vol (pre ++ [(d2, s2), (d1, s1)] ++ suf) =
      vol (pre ++ [(d1, s1), (d2, s2)] ++ suf) := by
  simp [vol_append, vol, Nat.mul_left_comm]

/-- Any list permutation of modes preserves volume. -/
theorem perm_preserves_vol {m1 m2 : List Mode} (hperm : m1.Perm m2) :
    vol m1 = vol m2 := by
  induction hperm with
  | nil => rfl
  | cons m _ ih =>
    cases m
    simp [vol, ih]
  | swap m1 m2 ms =>
    cases m1; cases m2
    simp [vol, Nat.mul_left_comm]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- A list permutation of modes keeps the set of addresses: every address reached from one box is
reached from the other. The statement gives no bijection between the boxes. -/
theorem perm_preserves_phi_image {m1 m2 : List Mode} (hperm : m1.Perm m2) (o : Int) :
    (∀ x1, inBox m1 x1 → ∃ x2, inBox m2 x2 ∧ phi o m2 x2 = phi o m1 x1) ∧
    (∀ x2, inBox m2 x2 → ∃ x1, inBox m1 x1 ∧ phi o m1 x1 = phi o m2 x2) := by
  induction hperm with
  | nil =>
    exact ⟨fun x hx => ⟨x, hx, rfl⟩, fun x hx => ⟨x, hx, rfl⟩⟩
  | cons m _ ih =>
    cases m with
    | mk d s =>
      constructor
      · intro x1 hx1
        cases x1 with
        | nil => exact hx1.elim
        | cons a as =>
          obtain ⟨bs, hbs, hphi⟩ := ih.1 as hx1.2
          refine ⟨a :: bs, ⟨hx1.1, hbs⟩, ?_⟩
          simp only [phi, addrDot] at hphi ⊢
          omega
      · intro x2 hx2
        cases x2 with
        | nil => exact hx2.elim
        | cons a as =>
          obtain ⟨bs, hbs, hphi⟩ := ih.2 as hx2.2
          refine ⟨a :: bs, ⟨hx2.1, hbs⟩, ?_⟩
          simp only [phi, addrDot] at hphi ⊢
          omega
  | swap m1 m2 ms =>
    cases m1 with
    | mk d1 s1 =>
      cases m2 with
      | mk d2 s2 =>
        constructor
        · intro x hx
          cases x with
          | nil => exact hx.elim
          | cons a rest =>
            cases rest with
            | nil => exact hx.2.elim
            | cons b cs =>
              refine ⟨b :: a :: cs, ⟨hx.2.1, hx.1, hx.2.2⟩, ?_⟩
              simp only [phi, addrDot]
              omega
        · intro x hx
          cases x with
          | nil => exact hx.elim
          | cons b rest =>
            cases rest with
            | nil => exact hx.2.elim
            | cons a cs =>
              refine ⟨a :: b :: cs, ⟨hx.2.1, hx.1, hx.2.2⟩, ?_⟩
              simp only [phi, addrDot]
              omega
  | trans _ _ ih1 ih2 =>
    constructor
    · intro x1 hx1
      obtain ⟨x2, hx2, hp1⟩ := ih1.1 x1 hx1
      obtain ⟨x3, hx3, hp2⟩ := ih2.1 x2 hx2
      exact ⟨x3, hx3, hp2.trans hp1⟩
    · intro x3 hx3
      obtain ⟨x2, hx2, hp2⟩ := ih2.2 x3 hx3
      obtain ⟨x1, hx1, hp1⟩ := ih1.2 x2 hx2
      exact ⟨x1, hx1, hp1.trans hp2⟩

/-! ### 3. Unit-axis insertion and deletion -/

/-- Inserting a size-1 mode with ANY stride `s` preserves `phi` identically. -/
theorem insert_unit_preserves_phi (o : Int) (pre suf : List Mode) (s : Int)
    (xp xs : List Nat) (hp : inBox pre xp) :
    phi o (pre ++ [(1, s)] ++ suf) (xp ++ [0] ++ xs) =
      phi o (pre ++ suf) (xp ++ xs) := by
  have hmid : inBox [(1, s)] [0] := ⟨by omega, trivial⟩
  rw [phi_append_middle o pre [(1, s)] suf xp [0] xs hp hmid]
  simp only [phi, addrDot, Int.natCast_zero, Int.zero_mul, Int.zero_add, Int.add_zero]
  rw [addrDot_append (inBox_length hp)]
  omega

/-- Deleting a size-1 mode (with ANY stride `s`) preserves `phi` identically on `B(S)`. -/
theorem delete_unit_preserves_phi (o : Int) (pre suf : List Mode) (s : Int)
    (xp xs : List Nat) (u : Nat) (hp : inBox pre xp) (hu : u < 1) :
    phi o (pre ++ suf) (xp ++ xs) =
      phi o (pre ++ [(1, s)] ++ suf) (xp ++ [u] ++ xs) := by
  have hu0 : u = 0 := by omega
  subst hu0
  exact (insert_unit_preserves_phi o pre suf s xp xs hp).symm

/-- Inserting or deleting a size-1 mode preserves volume. -/
theorem unit_preserves_vol (pre suf : List Mode) (s : Int) :
    vol (pre ++ [(1, s)] ++ suf) = vol (pre ++ suf) := by
  simp [vol_append, vol]

/-! ### 4. Merge / Coalescence Lemma (§2.1.4) -/

/-- The coalescence condition `C(u, v)` from Section 2.1.4. -/
def coalesceCond (pre suf : List Mode) (du : Nat) (su : Int) (dv : Nat) (sv : Int) : Prop :=
  su = (dv : Int) * sv ∨ du ≤ 1 ∨ dv ≤ 1 ∨ hasZeroDim (pre ++ [(du, su), (dv, sv)] ++ suf)

/-- Fixed-stride coalescence condition (when the merged mode always carries `sv`). -/
def coalesceCondFixed (pre suf : List Mode) (du : Nat) (su : Int) (dv : Nat) (sv : Int) : Prop :=
  su = (dv : Int) * sv ∨ du ≤ 1 ∨ hasZeroDim (pre ++ [(du, su), (dv, sv)] ++ suf)

/-- Row-major merge index `(x_u, x_v) ↦ x_u * d_v + x_v` stays in `[0, d_u * d_v)`. -/
theorem merge_idx_bounds {du dv xu xv : Nat} (hu : xu < du) (hv : xv < dv) :
    xu * dv + xv < du * dv :=
  split_inv_bounds hu hv

/--
Coalescence Lemma (fixed merged stride `sv`):
merging `(du, su), (dv, sv)` into `(du * dv, sv)` preserves `phi` on `B(S)`
if and only if `su = dv * sv ∨ du ≤ 1 ∨ hasZeroDim S`.
Note: when `dv = 1` and `du ≥ 2`, keeping `sv` instead of `su` fails when `su ≠ sv`;
see `coalescence_iff` below for the existential merged stride matching Section 2.1.4.
-/
theorem coalescence_fixed_stride_iff (o : Int) (pre suf : List Mode)
    (du : Nat) (su : Int) (dv : Nat) (sv : Int) :
    (∀ xp xu xv xs,
      inBox pre xp → xu < du → xv < dv → inBox suf xs →
      phi o (pre ++ [(du, su), (dv, sv)] ++ suf) (xp ++ [xu, xv] ++ xs) =
        phi o (pre ++ [(du * dv, sv)] ++ suf) (xp ++ [xu * dv + xv] ++ xs))
    ↔ coalesceCondFixed pre suf du su dv sv := by
  constructor
  · intro hall
    by_cases hzero : hasZeroDim (pre ++ [(du, su), (dv, sv)] ++ suf)
    · exact Or.inr (Or.inr hzero)
    by_cases hdu : du ≤ 1
    · exact Or.inr (Or.inl hdu)
    left
    have hpre0 : ¬ hasZeroDim pre := fun hz => hzero <| by
      rw [hasZeroDim_append, hasZeroDim_append]; exact Or.inl (Or.inl hz)
    have hsuf0 : ¬ hasZeroDim suf := fun hz => hzero <| by
      rw [hasZeroDim_append, hasZeroDim_append]; exact Or.inr hz
    have hdv0 : dv ≠ 0 := fun hz => hzero <| by
      rw [hasZeroDim_append, hasZeroDim_append]
      exact Or.inl (Or.inr ⟨(dv, sv), by simp, hz⟩)
    obtain ⟨xp, hxp⟩ := box_nonempty_of_no_zero hpre0
    obtain ⟨xs, hxs⟩ := box_nonempty_of_no_zero hsuf0
    have h1 : 1 < du := by omega
    have h0 : 0 < dv := Nat.pos_of_ne_zero hdv0
    have heq := hall xp 1 0 xs hxp h1 h0 hxs
    have hmid1 : inBox [(du, su), (dv, sv)] [1, 0] := ⟨h1, h0, trivial⟩
    have hmid2 : inBox [(du * dv, sv)] [1 * dv + 0] := ⟨split_inv_bounds h1 h0, trivial⟩
    rw [phi_append_middle o pre [(du, su), (dv, sv)] suf xp [1, 0] xs hxp hmid1] at heq
    rw [phi_append_middle o pre [(du * dv, sv)] suf xp [1 * dv + 0] xs hxp hmid2] at heq
    simp only [addrDot, Int.add_zero, Int.natCast_zero, Int.zero_mul, Int.natCast_one,
      Int.one_mul, Nat.one_mul, Nat.add_zero] at heq
    omega
  · intro hcond xp xu xv xs hxp hxu hxv hxs
    cases hcond with
    | inl hstride =>
      have hmid1 : inBox [(du, su), (dv, sv)] [xu, xv] := ⟨hxu, hxv, trivial⟩
      have hmid2 : inBox [(du * dv, sv)] [xu * dv + xv] := ⟨split_inv_bounds hxu hxv, trivial⟩
      rw [phi_append_middle o pre [(du, su), (dv, sv)] suf xp [xu, xv] xs hxp hmid1]
      rw [phi_append_middle o pre [(du * dv, sv)] suf xp [xu * dv + xv] xs hxp hmid2]
      have hmul : (xu : Int) * su + (xv : Int) * sv = ((xu * dv + xv : Nat) : Int) * sv := by
        rw [hstride, Int.natCast_add, Int.natCast_mul, Int.add_mul, Int.mul_assoc]
      simp only [addrDot, Int.add_zero]
      omega
    | inr hrest =>
      cases hrest with
      | inl hdu1 =>
        have hxu0 : xu = 0 := by omega
        subst hxu0
        have hmid1 : inBox [(du, su), (dv, sv)] [0, xv] := ⟨hxu, hxv, trivial⟩
        have hmid2 : inBox [(du * dv, sv)] [0 * dv + xv] := ⟨split_inv_bounds hxu hxv, trivial⟩
        rw [phi_append_middle o pre [(du, su), (dv, sv)] suf xp [0, xv] xs hxp hmid1]
        rw [phi_append_middle o pre [(du * dv, sv)] suf xp [0 * dv + xv] xs hxp hmid2]
        simp only [addrDot, Int.add_zero, Int.natCast_zero, Int.zero_mul, Int.zero_add,
          Nat.zero_mul, Nat.zero_add]
      | inr hzero =>
        have hbox : inBox (pre ++ [(du, su), (dv, sv)] ++ suf) (xp ++ [xu, xv] ++ xs) :=
          inBox_append (inBox_append hxp ⟨hxu, hxv, trivial⟩) hxs
        exact (no_zero_of_box_nonempty hbox hzero).elim

/--
Coalescence Lemma (exact Section 2.1.4 iff):
there exists a merged stride `sm` such that replacing `(du, su), (dv, sv)` with `(du * dv, sm)`
preserves `phi` on `B(S)` if and only if
`su = dv * sv ∨ du ≤ 1 ∨ dv ≤ 1 ∨ hasZeroDim S`.
-/
theorem coalescence_iff (o : Int) (pre suf : List Mode)
    (du : Nat) (su : Int) (dv : Nat) (sv : Int) :
    (∃ sm : Int, ∀ xp xu xv xs,
      inBox pre xp → xu < du → xv < dv → inBox suf xs →
      phi o (pre ++ [(du, su), (dv, sv)] ++ suf) (xp ++ [xu, xv] ++ xs) =
        phi o (pre ++ [(du * dv, sm)] ++ suf) (xp ++ [xu * dv + xv] ++ xs))
    ↔ coalesceCond pre suf du su dv sv := by
  constructor
  · rintro ⟨sm, hall⟩
    by_cases hzero : hasZeroDim (pre ++ [(du, su), (dv, sv)] ++ suf)
    · exact Or.inr (Or.inr (Or.inr hzero))
    by_cases hdu : du ≤ 1
    · exact Or.inr (Or.inl hdu)
    by_cases hdv : dv ≤ 1
    · exact Or.inr (Or.inr (Or.inl hdv))
    left
    have hpre0 : ¬ hasZeroDim pre := fun hz => hzero <| by
      rw [hasZeroDim_append, hasZeroDim_append]; exact Or.inl (Or.inl hz)
    have hsuf0 : ¬ hasZeroDim suf := fun hz => hzero <| by
      rw [hasZeroDim_append, hasZeroDim_append]; exact Or.inr hz
    obtain ⟨xp, hxp⟩ := box_nonempty_of_no_zero hpre0
    obtain ⟨xs, hxs⟩ := box_nonempty_of_no_zero hsuf0
    have hdu1 : 1 < du := by omega
    have hdu0 : 0 < du := by omega
    have hdv1 : 1 < dv := by omega
    have hdv0 : 0 < dv := by omega
    -- At (xu, xv) = (0, 1), derive sv = sm.
    have heq_v := hall xp 0 1 xs hxp hdu0 hdv1 hxs
    have hm1 : inBox [(du, su), (dv, sv)] [0, 1] := ⟨hdu0, hdv1, trivial⟩
    have hm2 : inBox [(du * dv, sm)] [0 * dv + 1] := ⟨split_inv_bounds hdu0 hdv1, trivial⟩
    rw [phi_append_middle o pre [(du, su), (dv, sv)] suf xp [0, 1] xs hxp hm1] at heq_v
    rw [phi_append_middle o pre [(du * dv, sm)] suf xp [0 * dv + 1] xs hxp hm2] at heq_v
    simp only [addrDot, Int.add_zero, Int.natCast_zero, Int.zero_mul, Int.zero_add,
      Int.natCast_one, Int.one_mul, Nat.zero_mul, Nat.zero_add] at heq_v
    have hsm : sm = sv := by omega
    -- At (xu, xv) = (1, 0), derive su = dv * sm = dv * sv.
    have heq_u := hall xp 1 0 xs hxp hdu1 hdv0 hxs
    have hn1 : inBox [(du, su), (dv, sv)] [1, 0] := ⟨hdu1, hdv0, trivial⟩
    have hn2 : inBox [(du * dv, sm)] [1 * dv + 0] := ⟨split_inv_bounds hdu1 hdv0, trivial⟩
    rw [phi_append_middle o pre [(du, su), (dv, sv)] suf xp [1, 0] xs hxp hn1] at heq_u
    rw [phi_append_middle o pre [(du * dv, sm)] suf xp [1 * dv + 0] xs hxp hn2] at heq_u
    simp only [addrDot, Int.add_zero, Int.natCast_zero, Int.zero_mul,
      Int.natCast_one, Int.one_mul, Nat.one_mul, Nat.add_zero] at heq_u
    rw [hsm] at heq_u
    omega
  · intro hcond
    cases hcond with
    | inl hstride =>
      refine ⟨sv, (coalescence_fixed_stride_iff o pre suf du su dv sv).mpr (Or.inl hstride)⟩
    | inr h1 =>
      cases h1 with
      | inl hdu1 =>
        refine ⟨sv, (coalescence_fixed_stride_iff o pre suf du su dv sv).mpr (Or.inr (Or.inl hdu1))⟩
      | inr h2 =>
        cases h2 with
        | inl hdv1 =>
          refine ⟨su, ?_⟩
          intro xp xu xv xs hxp hxu hxv hxs
          have hdv_eq : dv = 1 := by omega
          subst hdv_eq
          have hxv0 : xv = 0 := by omega
          subst hxv0
          have hm1 : inBox [(du, su), (1, sv)] [xu, 0] := ⟨hxu, hxv, trivial⟩
          have hm2 : inBox [(du * 1, su)] [xu * 1 + 0] := ⟨split_inv_bounds hxu hxv, trivial⟩
          rw [phi_append_middle o pre [(du, su), (1, sv)] suf xp [xu, 0] xs hxp hm1]
          rw [phi_append_middle o pre [(du * 1, su)] suf xp [xu * 1 + 0] xs hxp hm2]
          simp only [addrDot, Int.add_zero, Int.natCast_zero, Int.zero_mul, Nat.mul_one, Nat.add_zero]
        | inr hzero =>
          refine ⟨sv, (coalescence_fixed_stride_iff o pre suf du su dv sv).mpr (Or.inr (Or.inr hzero))⟩

/-- Merge preserves volume unconditionally. -/
theorem merge_preserves_vol (pre suf : List Mode) (du dv : Nat) (su sv sm : Int) :
    vol (pre ++ [(du * dv, sm)] ++ suf) = vol (pre ++ [(du, su), (dv, sv)] ++ suf) := by
  simp [vol_append, vol, Nat.mul_assoc]

/-! ## Three-Phase Commutation Laws (§2.3) -/

/-! ### Law 1: Unit axes commute out -/

/-- Deleting a size-1 mode in `pre` commutes left past splitting `(a * b, s)` in `mid`. -/
theorem unit_delete_commutes_split_right (pre mid suf : List Mode)
    (su : Int) (a b : Nat) (s : Int) :
    (pre ++ [(1, su)] ++ mid ++ [(a, (b : Int) * s), (b, s)] ++ suf).eraseIdx pre.length =
      pre ++ mid ++ [(a, (b : Int) * s), (b, s)] ++ suf := by
  have h1 : ∀ (l1 : List Mode) (u : Mode) (l2 : List Mode),
      (l1 ++ (u :: l2)).eraseIdx l1.length = l1 ++ l2 := by
    intro l1 u l2
    induction l1 with
    | nil => rfl
    | cons p ps ih => simp [List.eraseIdx_cons_succ, ih]
  simpa [List.append_assoc] using h1 pre (1, su) (mid ++ [(a, (b : Int) * s), (b, s)] ++ suf)

/-- Deleting a size-1 mode in `suf` commutes left past splitting `(a * b, s)` in `pre`. -/
theorem unit_delete_commutes_split_left (pre mid suf : List Mode)
    (su : Int) (a b : Nat) (s : Int) :
    (pre ++ [(a, (b : Int) * s), (b, s)] ++ mid ++ [(1, su)] ++ suf).eraseIdx
        (pre.length + 2 + mid.length) =
      pre ++ [(a, (b : Int) * s), (b, s)] ++ mid ++ suf := by
  have hlen : (pre ++ [(a, (b : Int) * s), (b, s)] ++ mid).length =
      pre.length + 2 + mid.length := by
    simp; omega
  rw [← hlen]
  have h1 : ∀ (l1 : List Mode) (u : Mode) (l2 : List Mode),
      (l1 ++ (u :: l2)).eraseIdx l1.length = l1 ++ l2 := by
    intro l1 u l2
    induction l1 with
    | nil => rfl
    | cons p ps ih => simp [List.eraseIdx_cons_succ, ih]
  simpa [List.append_assoc] using h1 (pre ++ [(a, (b : Int) * s), (b, s)] ++ mid) (1, su) suf

/-- Deleting a unit mode commutes with any list permutation of modes. -/
theorem unit_delete_commutes_perm {m1 m2 : List Mode} (u : Mode) (hperm : m1.Perm m2) :
    (@List.erase Mode instBEqOfDecidableEq m1 u).Perm (@List.erase Mode instBEqOfDecidableEq m2 u) :=
  List.Perm.erase u hperm

/-- A unit mode commutes past any adjacent mode preserving `phi`. -/
theorem unit_commutes_adjacent_swap (o : Int) (pre suf : List Mode)
    (d : Nat) (s su : Int) (xp xs : List Nat) (x u : Nat)
    (hp : inBox pre xp) (hx : x < d) (hu : u < 1) :
    phi o (pre ++ [(d, s), (1, su)] ++ suf) (xp ++ [x, u] ++ xs) =
      phi o (pre ++ [(1, su), (d, s)] ++ suf) (xp ++ [u, x] ++ xs) :=
  swap_adjacent_preserves_phi o pre suf 1 d su s xp xs u x hp hu hx

/-- Merging a unit mode `(1, su)` on the left with `(d, s)` yields `(d, s)` and preserves `phi`. -/
theorem merge_unit_left_eq_delete (o : Int) (pre suf : List Mode)
    (d : Nat) (s su : Int) (xp xs : List Nat) (u x : Nat)
    (hp : inBox pre xp) (hu : u < 1) (hx : x < d) (hs : inBox suf xs) :
    phi o (pre ++ [(1 * d, s)] ++ suf) (xp ++ [u * d + x] ++ xs) =
      phi o (pre ++ [(1, su), (d, s)] ++ suf) (xp ++ [u, x] ++ xs) :=
  ((coalescence_fixed_stride_iff o pre suf 1 su d s).mpr (Or.inr (Or.inl (Nat.le_refl 1)))
    xp u x xs hp hu hx hs).symm

/-- Merging `(d, s)` with a unit mode `(1, su)` on the right yields `(d, s)` and preserves `phi`. -/
theorem merge_unit_right_eq_delete (o : Int) (pre suf : List Mode)
    (d : Nat) (s su : Int) (xp xs : List Nat) (x u : Nat)
    (hp : inBox pre xp) (hx : x < d) (hu : u < 1) :
    phi o (pre ++ [(d * 1, s)] ++ suf) (xp ++ [x * 1 + u] ++ xs) =
      phi o (pre ++ [(d, s), (1, su)] ++ suf) (xp ++ [x, u] ++ xs) := by
  have hu0 : u = 0 := by omega
  subst hu0
  have hm1 : inBox [(d * 1, s)] [x * 1 + 0] := ⟨by omega, trivial⟩
  have hm2 : inBox [(d, s), (1, su)] [x, 0] := ⟨hx, hu, trivial⟩
  rw [phi_append_middle o pre [(d * 1, s)] suf xp [x * 1 + 0] xs hp hm1]
  rw [phi_append_middle o pre [(d, s), (1, su)] suf xp [x, 0] xs hp hm2]
  simp [addrDot]

/-- Inserting `(1, 0)` commutes right past adjacent swaps while preserving `phi`. -/
theorem insert_unit_commutes_right_swap (o : Int) (pre suf : List Mode)
    (d : Nat) (s : Int) (xp xs : List Nat) (x : Nat)
    (hp : inBox pre xp) (hx : x < d) :
    phi o (pre ++ [(d, s), (1, 0)] ++ suf) (xp ++ [x, 0] ++ xs) =
      phi o (pre ++ [(1, 0), (d, s)] ++ suf) (xp ++ [0, x] ++ xs) :=
  swap_adjacent_preserves_phi o pre suf 1 d 0 s xp xs 0 x hp (by omega) hx

/-! ### Law 2: Splits commute left past permutations -/

/--
Swapping `(a * b, s1)` with `(d2, s2)` and then splitting `(a * b, s1)` produces
the exact same mode list and `phi` as splitting `(a * b, s1)` first and swapping `(d2, s2)` left
past both `(b, s1)` and `(a, b * s1)`.
-/
theorem split_commutes_adjacent_swap_left (o : Int) (pre suf : List Mode)
    (a b d2 : Nat) (s1 s2 : Int) (xp xs : List Nat) (x x2 : Nat)
    (hp : inBox pre xp) (hx : x < a * b) (hx2 : x2 < d2) :
    phi o (pre ++ [(d2, s2), (a, (b : Int) * s1), (b, s1)] ++ suf) (xp ++ [x2, x / b, x % b] ++ xs) =
      phi o (pre ++ [(a * b, s1), (d2, s2)] ++ suf) (xp ++ [x, x2] ++ xs) := by
  have ⟨hq, hr⟩ := split_idx_bounds hx
  have hm1 : inBox [(d2, s2), (a, (b : Int) * s1), (b, s1)] [x2, x / b, x % b] :=
    ⟨hx2, hq, hr, trivial⟩
  have hm2 : inBox [(a * b, s1), (d2, s2)] [x, x2] := ⟨hx, hx2, trivial⟩
  rw [phi_append_middle o pre [(d2, s2), (a, (b : Int) * s1), (b, s1)] suf xp [x2, x / b, x % b] xs hp hm1]
  rw [phi_append_middle o pre [(a * b, s1), (d2, s2)] suf xp [x, x2] xs hp hm2]
  have hdecomp : ((x / b : Nat) : Int) * ((b : Int) * s1) + ((x % b : Nat) : Int) * s1 =
      (x : Int) * s1 := by
    have hnat : ((x / b * b + x % b : Nat) : Int) = (x : Int) :=
      congrArg Int.ofNat (split_roundtrip_fwd hx)
    rw [Int.natCast_add, Int.natCast_mul] at hnat
    calc
      ((x / b : Nat) : Int) * ((b : Int) * s1) + ((x % b : Nat) : Int) * s1
          = (((x / b : Nat) : Int) * (b : Int) + ((x % b : Nat) : Int)) * s1 := by
              rw [Int.add_mul, Int.mul_assoc]
      _ = (x : Int) * s1 := by rw [hnat]
  simp only [addrDot, Int.add_zero]
  omega

/-- General permutation version: splitting a mode after any permutation yields a permutation
of splitting that mode before the permutation (lifted permutation `π̃`). -/
theorem split_commutes_perm {pre1 suf1 pre2 suf2 : List Mode} (a b : Nat) (s : Int)
    (hperm : (pre1 ++ [(a * b, s)] ++ suf1).Perm (pre2 ++ [(a * b, s)] ++ suf2)) :
    (pre1 ++ [(a, (b : Int) * s), (b, s)] ++ suf1).Perm
      (pre2 ++ [(a, (b : Int) * s), (b, s)] ++ suf2) := by
  have hrest : (pre1 ++ suf1).Perm (pre2 ++ suf2) := by
    have h1 : ((a * b, s) :: (pre1 ++ suf1)).Perm (pre1 ++ [(a * b, s)] ++ suf1) := by
      have hm := (List.perm_middle (l₁ := pre1) (a := (a * b, s)) (l₂ := suf1)).symm
      simp [List.append_assoc] at hm ⊢; exact hm
    have h2 : (pre2 ++ [(a * b, s)] ++ suf2).Perm ((a * b, s) :: (pre2 ++ suf2)) := by
      have hm := List.perm_middle (l₁ := pre2) (a := (a * b, s)) (l₂ := suf2)
      simp [List.append_assoc] at hm ⊢
    exact List.Perm.cons_inv ((h1.trans hperm).trans h2)
  have hl : ((a, (b : Int) * s) :: (b, s) :: (pre1 ++ suf1)).Perm
      (pre1 ++ [(a, (b : Int) * s), (b, s)] ++ suf1) := by
    have ha : ((b, s) :: (pre1 ++ suf1)).Perm (pre1 ++ [(b, s)] ++ suf1) := by
      have hm := (List.perm_middle (l₁ := pre1) (a := (b, s)) (l₂ := suf1)).symm
      simpa [List.append_assoc] using hm
    have hb : ((a, (b : Int) * s) :: (pre1 ++ [(b, s)] ++ suf1)).Perm
        (pre1 ++ [(a, (b : Int) * s)] ++ ([(b, s)] ++ suf1)) := by
      have hm := (List.perm_middle (l₁ := pre1) (a := (a, (b : Int) * s)) (l₂ := (b, s) :: suf1)).symm
      simpa [List.append_assoc] using hm
    simpa [List.append_assoc] using (List.Perm.cons (a, (b : Int) * s) ha).trans hb
  have hr : (pre2 ++ [(a, (b : Int) * s), (b, s)] ++ suf2).Perm
      ((a, (b : Int) * s) :: (b, s) :: (pre2 ++ suf2)) := by
    have ha : (pre2 ++ [(a, (b : Int) * s)] ++ ((b, s) :: suf2)).Perm
        ((a, (b : Int) * s) :: (pre2 ++ (b, s) :: suf2)) := by
      simp only [List.append_assoc, List.cons_append, List.nil_append]
      exact List.perm_middle (l₁ := pre2) (a := (a, (b : Int) * s)) (l₂ := (b, s) :: suf2)
    have hb : (pre2 ++ (b, s) :: suf2).Perm ((b, s) :: (pre2 ++ suf2)) :=
      List.perm_middle (l₁ := pre2) (a := (b, s)) (l₂ := suf2)
    simpa [List.append_assoc] using ha.trans (List.Perm.cons (a, (b : Int) * s) hb)
  exact hl.symm.trans ((List.Perm.cons _ (List.Perm.cons _ hrest)).trans hr.symm)

/-! ### Law 3: Common refinement preserves `phi` and weakens coalescence requirements -/

/-- When `(du, su), (dv, sv)` satisfies `su = dv * sv`, merging and splitting back gives the exact original modes. -/
theorem merge_then_split_same_eq (du dv : Nat) (su sv : Int) (h : su = (dv : Int) * sv) :
    [(du, (dv : Int) * sv), (dv, sv)] = [(du, su), (dv, sv)] := by
  rw [h]

/--
Left common refinement weakens coalescence:
if `(a * b, su), (c, sv)` satisfies `coalesceCond`, then splitting `(a * b, su)` first into
`(a, b * su), (b, su)` and merging `(b, su), (c, sv)` satisfies `coalesceCond` too.
-/
theorem common_refinement_left_weakens (pre suf : List Mode)
    (a b c : Nat) (su sv : Int)
    (h : coalesceCond pre suf (a * b) su c sv) :
    coalesceCond (pre ++ [(a, (b : Int) * su)]) suf b su c sv := by
  cases h with
  | inl hs => exact Or.inl hs
  | inr h1 =>
    cases h1 with
    | inl hab =>
      by_cases ha : a = 0
      · right; right; right
        rw [hasZeroDim_append, hasZeroDim_append]
        exact Or.inl (Or.inl (by
          rw [hasZeroDim_append]
          exact Or.inr ⟨(0, (b : Int) * su), by simp [ha], rfl⟩))
      · right; left
        have ha1 : 1 ≤ a := Nat.pos_of_ne_zero ha
        cases b with
        | zero => omega
        | succ b' =>
          have : a * (b' + 1) ≤ 1 := hab
          have : b' + 1 ≤ a * (b' + 1) := Nat.le_mul_of_pos_left _ ha1
          omega
    | inr h2 =>
      cases h2 with
      | inl hc => exact Or.inr (Or.inr (Or.inl hc))
      | inr hz =>
        right; right; right
        rw [hasZeroDim_append, hasZeroDim_append] at hz ⊢
        cases hz with
        | inl hleft =>
          cases hleft with
          | inl hpre => exact Or.inl (Or.inl (by rw [hasZeroDim_append]; exact Or.inl hpre))
          | inr hmid =>
            obtain ⟨m, hm, hm0⟩ := hmid
            simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hm
            cases hm with
            | inl hmu =>
              have hab0 : a * b = 0 := by simpa [hmu] using hm0
              cases Nat.mul_eq_zero.mp hab0 with
              | inl ha0 =>
                exact Or.inl (Or.inl (by
                  rw [hasZeroDim_append]
                  exact Or.inr ⟨(a, (b : Int) * su), by simp, ha0⟩))
              | inr hb0 =>
                exact Or.inl (Or.inr ⟨(b, su), by simp, hb0⟩)
            | inr hmv =>
              exact Or.inl (Or.inr ⟨m, by simp [hmv], hm0⟩)
        | inr hsuf => exact Or.inr hsuf

/-- Left common refinement preserves exact modes when the original pair is coalesced (`su = c * sv`). -/
theorem common_refinement_left_exact_modes (a b c : Nat) (su sv : Int) (h : su = (c : Int) * sv) :
    [(a, (b : Int) * su), (b * c, sv)] = [(a, ((b * c : Nat) : Int) * sv), (b * c, sv)] := by
  rw [h, Int.natCast_mul, Int.mul_assoc]

/-- Left common refinement preserves `phi` whenever the refined coalescence condition holds. -/
theorem common_refinement_left_preserves_phi (o : Int) (pre suf : List Mode)
    (a b c : Nat) (su sv : Int)
    (hcond : coalesceCondFixed (pre ++ [(a, (b : Int) * su)]) suf b su c sv)
    (xp xs : List Nat) (xab xc : Nat)
    (hp : inBox pre xp) (hxab : xab < a * b) (hxc : xc < c) (hs : inBox suf xs) :
    phi o (pre ++ [(a, (b : Int) * su), (b * c, sv)] ++ suf)
        (xp ++ [xab / b, (xab % b) * c + xc] ++ xs) =
      phi o (pre ++ [(a * b, su), (c, sv)] ++ suf)
        (xp ++ [xab, xc] ++ xs) := by
  have ⟨hq, hr⟩ := split_idx_bounds hxab
  have h1 := (coalescence_fixed_stride_iff o (pre ++ [(a, (b : Int) * su)]) suf b su c sv).mpr hcond
    (xp ++ [xab / b]) (xab % b) xc xs (inBox_append hp ⟨hq, trivial⟩) hr hxc hs
  have h2 := split_preserves_phi o pre ([(c, sv)] ++ suf) a b su xp (xc :: xs) xab hp hxab
  have h1' :
      phi o (pre ++ [(a, (b : Int) * su), (b * c, sv)] ++ suf)
          (xp ++ [xab / b, (xab % b) * c + xc] ++ xs) =
        phi o (pre ++ [(a, (b : Int) * su), (b, su), (c, sv)] ++ suf)
          (xp ++ [xab / b, xab % b, xc] ++ xs) := by
    simpa [List.append_assoc] using h1.symm
  have h2' :
      phi o (pre ++ [(a, (b : Int) * su), (b, su), (c, sv)] ++ suf)
          (xp ++ [xab / b, xab % b, xc] ++ xs) =
        phi o (pre ++ [(a * b, su), (c, sv)] ++ suf)
          (xp ++ [xab, xc] ++ xs) := by
    simpa [List.append_assoc] using h2
  exact h1'.trans h2'

/--
Right common refinement weakens coalescence:
if `(a, su), (b * c, sv)` satisfies `coalesceCond`, then splitting `(b * c, sv)` first into
`(b, c * sv), (c, sv)` and merging `(a, su), (b, c * sv)` satisfies `coalesceCond` too.
-/
theorem common_refinement_right_weakens (pre suf : List Mode)
    (a b c : Nat) (su sv : Int)
    (h : coalesceCond pre suf a su (b * c) sv) :
    coalesceCond pre ((c, sv) :: suf) a su b ((c : Int) * sv) := by
  cases h with
  | inl hs =>
    left
    rw [hs, Int.natCast_mul, Int.mul_assoc]
  | inr h1 =>
    cases h1 with
    | inl ha => exact Or.inr (Or.inl ha)
    | inr h2 =>
      cases h2 with
      | inl hbc =>
        by_cases hc : c = 0
        · right; right; right
          rw [hasZeroDim_append, hasZeroDim_append]
          exact Or.inr ⟨(c, sv), by simp, hc⟩
        · right; right; left
          have hc1 : 1 ≤ c := Nat.pos_of_ne_zero hc
          cases b with
          | zero => omega
          | succ b' =>
            have : (b' + 1) * c ≤ 1 := hbc
            have : b' + 1 ≤ (b' + 1) * c := Nat.le_mul_of_pos_right _ hc1
            omega
      | inr hz =>
        right; right; right
        rw [hasZeroDim_append, hasZeroDim_append] at hz ⊢
        cases hz with
        | inl hleft =>
          cases hleft with
          | inl hpre => exact Or.inl (Or.inl hpre)
          | inr hmid =>
            obtain ⟨m, hm, hm0⟩ := hmid
            simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hm
            cases hm with
            | inl hma => exact Or.inl (Or.inr ⟨m, by simp [hma], hm0⟩)
            | inr hmbc =>
              have hbc0 : b * c = 0 := by simpa [hmbc] using hm0
              cases Nat.mul_eq_zero.mp hbc0 with
              | inl hb0 => exact Or.inl (Or.inr ⟨(b, (c : Int) * sv), by simp, hb0⟩)
              | inr hc0 => exact Or.inr ⟨(c, sv), by simp, hc0⟩
        | inr hsuf =>
          obtain ⟨m, hm, hz'⟩ := hsuf
          exact Or.inr ⟨m, List.mem_cons_of_mem _ hm, hz'⟩

/-- Right common refinement preserves exact modes when the original pair is coalesced (`su = (b * c) * sv`). -/
theorem common_refinement_right_exact_modes (a b c : Nat) (su sv : Int)
    (h : su = ((b * c : Nat) : Int) * sv) :
    [(a, su), (b * c, sv)] = [(a, ((b * c : Nat) : Int) * sv), (b * c, sv)] := by
  rw [h]

/-- Right common refinement preserves `phi` whenever the refined coalescence condition holds. -/
theorem common_refinement_right_preserves_phi (o : Int) (pre suf : List Mode)
    (a b c : Nat) (su sv : Int)
    (hcond : coalesceCondFixed pre ((c, sv) :: suf) a su b ((c : Int) * sv))
    (xp xs : List Nat) (xa xbc : Nat)
    (hp : inBox pre xp) (hxa : xa < a) (hxbc : xbc < b * c) (hs : inBox suf xs) :
    phi o (pre ++ [(a * b, (c : Int) * sv), (c, sv)] ++ suf)
        (xp ++ [xa * b + xbc / c, xbc % c] ++ xs) =
      phi o (pre ++ [(a, su), (b * c, sv)] ++ suf)
        (xp ++ [xa, xbc] ++ xs) := by
  have ⟨hq, hr⟩ := split_idx_bounds hxbc
  have h1 := (coalescence_fixed_stride_iff o pre ((c, sv) :: suf) a su b ((c : Int) * sv)).mpr hcond
    xp xa (xbc / c) ((xbc % c) :: xs) hp hxa hq ⟨hr, hs⟩
  have h2 := split_preserves_phi o (pre ++ [(a, su)]) suf b c sv (xp ++ [xa]) xs xbc
    (inBox_append hp ⟨hxa, trivial⟩) hxbc
  have h1' :
      phi o (pre ++ [(a * b, (c : Int) * sv), (c, sv)] ++ suf)
          (xp ++ [xa * b + xbc / c, xbc % c] ++ xs) =
        phi o (pre ++ [(a, su), (b, (c : Int) * sv), (c, sv)] ++ suf)
          (xp ++ [xa, xbc / c, xbc % c] ++ xs) := by
    simpa [List.append_assoc] using h1.symm
  have h2' :
      phi o (pre ++ [(a, su), (b, (c : Int) * sv), (c, sv)] ++ suf)
          (xp ++ [xa, xbc / c, xbc % c] ++ xs) =
        phi o (pre ++ [(a, su), (b * c, sv)] ++ suf)
          (xp ++ [xa, xbc] ++ xs) := by
    simpa [List.append_assoc] using h2
  exact h1'.trans h2'

/--
Witness that common refinement is STRICTLY weaker than an intermediate merge:
for `((2 * 1, 10), (3, 1))`, merging first fails `coalesceCond` (`10 ≠ 3 * 1`, `2 > 1`, `3 > 1`, no zero dim),
yet splitting `2 * 1` into `(2, 10), (1, 10)` makes merging `(1, 10), (3, 1)` unconditionally valid!
-/
theorem common_refinement_strictly_weaker_example :
    ¬ coalesceCond [] [] (2 * 1) 10 3 1 ∧
    coalesceCond [(2, 10)] [] 1 10 3 1 := by
  constructor
  · simp [coalesceCond, hasZeroDim]
  · simp [coalesceCond]

end ShaperulesProofs.ViewFactorization


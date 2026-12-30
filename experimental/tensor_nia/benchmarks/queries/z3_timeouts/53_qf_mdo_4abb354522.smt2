; file: queries/hard/364_qf_mdo_4abb354522.smt2
; sha256: 4abb35452246bf43ce633744aa7b742ba32bed5abc42269d8aabb7b7b8b63c1c
; bucket: QF_MDO
; subtags: has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=6 nl_atoms=1 max_deg=2
; entry_points: prove_condition
; caller_modules: cases
; workloads: stress::facts_mdo_prime_parity_3var
; sr_verdicts: {"unknown": 1} max_ms=11.229 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:a| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (let ((?x7 (* |v:a| |v:b|)))
 (= ?x7 (* 2 (* |v:c| |v:c|)))))
(assert
 (= |v:a| |v:b|))
(assert
 (>= |v:c| 1))
(check-sat)

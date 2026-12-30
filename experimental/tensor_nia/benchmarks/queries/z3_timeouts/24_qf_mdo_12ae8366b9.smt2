; file: queries/hard/121_qf_mdo_12ae8366b9.smt2
; sha256: 12ae8366b916f6c3996719cd25a44fcf6f34e51b061ba248ff6397e809379bdc
; bucket: QF_MDO
; subtags: has_mod, quadratic_only
; dims: vars=4 (dim=4, idx=0, any=0) atoms=11 nl_atoms=1 max_deg=2
; entry_points: prove_condition
; caller_modules: cases
; workloads: stress::facts_mdo_divisibility_product_unsat
; sr_verdicts: {"unknown": 1} max_ms=36.251 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:a| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:d| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:d| 0))
(assert
 (= (* |v:a| |v:b|) (* |v:c| |v:d|)))
(assert
 (= (mod |v:a| 4) 0))
(assert
 (= (mod |v:b| 4) 0))
(assert
 (not (= (mod |v:c| 4) 0)))
(assert
 (not (= (mod |v:d| 8) 0)))
(assert
 (>= |v:c| 1))
(assert
 (>= |v:d| 1))
(check-sat)

; file: queries/hard/458_qf_mdo_7225db64c2.smt2
; sha256: 7225db64c226bca626d53ebe098b841f7c15db9fde30880ca3e7cbdbaca4e030
; bucket: QF_MDO
; subtags: has_power_gt1
; dims: vars=2 (dim=2, idx=0, any=0) atoms=4 nl_atoms=1 max_deg=3
; entry_points: prove_condition
; caller_modules: cases
; workloads: stress::facts_mdo_cube2_unsat
; sr_verdicts: {"unknown": 1} max_ms=5.694 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x| () Int)
(declare-fun |v:y| () Int)
(assert
 (>= |v:x| 0))
(assert
 (>= |v:y| 0))
(assert
 (= (* |v:x| |v:x| |v:x|) (* 2 (* |v:y| |v:y| |v:y|))))
(assert
 (>= |v:y| 1))
(check-sat)

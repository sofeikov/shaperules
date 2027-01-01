; file: queries/hard/355_qf_mdo_a1f7229d35.smt2
; sha256: a1f7229d35dbf283b364c7c77e415241ba17c539f3218c02d5da5eaf2d402408
; bucket: QF_MDO
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=4 nl_atoms=1 max_deg=2
; entry_points: prove_condition
; caller_modules: cases
; workloads: stress::facts_mdo_sqrt2_unsat
; sr_verdicts: {"unknown": 1} max_ms=11.555 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x| () Int)
(declare-fun |v:y| () Int)
(assert
 (>= |v:x| 0))
(assert
 (>= |v:y| 0))
(assert
 (let ((?x6 (* |v:x| |v:x|)))
 (= ?x6 (* 2 (* |v:y| |v:y|)))))
(assert
 (>= |v:y| 1))
(check-sat)

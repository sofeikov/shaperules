; file: queries/hard/145_cyclic_nia_4f0cb1bbc0.smt2
; sha256: 4f0cb1bbc0903dc494b2b375d632d07b32ec28edd3685942edd68d5fad6aabbb
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=6 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=30.76 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v:k| () Int)
(assert
 (>= |v:m| 0))
(assert
 (>= |v:k| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:k| 2))
(assert
 (>= |v:m| 2))
(assert
 (let ((?x7 (* 3 |v:m|)))
(= ?x7 (+ (- 2) (* |v:k| |v:k|)))))
(check-sat)

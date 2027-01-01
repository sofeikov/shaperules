; file: queries/hard/266_cyclic_nia_05ff568bc7.smt2
; sha256: 05ff568bc7cff9a3d5c5e928124ede124a6030f5fd7670328878957f6c3995cc
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=4 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=17.125 hit_largest_core=False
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
 (let ((?x7 (* 3 |v:m|)))
(= ?x7 (+ (- 2) (* |v:k| |v:k|)))))
(check-sat)

; file: queries/hard/103_cyclic_nia_fecd24ec40.smt2
; sha256: fecd24ec40d3a594bae9b670e98c0aaa1f9ff766df993584fcb165d196052da5
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=8 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=39.024 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:m| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:m| 0))
(assert
 (not (= |v:k| |v:n|)))
(assert
 (<= (+ |v:k| (* (- 2) |v:m|)) 0))
(assert
 (= |v:m| (+ 1 (* 2 |v:n|))))
(assert
 (>= |v:m| 0))
(assert
 (let ((?x17 (* 3 |v:m|)))
(= ?x17 (+ (- 2) (* |v:k| |v:k|)))))
(check-sat)

; file: queries/mixed_poly_single_nl/015_5c153fc015.smt2
; sha256: 5c153fc0153462bf3f871bb5c6a358e68f78a5ee3b24422c243c7c5902f4cd60
; bucket: Mixed_Poly_Single_NL
; subtags: has_floor, has_mod, has_power_gt1, nonlinear_in_floor, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=6 nl_atoms=1 max_deg=2
; entry_points: prove_condition
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_sizes_tried_first_change_no_answer
; sr_verdicts: {"sat": 2} max_ms=24.206 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status sat)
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
 (let ((?x92 (+ (* (- 1) (* |v:b| (div |v:c| 3))) (* 4 (* |v:a| |v:a|)) (* 2 (div (+ 1 (* |v:a| |v:b|)) 3)))))
 (= ?x92 1)))
(assert
 (not (= 1 |v:a|)))
(assert
 (= (mod |v:b| 3) 0))
(check-sat)

; file: queries/hard/016_mixed_poly_single_nl_6f702bf933.smt2
; sha256: 6f702bf9332552fa6fd74bc5e8d54360dcce7df5dc6000285b53fedd2f536737
; bucket: Mixed_Poly_Single_NL
; subtags: has_floor, has_mod, has_power_gt1, nonlinear_in_floor, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=6 nl_atoms=1 max_deg=2
; entry_points: prove_condition
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_sizes_tried_first_change_no_answer
; sr_verdicts: {"unknown": 2} max_ms=206.741 hit_largest_core=False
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
 (let ((?x94 (+ (* (- 5) (* |v:b| (div |v:c| 3))) (* 2 (div (+ 1 (* |v:a| |v:b|)) 3)) (* 4 (* |v:a| |v:a|)))))
 (= ?x94 1)))
(assert
 (not (= 1 |v:a|)))
(assert
 (= (mod |v:b| 3) 0))
(check-sat)

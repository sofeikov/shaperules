; file: queries/hard/170_mixed_poly_single_nl_b0c68206c1.smt2
; sha256: b0c68206c1e4ad4fa1e0de7c691253dca5b4668f423659e79678911658db1ac1
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_cases.py::test_vecdot_through_the_cases
; sr_verdicts: {"unknown": 1} max_ms=26.878 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:n| () Int)
(declare-fun |v:k| () Int)
(assert
 (>= |v:n| 0))
(assert
 (>= |v:k| 0))
(assert
 (let ((?x9 (* (- 3) |v:k|)))
(let ((?x6 (* |v:n| |v:n|)))
(let ((?x11 (+ ?x6 ?x9)))
(= 2 ?x11)))))
(check-sat)

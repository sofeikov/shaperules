; file: queries/hard/012_mixed_poly_single_nl_d435ce1cbf.smt2
; sha256: d435ce1cbf8949c1f8a7c5271cb7c21cb4a176c5a9693dfa7dc8c8481586fcd7
; bucket: Mixed_Poly_Single_NL
; subtags: has_floor, has_power_gt1
; dims: vars=3 (dim=3, idx=0, any=0) atoms=4 nl_atoms=1 max_deg=6
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_cases.py::test_the_likely_reading_is_a_case
; sr_verdicts: {"unknown": 1} max_ms=340.903 hit_largest_core=False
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
 (let ((?x9 (div |v:m| 2)))
(let ((?x85 (* |v:k| |v:k| |v:n| |v:n| |v:n| ?x9)))
(let ((?x73 (* 2 (* |v:k| |v:n| |v:n| ?x9))))
(let ((?x39 (* (- 4) (* |v:k| |v:n| ?x9))))
(let ((?x40 (* (- 2) (* |v:k| |v:k| |v:n| |v:n| ?x9))))
(= 2 (+ ?x40 ?x39 ?x73 ?x85))))))))
(check-sat)

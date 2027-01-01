; file: queries/hard/123_mixed_poly_single_nl_17be3f310b.smt2
; sha256: 17be3f310b5d1d836ca4ad4ec1f1d99a63cbbb5d6e8d548d55fe4ad1ce6c5f17
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=7 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=35.7 hit_largest_core=False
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
 (= 5 (+ (* (- 6) |v:n|) (* |v:k| |v:k|))))
(check-sat)

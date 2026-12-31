; file: queries/hard/053_mixed_poly_single_nl_90a7c9e9e8.smt2
; sha256: 90a7c9e9e8f2998020ed78aceef728bf4b657ad02b381e7b57d7a889f0d226c1
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1
; dims: vars=4 (dim=4, idx=0, any=0) atoms=5 nl_atoms=1 max_deg=3
; entry_points: prove_poly
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_a_stated_difference_without_a_name_ends
; sr_verdicts: {"unknown": 1} max_ms=55.335 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:k| () Int)
(assert
 (>= |v:x| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:k| 0))
(assert
 (= (+ (* |v:n| |v:n| |v:n|) (* |v:m| |v:m| |v:m|)) (+ (- 4) (* 9 |v:k|))))
(check-sat)

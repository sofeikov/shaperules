; file: queries/hard/179_mixed_poly_single_nl_7a9346ee25.smt2
; sha256: 7a9346ee252315381fc4c86d581c88a163efd6822ac2f594c800e05bf88a463f
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1
; dims: vars=3 (dim=3, idx=0, any=0) atoms=4 nl_atoms=1 max_deg=3
; entry_points: prove_poly
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_a_stated_difference_without_a_name_ends
; sr_verdicts: {"unknown": 1} max_ms=26.071 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:k| () Int)
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:k| 0))
(assert
 (= (+ (* |v:n| |v:n| |v:n|) (* |v:m| |v:m| |v:m|)) (+ (- 4) (* 9 |v:k|))))
(check-sat)

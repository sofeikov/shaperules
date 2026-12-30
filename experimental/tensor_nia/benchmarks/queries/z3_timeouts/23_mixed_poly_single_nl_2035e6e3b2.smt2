; file: queries/hard/116_mixed_poly_single_nl_2035e6e3b2.smt2
; sha256: 2035e6e3b281c0173862d284bd3866226b95b160be549a7e7b9ac4a73d502699
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_floor, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_dims.py::test_equal_and_unequal_are_proofs
; sr_verdicts: {"unknown": 1} max_ms=36.928 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:m| 0))
(assert
 (= (- 1) (+ (* |v:k| |v:m|) (* (- 1) (* |v:m| (div |v:m| 2))))))
(check-sat)

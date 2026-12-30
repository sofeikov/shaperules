; file: queries/hard/453_mixed_poly_single_nl_a708ef3960.smt2
; sha256: a708ef39607e45abcce14ed01b21395c0926450ad7a4fe9c7213702ac6535e1b
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1
; dims: vars=3 (dim=3, idx=0, any=0) atoms=6 nl_atoms=1 max_deg=3
; entry_points: prove_condition
; caller_modules: cases
; workloads: stress::dims_mixed_poly_fermat_n3
; sr_verdicts: {"unknown": 1} max_ms=5.844 hit_largest_core=False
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
 (= (+ (* |v:b| |v:b| |v:b|) (* |v:a| |v:a| |v:a|)) (* |v:c| |v:c| |v:c|)))
(assert
 (>= |v:a| 1))
(assert
 (>= |v:b| 1))
(check-sat)

; file: queries/hard/030_mixed_poly_single_nl_4dad3af1ad.smt2
; sha256: 4dad3af1ad13d03f461bb2ee05ac5bed2c0e2e48ee96396590dbbe79c42fd254
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_floor
; dims: vars=4 (dim=4, idx=0, any=0) atoms=10 nl_atoms=1 max_deg=3
; entry_points: prove_poly
; caller_modules: chains
; workloads: stress::chain_conv_pool_flatten_linear
; sr_verdicts: {"unknown": 1} max_ms=120.797 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:B| () Int)
(declare-fun |v:C| () Int)
(declare-fun |v:H| () Int)
(declare-fun |v:W| () Int)
(assert
 (>= |v:B| 0))
(assert
 (>= |v:C| 0))
(assert
 (>= |v:H| 0))
(assert
 (>= |v:W| 0))
(assert
 (>= |v:B| 1))
(assert
 (>= |v:B| 2))
(assert
 (>= |v:C| 2))
(assert
 (>= |v:H| 4))
(assert
 (>= |v:W| 4))
(assert
 (let ((?x62 (+ |v:C| (* (- 1) (* |v:C| (div (+ 1 |v:W|) 2))) (* |v:C| (div (+ 1 |v:W|) 2) (div (+ 1 |v:H|) 2)) (* (- 1) (* |v:C| (div (+ 1 |v:H|) 2))))))
(not (>= ?x62 1))))
(check-sat)

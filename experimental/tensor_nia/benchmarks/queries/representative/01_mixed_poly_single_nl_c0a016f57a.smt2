; file: queries/hard/027_mixed_poly_single_nl_c0a016f57a.smt2
; sha256: c0a016f57a293d3f05c7a330c3d1f398f171f5c284fa955e5c2ec47e03e781a8
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_floor
; dims: vars=4 (dim=4, idx=0, any=0) atoms=10 nl_atoms=1 max_deg=4
; entry_points: prove_poly
; caller_modules: chains
; workloads: stress::chain_conv_pool_flatten_linear
; sr_verdicts: {"unknown": 1} max_ms=126.511 hit_largest_core=False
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
 (let ((?x50 (div (+ 1 |v:W|) 2)))
(let ((?x43 (div (+ 1 |v:H|) 2)))
(let ((?x21 (* |v:B| |v:C|)))
(let ((?x69 (+ ?x21 (* |v:B| |v:C| ?x43 ?x50) (* (- 1) (* |v:B| |v:C| ?x43)) (* (- 1) (* |v:B| |v:C| ?x50)))))
(not (>= ?x69 1)))))))
(check-sat)

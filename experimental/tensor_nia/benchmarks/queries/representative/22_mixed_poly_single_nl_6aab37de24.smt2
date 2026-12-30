; file: queries/hard/015_mixed_poly_single_nl_6aab37de24.smt2
; sha256: 6aab37de240691939e977a2cafda9daa92c9e3799a7b0d4ec0d61f029f54ebd3
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_power_gt1
; dims: vars=3 (dim=3, idx=0, any=0) atoms=6 nl_atoms=1 max_deg=3
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_smt.py::test_product_bounds_floors_and_triangular_numbers
; sr_verdicts: {"unknown": 1} max_ms=245.216 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:b| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:b| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:b| 1))
(assert
 (not (= |v:m| |v:n|)))
(assert
 (let ((?x27 (* (- 1) (* |v:b| |v:n|))))
(let ((?x11 (* |v:b| |v:m|)))
(let ((?x37 (+ ?x11 ?x27 (* (- 1) (* |v:b| |v:n| |v:n|)) (* |v:b| |v:m| |v:m|))))
(= 0 ?x37)))))
(check-sat)

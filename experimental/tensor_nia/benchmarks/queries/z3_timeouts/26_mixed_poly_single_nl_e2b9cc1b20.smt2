; file: queries/hard/135_mixed_poly_single_nl_e2b9cc1b20.smt2
; sha256: e2b9cc1b204c035d661eee2308323359d8240f1b59f5c5e4fac0716c55705fa1
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=32.497 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:m| 0))
(assert
 (let ((?x9 (* (- 3) |v:m|)))
(let ((?x6 (* |v:k| |v:k|)))
(let ((?x11 (+ ?x6 ?x9)))
(= 2 ?x11)))))
(check-sat)

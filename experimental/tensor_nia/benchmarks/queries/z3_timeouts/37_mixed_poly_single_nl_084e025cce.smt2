; file: queries/hard/215_mixed_poly_single_nl_084e025cce.smt2
; sha256: 084e025ccefffe2b4559da666d262854d07ff3891690a624e6879908f0d8f9a0
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=22.082 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (let ((?x9 (* (- 6) |v:n|)))
(let ((?x6 (* |v:k| |v:k|)))
(let ((?x11 (+ ?x6 ?x9)))
(= 5 ?x11)))))
(check-sat)

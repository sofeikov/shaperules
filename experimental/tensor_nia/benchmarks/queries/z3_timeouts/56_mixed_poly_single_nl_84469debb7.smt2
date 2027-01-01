; file: queries/hard/412_mixed_poly_single_nl_84469debb7.smt2
; sha256: 84469debb73a4f289d600445df915dfaffb63509cfbeee47cf9bdd2a2bc1ddd0
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_cases.py::test_condition_pins_agrees_with_holds
; sr_verdicts: {"unknown": 1} max_ms=8.972 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v:k| () Int)
(assert
 (>= |v:m| 0))
(assert
 (>= |v:k| 0))
(assert
 (let ((?x9 (* (- 3) |v:k|)))
(let ((?x6 (* |v:m| |v:m|)))
(let ((?x11 (+ ?x6 ?x9)))
(= (- 1) ?x11)))))
(check-sat)

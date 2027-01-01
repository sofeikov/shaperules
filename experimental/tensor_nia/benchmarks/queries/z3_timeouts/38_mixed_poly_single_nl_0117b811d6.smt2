; file: queries/hard/239_mixed_poly_single_nl_0117b811d6.smt2
; sha256: 0117b811d60f015a309182bab1b2e07879835bb4a5faf534199ba1260974b50a
; bucket: Mixed_Poly_Single_NL
; subtags: has_floor, has_mod, has_power_gt1, nonlinear_in_mod
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=5
; entry_points: prove_divides
; caller_modules: cases
; workloads: tests/test_cases.py::test_the_likely_reading_is_a_case
; sr_verdicts: {"unknown": 1} max_ms=19.561 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (let ((?x7 (div |v:k| 2)))
(let ((?x59 (* |v:k| |v:k| ?x7)))
(let ((?x56 (* |v:k| ?x7 |v:n|)))
(let ((?x50 (* |v:k| |v:k| ?x7 ?x7 ?x7)))
(let ((?x47 (* |v:k| ?x7 ?x7 ?x7 |v:n|)))
(let ((?x88 (mod (+ ?x47 ?x50 ?x56 ?x59) 2)))
(not (= ?x88 0)))))))))
(check-sat)

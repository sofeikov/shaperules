; file: queries/hard/259_mixed_poly_single_nl_6c6be87e84.smt2
; sha256: 6c6be87e84db585adb7f81f860cc4ab2b124f29ef65285bff036ced6023676fd
; bucket: Mixed_Poly_Single_NL
; subtags: has_mod, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=7 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=17.727 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (= (mod |v:k| 3) 0))
(assert
 (>= (+ |v:k| (* (- 1) |v:m|)) 0))
(assert
 (>= |v:n| 2))
(assert
 (= (- 1) (+ (* (- 1) |v:k|) (* |v:n| |v:n|))))
(check-sat)

; file: queries/hard/115_cyclic_nia_5a6f2f1aee.smt2
; sha256: 5a6f2f1aee2d28e1783fd086c38ec94412930f65d3df3a67afc25a6f402e0782
; bucket: Cyclic_NIA
; subtags: disguised_factored_product, has_power_gt1, strict_offset_pm1
; dims: vars=5 (dim=5, idx=0, any=0) atoms=13 nl_atoms=3 max_deg=3
; entry_points: _all_alike
; caller_modules: chains
; workloads: tests/test_requires.py::test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete[cbac-target1-0]
; sr_verdicts: {"unknown": 1} max_ms=37.182 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:a| () Int)
(declare-fun |v:y| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:x| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:y| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:x| 0))
(assert
 (= (+ (* 2 (* |v:a| |v:y|)) (* 2 (* |v:a| |v:a| |v:y|))) (* |v:a| |v:c| |v:c|)))
(assert
 (>= |v:c| 2))
(assert
 (>= |v:a| 2))
(assert
 (<= (+ |v:y| (* (- 1) |v:c|)) (- 1)))
(assert
 (>= (+ |v:y| (* (- 1) |v:c|) (* |v:a| |v:y|)) 1))
(assert
 (>= (+ |v:y| (* (- 1) (* |v:a| |v:c|)) (* |v:a| |v:y|)) 1))
(assert
 (= 1 |v:b|))
(assert
 (= 1 |v:x|))
(check-sat)

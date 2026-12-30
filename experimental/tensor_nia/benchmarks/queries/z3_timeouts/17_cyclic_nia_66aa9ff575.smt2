; file: queries/hard/057_cyclic_nia_66aa9ff575.smt2
; sha256: 66aa9ff575d8a6b0031f4303960a53d6a05d974ecf197dec9ab5e8f5d1324387
; bucket: Cyclic_NIA
; subtags: disguised_factored_product, has_power_gt1, strict_offset_pm1
; dims: vars=5 (dim=5, idx=0, any=0) atoms=12 nl_atoms=2 max_deg=3
; entry_points: _all_alike
; caller_modules: chains
; workloads: tests/test_requires.py::test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete[cbac-target1-0]
; sr_verdicts: {"unknown": 1} max_ms=54.255 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:x| () Int)
(declare-fun |v:y| () Int)
(declare-fun |v:a| () Int)
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:x| 0))
(assert
 (>= |v:y| 0))
(assert
 (>= |v:a| 0))
(assert
 (= (* |v:b| |v:c| |v:c|) (+ (* 2 (* |v:x| |v:y|)) (* 2 (* |v:b| |v:x| |v:y|)))))
(assert
 (>= |v:c| 2))
(assert
 (>= |v:b| 2))
(assert
 (>= (+ |v:c| (* (- 1) |v:y|)) 1))
(assert
 (<= (+ |v:c| (* (- 1) |v:y|) (* (- 1) (* |v:b| |v:y|))) (- 1)))
(assert
 (>= (+ |v:c| (* (- 2) |v:x|)) 1))
(assert
 (= 1 |v:a|))
(check-sat)

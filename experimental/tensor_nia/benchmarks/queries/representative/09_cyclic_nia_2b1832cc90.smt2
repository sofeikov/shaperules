; file: queries/hard/034_cyclic_nia_2b1832cc90.smt2
; sha256: 2b1832cc90ef5c103ab695a47840b7b5d6ab9f5012eccb5080c10a8eae73179b
; bucket: Cyclic_NIA
; subtags: disguised_factored_product, has_power_gt1, strict_offset_pm1
; dims: vars=5 (dim=5, idx=0, any=0) atoms=14 nl_atoms=4 max_deg=4
; entry_points: _all_alike
; caller_modules: chains
; workloads: tests/test_requires.py::test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete[cbac-target1-0]
; sr_verdicts: {"unknown": 1} max_ms=88.746 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:a| () Int)
(declare-fun |v:x| () Int)
(declare-fun |v:y| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:x| 0))
(assert
 (>= |v:y| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (let ((?x61 (+ (* 2 (* |v:a| |v:x| |v:y| |v:b|)) (* 2 (* |v:a| |v:a| |v:x| |v:y|)))))
 (= ?x61 (* |v:a| |v:b| |v:c| |v:c|))))
(assert
 (>= |v:c| 2))
(assert
 (>= |v:a| 2))
(assert
 (>= |v:b| 2))
(assert
 (<= (+ |v:y| (* (- 1) |v:c|)) (- 1)))
(assert
 (>= (+ |v:c| (* (- 1) (* |v:a| |v:y|)) (* (- 1) (* |v:y| |v:b|))) 1))
(assert
 (let ((?x74 (+ |v:c| (* (- 2) (* |v:a| |v:y| |v:b|)) (* (- 2) (* |v:a| |v:a| |v:y|)))))
 (<= ?x74 (- 1))))
(assert
 (<= (+ |v:x| (* (- 1) (* |v:b| |v:c|))) (- 1)))
(assert
 (= |v:c| |v:x|))
(check-sat)

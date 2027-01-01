; file: queries/hard/253_cyclic_nia_cc5e2fabf3.smt2
; sha256: cc5e2fabf3ddcdb0a5e4b823f1b34051b091939b15a89bb4709bea1f95f814ee
; bucket: Cyclic_NIA
; subtags: disguised_factored_product, has_power_gt1, strict_offset_pm1
; dims: vars=5 (dim=5, idx=0, any=0) atoms=15 nl_atoms=5 max_deg=4
; entry_points: _all_alike
; caller_modules: chains
; workloads: tests/test_requires.py::test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete[cbac-target1-0]
; sr_verdicts: {"unknown": 1} max_ms=18.484 hit_largest_core=False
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
 (let ((?x48 (+ (* 2 (* |v:a| |v:x| |v:y| |v:b|)) (* 2 (* |v:a| |v:a| |v:x| |v:y|)))))
 (= ?x48 (* |v:a| |v:b| |v:c| |v:c|))))
(assert
 (>= |v:c| 2))
(assert
 (>= |v:a| 2))
(assert
 (>= |v:b| 2))
(assert
 (>= (+ |v:y| (* (- 1) |v:c|)) 1))
(assert
 (>= (+ |v:y| (* (- 1) (* |v:a| |v:c|))) 1))
(assert
 (>= (+ |v:y| (* (- 1) (* |v:a| |v:b| |v:c|))) 1))
(assert
 (>= (+ (* |v:a| |v:x| |v:b|) (* |v:a| |v:a| |v:x|)) 1))
(assert
 (>= (* |v:a| |v:x|) 1))
(assert
 (>= |v:x| 2))
(check-sat)

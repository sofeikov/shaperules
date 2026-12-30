; file: queries/hard/099_qf_mdo_c76685001c.smt2
; sha256: c76685001c5c4e30fb89b12c0132eb372cbc7a01d116d62a5a7bc30c90d42b31
; bucket: QF_MDO
; subtags: strict_offset_pm1
; dims: vars=8 (dim=8, idx=0, any=0) atoms=17 nl_atoms=4 max_deg=5
; entry_points: _all_alike
; caller_modules: chains
; workloads: tests/test_requires.py::test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete[cba-target0-1]
; sr_verdicts: {"unknown": 1} max_ms=39.573 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:t| () Int)
(declare-fun |v:u| () Int)
(declare-fun |v:x| () Int)
(declare-fun |v:y| () Int)
(declare-fun |v:z| () Int)
(declare-fun |v:a| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(assert
 (>= |v:t| 0))
(assert
 (>= |v:u| 0))
(assert
 (>= |v:x| 0))
(assert
 (>= |v:y| 0))
(assert
 (>= |v:z| 0))
(assert
 (>= |v:a| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (= (* |v:t| |v:u| |v:x| |v:y| |v:z|) (* |v:a| |v:b| |v:c|)))
(assert
 (>= |v:a| 2))
(assert
 (>= |v:b| 2))
(assert
 (>= |v:c| 2))
(assert
 (<= (+ |v:x| (* (- 1) |v:a|)) (- 1)))
(assert
 (<= (+ |v:a| (* (- 1) (* |v:x| |v:y|))) (- 1)))
(assert
 (>= (+ (* |v:a| |v:b|) (* (- 1) (* |v:x| |v:y|))) 1))
(assert
 (>= (+ (* |v:t| |v:u|) (* (- 1) |v:c|)) 1))
(assert
 (<= (+ |v:u| (* (- 1) |v:c|)) (- 1)))
(check-sat)

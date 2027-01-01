; file: queries/hard/084_qf_mdo_44f80f1b14.smt2
; sha256: 44f80f1b14148a8f576e8092c06d1616490905b9ced4fa2d385c9e8402ce96d2
; bucket: QF_MDO
; subtags: strict_offset_pm1
; dims: vars=8 (dim=8, idx=0, any=0) atoms=17 nl_atoms=5 max_deg=5
; entry_points: _all_alike
; caller_modules: chains
; workloads: tests/test_requires.py::test_comparisons_that_z3_gives_up_on_leave_a_reshape_complete[cba-target0-1]
; sr_verdicts: {"unknown": 1} max_ms=43.045 hit_largest_core=False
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
 (let ((?x90 (* |v:a| |v:b| |v:c|)))
 (= (* |v:t| |v:u| |v:x| |v:y| |v:z|) ?x90)))
(assert
 (>= |v:a| 2))
(assert
 (>= |v:b| 2))
(assert
 (>= |v:c| 2))
(assert
 (>= (+ |v:x| (* (- 1) |v:a|)) 1))
(assert
 (<= (+ |v:x| (* (- 1) (* |v:a| |v:b|))) (- 1)))
(assert
 (<= (+ (* |v:a| |v:b|) (* (- 1) (* |v:x| |v:y|))) (- 1)))
(assert
 (<= (+ (* |v:x| |v:y|) (* (- 1) (* |v:a| |v:b| |v:c|))) (- 1)))
(assert
 (let ((?x10 (* |v:t| |v:u|)))
(>= ?x10 2)))
(check-sat)

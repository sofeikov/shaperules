; file: queries/hard/078_qf_mdo_dd28f10388.smt2
; sha256: dd28f10388c236da71a9ae371e4693bbdb527a90bd1f4c2126ac9b523a0a7bb1
; bucket: QF_MDO
; subtags: has_power_gt1, strict_offset_pm1
; dims: vars=2 (dim=2, idx=0, any=0) atoms=7 nl_atoms=3 max_deg=4
; entry_points: _all_alike
; caller_modules: layout
; workloads: tests/test_layout.py::test_facts_do_not_make_a_reshape_write_its_cases
; sr_verdicts: {"unknown": 1} max_ms=45.65 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:n| () Int)
(declare-fun |v:w| () Int)
(assert
 (>= |v:n| 0))
(assert
 (>= |v:w| 0))
(assert
 (= (* |v:n| |v:n| |v:n| |v:n|) (* |v:w| |v:w| |v:w| |v:w|)))
(assert
 (>= |v:w| 2))
(assert
 (>= (+ |v:n| (* (- 1) |v:w|)) 1))
(assert
 (>= (+ |v:n| (* (- 1) (* |v:w| |v:w|))) 1))
(assert
 (let ((?x32 (* |v:w| |v:w| |v:w|)))
(= ?x32 |v:n|)))
(check-sat)

; file: queries/hard/128_qf_mdo_e32b5fc4fd.smt2
; sha256: e32b5fc4fdc34358a9b8e2eddd6403a4911094706b1f93274c36b1206a9043b0
; bucket: QF_MDO
; subtags: has_power_gt1, strict_offset_pm1
; dims: vars=2 (dim=2, idx=0, any=0) atoms=7 nl_atoms=3 max_deg=4
; entry_points: _all_alike
; caller_modules: layout
; workloads: tests/test_layout.py::test_facts_do_not_make_a_reshape_write_its_cases
; sr_verdicts: {"unknown": 1} max_ms=34.263 hit_largest_core=False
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
 (<= (+ |v:n| (* (- 1) (* |v:w| |v:w| |v:w|))) (- 1)))
(check-sat)

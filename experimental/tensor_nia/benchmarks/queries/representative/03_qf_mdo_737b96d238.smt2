; file: queries/hard/041_qf_mdo_737b96d238.smt2
; sha256: 737b96d238ac53d7d4d1868eea8112c33d90043ea8b03c7704f06d6dd22e3cf4
; bucket: QF_MDO
; subtags: has_power_gt1, strict_offset_pm1
; dims: vars=3 (dim=3, idx=0, any=0) atoms=11 nl_atoms=4 max_deg=4
; entry_points: _all_alike
; caller_modules: layout
; workloads: tests/test_layout.py::test_facts_do_not_make_a_reshape_write_its_cases
; sr_verdicts: {"unknown": 1} max_ms=64.744 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:other| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:w| () Int)
(assert
 (>= |v:other| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:w| 0))
(assert
 (>= |v:other| 1))
(assert
 (= (* |v:n| |v:n| |v:n| |v:n|) (* |v:w| |v:w| |v:w| |v:w|)))
(assert
 (>= |v:w| 2))
(assert
 (<= (+ |v:n| (* (- 1) |v:w|)) (- 1)))
(assert
 (>= (+ (* |v:n| |v:n|) (* (- 1) |v:w|)) 1))
(assert
 (<= (+ (* |v:n| |v:n|) (* (- 1) (* |v:w| |v:w|))) (- 1)))
(assert
 (<= (+ |v:n| (* (- 1) (* |v:w| |v:w|))) (- 1)))
(assert
 (>= |v:n| 2))
(check-sat)

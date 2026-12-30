; file: queries/hard/001_qf_lia_a2f9932026.smt2
; sha256: a2f99320263c14a48eca6cca5025ea840624e8a4ef11d8a3727a98d56842735c
; bucket: QF_LIA
; subtags: none
; dims: vars=1 (dim=1, idx=0, any=0) atoms=2 nl_atoms=0 max_deg=1
; entry_points: check_stated_sat
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_a_short_pass_assumes_no_bound, tests/test_smt.py::test_an_assumed_bound_proves_nothing
; sr_verdicts: {"sat": 1, "unknown": 1} max_ms=3.629 hit_largest_core=True
(set-logic QF_LIA)
(set-info :status sat)
(declare-fun |v:n| () Int)
(assert
 (>= |v:n| 0))
(assert
 (>= |v:n| 115792089237316195423570985008687907853269984665640564039457584007913129639937))
(check-sat)

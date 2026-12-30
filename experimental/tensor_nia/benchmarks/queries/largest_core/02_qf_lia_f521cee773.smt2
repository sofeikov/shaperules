; file: queries/hard/002_qf_lia_f521cee773.smt2
; sha256: f521cee773c7cc93f2115d6fcde51654eff22d736e92bf9453bf3f6222abaa74
; bucket: QF_LIA
; subtags: none
; dims: vars=1 (dim=1, idx=0, any=0) atoms=3 nl_atoms=0 max_deg=1
; entry_points: prove_poly
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_a_short_pass_assumes_no_bound, tests/test_smt.py::test_an_assumed_bound_proves_nothing
; sr_verdicts: {"sat": 1, "unknown": 1} max_ms=2.337 hit_largest_core=True
(set-logic QF_LIA)
(set-info :status sat)
(declare-fun |v:n| () Int)
(assert
 (>= |v:n| 0))
(assert
 (>= |v:n| 115792089237316195423570985008687907853269984665640564039457584007913129639937))
(assert
 (not (<= |v:n| 1)))
(check-sat)

; file: queries/stratified_lia_mdo/001_81cfcec4c5.smt2
; sha256: 81cfcec4c5f69b9a34ff4826064c6ddb9a14016e25b7dfe036b6f57b4fc1cf56
; bucket: Stratified_LIA_MDO
; subtags: has_floor, has_mod, quadratic_only, single_var_interface
; dims: vars=3 (dim=3, idx=0, any=0) atoms=7 nl_atoms=2 max_deg=2
; entry_points: _all_alike, prove_condition
; caller_modules: cases
; workloads: tests/test_points.py::test_the_points_change_no_answer[Facts()]
; sr_verdicts: {"unsat": 4} max_ms=45.369 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unsat)
(declare-fun |v:a| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (= 4 (* |v:a| |v:b|)))
(assert
 (not (= (mod (div |v:a| 2) 2) 0)))
(assert
 (= (* |v:b| |v:c|) |v:b|))
(assert
 (= (mod |v:a| 4) 0))
(check-sat)

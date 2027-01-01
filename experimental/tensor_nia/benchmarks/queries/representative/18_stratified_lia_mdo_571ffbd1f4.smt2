; file: queries/stratified_lia_mdo/002_571ffbd1f4.smt2
; sha256: 571ffbd1f427dec5da87fdcc272bf04bbcc06c7189ace56df0eccdac12341d92
; bucket: Stratified_LIA_MDO
; subtags: has_disjunction, has_floor, has_power_gt1, quadratic_only, single_var_interface
; dims: vars=4 (dim=4, idx=0, any=0) atoms=10 nl_atoms=2 max_deg=2
; entry_points: _all_alike
; caller_modules: cases
; workloads: tests/test_points.py::test_the_points_change_no_answer[Facts(a
; sr_verdicts: {"sat": 1} max_ms=33.098 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status sat)
(declare-fun |v:a| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:d| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:d| 0))
(assert
 (= |v:a| (* |v:b| |v:c|)))
(assert
 (>= |v:b| 2))
(assert
 (= 12 |v:b|))
(assert
 (not (= 2 |v:c|)))
(assert
 (let (($x46 (not (= 1 (div |v:a| 2)))))
(let (($x18 (= (* |v:a| |v:b|) (* |v:d| |v:d|))))
(or $x18 $x46))))
(check-sat)

; file: queries/hard/278_cyclic_nia_ef3e5a2bd7.smt2
; sha256: ef3e5a2bd7c3f00d8c82e282d7b7ce271edcee3c3ecbd49b376ba3fb5940d4b6
; bucket: Cyclic_NIA
; subtags: has_disjunction, has_floor, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=17 nl_atoms=3 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_cases.py::test_the_likely_reading_is_a_case
; sr_verdicts: {"unknown": 1} max_ms=16.011 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:k| () Int)
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:k| 0))
(assert
 (let ((?x7 (* |v:m| |v:n|)))
 (>= ?x7 (- 1))))
(assert
 (let ((?x12 (* |v:m| |v:m|)))
 (>= ?x12 (- 1))))
(assert
 (>= |v:k| 2))
(assert
 (let (($x62 (= |v:k| 0)))
 (let (($x38 (>= |v:k| 0)))
 (let (($x58 (= $x38 (>= (div |v:n| 2) 0))))
 (let ((?x20 (div |v:n| 2)))
 (let (($x43 (= ?x20 0)))
 (or $x43 $x58 $x62)))))))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:k| 2))
(assert
 (>= |v:m| 2))
(assert
 (>= |v:n| 2))
(assert
 (let ((?x20 (div |v:n| 2)))
 (let ((?x21 (* |v:k| ?x20)))
 (let (($x27 (= ?x21 1)))
 (or $x27 (= (* |v:m| |v:m|) 0) (= (* |v:m| |v:m|) (+ (- 1) ?x21)))))))
(assert
 (or (= |v:k| (+ 2 (* 2 |v:m|))) (= |v:k| 3)))
(check-sat)

; file: queries/stratified_lia_mdo/003_70fcc20f0a.smt2
; sha256: 70fcc20f0a64a80f8b63bd666aecbff0b4bfa0d1cc47d1b13b663925d09ec414
; bucket: Stratified_LIA_MDO
; subtags: has_floor, has_mod, quadratic_only, single_var_interface
; dims: vars=3 (dim=3, idx=0, any=0) atoms=9 nl_atoms=3 max_deg=2
; entry_points: _all_alike, prove_condition
; caller_modules: cases
; workloads: tests/test_points.py::test_the_points_change_no_answer[Facts(a
; sr_verdicts: {"unsat": 4} max_ms=28.901 hit_largest_core=False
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
 (let ((?x8 (* |v:b| |v:c|)))
 (= |v:a| ?x8)))
(assert
 (>= |v:b| 2))
(assert
 (= 4 (* |v:a| |v:b|)))
(assert
 (not (= (mod (div |v:a| 2) 2) 0)))
(assert
 (let ((?x8 (* |v:b| |v:c|)))
 (= ?x8 |v:b|)))
(assert
 (= (mod |v:a| 4) 0))
(check-sat)

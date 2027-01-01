; file: queries/hard/254_cyclic_nia_a81ccc09b6.smt2
; sha256: a81ccc09b6dd0351439b0e3503d21339916b6950bd110c718c169d76ec85e6f3
; bucket: Mixed_Poly_Single_NL
; subtags: has_mod, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=12 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=18.438 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (= (mod |v:k| 3) 0))
(assert
 (>= (+ |v:k| (* (- 1) |v:m|)) 0))
(assert
 (>= |v:n| 2))
(assert
 (>= (+ |v:m| |v:n|) 0))
(assert
 (let ((?x17 (* |v:n| |v:n|)))
 (>= ?x17 (- 1))))
(assert
 (>= |v:k| 0))
(assert
 (>= |v:k| 2))
(assert
 (>= |v:m| 2))
(assert
 (>= |v:n| 2))
(assert
 (let ((?x17 (* |v:n| |v:n|)))
(= ?x17 (+ (- 1) |v:k|))))
(check-sat)

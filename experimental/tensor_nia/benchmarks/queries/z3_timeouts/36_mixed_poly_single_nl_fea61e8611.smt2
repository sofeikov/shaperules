; file: queries/hard/212_cyclic_nia_fea61e8611.smt2
; sha256: fea61e8611e4ab2e89832b13022d837dcbfa644553f240b53d2da1cac86feff9
; bucket: Mixed_Poly_Single_NL
; subtags: has_mod, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=9 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=22.416 hit_largest_core=False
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
 (let ((?x17 (* |v:n| |v:n|)))
(= ?x17 (+ (- 1) |v:k|))))
(check-sat)

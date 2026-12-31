; file: queries/hard/296_cyclic_nia_598869ca1d.smt2
; sha256: 598869ca1dad5faa3b813979e4f12fda693775fd9b2d182ec1212944cf24b42b
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=10 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_dot
; sr_verdicts: {"unknown": 1} max_ms=14.815 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:m| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:m| 0))
(assert
 (not (= |v:k| |v:n|)))
(assert
 (<= (+ |v:k| (* (- 2) |v:m|)) 0))
(assert
 (= |v:m| (+ 1 (* 2 |v:n|))))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:k| 2))
(assert
 (>= |v:m| 2))
(assert
 (let ((?x17 (* 3 |v:m|)))
(= ?x17 (+ (- 2) (* |v:k| |v:k|)))))
(check-sat)

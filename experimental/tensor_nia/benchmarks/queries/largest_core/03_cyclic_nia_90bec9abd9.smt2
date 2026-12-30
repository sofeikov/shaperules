; file: queries/hard/473_cyclic_nia_90bec9abd9.smt2
; sha256: 90bec9abd964f3a5b936de71370446564fa5c54597a8b41c4f9deae3aa6114c6
; bucket: Cyclic_NIA
; subtags: has_floor, has_power_gt1, nonlinear_in_floor
; dims: vars=7 (dim=7, idx=0, any=0) atoms=14 nl_atoms=4 max_deg=3
; entry_points: prove_poly
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_answers_do_not_depend_on_order_or_threads
; sr_verdicts: {"unsat": 3} max_ms=309.972 hit_largest_core=True
(set-logic QF_NIA)
(set-info :status unsat)
(declare-fun |v:b| () Int)
(declare-fun |v:d| () Int)
(declare-fun |v:e| () Int)
(declare-fun |v:a| () Int)
(declare-fun |v:y0| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:y1| () Int)
(assert
 (>= |v:b| 0))
(assert
 (>= |v:d| 0))
(assert
 (>= |v:e| 0))
(assert
 (>= |v:a| 0))
(assert
 (>= |v:y0| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:y1| 0))
(assert
 (let ((?x159 (+ |v:b| (* (- 4) (* |v:d| |v:d| |v:e|)) (* (- 8) (* |v:e| |v:a|)) (* (- 9) (* |v:b| |v:e|)))))
 (<= ?x159 0)))
(assert
 (>= |v:e| 1))
(assert
 (= 106 |v:y0|))
(assert
 (= |v:y0| (+ |v:c| (* 7 (* |v:d| |v:d| |v:e|)) (* 6 (* |v:e| |v:a|)))))
(assert
 (= 44 |v:y1|))
(assert
 (let ((?x77 (+ (* 7 (* |v:d| |v:e|)) (* |v:d| |v:c|) (* 6 (* |v:b| |v:b| |v:a|)))))
 (= |v:y1| ?x77)))
(assert
 (let ((?x52 (* |v:a| |v:c|)))
(let ((?x54 (* 2 |v:c|)))
(let ((?x138 (+ ?x54 ?x52 (div (+ |v:c| ?x52 (* |v:d| |v:d| |v:a|)) 2) (* 3 (* |v:d| |v:d| |v:a|)))))
(= 278 ?x138)))))
(check-sat)

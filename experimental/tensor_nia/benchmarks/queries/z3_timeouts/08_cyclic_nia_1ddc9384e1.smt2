; file: queries/hard/022_cyclic_nia_1ddc9384e1.smt2
; sha256: 1ddc9384e1597021d996cabb1e3dcf373a6be5a6812b6f945c10515556d492ff
; bucket: Cyclic_NIA
; subtags: disguised_factored_product, has_disjunction, has_floor, has_mod, nonlinear_in_floor, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=12 nl_atoms=4 max_deg=2
; entry_points: joint_unsat
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_sizes_tried_first_change_no_answer
; sr_verdicts: {"unknown": 4} max_ms=145.881 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:b| () Int)
(declare-fun |v:a| () Int)
(declare-fun |v:c| () Int)
(assert
 (>= |v:b| 0))
(assert
 (>= |v:a| 0))
(assert
 (>= |v:c| 0))
(assert
 (= (mod |v:b| 5) 0))
(assert
 (<= (+ |v:a| (* (- 1) (* |v:b| |v:c|)) (* 2 (* |v:b| |v:a|))) 0))
(assert
 (let ((?x166 (* 3 (div (+ 1 (* |v:b| |v:a|)) 3))))
 (let ((?x83 (div (+ 1 |v:a|) 2)))
 (let ((?x22 (* 3 |v:b|)))
 (let ((?x68 (+ ?x22 ?x83 ?x166)))
 (>= ?x68 (- 1)))))))
(assert
 (>= |v:a| 2))
(assert
 (>= |v:b| 2))
(assert
 (>= |v:c| 2))
(assert
 (let ((?x166 (* 3 (div (+ 1 (* |v:b| |v:a|)) 3))))
 (let ((?x83 (div (+ 1 |v:a|) 2)))
 (let ((?x22 (* 3 |v:b|)))
 (let ((?x113 (+ 1 ?x22 ?x83 ?x166)))
 (let ((?x15 (* |v:b| |v:c|)))
 (let ((?x17 (* (- 1) |v:a|)))
 (let ((?x148 (+ ?x17 ?x15 (* (- 2) (* |v:b| |v:a|)))))
 (or (= (+ ?x22 ?x83 ?x166) 0) (= ?x148 1) (= ?x148 ?x113))))))))))
(assert
 (= |v:a| |v:b|))
(check-sat)

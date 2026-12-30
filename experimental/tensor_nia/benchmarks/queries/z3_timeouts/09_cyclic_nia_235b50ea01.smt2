; file: queries/hard/033_cyclic_nia_235b50ea01.smt2
; sha256: 235b50ea01f540998e6915da46f7af3c406bfea3cffb06d85371b2a54b94d885
; bucket: Cyclic_NIA
; subtags: disguised_factored_product, has_disjunction, has_floor, nonlinear_in_floor, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=12 nl_atoms=5 max_deg=2
; entry_points: joint_unsat
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_sizes_tried_first_change_no_answer
; sr_verdicts: {"unknown": 2} max_ms=94.506 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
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
 (<= (+ |v:a| (* 2 (* |v:a| |v:b|)) (* (- 3) (* |v:b| |v:c|))) 0))
(assert
 (let ((?x67 (div (+ 1 |v:a|) 2)))
 (let ((?x143 (* 3 (div (+ 1 (* |v:a| |v:b|)) 3))))
 (let ((?x12 (* 3 |v:b|)))
 (let ((?x112 (+ ?x12 ?x143 ?x67)))
 (>= ?x112 (- 1)))))))
(assert
 (>= |v:a| 2))
(assert
 (>= |v:b| 2))
(assert
 (>= |v:c| 2))
(assert
 (let ((?x67 (div (+ 1 |v:a|) 2)))
 (let ((?x143 (* 3 (div (+ 1 (* |v:a| |v:b|)) 3))))
 (let ((?x12 (* 3 |v:b|)))
 (let ((?x91 (+ 1 ?x12 ?x143 ?x67)))
 (let ((?x15 (* (- 1) |v:a|)))
 (let ((?x109 (+ ?x15 (* (- 2) (* |v:a| |v:b|)) (* 3 (* |v:b| |v:c|)))))
 (or (= ?x109 1) (= (+ ?x12 ?x143 ?x67) 0) (= ?x109 ?x91)))))))))
(assert
 (= |v:a| |v:b|))
(check-sat)

; file: queries/cyclic_nia/045_3f4386992b.smt2
; sha256: 3f4386992b2c1bf3e8a62d4cbe3fbd01387ae63edf952768de1a9c5070a7d7ae
; bucket: Cyclic_NIA
; subtags: disguised_factored_product, has_disjunction, has_floor, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=10 nl_atoms=3 max_deg=2
; entry_points: joint_unsat
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_sizes_tried_first_change_no_answer
; sr_verdicts: {"sat": 2} max_ms=19.53 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status sat)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:a| () Int)
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:a| 0))
(assert
 (let ((?x8 (div |v:c| 3)))
 (let ((?x57 (* |v:b| ?x8)))
 (>= ?x57 0))))
(assert
 (let ((?x91 (* 2 (* |v:a| |v:a|))))
 (let ((?x8 (div |v:c| 3)))
 (let ((?x57 (* |v:b| ?x8)))
 (let ((?x76 (* (- 2) ?x57)))
 (let ((?x78 (* 3 (* |v:b| |v:a|))))
 (let ((?x101 (+ ?x78 ?x76 ?x91)))
 (>= ?x101 (- 1)))))))))
(assert
 (>= |v:a| 2))
(assert
 (>= |v:b| 2))
(assert
 (>= |v:c| 2))
(assert
 (let ((?x91 (* 2 (* |v:a| |v:a|))))
 (let ((?x8 (div |v:c| 3)))
 (let ((?x57 (* |v:b| ?x8)))
 (let ((?x76 (* (- 2) ?x57)))
 (let ((?x78 (* 3 (* |v:b| |v:a|))))
 (let ((?x101 (+ ?x78 ?x76 ?x91)))
 (or (= (* 6 ?x57) (+ 1 ?x78 ?x91)) (= ?x101 0)))))))))
(assert
 (= |v:a| |v:b|))
(check-sat)

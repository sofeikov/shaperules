; file: queries/hard/475_cyclic_nia_10b965c8e6.smt2
; sha256: 10b965c8e601e420d2a805ac2de890c6448fc23c889a7aeb7ca01eb9bb8c862d
; bucket: Cyclic_NIA
; subtags: has_floor, has_power_gt1, nonlinear_in_floor
; dims: vars=8 (dim=8, idx=0, any=0) atoms=16 nl_atoms=4 max_deg=3
; entry_points: unique_from_stated
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_answers_do_not_depend_on_order_or_threads
; sr_verdicts: {"unsat": 3} max_ms=196.541 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unsat)
(declare-fun |v:a| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:d| () Int)
(declare-fun |v:e| () Int)
(declare-fun |v:y0| () Int)
(declare-fun |v:y1| () Int)
(declare-fun |v:y2| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:d| 0))
(assert
 (>= |v:e| 0))
(assert
 (>= |v:y0| 0))
(assert
 (>= |v:y1| 0))
(assert
 (>= |v:y2| 0))
(assert
 (>= |v:b| 3))
(assert
 (let ((?x81 (* |v:a| |v:a| |v:e|)))
 (let ((?x17 (* 2 |v:b|)))
 (let ((?x85 (+ ?x17 ?x81)))
 (let ((?x86 (div ?x85 3)))
 (let ((?x92 (* (- 1) ?x86)))
 (let ((?x82 (* |v:b| |v:c|)))
 (let ((?x91 (* (- 3) ?x82)))
 (let ((?x89 (* (- 1) ?x81)))
 (let ((?x93 (+ |v:e| ?x89 ?x91 ?x92)))
 (<= ?x93 0)))))))))))
(assert
 (= 221 |v:y0|))
(assert
 (let ((?x83 (* |v:a| |v:c|)))
 (let ((?x87 (* 2 ?x83)))
 (let ((?x29 (* 9 |v:b|)))
 (let ((?x95 (+ ?x29 |v:d| ?x87)))
 (= |v:y0| ?x95))))))
(assert
 (= 15 |v:y1|))
(assert
 (let ((?x99 (* |v:c| |v:c|)))
 (let ((?x100 (* 2 ?x99)))
 (let ((?x97 (* |v:a| |v:e|)))
 (let ((?x98 (* 2 ?x97)))
 (let ((?x12 (* |v:a| |v:a|)))
 (let ((?x101 (+ ?x12 ?x98 ?x100)))
 (let ((?x102 (div ?x101 5)))
 (let ((?x103 (+ ?x12 ?x102)))
 (= |v:y1| ?x103))))))))))
(assert
 (= 271 |v:y2|))
(assert
 (let ((?x107 (* |v:a| |v:b| |v:d|)))
(let ((?x108 (* 7 ?x107)))
(let ((?x105 (+ |v:b| |v:c| ?x108)))
(= |v:y2| ?x105)))))
(check-sat)

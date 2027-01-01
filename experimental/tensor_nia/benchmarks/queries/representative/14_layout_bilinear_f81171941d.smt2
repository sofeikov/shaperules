; file: queries/hard/065_layout_bilinear_f81171941d.smt2
; sha256: f81171941d01f03d16ea5c0aa75629ed0f88c8231dd33d6c8f2c369f22f22265
; bucket: Layout_Bilinear
; subtags: none
; dims: vars=9 (dim=3, idx=6, any=0) atoms=18 nl_atoms=3 max_deg=3
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_overlap.py::test_overlap_of_views
; sr_verdicts: {"unknown": 1} max_ms=49.332 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: j:1| () Int)
(declare-fun |v: j:2| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v: i:0| 0))
(assert
 (>= |v: i:1| 0))
(assert
 (>= |v: i:2| 0))
(assert
 (>= |v: j:0| 0))
(assert
 (>= |v: j:1| 0))
(assert
 (>= |v: j:2| 0))
(assert
 (>= |v:k| 6))
(assert
 (>= |v:n| 4))
(assert
 (not (<= (+ (* 3 |v:m|) (* (- 1) |v: i:0|)) 0)))
(assert
 (not (>= |v: i:1| 2)))
(assert
 (not (<= (+ (* |v:k| |v:n|) (* (- 1) |v: i:2|)) 0)))
(assert
 (not (<= (+ (* 3 |v:m|) (* (- 1) |v: j:0|)) 0)))
(assert
 (not (>= |v: j:1| 2)))
(assert
 (not (<= (+ (* |v:k| |v:n|) (* (- 1) |v: j:2|)) 0)))
(assert
 (let ((?x65 (* 2 (* |v:k| |v:n| |v: j:0|))))
(let ((?x58 (* 2 (* |v:k| |v:n| |v: i:0|))))
(= (+ |v: i:2| ?x58 (* |v:k| |v:n| |v: i:1|)) (+ |v: j:2| ?x65 (* |v:k| |v:n| |v: j:1|))))))
(check-sat)

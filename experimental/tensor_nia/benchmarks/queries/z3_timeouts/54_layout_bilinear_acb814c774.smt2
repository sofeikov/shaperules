; file: queries/hard/399_layout_bilinear_acb814c774.smt2
; sha256: acb814c7748f83fc0dc5fae67089476d3382abf1535b9d04729019b8dc7101e4
; bucket: Layout_Bilinear
; subtags: has_power_gt1, quadratic_only
; dims: vars=7 (dim=3, idx=4, any=0) atoms=15 nl_atoms=1 max_deg=2
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_overlap.py::test_overlap_of_two_picks
; sr_verdicts: {"unknown": 1} max_ms=9.661 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: j:1| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v: i:0| 0))
(assert
 (>= |v: i:1| 0))
(assert
 (>= |v: j:0| 0))
(assert
 (>= |v: j:1| 0))
(assert
 (>= |v:k| 6))
(assert
 (>= |v:m| 6))
(assert
 (>= |v:n| 6))
(assert
 (not (<= (+ |v:n| (* (- 1) |v: i:0|)) 0)))
(assert
 (not (<= (+ |v:n| (* (- 1) |v: i:1|)) 0)))
(assert
 (not (>= |v: j:0| 2)))
(assert
 (not (>= |v: j:1| 3)))
(assert
 (let ((?x127 (* 3 (* |v:n| |v: j:0|))))
(let ((?x111 (* 6 |v: j:0|)))
(let ((?x87 (* 3 (* |v:n| |v: i:0|))))
(let ((?x95 (* 6 |v: i:0|)))
(= (+ ?x95 (* 3 |v: i:1|) ?x87) (+ (- 17) ?x111 |v: j:1| (* 3 (* |v:n| |v:n|)) ?x127)))))))
(check-sat)

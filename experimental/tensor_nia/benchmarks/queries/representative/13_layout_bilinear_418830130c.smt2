; file: queries/hard/054_layout_bilinear_418830130c.smt2
; sha256: 418830130c20f032b54b43fbd7b8662f5dcfab32f331b332cccc0d3c4dd1bc53
; bucket: Layout_Bilinear
; subtags: has_power_gt1, strict_offset_pm1
; dims: vars=6 (dim=1, idx=5, any=0) atoms=13 nl_atoms=1 max_deg=3
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks
; sr_verdicts: {"unknown": 1} max_ms=54.868 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: j:2| () Int)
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
 (>= |v: j:2| 0))
(assert
 (not (<= (+ (* 2 |v:m|) (* (- 1) |v: i:0|)) 2)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:2|)) (- 1))))
(assert
 (not (<= (+ (* 2 |v:m|) (* (- 1) |v: j:0|)) 2)))
(assert
 (>= |v:m| 0))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:2|)) (- 1))))
(assert
 (let ((?x150 (* |v:m| |v:m| |v: j:0|)))
(let ((?x147 (* 2 (* |v:m| |v: j:0|))))
(let ((?x11 (* 3 |v:m|)))
(let ((?x93 (* |v:m| |v: i:1|)))
(let ((?x146 (* (- 1) (* |v:m| |v:m| |v: i:0|))))
(let ((?x107 (* (- 2) (* |v:m| |v: i:0|))))
(let ((?x102 (* (- 1) |v: i:0|)))
(let ((?x83 (+ ?x102 |v: i:1| |v: i:2| (* 2 (* |v:m| |v:m|)) ?x107 ?x146 ?x93 (* 2 (* |v:m| |v:m| |v:m|)))))
(= ?x83 (+ 3 ?x11 |v: j:0| |v: j:2| ?x147 ?x150)))))))))))
(check-sat)

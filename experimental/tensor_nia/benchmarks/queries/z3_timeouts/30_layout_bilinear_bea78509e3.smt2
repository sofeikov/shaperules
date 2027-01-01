; file: queries/hard/155_layout_bilinear_bea78509e3.smt2
; sha256: bea78509e343710118834b5f7905d969a7e0c59681c52238c84901b365ee8d79
; bucket: Layout_Bilinear
; subtags: has_disjunction, has_power_gt1, strict_offset_pm1
; dims: vars=7 (dim=1, idx=6, any=0) atoms=20 nl_atoms=1 max_deg=3
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks_of_short_axes
; sr_verdicts: {"unknown": 1} max_ms=28.796 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: j:2| () Int)
(assert
 (>= |v:m| 0))
(assert
 (>= |v: i:0| 0))
(assert
 (>= |v: j:0| 0))
(assert
 (>= |v: i:1| 0))
(assert
 (>= |v: j:1| 0))
(assert
 (>= |v: i:2| 0))
(assert
 (>= |v: j:2| 0))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:0|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:0|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:1|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:2|)) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:2|)) 0)))
(assert
 (let (($x103 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))))
 (let (($x47 (= |v: i:1| |v: j:1|)))
 (let (($x44 (= |v: i:0| |v: j:0|)))
 (let (($x76 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x76 (and $x44 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x44 $x47 $x103)))))))
(assert
 (let ((?x84 (* (- 1) (* |v:m| |v:m| |v: i:2|))))
(let ((?x132 (* |v:m| |v: i:1|)))
(let ((?x130 (* (- 2) (* |v:m| |v: i:2|))))
(let ((?x117 (* (- 1) |v: i:2|)))
(let ((?x6 (* |v:m| |v:m|)))
(let ((?x9 (* (- 1) |v:m|)))
(let ((?x170 (+ ?x9 ?x6 |v: i:0| |v: i:1| ?x117 ?x130 ?x132 (* |v:m| |v:m| |v:m|) ?x84)))
(= ?x170 (+ 1 |v: j:0| |v: j:1| (* |v:m| |v: j:1|)))))))))))
(check-sat)

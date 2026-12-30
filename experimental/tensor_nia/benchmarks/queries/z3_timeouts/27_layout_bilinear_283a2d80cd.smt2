; file: queries/hard/139_layout_bilinear_283a2d80cd.smt2
; sha256: 283a2d80cd6d75beb196e896201714008a1d4b0f4470461b841210ef9c1a1f2e
; bucket: Layout_Bilinear
; subtags: has_disjunction, has_power_gt1, strict_offset_pm1
; dims: vars=7 (dim=1, idx=6, any=0) atoms=20 nl_atoms=1 max_deg=3
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks_of_short_axes
; sr_verdicts: {"unknown": 1} max_ms=31.862 hit_largest_core=False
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
 (not (<= (+ |v:m| (* (- 1) |v: i:0|)) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:0|)) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:1|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:2|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:2|)) (- 1))))
(assert
 (let (($x115 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))))
 (let (($x52 (= |v: i:1| |v: j:1|)))
 (let (($x49 (= |v: i:0| |v: j:0|)))
 (let (($x128 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x128 (and $x49 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x49 $x52 $x115)))))))
(assert
 (let ((?x152 (* (- 1) (* |v:m| |v:m| |v: j:0|))))
(let ((?x150 (* |v:m| |v: j:1|)))
(let ((?x95 (* (- 2) (* |v:m| |v: j:0|))))
(let ((?x66 (* (- 1) |v: j:0|)))
(let ((?x110 (+ (- 2) ?x66 |v: j:1| |v: j:2| ?x95 ?x150 (* |v:m| |v:m| |v:m|) ?x152)))
(let ((?x165 (* |v:m| |v: i:1|)))
(let ((?x92 (* 2 (* |v:m| |v: i:0|))))
(let ((?x84 (* |v:m| |v:m| |v: i:0|)))
(= (+ (* 3 |v:m|) |v: i:0| |v: i:1| |v: i:2| ?x84 ?x92 ?x165) ?x110))))))))))
(check-sat)

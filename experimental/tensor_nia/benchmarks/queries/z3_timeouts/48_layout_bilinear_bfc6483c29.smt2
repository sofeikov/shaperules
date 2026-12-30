; file: queries/hard/289_layout_bilinear_bfc6483c29.smt2
; sha256: bfc6483c29b2eec3d68b854c493e0e1260fefbcceb3901a21574b64ce14dc2fc
; bucket: Layout_Bilinear
; subtags: has_disjunction, has_power_gt1, strict_offset_pm1
; dims: vars=8 (dim=2, idx=6, any=0) atoms=23 nl_atoms=1 max_deg=3
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks_of_short_axes
; sr_verdicts: {"unknown": 1} max_ms=15.257 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: j:2| () Int)
(assert
 (>= |v:k| 0))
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
 (>= |v:k| 3))
(assert
 (>= |v:m| 1))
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
 (let (($x162 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))))
 (let (($x51 (= |v: i:1| |v: j:1|)))
 (let (($x48 (= |v: i:0| |v: j:0|)))
 (let (($x95 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x95 (and $x48 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x48 $x51 $x162)))))))
(assert
 (let ((?x138 (* |v:m| |v: i:1|)))
(let ((?x152 (* (- 1) (* |v:m| |v:m| |v: i:2|))))
(let ((?x170 (* (- 2) (* |v:m| |v: i:2|))))
(let ((?x146 (* (- 1) |v: i:2|)))
(let ((?x11 (* |v:m| |v:m|)))
(let ((?x14 (* (- 1) |v:m|)))
(let ((?x135 (+ ?x14 ?x11 |v: i:0| |v: i:1| ?x146 ?x170 (* |v:m| |v:m| |v:m|) ?x152 ?x138)))
(= ?x135 (+ 1 |v: j:0| |v: j:1| (* |v:m| |v: j:1|)))))))))))
(check-sat)

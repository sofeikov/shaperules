; file: queries/hard/077_layout_bilinear_c28e7cf3e5.smt2
; sha256: c28e7cf3e511034a4af61255652987c8248c162c186fac106b4eabc4aa13bf0c
; bucket: Layout_Bilinear
; subtags: has_disjunction, has_power_gt1, strict_offset_pm1
; dims: vars=8 (dim=2, idx=6, any=0) atoms=21 nl_atoms=1 max_deg=3
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks_of_short_axes
; sr_verdicts: {"unknown": 1} max_ms=45.759 hit_largest_core=False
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
 (not (<= (+ |v:k| (* (- 1) |v: i:0|)) 0)))
(assert
 (not (<= (+ |v:k| (* (- 1) |v: j:0|)) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) 2)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:1|)) 2)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:2|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:2|)) (- 1))))
(assert
 (let (($x151 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))))
 (let (($x49 (= |v: i:1| |v: j:1|)))
 (let (($x46 (= |v: i:0| |v: j:0|)))
 (let (($x166 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x166 (and $x46 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x46 $x49 $x151)))))))
(assert
 (let ((?x114 (* (- 1) (* |v:m| |v: i:0|))))
(let ((?x65 (* (- 1) (* |v:m| |v: i:1|))))
(let ((?x64 (* (- 1) (* |v:m| |v:m| |v: i:0|))))
(let ((?x145 (* (- 1) |v: i:2|)))
(let ((?x140 (* (- 1) |v: i:1|)))
(let ((?x7 (* |v:k| |v:m|)))
(let ((?x142 (+ (* (- 2) |v:m|) ?x7 ?x140 ?x145 ?x64 ?x65 (* |v:k| |v:m| |v:m|) ?x114)))
(= ?x142 (+ 2 (* |v:m| |v:m|) |v: j:1| |v: j:2| (* |v:m| |v: j:1|)))))))))))
(check-sat)

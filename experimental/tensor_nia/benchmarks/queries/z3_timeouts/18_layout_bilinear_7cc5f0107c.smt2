; file: queries/hard/083_layout_bilinear_7cc5f0107c.smt2
; sha256: 7cc5f0107c0d15756d1671e685d36520ed2259efc56bf0d654d50cbcd5f217d3
; bucket: Layout_Bilinear
; subtags: has_disjunction, quadratic_only
; dims: vars=7 (dim=3, idx=4, any=0) atoms=18 nl_atoms=1 max_deg=2
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks
; sr_verdicts: {"unknown": 1} max_ms=43.53 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: i:1| () Int)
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
 (>= |v: j:0| 0))
(assert
 (>= |v: i:1| 0))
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
 (not (<= (+ |v:n| (* (- 1) |v: j:0|)) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) 1)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:1|)) 1)))
(assert
 (let (($x61 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))))
 (let (($x34 (= |v: i:0| |v: j:0|)))
 (let (($x93 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x93 (and $x34 $x61))))))
(assert
 (let ((?x54 (* (- 1) (* |v:n| |v: i:1|))))
(let ((?x12 (* |v:m| |v:n|)))
(= (+ (* (- 3) |v:n|) ?x12 |v: i:0| ?x54) (- 1)))))
(check-sat)

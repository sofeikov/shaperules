; file: queries/hard/038_layout_bilinear_ceeb25a687.smt2
; sha256: ceeb25a6872f195e23090db9db432f320cb6cea2e9396d2e5ca675e2092b3c0f
; bucket: Layout_Bilinear
; subtags: has_disjunction, quadratic_only
; dims: vars=6 (dim=2, idx=4, any=0) atoms=14 nl_atoms=1 max_deg=2
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks
; sr_verdicts: {"unknown": 1} max_ms=73.37 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:1| () Int)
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
 (not (<= (+ |v:n| (* (- 1) |v: i:0|)) 0)))
(assert
 (not (<= (+ |v:n| (* (- 1) |v: j:0|)) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) 1)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:1|)) 1)))
(assert
 (let (($x58 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))))
 (let (($x29 (= |v: i:0| |v: j:0|)))
 (let (($x73 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x73 (and $x29 $x58))))))
(assert
 (let ((?x88 (* (- 1) (* |v:n| |v: i:1|))))
(let ((?x7 (* |v:m| |v:n|)))
(= (+ (* (- 3) |v:n|) ?x7 |v: i:0| ?x88) (- 1)))))
(check-sat)

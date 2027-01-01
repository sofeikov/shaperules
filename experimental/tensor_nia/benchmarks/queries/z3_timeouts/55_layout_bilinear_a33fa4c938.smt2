; file: queries/hard/403_layout_bilinear_a33fa4c938.smt2
; sha256: a33fa4c93844f130eba9ff8f35249ec56facb12e21394674ed785ff149935b62
; bucket: Layout_Bilinear
; subtags: has_power_gt1, quadratic_only
; dims: vars=6 (dim=3, idx=3, any=0) atoms=13 nl_atoms=1 max_deg=2
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_overlap.py::test_overlap_of_two_picks
; sr_verdicts: {"unknown": 1} max_ms=9.528 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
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
 (not (>= |v: j:0| 2)))
(assert
 (not (>= |v: j:1| 3)))
(assert
 (let ((?x75 (* 3 (* |v:n| |v: j:0|))))
(let ((?x98 (* 6 |v: j:0|)))
(= (+ (* 3 |v:n|) (* 6 |v: i:0|) (* 3 (* |v:n| |v: i:0|))) (+ (- 8) ?x98 |v: j:1| (* 3 (* |v:n| |v:n|)) ?x75)))))
(check-sat)

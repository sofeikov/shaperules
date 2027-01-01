; file: queries/hard/414_layout_bilinear_f5a32d773c.smt2
; sha256: f5a32d773c912b315d387aa379af322372fc107caf4675a5fdaf6ac2095fc075
; bucket: Layout_Bilinear
; subtags: has_power_gt1, quadratic_only
; dims: vars=5 (dim=1, idx=4, any=0) atoms=10 nl_atoms=1 max_deg=2
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_overlap.py::test_overlap_of_two_picks
; sr_verdicts: {"unknown": 1} max_ms=8.922 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: j:1| () Int)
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
 (not (<= (+ |v:n| (* (- 1) |v: i:0|)) 0)))
(assert
 (not (<= (+ |v:n| (* (- 1) |v: i:1|)) 0)))
(assert
 (not (>= |v: j:0| 2)))
(assert
 (not (>= |v: j:1| 3)))
(assert
 (let ((?x98 (* 3 (* |v:n| |v: j:0|))))
(let ((?x60 (* 6 |v: j:0|)))
(let ((?x71 (* 3 (* |v:n| |v: i:0|))))
(let ((?x66 (* 6 |v: i:0|)))
(= (+ ?x66 (* 3 |v: i:1|) ?x71) (+ (- 17) ?x60 |v: j:1| ?x98 (* 3 (* |v:n| |v:n|)))))))))
(check-sat)

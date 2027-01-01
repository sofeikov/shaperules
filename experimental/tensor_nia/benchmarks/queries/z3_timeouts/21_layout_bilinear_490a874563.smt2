; file: queries/hard/108_layout_bilinear_490a874563.smt2
; sha256: 490a8745637d306b03befe179e377a59e642a523c7e39df194b5747e94c1a2f6
; bucket: Layout_Bilinear
; subtags: none
; dims: vars=24 (dim=8, idx=16, any=0) atoms=49 nl_atoms=1 max_deg=8
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"unknown": 1} max_ms=38.636 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x0| () Int)
(declare-fun |v:x1| () Int)
(declare-fun |v:x2| () Int)
(declare-fun |v:x3| () Int)
(declare-fun |v:x4| () Int)
(declare-fun |v:x5| () Int)
(declare-fun |v:x6| () Int)
(declare-fun |v:x7| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: i:3| () Int)
(declare-fun |v: i:4| () Int)
(declare-fun |v: i:5| () Int)
(declare-fun |v: i:6| () Int)
(declare-fun |v: i:7| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: j:1| () Int)
(declare-fun |v: j:2| () Int)
(declare-fun |v: j:3| () Int)
(declare-fun |v: j:4| () Int)
(declare-fun |v: j:5| () Int)
(declare-fun |v: j:6| () Int)
(declare-fun |v: j:7| () Int)
(assert
 (>= |v:x0| 0))
(assert
 (>= |v:x1| 0))
(assert
 (>= |v:x2| 0))
(assert
 (>= |v:x3| 0))
(assert
 (>= |v:x4| 0))
(assert
 (>= |v:x5| 0))
(assert
 (>= |v:x6| 0))
(assert
 (>= |v:x7| 0))
(assert
 (>= |v: i:0| 0))
(assert
 (>= |v: i:1| 0))
(assert
 (>= |v: i:2| 0))
(assert
 (>= |v: i:3| 0))
(assert
 (>= |v: i:4| 0))
(assert
 (>= |v: i:5| 0))
(assert
 (>= |v: i:6| 0))
(assert
 (>= |v: i:7| 0))
(assert
 (>= |v: j:0| 0))
(assert
 (>= |v: j:1| 0))
(assert
 (>= |v: j:2| 0))
(assert
 (>= |v: j:3| 0))
(assert
 (>= |v: j:4| 0))
(assert
 (>= |v: j:5| 0))
(assert
 (>= |v: j:6| 0))
(assert
 (>= |v: j:7| 0))
(assert
 (>= |v:x0| 2))
(assert
 (>= |v:x1| 2))
(assert
 (>= |v:x2| 2))
(assert
 (>= |v:x3| 2))
(assert
 (>= |v:x4| 2))
(assert
 (>= |v:x5| 2))
(assert
 (>= |v:x6| 2))
(assert
 (>= |v:x7| 2))
(assert
 (not (<= (+ |v:x0| (* (- 1) |v: i:0|)) 1)))
(assert
 (not (<= (+ |v:x1| (* (- 1) |v: i:1|)) 0)))
(assert
 (not (<= (+ |v:x2| (* (- 1) |v: i:2|)) 0)))
(assert
 (not (<= (+ |v:x3| (* (- 1) |v: i:3|)) 0)))
(assert
 (not (<= (+ |v:x4| (* (- 1) |v: i:4|)) 0)))
(assert
 (not (<= (+ |v:x5| (* (- 1) |v: i:5|)) 0)))
(assert
 (not (<= (+ |v:x6| (* (- 1) |v: i:6|)) 0)))
(assert
 (not (<= (+ |v:x7| (* (- 1) |v: i:7|)) 0)))
(assert
 (not (<= (+ |v:x0| (* (- 1) |v: j:0|)) 1)))
(assert
 (not (<= (+ |v:x1| (* (- 1) |v: j:1|)) 0)))
(assert
 (not (<= (+ |v:x2| (* (- 1) |v: j:2|)) 0)))
(assert
 (not (<= (+ |v:x3| (* (- 1) |v: j:3|)) 0)))
(assert
 (not (<= (+ |v:x4| (* (- 1) |v: j:4|)) 0)))
(assert
 (not (<= (+ |v:x5| (* (- 1) |v: j:5|)) 0)))
(assert
 (not (<= (+ |v:x6| (* (- 1) |v: j:6|)) 0)))
(assert
 (not (<= (+ |v:x7| (* (- 1) |v: j:7|)) 0)))
(assert
 (let ((?x159 (+ |v: j:7| (* |v:x6| |v:x7| |v: j:5|) (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: j:0|) (* |v:x4| |v:x5| |v:x6| |v:x7| |v: j:3|) (* |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: j:2|) (* |v:x5| |v:x6| |v:x7| |v: j:4|) (* |v:x7| |v: j:6|) (* |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: j:1|))))
(let ((?x154 (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
(let ((?x220 (+ |v: i:7| (* |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: i:2|) (* |v:x5| |v:x6| |v:x7| |v: i:4|) ?x154 (* |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: i:1|) (* |v:x4| |v:x5| |v:x6| |v:x7| |v: i:3|) (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: i:0|) (* |v:x6| |v:x7| |v: i:5|) (* |v:x7| |v: i:6|))))
(= ?x220 ?x159)))))
(check-sat)

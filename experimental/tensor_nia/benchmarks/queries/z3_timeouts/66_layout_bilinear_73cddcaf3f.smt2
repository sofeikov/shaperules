; file: queries/layout_bilinear/004_73cddcaf3f.smt2
; sha256: 73cddcaf3f1fa9615868f8c40816f316d2c828c193f1e54353b16ab641e03d50
; bucket: Layout_Bilinear
; subtags: has_product_split
; dims: vars=48 (dim=16, idx=32, any=0) atoms=81 nl_atoms=1 max_deg=16
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"sat": 1} max_ms=38.803 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status sat)
(declare-fun |v:x1| () Int)
(declare-fun |v:x10| () Int)
(declare-fun |v:x11| () Int)
(declare-fun |v:x12| () Int)
(declare-fun |v:x13| () Int)
(declare-fun |v:x14| () Int)
(declare-fun |v:x15| () Int)
(declare-fun |v:x2| () Int)
(declare-fun |v:x3| () Int)
(declare-fun |v:x4| () Int)
(declare-fun |v:x5| () Int)
(declare-fun |v:x6| () Int)
(declare-fun |v:x7| () Int)
(declare-fun |v:x8| () Int)
(declare-fun |v:x9| () Int)
(declare-fun |v:x0| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: i:3| () Int)
(declare-fun |v: i:4| () Int)
(declare-fun |v: i:5| () Int)
(declare-fun |v: i:6| () Int)
(declare-fun |v: i:7| () Int)
(declare-fun |v: i:8| () Int)
(declare-fun |v: i:9| () Int)
(declare-fun |v: i:10| () Int)
(declare-fun |v: i:11| () Int)
(declare-fun |v: i:12| () Int)
(declare-fun |v: i:13| () Int)
(declare-fun |v: i:14| () Int)
(declare-fun |v: i:15| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: j:1| () Int)
(declare-fun |v: j:2| () Int)
(declare-fun |v: j:3| () Int)
(declare-fun |v: j:4| () Int)
(declare-fun |v: j:5| () Int)
(declare-fun |v: j:6| () Int)
(declare-fun |v: j:7| () Int)
(declare-fun |v: j:8| () Int)
(declare-fun |v: j:9| () Int)
(declare-fun |v: j:10| () Int)
(declare-fun |v: j:11| () Int)
(declare-fun |v: j:12| () Int)
(declare-fun |v: j:13| () Int)
(declare-fun |v: j:14| () Int)
(declare-fun |v: j:15| () Int)
(declare-fun |p:0| () Int)
(declare-fun |p:1| () Int)
(declare-fun |p:2| () Int)
(assert
 (>= |v:x1| 0))
(assert
 (>= |v:x10| 0))
(assert
 (>= |v:x11| 0))
(assert
 (>= |v:x12| 0))
(assert
 (>= |v:x13| 0))
(assert
 (>= |v:x14| 0))
(assert
 (>= |v:x15| 0))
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
 (>= |v:x8| 0))
(assert
 (>= |v:x9| 0))
(assert
 (>= |v:x0| 0))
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
 (>= |v: i:8| 0))
(assert
 (>= |v: i:9| 0))
(assert
 (>= |v: i:10| 0))
(assert
 (>= |v: i:11| 0))
(assert
 (>= |v: i:12| 0))
(assert
 (>= |v: i:13| 0))
(assert
 (>= |v: i:14| 0))
(assert
 (>= |v: i:15| 0))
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
 (>= |v: j:8| 0))
(assert
 (>= |v: j:9| 0))
(assert
 (>= |v: j:10| 0))
(assert
 (>= |v: j:11| 0))
(assert
 (>= |v: j:12| 0))
(assert
 (>= |v: j:13| 0))
(assert
 (>= |v: j:14| 0))
(assert
 (>= |v: j:15| 0))
(assert
 (let ((?x496 (* |v:x1| |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (= |p:0| ?x496)))
(assert
 (let ((?x33 (* |v:x8| |v:x9|)))
 (= |p:1| ?x33)))
(assert
 (let ((?x648 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8|)))
 (= |p:2| ?x648)))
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
 (not (<= (+ |v:x8| (* (- 1) |v: i:8|)) 0)))
(assert
 (not (<= (+ |v:x9| (* (- 1) |v: i:9|)) 0)))
(assert
 (not (<= (+ |v:x10| (* (- 1) |v: i:10|)) 0)))
(assert
 (not (<= (+ |v:x11| (* (- 1) |v: i:11|)) 0)))
(assert
 (not (<= (+ |v:x12| (* (- 1) |v: i:12|)) 0)))
(assert
 (not (<= (+ |v:x13| (* (- 1) |v: i:13|)) 0)))
(assert
 (not (<= (+ |v:x14| (* (- 1) |v: i:14|)) 0)))
(assert
 (not (<= (+ |v:x15| (* (- 1) |v: i:15|)) 0)))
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
 (not (<= (+ |v:x8| (* (- 1) |v: j:8|)) 0)))
(assert
 (not (<= (+ |v:x9| (* (- 1) |v: j:9|)) 0)))
(assert
 (not (<= (+ |v:x10| (* (- 1) |v: j:10|)) 0)))
(assert
 (not (<= (+ |v:x11| (* (- 1) |v: j:11|)) 0)))
(assert
 (not (<= (+ |v:x12| (* (- 1) |v: j:12|)) 0)))
(assert
 (not (<= (+ |v:x13| (* (- 1) |v: j:13|)) 0)))
(assert
 (not (<= (+ |v:x14| (* (- 1) |v: j:14|)) 0)))
(assert
 (not (<= (+ |v:x15| (* (- 1) |v: j:15|)) 0)))
(assert
 (let ((?x514 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:3|)))
(let ((?x513 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:2|)))
(let ((?x479 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:5|)))
(let ((?x468 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:4|)))
(let ((?x450 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: j:6|)))
(let ((?x412 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: j:7|)))
(let ((?x382 (+ |v: j:15| (* |v:x14| |v:x15| |v: j:13|) (* |v:x15| |v: j:14|) (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:10|) (* |v:x12| |v:x13| |v:x14| |v:x15| |v: j:11|) (* |v:x13| |v:x14| |v:x15| |v: j:12|) ?x412 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:9|) ?x450 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: j:8|) ?x468 ?x479 (* |v:x9| |p:2| |v: j:1|) (* |p:0| |p:1| |v: j:0|) ?x513 ?x514)))
(let ((?x539 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:3|)))
(let ((?x538 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:2|)))
(let ((?x433 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: i:7|)))
(let ((?x410 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: i:6|)))
(let ((?x307 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:5|)))
(let ((?x298 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:4|)))
(let ((?x35 (* |p:0| |p:1|)))
(let ((?x507 (+ ?x35 |v: i:15| ?x298 ?x307 (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:10|) (* |v:x12| |v:x13| |v:x14| |v:x15| |v: i:11|) ?x410 ?x433 (* |v:x13| |v:x14| |v:x15| |v: i:12|) (* |v:x14| |v:x15| |v: i:13|) (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:9|) (* |v:x15| |v: i:14|) (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: i:8|) ?x538 ?x539 (* |v:x9| |v: i:1| |p:2|) (* |p:0| |p:1| |v: i:0|))))
(= ?x507 ?x382)))))))))))))))))
(check-sat)

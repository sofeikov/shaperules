; file: queries/hard/048_layout_bilinear_7aa03f378a.smt2
; sha256: 7aa03f378a664f8b5efb96643907923ef0fbe6992002713293d5c65efae75b51
; bucket: Layout_Bilinear
; subtags: has_product_split
; dims: vars=48 (dim=16, idx=32, any=0) atoms=97 nl_atoms=1 max_deg=16
; entry_points: prove_layouts_disjoint
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"unknown": 1} max_ms=56.895 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x0| () Int)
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
 (>= |v:x0| 0))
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
 (let ((?x462 (* |v:x1| |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (= |p:0| ?x462)))
(assert
 (let ((?x51 (* |v:x8| |v:x9|)))
 (= |p:1| ?x51)))
(assert
 (let ((?x295 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8|)))
 (= |p:2| ?x295)))
(assert
 (>= |v:x0| 2))
(assert
 (>= |v:x1| 2))
(assert
 (>= |v:x10| 2))
(assert
 (>= |v:x11| 2))
(assert
 (>= |v:x12| 2))
(assert
 (>= |v:x13| 2))
(assert
 (>= |v:x14| 2))
(assert
 (>= |v:x15| 2))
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
 (>= |v:x8| 2))
(assert
 (>= |v:x9| 2))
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
 (let ((?x616 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: j:7|)))
(let ((?x482 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:2|)))
(let ((?x444 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: j:6|)))
(let ((?x439 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:5|)))
(let ((?x435 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:4|)))
(let ((?x378 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:3|)))
(let ((?x544 (+ |v: j:15| (* |p:0| |p:1| |v: j:0|) (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:9|) ?x378 ?x435 (* |v:x12| |v:x13| |v:x14| |v:x15| |v: j:11|) ?x439 ?x444 (* |v:x9| |p:2| |v: j:1|) (* |v:x15| |v: j:14|) ?x482 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: j:8|) ?x616 (* |v:x13| |v:x14| |v:x15| |v: j:12|) (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:10|) (* |v:x14| |v:x15| |v: j:13|))))
(let ((?x600 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: i:7|)))
(let ((?x560 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:5|)))
(let ((?x480 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: i:6|)))
(let ((?x434 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:4|)))
(let ((?x417 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:2|)))
(let ((?x313 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:3|)))
(let ((?x53 (* |p:0| |p:1|)))
(let ((?x507 (+ ?x53 |v: i:15| ?x313 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:9|) (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: i:8|) (* |v:x12| |v:x13| |v:x14| |v:x15| |v: i:11|) (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:10|) (* |v:x9| |v: i:1| |p:2|) ?x417 ?x434 (* |v:x15| |v: i:14|) (* |v:x14| |v:x15| |v: i:13|) ?x480 (* |p:0| |p:1| |v: i:0|) (* |v:x13| |v:x14| |v:x15| |v: i:12|) ?x560 ?x600)))
(= ?x507 ?x544)))))))))))))))))
(check-sat)

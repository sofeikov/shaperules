; file: queries/hard/042_layout_bilinear_042bbf29df.smt2
; sha256: 042bbf29df97cbf978b7971a938c40d36f4ab0701d7c0bf15a60f63000964b08
; bucket: Layout_Bilinear
; subtags: has_disjunction, has_product_split
; dims: vars=48 (dim=16, idx=32, any=0) atoms=233 nl_atoms=1 max_deg=16
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"unknown": 1} max_ms=64.222 hit_largest_core=False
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
(declare-fun |v: j:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: j:2| () Int)
(declare-fun |v: i:3| () Int)
(declare-fun |v: j:3| () Int)
(declare-fun |v: i:4| () Int)
(declare-fun |v: j:4| () Int)
(declare-fun |v: i:5| () Int)
(declare-fun |v: j:5| () Int)
(declare-fun |v: i:6| () Int)
(declare-fun |v: j:6| () Int)
(declare-fun |v: i:7| () Int)
(declare-fun |v: j:7| () Int)
(declare-fun |v: i:8| () Int)
(declare-fun |v: j:8| () Int)
(declare-fun |v: i:9| () Int)
(declare-fun |v: j:9| () Int)
(declare-fun |v: i:10| () Int)
(declare-fun |v: j:10| () Int)
(declare-fun |v: i:11| () Int)
(declare-fun |v: j:11| () Int)
(declare-fun |v: i:12| () Int)
(declare-fun |v: j:12| () Int)
(declare-fun |v: i:13| () Int)
(declare-fun |v: j:13| () Int)
(declare-fun |v: i:14| () Int)
(declare-fun |v: j:14| () Int)
(declare-fun |v: i:15| () Int)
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
 (>= |v: i:3| 0))
(assert
 (>= |v: j:3| 0))
(assert
 (>= |v: i:4| 0))
(assert
 (>= |v: j:4| 0))
(assert
 (>= |v: i:5| 0))
(assert
 (>= |v: j:5| 0))
(assert
 (>= |v: i:6| 0))
(assert
 (>= |v: j:6| 0))
(assert
 (>= |v: i:7| 0))
(assert
 (>= |v: j:7| 0))
(assert
 (>= |v: i:8| 0))
(assert
 (>= |v: j:8| 0))
(assert
 (>= |v: i:9| 0))
(assert
 (>= |v: j:9| 0))
(assert
 (>= |v: i:10| 0))
(assert
 (>= |v: j:10| 0))
(assert
 (>= |v: i:11| 0))
(assert
 (>= |v: j:11| 0))
(assert
 (>= |v: i:12| 0))
(assert
 (>= |v: j:12| 0))
(assert
 (>= |v: i:13| 0))
(assert
 (>= |v: j:13| 0))
(assert
 (>= |v: i:14| 0))
(assert
 (>= |v: j:14| 0))
(assert
 (>= |v: i:15| 0))
(assert
 (>= |v: j:15| 0))
(assert
 (let ((?x565 (* |v:x1| |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (= |p:0| ?x565)))
(assert
 (let ((?x51 (* |v:x8| |v:x9|)))
 (= |p:1| ?x51)))
(assert
 (let ((?x711 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8|)))
 (= |p:2| ?x711)))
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
 (not (<= (+ |v:x0| (* (- 1) |v: j:0|)) 1)))
(assert
 (not (<= (+ |v:x1| (* (- 1) |v: i:1|)) 0)))
(assert
 (not (<= (+ |v:x1| (* (- 1) |v: j:1|)) 0)))
(assert
 (not (<= (+ |v:x2| (* (- 1) |v: i:2|)) 0)))
(assert
 (not (<= (+ |v:x2| (* (- 1) |v: j:2|)) 0)))
(assert
 (not (<= (+ |v:x3| (* (- 1) |v: i:3|)) 0)))
(assert
 (not (<= (+ |v:x3| (* (- 1) |v: j:3|)) 0)))
(assert
 (not (<= (+ |v:x4| (* (- 1) |v: i:4|)) 0)))
(assert
 (not (<= (+ |v:x4| (* (- 1) |v: j:4|)) 0)))
(assert
 (not (<= (+ |v:x5| (* (- 1) |v: i:5|)) 0)))
(assert
 (not (<= (+ |v:x5| (* (- 1) |v: j:5|)) 0)))
(assert
 (not (<= (+ |v:x6| (* (- 1) |v: i:6|)) 0)))
(assert
 (not (<= (+ |v:x6| (* (- 1) |v: j:6|)) 0)))
(assert
 (not (<= (+ |v:x7| (* (- 1) |v: i:7|)) 0)))
(assert
 (not (<= (+ |v:x7| (* (- 1) |v: j:7|)) 0)))
(assert
 (not (<= (+ |v:x8| (* (- 1) |v: i:8|)) 0)))
(assert
 (not (<= (+ |v:x8| (* (- 1) |v: j:8|)) 0)))
(assert
 (not (<= (+ |v:x9| (* (- 1) |v: i:9|)) 0)))
(assert
 (not (<= (+ |v:x9| (* (- 1) |v: j:9|)) 0)))
(assert
 (not (<= (+ |v:x10| (* (- 1) |v: i:10|)) 0)))
(assert
 (not (<= (+ |v:x10| (* (- 1) |v: j:10|)) 0)))
(assert
 (not (<= (+ |v:x11| (* (- 1) |v: i:11|)) 0)))
(assert
 (not (<= (+ |v:x11| (* (- 1) |v: j:11|)) 0)))
(assert
 (not (<= (+ |v:x12| (* (- 1) |v: i:12|)) 0)))
(assert
 (not (<= (+ |v:x12| (* (- 1) |v: j:12|)) 0)))
(assert
 (not (<= (+ |v:x13| (* (- 1) |v: i:13|)) 0)))
(assert
 (not (<= (+ |v:x13| (* (- 1) |v: j:13|)) 0)))
(assert
 (not (<= (+ |v:x14| (* (- 1) |v: i:14|)) 0)))
(assert
 (not (<= (+ |v:x14| (* (- 1) |v: j:14|)) 0)))
(assert
 (not (<= (+ |v:x15| (* (- 1) |v: i:15|)) 0)))
(assert
 (not (<= (+ |v:x15| (* (- 1) |v: j:15|)) 0)))
(assert
 (let (($x726 (not (>= (+ |v: i:15| (* (- 1) |v: j:15|)) 0))))
 (let (($x281 (= |v: i:14| |v: j:14|)))
 (let (($x278 (= |v: i:13| |v: j:13|)))
 (let (($x275 (= |v: i:12| |v: j:12|)))
 (let (($x272 (= |v: i:11| |v: j:11|)))
 (let (($x269 (= |v: i:10| |v: j:10|)))
 (let (($x266 (= |v: i:9| |v: j:9|)))
 (let (($x263 (= |v: i:8| |v: j:8|)))
 (let (($x260 (= |v: i:7| |v: j:7|)))
 (let (($x257 (= |v: i:6| |v: j:6|)))
 (let (($x254 (= |v: i:5| |v: j:5|)))
 (let (($x251 (= |v: i:4| |v: j:4|)))
 (let (($x248 (= |v: i:3| |v: j:3|)))
 (let (($x245 (= |v: i:2| |v: j:2|)))
 (let (($x242 (= |v: i:1| |v: j:1|)))
 (let (($x239 (= |v: i:0| |v: j:0|)))
 (let (($x669 (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x263 $x266 $x269 $x272 $x275 $x278 $x281 $x726)))
 (let (($x647 (not (>= (+ |v: i:14| (* (- 1) |v: j:14|)) 0))))
 (let (($x606 (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x263 $x266 $x269 $x272 $x275 $x278 $x647)))
 (let (($x543 (not (>= (+ |v: i:13| (* (- 1) |v: j:13|)) 0))))
 (let (($x573 (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x263 $x266 $x269 $x272 $x275 $x543)))
 (let (($x504 (not (>= (+ |v: i:12| (* (- 1) |v: j:12|)) 0))))
 (let (($x667 (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x263 $x266 $x269 $x272 $x504)))
 (let (($x580 (not (>= (+ |v: i:11| (* (- 1) |v: j:11|)) 0))))
 (let (($x523 (not (>= (+ |v: i:10| (* (- 1) |v: j:10|)) 0))))
 (let (($x733 (not (>= (+ |v: i:9| (* (- 1) |v: j:9|)) 0))))
 (let (($x420 (not (>= (+ |v: i:8| (* (- 1) |v: j:8|)) 0))))
 (let (($x452 (not (>= (+ |v: i:7| (* (- 1) |v: j:7|)) 0))))
 (let (($x374 (not (>= (+ |v: i:6| (* (- 1) |v: j:6|)) 0))))
 (let (($x472 (not (>= (+ |v: i:5| (* (- 1) |v: j:5|)) 0))))
 (let (($x435 (not (>= (+ |v: i:4| (* (- 1) |v: j:4|)) 0))))
 (let (($x559 (not (>= (+ |v: i:3| (* (- 1) |v: j:3|)) 0))))
 (let (($x398 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x398 (and $x239 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x239 $x242 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))) (and $x239 $x242 $x245 $x559) (and $x239 $x242 $x245 $x248 $x435) (and $x239 $x242 $x245 $x248 $x251 $x472) (and $x239 $x242 $x245 $x248 $x251 $x254 $x374) (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x452) (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x420) (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x263 $x733) (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x263 $x266 $x523) (and $x239 $x242 $x245 $x248 $x251 $x254 $x257 $x260 $x263 $x266 $x269 $x580) $x667 $x573 $x606 $x669)))))))))))))))))))))))))))))))))))
(assert
 (let ((?x779 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:5|)))
(let ((?x775 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: j:7|)))
(let ((?x773 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:4|)))
(let ((?x771 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: j:6|)))
(let ((?x766 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:2|)))
(let ((?x589 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:3|)))
(let ((?x791 (+ |v: j:15| ?x589 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: j:8|) (* |v:x9| |v: j:1| |p:2|) ?x766 (* |p:0| |p:1| |v: j:0|) ?x771 ?x773 ?x775 ?x779 (* |v:x12| |v:x13| |v:x14| |v:x15| |v: j:11|) (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:9|) (* |v:x15| |v: j:14|) (* |v:x13| |v:x14| |v:x15| |v: j:12|) (* |v:x14| |v:x15| |v: j:13|) (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:10|))))
(let ((?x749 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: i:7|)))
(let ((?x585 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:2|)))
(let ((?x550 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:5|)))
(let ((?x547 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:4|)))
(let ((?x480 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:3|)))
(let ((?x444 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: i:6|)))
(let ((?x53 (* |p:0| |p:1|)))
(let ((?x764 (+ ?x53 |v: i:15| (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:9|) ?x444 (* |v:x9| |v: i:1| |p:2|) (* |v:x13| |v:x14| |v:x15| |v: i:12|) (* |v:x14| |v:x15| |v: i:13|) ?x480 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: i:8|) (* |v:x12| |v:x13| |v:x14| |v:x15| |v: i:11|) ?x547 ?x550 ?x585 (* |p:0| |p:1| |v: i:0|) (* |v:x15| |v: i:14|) (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:10|) ?x749)))
(= ?x764 ?x791)))))))))))))))))
(check-sat)

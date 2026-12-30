; file: queries/hard/086_layout_bilinear_f6340831a8.smt2
; sha256: f6340831a81ad3bfada1e032013c40614e8adabae2b3271d6f49a67206a1ff4d
; bucket: Layout_Bilinear
; subtags: has_disjunction, has_product_split
; dims: vars=48 (dim=16, idx=32, any=0) atoms=217 nl_atoms=1 max_deg=16
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"unknown": 1} max_ms=42.186 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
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
 (let ((?x333 (* |v:x1| |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (= |p:0| ?x333)))
(assert
 (let ((?x33 (* |v:x8| |v:x9|)))
 (= |p:1| ?x33)))
(assert
 (let ((?x690 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8|)))
 (= |p:2| ?x690)))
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
 (let (($x555 (not (>= (+ |v: i:15| (* (- 1) |v: j:15|)) 0))))
 (let (($x264 (= |v: i:14| |v: j:14|)))
 (let (($x261 (= |v: i:13| |v: j:13|)))
 (let (($x258 (= |v: i:12| |v: j:12|)))
 (let (($x255 (= |v: i:11| |v: j:11|)))
 (let (($x252 (= |v: i:10| |v: j:10|)))
 (let (($x249 (= |v: i:9| |v: j:9|)))
 (let (($x246 (= |v: i:8| |v: j:8|)))
 (let (($x243 (= |v: i:7| |v: j:7|)))
 (let (($x240 (= |v: i:6| |v: j:6|)))
 (let (($x237 (= |v: i:5| |v: j:5|)))
 (let (($x234 (= |v: i:4| |v: j:4|)))
 (let (($x231 (= |v: i:3| |v: j:3|)))
 (let (($x228 (= |v: i:2| |v: j:2|)))
 (let (($x225 (= |v: i:1| |v: j:1|)))
 (let (($x222 (= |v: i:0| |v: j:0|)))
 (let (($x341 (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x246 $x249 $x252 $x255 $x258 $x261 $x264 $x555)))
 (let (($x669 (not (>= (+ |v: i:14| (* (- 1) |v: j:14|)) 0))))
 (let (($x686 (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x246 $x249 $x252 $x255 $x258 $x261 $x669)))
 (let (($x599 (not (>= (+ |v: i:13| (* (- 1) |v: j:13|)) 0))))
 (let (($x644 (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x246 $x249 $x252 $x255 $x258 $x599)))
 (let (($x525 (not (>= (+ |v: i:12| (* (- 1) |v: j:12|)) 0))))
 (let (($x577 (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x246 $x249 $x252 $x255 $x525)))
 (let (($x484 (not (>= (+ |v: i:11| (* (- 1) |v: j:11|)) 0))))
 (let (($x613 (not (>= (+ |v: i:10| (* (- 1) |v: j:10|)) 0))))
 (let (($x619 (not (>= (+ |v: i:9| (* (- 1) |v: j:9|)) 0))))
 (let (($x560 (not (>= (+ |v: i:8| (* (- 1) |v: j:8|)) 0))))
 (let (($x402 (not (>= (+ |v: i:7| (* (- 1) |v: j:7|)) 0))))
 (let (($x394 (not (>= (+ |v: i:6| (* (- 1) |v: j:6|)) 0))))
 (let (($x491 (not (>= (+ |v: i:5| (* (- 1) |v: j:5|)) 0))))
 (let (($x649 (not (>= (+ |v: i:4| (* (- 1) |v: j:4|)) 0))))
 (let (($x396 (not (>= (+ |v: i:3| (* (- 1) |v: j:3|)) 0))))
 (let (($x659 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x659 (and $x222 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x222 $x225 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))) (and $x222 $x225 $x228 $x396) (and $x222 $x225 $x228 $x231 $x649) (and $x222 $x225 $x228 $x231 $x234 $x491) (and $x222 $x225 $x228 $x231 $x234 $x237 $x394) (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x402) (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x560) (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x246 $x619) (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x246 $x249 $x613) (and $x222 $x225 $x228 $x231 $x234 $x237 $x240 $x243 $x246 $x249 $x252 $x484) $x577 $x644 $x686 $x341)))))))))))))))))))))))))))))))))))
(assert
 (let ((?x727 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: j:7|)))
(let ((?x699 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: j:6|)))
(let ((?x595 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:3|)))
(let ((?x503 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:2|)))
(let ((?x414 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:4|)))
(let ((?x367 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: j:5|)))
(let ((?x735 (+ |v: j:15| ?x367 ?x414 (* |v:x9| |v: j:1| |p:2|) (* |v:x14| |v:x15| |v: j:13|) (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: j:8|) ?x503 ?x595 (* |p:0| |p:1| |v: j:0|) ?x699 (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:10|) ?x727 (* |v:x12| |v:x13| |v:x14| |v:x15| |v: j:11|) (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: j:9|) (* |v:x13| |v:x14| |v:x15| |v: j:12|) (* |v:x15| |v: j:14|))))
(let ((?x692 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:5|)))
(let ((?x658 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:2|)))
(let ((?x600 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:4|)))
(let ((?x462 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x7| |v:x8| |v:x9| |v: i:6|)))
(let ((?x412 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x4| |v:x5| |v:x6| |v:x7| |v:x8| |v:x9| |v: i:3|)))
(let ((?x380 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x8| |v:x9| |v: i:7|)))
(let ((?x35 (* |p:0| |p:1|)))
(let ((?x464 (+ ?x35 |v: i:15| (* |v:x12| |v:x13| |v:x14| |v:x15| |v: i:11|) (* |p:0| |p:1| |v: i:0|) (* |v:x15| |v: i:14|) ?x380 ?x412 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:9|) ?x462 (* |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x9| |v: i:8|) ?x600 ?x658 (* |v:x14| |v:x15| |v: i:13|) (* |v:x13| |v:x14| |v:x15| |v: i:12|) ?x692 (* |v:x9| |v: i:1| |p:2|) (* |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v: i:10|))))
(= ?x464 ?x735)))))))))))))))))
(check-sat)

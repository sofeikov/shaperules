; file: queries/hard/014_cyclic_nia_2752980384.smt2
; sha256: 275298038406c1270ff92b1de84eb79124a56d06bb8064b2042731c63e2e047d
; bucket: Cyclic_NIA
; subtags: has_product_split
; dims: vars=18 (dim=16, idx=2, any=0) atoms=38 nl_atoms=3 max_deg=16
; entry_points: layout_in_place_smt
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"unknown": 1} max_ms=287.197 hit_largest_core=False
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
(declare-fun |p:0| () Int)
(declare-fun |p:1| () Int)
(declare-fun |p:2| () Int)
(declare-fun |p:3| () Int)
(declare-fun |p:4| () Int)
(declare-fun |p:5| () Int)
(declare-fun |i:0| () Int)
(declare-fun |j:0| () Int)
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
 (let ((?x130 (* |v:x0| |v:x1| |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5|)))
 (= |p:0| ?x130)))
(assert
 (let ((?x132 (* |v:x6| |v:x7| |v:x8| |v:x9|)))
 (= |p:1| ?x132)))
(assert
 (let ((?x134 (* |v:x1| |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6|)))
 (= |p:2| ?x134)))
(assert
 (let ((?x135 (* |v:x7| |v:x8| |v:x9|)))
 (= |p:3| ?x135)))
(assert
 (let ((?x137 (* |v:x1| |v:x10| |v:x11| |v:x12| |v:x13| |v:x14| |v:x15| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (= |p:4| ?x137)))
(assert
 (let ((?x85 (* |v:x8| |v:x9|)))
 (= |p:5| ?x85)))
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
 (>= |i:0| 0))
(assert
 (let ((?x106 (* |p:2| |p:3|)))
 (let ((?x58 (* |p:0| |p:1|)))
 (let ((?x157 (* (- 1) ?x58)))
 (let ((?x158 (+ |i:0| ?x157 ?x106)))
 (let (($x155 (>= ?x158 0)))
 (not $x155)))))))
(assert
 (>= |j:0| 0))
(assert
 (let ((?x106 (* |p:2| |p:3|)))
 (let ((?x58 (* |p:0| |p:1|)))
 (let ((?x157 (* (- 1) ?x58)))
 (let ((?x163 (+ |j:0| ?x157 ?x106)))
 (let (($x161 (>= ?x163 0)))
 (not $x161)))))))
(assert
 (let ((?x168 (* (- 1) |j:0|)))
 (let ((?x169 (+ |i:0| ?x168)))
 (let (($x166 (>= ?x169 0)))
 (not $x166)))))
(assert
 (let ((?x87 (* |p:4| |p:5|)))
(let ((?x171 (+ |i:0| ?x87)))
(= ?x171 |j:0|))))
(check-sat)

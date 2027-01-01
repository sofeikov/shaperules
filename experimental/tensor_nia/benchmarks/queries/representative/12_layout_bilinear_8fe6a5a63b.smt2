; file: queries/hard/046_layout_bilinear_8fe6a5a63b.smt2
; sha256: 8fe6a5a63be24805127f80ab5ba3a1a7c68034e1408b6a1485f4f61d387f4a79
; bucket: Layout_Bilinear
; subtags: has_disjunction
; dims: vars=24 (dim=8, idx=16, any=0) atoms=77 nl_atoms=1 max_deg=8
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"unknown": 1} max_ms=59.319 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x1| () Int)
(declare-fun |v:x2| () Int)
(declare-fun |v:x3| () Int)
(declare-fun |v:x4| () Int)
(declare-fun |v:x5| () Int)
(declare-fun |v:x6| () Int)
(declare-fun |v:x7| () Int)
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
 (let (($x349 (not (>= (+ |v: i:7| (* (- 1) |v: j:7|)) 0))))
 (let (($x121 (= |v: i:6| |v: j:6|)))
 (let (($x118 (= |v: i:5| |v: j:5|)))
 (let (($x115 (= |v: i:4| |v: j:4|)))
 (let (($x112 (= |v: i:3| |v: j:3|)))
 (let (($x109 (= |v: i:2| |v: j:2|)))
 (let (($x106 (= |v: i:1| |v: j:1|)))
 (let (($x103 (= |v: i:0| |v: j:0|)))
 (let (($x362 (not (>= (+ |v: i:6| (* (- 1) |v: j:6|)) 0))))
 (let (($x154 (not (>= (+ |v: i:5| (* (- 1) |v: j:5|)) 0))))
 (let (($x216 (not (>= (+ |v: i:4| (* (- 1) |v: j:4|)) 0))))
 (let (($x245 (not (>= (+ |v: i:3| (* (- 1) |v: j:3|)) 0))))
 (let (($x264 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x264 (and $x103 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x103 $x106 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))) (and $x103 $x106 $x109 $x245) (and $x103 $x106 $x109 $x112 $x216) (and $x103 $x106 $x109 $x112 $x115 $x154) (and $x103 $x106 $x109 $x112 $x115 $x118 $x362) (and $x103 $x106 $x109 $x112 $x115 $x118 $x121 $x349))))))))))))))))
(assert
 (let ((?x258 (+ |v: j:7| (* |v:x6| |v:x7| |v: j:5|) (* |v:x4| |v:x5| |v:x6| |v:x7| |v: j:3|) (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: j:0|) (* |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: j:2|) (* |v:x5| |v:x6| |v:x7| |v: j:4|) (* |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: j:1|) (* |v:x7| |v: j:6|))))
(let ((?x381 (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
(let ((?x326 (+ |v: i:7| (* |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: i:1|) (* |v:x6| |v:x7| |v: i:5|) (* |v:x5| |v:x6| |v:x7| |v: i:4|) (* |v:x4| |v:x5| |v:x6| |v:x7| |v: i:3|) (* |v:x7| |v: i:6|) (* |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: i:2|) ?x381 (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7| |v: i:0|))))
(= ?x326 ?x258)))))
(check-sat)

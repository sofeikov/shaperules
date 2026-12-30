; file: queries/hard/350_layout_bilinear_732288666b.smt2
; sha256: 732288666b4e4af752723f6bfe1bdfa9c5289779aa46b08fec4e530677481084
; bucket: Layout_Bilinear
; subtags: has_disjunction, has_power_gt1, strict_offset_pm1
; dims: vars=8 (dim=2, idx=6, any=0) atoms=22 nl_atoms=1 max_deg=3
; entry_points: prove_in_place_safe
; caller_modules: layout
; workloads: tests/test_in_place.py::test_in_place_of_paired_picks_of_short_axes
; sr_verdicts: {"unknown": 1} max_ms=11.662 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:1| () Int)
(declare-fun |v: i:2| () Int)
(declare-fun |v: j:2| () Int)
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
 (>= |v: i:2| 0))
(assert
 (>= |v: j:2| 0))
(assert
 (>= |v:m| 2))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:0|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:0|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) (- 1))))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:1|)) (- 1))))
(assert
 (not (<= (+ |v:n| (* (- 1) |v: i:2|)) (- 1))))
(assert
 (not (<= (+ |v:n| (* (- 1) |v: j:2|)) (- 1))))
(assert
 (let (($x142 (not (>= (+ |v: i:2| (* (- 1) |v: j:2|)) 0))))
 (let (($x56 (= |v: i:1| |v: j:1|)))
 (let (($x53 (= |v: i:0| |v: j:0|)))
 (let (($x85 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0))))
 (or $x85 (and $x53 (not (>= (+ |v: i:1| (* (- 1) |v: j:1|)) 0))) (and $x53 $x56 $x142)))))))
(assert
 (let ((?x138 (* (- 2) (* |v:m| |v: j:2|))))
(let ((?x135 (* |v:m| |v: j:1|)))
(let ((?x112 (* (- 1) (* |v:m| |v:m| |v: j:2|))))
(let ((?x172 (* (- 1) |v: j:2|)))
(let ((?x150 (+ |v:n| |v: j:0| |v: j:1| ?x172 ?x112 (* 2 (* |v:m| |v:n|)) ?x135 (* |v:m| |v:m| |v:n|) ?x138)))
(let ((?x180 (* |v:m| |v:m| |v: i:2|)))
(let ((?x82 (* 2 (* |v:m| |v: i:2|))))
(let ((?x90 (* |v:m| |v: i:1|)))
(= (+ |v: i:0| |v: i:1| |v: i:2| ?x90 ?x82 ?x180) ?x150))))))))))
(check-sat)

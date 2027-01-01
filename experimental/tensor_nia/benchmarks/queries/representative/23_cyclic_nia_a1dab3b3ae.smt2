; file: queries/hard/013_cyclic_nia_a1dab3b3ae.smt2
; sha256: a1dab3b3ae143c579da8b4e37cc4e95fb8a8fba22c2641dfc1781e38e42e084b
; bucket: Cyclic_NIA
; subtags: none
; dims: vars=10 (dim=8, idx=2, any=0) atoms=22 nl_atoms=3 max_deg=8
; entry_points: layout_in_place_smt
; caller_modules: layout
; workloads: tests/test_layout.py::test_overlap_with_facts_gives_up_past_max_terms
; sr_verdicts: {"unknown": 1} max_ms=321.407 hit_largest_core=False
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
(declare-fun |i:0| () Int)
(declare-fun |j:0| () Int)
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
 (>= |i:0| 0))
(assert
 (let ((?x90 (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (let ((?x83 (* |v:x0| |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (let ((?x96 (* (- 1) ?x83)))
 (let ((?x97 (+ |i:0| ?x96 ?x90)))
 (let (($x94 (>= ?x97 0)))
 (not $x94)))))))
(assert
 (>= |j:0| 0))
(assert
 (let ((?x90 (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (let ((?x83 (* |v:x0| |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
 (let ((?x96 (* (- 1) ?x83)))
 (let ((?x102 (+ |j:0| ?x96 ?x90)))
 (let (($x100 (>= ?x102 0)))
 (not $x100)))))))
(assert
 (let ((?x107 (* (- 1) |j:0|)))
 (let ((?x108 (+ |i:0| ?x107)))
 (let (($x105 (>= ?x108 0)))
 (not $x105)))))
(assert
 (let ((?x90 (* |v:x1| |v:x2| |v:x3| |v:x4| |v:x5| |v:x6| |v:x7|)))
(let ((?x111 (+ |i:0| ?x90)))
(= ?x111 |j:0|))))
(check-sat)

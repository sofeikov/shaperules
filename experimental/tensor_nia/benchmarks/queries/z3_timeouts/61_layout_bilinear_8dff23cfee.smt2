; file: queries/hard/456_layout_bilinear_8dff23cfee.smt2
; sha256: 8dff23cfee0ac7260aec7ec7ffa5af1e0afa07896b0608540b3283626c4be31f
; bucket: Layout_Bilinear
; subtags: has_floor, quadratic_only
; dims: vars=6 (dim=2, idx=4, any=0) atoms=13 nl_atoms=1 max_deg=2
; entry_points: prove_layouts_disjoint
; caller_modules: direct_smt
; workloads: tests/test_formal_layout.py::test_tier2_interleaved_rows, tests/test_formal_layout.py::test_tier2_guards_any_rlimit_and_facts
; sr_verdicts: {"unknown": 1, "unsat": 1} max_ms=5.769 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unsat)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: i:1| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v: j:1| () Int)
(assert
 (>= |v:m| 0))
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
 (>= |v:m| 4))
(assert
 (>= |v:n| 4))
(assert
 (not (>= (+ |v: i:0| (* (- 1) (div (+ 1 |v:n|) 2))) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: i:1|)) 0)))
(assert
 (not (<= (+ (div |v:n| 2) (* (- 1) |v: j:0|)) 0)))
(assert
 (not (<= (+ |v:m| (* (- 1) |v: j:1|)) 0)))
(assert
 (= (+ |v: i:1| (* 2 (* |v:m| |v: i:0|))) (+ |v:m| |v: j:1| (* 2 (* |v:m| |v: j:0|)))))
(check-sat)

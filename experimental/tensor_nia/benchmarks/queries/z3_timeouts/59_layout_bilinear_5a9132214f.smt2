; file: queries/hard/432_layout_bilinear_5a9132214f.smt2
; sha256: 5a9132214f37997fe40c051473a269b3cfbeca3174ee3c35bd6cc4684174a479
; bucket: Layout_Bilinear
; subtags: layout_1d_or_pair
; dims: vars=5 (dim=3, idx=2, any=0) atoms=11 nl_atoms=1 max_deg=3
; entry_points: prove_in_place_safe
; caller_modules: direct_smt
; workloads: tests/test_formal_layout.py::test_formal_tier2_in_place_soundness
; sr_verdicts: {"unknown": 1} max_ms=7.587 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v: i:0| () Int)
(declare-fun |v: j:0| () Int)
(declare-fun |v:m| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v: i:0| 0))
(assert
 (>= |v: j:0| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:k| 6))
(assert
 (>= |v:n| 6))
(assert
 (not (<= (+ |v:k| (* (- 1) |v: i:0|)) 0)))
(assert
 (not (<= (+ |v:k| (* (- 1) |v: j:0|)) 0)))
(assert
 (not (>= (+ |v: i:0| (* (- 1) |v: j:0|)) 0)))
(assert
 (let ((?x77 (+ 5 (* |v:n| |v: j:0|))))
(let ((?x69 (+ |v:n| (* |v:n| |v: i:0| |v:m|))))
(= ?x69 ?x77))))
(check-sat)

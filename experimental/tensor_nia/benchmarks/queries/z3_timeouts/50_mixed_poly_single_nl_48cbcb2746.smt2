; file: queries/hard/343_mixed_poly_single_nl_48cbcb2746.smt2
; sha256: 48cbcb2746e820360c560548cc05978e371993b4d581066a0ce62c82012799f8
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=2
; entry_points: solve_unique
; caller_modules: matching
; workloads: tests/test_matching.py::test_a_monotone_cubic_is_matched_and_undecided_reason_is_accurate
; sr_verdicts: {"unknown": 1} max_ms=12.042 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (let ((?x7 (* |v:b| |v:b|)))
(let ((?x9 (* (- 3) |v:c|)))
(let ((?x33 (+ ?x9 ?x7)))
(= 2 ?x33)))))
(check-sat)

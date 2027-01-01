; file: queries/hard/144_mixed_poly_single_nl_939287affa.smt2
; sha256: 939287affa6579d7d001a85a008df3d5f10700a8926441a29b1fcd857687c622
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=3 nl_atoms=1 max_deg=2
; entry_points: prove_poly
; caller_modules: layout
; workloads: tests/test_layout.py::test_reshape_of_names_at_least_two
; sr_verdicts: {"unknown": 1} max_ms=30.878 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (= 2 (+ (* |v:m| |v:m|) (* (- 1) (* |v:n| |v:n|)))))
(check-sat)

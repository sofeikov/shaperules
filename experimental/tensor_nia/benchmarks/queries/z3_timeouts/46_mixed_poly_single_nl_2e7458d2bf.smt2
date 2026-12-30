; file: queries/hard/280_mixed_poly_single_nl_2e7458d2bf.smt2
; sha256: 2e7458d2bfee503e0612446fd54025c9f790d21cca7b001c8ba1972d7deaa223
; bucket: Mixed_Poly_Single_NL
; subtags: single_mdo_with_lia_coupling
; dims: vars=5 (dim=5, idx=0, any=0) atoms=9 nl_atoms=1 max_deg=3
; entry_points: unique_from_stated
; caller_modules: facts
; workloads: tests/test_facts.py::test_contradicting_facts_in_every_order[stated0-False]
; sr_verdicts: {"unknown": 1} max_ms=15.751 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:a| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:d| () Int)
(declare-fun |v:e| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:d| 0))
(assert
 (>= |v:e| 0))
(assert
 (let ((?x43 (* |v:c| |v:d| |v:e|)))
 (= |v:b| ?x43)))
(assert
 (let ((?x14 (* 2 |v:a|)))
 (= |v:b| ?x14)))
(assert
 (let ((?x16 (+ |v:d| |v:e|)))
 (= |v:b| ?x16)))
(assert
 (>= |v:e| 3))
(check-sat)

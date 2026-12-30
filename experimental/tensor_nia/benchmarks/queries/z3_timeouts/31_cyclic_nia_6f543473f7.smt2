; file: queries/hard/157_cyclic_nia_6f543473f7.smt2
; sha256: 6f543473f7a1f788146337d0f9d160974904b877a9c711d26a5cd09c4003d31e
; bucket: Cyclic_NIA
; subtags: has_power_gt1, quadratic_only, strict_offset_pm1
; dims: vars=3 (dim=3, idx=0, any=0) atoms=7 nl_atoms=2 max_deg=2
; entry_points: prove_condition
; caller_modules: cases
; workloads: tests/test_cases.py::test_as_facts_and_under_agree_with_holds
; sr_verdicts: {"unknown": 1} max_ms=28.203 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:m| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:m| 0))
(assert
 (>= |v:n| 0))
(assert
 (let ((?x37 (+ |v:k| (* (- 1) |v:m|))))
 (<= ?x37 0)))
(assert
 (let ((?x37 (+ |v:k| (* (- 1) |v:m|))))
 (>= ?x37 0)))
(assert
 (let ((?x9 (* |v:k| |v:k|)))
 (let ((?x43 (+ ?x9 (* (- 3) |v:n|))))
 (<= ?x43 (- 1)))))
(assert
 (let ((?x9 (* |v:k| |v:k|)))
(let ((?x43 (+ ?x9 (* (- 3) |v:n|))))
(>= ?x43 (- 1)))))
(check-sat)

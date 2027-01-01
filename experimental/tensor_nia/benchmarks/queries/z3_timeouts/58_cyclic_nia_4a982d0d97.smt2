; file: queries/hard/417_cyclic_nia_4a982d0d97.smt2
; sha256: 4a982d0d970b525cf7a7aeb3acbbbdd3858f5e1c020a0dd71c7176f1f3bf1dc5
; bucket: Cyclic_NIA
; subtags: has_power_gt1, quadratic_only, strict_offset_pm1
; dims: vars=2 (dim=2, idx=0, any=0) atoms=4 nl_atoms=2 max_deg=2
; entry_points: prove_condition
; caller_modules: cases
; workloads: tests/test_cases.py::test_as_facts_and_under_agree_with_holds
; sr_verdicts: {"unknown": 1} max_ms=8.73 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (let ((?x6 (* |v:k| |v:k|)))
 (let ((?x31 (+ ?x6 (* (- 3) |v:n|))))
 (<= ?x31 (- 1)))))
(assert
 (let ((?x6 (* |v:k| |v:k|)))
(let ((?x31 (+ ?x6 (* (- 3) |v:n|))))
(>= ?x31 (- 1)))))
(check-sat)

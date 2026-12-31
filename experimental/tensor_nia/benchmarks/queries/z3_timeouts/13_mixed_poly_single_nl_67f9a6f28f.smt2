; file: queries/hard/040_cyclic_nia_67f9a6f28f.smt2
; sha256: 67f9a6f28ff5598d89ab521b7f4dc9e359bdeafcb54adc22e4715f339fa53a08
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_disjunction, has_floor, has_mod, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=12 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_tensordot
; sr_verdicts: {"unknown": 1} max_ms=64.776 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:k| () Int)
(declare-fun |v:n| () Int)
(declare-fun |v:m| () Int)
(assert
 (>= |v:k| 0))
(assert
 (>= |v:n| 0))
(assert
 (>= |v:m| 0))
(assert
 (not (= |v:k| |v:n|)))
(assert
 (= (mod |v:k| 2) 0))
(assert
 (let ((?x13 (div |v:m| 2)))
 (let (($x62 (= ?x13 0)))
 (let (($x44 (= |v:n| 0)))
 (let (($x24 (>= |v:n| 0)))
 (let (($x33 (= $x24 (>= ?x13 0))))
 (or $x33 $x44 $x62)))))))
(assert
 (let ((?x16 (* |v:n| |v:n|)))
 (>= ?x16 (- 1))))
(assert
 (>= |v:m| 2))
(assert
 (>= |v:n| 2))
(assert
 (let ((?x16 (* |v:n| |v:n|)))
(= ?x16 (+ (- 1) (* |v:n| (div |v:m| 2))))))
(check-sat)

; file: queries/hard/036_cyclic_nia_8f8671b987.smt2
; sha256: 8f8671b9879b5c5d9cc8f6ddc8b089c81940ceca491da61f8c2b9981116347ae
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_disjunction, has_floor, has_mod, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=17 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_tensordot
; sr_verdicts: {"unknown": 1} max_ms=87.285 hit_largest_core=False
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
 (let (($x130 (= |v:k| 0)))
 (or (= |v:m| (- 3)) (= (>= |v:k| 0) (>= |v:m| (- 3))) $x130)))
(assert
 (let (($x30 (>= |v:n| 0)))
 (let (($x114 (= $x30 (>= (div |v:m| 2) 0))))
 (let ((?x18 (div |v:m| 2)))
 (let (($x102 (= ?x18 0)))
 (let (($x51 (= |v:n| 0)))
 (or $x51 $x102 $x114)))))))
(assert
 (let ((?x21 (* |v:n| |v:n|)))
 (>= ?x21 (- 1))))
(assert
 (>= |v:k| 2))
(assert
 (>= |v:m| 2))
(assert
 (>= |v:n| 2))
(assert
 (let ((?x21 (* |v:n| |v:n|)))
(= ?x21 (+ (- 1) (* |v:n| (div |v:m| 2))))))
(check-sat)

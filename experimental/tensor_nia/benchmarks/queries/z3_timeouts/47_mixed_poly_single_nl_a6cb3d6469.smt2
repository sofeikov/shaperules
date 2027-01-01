; file: queries/hard/283_cyclic_nia_a6cb3d6469.smt2
; sha256: a6cb3d646956444c8b8cc7ce6d5408dfa89e348a638bd6807c4dd1eb114df800
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_disjunction, has_floor, has_power_gt1, quadratic_only
; dims: vars=2 (dim=2, idx=0, any=0) atoms=9 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_tensordot
; sr_verdicts: {"unknown": 1} max_ms=15.542 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:n| () Int)
(declare-fun |v:m| () Int)
(assert
 (>= |v:n| 0))
(assert
 (>= |v:m| 0))
(assert
 (let (($x19 (>= |v:n| 0)))
 (let (($x70 (= $x19 (>= (div |v:m| 2) 0))))
 (let (($x46 (= |v:n| 0)))
 (let ((?x8 (div |v:m| 2)))
 (let (($x38 (= ?x8 0)))
 (or $x38 $x46 $x70)))))))
(assert
 (let ((?x12 (* |v:n| |v:n|)))
 (>= ?x12 (- 1))))
(assert
 (>= |v:m| 2))
(assert
 (>= |v:n| 2))
(assert
 (let ((?x12 (* |v:n| |v:n|)))
(= ?x12 (+ (- 1) (* |v:n| (div |v:m| 2))))))
(check-sat)

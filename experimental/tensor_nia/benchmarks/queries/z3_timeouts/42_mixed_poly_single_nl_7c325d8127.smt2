; file: queries/hard/260_cyclic_nia_7c325d8127.smt2
; sha256: 7c325d812773bb13853356d3db32ae16fd6d361b1dce60e8849678c78b333e74
; bucket: Mixed_Poly_Single_NL
; subtags: disguised_factored_product, has_disjunction, has_floor, has_power_gt1, quadratic_only
; dims: vars=3 (dim=3, idx=0, any=0) atoms=15 nl_atoms=1 max_deg=2
; entry_points: joint_unsat
; caller_modules: _assemble
; workloads: tests/test_facts.py::test_tensordot
; sr_verdicts: {"unknown": 1} max_ms=17.717 hit_largest_core=False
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
 (let (($x63 (= |v:k| 0)))
 (or (= |v:m| (- 3)) (= (>= |v:k| 0) (>= |v:m| (- 3))) $x63)))
(assert
 (let (($x28 (>= |v:n| 0)))
 (let (($x77 (= $x28 (>= (div |v:m| 2) 0))))
 (let (($x48 (= |v:n| 0)))
 (let ((?x15 (div |v:m| 2)))
 (let (($x38 (= ?x15 0)))
 (or $x38 $x48 $x77)))))))
(assert
 (let ((?x18 (* |v:n| |v:n|)))
 (>= ?x18 (- 1))))
(assert
 (>= |v:k| 2))
(assert
 (>= |v:m| 2))
(assert
 (>= |v:n| 2))
(assert
 (let ((?x18 (* |v:n| |v:n|)))
(= ?x18 (+ (- 1) (* |v:n| (div |v:m| 2))))))
(check-sat)

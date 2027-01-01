; file: queries/hard/478_mixed_poly_single_nl_0f5e7834d9.smt2
; sha256: 0f5e7834d93d468f36fb19ccfa5b7db5eddb741833fddd4998332e7615208311
; bucket: Mixed_Poly_Single_NL
; subtags: has_power_gt1
; dims: vars=3 (dim=3, idx=0, any=0) atoms=7 nl_atoms=1 max_deg=4
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_cases.py::test_reshape_through_the_cases
; sr_verdicts: {"sat": 1} max_ms=145.458 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status sat)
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
 (>= |v:k| 3))
(assert
 (>= |v:m| 3))
(assert
 (>= |v:n| 2))
(assert
 (let ((?x88 (* 2 (* |v:k| |v:k| |v:n| |v:n|))))
(let ((?x62 (* |v:k| |v:k| |v:n|)))
(let ((?x58 (* |v:k| |v:n| |v:n|)))
(let ((?x66 (* 2 (* |v:k| |v:k| |v:k| |v:n|))))
(let ((?x85 (* (- 1) (* |v:k| |v:m| |v:n|))))
(let ((?x25 (* |v:k| |v:n|)))
(let ((?x84 (* 3 ?x25)))
(let ((?x30 (* (- 3) |v:m|)))
(= (- 9) (+ ?x30 ?x84 ?x85 ?x66 ?x58 ?x62 ?x88)))))))))))
(check-sat)

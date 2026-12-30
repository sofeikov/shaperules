; file: queries/hard/010_mixed_poly_single_nl_3800d45ef3.smt2
; sha256: 3800d45ef3515adee0d2f2c2c4b5d32f382ca1d467bee524595e804e513460c2
; bucket: Mixed_Poly_Single_NL
; subtags: has_floor, nonlinear_in_floor
; dims: vars=3 (dim=3, idx=0, any=0) atoms=4 nl_atoms=1 max_deg=33
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_forms.py::test_shifted_stops_at_max_atoms_for_nested_divisions
; sr_verdicts: {"unknown": 1} max_ms=422.058 hit_largest_core=False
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
 (let ((?x99 (+ 1 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| |v:n|)) 5)))))
(let ((?x95 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| (div ?x99 5))) 5))))
(let ((?x87 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| (div (+ 1 ?x95) 5))) 5))))
(let ((?x116 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| (div (+ 1 ?x87) 5))) 5))))
(let ((?x111 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| (div (+ 1 ?x116) 5))) 5))))
(let ((?x103 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| (div (+ 1 ?x111) 5))) 5))))
(let ((?x292 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| (div (+ 1 ?x103) 5))) 5))))
(let ((?x130 (* |v:k| |v:m| (div (+ 1 (* |v:k| |v:m| (div (+ 1 ?x292) 5))) 5))))
(let ((?x129 (div (+ 1 ?x130) 5)))
(= 7 ?x129)))))))))))
(check-sat)

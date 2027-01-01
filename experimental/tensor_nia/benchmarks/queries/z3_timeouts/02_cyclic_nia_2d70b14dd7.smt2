; file: queries/hard/004_cyclic_nia_2d70b14dd7.smt2
; sha256: 2d70b14dd7a23b06eecd5a633465615ff8e9302fe61e851c5cb3ff60b4df684b
; bucket: Cyclic_NIA
; subtags: has_power_gt1, quadratic_only
; dims: vars=4 (dim=4, idx=0, any=0) atoms=8 nl_atoms=3 max_deg=2
; entry_points: check_stated_sat
; caller_modules: direct_smt
; workloads: tests/test_smt.py::test_hard_systems_return
; sr_verdicts: {"unknown": 1} max_ms=533.778 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:u| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:a| () Int)
(declare-fun |v:v| () Int)
(assert
 (>= |v:u| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:a| 0))
(assert
 (>= |v:v| 0))
(assert
 (= 207744 |v:u|))
(assert
 (= |v:u| (+ (* (- 14398) |v:a|) (* 460668 (* |v:b| |v:b|)))))
(assert
 (= |v:v| (+ 43 (* |v:a| |v:a|))))
(assert
 (let ((?x29 (* 896116 |v:a|)))
(let ((?x31 (* (- 284512) |v:b|)))
(= |v:v| (+ ?x31 ?x29 (* (- 189022) (* |v:b| |v:b|)) (* 236361 (* |v:b| |v:a|)))))))
(check-sat)

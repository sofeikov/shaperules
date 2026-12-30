; file: queries/hard/023_cyclic_nia_ca4f896c4d.smt2
; sha256: ca4f896c4da1d140be8b0fd9d3d172462083b6760e9b15d7ec921348b253d02d
; bucket: Cyclic_NIA
; subtags: has_power_gt1, lia_mdo_cycle, quadratic_only
; dims: vars=12 (dim=12, idx=0, any=0) atoms=24 nl_atoms=6 max_deg=2
; entry_points: prove_condition
; caller_modules: cases
; workloads: stress::dims_cyclic_julia_robinson_add
; sr_verdicts: {"unknown": 1} max_ms=145.376 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:a| () Int)
(declare-fun |v:c| () Int)
(declare-fun |v:p| () Int)
(declare-fun |v:p1| () Int)
(declare-fun |v:b| () Int)
(declare-fun |v:q| () Int)
(declare-fun |v:q1| () Int)
(declare-fun |v:r| () Int)
(declare-fun |v:r1| () Int)
(declare-fun |v:s| () Int)
(declare-fun |v:t| () Int)
(declare-fun |v:t1| () Int)
(assert
 (>= |v:a| 0))
(assert
 (>= |v:c| 0))
(assert
 (>= |v:p| 0))
(assert
 (>= |v:p1| 0))
(assert
 (>= |v:b| 0))
(assert
 (>= |v:q| 0))
(assert
 (>= |v:q1| 0))
(assert
 (>= |v:r| 0))
(assert
 (>= |v:r1| 0))
(assert
 (>= |v:s| 0))
(assert
 (>= |v:t| 0))
(assert
 (>= |v:t1| 0))
(assert
 (= (* |v:a| |v:c|) |v:p|))
(assert
 (= |v:p| (+ (- 1) |v:p1|)))
(assert
 (= (* |v:c| |v:b|) |v:q|))
(assert
 (= |v:q| (+ (- 1) |v:q1|)))
(assert
 (= (* |v:a| |v:b|) |v:r|))
(assert
 (= |v:r| (+ (- 1) |v:r1|)))
(assert
 (= (* |v:c| |v:c|) |v:s|))
(assert
 (= (* |v:r1| |v:s|) |v:t|))
(assert
 (= |v:t| (+ (- 1) |v:t1|)))
(assert
 (= (* |v:p1| |v:q1|) |v:t1|))
(assert
 (>= |v:c| 1))
(assert
 (not (= (+ |v:a| |v:b|) |v:c|)))
(check-sat)

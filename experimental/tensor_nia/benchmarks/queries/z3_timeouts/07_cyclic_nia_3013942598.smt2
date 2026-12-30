; file: queries/hard/017_cyclic_nia_3013942598.smt2
; sha256: 301394259807832668f26ca409fa5fe1840ee47717e38f5d57a8860849d6234d
; bucket: Cyclic_NIA
; subtags: quadratic_only
; dims: vars=14 (dim=14, idx=0, any=0) atoms=26 nl_atoms=12 max_deg=2
; entry_points: solve_unique
; caller_modules: matching
; workloads: tests/test_smt.py::test_hard_systems_return
; sr_verdicts: {"unknown": 1} max_ms=204.786 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:a0| () Int)
(declare-fun |v:a1| () Int)
(declare-fun |v:a10| () Int)
(declare-fun |v:a11| () Int)
(declare-fun |v:a12| () Int)
(declare-fun |v:a13| () Int)
(declare-fun |v:a2| () Int)
(declare-fun |v:a3| () Int)
(declare-fun |v:a4| () Int)
(declare-fun |v:a5| () Int)
(declare-fun |v:a6| () Int)
(declare-fun |v:a7| () Int)
(declare-fun |v:a8| () Int)
(declare-fun |v:a9| () Int)
(assert
 (>= |v:a0| 0))
(assert
 (>= |v:a1| 0))
(assert
 (>= |v:a10| 0))
(assert
 (>= |v:a11| 0))
(assert
 (>= |v:a12| 0))
(assert
 (>= |v:a13| 0))
(assert
 (>= |v:a2| 0))
(assert
 (>= |v:a3| 0))
(assert
 (>= |v:a4| 0))
(assert
 (>= |v:a5| 0))
(assert
 (>= |v:a6| 0))
(assert
 (>= |v:a7| 0))
(assert
 (>= |v:a8| 0))
(assert
 (>= |v:a9| 0))
(assert
 (let ((?x19 (* |v:a0| |v:a1|)))
 (let ((?x99 (+ |v:a2| ?x19)))
 (= 100 ?x99))))
(assert
 (let ((?x23 (* |v:a1| |v:a2|)))
 (let ((?x101 (+ |v:a3| ?x23)))
 (= 107 ?x101))))
(assert
 (let ((?x27 (* |v:a10| |v:a11|)))
 (let ((?x103 (+ |v:a12| ?x27)))
 (= 170 ?x103))))
(assert
 (let ((?x31 (* |v:a10| |v:a9|)))
 (let ((?x105 (+ |v:a11| ?x31)))
 (= 163 ?x105))))
(assert
 (let ((?x35 (* |v:a11| |v:a12|)))
 (let ((?x107 (+ |v:a13| ?x35)))
 (= 177 ?x107))))
(assert
 (let ((?x39 (* |v:a2| |v:a3|)))
 (let ((?x109 (+ |v:a4| ?x39)))
 (= 114 ?x109))))
(assert
 (let ((?x43 (* |v:a3| |v:a4|)))
 (let ((?x111 (+ |v:a5| ?x43)))
 (= 121 ?x111))))
(assert
 (let ((?x47 (* |v:a4| |v:a5|)))
 (let ((?x113 (+ |v:a6| ?x47)))
 (= 128 ?x113))))
(assert
 (let ((?x51 (* |v:a5| |v:a6|)))
 (let ((?x115 (+ |v:a7| ?x51)))
 (= 135 ?x115))))
(assert
 (let ((?x55 (* |v:a6| |v:a7|)))
 (let ((?x117 (+ |v:a8| ?x55)))
 (= 142 ?x117))))
(assert
 (let ((?x59 (* |v:a7| |v:a8|)))
 (let ((?x119 (+ |v:a9| ?x59)))
 (= 149 ?x119))))
(assert
 (let ((?x63 (* |v:a8| |v:a9|)))
(let ((?x121 (+ |v:a10| ?x63)))
(= 156 ?x121))))
(check-sat)

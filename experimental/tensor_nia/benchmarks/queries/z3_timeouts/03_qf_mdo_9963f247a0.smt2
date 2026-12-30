; file: queries/hard/007_qf_mdo_9963f247a0.smt2
; sha256: 9963f247a06eb3ebc5d26fd79189af43828bd7d1f62b23051747141570020618
; bucket: QF_MDO
; subtags: quadratic_only
; dims: vars=28 (dim=28, idx=0, any=0) atoms=56 nl_atoms=26 max_deg=2
; entry_points: prove_poly
; caller_modules: dims
; workloads: tests/test_facts.py::test_a_chain_of_26_product_equalities_bounds_work
; sr_verdicts: {"unknown": 1} max_ms=462.871 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x0| () Int)
(declare-fun |v:x1| () Int)
(declare-fun |v:x2| () Int)
(declare-fun |v:x3| () Int)
(declare-fun |v:x10| () Int)
(declare-fun |v:x11| () Int)
(declare-fun |v:x12| () Int)
(declare-fun |v:x13| () Int)
(declare-fun |v:x14| () Int)
(declare-fun |v:x15| () Int)
(declare-fun |v:x16| () Int)
(declare-fun |v:x17| () Int)
(declare-fun |v:x18| () Int)
(declare-fun |v:x19| () Int)
(declare-fun |v:x20| () Int)
(declare-fun |v:x21| () Int)
(declare-fun |v:x4| () Int)
(declare-fun |v:x22| () Int)
(declare-fun |v:x23| () Int)
(declare-fun |v:x24| () Int)
(declare-fun |v:x25| () Int)
(declare-fun |v:x26| () Int)
(declare-fun |v:x27| () Int)
(declare-fun |v:x5| () Int)
(declare-fun |v:x6| () Int)
(declare-fun |v:x7| () Int)
(declare-fun |v:x8| () Int)
(declare-fun |v:x9| () Int)
(assert
 (>= |v:x0| 0))
(assert
 (>= |v:x1| 0))
(assert
 (>= |v:x2| 0))
(assert
 (>= |v:x3| 0))
(assert
 (>= |v:x10| 0))
(assert
 (>= |v:x11| 0))
(assert
 (>= |v:x12| 0))
(assert
 (>= |v:x13| 0))
(assert
 (>= |v:x14| 0))
(assert
 (>= |v:x15| 0))
(assert
 (>= |v:x16| 0))
(assert
 (>= |v:x17| 0))
(assert
 (>= |v:x18| 0))
(assert
 (>= |v:x19| 0))
(assert
 (>= |v:x20| 0))
(assert
 (>= |v:x21| 0))
(assert
 (>= |v:x4| 0))
(assert
 (>= |v:x22| 0))
(assert
 (>= |v:x23| 0))
(assert
 (>= |v:x24| 0))
(assert
 (>= |v:x25| 0))
(assert
 (>= |v:x26| 0))
(assert
 (>= |v:x27| 0))
(assert
 (>= |v:x5| 0))
(assert
 (>= |v:x6| 0))
(assert
 (>= |v:x7| 0))
(assert
 (>= |v:x8| 0))
(assert
 (>= |v:x9| 0))
(assert
 (= |v:x0| (* |v:x1| |v:x2|)))
(assert
 (= |v:x1| (* |v:x2| |v:x3|)))
(assert
 (= |v:x10| (* |v:x11| |v:x12|)))
(assert
 (= |v:x11| (* |v:x12| |v:x13|)))
(assert
 (= |v:x12| (* |v:x13| |v:x14|)))
(assert
 (= |v:x13| (* |v:x14| |v:x15|)))
(assert
 (= |v:x14| (* |v:x15| |v:x16|)))
(assert
 (= |v:x15| (* |v:x16| |v:x17|)))
(assert
 (= |v:x16| (* |v:x17| |v:x18|)))
(assert
 (= |v:x17| (* |v:x18| |v:x19|)))
(assert
 (= |v:x18| (* |v:x19| |v:x20|)))
(assert
 (= |v:x19| (* |v:x20| |v:x21|)))
(assert
 (= |v:x2| (* |v:x3| |v:x4|)))
(assert
 (= |v:x20| (* |v:x21| |v:x22|)))
(assert
 (= |v:x21| (* |v:x22| |v:x23|)))
(assert
 (= |v:x22| (* |v:x23| |v:x24|)))
(assert
 (= |v:x23| (* |v:x24| |v:x25|)))
(assert
 (= |v:x24| (* |v:x25| |v:x26|)))
(assert
 (= |v:x25| (* |v:x26| |v:x27|)))
(assert
 (= |v:x3| (* |v:x4| |v:x5|)))
(assert
 (>= |v:x3| 1))
(assert
 (= |v:x4| (* |v:x5| |v:x6|)))
(assert
 (= |v:x5| (* |v:x6| |v:x7|)))
(assert
 (= |v:x6| (* |v:x7| |v:x8|)))
(assert
 (= |v:x7| (* |v:x8| |v:x9|)))
(assert
 (= |v:x8| (* |v:x10| |v:x9|)))
(assert
 (= |v:x9| (* |v:x10| |v:x11|)))
(assert
 (not (= 1 |v:x3|)))
(check-sat)

; file: queries/hard/009_qf_mdo_25aac060b9.smt2
; sha256: 25aac060b90d550caf23d7aba9d6b10081c775a87e4c31d46873eb42ef2aba63
; bucket: QF_MDO
; subtags: quadratic_only
; dims: vars=28 (dim=28, idx=0, any=0) atoms=56 nl_atoms=26 max_deg=2
; entry_points: unique_from_stated_pin
; caller_modules: facts
; workloads: tests/test_facts.py::test_a_chain_of_26_product_equalities_bounds_work
; sr_verdicts: {"unknown": 1} max_ms=430.716 hit_largest_core=False
(set-logic QF_NIA)
(set-info :status unknown)
(declare-fun |v:x0| () Int)
(declare-fun |v:x1| () Int)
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
(declare-fun |v:x2| () Int)
(declare-fun |v:x20| () Int)
(declare-fun |v:x21| () Int)
(declare-fun |v:x22| () Int)
(declare-fun |v:x23| () Int)
(declare-fun |v:x24| () Int)
(declare-fun |v:x25| () Int)
(declare-fun |v:x26| () Int)
(declare-fun |v:x27| () Int)
(declare-fun |v:x3| () Int)
(declare-fun |v:x4| () Int)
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
 (>= |v:x2| 0))
(assert
 (>= |v:x20| 0))
(assert
 (>= |v:x21| 0))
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
 (>= |v:x3| 0))
(assert
 (>= |v:x4| 0))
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
 (let ((?x33 (* |v:x1| |v:x2|)))
 (= |v:x0| ?x33)))
(assert
 (let ((?x35 (* |v:x2| |v:x3|)))
 (= |v:x1| ?x35)))
(assert
 (let ((?x37 (* |v:x11| |v:x12|)))
 (= |v:x10| ?x37)))
(assert
 (let ((?x39 (* |v:x12| |v:x13|)))
 (= |v:x11| ?x39)))
(assert
 (let ((?x41 (* |v:x13| |v:x14|)))
 (= |v:x12| ?x41)))
(assert
 (let ((?x43 (* |v:x14| |v:x15|)))
 (= |v:x13| ?x43)))
(assert
 (let ((?x45 (* |v:x15| |v:x16|)))
 (= |v:x14| ?x45)))
(assert
 (let ((?x47 (* |v:x16| |v:x17|)))
 (= |v:x15| ?x47)))
(assert
 (let ((?x49 (* |v:x17| |v:x18|)))
 (= |v:x16| ?x49)))
(assert
 (let ((?x51 (* |v:x18| |v:x19|)))
 (= |v:x17| ?x51)))
(assert
 (let ((?x53 (* |v:x19| |v:x20|)))
 (= |v:x18| ?x53)))
(assert
 (let ((?x55 (* |v:x20| |v:x21|)))
 (= |v:x19| ?x55)))
(assert
 (let ((?x57 (* |v:x3| |v:x4|)))
 (= |v:x2| ?x57)))
(assert
 (let ((?x59 (* |v:x21| |v:x22|)))
 (= |v:x20| ?x59)))
(assert
 (let ((?x61 (* |v:x22| |v:x23|)))
 (= |v:x21| ?x61)))
(assert
 (let ((?x63 (* |v:x23| |v:x24|)))
 (= |v:x22| ?x63)))
(assert
 (let ((?x65 (* |v:x24| |v:x25|)))
 (= |v:x23| ?x65)))
(assert
 (let ((?x67 (* |v:x25| |v:x26|)))
 (= |v:x24| ?x67)))
(assert
 (let ((?x69 (* |v:x26| |v:x27|)))
 (= |v:x25| ?x69)))
(assert
 (let ((?x71 (* |v:x4| |v:x5|)))
 (= |v:x3| ?x71)))
(assert
 (>= |v:x3| 1))
(assert
 (let ((?x75 (* |v:x5| |v:x6|)))
 (= |v:x4| ?x75)))
(assert
 (let ((?x77 (* |v:x6| |v:x7|)))
 (= |v:x5| ?x77)))
(assert
 (let ((?x79 (* |v:x7| |v:x8|)))
 (= |v:x6| ?x79)))
(assert
 (let ((?x81 (* |v:x8| |v:x9|)))
 (= |v:x7| ?x81)))
(assert
 (let ((?x83 (* |v:x10| |v:x9|)))
 (= |v:x8| ?x83)))
(assert
 (let ((?x85 (* |v:x10| |v:x11|)))
 (= |v:x9| ?x85)))
(assert
 (not (= 1 |v:x10|)))
(check-sat)

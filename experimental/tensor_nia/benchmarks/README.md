# SMT-LIB2 benchmark showcase and census data

This directory stores the machine-readable Artifact 1 census output and a curated 96-file SMT-LIB2 showcase harvested from `shaperules._smt` across 28 NumPy test files (1,984 passing tests) and 67 nonlinear stress scenarios.

## Contents

- `summary.json`: Complete machine-readable statistics for all 18,365 questions put to Z3 (14,743 unique queries; 7,097 nonlinear), organic-API breakdowns, caller-module and entry-point matrices, nonlinear subtag counts, `_rewritten` bucket transitions, stress scenario timings, the 1,151-query export manifest, and per-file 4-tactic Z3 5.5.0 benchmark results over 761 queries.
- `queries/z3_timeouts/` (68 `.smt2` files): Every benchmarked query where **both** stock `z3_default` and `z3_qfnia` timed out past 1,000 ms (`Cyclic_NIA`: 15, `Mixed_Poly_Single_NL`: 28, `Layout_Bilinear`: 17, `QF_MDO`: 8 under the current classifier after skipping trivial non-negative nonlinear inequalities; `summary.json` retains the original census snapshot counts of 26 / 17 / 17 / 8).
- `queries/largest_core/` (3 `.smt2` files): Every query across all 14,743 unique queries that triggered `_LARGEST = 2**256`'s `unsat_core()` guard.
- `queries/representative/` (25 `.smt2` files): Curated organic hard and representative queries across `QF_MDO` (`layout.reshape` / `chains` `_all_alike`), `disguised_factored_product` (`conv-pool-flatten` and `requires`), `Layout_Bilinear`, `Stratified_LIA_MDO`, `Mixed_Poly_Single_NL`, and `Cyclic_NIA`.

## Regenerating the full 1,151-file corpus

The full corpus (1,151 `.smt2` files in the committed census: 511 `hard/` + per-bucket sets) can be generated again:

```sh
uv run python -m experimental.tensor_nia.smt_census all --out /tmp/smt_census_full --timeout-ms 1000 --slow-ms 50.0 --max-per-bucket 120
```

The command runs the tests on all cores and then the benchmark. We did not time it as a whole. A new run gives a similar corpus, not the same one. One harvest at the census commit, in a single process and without the benchmark, took 8 minutes and gave 15,662 questions, 12,601 unique queries, 6,856 nonlinear ones and 520 hard ones, with `QF_MDO` at 45.6% of the organic nonlinear queries. Likely reasons are that Hypothesis draws other examples, that one process keeps cached answers between tests while the command above uses many processes, and that `--slow-ms` is a wall-clock limit. We did not separate them.

# Notes for coding agents

Short rules for agents working in this repository; Claude Code reads them through `CLAUDE.md`. The detail is in [docs/contributing.md](docs/contributing.md) and [docs/internals/other-libraries.md](docs/internals/other-libraries.md): read them before changing the tests, the tools or CI.

## Conventions

- Set up with `uv sync`. Run the suite with `uv run pytest` (NumPy only, parallel) and lint as CI's `lint` job does: `uv run ruff check .` and `uv run mypy` (strict).
- torch and JAX are not in the project's environment. Install the pinned versions into `.libraries` as [Compare with torch and JAX](docs/contributing.md#compare-with-torch-and-jax) says.
- Every Markdown file has each paragraph and each bullet on one line, never wrapped at 80 columns or any other width. `tests/test_markdown.py` fails on a wrapped line, and `python tools/markdown_lines.py FILE` joins one. Write pull request bodies the same way.
- Every change gets a bullet in `CHANGELOG.md` under `## Unreleased`. A change to CI, the tests or the tools goes under `### Internal`; add that heading if it is missing. One line per bullet, in the file's voice.
- Generated files are regenerated, never edited by hand: `_tables.py`, `_libraries/*_types.py`, `_libraries/raises.py`, `_found.py`, `tools/comparison.json`, the golden capture. [docs/contributing.md](docs/contributing.md) gives each command.

## Anything that touches JAX: CI's cost first

JAX called eagerly compiles one XLA program per function, element types and shapes, a few ms each, and runs it once. Hypothesis draws new shapes all the time, so an eager JAX call in a property test is mostly compile time. Even making an array from NumPy's, `jnp.asarray(np.zeros(shape))`, compiles for each new shape. And every JAX check runs twice, once per mode, `jax32` and `jax64`.

Where JAX runs in CI:

- `properties` in `.github/workflows/ci.yml`: `JAX (property tests, jax32)`, `JAX (property tests, jax64)` and torch's, each on a runner of its own, run `tests/test_shape_rules.py`, `tests/test_runs.py`, `tests/test_advanced_indexing.py` and `tests/test_by_value.py` with `-n auto --dist worksteal`, `SHAPERULES_EXAMPLES=100` and `SHAPERULES_RUN_EXAMPLES=30`.
- `libraries` in `ci.yml`: one job per entry of the `plan` job's `LIBRARIES` list that must measure, eight of them JAX's (shapes, element types, tables and element-type exceptions, per mode).
- `JAX (profile)` in `ci.yml`: `tools/check_profile.py` for both modes, on every pull request; the `plan` job does not gate it.
- `.github/workflows/libraries-weekly.yml`: `JAX (property tests, eager, jax32)` and `(…, jax64)` run the `properties` command with every call run, about twenty minutes a mode, beside the latest versions and the recording job.

The runners are GitHub-hosted, 4 vCPUs each. The account runs about 20 jobs at once, and waiting for a runner, not running, was the bottleneck. The target is each JAX property job and each `libraries` job under about ten minutes on CI, about 1,100 CPU-seconds over four workers. `tests/test_by_value.py` calls JAX eagerly on purpose, since some of JAX's bugs are differences between a call traced and the same call run, and it is the largest share of the JAX property jobs: check its cost before adding to it.

The cheap paths are already there, in `_Jax` of `tools/libraries.py`:

- `made`, the oracle of the swapped property tests, traces the call with `jax.jit(f).trace(...)` over the `ShapeDtypeStruct`s `operand` gives; it runs the call only where tracing cannot answer, `repeat` by a list of counts and `tile` by a negative count.
- `result`, the element-type tables, traces and lowers (`.trace(...).lower()`), since JAX makes some refusals only when lowering.
- `answer`, the comparison's shape grid, uses `jax.eval_shape`.
- JAX's traceback filtering is off: it costs 2 to 3 ms a refusal.
- `SHAPERULES_ORACLE_EAGER=1` for the tests and `--eager` for `tools/compare_libraries.py` and `tools/generate_tables.py` force every call to run; the answers must not change.

### Before adding a JAX call, test, table or workflow step

1. Name the CI job that will run it and how often: every pull request, every push to main, or weekly. Estimate what it adds to that job.
2. In anything that runs on a pull request, use the traced paths above, not eager calls. A check only an eager call can make, such as a refusal JAX makes only when lowering or compiling, goes in `libraries-weekly.yml`.
3. Where running the call is the point of a test, say why in the test, keep the number of calls small, and give its CPU time in the pull request.
4. Measure the job's CPU time locally before and after the change, with CI's own command (below), and put both numbers, user plus sys and wall, in the pull request.
5. Add every new file a JAX check or the property tests read to the `plan` job in `ci.yml`: to the entry's `reads` (and `pins` for a new library) for a `libraries` check, to the one `reads=` line of the step for the property tests. A file not listed never measures a check again on a pull request. A file every entry reads, `tools/libraries.py`, `tools/generate_tables.py`, the pins or `ci.yml` itself, makes all eleven `libraries` checks and all three property jobs measure when touched.
6. When the cost changes, update the numbers in the comments of `ci.yml` and `libraries-weekly.yml` and in the two docs pages above.
7. Add no CI job or matrix entry without saying in the pull request what it costs in runner minutes a run and in places in the queue. Prefer adding to a job that exists.
8. Run local measurements one at a time and keep them short: few examples while iterating, CI's numbers only for the before and after. The machine may be shared and busy.

### Measure as CI does

CI's runners have four CPUs, so use `-n 4` where CI says `-n auto`. One JAX mode of the `properties` job, from the `.libraries` environment, then again with `jax64`:

```sh
time (JAX_PLATFORMS=cpu SHAPERULES_ORACLE=jax32 SHAPERULES_EXAMPLES=100 SHAPERULES_RUN_EXAMPLES=30 .libraries/bin/python -m pytest -p no:cacheprovider -q -n 4 --dist worksteal tests/test_shape_rules.py tests/test_runs.py tests/test_advanced_indexing.py tests/test_by_value.py)
```

A `libraries` check runs its entry's `run` line from the `plan` job, for example:

```sh
time (JAX_PLATFORMS=cpu .libraries/bin/python tools/compare_libraries.py --check --libraries jax32 --only shapes)
```

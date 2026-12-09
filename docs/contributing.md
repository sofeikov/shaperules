# Development

## Set up

The project uses [uv](https://docs.astral.sh/uv/). From a checkout:

```sh
uv sync
```

This creates the environment with the development tools: pytest, Hypothesis, NumPy, ruff and mypy. NumPy is a development dependency only. The package itself depends on nothing.

## Run the tests

```sh
uv run pytest
```

One command runs everything that is a test:

- the unit and property tests in `tests/`;
- the examples in the docstrings under `src/`;
- the examples in `README.md` and in every page under `docs/`.

The run is parallel and takes a few seconds.

The property tests draw 400 examples per rule by default. A long run draws as many as you ask for:

```sh
SHAPERULES_EXAMPLES=20000 uv run pytest
```

Do a long run after changing a rule or the size algebra.

The tests that decide `broadcast`, `index` and `reduce` (see [From tested to proven](internals/deciding.md)) draw 150 examples per rule, and `SHAPERULES_DECIDED_EXAMPLES` draws more. The report of the pieces the sizes 0 to 3 never enter is

```sh
uv run python -m tools.unreached_pieces
```

To run against another NumPy, as CI does:

```sh
uv run --with 'numpy==2.1.*' python -m pytest
```

## Lint and type-check

```sh
uv run ruff check .
uv run mypy
```

mypy runs in strict mode on `src/shaperules`. CI runs both.

## Regenerate the tables

`src/shaperules/_tables.py` holds the result types of NumPy's ufuncs and reductions, and `src/shaperules/_libraries/numpy_types.py` NumPy's element types: the promotion of two, `can_cast`, an array beside a Python number and the type of a Python number alone. Both are generated and must not be edited by hand:

```sh
uv run python tools/generate_tables.py
```

The script asks the installed NumPy and rewrites the files. Before it writes, it checks that the fold the package makes of the promotion of two equals NumPy's own promotion on every set of two or more of the fourteen types, and beside Python numbers, and stops with the counterexamples if not. Regenerate when a new NumPy adds a ufunc or changes a result type, and commit the new files. The tests in `tests/test_tables.py` and `tests/test_element_types.py` fail when the shipped tables differ from the NumPy under test, so a stale file cannot pass CI.

Generate with the newest NumPy the project supports. A ufunc that an older NumPy lacks is skipped when the tables are tested there.

torch's and JAX's element types and tables, `src/shaperules/_libraries/torch_types.py`, `jax32_types.py` and `jax64_types.py`, are generated the same way, each in a process of its own, in the environment of [Compare with torch and JAX](#compare-with-torch-and-jax):

```sh
.libraries/bin/python tools/generate_tables.py --library torch
.libraries/bin/python tools/generate_tables.py --library jax32
.libraries/bin/python tools/generate_tables.py --library jax64
```

Each asks the library for its type list, the promotion of two, `can_cast` under each casting rule it takes, Python numbers, and its ufuncs, reductions and products over its own types, and checks the fold the package makes of the promotion of two against the library's own promotion of several before it writes. `--check` asks again and compares with the file, as the `libraries (torch tables)`, `libraries (jax32 tables)` and `libraries (jax64 tables)` jobs of CI do on the pinned versions. JAX's cells are traced and lowered rather than run, since run eagerly each is compiled first ([Other libraries: measured](internals/other-libraries.md#element-types)); `--eager` runs them, which takes several times as long and must give the same file. Regenerate after raising a pin, and commit the files.

`src/shaperules/_found.py` holds the [found rules](guide/found-rules.md) shipped for NumPy functions. It is generated the same way:

```sh
uv run python tools/find_rules.py
```

The functions are listed in the script. `tests/test_found.py` finds each rule again on the NumPy under test and fails on any difference.

## The golden capture

`tests/golden/numpy.json.gz` records the full answer of every public rule on fixed grids of calls, about 258,000 of them: the repr, every field of a refusal, `doubts`, `partial` and the cases. `tests/test_golden.py` makes the calls again and fails on any difference, with the first few calls that changed. It guards the restructuring of the rules into libraries ([Other libraries](internals/other-libraries-design.md)), which must change nothing, down to the messages.

A change to a message, a likely reading or the cases is meant to fail it. When the change is intended, write the file again and commit it with the change:

```sh
uv run python tools/golden.py
```

`--check` compares without writing, and `--show GROUP` prints the calls of a group with their answers. The grids are in `tools/golden.py`. Left out: `dtypes.ufunc_table` and `functions.find_rule`, which ask NumPy at run time, and the helpers of `dims`, `forms`, `cases` and `facts`, which return sizes and conditions rather than answers.

## Compare with torch and JAX

`tools/comparison.json` holds what NumPy and torch, JAX in both modes and array-api-strict answer to the same calls, and [Other libraries: measured](internals/other-libraries.md) is generated from it. The libraries are not in the project's environment. Install the versions of `tools/libraries-pinned.txt` beside the checkout, torch from its CPU index, and measure:

```sh
uv venv --python 3.12 .libraries
uv pip install --python .libraries/bin/python --torch-backend cpu -r tools/libraries-pinned.txt
uv pip install --python .libraries/bin/python -e .
.libraries/bin/python tools/compare_libraries.py
uv run python tools/compare_libraries.py --render
```

The first command rewrites `tools/comparison.json`, one process per library, side by side; JAX takes the longest. Its calls are traced rather than run, and those of the element types lowered too, since run eagerly each is compiled for its element types and shape; `--eager` runs them all, which takes several times as long and must give the same data ([Other libraries: measured](internals/other-libraries.md#how-it-is-measured)). The second rewrites the generated part of the page from it, and needs no other library. `--check` measures again and compares with the file without writing it, as the `libraries` jobs of CI do, `--libraries torch,jax32` measures some libraries only, and `--check --only element-types` or `--only shapes` measures and compares one part of each library. `tests/test_comparison.py` fails when the page differs from the file.

Regenerate after changing the grid or an adapter (`tools/compare_libraries.py`, `tools/libraries.py`), and after raising a pin. Commit the file and the page together.

CI makes these checks on the pinned versions in the `libraries` jobs of `.github/workflows/ci.yml`, each on a runner of its own with only its libraries installed: the comparison of NumPy, array-api-strict and torch whole, the comparison of each JAX mode in two parts, its element types and its shapes, and the tables of torch and of each JAX mode. Nothing of the rules can change JAX's element types: they are asked through `tools/generate_tables.py`, which reads only the registry of type codes, `_libraries/codes.py`. The shapes take their grid's reductions from the rules and name NumPy's refusals by them. On a pull request a job measures when the change touches a file its check reads: the tools it runs, the pins, the file it compares with, `codes.py`, for the tables `_libraries/elements.py`, and the workflow. Otherwise it passes without measuring. A job that measures and passes keeps a marker in the Actions cache under a hash of those files, with all of `src/shaperules` for the checks that ask the rules and `_libraries/records.py` for the tables, and of the week; a run that finds the marker for its own state passes without measuring again. On main a job measures unless that state has passed on main in the same week, so a change to a rule measures the shapes again and not JAX's element types. The matrix of the job lists what each check reads: add a file there when a tool starts to read it.

The exception each library raises, by rule and refusal kind, is generated from the same file. Write it again after the comparison, and check it against the libraries:

```sh
uv run python tools/generate_raises.py
.libraries/bin/python tools/check_raises.py
```

The first rewrites `src/shaperules/_libraries/raises.py`, and `tests/test_raises.py` fails when it differs from `tools/comparison.json`. Where one rule and kind raised several classes, the map names the narrowest class they all derive from, down to `Exception`; a class that is neither Python's nor NumPy's, such as JAX's `MLIRError`, must be named with its bases in the script's `OWN_CLASSES`. The second makes every call of the grid that NumPy refuses on each library, relabels the rules' refusal by the map, and fails on any call where the library raises a class that is not the one named.

A library's profile, the decisions the rules make for it (`src/shaperules/_libraries/jax.py` for JAX), is written by hand and checked against the library on the same grid:

```sh
.libraries/bin/python tools/check_profile.py
```

It asks every call of the grid of the rules answering for the library, through `sr.library`'s facade, and of the library, JAX in both modes side by side, about six minutes, and fails where the rules answer `Known` or `Refused` and the library does otherwise, printing the smallest call of each kind. It also counts the calls each of the library's bug guards (`_dialect.JAX_BUGS`) keeps from its rule, and fails for a guard that keeps none: a new guard needs a call of the grid it keeps, and so does a new decision. `--library jax32` checks one mode. The `JAX (profile)` job of CI runs it on every pull request, since a change to any rule may change what it answers for JAX.

## Time the questions

```sh
uv run python tools/benchmark.py
```

prints the time of the questions a run-time client asks most, as the table in [Performance](internals/performance.md). Take it again after changing a rule that has a fast path.

## Build the documentation

The site is built with MkDocs, Material for MkDocs and mkdocstrings. They are in the `docs` dependency group.

```sh
uv run --group docs mkdocs serve
```

serves the site locally and rebuilds on change.

```sh
uv run --group docs mkdocs build --strict
```

builds it into `site/` the way CI does. `--strict` turns a broken link or a page missing from the navigation into a failure. The site is deployed to GitHub Pages by the `Docs` workflow on a push to `main`.

The API reference is generated from the docstrings, which are in Google style.

## Write examples that are tests

Every Python example in the README and the documentation is a doctest and is run by `uv run pytest`. To add one:

- Write it as a session inside a fenced `python` block: `>>>` lines, each followed by its exact output.
- Leave a blank line between the last line of output and the closing fence. Without it the fence is read as part of the expected output.
- Run the example and paste what it prints. Do not write an output from memory.
- All the examples of one file share one namespace, from top to bottom. Import `shaperules as sr` once near the top of the page.
- Show a symbolic shape with `sr.fmt_shape` or `sr.fmt`, or compare it with `==`. The `repr` of a formula is exact and hard to read.

This page follows the convention:

```python
>>> import shaperules as sr

>>> sr.fmt_shape(sr.matmul((2, "n"), ("n", "k")).value)
'(2, k)'

```

Long expected output can be wrapped at a space. Whitespace differences are ignored.

## Releasing

A release is a version on PyPI. It starts with a pushed tag and ends with an approval, and both are the maintainer's.

1. A pull request sets the version in `pyproject.toml`, the one place that holds it, and gives the version its section in `CHANGELOG.md` with the date. `shaperules.__version__` reads the installed package's metadata. `CHANGELOG.md` is written one line per paragraph and bullet, like every Markdown file (see [Writing style](#writing-style)): the section becomes the GitHub release's text, which shows every newline as a line break. `tests/test_release.py` fails on a wrapped line.
2. After the pull request is merged, the maintainer tags that commit `v<version>` and pushes the tag.
3. The tag starts [release.yml](https://github.com/sofeikov/shaperules/blob/main/.github/workflows/release.yml). It checks the tag against `pyproject.toml`, the commit against `main` and the changelog for the version's section (`tools/release_verify.py`), builds the wheel and the source distribution, installs the wheel alone on each supported Python with no NumPy present, and runs the test suite against the installed wheel.
4. The `pypi` job then waits for the maintainer's approval and uploads. A GitHub release follows, with the version's changelog section as its text.

No PyPI token exists. PyPI accepts an upload for shaperules only from that workflow in the `pypi` environment of this repository (trusted publishing), the environment accepts only `v*` tags and needs the approval, and a ruleset lets only the maintainer create a `v*` tag.

PyPI never accepts the same version twice. If a run fails before the upload, delete the tag, fix the problem on `main` and tag again. After the upload a fix is a new version.

The workflow also runs on pull requests that touch the package, without the last two jobs, so a wheel that does not build or install is caught before a tag exists.

## Repository layout

| Path | Holds |
|---|---|
| `src/shaperules/forms.py` | The three canonical forms and their arithmetic. |
| `src/shaperules/dims.py` | Sizes: integers, forms and `ANY`. Parsing, printing, arithmetic, comparisons. |
| `src/shaperules/outcome.py` | The three answers and `Refusal`. |
| `src/shaperules/_assemble.py` | Joining per-axis answers into the answer for a shape. |
| `src/shaperules/elementwise.py` | `broadcast`, `broadcast_pair`, `match_pair`, `matmul`, `broadcast_to`, `broadcast_arrays`, `where`, `clip`. |
| `src/shaperules/products.py` | `dot`, `inner`, `outer`, `tensordot`, `vecdot`. |
| `src/shaperules/axes.py` | Reductions, running totals, transposes, `squeeze`, `expand_dims`. |
| `src/shaperules/reshaping.py` | `reshape`, `concatenate`, `stack` and the stacks built on `concatenate`. |
| `src/shaperules/functions.py` | `like`, `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `partition`, `argpartition`, and the registry of found rules. |
| `src/shaperules/_find.py` | `find_rule`'s search: the probes, the fit and the hold. |
| `src/shaperules/_found.py` | The generated found rules for NumPy. |
| `tools/find_rules.py` | The generator of the found rules. |
| `src/shaperules/indexing.py` | `index`, `slice_length`. |
| `src/shaperules/repairs.py` | `repairs`: the small edits after which a call is proven. |
| `src/shaperules/dtypes.py` | Promotion, casting, and the lookups into the tables. |
| `src/shaperules/_tables.py` | The generated tables of NumPy's ufuncs, reductions and products. |
| `tools/generate_tables.py` | The generator of the tables. |
| `tools/libraries.py` | The adapters: what a NumPy call is in torch, JAX and array-api-strict. |
| `tools/compare_libraries.py`, `tools/comparison.json` | The comparison of NumPy with those libraries, and its data. |
| `tools/libraries-pinned.txt` | The versions the comparison was made with. |
| `src/shaperules/_libraries/` | The libraries the rules answer for: `records.py`, the decisions every library makes, and `numpy.py`, NumPy's profile. `reduce_shape` reads its reductions, `index` its indexing, the axis rules their axes, `concatenate` its joins, the products theirs, `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `clip` and `expand_dims` their functions, and `result_type` its promotion ([#51](https://github.com/sofeikov/shaperules/issues/51)). The rules of `dtypes` read the library's `ElementTypes`: `codes.py` is the one registry of type codes, `numpy_types.py` NumPy's generated types and `torch_types.py`, `jax32_types.py` and `jax64_types.py` torch's and JAX's, `generated.py` builds a record from such a file, and `elements.py` is `Library.dtypes`, the names `shaperules.dtypes` gives NumPy's, over a library's tables ([#52](https://github.com/sofeikov/shaperules/issues/52)). |
| `src/shaperules/_context.py` | What a rule reads beyond its arguments: the facts it was given and, in `LIBRARY`, the library it answers for. |
| `tests/test_library.py` | NumPy's profile against the rules, the rules answering by any record a profile holds, the cases written without reading the library, and no library module importing the engine. |
| `src/shaperules/_fast.py` | The fast path for integer shapes. |
| `tools/benchmark.py` | The timings of [Performance](internals/performance.md). |
| `tests/test_fast_path.py` | The fast path against the general one. |
| `tools/golden.py`, `tests/test_golden.py` | The golden capture of every public rule's answers, and its test. |
| `tests/oracle.py` | The comparison of a rule's answer with NumPy for every assignment. |
| `tests/test_shape_rules.py` | One property test per shape rule. |
| `tests/deciding.py` | Deciding sets: the assignments on which agreeing with NumPy is agreeing everywhere. |
| `tests/test_deciding.py` | What `broadcast`, `index` and `reduce` compare, and their answers held on their deciding sets. |
| `tools/unreached_pieces.py` | The report of the pieces the sizes 0 to 3 never enter. |
| `tests/test_repairs.py` | Every repair made to real arrays and held against NumPy. |
| `tests/test_dims.py` | Property tests of the size algebra. |
| `tests/test_dtypes.py` | The exhaustive comparisons of element types. |
| `tests/test_tables.py` | The shipped tables against the NumPy under test. |
| `tests/test_element_types.py` | The code registry, NumPy's generated element types and their proofs, and the rules over another library's types. |
| `tests/test_found.py` | The finder, the registry, and the shipped found rules against NumPy. |
| `tests/test_outcome.py` | The three answers, `unwrap` and `best`. |
| `tools/markdown_lines.py`, `tests/test_markdown.py` | Every Markdown file one line per paragraph: the joiner and the test. |
| `docs/`, `mkdocs.yml` | This site. |

## Add a shape rule

1. Write the rule in the module it belongs to. It takes shapes as `ShapeLike | str`, reads them with `as_shape`, and returns an `Outcome[Shape]`.
2. Answer `Known` or `Refused` only for what holds for every assignment of the names, with 0, 1 and equal names in mind. Answer `Unknown` otherwise, with a reason, and with a likely reading where there is one.
3. Give each new refusal a `kind` and the name of the exception NumPy raises.
4. Add a property test to `tests/test_shape_rules.py` that passes the rule's answer and the real NumPy call to `check`. The oracle does the rest.
5. Do a long run. Read every failure as a fact about NumPy first.
6. Export the rule from `shaperules/__init__.py`. Document it in `docs/guide/shape-rules.md`, add its refusals to `docs/reference/refusals.md`, and add a line to `CHANGELOG.md`.

## Writing style

The documentation is plain and concrete. Say what a thing does and where its limits are. Use short declarative sentences. Define a term the first time it appears. Use a table only for facts that can be listed. Do not claim anything the code does not do. When unsure, read the code or run it.

Every Markdown file, the documentation pages, `README.md` and `CHANGELOG.md` alike, has each paragraph and each bullet on one line. Do not wrap prose at 80 columns or any other width; let the editor wrap it. Tables, fenced code and doctest output keep their own lines. `tests/test_markdown.py` fails on a wrapped line, and `python tools/markdown_lines.py FILE...` joins the lines of a wrapped file in place.

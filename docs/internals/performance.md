# Performance

A run-time client asks a question for every call it records, so the cost of
one question matters. A rule over integer sizes takes a fast path: when every
size of every operand is a plain `int`, the answer is built directly, with no
formulas and no answer per axis. `broadcast`, `matmul` and `index` have one.
`ufunc_dtype` keeps its answer for operands written as names, so a repeated
question is one lookup.

The fast path answers only what is valid. A call NumPy refuses, a size that
is a name, and a size that is not a plain `int` (a NumPy integer, a bool) go
the general way, which gives the same answer for every input the fast path
answers. `tests/test_fast_path.py` holds the two to each other. A shape
with a [run of axes](runs.md) always goes the general way.

## Timings

Taken with `tools/benchmark.py` on an Apple M1 Pro, Python 3.13, NumPy 2.5.
Each time is the best of 5 runs of 20,000 calls.

| Question | 0.5.1 | 0.6.0 | The other way |
|---|---|---|---|
| `sr.broadcast((1000, 500), (500,))` | 5.24 µs | 0.79 µs | `np.broadcast_shapes`: 0.82 µs |
| `sr.broadcast` of two equal shapes | 6.26 µs | 0.54 µs | a tuple comparison: 0.02 µs |
| `sr.ufunc_dtype("add", "float64", "int16")` | 1.78 µs | 0.28 µs | `np.add.resolve_dtypes`: 0.51 µs |
| `sr.index((1000, 500), (slice(1, -1), slice(None)))` | 3.02 µs | 0.89 µs | |
| `sr.reduce_shape("sum", (1000, 500), 1, False)` | 1.40 µs | 1.56 µs | |
| `sr.matmul((1000, 500), (500, 3))` | 4.63 µs | 0.66 µs | |
| `sr.broadcast((n, 500), (n, 1))`, `n` a name | 7.04 µs | 7.84 µs | |

A question about names takes the general path and costs about what it did. So
does `reduce_shape`, which has no fast path yet. A rule outside the fast path
pays about 0.1 µs for its `facts=` keyword, given or not.

To take the table again:

```sh
uv run python tools/benchmark.py
```

The timings vary by a few tenths of a microsecond from run to run. The
library is pure Python, and there is no compiled core.

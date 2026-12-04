"""Time the questions a run-time client asks most, beside NumPy's own answer.

Each question is timed as the best of 5 runs of 20,000 calls, and printed in
microseconds per call. NumPy is optional: without it the right-hand column
is left empty.

Run it with `uv run python tools/benchmark.py`. The table in
`docs/internals/performance.md` was taken with it.
"""
from __future__ import annotations

import sys
import timeit
from collections.abc import Callable

import shaperules as sr

try:
    import numpy as np
except ImportError:  # pragma: no cover - the benchmark runs without NumPy too
    np = None  # type: ignore[assignment]

N = sr.sym("n")

QUESTIONS: list[tuple[str, Callable[[], object], str, Callable[[], object] | None]] = [
    (
        "sr.broadcast((1000, 500), (500,))",
        lambda: sr.broadcast((1000, 500), (500,)),
        "np.broadcast_shapes",
        (lambda: np.broadcast_shapes((1000, 500), (500,))) if np else None,
    ),
    (
        "sr.broadcast of two equal shapes",
        lambda: sr.broadcast((1000, 500), (1000, 500)),
        "a tuple comparison",
        lambda: (1000, 500) == (1000, 500),
    ),
    (
        'sr.ufunc_dtype("add", "float64", "int16")',
        lambda: sr.ufunc_dtype("add", "float64", "int16"),
        "np.add.resolve_dtypes",
        (lambda: np.add.resolve_dtypes((np.dtype("float64"), np.dtype("int16"), None))) if np else None,
    ),
    (
        "sr.index((1000, 500), (slice(1, -1), slice(None)))",
        lambda: sr.index((1000, 500), (slice(1, -1), slice(None))),
        "",
        None,
    ),
    (
        'sr.reduce_shape("sum", (1000, 500), 1, False)',
        lambda: sr.reduce_shape("sum", (1000, 500), 1, False),
        "",
        None,
    ),
    (
        "sr.matmul((1000, 500), (500, 3))",
        lambda: sr.matmul((1000, 500), (500, 3)),
        "",
        None,
    ),
    (
        "sr.broadcast((n, 500), (n, 1)), n a name",
        lambda: sr.broadcast((N, 500), (N, 1)),
        "",
        None,
    ),
]


def per_call(function: Callable[[], object], number: int = 20_000, repeat: int = 5) -> float:
    """The best time of one call, in microseconds."""
    return min(timeit.repeat(function, number=number, repeat=repeat)) / number * 1e6


def main() -> None:
    print(f"Python {sys.version.split()[0]}, shaperules {sr.__version__}" + (f", NumPy {np.__version__}" if np else ""))
    print()
    print("| Question | shaperules | The other way |")
    print("|---|---|---|")
    for question, function, other, other_function in QUESTIONS:
        ours = f"{per_call(function):.2f} µs"
        theirs = f"{other}: {per_call(other_function):.2f} µs" if other_function is not None else other
        print(f"| `{question}` | {ours} | {theirs} |")


if __name__ == "__main__":
    main()

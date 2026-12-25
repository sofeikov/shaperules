"""Client snippet checked by `mypy --strict` in CI (issue #362)."""
from __future__ import annotations

import numpy as np

import shaperules as sr


def main() -> None:
    # 1. The value of an answer.
    broadcasted = sr.fmt_shape(sr.broadcast(("batch", 1, 3), ("n", 3)).unwrap())
    assert broadcasted == "(batch, n, 3)", broadcasted
    rows, cols = sr.reshape((12,), (3, -1)).unwrap()
    assert (rows, cols) == (3, 4), (rows, cols)

    # 2. Arguments that the docs name.
    assert sr.broadcast((1, 2), 2) == sr.Known((1, 2))
    assert sr.broadcast_arrays((1, 2), 2) == sr.Known((1, 2))
    assert sr.fmt(sr.dims.prod(sr.shape("b", "c", "h", "w"))) == "b*c*h*w"
    assert sr.reshape((np.int64(2), 3), (3, 2)) == sr.Known((3, 2))
    assert sr.reduce_shape("sum", (2, 3), np.int64(0)) == sr.Known((3,))


if __name__ == "__main__":
    main()

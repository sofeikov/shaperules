"""Client snippet checked by `mypy --strict` in CI (issue #362)."""
from __future__ import annotations

import numpy as np

import shaperules as sr
from shaperules import cases, dims, layout
from shaperules.adapters import AdapterOp
from shaperules.chains import Chain, Ref, Step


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
    n = sr.dim("n")
    assert sr.reshape((n,), n) == sr.broadcast_to((1,), n) == sr.like((3,), n) == sr.Known((n,))
    assert sr.broadcast_to((1,), np.int64(3)) == sr.like((2,), np.int64(3)) == sr.Known((3,))
    assert sr.broadcast_to((1,), "n") == sr.like((3,), "n") == sr.Known((n,))
    assert sr.reduce_shape("sum", (2, 3), np.int64(0)) == sr.Known((3,))

    # 3. Control-integer parameters accept signed/small NumPy integer scalars.
    i0, i1, i2 = np.int64(0), np.int64(1), np.int64(2)
    lay = layout.c_order((2, 3))
    assert sr.concatenate([(2, 3), (4, 3)], i0) == sr.Known((6, 3))
    assert sr.stack([(2, 3), (2, 3)], i0) == sr.Known((2, 2, 3))
    assert sr.vecdot((2, 3), (2, 3), i1) == sr.Known((2,))
    assert sr.diff((2, 5), n=i1, axis=i1) == sr.Known((2, 4))
    assert sr.repeat((2, 3), 2, axis=i0) == sr.Known((4, 3))
    assert sr.partition((5,), i2, axis=i0) == sr.Known((5,))
    assert sr.argpartition((5,), i2, axis=i0) == sr.Known((5,))
    assert sr.normalize_axis(i1, np.int64(3)) == 1
    assert sr.normalize_axes((i0, i2), np.int64(3)) == (0, 2)
    assert sr.transpose((2, 3), (i1, i0)) == sr.Known((3, 2))
    assert sr.transpose((3,), i0) == sr.Known((3,))
    assert sr.tensordot((2, 3), (3, 4), i1) == sr.Known((2, 4))
    assert sr.tensordot((2, 3), (3, 4), ([i1], [i0])) == sr.Known((2, 4))
    assert sr.repairs(sr.concatenate, [(2, 3), (4, 3)], axis=i0)[0].result == (6, 3)
    assert layout.transpose(lay, (i1, i0)).unwrap().shape == (3, 2)
    assert layout.swapaxes(lay, i0, i1).unwrap().shape == (3, 2)
    assert layout.moveaxis(lay, i0, i1).unwrap().shape == (3, 2)
    assert layout.expand_dims(lay, i0).unwrap().shape == (1, 2, 3)
    assert layout.squeeze(layout.c_order((1, 3)), i0).unwrap().shape == (3,)
    assert dims.at_least(5, i2) is True
    assert dims.at_most(i2, 5) is True
    assert dims.can_be("n", i2) is True
    assert dims.fmt(dims.floordiv("n", i2)) == "n//2"
    assert str(cases.divides("n", i2)) == "n % 2 == 0"
    assert str(sr.Facts().at_least("n", i1)) == "Facts(n >= 1)"
    assert str(sr.Facts().multiple_of("n", i2)) == "Facts(n % 2 == 0)"
    assert str(sr.Facts().rank_at_least("B", i1)) == "Facts(len(*B) >= 1)"

    # 4. Enum vocabularies work wherever rule and operation names are accepted.
    assert sr.Rule.MATMUL.value == "matmul"
    assert AdapterOp.RESHAPE.value == sr.Rule.RESHAPE.value
    assert sr.AdapterOp.RESHAPE.value == sr.Rule.RESHAPE.value
    assert sr.Product.MATMUL.value == sr.Rule.MATMUL.value
    assert sr.reduce_shape(sr.Reduction.SUM, (2, 3), i0) == sr.Known((3,))
    assert sr.reduce_dtype(sr.Reduction.SUM, "int8") == sr.Known("int64")
    assert sr.product_dtype(sr.Product.MATMUL, "int8", "uint8") == sr.Known("int16")
    assert sr.product_dtype(sr.Rule.MATMUL, "int8", "uint8") == sr.Known("int16")
    assert sr.fmt_shape(sr.repairs(sr.Rule.MATMUL, [("n", "k"), ("n", "k")], expect=("n", "n"))[0].result) == "(n, n)"
    chain = Chain({"x": (2, 3)}, [Step(sr.Rule.TRANSPOSE, Ref("x"))])
    assert sr.requires(chain).guard == cases.TRUE

    # 5. Cross-library divergence analysis.
    report = sr.diverge("numpy", "jax", sr.Rule.INDEX, ("n", 4), 5)
    assert isinstance(report, sr.DivergenceReport)
    assert not report.agrees
    assert report.agree_guard == cases.compare("n", ">=", 6)
    first_div: sr.Regime = report.divergences[0]
    assert isinstance(first_div.kind, sr.DivergenceKind)
    assert first_div.witness == {"n": 1}
    assert first_div.step is None
    chain_report = sr.diverge_chain("numpy", "torch", chain)
    assert chain_report.agrees
    assert chain_report.complete

    # 6. Issue #469 typing regressions.
    rows_dim = sr.matmul(("n", 4), (4, "m")).unwrap()[0]
    assert sr.fmt(sr.dims.sub(rows_dim, 1)) == "n-1"
    assert sr.index((3, 4), np.int64(0)) == sr.Known((4,))
    assert sr.index((3, 4), (np.int64(0), slice(None))) == sr.Known((4,))

    def bug(d: sr.Dialect, name: str) -> bool:
        return d.bugs.get(name) is not None

    assert bug(sr.library("torch"), "ufunc_dtype")


if __name__ == "__main__":
    main()

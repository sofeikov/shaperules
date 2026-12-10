"""The three answers, and the examples the documentation makes."""
from __future__ import annotations

import pytest

import shaperules as sr
from shaperules import Known, Refused, Unknown


def test_unwrap() -> None:
    assert sr.broadcast((3, 1), (4,)).unwrap() == (3, 4)
    with pytest.raises(sr.ShapeRefused) as refused:
        sr.broadcast((3,), (4,)).unwrap()
    assert refused.value.refusal.kind == "broadcast"
    assert refused.value.refusal.raises == "ValueError"
    assert str(refused.value.refusal) == refused.value.refusal.message
    with pytest.raises(sr.ShapeUnknown) as unknown:
        sr.broadcast(("n",), ("m",)).unwrap()
    assert "n and m" in unknown.value.reason
    assert issubclass(sr.ShapeRefused, sr.RuleError) and issubclass(sr.ShapeUnknown, sr.RuleError)


def test_best() -> None:
    assert sr.broadcast((3, 1), (4,)).best() == (3, 4)
    assert sr.broadcast((3,), (4,)).best() is None
    assert sr.broadcast(("n",), (3,)).best() == (3,)
    assert sr.broadcast(("n",), ("m",)).best() is None
    assert sr.broadcast(("n",), ("n-1",)).best() is None


def test_matching() -> None:
    def describe(answer: sr.Outcome[sr.Shape]) -> str:
        match answer:
            case Known(value):
                return f"known {sr.fmt_shape(value)}"
            case Refused(refusal):
                return f"refused {refusal.kind}"
            case Unknown(likely=likely):
                return f"unknown, likely {likely}"
        raise AssertionError

    assert describe(sr.matmul((2, "n"), ("n", 5))) == "known (2, 5)"
    assert describe(sr.matmul((2, 3), (4, 5))) == "refused matmul-core"
    assert describe(sr.matmul((2, "n"), ("m", 5))) == "unknown, likely None"


def test_pair_rules() -> None:
    assert sr.broadcast_pair("n", 1) == Known(sr.sym("n"))
    assert sr.broadcast_pair("n", "n") == Known(sr.sym("n"))
    assert isinstance(sr.broadcast_pair(3, 4), Refused)
    assert isinstance(sr.broadcast_pair("n+2", "n+3"), Refused)
    doubt = sr.broadcast_pair("n", "n-1")
    assert isinstance(doubt, Unknown) and isinstance(doubt.likely, Refused)
    assert sr.broadcast_pair("?", "n").best() == sr.sym("n")
    assert sr.match_pair(3, "n").best() == 3
    # 1 and `n` are equal only where `n` is 1: the likely reading is the refusal.
    assert isinstance(sr.match_pair(1, "n").likely, Refused)
    assert isinstance(sr.match_pair("n", "n+1"), Refused)
    assert sr.match_pair("n", "n") == Known(sr.sym("n"))


def test_shapes_as_text() -> None:
    assert sr.matmul("batch, n, 64", "64, 10").unwrap() == sr.as_shape("batch, n, 10")
    assert sr.reshape("2, n", "-1, 2").unwrap() == sr.shape("n", 2)
    assert sr.reshape((2, 3), 6).unwrap() == (6,)


def test_bad_arguments_raise() -> None:
    with pytest.raises(TypeError):
        sr.index((3,), "x")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.index((3,), slice(1.5, None))
    with pytest.raises(TypeError):
        sr.reduce((3,), axis=True)


def test_an_axis_is_an_integer_and_a_bool_is_not() -> None:
    calls = [
        lambda: sr.reduce((3,), axis=True),
        lambda: sr.reduce((), axis=False),
        lambda: sr.reduce((3, 4), axis=(0, True)),
        lambda: sr.arg_reduce((3,), axis=True),
        lambda: sr.cumulative((), axis=False),
        lambda: sr.cumulative((3,), axis=True),
        lambda: sr.concatenate([(3,), (3,)], axis=True),
        lambda: sr.stack([(3,), (3,)], axis=True),
        lambda: sr.squeeze((1, 3), axis=False),
        lambda: sr.swapaxes((2, 3), True, False),
        lambda: sr.transpose((2, 3), (True, False)),
        lambda: sr.expand_dims((2, 3), True),
        lambda: sr.moveaxis((2, 3), True, False),
    ]
    for call in calls:
        with pytest.raises(TypeError):
            call()


def test_an_index_of_another_integer_type_is_an_integer() -> None:
    import numpy as np

    assert sr.index((3, 4), np.int64(1)).unwrap() == (4,)
    assert sr.index((3, 4), (np.array(1), slice(None))).unwrap() == (4,)
    # An array with axes and a float are no index items the rules support (#186); a ragged list is not an index.
    for key in (np.array([0, 1]), 1.5):
        with pytest.raises(sr.UnsupportedArgument, match="index: key must be"):
            sr.index((3, 4), key)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not an index"):
        sr.index((3, 4), [[0], [1, 2]])
    # Bools beside integers are integers, as in the array NumPy makes of them (#146).
    assert sr.index((3, 4), [0, True]) == sr.index((3, 4), [0, 1]) == sr.Known((2, 4))


def test_slice_length_reads_a_size_like_every_rule() -> None:
    assert sr.slice_length("n", slice(None, None, 2)) == Known(sr.parse("(n+1)//2"))
    assert sr.slice_length(10, slice(2, 8, 2)) == Known(3)
    assert sr.slice_length("n", slice(1, None)).best() == sr.parse("n-1")
    with pytest.raises(TypeError):
        sr.slice_length(True, slice(None))


def test_slice_length_answers_past_the_platform_size() -> None:
    # Issue #126: len() of a range raises OverflowError past sys.maxsize, and index answered there.
    assert sr.slice_length(2**63, slice(None)) == Known(2**63)
    assert sr.slice_length(2**64 + 1, slice(1, None, 2)) == Known(2**63)
    assert sr.slice_length(2**64, slice(None, None, -1)) == Known(2**64)
    assert sr.slice_length(2**65, slice(-3, None)) == Known(3)
    assert sr.index((2**64, 3), (slice(None, None, 2), slice(None))) == Known((2**63, 3))
    assert sr.index((2**64,), slice(1, None, -3)) == Known((1,))
    for size in range(9):
        for start in (None, -10, -3, 0, 2, 10):
            for stop in (None, -10, -2, 0, 3, 10):
                for step in (None, 1, 2, -1, -3):
                    item = slice(start, stop, step)
                    assert sr.slice_length(size, item) == Known(len(range(*item.indices(size)))), (size, item)


def test_a_scalar_takes_axis_zero_only_for_some_reductions() -> None:
    assert sr.reduce((), axis=0) == Known(())
    assert sr.reduce((), axis=-1, needs_elements=True) == Known(())
    refused = sr.reduce((), axis=0, scalar_axis=False)
    assert isinstance(refused, Refused) and refused.refusal.raises == "AxisError"
    assert isinstance(sr.reduce((), axis=(0,)), Refused)

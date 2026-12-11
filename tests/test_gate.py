"""The gate in front of every public rule: the forms of argument the rules support, and `UnsupportedArgument` (#186).

docs/reference/arguments.md lists the forms. Every rule's parameters have a kind in `_gate.TABLE`; a value of
another form is refused before the rule reads it, whatever NumPy, torch or JAX would do with it.
"""
from __future__ import annotations

import collections
import enum
import inspect
from collections.abc import Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _dialect, _gate
from shaperules.chains import Chain, Ref, Step
from shaperules.indexing import IntArray, Mask

# --- every rule and parameter has a kind --------------------------------------------------------------------


PASS_THROUGH = {
    _gate.FACTS: "facts",
    _gate.DTYPE: "an element type",
    _gate.DTYPE_NAME: "the name of a function of the element-type tables",
    _gate.CASTING: "a casting rule",
    _gate.SETTINGS: "the settings of `function_shape`",
}
"""The kinds the gate passes through unchecked: none integer-like or sequence-like."""


def test_every_rule_and_parameter_has_a_kind() -> None:
    assert set(_gate.TABLE) == _dialect.RULES
    for rule, function in _dialect._RULE_FUNCTIONS.items():
        assert set(_gate.TABLE[rule]) == set(inspect.signature(function).parameters), rule


def test_every_public_rule_with_a_parameter_is_gated() -> None:
    for rule, function in _dialect._RULE_FUNCTIONS.items():
        assert (_gate.gate_of(function) is not None) == bool(_gate.TABLE[rule]), rule
        if hasattr(sr, rule):
            assert getattr(sr, rule) is function, rule


def test_only_the_listed_kinds_pass_through_and_each_says_why() -> None:
    for rule, kinds in _gate.TABLE.items():
        for parameter, kind in kinds.items():
            if kind.check is None:
                assert kind in PASS_THROUGH and kind.reason, (rule, parameter)


def test_the_exception_is_a_type_error_and_names_the_rule_and_argument() -> None:
    with pytest.raises(sr.UnsupportedArgument) as caught:
        sr.reduce((2, 3), 1.5)
    assert isinstance(caught.value, TypeError) and not isinstance(caught.value, sr.Refused.__class__)
    assert (caught.value.rule, caught.value.argument) == ("reduce", "axis")
    assert str(caught.value).startswith("reduce: axis must be ") and str(caught.value).endswith("not float 1.5")
    assert "UnsupportedArgument" in sr.__all__


# --- every gated parameter refuses every form outside the list -----------------------------------------------


BASE: dict[str, dict[str, Any]] = {
    "arg_reduce": {"shape": (2, 3), "axis": 0, "keepdims": False},
    "argpartition": {"shape": (3,), "kth": 0, "axis": -1},
    "argwhere": {"mask": Mask((2, 3))},
    "broadcast": {"shapes": ((2, 3), (3,))},
    "broadcast_arrays": {"shapes": ((2, 3), (3,))},
    "broadcast_pair": {"a": 2, "b": 1},
    "broadcast_to": {"shape": (1,), "target": (2,)},
    "clip": {"a": (2, 3), "a_min": None, "a_max": None},
    "column_stack": {"shapes": [(2,), (2,)]},
    "concatenate": {"shapes": [(2,), (2,)], "axis": 0},
    "cumulative": {"shape": (2, 3), "axis": 0},
    "diff": {"shape": (3,), "n": 1, "axis": -1, "prepend": None, "append": None},
    "dot": {"a": (2, 3), "b": (3, 4)},
    "dstack": {"shapes": [(2,), (2,)]},
    "expand_dims": {"shape": (2,), "axis": 0},
    "flatnonzero": {"mask": Mask((2, 3))},
    "function_shape": {"name": "zeros_like", "operands": ((2, 3),)},
    "hstack": {"shapes": [(2,), (2,)]},
    "index": {"shape": (3,), "key": 0},
    "inner": {"a": (3,), "b": (3,)},
    "like": {"shape": (3,), "new_shape": None},
    "match_pair": {"a": 2, "b": 2},
    "matmul": {"a": (2, 3), "b": (3, 4)},
    "moveaxis": {"shape": (2, 3), "source": 0, "destination": 1},
    "nonzero": {"mask": Mask((2, 3))},
    "normalize_axes": {"axis": 0, "rank": 2},
    "normalize_axis": {"axis": 0, "rank": 2},
    "outer": {"a": (2,), "b": (3,)},
    "pad": {"shape": (3,), "pad_width": 1, "mode": "constant"},
    "partition": {"shape": (3,), "kth": 0, "axis": -1},
    "reduce": {"shape": (2, 3), "axis": 0, "keepdims": False, "needs_elements": False, "scalar_axis": False},
    "reduce_shape": {"name": "sum", "shape": (2, 3), "axis": 0, "keepdims": False},
    "repairs": {"rule": "concatenate", "operands": [(2, 3), (3, 3)], "expect": None, "axis": 1},
    "repeat": {"shape": (3,), "repeats": 2, "axis": None},
    "requires": {
        "chain": Chain({"x": (2, 3)}, [Step("transpose", Ref("x"))]),
        "facts": None,
        "expect": None,
        "max_paths": 256,
    },
    "reshape": {"shape": (6,), "newshape": (2, 3)},
    "searchsorted": {"a": (3,), "v": (2,)},
    "slice_length": {"size": 5, "item": slice(1, 3)},
    "squeeze": {"shape": (1, 3), "axis": 0},
    "stack": {"shapes": [(2,), (2,)], "axis": 0},
    "swapaxes": {"shape": (2, 3), "axis1": 0, "axis2": 1},
    "tensordot": {"a": (2, 3), "b": (3, 4), "axes": 1},
    "tile": {"shape": (3,), "reps": 2},
    "transpose": {"shape": (2, 3), "axes": None},
    "ufunc_dtype": {"name": "add", "operands": (np.dtype("int8"), np.dtype("int8")), "operator": False},
    "ufunc_dtypes": {"name": "add", "operands": (np.dtype("int8"), np.dtype("int8")), "operator": False},
    "vecdot": {"a": (2, 3), "b": (2, 3), "axis": -1},
    "vstack": {"shapes": [(2,), (2,)]},
    "where": {"condition": (2, 3), "x": (2, 3), "y": (2, 3)},
}
"""A call each rule supports, by parameter; a tuple for the parameter that takes the rest of the positions."""


def call(rule: str, values: dict[str, Any]) -> object:
    """Call the rule with `values`: positions in the signature's order, the rest by keyword."""
    function = _dialect._RULE_FUNCTIONS[rule]
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if name not in values:
            continue
        if parameter.kind is parameter.VAR_POSITIONAL:
            args.extend(values[name])
        elif parameter.kind is parameter.KEYWORD_ONLY:
            kwargs[name] = values[name]
        else:
            args.append(values[name])
    return function(*args, **kwargs)


def gated() -> list[tuple[str, str]]:
    """Every rule and parameter the gate checks."""
    return [
        (rule, parameter) for rule, kinds in sorted(_gate.TABLE.items())
        for parameter, kind in kinds.items() if kind.check is not None
    ]


class Point(collections.namedtuple("Point", "x y")):
    """A namedtuple: a subclass of `tuple`, which no shape or sequence of the rules is."""


class Colour(enum.IntEnum):
    ONE = 1


class Equal(int):
    """An `int` subclass that overrides `__eq__`."""

    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = int.__hash__


class OnlyIndex:
    def __index__(self) -> int:
        return 1


class FloatIndex:
    def __index__(self) -> float:
        return 1.5


class RaisingIndex:
    def __index__(self) -> int:
        raise RuntimeError("no index")


def generator() -> Iterator[int]:
    yield 0


CATALOGUE: dict[str, Callable[[], object]] = {
    "a generator": generator,
    "an iterator": lambda: iter([0]),
    "a set": lambda: {0},
    "a frozenset": lambda: frozenset({0}),
    "a dict": lambda: {0: 1},
    "a dict view": lambda: {0: 1}.keys(),
    "a memoryview": lambda: memoryview(bytes([1])),
    "bytes": lambda: b"1",
    "a bytearray": lambda: bytearray(b"1"),
    "a namedtuple": lambda: Point(1, 2),
    "an IntEnum member": lambda: Colour.ONE,
    "an int subclass overriding __eq__": lambda: Equal(1),
    "an object whose __index__ returns a float": FloatIndex,
    "an object whose __index__ raises": RaisingIndex,
    "an object with only __index__": OnlyIndex,
    "a Fraction": lambda: Fraction(1),
    "a Decimal": lambda: Decimal(1),
    "a float": lambda: 1.0,
    "a complex": lambda: 1j,
    "an np.matrix": lambda: np.matrix([[1]]),
    "a masked array": lambda: np.ma.masked_array([1]),
    "a string array": lambda: np.array(["1"]),
    "a structured array": lambda: np.zeros(1, dtype=[("x", np.int64)]),
    "an np.str_": lambda: np.str_("n"),
    "an np.bytes_": lambda: np.bytes_(b"1"),
    "a bool": lambda: True,
}
"""Forms no rule supports for any argument but those named in `TAKES`."""

TAKES = {
    "a bool": {_gate.BOOL, _gate.KEEPDIMS, _gate.INDEX_KEY},
}
"""The kinds that take a form of the catalogue: a bool where the argument is one, and in an index key."""


@pytest.mark.parametrize("rule", sorted(BASE))
def test_the_calls_the_cases_start_from_are_supported(rule: str) -> None:
    call(rule, BASE[rule])


def test_every_gated_rule_has_a_call() -> None:
    assert {rule for rule, _ in gated()} == set(BASE)


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")  # np.matrix
@pytest.mark.parametrize("rule, parameter", gated())
@pytest.mark.parametrize("form", list(CATALOGUE))
def test_a_form_outside_the_list_is_unsupported(rule: str, parameter: str, form: str) -> None:
    kind = _gate.TABLE[rule][parameter]
    if kind in TAKES.get(form, ()):
        return
    values = dict(BASE[rule])
    function = _dialect._RULE_FUNCTIONS[rule]
    rest = inspect.signature(function).parameters[parameter].kind is inspect.Parameter.VAR_POSITIONAL
    values[parameter] = (CATALOGUE[form](),) if rest else CATALOGUE[form]()
    with pytest.raises(sr.UnsupportedArgument) as caught:
        call(rule, values)
    assert (caught.value.rule, caught.value.argument) == (rule, parameter)


# --- the forms each kind takes ------------------------------------------------------------------------------


ACCEPTED: dict[_gate.Kind, list[object]] = {
    _gate.INTEGER: [1, -1, 2**70, np.int8(1), np.uint64(2**63), np.array(1), np.array(1, np.uint8)],
    _gate.AXES: [None, 0, np.int64(0), np.array(0), (0, 1), [0, 1], (np.int32(0),), np.array([0, 1]), ()],
    _gate.REDUCED_AXES: [None, 0, np.int64(0), np.array(0), (0, 1), [0, 1], (np.array(0),), np.array([0, 1]), ()],
    _gate.TRANSPOSE_AXES: [None, 0, np.int64(0), np.array(0), (1, 0), [1, 0], (np.array(1), 0), np.array([1, 0])],
    _gate.BOOL: [True, False, np.True_, np.False_],
    _gate.KEEPDIMS: [True, False, np.True_, np.False_],
    _gate.SIZE: [3, np.int64(3), "n", "n + 1", sr.sym("k"), sr.ANY],
    _gate.SHAPE: [(), (2, 3), [2, 3], ("n", 3), (sr.ANY, "*B"), "n, 3", (np.int64(2),), (sr.dim("m + 1"),)],
    _gate.NEW_SHAPE: [6, -1, (2, 3), [2, -1], np.array([2, 3]), np.int64(6), ("n", 2)],
    _gate.NEW_SHAPE_OR_NONE: [None, 6, (2, 3), np.array([2, 3]), np.int64(6)],
    _gate.OPERAND: [(2, 3), [2, 3], 3, np.array([2, 3]), "n, 3"],
    _gate.SHAPES: [[(2,), (3,)], ((2,), "n"), []],
    _gate.COUNTS: [2, np.int64(2), [1, 2], (1, 2), np.array([1, 2]), "k", ["k", 1]],
    _gate.KTH: [0, -1, [0, 1], (0,), np.array([0, 1]), np.int64(1)],
    _gate.PAD_WIDTH: [1, "k", (1, 2), [[1, 2], [3, 4]], ((1,),), np.array([[1, 2]]), np.int64(1)],
    _gate.TENSORDOT_AXES: [
        1, np.int64(1), (1, 0), ([1], [0]), [[1, 2], [0, 1]], np.array([1, 0]), np.array([[1], [0]]), ([], []),
    ],
    _gate.INDEX_KEY: [
        0, -1, np.int64(0), True, np.True_, None, Ellipsis, slice(1, None), slice(sr.dim("n"), None, 2), [0, 1],
        [True, False],
        (0, slice(None), None, Ellipsis), IntArray((2,)), Mask((3,)), ([0], [1]), (np.array(0), np.array(True)),
    ],
    _gate.SLICE: [slice(None), slice(1, 3), slice(-1, None, -1), slice(sr.dim("k"), sr.ANY), slice(np.int64(1), None)],
    _gate.NAME: ["sum"],
    _gate.CHAIN: [Chain({"x": (2, 3)}, [Step("transpose", Ref("x"))])],
    _gate.LIMIT: [1, 256],
}
"""Forms each kind takes, as docs/reference/arguments.md gives them."""


@pytest.mark.parametrize("kind", list(ACCEPTED), ids=lambda kind: kind.name)
def test_a_kind_takes_its_forms(kind: _gate.Kind) -> None:
    assert kind.check is not None
    for value in ACCEPTED[kind]:
        assert kind.check(value), value


REFUSED: dict[_gate.Kind, list[object]] = {
    _gate.INTEGER: [True, np.True_, np.array([1]), np.array(1.0), (1,)],
    _gate.AXES: [True, (True,), np.array([[0]]), range(1), (0, (1,)), np.array([0.0]), "0"],
    _gate.BOOL: [1, 0, None, np.array(True), "yes"],
    _gate.SHAPE: [None, 3, np.array([2, 3]), ((2,),), (2.0,), (True,), (np.str_("n"),)],
    _gate.NEW_SHAPE: [None, np.array([[2, 3]]), np.array(["2", "3"]), (True,)],
    _gate.COUNTS: [True, [[2]], np.array([[2]]), [True, 1], np.array([1.0])],
    _gate.KTH: [True, [[0]], np.array([[0]]), np.array(True), [True]],
    _gate.PAD_WIDTH: [True, [[[1, 2]]], np.array([[[1]]]), (True, 1), {0: 1}],
    _gate.TENSORDOT_AXES: [
        True, (True, False), np.array([[[1]]]), ((1,), ((0,),)), (), ([1],), ([1], [0], []), np.array([1]),
        np.array([[1, 0]]),
    ],
    _gate.INDEX_KEY: [
        1.5, "x", np.array([0, 1]), range(2), [0, slice(None)], [0, None], (range(1),), slice(True, None),
    ],
    _gate.SLICE: [0, slice(1.5, None), slice(True, None), slice("k", None)],
    _gate.NAME: [np.str_("sum"), b"sum", None],
    _gate.CHAIN: [None, {}, [], "x"],
    _gate.LIMIT: [True, False, np.int64(1), 1.0, "256"],
}
"""Forms near those a kind takes that it does not."""


@pytest.mark.parametrize("kind", list(REFUSED), ids=lambda kind: kind.name)
def test_a_kind_refuses_the_forms_near_its_own(kind: _gate.Kind) -> None:
    assert kind.check is not None
    for value in REFUSED[kind]:
        assert not kind.check(value), value


def test_a_supported_value_the_library_refuses_is_still_refused() -> None:
    # The gate checks the form, not the value: an axis out of range is NumPy's refusal, not an unsupported form.
    assert isinstance(sr.reduce((2, 3), 5), sr.Refused)
    assert isinstance(sr.repeat((3,), -1), sr.Refused)
    assert isinstance(sr.reduce_shape("argmax", (2, 3), (0,)), sr.Refused)


# --- the forms a library narrows ------------------------------------------------------------------------------


LIBRARIES = {"torch": _dialect.TORCH, "jax32": _dialect.JAX32, "jax64": _dialect.JAX64}
"""The libraries the rules answer for besides NumPy, by the name of their measurement."""

NOT_ARGUMENTS = {
    _gate.SHAPE: "an operand's shape, which the rules read, not the library",
    _gate.SHAPE_OR_NONE: "an operand's shape",
    _gate.SHAPES: "the operands' shapes",
    _gate.SIZE: "a size of the rules' own: broadcast_pair, match_pair and slice_length are held by no other library",
    _gate.INDEX_KEY: "a key, whose integer arrays are written IntArray(shape); a 0-d array is a key in all three",
    _gate.SLICE: "a slice, whose bounds no NumPy array is",
    _gate.OPERAND: "an operand of broadcast, narrowed by `Functions.int_as_shape`",
    _gate.TABLE["function_shape"]["operands"]: "an operand's shape or size, held by no other library",
}
"""The kinds that take a NumPy array but no library narrows for it: none is an argument of the library's function."""


def test_numpy_narrows_nothing() -> None:
    assert _gate.narrowing(_dialect.NUMPY) == {}


@pytest.mark.parametrize("name", list(LIBRARIES))
def test_a_narrowed_kind_takes_fewer_of_the_same_forms(name: str) -> None:
    narrower = _gate.narrowing(LIBRARIES[name])
    assert narrower, name
    kinds = {kind for kinds in _gate.TABLE.values() for kind in kinds.values()}
    for kind, narrowed in narrower.items():
        assert kind in kinds and narrowed.check is not None and narrowed.name == kind.name, kind
        taken = [value for value in ACCEPTED[kind] if narrowed.check(value)]
        # Each takes a form, and fewer than the kind it narrows: never one the kind refuses.
        assert taken and len(taken) < len(ACCEPTED[kind]), (name, kind.name)
        assert all(kind.check(value) for value in [*taken, *REFUSED.get(kind, [])] if narrowed.check(value))  # type: ignore[misc]


def test_every_kind_that_takes_an_array_is_narrowed_where_arrays_are_not_arguments() -> None:
    """A library that reads its arguments by their declared type takes no NumPy array: each kind decides (#186)."""
    narrower = _gate.narrowing(_dialect.TORCH)
    arrays = (np.array(0), np.array([0, 1]), np.array([[0, 1], [1, 0]]), (np.array(0),), ((np.array(0), 1),))
    for rule, kinds in _gate.TABLE.items():
        for parameter, kind in kinds.items():
            if kind.check is None or not any(kind.check(value) for value in arrays):
                continue
            if kind in NOT_ARGUMENTS:
                continue
            assert kind in narrower and kind.plain, (rule, parameter)
            assert not any(narrower[kind].check(value) for value in arrays), (rule, parameter)  # type: ignore[misc]


NARROWED: dict[str, list[tuple[str, Callable[[Any], object]]]] = {
    "torch": [
        ("an array axis", lambda rules: rules.cumulative((2, 3), np.array(0))),
        ("an array axis in a tuple", lambda rules: rules.reduce((2, 3), (np.array(0), 1))),
        ("an array of axes", lambda rules: rules.expand_dims((2,), np.array([0]))),
        ("an array of axes to reduce", lambda rules: rules.reduce_shape("sum", (2, 3), np.array([0]))),
        ("an array of axes to transpose", lambda rules: rules.transpose((2, 3), np.array([1, 0]))),
        ("an array n", lambda rules: rules.diff((3,), np.array(1))),
        ("an array of counts", lambda rules: rules.repeat((3,), np.array([1, 2, 0]))),
        ("an array of repetitions", lambda rules: rules.tile((3,), np.array([2]))),
        ("an array shape", lambda rules: rules.reshape((6,), np.array([2, 3]))),
        ("an array target", lambda rules: rules.broadcast_to((3,), np.array([2, 3]))),
        ("an array new shape", lambda rules: rules.like((3,), np.array([2]))),
        ("an array of widths", lambda rules: rules.pad((3,), np.array([1, 1]))),
        ("an array of tensordot axes", lambda rules: rules.tensordot((2, 3), (3, 4), np.array([1, 0]))),
        ("an array of positions", lambda rules: rules.partition((3,), np.array([0, 1]))),
        ("a NumPy bool keepdims", lambda rules: rules.reduce((2, 3), 0, np.True_)),
        ("a NumPy bool keepdims of argmax", lambda rules: rules.arg_reduce((2, 3), 0, np.True_)),
        ("one integer as the axes of transpose", lambda rules: rules.transpose((3,), 0)),
        ("a NumPy integer as an operand", lambda rules: rules.broadcast((2,), np.int64(2))),
        ("an array as an operand", lambda rules: rules.broadcast((2,), np.array([2]))),
        ("a NumPy bool in a key", lambda rules: rules.index((3,), np.True_)),
    ],
    "jax32": [
        ("a list of axes to reduce", lambda rules: rules.reduce_shape("sum", (2, 3), [0, 1])),
        ("a list of axes", lambda rules: rules.reduce((2, 3), [0])),
        ("an array of axes to reduce", lambda rules: rules.reduce_shape("nansum", (2, 3), np.array([0]))),
        ("an array axis to reduce", lambda rules: rules.reduce_shape("median", (2, 3), np.array(0))),
        ("an array axis in a tuple to reduce", lambda rules: rules.reduce_shape("mean", (2, 3), (np.array(0),))),
        ("one integer as the axes of transpose", lambda rules: rules.transpose((3,), np.int64(0))),
        ("a NumPy bool in a key", lambda rules: rules.index((3, 4), (0, np.False_))),
    ],
}
NARROWED["jax64"] = NARROWED["jax32"]


@pytest.mark.parametrize(("name", "call"), [(name, call) for name, calls in NARROWED.items() for _, call in calls],
                         ids=[f"{name}: {what}" for name, calls in NARROWED.items() for what, _ in calls])
def test_a_form_the_library_does_not_take_is_unsupported_under_it(name: str, call: Callable[[Any], object]) -> None:
    profile = LIBRARIES[name]
    rules = _dialect.Dialect(profile, _dialect.RULES)
    with pytest.raises(sr.UnsupportedArgument, match=f"under {profile.name}, not "):
        call(rules)
    # A form the rules support under NumPy, answered there.
    call(sr)
    # The gate under the library set is the same, whoever asks: the module's rules under `_context.LIBRARY`.
    token = sr._context.LIBRARY.set(profile)
    try:
        with pytest.raises(sr.UnsupportedArgument):
            call(sr)
    finally:
        sr._context.LIBRARY.reset(token)


@pytest.mark.parametrize("name", list(NARROWED))
def test_every_narrowed_kind_has_an_example(name: str) -> None:
    profile = LIBRARIES[name]
    found = set()
    for _, call in NARROWED[name]:
        try:
            call(_dialect.Dialect(profile, _dialect.RULES))
        except sr.UnsupportedArgument as error:
            found.add(_gate.TABLE[error.rule][error.argument])
    assert found == set(_gate.narrowing(profile))


def test_a_rule_not_held_checks_the_library_s_forms_too() -> None:
    torch = sr.library("torch")
    with pytest.raises(sr.UnsupportedArgument, match="under torch"):
        torch.partition((3,), np.array([0, 1]))
    assert isinstance(torch.partition((3,), [0, 1]), sr.Unknown)


def test_a_bug_guard_checks_the_library_s_forms_first() -> None:
    jax = sr.library("jax")
    with pytest.raises(sr.UnsupportedArgument, match="under jax"):
        jax.index((3,), (None, np.True_))
    assert isinstance(jax.index((3,), (None, True)), sr.Unknown)


# --- round 4 of the differential testing, as the issue gives it ---------------------------------------------


P = collections.namedtuple("P", "x y")


class OverridesInt(int):
    def __int__(self) -> int:
        return 5


ROUND_4: dict[str, Callable[[], object]] = {
    "a generator as an axis of median": lambda: sr.reduce_shape("median", (2, 3), (x for x in [0])),
    "a string array as a shape": lambda: sr.reshape((6,), np.array(["2", "3"])),
    "a dict as pad widths": lambda: sr.pad((2, 3), {0: 1}),
    "a memoryview of bytes as pad widths": lambda: sr.pad((3,), memoryview(bytes([1]))),
    "a 0-d memoryview as a count": lambda: sr.repeat((3,), memoryview(np.array(2))),
    "an np.matrix as counts": lambda: sr.repeat((3,), np.matrix([[1]])),
    "a namedtuple as a shape": lambda: sr.reshape((6,), P(2, 3)),
    "a namedtuple as counts": lambda: sr.tile((3,), P(1, 2)),
    "a generator of operands": lambda: sr.broadcast(x for x in [(2, 3)]),
    "an iterator as an axis": lambda: sr.reduce((2, 3), iter([0])),
    "a set of operands to concatenate": lambda: sr.concatenate({(2, 3), (2, 4)}, 1),
    "a set of operands to stack": lambda: sr.stack({(2, 3)}),
    "an int subclass overriding __int__": lambda: sr.repeat((3,), OverridesInt(2)),
    "an int subclass overriding __eq__": lambda: sr.tile((3,), Equal(2)),
    "__index__ returning a float in a key": lambda: sr.index((3,), FloatIndex()),
    "__index__ raising in a key": lambda: sr.index((3,), RaisingIndex()),
    "a masked array as counts": lambda: sr.repeat((3,), np.ma.masked_array([2])),
    "a masked array as widths": lambda: sr.pad((3,), np.ma.masked_array([1, 1])),
    "an np.bytes_ as a count": lambda: sr.repeat((3,), np.bytes_(b"2")),
    "a structured scalar as a count": lambda: sr.repeat((3,), np.zeros((), dtype=[("x", np.int64)])[()]),
    "keepdims an array of two": lambda: sr.reduce((2, 3), 0, np.array([0, 1])),
    "keepdims an empty array": lambda: sr.reduce((2, 3), 0, np.array([])),
    "a 2-d empty array as a shape": lambda: sr.reshape((0,), np.zeros((0, 0), np.int64)),
}
"""The round-4 items of #186's family that NumPy-only calls reach: each is turned away."""


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")  # np.matrix
@pytest.mark.parametrize("name", list(ROUND_4))
def test_round_4_is_unsupported(name: str) -> None:
    with pytest.raises(sr.UnsupportedArgument):
        ROUND_4[name]()


def test_round_4_in_the_forms_the_rules_support_answers_as_numpy() -> None:
    z = np.zeros
    assert sr.reduce_shape("median", (2, 3), (0,)) == sr.Known(np.median(z((2, 3)), axis=(0,)).shape)
    assert sr.reshape((6,), (2, 3)) == sr.Known(np.reshape(z(6), (2, 3)).shape)
    assert sr.pad((2, 3), ((1, 1), (0, 0))) == sr.Known(np.pad(z((2, 3)), ((1, 1), (0, 0))).shape)
    assert sr.pad((3,), 1) == sr.Known(np.pad(z(3), 1).shape)
    assert sr.repeat((3,), [1]) == sr.Known(np.repeat(z(3), [1]).shape)
    assert sr.reshape((6,), np.array([2, 3])) == sr.Known(np.reshape(z(6), np.array([2, 3])).shape)

"""Check a library's profile against the library itself, on the comparison's grid.

The design's first guarantee (`docs/internals/other-libraries-design.md`,
"The guarantee"): a profile's decision values are written by hand and
checked on the grid of `tools/compare_libraries.py`. This script asks every
call of that grid of the rules, answering for the library, and makes the
same call on the library:

- the rules answer `Known` and the library gives that shape, or the rules
  answer `Refused` and the library raises an instance of the class named:
  they agree;
- the rules answer `Unknown`: nothing is claimed, and the call is counted;
- anything else is wrong: another shape, a refusal where the library
  answers, an answer where it refuses, or another class. Each such kind
  is printed per rule, with its count and its smallest call.

The rules are asked as `shaperules.library` gives them to a client, through
the facade's `Dialect` with every rule held, so a refusal names the class
the library's map gives it, and an input the facade keeps from a rule (a
library's bug) answers `Unknown`. Each bug guard must keep at least one
call of the grid from its rule, so that the grid holds the guard against
the library; the script prints how many each keeps, and fails for a guard
that keeps none.

The grid is of shapes. The two rules of element types a bug guard can keep
calls from, `ufunc_dtype` and `ufunc_dtypes`, are asked a few calls of
their own beside it (`VALUE_CALLS`): a ufunc of one Python int, at values
either side of each default integer's range, and a few operators and
operands with no axes, `power` with a 0-d integer exponent among them, which
JAX's guard keeps. The tables by value are held
whole elsewhere, by `tools/generate_tables.py --check` and
`tests/test_by_value.py`.

Run it where JAX is installed, as `docs/contributing.md`, "Compare with
torch and JAX", says:

    .libraries/bin/python tools/check_profile.py                  every profile measured: JAX in both modes, torch, MLX,
                                                                  array-api-strict
    .libraries/bin/python tools/check_profile.py --library jax32  one of them, or several, each with --library

The profiles are those of `_dialect.MEASURED`. Each library runs in a
process of its own, side by side, since JAX's 64-bit mode is global to a
process. A call whose refusal reads the values of an index array, which
the rules never see, is counted as unseen rather than wrong. The exit
status is 1 when any call is wrong, or any guard keeps no call. The
`JAX (profile)` and `torch (profile)` jobs of CI run it, and for MLX and
array-api-strict a step each of the light job, `MLX and array-api-strict
(profiles, property tests, by-value tests)`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_libraries as compare  # noqa: E402
import libraries  # noqa: E402
import shaperules as sr  # noqa: E402
from shaperules import _dialect  # noqa: E402

PROFILES = {name: measured[0] for name, measured in _dialect.MEASURED.items()}
"""The profiles to check, by the libraries' names in `tools/libraries.py`."""

AGREE, UNKNOWN, NO_COUNTERPART, UNSUPPORTED = "agrees", "Unknown", "no counterpart", "unsupported"
OTHER_SHAPE = "wrong: another shape"
REFUSES = "wrong: the library refuses where the rules answer"
ANSWERS = "wrong: the library answers where the rules refuse"
OTHER_CLASS = "wrong: the library raises another class"
UNSEEN = "an index array's values, unseen by the rules"


# How many calls of the grid each bug guard kept from its rule, in this process.
GUARDED: Counter[str] = Counter()


def _counted(rule: str, bug: Any) -> Any:
    """`bug`, counting in `GUARDED` the calls it keeps from `rule`."""

    def guard(call: Any, answer: Any) -> str | None:
        reason = bug(call, answer)
        if reason is not None:
            GUARDED[rule] += 1
        return reason

    return guard


def dialect(name: str) -> _dialect.Dialect:
    """The rules answering for one library, every rule held, its bug guards counted."""
    bugs = {rule: _counted(rule, bug) for rule, bug in _dialect.MEASURED[name][1].items()}
    return _dialect.Dialect(PROFILES[name], _dialect.RULES, bugs)


def ask(rules: _dialect.Dialect, rule: Any, case: Any) -> Any:
    """`rule.ask(case)`, of the facade's rules rather than the module's."""
    with compare.answering(rules), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return rule.ask(case)
        except sr.UnsupportedArgument:
            return UNSUPPORTED


def verdict(asked: Any, answer: Any) -> str:
    """How the rules' answer and the library's compare."""
    if isinstance(answer, libraries.NoCounterpart):
        return NO_COUNTERPART
    if asked == UNSUPPORTED:
        return UNSUPPORTED
    if isinstance(asked, sr.Unknown):
        return UNKNOWN
    if isinstance(asked, sr.Known):
        if isinstance(answer, BaseException):
            return REFUSES
        return AGREE if tuple(asked.value) == answer else OTHER_SHAPE
    assert isinstance(asked, sr.Refused), asked
    if not isinstance(answer, BaseException):
        return ANSWERS
    named = asked.refusal.raises
    return AGREE if named in {c.__name__ for c in type(answer).__mro__} else OTHER_CLASS


def meant(calls: list[libraries.Call], numpy: str) -> list[libraries.Call]:
    """The library's calls a rule answers for: where several stand for one NumPy name, the one of that name.

    torch's `max` is `torch.max` and `torch.amax`, which take different
    arguments; the rules answer for `torch.max` under `max` and for
    `torch.amax` under `amax`.
    """
    named = [call for call in calls if call.label.rsplit(".", 1)[-1] == numpy]
    return named if len(calls) > 1 and named else calls


def unseen_values(rule: Any, case: Any, reference: Any, numpy_call: Any) -> bool:
    """Whether a call of `index` turns on an index array's values, which the rules do not see.

    The rules take an index array by its shape (`IntArray`), and its
    positions as within the axis. The grid also indexes with arrays of
    positions out of range, `a(1,)[array([3])]`, which NumPy refuses where
    its own rules answer; such a call says nothing of a profile.
    """
    if rule.name != "index":
        return False
    if not isinstance(reference.answer(case.function(numpy_call), case.operands()), BaseException):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return isinstance(rule.ask(case), sr.Known)


ZeroD = sr.dtypes.ZeroD

VALUE_CALLS: tuple[tuple[str, tuple[Any, ...], bool], ...] = (
    *(
        (name, (value,), False)
        for name in ("isfinite", "isinf", "negative")
        for value in (5, -1, 2**31 - 1, 2**31, -(2**31) - 1, 2**63 - 1, 2**63, -(2**63) - 1, 2**70)
    ),
    ("power", ("bool", 2), True),
    ("power", ("bool", 3), True),
    ("power", ("bool", 2), False),
    ("less", (1, "int8"), True),
    ("less", (1, "int8"), False),
    ("add", ("int8", 1000), True),
    ("true_divide", (1j, "float16"), True),
    ("invert", ("float32",), True),
    ("add", ("int8", ZeroD("int64")), False),
    ("add", (ZeroD("int8"), 1000), True),
    ("power", ("uint8", ZeroD("int8")), False),
    ("power", ("uint8", ZeroD("int8")), True),
    ("power", ("uint8", ZeroD("float32")), False),
    ("power", ("bfloat16", 0j), False),
    ("power", ("bfloat16", 1 + 0j), False),
    ("power", (1 + 0j, "bfloat16"), False),
)
"""The calls asked of `ufunc_dtype` and `ufunc_dtypes`: a ufunc, its operands, and whether its operator is asked.

A Python number is given by its value, a type stands for an array of one
element and a `ZeroD` for an array with no axes.
"""


def given(operand: Any, library: Any) -> Any:
    """An operand of `VALUE_CALLS` as the library is given it."""
    if isinstance(operand, ZeroD):
        return library.ones((), operand.dtype)
    return library.ones((1,), operand) if isinstance(operand, str) else operand


def check_values(name: str, library: Any, rules: _dialect.Dialect) -> tuple[dict[str, Counter[str]], dict[str, Any]]:
    """`VALUE_CALLS` asked of the rules and made on the library: the counts per rule, and the wrong calls."""
    counts: dict[str, Counter[str]] = {"ufunc_dtype": Counter(), "ufunc_dtypes": Counter()}
    wrong: dict[str, Any] = {}
    for ufunc, operands, operator in VALUE_CALLS:
        function = compare.generator.operator_of(ufunc) if operator else library.call(ufunc)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                answer: Any = (library.dtype_name(function(*(given(operand, library) for operand in operands))),)
        except libraries.NoCounterpart as error:
            answer = error
        except Exception as error:  # noqa: BLE001 - the exception is the answer
            answer = error
        for rule in counts:
            asked = getattr(rules, rule)(ufunc, *operands, operator=operator)
            if rule == "ufunc_dtype" and isinstance(asked, sr.Known):
                asked = sr.Known((asked.value,))
            got = verdict(asked, answer)
            counts[rule][got] += 1
            if got.startswith("wrong"):
                shown = repr(answer) if isinstance(answer, BaseException) else answer[0]
                form = "the operator of " if operator else ""
                wrong[f"{rule}|{ufunc}|{got}"] = [1, [f"{form}{ufunc}{operands}", str(asked), shown]]
    return counts, wrong


def check_one(name: str, shard: tuple[int, int] | None = None) -> dict[str, Any]:
    """The counts for one library, per rule, and each kind of wrong call with its smallest example."""
    library = libraries.load(name)
    reference = libraries.numpy()
    rules = dialect(name)
    selected = compare.RULES if shard is None else compare.rule_shards(shard[1])[shard[0]]
    counts: dict[str, Counter[str]] = {}
    wrong: dict[str, list[Any]] = {}
    for rule in selected:
        found: Counter[str] = Counter()
        for numpy_name, cases in rule.grids():
            calls = meant(library.calls(numpy_name), numpy_name)
            numpy_call = reference.call(numpy_name)
            for case in cases():
                asked = ask(rules, rule, case)
                for call in calls or [libraries.Call(NO_COUNTERPART, library.call(numpy_name))]:
                    answer = library.answer(case.function(call.function), case.operands())
                    got = verdict(asked, answer)
                    if got.startswith("wrong") and unseen_values(rule, case, reference, numpy_call):
                        got = UNSEEN
                    found[got] += 1
                    if not got.startswith("wrong"):
                        continue
                    key = f"{rule.name}|{call.label}|{got}"
                    example = [case.size(), case.text(numpy_name), str(asked), compare.answer_text(answer, library)]
                    entry = wrong.setdefault(key, [0, example])
                    entry[0] += 1
                    if example[0] < entry[1][0]:
                        entry[1] = example
        counts[rule.name] = found
    wrong_values: dict[str, Any] = {}
    if shard is None or shard[0] == 0:
        by_value, wrong_values = check_values(name, library, rules)
        counts.update(by_value)
        if name in ("jax32", "jax64"):
            import numpy as np

            # `-2**63` triggers an internal AssertionError in JAX's tile instead of MLIRError.
            tile_rep = -(2**63)
            asked_tile = rules.tile((), tile_rep)
            tile_fn = library.call("tile")
            answer_tile = library.answer(lambda a: tile_fn(a, tile_rep), [((), "float32")])
            got_tile = verdict(asked_tile, answer_tile)
            counts.setdefault("tile", Counter())[got_tile] += 1
            if got_tile.startswith("wrong"):
                wrong["tile|tile|" + got_tile] = [
                    1, [0, f"tile((), {tile_rep})", str(asked_tile), compare.answer_text(answer_tile, library)]
                ]
            # Slice step past int32 beside an index array raises OverflowError even in 64-bit mode.
            step_jax = 2**31
            asked_idx = rules.index((3, 4), (sr.IntArray((1,)), slice(None, None, step_jax)))
            answer_idx = library.answer(lambda a, i: a[i, ::step_jax], [((3, 4), "float32"), ((1,), "int32")])
            got_idx = verdict(asked_idx, answer_idx)
            counts.setdefault("index", Counter())[got_idx] += 1
            if got_idx.startswith("wrong"):
                wrong["index|index|" + got_idx] = [
                    1, [0, f"index((3, 4), (IntArray((1,)), slice(None, None, {step_jax})))",
                        str(asked_idx), compare.answer_text(answer_idx, library)]
                ]
            asked_idx_oob = rules.index((3, 4), (9, slice(None, None, step_jax)))
            answer_idx_oob = library.answer(lambda a: a[9, ::step_jax], [((3, 4), "float32")])
            got_idx_oob = verdict(asked_idx_oob, answer_idx_oob)
            counts.setdefault("index", Counter())[got_idx_oob] += 1
            if got_idx_oob.startswith("wrong"):
                wrong["index|index|" + got_idx_oob] = [
                    1, [0, f"index((3, 4), (9, slice(None, None, {step_jax})))",
                        str(asked_idx_oob), compare.answer_text(answer_idx_oob, library)]
                ]
            # Narrow NumPy integer scalars overflow result-size arithmetic in JAX repeat and pad.
            asked_rep = rules.repeat((100,), np.uint8(4), axis=0)
            rep_fn = library.call("repeat")
            answer_rep = library.answer(lambda a: rep_fn(a, np.uint8(4), axis=0), [((100,), "float32")])
            got_rep = verdict(asked_rep, answer_rep)
            counts.setdefault("repeat", Counter())[got_rep] += 1
            if got_rep.startswith("wrong"):
                wrong["repeat|repeat|" + got_rep] = [
                    1, [0, "repeat((100,), np.uint8(4), axis=0)", str(asked_rep),
                        compare.answer_text(answer_rep, library)]
                ]
            # Sequence of repeat counts whose total passes signed 32-bit int.
            # Guarded to jax32 only: in jax64, 3 * 10**9 fits in int64 and jnp.repeat
            # materializes a 3B-element host index array (~24 GB), OOM-killing the runner.
            if name == "jax32":
                asked_rep_total = rules.repeat((3,), [10**9] * 3, axis=0)
                answer_rep_total = library.answer(lambda a: rep_fn(a, [10**9] * 3, axis=0), [((3,), "float32")])
                got_rep_total = verdict(asked_rep_total, answer_rep_total)
                counts.setdefault("repeat", Counter())[got_rep_total] += 1
                if got_rep_total.startswith("wrong"):
                    wrong["repeat|repeat|" + got_rep_total] = [
                        1, [0, "repeat((3,), [10**9] * 3, axis=0)", str(asked_rep_total),
                            compare.answer_text(answer_rep_total, library)]
                    ]
            asked_pad = rules.pad((100,), np.int8(20))
            pad_fn = library.call("pad")
            answer_pad = library.answer(lambda a: pad_fn(a, np.int8(20)), [((100,), "float32")])
            got_pad = verdict(asked_pad, answer_pad)
            counts.setdefault("pad", Counter())[got_pad] += 1
            if got_pad.startswith("wrong"):
                wrong["pad|pad|" + got_pad] = [
                    1, [0, "pad((100,), np.int8(20))", str(asked_pad), compare.answer_text(answer_pad, library)]
                ]
            # Narrow unsigned NumPy integer pad width in mode 'reflect'.
            asked_pad_reflect = rules.pad((224, 224), np.uint8(3), "reflect")
            answer_pad_reflect = library.answer(
                lambda a: pad_fn(a, np.uint8(3), mode="reflect"), [((224, 224), "float32")]
            )
            got_pad_reflect = verdict(asked_pad_reflect, answer_pad_reflect)
            counts.setdefault("pad", Counter())[got_pad_reflect] += 1
            if got_pad_reflect.startswith("wrong"):
                wrong["pad|pad|" + got_pad_reflect] = [
                    1, [0, "pad((224, 224), np.uint8(3), 'reflect')", str(asked_pad_reflect),
                        compare.answer_text(answer_pad_reflect, library)]
                ]
        if name == "array-api-strict":
            import numpy as np

            # Not in compare_libraries.py's grid; verify `_relabel` preserves `TypeError`.
            reshape_fn = library.call("reshape")
            repeat_fn = library.call("repeat")
            for rule_name, label, call_text, asked_aa, fn in (
                ("reshape", "reshape", "reshape((2, 3), -1)",
                 rules.reshape((2, 3), -1), lambda a: reshape_fn(a, -1)),
                ("reshape", "reshape", "reshape((2, 3), [6])",
                 rules.reshape((2, 3), [6]), lambda a: reshape_fn(a, [6])),
                ("repeat", "repeat", "repeat((2, 3), np.int64(2))",
                 rules.repeat((2, 3), np.int64(2)), lambda a: repeat_fn(a, np.int64(2))),
            ):
                answer_aa = library.answer(fn, [((2, 3), "float32")])
                got_aa = verdict(asked_aa, answer_aa)
                counts.setdefault(rule_name, Counter())[got_aa] += 1
                if got_aa.startswith("wrong"):
                    wrong[f"{rule_name}|{label}|{got_aa}"] = [
                        1, [0, call_text, str(asked_aa), compare.answer_text(answer_aa, library)]
                    ]
        if name == "torch":
            # Signed int64 slice-step overflow is outside the standard grid; hold TORCH_BUGS["index"] against torch.
            step = 2**63 - 1
            asked = rules.index((5,), slice(None, None, step))
            answer = library.answer(lambda a: a[::step], [((5,), "float32")])
            got = verdict(asked, answer)
            counts.setdefault("index", Counter())[got] += 1
            if got.startswith("wrong"):
                wrong["index|index|" + got] = [
                    1, [0, f"index((5,), slice(None, None, {step}))", str(asked), compare.answer_text(answer, library)]
                ]
            # Empty-tensor repeat stride overflow and SymIntArrayRef lower bound are outside the standard grid.
            repeat_count = 2**62
            asked_repeat = rules.repeat((0, 2), repeat_count, axis=0)
            repeat_fn = library.call("repeat")
            answer_repeat = library.answer(lambda a: repeat_fn(a, repeat_count, axis=0), [((0, 2), "float32")])
            got_repeat = verdict(asked_repeat, answer_repeat)
            counts.setdefault("repeat", Counter())[got_repeat] += 1
            if got_repeat.startswith("wrong"):
                wrong["repeat|repeat|" + got_repeat] = [
                    1, [0, f"repeat((0, 2), {repeat_count}, axis=0)", str(asked_repeat),
                        compare.answer_text(answer_repeat, library)]
                ]
            tile_rep = -(2**62) - 1
            asked_tile = rules.tile((0,), (tile_rep,))
            tile_fn = library.call("tile")
            answer_tile = library.answer(lambda a: tile_fn(a, (tile_rep,)), [((0,), "float32")])
            got_tile = verdict(asked_tile, answer_tile)
            counts.setdefault("tile", Counter())[got_tile] += 1
            if got_tile.startswith("wrong"):
                wrong["tile|tile|" + got_tile] = [
                    1, [0, f"tile((0,), ({tile_rep},))", str(asked_tile), compare.answer_text(answer_tile, library)]
                ]
        if name == "mlx":
            # Single-operand (2**31,) safely raises OverflowError in MLX, unlike two-operand calls which SIGABRT.
            asked = rules.broadcast((2**31,))
            answer = library.answer(library.call("broadcast_shapes"), ((2**31,),))
            got = verdict(asked, answer)
            counts.setdefault("broadcast", Counter())[got] += 1
            if got.startswith("wrong"):
                wrong["broadcast|broadcast_shapes|" + got] = [
                    1, [0, "broadcast_shapes((2**31,))", str(asked), compare.answer_text(answer, library)]
                ]
            # Bare NumPy integer scalar as shape raises RuntimeError (std::bad_cast) in mx.zeros.
            import numpy as np

            asked_like = rules.like((), np.int64(2))
            like_fn = library.call("zeros_like")
            answer_like = library.answer(lambda a: like_fn(a, shape=np.int64(2)), [((), "float32")])
            got_like = verdict(asked_like, answer_like)
            counts.setdefault("like", Counter())[got_like] += 1
            if got_like.startswith("wrong"):
                wrong["like|zeros_like|" + got_like] = [
                    1, [0, "like((), np.int64(2))", str(asked_like), compare.answer_text(answer_like, library)]
                ]
            # Signed int32 slice-step overflow silently produces 0 or negative dimensions in MLX.
            for step_mlx in (2**31 - 1, -(2**31 - 1)):
                asked_mlx_idx = rules.index((7,), slice(None, None, step_mlx))
                answer_mlx_idx = library.answer(lambda a, s=step_mlx: a[::s], [((7,), "float32")])
                got_mlx_idx = verdict(asked_mlx_idx, answer_mlx_idx)
                counts.setdefault("index", Counter())[got_mlx_idx] += 1
                if got_mlx_idx.startswith("wrong"):
                    wrong[f"index|index|{got_mlx_idx}"] = [
                        1, [0, f"index((7,), slice(None, None, {step_mlx}))",
                            str(asked_mlx_idx), compare.answer_text(answer_mlx_idx, library)]
                    ]
            # Small slice step on an axis of size 2**31 - 1 overflows MLX signed int32 length arithmetic.
            asked_mlx_small = rules.index((2**31 - 1,), slice(None, None, 2))
            answer_mlx_small = library.answer(lambda a: a[::2], [((2**31 - 1,), "bool")])
            got_mlx_small = verdict(asked_mlx_small, answer_mlx_small)
            counts.setdefault("index", Counter())[got_mlx_small] += 1
            if got_mlx_small.startswith("wrong"):
                wrong[f"index|index|{got_mlx_small}"] = [
                    1, [0, "index((2**31 - 1,), slice(None, None, 2))",
                        str(asked_mlx_small), compare.answer_text(answer_mlx_small, library)]
                ]
    return {"title": library.title, "version": library.version, "counts": {r: dict(c) for r, c in counts.items()},
            "guarded": {rule: GUARDED[rule] for rule in _dialect.MEASURED[name][1]},
            "wrong": {**{key: [count, example[1:]] for key, (count, example) in sorted(wrong.items())},
                      **wrong_values}}


def merge_results(name: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine shard results of one library into the exact result `check_one` returns in one process."""
    if len(parts) == 1:
        return parts[0]
    counts: dict[str, dict[str, int]] = {}
    wrong_rules: dict[str, Any] = {}
    wrong_values: dict[str, Any] = {}
    for part in parts:
        counts.update(part["counts"])
        for key, value in part["wrong"].items():
            if key.startswith(("ufunc_dtype|", "ufunc_dtypes|")):
                wrong_values[key] = value
            else:
                wrong_rules[key] = value
    guarded = {rule: sum(part["guarded"][rule] for part in parts) for rule in _dialect.MEASURED[name][1]}
    return {
        "title": parts[0]["title"],
        "version": parts[0]["version"],
        "counts": counts,
        "guarded": guarded,
        "wrong": {**dict(sorted(wrong_rules.items())), **wrong_values},
    }


def run(task: tuple[str, tuple[int, int] | None]) -> tuple[str, int, dict[str, Any]]:
    """`check_one` in a process of its own, for a whole library or one shard of its rules."""
    name, shard = task
    command = [sys.executable, str(Path(__file__).resolve()), "--one", name]
    if shard is not None:
        command += ["--shard", str(shard[0]), str(shard[1])]
    environment = {**os.environ, "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu")}
    # Only the answer is captured: the child's warnings and any traceback go to this process's stderr.
    done = subprocess.run(command, check=True, env=environment, stdout=subprocess.PIPE, text=True)
    result: dict[str, Any] = json.loads(done.stdout)
    return name, 0 if shard is None else shard[0], result


def report(name: str, result: dict[str, Any]) -> int:
    """Print one library's counts and its wrong calls; the number of wrong calls."""
    total: Counter[str] = Counter()
    for found in result["counts"].values():
        total.update(found)
    print(f"{result['title']} {result['version']}: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))
    guarded = result["guarded"]
    if guarded:
        print("  calls kept from a rule by a bug guard: " + ", ".join(f"{r} {n}" for r, n in sorted(guarded.items())))
    # A guard the grid never fires is not checked against the library: the grid needs a call it keeps.
    bad = sum(1 for n in guarded.values() if n == 0)
    for rule in sorted(r for r, n in guarded.items() if n == 0):
        print(f"  the guard of {rule} keeps no call of the grid: add one it keeps")
    for key, (count, (call, asked, answer)) in result["wrong"].items():
        rule, label, what = key.split("|")
        bad += count
        print(f"  {rule} ({label}), {what}: {count}, smallest {call}: the rules say {asked}, {name} gives {answer}")
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", choices=sorted(PROFILES), action="append", help="one profile; may be repeated")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker processes to run side by side")
    parser.add_argument("--one", choices=sorted(PROFILES), help=argparse.SUPPRESS)
    parser.add_argument("--shard", nargs=2, type=int, metavar=("INDEX", "TOTAL"), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.shard and not options.one:
        parser.error("--shard goes with --one")
    if options.one:
        shard = tuple(options.shard) if options.shard else None
        print(json.dumps(check_one(options.one, shard)))
        return 0
    names = options.library or list(PROFILES)
    jobs = max(1, options.jobs)
    tasks: list[tuple[str, tuple[int, int] | None]] = []
    for name in names:
        if name.startswith("jax") and jobs > 1:
            shards = min(len(compare.RULES), jobs)
            tasks.extend((name, (index, shards)) for index in range(shards))
        else:
            tasks.append((name, None))
    grouped: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in names}
    with ThreadPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
        for name, index, result in pool.map(run, tasks):
            grouped[name][index] = result
    results = [merge_results(name, [grouped[name][i] for i in sorted(grouped[name])]) for name in names]
    bad = sum(report(name, result) for name, result in zip(names, results, strict=True))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

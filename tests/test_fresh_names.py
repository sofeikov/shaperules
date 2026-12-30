"""Names from `fresh` across processes (#355): `k#1` in the process that made it, and told apart in every other."""
from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
import itertools
import multiprocessing
import os
import pickle
import pickletools
import pkgutil
import random
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from enum import Enum
from pathlib import Path as FilePath
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Refused, Unknown, cases, chains, dims, dtypes, facts, forms, functions, layout, outcome
from shaperules.cases import all_of, any_of, compare, divides
from shaperules.chains import Chain, Path, Ref, Step

from .oracle import NAMES, formulas
from .test_dims import RUNS

ROOT = FilePath(__file__).resolve().parent.parent
BARE = re.compile(r"[^\s#]#[0-9]+(?![0-9]|\.[0-9a-f]{16})")
"""A fresh name with no tag, anywhere in a text."""


@contextmanager
def elsewhere() -> Iterator[None]:
    """Run as another process would: its names count from 1 and have a tag of their own."""
    here = forms._process
    forms._process = forms._Process()
    try:
        yield
    finally:
        forms._process = here


@contextmanager
def anew() -> Iterator[None]:
    """Run as this process, its names counted from 1 again: for names whose order as text matters."""
    here = forms._process
    forms._process = forms._Process(here.lineage[:-1])
    try:
        yield
    finally:
        forms._process = here


def sent(value: Any) -> Any:
    return pickle.loads(pickle.dumps(value))


def foreign(label: str = "k") -> Any:
    """A size `fresh` made in another process, and read here."""
    with elsewhere():
        data = pickle.dumps(sr.fresh(label))
    return pickle.loads(data)


# --- one process --------------------------------------------------------------------------------------------


def test_one_process_has_the_plain_name_everywhere() -> None:
    k = sr.fresh("k")
    (name,) = dims.names(k)
    assert re.fullmatch(r"k#[0-9]+", name) and sr.fmt(k) == name and forms.atom(name) == k
    assert repr(k) == f"PolyForm(terms=((('{name}',), 1),))" and forms.from_repr(repr(k)) == k
    seen: list[str] = []
    sr.fmt(dims.floordiv(dims.add(k, 1), 2), lambda n: seen.append(n) or n)  # type: ignore[func-returns-value]
    assert seen == [name]
    fits = sr.match_shapes({"a": (k,)}, {"a": (6,)}).unwrap()
    assert fits is not None and dict(fits.dims) == {name: 6} and compare(k, "==", 3).pins() == {name: 3}
    assert sr.Facts().at_least(name, 1) == sr.Facts().at_least(k, 1)


def test_a_form_without_a_fresh_name_pickles_as_the_call_that_makes_it() -> None:
    # So a version without `forms.exported` reads it.
    size = sr.dim("(n+1)//2*m + 3")
    assert isinstance(size, forms.PolyForm)
    assert size.__reduce__() == (forms.PolyForm, (size.terms,))
    assert sr.Facts().at_least("n", 1).__reduce__()[0] is facts._stated
    assert sr.Bindings({"n": 1}).__reduce__() == (sr.Bindings, ({"n": 1}, {}))
    parts = Path(compare("n", "==", "m"), ()).parts()
    assert parts.__reduce__()[0] is chains._guard_parts
    # A `#` that `fresh` did not write is no fresh name.
    for name in ("a#b", "k#", "k#1.2", "#1", "k#1.0123456789abcdeg", f"k#{'1' * 5000}"):
        assert forms.exported(name) == forms.imported(name) == name
        assert sent(forms.atom(name)) == forms.atom(name)


def test_the_tag_is_not_drawn_from_a_generator_a_client_seeds() -> None:
    made = []
    for _ in range(2):
        random.seed(0)
        np.random.seed(0)
        with elsewhere():
            made.append(forms.exported("k#1"))
    assert made[0] != made[1]


# --- another process, played in this one --------------------------------------------------------------------


def test_a_name_that_comes_home_is_itself() -> None:
    k = sr.fresh("k")
    size = dims.floordiv(dims.add(k, 1), 2)
    data = pickle.dumps((k, size, sr.Facts().at_least(k, 1)))
    with elsewhere():
        for _ in range(9):
            sr.fresh("k")
        theirs, half, known = pickle.loads(data)
        assert re.fullmatch(r"k#[0-9]+\.[0-9a-f]{16}", sr.fmt(theirs)) and dims.at_least(theirs, 1, known)
        back = pickle.dumps((theirs, half, dims.add(half, theirs), known))
        own = pickle.dumps(sr.fresh("k"))
        # A third process passes a name on as it is.
        with elsewhere():
            passed = pickle.dumps(pickle.loads(back))
    for held in (back, passed):
        again, again_half, total, again_known = pickle.loads(held)
        assert (again, again_half, total) == (k, size, dims.add(size, k)) and sr.fmt(again) == sr.fmt(k)
        assert again_known == sr.Facts().at_least(k, 1) and sr.broadcast((again,), (k,)) == Known((k,))
    assert pickle.loads(own) != k


def test_the_name_of_another_process_is_a_name_like_any_other() -> None:
    k, theirs = sr.fresh("k"), foreign()
    text, full = sr.fmt(k), sr.fmt(theirs)
    assert re.fullmatch(r"k#1\.[0-9a-f]{16}", full) and dims.names(theirs) == (full,)
    assert sr.broadcast((k, 3), (theirs, 3)) == Unknown(  # type: ignore[comparison-overlap]
        f"sizes at axis -2 must be equal or 1: {text} and {full}", likely=None,
        doubts=(sr.Doubt("broadcast", (k, theirs), -2),), partial=(sr.Doubt("broadcast", (k, theirs), -2), 3),
    )
    # The text that `names` gives is a key wherever a name is one.
    both = dims.mul(k, theirs)
    assert sr.substitute(both, {full: 3}) == dims.mul(k, 3) and sr.substitute(both, {text: 3}) == dims.mul(theirs, 3)
    assert sr.substitute_shape((theirs, k), {full: 3, text: 4}) == (3, 4)
    fits = sr.match_shapes({"a": (both,)}, {"a": (6,)}, known={full: 2}).unwrap()
    assert fits is not None and dict(fits.dims) == {text: 3, full: 2}
    guard = compare(theirs, "==", 3)
    assert str(guard) == f"`{full}` == 3" and guard.pins() == {full: 3}
    assert guard.holds({full: 3}) and not guard.holds({full: 4}) and guard.substitute({full: 3}) == cases.TRUE
    assert guard.text({full: "rows"}.__getitem__) == "rows == 3"
    with pytest.raises(SyntaxError):
        eval(str(guard), {}, {})


def test_our_name_sent_back_as_text_is_a_key_for_it() -> None:
    # A worker that is sent our shape gives plain text back, such as the keys of `Bindings.dims`: our name with our tag.
    k = sr.fresh("k")
    (name,) = dims.names(k)
    text = forms.exported(name)
    assert text != name
    assert dims.substitute(k, {text: 6}) == 6 and dims.substitute_shape((k, 3), {text: 6}) == (6, 3)
    assert not sr.Facts().at_least(k, 9).holds({text: 6}) and compare(k, "==", 6).holds({text: 6})
    assert compare(k, "==", 6).substitute({text: 6}) == cases.TRUE
    assert type(sr.match_shapes({"a": (k, 3)}, {"a": (7, 3)}, known={text: 6})) is Refused
    with pytest.raises(ValueError, match="is given two sizes"):
        dims.substitute(k, {name: 5, text: 6})
    # The name of another process, with the same number, stays apart.
    assert dims.substitute(k, {f"{name}.0123456789abcdef": 6}) == k


def test_facts_about_the_name_of_another_process() -> None:
    k, theirs = sr.fresh("k"), foreign()
    text, full = sr.fmt(k), sr.fmt(theirs)
    known = sr.Facts().at_least(theirs, 1)
    assert dims.at_least(theirs, 1, known) and not dims.at_least(k, 1, known)
    assert repr(known) == f"Facts({full} >= 1)"
    # Its text in full is its name, and the short text is ours.
    assert sr.Facts().at_least(full, 1) == known != sr.Facts().at_least(text, 1)
    assert sr.Facts().at_most("n", full) == sr.Facts().at_most("n", theirs)
    assert (known.low(full), known.low(text)) == (1, 0)
    assert known.holds({text: 0}) and not known.holds({full: 0})
    both = sr.Facts().at_least(k, 3).at_most(theirs, 2)
    assert repr(both) == f"Facts({text} >= 3, {full} <= 2)" and sent(both) == both
    # The full text of a name of this process is that name.
    assert sr.Facts().at_least(forms.exported(text), 1) == sr.Facts().at_least(k, 1)
    assert forms.from_repr(repr(k).replace(text, forms.exported(text))) == k
    for bad in ("k#", "k#x", "k#1.", "k#1.0123", "k#1+1", "#1", "2k#1", f"{full}0", f"2{full}"):
        with pytest.raises(ValueError):
            sr.Facts().at_least(bad, 1)


@RUNS
@given(formulas(hidden=()), formulas(hidden=()), st.permutations(range(5)))
def test_a_form_read_back_is_the_one_built_here(a: str, b: str, order: list[int]) -> None:
    """Whatever the names are called here and there: their order as text differs, and so does that of the terms."""
    with anew():
        ours = [sr.fresh("k") for _ in range(10)]
        with elsewhere():
            data = pickle.dumps((sr.fresh("k"), sr.fresh("k")))
        names = [ours[0], ours[1], ours[9], *pickle.loads(data)]
        picked = pickle.dumps([names[i] for i in order[:len(NAMES)]])

        def made() -> list[Any]:
            put = dict(zip(NAMES, pickle.loads(picked), strict=True))
            first, second = (
                dims.normalize(forms.substitute(size, put)) if isinstance(size := sr.dim(text), forms.PolyForm)
                else size for text in (a, b)
            )
            total = dims.add(dims.mul(first, 3), second)
            return [first, total, dims.floordiv(total, 5), dims.mul(first, dims.floordiv(dims.add(total, first), 7))]

        with elsewhere():
            there = pickle.dumps(made())
        assert pickle.loads(there) == made() == sent(made())


def test_what_is_kept_in_the_order_of_the_names_is_read_back_so() -> None:
    with anew():
        k = sr.fresh("k")
        data = pickle.dumps(k)
        with elsewhere():
            mine, theirs = sr.fresh("k"), pickle.loads(data)
            names = pickle.dumps((mine, theirs))

            def made(a: Any, b: Any) -> tuple[Any, ...]:
                joined = all_of(compare(a, "==", "x"), compare(b, "==", "y"))
                return sr.Facts().not_equal(a, b), sr.Bindings({a: 1, b: 2}), joined, Path(joined, ()).parts()

            there = pickle.dumps(made(mine, theirs))
        # There `k#1` was the other one's name, and sorts before the one with a tag. Here it is ours.
        read, here = pickle.loads(there), made(*pickle.loads(names))
        assert read == here and hash(read[0]) == hash(here[0]) and list(read[1].dims) == list(here[1].dims)
        assert len(read[3].same) == 2 and dims.unequal(*pickle.loads(names), read[0])


# --- every class --------------------------------------------------------------------------------------------


def samples() -> list[Any]:
    """An object of each public class that holds a size, with a fresh name in it."""
    k, m = sr.fresh("k"), sr.fresh("m")
    size = dims.floordiv(dims.add(k, 1), 2)
    assert isinstance(size, forms.PolyForm)
    atom = size.terms[0][0][0]
    guard = all_of(
        compare(k, "==", m), compare("b", "==", dims.mul(2, k)), compare(k, ">=", 2), divides(m, 3),
        any_of(compare(m, "!=", 5), compare(k, "==", "n")),
    )
    known = (
        sr.Facts().at_least(k, 1).at_most(m, 90).not_equal(k, m).not_equal(m, 7).multiple_of(k, 2)
        .equal("b", dims.add(k, m)).at_most("n", k)
    )
    unknown, refusal = sr.broadcast((k, 3), (m, 3)), sr.concatenate([(k, 3), (dims.add(k, 1), 4)], axis=1)
    assert isinstance(unknown, Unknown) and unknown.cases is not None and isinstance(refusal, Refused)
    (split, _) = unknown.cases.parts
    assert isinstance(split, sr.Split)
    chain = Chain({"x": (k, "T", "D"), "w": layout.c_order((m, "D"))}, [Step("matmul", Ref("x"), Ref("w"))])
    picked = Chain({"x": (k, 3)}, [Step("index", Ref("x"), sr.Mask(("n",)))])
    edges = sr.repair_graph(chain)
    steps = sr.repair_graph(Chain({"x": (k, 3)}, [Step("reshape", Ref("x"), (3, m))]), expect=(3, k))
    return [
        atom, size, k, sr.Mask((k,)), sr.IntArray((k,)), sr.Bindings({k: 3, "n": 1}, {"B": (1, 2)}), known,
        sr.Facts().at_most(m, dims.mul(2, k)),
        layout.c_order((k, 4)), layout.reshape(layout.c_order((k, 4)), (2, -1)).unwrap(),
        Known((k, 3)), refusal, refusal.refusal, unknown, unknown.doubts[0], unknown.cases, split, split.cases[0],
        compare(k, "<=", m), divides(k, 2), guard, any_of(guard, compare(k, "==", 9)),
        chain, Step("reshape", Ref("x"), (k, -1)), sr.requires(chain), Path(guard, (k, 3)),
        Path(guard, ()).parts(), sr.requires(picked, expect=("n", 3)), *sr.requires(picked, expect=("n", 3)).open,
        *edges, *edges[0].edits, *steps, *steps[0].edits,
        (adapters := sr.synthesize_adapter((dims.mul(k, m), 2), (2, k, m))), *adapters, adapters[0].steps[-1],
        *sr.repairs("broadcast", [(k, 3), (k,)]), outcome.ShapeRefused(refusal.refusal),
        outcome.ShapeUnknown(unknown.reason),
        (div_report := sr.diverge("numpy", "jax", "index", (k, 4), 5)), *div_report.regimes,
    ]


NO_NAME: dict[type, str] = {
    cases.Condition: "the base of the conditions",
    chains.Ref: "names an operand",
    dims.AnyDim: "no name",
    dims.Run: "the name of a run, which `fresh` does not make",
    dims.RunNotModelled: "an exception, which is not read back from a pickle",
    dtypes.UfuncTable: "element types",
    dtypes.ZeroD: "an element type",
    facts.Contradiction: "a message",
    functions.FoundRule: "names of its own, `a0` and so on",
    functions.RuleNotFound: "a message",
    outcome.RuleError: "a message",
    outcome.UnsupportedArgument: "a message",
    sr.Dialect: "the name of a library",
    sr.Edit: "axes",
}
"""The public classes that hold no name of a size, and what they hold."""

PROSE = {"reason", "message", "_cases"}
"""The fields that are text for a reader, as the process that made it wrote it. `_cases` is, where it is a text."""


def parts(value: Any) -> Iterator[Any]:
    """An object and all that it holds, but the text for a reader."""
    yield value
    held: Any = ()
    if isinstance(value, Mapping):
        held = itertools.chain(value.keys(), value.values())
    elif isinstance(value, forms.PolyForm):
        held = value.terms
    elif isinstance(value, forms.Floor):
        held = (value.inner, value.div)
    elif isinstance(value, (tuple, list, frozenset)):
        held = value
    elif isinstance(value, slice):
        held = (value.start, value.stop, value.step)
    elif isinstance(value, sr.Facts):
        held = [getattr(value, slot) for slot in value.__slots__ if slot != "_seen"]
    elif isinstance(value, outcome.ShapeRefused):
        held = (value.refusal,)
    elif isinstance(value, Unknown):
        held = (value.likely, value.doubts, value.partial, value.cases)
    elif dataclasses.is_dataclass(value):
        held = [getattr(value, field.name) for field in dataclasses.fields(value) if field.name not in PROSE]
    for item in held:
        yield from parts(item)


def names_in(value: Any) -> set[str]:
    """The fresh names an object holds, in a form or as text."""
    return {part for part in parts(value) if isinstance(part, str) and "#" in part}


def prose_in(value: Any) -> set[str]:
    found = {str(part) for part in parts(value) if isinstance(part, Exception)}
    return found | {
        text for part in parts(value) for name in PROSE if isinstance(text := getattr(part, name, None), str)
    }


def texts(data: bytes) -> set[str]:
    """Every text in a pickle."""
    return {arg for _, arg, _ in pickletools.genops(data) if isinstance(arg, str)}


def public_classes() -> set[type]:
    modules = [sr, *(
        importlib.import_module(f"shaperules.{module.name}")
        for module in pkgutil.iter_modules(sr.__path__) if not module.name.startswith("_")
    )]
    return {
        found for module in modules for name, found in vars(module).items()
        if inspect.isclass(found) and not name.startswith("_") and not issubclass(found, Enum)
        and (found.__module__ == module.__name__ or module is sr and found.__module__.startswith("shaperules."))
    }


def test_every_public_class_is_among_the_samples() -> None:
    """A new class fails here until `samples` makes one, or `NO_NAME` says why it holds no name."""
    made = {type(part) for sample in samples() for part in parts(sample) if names_in(part) or prose_in(part)}
    assert public_classes() - set(NO_NAME) - made == set()


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_no_pickle_holds_a_fresh_name_without_its_tag(protocol: int) -> None:
    """If this fails, a class holds a name as text: its `__reduce__` must go through `forms.pickled`."""
    assert BARE.search("(k#1, 3)") and BARE.search("k#12") and BARE.search("a.b#1.5")
    assert not BARE.search("k#12.0123456789abcdef")
    for sample in samples():
        data = pickle.dumps(sample, protocol)
        prose = prose_in(sample)
        assert not [text for text in texts(data) - prose if BARE.search(text)], sample
        for again in (pickle.loads(data), copy.copy(sample), copy.deepcopy(sample)):
            assert again == sample or (isinstance(sample, Exception) and str(again) == str(sample))
            assert names_in(again) == names_in(sample)


_SAMPLES = "import pickle, sys; from tests.test_fresh_names import samples; sys.stdout.buffer.write(pickle.dumps("
_SAMPLES += "samples()))"


def test_no_object_of_another_process_shares_a_name_with_ours() -> None:
    done = subprocess.run([sys.executable, "-c", _SAMPLES], capture_output=True, cwd=ROOT, timeout=120)
    assert done.returncode == 0, done.stderr.decode()
    # As if both had just started, so the names have the same numbers.
    with anew():
        ours, theirs = samples(), pickle.loads(done.stdout)
        assert len(ours) == len(theirs)
        for mine, other in zip(ours, theirs, strict=True):
            held = names_in(other)
            assert type(mine) is type(other) and {name.rsplit(".", 1)[0] for name in held} == names_in(mine)
            assert not held & names_in(mine) and not any(map(BARE.search, held)), other
            assert mine != other or not held


# --- processes ----------------------------------------------------------------------------------------------


def _run_script(*args: str) -> None:
    """Run a script whose assertions hold the test, in a process whose names count from 1."""
    done = subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


_CHILD = """
import pickle, sys
import shaperules as sr
mask = sr.Mask(("m",))
ours = pickle.load(sys.stdin.buffer)
rows = sr.index(("m", 3), mask).unwrap()
sys.stdout.buffer.write(pickle.dumps((rows, sr.Facts().at_least(mask.length, 1), ours, sr.fmt_shape(rows))))
"""

_ISSUE = """
import pickle, subprocess, sys
import shaperules as sr
mask = sr.Mask(("n",))
ours = sr.index(("n", 3), mask).unwrap()
run = subprocess.run([sys.executable, "-c", sys.argv[1]], input=pickle.dumps(ours), capture_output=True, check=True)
theirs, facts, back, text = pickle.loads(run.stdout)
assert sr.fmt_shape(ours) == text == "(k#1, 3)", text
assert isinstance(sr.broadcast(ours, theirs), sr.Unknown), sr.broadcast(ours, theirs)
assert theirs != ours and sr.fmt_shape(theirs).startswith("(k#1."), theirs
assert not sr.dims.at_least(mask.length, 1, facts) and sr.dims.at_least(theirs[0], 1, facts)
assert back == ours and sr.broadcast(ours, back) == sr.Known(ours) and sr.fmt_shape(back) == "(k#1, 3)"
"""


def test_two_masks_of_two_processes_have_two_lengths() -> None:
    # Issue #355: both lengths were `k#1`, and `broadcast` answered `Known` for 2 rows and 5 rows.
    _run_script("-c", _ISSUE, _CHILD)


_WORKERS = """
import multiprocessing, sys
import shaperules as sr

BEFORE = sr.fresh("k")

def work(pipe):
    sent = pipe.recv()
    mine = sr.fresh("k")
    pipe.send((sent == BEFORE, sr.fmt(sent), sr.fmt(mine), sent, mine))
    theirs, home = pipe.recv()
    pipe.send((theirs == mine, sr.fmt(theirs), home == mine))

if __name__ == "__main__":
    method = sys.argv[1]
    ours, end = multiprocessing.Pipe()
    worker = multiprocessing.get_context(method).Process(target=work, args=(end,))
    worker.start()
    ours.send(BEFORE)
    kept, sent_text, mine_text, back, theirs = ours.recv()
    after = sr.fresh("k")
    ours.send((after, theirs))
    same, after_text, home = ours.recv()
    worker.join()
    assert back == BEFORE and sr.fmt(BEFORE) == "k#1" and sr.fmt(after) == mine_text == "k#2"
    assert theirs != after and not same and home
    assert sr.fmt(theirs).startswith("k#2.") and after_text.startswith("k#2.")
    assert isinstance(sr.broadcast((theirs,), (after,)), sr.Unknown)
    # A name made before a fork is the worker's own; a worker that is spawned made another one.
    assert kept == (method == "fork") and (sent_text == "k#1") == kept, sent_text
"""


@pytest.mark.parametrize("method", ["spawn", "fork"])
def test_a_worker_process_makes_names_of_its_own(method: str, tmp_path: FilePath) -> None:
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {method} here")
    script = tmp_path / "workers.py"
    script.write_text(_WORKERS)
    _run_script(str(script), method)


_FORKS = """
import os, pickle, threading
early = []
# This hook runs before the package's own.
os.register_at_fork(after_in_child=lambda: early.append(sr.fresh("e")))
import shaperules as sr

def forked(work):
    read, write = os.pipe()
    if os.fork() == 0:
        try:
            os.write(write, pickle.dumps(work()))
        finally:
            os._exit(0)
    os.close(write)
    with os.fdopen(read, "rb") as pipe:
        out = pickle.load(pipe)
    os.wait()
    return out

first = sr.fresh("k")
there = pickle.dumps(first)

def child():
    mine = sr.fresh("k")
    data = pickle.dumps(mine)
    def grandchild():
        last = sr.fresh("k")
        same = [pickle.loads(there) == first, pickle.loads(data) == mine]
        return last, early, same, [sr.fmt(size) for size in (first, mine, last)]
    return mine, forked(grandchild), sr.fresh("k"), first, early, [sr.fmt(size) for size in (first, mine)]

mine, (last, early2, same, texts), second, again, early1, child_texts = forked(child)
# The names made before a fork are the same on both sides of it, and the numbers go on.
assert again == first and same == [True, True]
assert child_texts == ["k#1", "k#3"] and texts == ["k#1", "k#3", "k#5"], (child_texts, texts)
ours = [sr.fresh("k") for _ in range(4)]
assert [sr.fmt(size) for size in ours] == ["k#2", "k#3", "k#4", "k#5"]
# `early2` holds the name of the child's hook too, which the grandchild inherits.
assert early2[0] == early1[0]
theirs = [mine, second, last, *early2]
assert len({first, *ours, *theirs}) == 5 + len(theirs) and len(theirs) == 5
assert all(sr.fmt(size).count(".") == 1 for size in theirs)

# A fork while another thread makes names.
stop = threading.Event()
busy = threading.Thread(target=lambda: [sr.fresh("k") for _ in iter(stop.is_set, True)])
busy.start()
made = [size for _ in range(5) for size in forked(lambda: [sr.fresh("k") for _ in range(3)])]
stop.set()
busy.join()
assert len(set(made)) == 15 and all(sr.fmt(size).count(".") == 1 for size in made)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_a_fork_keeps_the_names_made_before_it() -> None:
    _run_script("-c", _FORKS)


def _exported(count: int) -> list[str]:
    return [forms.exported(sr.fmt(sr.fresh("k"))) for _ in range(count)]


def test_a_fork_without_hooks_is_seen_by_the_process_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """C code can fork without Python's hooks, and the threads of the child can then ask at once."""
    with anew():
        kept = sr.fresh("k")
        data, before = pickle.dumps(kept), _exported(1)
        monkeypatch.setattr(forms.os, "getpid", lambda: -1)
        heir = forms._Process.heir

        def slow(process: forms._Process) -> forms._Process:
            time.sleep(0.05)  # Until every thread has seen the fork.
            return heir(process)

        monkeypatch.setattr(forms._Process, "heir", slow)
        gate, made = threading.Barrier(8), list[str]()

        def work() -> None:
            gate.wait()
            made.extend(_exported(50))

        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len({name.split(".")[0] for name in made}) == 400 and len({name.split(".")[1] for name in made}) == 1
        assert made[0].split(".")[1] != before[0].split(".")[1] and pickle.loads(data) == kept
        assert pickle.dumps(kept) == data


@pytest.mark.parametrize("asks", ["fresh", "exported", "imported"])
def test_each_question_sees_the_fork(monkeypatch: pytest.MonkeyPatch, asks: str) -> None:
    question: Callable[[], object] = {
        "fresh": lambda: sr.fresh("k"), "exported": lambda: forms.exported("k#1"),
        "imported": lambda: forms.imported("k#1.0123456789abcdef"),
    }[asks]
    with anew():
        here = forms._process
        monkeypatch.setattr(forms.os, "getpid", lambda: -1)
        question()
        assert forms._process is not here and forms._process.pid == -1


def test_a_child_with_the_process_id_of_its_parent_is_another_process() -> None:
    # The first process of a new PID namespace has the id 1, as its parent in a container may have.
    with anew():
        (before,) = _exported(1)
        forms._before_fork()
        forms._after_fork()
        (after,) = _exported(1)
        assert before.startswith("k#1.") and after.startswith("k#2.") and before.split(".")[1] != after.split(".")[1]
        assert forms.exported("k#1") == before

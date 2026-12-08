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

Run it where JAX is installed, as `docs/contributing.md`, "Compare with
torch and JAX", says:

    .libraries/bin/python tools/check_profile.py                  JAX in both modes
    .libraries/bin/python tools/check_profile.py --library jax32  one mode

Each library runs in a process of its own, side by side, since JAX's
64-bit mode is global to a process. The exit status is 1 when any call is
wrong, or any guard keeps no call. The `JAX (profile)` job of CI runs it on every pull request.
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
from shaperules._libraries import jax  # noqa: E402

PROFILES = {"jax32": jax.JAX32, "jax64": jax.JAX64}
"""The profiles to check, by the libraries' names in `tools/libraries.py`."""

AGREE, UNKNOWN, NO_COUNTERPART = "agrees", "Unknown", "no counterpart"
OTHER_SHAPE = "wrong: another shape"
REFUSES = "wrong: the library refuses where the rules answer"
ANSWERS = "wrong: the library answers where the rules refuse"
OTHER_CLASS = "wrong: the library raises another class"


# How many calls of the grid each bug guard kept from its rule, in this process.
GUARDED: Counter[str] = Counter()


def _counted(rule: str, bug: Any) -> Any:
    """`bug`, counting in `GUARDED` the calls it keeps from `rule`."""

    def guard(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
        reason = bug(args, kwargs)
        if reason is not None:
            GUARDED[rule] += 1
        return reason

    return guard


def dialect(name: str) -> _dialect.Dialect:
    """The rules answering for one library, every rule held, its bug guards counted."""
    bugs = {rule: _counted(rule, bug) for rule, bug in _dialect.JAX_BUGS.items()}
    return _dialect.Dialect(PROFILES[name], _dialect.RULES, bugs)


def ask(rules: _dialect.Dialect, rule: Any, case: Any) -> Any:
    """`rule.ask(case)`, of the facade's rules rather than the module's."""
    with compare.answering(rules), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rule.ask(case)


def verdict(asked: Any, answer: Any) -> str:
    """How the rules' answer and the library's compare."""
    if isinstance(answer, libraries.NoCounterpart):
        return NO_COUNTERPART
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


def check_one(name: str) -> dict[str, Any]:
    """The counts for one library, per rule, and each kind of wrong call with its smallest example."""
    library = libraries.load(name)
    rules = dialect(name)
    counts: dict[str, Counter[str]] = {}
    wrong: dict[str, list[Any]] = {}
    for rule in compare.RULES:
        calls = library.calls(rule.numpy)
        found: Counter[str] = Counter()
        for case in rule.cases():
            asked = ask(rules, rule, case)
            for call in calls or [libraries.Call(NO_COUNTERPART, library.call(rule.numpy))]:
                answer = library.answer(case.function(call.function), case.operands())
                got = verdict(asked, answer)
                found[got] += 1
                if not got.startswith("wrong"):
                    continue
                key = f"{rule.name}|{call.label}|{got}"
                example = [case.size(), case.text(rule.numpy), str(asked), compare.answer_text(answer, library)]
                entry = wrong.setdefault(key, [0, example])
                entry[0] += 1
                if example[0] < entry[1][0]:
                    entry[1] = example
        counts[rule.name] = found
    return {"title": library.title, "version": library.version, "counts": {r: dict(c) for r, c in counts.items()},
            "guarded": {rule: GUARDED[rule] for rule in _dialect.JAX_BUGS},
            "wrong": {key: [count, example[1:]] for key, (count, example) in sorted(wrong.items())}}


def run(name: str) -> dict[str, Any]:
    """`check_one` in a process of its own."""
    command = [sys.executable, str(Path(__file__).resolve()), "--one", name]
    environment = {**os.environ, "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu")}
    # Only the answer is captured: the child's warnings and any traceback go to this process's stderr.
    done = subprocess.run(command, check=True, env=environment, stdout=subprocess.PIPE, text=True)
    result: dict[str, Any] = json.loads(done.stdout)
    return result


def report(name: str, result: dict[str, Any]) -> int:
    """Print one library's counts and its wrong calls; the number of wrong calls."""
    total: Counter[str] = Counter()
    for found in result["counts"].values():
        total.update(found)
    print(f"{result['title']} {result['version']}: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))
    guarded = result["guarded"]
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
    parser.add_argument("--library", choices=sorted(PROFILES))
    parser.add_argument("--one", choices=sorted(PROFILES), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.one:
        print(json.dumps(check_one(options.one)))
        return 0
    names = [options.library] if options.library else list(PROFILES)
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(run, names))
    bad = sum(report(name, result) for name, result in zip(names, results, strict=True))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

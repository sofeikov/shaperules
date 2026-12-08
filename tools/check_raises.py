"""Check each library's exception map against the library itself.

`src/shaperules/_libraries/raises.py` is generated from `tools/comparison.json`.
This script makes the calls again, on the versions of
`tools/libraries-pinned.txt`, and checks that a refusal relabelled by a
library's map names a class that library raises for that call: the
exception raised is an instance of the class named.

Every call of `tools/compare_libraries.py`'s shape grid that NumPy refuses
is asked of the rules, which refuse it with a kind, and the refusal is
relabelled with the library's map. Then the library makes the call:

- it raises an instance of the class named: the map holds;
- it raises something else: the map is wrong, and the call is printed;
- for a reduction, the same refusal is relabelled as `arg_reduce`'s or
  `reduce`'s where the map's entry for them was made from it, and checked
  the same way;
- it answers: the library takes a call NumPy refuses, which is a
  difference of shapes, not of exceptions, and is counted apart, as is a
  call the library has no counterpart for, such as a mode of `pad` that
  torch's `F.pad` does not take.

Run it where torch and JAX are installed, as `docs/contributing.md`,
"Compare with torch and JAX", says:

    .libraries/bin/python tools/check_raises.py                  torch and JAX in both modes
    .libraries/bin/python tools/check_raises.py --library torch  one library

Each library runs in a process of its own, since JAX's 64-bit mode is
global to a process. The exit status is 1 when any call is wrong.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_libraries as compare  # noqa: E402
import generate_raises  # noqa: E402
import libraries  # noqa: E402
import shaperules as sr  # noqa: E402
from shaperules._libraries import NUMPY, raises  # noqa: E402
from shaperules._raises import relabel  # noqa: E402

MAPS = {"torch": raises.TORCH, "jax64": raises.JAX64, "jax32": raises.JAX32}


def resolve(name: str, error: BaseException) -> bool:
    """Whether `error` is an instance of the class called `name`, by the names of the classes it derives from."""
    return name in {c.__name__ for c in type(error).__mro__}


def standing_for(rule: str, kind: str) -> list[str]:
    """The rules `arg_reduce` and `reduce` whose entry for `kind` this reduction's grid measured."""
    if not rule.startswith(generate_raises.REDUCTION):
        return []
    name = rule.removeprefix(generate_raises.REDUCTION)
    return [derived for derived, (members, kinds) in generate_raises.STANDS_FOR.items()
            if kind in kinds and (name in members if members is not None else name not in generate_raises.SEARCHES)]


def check_one(name: str) -> dict[str, Any]:
    """The counts for one library, and the calls where the map is wrong."""
    library = libraries.load(name)
    reference = libraries.numpy()
    profile = dataclasses.replace(NUMPY, raises=MAPS[name])
    counts: Counter[str] = Counter()
    wrong: list[str] = []
    named: Counter[str] = Counter()
    for rule in compare.RULES:
        calls = library.calls(rule.numpy)
        numpy_call = reference.call(rule.numpy)
        for case in rule.cases():
            if not isinstance(reference.answer(case.function(numpy_call), case.operands()), BaseException):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                asked = rule.ask(case)
            if not isinstance(asked, sr.Refused):
                counts["the rules do not refuse"] += 1
                continue
            relabelled = relabel(asked, profile, rule.name)
            assert isinstance(relabelled, sr.Refused) and relabelled.refusal.kind == asked.refusal.kind
            class_name = relabelled.refusal.raises
            derived = {d: relabel(asked, profile, d) for d in standing_for(rule.name, asked.refusal.kind)}
            for call in calls:
                answer = library.answer(case.function(call.function), case.operands())
                if isinstance(answer, libraries.NoCounterpart):
                    counts["no counterpart"] += 1
                elif not isinstance(answer, BaseException):
                    counts["the library answers"] += 1
                elif resolve(class_name, answer):
                    counts["raises the class named"] += 1
                    named[class_name] += 1
                else:
                    counts["raises another class"] += 1
                    wrong.append(f"{case.text(rule.numpy)}: named {class_name}, raised {type(answer).__name__}")
                if not isinstance(answer, BaseException) or isinstance(answer, libraries.NoCounterpart):
                    continue
                for derived_rule, other in derived.items():
                    assert isinstance(other, sr.Refused)
                    if resolve(other.refusal.raises, answer):
                        counts[f"{derived_rule}: raises the class named"] += 1
                    else:
                        counts[f"{derived_rule}: raises another class"] += 1
                        wrong.append(f"{case.text(rule.numpy)} as {derived_rule}: named {other.refusal.raises}, "
                                     f"raised {type(answer).__name__}")
    return {"title": library.title, "version": library.version, "counts": dict(counts), "named": dict(named),
            "wrong": wrong}


def report(name: str, found: dict[str, Any]) -> str:
    counts = found["counts"]
    lines = [f"{found['title']} {found['version']}:"]
    labels = ("raises the class named", "raises another class", "the library answers", "no counterpart",
              "the rules do not refuse", "arg_reduce: raises the class named", "arg_reduce: raises another class",
              "reduce: raises the class named", "reduce: raises another class")
    for label in labels:
        lines.append(f"  {label}: {counts.get(label, 0)}")
    named = ", ".join(f"{c} {n}" for c, n in sorted(found["named"].items(), key=lambda item: -item[1]))
    lines.append(f"  classes named where it raised: {named}")
    lines += [f"  wrong: {line}" for line in found["wrong"][:20]]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", choices=sorted(MAPS))
    parser.add_argument("--json", action="store_true", help="print the result of one library as JSON")
    options = parser.parse_args()
    if options.library:
        found = check_one(options.library)
        print(json.dumps(found) if options.json else report(options.library, found))
        return 1 if found["wrong"] else 0
    environment = {**os.environ, "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu")}
    failed = False
    for name in MAPS:
        done = subprocess.run([sys.executable, __file__, "--library", name, "--json"], check=False,
                              capture_output=True, text=True, env=environment)
        if done.returncode not in (0, 1):
            print(done.stderr, file=sys.stderr)
            return 2
        found = json.loads(done.stdout)
        failed |= bool(found["wrong"])
        print(report(name, found))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""File each property test Hypothesis failed on CI as an issue, or comment on the open one (#219).

Reads pytest's JUnit XML from the runs given, keeps the failures Hypothesis
found (their message holds `Failing test case:` or `Falsifying example:`), and
groups them by test function across files and parameters. For each test it
comments on the open issue titled `Property test fails: <file>::<test>`, or
opens one. The issue carries the example, the `@reproduce_failure` line, the
run and the commit, and says what to do: pin the example with `@example`, fix
the rule, close the issue.

    python3 tools/file_property_failures.py junit/*.xml            # on CI, with GH_TOKEN
    python3 tools/file_property_failures.py --dry-run junit/*.xml  # print, file nothing

Standard library only, so CI runs it without installing the project. It calls
`gh` for the issues.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

TITLE = "Property test fails: {test}"
MARKERS = ("Failing test case:", "Falsifying example:")
LIMIT = 60_000  # GitHub refuses a body over 65,536 characters.


@dataclass(frozen=True)
class Failure:
    test: str  # tests/test_facts.py::test_index, parameters dropped
    case: str  # the parameters, or "" when there are none
    message: str  # the exception's message, with Hypothesis's notes


def _test_path(classname: str, root: Path) -> tuple[str, str]:
    """The file and the class path of a JUnit `classname` such as `tests.test_facts` or `tests.test_x.TestY`."""
    parts = classname.split(".")
    for cut in range(len(parts), 0, -1):
        candidate = "/".join(parts[:cut]) + ".py"
        if (root / candidate).is_file():
            return candidate, "::".join(parts[cut:])
    return "/".join(parts) + ".py", ""


def failures(paths: list[Path], root: Path) -> list[Failure]:
    """The failures Hypothesis found in the JUnit files, in order."""
    found = []
    for path in paths:
        for case in ET.parse(path).getroot().iter("testcase"):
            for kind in ("failure", "error"):
                element = case.find(kind)
                if element is None:
                    continue
                message = element.get("message") or ""
                if not any(marker in message for marker in MARKERS):
                    text = element.text or ""
                    if not any(marker in text for marker in MARKERS):
                        continue
                    message = text
                file, inside = _test_path(case.get("classname", ""), root)
                name = case.get("name", "")
                function, _, params = name.partition("[")
                test = "::".join(part for part in (file, inside, function) if part)
                found.append(Failure(test, params.removesuffix("]"), message))
    return found


def _fence(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text.strip()}\n{fence}"


def _where() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    run = os.environ.get("GITHUB_RUN_ID", "")
    sha = os.environ.get("GITHUB_SHA", "")
    workflow = os.environ.get("GITHUB_WORKFLOW", "a local run")
    parts = [f"Found by {workflow}"]
    if repository and run:
        parts.append(f"in [run {run}]({server}/{repository}/actions/runs/{run})")
    if sha:
        parts.append(f"at {sha[:7]}")
    return " ".join(parts) + "."


def report(cases: list[Failure]) -> str:
    """What a comment says, or what an issue says below its first paragraph."""
    lines = [_where(), ""]
    seen: set[str] = set()
    for failure in cases:
        if failure.message in seen:
            continue
        seen.add(failure.message)
        if failure.case:
            lines += [f"Parameters `[{failure.case}]`:", ""]
        lines += [_fence(failure.message), ""]
    body = "\n".join(lines)
    if len(body) > LIMIT:
        body = body[:LIMIT] + "\n\n(cut: the rest is in the run's log)\n"
    return body


def opening(test: str) -> str:
    """The first paragraphs of a new issue."""
    return "\n".join([
        f"Hypothesis found an input on which `{test}` fails. CI files this from the runs that draw new examples,"
        " pushes to `main` and the nightly job (#219), and comments here each time it fails again while this is open.",
        "",
        "To act on it: add the failing case below to the test as `@example(...)`, so every pull request's CI runs it;"
        " fix the rule, or the test if the test is wrong; close this issue. The `@reproduce_failure` line replays it"
        " locally, and must not be committed.",
        "",
    ])


def _gh(*args: str, body: str | None = None) -> str:
    result = subprocess.run(["gh", *args], input=body, capture_output=True, text=True, check=True)
    return result.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("junit", nargs="+", type=Path, help="pytest --junitxml files")
    parser.add_argument("--dry-run", action="store_true", help="print the issues and comments, file nothing")
    args = parser.parse_args(argv)
    paths = [path for path in args.junit if path.is_file()]
    grouped: dict[str, list[Failure]] = {}
    for failure in failures(paths, Path.cwd()):
        grouped.setdefault(failure.test, []).append(failure)
    if not grouped:
        print(f"No failure Hypothesis found in {len(paths)} JUnit file(s): nothing to file.")
        return 0
    open_issues: dict[str, int] = {}
    if not args.dry_run:
        listed = json.loads(_gh("issue", "list", "--state", "open", "--limit", "500", "--json", "number,title"))
        open_issues = {issue["title"]: issue["number"] for issue in listed}
    for test, cases in grouped.items():
        title = TITLE.format(test=test)
        body = report(cases)
        number = open_issues.get(title)
        if args.dry_run:
            print(f"--- {title}\n{opening(test)}\n{body}")
        elif number is not None:
            _gh("issue", "comment", str(number), "--body-file", "-", body=body)
            print(f"Commented on #{number}: {title}")
        else:
            url = _gh("issue", "create", "--title", title, "--body-file", "-", body=opening(test) + "\n" + body)
            print(f"Opened {url.strip()}: {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Check that a release is what it says, and hand its version and notes to the workflow.

`.github/workflows/release.yml` runs this first. With `--tag` it refuses a
release whose parts disagree, before anything is built:

- the tag is `v` followed by the version in `pyproject.toml`;
- the tagged commit is on `origin/main`;
- `CHANGELOG.md` has a section for the version, and it is not marked unreleased.

Without `--tag` it only reads the version. `--notes PATH` writes the
version's section of the changelog to a file, which becomes the text of the
GitHub release.

Run it by hand with `uv run python tools/release_verify.py`.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def project_version(root: Path = ROOT) -> str:
    """The version written in `pyproject.toml`, the one place that holds it."""
    with (root / "pyproject.toml").open("rb") as handle:
        return str(tomllib.load(handle)["project"]["version"])


def is_prerelease(version: str) -> bool:
    """Whether a version is a pre-release: `0.2.0rc1`, `0.2.0a1`, `0.2.0.dev1`."""
    return re.fullmatch(r"\d+(\.\d+)*", version) is None


def changelog_section(version: str, changelog: str) -> tuple[str, str] | None:
    """The heading and the body of a version's section of the changelog, or None when there is none."""
    lines = changelog.splitlines()
    for start, line in enumerate(lines):
        if re.match(rf"## \[?{re.escape(version)}\]?(\s|$)", line):
            body: list[str] = []
            for following in lines[start + 1:]:
                if following.startswith("## "):
                    break
                body.append(following)
            return line, "\n".join(body).strip() + "\n"
    return None


def wrapped_lines(changelog: str) -> list[int]:
    """The 1-based numbers of the changelog's lines that continue the line before them.

    A GitHub release shows every newline of its text as a line break, so a
    paragraph or bullet wrapped over several lines shows broken mid-sentence.
    Each paragraph and each bullet is one line. A line continues the one
    before it when both hold text, neither is a heading, and it does not
    start a new bullet.
    """
    found = []
    lines = changelog.splitlines()
    for number, (before, line) in enumerate(zip(lines, lines[1:], strict=False), start=2):
        if (
            before.strip() and line.strip()
            and not before.startswith("#") and not line.startswith("#")
            and not line.startswith("- ")
        ):
            found.append(number)
    return found


def problems(tag: str, version: str, changelog: str, on_main: bool) -> list[str]:
    """What is wrong with releasing `version` under `tag`; empty when nothing is."""
    found = []
    if tag != f"v{version}":
        found.append(f"the tag is {tag}, and pyproject.toml says the version is {version}: the tag must be v{version}")
    if not on_main:
        found.append("the tagged commit is not on origin/main")
    section = changelog_section(version, changelog)
    if section is None:
        found.append(f"CHANGELOG.md has no section for {version}")
    elif "unreleased" in section[0].lower():
        found.append(f"CHANGELOG.md still marks {version} as unreleased")
    return found


def head_is_on_main(root: Path = ROOT) -> bool:
    """Whether the commit checked out is `origin/main` or an ancestor of it."""
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"], cwd=root, check=False
    )
    return result.returncode == 0


def main(argv: list[str] | None = None) -> int:
    """Run the check; 0 when the release may go on."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", help="the tag being released, such as v0.1.0")
    parser.add_argument("--notes", type=Path, help="write the version's changelog section to this file")
    args = parser.parse_args(argv)

    version = project_version()
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if args.tag is not None:
        found = problems(args.tag, version, changelog, head_is_on_main())
        if found:
            for problem in found:
                print(f"error: {problem}", file=sys.stderr)
            return 1
    if args.notes is not None:
        section = changelog_section(version, changelog)
        if section is None:
            print(f"error: CHANGELOG.md has no section for {version}", file=sys.stderr)
            return 1
        args.notes.write_text(section[1], encoding="utf-8")
    prerelease = "true" if is_prerelease(version) else "false"
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"version={version}\nprerelease={prerelease}\n")
    print(f"shaperules {version}" + (" (pre-release)" if prerelease == "true" else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

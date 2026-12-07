"""The release check refuses a release whose parts disagree."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import shaperules

ROOT = Path(__file__).resolve().parent.parent


def load() -> object:
    spec = importlib.util.spec_from_file_location("release_verify", ROOT / "tools" / "release_verify.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify = load()

CHANGELOG = """# Changelog

## 0.3.0 (unreleased)

Not out yet.

## 0.2.0 (2027-01-05)

Second.

- one thing

## 0.1.0 (2026-12-01)

First.
"""


def test_the_version_is_written_once() -> None:
    assert verify.project_version() == shaperules.__version__  # type: ignore[attr-defined]


def test_this_version_has_its_section_in_the_changelog() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    section = verify.changelog_section(shaperules.__version__, changelog)  # type: ignore[attr-defined]
    assert section is not None and section[1].strip()


def test_a_section_ends_at_the_next_version() -> None:
    heading, body = verify.changelog_section("0.2.0", CHANGELOG)  # type: ignore[attr-defined]
    assert heading == "## 0.2.0 (2027-01-05)"
    assert body == "Second.\n\n- one thing\n"
    assert verify.changelog_section("0.2", CHANGELOG) is None  # type: ignore[attr-defined]
    assert verify.changelog_section("9.9.9", CHANGELOG) is None  # type: ignore[attr-defined]


def test_what_stops_a_release() -> None:
    problems = verify.problems  # type: ignore[attr-defined]
    assert problems("v0.2.0", "0.2.0", CHANGELOG, on_main=True) == []
    assert "must be v0.2.0" in problems("v0.2.1", "0.2.0", CHANGELOG, on_main=True)[0]
    assert "must be v0.2.0" in problems("0.2.0", "0.2.0", CHANGELOG, on_main=True)[0]
    assert "not on origin/main" in problems("v0.2.0", "0.2.0", CHANGELOG, on_main=False)[0]
    assert "unreleased" in problems("v0.3.0", "0.3.0", CHANGELOG, on_main=True)[0]
    assert "no section" in problems("v0.4.0", "0.4.0", CHANGELOG, on_main=True)[0]


def test_prereleases() -> None:
    is_prerelease = verify.is_prerelease  # type: ignore[attr-defined]
    assert not is_prerelease("0.1.0") and not is_prerelease("1.2")
    assert is_prerelease("0.2.0rc1") and is_prerelease("0.2.0a1") and is_prerelease("0.2.0.dev1")


def test_the_changelog_is_not_wrapped() -> None:
    # A GitHub release shows each newline of its notes as a line break.
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    found = verify.wrapped_lines(changelog)  # type: ignore[attr-defined]
    assert not found, f"CHANGELOG.md lines {found} continue the line before; put each paragraph and bullet on one line"


def test_a_wrapped_line_is_found() -> None:
    wrapped_lines = verify.wrapped_lines  # type: ignore[attr-defined]
    assert wrapped_lines("## 1.0\n\n### Added\n\n- one\n- two\n\nA paragraph.\n") == []
    assert wrapped_lines("## 1.0\n\n- one, wrapped\n  over two lines\n- two\n") == [4]
    assert wrapped_lines("A paragraph\nwrapped.\n") == [2]

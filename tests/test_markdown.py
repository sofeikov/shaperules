"""Every Markdown file is written one line per paragraph and per bullet, never wrapped."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load() -> object:
    spec = importlib.util.spec_from_file_location("markdown_lines", ROOT / "tools" / "markdown_lines.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


markdown = load()
FILES = sorted(
    path.relative_to(ROOT)
    for path in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / ".github").rglob("*.md")]
)


@pytest.mark.parametrize("name", [str(path) for path in FILES])
def test_no_line_is_wrapped(name: str) -> None:
    found = markdown.wrapped_lines((ROOT / name).read_text())  # type: ignore[attr-defined]
    assert not found, (
        f"{name} lines {found} continue the line before; write each paragraph and bullet on one line"
        f" (python tools/markdown_lines.py {name} joins them)"
    )


def test_the_files_are_found() -> None:
    assert Path("README.md") in FILES and Path("CHANGELOG.md") in FILES
    assert Path("docs/index.md") in FILES and Path("docs/internals/design.md") in FILES


def test_a_wrapped_line_is_found() -> None:
    wrapped_lines = markdown.wrapped_lines  # type: ignore[attr-defined]
    assert wrapped_lines("A paragraph\nwrapped.\n") == [2]
    assert wrapped_lines("- one, wrapped\n  over two lines\n- two\n") == [2]
    assert wrapped_lines("1. one\n   - nested\n     wrapped\n") == [3]
    # A quote over two lines, and a number other than 1 after text, which CommonMark reads as text.
    assert wrapped_lines("> A quote\n> wrapped.\n") == [2]
    assert wrapped_lines("It fails when n is\n0. Next.\n") == [2]
    # A block of HTML ends at the blank line, and a tag inside a line starts none.
    assert wrapped_lines('<p align="center">\n  <b>A</b>\n</p>\n\nA paragraph\nwrapped.\n') == [6]
    assert wrapped_lines("<code>f</code> is a rule\nwrapped.\n") == [2]


def test_what_is_not_a_wrapped_line() -> None:
    wrapped_lines = markdown.wrapped_lines  # type: ignore[attr-defined]
    assert wrapped_lines("# Title\nA paragraph.\n\n## Part\n- one\n- two\n  - nested\n3. three\n") == []
    assert wrapped_lines("| a | b |\n|---|---|\n| 1 | 2 |\n") == []
    assert wrapped_lines("Text:\n```python\n>>> f(1,\n...   2)\nlong\noutput\n```\nAfter.\n") == []
    assert wrapped_lines("::: shaperules.dims\n    options:\n      members: true\n") == []
    assert wrapped_lines("---\ntitle: A\ndescription: B\n---\n\nText.\n") == []
    assert wrapped_lines("Heading\n-------\nText.\n\n---\nMore.\n") == []
    assert wrapped_lines("See [a].\n[a]: https://example.com\n> quoted\n>\n> more\n") == []
    assert wrapped_lines("> A quote:\n> - an item\n> - another\n") == []
    assert wrapped_lines("Steps:\n1. one\n2. two\n") == []
    assert wrapped_lines('<p align="center">\n  <b>A</b><br>\n  B\n</p>\n\nText.\n') == []
    assert wrapped_lines("<details>\n<summary>Title</summary>\n\nText.\n\n</details>\n") == []
    assert wrapped_lines('<div class="hero" markdown>\n\n# Title\n\n</div>\n') == []


def test_unwrap_joins_what_is_wrapped() -> None:
    unwrap = markdown.unwrap  # type: ignore[attr-defined]
    wrapped = "A paragraph\nwrapped\n  over three.\n\n- one\n  two\n"
    assert unwrap(wrapped) == "A paragraph wrapped over three.\n\n- one two\n"
    assert unwrap("> A quote\n> wrapped\n> over three.\n") == "> A quote wrapped over three.\n"
    text = "```\nkeep\nthese\n```\n"
    assert unwrap(text) == text
    nested = "````markdown\n```python\na\nb\n```\nstill\ninside\n````\nA paragraph\nwrapped.\n"
    assert unwrap(nested) == "````markdown\n```python\na\nb\n```\nstill\ninside\n````\nA paragraph wrapped.\n"


def test_fenced_code_blocks_follow_commonmark_rules() -> None:
    wrapped_lines = markdown.wrapped_lines  # type: ignore[attr-defined]
    # A 4-backtick outer fence holds a 3-backtick inner fence; wrapping after the close is still caught.
    nested = "````markdown\n```python\nline one\nline two\n```\nstill in\nouter fence\n````\nAfter\nwrapped.\n"
    assert wrapped_lines(nested) == [10]
    # A backtick fence does not close on tildes, and a tilde fence does not close on backticks.
    assert wrapped_lines("```\n~~~\nstill\nin fence\n```\nAfter\nwrapped.\n") == [7]
    assert wrapped_lines("~~~\n```\nstill\nin fence\n~~~\nAfter\nwrapped.\n") == [7]
    # A fence line with trailing text does not close the block, but trailing spaces/tabs do.
    assert wrapped_lines("```\n``` not a close\nstill\nin fence\n```\nAfter\nwrapped.\n") == [7]
    assert wrapped_lines("```\ncode\n```  \t\nAfter\nwrapped.\n") == [5]
    # A 4-space indented fence line does not close a top-level fence.
    assert wrapped_lines("```\n    ```\nstill\nin fence\n```\nAfter\nwrapped.\n") == [7]
    # A backtick fence line whose info string contains a backtick does not open a fence.
    assert wrapped_lines("```code`here\nwrapped.\n") == [2]

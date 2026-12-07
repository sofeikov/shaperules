"""Markdown in this repository is written one line per paragraph and per bullet, never wrapped.

`wrapped_lines(text)` finds the lines that continue the line before them, and `unwrap(text)` joins them.
`tests/test_markdown.py` holds every Markdown file to it.

A line continues the one before it when both hold text and neither starts a block of its own: a heading, a
table row, a fence, a list item, a quote, a link definition, a thematic break or heading underline, or a `:::`
directive of mkdocstrings and the indented options under it. Fenced code and YAML front matter are left as they
are, so doctest sessions and their output keep their lines.

Run `python tools/markdown_lines.py FILE...` to unwrap files in place.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s")
_LINK_DEFINITION = re.compile(r"^\s*\[[^\]]+\]:\s")
_RULE = re.compile(r"^\s*([-=*_])\1{2,}\s*$")  # a thematic break, or the underline of a heading


def _starts_block(line: str) -> bool:
    """Whether a line starts a block of its own instead of continuing a paragraph."""
    stripped = line.lstrip()
    return (
        stripped.startswith(("#", "|", "```", "~~~", ">", ":::"))
        or bool(_LIST_ITEM.match(line))
        or bool(_LINK_DEFINITION.match(line))
        or bool(_RULE.match(line))
    )


def _ends_paragraph(line: str) -> bool:
    """Whether nothing can continue a line: a heading, a table row, a fence, a link definition, a directive."""
    stripped = line.lstrip()
    return (
        stripped.startswith(("#", "|", ":::", "```", "~~~"))
        or bool(_LINK_DEFINITION.match(line))
        or bool(_RULE.match(line))
    )


def _continuations(lines: list[str]) -> list[bool]:
    """For each line, whether it continues the line before it."""
    # YAML front matter, between two `---` lines at the top, is left as it is.
    front = 0
    if lines and lines[0].strip() == "---":
        front = next((i + 1 for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
    out = [False] * front
    lines = lines[front:]
    fenced = False
    directive = False  # inside a `:::` directive and its options, up to a blank line
    before = ""
    for line in lines:
        stripped = line.lstrip()
        if not line.strip():
            directive = False
        if stripped.startswith(("```", "~~~")):
            fenced = not fenced
            out.append(False)
        elif fenced:
            out.append(False)
        else:
            if stripped.startswith(":::"):
                directive = True
            out.append(
                not directive
                and bool(before.strip())
                and bool(line.strip())
                and not _ends_paragraph(before)
                and not _starts_block(line)
            )
        before = line
    return out


def wrapped_lines(text: str) -> list[int]:
    """The 1-based numbers of the lines that continue the line before them."""
    return [number for number, wrapped in enumerate(_continuations(text.split("\n")), start=1) if wrapped]


def unwrap(text: str) -> str:
    """The text with each wrapped line joined to the one before it by a space."""
    lines = text.split("\n")
    out: list[str] = []
    for line, wrapped in zip(lines, _continuations(lines), strict=True):
        if wrapped:
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
    return "\n".join(out)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        text = path.read_text()
        joined = unwrap(text)
        if joined != text:
            path.write_text(joined)
            print(f"unwrapped {path}")

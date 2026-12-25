"""Markdown in this repository is written one line per paragraph and per bullet, never wrapped.

`wrapped_lines(text)` finds the lines that continue the line before them, and `unwrap(text)` joins them.
`tests/test_markdown.py` holds every Markdown file to it.

A line continues the one before it when both hold text and neither starts a block of its own: a heading, a
table row, a fence, a list item, a quote, a link definition, a thematic break or heading underline, or a `:::`
directive of mkdocstrings and the indented options under it. Fenced code and YAML front matter are left as they
are, so doctest sessions and their output keep their lines. So is a block of HTML: from a line that starts with
a block-level tag, such as `<p align="center">`, `<details>` or `</div>`, to the next blank line, as CommonMark
reads it. Two lines of one quote continue in the same way,
read after their `>`. A numbered line other than `1.` right after the text of a paragraph continues it, as
CommonMark reads it: such a line cannot start a list there.

Run `python tools/markdown_lines.py FILE...` to unwrap files in place.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s")
_NUMBERED = re.compile(r"^\s*(\d+)[.)]\s")
_QUOTE = re.compile(r"^\s*>\s?")
_LINK_DEFINITION = re.compile(r"^\s*\[[^\]]+\]:\s")
_RULE = re.compile(r"^\s*([-=*_])\1{2,}\s*$")  # a thematic break, or the underline of a heading
_FENCE_OPEN = re.compile(r"^( *)(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE = re.compile(r"^( *)(`{3,}|~{3,})[ \t]*$")
# The tags that start a block of HTML and can interrupt a paragraph (CommonMark's kind 6), and the raw-text ones.
_HTML_BLOCK = re.compile(
    r"^ {0,3}</?(?:address|article|aside|blockquote|center|dd|details|dialog|div|dl|dt|figcaption|figure|footer|form"
    r"|h[1-6]|header|hr|li|main|nav|ol|p|pre|script|section|style|summary|table|tbody|td|tfoot|th|thead|tr|ul)"
    r"(?:[\s/>]|$)",
    re.IGNORECASE,
)


def _opening_fence(line: str) -> tuple[str, int, int] | None:
    """The fence character, length and indent if `line` opens a fenced code block, else None.

    Follows CommonMark's rule that a backtick fence's info string cannot contain backticks.
    Leading spaces of any width are allowed so MkDocs tab and list fences (4+ spaces) stay intact.
    """
    found = _FENCE_OPEN.match(line)
    if not found:
        return None
    leading, marker, info = found.groups()
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker), len(leading)


def _closes_fence(line: str, fence: tuple[str, int, int]) -> bool:
    """Whether `line` closes the fenced code block opened by `fence`."""
    found = _FENCE_CLOSE.match(line)
    if not found:
        return False
    leading, marker = found.groups()
    char, length, indent = fence
    max_indent = 3 if indent <= 3 else indent + 3
    return marker[0] == char and len(marker) >= length and len(leading) <= max_indent


def _starts_block(line: str) -> bool:
    """Whether a line starts a block of its own instead of continuing a paragraph."""
    stripped = line.lstrip()
    return (
        stripped.startswith(("#", "|", ">", ":::"))
        or _opening_fence(line) is not None
        or bool(_LIST_ITEM.match(line))
        or bool(_LINK_DEFINITION.match(line))
        or bool(_RULE.match(line))
    )


def _ends_paragraph(line: str) -> bool:
    """Whether nothing can continue a line: a heading, a table row, a fence, a link definition, a directive."""
    stripped = line.lstrip()
    return (
        stripped.startswith(("#", "|", ":::"))
        or _opening_fence(line) is not None
        or bool(_LINK_DEFINITION.match(line))
        or bool(_RULE.match(line))
    )


def _quoted(line: str) -> str | None:
    """The text of a quote line after its `>`, or None for a line that is not one."""
    found = _QUOTE.match(line)
    return line[found.end():] if found else None


def _continues(before: str, line: str) -> bool:
    """Whether `line` continues `before`, both outside fences and directives."""
    if not before.strip() or not line.strip() or _ends_paragraph(before):
        return False
    inner, outer = _quoted(line), _quoted(before)
    if inner is not None and outer is not None:
        return _continues(outer, inner)
    if inner is not None or outer is not None:
        return False
    numbered = _NUMBERED.match(line)
    if numbered and int(numbered.group(1)) != 1 and not _starts_block(before) and not before.startswith(" "):
        return True
    return not _starts_block(line)


def _continuations(lines: list[str]) -> list[bool]:
    """For each line, whether it continues the line before it."""
    # YAML front matter, between two `---` lines at the top, is left as it is.
    front = 0
    if lines and lines[0].strip() == "---":
        front = next((i + 1 for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
    out = [False] * front
    lines = lines[front:]
    fence: tuple[str, int, int] | None = None
    directive = False  # inside a `:::` directive and its options, up to a blank line
    html = False  # inside a block of HTML, up to a blank line
    before = ""
    for line in lines:
        stripped = line.lstrip()
        if not line.strip():
            directive = html = False
        if fence is not None:
            if _closes_fence(line, fence):
                fence = None
            out.append(False)
        elif (opened := _opening_fence(line)) is not None:
            fence = opened
            out.append(False)
        else:
            if stripped.startswith(":::"):
                directive = True
            if _HTML_BLOCK.match(line):
                html = True
            out.append(not directive and not html and _continues(before, line))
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
            quoted = _quoted(line)
            out[-1] = out[-1].rstrip() + " " + (line if quoted is None else quoted).strip()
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

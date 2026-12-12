"""Hooks of the documentation build, named by `hooks:` in `mkdocs.yml`.

They do four things, under `mkdocs build` and `mkdocs serve` alike:

- put `src/shaperules` in the site as `assets/shaperules.zip`, which the live examples unpack
  into Pyodide, so that the Python a page runs in the browser is the source at this commit and
  not the release on PyPI (the docs workflow builds on a change to this file or to `src`);
- show every example that starts with `>>>` as a console session (`pycon`), with prompts, input
  and output told apart, and colour the `Known`, `Refused` and `Unknown` of its output;
- fill in what a page shows before Python has loaded, from the source: the rules, presets and
  answers of the "Ask a rule" widget (`<!-- sr:ask-data -->`) and the table of one question
  asked of four libraries (`<!-- sr:compare -->`);
- replace the counts a page quotes, written `{sr:rules}`, `{sr:jax}`, `{sr:torch}`, `{sr:mlx}`
  and `{sr:examples}`, with the numbers counted now.

The Python side of the live examples is `docs/javascripts/sr_live.py`: the browser runs that
file, and this one imports it, so a page and its widget cannot disagree.
"""
from __future__ import annotations

import doctest
import importlib.util
import io
import json
import re
import sys
import tomllib
import zipfile
from html import escape
from pathlib import Path
from types import ModuleType
from typing import Any

from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src"
ARCHIVE = "assets/shaperules.zip"

# A fence of Python whose first line is a prompt.
CONSOLE = re.compile(r"^([ \t]*)(`{3,})python([^\n`]*)\n(?=[ \t]*>>> )", re.MULTILINE)
OUTPUT = re.compile(r'(<span class="go">)(.*?)(</span>)', re.DOTALL)
ANSWER = re.compile(r"\b(Known|Refused|Unknown)\(")
COUNT = re.compile(r"\{sr:(\w+)\}")

_live: ModuleType | None = None


def live() -> ModuleType:
    """`docs/javascripts/sr_live.py`, imported with `src` on the path."""
    global _live
    if _live is None:
        if str(SOURCE) not in sys.path:
            sys.path.insert(0, str(SOURCE))
        spec = importlib.util.spec_from_file_location("sr_live", ROOT / "docs" / "javascripts" / "sr_live.py")
        assert spec is not None and spec.loader is not None
        _live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_live)
    return _live


def archive() -> bytes:
    """`src/shaperules` as a zip: the same bytes for the same source, whenever it is built.

    It holds the package and the one file of metadata that `shaperules.__version__` reads, so
    that unpacking it into a `site-packages` is enough to import it.
    """
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    members = {
        path.relative_to(SOURCE).as_posix(): path.read_bytes()
        for path in sorted((SOURCE / "shaperules").rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    metadata = f"Metadata-Version: 2.1\nName: shaperules\nVersion: {version}\n"
    members[f"shaperules-{version}.dist-info/METADATA"] = metadata.encode()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as out:
        for name, content in members.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            out.writestr(info, content)
    return data.getvalue()


def counts(docs: Path) -> dict[str, str]:
    """The numbers a page may quote."""
    sr = live().sr
    parser = doctest.DocTestParser()
    examples = sum(len(parser.get_examples(page.read_text())) for page in docs.rglob("*.md"))
    return {
        "rules": str(len(sr.library("numpy").held)),
        "jax": str(len(sr.library("jax").held)),
        "torch": str(len(sr.library("torch").held)),
        "mlx": str(len(sr.library("mlx").held)),
        "examples": f"{examples:,}",
    }


def cell(answer: dict[str, Any]) -> str:
    """One answer of the comparison table."""
    kind = answer["kind"]
    if kind == "known":
        text, title = answer["value"], "Known"
    elif kind == "refused":
        text, title = f"raises {answer['raises']}", answer["message"]
    else:
        text, title = "Unknown", answer["reason"]
    return f'<td><span class="sr-pill sr-{kind}" title="{escape(title)}">{escape(text)}</span></td>'


def comparison() -> str:
    """The table of one question asked of four libraries."""
    module = live()
    head = "".join(f"<th>{escape(name)}</th>" for name, _, _ in module.LIBRARIES)
    rows = []
    for row in module.compare():
        differ = len({json.dumps(answer, sort_keys=True) for answer in row["answers"]}) > 1
        cells = "".join(cell(answer) for answer in row["answers"])
        mark = ' class="sr-compare__differs"' if differ else ""
        rows.append(f"<tr{mark}><td><code>{escape(row['call'])}</code></td>{cells}</tr>")
    return (
        '<div class="sr-compare"><table><thead><tr><th>The question</th>'
        f"{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def ask_data() -> str:
    """The widget's rules, presets and their answers, as JSON the page carries."""
    data = json.dumps(live().widget(), separators=(",", ":")).replace("</", "<\\/")
    return f'<script type="application/json" id="sr-ask-data">{data}</script>'


def on_files(files: Any, config: Any) -> Any:
    files.append(File.generated(config, ARCHIVE, content=archive()))
    return files


def on_page_markdown(markdown: str, page: Any, config: Any, files: Any) -> str:
    markdown = CONSOLE.sub(r"\1\2pycon\3\n", markdown)
    if "<!-- sr:compare -->" in markdown:
        markdown = markdown.replace("<!-- sr:compare -->", comparison())
    if "<!-- sr:ask-data -->" in markdown:
        markdown = markdown.replace("<!-- sr:ask-data -->", ask_data())
    if COUNT.search(markdown):
        known = counts(Path(config["docs_dir"]))
        markdown = COUNT.sub(lambda found: known.get(found.group(1), found.group(0)), markdown)
    return markdown


def on_page_content(html: str, page: Any, config: Any, files: Any) -> str:
    def word(found: re.Match[str]) -> str:
        return f'<span class="sr-out sr-out--{found.group(1).lower()}">{found.group(1)}</span>('

    return OUTPUT.sub(lambda line: line.group(1) + ANSWER.sub(word, line.group(2)) + line.group(3), html)

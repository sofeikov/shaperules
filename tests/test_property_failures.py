"""How property-test failures travel (#219): the shared example database of `conftest.py`, and the filing tool."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import pytest
from hypothesis.database import DirectoryBasedExampleDatabase, MultiplexedDatabase

from . import conftest

ROOT = Path(__file__).resolve().parent.parent


def load() -> Any:
    name = "file_property_failures"
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


tool = load()


# --- the shared example database ---------------------------------------------------------------------------


def _repository(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A main checkout with two worktrees, laid out as git lays them out."""
    main = tmp_path / "repo"
    common = main / ".git"
    (common / "worktrees").mkdir(parents=True)
    trees = []
    for name in ("one", "two"):
        tree = main / ".claude" / "worktrees" / name
        tree.mkdir(parents=True)
        (common / "worktrees" / name).mkdir()
        (common / "worktrees" / name / "gitdir").write_text(f"{tree / '.git'}\n")
        (tree / ".git").write_text(f"gitdir: {common / 'worktrees' / name}\n")
        trees.append(tree)
    return main, trees[0], trees[1]


def test_every_checkout_is_found_from_any_of_them(tmp_path: Path) -> None:
    main, one, two = _repository(tmp_path)
    assert conftest._checkouts(main) == [main, one, two]
    assert conftest._checkouts(one) == [main, one, two]
    assert conftest._checkouts(tmp_path) == [tmp_path]


def test_a_failure_another_checkout_saved_replays_here_and_is_never_deleted_there(tmp_path: Path) -> None:
    main, one, two = _repository(tmp_path)
    found = DirectoryBasedExampleDatabase(two / conftest._EXAMPLES)
    found.save(b"key", b"failing")
    database, others = conftest._shared_database(one)
    assert isinstance(database, MultiplexedDatabase)
    assert others == 1  # the main checkout has no database yet, so it is left out
    assert set(database.fetch(b"key")) == {b"failing"}
    # A replay that passes here deletes it from this checkout only.
    database.delete(b"key", b"failing")
    assert set(found.fetch(b"key")) == {b"failing"}
    # What fails here is kept here, not written into the other checkout.
    database.save(b"key", b"mine")
    assert set(DirectoryBasedExampleDatabase(one / conftest._EXAMPLES).fetch(b"key")) == {b"mine"}
    assert set(found.fetch(b"key")) == {b"failing"}


def test_a_lone_checkout_has_its_own_database(tmp_path: Path) -> None:
    database, others = conftest._shared_database(tmp_path)
    assert isinstance(database, DirectoryBasedExampleDatabase)
    assert others == 0


# --- the filing tool ---------------------------------------------------------------------------------------

FAILING = (
    "assert 5 < 5\n"
    "Failing test case: test_index(\n"
    "    shape=('m+1',),\n"
    "    m=1,\n"
    ")\n"
    "\n"
    "You can reproduce this test case by temporarily adding @reproduce_failure('6.170.32', b'AEEF')"
    " as a decorator on your test function"
)

JUNIT = f"""<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
<testcase classname="tests.test_facts" name="test_index" time="0.1">
  <failure message={quoteattr(FAILING)}>traceback</failure>
</testcase>
<testcase classname="tests.test_facts" name="test_slice[1]" time="0.1">
  <failure message="assert x">E   Falsifying example: test_slice(k=1, n=0)</failure>
</testcase>
<testcase classname="tests.test_facts" name="test_slice[2]" time="0.1">
  <failure message="assert y">E   Falsifying example: test_slice(k=2, n=0)</failure>
</testcase>
<testcase classname="tests.test_facts" name="test_plain" time="0.1">
  <failure message="assert 1 == 2">not Hypothesis's</failure>
</testcase>
<testcase classname="tests.test_facts" name="test_passes" time="0.1"/>
</testsuite></testsuites>
"""


def test_failures_keeps_only_what_hypothesis_found_and_names_the_test(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(JUNIT)
    found = tool.failures([path], ROOT)
    assert [(f.test, f.case) for f in found] == [
        ("tests/test_facts.py::test_index", ""),
        ("tests/test_facts.py::test_slice", "1"),
        ("tests/test_facts.py::test_slice", "2"),
    ]
    assert found[0].message == FAILING
    assert "Falsifying example: test_slice(k=2" in found[2].message


def test_the_same_failure_from_several_jobs_is_reported_once(tmp_path: Path) -> None:
    paths = []
    for job in ("a", "b"):
        path = tmp_path / f"{job}.xml"
        path.write_text(JUNIT)
        paths.append(path)
    index = [f for f in tool.failures(paths, ROOT) if f.test.endswith("test_index")]
    assert len(index) == 2
    body = tool.report(index)
    assert body.count("@reproduce_failure") == 1
    assert "```\nassert 5 < 5" in body


def test_dry_run_prints_one_issue_per_test_and_files_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(JUNIT)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(tool, "_gh", lambda *args, **kwargs: pytest.fail("dry run called gh"))
    assert tool.main(["--dry-run", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.count("--- Property test fails: ") == 2
    assert "--- Property test fails: tests/test_facts.py::test_slice" in out
    assert "Parameters `[2]`:" in out


def test_files_a_new_issue_or_comments_on_the_open_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(JUNIT)
    monkeypatch.chdir(ROOT)
    calls: list[tuple[str, ...]] = []

    def gh(*args: str, body: str | None = None) -> str:
        calls.append(args)
        if args[:2] == ("issue", "list"):
            return '[{"number": 7, "title": "Property test fails: tests/test_facts.py::test_slice"}]'
        return "https://github.com/o/r/issues/8\n"

    monkeypatch.setattr(tool, "_gh", gh)
    assert tool.main([str(path)]) == 0
    assert calls[1][:2] == ("issue", "create")
    assert "Property test fails: tests/test_facts.py::test_index" in calls[1]
    assert calls[2][:3] == ("issue", "comment", "7")


def test_no_junit_or_no_failure_files_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool, "_gh", lambda *args, **kwargs: pytest.fail("called gh"))
    assert tool.main([str(tmp_path / "missing.xml")]) == 0

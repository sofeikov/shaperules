"""The golden capture: every public rule's full answer, as recorded in `tests/golden/`.

`tools/golden.py` runs each rule over fixed grids of calls and records the
answer, its refusal's fields, its doubts, its partial reading and its
cases. This test runs them again and compares, one group of calls per test
so that the groups run in parallel. A restructuring of the rules must leave
every line as it was; a change that is meant must write the file again.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_tool() -> Any:
    spec = importlib.util.spec_from_file_location("golden", ROOT / "tools" / "golden.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["golden"] = module
    spec.loader.exec_module(module)
    return module


golden = load_tool()
HELD: dict[str, list[str]] = golden.load()


def test_the_groups_are_the_recorded_groups() -> None:
    assert sorted(golden.GROUPS) == sorted(HELD), f"the groups changed; if that is meant, run `{golden.REGENERATE}`"


@pytest.mark.parametrize("group", sorted(golden.GROUPS))
def test_every_answer_is_as_recorded(group: str) -> None:
    got = golden.capture(group)
    held = HELD.get(group, [])
    if [answer for _, answer in got] != held:
        found = golden.differences(group, held, got)
        pytest.fail(
            "calls answer differently from the golden capture; the first:\n"
            + "\n".join(found)
            + f"\nIf the change is meant, run `{golden.REGENERATE}` and commit tests/golden/.",
            pytrace=False,
        )

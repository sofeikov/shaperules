"""Pytest hooks: the Hypothesis profile of a run, and sharding collected tests across CI runners.

The profile is loaded here, before any test module makes its `settings(...)`,
so every property test takes its database and randomness from it (#219):

- On CI, by default, Hypothesis's own `ci` profile: the same draws on every
  run (`derandomize`), seeded by the test's source, and no database. A pull
  request's red is then its own change.
- `SHAPERULES_HYPOTHESIS=explore` (pushes to main, the nightly job): new
  draws on every run, the `@reproduce_failure` line printed, and the
  database at `SHAPERULES_HYPOTHESIS_DATABASE` if that is set.
- Locally, by default: this checkout's `.hypothesis/examples`, plus every
  other worktree's and the main checkout's read-only. A failure one worktree
  found replays in all of them, and a passing replay deletes nothing of theirs.
- `SHAPERULES_HYPOTHESIS=alone`: this checkout's database only.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hypothesis import settings
from hypothesis.database import (
    DirectoryBasedExampleDatabase,
    ExampleDatabase,
    MultiplexedDatabase,
    ReadOnlyDatabase,
)

_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLES = Path(".hypothesis") / "examples"


def _checkouts(root: Path) -> list[Path]:
    """The main checkout and every worktree of the repository `root` belongs to, `root` included."""
    dot_git = root / ".git"
    if dot_git.is_file():
        # A worktree: `gitdir: <common>/worktrees/<name>`.
        text = dot_git.read_text().strip()
        if not text.startswith("gitdir:"):
            return [root]
        common = Path(text.removeprefix("gitdir:").strip())
        if not common.is_absolute():
            common = (root / common).resolve()
        common = common.parent.parent
    elif dot_git.is_dir():
        common = dot_git
    else:
        return [root]
    found = [common.parent] if common.name == ".git" else []
    worktrees = common / "worktrees"
    if worktrees.is_dir():
        for entry in sorted(worktrees.iterdir()):
            gitdir = entry / "gitdir"
            if gitdir.is_file():
                found.append(Path(gitdir.read_text().strip()).parent)
    return found


def _shared_database(root: Path) -> tuple[ExampleDatabase, int]:
    """This checkout's examples, written; every other checkout's that exist, read only; and how many others."""
    own = DirectoryBasedExampleDatabase(root / _EXAMPLES)
    others = [
        ReadOnlyDatabase(DirectoryBasedExampleDatabase(checkout / _EXAMPLES))
        for checkout in _checkouts(root)
        if checkout.resolve() != root and (checkout / _EXAMPLES).is_dir()
    ]
    return (MultiplexedDatabase(own, *others) if others else own), len(others)


def _on_ci() -> bool:
    return "CI" in os.environ or os.environ.get("GITHUB_ACTIONS") == "true"


def _load_profile() -> str:
    mode = os.environ.get("SHAPERULES_HYPOTHESIS", "")
    if mode == "explore":
        path = os.environ.get("SHAPERULES_HYPOTHESIS_DATABASE")
        settings.register_profile(
            "shaperules-explore",
            parent=settings.get_profile("ci"),
            derandomize=False,
            database=DirectoryBasedExampleDatabase(path) if path else None,
        )
        settings.load_profile("shaperules-explore")
        return f"explore, new draws, database {path or 'none'}"
    if mode == "alone":
        settings.register_profile("shaperules-alone", database=DirectoryBasedExampleDatabase(_ROOT / _EXAMPLES))
        settings.load_profile("shaperules-alone")
        return "alone, this checkout's database"
    if mode:
        raise ValueError(f"SHAPERULES_HYPOTHESIS must be 'explore' or 'alone', got {mode!r}")
    if _on_ci():
        return "Hypothesis's ci profile, the same draws every run"
    database, others = _shared_database(_ROOT)
    settings.register_profile("shaperules-shared", database=database)
    settings.load_profile("shaperules-shared")
    return f"this checkout's database, and {others} other checkouts' read only"


_PROFILE = _load_profile()


def pytest_report_header() -> str:
    return f"shaperules hypothesis: {_PROFILE}"


def _group_key(item: Any) -> str:
    marker = item.get_closest_marker("xdist_group")
    if marker is not None:
        if marker.args:
            return f"group:{marker.args[0]}"
        if "name" in marker.kwargs:
            return f"group:{marker.kwargs['name']}"
    return f"node:{item.nodeid}"


def pytest_collection_modifyitems(items: list[Any]) -> None:
    """Keep one deterministic shard of collected items when `SHAPERULES_SHARD=index/total` is set.

    Items sharing an `xdist_group` marker stay together on the same shard so
    that tests which compile the same JAX programs (such as a ufunc and its
    operator) still run in one worker and share its in-process cache. Groups
    are dealt round-robin in collection order, which balances the heaviest
    groups evenly across shards while running every item in the union once.
    """
    spec = os.environ.get("SHAPERULES_SHARD")
    if not spec:
        return
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"SHAPERULES_SHARD must be 'index/total', got {spec!r}")
    index, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= index < total):
        raise ValueError(f"SHAPERULES_SHARD out of range: {spec!r}")
    if total == 1:
        return
    groups: dict[str, int] = {}
    kept = []
    for item in items:
        key = _group_key(item)
        group_id = groups.setdefault(key, len(groups))
        if group_id % total == index:
            kept.append(item)
    items[:] = kept

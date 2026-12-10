"""Pytest hooks for sharding collected tests across CI runners without splitting xdist groups."""
from __future__ import annotations

import os
from typing import Any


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

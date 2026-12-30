"""A fork while another thread holds a cache lock must not deadlock (#467)."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

_FORK = """
import multiprocessing
import signal
import sys
import threading

import shaperules as sr
from shaperules import _dialect, cases

if sys.argv[1] == "cases":
    module, name = cases, "_negated_lock"
    condition = cases.compare("cached_size", "==", 1)
    cached = cases.negate(condition)

    def check():
        assert cases.negate(condition) is cached
        assert sr.broadcast(("p",), ("q",)).cases is not None
else:
    module, name = _dialect, "_LIBRARY_LOCK"
    cached = sr.library("numpy", max_axes=17)

    def check():
        assert sr.library("numpy", max_axes=17) is cached
        assert sr.library("numpy", max_axes=19) is sr.library("numpy", max_axes=19)

lock = getattr(module, name)
held, release = threading.Event(), threading.Event()


def hold():
    with lock:
        held.set()
        release.wait(20)


def child_check():
    # Bound the child even if its parent is stopped unexpectedly.
    signal.alarm(8)
    check()
    signal.alarm(0)


thread = threading.Thread(target=hold)
thread.start()
child = multiprocessing.get_context("fork").Process(target=child_check)
try:
    assert held.wait(5), "the second thread did not acquire the lock"
    child.start()
    child.join(8)
    assert child.exitcode == 0, f"child did not finish successfully: {child.exitcode}"
    # The child must not change the parent's lock or release it on our behalf.
    assert getattr(module, name) is lock and lock.locked()
finally:
    if child.pid is not None:
        if child.is_alive():
            child.kill()
        child.join()
        child.close()
    release.set()
    thread.join(5)
    assert not thread.is_alive()
# The parent's cached answers still work once the second thread releases its lock.
check()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
@pytest.mark.parametrize("cache", ["cases", "dialect"])
def test_a_fork_does_not_inherit_a_held_cache_lock(cache: str) -> None:
    done = subprocess.run([sys.executable, "-c", _FORK, cache], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr

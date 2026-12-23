# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HangWatchdog."""

import threading
from types import SimpleNamespace

import pytest

from vllm.v1.kv_offload import hang_watchdog
from vllm.v1.kv_offload.hang_watchdog import HangWatchdog

_TIMEOUT_S = 10.0


class _Clock:
    """A clock the test moves by hand."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.now = 1000.0
        monkeypatch.setattr(
            hang_watchdog, "time", SimpleNamespace(monotonic=lambda: self.now)
        )

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    return _Clock(monkeypatch)


def test_outstanding_work_that_completes_nothing_stalls(clock: _Clock):
    watchdog = HangWatchdog("test storage", _TIMEOUT_S)
    watchdog.observe_drain("jobs", completed=0, outstanding=2)
    clock.advance(_TIMEOUT_S - 1)
    watchdog.observe_drain("jobs", completed=0, outstanding=2)
    assert not watchdog.stalled

    clock.advance(1)
    watchdog.observe_drain("jobs", completed=0, outstanding=2)
    assert watchdog.stalled


def test_idle_storage_never_stalls(clock: _Clock):
    watchdog = HangWatchdog("test storage", _TIMEOUT_S)
    watchdog.observe_drain("jobs", completed=0, outstanding=0)
    clock.advance(10 * _TIMEOUT_S)
    watchdog.observe_drain("jobs", completed=0, outstanding=0)
    assert not watchdog.stalled

    # The clock starts at the first drain that sees outstanding work, not at
    # the last idle one.
    watchdog.observe_drain("jobs", completed=0, outstanding=1)
    assert not watchdog.stalled


def test_completed_work_restarts_the_clock(clock: _Clock):
    watchdog = HangWatchdog("test storage", _TIMEOUT_S)
    watchdog.observe_drain("jobs", completed=0, outstanding=2)
    clock.advance(_TIMEOUT_S - 1)
    watchdog.observe_drain("jobs", completed=1, outstanding=1)
    clock.advance(_TIMEOUT_S - 1)
    watchdog.observe_drain("jobs", completed=0, outstanding=1)
    assert not watchdog.stalled

    clock.advance(1)
    watchdog.observe_drain("jobs", completed=0, outstanding=1)
    assert watchdog.stalled


def test_each_source_has_its_own_clock(clock: _Clock):
    """An idle or busy component must not hide another one's stall."""
    watchdog = HangWatchdog("test storage", _TIMEOUT_S)
    watchdog.observe_drain("jobs", completed=0, outstanding=1)
    clock.advance(_TIMEOUT_S)
    watchdog.observe_drain("lookups", completed=0, outstanding=0)
    watchdog.observe_drain("lookups", completed=3, outstanding=1)
    assert not watchdog.stalled

    watchdog.observe_drain("jobs", completed=0, outstanding=1)
    assert watchdog.stalled


def test_stall_is_final(clock: _Clock):
    watchdog = HangWatchdog("test storage", _TIMEOUT_S)
    watchdog.mark_stalled("test")
    watchdog.observe_drain("jobs", completed=5, outstanding=0)
    assert watchdog.stalled


def test_join_leaves_a_blocked_thread_behind():
    watchdog = HangWatchdog("test storage", timeout_s=0.05)
    release = threading.Event()
    blocked = threading.Thread(target=release.wait, daemon=True)
    done = threading.Thread(target=lambda: None)
    blocked.start()
    done.start()
    try:
        watchdog.join([done, blocked])
        assert blocked.is_alive()
        assert watchdog.stalled
    finally:
        release.set()
        blocked.join(timeout=5)


def test_join_of_exiting_threads_does_not_stall():
    watchdog = HangWatchdog("test storage", _TIMEOUT_S)
    threads = [threading.Thread(target=lambda: None) for _ in range(3)]
    for thread in threads:
        thread.start()
    watchdog.join(threads)
    assert not watchdog.stalled

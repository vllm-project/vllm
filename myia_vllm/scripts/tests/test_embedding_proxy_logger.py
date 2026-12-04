"""Tests for the relay's request numbering (#657 item 2).

The bug: once MAX_LOG payloads had been written, `should_log()` returned False
for every later request, so the `[N/100000]` stdout line stopped entirely and
the relay half of the #681 per-request proof went silent until a restart.
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "embedding-proxy-logger.py"


@pytest.fixture(scope="module")
def relay():
    spec = importlib.util.spec_from_file_location("embedding_proxy_logger", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_payload_log_is_capped_but_the_counter_is_not(relay):
    tracker = relay.RequestTracker(max_log=3)

    decisions = [tracker.next_sequence() for _ in range(6)]

    assert decisions == [True, True, True, False, False, False]
    assert tracker.logged == 3  # payload log stays capped
    assert tracker.received == 6  # numbering continues past the quota


def test_boundary_quota_minus_one_and_the_request_after_it(relay):
    tracker = relay.RequestTracker(max_log=2)

    assert tracker.next_sequence() is True  # [1/2]
    assert tracker.next_sequence() is True  # [2/2], last payload written
    assert tracker.next_sequence() is False  # [3/2], counted only

    assert tracker.received == 3
    assert tracker.logged == 2

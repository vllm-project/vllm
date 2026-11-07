# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With VLLM_WAKEUP_EVENTS=auto, the ZMQ KV-events publisher thread sleeps until
an event or a replay request arrives instead of waking every 100 ms."""

import time

import pytest

import vllm.envs as envs
from vllm.distributed.kv_events import EventPublisherFactory

from .test_events import create_test_events


def make_publisher(monkeypatch, publisher_config, mode):
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_WAKEUP_EVENTS", mode)
    return EventPublisherFactory.create(publisher_config, 0)


def count_queue_reads(publisher) -> list[int]:
    """Counts the publisher thread's reads of its queue from now on."""
    calls = [0]
    for name in ("get", "get_nowait"):
        original = getattr(publisher._event_queue, name)

        def counted(*args, _original=original, **kwargs):
            calls[0] += 1
            return _original(*args, **kwargs)

        setattr(publisher._event_queue, name, counted)
    return calls


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_idle_publisher_wakes_only_for_work(monkeypatch, publisher_config, mode):
    publisher = make_publisher(monkeypatch, publisher_config, mode)
    try:
        assert (publisher._doorbell is not None) is (mode == "auto")
        time.sleep(0.1)  # let the thread reach its wait
        calls = count_queue_reads(publisher)
        time.sleep(0.5)
        if mode == "auto":
            # Parked on the doorbell and the replay socket: no reads while idle.
            assert calls[0] <= 1
        else:
            # The timed poll reads the queue every 100 ms.
            assert calls[0] >= 3
    finally:
        publisher.shutdown()


def test_stock_wait_backend_keeps_the_timed_poll(monkeypatch, publisher_config):
    """The doorbell follows VLLM_SHM_WAIT_BACKEND: at stock the publisher keeps
    its 100 ms poll even with VLLM_WAKEUP_EVENTS=auto."""
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", "stock")
    publisher = make_publisher(monkeypatch, publisher_config, "auto")
    try:
        assert publisher._doorbell is None
    finally:
        publisher.shutdown()


@pytest.fixture
def waking_publisher(monkeypatch, publisher_config):
    publisher = make_publisher(monkeypatch, publisher_config, "auto")
    yield publisher
    publisher.shutdown()


def test_parked_publisher_sends_events_and_serves_replays(waking_publisher, subscriber):
    publisher = waking_publisher
    assert publisher._doorbell is not None
    time.sleep(0.1)  # parked
    for _ in range(5):
        publisher.publish(create_test_events(1))
    for _ in range(5):
        assert subscriber.receive_one(timeout=1000) is not None

    time.sleep(0.1)  # parked again; only the replay socket can wake it
    subscriber.request_replay(2)
    assert [seq for seq, _ in subscriber.receive_replay()] == [2, 3, 4]

    # It parked on the doorbell's eventfd and a publish woke it through that
    # fd; its poll has no timeout, so no timer woke it.
    stats = publisher._doorbell.stats()
    assert stats["fd_arms"] >= 1
    assert stats["fd_writes"] >= 1


def test_shutdown_wakes_a_parked_publisher(monkeypatch, publisher_config):
    publisher = make_publisher(monkeypatch, publisher_config, "auto")
    time.sleep(0.1)  # parked
    start = time.monotonic()
    publisher.shutdown()
    assert not publisher._thread.is_alive()
    assert time.monotonic() - start < publisher.SHUTDOWN_TIMEOUT

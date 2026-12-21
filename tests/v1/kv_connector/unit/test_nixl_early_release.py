# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL early release (VLLM_NIXL_EARLY_RELEASE=1).

P holds a finished request's blocks until every D consumer has notified the
end of its READs. Without early release the P worker drains those
notifications once per execute_model and the scheduler frees on the next
update_from_output, ~one prefill step after the read ended. With it, a poller
thread drains them, the P scheduler accepts the release over its side channel
and frees the blocks at the start of its next schedule().

Invariants tested here:
* exactly once: a request is freed either early or on the regular
  finished_sending path, never both, whatever order they arrive in;
* never before the read ended: only a completed consumer count releases, and
  only a request still held for a P->D READ is accepted;
* a release the scheduler does not accept (or never hears) is reported on the
  regular path;
* lease answers turn to "released" when the release is accepted.
"""

import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from .utils import create_model_runner_output, create_request, create_scheduler
from .utils import create_vllm_config

BW = "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker"


def _finish_prefill(scheduler, request):
    scheduler.add_request(request)
    out = scheduler.schedule()
    return scheduler.update_from_output(out, create_model_runner_output([request]))


@pytest.fixture
def early_sched(monkeypatch):
    monkeypatch.setenv("VLLM_NIXL_EARLY_RELEASE", "1")
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    nixl_sched = scheduler.connector.connector_scheduler
    assert nixl_sched._early_release
    block_size = vllm_config.cache_config.block_size
    request = create_request(
        request_id=1,
        num_tokens=block_size * 3,
        block_size=block_size,
        do_remote_decode=True,
    )
    _finish_prefill(scheduler, request)
    rid = request.request_id
    assert rid in scheduler.requests  # held for D's READ
    freed: list[str] = []
    orig_free = scheduler._free_blocks

    def _free_blocks(req):
        freed.append(req.request_id)
        orig_free(req)

    scheduler._free_blocks = _free_blocks
    return SimpleNamespace(
        scheduler=scheduler, nixl=nixl_sched, rid=rid, freed=freed
    )


def test_early_release_frees_at_next_schedule_once(early_sched):
    s, n, rid = early_sched.scheduler, early_sched.nixl, early_sched.rid
    free_before = s.kv_cache_manager.block_pool.get_num_free_blocks()
    assert n._queue_early_release([rid, "unknown"], time.time()) == [True, False]
    # The listener answers lease queries as released from acceptance on.
    assert n._query_send_leases([rid]) == [False]
    # Not freed off the scheduler thread: only at the next schedule().
    assert early_sched.freed == []
    out = s.schedule()
    assert early_sched.freed == [rid]
    assert rid not in s.requests
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() > free_before
    # The worker's regular report (ack lost) is a dropped duplicate.
    s.update_from_output(out, create_model_runner_output([], finished_sending={rid}))
    assert early_sched.freed == [rid]
    # A second early report is rejected.
    assert n._queue_early_release([rid], time.time()) == [False]


def test_regular_report_before_schedule_frees_once(early_sched):
    s, n, rid = early_sched.scheduler, early_sched.nixl, early_sched.rid
    assert n._queue_early_release([rid], time.time()) == [True]
    # Regular report arrives first (worker timed out waiting for the ack).
    out = s.schedule()  # takes the early one first: freed here
    s.update_from_output(out, create_model_runner_output([], finished_sending={rid}))
    assert early_sched.freed == [rid]


def test_regular_report_between_accept_and_schedule(early_sched):
    s, n, rid = early_sched.scheduler, early_sched.nixl, early_sched.rid
    # Order: accept -> regular update_from_output -> schedule.
    out = s.schedule()
    assert n._queue_early_release([rid], time.time()) == [True]
    s.update_from_output(out, create_model_runner_output([], finished_sending={rid}))
    assert early_sched.freed == [rid]
    s.schedule()
    assert early_sched.freed == [rid]


def test_release_after_regular_free_is_rejected(early_sched):
    s, n, rid = early_sched.scheduler, early_sched.nixl, early_sched.rid
    out = s.schedule()
    s.update_from_output(out, create_model_runner_output([], finished_sending={rid}))
    assert early_sched.freed == [rid]
    assert n._queue_early_release([rid], time.time()) == [False]
    s.schedule()
    assert early_sched.freed == [rid]


def test_vetoed_request_only_frees_on_regular_path(early_sched):
    s, n, rid = early_sched.scheduler, early_sched.nixl, early_sched.rid
    s.connector.veto_early_release(rid)
    assert n._queue_early_release([rid], time.time()) == [False]
    out = s.schedule()
    assert early_sched.freed == []
    s.update_from_output(out, create_model_runner_output([], finished_sending={rid}))
    assert early_sched.freed == [rid]


def test_flag_off_accepts_nothing(monkeypatch):
    monkeypatch.delenv("VLLM_NIXL_EARLY_RELEASE", raising=False)
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    nixl_sched = scheduler.connector.connector_scheduler
    assert not nixl_sched._early_release
    bs = vllm_config.cache_config.block_size
    req = create_request(
        request_id=1, num_tokens=bs * 3, block_size=bs, do_remote_decode=True
    )
    _finish_prefill(scheduler, req)
    assert nixl_sched._queue_early_release([req.request_id], time.time()) == [False]
    assert scheduler.connector.take_early_finished_sending() == set()


def test_multiconnector_vetoes_when_two_connectors_delay_free():
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    mc = MultiConnector.__new__(MultiConnector)
    a, b = MagicMock(), MagicMock()
    a.request_finished.return_value = (True, None)
    b.request_finished.return_value = (True, None)
    mc._connectors = [a, b]
    mc._extra_async_saves = {}
    mc._requests_to_connector = {}
    req = SimpleNamespace(request_id="r1")
    assert mc.request_finished(req, [1, 2])[0] is True
    a.veto_early_release.assert_called_once_with("r1")
    b.veto_early_release.assert_called_once_with("r1")
    # One delaying connector: no veto.
    b.request_finished.return_value = (False, None)
    a.veto_early_release.reset_mock()
    mc.request_finished(SimpleNamespace(request_id="r2"), [1])
    a.veto_early_release.assert_not_called()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_side_channel_release_round_trip():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        send_early_release,
    )

    port = _free_port()
    ready, stop = threading.Event(), threading.Event()
    seen = []

    def _release(ids, t):
        seen.append((list(ids), t))
        return [i == "a" for i in ids]

    t = threading.Thread(
        target=NixlBaseConnectorScheduler._nixl_handshake_listener,
        args=({}, ready, stop, "127.0.0.1", port),
        kwargs={"lease_release": _release},
        daemon=True,
    )
    t.start()
    assert ready.wait(5)
    try:
        assert send_early_release("127.0.0.1", port, ["a", "b"], 12.5, 5.0) == [
            True,
            False,
        ]
        assert seen == [(["a", "b"], 12.5)]
    finally:
        stop.set()
        t.join(5)


def test_side_channel_release_without_handler_rejects():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        send_early_release,
    )

    port = _free_port()
    ready, stop = threading.Event(), threading.Event()
    t = threading.Thread(
        target=NixlBaseConnectorScheduler._nixl_handshake_listener,
        args=({}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    t.start()
    assert ready.wait(5)
    try:
        assert send_early_release("127.0.0.1", port, ["a"], 0.0, 5.0) == [False]
    finally:
        stop.set()
        t.join(5)


# ---------------------------------------------------------------------------
# Worker side: the poller
# ---------------------------------------------------------------------------


@pytest.fixture
def early_worker(default_vllm_config, dist_init, monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnector

    from .test_nixl_connector import FakeNixlConnectorWorker, FakeNixlWrapper
    from .utils import make_kv_cache_config

    monkeypatch.setenv("VLLM_NIXL_EARLY_RELEASE", "1")
    monkeypatch.setattr(f"{BW}.NixlWrapper", FakeNixlWrapper)
    vllm_config = create_vllm_config(block_size=16)
    connector = NixlConnector(
        vllm_config, KVConnectorRole.WORKER, make_kv_cache_config(block_size=16)
    )
    connector.connector_worker = FakeNixlConnectorWorker(
        vllm_config, connector.engine_id, hand_shake_latency=0
    )
    w = connector.connector_worker
    assert w._early_release
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _SerializedNixl,
    )

    assert isinstance(w.nixl_wrapper, _SerializedNixl)
    w._early_side_host, w._early_side_port = "127.0.0.1", 1
    w._early_thread = MagicMock()  # never start the real thread in tests
    sent: list[list[str]] = []
    answer = {"fn": lambda ids: [True] * len(ids)}

    def _send(host, port, ids, t, timeout):
        sent.append(list(ids))
        return answer["fn"](ids)

    monkeypatch.setattr(f"{BW}.send_early_release", _send)
    notifs: dict[str, list[bytes]] = {}
    w.nixl_wrapper._wrapped.get_new_notifs = lambda: dict(notifs)
    return SimpleNamespace(w=w, sent=sent, answer=answer, notifs=notifs)


def _hold(w, rid, ttl=30.0):
    w._reqs_to_process.add(rid)
    w._reqs_to_send[rid] = time.perf_counter() + ttl


def test_poller_releases_only_after_every_consumer(early_worker):
    e = early_worker
    w = e.w
    _hold(w, "r")
    e.notifs["d0"] = [b"r:2"]
    assert w._early_release_poll_once(1.0) == set()  # 1 of 2 consumers
    assert e.sent == []
    assert "r" in w._reqs_to_send
    e.notifs["d0"] = [b"r:2"]
    assert w._early_release_poll_once(1.0) == {"r"}
    assert e.sent == [["r"]]
    assert "r" not in w._reqs_to_send and "r" not in w._reqs_to_process
    # Accepted: never reported again on the step path.
    e.notifs.clear()
    assert "r" not in w.get_finished()[0]


@pytest.mark.parametrize("mode", ["rejected", "undelivered"])
def test_poller_falls_back_to_step_path(early_worker, mode):
    e = early_worker
    w = e.w
    _hold(w, "r")
    if mode == "rejected":
        e.answer["fn"] = lambda ids: [False] * len(ids)
    else:

        def _raise(ids):
            raise TimeoutError("no answer")

        e.answer["fn"] = _raise
    e.notifs["d0"] = [b"r:1"]
    assert w._early_release_poll_once(1.0) == set()
    e.notifs.clear()
    assert w.get_finished()[0] == {"r"}
    assert w.get_finished()[0] == set()  # exactly once


def test_read_done_before_send_registration_never_expires_later(early_worker):
    """The poller can see D's notification before the step that registers the
    send's expiry (start_load_kv of the next step): the registration must not
    re-arm a lease that would later be reaped as a second release."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        NixlConnectorMetadata,
    )

    e = early_worker
    w = e.w
    w._reqs_to_process.add("r")  # in a batch, finished, not yet registered
    e.notifs["d0"] = [b"r:1"]
    assert w._early_release_poll_once(1.0) == {"r"}
    meta = NixlConnectorMetadata()
    meta.reqs_to_send = {"r": time.perf_counter() - 1.0}  # would be expired
    meta.scheduler_clock = time.perf_counter()
    with w._send_lock:
        w._track_sends_locked(meta)
    assert "r" not in w._reqs_to_send
    e.notifs.clear()
    assert "r" not in w.get_finished()[0]


def test_expired_lease_then_late_notif_releases_once(early_worker):
    e = early_worker
    w = e.w
    _hold(w, "r", ttl=-1.0)  # already due
    e.notifs.clear()
    assert w.get_finished()[0] == {"r"}  # reaped on the step path
    e.notifs["d0"] = [b"r:1"]
    assert w._early_release_poll_once(1.0) == set()  # unrecognized: ignored
    assert e.sent == []
    e.notifs.clear()
    assert w.get_finished()[0] == set()


def test_heartbeat_notif_on_poller_extends_lease(early_worker):
    e = early_worker
    w = e.w
    _hold(w, "r", ttl=0.5)
    e.notifs["d0"] = [b"HB:r"]
    assert w._early_release_poll_once(1.0) == set()
    assert w._reqs_to_send["r"] > time.perf_counter() + 5


def test_serialized_nixl_holds_lock_during_calls():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _SerializedNixl,
    )

    lock = threading.RLock()
    inner = SimpleNamespace(
        name="agent",
        f=lambda: lock._is_owned(),  # type: ignore[attr-defined]
    )
    proxy = _SerializedNixl(inner, lock)
    assert proxy.f() is True
    assert proxy.name == "agent"
    proxy.extra = 3
    assert inner.extra == 3


def test_ab_file_toggles_acceptance(early_sched, tmp_path):
    s, n, rid = early_sched.scheduler, early_sched.nixl, early_sched.rid
    f = tmp_path / "arm"
    f.write_text("0")
    n._early_ab_file = str(f)
    n._early_ab_next = 0.0
    s.schedule()  # reads the file: inactive
    assert not n._early_active
    assert n._queue_early_release([rid], time.time()) == [False]
    f.write_text("1")
    n._early_ab_next = 0.0
    s.schedule()
    assert n._early_active
    assert n._queue_early_release([rid], time.time()) == [True]
    s.schedule()
    assert early_sched.freed == [rid]


# ---------------------------------------------------------------------------
# Bench-only emulated P/D reads (VLLM_NIXL_EMUL_PD=1)
# ---------------------------------------------------------------------------


def test_emulated_read_notif_releases_after_its_delay(early_worker, monkeypatch):
    import heapq

    import numpy as np

    e = early_worker
    w = e.w
    w._emul_pd = True
    w._emul_heap, w._emul_seen = [], set()
    w._emul_rng = np.random.default_rng(1)
    w._emul_stats = [0, 0.0, 0.0, time.monotonic()]
    _hold(w, "r")
    w._emul_schedule_send("r", time.perf_counter() + 30.0)  # due far ahead
    w._emul_schedule_send("r", time.perf_counter())  # duplicate: ignored
    assert len(w._emul_heap) == 1
    assert w._early_release_poll_once(1.0) == set()
    # Make it due now.
    t, rid = heapq.heappop(w._emul_heap)
    heapq.heappush(w._emul_heap, (time.perf_counter() - 0.01, rid))
    assert w._early_release_poll_once(1.0) == {"r"}
    assert e.sent == [["r"]]


def test_emulated_pd_marks_plain_requests_remote_decode(monkeypatch):
    monkeypatch.setenv("VLLM_NIXL_EMUL_PD", "1")
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    nixl_sched = scheduler.connector.connector_scheduler
    bs = vllm_config.cache_config.block_size
    req = create_request(request_id=7, num_tokens=bs * 2, block_size=bs)
    req.kv_transfer_params = None
    nixl_sched._emul_mark_remote_decode(req)
    assert req.kv_transfer_params["do_remote_decode"] is True
    monkeypatch.setenv("VLLM_NIXL_EMUL_PD", "0")
    req2 = create_request(request_id=8, num_tokens=bs * 2, block_size=bs)
    req2.kv_transfer_params = None
    nixl_sched._emul_mark_remote_decode(req2)
    assert req2.kv_transfer_params is None

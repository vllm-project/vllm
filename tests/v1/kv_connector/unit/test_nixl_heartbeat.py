# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the scheduler-driven heartbeat / lease-renewal system."""

import time
from unittest.mock import MagicMock

import pytest

from vllm.v1.outputs import KVConnectorOutput

from .utils import create_request, make_nixl_scheduler

_ENGINE_A = "my-engine-id"


def _sched(kv_lease_duration: int = 30):
    return make_nixl_scheduler(heartbeat=True, kv_lease_duration=kv_lease_duration)


def _req(request_id: int = 1):
    return create_request(request_id=request_id, do_remote_prefill=True)


def _worker_stub():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    w = object.__new__(NixlConnectorWorker)
    w._reqs_to_send = {}
    w._lease_extension = 20
    w._reqs_to_process = set()
    w.consumer_notification_counts_by_req = {}
    w.expected_consumer_notifications_by_req = {}
    w.xfer_stats = MagicMock()
    return w


# ===================================================================
# Scheduler: on_new_request
# ===================================================================


def test_on_new_request_tracks_and_groups():
    """Add two reqs to same engine, one to another; verify grouping."""
    s = _sched()
    s.on_new_request(_req(1))
    s.on_new_request(_req(2))

    assert s._heartbeat_by_engine[_ENGINE_A].req_ids == {"prefill-1", "prefill-2"}
    info = s._heartbeat_by_engine[_ENGINE_A]
    assert (info.host, info.port, info.tp_size) == ("my-host", 1234, 1)
    assert s._heartbeat_req_engine["id-1"] == (_ENGINE_A, "prefill-1")

    # Different engine.
    r3 = _req(3)
    r3.kv_transfer_params["remote_engine_id"] = "engine-b"
    s.on_new_request(r3)
    assert len(s._heartbeat_by_engine) == 2


@pytest.mark.parametrize(
    "make_req",
    [
        lambda: create_request(request_id=2, do_remote_decode=True),
        lambda: create_request(request_id=3),  # no kv_transfer_params
    ],
    ids=["decode", "plain"],
)
def test_on_new_request_ignores_non_prefill(make_req):
    s = _sched()
    s.on_new_request(make_req())
    assert len(s._heartbeat_by_engine) == 0


# ===================================================================
# Scheduler: _stop_heartbeat
# ===================================================================


def test_stop_heartbeat_partial_and_full():
    """Stop one of two reqs on same engine, then stop the other."""
    s = _sched()
    s.on_new_request(_req(1))
    s.on_new_request(_req(2))

    s._stop_heartbeat("id-1")
    assert s._heartbeat_by_engine[_ENGINE_A].req_ids == {"prefill-2"}
    assert "id-1" not in s._heartbeat_req_engine

    s._stop_heartbeat("id-2")
    assert len(s._heartbeat_by_engine) == 0
    assert len(s._heartbeat_req_engine) == 0


# ===================================================================
# Scheduler: build_connector_meta throttling
# ===================================================================


def test_build_connector_meta_heartbeat_throttling():
    # kv_lease_duration=30 => _heartbeat_interval = 30 // 6 = 5
    s = _sched(kv_lease_duration=30)
    s.on_new_request(_req(1))

    # Ensure the first call triggers by placing last_heartbeat far in the past.
    s._last_heartbeat_time = time.perf_counter() - 10
    meta1 = s.build_connector_meta(MagicMock())
    assert _ENGINE_A in meta1.heartbeat_by_engine

    # Immediate second call is throttled (< 5s since last).
    meta2 = s.build_connector_meta(MagicMock())
    assert len(meta2.heartbeat_by_engine) == 0


def test_new_request_is_heartbeated_without_waiting_for_the_round():
    """A request tracked between two rounds is heartbeated on its own at the
    next step, as the router may have held it for most of its lease."""
    s = _sched(kv_lease_duration=30)
    s.on_new_request(_req(1))
    s.build_connector_meta(MagicMock())  # full round
    late = _req(2)
    late.kv_transfer_params["remote_blocks_expiry_time"] = 1234.5
    late.kv_transfer_params["remote_lease_extension"] = 20
    s.on_new_request(late)

    info = s.build_connector_meta(MagicMock()).heartbeat_by_engine[_ENGINE_A]
    assert info.req_ids == {"prefill-2"}
    assert info.leases == {"prefill-2": (1234.5, 20)}
    # The tracked set is untouched, and the next step is throttled again.
    assert s._heartbeat_by_engine[_ENGINE_A].req_ids == {"prefill-1", "prefill-2"}
    assert len(s.build_connector_meta(MagicMock()).heartbeat_by_engine) == 0

    # A request stopped before the next step is not heartbeated.
    s.on_new_request(_req(3))
    s._stop_heartbeat(_req(3).request_id)
    assert len(s.build_connector_meta(MagicMock()).heartbeat_by_engine) == 0


def test_full_heartbeat_round_returns_detached_snapshot():
    """Full-round heartbeat metadata must be detached from scheduler state.

    Under in-process or async scheduling, the scheduler can process new
    requests or stops before the worker finishes sending heartbeats from
    a prior step's metadata.
    """
    s = _sched(kv_lease_duration=30)
    r1 = _req(1)
    r1.kv_transfer_params["remote_blocks_expiry_time"] = 100.0
    r1.kv_transfer_params["remote_lease_extension"] = 20
    s.on_new_request(r1)

    s._last_heartbeat_time = time.perf_counter() - 10
    meta = s.build_connector_meta(MagicMock())

    # Mutate scheduler state across the same engine and a new engine.
    r2 = _req(2)
    r2.kv_transfer_params["remote_blocks_expiry_time"] = 200.0
    r2.kv_transfer_params["remote_lease_extension"] = 20
    s.on_new_request(r2)
    r3 = _req(3)
    r3.kv_transfer_params["remote_engine_id"] = "engine-b"
    s.on_new_request(r3)
    s._stop_heartbeat(r1.request_id)

    # Prior step's metadata must still reflect only r1 on _ENGINE_A.
    assert set(meta.heartbeat_by_engine) == {_ENGINE_A}
    hb_info = meta.heartbeat_by_engine[_ENGINE_A]
    assert hb_info.req_ids == {"prefill-1"}
    assert hb_info.leases == {"prefill-1": (100.0, 20)}


def test_full_heartbeat_snapshot_survives_mutation_during_iteration():
    """Iterating a full-round heartbeat snapshot must not fail when the
    scheduler mutates `_heartbeat_by_engine`, `req_ids`, or `leases`."""
    s = _sched(kv_lease_duration=30)
    r1 = _req(1)
    r1.kv_transfer_params["remote_blocks_expiry_time"] = 100.0
    r1.kv_transfer_params["remote_lease_extension"] = 20
    s.on_new_request(r1)

    s._last_heartbeat_time = time.perf_counter() - 10
    meta = s.build_connector_meta(MagicMock())

    seen_engines: list[str] = []
    seen_reqs: list[str] = []
    seen_leases: list[tuple[str, tuple[float, int]]] = []
    for engine_id, hb_info in meta.heartbeat_by_engine.items():
        seen_engines.append(engine_id)
        # Trigger dict deletion and insertion on the scheduler mid-iteration.
        s._stop_heartbeat(r1.request_id)
        r_other = _req(2)
        r_other.kv_transfer_params["remote_engine_id"] = "engine-b"
        s.on_new_request(r_other)
        for req_id in hb_info.req_ids:
            seen_reqs.append(req_id)
        for remote_req_id, lease in hb_info.leases.items():
            seen_leases.append((remote_req_id, lease))

    assert seen_engines == [_ENGINE_A]
    assert seen_reqs == ["prefill-1"]
    assert seen_leases == [("prefill-1", (100.0, 20))]


# ===================================================================
# Scheduler: cleanup paths (update_connector_output / request_finished)
# ===================================================================


def test_update_connector_output_stops_heartbeat():
    s = _sched()
    s.on_new_request(_req(1))

    s.update_connector_output(
        KVConnectorOutput(
            finished_sending=None,
            finished_recving={"id-1"},
            invalid_block_ids=set(),
        )
    )

    assert len(s._heartbeat_by_engine) == 0
    assert len(s._heartbeat_req_engine) == 0


def test_request_finished_stops_heartbeat():
    s = _sched()
    r = _req(1)
    s.on_new_request(r)

    # Simulate update_state_after_alloc having consumed do_remote_prefill.
    r.kv_transfer_params["do_remote_prefill"] = False
    s.request_finished(r, block_ids=())

    assert len(s._heartbeat_by_engine) == 0
    assert len(s._heartbeat_req_engine) == 0


# ===================================================================
# Worker: _handle_heartbeat
# ===================================================================


def test_handle_heartbeat():
    w = _worker_stub()
    far_future = time.perf_counter() + 99999
    w._reqs_to_send = {"req-a": 100.0, "req-b": far_future}

    before = time.perf_counter()
    w._handle_heartbeat("req-a,req-b,req-unknown")

    # req-a: pushed forward to ~now+20.
    assert w._reqs_to_send["req-a"] >= before + 20
    # req-b: already far out, max() keeps it.
    assert w._reqs_to_send["req-b"] >= far_future
    # req-unknown: not added.
    assert "req-unknown" not in w._reqs_to_send


def test_reaper_reclaims_expired_leases_behind_heartbeated_head(monkeypatch):
    """A heartbeated head entry must not strand expired leases behind it.

    Mirrors the stdlib repro in https://github.com/vllm-project/vllm/issues/58222:
    A is inserted first and kept alive via heartbeats; B and C expire and
    must still be reaped. The old early-exit scan returned nothing here.
    """
    w = _worker_stub()
    w._reqs_to_process.update(("A", "B", "C"))
    # Insertion order is A, B, C. Heartbeats will keep A at the head.
    w._reqs_to_send = {"A": 30.0, "B": 32.0, "C": 34.0}

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    now = {"t": 0.0}
    monkeypatch.setattr(base_worker.time, "perf_counter", lambda: now["t"])
    for t in (20.0, 40.0, 60.0, 80.0):
        now["t"] = t
        w._handle_heartbeat("A")

    # A was renewed in place: still the dict head, expiry 100.
    assert next(iter(w._reqs_to_send)) == "A"
    assert w._reqs_to_send["A"] == pytest.approx(100.0)

    done: set[str] = set()
    now["t"] = 50.0
    w._reap_expired_send_leases(done)

    assert done == {"B", "C"}
    assert list(w._reqs_to_send) == ["A"]
    assert w._reqs_to_process == {"A"}
    assert w.xfer_stats.record_kv_expired_req.call_count == 2

    # now == expires is expired (now >= expires): A is due at 100.
    done_eq: set[str] = set()
    now["t"] = 100.0
    w._reap_expired_send_leases(done_eq)
    assert done_eq == {"A"}
    assert not w._reqs_to_send
    assert not w._reqs_to_process
    assert w.xfer_stats.record_kv_expired_req.call_count == 3


def test_reaper_reclaims_when_now_equals_expiry(monkeypatch):
    """The reaper must reclaim on the now == expires boundary."""
    w = _worker_stub()
    w._reqs_to_process.add("eq")
    w._reqs_to_send = {"eq": 50.0}

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    monkeypatch.setattr(base_worker.time, "perf_counter", lambda: 50.0)

    done: set[str] = set()
    w._reap_expired_send_leases(done)

    assert done == {"eq"}
    assert not w._reqs_to_send
    assert not w._reqs_to_process
    w.xfer_stats.record_kv_expired_req.assert_called_once()


def test_reaper_reclaims_shorter_lease_behind_later_deadline(monkeypatch):
    """A later-inserted longer TTL must not block an earlier-expiring entry.

    Delete+reinsert on heartbeat cannot restore expiry order in this case
    (issue #58222), so the reaper must scan the whole map.
    """
    w = _worker_stub()
    w._reqs_to_process.update(("X", "Y"))
    w._reqs_to_send = {"X": 55.0, "Y": 46.0}

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    monkeypatch.setattr(base_worker.time, "perf_counter", lambda: 50.0)

    done: set[str] = set()
    w._reap_expired_send_leases(done)

    assert done == {"Y"}
    assert list(w._reqs_to_send) == ["X"]
    assert w._reqs_to_process == {"X"}

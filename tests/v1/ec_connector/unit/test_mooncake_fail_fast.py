# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Mooncake EC bounded pool-full retry and fail-fast failure events."""

import ctypes
import json
import threading
import time
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import zmq

from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    config as config_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    scheduler as scheduler_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    worker as worker_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.control import (
    ControlClient,
    ControlRequestError,
    make_cancel_request,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakePushSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import (
    ConsumerReservationState,
    ReservationEvent,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransferState,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.network_utils import get_open_port
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput

pytestmark = pytest.mark.cpu_test

SHAPE = (4, 8)
NBYTES = 4 * 8 * 2  # bfloat16
SLOT = 256  # receive-buffer allocation alignment


class _FakeTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def register_memory(self, tensor):
        return 0

    def unregister_memory(self, tensor):
        return True

    def ensure_ready(self):
        pass

    def local_session(self):
        return "session"

    def write(self, session, sources, destinations, lengths):
        for source, destination, length in zip(sources, destinations, lengths):
            ctypes.memmove(destination, source, length)

    def release_sources(self, addresses):
        pass

    def close(self):
        pass


def _request(request_id: str, *items: tuple[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=mm_hash,
                mm_position=PlaceholderRange(offset=10 * i, length=10),
            )
            for i, (mm_hash, _) in enumerate(items)
        ],
        ec_transfer_params={
            "ec_items": [
                {"mm_hash": mm_hash, "transfer_id": transfer_id}
                for mm_hash, transfer_id in items
            ]
        },
    )


def _reserve_payload(
    transfer_id: str,
    mm_hash: str,
    *,
    shape: tuple[int, ...] = SHAPE,
    nbytes: int = NBYTES,
) -> dict:
    return {
        "op": "reserve",
        "transfer_id": transfer_id,
        "mm_hash": mm_hash,
        "nbytes": nbytes,
        "shape": list(shape),
        "dtype": "bfloat16",
    }


def _reserve_and_complete(
    client: ControlClient, addr: str, transfer_id: str, mm_hash: str
) -> dict:
    res = client.request(addr, _reserve_payload(transfer_id, mm_hash))
    client.request(
        addr,
        {
            "op": "complete",
            "transfer_id": transfer_id,
            "reservation_id": res["reservation_id"],
        },
    )
    return res


def _wait_for_unavailable(
    sched: scheduler_mod.ECMooncakeScheduler,
    req: SimpleNamespace,
    timeout_s: float = 5.0,
) -> set[str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        sched._drain_pending = True
        sched.ensure_cache_available(req, 0)
        unavailable = sched.take_unavailable_requests()
        if unavailable:
            return unavailable
        time.sleep(0.005)
    return set()


def _make_producer(
    cfg: config_mod.MooncakeECConfig,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    *,
    retry_timeout_s: float = 2.0,
) -> worker_mod.ECMooncakeWorker:
    prod_cfg = replace(
        cfg,
        is_producer=True,
        is_consumer=False,
        reserve_retry_timeout_s=retry_timeout_s,
    )
    monkeypatch.setattr(
        config_mod.MooncakeECConfig,
        "from_vllm_config",
        classmethod(lambda cls, v: prod_cfg),
    )
    producer = worker_mod.ECMooncakeWorker(SimpleNamespace(model_config=None))
    request.addfinalizer(producer.close)
    return producer


@pytest.fixture
def live_consumer(monkeypatch):
    """Real consumer scheduler + worker + ZMQ control/event channel on CPU."""
    port = get_open_port()
    addr = f"tcp://127.0.0.1:{port}"
    cfg = config_mod.MooncakeECConfig(
        is_producer=False,
        is_consumer=True,
        protocol="rdma",
        buffer_device="cpu",
        control_host="127.0.0.1",
        control_port=port,
        control_addr=addr,
        control_timeout_ms=5000,
        push_wait_timeout_s=60.0,
        pool_size=2 * SLOT,
    )
    monkeypatch.setattr(
        config_mod.MooncakeECConfig,
        "from_vllm_config",
        classmethod(lambda c, v: cfg),
    )
    for mod in (scheduler_mod, worker_mod):
        monkeypatch.setattr(mod, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(worker_mod, "MooncakeTransfer", _FakeTransfer)
    monkeypatch.setattr(worker_mod, "get_ip", lambda: "127.0.0.1")
    vllm_config = SimpleNamespace(model_config=None)

    worker = worker_mod.ECMooncakeWorker(vllm_config)
    worker.start_services()
    sched = scheduler_mod.ECMooncakeScheduler(vllm_config)
    client = ControlClient(timeout_ms=5000)

    deadline = time.monotonic() + 5.0
    while sched._event_inbox._socket is None and time.monotonic() < deadline:
        sched._drain_pending = True
        sched._drain_push_notifications()
        time.sleep(0.005)
    assert sched._event_inbox._socket is not None

    yield SimpleNamespace(
        sched=sched,
        worker=worker,
        client=client,
        addr=addr,
        cfg=cfg,
        encoder_cache={},
    )

    client.close()
    sched.close()
    worker.close()


@pytest.fixture
def live_tp2_consumer(live_consumer, monkeypatch, request):
    """2-shard consumer: shard 0 has 2 slots, shard 1 has 1 slot."""
    c = live_consumer
    shard1_port = get_open_port()
    cfg_small = replace(c.cfg, control_port=shard1_port, pool_size=SLOT)
    monkeypatch.setattr(
        config_mod.MooncakeECConfig,
        "from_vllm_config",
        classmethod(lambda cls, v: cfg_small),
    )
    shard1_worker = worker_mod.ECMooncakeWorker(SimpleNamespace(model_config=None))
    shard1_worker.start_services()
    request.addfinalizer(shard1_worker.close)

    # Disconnect the single-shard fixture scheduler so ZMQ does not round-robin
    # shard 0 events away from tp2_sched.
    c.sched._event_inbox.close()
    c.worker._control_server.peer_ports = [c.cfg.control_port, shard1_port]
    shard1_addr = f"tcp://127.0.0.1:{shard1_port}"

    cfg_tp2 = replace(c.cfg, pool_size=2 * SLOT)
    monkeypatch.setattr(
        config_mod.MooncakeECConfig,
        "from_vllm_config",
        classmethod(lambda cls, v: cfg_tp2),
    )
    tp2_sched = scheduler_mod.ECMooncakeScheduler(SimpleNamespace(model_config=None))
    request.addfinalizer(tp2_sched.close)

    deadline = time.monotonic() + 5.0
    while (
        tp2_sched._event_inbox._socket is None or tp2_sched._event_inbox.shard_count < 2
    ) and time.monotonic() < deadline:
        tp2_sched._drain_pending = True
        tp2_sched._drain_push_notifications()
        time.sleep(0.005)
    assert tp2_sched._event_inbox.shard_count == 2

    return SimpleNamespace(
        sched=tp2_sched,
        shard0=c.worker,
        shard1=shard1_worker,
        client=c.client,
        shard0_addr=c.addr,
        shard1_addr=shard1_addr,
        cfg=c.cfg,
    )


def test_pool_full_recovers_via_producer_backoff_without_failing_request(
    live_consumer, monkeypatch, request
):
    c = live_consumer
    res1 = _reserve_and_complete(c.client, c.addr, "t1", "h1")
    _reserve_and_complete(c.client, c.addr, "t2", "h2")

    req = _request("req-3", ("h3", "t3"))
    assert not c.sched.ensure_cache_available(req, 0)

    producer = _make_producer(c.cfg, monkeypatch, request, retry_timeout_s=3.0)
    expected = torch.full(SHAPE, 7, dtype=torch.bfloat16)
    metadata = ECMooncakeConnectorMetadata(
        pushes=[ECMooncakePushSpec("h3", NBYTES, SHAPE, "bfloat16", c.addr, "t3", "p3")]
    )
    producer.start_save_caches(metadata, {"h3": expected})
    producer.build_connector_worker_meta()

    # Wait briefly so attempt 0 hits pool-full and parks in retry backoff.
    time.sleep(0.08)
    c.sched._drain_pending = True
    assert not c.sched.ensure_cache_available(req, 0)
    assert c.sched.take_unavailable_requests() == set()

    # Release slot 1; producer backoff should reserve, push, and deliver h3.
    c.client.request(
        c.addr, make_cancel_request("t1", res1["reservation_id"], abandon=False)
    )

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        c.sched._drain_pending = True
        if c.sched.ensure_cache_available(req, 0):
            break
        meta = c.sched.build_connector_meta(SchedulerOutput.make_empty())
        assert isinstance(meta, ECMooncakeConnectorMetadata)
        if meta.loads:
            c.worker.start_load_caches(meta, c.encoder_cache)
            c.sched.update_connector_output(
                ECConnectorOutput(
                    ec_connector_worker_meta=c.worker.build_connector_worker_meta()
                )
            )
        time.sleep(0.005)

    assert c.sched.ensure_cache_available(req, 0)
    assert c.sched.take_unavailable_requests() == set()
    assert torch.equal(c.encoder_cache["h3"], expected)


def test_pool_full_exhausting_retry_budget_fails_fast_before_and_after_arrival(
    live_consumer, monkeypatch, request
):
    c = live_consumer
    _reserve_and_complete(c.client, c.addr, "t1", "h1")
    _reserve_and_complete(c.client, c.addr, "t2", "h2")

    producer = _make_producer(c.cfg, monkeypatch, request, retry_timeout_s=0.1)

    # Case 1: Exhaustion happens BEFORE the decode request reaches scheduler.
    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec("h3", NBYTES, SHAPE, "bfloat16", c.addr, "t3", "p3")
            ]
        ),
        {"h3": torch.full(SHAPE, 3, dtype=torch.bfloat16)},
    )
    deadline = time.monotonic() + 5.0
    while producer.build_connector_worker_meta().pending_saves:
        assert time.monotonic() < deadline
        time.sleep(0.005)

    req3 = _request("req-3", ("h3", "t3"))
    t0 = time.monotonic()
    assert _wait_for_unavailable(c.sched, req3) == {"req-3"}
    assert time.monotonic() - t0 < 2.0

    # Case 2: Request is already WAITING_EVENT when retry budget exhausts.
    req4 = _request("req-4", ("h4", "t4"))
    assert not c.sched.ensure_cache_available(req4, 0)
    assert c.sched.take_unavailable_requests() == set()

    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec("h4", NBYTES, SHAPE, "bfloat16", c.addr, "t4", "p4")
            ]
        ),
        {"h4": torch.full(SHAPE, 4, dtype=torch.bfloat16)},
    )
    t1 = time.monotonic()
    assert _wait_for_unavailable(c.sched, req4) == {"req-4"}
    assert time.monotonic() - t1 < 2.0


def test_oversized_tensor_exceeding_pool_capacity_fails_fast_without_retry(
    live_consumer,
):
    c = live_consumer
    big_shape = (32, 16)
    big_nbytes = 32 * 16 * 2  # 1024 bytes > 512-byte pool

    with pytest.raises(ControlRequestError, match="exceeds consumer buffer pool") as ei:
        c.client.request(
            c.addr,
            _reserve_payload("t-big", "h-big", shape=big_shape, nbytes=big_nbytes),
        )
    assert ei.value.retryable is False

    req = _request("req-big", ("h-big", "t-big"))
    t0 = time.monotonic()
    assert _wait_for_unavailable(c.sched, req) == {"req-big"}
    assert time.monotonic() - t0 < 2.0


def test_abandoned_writer_fails_fast_both_writer_and_follower(live_consumer):
    c = live_consumer
    writer_res = c.client.request(c.addr, _reserve_payload("t-writer", "h1"))
    follower_res = c.client.request(c.addr, _reserve_payload("t-follower", "h1"))
    assert writer_res["write"] is True
    assert follower_res["write"] is False

    req_writer = _request("req-writer", ("h1", "t-writer"))
    req_follower = _request("req-follower", ("h1", "t-follower"))
    assert not c.sched.ensure_cache_available(req_writer, 0)
    assert not c.sched.ensure_cache_available(req_follower, 0)
    assert c.sched.take_unavailable_requests() == set()

    cancel_reply = c.client.request(
        c.addr,
        make_cancel_request("t-writer", writer_res["reservation_id"], abandon=True),
    )
    assert cancel_reply["cancelled"] is True

    seen: set[str] = set()
    deadline = time.monotonic() + 5.0
    while seen != {"req-writer", "req-follower"} and time.monotonic() < deadline:
        c.sched._drain_pending = True
        c.sched.ensure_cache_available(req_writer, 0)
        c.sched.ensure_cache_available(req_follower, 0)
        seen |= c.sched.take_unavailable_requests()
        time.sleep(0.005)

    assert seen == {"req-writer", "req-follower"}


def test_refresh_cancel_does_not_fail_writer_but_fails_orphaned_follower(live_consumer):
    c = live_consumer
    writer_res = c.client.request(c.addr, _reserve_payload("t-writer", "h1"))
    follower_res = c.client.request(c.addr, _reserve_payload("t-follower", "h1"))
    assert writer_res["write"] is True
    assert follower_res["write"] is False

    req_writer = _request("req-writer", ("h1", "t-writer"))
    req_follower = _request("req-follower", ("h1", "t-follower"))
    assert not c.sched.ensure_cache_available(req_writer, 0)
    assert not c.sched.ensure_cache_available(req_follower, 0)

    refresh_reply = c.client.request(
        c.addr,
        make_cancel_request(
            "t-writer", writer_res["reservation_id"], abandon=True, refresh=True
        ),
    )
    assert refresh_reply["cancelled"] is True

    assert _wait_for_unavailable(c.sched, req_follower) == {"req-follower"}
    assert (
        c.sched._transfers.get("t-writer").state is SchedulerTransferState.WAITING_EVENT
    )

    new_res = c.client.request(c.addr, _reserve_payload("t-writer", "h1"))
    assert new_res["write"] is True
    complete_reply = c.client.request(
        c.addr,
        {
            "op": "complete",
            "transfer_id": "t-writer",
            "reservation_id": new_res["reservation_id"],
        },
    )
    assert complete_reply["completed"] is True

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        c.sched._drain_pending = True
        c.sched.ensure_cache_available(req_writer, 0)
        if c.sched._transfers.get("t-writer").state is SchedulerTransferState.LOADING:
            break
        time.sleep(0.005)
    assert c.sched._transfers.get("t-writer").state is SchedulerTransferState.LOADING
    assert c.sched.take_unavailable_requests() == set()


@pytest.mark.parametrize("follower", [False, True], ids=["writer", "follower"])
def test_terminal_cancel_after_refresh_blocks_retry(live_consumer, follower):
    c = live_consumer
    mgr = c.worker._reservations
    if follower:
        writer = c.client.request(c.addr, _reserve_payload("writer", "h"))
    payload = _reserve_payload("t", "h")
    res = c.client.request(c.addr, payload)
    assert res["write"] == (not follower)
    record = mgr.status("t")
    assert mgr.cancel("t", res["reservation_id"], abandon=True, refresh=True)
    assert record.state is ConsumerReservationState.EXPIRED

    cancel = make_cancel_request("t")
    assert c.client.request(c.addr, cancel) == {"cancelled": True}
    assert c.client.request(c.addr, cancel) == {"cancelled": True}
    assert record.writer_id == ""
    retry = c.client.request(c.addr, payload)
    assert retry["cancelled"] is True
    assert retry["write"] is False
    if follower:
        assert mgr.complete("writer", writer["reservation_id"]) == (True, True)


def test_refresh_is_idempotent_and_rejects_stale_ids(live_consumer):
    c = live_consumer
    mgr = c.worker._reservations
    res = c.client.request(c.addr, _reserve_payload("t", "h"))
    rid = res["reservation_id"]
    assert mgr.cancel("t", rid, abandon=True, refresh=True)
    assert not mgr.cancel("t", "stale")
    assert mgr.cancel("t", rid, abandon=True, refresh=True)
    retry = _reserve_and_complete(c.client, c.addr, "t", "h")
    assert retry["write"] is True
    assert retry["reservation_id"] != rid
    assert not mgr.cancel("t", rid, abandon=True, refresh=True)
    assert not mgr.cancel("t", rid)


@pytest.mark.parametrize("abandon", [False, True])
def test_terminal_cancel_after_ready_expiry_blocks_retry(live_consumer, abandon):
    c = live_consumer
    mgr = c.worker._reservations
    res = _reserve_and_complete(c.client, c.addr, "t", "h")
    # Keep the control server from draining the failure event.
    with c.worker._consumer_memory.lock:
        record = mgr.status("t")
        record.expires_at = 0
        assert mgr.expire() == 1
        assert record.state is ConsumerReservationState.EXPIRED
        deadline = time.monotonic() + config_mod._RESERVATION_TTL_SECONDS
        assert mgr.cancel("t", res["reservation_id"], abandon=abandon)
        assert record.expires_at >= deadline
        assert mgr.cancel("t", res["reservation_id"], abandon=abandon)
        failed = ReservationEvent("t", False, "h", "EC producer abandoned push")
        assert mgr.drain_events() == ([failed] if abandon else [])

    retry = c.client.request(c.addr, _reserve_payload("t", "h"))
    assert retry["cancelled"] is True
    assert retry["write"] is False


@pytest.mark.parametrize("finish", ["complete", "refresh"])
def test_terminal_cancel_during_expiry_protects_writer_until_release(
    live_consumer, finish
):
    c = live_consumer
    mgr = c.worker._reservations
    payload = _reserve_payload("t", "h")
    res = c.client.request(c.addr, payload)
    record = mgr.status("t")
    allocation = record.allocation
    assert allocation is not None
    record.expires_at = 0
    mgr.expire()
    assert record.state is ConsumerReservationState.EXPIRE_PENDING

    assert mgr.cancel("t", "")
    assert record.state is ConsumerReservationState.CANCEL_PENDING
    assert mgr.cancel("t", "")
    assert record.allocation is allocation
    assert not mgr.wait_for_writers(timeout=0)
    if finish == "refresh":
        with c.worker._consumer_memory.lock:
            assert mgr.cancel("t", res["reservation_id"], abandon=True, refresh=True)
            assert mgr.drain_events() == []
    else:
        assert mgr.complete("t", res["reservation_id"]) == (True, False)
    assert mgr.wait_for_writers(timeout=0)
    assert record.state is ConsumerReservationState.CANCELLED
    assert record.allocation is None
    retry = c.client.request(c.addr, payload)
    assert retry["cancelled"] is True
    assert retry["write"] is False


@pytest.mark.parametrize(
    "pending",
    [ConsumerReservationState.EXPIRE_PENDING, ConsumerReservationState.CANCEL_PENDING],
)
def test_abandon_pending_writer_releases_slot_and_reports_failure(
    live_consumer, pending
):
    c = live_consumer
    mgr = c.worker._reservations
    res = c.client.request(c.addr, _reserve_payload("t", "h"))
    record = mgr.status("t")
    if pending is ConsumerReservationState.EXPIRE_PENDING:
        record.expires_at = 0
        mgr.expire()
    else:
        assert mgr.cancel("t", "")
    assert record.state is pending
    with c.worker._consumer_memory.lock:
        assert mgr.cancel("t", res["reservation_id"], abandon=True)
        assert mgr.drain_events() == [
            ReservationEvent("t", False, "h", "EC producer abandoned push")
        ]
    assert record.state is ConsumerReservationState.CANCELLED
    assert record.allocation is None
    assert mgr.wait_for_writers(timeout=0)


def _reserve_stale_batch(producer, addr: str, key: str):
    """Age one reservation before dispatching a two-item batch."""
    cache = {
        key: torch.zeros(SHAPE, dtype=torch.bfloat16),
        "live": torch.ones(SHAPE, dtype=torch.bfloat16),
    }
    pushes = [ECMooncakePushSpec(k, NBYTES, SHAPE, "bfloat16", addr, k) for k in cache]
    producer.start_save_caches(ECMooncakeConnectorMetadata(pushes=pushes), cache)
    records = producer._producer_pushes._records
    first, live = records[key], records["live"]
    (stale,) = first.reservation_future.result(timeout=5)
    live.reservation_future.result(timeout=5)
    stale["_received_at"] -= worker_mod._RESERVATION_REFRESH_SECONDS
    return first, live, cache["live"]


def test_stale_refresh_preserves_promoted_follower_and_batch_mate(
    live_consumer, monkeypatch, request
):
    """Refreshing a promoted follower keeps its lease and lets its batch mate write."""
    c = live_consumer
    mgr = c.worker._reservations
    writer = c.client.request(c.addr, _reserve_payload("writer", "shared"))
    producer = _make_producer(c.cfg, monkeypatch, request)
    follower, live, expected = _reserve_stale_batch(producer, c.addr, "shared")
    assert mgr.status("shared").writer_id == "writer"
    assert mgr.complete("writer", writer["reservation_id"]) == (True, True)
    deadline = time.monotonic() + config_mod._RESERVATION_TTL_SECONDS

    producer.build_connector_worker_meta()
    assert follower.batch_future is not None
    assert live.batch_future is follower.batch_future
    follower.batch_future.result(timeout=5)
    assert follower.error is None and live.error is None
    promoted = follower.reservations[0]
    assert promoted["ready"] is True
    assert promoted["write"] is False
    assert promoted["cancelled"] is False
    assert mgr.status("shared").expires_at >= deadline
    assert mgr.take("shared", "shared") is mgr.take("writer", "shared")
    assert torch.equal(mgr.take("live", "live").tensor, expected)


def test_refresh_cancels_promoted_follower_invalidated_by_reset(live_consumer):
    c = live_consumer
    mgr = c.worker._reservations
    writer = c.client.request(c.addr, _reserve_payload("writer", "shared"))
    payload = _reserve_payload("follower", "shared")
    follower = c.client.request(c.addr, payload)
    assert mgr.complete("writer", writer["reservation_id"]) == (True, True)
    assert mgr.status("follower").state is ConsumerReservationState.READY
    c.worker.reset()

    refresh = make_cancel_request(
        "follower", follower["reservation_id"], abandon=True, refresh=True
    )
    assert c.client.request(c.addr, refresh) == {"cancelled": True}
    assert mgr.status("follower") is None
    _wait_for_transfer_state(c.sched, "follower", SchedulerTransferState.UNAVAILABLE)
    req = _request("req-follower", ("shared", "follower"))
    assert _wait_for_unavailable(c.sched, req) == {"req-follower"}

    retry = c.client.request(c.addr, payload)
    assert retry["cancelled"] is True
    assert retry["ready"] is False
    assert retry["write"] is False


def test_late_refresh_of_cancelled_push_preserves_live_batch_mate(
    live_consumer, monkeypatch, request
):
    """A cancelled reservation stays cancelled while its batch mate completes."""
    c = live_consumer
    mgr = c.worker._reservations
    producer = _make_producer(c.cfg, monkeypatch, request)
    cancelled, live, expected = _reserve_stale_batch(producer, c.addr, "cancelled")
    assert mgr.cancel("cancelled", "")
    assert mgr.status("cancelled").state is ConsumerReservationState.CANCEL_PENDING

    producer.build_connector_worker_meta()
    assert cancelled.batch_future is not None
    assert live.batch_future is cancelled.batch_future
    cancelled.batch_future.result(timeout=5)
    assert live.error is None
    assert cancelled.error is None
    assert cancelled.reservations[0]["cancelled"] is True
    assert cancelled.reservations[0]["write"] is False
    assert torch.equal(mgr.take("live", "live").tensor, expected)


@pytest.mark.parametrize("batch", [False, True])
def test_conflicting_duplicate_reserve_does_not_poison_active_transfer(
    live_consumer, monkeypatch, request, batch
):
    c = live_consumer
    res = c.client.request(c.addr, _reserve_payload("t1", "h1"))
    req = _request("req-1", ("h1", "t1"))
    assert not c.sched.ensure_cache_available(req, 0)

    producer = _make_producer(c.cfg, monkeypatch, request, retry_timeout_s=0.1)
    pushes = [
        ECMooncakePushSpec("h-other", NBYTES, SHAPE, "bfloat16", c.addr, "t1", "p1")
    ]
    images = {"h-other": torch.full(SHAPE, 9, dtype=torch.bfloat16)}
    if batch:
        pushes.append(
            ECMooncakePushSpec("h-extra", NBYTES, SHAPE, "bfloat16", c.addr, "t2", "p2")
        )
        images["h-extra"] = torch.full(SHAPE, 8, dtype=torch.bfloat16)
    producer.start_save_caches(ECMooncakeConnectorMetadata(pushes=pushes), images)
    deadline = time.monotonic() + 5.0
    while producer.build_connector_worker_meta().pending_saves:
        assert time.monotonic() < deadline
        time.sleep(0.005)

    time.sleep(0.05)
    assert c.worker._reservations.status("t1") is not None
    c.sched._drain_pending = True
    assert not c.sched.ensure_cache_available(req, 0)
    assert c.sched.take_unavailable_requests() == set()
    assert c.sched._transfers.get("t1").state is SchedulerTransferState.WAITING_EVENT

    complete_reply = c.client.request(
        c.addr,
        {
            "op": "complete",
            "transfer_id": "t1",
            "reservation_id": res["reservation_id"],
        },
    )
    assert complete_reply["completed"] is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        c.sched._drain_pending = True
        c.sched.ensure_cache_available(req, 0)
        if c.sched._transfers.get("t1").state is SchedulerTransferState.LOADING:
            break
        time.sleep(0.005)
    assert c.sched._transfers.get("t1").state is SchedulerTransferState.LOADING


def _wait_for_transfer_state(
    sched: scheduler_mod.ECMooncakeScheduler,
    transfer_id: str,
    state: SchedulerTransferState,
) -> None:
    rec = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        sched._drain_pending = True
        sched._drain_push_notifications()
        rec = sched._transfers.get(transfer_id)
        if rec is not None and rec.state is state:
            return
        time.sleep(0.005)
    pytest.fail(f"Expected {transfer_id} to reach {state}, last record: {rec}")


def test_abandon_after_ready_event_fails_fast_without_dispatching_load(live_consumer):
    c = live_consumer
    res = _reserve_and_complete(c.client, c.addr, "t-late-abandon", "h-late")
    _wait_for_transfer_state(
        c.sched, "t-late-abandon", SchedulerTransferState.AVAILABLE
    )

    cancel_reply = c.client.request(
        c.addr,
        make_cancel_request("t-late-abandon", res["reservation_id"], abandon=True),
    )
    assert cancel_reply["cancelled"] is True

    # The cancel reply and failure event travel over separate sockets.
    # Wait for the event before the late request can start a load.
    _wait_for_transfer_state(
        c.sched, "t-late-abandon", SchedulerTransferState.UNAVAILABLE
    )
    req = _request("req-late", ("h-late", "t-late-abandon"))
    assert _wait_for_unavailable(c.sched, req) == {"req-late"}
    assert c.sched._transfers.take_loads_to_dispatch() == []


def test_producer_close_aborts_pending_retries_without_deadlock(
    live_consumer, monkeypatch, request
):
    c = live_consumer
    _reserve_and_complete(c.client, c.addr, "t1", "h1")
    _reserve_and_complete(c.client, c.addr, "t2", "h2")

    producer = _make_producer(c.cfg, monkeypatch, request, retry_timeout_s=30.0)
    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec("h3", NBYTES, SHAPE, "bfloat16", c.addr, "t3", "p3")
            ]
        ),
        {},
    )
    time.sleep(0.08)

    t0 = time.monotonic()
    producer.close()
    assert time.monotonic() - t0 < 2.0


def test_partial_tp_shard_failure_fails_fast_and_clears_ready_shards(
    live_tp2_consumer,
):
    tp2 = live_tp2_consumer
    req = _request("req-tp2", ("h-new", "t-new"))
    assert not tp2.sched.ensure_cache_available(req, 0)

    # Shard 0 succeeds; wait until tp2.sched records partial shard readiness.
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-new", "h-new")
    deadline = time.monotonic() + 5.0
    while tp2.sched._event_ready_shards.get("t-new") != {tp2.cfg.control_port}:
        tp2.sched._drain_pending = True
        tp2.sched._drain_push_notifications()
        assert time.monotonic() < deadline
        time.sleep(0.005)

    # Shard 1 emits op='fail' -> fail fast and clear shard 0 readiness.
    tp2.client.request(
        tp2.shard1_addr,
        {
            "op": "fail",
            "transfer_id": "t-new",
            "mm_hash": "h-new",
            "error": "EC consumer buffer pool is full",
        },
    )

    assert _wait_for_unavailable(tp2.sched, req) == {"req-tp2"}
    assert "t-new" not in tp2.sched._event_ready_shards

    tp2.sched.request_finished(req)
    deadline = time.monotonic() + 5.0
    while tp2.shard0._reservations.status("t-new") is not None:
        tp2.sched._poll_pending_cancels()
        assert time.monotonic() < deadline
        time.sleep(0.005)


@pytest.mark.parametrize("outcome", ["retry", "expire", "cancel"])
def test_tp2_rollback_preserves_promoted_follower(
    live_tp2_consumer, monkeypatch, request, outcome
):
    """A promoted shard survives pool-full retries until success or terminal cleanup."""
    tp2 = live_tp2_consumer
    mgr = tp2.shard0._reservations
    writer = tp2.client.request(tp2.shard0_addr, _reserve_payload("writer", "h"))
    _reserve_and_complete(tp2.client, tp2.shard1_addr, "block", "other")
    producer = _make_producer(tp2.cfg, monkeypatch, request)
    send = producer._control_client.request
    promoted = False

    def promote_before_rollback(addr, payload, **kwargs):
        nonlocal promoted
        if payload.get("refresh") and not promoted:
            promoted = True
            assert mgr.complete("writer", writer["reservation_id"]) == (True, True)
        return send(addr, payload, **kwargs)

    monkeypatch.setattr(producer._control_client, "request", promote_before_rollback)
    spec = ECMooncakePushSpec("h", NBYTES, SHAPE, "bfloat16", tp2.shard0_addr, "t", "p")
    pushes = producer._producer_pushes
    record, _ = pushes.reserve(spec, Future)
    # Dequeue the retry at a deterministic time before the dispatcher can run.
    with pushes._lock:
        producer._reserve_batch([record])
        assert isinstance(record.last_retry_error, worker_mod._RetryablePoolFullError)
        retained = record.preserved_reservations[tp2.shard0_addr]
        assert retained["ready"] is True
        assert retained["write"] is False
        assert retained["cancelled"] is False
        assert mgr.status("t").reservation_id == retained["reservation_id"]
        now = record.retry_deadline if outcome == "expire" else record.retry_at
        _, expired = pushes.take_due_retries(now)

    if outcome == "retry":
        tp2.client.request(tp2.shard1_addr, make_cancel_request("block"))
        producer._reserve_batch([record])
        shard0, shard1 = record.reservation_future.result(timeout=5)
        assert shard0 == retained and shard1["write"]
        expected = torch.ones(SHAPE, dtype=torch.bfloat16)
        producer.save_caches({"h": expected}, "h")
        producer.build_connector_worker_meta()
        assert record.batch_future is not None
        record.batch_future.result(timeout=5)
        assert mgr.take("t", "h") is mgr.take("writer", "h")
        assert torch.equal(tp2.shard1._reservations.take("t", "h").tensor, expected)
        return

    if outcome == "expire":
        producer._fail_expired_retries(expired)
        with pytest.raises(worker_mod._RetryablePoolFullError):
            record.reservation_future.result(timeout=5)
    else:
        producer.get_finished({"p"})
        assert record.batch_future is not None
        record.batch_future.result(timeout=5)
    assert mgr.status("t") is None
    assert tp2.client.request(tp2.shard0_addr, _reserve_payload("t", "h"))["cancelled"]


def test_tp2_terminal_cancel_after_pool_full_rollback_blocks_retry(
    live_tp2_consumer, monkeypatch, request
):
    tp2 = live_tp2_consumer
    _reserve_and_complete(tp2.client, tp2.shard1_addr, "block", "other")
    producer = _make_producer(tp2.cfg, monkeypatch, request)
    spec = ECMooncakePushSpec("h", NBYTES, SHAPE, "bfloat16", tp2.shard0_addr, "t", "p")

    # Run the first attempt synchronously so cancellation lands after rollback.
    (error,) = producer._reserve_remote_many([spec])
    assert isinstance(error, worker_mod._RetryablePoolFullError)
    assert error.retryable_shards == [tp2.shard1_addr]
    shard0 = error.results[0]
    assert shard0 is not None and shard0["write"] is True
    rolled_back = tp2.shard0._reservations._records["t"]
    assert rolled_back.state is ConsumerReservationState.EXPIRED
    replies = [
        tp2.client.request(addr, make_cancel_request("t"))
        for addr in (tp2.shard0_addr, tp2.shard1_addr)
    ]
    assert replies == [{"cancelled": True}, {"cancelled": True}]
    freed = tp2.client.request(tp2.shard1_addr, make_cancel_request("block"))
    assert freed == {"cancelled": True}

    producer.start_save_caches(
        ECMooncakeConnectorMetadata(pushes=[spec]),
        {"h": torch.ones(SHAPE, dtype=torch.bfloat16)},
    )
    record = producer._producer_pushes._records["t"]
    retry = record.reservation_future.result(timeout=5)
    producer.build_connector_worker_meta()
    assert record.batch_future is not None
    record.batch_future.result(timeout=5)
    assert record.error is None
    assert [shard["write"] for shard in retry] == [False, False]
    assert [shard["cancelled"] for shard in retry] == [True, True]
    assert tp2.shard0._reservations.status("t") is None


def test_tp2_shared_mm_hash_pool_full_both_requests_recover_via_backoff(
    live_tp2_consumer, monkeypatch, request
):
    """In TP=2 with writer A + follower B sharing one mm_hash on shard 0 while
    shard 1 is transiently full, retry cleanup detaches B before A so both
    recover once shard 1 frees."""
    tp2 = live_tp2_consumer
    block_res = _reserve_and_complete(tp2.client, tp2.shard1_addr, "t-block", "h-block")

    req_a = _request("req-a", ("h-shared", "t-a"))
    req_b = _request("req-b", ("h-shared", "t-b"))
    assert not tp2.sched.ensure_cache_available(req_a, 0)
    assert not tp2.sched.ensure_cache_available(req_b, 0)

    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=3.0)
    expected = torch.full(SHAPE, 6, dtype=torch.bfloat16)
    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec(
                    "h-shared",
                    NBYTES,
                    SHAPE,
                    "bfloat16",
                    tp2.shard0_addr,
                    "t-a",
                    "p-a",
                ),
                ECMooncakePushSpec(
                    "h-shared",
                    NBYTES,
                    SHAPE,
                    "bfloat16",
                    tp2.shard0_addr,
                    "t-b",
                    "p-b",
                ),
            ]
        ),
        {"h-shared": expected},
    )
    producer.build_connector_worker_meta()

    # Attempt 0 hits shard 1 pool-full; neither A nor follower B may fail.
    time.sleep(0.08)
    tp2.sched._drain_pending = True
    assert not tp2.sched.ensure_cache_available(req_a, 0)
    assert not tp2.sched.ensure_cache_available(req_b, 0)
    assert tp2.sched.take_unavailable_requests() == set()

    # Free shard 1 -> both A and B recover and load h-shared cleanly.
    tp2.client.request(
        tp2.shard1_addr,
        make_cancel_request("t-block", block_res["reservation_id"], abandon=False),
    )
    s0_cache: dict[str, torch.Tensor] = {}
    s1_cache: dict[str, torch.Tensor] = {}
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        tp2.sched._drain_pending = True
        a_ready = tp2.sched.ensure_cache_available(req_a, 0)
        b_ready = tp2.sched.ensure_cache_available(req_b, 0)
        if a_ready and b_ready:
            break
        meta = tp2.sched.build_connector_meta(SchedulerOutput.make_empty())
        assert isinstance(meta, ECMooncakeConnectorMetadata)
        if meta.loads:
            tp2.shard0.start_load_caches(meta, s0_cache)
            tp2.shard1.start_load_caches(meta, s1_cache)
            tp2.sched.update_connector_output(
                ECConnectorOutput(
                    ec_connector_worker_meta=tp2.shard0.build_connector_worker_meta()
                )
            )
        time.sleep(0.005)

    assert tp2.sched.ensure_cache_available(req_a, 0)
    assert tp2.sched.ensure_cache_available(req_b, 0)
    assert tp2.sched.take_unavailable_requests() == set()
    assert torch.equal(s0_cache["h-shared"], expected)
    assert torch.equal(s1_cache["h-shared"], expected)


def test_tp2_pool_full_cleanup_failure_still_fails_fast_via_rejecting_shard(
    live_tp2_consumer, monkeypatch, request
):
    tp2 = live_tp2_consumer
    _reserve_and_complete(tp2.client, tp2.shard1_addr, "t-block", "h-block")

    req = _request("req-cleanup-fail", ("h-cf", "t-cf"))
    assert not tp2.sched.ensure_cache_available(req, 0)

    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=3.0)

    def broken_cleanup(*args, **kwargs):
        raise RuntimeError("simulated shard 0 cleanup timeout")

    monkeypatch.setattr(producer, "_retry_cancel_reservations", broken_cleanup)
    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec(
                    "h-cf",
                    NBYTES,
                    SHAPE,
                    "bfloat16",
                    tp2.shard0_addr,
                    "t-cf",
                    "p-cf",
                )
            ]
        ),
        {"h-cf": torch.full(SHAPE, 4, dtype=torch.bfloat16)},
    )
    producer.build_connector_worker_meta()

    # Shard 1 reports failure while shard 0 is handed off for cleanup.
    t0 = time.monotonic()
    assert _wait_for_unavailable(tp2.sched, req) == {"req-cleanup-fail"}
    assert time.monotonic() - t0 < 2.0

    deadline = time.monotonic() + 5.0
    while tp2.shard0._reservations.status("t-cf") is not None:
        assert time.monotonic() < deadline
        time.sleep(0.005)


def _seed_evictable_resident(tp2, transfer_id: str, mm_hash: str) -> None:
    """Populate shard 0 with an unpinned, zero-lease resident entry."""
    _reserve_and_complete(tp2.client, tp2.shard0_addr, transfer_id, mm_hash)
    tp2.shard0._reservations.take(transfer_id, mm_hash)
    tp2.shard0._reservations.retire_stale({}, freed=[mm_hash])


def test_tp2_ready_shard_reused_on_retry_and_reclaimable_after_cleanup(
    live_tp2_consumer, monkeypatch, request
):
    """In TP=2 when shard 0 hits a resident cache entry (READY) and shard 1 is
    full, retries reuse shard 0's preserved READY reservation without sending
    reserve again, and retry cleanup releases the resident lease so shard 0's
    buffer is immediately reclaimable."""
    tp2 = live_tp2_consumer

    # Fill shard 0's 2 slots (evictable resident h-res + active h-s0-fill) and
    # shard 1's 1 slot so shard 1 transiently rejects with pool-full.
    _seed_evictable_resident(tp2, "t-seed", "h-res")
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-s0-fill", "h-s0-fill")
    s1_block = _reserve_and_complete(
        tp2.client, tp2.shard1_addr, "t-s1-block", "h-s1-block"
    )

    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=3.0)
    reserve_counts: dict[str, int] = {tp2.shard0_addr: 0, tp2.shard1_addr: 0}
    orig_request = producer._control_client.request

    def counting_request(addr, payload, **kwargs):
        if payload.get("op") in {"reserve", "reserve_batch"}:
            reserve_counts[addr] = reserve_counts.get(addr, 0) + 1
        return orig_request(addr, payload, **kwargs)

    monkeypatch.setattr(producer._control_client, "request", counting_request)

    # Part A: retry reuses shard 0's READY reservation and recovers when shard 1
    # frees a slot.
    req_ok = _request("req-ok", ("h-res", "t-ok"))
    assert not tp2.sched.ensure_cache_available(req_ok, 0)
    expected = torch.full(SHAPE, 5, dtype=torch.bfloat16)
    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec(
                    "h-res", NBYTES, SHAPE, "bfloat16", tp2.shard0_addr, "t-ok", "p-ok"
                )
            ]
        ),
        {"h-res": expected},
    )
    producer.build_connector_worker_meta()

    deadline = time.monotonic() + 5.0
    while reserve_counts[tp2.shard1_addr] < 2:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert reserve_counts[tp2.shard0_addr] == 1
    assert tp2.shard0._consumer_memory._residents._entries["h-res"].leases == 1

    tp2.client.request(
        tp2.shard1_addr,
        make_cancel_request("t-s1-block", s1_block["reservation_id"], abandon=False),
    )
    s0_cache: dict[str, torch.Tensor] = {}
    s1_cache: dict[str, torch.Tensor] = {}
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        tp2.sched._drain_pending = True
        if tp2.sched.ensure_cache_available(req_ok, 0):
            break
        meta = tp2.sched.build_connector_meta(SchedulerOutput.make_empty())
        assert isinstance(meta, ECMooncakeConnectorMetadata)
        if meta.loads:
            tp2.shard0.start_load_caches(meta, s0_cache)
            tp2.shard1.start_load_caches(meta, s1_cache)
            tp2.sched.update_connector_output(
                ECConnectorOutput(
                    ec_connector_worker_meta=tp2.shard0.build_connector_worker_meta()
                )
            )
        time.sleep(0.005)
    assert tp2.sched.ensure_cache_available(req_ok, 0)
    assert reserve_counts[tp2.shard0_addr] == 1
    assert torch.equal(s1_cache["h-res"], expected)

    # Part B: retry budget exhaustion without source_tensor cancels shard 0's
    # preserved READY reservation, leaving the resident buffer reclaimable.
    tp2.sched.request_finished(req_ok)
    s0_cache.clear()
    tp2.shard0._reservations.retire_stale(s0_cache, freed=["h-res"])
    tp2.shard1._reservations.retire_stale({}, freed=["h-res"])
    _seed_evictable_resident(tp2, "t-seed-b", "h-res-b")
    _reserve_and_complete(tp2.client, tp2.shard1_addr, "t-s1-block2", "h-s1-block2")

    exhaust_prod = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=0.12)
    exhaust_counts: dict[str, int] = {tp2.shard0_addr: 0, tp2.shard1_addr: 0}
    orig_exhaust_req = exhaust_prod._control_client.request

    def counting_exhaust(addr, payload, **kwargs):
        if payload.get("op") in {"reserve", "reserve_batch"}:
            exhaust_counts[addr] = exhaust_counts.get(addr, 0) + 1
        return orig_exhaust_req(addr, payload, **kwargs)

    monkeypatch.setattr(exhaust_prod._control_client, "request", counting_exhaust)

    req_ex = _request("req-ex", ("h-res-b", "t-ex"))
    assert not tp2.sched.ensure_cache_available(req_ex, 0)
    exhaust_prod.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec(
                    "h-res-b",
                    NBYTES,
                    SHAPE,
                    "bfloat16",
                    tp2.shard0_addr,
                    "t-ex",
                    "p-ex",
                )
            ]
        ),
        {},
    )
    exhaust_prod.build_connector_worker_meta()

    assert _wait_for_unavailable(tp2.sched, req_ex) == {"req-ex"}
    assert exhaust_counts[tp2.shard0_addr] == 1
    assert exhaust_counts[tp2.shard1_addr] >= 2
    assert tp2.shard0._reservations.status("t-ex") is None

    reclaimed_res = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-reclaim", "h-reclaim")
    )
    assert reclaimed_res["write"] is True


def test_expired_retry_fails_before_dispatch_and_at_task_start(
    live_tp2_consumer, monkeypatch, request
):
    """Expired retries must never dispatch another reserve RPC: schedule_retry
    rejects next_retry_at >= retry_deadline, take_due_retries splits out
    expired entries before dispatch, and _reserve_batch rechecks the deadline
    after executor queueing."""
    tp2 = live_tp2_consumer
    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=1.0)
    mgr = producer._producer_pushes

    # 1. schedule_retry never clamps retry_at onto retry_deadline, and
    # take_due_retries separates expired records from due ones before dispatch.
    spec_unit = ECMooncakePushSpec(
        "h-unit", NBYTES, SHAPE, "bfloat16", tp2.shard0_addr, "t-unit", "p-unit"
    )
    rec_unit, _ = mgr.reserve(spec_unit, Future)
    assert mgr.schedule_retry(rec_unit, 10.0, 0.08, initial_delay_s=0.05) is True
    assert rec_unit.retry_at == pytest.approx(10.05)
    assert rec_unit.retry_at < rec_unit.retry_deadline

    due, expired = mgr.take_due_retries(10.08)
    assert due == {}
    assert expired == [rec_unit]
    assert mgr.schedule_retry(rec_unit, 10.05, 0.08, initial_delay_s=0.05) is False
    rec_unit.reservation_future.set_result([])

    # 2. _reserve_batch rechecks retry_deadline at task start: zero reserve RPCs
    # are sent, preserved READY shard is cancelled, and buffer is reclaimable.
    _seed_evictable_resident(tp2, "t-seed-exp", "h-exp")
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-fill-exp", "h-fill-exp")
    ready_res = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-queued", "h-exp")
    )
    assert ready_res["ready"] is True

    req_queued = _request("req-queued", ("h-exp", "t-queued"))
    assert not tp2.sched.ensure_cache_available(req_queued, 0)

    spec_q = ECMooncakePushSpec(
        "h-exp", NBYTES, SHAPE, "bfloat16", tp2.shard0_addr, "t-queued", "p-queued"
    )
    rec_q, _ = mgr.reserve(spec_q, Future)
    rec_q.retry_deadline = time.monotonic() - 0.01
    rec_q.retryable_shards = [tp2.shard1_addr]
    rec_q.preserved_reservations = {
        tp2.shard0_addr: {**ready_res, "addr": tp2.shard0_addr}
    }

    def forbid_reserve(*args, **kwargs):
        raise AssertionError("Expired retry must not dispatch a reserve RPC")

    monkeypatch.setattr(producer, "_reserve_remote_many", forbid_reserve)
    producer._reserve_batch([rec_q])

    assert rec_q.reservation_future.done()
    assert isinstance(rec_q.reservation_future.exception(), Exception)
    assert tp2.shard0._reservations.status("t-queued") is None
    assert _wait_for_unavailable(tp2.sched, req_queued) == {"req-queued"}

    reclaimed = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-after-exp", "h-after-exp")
    )
    assert reclaimed["write"] is True


def test_retry_rpc_timeout_capped_by_remaining_budget(
    live_consumer, monkeypatch, request
):
    """A retry reserve RPC must be bounded by the remaining retry budget rather
    than waiting for the full control_timeout_ms."""
    port = get_open_port()
    addr = f"tcp://127.0.0.1:{port}"
    stop = threading.Event()
    started = threading.Event()

    def slow_server() -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 50)
        sock.bind(addr)
        started.set()
        try:
            while not stop.is_set():
                try:
                    frames = sock.recv_multipart()
                except zmq.Again:
                    continue
                identity, empty, payload = frames[0], frames[1], frames[2]
                op = json.loads(payload.decode("utf-8")).get("op")
                if op == "peers":
                    reply = {"ok": True, "result": {"ports": [port]}}
                    sock.send_multipart(
                        [identity, empty, json.dumps(reply).encode("utf-8")]
                    )
                elif op == "cancel":
                    reply = {"ok": True, "result": {"cancelled": True}}
                    sock.send_multipart(
                        [identity, empty, json.dumps(reply).encode("utf-8")]
                    )
        finally:
            sock.close()
            ctx.term()

    server_thread = threading.Thread(target=slow_server, daemon=True)
    server_thread.start()
    request.addfinalizer(lambda: (stop.set(), server_thread.join(timeout=2.0)))
    assert started.wait(timeout=2.0)

    cfg = replace(live_consumer.cfg, control_timeout_ms=5000)
    producer = _make_producer(cfg, monkeypatch, request, retry_timeout_s=0.15)
    assert producer._control_client.discover_shards(addr) == [addr]

    spec = ECMooncakePushSpec("h-slow", NBYTES, SHAPE, "bfloat16", addr, "t-slow", "p1")
    rec, _ = producer._producer_pushes.reserve(spec, Future)
    rec.retry_deadline = time.monotonic() + 0.15

    t0 = time.monotonic()
    producer._reserve_batch([rec])
    elapsed = time.monotonic() - t0

    assert rec.reservation_future.done()
    assert rec.reservation_future.exception() is not None
    assert elapsed < 1.5


@pytest.mark.parametrize("reserve_succeeds", [False, True])
def test_tp2_pool_full_and_unresponsive_shard_fails_fast_without_cleanup_stall(
    live_consumer, monkeypatch, request, reserve_succeeds
):
    """A peer dropping cancel cannot hold up failure with or without an ID."""
    c = live_consumer
    _reserve_and_complete(c.client, c.addr, "t-fill-0", "h-fill-0")
    _reserve_and_complete(c.client, c.addr, "t-fill-1", "h-fill-1")

    shard1_port = get_open_port()
    shard1_addr = f"tcp://127.0.0.1:{shard1_port}"
    c.worker._control_server.peer_ports = [c.cfg.control_port, shard1_port]

    stop = threading.Event()
    started = threading.Event()
    reserve_seen = threading.Event()
    cancel_seen = threading.Event()

    def silent_shard() -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 50)
        sock.bind(shard1_addr)
        started.set()
        try:
            while not stop.is_set():
                try:
                    frames = sock.recv_multipart()
                except zmq.Again:
                    continue
                op = json.loads(frames[2].decode("utf-8")).get("op")
                if op in {"reserve", "reserve_batch"}:
                    reserve_seen.set()
                    if reserve_succeeds:
                        reply = {
                            "ok": True,
                            "result": {"reservation_id": "reserved", "write": True},
                        }
                        sock.send_multipart(
                            [frames[0], frames[1], json.dumps(reply).encode("utf-8")]
                        )
                elif op == "cancel":
                    cancel_seen.set()
        finally:
            sock.close()
            ctx.term()

    thread = threading.Thread(target=silent_shard, daemon=True)
    thread.start()
    request.addfinalizer(lambda: (stop.set(), thread.join(timeout=2.0)))
    assert started.wait(timeout=2.0)

    # control_timeout_ms=1000ms: reserve timeout is ~1.0s, while 2 synchronous
    # cancel timeouts would add another ~2.0s (~3.0s total).
    cfg = replace(c.cfg, control_timeout_ms=1000)
    producer = _make_producer(cfg, monkeypatch, request, retry_timeout_s=0.15)

    req = _request("req-silent-shard", ("h-silent", "t-silent"))
    assert not c.sched.ensure_cache_available(req, 0)

    t0 = time.monotonic()
    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec(
                    "h-silent",
                    NBYTES,
                    SHAPE,
                    "bfloat16",
                    c.addr,
                    "t-silent",
                    "p-silent",
                )
            ]
        ),
        {"h-silent": torch.full(SHAPE, 7, dtype=torch.bfloat16)},
    )
    record = producer._producer_pushes._records["t-silent"]
    producer.build_connector_worker_meta()

    # Decode receives fail-fast via healthy shard 0 and reservation_future
    # settles right after the single reserve timeout, without waiting for
    # shard 1's cancel timeout.
    assert _wait_for_unavailable(c.sched, req, timeout_s=2.0) == {"req-silent-shard"}
    remaining = max(0.0, 2.0 - (time.monotonic() - t0))
    assert record.reservation_future.exception(timeout=remaining) is not None
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert reserve_seen.is_set()
    # Best-effort background cleanup still dispatches cancel to shard 1.
    assert cancel_seen.wait(timeout=1.0)

    # _push_batch / _abandon_pushes must not re-block _io_executor on shard 1.
    deadline = time.monotonic() + 1.0
    while producer._producer_pushes.pending:
        producer.build_connector_worker_meta()
        assert time.monotonic() < deadline
        time.sleep(0.01)

    # close() must wake the stuck background cancel immediately.
    t_close = time.monotonic()
    producer.close()
    assert time.monotonic() - t_close < 0.5


def test_cleanup_capacity_limits_reserve_and_recovers(
    live_tp2_consumer, monkeypatch, request
):
    tp2 = live_tp2_consumer
    blocker = _reserve_and_complete(tp2.client, tp2.shard1_addr, "t-block", "h-block")
    monkeypatch.setattr(worker_mod, "_MAX_OUTSTANDING_RESERVE_CLEANUPS", 1)
    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=0)
    cleanup_started = threading.Event()
    release_cleanup = threading.Event()
    original_cleanup = producer._background_cancel_reservations
    original_request = producer._control_client.request
    reserve_ids = []

    def hold_cleanup(spec, reservations):
        cleanup_started.set()
        assert release_cleanup.wait(timeout=5)
        original_cleanup(spec, reservations)

    def track_reserve(addr, payload, **kwargs):
        if payload["op"] == "reserve":
            reserve_ids.append(payload["transfer_id"])
        return original_request(addr, payload, **kwargs)

    monkeypatch.setattr(producer, "_background_cancel_reservations", hold_cleanup)
    monkeypatch.setattr(producer._control_client, "request", track_reserve)

    specs = [
        ECMooncakePushSpec(name, NBYTES, SHAPE, "bfloat16", tp2.shard0_addr, name, name)
        for name in ("first", "denied", "recovered")
    ]
    rejected_request = _request("req-denied", ("denied", "denied"))
    assert not tp2.sched.ensure_cache_available(rejected_request, 0)

    try:
        first, denied = [
            producer._producer_pushes.reserve(spec, Future)[0] for spec in specs[:2]
        ]
        producer._reserve_batch([first, denied])
        assert cleanup_started.wait(timeout=1)
        assert tp2.shard0._reservations.status("first") is not None
        assert reserve_ids == ["first", "first"]
        assert str(denied.reservation_future.exception(timeout=1)) == (
            "EC reservation cleanup capacity exhausted"
        )
        assert _wait_for_unavailable(tp2.sched, rejected_request) == {"req-denied"}
    finally:
        release_cleanup.set()

    # The slot is returned after the background cancel has freed the buffer.
    assert producer._cleanup_slots.acquire(timeout=5)
    producer._cleanup_slots.release()
    assert tp2.shard0._reservations.status("first") is None
    tp2.client.request(
        tp2.shard1_addr,
        make_cancel_request("t-block", blocker["reservation_id"], abandon=True),
    )
    # A healthy batch can reuse one slot for successive reservations.
    recovered, follower = [
        producer._producer_pushes.reserve(spec, Future)[0]
        for spec in (specs[2], replace(specs[2], transfer_id="follower"))
    ]
    producer._reserve_batch([recovered, follower])
    reservations = recovered.reservation_future.result(timeout=1)
    follower_reservations = follower.reservation_future.result(timeout=1)
    assert [entry["write"] for entry in reservations] == [True, True]
    assert [entry["write"] for entry in follower_reservations] == [False, False]
    producer._retry_cancel_reservations(follower.spec, follower_reservations)
    producer._retry_cancel_reservations(recovered.spec, reservations)


def test_scheduler_close_does_not_wait_for_an_unresponsive_shard(
    live_consumer, monkeypatch, request
):
    """A control request without a reply cannot hold up close()."""
    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as silent_shard:
        silent_shard.setsockopt(zmq.LINGER, 0)
        port = silent_shard.bind_to_random_port("tcp://127.0.0.1")
        cfg = replace(live_consumer.cfg, control_addr=f"tcp://127.0.0.1:{port}")
        monkeypatch.setattr(
            config_mod.MooncakeECConfig,
            "from_vllm_config",
            classmethod(lambda cls, v: cfg),
        )
        sched = scheduler_mod.ECMooncakeScheduler(SimpleNamespace(model_config=None))
        request.addfinalizer(sched.close)
        sched.ensure_cache_available(_request("req", ("h", "t")), 0)
        assert silent_shard.poll(timeout=5000)

        timeout_s = cfg.control_timeout_ms / 1000
        t0 = time.monotonic()
        sched.close()
        assert time.monotonic() - t0 < timeout_s / 2

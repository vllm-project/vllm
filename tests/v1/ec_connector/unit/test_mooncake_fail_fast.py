# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Mooncake EC bounded pool-full retry and fail-fast failure events."""

import contextlib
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
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransferState,
)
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
            SimpleNamespace(
                identifier=mm_hash,
                mm_position=SimpleNamespace(offset=10 * i, length=10),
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


def test_abandon_after_ready_event_fails_fast_without_dispatching_load(live_consumer):
    c = live_consumer
    res = _reserve_and_complete(c.client, c.addr, "t-late-abandon", "h-late")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        c.sched._drain_pending = True
        c.sched._drain_push_notifications()
        rec = c.sched._transfers.get("t-late-abandon")
        if rec is not None and rec.state is SchedulerTransferState.AVAILABLE:
            break
        time.sleep(0.005)
    assert (
        c.sched._transfers.get("t-late-abandon").state
        is SchedulerTransferState.AVAILABLE
    )

    cancel_reply = c.client.request(
        c.addr,
        make_cancel_request("t-late-abandon", res["reservation_id"], abandon=True),
    )
    assert cancel_reply["cancelled"] is True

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

    # Shard 0 still holds an active reservation, yet shard 1 (which returned
    # retryable pool-full) receives op='fail' and fails the request fast.
    t0 = time.monotonic()
    assert _wait_for_unavailable(tp2.sched, req) == {"req-cleanup-fail"}
    assert time.monotonic() - t0 < 2.0

    tp2.sched.request_finished(req)
    deadline = time.monotonic() + 5.0
    while True:
        tp2.sched._poll_pending_cancels()
        st = tp2.shard0._reservations.status("t-cf")
        if st is not None and st.state is ConsumerReservationState.CANCEL_PENDING:
            break
        assert time.monotonic() < deadline
        time.sleep(0.005)
    tp2.shard0._reservations.cancel("t-cf", "", abandon=True)


def test_tp2_ready_shard_reused_on_retry_and_reclaimable_after_cleanup(
    live_tp2_consumer, monkeypatch, request
):
    """In TP=2 when shard 0 hits a resident cache entry (READY) and shard 1 is
    full, retries reuse shard 0's preserved READY reservation without sending
    reserve again, and retry cleanup (exhaustion or cancellation) releases the
    resident lease so shard 0's buffer is immediately reclaimable."""
    tp2 = live_tp2_consumer

    # Seed shard 0 with an evictable resident h-res plus one active slot so
    # shard 0's 2-slot pool is completely occupied.
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-seed", "h-res")
    tp2.shard0._reservations.take("t-seed", "h-res")
    tp2.shard0._reservations.retire_stale({}, freed=["h-res"])
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-s0-fill", "h-s0-fill")

    # Fill shard 1's single slot so shard 1 transiently rejects with pool-full.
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

    # Retire h-res on both shards, seed a fresh evictable resident h-res-b on
    # shard 0 (unknown to scheduler), and re-fill shard 1's single slot.
    tp2.sched.request_finished(req_ok)
    s0_cache.clear()
    tp2.shard0._reservations.retire_stale(s0_cache, freed=["h-res"])
    tp2.shard1._reservations.retire_stale({}, freed=["h-res"])
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-seed-b", "h-res-b")
    tp2.shard0._reservations.take("t-seed-b", "h-res-b")
    tp2.shard0._reservations.retire_stale({}, freed=["h-res-b"])
    _reserve_and_complete(tp2.client, tp2.shard1_addr, "t-s1-block2", "h-s1-block2")

    # Part B: retry budget exhaustion without source_tensor still cancels
    # shard 0's preserved READY reservation, leaving h-res-b reclaimable.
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

    # Shard 0's pool (2 slots: active t-s0-fill + evictable h-res-b) must be
    # able to reclaim h-res-b immediately without waiting for lease TTL.
    reclaimed_res = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-reclaim", "h-reclaim")
    )
    assert reclaimed_res["write"] is True
    tp2.client.request(
        tp2.shard0_addr,
        make_cancel_request("t-reclaim", reclaimed_res["reservation_id"], abandon=True),
    )

    # Part C: cancelling a parked retry releases its preserved READY shard too.
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-seed2", "h-res2")
    tp2.shard0._reservations.take("t-seed2", "h-res2")
    tp2.shard0._reservations.retire_stale({}, freed=["h-res2"])

    cancel_prod = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=30.0)
    cancel_prod.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec(
                    "h-res2",
                    NBYTES,
                    SHAPE,
                    "bfloat16",
                    tp2.shard0_addr,
                    "t-cancel",
                    "p-cancel",
                )
            ]
        ),
        {},
    )
    deadline = time.monotonic() + 5.0
    while "t-cancel" not in cancel_prod._producer_pushes._retry_ids:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert tp2.shard0._reservations.status("t-cancel") is not None

    cancel_prod.get_finished({"p-cancel"})
    deadline = time.monotonic() + 5.0
    while tp2.shard0._reservations.status("t-cancel") is not None:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    reclaimed_res2 = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-reclaim2", "h-reclaim2")
    )
    assert reclaimed_res2["write"] is True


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

    # Advancing past retry_deadline puts the record into expired, never due.
    due, expired = mgr.take_due_retries(10.08)
    assert due == {}
    assert expired == [rec_unit]

    # A subsequent retry whose backoff reaches retry_deadline is not scheduled.
    assert mgr.schedule_retry(rec_unit, 10.05, 0.08, initial_delay_s=0.05) is False
    rec_unit.reservation_future.set_result([])

    # 2. _reserve_batch rechecks retry_deadline at task start (simulating
    # executor queueing delay): zero reserve RPCs are sent, preserved READY
    # shard is cancelled, and rejecting shard receives fail-fast.
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-seed-exp", "h-exp")
    tp2.shard0._reservations.take("t-seed-exp", "h-exp")
    tp2.shard0._reservations.retire_stale({}, freed=["h-exp"])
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

    # Released READY reservation makes h-exp reclaimable immediately on shard 0.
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
                req = json.loads(payload.decode("utf-8"))
                op = req.get("op")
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
                # For op == "reserve": intentionally withhold reply so the
                # client must time out at the capped retry deadline rather than
                # waiting for the full 5s control_timeout_ms.
        finally:
            sock.close()
            ctx.term()

    server_thread = threading.Thread(target=slow_server, daemon=True)
    server_thread.start()
    request.addfinalizer(lambda: (stop.set(), server_thread.join(timeout=2.0)))
    assert started.wait(timeout=2.0)

    cfg = replace(live_consumer.cfg, control_timeout_ms=5000)
    producer = _make_producer(cfg, monkeypatch, request, retry_timeout_s=0.15)
    # Warm topology discovery so only the reserve RPC is measured.
    assert producer._control_client.discover_shards(addr) == [addr]

    spec = ECMooncakePushSpec("h-slow", NBYTES, SHAPE, "bfloat16", addr, "t-slow", "p1")
    rec, _ = producer._producer_pushes.reserve(spec, Future)
    rec.retry_deadline = time.monotonic() + 0.15

    t0 = time.monotonic()
    producer._reserve_batch([rec])
    elapsed = time.monotonic() - t0

    assert rec.reservation_future.done()
    assert rec.reservation_future.exception() is not None
    # Must fail near the 0.15s remaining budget, nowhere near 5.0s control_timeout_ms.
    assert elapsed < 1.5


def test_queued_retry_cancel_hands_off_ready_lease_without_reserve(
    live_tp2_consumer, monkeypatch, request
):
    """Cancelling a retry after take_due_retries popped it (while queued in
    _control_executor) must hand preserved READY leases to cancel immediately
    and prevent _reserve_batch from issuing a reserve RPC."""
    tp2 = live_tp2_consumer
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-seed-q", "h-q")
    tp2.shard0._reservations.take("t-seed-q", "h-q")
    tp2.shard0._reservations.retire_stale({}, freed=["h-q"])
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-fill-q", "h-fill-q")
    ready_res = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-queued-cancel", "h-q")
    )
    assert ready_res["ready"] is True

    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=5.0)
    mgr = producer._producer_pushes
    spec = ECMooncakePushSpec(
        "h-q",
        NBYTES,
        SHAPE,
        "bfloat16",
        tp2.shard0_addr,
        "t-queued-cancel",
        "p-queued-cancel",
    )
    rec, _ = mgr.reserve(spec, Future)
    now = time.monotonic()
    assert mgr.schedule_retry(
        rec,
        now,
        5.0,
        initial_delay_s=0.01,
        preserved_reservations={
            tp2.shard0_addr: {
                **ready_res,
                "addr": tp2.shard0_addr,
                "_received_at": now,
            }
        },
    )
    due, expired = mgr.take_due_retries(now + 0.02)
    assert expired == []
    assert list(due.values()) == [[rec]]

    # Request cancels while the retry batch is queued on _control_executor.
    producer.get_finished({"p-queued-cancel"})
    deadline = time.monotonic() + 5.0
    while tp2.shard0._reservations.status("t-queued-cancel") is not None:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    # Now the queued _reserve_batch runs: it must issue ZERO reserve RPCs.
    def forbid_reserve(*args, **kwargs):
        raise AssertionError("Cancelled queued retry must not reserve")

    monkeypatch.setattr(producer, "_reserve_remote_many", forbid_reserve)
    producer._reserve_batch([rec])

    # Shard 0 buffer must be immediately reclaimable.
    reclaimed = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-reclaim-q", "h-reclaim-q")
    )
    assert reclaimed["write"] is True


def test_stale_preserved_ready_reservation_is_re_reserved_after_ttl(
    live_tp2_consumer, monkeypatch, request
):
    """A preserved READY reservation older than _RESERVATION_REFRESH_SECONDS is
    not blindly reused; it is re-reserved so an expired consumer lease cannot
    return a stale reservation_id."""
    tp2 = live_tp2_consumer
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-seed-ttl", "h-ttl")
    tp2.shard0._reservations.take("t-seed-ttl", "h-ttl")
    tp2.shard0._reservations.retire_stale({}, freed=["h-ttl"])
    ready_res = tp2.client.request(tp2.shard0_addr, _reserve_payload("t-ttl", "h-ttl"))
    assert ready_res["ready"] is True

    # Force consumer-side expiry of t-ttl.
    tp2.shard0._reservations._records["t-ttl"].expires_at = 0.0
    assert tp2.shard0._reservations.expire() >= 1
    assert tp2.shard0._reservations.status("t-ttl") is None

    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=400.0)
    spec = ECMooncakePushSpec(
        "h-ttl", NBYTES, SHAPE, "bfloat16", tp2.shard0_addr, "t-ttl", "p-ttl"
    )
    stale_preserved = {
        tp2.shard0_addr: {
            **ready_res,
            "addr": tp2.shard0_addr,
            "_received_at": time.monotonic()
            - worker_mod._RESERVATION_REFRESH_SECONDS
            - 1.0,
        }
    }
    outcomes = producer._reserve_remote_many([spec], preserved=[stale_preserved])
    assert isinstance(outcomes[0], list)
    s0 = next(s for s in outcomes[0] if s["addr"] == tp2.shard0_addr)
    assert s0["reservation_id"] != ready_res["reservation_id"]
    assert tp2.shard0._reservations.status("t-ttl") is not None


def test_non_head_short_timeout_request_expires_without_grace_stall(request):
    """A short-budget retry queued behind a long-timeout request on the same
    ControlClient peer must time out near its own budget, not wait for the
    1-second grace period."""
    port = get_open_port()
    addr = f"tcp://127.0.0.1:{port}"
    stop = threading.Event()
    started = threading.Event()

    def stall_server() -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 50)
        sock.bind(addr)
        started.set()
        try:
            while not stop.is_set():
                try:
                    sock.recv_multipart()
                except zmq.Again:
                    continue
        finally:
            sock.close()
            ctx.term()

    server = threading.Thread(target=stall_server, daemon=True)
    server.start()
    request.addfinalizer(lambda: (stop.set(), server.join(timeout=2.0)))
    assert started.wait(timeout=2.0)

    client = ControlClient(timeout_ms=5000)
    request.addfinalizer(client.close)

    # Occupy the peer with an active request plus a long-timeout queued request.
    bg_threads = [
        threading.Thread(
            target=lambda: _ignore_exc(client.request, addr, {"op": "status"}),
            daemon=True,
        )
        for _ in range(2)
    ]
    for t in bg_threads:
        t.start()
    time.sleep(0.05)

    t0 = time.monotonic()
    with pytest.raises(zmq.ZMQError):
        client.request(addr, {"op": "status"}, timeout_s=0.06)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.4


def _ignore_exc(fn, *args, **kwargs):
    with contextlib.suppress(Exception):
        fn(*args, **kwargs)


def test_tp2_follower_promoted_to_ready_before_refresh_cancel_releases_lease(
    live_tp2_consumer, monkeypatch, request
):
    """If a follower transitions to READY between reserve and refresh=True
    cleanup (causing refresh=True to fail), fallback abandon=True cleanup must
    still release its resident lease so shard 0's buffer stays reclaimable."""
    tp2 = live_tp2_consumer
    # External writer holds slot 0 on shard 0; fill slot 1 so pool is full.
    writer_res = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-ext-writer", "h-prom")
    )
    assert writer_res["write"] is True
    _reserve_and_complete(tp2.client, tp2.shard0_addr, "t-fill-prom", "h-fill-prom")
    _reserve_and_complete(tp2.client, tp2.shard1_addr, "t-s1-prom", "h-s1-prom")

    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=2.0)
    orig_cancel = producer._retry_cancel_reservations
    promoted = False

    def promote_before_refresh(spec, reservations, *, refresh=False, record=None):
        nonlocal promoted
        if refresh and not promoted:
            promoted = True
            # Writer completes concurrently -> promotes follower t-prom to READY.
            tp2.client.request(
                tp2.shard0_addr,
                {
                    "op": "complete",
                    "transfer_id": "t-ext-writer",
                    "reservation_id": writer_res["reservation_id"],
                },
            )
            # Also cancel the external writer's READY reservation so only the
            # follower holds a lease on h-prom.
            tp2.client.request(
                tp2.shard0_addr,
                make_cancel_request(
                    "t-ext-writer", writer_res["reservation_id"], abandon=True
                ),
            )
        return orig_cancel(spec, reservations, refresh=refresh, record=record)

    monkeypatch.setattr(producer, "_retry_cancel_reservations", promote_before_refresh)

    req_prom = _request("req-prom", ("h-prom", "t-prom"))
    assert not tp2.sched.ensure_cache_available(req_prom, 0)
    producer.start_save_caches(
        ECMooncakeConnectorMetadata(
            pushes=[
                ECMooncakePushSpec(
                    "h-prom",
                    NBYTES,
                    SHAPE,
                    "bfloat16",
                    tp2.shard0_addr,
                    "t-prom",
                    "p-prom",
                )
            ]
        ),
        {},
    )
    producer.build_connector_worker_meta()

    assert _wait_for_unavailable(tp2.sched, req_prom) == {"req-prom"}
    assert promoted is True
    assert tp2.shard0._reservations.status("t-prom") is None

    # Fallback abandon=True released the promoted follower's lease, so h-prom
    # is immediately reclaimable on shard 0.
    reclaimed = tp2.client.request(
        tp2.shard0_addr, _reserve_payload("t-reclaim-prom", "h-reclaim-prom")
    )
    assert reclaimed["write"] is True


def test_pass1_known_cancel_failure_still_cancels_unknown_timed_out_shard(
    live_tp2_consumer, monkeypatch, request
):
    """If pass-1 cancel fails on a known shard in a non-retryable failure,
    pass-2 must still attempt wildcard cancel on any unknown-outcome (timed-out)
    shard belonging to the same record."""
    tp2 = live_tp2_consumer
    producer = _make_producer(tp2.cfg, monkeypatch, request, retry_timeout_s=1.0)
    assert producer._control_client.discover_shards(tp2.shard0_addr) == [
        tp2.shard0_addr,
        tp2.shard1_addr,
    ]

    orig_request = producer._control_client.request
    cancelled_addrs: list[tuple[str, str]] = []

    def scripted_request(addr, payload, **kwargs):
        op = payload.get("op")
        if op == "reserve" and addr == tp2.shard1_addr:
            # Simulate a lost reply after shard 1 may have allocated.
            raise zmq.ZMQError(zmq.EAGAIN)
        if op == "cancel":
            cancelled_addrs.append((addr, str(payload.get("reservation_id", ""))))
            if addr == tp2.shard0_addr:
                raise RuntimeError("simulated shard 0 cancel failure")
            return {"cancelled": True}
        return orig_request(addr, payload, **kwargs)

    monkeypatch.setattr(producer._control_client, "request", scripted_request)

    spec = ECMooncakePushSpec(
        "h-p1p2",
        NBYTES,
        SHAPE,
        "bfloat16",
        tp2.shard0_addr,
        "t-p1p2",
        "p-p1p2",
    )
    outcomes = producer._reserve_remote_many([spec])
    assert isinstance(outcomes[0], Exception)
    # Pass 2 still attempted wildcard cancel on the timed-out shard 1 even
    # though pass 1 failed on shard 0.
    assert (tp2.shard1_addr, "") in cancelled_addrs
    # Clean up the simulated shard 0 reservation directly.
    tp2.shard0._reservations.cancel("t-p1p2", "", abandon=True)

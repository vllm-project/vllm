# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Mooncake EC bounded pool-full retry and fail-fast failure events."""

import ctypes
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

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

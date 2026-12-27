# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A Mooncake EC consumer loads each pushed embedding into the encoder cache as
soon as it arrives, before its request is scheduled, while the engine frees only
entries it scheduled. These tests drive the real scheduler, worker, reservation
manager and receive buffer on CPU (transport faked) and check that a request
finishing before it is scheduled gives its receive-buffer slots back, without
dropping anything a live request needs.

The default buffer holds exactly two embeddings, so a third successful push means an
earlier slot was reclaimed.
"""

import ctypes
import time
import types
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm import SamplingParams
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    config as config_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    scheduler as scheduler_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    worker as worker_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakeLoadSpec,
    ECMooncakePushSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransferState,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.network_utils import get_open_port
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput
from vllm.v1.request import Request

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


class _NoEvents:
    shard_count = 1

    def drain(self, addr):
        return []

    def close(self):
        pass


def mock_mooncake_transfer(monkeypatch):
    for mod in (scheduler_mod, worker_mod):
        monkeypatch.setattr(mod, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(worker_mod, "MooncakeTransfer", _FakeTransfer)


@pytest.fixture
def ec(monkeypatch):
    cfg = config_mod.MooncakeECConfig(
        is_producer=False,
        is_consumer=True,
        protocol="rdma",
        buffer_device="cpu",
        control_host="127.0.0.1",
        control_port=1,
        control_addr="tcp://127.0.0.1:1",
        control_timeout_ms=100,
        push_wait_timeout_s=60.0,
        pool_size=2 * SLOT,
    )
    monkeypatch.setattr(
        config_mod.MooncakeECConfig, "from_vllm_config", classmethod(lambda c, v: cfg)
    )
    mock_mooncake_transfer(monkeypatch)
    monkeypatch.setattr(worker_mod, "get_ip", lambda: "127.0.0.1")
    vllm_config = SimpleNamespace(model_config=None)

    sched = scheduler_mod.ECMooncakeScheduler(vllm_config)
    sched._event_inbox.close()
    sched._event_inbox = _NoEvents()
    worker = worker_mod.ECMooncakeWorker(vllm_config)
    worker._consumer_memory.prepare(torch.device("cpu"))
    # A cancel reaches this rank's own reservation manager, as over the
    # control socket.
    monkeypatch.setattr(
        sched,
        "_cancel_remote",
        lambda addr, transfer_id: worker._reservations.cancel(transfer_id, ""),
    )
    yield _Env(sched, worker)
    sched.close()
    worker.close()


class _Env:
    """One consumer rank: its scheduler, its worker and its encoder cache."""

    def __init__(self, sched, worker):
        self.sched = sched
        self.worker = worker
        self.encoder_cache: dict[str, torch.Tensor] = {}

    def reserve(self, transfer_id, mm_hash):
        record, _ = self.worker._reservations.reserve(
            transfer_id, mm_hash, NBYTES, SHAPE, "bfloat16", torch.bfloat16
        )
        return record

    def push(self, transfer_id, mm_hash):
        """An encoder reserves a slot, writes the embedding, and says so."""
        record = self.reserve(transfer_id, mm_hash)
        assert record is not None, "receive buffer full"
        self.worker._reservations.complete(transfer_id, record.reservation_id)
        assert self.sched._store_pushed_spec(
            {
                "transfer_id": transfer_id,
                "mm_hash": mm_hash,
                "nbytes": NBYTES,
                "shape": SHAPE,
                "dtype": "bfloat16",
            }
        )

    def meta(self, freed=()):
        output = SchedulerOutput.make_empty()
        output.free_encoder_mm_hashes = list(freed)
        return self.sched.build_connector_meta(output)

    def load(self, meta, freed=()):
        # The model runner drops freed entries before the connector runs.
        for mm_hash in freed:
            self.encoder_cache.pop(mm_hash, None)
        self.worker.start_load_caches(meta, self.encoder_cache)

    def report(self):
        self.sched.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=self.worker.build_connector_worker_meta()
            )
        )

    def step(self, freed=()):
        """One engine step: scheduler metadata, worker loads, worker report."""
        meta = self.meta(freed)
        self.load(meta, freed)
        self.report()
        return meta


def _request(request_id, *items):
    """A request whose images are (mm_hash, transfer_id) pairs."""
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


def _prompt_first_request(params):
    return Request(
        request_id="r",
        prompt_token_ids=[1] * 13,
        sampling_params=SamplingParams(extra_args={"ec_transfer_params": params}),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="prompt_embeds",
                identifier="local",
                mm_position=PlaceholderRange(offset=0, length=3),
            ),
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="h",
                mm_position=PlaceholderRange(offset=3, length=10),
            ),
        ],
    )


@pytest.mark.parametrize("abort", [True, False])
def test_prompt_first_cancels_pending_image(ec, abort):
    req = _prompt_first_request({"ec_items": [{"transfer_id": "t"}]})
    assert not ec.sched.ensure_cache_available(req, 0)
    record = ec.sched._transfers.get("t")
    assert record is not None and record.state is SchedulerTransferState.WAITING_EVENT

    if abort:
        ec.sched.request_finished(req)
    else:
        ec.sched.update_state_after_free(req, 1)
    assert record.state is SchedulerTransferState.CANCELLED


@pytest.mark.parametrize("use_prefix", [True, False])
def test_prompt_first_pushes_only_image(monkeypatch, use_prefix):
    mock_mooncake_transfer(monkeypatch)
    config = create_ec_vllm_config(ec_role="ec_producer")
    params = (
        {"transfer_id_prefix": "p"}
        if use_prefix
        else {"ec_items": [{"transfer_id": "t"}]}
    )
    req = _prompt_first_request({"consumer_zmq": "tcp://127.0.0.1:1234", **params})
    sched = scheduler_mod.ECMooncakeScheduler(config)
    try:
        assert sched.ensure_cache_available(req, 0)
        for index in range(len(req.mm_features)):
            sched.update_state_after_alloc(req, index)
        meta = sched.build_connector_meta(SchedulerOutput.make_empty())
        assert isinstance(meta, ECMooncakeConnectorMetadata)
        [push] = meta.pushes
        assert push.mm_hash == "h"
        assert push.transfer_id == ("p:1" if use_prefix else "t")
        _, items = sched.request_finished(req)
        assert items is not None and items["h"]["transfer_id"] == push.transfer_id
        assert "transfer_id" not in items.get("local", {})
    finally:
        sched.close()


def test_mixed_prompt_embeds_only_wait_for_image(ec):
    req = _request("r", ("h", "t"))
    req.mm_features.append(
        MultiModalFeatureSpec(
            data=None,
            modality="prompt_embeds",
            identifier="local",
            mm_position=PlaceholderRange(offset=10, length=3),
        )
    )
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.push("t", "h")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(req, 0)

    # If cancelled before allocation, only the image needs to be dropped.
    ec.sched.request_finished(req)
    assert ec.step().dropped == ["h"]


def test_request_failing_before_scheduling_frees_its_slots(ec):
    # Two of three images arrive and fill the buffer; the third cannot.
    req = _request("r", ("h1", "t1"), ("h2", "t2"), ("h3", "t3"))
    ec.push("t1", "h1")
    ec.push("t2", "h2")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    assert set(ec.encoder_cache) == {"h1", "h2"}
    assert not ec.sched.ensure_cache_available(req, 0)
    assert ec.reserve("t3", "h3") is None

    ec.sched.request_finished(req)  # failed waiting for h3
    meta = ec.step()

    ec.push("t4", "h4")
    ec.push("t5", "h5")
    assert sorted(meta.dropped) == ["h1", "h2", "h3"]  # h3 never landed: a no-op
    assert ec.encoder_cache == {}


def test_a_dropped_image_is_loaded_again_for_a_later_request(ec):
    first = _request("r1", ("h1", "t1"), ("h2", "t2"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(first, 0)
    ec.step()
    ec.sched.request_finished(first)
    ec.step()

    again = _request("r2", ("h1", "t3"))
    assert not ec.sched.ensure_cache_available(again, 0)  # not served stale
    ec.push("t3", "h1")
    assert not ec.sched.ensure_cache_available(again, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(again, 0)
    assert "h1" in ec.encoder_cache


def test_image_shared_with_a_live_request_is_kept(ec):
    first = _request("r1", ("h1", "t1"), ("h2", "t2"))
    second = _request("r2", ("h1", "t3"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(first, 0)
    assert not ec.sched.ensure_cache_available(second, 0)
    ec.step()

    ec.sched.request_finished(first)
    meta = ec.step()

    assert meta.dropped == ["h2"]  # never landed: a no-op
    assert "h1" in ec.encoder_cache
    assert ec.sched.ensure_cache_available(second, 0)


def test_drop_waits_while_a_new_request_needs_the_image(ec):
    first = _request("r1", ("h1", "t1"), ("h2", "t2"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(first, 0)
    ec.step()
    ec.sched.request_finished(first)
    # Same scheduler pass: a new request for the same image shows up before
    # the metadata carrying the drop is built.
    second = _request("r2", ("h1", "t3"))
    assert not ec.sched.ensure_cache_available(second, 0)
    meta = ec.step()

    assert meta.dropped == ["h2"]  # never landed: a no-op
    assert "h1" in ec.encoder_cache
    ec.push("t3", "h1")
    assert not ec.sched.ensure_cache_available(second, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(second, 0)

    # r2 is scheduled and finishes normally; the engine frees h1.
    ec.sched.update_state_after_alloc(second, 0)
    ec.sched.request_finished(second)
    ec.step(freed=["h1"])
    assert ec.encoder_cache == {}
    ec.push("t4", "h4")
    ec.push("t5", "h5")


def test_load_dispatched_before_the_request_finished_is_dropped(ec):
    req = _request("r", ("h1", "t1"), ("h2", "t2"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.load(ec.meta())  # the load lands; its report has not come back yet
    assert "h1" in ec.encoder_cache

    ec.sched.request_finished(req)
    ec.report()
    meta = ec.step()

    ec.push("t3", "h3")
    ec.push("t4", "h4")
    assert sorted(meta.dropped) == ["h1", "h2"]  # h2 never landed: a no-op
    assert ec.encoder_cache == {}


def test_scheduled_request_is_left_to_the_engine(ec):
    req = _request("r", ("h1", "t1"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(req, 0)
    ec.sched.update_state_after_alloc(req, 0)

    ec.sched.request_finished(req)
    meta = ec.step()
    assert meta.dropped == []
    assert "h1" in ec.encoder_cache

    ec.step(freed=["h1"])
    assert ec.encoder_cache == {}
    # The engine's normal free keeps h1 in the buffer for reuse without a push.
    again = _request("r2", ("h1", "t2"))
    assert not ec.sched.ensure_cache_available(again, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(again, 0)


def test_worker_keeps_an_entry_the_receive_buffer_does_not_own(ec):
    req = _request("r", ("h1", "t1"), ("h2", "t2"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    ec.sched.request_finished(req)
    meta = ec.meta()
    assert sorted(meta.dropped) == ["h1", "h2"]  # h2 never landed: a no-op

    local = torch.zeros(SHAPE, dtype=torch.bfloat16)
    ec.encoder_cache["h1"] = local  # e.g. computed by this engine instead
    ec.load(meta)
    assert ec.encoder_cache["h1"] is local


def test_shared_load_whose_record_was_cancelled_is_dropped(ec):
    # A and B share one load of h, made under A's transfer. A is cancelled
    # before the worker's report arrives, which ends A's record, so the
    # report finds no load to settle. B then finishes without loading h.
    a = _request("A", ("h", "tA"))
    b = _request("B", ("h", "tB"))
    ec.push("tA", "h")
    assert not ec.sched.ensure_cache_available(a, 0)
    assert not ec.sched.ensure_cache_available(b, 0)
    ec.load(ec.meta())
    assert "h" in ec.encoder_cache
    report = ec.worker.build_connector_worker_meta()

    ec.sched.request_finished(a)
    ec.sched.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=report))
    ec.sched.request_finished(b)
    ec.step()

    assert ec.encoder_cache == {}
    ec.push("t1", "h1")
    ec.push("t2", "h2")


def test_load_that_timed_out_before_its_report_is_dropped(ec, monkeypatch):
    req = _request("r", ("h", "t"))
    ec.push("t", "h")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.load(ec.meta())
    report = ec.worker.build_connector_worker_meta()

    # The load's deadline passes before its report is processed.
    real = scheduler_mod.time.monotonic
    monkeypatch.setattr(
        scheduler_mod,
        "time",
        types.SimpleNamespace(monotonic=lambda: real() + 120),
    )
    ec.sched._drain_pending = True
    ec.sched.ensure_cache_available(req, 0)
    assert "r" in ec.sched._transfers.take_unavailable_requests()
    ec.sched.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=report))
    ec.sched.request_finished(req)
    ec.step()

    assert ec.encoder_cache == {}
    ec.push("t1", "h1")
    ec.push("t2", "h2")


def test_late_report_does_not_settle_a_newer_load_of_the_same_image(ec):
    # Three steps in flight: the report for the first load of h arrives after
    # h was dropped and a second load of h started.
    first = _request("r1", ("h", "t1"))
    ec.push("t1", "h")
    assert not ec.sched.ensure_cache_available(first, 0)
    ec.load(ec.meta())
    late = ec.worker.build_connector_worker_meta()
    ec.sched.request_finished(first)
    ec.load(ec.meta())
    assert ec.encoder_cache == {}

    second = _request("r2", ("h", "t2"))
    ec.push("t2", "h")
    assert not ec.sched.ensure_cache_available(second, 0)
    meta = ec.meta()
    ec.sched.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=late))
    record = ec.sched._transfers.get("t2")
    assert record.state is SchedulerTransferState.LOADING

    # The second load then fails; the scheduler must not report h ready.
    ec.worker._reservations.cancel("t2", "")
    ec.load(meta)
    ec.report()
    assert record.state is SchedulerTransferState.FAILED
    assert not ec.sched.ensure_cache_available(second, 0)


@pytest.mark.parametrize("shard_count", [1, 2])
@pytest.mark.parametrize("encoded_first", [True, False])
def test_image_without_a_slot_does_not_fail_the_rest_of_its_batch(
    ec, monkeypatch, request, encoded_first, shard_count
):
    cfg = config_mod.MooncakeECConfig.from_vllm_config(None)
    consumers = [ec]
    if shard_count == 2:
        # Only the second shard runs out of space for h3.
        larger = replace(cfg, pool_size=3 * SLOT)
        monkeypatch.setattr(
            config_mod.MooncakeECConfig,
            "from_vllm_config",
            classmethod(lambda c, v: larger),
        )
        worker = worker_mod.ECMooncakeWorker(SimpleNamespace(model_config=None))
        request.addfinalizer(worker.close)
        consumers.insert(0, _Env(None, worker))
        destinations = {}
        reserve = worker._reserve_push_destination

        def track_destination(payload):
            reply = reserve(payload)
            destinations[payload["transfer_id"]] = reply["dst_ptr"]
            return reply

        monkeypatch.setattr(worker, "_reserve_push_destination", track_destination)

    for consumer in consumers:
        consumer.worker._control_port = get_open_port()
        consumer.worker.start_services()
    first = consumers[0].worker
    first._control_server.peer_ports = [c.worker._control_port for c in consumers]
    addr = f"tcp://127.0.0.1:{first._control_port}"
    cfg = replace(
        cfg,
        is_producer=True,
        is_consumer=False,
        control_timeout_ms=10_000,
    )
    monkeypatch.setattr(
        config_mod.MooncakeECConfig, "from_vllm_config", classmethod(lambda c, v: cfg)
    )
    encoder = worker_mod.ECMooncakeWorker(SimpleNamespace(model_config=None))
    request.addfinalizer(encoder.close)
    images = {f"h{i}": torch.full(SHAPE, i, dtype=torch.bfloat16) for i in (1, 2, 3)}
    items = [("h1", "t1"), ("h1", "t2"), ("h2", "t3"), ("h3", "t4")]
    metadata = ECMooncakeConnectorMetadata(
        pushes=[
            ECMooncakePushSpec(
                mm_hash, NBYTES, SHAPE, "bfloat16", addr, tid, request_id=f"req-{tid}"
            )
            for mm_hash, tid in items
        ]
    )
    if encoded_first:
        with ec.worker._consumer_memory.lock:
            encoder.start_save_caches(metadata, images)
    else:
        encoder.start_save_caches(metadata, {})
        encoder._control_executor.shutdown()
        for mm_hash in images:
            encoder.save_caches(images, mm_hash)
    deadline = time.monotonic() + 10
    while encoder.build_connector_worker_meta().pending_saves:
        assert time.monotonic() < deadline
        time.sleep(0.001)

    if shard_count == 2:
        # Before loading h1 and h2, the only available slot must be the
        # one released after the other shard rejected h3.
        assert first._reservations.status("t4") is None
        probe = consumers[0].reserve("probe", "new-image")
        assert probe is not None and probe.allocation is not None
        assert probe.allocation.tensor.data_ptr() == destinations["t4"]
        first._reservations.cancel("probe", probe.reservation_id, abandon=True)

    loads = ECMooncakeConnectorMetadata(
        loads=[
            ECMooncakeLoadSpec(mm_hash, NBYTES, SHAPE, "bfloat16", tid)
            for mm_hash, tid in items[1:]
        ]
    )
    for consumer in consumers:
        consumer.load(loads)
        assert consumer.encoder_cache.keys() == {"h1", "h2"}
        for mm_hash, tensor in consumer.encoder_cache.items():
            assert torch.equal(tensor, images[mm_hash])

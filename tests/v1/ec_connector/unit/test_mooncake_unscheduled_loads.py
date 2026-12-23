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


class _NoEvents:
    shard_count = 1

    def drain(self, addr):
        return []

    def close(self):
        pass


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
    for mod in (scheduler_mod, worker_mod):
        monkeypatch.setattr(mod, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(worker_mod, "MooncakeTransfer", _FakeTransfer)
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

    def push(self, transfer_id, mm_hash, value=None):
        """An encoder reserves a slot, writes the embedding, and says so."""
        record = self.reserve(transfer_id, mm_hash)
        assert record is not None, "receive buffer full"
        if value is not None:
            record.allocation.tensor.fill_(value)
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


def _full(value):
    return torch.full(SHAPE, value, dtype=torch.bfloat16)


def _schedule(ec, request_id, *images):
    req = _request(request_id, *((h, f"t-{h}") for h, _ in images))
    for mm_hash, value in images:
        ec.push(f"t-{mm_hash}", mm_hash, value)
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(req, 0)
    for index in range(len(images)):
        ec.sched.update_state_after_alloc(req, index)
    return req


def _schedule_and_finish(ec, request_id, *images):
    ec.sched.request_finished(_schedule(ec, request_id, *images))


def _finish_cache_hit(ec, request_id, mm_hash):
    req = _request(request_id, (mm_hash, f"t-{request_id}"))
    assert ec.sched.ensure_cache_available(req, 0)
    ec.sched.request_finished(req)


def test_images_the_engine_keeps_give_back_their_slots(ec):
    _schedule_and_finish(ec, "r1", ("h1", 1))
    _schedule_and_finish(ec, "r2", ("h2", 2))
    ec.step()

    ec.push("t3", "h3", 3)
    ec.push("t4", "h4", 4)
    assert ec.step().kept == []
    assert ec.encoder_cache.keys() == {"h1", "h2"}
    for i in (1, 2):
        assert torch.equal(ec.encoder_cache[f"h{i}"], _full(i))


@pytest.mark.parametrize("waits_first", [False, True])
def test_waiting_requests_do_not_hold_slots_of_images_the_engine_keeps(ec, waits_first):
    waiting = [
        _request("r3", ("h1", "t31"), ("h3", "t33")),
        _request("r4", ("h2", "t42"), ("h4", "t44")),
    ]
    if waits_first:
        for req in waiting:
            assert not ec.sched.ensure_cache_available(req, 0)
    running = [_schedule(ec, "r1", ("h1", 1)), _schedule(ec, "r2", ("h2", 2))]
    for req in waiting:
        assert not ec.sched.ensure_cache_available(req, 0)
    for req in running:
        ec.sched.request_finished(req)
    ec.step()

    ec.push("t33", "h3", 3)
    ec.push("t44", "h4", 4)
    for req in waiting:
        assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    for req in waiting:
        assert ec.sched.ensure_cache_available(req, 0)
    for i in (1, 2, 3, 4):
        assert torch.equal(ec.encoder_cache[f"h{i}"], _full(i))


@pytest.mark.parametrize("arrives", ["before_finish", "after_finish"])
@pytest.mark.parametrize("again", [(), (("h1", "t13"),)])
def test_waiting_request_can_reload_an_image_its_own_push_delivered(ec, arrives, again):
    waiting = _request("r1", ("h1", "t11"), ("h2", "t12"), *again)
    other = _request("r2", ("h1", "t21"))
    ec.push("t11", "h1", 1)
    first = waiting if arrives == "before_finish" else other
    assert not ec.sched.ensure_cache_available(first, 0)
    ec.step()

    assert ec.sched.ensure_cache_available(other, 0)
    ec.sched.update_state_after_alloc(other, 0)
    ec.sched.request_finished(other)
    assert not ec.sched.ensure_cache_available(waiting, 0)
    ec.step()
    ec.push("t3", "h3", 3)
    ec.reserve("t4", "h4")

    ec.step(freed=["h1"])
    assert not ec.sched.ensure_cache_available(waiting, 0)
    ec.step()
    assert not ec.sched.take_unavailable_requests()
    assert torch.equal(ec.encoder_cache["h1"], _full(1))


def test_slot_is_released_once_the_last_request_has_used_the_image(ec):
    decoding = _schedule(ec, "r1", ("h1", 1), ("h2", 2))
    for mm_hash in ("h1", "h2"):
        _finish_cache_hit(ec, f"short-{mm_hash}", mm_hash)
    ec.step()
    assert ec.reserve("t3", "h3") is None

    for index in (0, 1):
        ec.sched.update_state_after_free(decoding, index)
    ec.step()
    ec.push("t4", "h4", 4)
    ec.push("t5", "h5", 5)
    for i in (1, 2):
        assert torch.equal(ec.encoder_cache[f"h{i}"], _full(i))


@pytest.mark.parametrize("own_push_loaded", [True, False])
def test_decoding_request_does_not_hold_the_slots_of_images_it_used(
    ec, own_push_loaded
):
    decoding = _schedule(ec, "r1", ("h1", 1), ("h2", 2))
    short = _request("r2", ("h1", "t21"), ("h2", "t22"))
    ec.push("t21", "h1")
    ec.push("t22", "h2")
    assert ec.sched.ensure_cache_available(short, 0)
    if not own_push_loaded:
        decoding, short = short, decoding
        ec.sched.request_finished(short)
    for index in (0, 1):
        ec.sched.update_state_after_free(decoding, index)
    if own_push_loaded:
        ec.sched.request_finished(short)
    for cancel in ec.sched._pending_cancels.values():
        cancel.result()
    ec.step()

    ec.push("t3", "h3", 3)
    ec.push("t4", "h4", 4)
    for i in (1, 2):
        assert torch.equal(ec.encoder_cache[f"h{i}"], _full(i))


@pytest.fixture
def no_memory(monkeypatch):
    """Copying an embedding filled with one of `values` runs out of memory."""
    limit = SimpleNamespace(values={1, 2}, failures=0)
    clone = torch.Tensor.clone

    def limited(tensor, *args, **kwargs):
        if tensor[0, 0].item() in limit.values:
            limit.failures += 1
            raise torch.OutOfMemoryError("CUDA out of memory.")
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", limited)
    return limit


def test_image_stays_in_its_slot_until_there_is_memory_to_copy_it(ec, no_memory):
    _schedule_and_finish(ec, "r1", ("h1", 1), ("h2", 2))
    ec.step()
    assert ec.reserve("t3", "h3") is None
    assert torch.equal(ec.encoder_cache["h1"], _full(1))

    failures = no_memory.failures
    ec.step()
    assert no_memory.failures == failures

    no_memory.values = set()
    _finish_cache_hit(ec, "r2", "h1")
    ec.step()
    ec.push("t4", "h4", 4)
    ec.push("t5", "h5", 5)
    for i in (1, 2):
        assert torch.equal(ec.encoder_cache[f"h{i}"], _full(i))


def test_image_too_large_to_copy_does_not_block_the_others(ec, no_memory):
    no_memory.values = {1}
    _schedule_and_finish(ec, "r1", ("h1", 1), ("h2", 2))
    ec.step()

    ec.push("t3", "h3", 3)
    for i in (1, 2):
        assert torch.equal(ec.encoder_cache[f"h{i}"], _full(i))


@pytest.mark.parametrize("reset", [False, True])
def test_uncopied_image_is_forgotten_once_the_engine_lets_go(ec, no_memory, reset):
    _schedule_and_finish(ec, "r1", ("h1", 1), ("h2", 2))
    ec.step()
    if reset:
        ec.sched.reset()
        ec.worker.reset()
        ec.encoder_cache.clear()
    else:
        ec.step(freed=["h1"])
    no_memory.values = set()

    ec.push("t3", "h1")
    assert not ec.sched.ensure_cache_available(_request("r2", ("h1", "t3")), 0)
    ec.step(freed=["other"])
    resident = ec.worker._consumer_memory.resident_tensor("h1")
    assert ec.encoder_cache["h1"] is resident


def test_image_whose_slot_was_reused_is_pushed_again(ec):
    _schedule_and_finish(ec, "r1", ("h1", 1))
    ec.step()
    _schedule_and_finish(ec, "r2", ("h2", 2), ("h3", 3))
    ec.step(freed=["h1"])

    again = _request("r3", ("h1", "t5"))
    assert not ec.sched.ensure_cache_available(again, 0)
    ec.step()
    assert not ec.sched.ensure_cache_available(again, 0)
    ec.push("t5", "h1", 5)
    assert not ec.sched.ensure_cache_available(again, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(again, 0)
    assert torch.equal(ec.encoder_cache["h1"], _full(5))
    assert not ec.sched.take_unavailable_requests()


def test_kept_images_skip_entries_the_receive_buffer_does_not_own(ec):
    req = _request("r", ("h1", "t1"), ("h2", "t2"))
    ec.push("t1", "h1")
    ec.push("t2", "h2")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    for index in (0, 1):
        ec.sched.update_state_after_alloc(req, index)
    ec.sched.request_finished(req)
    local = _full(7)
    ec.encoder_cache["h2"] = local

    ec.step(freed=["h1"])
    assert ec.encoder_cache == {"h2": local}
    assert ec.encoder_cache["h2"] is local


def test_keep_from_before_a_cache_reset_does_not_copy_a_new_load(ec):
    _schedule_and_finish(ec, "r1", ("h1", 1))
    ec.sched.reset()
    ec.worker.reset()
    ec.encoder_cache.clear()

    again = _request("r2", ("h1", "t2"))
    ec.push("t2", "h1", 2)
    assert not ec.sched.ensure_cache_available(again, 0)
    ec.step()
    assert "h1" in ec.encoder_cache
    ec.sched.request_finished(again)
    ec.step()
    assert ec.encoder_cache == {}


def test_keep_from_before_a_cache_reset_does_not_free_a_slot_a_request_needs(ec):
    _schedule_and_finish(ec, "r1", ("h1", 1))
    ec.sched.reset()
    ec.worker.reset()
    ec.encoder_cache.clear()

    waiting = _request("r2", ("h1", "t2"))
    ec.push("t2", "h1", 2)
    assert not ec.sched.ensure_cache_available(waiting, 0)
    ec.sched.update_state_after_alloc(_request("r3", ("h1", None)), 0)
    ec.step()
    ec.push("t4", "h4", 4)
    ec.reserve("t5", "h5")

    ec.step(freed=["h1"])
    assert not ec.sched.ensure_cache_available(waiting, 0)
    ec.step()
    assert not ec.sched.take_unavailable_requests()
    assert torch.equal(ec.encoder_cache["h1"], _full(2))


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

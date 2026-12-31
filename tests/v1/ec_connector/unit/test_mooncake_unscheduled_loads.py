# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake can load pushed embeddings on `ec_consumer` and `ec_both` before
their requests are scheduled. The engine only frees entries it scheduled.
These tests use the real scheduler, worker and receive buffer on CPU with a
fake transport to verify that slots are reclaimed when their last user finishes.

The default buffer holds exactly two embeddings, so a third successful push means an
earlier slot was reclaimed.
"""

import ctypes
import itertools
import threading
import time
import types
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm import SamplingParams
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    config as config_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    connector as connector_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    scheduler as scheduler_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    transfer as transfer_mod,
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
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.utils.network_utils import get_open_port
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu import ec_connector as gpu_ec_connector_mod

pytestmark = pytest.mark.cpu_test

SHAPE = (4, 8)
NBYTES = 4 * 8 * 2  # bfloat16
SLOT = 256  # receive-buffer allocation alignment
CHUNK = 8  # tokens per step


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
def ec_role():
    return "ec_consumer"


@pytest.fixture
def ec(monkeypatch, ec_role):
    cfg = config_mod.MooncakeECConfig(
        is_producer=ec_role == "ec_both",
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
    vllm_config = create_ec_vllm_config(ec_role=ec_role)
    vllm_config.model_config.multimodal_config = None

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
        self.probe_ids = itertools.count()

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

    def reuse_free_slots(self):
        """Overwrite every slot a new image could take; returns how many."""
        records = []
        while record := self.reserve(probe := f"probe-{next(self.probe_ids)}", probe):
            record.allocation.tensor.fill_(-1)
            records.append(record)
        for record in records:
            self.worker._reservations.cancel(
                record.transfer_id, record.reservation_id, abandon=True
            )
        return len(records)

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
        num_computed_tokens=0,
        num_preemptions=0,
        status=RequestStatus.WAITING,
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


def _mixed_video_request(ec, metadata_only=False):
    req = _request("r", ("image", "t"))
    # Put the video first to exercise hash matching for the image transfer.
    req.mm_features[0].mm_position = PlaceholderRange(offset=4, length=10)
    field = MultiModalFieldConfig.batched("video").field
    data = MultiModalKwargsItem(
        {"video_grid_thw": MultiModalFieldElem(torch.tensor([1, 4, 4]), field)}
    )
    if not metadata_only:
        data["video_embeds"] = MultiModalFieldElem(torch.zeros(4, 8), field)
    req.mm_features.insert(
        0,
        MultiModalFeatureSpec(
            data=data,
            modality="video",
            identifier="video",
            mm_position=PlaceholderRange(offset=0, length=4),
            is_metadata_only=metadata_only,
        ),
    )
    ec.sched._metadata_resolver._cache["video"] = {"video_grid_thw"}
    return req


@pytest.mark.parametrize("evicted", [False, True])
def test_unlisted_video_reuses_existing_transfer(ec, evicted):
    ec.push("v", "video")
    if evicted:
        first = _request("first", ("video", "v"))
        assert not ec.sched.ensure_cache_available(first, 0)
        ec.step()
        ec.sched.update_state_after_alloc(first, 0)
        ec.sched.update_state_after_free(first, 0)
        ec.step(freed=["video"])

    req = _mixed_video_request(ec)
    ec.sched.on_new_request(req)
    ec.push("t", "image")
    assert not ec.sched.ensure_cache_available(req, 0)
    assert ec.sched._transfers.get("v").state is SchedulerTransferState.LOADING
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(req, 0)
    assert "video" in ec.encoder_cache


@pytest.mark.parametrize("metadata_only", [False, True])
def test_mixed_video_embeds_only_wait_for_missing_tensors(ec, metadata_only):
    req = _mixed_video_request(ec, metadata_only)

    ec.sched.on_new_request(req)
    assert not ec.sched.ensure_cache_available(req, 0)
    if metadata_only:
        # An omitted layout-only item has no local tensors and no scheduled push,
        # so fail fast with ec_unavailable instead of waiting on a phantom push.
        assert ec.sched.take_unavailable_request_errors()["r"].missing_hashes == (
            "video",
        )
        assert ec.sched._transfers.get("r:0") is None
        return
    ec.push("t", "image")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    assert ec.sched.ensure_cache_available(req, 0)
    assert ec.sched._transfers.get("r:0") is None
    ec.sched.update_state_after_free(req, 0)
    ec.sched.request_finished(req)
    assert ec.sched._unresolved_transfer_ids == 0


def test_mismatched_video_hash_keeps_wait_and_warning(ec):
    req = _mixed_video_request(ec)
    req.ec_transfer_params["ec_items"].append(
        {"mm_hash": "wrong-video", "transfer_id": "v"}
    )
    ec.sched.on_new_request(req)
    ec.push("t", "image")
    assert not ec.sched.ensure_cache_available(req, 0)
    ec.step()
    assert not ec.sched.ensure_cache_available(req, 0)
    record = ec.sched._transfers.get("r:0")
    assert record is not None
    assert record.state is SchedulerTransferState.WAITING_EVENT

    ec.sched.update_state_after_free(req, 0)
    assert ec.sched._unresolved_transfer_ids == 1
    ec.sched.request_finished(req)
    assert ec.sched._unresolved_transfer_ids == 2


def test_partial_ec_items_duplicate_cold_occurrences_reclaim_all_slots(ec):
    """Duplicate cold items after omitted warm items track and reclaim every push."""
    req = _request(
        "r-dup", ("A", "unused-a"), ("B", "unused-b"), ("C", "t0"), ("C", "t1")
    )
    req.ec_transfer_params = {
        "ec_items": [
            {"mm_hash": "C", "transfer_id": "t0"},
            {"mm_hash": "C", "transfer_id": "t1"},
        ]
    }
    ec.sched._local_cache.update({"A", "B"})
    ec.sched.on_new_request(req)
    assert ("t0", "C") in ec.sched._push_users
    assert ("t1", "C") in ec.sched._push_users

    # Fill the entire 2-slot receive buffer with both duplicate cold pushes.
    ec.push("t0", "C")
    ec.push("t1", "C")
    assert ec.reserve("t-extra", "D") is None

    # Aborting before scheduling must cancel and release BOTH t0 and t1 slots.
    ec.sched.request_finished(req)
    assert set(ec.sched._pending_cancels) == {"t0", "t1"}
    for fut in list(ec.sched._pending_cancels.values()):
        fut.result(timeout=5)
    ec.step()
    ec.push("t2", "D")
    ec.push("t3", "E")
    assert ec.sched._transfers.has_state("D", (SchedulerTransferState.AVAILABLE,))
    assert ec.sched._transfers.has_state("E", (SchedulerTransferState.AVAILABLE,))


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


@pytest.fixture(params=[1, 2], ids=["sync", "async"])
def engine(ec, ec_role, monkeypatch, request):
    monkeypatch.setattr(connector_mod, "ECMooncakeScheduler", lambda _: ec.sched)
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=CHUNK,
        max_num_batched_tokens=CHUNK,
        max_model_len=2048,
        enable_prefix_caching=True,
        async_scheduling=request.param == 2,
        use_ec_connector=ECTransferConfig(
            ec_connector="ECMooncakeConnector", ec_role=ec_role
        ),
    )
    return _Engine(ec, scheduler, max_in_flight=request.param)


class _Engine:
    """A real engine scheduler on top of `_Env`; image "h<n>" is filled with n."""

    def __init__(self, ec, scheduler, max_in_flight):
        self.ec = ec
        self.scheduler = scheduler
        self.max_in_flight = max_in_flight
        self.in_flight = deque()

    def push(self, transfer_id, mm_hash):
        self.ec.push(transfer_id, mm_hash, int(mm_hash[1:]))

    def add(self, request_id, *items, max_tokens=1, gap=0, resumable=False):
        """Queue a request with `gap` text tokens before each image after the first."""
        stride = SHAPE[0] + gap
        (req,) = create_requests(
            num_requests=1,
            num_tokens=stride * len(items) + 1,
            mm_hashes_list=[[mm_hash for mm_hash, _ in items]],
            mm_positions=[
                [
                    PlaceholderRange(offset=stride * i, length=SHAPE[0])
                    for i in range(len(items))
                ]
            ],
            max_tokens=max_tokens,
            req_ids=[request_id],
        )
        if items[0][1] is not None:
            req.ec_transfer_params = _request(request_id, *items).ec_transfer_params
        req.resumable = resumable
        self.scheduler.add_request(req)
        return req

    def step(self, count=1):
        for _ in range(count):
            output = self.scheduler.schedule()
            self.ec.load(output.ec_connector_metadata, output.free_encoder_mm_hashes)
            sampled = []
            for request_id, num_tokens in output.num_scheduled_tokens.items():
                req = self.scheduler.requests[request_id]
                end = req.num_computed_tokens
                sampled.append([0] if end >= req.num_prompt_tokens else [])
                for index, feature in enumerate(req.mm_features):
                    mm_hash = feature.identifier
                    image = torch.full(SHAPE, int(mm_hash[1:]), dtype=torch.bfloat16)
                    if index in output.scheduled_encoder_inputs.get(request_id, ()):
                        self.ec.encoder_cache[mm_hash] = image
                    start = feature.mm_position.offset
                    if start < end and start + SHAPE[0] > end - num_tokens:
                        assert torch.equal(self.ec.encoder_cache[mm_hash], image)
            self.in_flight.append(
                (
                    output,
                    ModelRunnerOutput(
                        req_ids=list(output.num_scheduled_tokens),
                        sampled_token_ids=sampled,
                        ec_connector_output=ECConnectorOutput(
                            ec_connector_worker_meta=(
                                self.ec.worker.build_connector_worker_meta()
                            )
                        ),
                    ),
                )
            )
            if len(self.in_flight) == self.max_in_flight:
                self.scheduler.update_from_output(*self.in_flight.popleft())
            for cancel in self.ec.sched._pending_cancels.values():
                cancel.result()

    def serve(self, request_id, *items, **kwargs):
        """Push every image of a new request and run it until it has used them."""
        for mm_hash, transfer_id in items:
            self.push(transfer_id, mm_hash)
        return self.run(self.add(request_id, *items, **kwargs))

    def run(self, req):
        for _ in range(30):
            if req.is_finished() or req.num_output_tokens:
                break
            self.step()
        self.step(3)
        assert req.status in (
            RequestStatus.RUNNING,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        )
        return req


@pytest.mark.parametrize("ec_role", ["ec_consumer", "ec_both"])
def test_finished_requests_give_back_their_slots(engine):
    for i in range(1, 7):
        engine.serve(f"r{i}", (f"h{i}", f"t{i}"))


@pytest.mark.parametrize("ec_role", ["ec_consumer", "ec_both"])
@pytest.mark.parametrize("shared", [False, True], ids=["distinct", "shared"])
def test_queued_requests_keep_only_shared_pushes_after_abort(engine, shared):
    engine.scheduler.max_num_active_reqs = 1
    engine.push("a1", "h1")
    engine.push("a2", "h2")
    engine.add("A1", ("h1", "a1"), ("h5", "a5"))
    engine.add("A2", ("h2", "a2"), ("h6", "a6"))
    engine.add("running", ("h0", None), max_tokens=100)
    engine.step()  # Loads are READY for sync, still LOADING for async.
    assert {"h1", "h2"} <= engine.ec.encoder_cache.keys()

    engine.add("C", ("h1", "c1"), ("h3", "c3"))
    engine.add("D", ("h2", "a2" if shared else "d2"), ("h4", "d4"))
    engine.scheduler.finish_requests(("A1", "A2"), RequestStatus.FINISHED_ABORTED)
    engine.step()
    if shared:
        assert engine.ec.sched.has_cache_item("h2")
        assert engine.ec.reuse_free_slots() == 1
        engine.scheduler.finish_requests("D", RequestStatus.FINISHED_ABORTED)
        engine.step()
    assert engine.ec.reuse_free_slots() == 2
    engine.push("c3", "h3")


@pytest.mark.parametrize("ec_role", ["ec_consumer", "ec_both"])
@pytest.mark.parametrize("arrival", ["after_schedule", "pending", "loaded"])
def test_streaming_session_keeps_an_image_added_on_resume(engine, arrival):
    # The session declares the push before the chunk containing the image.
    (session,) = create_requests(1, num_tokens=1, max_tokens=1, req_ids=["stream"])
    session.resumable = True
    session.ec_transfer_params = {"ec_items": [{"transfer_id": "t2"}]}
    engine.scheduler.add_request(session)
    engine.step(4)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    if arrival == "loaded":
        # Keep the first request waiting while its shared image loads.
        engine.push("t2", "h2")
        engine.add("first", ("h2", "t2"), ("h5", "t5"))
    else:
        engine.add("first", ("h2", "t2"))
    if arrival != "after_schedule":
        engine.step()
    engine.add("stream", ("h2", "t2"), resumable=True)
    if arrival == "after_schedule":
        engine.step()
    engine.scheduler.finish_requests("first", RequestStatus.FINISHED_ABORTED)
    if arrival == "loaded":
        engine.step(4)
    else:
        engine.serve("other", ("h2", "t2"))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert engine.ec.reuse_free_slots() == 1

    engine.scheduler.finish_requests("stream", RequestStatus.FINISHED_ABORTED)
    engine.step(3)
    assert engine.ec.reuse_free_slots() == 2


def test_evicted_image_is_reused_without_a_push(engine):
    engine.serve("r1", ("h1", "t1"))
    assert "h1" not in engine.ec.encoder_cache
    engine.run(engine.add("r2", ("h1", "t2")))


@pytest.mark.parametrize("steps", [1, 6])
def test_waiting_requests_do_not_take_back_the_slots_new_images_need(engine, steps):
    for i in (1, 2):
        engine.serve(f"r{i}", (f"h{i}", f"t{i}"))
    first = engine.add("r3", ("h1", "t31"), ("h3", "t33"))
    second = engine.add("r4", ("h2", "t42"), ("h4", "t44"))
    engine.step(steps)

    engine.push("t33", "h3")
    engine.push("t31", "h1")
    engine.run(first)
    engine.push("t44", "h4")
    engine.push("t42", "h2")
    engine.run(second)


@pytest.mark.parametrize("arrives", ["before_use", "after_use", "after_eviction_pass"])
def test_waiting_request_keeps_its_pushed_image(engine, arrives):
    def add_waiting():
        return engine.add("r1", ("h1", "t11"), ("h2", "t12"))

    engine.push("t11", "h1")
    other = engine.add("r2", ("h1", "t21"))
    if arrives == "before_use":
        waiting = add_waiting()
    engine.run(other)
    if arrives == "after_use":
        waiting = add_waiting()
    engine.step(3)
    assert engine.ec.reuse_free_slots() == 1
    if arrives == "after_eviction_pass":
        waiting = add_waiting()

    engine.scheduler.encoder_cache_manager.evict_unreferenced(["h1"])
    engine.step(3)
    assert engine.ec.reuse_free_slots() == 1
    engine.push("t12", "h2")
    engine.run(waiting)


@pytest.mark.parametrize("gap", [0, 2 * CHUNK], ids=["needs_image", "prefix_hit"])
def test_slot_is_kept_for_every_request_sharing_a_push(engine, gap):
    engine.scheduler.max_num_active_reqs = 1
    engine.push("t1", "h1")
    first, second = (
        engine.add(request_id, ("h1", "t1"), max_tokens=1000, gap=gap)
        for request_id in ("0_r", "1_r")
    )
    engine.run(first)
    assert second.status == RequestStatus.WAITING
    assert engine.ec.reuse_free_slots() == 1

    engine.scheduler.max_num_active_reqs = 2
    engine.run(second)
    assert engine.ec.reuse_free_slots() == 1
    engine.scheduler.finish_requests(
        (first.request_id, second.request_id), RequestStatus.FINISHED_ABORTED
    )
    engine.step(3)
    assert engine.ec.reuse_free_slots() == 2


@pytest.mark.parametrize("ec_role", ["ec_consumer", "ec_both"])
def test_finished_request_does_not_cancel_a_push_it_shares(engine):
    engine.scheduler.max_num_active_reqs = 2
    engine.push("t0", "h1")
    engine.push("t1", "h1")
    engine.add("other", ("h1", "t0"), max_tokens=1000)
    first, second = (engine.add(r, ("h1", "t1")) for r in ("0_r", "1_r"))
    while not first.is_finished():
        engine.step()
    engine.scheduler.max_num_active_reqs = 1
    engine.step(2)
    assert second.status == RequestStatus.WAITING
    assert engine.ec.worker._reservations.status("t1") is not None
    engine.scheduler.max_num_active_reqs = 2
    engine.run(second)


@pytest.mark.parametrize("arrived", [True, False])
def test_slot_is_kept_until_the_push_expires_or_its_request_is_done(
    ec, monkeypatch, arrived
):
    waiting = _request("r1", ("h1", "t11"), ("h2", "t12"))
    other = _request("r2", ("h1", "t21"))
    ec.push("t11", "h1")
    assert not ec.sched.ensure_cache_available(other, 0)
    ec.step()
    ec.sched.update_state_after_alloc(other, 0)
    ec.sched.request_finished(other)
    if arrived:
        ec.sched.on_new_request(waiting)
    assert ec.sched.take_evictable_items() == []

    real = scheduler_mod.time.monotonic
    monkeypatch.setattr(
        scheduler_mod, "time", types.SimpleNamespace(monotonic=lambda: real() + 301)
    )
    if arrived:
        assert ec.sched.take_evictable_items() == []
        ec.sched.request_finished(waiting)
    assert ec.sched.take_evictable_items() == ["h1"]


@pytest.mark.parametrize("pressure", ["none", "before_push", "during_decode"])
def test_request_preempted_after_using_its_image(engine, pressure):
    if pressure == "before_push":
        engine.serve("r0", ("h1", "t0"))
        assert engine.ec.reuse_free_slots() == 2
    req = engine.serve("r1", ("h1", "t1"), max_tokens=1000)
    if pressure == "during_decode":
        engine.run(engine.add("short", ("h1", "t-short")))
        engine.push("t2", "h2")
        assert engine.ec.reserve("t3", "h3") is None
    assert engine.scheduler.reset_prefix_cache(reset_running_requests=True)
    num_output_tokens = req.num_output_tokens
    engine.step(8)

    assert req.num_output_tokens > num_output_tokens


@pytest.mark.parametrize("own_push", [True, False])
def test_request_preempted_before_reaching_its_image(engine, own_push):
    engine.push("t12" if own_push else "t2", "h2")
    engine.push("t11", "h1")
    other = engine.add("r2", ("h2", "t2"))
    req = engine.add("r1", ("h1", "t11"), ("h2", "t12"), gap=8 * CHUNK)
    engine.run(other)
    assert req.status == RequestStatus.RUNNING and not req.num_output_tokens
    assert engine.scheduler.reset_prefix_cache(reset_running_requests=True)
    engine.run(req)


def test_request_preempted_within_an_image_keeps_its_slot(engine):
    engine.push("t1", "h1")
    engine.scheduler.max_num_scheduled_tokens = 6
    engine.add("r1", ("h1", "t1"))
    req = engine.add("r2", ("h1", "t2"))
    while not req.num_computed_tokens:
        engine.step()
    engine.scheduler.max_num_scheduled_tokens = 1
    engine.step(2)
    assert 0 < req.num_computed_tokens < SHAPE[0]

    engine.scheduler.max_num_active_reqs = 0
    assert engine.scheduler.reset_prefix_cache(reset_running_requests=True)
    engine.step(2)
    assert engine.ec.reuse_free_slots() == 1
    engine.scheduler.max_num_active_reqs = 1
    engine.run(req)


@pytest.mark.parametrize("last_id", ["t1", "t2"])
def test_image_repeated_in_a_request_is_kept_for_its_last_use(engine, last_id):
    engine.push("t0", "h1")
    other = engine.add("r1", ("h1", "t0"))
    req = engine.add("r2", ("h1", "t1"), ("h1", last_id), gap=8 * CHUNK)
    engine.step()
    for transfer_id in dict.fromkeys(("t1", last_id)):
        engine.push(transfer_id, "h1")
    for _ in range(6):
        engine.step()
        engine.ec.reuse_free_slots()
    assert other.is_finished() and not req.num_output_tokens
    engine.run(req)


@pytest.mark.parametrize("leased", [True, False])
def test_second_push_of_an_image_keeps_the_first_copy(engine, leased):
    for transfer_id in ("t1", "t2"):
        engine.push(transfer_id, "h1")
    first = engine.add("r1", ("h1", "t1"))
    engine.step()
    if leased:
        engine.push("t3", "h1")
    engine.run(first)
    second = engine.add("r2", ("h1", "t2"), ("h2", "t22"))
    engine.step(2)
    assert engine.ec.reuse_free_slots() == 1
    engine.push("t22", "h2")
    engine.run(second)
    if leased:
        engine.ec.reuse_free_slots()
        engine.run(engine.add("r3", ("h1", "t3")))


def test_locally_encoded_image_stays_cached(engine):
    engine.run(engine.add("r1", ("h1", None)))
    assert "h1" in engine.ec.encoder_cache


def test_finishing_request_does_not_cancel_a_reload_for_another(ec):
    first = _request("r1", ("h1", "t1"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(first, 0)
    ec.step()
    ec.sched.update_state_after_alloc(first, 0)
    ec.sched.update_state_after_free(first, 0)
    ec.step(freed=["h1"])

    second = _request("r2", ("h1", "t2"))
    assert not ec.sched.ensure_cache_available(second, 0)
    ec.load(ec.meta())
    ec.sched.request_finished(first)
    ec.report()
    assert ec.sched.ensure_cache_available(second, 0)


def test_colliding_transfer_id_does_not_hold_the_slot(ec):
    first = _request("r1", ("h1", "t1"))
    ec.push("t1", "h1")
    assert not ec.sched.ensure_cache_available(first, 0)
    ec.step()
    ec.sched.update_state_after_alloc(first, 0)
    ec.sched.request_finished(first)
    ec.sched.ensure_cache_available(_request("r2", ("h2", "t1")), 0)
    assert ec.sched.take_unavailable_requests() == {"r2"}
    assert ec.sched.take_evictable_items() == ["h1"]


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


def _ec_both_request(request_id: str, mm_hash: str, params: dict) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=[1] * 10,
        sampling_params=SamplingParams(extra_args={"ec_transfer_params": params}),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=mm_hash,
                mm_position=PlaceholderRange(offset=0, length=4),
            )
        ],
    )


def _make_ec_both_scheduler(request):
    vllm_config = create_ec_vllm_config(
        ec_role="ec_both",
        dtype=torch.bfloat16,
        encoder_output_widths={"image": SHAPE[1]},
    )
    vllm_config.model_config.multimodal_config = None
    sched = scheduler_mod.ECMooncakeScheduler(vllm_config)
    sched._event_inbox.close()
    sched._event_inbox = _NoEvents()
    request.addfinalizer(sched.close)
    return vllm_config, sched


def test_ec_both_outbound_push_does_not_wait_or_self_cancel(monkeypatch, request):
    mock_mooncake_transfer(monkeypatch)
    _, sched = _make_ec_both_scheduler(request)
    cancelled: list[tuple[str, str]] = []
    monkeypatch.setattr(
        sched,
        "_cancel_remote",
        lambda addr, transfer_id: cancelled.append((addr, transfer_id)) or True,
    )

    outbound = _ec_both_request(
        "r-out",
        "h1",
        {
            "consumer_zmq": "tcp://127.0.0.1:19999",
            "ec_items": [{"transfer_id": "t-out"}],
        },
    )
    sched.on_new_request(outbound)
    assert sched.ensure_cache_available(outbound, 0)
    assert sched._transfers.get("t-out") is None

    sched.update_state_after_alloc(outbound, 0)
    meta = sched.build_connector_meta(SchedulerOutput.make_empty())
    assert [push.transfer_id for push in meta.pushes] == ["t-out"]

    sched.update_state_after_free(outbound, 0)
    assert sched._pending_cancels == {}
    _, items = sched.request_finished(outbound)
    assert items is not None and items["h1"]["transfer_id"] == "t-out"
    assert sched.take_evictable_items() == []  # Encoded locally.
    assert sched._transfers.get("t-out") is None
    assert sched._pending_cancels == {}

    # The same ID in the opposite direction has its own lifetime.
    output = SchedulerOutput.make_empty()
    output.free_encoder_mm_hashes = ["h1"]
    sched.build_connector_meta(output)
    inbound = _ec_both_request(
        "r-in", "h1", {"ec_items": [{"mm_hash": "h1", "transfer_id": "t-out"}]}
    )
    sched.on_new_request(inbound)
    assert not sched.ensure_cache_available(inbound, 0)
    record = sched._transfers.get("t-out")
    assert record is not None
    assert record.state is SchedulerTransferState.WAITING_EVENT
    sched.request_finished(inbound)
    assert record.state is SchedulerTransferState.CANCELLED
    for future in list(sched._pending_cancels.values()):
        future.result(timeout=5)
    assert cancelled == [(sched._control_addr, "t-out")]


def _make_ec_both_runner(monkeypatch, request):
    both_cfg = replace(
        config_mod.MooncakeECConfig.from_vllm_config(None),
        is_producer=True,
        is_consumer=True,
        control_timeout_ms=10_000,
    )
    monkeypatch.setattr(
        config_mod.MooncakeECConfig,
        "from_vllm_config",
        classmethod(lambda c, v: both_cfg),
    )
    vllm_config, both_sched = _make_ec_both_scheduler(request)
    conn = connector_mod.ECMooncakeConnector(vllm_config, ECConnectorRole.WORKER)
    assert conn._worker is not None
    conn._worker._consumer_memory.prepare(torch.device("cpu"))
    request.addfinalizer(conn.shutdown)
    monkeypatch.setattr(
        both_sched,
        "_cancel_remote",
        lambda addr, transfer_id: conn._worker._reservations.cancel(transfer_id, ""),
    )
    both = _Env(both_sched, conn._worker)
    monkeypatch.setattr(gpu_ec_connector_mod, "get_ec_transfer", lambda: conn)
    runner_ec = gpu_ec_connector_mod.ActiveECConnector(vllm_config, both.encoder_cache)
    return both, runner_ec


def test_ec_both_outbound_push_binds_same_step_consumer_load(ec, monkeypatch, request):
    pushed = threading.Event()
    complete = ec.worker._reservations.complete

    def observe_complete(transfer_id, reservation_id):
        result = complete(transfer_id, reservation_id)
        if transfer_id == "t-out":
            pushed.set()
        return result

    monkeypatch.setattr(ec.worker._reservations, "complete", observe_complete)
    ec.worker._control_port = get_open_port()
    ec.worker.start_services()
    peer_addr = f"tcp://127.0.0.1:{ec.worker._control_port}"

    both, runner_ec = _make_ec_both_runner(monkeypatch, request)
    both.push("t-in", "h1", value=7.0)
    req = _ec_both_request(
        "r-out",
        "h1",
        {"consumer_zmq": peer_addr, "ec_items": [{"transfer_id": "t-out"}]},
    )
    assert not both.sched.ensure_cache_available(req, 0)
    meta = both.meta()
    assert [load.transfer_id for load in meta.loads] == ["t-in"]
    assert [push.transfer_id for push in meta.pushes] == ["t-out"]

    step_out = SchedulerOutput.make_empty()
    step_out.ec_connector_metadata = meta
    with runner_ec.maybe_get_output(step_out) as ec_out:
        pass
    assert ec_out is not None
    both.sched.update_connector_output(ec_out)

    assert pushed.wait(timeout=10)
    assert both.sched.ensure_cache_available(req, 0)
    ec.load(
        ECMooncakeConnectorMetadata(
            loads=[ECMooncakeLoadSpec("h1", NBYTES, SHAPE, "bfloat16", "t-out")]
        )
    )
    assert torch.equal(
        ec.encoder_cache["h1"], torch.full(SHAPE, 7.0, dtype=torch.bfloat16)
    )


@pytest.mark.parametrize("cached", [False, True], ids=["load", "cached"])
def test_ec_both_outbound_push_holds_receive_slot_across_cancel(
    ec, monkeypatch, request, cached
):
    reserve_started = threading.Event()
    allow_reserve = threading.Event()
    pushed = threading.Event()

    orig_reserve = ec.worker._reserve_push_destination

    def blocking_reserve(payload):
        if payload["transfer_id"] == "t-out":
            reserve_started.set()
            assert allow_reserve.wait(timeout=10)
        return orig_reserve(payload)

    orig_complete = ec.worker._reservations.complete

    def observe_complete(transfer_id, reservation_id):
        result = orig_complete(transfer_id, reservation_id)
        if transfer_id == "t-out":
            pushed.set()
        return result

    monkeypatch.setattr(ec.worker, "_reserve_push_destination", blocking_reserve)
    monkeypatch.setattr(ec.worker._reservations, "complete", observe_complete)
    ec.worker._control_port = get_open_port()
    ec.worker.start_services()
    peer_addr = f"tcp://127.0.0.1:{ec.worker._control_port}"

    both, runner_ec = _make_ec_both_runner(monkeypatch, request)
    request.addfinalizer(allow_reserve.set)
    lease_released = threading.Event()
    orig_release = both.worker._consumer_memory.release_cached

    def observe_release(lease):
        orig_release(lease)
        if lease.key == "h1":
            lease_released.set()

    monkeypatch.setattr(both.worker._consumer_memory, "release_cached", observe_release)

    both.push("t-in", "h1", value=7.0)
    req = _ec_both_request(
        "r-out",
        "h1",
        {"consumer_zmq": peer_addr, "ec_items": [{"transfer_id": "t-out"}]},
    )
    both.sched.on_new_request(req)
    if cached:
        inbound = _ec_both_request(
            "r-in", "h1", {"ec_items": [{"transfer_id": "t-in"}]}
        )
        both.sched.on_new_request(inbound)
        assert not both.sched.ensure_cache_available(inbound, 0)
        both.step()
        both.sched.update_state_after_alloc(inbound, 0)
        both.sched.request_finished(inbound)
        assert both.sched.take_evictable_items() == []

    assert both.sched.ensure_cache_available(req, 0) is cached
    step_out = SchedulerOutput.make_empty()
    step_out.ec_connector_metadata = both.meta()
    with runner_ec.maybe_get_output(step_out) as ec_out:
        pass
    assert ec_out is not None
    both.sched.update_connector_output(ec_out)
    assert reserve_started.wait(timeout=5)

    # Cancel r-out while the destination reservation is pending.
    _, items = both.sched.request_finished(req)
    assert items is not None and items["h1"]["transfer_id"] == "t-out"
    freed = both.sched.take_evictable_items()
    drop_meta = both.meta(freed)
    if cached:
        assert freed == ["h1"]
    else:
        assert drop_meta.dropped == ["h1"]
    both.load(drop_meta, freed)
    both.worker.get_finished({req.request_id})
    assert "h1" not in both.encoder_cache

    # Only the second slot is free; h1's slot must stay leased until t-out settles.
    assert both.reuse_free_slots() == 1

    allow_reserve.set()
    assert pushed.wait(timeout=10)
    assert lease_released.wait(timeout=10)

    ec.load(
        ECMooncakeConnectorMetadata(
            loads=[ECMooncakeLoadSpec("h1", NBYTES, SHAPE, "bfloat16", "t-out")]
        )
    )
    assert torch.equal(
        ec.encoder_cache["h1"], torch.full(SHAPE, 7.0, dtype=torch.bfloat16)
    )

    # Once settled, the lease is released and both slots can be reclaimed.
    assert both.reuse_free_slots() == 2


class _OverlapCheckingEngine:
    """Fake Mooncake engine that rejects overlapping registrations."""

    def __init__(self) -> None:
        self.regions: dict[int, int] = {}

    def initialize(self, hostname, metadata, protocol, device) -> int:
        return 0

    def get_rpc_port(self) -> int:
        return 1

    def batch_register_memory(self, addresses, lengths) -> int:
        pending: list[tuple[int, int]] = []
        for addr, length in zip(addresses, lengths):
            end = addr + length
            for base, size in (*self.regions.items(), *pending):
                if addr < base + size and base < end:
                    return -302
            pending.append((addr, length))
        for addr, length in pending:
            self.regions[addr] = length
        return 0

    def unregister_memory(self, address: int) -> int:
        return 0 if self.regions.pop(address, None) is not None else -1

    def batch_unregister_memory(self, addresses) -> int:
        for address in addresses:
            if self.regions.pop(address, None) is None:
                return -1
        return 0

    def batch_transfer_sync_write(self, session, sources, destinations, lengths) -> int:
        for src, dst, length in zip(sources, destinations, lengths):
            end = src + length
            if not any(
                base <= src < base + size and end <= base + size
                for base, size in self.regions.items()
            ):
                return -1
            ctypes.memmove(dst, src, length)
        return 0


def test_ec_both_outbound_push_fallback_skips_registered_receive_slot(
    ec, monkeypatch, request
):
    completed_tids: set[str] = set()
    both_pushed = threading.Event()
    orig_complete = ec.worker._reservations.complete

    def observe_complete(transfer_id, reservation_id):
        result = orig_complete(transfer_id, reservation_id)
        if transfer_id in {"t-out-1", "t-out-2"}:
            completed_tids.add(transfer_id)
            if completed_tids == {"t-out-1", "t-out-2"}:
                both_pushed.set()
        return result

    monkeypatch.setattr(ec.worker._reservations, "complete", observe_complete)
    ec.worker._control_port = get_open_port()
    ec.worker.start_services()
    peer_addr = f"tcp://127.0.0.1:{ec.worker._control_port}"

    engine = _OverlapCheckingEngine()
    monkeypatch.setattr(transfer_mod, "TransferEngine", lambda: engine)
    monkeypatch.setattr(worker_mod, "MooncakeTransfer", transfer_mod.MooncakeTransfer)

    both, runner_ec = _make_ec_both_runner(monkeypatch, request)
    # Fill the staging slab so _push_batch falls back to acquire_sources().
    held = both.worker._producer_memory.stage(
        [
            torch.zeros(SHAPE, dtype=torch.bfloat16),
            torch.zeros(SHAPE, dtype=torch.bfloat16),
        ]
    )
    assert held is not None
    request.addfinalizer(lambda: both.worker._producer_memory.release(held))

    both.push("t-in", "h1", value=7.0)
    both.encoder_cache["h2"] = torch.full(SHAPE, 11.0, dtype=torch.bfloat16)

    req1 = _ec_both_request(
        "r-out-1",
        "h1",
        {"consumer_zmq": peer_addr, "ec_items": [{"transfer_id": "t-out-1"}]},
    )
    req2 = _ec_both_request(
        "r-out-2",
        "h2",
        {"consumer_zmq": peer_addr, "ec_items": [{"transfer_id": "t-out-2"}]},
    )
    both.sched.update_state_after_alloc(req2, 0)
    assert not both.sched.ensure_cache_available(req1, 0)

    step_out = SchedulerOutput.make_empty()
    step_out.ec_connector_metadata = both.meta()
    with runner_ec.maybe_get_output(step_out) as ec_out:
        pass
    assert ec_out is not None
    both.sched.update_connector_output(ec_out)

    assert both_pushed.wait(timeout=10)
    ec.load(
        ECMooncakeConnectorMetadata(
            loads=[
                ECMooncakeLoadSpec("h1", NBYTES, SHAPE, "bfloat16", "t-out-1"),
                ECMooncakeLoadSpec("h2", NBYTES, SHAPE, "bfloat16", "t-out-2"),
            ]
        )
    )
    assert torch.equal(
        ec.encoder_cache["h1"], torch.full(SHAPE, 7.0, dtype=torch.bfloat16)
    )
    assert torch.equal(
        ec.encoder_cache["h2"], torch.full(SHAPE, 11.0, dtype=torch.bfloat16)
    )
    assert both.worker._consumer_memory.tensor is not None
    assert both.worker._consumer_memory.tensor.data_ptr() in engine.regions
    assert both.worker._transfer._source_registrations == {}

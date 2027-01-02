# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
import uuid
from typing import Any

import pytest
import torch

import vllm.distributed.ec_transfer.ec_connector.cpu.scheduler as sched_mod
from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config import LoRAConfig, MultiModalConfig
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
    ECSharedRegion,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.outputs import ECConnectorOutput
from vllm.v1.request import RequestStatus


def _create_ec_scheduler(monkeypatch, session, **kwargs):
    def setup_transport(connector, config):
        connector._transport = _FakeTransport()
        connector._sessions["h", 1] = session

    monkeypatch.setattr(
        sched_mod,
        "create_ec_shared_region",
        lambda config: ECSharedRegion(str(uuid.uuid4()), _N, _BS),
    )
    monkeypatch.setattr(ECCPUScheduler, "_setup_nixl", setup_transport)
    return create_scheduler(
        use_ec_connector=ECTransferConfig(
            ec_connector="ECCPUConnector",
            ec_role="ec_consumer",
            ec_connector_extra_config={
                "ec_enable_p2p": True,
                "ec_cpu_bytes": _EC_CPU_BYTES,
            },
        ),
        skip_tokenizer_init=True,
        max_model_len=64,
        **kwargs,
    )


def test_idle_p2p_consumer_has_no_pending_work(monkeypatch):
    scheduler = _create_ec_scheduler(monkeypatch, _FakeSession())
    try:
        assert not scheduler.has_requests()

        (request,) = create_requests(num_requests=1)
        scheduler.add_request(request)
        scheduler.schedule()
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_STOPPED)
        assert scheduler.schedule().finished_req_ids == {request.request_id}
        assert not scheduler.has_requests()
    finally:
        scheduler.shutdown()


def test_pending_read_keeps_p2p_consumer_busy_after_abort(monkeypatch):
    session = _FakeSession()
    scheduler = _create_ec_scheduler(monkeypatch, session)
    try:
        (request,) = create_requests(
            num_requests=1,
            mm_hashes_list=[["h1"]],
            mm_positions=[[PlaceholderRange(offset=0, length=1)]],
        )
        request.ec_transfer_params = _params("h1", 1)
        scheduler.add_request(request)
        scheduler.schedule()
        assert session.started == ["h1"]

        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        assert scheduler.schedule().finished_req_ids == {request.request_id}
        assert scheduler.has_requests()

        session._results.completed.add("h1")
        scheduler.schedule()
        assert not scheduler.has_requests()
    finally:
        scheduler.shutdown()


def test_ec_connector_running_readmission_with_one_scheduler_slot(monkeypatch):
    """A waiting READ owner must not block the only running request."""
    session = _FakeSession()
    scheduler = _create_ec_scheduler(
        monkeypatch,
        session,
        max_num_seqs=1,
        max_num_batched_tokens=4,
    )
    connector = scheduler.get_ec_connector()
    assert connector is not None
    manager = EncoderCacheManager(cache_size=8)
    scheduler.encoder_cache_manager = manager
    scheduler.max_num_encoder_input_tokens = 8
    connector.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    waiting, running = create_requests(
        num_requests=2,
        num_tokens=16,
        mm_hashes_list=[["waiting1", "waiting2"], ["first", "later"]],
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=6),
                PlaceholderRange(offset=8, length=6),
            ],
            [
                PlaceholderRange(offset=0, length=4),
                PlaceholderRange(offset=8, length=8),
            ],
        ],
    )
    waiting.ec_transfer_params = _params("waiting1", 6) | _params("waiting2", 6)
    running.ec_transfer_params = _params("first", 4) | _params("later", 8)

    initial_reads = ["waiting1", "waiting2", "first"]
    try:
        manager.allocate(running, 1)
        manager.free(running)
        scheduler.add_request(waiting)
        scheduler.add_request(running)
        assert not scheduler.schedule().num_scheduled_tokens
        assert session.started == initial_reads

        session._results.completed.add("first")
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {running.request_id: 4}
        assert running.status == RequestStatus.RUNNING
        assert waiting.status == RequestStatus.WAITING
        assert manager.get_cached_num_encoder_embeds(running, 1) is None

        # The in-flight READ still owns its physical blocks.
        assert not scheduler.schedule().num_scheduled_tokens
        assert session.started == initial_reads
        meta = step.ec_connector_metadata
        assert isinstance(meta, ECCPUConnectorMetadata)
        (transfer_id, _, _) = meta.loads["first"]
        connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(
                    completed_loads=[transfer_id]
                )
            )
        )

        session._results.completed.update(("waiting1", "waiting2"))
        assert not scheduler.schedule().num_scheduled_tokens
        assert session.started == [*initial_reads, "later"]
        session._results.completed.add("later")
        assert scheduler.schedule().num_scheduled_tokens == {running.request_id: 4}
        scheduler.finish_requests(running.request_id, RequestStatus.FINISHED_ABORTED)
        assert not scheduler.schedule().num_scheduled_tokens
        restarted = session.started[4:]
        assert restarted and set(restarted) <= {"waiting1", "waiting2"}
        session._results.completed.update(restarted)
        assert scheduler.schedule().num_scheduled_tokens == {waiting.request_id: 4}
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("occupy_lora_slot", [False, True])
def test_ec_fifo_head_checks_current_lora_eligibility(monkeypatch, occupy_lora_slot):
    session = _FakeSession()
    scheduler = _create_ec_scheduler(
        monkeypatch,
        session,
        scheduling_policy="priority",
        lora_config=LoRAConfig(max_loras=1),
    )
    names = ("holder", "head", "newcomer")
    sizes = (12, 12, 4)
    holder, head, newcomer = create_requests(
        num_requests=3,
        num_tokens=16,
        mm_hashes_list=[[name] for name in names],
        mm_positions=[[PlaceholderRange(offset=0, length=size)] for size in sizes],
    )
    for request, name, size in zip((holder, head, newcomer), names, sizes):
        request.ec_transfer_params = _params(name, size)
    head.lora_request = LoRARequest("a", 1, "/path/a")
    newcomer.lora_request = LoRARequest("b", 2, "/path/b")
    newcomer.priority = -1
    try:
        scheduler.add_request(holder)
        scheduler.add_request(head)
        scheduler.schedule()
        assert session.started == ["holder"]

        if occupy_lora_slot:
            (text_request,) = create_requests(num_requests=1, req_ids=["text"])
            text_request.lora_request = newcomer.lora_request
            text_request.priority = -2
            scheduler.add_request(text_request)
        scheduler.add_request(newcomer)
        scheduler.schedule()
        expected_reads = ["holder", "newcomer"] if occupy_lora_slot else ["holder"]
        assert session.started == expected_reads
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("read_completed", [True, False])
@pytest.mark.parametrize("blocker", ["lora", "kv-lookup"])
def test_ec_blocked_reservation_owner_yields_capacity(
    monkeypatch, read_completed, blocker
):
    session = _FakeSession()
    scheduler = _create_ec_scheduler(
        monkeypatch,
        session,
        lora_config=LoRAConfig(max_loras=1) if blocker == "lora" else None,
        use_kv_connector=mock_kv(0, False) if blocker == "kv-lookup" else None,
    )
    owner, follower = create_requests(
        num_requests=2,
        num_tokens=16,
        mm_hashes_list=[["owner"], ["follower"]],
        mm_positions=[[PlaceholderRange(offset=0, length=n)] for n in (12, 8)],
    )
    (text_request,) = create_requests(num_requests=1, req_ids=["text"])
    lookup_pending = False

    def lookup(request, _):
        return (None, False) if lookup_pending and request is owner else (0, False)

    if blocker == "lora":
        owner.lora_request = LoRARequest("a", 1, "/path/a")
        follower.lora_request = text_request.lora_request = LoRARequest(
            "b", 2, "/path/b"
        )
    else:
        monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", lookup)
    owner.ec_transfer_params = _params("owner", 12)
    follower.ec_transfer_params = _params("follower", 8)
    try:
        scheduler.add_request(owner)
        scheduler.schedule()
        assert session.started == ["owner"]
        assert owner.status == RequestStatus.WAITING

        if blocker == "lora":
            scheduler.add_request(text_request)
            assert text_request.request_id in scheduler.schedule().num_scheduled_tokens
        else:
            lookup_pending = True
        if read_completed:
            session._results.completed.add("owner")

        scheduler.add_request(follower)
        scheduler.schedule()
        if not read_completed:
            # Releasing a reservation cannot recycle an in-flight destination.
            assert session.started == ["owner"]
            session._results.completed.add("owner")
            scheduler.schedule()
        assert not session._results.completed
        assert session.started == ["owner", "follower"]
        assert owner.status == RequestStatus.WAITING
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_pending_kv_lookup_does_not_block_ec_follower(monkeypatch, policy):
    session = _FakeSession()
    scheduler = _create_ec_scheduler(
        monkeypatch,
        session,
        scheduling_policy=policy,
        use_kv_connector=mock_kv(0, False),
    )
    names = ("holder", "head", "follower")
    sizes = (12, 12, 4)
    holder, head, follower = create_requests(
        num_requests=3,
        num_tokens=16,
        mm_hashes_list=[[name] for name in names],
        mm_positions=[[PlaceholderRange(offset=0, length=size)] for size in sizes],
    )
    for request, name, size in zip((holder, head, follower), names, sizes):
        request.ec_transfer_params = _params(name, size)
    follower.priority = -1
    lookup_pending = False

    def lookup(request, _):
        return (None, False) if lookup_pending and request is head else (0, False)

    monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", lookup)
    try:
        scheduler.add_request(holder)
        scheduler.add_request(head)
        scheduler.schedule()
        assert session.started == ["holder"]

        lookup_pending = True
        scheduler.add_request(follower)
        scheduler.schedule()
        if policy == "priority":
            # The follower ran before the scheduler learned the head was blocked.
            scheduler.schedule()
        assert session.started == ["holder", "follower"]
    finally:
        scheduler.shutdown()


def test_pending_kv_lookup_returns_to_original_ec_fifo_position(monkeypatch):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    holder = _Request([_feature("holder", 12)], _params("holder", 12), "holder")
    head = _Request([_feature("head", 12)], _params("head", 12), "head")
    follower = _Request([_feature("follower", 12)], _params("follower", 12), "follower")
    try:
        assert not s.ensure_cache_available(holder, 0)
        assert not s.ensure_cache_available(head, 0)
        assert not s.ensure_cache_available(follower, 0)
        session._results.completed.add("holder")
        s.build_connector_meta(scheduler_output=None)
        s.set_waiting_kv_lookup_blocked(head, True)
        assert not s.ensure_cache_available(follower, 0)

        s.request_finished(holder)
        s.set_waiting_kv_lookup_blocked(head, False)
        assert not s.ensure_cache_available(follower, 0)
        assert not s.ensure_cache_available(head, 0)
        assert session.started == ["holder", "head"]
    finally:
        s.shutdown()


_N, _BS, _HID, _ES = 16, 64, 32, 2

# Config validation requires a budget; the shared region itself is
# monkeypatched to the small test region above.
_EC_CPU_BYTES = 1 << 20


def _feature(
    mm_hash: str, length: int = 1, data: MultiModalKwargsItem | None = None
) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=data,
        modality="image",
        identifier=mm_hash,
        mm_position=PlaceholderRange(offset=0, length=length),
        mm_hash=mm_hash,
    )


class _Request:
    def __init__(self, features, params=None, req_id="r1"):
        self.mm_features = features
        self.request_id = req_id
        self.ec_transfer_params = params
        self.status = RequestStatus.WAITING

    def get_num_encoder_embeds(self, input_id):
        return self.mm_features[input_id].mm_position.get_num_embeds()


class _FakeResults:
    def __init__(self):
        self.completed = set()
        self.tombstoned = set()
        self.quarantined = set()
        self.retryable = set()
        self.settled = []


class _FakeSession:
    """Records started transfers; lets the test flip them to completed."""

    def __init__(self):
        self.started = []
        self._results = _FakeResults()

    def start_xfer(self, mm_hash, block_indices, deadline):
        self.started.append(mm_hash)

    def poll(self, messages, now):
        pass

    def take_results(self):
        r, self._results = self._results, _FakeResults()
        return r

    def close(self):
        pass


class _FakeTransport:
    """Stand-in for ZmqClientTransport so _poll_step runs without ZMQ."""

    def poll(self):
        return {}

    def poll_dead(self):
        return []

    def close(self):
        pass


_MISSING = object()


def _consumer_sched(monkeypatch):
    def _region(cfg):
        return ECSharedRegion(
            engine_id="eng-" + str(uuid.uuid4()), num_blocks=_N, block_size_bytes=_BS
        )

    monkeypatch.setattr(sched_mod, "create_ec_shared_region", _region)

    # ec_enable_nixl defaults to False, so this builds gate-off; the fields
    # below flip on the NIXL consumer state directly.
    # No measured widths: a consumer takes each shape from the announcement.
    s = ECCPUScheduler(
        create_ec_vllm_config(ec_role="ec_consumer", encoder_output_widths={})
    )
    # Turn on NIXL consumer state without constructing real transports.
    s._nixl_enabled = True
    s._transport = _FakeTransport()
    s._data = None
    s._compat_hash = "c"
    s._metadata_resolver._cache["image"] = {"image_grid_thw"}
    return s


def _params(mm_hash, length):
    return {
        mm_hash: {
            "peer_host": "h",
            "peer_port": 1,
            "size_bytes": length * _HID * _ES,
            "shape": [length, _HID],
        }
    }


def test_new_remote_read_defers_then_completes(monkeypatch):
    """The read is sized from the announced shape, not a local width."""
    width = 4 * _HID
    s = _consumer_sched(monkeypatch)
    fake = _FakeSession()

    # Route _start_xfer to our fake session instead of real ZMQ/NIXL, but
    # still reserve a real not-ready cache entry so mark_ready works.
    def _fake_start(mm_hash, info, size, shape):
        assert size == width * _ES
        assert shape == (1, width)
        entry = s._cache.alloc(mm_hash, size // _BS, shape)
        assert entry is not None
        fake.started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)
    params = _params("h1", 1)
    params["h1"]["size_bytes"] = width * _ES
    params["h1"]["shape"] = [1, width]
    req = _Request([_feature("h1")], params=params)

    # Step 1: unseen remote item -> read started, request deferred.
    assert s.ensure_cache_available(req, 0) is False
    assert "h1" in s._in_flight
    assert "h1" in fake.started
    s.build_connector_meta(scheduler_output=None)  # re-arms _first_in_batch

    # Session reports completion this step.
    fake._results.completed.add("h1")
    s._sessions[("h", 1)] = fake

    # Step 2: poll drains completion -> entry marked ready, request admitted.
    assert s.ensure_cache_available(req, 0) is True
    assert "h1" not in s._in_flight
    assert "h1" in s._step_completed
    entry = s._cache.get("h1")
    assert entry is not None and entry.ready
    # The scheduler now allocates encoder input; the ready entry loads through
    # the same local path as a natively cached encoding.
    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert "h1" in meta.loads
    assert meta.loads["h1"][2] == (1, width)
    assert "h1" not in s._step_completed  # cleared by promote

    # Step 3: still cached -> admitted directly, no new transfer.
    assert s.ensure_cache_available(req, 0) is True
    assert s.get_ec_connector_stats().reduce() == {"vllm:ec_cpu_remote_hits": 1}
    s.shutdown()


def test_in_flight_read_settles_without_requests_after_shutdown(monkeypatch):
    """An in-flight read still settles after its request is aborted."""
    s = _consumer_sched(monkeypatch)
    fake = _FakeSession()

    def _fake_start(mm_hash, info, size, shape):
        assert s._cache.alloc(mm_hash, size // _BS, shape) is not None
        fake.started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)
    req = _Request([_feature("h1")], params=_params("h1", 1))
    assert s.ensure_cache_available(req, 0) is False
    s._sessions[("h", 1)] = fake
    s.build_connector_meta(scheduler_output=None)

    # The request is aborted; the read is still in flight.
    s.request_finished(req)
    s.request_shutdown()
    assert s.has_pending_push_work() is True

    fake._results.completed.add("h1")
    s.build_connector_meta(scheduler_output=None)
    assert s.has_pending_push_work() is False
    s.shutdown()


@pytest.mark.parametrize("params", [None, {"x": 123}])
def test_no_remote_announcement_is_ready(monkeypatch, params):
    s = _consumer_sched(monkeypatch)
    assert s.ensure_cache_available(_Request([_feature("x")], params=params), 0)
    assert s.take_unavailable_requests() == set()
    s.shutdown()


@pytest.mark.parametrize("missing_remote_item", [False, True])
@pytest.mark.parametrize("cpu_ready", [False, True])
@pytest.mark.cpu_test
def test_runner_cache_hit_skips_remote_read(
    monkeypatch, missing_remote_item, cpu_ready
):
    """Only a remotely sourced hit with no ready CPU copy needs readmission."""
    s = _consumer_sched(monkeypatch)
    started = []

    def fail_start(mm_hash, *args):
        started.append(mm_hash)
        raise RuntimeError("producer unavailable")

    monkeypatch.setattr(s, "_start_xfer", fail_start)
    data = MultiModalKwargsItem(
        {
            "image_grid_thw": MultiModalFieldElem(
                torch.tensor([1, 2, 2]), MultiModalSharedField(batch_size=1)
            )
        }
    )
    features = [_feature("cached", data=data), _feature("local", data=data)]
    params = _params("cached", 1)
    if missing_remote_item:
        features.append(_feature("missing", data=data))
        params.update(_params("missing", 1))
    req = _Request(features, params=params)
    runner_cache = EncoderCacheManager(cache_size=2)
    runner_cache.allocate(req, 0)
    runner_cache.allocate(req, 1)
    runner_cache.free(req)
    s.bind_encoder_cache_query(runner_cache.get_cached_num_encoder_embeds)

    try:
        assert s._cache.alloc("cached", 1, (1, _HID)) is not None
        s._cache.mark_ready("cached")
        if not cpu_ready:
            assert s._cache.alloc("replacement", _N) is not None
            assert s._cache.get("cached") is None
            s._cache.mark_ready("replacement")
        assert s.ensure_cache_available(req, 0) is (not missing_remote_item)
        assert started == (["missing"] if missing_remote_item else [])
        assert s.take_unavailable_requests() == (
            {req.request_id} if missing_remote_item else set()
        )
        assert s.requires_encoder_cache_readmission(req, 0) is (not cpu_ready)
        assert not s.requires_encoder_cache_readmission(req, 1)
    finally:
        s.shutdown()


@pytest.mark.cpu_test
def test_remote_start_failure_counted_once_after_deferral(monkeypatch):
    s = _consumer_sched(monkeypatch)
    data = MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                torch.ones(1, 3), MultiModalSharedField(batch_size=1)
            )
        }
    )
    req = _Request([_feature("h1", data=data)], params=_params("h1", 1))

    def fail_connect(addr):
        raise RuntimeError("producer unavailable")

    monkeypatch.setattr(s._transport, "connect", fail_connect, raising=False)
    try:
        # No read was attempted while the cache lacked space.
        with monkeypatch.context() as patch:
            patch.setattr(s._cache, "alloc", lambda *args: None)
            assert not s.ensure_cache_available(req, 0)
        assert s.get_ec_connector_stats() is None
        s.build_connector_meta(scheduler_output=None)

        assert s.ensure_cache_available(req, 0)
        assert s._cache.get("h1") is None
        assert s.get_ec_connector_stats().reduce() == {
            "vllm:ec_cpu_remote_failures": 1,
            "vllm:ec_cpu_local_fallbacks": 1,
        }
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(req, 0)
        assert s.get_ec_connector_stats() is None
    finally:
        s.shutdown()


@pytest.mark.parametrize("payload", [None, "metadata", "pixels", "embeds", "shm"])
def test_failed_read_falls_back_only_with_local_input(monkeypatch, payload):
    """A remote miss is fatal only when local model input is unavailable."""
    s = _consumer_sched(monkeypatch)
    fake = _FakeSession()

    def _fake_start(mm_hash, info, size, shape):
        entry = s._cache.alloc(mm_hash, 1, shape)
        assert entry is not None
        fake.started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)
    fields = {
        "metadata": {"image_grid_thw": torch.tensor([1, 2, 2])},
        "pixels": {"pixel_values": torch.ones(1, 3)},
        "embeds": {"image_embeds": torch.ones(1, _HID)},
        "shm": {"address": 123, "monotonic_id": 1},
    }
    data = (
        MultiModalKwargsItem(
            {
                key: MultiModalFieldElem(value, MultiModalSharedField(batch_size=1))
                for key, value in fields[payload].items()
            }
        )
        if payload is not None
        else None
    )
    req = _Request([_feature("h1", data=data)], params=_params("h1", 1))

    # Step 1: start the read.
    assert s.ensure_cache_available(req, 0) is False
    s.build_connector_meta(scheduler_output=None)

    fake._results.tombstoned.add("h1")
    s._sessions[("h", 1)] = fake

    can_fallback = payload in ("pixels", "embeds", "shm")
    assert s.ensure_cache_available(req, 0) is can_fallback
    assert s._cache.get("h1") is None
    assert "h1" not in s._in_flight
    assert s.take_unavailable_requests() == (set() if can_fallback else {"r1"})
    assert not s._cache._reservations
    # Drained by the read, so the scheduler cannot abort it twice.
    assert s.take_unavailable_requests() == set()
    if can_fallback:
        # A later scheduling step must not retry the failed remote source.
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(req, 0)
        assert fake.started == ["h1"]
        s.prepare_local_save(req, 0)
    expected = {"vllm:ec_cpu_remote_failures": 1}
    if can_fallback:
        expected["vllm:ec_cpu_local_fallbacks"] = 1
        if payload != "embeds":
            expected["vllm:ec_cpu_local_recomputes"] = 1
    else:
        expected["vllm:ec_cpu_unavailable_requests"] = 1
    assert s.get_ec_connector_stats().reduce() == expected
    assert s.get_ec_connector_stats() is None
    s.shutdown()


def test_quarantine_pauses_remote_reads_until_blocks_settle(monkeypatch):
    s = _consumer_sched(monkeypatch)
    addr = ("h", 1)
    session = _FakeSession()
    s._sessions[addr] = session
    data = MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                torch.ones(1, 3), MultiModalSharedField(batch_size=1)
            )
        }
    )
    original = _Request([_feature("old", 8, data)], _params("old", 8), "old")
    fallback = _Request([_feature("local", 9, data)], _params("local", 9), "local")
    remote_only = _Request([_feature("remote", 9)], _params("remote", 9), "remote")

    try:
        assert not s.ensure_cache_available(original, 0)
        entry = s._cache.get("old")
        assert entry is not None
        s.build_connector_meta(scheduler_output=None)
        session._results.quarantined.add("old")

        assert s.ensure_cache_available(fallback, 0)
        assert fallback.ec_transfer_params == {}
        assert not s.ensure_cache_available(remote_only, 0)
        assert s.take_unavailable_requests() == {"remote"}
        assert session.started == ["old"]
        assert s._cache.get("old") is entry

        s.request_finished(original)
        s.request_finished(remote_only)
        s.build_connector_meta(scheduler_output=None)
        session._results.settled.append(("old", list(entry.block_ids)))
        later = _Request([_feature("remote", 9)], _params("remote", 9), "later")
        assert not s.ensure_cache_available(later, 0)
        assert session.started == ["old", "remote"]
        assert s._cache.get("old") is None
    finally:
        s.shutdown()


@pytest.mark.parametrize("retry", [False, True], ids=["in-flight", "retryable"])
def test_remote_wait_budget_survives_retries_and_long_steps(monkeypatch, retry):
    """Neither retries nor delayed scheduling may restart the request budget."""
    s = _consumer_sched(monkeypatch)
    fake = _FakeSession()
    s._sessions[("h", 1)] = fake

    def start(mm_hash, info, size, shape):
        assert s._cache.alloc(mm_hash, 1, shape) is not None
        fake.started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", start)
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    req = _Request([_feature("h1")], params=_params("h1", 1))
    assert not s.ensure_cache_available(req, 0)
    for elapsed in (20, 40, 121):
        now[0] = 1000.0 + elapsed
        if retry:
            fake._results.retryable.add("h1")
        s.build_connector_meta(scheduler_output=None)
        assert not s.ensure_cache_available(req, 0)
        assert s.take_unavailable_requests() == ({"r1"} if elapsed > 60 else set())
    assert len(fake.started) == (3 if retry else 1)
    s.shutdown()


@pytest.mark.parametrize("reservations", [False, True], ids=["unreserved", "reserved"])
def test_consumed_occurrence_preserves_wait_budget_of_later_occurrence(
    monkeypatch, reservations
):
    s = _consumer_sched(monkeypatch)
    s._enable_admission_reservations = reservations
    session = _FakeSession()
    s._sessions[("h", 1)] = session
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    later = _feature("shared", 4)
    later.mm_position = PlaceholderRange(offset=8, length=4)
    req = _Request([_feature("shared", 4), later], _params("shared", 4))
    req.status = RequestStatus.RUNNING
    try:
        assert not s.ensure_cache_available(req, 4)
        assert session.started == ["shared"]

        # Each retry is within the budget on its own. Together they exceed it.
        retry_interval = sched_mod._ADMIT_DEFER_TIMEOUT_S / 2 + 1
        for failures in (set(), {req.request_id}):
            now += retry_interval
            session._results.retryable.add("shared")
            s.build_connector_meta(scheduler_output=None)
            assert not s.ensure_cache_available(req, 4)
            assert s.take_unavailable_requests() == failures
        assert session.started == ["shared", "shared"]
    finally:
        s.shutdown()


def test_retryable_read_re_requests_without_admitting(monkeypatch):
    """A not-ready NACK defers the request and re-requests the read.

    Unlike a tombstone it never admits the request, because an admitted request
    whose media was rewritten away upstream has no embedding and no way to
    recompute one.
    """
    s = _consumer_sched(monkeypatch)
    fake = _FakeSession()

    def _fake_start(mm_hash, info, size, shape):
        entry = s._cache.alloc(mm_hash, 1, shape)
        assert entry is not None
        fake.started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)
    req = _Request([_feature("h1")], params=_params("h1", 1))

    assert s.ensure_cache_available(req, 0) is False
    s.build_connector_meta(scheduler_output=None)

    # Producer's save has not landed: retryable, not tombstoned.
    fake._results.retryable.add("h1")
    s._sessions[("h", 1)] = fake

    # The entry is released and the read re-issued in the same step, so the
    # request stays deferred rather than being admitted unfetched.
    assert s.ensure_cache_available(req, 0) is False
    assert "h1" in s._in_flight
    assert "h1" not in s._tombstones
    assert fake.started.count("h1") == 2
    assert s.get_ec_connector_stats().reduce() == {"vllm:ec_cpu_remote_retries": 1}
    s.shutdown()


@pytest.mark.parametrize(
    "fields",
    [
        {"size_bytes": 999},
        {"size_bytes": None},
        {"size_bytes": "big"},
        {"size_bytes": _MISSING},
        {"shape": _MISSING},
        {"shape": [2, _HID]},
    ],
    ids=[
        "size-mismatch",
        "null-size",
        "text-size",
        "no-size",
        "no-shape",
        "wrong-rows",
    ],
)
def test_invalid_announcement_fails_the_request(monkeypatch, fields):
    """An unusable announced size or shape fails the request, not the engine."""
    s = _consumer_sched(monkeypatch)
    announced = {**_params("h1", 1)["h1"], **fields}
    announced = {k: v for k, v in announced.items() if v is not _MISSING}
    req = _Request([_feature("h1")], params={"h1": announced})
    assert s.ensure_cache_available(req, 0) is False
    assert s.take_unavailable_requests() == {"r1"}
    assert "h1" not in s._in_flight
    assert s._cache.get("h1") is None
    s.shutdown()


def test_deferral_budget_is_per_request(monkeypatch):
    """Shared hashes have independent wait budgets and cancellation cleanup."""
    s = _consumer_sched(monkeypatch)
    monkeypatch.setattr(s._cache, "alloc", lambda key, n, shape=None: None)
    params = _params("h1", 1)
    old = _Request([_feature("h1")], params=params, req_id="old")
    new = _Request([_feature("h1")], params=params, req_id="new")

    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    assert s.ensure_cache_available(old, 0) is False
    now[0] += sched_mod._ADMIT_DEFER_TIMEOUT_S - 1
    assert s.ensure_cache_available(new, 0) is False
    assert s.take_unavailable_requests() == set()

    now[0] += 2
    # `old` is now past its budget; `new` is not.
    assert s.ensure_cache_available(new, 0) is False
    assert s.take_unavailable_requests() == set()
    assert s.request_finished(new) == (False, None)
    assert set(s._deferred_since["h1"]) == {"old"}
    assert s.ensure_cache_available(old, 0) is False
    assert s.take_unavailable_requests() == {"old"}
    assert "h1" not in s._in_flight
    s.shutdown()


def test_metadata_only_entry_admits_without_transfer(monkeypatch):
    # A producer that reported placeholder metadata but had no cache entry
    # to transfer omits peer_host/peer_port/size_bytes entirely; the consumer
    # must fall back to local compute rather than treating that as a size
    # mismatch.
    s = _consumer_sched(monkeypatch)
    metadata_only = {"h1": {"image_grid_thw": [1, 2, 3]}}
    req = _Request([_feature("h1")], params=metadata_only)
    assert s.ensure_cache_available(req, 0) is True
    assert "h1" not in s._in_flight
    assert s._cache.get("h1") is None
    s.shutdown()


def test_orphan_not_ready_entry_defers_no_realloc(monkeypatch):
    # Post-quarantine, post-tombstone-consumed orphan: a not-ready cache
    # entry exists for the mm_hash, but the hash is tracked in none of
    # _in_flight / _step_completed / _tombstones. Its blocks are held by a
    # quarantined/settling DMA and must not be re-allocated.
    s = _consumer_sched(monkeypatch)
    entry = s._cache.alloc("h1", 1)
    assert entry is not None and not entry.ready
    assert "h1" not in s._in_flight
    assert "h1" not in s._step_completed
    assert "h1" not in s._tombstones

    # Spy on alloc: record calls, delegate to the real allocator (which
    # asserts on a duplicate key). A re-alloc for "h1" is the bug.
    real_alloc = s._cache.alloc
    calls: list[str] = []

    def _spy_alloc(key, n):
        calls.append(key)
        return real_alloc(key, n)

    monkeypatch.setattr(s._cache, "alloc", _spy_alloc)
    req = _Request([_feature("h1")], params=_params("h1", 1))

    # Must not raise; the request is deferred while the DMA settles, the
    # orphan entry is untouched, and alloc is never called again.
    assert s.ensure_cache_available(req, 0) is False
    assert calls == []
    assert s._cache.get("h1") is entry
    assert not entry.ready
    assert s.take_unavailable_requests() == set()
    s.shutdown()


def test_already_computed_feature_admits_without_transfer(monkeypatch):
    # A feature entirely within num_computed_tokens is skipped by admit; no
    # cache lookup/alloc or transfer should be triggered for it.
    s = _consumer_sched(monkeypatch)
    calls: list[str] = []
    real_alloc = s._cache.alloc

    def _spy_alloc(key, n):
        calls.append(key)
        return real_alloc(key, n)

    monkeypatch.setattr(s._cache, "alloc", _spy_alloc)
    # Feature spans [0, 4); with num_computed_tokens=4 it is fully computed.
    req = _Request([_feature("h1", length=4)], params=_params("h1", 4))

    assert s.ensure_cache_available(req, 4) is True
    assert "h1" not in s._in_flight
    assert calls == []
    s.shutdown()


def test_local_ready_entry_admits_without_transfer(monkeypatch):
    # A READY entry already present in the cache is a local hit: admit
    # returns True and no new transfer is started for that mm_hash.
    s = _consumer_sched(monkeypatch)
    entry = s._cache.alloc("h1", 1)
    assert entry is not None
    s._cache.mark_ready("h1")
    req = _Request([_feature("h1")], params=_params("h1", 1))

    assert s.ensure_cache_available(req, 0) is True
    assert "h1" not in s._in_flight
    s.shutdown()


def test_in_flight_hash_defers_without_second_transfer(monkeypatch):
    # A mm_hash already tracked in _in_flight must defer the request rather
    # than starting a duplicate transfer.
    s = _consumer_sched(monkeypatch)
    started: list[str] = []

    def _spy_start_xfer(mm_hash, info, size, shape):
        started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _spy_start_xfer)
    s._in_flight.add("h1")
    req = _Request([_feature("h1")], params=_params("h1", 1))

    assert s.ensure_cache_available(req, 0) is False
    assert started == []
    s.shutdown()


def test_peer_down_frees_blocks_once_the_read_settles(monkeypatch):
    """Blocks of a READ in flight when its producer goes down are freed only
    after the READ settles, and not lost with the closed session."""
    from unittest.mock import MagicMock

    from vllm.distributed.ec_transfer.ec_connector.cpu.session import ConsumerXfer

    s = _consumer_sched(monkeypatch)
    assert s._cache.alloc("h1", 2, (1, _HID)) is not None
    data = MagicMock()
    data.check_xfer_state.return_value = "PROC"
    data.xfer_in_flight.return_value = False
    xfer = ConsumerXfer(
        mm_hash="h1",
        block_indices=[0, 1],
        addr=("h", 1),
        deadline=time.monotonic() + 60,
        data=data,
        consumer_session_id="sess",
    )
    xfer.transfer_handle = 7

    class _DownSession(_FakeSession):
        def on_peer_down(self):
            xfer.quarantine(time.monotonic())
            self._results.quarantined.add("h1")

        def take_quarantined(self):
            return [xfer]

    s._sessions[("h", 1)] = _DownSession()
    s._in_flight.add("h1")
    s._on_peer_down(("h", 1))
    assert ("h", 1) not in s._sessions

    s._poll_step()
    assert s._cache.get("h1") is not None  # still being written
    assert s._quarantined_blocks == {"h1": 2}

    data.check_xfer_state.return_value = "DONE"
    s._poll_step()
    assert s._cache.get("h1") is None
    assert not s._quarantined_blocks
    assert s._orphaned_xfers == []
    s.shutdown()


def test_peer_down_reclaims_blocks_with_nixl_deferred_agent_removal(monkeypatch):
    """On peer-down, closing the ConsumerSession must not remove the remote
    NIXL agent while an orphaned READ is still in flight; otherwise NIXL 1.5.2
    raises NOT_FOUND on check_xfer_state() and strands the target blocks in
    quarantine indefinitely."""
    from unittest.mock import MagicMock, patch

    import msgspec

    from vllm.distributed.ec_transfer.ec_connector.cpu.data.nixl import (
        NixlDataTransport,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
        XferAck,
        XferStatus,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
        ConsumerSession,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.utils import (
        serialize_region_layout,
    )

    nixl_path = "vllm.distributed.ec_transfer.ec_connector.cpu.data.nixl"
    nixl = MagicMock()
    nixl.get_agent_metadata.return_value = b"consumer-meta"
    nixl.get_reg_descs.return_value = MagicMock()
    nixl.get_xfer_descs.return_value = MagicMock()
    nixl.prep_xfer_dlist.side_effect = [11, 22]
    nixl.add_remote_agent.return_value = "producer-agent"
    nixl.make_prepped_xfer.return_value = 77

    removed_agents: set[str] = set()
    xfer_state = ["PROC"]

    def check_state(handle):
        if "producer-agent" in removed_agents:
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        return xfer_state[0]

    def remove_agent(name):
        removed_agents.add(name)

    nixl.check_xfer_state.side_effect = check_state
    nixl.remove_remote_agent.side_effect = remove_agent

    with (
        patch(f"{nixl_path}.NixlWrapper", return_value=nixl),
        patch(f"{nixl_path}.nixl_agent_config", return_value=MagicMock()),
    ):
        data = NixlDataTransport("consumer", 0, _N, _BS, _N * _BS)
    data._nixl = nixl

    s = _consumer_sched(monkeypatch)
    s._data = data
    s._transport.remove = MagicMock()
    entry = s._cache.alloc("h1", 2, (1, _HID))
    assert entry is not None

    session = ConsumerSession(
        addr=("h", 1),
        zmq_conn=MagicMock(),
        transport=s._transport,
        data=data,
        compat_hash="c",
    )
    session.start_xfer("h1", list(entry.block_ids), deadline=time.monotonic() + 60)
    raw_ack = msgspec.msgpack.encode(
        XferAck(
            mm_hash="h1",
            status=XferStatus.OK,
            session_id=session._session_id,
            request_id=1,
            src_block_indices=[0, 1],
            agent_metadata=b"producer-meta",
            mem_descriptor=serialize_region_layout((0, _N, _BS, 0)),
        )
    )
    session.poll([raw_ack], time.monotonic())
    nixl.transfer.assert_called_once_with(77)

    s._sessions[("h", 1)] = session
    s._in_flight.add("h1")

    # Producer goes down: session quarantines the READ, scheduler adopts it as
    # an orphan, and session.close() calls remove_remote_peer().
    s._on_peer_down(("h", 1))
    assert ("h", 1) not in s._sessions
    assert len(s._orphaned_xfers) == 1
    assert "producer-agent" not in removed_agents
    nixl.remove_remote_agent.assert_not_called()

    # While still PROC, polling succeeds (no NOT_FOUND) and blocks stay held.
    s._poll_step()
    assert s._cache.get("h1") is not None
    assert len(s._orphaned_xfers) == 1
    assert s._cache.alloc("fill", _N) is None

    # Once the orphaned READ finishes, blocks are reclaimed and the deferred
    # remote-agent removal runs.
    xfer_state[0] = "DONE"
    s._poll_step()
    assert s._orphaned_xfers == []
    assert s._cache.get("h1") is None
    nixl.release_xfer_handle.assert_called_once_with(77)
    nixl.remove_remote_agent.assert_called_once_with("producer-agent")
    # All blocks are back in the free pool.
    assert s._cache.alloc("reclaimed", _N) is not None
    s.shutdown()


@pytest.mark.parametrize(
    "after_quarantine_timeout",
    [False, True],
    ids=["before-timeout", "after-timeout"],
)
def test_peer_down_reclaims_blocks_and_unblocks_restart_on_remote_disconnect(
    monkeypatch, after_quarantine_timeout
):
    """When a producer dies and NIXL 1.5.2 caches NIXL_ERR_REMOTE_DISCONNECT on
    the orphaned READ handle, subsequent check_xfer_state() calls keep throwing.
    Releasing the disconnected handle must reclaim target blocks, run deferred
    remove_remote_agent(), and preserve the restarted producer registration."""
    from unittest.mock import MagicMock, patch

    import msgspec

    from vllm.distributed.ec_transfer.ec_connector.cpu.data.nixl import (
        NixlDataTransport,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
        XferAck,
        XferStatus,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
        _CONSUMER_QUARANTINE_TIMEOUT_S,
        ConsumerSession,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.utils import (
        serialize_region_layout,
    )

    class nixlRemoteDisconnectError(RuntimeError):
        pass

    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    nixl_path = "vllm.distributed.ec_transfer.ec_connector.cpu.data.nixl"
    nixl = MagicMock()
    nixl.get_agent_metadata.return_value = b"consumer-meta"
    nixl.get_reg_descs.return_value = MagicMock()
    nixl.get_xfer_descs.return_value = MagicMock()
    nixl.prep_xfer_dlist.side_effect = [11, 22, 33]
    nixl.make_prepped_xfer.side_effect = [77, 78]

    registered_meta: dict[str, bytes] = {}
    cached_status: dict[int, str | Exception] = {77: "PROC", 78: "DONE"}
    released_handles: list[int] = []

    def add_remote_agent(metadata: bytes) -> str:
        name = (
            "producer-agent" if metadata == b"producer-meta-v1" else "restarted-agent"
        )
        registered_meta[name] = metadata
        return name

    def remove_remote_agent(name: str) -> None:
        registered_meta.pop(name, None)

    def check_state(handle: int) -> str:
        assert handle not in released_handles, "use-after-free on released handle"
        agent = "producer-agent" if handle == 77 else "restarted-agent"
        if agent not in registered_meta:
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        val = cached_status[handle]
        if isinstance(val, Exception):
            raise val
        return val

    def release_handle(handle: int) -> None:
        released_handles.append(handle)

    nixl.add_remote_agent.side_effect = add_remote_agent
    nixl.remove_remote_agent.side_effect = remove_remote_agent
    nixl.check_xfer_state.side_effect = check_state
    nixl.release_xfer_handle.side_effect = release_handle

    with (
        patch(f"{nixl_path}.NixlWrapper", return_value=nixl),
        patch(f"{nixl_path}.nixl_agent_config", return_value=MagicMock()),
    ):
        data = NixlDataTransport("consumer", 0, _N, _BS, _N * _BS)
    data._nixl = nixl

    s = _consumer_sched(monkeypatch)
    s._data = data
    s._transport.remove = MagicMock()
    entry = s._cache.alloc("h1", 2, (1, _HID))
    assert entry is not None

    mem_desc = serialize_region_layout((0, _N, _BS, 0))
    session = ConsumerSession(
        addr=("h", 1),
        zmq_conn=MagicMock(),
        transport=s._transport,
        data=data,
        compat_hash="c",
    )
    session.start_xfer("h1", list(entry.block_ids), deadline=clock[0] + 60)
    raw_ack = msgspec.msgpack.encode(
        XferAck(
            mm_hash="h1",
            status=XferStatus.OK,
            session_id=session._session_id,
            request_id=1,
            src_block_indices=[0, 1],
            agent_metadata=b"producer-meta-v1",
            mem_descriptor=mem_desc,
        )
    )
    session.poll([raw_ack], clock[0])
    nixl.transfer.assert_called_once_with(77)

    s._sessions[("h", 1)] = session
    s._in_flight.add("h1")

    # Producer dies: READ is quarantined and remove_remote_agent is deferred.
    s._on_peer_down(("h", 1))
    assert ("h", 1) not in s._sessions
    assert len(s._orphaned_xfers) == 1
    assert "producer-agent" in registered_meta
    nixl.remove_remote_agent.assert_not_called()

    if after_quarantine_timeout:
        # Advance past quarantine timeout while still PROC so handle 77 parks.
        clock[0] += _CONSUMER_QUARANTINE_TIMEOUT_S + 1.0
        s._poll_step()
        assert len(s._orphaned_xfers) == 1
        assert s._cache.get("h1") is not None
        assert data.xfer_in_flight(77)
        assert released_handles == []
        nixl.remove_remote_agent.assert_not_called()

    # A restart can register under its own agent name while 77 is still PROC.
    assert data.add_remote_peer(b"producer-meta-v2", mem_desc) == "restarted-agent"
    assert registered_meta["producer-agent"] == b"producer-meta-v1"

    # NIXL 1.5.2 transitions handle 77 to cached REMOTE_DISCONNECT: every
    # subsequent check_xfer_state(77) keeps throwing it.
    cached_status[77] = nixlRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")

    # Polling reclaims the target blocks and runs deferred remove_remote_agent.
    clock[0] += 1.0
    s._poll_step()
    assert s._orphaned_xfers == []
    assert s._cache.get("h1") is None
    assert released_handles == [77]
    assert "producer-agent" not in registered_meta
    nixl.remove_remote_agent.assert_called_once_with("producer-agent")
    assert not data.region_in_use()
    # All blocks are back in the free pool.
    reclaimed = s._cache.alloc("reclaimed", _N)
    assert reclaimed is not None
    s._cache.discard("reclaimed")

    # Cleaning up the old agent leaves the restarted producer usable.
    assert registered_meta["restarted-agent"] == b"producer-meta-v2"
    h2 = data.post_read([0], "restarted-agent", [0], notif_msg=b"s:2:h2")
    assert h2 == 78
    assert data.check_xfer_state(h2) == "DONE"
    data.release_xfer_handle(h2)
    assert released_handles == [77, 78]
    s.shutdown()


@pytest.mark.parametrize("second_blocks", [4, 8])
def test_admission_protects_partial_reads_and_preserves_parallelism(
    monkeypatch, second_blocks
):
    """Reserve a complete request before starting any of its reads."""
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    first = _Request(
        [_feature("a", 6), _feature("b", 6)],
        _params("a", 6) | _params("b", 6),
        "first",
    )
    second = _Request(
        [_feature("c", second_blocks)],
        _params("c", second_blocks),
        "second",
    )
    fits = second_blocks == 4

    try:
        assert not s.ensure_cache_available(first, 0)
        assert session.started == ["a", "b"]
        session._results.completed.add("a")
        s.build_connector_meta(scheduler_output=None)

        assert not s.ensure_cache_available(second, 0)
        assert s.has_cache_item("a")
        assert session.started == (["a", "b", "c"] if fits else ["a", "b"])

        session._results.completed.add("b")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(first, 0)
        assert not s.ensure_cache_available(second, 0)
        assert s.has_cache_item("a")
        assert s.has_cache_item("b")
        assert s.request_finished(first) == (False, None)

        assert not s.ensure_cache_available(second, 0)
        assert session.started == ["a", "b", "c"]
    finally:
        s.shutdown()


def test_shared_admission_keeps_cpu_hit_until_last_request_and_load_release(
    monkeypatch,
):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    assert s._cache.alloc("shared", 8, (8, _HID)) is not None
    s._cache.mark_ready("shared")
    first = _Request(
        [_feature("shared", 8), _feature("shared", 8), _feature("a", 4)],
        _params("shared", 8) | _params("a", 4),
        "first",
    )
    second = _Request(
        [_feature("shared", 8), _feature("b", 4)],
        _params("shared", 8) | _params("b", 4),
        "second",
    )
    third = _Request([_feature("c", 9)], _params("c", 9), "third")
    try:
        assert not s.ensure_cache_available(first, 0)
        assert not s.ensure_cache_available(second, 0)
        assert session.started == ["a", "b"]
        assert s.request_finished(first) == (False, None)
        assert not s.ensure_cache_available(third, 0)
        assert s.has_cache_item("shared")
        assert session.started == ["a", "b"]

        session._results.completed.update(("a", "b"))
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(second, 0)
        s.update_state_after_alloc(second, 0)
        meta = s.build_connector_meta(scheduler_output=None)
        transfer_id, _, _ = meta.loads["shared"]
        assert s.request_finished(second) == (False, None)
        assert not s.ensure_cache_available(third, 0)
        assert session.started == ["a", "b"]
        assert s.has_cache_item("shared")

        output = ECConnectorOutput(
            ec_connector_worker_meta=ECCPUWorkerMetadata(completed_loads=[transfer_id])
        )
        s.update_connector_output(output)
        s.update_connector_output(output)
        assert not s.ensure_cache_available(third, 0)
        assert session.started == ["a", "b", "c"]
    finally:
        s.shutdown()
    assert not s._cache._reservations
    assert not s._cache._reserved_missing_blocks


def test_capacity_wait_is_fifo_and_does_not_spend_transfer_timeout(monkeypatch):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    active = _Request([_feature("a", 8)], _params("a", 8), "active")
    oldest = _Request([_feature("b", 9)], _params("b", 9), "oldest")
    later = _Request([_feature("c", 1)], _params("c", 1), "later")
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    try:
        assert not s.ensure_cache_available(active, 0)
        assert not s.ensure_cache_available(oldest, 0)
        assert not s.ensure_cache_available(later, 0)
        assert session.started == ["a"]

        now += 2 * sched_mod._ADMIT_DEFER_TIMEOUT_S
        session._results.completed.add("a")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(active, 0)
        assert not s.ensure_cache_available(oldest, 0)
        assert s.take_unavailable_requests() == set()
        assert s.request_finished(active) == (False, None)
        assert not s.ensure_cache_available(later, 0)
        assert not s.ensure_cache_available(oldest, 0)
        assert session.started == ["a", "b"]
        assert not s.ensure_cache_available(later, 0)
        assert session.started == ["a", "b", "c"]
    finally:
        s.shutdown()


def test_running_readmission_blocks_smaller_waiter_after_repeated_failures(monkeypatch):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    names = ("holder", "running", "smaller")
    sizes = (12, 12, 4)
    holder, running, smaller = create_requests(
        num_requests=3,
        num_tokens=16,
        mm_hashes_list=[[name] for name in names],
        mm_positions=[[PlaceholderRange(offset=0, length=blocks)] for blocks in sizes],
    )
    for request, name, blocks in zip((holder, running, smaller), names, sizes):
        request.ec_transfer_params = _params(name, blocks)
    holder.status = running.status = RequestStatus.RUNNING

    try:
        assert not s.ensure_cache_available(holder, 0)
        assert not s.ensure_cache_available(running, 0)
        s.build_connector_meta(scheduler_output=None)

        assert not s.ensure_cache_available(running, 0)
        assert not s.ensure_cache_available(smaller, 0)
        assert session.started == ["holder"]
    finally:
        s.shutdown()


def test_scheduler_skipped_waiter_lets_eligible_requests_pass(monkeypatch):
    # max_loras-style skip: when the scheduler skips the FIFO head (an
    # earlier eligibility check stops it), an eligible later request passes
    # it and claims the free capacity instead of starving behind it; the
    # head keeps its place and is admitted first once it runs again.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session

    def req(name, blocks):
        return _Request([_feature(name, blocks)], _params(name, blocks), name)

    holder = req("holder", 12)
    head = req("head", 12)
    follower = req("follower", 3)
    try:
        assert not s.ensure_cache_available(holder, 0)
        session._results.completed.add("holder")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(holder, 0)

        # head (12) cannot fit behind holder's pinned 12; follower (3) fits
        # but the FIFO gate holds it back in the same scheduling pass.
        assert not s.ensure_cache_available(head, 0)
        assert not s.ensure_cache_available(follower, 0)
        assert "follower" not in session.started

        # Next pass: the scheduler skips head and reaches follower, which
        # passes the skipped head and starts its read.
        s.build_connector_meta(scheduler_output=None)
        s.set_waiting_lora_blocked(lambda request: request is head)
        assert not s.ensure_cache_available(follower, 0)  # pending, but started
        assert session.started == ["holder", "follower"]
        assert next(iter(s._capacity_waiters)) == "head"  # place preserved

        # holder finishes; head is eligible again and still first in line.
        assert s.request_finished(holder) == (False, None)
        s.build_connector_meta(scheduler_output=None)
        assert not s.ensure_cache_available(head, 0)  # pending, but started
        assert session.started == ["holder", "follower", "head"]
    finally:
        s.shutdown()


def test_eligible_waiter_behind_a_skipped_head_still_blocks_newcomers(monkeypatch):
    # The bypass only passes waiters the scheduler skipped: an eligible
    # waiter behind a skipped head still reaches the admission point each
    # pass, and a newcomer must not overtake it.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session

    def req(name, blocks):
        return _Request([_feature(name, blocks)], _params(name, blocks), name)

    holder = req("holder", 12)
    skipped = req("skipped", 12)
    active = req("active", 12)
    newcomer = req("newcomer", 3)
    try:
        assert not s.ensure_cache_available(holder, 0)
        session._results.completed.add("holder")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(holder, 0)
        assert not s.ensure_cache_available(skipped, 0)  # 12 > 4 free: waits
        assert not s.ensure_cache_available(active, 0)  # waits behind skipped

        # Next pass: the scheduler skips `skipped` but re-attempts `active`,
        # which still cannot fit and stays ahead of any newcomer.
        s.build_connector_meta(scheduler_output=None)
        s.set_waiting_lora_blocked(lambda request: request is skipped)
        assert not s.ensure_cache_available(active, 0)
        assert not s.ensure_cache_available(newcomer, 0)
        assert session.started == ["holder"]
        assert list(s._capacity_waiters) == ["skipped", "active", "newcomer"]
    finally:
        s.shutdown()


def test_continuous_small_replacement_does_not_starve_large_waiter(monkeypatch):
    # A 16-block region starts with eight 1-block owners, so a 12-block
    # waiter cannot fit and becomes the FIFO head. Every finished small is
    # immediately replaced by a newcomer that individually fits. Without
    # the FIFO gate the newcomers would keep starting and the large read
    # would never begin; with it the head starts on the fourth release.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session

    def req(name, blocks):
        return _Request([_feature(name, blocks)], _params(name, blocks), name)

    active = [req(f"seed{i}", 1) for i in range(8)]
    large = req("large", 12)
    try:
        for owner in active:
            assert not s.ensure_cache_available(owner, 0)
            session._results.completed.add(owner.request_id)
        s.build_connector_meta(scheduler_output=None)
        assert not s.ensure_cache_available(large, 0)

        queued = []
        for replacements in range(1, 33):
            incumbent = active.pop(0)
            assert s.ensure_cache_available(incumbent, 0)
            assert s.request_finished(incumbent) == (False, None)
            assert not s.ensure_cache_available(large, 0)
            if "large" in session.started:
                # 16 blocks, 8 held, 12 needed: the fourth release admits it.
                assert replacements == 4
                break
            newcomer = req(f"small{replacements}", 1)
            assert not s.ensure_cache_available(newcomer, 0)
            assert newcomer.request_id not in session.started
            queued.append(newcomer)
            s.build_connector_meta(scheduler_output=None)
        else:
            pytest.fail("large waiter never started under sustained replacement")

        # Once the large request finishes and releases, smalls resume
        # admission: the ones queued behind it in order, then fresh arrivals.
        session._results.completed.add("large")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(large, 0)
        assert s.request_finished(large) == (False, None)
        for waiter in queued:
            assert not s.ensure_cache_available(waiter, 0)
            assert waiter.request_id in session.started
        resumed = req("resumed", 1)
        assert not s.ensure_cache_available(resumed, 0)
        assert resumed.request_id in session.started
        session._results.completed.add("resumed")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(resumed, 0)
        assert s.take_unavailable_requests() == set()
    finally:
        s.shutdown()
    assert not s._cache._reservations
    assert not s._cache._reserved_missing_blocks


def _running_with_gpu_hit(name, blocks, gpu_blocks):
    running = _Request(
        [_feature(name, blocks), _feature("gpu", gpu_blocks)],
        _params(name, blocks) | _params("gpu", gpu_blocks),
        "running",
    )
    running.status = RequestStatus.RUNNING
    return running


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "expired"])
@pytest.mark.parametrize("local_input", [True, False], ids=["fallback", "remote-only"])
def test_reclaimed_owner_resolves_failure_before_capacity(
    monkeypatch, terminal, local_input
):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    data = (
        MultiModalKwargsItem(
            {
                "pixel_values": MultiModalFieldElem(
                    torch.ones(1, 3), MultiModalSharedField(batch_size=1)
                )
            }
        )
        if local_input
        else None
    )
    owner = _Request([_feature("owner", 12, data=data)], _params("owner", 12), "owner")
    running = _Request([_feature("running", 8)], _params("running", 8), "running")
    running.status = RequestStatus.RUNNING
    try:
        assert not s.ensure_cache_available(owner, 0)
        # Reclaim the logical reservation while the READ still holds its blocks.
        assert not s.ensure_cache_available(running, 0)
        assert session.started == ["owner"]
        if terminal:
            session._results.tombstoned.add("owner")
        else:
            session._results.retryable.add("owner")
            now += sched_mod._ADMIT_DEFER_TIMEOUT_S + 1
        s.build_connector_meta(scheduler_output=None)

        assert not s.ensure_cache_available(running, 0)
        assert session.started == ["owner", "running"]
        assert s.ensure_cache_available(owner, 0) is local_input
        assert s.take_unavailable_requests() == (set() if local_input else {"owner"})
        assert session.started == ["owner", "running"]

        later = _Request([_feature("later", 4)], _params("later", 4), "later")
        assert not s.ensure_cache_available(later, 0)
        assert session.started == ["owner", "running", "later"]
    finally:
        s.shutdown()


@pytest.mark.parametrize("hit", ["cpu-ready", "read-completed", "runner"])
def test_resolved_input_clears_wait_budget_before_capacity(monkeypatch, hit):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    owner = _Request(
        [_feature("ready", 4), _feature("retry", 12)],
        _params("ready", 4) | _params("retry", 12),
        "owner",
    )
    running = _Request([_feature("running", 12)], _params("running", 12), "running")
    running.status = RequestStatus.RUNNING
    filler = _Request([_feature("filler", 4)], _params("filler", 4), "filler")
    filler.status = RequestStatus.RUNNING
    runner_hits: dict[int, int] = {}
    s.bind_encoder_cache_query(
        lambda request, i: runner_hits.get(i) if request is owner else None
    )
    try:
        assert not s.ensure_cache_available(owner, 0)
        assert not s.ensure_cache_available(running, 0)
        assert session.started == ["ready", "retry"]

        if hit == "runner":
            session._results.retryable.add("ready")
            runner_hits[0] = 4
        else:
            session._results.completed.add("ready")
        session._results.retryable.add("retry")
        s.build_connector_meta(scheduler_output=None)
        assert not s.ensure_cache_available(running, 0)
        if hit != "read-completed":
            assert not s.ensure_cache_available(owner, 0)
        assert session.started == ["ready", "retry", "running"]

        # Another running request evicts the completed embedding. The other
        # input gets a runner hit, leaving only the evicted embedding to read.
        assert not s.ensure_cache_available(filler, 0)
        runner_hits.clear()
        runner_hits[1] = 12
        s.build_connector_meta(scheduler_output=None)
        now += sched_mod._ADMIT_DEFER_TIMEOUT_S + 1
        assert not s.ensure_cache_available(owner, 0)
        assert s.take_unavailable_requests() == set()
        assert session.started == ["ready", "retry", "running", "filler"]

        s.request_finished(running)
        s.request_finished(filler)
        session._results.completed.update(("running", "filler"))
        s.build_connector_meta(scheduler_output=None)
        assert not s.ensure_cache_available(owner, 0)
        assert session.started[-1] == "ready"
        assert session.started.count("ready") == 2

        session._results.completed.add("ready")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(owner, 0)
    finally:
        s.shutdown()


def test_reclaim_does_not_reset_the_remote_wait_budget(monkeypatch):
    # A running readmission reclaims a waiting owner's ready space while the
    # owner's other READ is still pending. That pending transfer's wait
    # budget must survive the revoke/re-acquire cycle; restarting it per
    # tenure would let repeated reclaims mask a dead transfer indefinitely.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    hit = True
    running = _running_with_gpu_hit("r", 8, 4)
    s.bind_encoder_cache_query(
        lambda req, i: 4 if req is running and i == 1 and hit else None
    )
    owner = _Request(
        [_feature("wr", 4), _feature("wp", 4)],
        _params("wr", 4) | _params("wp", 4),
        "owner",
    )
    try:
        assert not s.ensure_cache_available(owner, 0)
        session._results.completed.add("wr")
        s.build_connector_meta(scheduler_output=None)
        assert not s.ensure_cache_available(owner, 0)  # wp still pending
        assert not s.ensure_cache_available(running, 0)
        session._results.completed.add("r")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)

        now += 0.5 * sched_mod._ADMIT_DEFER_TIMEOUT_S
        hit = False
        assert s.requires_encoder_cache_readmission(running, 1)
        assert not s.ensure_cache_available(running, 0)  # reclaims wr's space
        assert "gpu" in session.started

        # In the reclaim's own scheduling pass, a fitting newcomer queues
        # behind the just-revoked owner, which requeued at the head.
        nxt = _Request([_feature("n", 1)], _params("n", 1), "next")
        assert not s.ensure_cache_available(nxt, 0)
        assert "n" not in session.started

        session._results.completed.add("gpu")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)
        assert s.request_finished(running) == (False, None)

        # Next pass: the scheduler attempts the revoked owner first (it
        # arrived first). The owner re-acquires capacity; wp's READ is still
        # in flight, is not posted again, and keeps its original budget
        # start.
        assert not s.ensure_cache_available(owner, 0)
        assert session.started.count("wp") == 1
        assert session.started.count("wr") == 2  # refetched after the reclaim

        # With the owner re-admitted ahead of it, the newcomer starts too.
        assert not s.ensure_cache_available(nxt, 0)
        assert "n" in session.started

        now += 0.7 * sched_mod._ADMIT_DEFER_TIMEOUT_S
        assert not s.ensure_cache_available(owner, 0)
        assert s.take_unavailable_requests() == {"owner"}
        # The drained head no longer holds the gate; the next waiter runs.
        assert not s.ensure_cache_available(nxt, 0)
    finally:
        s.shutdown()


def test_reclaim_may_evict_a_ready_entry_and_cause_one_refetch(monkeypatch):
    # Reclaim releases the admission pin on a ready-but-unconsumed entry,
    # and the expansion that needed the space may evict it. The revoked
    # owner then re-reads the hash once it re-acquires capacity.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    hit = True
    running = _running_with_gpu_hit("r", 8, 8)
    s.bind_encoder_cache_query(
        lambda req, i: 8 if req is running and i == 1 and hit else None
    )
    owner = _Request([_feature("o", 6)], _params("o", 6), "owner")
    try:
        assert not s.ensure_cache_available(owner, 0)
        session._results.completed.add("o")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(owner, 0)
        assert not s.ensure_cache_available(running, 0)
        session._results.completed.add("r")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)

        hit = False
        assert s.requires_encoder_cache_readmission(running, 1)
        assert not s.ensure_cache_available(running, 0)
        assert s._cache.get("o") is None
        session._results.completed.add("gpu")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)
        assert s.request_finished(running) == (False, None)

        assert not s.ensure_cache_available(owner, 0)
        assert session.started.count("o") == 2
        session._results.completed.add("o")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(owner, 0)
        assert session.started.count("o") == 2
        assert s.take_unavailable_requests() == set()
    finally:
        s.shutdown()


def test_reclaimed_owner_requeues_first_and_waiters_keep_order(monkeypatch):
    # A revoked owner requeues ahead of the ordinary waiters it was revoked
    # for, and the remaining waiters keep their FIFO order behind it.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    hit = True
    running = _running_with_gpu_hit("r", 8, 4)
    s.bind_encoder_cache_query(
        lambda req, i: 4 if req is running and i == 1 and hit else None
    )
    owner = _Request([_feature("o", 6)], _params("o", 6), "owner")
    big = _Request([_feature("h", 12)], _params("h", 12), "big")
    second = _Request([_feature("s2", 1)], _params("s2", 1), "second")
    third = _Request([_feature("s3", 1)], _params("s3", 1), "third")
    try:
        assert not s.ensure_cache_available(owner, 0)
        session._results.completed.add("o")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(owner, 0)
        assert not s.ensure_cache_available(running, 0)
        session._results.completed.add("r")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)
        assert not s.ensure_cache_available(big, 0)
        assert not s.ensure_cache_available(second, 0)
        assert not s.ensure_cache_available(third, 0)

        hit = False
        assert s.requires_encoder_cache_readmission(running, 1)
        assert not s.ensure_cache_available(running, 0)
        session._results.completed.add("gpu")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)
        assert s.request_finished(running) == (False, None)

        # The scheduler attempts the revoked owner first (it arrived first):
        # it requeues at the head and restarts its read, and the waiters
        # behind it re-attempt too, so a fitting newcomer still stays out.
        assert not s.ensure_cache_available(owner, 0)
        assert session.started.count("o") == 2  # the reclaim evicted its entry
        assert not s.ensure_cache_available(big, 0)
        assert not s.ensure_cache_available(second, 0)
        assert "s2" not in session.started
        session._results.completed.add("o")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(owner, 0)
        assert s.request_finished(owner) == (False, None)

        # big, then second, then third: the original order holds, and no
        # waiter starts its read ahead of its predecessor.
        assert not s.ensure_cache_available(big, 0)
        assert session.started[-1] == "h"
        assert not s.ensure_cache_available(second, 0)
        assert session.started[-1] == "s2"
        assert not s.ensure_cache_available(third, 0)
        assert session.started[-1] == "s3"
        session._results.completed.add("h")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(big, 0)
        assert s.request_finished(big) == (False, None)
        assert not s.ensure_cache_available(third, 0)
        assert not s.ensure_cache_available(second, 0)
        assert "s2" in session.started
        session._results.completed.add("s2")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(second, 0)
        assert s.request_finished(second) == (False, None)
        assert not s.ensure_cache_available(third, 0)
        assert "s3" in session.started
    finally:
        s.shutdown()


def test_preempted_owner_is_revocable_for_running_readmission(monkeypatch):
    # Preemption can leave an EC reservation in place. A RUNNING request
    # that needs the space must reclaim it whether the owner is WAITING or
    # PREEMPTED, and the preempted owner must be able to re-acquire after.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    hit = True
    running = _running_with_gpu_hit("r", 8, 4)
    s.bind_encoder_cache_query(
        lambda req, i: 4 if req is running and i == 1 and hit else None
    )
    owner = _Request([_feature("o", 6)], _params("o", 6), "owner")
    try:
        assert not s.ensure_cache_available(owner, 0)
        session._results.completed.add("o")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(owner, 0)
        owner.status = RequestStatus.PREEMPTED
        assert not s.ensure_cache_available(running, 0)
        session._results.completed.add("r")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)

        hit = False
        assert s.requires_encoder_cache_readmission(running, 1)
        assert not s.ensure_cache_available(running, 0)
        assert "gpu" in session.started
        assert owner not in s._admission_claims
        session._results.completed.add("gpu")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(running, 0)
        assert s.request_finished(running) == (False, None)

        # The preempted owner re-acquires and refetches its evicted entry.
        assert not s.ensure_cache_available(owner, 0)
        assert session.started.count("o") == 2
        session._results.completed.add("o")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(owner, 0)
        assert s.take_unavailable_requests() == set()
    finally:
        s.shutdown()


def test_runner_hit_eviction_readmits_without_holding_partial_capacity(monkeypatch):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    first = _Request(
        [_feature("a", 6), _feature("gpu", 6)],
        _params("a", 6) | _params("gpu", 6),
        "first",
    )
    first.status = RequestStatus.RUNNING
    second = _Request([_feature("b", 8)], _params("b", 8), "second")
    second.status = RequestStatus.RUNNING
    hit = True
    s.bind_encoder_cache_query(
        lambda req, i: 6 if req is first and i == 1 and hit else None
    )
    try:
        assert not s.ensure_cache_available(first, 0)
        assert not s.ensure_cache_available(second, 0)
        assert session.started == ["a", "b"]
        session._results.completed.update(("a", "b"))
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(first, 0)

        hit = False
        assert s.requires_encoder_cache_readmission(first, 1)
        assert not s.ensure_cache_available(first, 0)
        assert s.ensure_cache_available(second, 0)
        assert s._cache.get("a").evictable
        assert s.request_finished(second) == (False, None)

        assert not s.ensure_cache_available(first, 0)
        assert session.started == ["a", "b", "gpu"]
        session._results.completed.add("gpu")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(first, 0)
    finally:
        s.shutdown()


def test_request_larger_than_region_fails_without_claiming_capacity(monkeypatch):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    req = _Request(
        [_feature("a", 9), _feature("b", 9)],
        _params("a", 9) | _params("b", 9),
    )
    try:
        assert not s.ensure_cache_available(req, 0)
        assert s.take_unavailable_requests() == {req.request_id}
        assert session.started == []
        assert not s._cache.has_held_entries()
        assert not s._cache._reservations
    finally:
        s.shutdown()


def _pixels() -> MultiModalKwargsItem:
    return MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                torch.ones(1, 3), MultiModalSharedField(batch_size=1)
            )
        }
    )


def test_oversized_request_partially_falls_back_and_keeps_remote_only(monkeypatch):
    # A 16-block region, an 8-block remote-only item and a 17-block item with
    # local input: the oversized item falls back to local input while the
    # remote-only item is still fetched instead of failing the whole request.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    req = _Request(
        [_feature("ro", 8), _feature("local", 17, data=_pixels())],
        _params("ro", 8) | _params("local", 17),
    )
    try:
        assert not s.ensure_cache_available(req, 0)  # the remote-only read is pending
        assert session.started == ["ro"]
        assert req.ec_transfer_params is not None
        assert "local" not in req.ec_transfer_params  # fell back, not retried
        assert s.take_unavailable_requests() == set()
        assert s._cache.get("ro") is not None
        session._results.completed.add("ro")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(req, 0)
        assert s.request_finished(req) == (False, None)
        assert not s._cache._reservations
        assert not s._cache._reserved_missing_blocks
    finally:
        s.shutdown()


@pytest.mark.parametrize("local_position", ["first", "later", "consumed"])
def test_oversized_duplicate_fallback_uses_first_remaining_occurrence(
    monkeypatch, local_position
):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions[("h", 1)] = session
    first = _feature("repeated", 17)
    remote = _feature("remote", 8)
    later = _feature("repeated", 17)
    remote.mm_position = PlaceholderRange(offset=17, length=8)
    later.mm_position = PlaceholderRange(offset=25, length=17)
    source = later if local_position == "later" else first
    source.data = _pixels()
    req = _Request(
        [first, remote, later], _params("repeated", 17) | _params("remote", 8)
    )
    computed = 17 if local_position == "consumed" else 0
    try:
        assert not s.ensure_cache_available(req, computed)
        if local_position == "first":
            assert s.take_unavailable_requests() == set()
            assert req.ec_transfer_params == _params("remote", 8)
            assert session.started == ["remote"]
            session._results.completed.add("remote")
            s.build_connector_meta(scheduler_output=None)
            assert s.ensure_cache_available(req, computed)
        else:
            assert s.take_unavailable_requests() == {req.request_id}
            assert req.ec_transfer_params == (
                _params("repeated", 17) | _params("remote", 8)
            )
            assert session.started == []
    finally:
        s.shutdown()


@pytest.mark.parametrize(
    "next_step", ["processed", "rewound", "rewound-compatible", "late-failure"]
)
def test_capacity_fallback_preserves_read_source_for_later_occurrences(
    monkeypatch, next_step
):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions[("h", 1)] = session
    prior = _feature("shared", 12)
    if next_step == "rewound":
        prior.data = MultiModalKwargsItem(
            {
                "image_grid_thw": MultiModalFieldElem(
                    torch.tensor([1, 2, 3]), MultiModalSharedField(batch_size=1)
                )
            }
        )
        prior.is_metadata_only = True
    local = _feature("shared", 12, data=_pixels())
    other = _feature("other", 8)
    later = _feature("shared", 12)
    local.mm_position = PlaceholderRange(offset=12, length=12)
    other.mm_position = PlaceholderRange(offset=24, length=8)
    later.mm_position = PlaceholderRange(offset=32, length=12)
    announcements = _params("shared", 12) | _params("other", 8)
    req = _Request([prior, local, other, later], announcements)
    try:
        s.on_new_request(req)
        assert not s.ensure_cache_available(req, 12)
        assert req.ec_transfer_params == announcements
        assert session.started == ["other"]

        session._results.completed.add("other")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(req, 12)
        assert session.started == ["other"]

        if next_step == "rewound":
            # The preceding occurrence has incompatible local metadata.
            assert not s.ensure_cache_available(req, 0)
            assert s.take_unavailable_requests() == {req.request_id}
            assert session.started == ["other"]
        elif next_step == "rewound-compatible":
            assert s.ensure_cache_available(req, 0)
            assert s.take_unavailable_requests() == set()
            assert session.started == ["other"]
        else:
            # The local occurrence and the other input are consumed, so there
            # is now capacity for a READ of the later metadata-only occurrence.
            assert not s.ensure_cache_available(req, 32)
            assert session.started == ["other", "shared"]
            if next_step == "late-failure":
                session._results.tombstoned.add("shared")
            else:
                session._results.completed.add("shared")
            s.build_connector_meta(scheduler_output=None)
            assert s.ensure_cache_available(req, 32)
            assert s.take_unavailable_requests() == set()
            assert req.ec_transfer_params is not None
            assert ("shared" in req.ec_transfer_params) == (next_step == "processed")
    finally:
        s.shutdown()


@pytest.mark.parametrize("case", ["inline", "shm", "fits", "row-mismatch", "metadata"])
@pytest.mark.parametrize("source_first", [True, False])
def test_repeat_reuses_compatible_encoder_input(monkeypatch, case, source_first):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions[("h", 1)] = session
    blocks = 12 if case == "fits" else 17
    source = _pixels()
    if case == "shm":
        source = MultiModalKwargsItem(
            {"address": MultiModalFieldElem(123, MultiModalSharedField(batch_size=1))}
        )
    donor = _feature("shared", blocks, data=source)
    target = _feature("shared", blocks - (case == "row-mismatch"))
    target.is_metadata_only = True
    if case == "metadata":
        target.data = MultiModalKwargsItem(
            {
                "image_grid_thw": MultiModalFieldElem(
                    torch.tensor([1, 2, 3]), MultiModalSharedField(batch_size=1)
                )
            }
        )
    features = [donor, target] if source_first else [target, donor]
    features[1].mm_position = PlaceholderRange(
        offset=blocks + 8, length=features[1].mm_position.length
    )
    req = _Request(features, _params("shared", blocks))
    try:
        s.on_new_request(req)
        duplicate = req.mm_features[int(source_first)]
        assert duplicate.mm_position == target.mm_position
        if case in ("inline", "fits"):
            assert duplicate.data is source
            assert not duplicate.is_metadata_only
            assert duplicate.encoder_input_is_fallback
            assert duplicate.skip_mm_cache
        elif case == "shm":
            assert duplicate.shm_encoder_input_source == int(not source_first)
            assert duplicate.data is None
            assert duplicate.encoder_input_is_fallback
            assert duplicate.skip_mm_cache
            assert s._metadata_resolver.has_encoder_input(duplicate)
        else:
            assert duplicate is target
        if case == "fits":
            assert not s.ensure_cache_available(req, 0)
            assert session.started == ["shared"]
            session._results.completed.add("shared")
            s.build_connector_meta(scheduler_output=None)
            assert s.ensure_cache_available(req, 0)
            assert req.ec_transfer_params == _params("shared", blocks)
    finally:
        s.shutdown()


@pytest.mark.parametrize("remote", ["unannounced", "oversized", "read-failed"])
@pytest.mark.parametrize("source_first", [True, False])
def test_repeat_reencodes_after_runner_eviction(monkeypatch, remote, source_first):
    session = _FakeSession()
    blocks = 8 if remote == "read-failed" else 17
    scheduler = _create_ec_scheduler(
        monkeypatch, session, max_num_batched_tokens=blocks, max_num_seqs=1
    )
    scheduler.vllm_config.model_config.multimodal_config = MultiModalConfig(
        allow_missing_mm_embeddings=True
    )
    connector = scheduler.get_ec_connector()
    assert connector is not None
    manager = EncoderCacheManager(cache_size=blocks)
    scheduler.encoder_cache_manager = manager
    scheduler.max_num_encoder_input_tokens = blocks
    connector.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    (req,) = create_requests(
        num_requests=1,
        num_tokens=2 * blocks + 8,
        mm_hashes_list=[["shared", "other", "shared"]],
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=blocks),
                PlaceholderRange(offset=blocks, length=8),
                PlaceholderRange(offset=blocks + 8, length=blocks),
            ]
        ],
    )
    source_id = 0 if source_first else 2
    for input_id, feature in enumerate(req.mm_features):
        if input_id == source_id:
            feature.data = _pixels()
        else:
            feature.data = None
            feature.is_metadata_only = True
    req.ec_transfer_params = _params("other", 8)
    if remote != "unannounced":
        req.ec_transfer_params.update(_params("shared", blocks))
    try:
        scheduler.add_request(req)
        assert not scheduler.schedule().num_scheduled_tokens
        reads = ["shared", "other"] if remote == "read-failed" else ["other"]
        assert session.started == reads
        if remote == "read-failed":
            session._results.tombstoned.add("shared")
        session._results.completed.add("other")

        first = scheduler.schedule()
        assert first.scheduled_encoder_inputs == {req.request_id: [0]}
        assert scheduler.schedule().num_scheduled_tokens == {req.request_id: 8}
        assert manager.get_cached_num_encoder_embeds(req, 2) is None

        later = scheduler.schedule()
        assert later.num_scheduled_tokens == {req.request_id: blocks}
        assert later.scheduled_encoder_inputs == {req.request_id: [2]}
        assert (
            first.scheduled_new_reqs[0].mm_features[2].data is req.mm_features[0].data
        )
        assert session.started == reads
    finally:
        scheduler.shutdown()


def test_oversized_local_item_alone_falls_back_without_waiting(monkeypatch):
    # An item with local input that alone exceeds the region falls back
    # immediately; nothing is fetched and the request never waits.
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    req = _Request([_feature("big", 17, data=_pixels())], _params("big", 17))
    try:
        assert s.ensure_cache_available(req, 0)
        assert session.started == []
        assert req.ec_transfer_params == {}
        assert s.take_unavailable_requests() == set()
        assert not s._cache._reservations
    finally:
        s.shutdown()


@pytest.fixture(params=["ECCPUConnector", "ECTieringConnector"])
def local_encode_scheduler(request, monkeypatch, tmp_path):
    def create(*, enable_p2p=False):
        def setup_transport(scheduler, config):
            scheduler._transport = _FakeTransport()

        monkeypatch.setattr(
            sched_mod,
            "create_ec_shared_region",
            lambda config: ECSharedRegion(str(uuid.uuid4()), _N, _BS),
        )
        monkeypatch.setattr(ECCPUScheduler, "_setup_nixl", setup_transport)
        extra_config: dict[str, Any] = {
            "ec_enable_p2p": enable_p2p,
            "ec_cpu_bytes": _EC_CPU_BYTES,
        }
        if request.param == "ECTieringConnector":
            extra_config["secondary_tiers"] = [
                {
                    "type": "fs",
                    "root_dir": str(tmp_path),
                    # The CPU-capacity boundary cases miss on disk immediately.
                    "capacity_bytes": (_N - 1) * _BS,
                }
            ]
        config = ECTransferConfig(
            ec_connector=request.param,
            ec_role="ec_both",
            ec_connector_extra_config=extra_config,
        )
        config.mm_encoder_output_widths = {"image": _HID}
        scheduler = create_scheduler(
            use_ec_connector=config,
            skip_tokenizer_init=True,
            max_model_len=64,
            max_num_batched_tokens=48,
        )
        manager = EncoderCacheManager(cache_size=48)
        scheduler.encoder_cache_manager = manager
        scheduler.max_num_encoder_input_tokens = 48
        connector = scheduler.get_ec_connector()
        assert connector is not None
        connector.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
        return scheduler

    return create


@pytest.mark.parametrize("blocks", [_N, _N + 1])
def test_local_encode_skips_cpu_save_only_when_embedding_exceeds_region(
    local_encode_scheduler, blocks
):
    scheduler = local_encode_scheduler()
    (request,) = create_requests(
        num_requests=1,
        num_tokens=24,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=0, length=blocks)]],
    )
    request.mm_features[0].data = _pixels()
    try:
        scheduler.add_request(request)
        step = scheduler.schedule()
        assert step.scheduled_encoder_inputs == {request.request_id: [0]}
        metadata = step.ec_connector_metadata
        assert isinstance(metadata, ECCPUConnectorMetadata)
        if blocks == _N:
            assert len(metadata.saves["image"]) == _N
        else:
            assert metadata.saves == {}
    finally:
        scheduler.shutdown()


def test_repeated_remote_input_gets_local_backup(local_encode_scheduler):
    scheduler = local_encode_scheduler(enable_p2p=True)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=24,
        mm_hashes_list=[["image", "image"]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=8), PlaceholderRange(offset=8, length=8)]
        ],
    )
    donor, repeated = request.mm_features
    donor.data = _pixels()
    repeated.data = None
    repeated.is_metadata_only = True
    request.ec_transfer_params = _params("image", 8)
    try:
        scheduler.add_request(request)
        backup = request.mm_features[1]
        assert backup.data is donor.data
        assert backup.encoder_input_is_fallback
    finally:
        scheduler.shutdown()


# ── reset integration (#70949 x admission state) ────────────────────────────


def _reset_cache(num_blocks: int = 8, *, events: bool = False) -> EmbeddingCache:
    return EmbeddingCache(num_blocks, enable_events=events)


def _producer_sched(monkeypatch):
    def _region(cfg):
        return ECSharedRegion(
            engine_id="eng-" + str(uuid.uuid4()), num_blocks=_N, block_size_bytes=_BS
        )

    monkeypatch.setattr(sched_mod, "create_ec_shared_region", _region)
    return ECCPUScheduler(
        create_ec_vllm_config(ec_role="ec_producer", encoder_output_widths={})
    )


def test_pre_reset_claim_release_lets_reset_free_the_entry():
    # The scheduler releases every admission claim before staling the cache:
    # the release unpins the live ready entry onto the free list, and the
    # reset frees it from there. A stale entry carries no admission pin, so
    # no release path exists for one (see the post-reset reservation tests).
    cache = _reset_cache()
    assert cache.alloc("k", 4) is not None
    cache.mark_ready("k")
    assert cache.reserve({"k": 4})
    pinned = cache.get("k")
    assert pinned is not None and pinned._pin_count == 1
    cache.release_reservation("k")
    entry = cache.get("k")
    assert entry is not None and entry.ready  # back on the free list
    cache.reset()
    assert cache.get("k") is None
    assert len(cache._free_blocks) == 8
    assert cache._reserved_missing_blocks == 0
    assert not cache._reservations


def test_shared_hash_releases_its_single_admission_pin_before_reset():
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.mark_ready("k")
    assert cache.reserve({"k": 4})
    assert cache.reserve({"k": 4})
    cache.release_reservation("k")  # shared ref: the pin stays
    entry = cache.get("k")
    assert entry is not None and entry._pin_count == 1
    cache.release_reservation("k")  # last ref: unpin -> free list
    cache.reset()
    assert cache.get("k") is None
    assert len(cache._free_blocks) == 8
    assert cache._reserved_missing_blocks == 0


def test_reset_keeps_load_pinned_entry_until_the_load_releases():
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.mark_ready("k")
    assert cache.reserve({"k": 4})  # admission pin
    cache.pin("k")  # a load pin, as pin_if_ready takes
    cache.release_reservation("k")  # pre-reset: admission off, load holds
    entry = cache.get("k")
    assert entry is not None and entry._pin_count == 1
    cache.reset()
    staled = cache.get("k")
    assert staled is not None and staled._pin_count == 1 and staled.stale
    assert len(cache._free_blocks) == 4  # blocks not reused while held
    cache.unpin("k")
    assert cache.get("k") is None
    assert len(cache._free_blocks) == 8
    assert cache._reserved_missing_blocks == 0


def test_stale_read_completion_restores_charge_for_outstanding_reservations():
    # A post-reset reservation counts no missing blocks while the staled
    # entry is still held; the stale drop must restore the charge exactly
    # once so a fresh READ's alloc consumes it exactly once.
    cache = _reset_cache()
    cache.alloc("k", 4)  # in-flight READ
    cache.reset()  # the scheduler released every claim before this
    assert cache.reserve({"k": 4})  # post-reset requester: no charge
    assert cache._reserved_missing_blocks == 0
    cache.mark_ready("k")  # the in-flight READ lands: stale -> drop
    assert cache.get("k") is None
    assert cache._reserved_missing_blocks == 4
    assert cache.alloc("k", 4) is not None  # fresh READ consumes the charge
    assert cache._reserved_missing_blocks == 0
    cache.release_reservation("k")
    assert cache._reserved_missing_blocks == 0
    assert not cache._reservations


def test_stale_drop_then_release_returns_charge_without_going_negative():
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.reset()
    assert cache.reserve({"k": 4})  # post-reset reservation
    cache.mark_ready("k")
    assert cache._reserved_missing_blocks == 4
    cache.release_reservation("k")  # the requester gives up instead
    assert cache._reserved_missing_blocks == 0


def test_stale_removal_paths_agree_on_reservation_accounting():
    # mark_ready (stale completion), last unpin and discard must all restore
    # an outstanding charge exactly once, and never invent one for a
    # reservation that was already released.
    # Path A: stale READ/SAVE completion with a post-reset reservation.
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.reset()
    cache.reserve({"k": 4})
    cache.mark_ready("k")
    assert cache._reserved_missing_blocks == 4
    # Path B: last unpin of a stale entry with a post-reset reservation
    # outstanding. That reservation never acquired a pin, and the drop
    # restores its missing-block charge exactly once.
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.mark_ready("k")
    cache.pin("k")  # load pin
    cache.reset()
    cache.reserve({"k": 4})  # post-reset reservation: no pin, no charge
    cache.unpin("k")  # load release: 1 -> 0, stale -> drop, restore +4
    assert cache.get("k") is None
    assert cache._reserved_missing_blocks == 4
    cache.release_reservation("k")
    assert cache._reserved_missing_blocks == 0
    # Path C: discard of a staled in-flight fill with a post-reset
    # reservation (e.g. the READ failed after the reset).
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.reset()
    cache.reserve({"k": 4})
    cache.discard("k")
    assert cache._reserved_missing_blocks == 4
    cache.release_reservation("k")
    assert cache._reserved_missing_blocks == 0


def test_reset_suppresses_events_for_stale_settlements():
    cache = _reset_cache(events=True)
    cache.alloc("k", 4)
    cache.mark_ready("k")
    assert cache.take_events()  # the ECStored for the live entry drains
    cache.alloc("j", 2)
    cache.reset()  # stales the in-flight entry; queued events cleared
    cache.reserve({"j": 2})  # post-reset reservation
    cache.mark_ready("j")  # stale completion: no ECStored, charge restored
    assert cache.take_events() == []
    assert cache._reserved_missing_blocks == 2


def test_post_reset_reservation_cancel_keeps_the_foreign_load_pin():
    # A reservation acquired after the reset never pinned the stale entry;
    # cancelling it must not release the load's physical pin, or the entry
    # would be dropped and its blocks reused while the H2D copy is still
    # in flight.
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.mark_ready("k")
    cache.pin("k")  # H2D/load pin, as pin_if_ready takes
    cache.reset()
    assert cache.reserve({"k": 4})  # post-reset: no admission pin
    cache.release_reservation("k")  # cancel before the load settles
    entry = cache.get("k")
    assert entry is not None and entry._pin_count == 1  # load pin intact
    assert len(cache._free_blocks) == 4  # blocks still physically owned
    cache.unpin("k")  # the actual H2D completion
    assert cache.get("k") is None
    assert len(cache._free_blocks) == 8
    assert cache._reserved_missing_blocks == 0
    assert not cache._reservations


def test_post_reset_reservation_settlement_then_cancel_returns_charge():
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.mark_ready("k")
    cache.pin("k")  # load pin
    cache.reset()
    assert cache.reserve({"k": 4})  # post-reset, no charge yet
    cache.unpin("k")  # H2D settles: stale drop restores the charge
    assert cache.get("k") is None
    assert cache._reserved_missing_blocks == 4
    cache.release_reservation("k")  # cancel after settlement
    assert cache._reserved_missing_blocks == 0
    assert not cache._reservations


def test_multiple_post_reset_owners_share_a_stale_hash():
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.mark_ready("k")
    cache.pin("k")  # load pin
    cache.reset()
    assert cache.reserve({"k": 4})  # owner 1
    assert cache.reserve({"k": 4})  # owner 2, shared
    cache.release_reservation("k")  # owner 1 cancels: refs 2 -> 1
    cache.release_reservation("k")  # owner 2 cancels: last ref, stale entry
    entry = cache.get("k")
    assert entry is not None and entry._pin_count == 1  # load pin intact
    cache.unpin("k")  # H2D settles: no reservation outstanding, no charge
    assert cache.get("k") is None
    assert cache._reserved_missing_blocks == 0
    assert len(cache._free_blocks) == 8


def test_second_reset_with_outstanding_post_reset_reservation():
    cache = _reset_cache()
    cache.alloc("k", 4)
    cache.mark_ready("k")
    cache.pin("k")  # load pin
    cache.reset()
    assert cache.reserve({"k": 4})  # post-reset reservation
    cache.release_reservation("k")  # the scheduler releases it before...
    cache.reset()  # ...a second reset
    entry = cache.get("k")
    assert entry is not None and entry._pin_count == 1  # load pin intact
    cache.unpin("k")
    assert cache.get("k") is None
    assert cache._reserved_missing_blocks == 0
    assert not cache._reservations
    assert len(cache._free_blocks) == 8


def test_scheduler_reset_releases_claims_waiters_and_held_entries(
    monkeypatch,
):
    s = _consumer_sched(monkeypatch)
    session = _FakeSession()
    s._sessions["h", 1] = session
    owner = _Request([_feature("a", 12)], _params("a", 12), "owner")
    waiter = _Request([_feature("b", 12)], _params("b", 12), "waiter")
    late = _Request([_feature("c", 4)], _params("c", 4), "late")
    try:
        assert not s.ensure_cache_available(owner, 0)
        assert session.started == ["a"]
        # Admit the second read before the waiter queues: once a 12-block
        # waiter is the FIFO head, a fitting late request is correctly held
        # behind it (the documented FIFO trade-off).
        assert not s.ensure_cache_available(late, 0)
        assert session.started == ["a", "c"]
        assert not s.ensure_cache_available(waiter, 0)
        assert "b" not in session.started
        # Settle the owner's READ so it is ready and admission-pinned at
        # reset. Polling runs on the batch's first ensure, so re-evaluating
        # the (still-blocked) waiter is what drains the completion.
        session._results.completed.add("a")
        s.build_connector_meta(scheduler_output=None)
        assert not s.ensure_cache_available(waiter, 0)
        settled = s._cache.get("a")
        assert settled is not None and settled.ready

        s.reset()
        assert not s._admission_claims
        assert not s._capacity_waiters
        assert not s._cache._reservations
        assert s._cache._reserved_missing_blocks == 0
        # The ready entry was released and freed; the in-flight one keeps its
        # physical blocks until its transfer settles, then drops.
        assert s._cache.get("a") is None
        held = s._cache.get("c")
        assert held is not None and held.stale
        session._results.completed.add("c")
        s.build_connector_meta(scheduler_output=None)
        # Cancellation of an already-released owner is idempotent.
        assert s.request_finished(owner) == (False, None)
        # One ensure drains the settlement (stale entry dropped, blocks
        # freed) and re-admits the cleared waiter on the freed capacity:
        # the fresh READ is in flight, so this call still defers.
        assert not s.ensure_cache_available(waiter, 0)
        assert s._cache.get("c") is None
        assert "b" in session.started
        session._results.completed.add("b")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(waiter, 0)
        assert s._cache._reserved_missing_blocks == 0
    finally:
        s.shutdown()


def test_producer_announces_no_metadata_for_stale_entries(monkeypatch):
    s = _producer_sched(monkeypatch)
    s._nixl_enabled = True
    try:
        request = _Request([_feature("k", 4)], _params("k", 4), "r")
        s._cache.alloc("k", 4)  # a save still in flight
        s.reset()
        _, items = s.request_finished(request)
        # No descriptor is published for the stale entry, so the media is
        # never rewritten into a reference no consumer can fetch.
        assert items["k"]["metadata"] == {}
    finally:
        s.shutdown()


def test_aborted_reader_tombstone_not_charged_to_next_request(monkeypatch):
    """A terminal NACK after the last reader aborts must not fail a new request."""
    s = _consumer_sched(monkeypatch)
    bad_session = _FakeSession()
    good_session = _FakeSession()
    s._sessions[("bad", 1)] = bad_session
    s._sessions[("good", 2)] = good_session
    started: list[tuple[str, int]] = []

    def _fake_start(mm_hash, info, size, shape):
        entry = s._cache.alloc(mm_hash, size // _BS, shape)
        assert entry is not None
        addr = (info["peer_host"], int(info["peer_port"]))
        started.append(addr)
        s._sessions[addr].started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)

    bad_params = {
        "h1": {
            "peer_host": "bad",
            "peer_port": 1,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    good_params = {
        "h1": {
            "peer_host": "good",
            "peer_port": 2,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    req_a = _Request([_feature("h1")], params=bad_params, req_id="A")
    req_b = _Request([_feature("h1")], params=good_params, req_id="B")
    try:
        # Step 1: A starts reading from ('bad', 1), then A is aborted.
        assert s.ensure_cache_available(req_a, 0) is False
        assert started == [("bad", 1)]
        assert s.request_finished(req_a) == (False, None)

        # Terminal NACK arrives for the aborted read.
        bad_session._results.tombstoned.add("h1")
        s.build_connector_meta(scheduler_output=None)

        # Control: B announces ('good', 2) and must start its own read instead
        # of consuming A's aborted failure.
        assert s.ensure_cache_available(req_b, 0) is False
        assert s.take_unavailable_requests() == set()
        assert started == [("bad", 1), ("good", 2)]

        good_session._results.completed.add("h1")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(req_b, 0) is True
    finally:
        s.shutdown()


@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("outcome", ["completed", "tombstoned", "quarantined"])
def test_shared_read_failure_is_scoped_to_announced_peer(monkeypatch, abort, outcome):
    s = _consumer_sched(monkeypatch)
    first, second, third = _FakeSession(), _FakeSession(), _FakeSession()
    s._sessions.update({("h", 1): first, ("h", 2): second, ("other", 1): third})

    def reader(name, host="h", port=1):
        params = _params("h1", 1)
        params["h1"].update(peer_host=host, peer_port=port)
        return _Request([_feature("h1")], params, name)

    a, same = reader("A"), reader("same", port="1")
    b, c = reader("B", port=2), reader("C", host="other")
    try:
        for req in (a, same, b, c):
            assert not s.ensure_cache_available(req, 0)
        since = s._deferred_since["h1"].copy()
        if abort:
            s.request_finished(a)
        s.build_connector_meta(scheduler_output=None)
        getattr(first._results, outcome).add("h1")

        if outcome == "quarantined":
            entry = s._cache.get("h1")
            assert entry is not None
            # Admission during quarantine still fails even for a different peer.
            assert not s.ensure_cache_available(reader("early", port=2), 0)
            assert s.take_unavailable_requests() == {"early"}
            assert s._cache.get("h1") is entry and not entry.ready
            s.build_connector_meta(scheduler_output=None)
            first._results.settled.append(("h1", list(entry.block_ids)))

        success = outcome == "completed"
        for req in [same] if abort else [a, same]:
            assert s.ensure_cache_available(req, 0) is success
            assert s.take_unavailable_requests() == (
                set() if success else {req.request_id}
            )
        if not success:
            for req in (b, c):
                assert not s.ensure_cache_available(req, 0)
                assert not s.take_unavailable_requests()
                assert s._deferred_since["h1"][req.request_id] == since[req.request_id]
            s.build_connector_meta(scheduler_output=None)
            second._results.completed.add("h1")

        assert s.ensure_cache_available(b, 0)
        assert s.ensure_cache_available(c, 0)
        assert first.started == ["h1"]
        assert second.started == ([] if success else ["h1"])
        assert third.started == []
    finally:
        s.shutdown()


def test_shared_in_flight_tombstone_fails_only_surviving_readers(monkeypatch):
    """Aborted reader drops its ownership while surviving readers keep theirs."""
    s = _consumer_sched(monkeypatch)
    bad_session = _FakeSession()
    good_session = _FakeSession()
    s._sessions[("bad", 1)] = bad_session
    s._sessions[("good", 2)] = good_session
    started: list[tuple[str, int]] = []

    def _fake_start(mm_hash, info, size, shape):
        entry = s._cache.alloc(mm_hash, size // _BS, shape)
        assert entry is not None
        addr = (info["peer_host"], int(info["peer_port"]))
        started.append(addr)
        s._sessions[addr].started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)

    bad_params = {
        "h1": {
            "peer_host": "bad",
            "peer_port": 1,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    good_params = {
        "h1": {
            "peer_host": "good",
            "peer_port": 2,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    req_a = _Request([_feature("h1")], params=bad_params, req_id="A")
    req_b = _Request([_feature("h1")], params=bad_params, req_id="B")
    req_c = _Request([_feature("h1")], params=good_params, req_id="C")
    try:
        # Both A and B join the in-flight read; A aborts, B stays waiting.
        assert s.ensure_cache_available(req_a, 0) is False
        assert s.ensure_cache_available(req_b, 0) is False
        assert s.request_finished(req_a) == (False, None)

        bad_session._results.tombstoned.add("h1")
        s.build_connector_meta(scheduler_output=None)

        # B fails on its own failed read; C does not inherit B's tombstone.
        assert s.ensure_cache_available(req_b, 0) is False
        assert s.take_unavailable_requests() == {"B"}

        assert s.ensure_cache_available(req_c, 0) is False
        assert s.take_unavailable_requests() == set()
        assert started == [("bad", 1), ("good", 2)]
    finally:
        s.shutdown()


@pytest.mark.parametrize("complete_before_b", [False, True])
def test_later_read_before_reschedule_does_not_recover_tombstoned_reader(
    monkeypatch, complete_before_b: bool
):
    """Scheduling C before B (in-flight or completed) must not mask/recover B."""
    s = _consumer_sched(monkeypatch)
    bad_session = _FakeSession()
    good_session = _FakeSession()
    s._sessions[("bad", 1)] = bad_session
    s._sessions[("good", 2)] = good_session
    started: list[tuple[str, int]] = []

    def _fake_start(mm_hash, info, size, shape):
        entry = s._cache.alloc(mm_hash, size // _BS, shape)
        assert entry is not None
        addr = (info["peer_host"], int(info["peer_port"]))
        started.append(addr)
        s._sessions[addr].started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)

    bad_params = {
        "h1": {
            "peer_host": "bad",
            "peer_port": 1,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    good_params = {
        "h1": {
            "peer_host": "good",
            "peer_port": 2,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    req_b = _Request([_feature("h1")], params=bad_params, req_id="B")
    req_c = _Request([_feature("h1")], params=good_params, req_id="C")
    try:
        # B starts a read that gets tombstoned.
        assert s.ensure_cache_available(req_b, 0) is False
        bad_session._results.tombstoned.add("h1")
        s.build_connector_meta(scheduler_output=None)

        # C schedules before B is rescheduled and starts a fresh read on ('good', 2).
        assert s.ensure_cache_available(req_c, 0) is False
        assert started == [("bad", 1), ("good", 2)]

        if complete_before_b:
            good_session._results.completed.add("h1")
            s.build_connector_meta(scheduler_output=None)

        # Whether C's read is still in-flight or already completed, B must fail
        # its own tombstoned read rather than depending on scheduling order.
        assert s.ensure_cache_available(req_b, 0) is False
        assert s.take_unavailable_requests() == {"B"}

        if not complete_before_b:
            good_session._results.completed.add("h1")
            s.build_connector_meta(scheduler_output=None)

        assert s.ensure_cache_available(req_c, 0) is True
        assert s.take_unavailable_requests() == set()
    finally:
        s.shutdown()


def test_abandoned_in_flight_read_failure_lets_new_reader_retry_own_producer(
    monkeypatch,
):
    """B arriving after A aborts but before A's NACK must try B's producer."""
    s = _consumer_sched(monkeypatch)
    bad_session = _FakeSession()
    good_session = _FakeSession()
    s._sessions[("bad", 1)] = bad_session
    s._sessions[("good", 2)] = good_session
    started: list[tuple[str, int]] = []

    def _fake_start(mm_hash, info, size, shape):
        entry = s._cache.alloc(mm_hash, size // _BS, shape)
        assert entry is not None
        addr = (info["peer_host"], int(info["peer_port"]))
        started.append(addr)
        s._sessions[addr].started.append(mm_hash)
        return True

    monkeypatch.setattr(s, "_start_xfer", _fake_start)

    bad_params = {
        "h1": {
            "peer_host": "bad",
            "peer_port": 1,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    good_params = {
        "h1": {
            "peer_host": "good",
            "peer_port": 2,
            "size_bytes": _HID * _ES,
            "shape": [1, _HID],
        }
    }
    req_a = _Request([_feature("h1")], params=bad_params, req_id="A")
    req_b = _Request([_feature("h1")], params=good_params, req_id="B")
    try:
        # A starts reading from ('bad', 1), then A aborts while transfer is in-flight.
        assert s.ensure_cache_available(req_a, 0) is False
        assert started == [("bad", 1)]
        assert s.request_finished(req_a) == (False, None)

        # B arrives before A's terminal NACK is processed; it waits on the
        # abandoned transfer without claiming ownership of it.
        assert s.ensure_cache_available(req_b, 0) is False
        assert s.take_unavailable_requests() == set()

        # Abandoned transfer fails; B does not inherit A's failure and instead
        # starts a read from its own announced ('good', 2) producer.
        bad_session._results.tombstoned.add("h1")
        s.build_connector_meta(scheduler_output=None)

        assert s.ensure_cache_available(req_b, 0) is False
        assert s.take_unavailable_requests() == set()
        assert started == [("bad", 1), ("good", 2)]

        good_session._results.completed.add("h1")
        s.build_connector_meta(scheduler_output=None)
        assert s.ensure_cache_available(req_b, 0) is True
    finally:
        s.shutdown()

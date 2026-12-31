# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mock-based unit tests for ObjectStoreSecondaryTierManager.

These tests replace the NIXL backend with an in-memory mock so they run
without storage credentials or a live object store. They verify the manager's
state machine: job submission, transfer completion polling, and lookup.
"""

import ctypes
import itertools
import mmap
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.conftest import (
    TEST_HASH_ALGO,
    make_offloading_config,
    positions_for,
)
from tests.v1.kv_offload.tiering.conftest import (
    make_gqa_offloading_spec,
    run_eviction_and_cross_tp_restart_promotion,
)
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingKVEventsConfig,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    JobKind,
    TieringOffloadingManager,
    TieringTransferJob,
)
from vllm.v1.kv_offload.tiering.obj.config import (
    AzureBlobStoreConfig,
    InfiniaStoreConfig,
    ObjStoreConfig,
)
from vllm.v1.kv_offload.tiering.obj.manager import (
    _CUOBJ_MAX_MEMORY_REG_SIZE_BYTES,
    ObjectStoreSecondaryTierManager,
    _build_primary_dram_descriptors,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

# ---------------------------------------------------------------------------
# Shared stubs
# ---------------------------------------------------------------------------


def _parent_ctx(view, lock=None):
    return ParentContext(lock or threading.Lock(), view)


def _make_offloading_config(
    enable_kv_cache_events: bool,
    *,
    tp_size: int = 1,
    rank: int = 0,
    world_size: int | None = None,
    replicated_layout: bool = False,
    is_parallelism_agnostic: bool = False,
    blocks_per_chunk: int = 1,
) -> OffloadingConfig:
    if world_size is None:
        world_size = tp_size
    return OffloadingConfig(
        groups=(),
        worker_kv_bytes_per_block=0,
        enable_kv_cache_events=enable_kv_cache_events,
        extra_config={},
        engine_id="test-engine",
        model=OffloadingModelConfig(name="test/model", dtype="float16"),
        cache=OffloadingCacheConfig(
            tokens_per_hash=16,
            blocks_per_chunk=blocks_per_chunk,
            hash_algo=TEST_HASH_ALGO,
        ),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=world_size,
            local_world_size=world_size,
            tp_size=tp_size,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=is_parallelism_agnostic,
        ),
        replicated_layout=replicated_layout,
        kv_cache_layout="LBNHC",
    )


_OFFLOADING_SPEC = SimpleNamespace(
    config=_make_offloading_config(enable_kv_cache_events=False),
    async_init=False,
    blocks_per_chunk=1,
)

_STORE_CONFIG = {
    "bucket": "mock-bucket",
    "endpoint_override": "mock:9000",
    "access_key": "mock-access",
    "secret_key": "mock-secret",
}
_AZURE_STORE_CONFIG = {
    "container_name": "kv-cache",
    "account_url": "https://example.blob.core.windows.net",
}

_INFINIA_STORE_CONFIG = {
    "cluster": "mock-cluster",
    "tenant": "mock-tenant",
    "subtenant": "mock-subtenant",
    "dataset": "mock-dataset",
}

_BLOCK_ELEMENTS = 256
_DTYPE = torch.float32
_RUN_PREFIX = f"test/{uuid.uuid4().hex[:8]}"
_CTX = ReqContext(req_id="test-req")


def key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(8, "big"), 0)


def make_job(
    job_id: int,
    keys: list[OffloadKey],
    chunk_ids: list[int] | None = None,
    req_context: ReqContext = _CTX,
    positions: dict[OffloadKey, int] | None = None,
) -> TransferJob:
    if chunk_ids is None:
        chunk_ids = list(range(len(keys)))
    return TieringTransferJob(
        job_id=job_id,
        keys=keys,
        chunk_ids=np.array(chunk_ids, dtype=np.int32),
        kind=JobKind.STORE,
        req_context=req_context,
        positions=positions,
    )


# ---------------------------------------------------------------------------
# Mock NIXL agent
# ---------------------------------------------------------------------------


class MockNixlAgent:
    """In-memory NIXL agent. Tracks stored object keys and simulates async
    transfers: transfer() returns PROC, check_xfer_state() returns DONE and
    commits the write to the in-memory key set.

    The four methods overridden by tests (register_memory, make_prepped_xfer,
    check_xfer_state, query_memory) are stored as Callable instance attributes
    so mypy allows reassignment in tests.
    """

    # Callable attributes — tests may reassign these on instances.
    register_memory: Callable
    make_prepped_xfer: Callable
    check_xfer_state: Callable
    query_memory: Callable

    def __init__(
        self,
        agent_name,
        config,
        *,
        shared_objects: dict[str, bytes] | None = None,
    ):
        self._capture_telemetry = config.capture_telemetry
        self.backends: dict[str, dict[str, str]] = {}
        self._shared_objects = shared_objects
        self._stored_obj_keys: set[str] = set()
        # handle_id -> (op, dram_blocks, local_indices, [obj_keys])
        self._pending: dict[
            int, tuple[str, list[tuple[int, int, int]], list[int], list[str]]
        ] = {}
        self._handle_counter = 0
        self.created_backends: list[tuple[str, dict[str, str]]] = []
        # Bind default implementations as instance attributes.
        self.register_memory = self._register_memory
        self.make_prepped_xfer = self._make_prepped_xfer
        self.check_xfer_state = self._check_xfer_state
        self.query_memory = self._query_memory

    def create_backend(self, backend_type, params):
        self.created_backends.append((backend_type, params))
        self.backends[backend_type] = params

    def _register_memory(self, descs, mem_type=None, backends=None):
        # Capture obj_keys from OBJ 4-tuples: (addr, len, dev_id, obj_key)
        trimmed = (
            SimpleNamespace(_obj_keys=[d[3] for d in descs])
            if mem_type == "OBJ"
            else SimpleNamespace()
        )
        return SimpleNamespace(trim=lambda: trimmed)

    def deregister_memory(self, desc):
        pass

    def prep_xfer_dlist(self, agent_name, descs, mem_type=None, backends=None):
        if mem_type == "DRAM":
            return SimpleNamespace(_dram_blocks=list(descs))
        return SimpleNamespace(_obj_keys=list(descs._obj_keys))

    def _make_prepped_xfer(
        self,
        op,
        local_handle,
        local_indices,
        remote_handle,
        remote_indices,
        notif_msg=b"",
        backends=None,
        skip_desc_merge=False,
    ):
        handle = SimpleNamespace(_id=self._handle_counter, op=op)
        local_idxs = [int(i) for i in local_indices]
        remote_idxs = [int(i) for i in remote_indices]
        assert len(local_idxs) == len(remote_idxs)
        obj_keys = [remote_handle._obj_keys[i] for i in remote_idxs]
        dram_blocks = local_handle._dram_blocks
        self._pending[self._handle_counter] = (op, dram_blocks, local_idxs, obj_keys)
        self._handle_counter += 1
        return handle

    def transfer(self, handle):
        return "PROC"

    def _check_xfer_state(self, handle):
        entry = self._pending.pop(handle._id, None)
        if entry:
            op, dram_blocks, local_indices, obj_keys = entry
            if op == "WRITE":
                if self._shared_objects is not None:
                    for block_idx, obj_key in zip(local_indices, obj_keys):
                        addr, length, _ = dram_blocks[block_idx]
                        self._shared_objects[obj_key] = ctypes.string_at(addr, length)
                else:
                    self._stored_obj_keys.update(obj_keys)
            elif op == "READ" and self._shared_objects is not None:
                for block_idx, obj_key in zip(local_indices, obj_keys):
                    payload = self._shared_objects.get(obj_key)
                    if payload is None:
                        return "ERR"
                    addr, length, _ = dram_blocks[block_idx]
                    assert len(payload) == length
                    ctypes.memmove(addr, payload, length)
        return "DONE"

    def release_xfer_handle(self, handle):
        pass

    def release_dlist_handle(self, handle):
        pass

    def get_xfer_telemetry(self, handle):
        if not self._capture_telemetry:
            raise RuntimeError("Telemetry capture is disabled")
        return SimpleNamespace(xferDuration=1000)

    def _query_memory(self, queries, backend, mem_type):
        assert backend in self.backends
        assert mem_type == "OBJ"
        store = (
            self._shared_objects
            if self._shared_objects is not None
            else self._stored_obj_keys
        )
        return [object() if q[3] in store else None for q in queries]


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def _make_events_spec(enable_kv_cache_events: bool) -> SimpleNamespace:
    """Offloading spec stub with an explicit global KV events flag."""
    return SimpleNamespace(
        config=_make_offloading_config(enable_kv_cache_events),
        async_init=False,
        blocks_per_chunk=1,
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=enable_kv_cache_events,
            self_describing_kv_events=False,
        ),
    )


def _make_tier(
    num_blocks: int = 4,
    offloading_spec: SimpleNamespace | TieringOffloadingSpec = _OFFLOADING_SPEC,
    primary_kv_view: memoryview | None = None,
    store_config: dict | None = None,
    lock=None,
    client: str = "nixl-obj",
    shared_objects: dict[str, bytes] | None = None,
    **tier_kwargs,
) -> tuple[ObjectStoreSecondaryTierManager, MockNixlAgent]:
    """Create a tier backed by a fresh MockNixlAgent."""
    if primary_kv_view is None:
        tensor = torch.zeros((num_blocks, _BLOCK_ELEMENTS), dtype=_DTYPE)
        primary_kv_view = memoryview(tensor.numpy())
    if store_config is None:
        store_config = _STORE_CONFIG

    agent: MockNixlAgent

    def create_agent(name, cfg):
        nonlocal agent
        agent = MockNixlAgent(name, cfg, shared_objects=shared_objects)
        return agent

    with (
        patch(
            "vllm.v1.kv_offload.tiering.obj.manager.nixl_agent_config",
            side_effect=lambda backends, capture_telemetry=False: SimpleNamespace(
                capture_telemetry=capture_telemetry
            ),
        ),
        patch("vllm.v1.kv_offload.tiering.obj.manager.nixl_agent", create_agent),
    ):
        tier = ObjectStoreSecondaryTierManager(
            offloading_spec=offloading_spec,
            parent_ctx=_parent_ctx(primary_kv_view, lock),
            tier_type="obj",
            store_config=store_config,
            client=client,
            prefix=_RUN_PREFIX,
            **tier_kwargs,
        )
    return tier, agent


_CLIENT_STORE_CONFIGS = {
    "nixl-obj": _STORE_CONFIG,
    "nixl-azure-blob": _AZURE_STORE_CONFIG,
    "nixl-infinia": _INFINIA_STORE_CONFIG,
}


@pytest.fixture(params=sorted(_CLIENT_STORE_CONFIGS))
def make_tier(request):
    client = request.param
    store_config = _CLIENT_STORE_CONFIGS[client]
    tiers = []

    def create_tier(**kwargs):
        tier, agent = _make_tier(
            **{**kwargs, "client": client, "store_config": store_config}
        )
        tiers.append(tier)
        return tier, agent

    yield create_tier
    for tier in reversed(tiers):
        tier.shutdown()


def drain(
    tier: ObjectStoreSecondaryTierManager, max_rounds: int = 20
) -> list[JobResult]:
    """Poll get_finished_jobs() until all in-flight jobs resolve."""
    results: list[JobResult] = []
    for _ in range(max_rounds):
        results.extend(tier.get_finished_jobs())
        if not tier._transfers:
            break
    return results


def lookup_and_wait(
    tier: ObjectStoreSecondaryTierManager,
    keys: list[OffloadKey],
    ctx: ReqContext = _CTX,
    timeout: float = 1.0,
) -> list[LookupResult]:
    """Perform a full async lookup cycle and return resolved results."""
    tier.lookup(keys, ctx)
    tier.on_schedule_end(
        ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not tier._lookup_manager._pending_results.empty():
            break
        time.sleep(0.01)
    return list(tier.lookup(keys, ctx))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("locality", ["local", ""])
def test_invalid_locality_raises_at_construction(locality, make_tier):
    with pytest.raises(ValueError, match="Locality"):
        make_tier(locality=locality)


@pytest.mark.parametrize("async_init", [False, True])
def test_failed_descriptor_setup_releases_primary_registration(monkeypatch, async_init):
    from vllm.v1.kv_offload.tiering.obj import manager as obj_module

    agent = MagicMock()
    registrations = set()

    def register(*args, **kwargs):
        handle = object()
        registrations.add(handle)
        return handle

    agent.query_memory.return_value = [None]
    agent.register_memory.side_effect = register
    agent.deregister_memory.side_effect = registrations.remove
    agent.prep_xfer_dlist.side_effect = RuntimeError("descriptor setup failed")
    monkeypatch.setattr(obj_module, "nixl_agent", lambda *args: agent)
    monkeypatch.setattr(obj_module, "nixl_agent_config", lambda **kwargs: None)
    spec = TieringOffloadingSpec(make_offloading_config())
    spec.async_init = async_init
    with (
        nullcontext()
        if async_init
        else pytest.raises(RuntimeError, match="descriptor setup failed")
    ):
        tier = ObjectStoreSecondaryTierManager(
            offloading_spec=spec,
            parent_ctx=_parent_ctx(memoryview(np.zeros((2, 1024), dtype=np.uint8))),
            tier_type="obj",
            store_config=_STORE_CONFIG,
        )
        if async_init:
            assert not tier.is_ready()
            tier.start_background_init()
            tier.shutdown()
            assert not tier.is_ready()
    assert agent.register_memory.call_count == 1
    assert not registrations


@pytest.mark.parametrize("access_mode", ["both", "ro", ""])
def test_invalid_access_mode_raises_at_construction(access_mode):
    with pytest.raises(ValueError, match="Invalid access_mode"):
        _make_tier(access_mode=access_mode)


@pytest.mark.parametrize(
    "access_mode, can_read, can_write",
    [
        (None, True, True),
        ("readwrite", True, True),
        ("read", True, False),
        ("write", False, True),
    ],
)
def test_access_mode_sets_can_read_and_can_write(access_mode, can_read, can_write):
    kwargs = {} if access_mode is None else {"access_mode": access_mode}
    tier, _ = _make_tier(**kwargs)
    assert tier.access_mode.can_read is can_read
    assert tier.access_mode.can_write is can_write


class TestMockObjTierBasic:
    @pytest.fixture(autouse=True)
    def setup_tier(self, make_tier):
        self.tier, self.agent = make_tier(num_blocks=4)

    def test_lookup_empty_tier(self):
        assert lookup_and_wait(self.tier, [key(1)]) == [LookupResult.MISS]

    def test_store_and_lookup(self):
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        results = drain(self.tier)
        assert len(results) == 1
        assert results[0].success
        assert lookup_and_wait(self.tier, [key(1)]) == [LookupResult.HIT]

    def test_store_marks_a_cached_miss_present(self):
        block_key = key(1)
        assert lookup_and_wait(self.tier, [block_key]) == [LookupResult.MISS]

        self.tier.submit_store(make_job(1, [block_key], [0]))
        results = drain(self.tier)
        assert len(results) == 1
        assert results[0].success
        assert lookup_and_wait(self.tier, [block_key]) == [LookupResult.HIT]

    def test_failed_store_does_not_mark_cached_miss_present(self):
        block_key = key(1)
        assert lookup_and_wait(self.tier, [block_key]) == [LookupResult.MISS]

        self.agent.check_xfer_state = lambda h: "ERR"
        self.tier.submit_store(make_job(1, [block_key], [0]))
        results = drain(self.tier)

        assert len(results) == 1
        assert not results[0].success
        assert lookup_and_wait(self.tier, [block_key]) == [LookupResult.MISS]

    def test_lookup_unrelated_key_returns_false(self):
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        drain(self.tier)
        assert lookup_and_wait(self.tier, [key(999)]) == [LookupResult.MISS]

    def test_empty_promotion_completes_without_registering_memory(self):
        """NIXL register_memory can raise index errors on empty key set."""
        job = TieringTransferJob(
            job_id=1,
            keys=[],
            req_context=_CTX,
            kind=JobKind.PROMOTION,
            alloc_fn=lambda keys, _positions, ctx: ([], np.empty(0, dtype=np.int32)),
        )
        register_memory = MagicMock(wraps=self.agent.register_memory)
        self.agent.register_memory = register_memory

        self.tier.submit_load(job)

        assert job.is_materialized()
        register_memory.assert_not_called()
        assert list(self.tier.get_finished_jobs()) == [
            JobResult(job_id=1, success=True)
        ]

    def test_store_then_load_roundtrip(self):
        """Completed stores and loads report transfer timing without an env override."""
        self.tier.submit_store(make_job(1, [key(1), key(2)], [0, 1]))
        results = drain(self.tier)
        assert results == [JobResult(job_id=1, success=True, transfer_time=0.001)]

        self.tier.submit_load(make_job(2, [key(1), key(2)], [0, 1]))
        results = drain(self.tier)
        assert results == [JobResult(job_id=2, success=True, transfer_time=0.001)]
        assert not self.tier._transfers
        assert list(self.tier.get_finished_jobs()) == []

    def test_multiple_jobs_tracked_independently(self):
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        self.tier.submit_store(make_job(2, [key(2)], [1]))
        results = drain(self.tier)
        assert len(results) == 2
        assert all(r.success for r in results)

    def test_failed_transfer_reported(self):
        self.agent.check_xfer_state = lambda h: "ERR"
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        results = drain(self.tier)
        assert len(results) == 1
        assert not results[0].success

    def test_failed_load_marks_verdict_negative(self):
        """Regression for the failed-load livelock on the obj tier: a
        cached HIT must not survive a failed load of the same key. On the
        failed promotion the tier marks the verdict False from
        get_finished_jobs() (drained here) on the scheduler thread; otherwise
        the scheduler would re-issue the same doomed promotion every step for
        the life of the request. The mark is served from cache with no
        re-probe, so even though the mock object is still 'present' the SAME
        request now resolves to MISS."""
        ctx = ReqContext(req_id="obj-livelock")
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        assert all(r.success for r in drain(self.tier))
        # Cache a positive verdict: the object is present, so lookup is a HIT.
        assert lookup_and_wait(self.tier, [key(1)], ctx=ctx) == [LookupResult.HIT]

        # The promotion the HIT triggered fails.
        self.agent.check_xfer_state = lambda h: "ERR"
        self.tier.submit_load(make_job(2, [key(1)], [0]))
        results = drain(self.tier)
        assert len(results) == 1 and not results[0].success

        # After the failed promotion the SAME request's lookup must resolve to
        # MISS (verdict marked False) instead of serving the stale HIT — even
        # though the object itself is still present in the mock store.
        assert lookup_and_wait(self.tier, [key(1)], ctx=ctx) == [LookupResult.MISS]

    def test_pending_transfer_not_returned_until_done(self):
        # First poll returns PROC; second poll returns DONE.
        call_count = [0]
        original = self.agent.check_xfer_state

        def delayed(h):
            call_count[0] += 1
            return "PROC" if call_count[0] == 1 else original(h)

        self.agent.check_xfer_state = delayed

        self.tier.submit_store(make_job(1, [key(1)], [0]))
        assert list(self.tier.get_finished_jobs()) == []
        results = list(self.tier.get_finished_jobs())
        assert len(results) == 1
        assert results[0].success

    def test_drain_jobs_polls_until_transfers_complete(self):
        """drain_jobs must keep polling check_xfer_state until every
        in-flight transfer finishes. A buggy implementation that only
        polled once would return with _transfers still populated.
        """
        call_count = [0]
        original = self.agent.check_xfer_state

        def delayed(h):
            call_count[0] += 1
            # Stay in PROC for the first 2 polls, then DONE.
            return "PROC" if call_count[0] < 3 else original(h)

        self.agent.check_xfer_state = delayed

        self.tier.submit_store(make_job(1, [key(1)], [0]))
        assert self.tier._transfers  # in flight

        self.tier.drain_jobs()

        assert not self.tier._transfers  # fully drained
        assert call_count[0] >= 3  # polled past the initial PROC responses
        # Result is buffered for the next get_finished_jobs() call.
        results = list(self.tier.get_finished_jobs())
        assert len(results) == 1
        assert results[0].success

    def test_drain_jobs_keeps_waiting_after_the_slow_drain_warning(
        self, monkeypatch, caplog_vllm
    ):
        # Every clock reading is 10 s after the previous one.
        clock = itertools.count(step=10)
        monkeypatch.setattr(
            "vllm.v1.kv_offload.tiering.obj.manager.time",
            SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None),
        )
        finish = self.agent.check_xfer_state
        states = iter(["PROC"] * 5)
        self.agent.check_xfer_state = lambda h: next(states, None) or finish(h)
        self.tier.submit_store(make_job(1, [key(1)], [0]))

        self.tier.drain_jobs()

        assert "still draining" in caplog_vllm.text
        assert not self.tier._transfers


class TestMockObjTierMultiBlock:
    def test_store_multiple_blocks(self, make_tier):
        tier, _ = make_tier(num_blocks=8)
        keys = [key(i) for i in range(8)]
        tier.submit_store(make_job(1, keys, list(range(8))))
        results = drain(tier)
        assert len(results) == 1
        assert results[0].success
        assert lookup_and_wait(tier, keys) == [LookupResult.HIT] * 8

    def test_partial_block_lookup(self, make_tier):
        tier, _ = make_tier(num_blocks=4)
        tier.submit_store(make_job(1, [key(0), key(1)], [0, 1]))
        drain(tier)
        assert lookup_and_wait(tier, [key(0), key(1), key(2)]) == [
            LookupResult.HIT,
            LookupResult.HIT,
            LookupResult.MISS,
        ]


class TestMockObjTierFailures:
    def test_lookup_exception_returns_false(self, make_tier):
        tier, agent = make_tier(num_blocks=4)
        agent.query_memory = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("backend error")
        )
        assert lookup_and_wait(tier, [key(1)]) == [LookupResult.MISS]

    @pytest.mark.parametrize("submit_method", ["submit_store", "submit_load"])
    @pytest.mark.parametrize("raises", [False, True], ids=["sentinel", "exception"])
    @pytest.mark.parametrize(
        ("failed_step", "sentinel", "acquired"),
        [
            ("register_memory", None, 0),
            ("prep_xfer_dlist", None, 1),
            ("make_prepped_xfer", None, 2),
            ("transfer", "ERR", 3),
        ],
    )
    def test_submission_failure_releases_acquired_handles(
        self, make_tier, submit_method, raises, failed_step, sentinel, acquired
    ):
        tier, agent = make_tier()
        files_desc, obj_handle, xfer_handle = MagicMock(), object(), object()
        setup = {
            "register_memory": MagicMock(return_value=files_desc),
            "prep_xfer_dlist": MagicMock(return_value=obj_handle),
            "make_prepped_xfer": MagicMock(return_value=xfer_handle),
            "transfer": MagicMock(return_value="PROC"),
        }
        if raises:
            setup[failed_step].side_effect = RuntimeError("submission failed")
        else:
            setup[failed_step].return_value = sentinel

        cleanup = MagicMock()
        if failed_step == "transfer" and raises:
            cleanup.release_xfer_handle.side_effect = RuntimeError("release failed")
            cleanup.release_dlist_handle.side_effect = RuntimeError("release failed")
            cleanup.deregister_memory.side_effect = RuntimeError("deregister failed")
        with patch.multiple(
            agent,
            **setup,
            release_xfer_handle=cleanup.release_xfer_handle,
            release_dlist_handle=cleanup.release_dlist_handle,
            deregister_memory=cleanup.deregister_memory,
        ):
            getattr(tier, submit_method)(make_job(1, [key(1)], [0]))
            assert tier._transfers == {}
            assert list(tier.get_finished_jobs()) == [
                JobResult(job_id=1, success=False)
            ]
            assert tier._store_jobs == {}
            assert tier._load_job_keys == {}
            assert list(tier.get_finished_jobs()) == []

        expected_cleanup = [
            call.deregister_memory(files_desc),
            call.release_dlist_handle(obj_handle),
            call.release_xfer_handle(xfer_handle),
        ]
        assert cleanup.mock_calls == expected_cleanup[:acquired][::-1]

    def test_failure_and_success_both_returned_by_get_finished(self, make_tier):
        # One job fails at submission, another succeeds in flight.
        tier, agent = make_tier(num_blocks=4)
        original_register = agent.register_memory
        call_count = [0]

        def register_once_fail(*a, **k):
            call_count[0] += 1
            return None if call_count[0] == 1 else original_register(*a, **k)

        agent.register_memory = register_once_fail

        tier.submit_store(make_job(1, [key(1)], [0]))  # fails immediately
        tier.submit_store(make_job(2, [key(2)], [1]))  # succeeds
        results = drain(tier)
        assert len(results) == 2
        by_id = {r.job_id: r for r in results}
        assert not by_id[1].success
        assert by_id[2].success

    def test_release_xfer_failure_retries_without_losing_result(
        self, monkeypatch, make_tier
    ):
        tier, agent = make_tier(num_blocks=4)
        agent.check_xfer_state = MagicMock(side_effect=RuntimeError("poll failed"))
        release_xfer = MagicMock(
            side_effect=[RuntimeError("transfer is still active"), None]
        )
        monkeypatch.setattr(agent, "release_xfer_handle", release_xfer)

        tier.submit_store(make_job(1, [key(1)], [0]))

        # The transfer handle could not be released safely, so the job must
        # remain tracked and must not be finalized yet.
        assert list(tier.get_finished_jobs()) == []
        assert 1 in tier._transfers

        # Cleanup is retried without polling again or changing the failure
        # verdict. The completion is then returned exactly once.
        results = list(tier.get_finished_jobs())
        assert len(results) == 1
        assert results[0].job_id == 1
        assert not results[0].success
        assert agent.check_xfer_state.call_count == 2
        assert release_xfer.call_count == 2
        assert not tier._transfers
        assert list(tier.get_finished_jobs()) == []

    @pytest.mark.parametrize(
        "cleanup_method", ["release_dlist_handle", "deregister_memory"]
    )
    def test_post_transfer_cleanup_failure_does_not_lose_result(
        self, monkeypatch, cleanup_method, make_tier
    ):
        tier, agent = make_tier(num_blocks=4)
        monkeypatch.setattr(
            agent,
            cleanup_method,
            MagicMock(side_effect=RuntimeError("cleanup failed")),
        )

        tier.submit_store(make_job(1, [key(1)], [0]))
        results = list(tier.get_finished_jobs())

        assert len(results) == 1
        assert results[0].job_id == 1
        assert results[0].success
        assert not tier._transfers
        assert list(tier.get_finished_jobs()) == []

    def test_telemetry_failure_does_not_lose_successful_transfer(self, monkeypatch):
        """Telemetry is optional, so a raise must not fail a completed store."""
        tier, agent = _make_tier(num_blocks=4)
        monkeypatch.setattr(
            agent,
            "get_xfer_telemetry",
            MagicMock(side_effect=RuntimeError("nixlNoTelemetryError")),
        )

        tier.submit_store(make_job(1, [key(1)], [0]))
        results = list(tier.get_finished_jobs())

        assert len(results) == 1
        assert results[0].job_id == 1
        assert results[0].success
        # Only the timing is lost.
        assert results[0].transfer_time is None
        assert not tier._transfers
        assert list(tier.get_finished_jobs()) == []

    @pytest.fixture
    def tiering_manager(self, make_tier):
        num_blocks = 4
        manager_lock = threading.Lock()
        tensor = torch.zeros((num_blocks, _BLOCK_ELEMENTS), dtype=_DTYPE)
        primary_kv_view = memoryview(tensor.numpy())
        mmap_region = MagicMock()
        mmap_region.create_kv_memoryview.return_value = primary_kv_view
        primary_tier = CPUPrimaryTierOffloadingManager(
            num_chunks=num_blocks, mmap_region=mmap_region
        )
        obj_tier, agent = make_tier(
            num_blocks=num_blocks, primary_kv_view=primary_kv_view, lock=manager_lock
        )
        manager = TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=primary_tier,
            secondary_tiers=[obj_tier],
        )
        return manager, obj_tier, agent

    def test_submission_exception_releases_primary_pin(self, tiering_manager):
        manager, obj_tier, agent = tiering_manager
        keys = [key(1)]
        schedule_context = ScheduleEndContext(
            new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
        )
        manager.on_new_request(_CTX)
        assert manager.prepare_store(keys, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        manager.on_schedule_end(schedule_context)

        with patch.object(
            agent, "transfer", side_effect=RuntimeError("transfer failed")
        ):
            manager.complete_store(keys, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)

        block = manager.primary_tier._policy.get(keys[0])
        assert block is not None
        assert block.ref_cnt == 1
        assert len(manager._transfer_jobs) == 1

        manager.on_schedule_end(schedule_context)

        assert block.ref_cnt == 0
        assert manager._transfer_jobs == {}
        assert obj_tier._transfers == {}
        assert obj_tier._store_jobs == {}
        assert not manager.has_pending_work()

    def test_xfer_cleanup_retry_finalizes_parent_job_and_primary_pin(
        self, monkeypatch, tiering_manager
    ):
        manager, obj_tier, agent = tiering_manager
        primary_tier = manager.primary_tier
        keys = [key(1)]
        primary_result = primary_tier.prepare_store(
            keys, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert primary_result is not None
        primary_tier.complete_store(
            keys, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        job = manager._claim(keys, {}, _CTX, 0, kind=JobKind.STORE).job
        assert job is not None
        obj_tier.submit_store(job)

        block = primary_tier._policy.get(keys[0])
        assert block is not None
        assert block.ref_cnt == 1
        assert len(manager._transfer_jobs) == 1

        agent.check_xfer_state = MagicMock(side_effect=RuntimeError("poll failed"))
        release_xfer = MagicMock(
            side_effect=[RuntimeError("transfer is still active"), None]
        )
        monkeypatch.setattr(agent, "release_xfer_handle", release_xfer)
        schedule_context = ScheduleEndContext(
            new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
        )

        manager.on_schedule_end(schedule_context)

        assert len(manager._transfer_jobs) == 1
        assert block.ref_cnt == 1
        assert len(obj_tier._transfers) == 1
        assert manager.has_pending_work()

        manager.on_schedule_end(schedule_context)

        assert manager._transfer_jobs == {}
        assert block.ref_cnt == 0
        assert obj_tier._transfers == {}
        assert not manager.has_pending_work()
        assert agent.check_xfer_state.call_count == 2
        assert release_xfer.call_count == 2

    def test_shutdown_keeps_primary_memory_until_transfers_finish(
        self, monkeypatch, tiering_manager
    ):
        manager, obj_tier, agent = tiering_manager
        monkeypatch.setattr(
            "vllm.v1.kv_offload.tiering.obj.manager._SHUTDOWN_DRAIN_TIMEOUT_S", 0.0
        )
        finish = agent.check_xfer_state
        agent.check_xfer_state = lambda h: "PROC"
        release_xfer = MagicMock()
        monkeypatch.setattr(agent, "release_xfer_handle", release_xfer)
        obj_tier.submit_store(make_job(1, [key(1)], [0]))

        manager.shutdown()
        release_xfer.assert_not_called()
        assert obj_tier._primary_reg is not None
        assert manager.primary_tier.get_kv_memoryview().nbytes > 0

        agent.check_xfer_state = finish
        manager.shutdown()
        release_xfer.assert_called_once()
        with pytest.raises(ValueError, match="released"):
            _ = manager.primary_tier.get_kv_memoryview().nbytes


class TestMockObjTierStorePacing:
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )

    @pytest.fixture
    def spec(self):
        config = make_offloading_config(
            spec_name="TieringOffloadingSpec",
            worker_kv_bytes_per_block=mmap.PAGESIZE,
            cpu_bytes_to_use=96 * mmap.PAGESIZE,
        )
        return TieringOffloadingSpec(replace(config, enable_kv_cache_events=True))

    @pytest.fixture
    def make_paced_tier(self, make_tier, spec):
        return partial(make_tier, offloading_spec=spec, store_pacing=True)

    @staticmethod
    def promotion(
        job_id: int, source: OffloadKey, chunk_ids: np.ndarray
    ) -> TransferJob:
        return TieringTransferJob(
            job_id=job_id,
            req_context=_CTX,
            keys=[source],
            kind=JobKind.PROMOTION,
            alloc_fn=lambda keys, positions, ctx: (list(keys), chunk_ids),
        )

    def seed_object(self, tier, ctx) -> OffloadKey:
        """Make one key a cached hit on the secondary alone."""
        seed = key(100)
        assert tier.lookup([seed], ctx) == [LookupResult.RETRY]
        tier.on_schedule_end(self.step)
        tier.submit_store(make_job(-1, [seed], req_context=ctx))
        tier.on_schedule_end(self.step)
        [result] = tier.get_finished_jobs()
        assert result.success
        return seed

    @pytest.mark.parametrize("value", ["false", 1, None])
    def test_pacing_requires_a_boolean(self, spec, value):
        with pytest.raises(ValueError, match="store_pacing must be a boolean, got"):
            _make_tier(offloading_spec=spec, store_pacing=value)

    def test_pacing_excludes_inherited_backpressure(self):
        config = make_offloading_config(
            spec_name="TieringOffloadingSpec",
            extra_config={
                "backpressure": {"backpressure_cls": "EMABackpressureDetector"},
                "secondary_tiers": [
                    {"type": "obj", "store_config": _STORE_CONFIG, "store_pacing": True}
                ],
            },
        )
        spec = TieringOffloadingSpec(config)
        parent = _parent_ctx(memoryview(np.empty((1, 1024), dtype=np.uint8)))
        with pytest.raises(ValueError, match="store_pacing and backpressure"):
            SecondaryTierFactory.create_secondary_tier(
                spec.secondary_tier_configs[0], parent, spec
            )

    @pytest.mark.parametrize("read", ["load", "retry"])
    def test_small_store_yields_to_reads(self, make_paced_tier, read):
        tier, _ = make_paced_tier()
        seed = self.seed_object(tier, _CTX)
        if read == "load":
            tier.submit_load(self.promotion(1, seed, np.array([3], dtype=np.int32)))
        else:
            assert tier.lookup([seed, key(9)], _CTX) == [
                LookupResult.HIT,
                LookupResult.RETRY,
            ]
        tier.submit_store(make_job(2, [key(0)]))
        tier.on_schedule_end(self.step)
        results = list(tier.get_finished_jobs())
        assert [r.job_id for r in results] == ([1] if read == "load" else [])

        tier.on_schedule_end(self.step)
        [result] = tier.get_finished_jobs()
        assert result.job_id == 2 and result.success

    @pytest.mark.parametrize("raised", [False, True])
    def test_failed_load_submission_does_not_delay_stores(
        self, make_paced_tier, raised
    ):
        tier, agent = make_paced_tier()
        if raised:
            load = self.promotion(1, key(9), np.array([1], dtype=np.int64))
            with pytest.raises(AssertionError):
                tier.submit_load(load)
        else:
            with patch.object(agent, "make_prepped_xfer", return_value=None):
                tier.submit_load(
                    self.promotion(1, key(9), np.array([0], dtype=np.int32))
                )
        tier.submit_store(make_job(2, [key(0)]))
        tier.on_schedule_end(self.step)
        expected = [(2, True)] if raised else [(1, False), (2, True)]
        assert [(r.job_id, r.success) for r in tier.get_finished_jobs()] == expected

    def test_catch_up_publishes_one_result_and_event(self, make_paced_tier):
        objects: dict[str, bytes] = {}
        tier, _ = make_paced_tier(
            num_blocks=96,
            shared_objects=objects,
            enable_kv_events=True,
        )
        keys = [key(i) for i in range(96)]
        positions = dict(zip(keys, positions_for(keys)))
        assert tier.lookup(keys, _CTX) == [LookupResult.RETRY] * len(keys)
        tier.submit_store(make_job(1, keys, positions=positions))
        tier.on_schedule_end(self.step)
        assert not list(tier.get_finished_jobs())
        assert len(objects) == 12 * 4
        assert not list(tier.take_events())

        tier.on_schedule_end(self.step)
        [result] = tier.get_finished_jobs()
        assert result.job_id == 1 and result.success
        assert result.transfer_time == pytest.approx(24 * 0.001)
        assert len(objects) == len(keys)
        assert tier.lookup(keys, _CTX) == [LookupResult.HIT] * len(keys)
        [event] = tier.take_events()
        assert event.keys == keys and event.positions == list(positions.values())
        assert not list(tier.get_finished_jobs())

    def test_slice_submission_failure_fails_store_once(self, make_paced_tier):
        tier, agent = make_paced_tier(num_blocks=12, enable_kv_events=True)
        tier.submit_store(make_job(1, [key(i) for i in range(12)]))
        with patch.object(agent, "make_prepped_xfer", return_value=None):
            tier.on_schedule_end(self.step)
        assert list(tier.get_finished_jobs()) == [JobResult(1, False)]
        tier.on_schedule_end(self.step)
        assert not list(tier.get_finished_jobs())
        assert not list(tier.take_events())

    def test_failed_second_slice_does_not_publish_partial_store(self, make_paced_tier):
        objects: dict[str, bytes] = {}
        tier, agent = make_paced_tier(
            num_blocks=8, shared_objects=objects, enable_kv_events=True
        )
        keys = [key(i) for i in range(8)]
        assert lookup_and_wait(tier, keys) == [LookupResult.MISS] * len(keys)
        tier.submit_store(make_job(1, keys))
        tier.on_schedule_end(self.step)

        poll = agent.check_xfer_state
        agent.check_xfer_state = lambda handle: "ERR" if objects else poll(handle)
        assert list(tier.get_finished_jobs()) == [JobResult(1, False)]
        assert len(objects) == 4
        assert not list(tier.get_finished_jobs())
        assert not list(tier.take_events())
        assert tier.lookup(keys, _CTX) == [LookupResult.MISS] * len(keys)

    @pytest.fixture
    def cascade(self, tmp_path, manager_lock, make_paced_tier, spec):
        region = SharedOffloadRegion(
            engine_id="paced-cascade",
            num_chunks=spec.num_chunks,
            rank=None,
            kv_bytes_per_chunk=spec.kv_bytes_per_chunk,
            cpu_page_size=spec.cpu_page_size_per_worker,
            mmap_path=str(tmp_path / "primary"),
            populate=False,
            private=True,
            unlink_owner=True,
        )
        primary = CPUPrimaryTierOffloadingManager(
            num_chunks=region.num_chunks, mmap_region=region
        )
        objects: dict[str, bytes] = {}
        try:
            tier, agent = make_paced_tier(
                primary_kv_view=primary.get_kv_memoryview(),
                lock=manager_lock,
                shared_objects=objects,
            )
            manager = TieringOffloadingManager(manager_lock, primary, [tier])
        except Exception:
            primary.shutdown()
            raise
        try:
            yield manager, tier, agent, objects
        finally:
            manager.shutdown()

    def test_shutdown_timeout_preserves_primary_until_retry(self, cascade):
        manager, tier, agent, objects = cascade
        view = manager.primary_tier.get_kv_memoryview()
        seed = self.seed_object(tier, _CTX)
        tier.submit_store(make_job(1, [key(i) for i in range(9)]))
        tier.submit_store(make_job(2, [key(9)], [9]))
        tier.on_schedule_end(self.step)
        tier.submit_load(self.promotion(3, seed, np.array([10], dtype=np.int32)))

        with (
            patch.object(agent, "check_xfer_state", return_value="PROC"),
            patch.object(agent, "deregister_memory") as deregister,
            patch("vllm.v1.kv_offload.tiering.obj.manager.time") as clock,
        ):
            clock.monotonic.side_effect = [0.0, 60.0]
            with pytest.raises(TimeoutError, match="3 object store transfers"):
                tier.shutdown()
            deregister.assert_not_called()
            assert view.nbytes > 0

        manager.shutdown()
        manager.shutdown()
        with pytest.raises(ValueError, match="released"):
            _ = view.nbytes
        assert len(objects) == 1 + 8
        assert sorted((r.job_id, r.success) for r in tier.get_finished_jobs()) == [
            (1, False),
            (2, False),
            (3, True),
        ]

    def test_reset_releases_partially_dispatched_cascade(self, cascade):
        manager, _, _, objects = cascade
        primary = manager.primary_tier
        keys = [key(i) for i in range(9)]
        positions = positions_for(keys)
        trigger = StoreTrigger.ON_COMPUTE
        with manager.lock:
            capacity = primary.get_num_available_chunks()
            manager.on_new_request(_CTX)
            assert manager.prepare_store(keys, positions, _CTX, trigger=trigger)
            manager.complete_store(keys, positions, _CTX, trigger=trigger)
            manager.on_schedule_end(self.step)
            assert primary.get_num_available_chunks() == capacity - len(keys)

            manager.reset_cache()
            assert len(objects) == 8
            assert not manager.has_pending_work()
            assert primary.get_num_available_chunks() == capacity
            manager.on_request_finished(_CTX)

    @pytest.mark.parametrize("read", ["load", "retry"])
    @pytest.mark.parametrize("size,steps", [(9, 7), (64, 2)])
    def test_cascade_holds_primary_pins_until_last_slice(
        self, cascade, read, size, steps
    ):
        manager, tier, agent, objects = cascade
        reader = ReqContext(req_id="reader")
        keys = [key(i) for i in range(size)]
        positions = positions_for(keys)
        trigger = StoreTrigger.ON_COMPUTE
        with manager.lock:
            manager.on_new_request(reader)
            manager.on_new_request(_CTX)
            seed = [self.seed_object(tier, reader)] if read == "load" else []
            if seed:
                assert manager.commit_hits(seed, [16], reader) is not None
                manager.on_schedule_end(self.step)

            poll = agent.check_xfer_state

            def hold_load(handle):
                return "PROC" if handle.op == "READ" else poll(handle)

            with patch.object(agent, "check_xfer_state", hold_load):
                out = manager.prepare_store(keys, positions, _CTX, trigger=trigger)
                assert out is not None and list(out.keys_to_store) == keys
                manager.complete_store(keys, positions, _CTX, trigger=trigger)
                for i in range(steps):
                    if seed:
                        assert manager.lookup(seed, reader) == [
                            LookupResult.HIT_PENDING
                        ]
                    else:
                        probe = [key(101 + i)]
                        assert manager.lookup(probe, reader) == [LookupResult.RETRY]
                    manager.on_schedule_end(self.step)
                    assert manager.primary_tier.is_evictable(keys[0]) is False
                manager.on_schedule_end(self.step)
                assert len(objects) == size + len(seed)
                assert all(manager.primary_tier.is_evictable(k) for k in keys)

            manager.on_schedule_end(self.step)
            manager.on_request_finished(reader)
            manager.on_request_finished(_CTX)
            assert not manager.has_pending_work()
            assert manager.primary_tier.get_num_available_chunks() == 96


class TestMockObjTierShutdown:
    def test_shutdown_waits_for_in_flight_transfers(self, make_tier):
        tier, agent = make_tier(num_blocks=4)
        finish = agent.check_xfer_state
        states = iter(["PROC", "PROC"])
        agent.check_xfer_state = lambda h: next(states, None) or finish(h)
        tier.submit_store(make_job(1, [key(1)], [0]))
        tier.shutdown()
        assert len(agent._stored_obj_keys) == 1
        assert len(tier._transfers) == 0
        assert tier._dram_prepped_handle is None
        assert tier._primary_reg is None

    def test_shutdown_idempotent(self, make_tier):
        tier, _ = make_tier(num_blocks=4)
        tier.shutdown()
        tier.shutdown()  # must not raise


class TestObjTierKVEvents:
    @pytest.fixture(autouse=True)
    def setup_tier(self, make_tier):
        self.tier, self.agent = make_tier(
            offloading_spec=_make_events_spec(enable_kv_cache_events=True),
            enable_kv_events=True,
            locality=Locality.REMOTE,
        )

    def test_successful_store_emits_stored_event(self):
        """A completed store transfer emits one stored event with the job's keys."""
        keys = [key(1), key(2)]
        ctx = ReqContext(req_id="obj-writer")
        positions = {keys[0]: 16, keys[1]: 32}
        self.tier.submit_store(make_job(1, keys, [0, 1], ctx, positions))
        assert all(r.success for r in drain(self.tier))

        events = list(self.tier.take_events())
        assert len(events) == 1
        assert events[0].keys == keys
        assert events[0].medium == Medium.STORAGE
        assert events[0].locality is Locality.REMOTE
        assert not events[0].removed
        assert events[0].req_id == "obj-writer"
        assert events[0].positions == [16, 32]
        # take_events drains the buffer.
        assert list(self.tier.take_events()) == []

        self.tier.submit_store(make_job(2, [key(3)], [2]))
        assert all(r.success for r in drain(self.tier))
        [unpositioned] = list(self.tier.take_events())
        assert unpositioned.req_id == _CTX.req_id
        assert unpositioned.positions == [None]

    @pytest.mark.parametrize("locality", [None, Locality.LOCAL])
    def test_store_event_uses_configured_locality(self, locality, make_tier):
        tier, _ = make_tier(
            offloading_spec=_make_events_spec(enable_kv_cache_events=True),
            enable_kv_events=True,
            locality=locality,
        )
        try:
            tier.submit_store(make_job(1, [key(1)], [0]))
            assert all(r.success for r in drain(tier))

            events = list(tier.take_events())
            assert len(events) == 1
            assert events[0].locality is locality
        finally:
            tier.shutdown()

    def test_mixed_job_results_emit_event_only_for_successful_job(self):
        """With a failed and a successful store job resolving in the same
        poll, exactly one event is emitted and its keys belong to the
        successful job."""
        original = self.agent.check_xfer_state
        self.agent.check_xfer_state = lambda h: "ERR" if h._id == 0 else original(h)
        self.tier.submit_store(make_job(1, [key(1)], [0]))  # handle 0: fails
        self.tier.submit_store(make_job(2, [key(2)], [1]))  # handle 1: succeeds
        results = drain(self.tier)
        by_id = {r.job_id: r for r in results}
        assert not by_id[1].success
        assert by_id[2].success

        events = list(self.tier.take_events())
        assert len(events) == 1
        assert events[0].keys == [key(2)]
        assert self.tier._store_jobs == {}

    def test_load_job_emits_no_event(self):
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        results = drain(self.tier)
        assert len(results) == 1
        assert results[0].success
        list(self.tier.take_events())

        self.tier.submit_load(make_job(2, [key(1)], [0]))
        results = drain(self.tier)
        assert len(results) == 1
        assert results[0].success
        assert list(self.tier.take_events()) == []

    def test_failed_transfer_emits_no_event(self):
        self.agent.check_xfer_state = lambda h: "ERR"
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        results = drain(self.tier)
        assert not results[0].success
        assert list(self.tier.take_events()) == []
        assert self.tier._store_jobs == {}

    def test_submission_failure_emits_no_event(self):
        self.agent.make_prepped_xfer = lambda *a, **k: None
        self.tier.submit_store(make_job(1, [key(1)], [0]))
        results = list(self.tier.get_finished_jobs())
        assert not results[0].success
        assert list(self.tier.take_events()) == []
        assert self.tier._store_jobs == {}

    def test_events_disabled_by_default(self, make_tier):
        tier, _ = make_tier()
        tier.submit_store(make_job(1, [key(1)], [0]))
        results = drain(tier)
        assert len(results) == 1
        assert results[0].success
        assert tier.events is None
        assert tier._store_jobs == {}
        assert list(tier.take_events()) == []


class TestObjStoreConfig:
    def test_explicit_credentials_included(self):
        cfg = ObjStoreConfig(
            bucket="b",
            endpoint_override="ep",
            access_key="ak",
            secret_key="sk",
        )
        params = cfg.to_nixl_params()
        assert params["access_key"] == "ak"
        assert params["secret_key"] == "sk"

    def test_credentials_omitted_when_empty(self):
        cfg = ObjStoreConfig(bucket="b", endpoint_override="ep")
        params = cfg.to_nixl_params()
        assert "access_key" not in params
        assert "secret_key" not in params
        assert "session_token" not in params
        assert "region" not in params
        assert params["bucket"] == "b"
        assert params["endpoint_override"] == "ep"

    def test_session_token_and_region_included(self):
        cfg = ObjStoreConfig(
            bucket="b",
            endpoint_override="ep",
            access_key="ak",
            secret_key="sk",
            session_token="tok",
            region="us-east-1",
        )
        params = cfg.to_nixl_params()
        assert params["session_token"] == "tok"
        assert params["region"] == "us-east-1"

    def test_ca_bundle_included_when_set(self):
        cfg = ObjStoreConfig(
            bucket="b",
            endpoint_override="ep",
            ca_bundle="/path/to/ca.pem",
        )
        params = cfg.to_nixl_params()
        assert params["ca_bundle"] == "/path/to/ca.pem"
        assert "access_key" not in params

    def test_accelerated_obj_params_via_backend_params(self):
        cfg = ObjStoreConfig(
            bucket="b",
            endpoint_override="ep",
            backend_params={
                "use_virtual_addressing": False,
                "req_checksum": "required",
                "resp_checksum": "supported",
                "accelerated": True,
                "type": "custom",
            },
        )
        params = cfg.to_nixl_params()
        assert params["use_virtual_addressing"] == "false"
        assert params["req_checksum"] == "required"
        assert params["resp_checksum"] == "supported"
        assert params["accelerated"] == "true"
        assert params["type"] == "custom"

    def test_backend_params_bool_strings_normalized(self):
        cfg = ObjStoreConfig(
            bucket="b",
            endpoint_override="ep",
            backend_params={"use_virtual_addressing": "False", "accelerated": "True"},
        )
        params = cfg.to_nixl_params()
        assert params["use_virtual_addressing"] == "false"
        assert params["accelerated"] == "true"

    def test_backend_params_pass_through(self):
        cfg = ObjStoreConfig(
            bucket="b",
            endpoint_override="ep",
            backend_params={
                "custom_string": "value",
                "custom_bool": True,
                "custom_int": 7,
            },
        )
        params = cfg.to_nixl_params()
        assert params["custom_string"] == "value"
        assert params["custom_bool"] == "true"
        assert params["custom_int"] == "7"

    def test_backend_params_cannot_override_reserved_keys(self):
        cfg = ObjStoreConfig(
            bucket="b",
            endpoint_override="ep",
            backend_params={"bucket": "other"},
        )
        with pytest.raises(ValueError, match="reserved object store parameters"):
            cfg.to_nixl_params()


class TestInfiniaStoreConfig:
    def test_required_identity_fields_included(self):
        cfg = InfiniaStoreConfig(
            cluster="c",
            tenant="t",
            subtenant="st",
            dataset="ds",
        )
        params = cfg.to_nixl_params()
        assert params == {
            "cluster": "c",
            "tenant": "t",
            "subtenant": "st",
            "dataset": "ds",
        }

    def test_tuning_params_via_backend_params(self):
        cfg = InfiniaStoreConfig(
            cluster="c",
            tenant="t",
            subtenant="st",
            dataset="ds",
            backend_params={
                "sthreads": "4",
                "num_buffers": "16",
                "num_ring_entries": "256",
                "coremasks": "0xff",
                "use_dmabuf": True,
                "max_retries": "3",
                "batch_size": "32",
            },
        )
        params = cfg.to_nixl_params()
        assert params["sthreads"] == "4"
        assert params["num_buffers"] == "16"
        assert params["num_ring_entries"] == "256"
        assert params["coremasks"] == "0xff"
        assert params["use_dmabuf"] == "true"
        assert params["max_retries"] == "3"
        assert params["batch_size"] == "32"

    def test_backend_params_pass_through(self):
        cfg = InfiniaStoreConfig(
            cluster="c",
            tenant="t",
            subtenant="st",
            dataset="ds",
            backend_params={"custom_string": "value", "custom_bool": True},
        )
        params = cfg.to_nixl_params()
        assert params["custom_string"] == "value"
        assert params["custom_bool"] == "true"

    def test_backend_params_cannot_override_reserved_keys(self):
        cfg = InfiniaStoreConfig(
            cluster="c",
            tenant="t",
            subtenant="st",
            dataset="ds",
            backend_params={"cluster": "other"},
        )
        with pytest.raises(ValueError, match="reserved object store parameters"):
            cfg.to_nixl_params()


def test_infinia_tier_store_and_lookup_roundtrip():
    """The infinia client exercises the same submit/lookup state machine
    as the default nixl-obj client, routed through the INFINIA NIXL backend."""
    tier, _ = _make_tier(client="nixl-infinia", store_config=_INFINIA_STORE_CONFIG)
    try:
        assert lookup_and_wait(tier, [key(1)]) == [LookupResult.MISS]
        tier.submit_store(make_job(1, [key(1)], [0]))
        results = drain(tier)
        assert len(results) == 1
        assert results[0].success
        assert lookup_and_wait(tier, [key(1)]) == [LookupResult.HIT]
    finally:
        tier.shutdown()


def test_obj_tier_passes_accelerated_params_to_nixl_backend():
    store_config = {
        **_STORE_CONFIG,
        "backend_params": {
            "accelerated": True,
            "type": "custom",
            "use_virtual_addressing": False,
            "custom_param": "custom-value",
        },
    }
    tier, agent = _make_tier(store_config=store_config, io_threads=3)

    assert agent.created_backends == [
        (
            "OBJ",
            {
                "bucket": "mock-bucket",
                "endpoint_override": "mock:9000",
                "scheme": "http",
                "access_key": "mock-access",
                "secret_key": "mock-secret",
                "custom_param": "custom-value",
                "use_virtual_addressing": "false",
                "accelerated": "true",
                "type": "custom",
                "num_threads": "3",
            },
        )
    ]
    tier.shutdown()


def test_primary_dram_registration_uses_single_range_below_cuobj_limit():
    stride = 1024
    base_addr = 0x100000
    num_blocks = _CUOBJ_MAX_MEMORY_REG_SIZE_BYTES // stride

    descriptors = _build_primary_dram_descriptors(base_addr, num_blocks, stride)

    assert descriptors == [
        (
            base_addr,
            num_blocks * stride,
            0,
            "",
        )
    ]


def test_primary_dram_registration_splits_ranges_above_cuobj_limit():
    stride = 1024
    base_addr = 0x100000
    blocks_per_registration = _CUOBJ_MAX_MEMORY_REG_SIZE_BYTES // stride
    num_blocks = blocks_per_registration + 7

    descriptors = _build_primary_dram_descriptors(base_addr, num_blocks, stride)

    assert descriptors == [
        (
            base_addr,
            blocks_per_registration * stride,
            0,
            "",
        ),
        (
            base_addr + blocks_per_registration * stride,
            7 * stride,
            0,
            "",
        ),
    ]


def test_primary_dram_registration_rejects_oversized_block():
    with pytest.raises(ValueError, match="block larger"):
        _build_primary_dram_descriptors(
            base_addr=0x100000,
            num_blocks=1,
            stride=_CUOBJ_MAX_MEMORY_REG_SIZE_BYTES + 1,
        )


@pytest.mark.parametrize(
    "store_config",
    [
        {
            "container_name": "kv-cache",
            "account_url": "https://example.blob.core.windows.net",
        },
        {
            "container_name": "kv-cache",
            "connection_string": "test-connection-string",
        },
        {
            "container_name": "kv-cache",
            "account_url": "https://example.blob.core.windows.net",
            "ca_bundle": "/path/to/ca.pem",
        },
    ],
)
def test_azure_config_preserves_provider_parameters_and_hides_credentials(store_config):
    config = AzureBlobStoreConfig(**store_config)
    assert config.to_nixl_params() == store_config
    assert "test-connection-string" not in repr(config)


@pytest.mark.parametrize(
    "store_config",
    [
        {"container_name": ""},
        {"container_name": "kv-cache"},
    ],
)
def test_azure_config_rejects_missing_storage_location(store_config):
    with pytest.raises(ValueError, match="Azure Blob store_config requires"):
        AzureBlobStoreConfig(**store_config)


@pytest.mark.parametrize("client", ["UNKNOWN", "OBJ", "AZURE_BLOB"])
def test_obj_tier_rejects_unknown_client(client):
    with pytest.raises(ValueError, match="Unsupported object store client"):
        _make_tier(client=client)


def test_obj_tier_defaults_to_obj_client():
    tier, agent = _make_tier()
    try:
        assert set(agent.backends) == {"OBJ"}
    finally:
        tier.shutdown()


# Explicit pairings keep the expected hint independent of the manager's client
# mapping and provide valid connection settings for each provider.
@pytest.mark.parametrize(
    ("client", "config_cls", "store_config"),
    [
        ("nixl-obj", ObjStoreConfig, _STORE_CONFIG),
        ("nixl-azure-blob", AzureBlobStoreConfig, _AZURE_STORE_CONFIG),
        ("nixl-infinia", InfiniaStoreConfig, _INFINIA_STORE_CONFIG),
    ],
)
def test_connectivity_probe_failure_reports_selected_config_hint(
    client, config_cls, store_config
):
    failure = RuntimeError("storage unavailable")
    with (
        patch.object(MockNixlAgent, "_query_memory", side_effect=failure),
        pytest.raises(RuntimeError) as exc_info,
    ):
        _make_tier(client=client, store_config=store_config)
    assert str(exc_info.value) == (
        "Object store tier connectivity probe failed — "
        f"{config_cls.connectivity_hint} Error: {failure}"
    )
    assert exc_info.value.__cause__ is failure


@pytest.mark.parametrize(
    ("client", "nixl_backend", "store_config", "expected_params"),
    [
        ("nixl-obj", "OBJ", _STORE_CONFIG, {**_STORE_CONFIG, "scheme": "http"}),
        ("nixl-azure-blob", "AZURE_BLOB", _AZURE_STORE_CONFIG, _AZURE_STORE_CONFIG),
        ("nixl-infinia", "INFINIA", _INFINIA_STORE_CONFIG, _INFINIA_STORE_CONFIG),
    ],
)
def test_obj_tier_creates_selected_backend(
    client, nixl_backend, store_config, expected_params
):
    tier, agent = _make_tier(client=client, store_config=store_config, io_threads=2)
    try:
        assert agent.backends == {nixl_backend: {**expected_params, "num_threads": "2"}}
    finally:
        tier.shutdown()


def test_obj_tier_replicated_layout_collapses_mapper_identity(make_tier):
    """TP=2 and TP=4 replicated configs share the obj FileMapper namespace."""
    tp2_spec = SimpleNamespace(
        config=_make_offloading_config(
            False, tp_size=2, world_size=2, rank=1, replicated_layout=True
        ),
        async_init=False,
        blocks_per_chunk=1,
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False,
            self_describing_kv_events=False,
        ),
    )
    tp4_spec = SimpleNamespace(
        config=_make_offloading_config(
            False, tp_size=4, world_size=4, rank=3, replicated_layout=True
        ),
        async_init=False,
        blocks_per_chunk=1,
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False,
            self_describing_kv_events=False,
        ),
    )
    tp2_tier, _ = make_tier(offloading_spec=tp2_spec)
    tp4_tier, _ = make_tier(offloading_spec=tp4_spec)
    try:
        assert tp2_tier._file_mapper.base_path == tp4_tier._file_mapper.base_path
        assert tp2_tier._file_mapper.rank == 0
        assert tp4_tier._file_mapper.rank == 0
        assert tp2_tier._file_mapper.get_run_config() == (
            tp4_tier._file_mapper.get_run_config()
        )
    finally:
        tp2_tier.shutdown()
        tp4_tier.shutdown()


def test_obj_tier_namespace_includes_blocks_per_chunk(make_tier):
    """Chunks of different sizes have different layouts, so they must not share
    object keys (the fs tier namespaces by chunk size the same way)."""
    tiers = []
    for blocks_per_chunk in (1, 4):
        spec = SimpleNamespace(
            config=_make_offloading_config(False, blocks_per_chunk=blocks_per_chunk),
            async_init=False,
            blocks_per_chunk=blocks_per_chunk,
        )
        tiers.append(make_tier(offloading_spec=spec)[0])
    try:
        assert tiers[0]._file_mapper.get_file_name(key(1)) != (
            tiers[1]._file_mapper.get_file_name(key(1))
        )
    finally:
        for tier in tiers:
            tier.shutdown()


def _gqa_obj_spec(
    tp_size: int,
    *,
    canonical: bool,
    layout: str = "LBNHC",
    total_kv_heads: int = 4,
) -> TieringOffloadingSpec:
    return make_gqa_offloading_spec(
        tp_size,
        canonical=canonical,
        layout=layout,
        total_kv_heads=total_kv_heads,
        block_size=16,
        head_size=64,
    )


@pytest.mark.parametrize("writer_tp,reader_tp", [(1, 2), (2, 1)])
def test_obj_tier_cross_tp_canonical_round_trip(make_tier, writer_tp, reader_tp):
    """Canonical head-sharded blocks written to an object store at one TP size
    are hit and restored byte-for-byte by a reader at another TP size."""
    writer_spec = _gqa_obj_spec(writer_tp, canonical=True)
    reader_spec = _gqa_obj_spec(reader_tp, canonical=True)
    chunk_bytes = writer_spec.kv_bytes_per_chunk
    assert reader_spec.kv_bytes_per_chunk == chunk_bytes

    shared_objects: dict[str, bytes] = {}
    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 251) + 1).to(torch.uint8)
    keys = [key(50), key(51)]

    writer_tensor = torch.zeros((4, chunk_bytes), dtype=torch.uint8)
    writer_tensor[:2] = expected
    writer, _ = make_tier(
        offloading_spec=writer_spec,
        primary_kv_view=memoryview(writer_tensor.numpy()),
        shared_objects=shared_objects,
    )
    writer.submit_store(make_job(1, keys, [0, 1]))
    results = drain(writer)
    assert len(results) == 1 and results[0].success
    for k, row in zip(keys, expected, strict=True):
        assert (
            shared_objects[writer._file_mapper.get_file_name(k)]
            == row.numpy().tobytes()
        )

    reader_tensor = torch.zeros((4, chunk_bytes), dtype=torch.uint8)
    reader, _ = make_tier(
        offloading_spec=reader_spec,
        primary_kv_view=memoryview(reader_tensor.numpy()),
        shared_objects=shared_objects,
    )
    assert [reader._file_mapper.get_file_name(k) for k in keys] == [
        writer._file_mapper.get_file_name(k) for k in keys
    ]
    assert lookup_and_wait(reader, keys) == [LookupResult.HIT] * 2
    reader.submit_load(make_job(2, keys, [3, 2]))
    results = drain(reader)
    assert len(results) == 1 and results[0].success
    assert torch.equal(reader_tensor[[3, 2]], expected)


def test_obj_tier_direct_head_sharded_misses_across_tp_sizes(make_tier):
    """Direct head-sharded object-store blocks hit at the same TP size and miss
    at another TP size, and never collide with canonical namespaces."""
    direct_tp1_spec = _gqa_obj_spec(1, canonical=False)
    direct_tp2_spec = _gqa_obj_spec(2, canonical=False)
    canon_tp1_spec = _gqa_obj_spec(1, canonical=True)
    chunk_bytes = direct_tp1_spec.kv_bytes_per_chunk
    assert direct_tp2_spec.kv_bytes_per_chunk == chunk_bytes

    shared_objects: dict[str, bytes] = {}
    keys = [key(60), key(61)]
    direct_payload = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    direct_payload = ((direct_payload % 233) + 7).to(torch.uint8)

    writer_tensor = torch.zeros((4, chunk_bytes), dtype=torch.uint8)
    writer_tensor[:2] = direct_payload
    direct_writer, _ = make_tier(
        offloading_spec=direct_tp1_spec,
        primary_kv_view=memoryview(writer_tensor.numpy()),
        shared_objects=shared_objects,
    )
    direct_writer.submit_store(make_job(1, keys, [0, 1]))
    results = drain(direct_writer)
    assert len(results) == 1 and results[0].success
    for k, row in zip(keys, direct_payload, strict=True):
        assert (
            shared_objects[direct_writer._file_mapper.get_file_name(k)]
            == row.numpy().tobytes()
        )

    # Control: fresh direct TP=1 reader hits and restores bytes.
    control_tensor = torch.zeros((4, chunk_bytes), dtype=torch.uint8)
    direct_control, _ = make_tier(
        offloading_spec=direct_tp1_spec,
        primary_kv_view=memoryview(control_tensor.numpy()),
        shared_objects=shared_objects,
    )
    assert lookup_and_wait(direct_control, keys) == [LookupResult.HIT] * 2
    direct_control.submit_load(make_job(2, keys, [2, 3]))
    results = drain(direct_control)
    assert len(results) == 1 and results[0].success
    assert torch.equal(control_tensor[[2, 3]], direct_payload)

    # Cross-TP direct reader and canonical reader both miss.
    direct_tp2, _ = make_tier(
        offloading_spec=direct_tp2_spec,
        primary_kv_view=memoryview(
            torch.zeros((4, chunk_bytes), dtype=torch.uint8).numpy()
        ),
        shared_objects=shared_objects,
    )
    canon_reader, _ = make_tier(
        offloading_spec=canon_tp1_spec,
        primary_kv_view=memoryview(
            torch.zeros((4, chunk_bytes), dtype=torch.uint8).numpy()
        ),
        shared_objects=shared_objects,
    )
    assert direct_tp2._file_mapper.base_path != direct_writer._file_mapper.base_path
    assert direct_tp2._file_mapper.get_run_config()["tp_size"] == 2
    assert lookup_and_wait(direct_tp2, keys) == [LookupResult.MISS] * 2
    assert canon_reader._file_mapper.base_path != direct_writer._file_mapper.base_path
    assert lookup_and_wait(canon_reader, keys) == [LookupResult.MISS] * 2


def test_obj_tier_canonical_isolates_incompatible_kv_layouts(make_tier):
    """Canonical object-store blocks hit across TP for the same layout family
    and miss when the KV cache layout family differs (NHD vs HND)."""
    canon_tp1_nhd = _gqa_obj_spec(1, canonical=True, layout="LBNHC")
    canon_tp2_nhd = _gqa_obj_spec(2, canonical=True, layout="LBNHC")
    canon_tp2_hnd = _gqa_obj_spec(2, canonical=True, layout="LBHNC")
    chunk_bytes = canon_tp1_nhd.kv_bytes_per_chunk

    shared_objects: dict[str, bytes] = {}
    keys = [key(62), key(63)]
    canon_payload = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    canon_payload = ((canon_payload % 239) + 11).to(torch.uint8)

    canon_writer_tensor = torch.zeros((4, chunk_bytes), dtype=torch.uint8)
    canon_writer_tensor[:2] = canon_payload
    canon_writer, _ = make_tier(
        offloading_spec=canon_tp1_nhd,
        primary_kv_view=memoryview(canon_writer_tensor.numpy()),
        shared_objects=shared_objects,
    )
    canon_writer.submit_store(make_job(1, keys, [0, 1]))
    results = drain(canon_writer)
    assert len(results) == 1 and results[0].success
    for k, row in zip(keys, canon_payload, strict=True):
        assert (
            shared_objects[canon_writer._file_mapper.get_file_name(k)]
            == row.numpy().tobytes()
        )

    canon_nhd_tensor = torch.zeros((4, chunk_bytes), dtype=torch.uint8)
    canon_nhd_reader, _ = make_tier(
        offloading_spec=canon_tp2_nhd,
        primary_kv_view=memoryview(canon_nhd_tensor.numpy()),
        shared_objects=shared_objects,
    )
    canon_hnd_reader, _ = make_tier(
        offloading_spec=canon_tp2_hnd,
        primary_kv_view=memoryview(
            torch.zeros((4, chunk_bytes), dtype=torch.uint8).numpy()
        ),
        shared_objects=shared_objects,
    )
    assert lookup_and_wait(canon_nhd_reader, keys) == [LookupResult.HIT] * 2
    canon_nhd_reader.submit_load(make_job(2, keys, [1, 0]))
    results = drain(canon_nhd_reader)
    assert len(results) == 1 and results[0].success
    assert torch.equal(canon_nhd_tensor[[1, 0]], canon_payload)

    assert (
        canon_hnd_reader._file_mapper.base_path
        != canon_nhd_reader._file_mapper.base_path
    )
    assert (
        canon_hnd_reader._file_mapper.fields["canonical_format"]
        != canon_nhd_reader._file_mapper.fields["canonical_format"]
    )
    assert lookup_and_wait(canon_hnd_reader, keys) == [LookupResult.MISS] * 2


def test_obj_tier_eviction_and_cross_tp_restart_promotion(
    manager_lock, cross_tp_restart
):
    """Canonical blocks cascaded to object storage survive CPU eviction and a
    restart at another TP size, promoting exact bytes back into primary CPU."""
    writer, reader, target_keys = cross_tp_restart
    chunk_bytes = writer.kv_bytes_per_chunk
    shared_objects: dict[str, bytes] = {}
    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 229) + 9).to(torch.uint8)

    tiers: list[ObjectStoreSecondaryTierManager] = []

    def make_obj_tier(spec, view, lock):
        tier, _ = _make_tier(
            offloading_spec=spec,
            primary_kv_view=view,
            lock=lock,
            shared_objects=shared_objects,
        )
        tiers.append(tier)
        return tier

    run_eviction_and_cross_tp_restart_promotion(
        make_tier_fn=make_obj_tier,
        alloc_tensor_fn=lambda n, size: torch.zeros((n, size), dtype=torch.uint8),
        writer_spec=writer,
        reader_spec=reader,
        manager_lock=manager_lock,
        target_keys=target_keys,
        evict_keys=[key(72), key(73)],
        expected=expected,
    )
    assert tiers[0]._file_mapper.base_path == tiers[1]._file_mapper.base_path
    for k, row in zip(target_keys, expected, strict=True):
        assert (
            shared_objects[tiers[0]._file_mapper.get_file_name(k)]
            == row.numpy().tobytes()
        )


def test_obj_tier_cross_dcp_restart_promotion_and_chunk_isolation(
    make_tier, manager_lock
):
    """Canonical object-store blocks written at TP=4, DCP=2 (block_size=8)
    promote cleanly after restart at TP=2, DCP=1 (block_size=16), while a
    DCP=1 engine with block_size=8, blocks_per_chunk=2 misses."""
    dcp2_spec = make_gqa_offloading_spec(
        4, dcp_size=2, canonical=True, total_kv_heads=2, block_size=8, head_size=64
    )
    dcp1_spec = make_gqa_offloading_spec(
        2, dcp_size=1, canonical=True, total_kv_heads=2, block_size=16, head_size=64
    )
    chunk2_spec = make_gqa_offloading_spec(
        2,
        dcp_size=1,
        blocks_per_chunk=2,
        canonical=True,
        total_kv_heads=2,
        block_size=8,
        head_size=64,
    )
    chunk_bytes = dcp2_spec.kv_bytes_per_chunk
    assert chunk2_spec.kv_bytes_per_chunk == chunk_bytes
    shared_objects: dict[str, bytes] = {}
    expected = torch.arange(2 * chunk_bytes, dtype=torch.int64).reshape(2, -1)
    expected = ((expected % 227) + 13).to(torch.uint8)
    target_keys = [key(80), key(81)]
    tiers: list[ObjectStoreSecondaryTierManager] = []

    def make_obj_tier(spec, view, lock):
        tier, _ = _make_tier(
            offloading_spec=spec,
            primary_kv_view=view,
            lock=lock,
            shared_objects=shared_objects,
        )
        tiers.append(tier)
        return tier

    run_eviction_and_cross_tp_restart_promotion(
        make_tier_fn=make_obj_tier,
        alloc_tensor_fn=lambda n, size: torch.zeros((n, size), dtype=torch.uint8),
        writer_spec=dcp2_spec,
        reader_spec=dcp1_spec,
        manager_lock=manager_lock,
        target_keys=target_keys,
        evict_keys=[key(82), key(83)],
        expected=expected,
    )
    assert tiers[0]._file_mapper.base_path == tiers[1]._file_mapper.base_path
    for k, row in zip(target_keys, expected, strict=True):
        assert (
            shared_objects[tiers[0]._file_mapper.get_file_name(k)]
            == row.numpy().tobytes()
        )

    chunk2_reader, _ = make_tier(
        offloading_spec=chunk2_spec,
        primary_kv_view=memoryview(
            torch.zeros((2, chunk_bytes), dtype=torch.uint8).numpy()
        ),
        shared_objects=shared_objects,
    )
    assert chunk2_reader._file_mapper.base_path != tiers[0]._file_mapper.base_path
    assert lookup_and_wait(chunk2_reader, target_keys) == [LookupResult.MISS] * 2
